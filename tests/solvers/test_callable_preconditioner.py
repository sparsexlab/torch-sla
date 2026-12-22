"""Preconditioners given as callables, and the iteration report of the PyTorch
backend's Krylov methods.

``solve(A, b, method="cg", preconditioner=M)`` with a callable ``M: r -> z``
(an AMG cycle, an auxiliary-space preconditioner, ...) runs the PyTorch
backend's PCG with that map, forward and in the adjoint solve of the backward
pass. These tests check

* that the iteration counts in ``SolveInfo`` are those of the loop: equal to an
  independent textbook PCG (numpy / scipy, below) with the same map and the
  same stopping rule, forward and adjoint;
* the gradients with respect to ``b`` and the values of ``A`` against central
  finite differences and against a direct solve, with a map that is not
  diagonal (symmetric Gauss-Seidel), for real and complex (Hermitian) systems,
  several right-hand sides, float32 and CUDA;
* that the gradients are linear in the loss from 1e-6 to 1e6 (the adjoint
  right-hand side is normalised, so the adjoint iteration does not change);
* that a map or a matrix that is not positive definite, a map that returns NaN
  and a zero right-hand side give a clear report instead of NaN, and that an
  adjoint solve that does not converge warns;
* that an x0 that solves the system is returned without an iteration, and the
  stops of MINRES, GMRES and CG at their edges (a map that is singular or turns
  so, the condition estimate, the first vector that is not finite, an exact
  solve on the last step with a zero tolerance);
* that PyAMG reports its cycles, and that its ``converged`` is judged with the
  matrix the caller gave, per column, also when its cycles ran with another
  matrix's hierarchy.
"""

import re
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from torch_sla import SolverConfig, SparseTensor, amg, solve, spsolve
from torch_sla.backends import is_pyamg_available

GRID = 16                  # 256 unknowns
SCALES = (1e-6, 1e-3, 1.0, 1e3, 1e6)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
needs_pyamg = pytest.mark.skipif(not is_pyamg_available(), reason="pyamg not installed")

# torch's notices about its sparse support come once per process, with the
# first sparse CSR tensor: out of the way here, so that a test that turns
# warnings into errors does not depend on which test ran first.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    torch.sparse_coo_tensor(torch.zeros(2, 1, dtype=torch.long), torch.ones(1),
                            (1, 1)).to_sparse_csr()


# ---------------------------------------------------------------------- #
# Test problems
# ---------------------------------------------------------------------- #
def _gradient_1d(m):
    """Differences of an m-cell line with zero (Dirichlet) values outside: face
    f of 0..m gives u_f - u_{f-1}."""
    return sp.diags([np.ones(m), -np.ones(m)], [0, -1], shape=(m + 1, m))


def _diffusion(m=GRID, seed=0, contrast=100.0, phase=False):
    """Finite-volume diffusion -div(k grad u) on an m x m grid, Dirichlet
    boundary, cell coefficients k log-uniform in [1, contrast] (so the diagonal
    varies and Jacobi is not a multiple of the identity). ``phase=True`` gives
    each face a random phase (a magnetic Laplacian): complex Hermitian positive
    definite. Returned as a scipy CSR matrix, sorted, without duplicates."""
    rng = np.random.default_rng(seed)
    k = np.exp(rng.uniform(0.0, np.log(contrast), size=(m, m)))
    eye, d1 = sp.identity(m), _gradient_1d(m)

    def harmonic(a, b):
        return 2.0 * a * b / (a + b)

    kx = np.pad(k, ((0, 0), (1, 1)), mode="edge")
    ky = np.pad(k, ((1, 1), (0, 0)), mode="edge")
    wx = harmonic(kx[:, :-1], kx[:, 1:]).ravel()          # face (i, f) -> i * (m + 1) + f
    wy = harmonic(ky[:-1, :], ky[1:, :]).ravel()          # face (f, j) -> f * m + j
    gx = sp.kron(eye, d1).tocoo()
    gy = sp.kron(d1, eye).tocoo()
    if phase:
        def twist(g):
            g = g.astype(np.complex128)
            angle = rng.uniform(0.0, 2.0 * np.pi, size=g.shape[0])
            g.data = np.where(g.data < 0, g.data * np.exp(1j * angle[g.row]), g.data)
            return g
        gx, gy = twist(gx), twist(gy)
    gx, gy = gx.tocsr(), gy.tocsr()
    A = gx.conj().T @ sp.diags(wx) @ gx + gy.conj().T @ sp.diags(wy) @ gy
    A = A.tocsr()
    A.sum_duplicates()
    A.sort_indices()
    return A


def _convection_diffusion(m=GRID, seed=0, velocity=20.0):
    """The diffusion matrix plus first-order upwind convection in x:
    non-symmetric, with a positive definite symmetric part."""
    upwind = sp.kron(sp.identity(m), sp.diags([np.ones(m), -np.ones(m - 1)], [0, -1]))
    A = (_diffusion(m, seed) + velocity * upwind).tocsr()
    A.sum_duplicates()
    A.sort_indices()
    return A


def _torch_coo(A, device="cpu", dtype=None, requires_grad=False):
    A = A.tocoo()
    if dtype is None:
        dtype = torch.complex128 if np.iscomplexobj(A.data) else torch.float64
    val = torch.tensor(A.data, dtype=dtype, device=device, requires_grad=requires_grad)
    row = torch.tensor(A.row, dtype=torch.int64, device=device)
    col = torch.tensor(A.col, dtype=torch.int64, device=device)
    return val, row, col, A.shape


def _rhs(n, seed=1, k=None, complex_=False, device="cpu", dtype=torch.float64):
    rng = np.random.default_rng(seed)
    size = (n,) if k is None else (n, k)
    b = rng.standard_normal(size)
    if complex_:
        b = b + 1j * rng.standard_normal(size)
    return torch.tensor(b, device=device, dtype=dtype)


# ---------------------------------------------------------------------- #
# Preconditioners
# ---------------------------------------------------------------------- #
class SymmetricGaussSeidel:
    """``z = (D + U)^{-1} D (D + L)^{-1} r``, the symmetric Gauss-Seidel
    preconditioner (Saad, Iterative Methods for Sparse Linear Systems, 2nd ed.,
    Sec. 10.2): symmetric (Hermitian) positive definite for an SPD (HPD) ``A``,
    and not diagonal. Applied with dense triangular solves, which is fine at
    this size; ``calls`` counts the applications."""

    def __init__(self, A, device="cpu", dtype=None):
        dense = torch.tensor(A.toarray(), device=device)
        if dtype is not None:
            dense = dense.to(dtype)
        self.lower = torch.tril(dense)
        self.upper = torch.triu(dense)
        self.diag = torch.diagonal(dense).clone()
        self.calls = 0

    def __call__(self, r):
        self.calls += 1
        y = torch.linalg.solve_triangular(self.lower, r[:, None], upper=False)
        return torch.linalg.solve_triangular(self.upper, self.diag[:, None] * y,
                                             upper=True)[:, 0]


def _sgs_numpy(A):
    """The same map as :class:`SymmetricGaussSeidel`, through scipy's sparse
    triangular solves (a separate code path, for the reference PCG)."""
    lower, upper, diag = sp.tril(A, format="csr"), sp.triu(A, format="csr"), A.diagonal()

    def apply(r):
        y = spla.spsolve_triangular(lower, r, lower=True)
        return spla.spsolve_triangular(upper, diag * y, lower=False)
    return apply


def reference_pcg(A, b, apply_m, atol, rtol, maxiter=10_000, x0=None, history=False):
    """Textbook preconditioned conjugate gradients (Hestenes & Stiefel 1952;
    Saad, Algorithm 9.1) in numpy, stopping at the first iterate with
    ``||b - A x||_2 < max(atol, rtol ||b||_2)`` (residual updated recursively),
    which is the rule of the PyTorch backend. Returns ``(x, steps)``, and the
    residual norms with ``history=True``."""
    tol = max(atol, rtol * np.linalg.norm(b))
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b - A @ x
    z = apply_m(r)
    p = z.copy()
    rz = np.vdot(r, z)
    norms = [np.linalg.norm(r)]
    for k in range(maxiter):
        if norms[-1] < tol:
            break
        ap = A @ p
        alpha = rz / np.vdot(p, ap)
        x = x + alpha * p
        r = r - alpha * ap
        norms.append(np.linalg.norm(r))
        z = apply_m(r)
        rz, rz_old = np.vdot(r, z), rz
        p = z + (rz / rz_old) * p
    steps = len(norms) - 1
    # The comparison of iteration counts is only meaningful when the stopping
    # residual is not within round-off of the tolerance.
    assert abs(norms[steps] / tol - 1.0) > 1e-6 and (steps == 0 or norms[steps - 1] > tol * 1.000001)
    return (x, steps, norms) if history else (x, steps)


def _loss(x, w):
    """A loss that is not linear in ``x`` (real for complex ``x``)."""
    return (w.conj() * x).real.sum() + 0.25 * (x.abs() ** 2).sum()


def _gradients(A, b, loss, **kwargs):
    """``(x, info, dL/db, dL/dvalues)`` of ``loss(solve(A, b, **kwargs))``."""
    val, row, col, shape = A
    val = val.detach().clone().requires_grad_(True)
    b = b.detach().clone().requires_grad_(True)
    x, info = solve(SparseTensor(val, row, col, shape), b, return_info=True, **kwargs)
    loss(x).backward()
    return x.detach(), info, b.grad, val.grad


def _rel(a, b):
    return float((a - b).norm() / b.norm())


# ---------------------------------------------------------------------- #
# Iteration counts
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("rtol", [1e-4, 1e-8, 1e-12])
def test_iteration_counts_equal_reference_pcg(rtol):
    A = _diffusion()
    coo = _torch_coo(A)
    b = _rhs(A.shape[0])
    sgs = SymmetricGaussSeidel(A)
    x, info = solve(SparseTensor(*coo), b, method="cg", preconditioner=sgs, atol=0.0, rtol=rtol,
                    return_info=True)
    x_ref, steps = reference_pcg(A, b.numpy(), _sgs_numpy(A), atol=0.0, rtol=rtol)
    assert info.backend == "pytorch" and info.method == "cg"
    assert info.converged and info.breakdown is None
    assert info.iter_count == steps > 0
    # one application to the initial residual, then one per step
    assert sgs.calls == steps + 1
    assert np.linalg.norm(b.numpy() - A @ x.numpy()) < rtol * np.linalg.norm(b.numpy())
    np.testing.assert_allclose(x.numpy(), x_ref, rtol=0, atol=1e-6 * np.abs(x_ref).max())


def test_residual_history():
    A = _diffusion()
    b = _rhs(A.shape[0])
    _, info = solve(SparseTensor(*_torch_coo(A)), b, method="cg",
                    preconditioner=SymmetricGaussSeidel(A), atol=0.0, rtol=1e-10,
                    return_info=True)
    _, steps, norms = reference_pcg(A, b.numpy(), _sgs_numpy(A), atol=0.0, rtol=1e-10,
                                    history=True)
    assert len(info.residual_norms) == info.iter_count + 1 == steps + 1
    assert info.residual_norms[0] == pytest.approx(float(b.norm()), rel=1e-14)
    assert info.residual_norms[-1] < 1e-10 * float(b.norm())
    np.testing.assert_allclose(info.residual_norms, norms, rtol=1e-6)


def test_adjoint_rtol():
    """A forward solve that stops on ``atol`` (here ``atol > rtol``) leaves the
    adjoint solve at ``max(atol, rtol)`` relative to ``||dL/dx||``, unless
    ``adjoint_rtol`` says otherwise."""
    A = _diffusion()
    coo = _torch_coo(A)
    n = A.shape[0]
    b, w = 1e8 * _rhs(n), _rhs(n, seed=2)               # rtol ||b|| > atol: an accurate x
    loss = lambda x: (w * x).sum()                                 # noqa: E731
    _, _, gb_lu, gval_lu = _gradients(coo, b, loss, backend="scipy", method="lu")
    pcg = dict(method="cg", preconditioner=SymmetricGaussSeidel(A), rtol=1e-12, atol=1e-4)
    x, info, gb, gval = _gradients(coo, b, loss, **pcg)
    assert info.converged and info.adjoint_converged
    assert 1e-9 < _rel(gb, gb_lu) < 1e-3                # the adjoint stopped at 1e-4
    x, info_tight, gb, gval = _gradients(coo, b, loss, adjoint_rtol=1e-12, **pcg)
    assert info_tight.adjoint_converged
    assert info_tight.adjoint_iter_count > info.adjoint_iter_count
    assert _rel(gb, gb_lu) < 1e-9 and _rel(gval, gval_lu) < 1e-9
    with SolverConfig(adjoint_rtol=1e-12):
        _, info_scoped, _, _ = _gradients(coo, b, loss, **pcg)
    assert info_scoped.adjoint_iter_count == info_tight.adjoint_iter_count
    with pytest.raises(ValueError, match="adjoint_rtol"):
        solve(SparseTensor(*coo), b, adjoint_rtol=-1.0, **pcg)


def test_adjoint_iteration_count_equals_reference_pcg():
    A = _diffusion()
    coo = _torch_coo(A)
    b = _rhs(A.shape[0])
    w = _rhs(A.shape[0], seed=2)
    atol, rtol = 1e-12, 1e-9
    x, info, _, _ = _gradients(coo, b, lambda x: _loss(x, w), method="cg",
                               preconditioner=SymmetricGaussSeidel(A), atol=atol, rtol=rtol)
    # the adjoint solve: A^H lambda = dL/dx scaled to norm 1, stopping at max(atol, rtol)
    g = (w + 0.5 * x).numpy()
    _, steps = reference_pcg(A.conj().T.tocsr(), g / np.linalg.norm(g), _sgs_numpy(A),
                             atol=atol, rtol=rtol)
    assert info.adjoint_iter_count == steps > 0
    assert info.adjoint_converged is True and info.adjoint_breakdown is None


def test_iteration_count_of_string_preconditioner():
    """The default Jacobi preconditioner reports its loop's count too (it was
    always 0)."""
    A = _diffusion()
    b = _rhs(A.shape[0])
    _, info = solve(SparseTensor(*_torch_coo(A)), b, backend="pytorch", method="cg",
                    preconditioner="jacobi", rtol=1e-8, return_info=True)
    diag = A.diagonal()
    _, steps = reference_pcg(A, b.numpy(), lambda r: r / diag, atol=1e-10, rtol=1e-8)
    assert info.iter_count == steps > 0 and info.converged


def test_rtol_and_x0_are_honoured():
    A = _diffusion()
    coo = _torch_coo(A)
    b = _rhs(A.shape[0])
    counts = {}
    for rtol in (1e-3, 1e-6, 1e-10):
        x, info = solve(SparseTensor(*coo), b, backend="pytorch", method="cg",
                        preconditioner="jacobi", rtol=rtol, atol=0.0, return_info=True)
        assert info.residual < rtol * float(b.norm())
        counts[rtol] = info.iter_count
    assert counts[1e-3] < counts[1e-6] < counts[1e-10]

    exact = torch.tensor(spla.spsolve(A.tocsc(), b.numpy()))
    x, info = solve(SparseTensor(*coo), b, method="cg", preconditioner=SymmetricGaussSeidel(A),
                    x0=exact, rtol=1e-8, return_info=True)
    assert info.iter_count == 0 and info.converged
    assert torch.equal(x, exact)
    with pytest.raises(ValueError, match="x0"):
        solve(SparseTensor(*coo), b, method="cg", x0=exact[:-1])


# ---------------------------------------------------------------------- #
# Gradients
# ---------------------------------------------------------------------- #
def _symmetric_direction(A, seed):
    """Random values on the pattern of ``A`` that keep it symmetric (Hermitian),
    in the order of ``_torch_coo(A)``."""
    A = A.tocoo()
    rng = np.random.default_rng(seed)
    d = sp.coo_matrix((rng.standard_normal(A.nnz), (A.row, A.col)), shape=A.shape)
    d = (d + d.T).tocsr()
    return torch.tensor(np.asarray(d[A.row, A.col]).ravel(), dtype=torch.float64)


def test_gradients_against_finite_differences_and_direct_solve():
    A = _diffusion()
    coo = _torch_coo(A)
    n = A.shape[0]
    b, w = _rhs(n), _rhs(n, seed=2)
    loss = lambda x: _loss(x, w)                                   # noqa: E731
    pcg = dict(method="cg", preconditioner=SymmetricGaussSeidel(A), atol=0.0, rtol=1e-13)
    x, info, gb, gval = _gradients(coo, b, loss, **pcg)
    assert info.converged and info.adjoint_converged

    x_lu, _, gb_lu, gval_lu = _gradients(coo, b, loss, backend="scipy", method="lu")
    assert _rel(x, x_lu) < 1e-10
    assert _rel(gb, gb_lu) < 1e-10
    assert _rel(gval, gval_lu) < 1e-10

    val, row, col, shape = coo

    def value(v, rhs):
        with torch.no_grad():
            return float(loss(solve(SparseTensor(v, row, col, shape), rhs, **pcg)))

    # x is linear in b: any step; in the values the error of the central
    # difference falls as h^2 (1.9e-6 at h = 1e-4, 2e-10 at h = 1e-6, measured)
    for seed in range(3):
        db = _rhs(n, seed=10 + seed)
        h = 1e-2
        fd = (value(val, b + h * db) - value(val, b - h * db)) / (2 * h)
        assert fd == pytest.approx(float(gb @ db), rel=1e-9)
        dv = _symmetric_direction(A, seed=20 + seed) * float(val.abs().mean())
        h = 1e-6
        fd = (value(val + h * dv, b) - value(val - h * dv, b)) / (2 * h)
        assert fd == pytest.approx(float(gval @ dv), rel=1e-8)


def test_gradients_scale_with_the_loss():
    """dL/dx from 1e-6 to 1e6: the adjoint solve sees it scaled to norm 1, so
    its iteration (and count) does not change and the gradients are linear."""
    A = _diffusion()
    coo = _torch_coo(A)
    n = A.shape[0]
    b, w = _rhs(n), _rhs(n, seed=2)
    reference = None
    for scale in SCALES:
        _, info, gb, gval = _gradients(coo, b, lambda x: scale * _loss(x, w), method="cg",
                                       preconditioner=SymmetricGaussSeidel(A))
        assert info.adjoint_converged
        if reference is None:
            reference = (info.adjoint_iter_count, gb / scale, gval / scale)
            continue
        assert info.adjoint_iter_count == reference[0]
        assert _rel(gb / scale, reference[1]) < 1e-12
        assert _rel(gval / scale, reference[2]) < 1e-12


def test_preconditioner_is_not_differentiated_through():
    A = _diffusion()
    coo = _torch_coo(A)
    b, w = _rhs(A.shape[0]), _rhs(A.shape[0], seed=2)
    d = torch.tensor(A.diagonal(), requires_grad=True)
    _, _, gb, gval = _gradients(coo, b, lambda x: _loss(x, w), method="cg",
                                preconditioner=lambda r: r / d)
    _, _, gb_ref, gval_ref = _gradients(coo, b, lambda x: _loss(x, w), backend="scipy",
                                        method="lu")
    assert d.grad is None
    assert _rel(gb, gb_ref) < 1e-8 and _rel(gval, gval_ref) < 1e-8


@pytest.mark.parametrize("method", ["cg", "minres", "bicgstab", "gmres"])
def test_methods_with_callable_on_several_right_hand_sides(method):
    """``[n, K]`` right-hand sides: one solve per column; the report has the
    largest count, and the gradients match the direct solve."""
    A = _diffusion()
    coo = _torch_coo(A)
    n = A.shape[0]
    B, W = _rhs(n, k=3), _rhs(n, seed=2, k=3)
    loss = lambda X: _loss(X, W)                                   # noqa: E731
    X, info, gB, gval = _gradients(coo, B, loss, method=method,
                                   preconditioner=SymmetricGaussSeidel(A), rtol=1e-11)
    X_lu, _, gB_lu, gval_lu = _gradients(coo, B, loss, backend="scipy", method="lu")
    assert info.converged and info.adjoint_converged
    assert _rel(X, X_lu) < 1e-8 and _rel(gB, gB_lu) < 1e-8 and _rel(gval, gval_lu) < 1e-8
    if method == "cg":
        steps = [reference_pcg(A, B[:, k].numpy(), _sgs_numpy(A), atol=1e-10, rtol=1e-11)[1]
                 for k in range(3)]
        assert info.iter_count == max(steps)
    else:
        assert info.iter_count > 0


@pytest.mark.parametrize("method", ["bicgstab", "gmres"])
def test_non_symmetric_matrix_right_preconditioning(method):
    """BiCGStab / GMRES with a non-symmetric A: the backward pass applies the
    same map to A^H (not its adjoint), which still gives the exact gradient."""
    A = _convection_diffusion()
    coo = _torch_coo(A)
    n = A.shape[0]
    b, w = _rhs(n), _rhs(n, seed=2)
    loss = lambda x: _loss(x, w)                                   # noqa: E731
    sgs = SymmetricGaussSeidel(A)                     # a Gauss-Seidel sweep pair of A
    x, info, gb, gval = _gradients(coo, b, loss, method=method, preconditioner=sgs,
                                   rtol=1e-12)
    x_lu, _, gb_lu, gval_lu = _gradients(coo, b, loss, backend="scipy", method="lu")
    assert info.converged and info.adjoint_converged
    assert info.iter_count > 0 and info.adjoint_iter_count > 0
    assert _rel(x, x_lu) < 1e-9 and _rel(gb, gb_lu) < 1e-9 and _rel(gval, gval_lu) < 1e-9


def test_complex_hermitian():
    A = _diffusion(phase=True)
    assert abs(A - A.conj().T).max() < 1e-12
    coo = _torch_coo(A)
    n = A.shape[0]
    b = _rhs(n, complex_=True, dtype=torch.complex128)
    w = _rhs(n, seed=2, complex_=True, dtype=torch.complex128)
    loss = lambda x: _loss(x, w)                                   # noqa: E731
    sgs = SymmetricGaussSeidel(A)
    x, info, gb, gval = _gradients(coo, b, loss, method="cg", preconditioner=sgs, atol=0.0,
                                   rtol=1e-12)
    _, steps = reference_pcg(A, b.numpy(), _sgs_numpy(A), atol=0.0, rtol=1e-12)
    assert info.iter_count == steps > 0 and info.converged and info.adjoint_converged
    x_lu, _, gb_lu, gval_lu = _gradients(coo, b, loss, backend="scipy", method="lu")
    assert _rel(x, x_lu) < 1e-9 and _rel(gb, gb_lu) < 1e-9 and _rel(gval, gval_lu) < 1e-9


def test_float32():
    A = _diffusion(contrast=10.0)
    coo32 = _torch_coo(A, dtype=torch.float32)
    n = A.shape[0]
    b = _rhs(n, dtype=torch.float32)
    w = _rhs(n, seed=2, dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Using float64")
        x, info, gb, gval = _gradients(coo32, b, lambda x: _loss(x, w), method="cg",
                                       preconditioner=SymmetricGaussSeidel(A, dtype=torch.float32),
                                       atol=0.0, rtol=1e-5)
    assert x.dtype == gb.dtype == gval.dtype == torch.float32
    assert info.converged and info.adjoint_converged and info.iter_count > 0
    x64, _, gb64, gval64 = _gradients(_torch_coo(A), b.double(), lambda x: _loss(x, w.double()),
                                      backend="scipy", method="lu")
    assert _rel(x.double(), x64) < 1e-4
    assert _rel(gb.double(), gb64) < 1e-4 and _rel(gval.double(), gval64) < 1e-4


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_cuda(dtype):
    complex_ = dtype.is_complex
    A = _diffusion(phase=complex_)
    coo = _torch_coo(A, device="cuda")
    n = A.shape[0]
    b = _rhs(n, complex_=complex_, device="cuda", dtype=dtype)
    w = _rhs(n, seed=2, complex_=complex_, device="cuda", dtype=dtype)
    loss = lambda x: _loss(x, w)                                   # noqa: E731
    x, info, gb, gval = _gradients(coo, b, loss, method="cg",
                                   preconditioner=SymmetricGaussSeidel(A, device="cuda"),
                                   atol=0.0, rtol=1e-12)
    assert x.device.type == gb.device.type == gval.device.type == "cuda"
    assert info.converged and info.adjoint_converged
    _, steps = reference_pcg(A, b.cpu().numpy(), _sgs_numpy(A), atol=0.0, rtol=1e-12)
    # the CUDA SpMV sums in another order: the residual may cross the tolerance
    # one step earlier or later than on the host
    assert abs(info.iter_count - steps) <= 1
    x_lu, _, gb_lu, gval_lu = _gradients(_torch_coo(A), b.cpu(), lambda x: _loss(x, w.cpu()),
                                         backend="scipy", method="lu")
    assert _rel(x.cpu(), x_lu) < 1e-9
    assert _rel(gb.cpu(), gb_lu) < 1e-9 and _rel(gval.cpu(), gval_lu) < 1e-9


# ---------------------------------------------------------------------- #
# Robustness: a clear report instead of NaN
# ---------------------------------------------------------------------- #
def _solve_report(A, b, **kwargs):
    with pytest.warns(UserWarning, match="broke down") as record:
        x, info = solve(A, b, return_info=True, **kwargs)
    return x, info, record


@pytest.mark.parametrize("name,preconditioner,match", [
    ("negative definite", lambda r: -r, "the preconditioner is not positive definite"),
    ("zero", torch.zeros_like, r"r\^H z = 0"),
    ("NaN", lambda r: r * float("nan"), "r\\^H z = nan"),
])
def test_preconditioner_breakdown(name, preconditioner, match):
    A = _diffusion()
    b = _rhs(A.shape[0])
    x, info, _ = _solve_report(SparseTensor(*_torch_coo(A)), b, method="cg",
                               preconditioner=preconditioner)
    assert not info.converged and info.iter_count == 0
    assert info.breakdown is not None and len(info.breakdown) > 0
    assert torch.equal(x, torch.zeros_like(b))                  # x0, not NaN
    assert re.search(match, info.breakdown), info.breakdown


def test_matrix_not_positive_definite():
    A = -_diffusion()
    b = _rhs(A.shape[0])
    x, info, _ = _solve_report(SparseTensor(*_torch_coo(A)), b, method="cg",
                               preconditioner=lambda r: r)
    assert not info.converged and info.iter_count == 0
    assert "A is not positive definite" in info.breakdown
    assert torch.isfinite(x).all()


def test_negative_definite_matrix_with_named_preconditioner_still_converges():
    """CG on -A is CG on A with the signs flipped; the named preconditioners
    keep converging there as before (only a callable gets the strict check)."""
    A = -_diffusion()
    b = _rhs(A.shape[0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, info = solve(SparseTensor(*_torch_coo(A)), b, backend="pytorch", method="cg",
                        preconditioner="jacobi", return_info=True)
    assert info.converged and info.breakdown is None
    assert info.residual < 1e-9 * float(b.norm())


@pytest.mark.parametrize("complex_", [False, True])
def test_nan_in_matrix_reports_instead_of_nan_solution(complex_):
    A = _diffusion(phase=complex_).tolil()
    A[3, 4] = np.nan
    A = A.tocsr()
    b = _rhs(A.shape[0], complex_=complex_, dtype=torch.complex128 if complex_ else torch.float64)
    x, info, _ = _solve_report(SparseTensor(*_torch_coo(A)), b, backend="pytorch", method="cg",
                               preconditioner="jacobi")
    assert not info.converged and info.breakdown is not None
    assert "p^H A p = nan in iteration 1" in info.breakdown
    # the step that broke down is not applied: x is the initial iterate
    assert info.iter_count == 0 and not x.any()


def test_breakdown_that_leaves_the_residual_as_it_was():
    """p^H A p overflows (to inf) while r^H z does not: alpha = 0, so that the
    step leaves r -- and ||r|| -- as they were. With a named preconditioner,
    whose scalars are read only when ||r||^2 is not finite or repeats, the
    breakdown is found all the same, and x is the iterate before the step."""
    A = SparseTensor(torch.tensor([1e10, 1e10], dtype=torch.float64), torch.tensor([0, 1]),
                     torch.tensor([0, 1]), (2, 2))
    b = torch.tensor([1e150, 3e149], dtype=torch.float64)
    x, info, _ = _solve_report(A, b, backend="pytorch", method="cg", preconditioner="none")
    assert not info.converged and info.iter_count == 0
    assert "p^H A p = inf in iteration 1" in info.breakdown
    assert torch.equal(x, torch.zeros_like(b))
    assert info.residual_norms == [float(b.norm())]


@pytest.mark.parametrize("method", ["cg", "minres", "bicgstab", "gmres"])
@pytest.mark.parametrize("callable_", [False, True])
@pytest.mark.parametrize("x0", [False, True])
def test_zero_right_hand_side(method, callable_, x0):
    """x = 0 at once, whatever x0 (GMRES iterated from a non-zero x0)."""
    A = _diffusion()
    b = torch.zeros(A.shape[0], dtype=torch.float64)
    pc = SymmetricGaussSeidel(A) if callable_ else "jacobi"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, info = solve(SparseTensor(*_torch_coo(A)), b, backend="pytorch", method=method,
                        preconditioner=pc, atol=0.0, return_info=True,
                        x0=_rhs(A.shape[0]) if x0 else None)
    assert torch.equal(x, torch.zeros_like(b))
    assert info.converged and info.iter_count == 0


def _integer_tridiagonal(n=40):
    """tridiag(-1, 4, -1): with an integer x, b = A x is exact."""
    i = torch.arange(n)
    val = torch.cat([torch.full((n,), 4.0), torch.full((2 * n - 2,), -1.0)]).double()
    return SparseTensor(val, torch.cat([i, i[:-1], i[1:]]), torch.cat([i, i[1:], i[:-1]]), (n, n))


@pytest.mark.parametrize("method", ["cg", "minres", "bicgstab", "gmres"])
@pytest.mark.parametrize("callable_", [False, True])
@pytest.mark.parametrize("exact", [True, False])
def test_initial_guess_that_solves_the_system(method, callable_, exact):
    """An x0 with a zero residual -- or, except for MINRES, whose stopping
    tests need a step, one below the tolerance -- is returned as it is, without
    an iteration (BiCGStab reported a breakdown, rho = r0^H r = 0)."""
    if method == "minres" and not exact:
        pytest.skip("MINRES's stopping tests are made after a step")
    A = _integer_tridiagonal()
    n = A.shape[0]
    x_true = (torch.arange(n) % 7 - 3).double()
    b = A @ x_true
    assert torch.equal(b - A @ x_true, torch.zeros(n, dtype=torch.float64))
    x0 = x_true if exact else x_true + 1e-12 * torch.cos(torch.arange(n, dtype=torch.float64))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, info = solve(A, b, backend="pytorch", method=method, x0=x0, rtol=1e-8,
                        preconditioner=(lambda r: r / 4.0) if callable_ else "jacobi",
                        return_info=True)
    assert info.converged and info.breakdown is None and info.iter_count == 0
    assert torch.equal(x, x0)


@pytest.mark.parametrize("name", ["zero", "singular"])
def test_minres_preconditioner_that_is_not_positive_definite(name):
    """r^H z = 0 for the initial residual r != 0 -- a map that returns zeros, or
    a singular positive semidefinite one that annihilates r: a breakdown with a
    warning (it reported convergence at x0 = 0)."""
    A = _diffusion()
    n = A.shape[0]
    b = _rhs(n)
    if name == "zero":
        M = torch.zeros_like
    else:
        e = torch.zeros(n, dtype=torch.float64)
        e[0] = 1.0
        b[0] = 0.0                                  # e^H b = 0
        M = lambda r: e * torch.vdot(e, r)          # noqa: E731 (projection on e)
    x, info, _ = _solve_report(SparseTensor(*_torch_coo(A)), b, backend="pytorch",
                               method="minres", preconditioner=M)
    assert not info.converged and info.iter_count == 0
    assert "the initial residual" in info.breakdown
    assert "preconditioner is not positive definite" in info.breakdown
    assert torch.equal(x, torch.zeros_like(b))
    assert info.residual == pytest.approx(float(b.norm()))


def test_minres_preconditioner_that_turns_singular():
    """The map returns zeros from its fourth call on (r^H z = 0 in iteration
    3): MINRES stops with the iterate of two steps, instead of reporting
    convergence."""
    A = SparseTensor(*_torch_coo(_diffusion()))
    b = _rhs(A.shape[0])
    calls = []

    def M(r):
        calls.append(1)
        return r.clone() if len(calls) < 4 else torch.zeros_like(r)

    x, info, _ = _solve_report(A, b, backend="pytorch", method="minres", preconditioner=M)
    assert not info.converged and info.iter_count == 2
    assert "in iteration 3" in info.breakdown and "not positive definite" in info.breakdown
    with pytest.warns(UserWarning, match="did not converge in 2 iterations"):
        x2 = solve(A, b, backend="pytorch", method="minres", preconditioner=lambda r: r,
                   maxiter=2)
    torch.testing.assert_close(x, x2, rtol=0, atol=0)


def test_minres_end_of_the_lanczos_process_is_not_a_breakdown():
    """r^H z = 0 because r = 0 (an invariant Krylov space: here after one step
    of a 1 x 1 system) is the exact solution, not a breakdown."""
    A = SparseTensor(torch.tensor([2.0], dtype=torch.float64), torch.tensor([0]),
                     torch.tensor([0]), (1, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, info = solve(A, torch.tensor([3.0], dtype=torch.float64), backend="pytorch",
                        method="minres", preconditioner=lambda r: r, return_info=True)
    assert info.converged and info.breakdown is None and x.item() == 1.5


def test_minres_warns_when_it_stops_on_the_condition_estimate():
    """MINRES stops when its estimate of cond(A) exceeds 0.1 / eps: not
    converged, with a breakdown and (now) a warning."""
    ev = torch.tensor([4e-15, -2e-17, 0.9, 6e-18], dtype=torch.float64)
    i = torch.arange(4)
    x, info, _ = _solve_report(SparseTensor(ev, i, i, (4, 4)),
                               torch.tensor([-0.075, 0.74, 0.87, -2.27], dtype=torch.float64),
                               backend="pytorch", method="minres", preconditioner=None,
                               rtol=0.0, atol=0.0)
    assert not info.converged and info.iter_count == 2
    assert info.breakdown == "the estimate of cond(A) exceeds 0.1 / eps"


def test_gmres_stops_at_the_first_vector_that_is_not_finite():
    """A map that returns NaN stops GMRES in its first step (it ran the 30
    steps of the cycle)."""
    A = _diffusion()
    b = _rhs(A.shape[0])
    calls = []

    def M(r):
        calls.append(1)
        return r * float("nan")

    x, info, _ = _solve_report(SparseTensor(*_torch_coo(A)), b, backend="pytorch",
                               method="gmres", preconditioner=M)
    assert len(calls) == 1 and info.iter_count == 1 and not info.converged
    assert "A M v is not finite in iteration 1" in info.breakdown
    assert torch.equal(x, torch.zeros_like(b))


@pytest.mark.parametrize("preconditioner", ["none", "jacobi", "callable"])
def test_cg_exact_on_the_last_iteration_with_zero_tolerance(preconditioner):
    """atol = rtol = 0 and a residual of exactly 0 after the last allowed step:
    converged (it was reported as not converged, with a warning)."""
    A = SparseTensor(torch.tensor([2.0], dtype=torch.float64), torch.tensor([0]),
                     torch.tensor([0]), (1, 1))
    pc = (lambda r: r) if preconditioner == "callable" else preconditioner
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, info = solve(A, torch.tensor([3.0], dtype=torch.float64), backend="pytorch",
                        method="cg", preconditioner=pc, rtol=0.0, atol=0.0, maxiter=1,
                        return_info=True)
    assert info.converged and info.iter_count == 1 and x.item() == 1.5


def test_adjoint_that_does_not_converge_warns():
    A = _diffusion()
    coo = _torch_coo(A)
    b, w = _rhs(A.shape[0]), _rhs(A.shape[0], seed=2)
    val, row, col, shape = coo
    val = val.detach().clone().requires_grad_(True)
    with pytest.warns(UserWarning, match="PCG did not converge in 3 iterations"):
        x, info = solve(SparseTensor(val, row, col, shape), b, method="cg",
                        preconditioner=SymmetricGaussSeidel(A), maxiter=3, return_info=True)
    assert not info.converged and info.iter_count == 3 and info.breakdown is None
    assert info.adjoint_iter_count is None
    with pytest.warns(UserWarning, match="the adjoint solve of the backward pass") as record:
        _loss(x, w).backward()
    assert any("did not converge in 3 iterations" in str(r.message) for r in record)
    assert info.adjoint_converged is False and info.adjoint_iter_count == 3


# ---------------------------------------------------------------------- #
# API
# ---------------------------------------------------------------------- #
def test_auto_backend_and_solver_config():
    A = SparseTensor(*_torch_coo(_diffusion()))
    b = _rhs(A.shape[0])
    sgs = SymmetricGaussSeidel(_diffusion())
    _, info = solve(A, b, method="cg", preconditioner=sgs, return_info=True)
    assert info.backend == "pytorch" and info.method == "cg" and info.converged
    with SolverConfig(method="cg", preconditioner=sgs, rtol=1e-6):
        x, info = solve(A, b, return_info=True)
    assert info.backend == "pytorch" and info.converged
    assert info.residual < 1e-6 * float(b.norm())


def test_spsolve_info_dict():
    val, row, col, shape = _torch_coo(_diffusion())
    b = _rhs(shape[0])
    info = {}
    spsolve(val, row, col, shape, b, backend="pytorch", method="cg",
            preconditioner=SymmetricGaussSeidel(_diffusion()), info=info, rtol=1e-8)
    assert info["converged"] is True and info["iter_count"] > 0
    assert info["breakdown"] is None and info["residual"] < 1e-8 * float(b.norm())


@pytest.mark.parametrize("kwargs,error,match", [
    (dict(backend="scipy", method="cg"), ValueError, "callable"),
    (dict(method="lsqr"), ValueError, "callable"),
    (dict(method="cg", mixed_precision=True), ValueError, "mixed_precision"),
])
def test_unsupported_combinations_raise(kwargs, error, match):
    A = SparseTensor(*_torch_coo(_diffusion()))
    with pytest.raises(error, match=match):
        solve(A, _rhs(A.shape[0]), preconditioner=lambda r: r, **kwargs)


@pytest.mark.parametrize("preconditioner", [None, "jacobi", "callable"])
def test_batched_matrix_raises_a_clear_error(preconditioner):
    """solve takes one matrix: a batched SparseTensor raises ValueError (an
    AssertionError on val's dimension before), with or without a callable."""
    val, row, col, shape = _torch_coo(_diffusion())
    A = SparseTensor(torch.stack([val, 2 * val]), row, col, (2,) + tuple(shape))
    pc = (lambda r: r) if preconditioner == "callable" else preconditioner
    with pytest.raises(ValueError, match="one matrix.*A.solve"):
        solve(A, torch.ones(2, shape[0], dtype=torch.float64), method="cg", preconditioner=pc)


@pytest.mark.parametrize("bad,error", [
    (lambda r: r[:-1], ValueError),
    (lambda r: r.float(), ValueError),
    (lambda r: r.numpy(), TypeError),
])
def test_preconditioner_must_return_a_matching_tensor(bad, error):
    A = SparseTensor(*_torch_coo(_diffusion()))
    with pytest.raises(error, match="preconditioner must return"):
        solve(A, _rhs(A.shape[0]), method="cg", preconditioner=bad)


# ---------------------------------------------------------------------- #
# PyAMG reports its cycle count as well
# ---------------------------------------------------------------------- #
@needs_pyamg
def test_pyamg_reports_cycles():
    A = _diffusion()
    coo = _torch_coo(A)
    n = A.shape[0]
    B, W = _rhs(n, k=2), _rhs(n, seed=2, k=2)
    X, info, gB, gval = _gradients(coo, B, lambda X: _loss(X, W), backend="pyamg")
    assert info.converged and info.iter_count > 0
    assert info.adjoint_converged and info.adjoint_iter_count > 0
    X_lu, _, gB_lu, gval_lu = _gradients(coo, B, lambda X: _loss(X, W), backend="scipy",
                                         method="lu")
    assert _rel(X, X_lu) < 1e-6 and _rel(gB, gB_lu) < 1e-6 and _rel(gval, gval_lu) < 1e-6
    with pytest.warns(UserWarning, match="PyAMG did not converge"):
        solve(SparseTensor(*coo), B[:, 0], backend="pyamg", maxiter=1)


# ---------------------------------------------------------------------- #
# PyAMG's converged is judged with the matrix the caller gave
# ---------------------------------------------------------------------- #
def _tridiagonal(diagonal, upper, lower):
    """COO arrays of a tridiagonal matrix, laid out as [diagonal, upper, lower]."""
    n = diagonal.numel()
    i = torch.arange(n)
    return (torch.cat([diagonal, upper.expand(n - 1), lower.expand(n - 1)]),
            torch.cat([i, i[:-1], i[1:]]), torch.cat([i, i[1:], i[:-1]]), (n, n))


def _two_matrices_with_one_hierarchy(complex_):
    """Two matrices of one pattern (40 unknowns) that PyAMG's hierarchy cache
    takes for one: complex, differing only in the imaginary parts of the
    diagonal; real, with two diagonal entries swapped where the cache's sample
    of the values does not look."""
    d = 4 + 0.1 * torch.arange(40, dtype=torch.float64)
    if complex_:
        upper = torch.tensor(-1 + 0.3j, dtype=torch.complex128)
        lower = torch.tensor(-1 - 0.1j, dtype=torch.complex128)
        return _tridiagonal(d + 0j, upper, lower), _tridiagonal(d + 2j, upper, lower)
    swapped = d.clone()
    swapped[[1, 2]] = d[[2, 1]]
    upper = torch.tensor(-1.0, dtype=torch.float64)
    lower = torch.tensor(-1.5, dtype=torch.float64)
    return _tridiagonal(d, upper, lower), _tridiagonal(swapped, upper, lower)


def _dense(A):
    val, row, col, shape = A
    return torch.sparse_coo_tensor(torch.stack([row, col]), val, shape).to_dense()


def _pyamg_with_backward(A, b, method="ruge_stuben"):
    """``(x, info, warnings about convergence)`` of a PyAMG solve and a
    backward pass through it."""
    val, row, col, shape = A
    val = val.clone().requires_grad_(True)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        x, info = solve(SparseTensor(val, row, col, shape), b, backend="pyamg",
                        method=method, atol=1e-10, maxiter=100, return_info=True)
        (x.real if x.is_complex() else x).sum().backward()
    messages = [str(w.message) for w in record]
    return x.detach(), info, [m for m in messages if re.search("tolerance|converge", m)]


@needs_pyamg
@pytest.mark.parametrize("complex_", [True, False], ids=["imaginary-diagonal", "swapped-diagonal"])
def test_pyamg_converged_is_judged_with_the_given_matrix(complex_):
    """The cycles measure their residual with the finest matrix of their
    hierarchy, and the hierarchy cache takes these two matrices for one: the
    second is solved with the first one's hierarchy, to the first one's
    solution, and the cycles stop as converged. ``converged`` must say that the
    solution does not solve the given system, forward and adjoint. (Once the
    cache compares all values the second solve is right, and this test goes
    with the check in ``_pyamg_columns``.)"""
    from torch_sla.backends.pyamg_backend import pyamg_solve
    from torch_sla.solver_cache import SOLVER_CACHE

    method = "smoothed_aggregation" if complex_ else "ruge_stuben"

    def cycles(A, b):            # the loop's own count, with the hierarchy the cache gives
        return pyamg_solve(*A, b, tol=1e-10, maxiter=100, method=method,
                           return_info=True)[1]["iter_count"]

    first, second = _two_matrices_with_one_hierarchy(complex_)
    b = torch.ones(40, dtype=first[0].dtype)
    SOLVER_CACHE.clear()
    x, info, warned = _pyamg_with_backward(first, b, method=method)
    assert _rel(x, torch.linalg.solve(_dense(first), b)) < 1e-12
    assert info.converged and info.adjoint_converged and warned == []
    assert info.iter_count == cycles(first, b) > 0

    x, info, warned = _pyamg_with_backward(second, b, method=method)
    assert _rel(x, torch.linalg.solve(_dense(second), b)) > 1e-3
    assert not info.converged and not info.adjoint_converged
    assert info.iter_count == cycles(second, b) > 0
    assert len(warned) == 2
    assert warned[0].startswith("PyAMG's solution does not reach the tolerance on the given "
                                "matrix")
    assert warned[1].startswith(f"the adjoint solve of the backward pass (PyAMG {method}")
    assert "does not reach the tolerance on the given matrix" in warned[1]


@needs_pyamg
def test_pyamg_converged_is_judged_per_column():
    """With ``[n, K]`` every column meets the tolerance on its own: a large
    column that is right does not hide a small one that is not."""
    from torch_sla.solver_cache import SOLVER_CACHE

    first, second = _two_matrices_with_one_hierarchy(False)
    exact = torch.ones(40, dtype=torch.float64)
    exact[[1, 2]] = 0            # where the two matrices differ: both give the same A x
    B = torch.stack([1e6 * (_dense(second) @ exact), 1e-6 * torch.ones(40, dtype=torch.float64)],
                    dim=1)
    SOLVER_CACHE.clear()
    solve(SparseTensor(*first), B, backend="pyamg")
    with pytest.warns(UserWarning, match="does not reach the tolerance on the given matrix"):
        X, info = solve(SparseTensor(*second), B, backend="pyamg", atol=1e-10, maxiter=100,
                        return_info=True)
    R = B - _dense(second) @ X
    assert float(R.norm() / B.norm()) < 1e-10                  # as one vector: met
    assert float(R[:, 0].norm() / B[:, 0].norm()) < 1e-10
    assert float(R[:, 1].norm() / B[:, 1].norm()) > 1e-3
    assert not info.converged



# ---------------------------------------------------------------------- #
# SciPy's Krylov methods report their iterations too
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["cg", "bicgstab", "gmres", "minres"])
def test_scipy_reports_iterations(method):
    A = _diffusion()
    n = A.shape[0]
    b, w = _rhs(n), _rhs(n, seed=2)
    _, info, _, _ = _gradients(_torch_coo(A), b, lambda x: _loss(x, w), backend="scipy",
                               method=method)
    assert info.converged and info.iter_count > 0
    assert info.adjoint_converged and info.adjoint_iter_count > 0
    if method == "cg":
        # SciPy's CG stops at max(atol, 1e-5 ||b||) (its default rtol)
        _, steps = reference_pcg(A, b.numpy(), lambda r: r, atol=1e-10, rtol=1e-5)
        assert info.iter_count == steps


def test_scipy_adjoint_that_does_not_converge_warns():
    A = _diffusion()
    n = A.shape[0]
    val, row, col, shape = _torch_coo(A)
    val = val.detach().clone().requires_grad_(True)
    with pytest.warns(UserWarning, match="cg did not converge"):
        x, info = solve(SparseTensor(val, row, col, shape), _rhs(n), backend="scipy",
                        method="cg", maxiter=5, return_info=True)
    assert not info.converged and info.iter_count == 5
    with pytest.warns(UserWarning, match=r"the adjoint solve of the backward pass \(SciPy cg"):
        _loss(x, _rhs(n, seed=2)).backward()
    assert info.adjoint_converged is False and info.adjoint_iter_count == 5


# ---------------------------------------------------------------------- #
# Joint test: torch_sla.amg(A, backend="pyamg") as a callable preconditioner
# ---------------------------------------------------------------------- #
@needs_pyamg
def test_amg_object_as_callable_preconditioner():
    """``torch_sla.amg(A, backend="pyamg")`` passed as ``preconditioner=`` to
    ``solve(..., method="cg")`` converges, reports the loop's iteration count
    (matching ``preconditioner="amg"``), and gives first and second derivatives
    (``create_graph=True``) matching a dense ``torch.linalg.solve`` reference."""
    A_sp = _diffusion(m=8)
    val, row, col, shape = _torch_coo(A_sp)
    n = shape[0]
    b = _rhs(n, seed=6)
    w = _rhs(n, seed=7)
    dv = torch.randn(val.shape, dtype=val.dtype, generator=torch.Generator().manual_seed(8))
    db = _rhs(n, seed=9)

    M = amg(SparseTensor(val, row, col, shape), backend="pyamg")

    # Forward solve: converges, loop iteration count matches named "amg"
    x, info = solve(SparseTensor(val, row, col, shape), b, method="cg", preconditioner=M,
                    rtol=1e-12, atol=0.0, return_info=True)
    assert info.backend == "pytorch"
    assert info.converged and info.breakdown is None
    assert info.iter_count > 0
    x_named, named_info = solve(SparseTensor(val, row, col, shape), b, backend="pytorch",
                                method="cg", preconditioner="amg", rtol=1e-12, atol=0.0,
                                return_info=True)
    assert info.iter_count == named_info.iter_count
    assert torch.equal(x, x_named)

    # First and second derivatives (create_graph=True) against a dense reference
    def run_sparse():
        v = val.clone().requires_grad_(True)
        rhs = b.clone().requires_grad_(True)
        sol, sinfo = solve(SparseTensor(v, row, col, shape), rhs, method="cg", preconditioner=M,
                           rtol=1e-12, atol=0.0, return_info=True)
        loss = (sol ** 3 * w).sum()
        gv, gb = torch.autograd.grad(loss, (v, rhs), create_graph=True)
        hv, hb = torch.autograd.grad((gv * dv).sum() + (gb * db).sum(), (v, rhs))
        return sol.detach(), sinfo, gv.detach(), gb.detach(), hv.detach(), hb.detach()

    def run_dense():
        v = val.clone().requires_grad_(True)
        rhs = b.clone().requires_grad_(True)
        dense_A = torch.zeros(shape, dtype=v.dtype).index_put((row, col), v, accumulate=True)
        sol = torch.linalg.solve(dense_A, rhs)
        loss = (sol ** 3 * w).sum()
        gv, gb = torch.autograd.grad(loss, (v, rhs), create_graph=True)
        hv, hb = torch.autograd.grad((gv * dv).sum() + (gb * db).sum(), (v, rhs))
        return sol.detach(), gv.detach(), gb.detach(), hv.detach(), hb.detach()

    x_s, sinfo, gv_s, gb_s, hv_s, hb_s = run_sparse()
    x_d, gv_d, gb_d, hv_d, hb_d = run_dense()

    assert sinfo.converged and sinfo.iter_count > 0
    assert sinfo.adjoint_converged and sinfo.adjoint_iter_count > 0
    assert sinfo.adjoint_breakdown is None
    assert _rel(x_s, x_d) < 1e-10
    assert _rel(gv_s, gv_d) < 1e-9
    assert _rel(gb_s, gb_d) < 1e-9
    assert _rel(hv_s, hv_d) < 1e-8
    assert _rel(hb_s, hb_d) < 1e-8
