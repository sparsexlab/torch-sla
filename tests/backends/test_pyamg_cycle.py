"""The PyAMG V-cycle is a fixed symmetric positive definite preconditioner.

torch-sla 0.4.2 smoothed every level with point Jacobi of weight 2/3, which
diverges once ``2/3 * lambda_max(D^-1 A_l) > 2`` on a level (matrices whose
rows are far from diagonally dominant, such as high-order finite elements),
so that the cycle could be indefinite
and it solved the coarsest level by a
least-squares solve in every cycle, whose result varied between calls with
Intel MKL, so that the cycle was not a fixed map. The default smoother is now
l1-Jacobi, convergent for every symmetric positive definite matrix, and the
coarsest level is inverted once at setup.

Every check here is a property of the operator (symmetry, the spectrum of
``B A`` on a full basis, bitwise repeatability), never an iteration count of
a particular platform. The cycle itself does not need PyAMG: the tests on a
two-level hierarchy with an aggregation interpolation built here run without
it, those on PyAMG's hierarchies skip when it is missing.
"""
from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from torch_sla import SparseTensor, solve, spsolve
from torch_sla.backends import is_pyamg_available, pyamg_backend
from torch_sla.backends.pyamg_backend import PyAMGHierarchy
from torch_sla.backends.pytorch_backend import CachedSparseMatrix, pcg_solve_optimized

needs_pyamg = pytest.mark.skipif(
    not is_pyamg_available(),
    reason="pyamg is an optional dependency; install with `pip install pyamg`."
)

DT = torch.float64


# ---------------------------------------------------------------------- #
# Matrices
# ---------------------------------------------------------------------- #
def _lap1d(n):
    return sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])


def poisson(n):
    T, Id = _lap1d(n), sp.eye(n)
    return (sp.kron(Id, T) + sp.kron(T, Id)).tocsr()


def neumann(n):
    """2-D 5-point Laplacian with Neumann conditions: singular, constants in the kernel."""
    T = _lap1d(n).tolil()
    T[0, 0] = T[n - 1, n - 1] = 1.0
    T, Id = T.tocsr(), sp.eye(n)
    return (sp.kron(Id, T) + sp.kron(T, Id)).tocsr()


def jump(n, contrast=1e6):
    """-div(k grad u), 5-point cell-centred, k = contrast on a 4 x 4 checkerboard."""
    i, j = np.indices((n, n))
    k = np.where(((4 * i // n) + (4 * j // n)) % 2 == 1, contrast, 1.0).ravel()
    lin = np.arange(n * n).reshape(n, n)
    rows, cols, vals, diag = [], [], [], np.zeros(n * n)
    for lo, hi in ((lin[:-1, :], lin[1:, :]), (lin[:, :-1], lin[:, 1:])):
        lo, hi = lo.ravel(), hi.ravel()
        t = 2 * k[lo] * k[hi] / (k[lo] + k[hi])
        rows += [lo, hi]
        cols += [hi, lo]
        vals += [-t, -t]
        np.add.at(diag, lo, t)
        np.add.at(diag, hi, t)
    for b in (lin[0, :], lin[-1, :], lin[:, 0], lin[:, -1]):
        np.add.at(diag, b, 2 * k[b])
    rows.append(np.arange(n * n))
    cols.append(np.arange(n * n))
    vals.append(diag)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(n * n, n * n))


def lagrange(n, p, dim):
    """-Laplace with Lagrange Q_p elements (equispaced nodes) on an n^dim grid of
    the unit square / cube, Dirichlet conditions: rows far from diagonally dominant."""
    nodes = np.linspace(0.0, 1.0, p + 1)
    xq, wq = np.polynomial.legendre.leggauss(p + 2)
    xq, wq = 0.5 * (xq + 1.0), 0.5 * wq
    V, dV = np.ones((p + 1, xq.size)), np.zeros((p + 1, xq.size))
    for a in range(p + 1):
        others = [c for c in range(p + 1) if c != a]
        den = np.prod([nodes[a] - nodes[c] for c in others])
        V[a] = np.prod([xq - nodes[c] for c in others], axis=0) / den
        dV[a] = sum(np.prod([xq - nodes[c] for c in others if c != m], axis=0)
                    for m in others) / den
    M1, K1 = (V * wq) @ V.T / n, (dV * wq) @ dV.T * n
    if dim == 2:
        Ke = np.kron(K1, M1) + np.kron(M1, K1)
    else:
        Ke = (np.kron(np.kron(K1, M1), M1) + np.kron(np.kron(M1, K1), M1)
              + np.kron(np.kron(M1, M1), K1))
    N1 = n * p + 1
    first = np.indices((n,) * dim).reshape(dim, -1).T * p
    local = np.indices((p + 1,) * dim).reshape(dim, -1).T
    g = np.ravel_multi_index(tuple((first[:, None, :] + local[None])[..., d] for d in range(dim)),
                             (N1,) * dim)
    L = local.shape[0]
    A = sp.csr_matrix((np.broadcast_to(Ke.ravel(), (g.shape[0], L * L)).ravel(),
                       (np.repeat(g, L, axis=1).ravel(), np.tile(g, (1, L)).ravel())),
                      shape=(N1 ** dim,) * 2)
    c = np.indices((N1,) * dim).reshape(dim, -1)
    inner = np.flatnonzero(np.all((c > 0) & (c < N1 - 1), axis=0))
    return A[inner][:, inner].tocsr()


MATRICES = {
    "poisson": lambda: poisson(16),
    "jump": lambda: jump(16),
    # indefinite with the point Jacobi smoother of weight 2/3 (eigenvalues of
    # B A down to about -19 and -59), a two- and a three-level hierarchy
    "q6-2d": lambda: lagrange(3, 6, 2),
    "q5-3d": lambda: lagrange(2, 5, 3),
}
HIGH_ORDER = ("q6-2d", "q5-3d")


def coo(A):
    c = A.tocoo()
    return (torch.from_numpy(c.data.astype(np.float64)), torch.from_numpy(c.row.astype(np.int64)),
            torch.from_numpy(c.col.astype(np.int64)), A.shape)


def hierarchy(A, **kw):
    """PyAMG's hierarchy of ``A`` (Ruge-Stuben)."""
    return PyAMGHierarchy.from_coo(*coo(A), **kw)


def two_level(A, size=4, **kw):
    """A two-level hierarchy without PyAMG: piecewise constant interpolation
    ``P`` on aggregates of ``size`` consecutive unknowns, ``R = P^T``,
    ``A_c = P^T A P``."""
    n = A.shape[0]
    P = sp.csr_matrix((np.ones(n), (np.arange(n), np.arange(n) // size)),
                      shape=(n, (n + size - 1) // size))
    levels = [SimpleNamespace(A=A.tocsr(), R=P.T.tocsr(), P=P),
              SimpleNamespace(A=(P.T @ A @ P).tocsr())]
    return PyAMGHierarchy._from_levels(levels, **kw)


BUILDERS = {"two-level": two_level, "pyamg": pytest.param(hierarchy, marks=needs_pyamg)}


def full_basis(H, n):
    """The cycle as a dense matrix ``B``: one cycle on every unit vector (a block)."""
    return H(torch.eye(n, dtype=DT))


def spectrum_of_BA(A, B):
    """Eigenvalues of ``B A`` (similar to ``L^T B L`` with ``A = L L^T``), ``B`` symmetrised."""
    L = torch.linalg.cholesky(torch.from_numpy(A.toarray()))
    return torch.linalg.eigvalsh(L.T @ ((B + B.T) / 2) @ L)


# ---------------------------------------------------------------------- #
# A symmetric positive definite cycle
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("build", list(BUILDERS.values()), ids=list(BUILDERS))
@pytest.mark.parametrize("name", list(MATRICES))
def test_cycle_is_symmetric_positive_definite(name, build):
    A = MATRICES[name]()
    H = build(A)
    B = full_basis(H, A.shape[0])
    assert float((B - B.T).abs().max()) <= 1e-12 * float(B.abs().max())
    ev = spectrum_of_BA(A, B)
    # a symmetric V-cycle with an exact coarsest solve has I - B A >= 0 in the
    # energy inner product: the spectrum of B A lies in (0, 1]
    assert float(ev.min()) > 0, f"{name}: B A has the eigenvalue {float(ev.min()):.3e}"
    assert float(ev.max()) <= 1 + 1e-8


@pytest.mark.parametrize("build", list(BUILDERS.values()), ids=list(BUILDERS))
@pytest.mark.parametrize("name", HIGH_ORDER)
def test_point_jacobi_smoother_is_indefinite_on_high_order_matrices(name, build):
    """The defect: 2/3 * lambda_max(D^-1 A_l) > 2 on a level, and B A has a
    negative eigenvalue. The old smoother stays selectable as ``"jacobi"``."""
    A = MATRICES[name]()
    H = build(A, smoother="jacobi")
    top = []
    for level in H.levels[:-1]:
        dense = level.A.to_dense()
        top.append(float(torch.linalg.eigvals(dense / torch.diagonal(dense)[:, None]).real.max()))
    assert 2 / 3 * max(top) > 2
    assert float(spectrum_of_BA(A, full_basis(H, A.shape[0])).min()) < 0


@needs_pyamg
@pytest.mark.parametrize("name", HIGH_ORDER)
def test_standalone_amg_contracts_on_high_order_matrices(name):
    """``backend="pyamg"`` iterates ``x += B (b - A x)``, which reduces the
    error in the energy norm iff the spectrum of ``B A`` lies in ``(0, 2)``:
    with the default smoother it does, with point Jacobi it blows up."""
    from torch_sla.backends.pyamg_backend import pyamg_solve
    A = MATRICES[name]()
    val, row, col, shape = coo(A)
    Ad = torch.from_numpy(A.toarray())
    x_ref = torch.randn(shape[0], dtype=DT, generator=torch.Generator().manual_seed(0))
    b = Ad @ x_ref

    def energy_error(**kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x = pyamg_solve(val, row, col, shape, b, tol=0.0, maxiter=30, **kw)
        e = x - x_ref
        return float(e @ (Ad @ e)) ** 0.5

    e0 = float(x_ref @ (Ad @ x_ref)) ** 0.5
    assert energy_error() < e0
    assert energy_error(smoother="jacobi") > 1e3 * e0
    # and the default is not slower than a few cycles' worth of progress
    assert spsolve(val, row, col, shape, b, backend="pyamg", atol=1e-300,
                   maxiter=5).isfinite().all()


@needs_pyamg
def test_l1_jacobi_spectrum_needs_no_estimate():
    """``lambda(D_l1^-1 A_l)`` lies in ``(0, 1]`` on every level, so every
    weight in ``(0, 2)`` is convergent; the default weight is in that range."""
    A = lagrange(2, 5, 3)
    H = hierarchy(A)
    assert H.smoother == "l1_jacobi" and 0 < H.weight < 2
    for level in H.levels[:-1]:
        dense = level.A.to_dense()
        ev = torch.linalg.eigvals(level.D_inv[:, None] * dense).real
        assert float(ev.min()) > 0 and float(ev.max()) <= 1 + 1e-12


def test_smoother_diagonals_and_weights():
    A = poisson(16)
    absrow = torch.from_numpy(np.asarray(abs(A).sum(axis=1)).ravel())
    diag = torch.from_numpy(A.diagonal())
    H = two_level(A)
    assert H.smoother == "l1_jacobi"
    assert torch.allclose(H.levels[0].D_inv, 1 / absrow, rtol=1e-15, atol=0)
    Hj = two_level(A, smoother="jacobi")
    assert torch.allclose(Hj.levels[0].D_inv, 1 / diag, rtol=1e-15, atol=0)
    assert H.weight == pytest.approx(4 / 3) and Hj.weight == pytest.approx(2 / 3)
    assert two_level(A, smoother="l1_jacobi", omega=1.0).weight == 1.0
    # On the rows with zero row sum (the interior rows of the stencil) the
    # default l1-Jacobi sweep is the point Jacobi sweep of weight 2/3.
    interior = torch.from_numpy(np.asarray(A.sum(axis=1)).ravel() == 0)
    assert 0 < int(interior.sum()) < A.shape[0]
    assert torch.allclose((H.weight * H.levels[0].D_inv)[interior],
                          (Hj.weight * Hj.levels[0].D_inv)[interior], rtol=1e-15, atol=0)


@pytest.mark.parametrize("bad", [{"smoother": "gauss_seidel"}, {"omega": 0.0}, {"omega": -1.0},
                                 {"omega": float("nan")}, {"omega": "1"}, {"omega": True}])
def test_invalid_smoother_options_raise(bad):
    with pytest.raises(ValueError):
        two_level(poisson(8), **bad)


@needs_pyamg
def test_invalid_smoother_options_raise_before_the_pyamg_setup(monkeypatch):
    import pyamg
    monkeypatch.setattr(pyamg, "ruge_stuben_solver", None)    # not reached
    with pytest.raises(ValueError, match="smoother"):
        hierarchy(poisson(8), smoother="gauss_seidel")


# ---------------------------------------------------------------------- #
# A fixed map
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("build", list(BUILDERS.values()), ids=list(BUILDERS))
@pytest.mark.parametrize("name", ["jump", "q5-3d"])
def test_cycle_is_bitwise_repeatable(name, build):
    A = MATRICES[name]()
    H = build(A)
    b = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(1))
    first = H(b)
    for _ in range(5):
        assert torch.equal(H(b.clone()), first)
    X = torch.randn(A.shape[0], 3, dtype=DT, generator=torch.Generator().manual_seed(2))
    assert torch.equal(H(X), H(X.clone()))


def test_block_of_vectors_matches_columns():
    A = jump(16)
    H = two_level(A)
    X = torch.randn(A.shape[0], 4, dtype=DT, generator=torch.Generator().manual_seed(3))
    Y = H(X)
    assert Y.shape == X.shape
    for j in range(X.shape[1]):
        assert torch.allclose(Y[:, j], H(X[:, j]), rtol=1e-13, atol=1e-13 * float(Y.abs().max()))
    with pytest.raises(ValueError):
        H(torch.zeros(A.shape[0] + 1, dtype=DT))


@pytest.mark.parametrize("build", list(BUILDERS.values()), ids=list(BUILDERS))
@pytest.mark.parametrize("name", ["jump", "q6-2d"])
def test_pcg_runs_repeat_exactly(name, build):
    """Identical PCG runs give the same iterations and bitwise the same solution."""
    A = MATRICES[name]()
    val, row, col, shape = coo(A)
    M = CachedSparseMatrix(val, row, col, shape)
    H = build(A)
    b = torch.randn(shape[0], dtype=DT, generator=torch.Generator().manual_seed(4))
    runs = [pcg_solve_optimized(M, b, atol=0.0, rtol=1e-10, maxiter=2000, preconditioner=H)
            for _ in range(3)]
    assert all(r.converged for r in runs)
    assert len({r.num_iters for r in runs}) == 1
    assert all(torch.equal(r.x, runs[0].x) for r in runs[1:])


@needs_pyamg
def test_solve_with_amg_preconditioner_repeats_exactly():
    A = SparseTensor(*coo(jump(16)))
    b = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(5))
    xs = [solve(A, b, backend="pytorch", method="cg", preconditioner="amg", atol=0.0,
                rtol=1e-10, maxiter=500) for _ in range(2)]
    assert torch.equal(xs[0], xs[1])


@needs_pyamg
def test_cg_with_amg_preconditioner_and_several_right_hand_sides():
    """The batched CG of ``solve`` applies the preconditioner to an [n, k]
    block, which the cycle of 0.4.2 rejected with a ValueError."""
    A = SparseTensor(*coo(poisson(16)))
    B = torch.randn(A.shape[0], 3, dtype=DT, generator=torch.Generator().manual_seed(6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = solve(A, B, backend="pytorch", method="cg", preconditioner="amg", atol=0.0,
                  rtol=1e-10, maxiter=500)
    assert float((B - A @ X).norm() / B.norm()) < 1e-8


# ---------------------------------------------------------------------- #
# The coarsest level
# ---------------------------------------------------------------------- #
@needs_pyamg
def test_singular_coarsest_level_gets_a_pseudo_inverse():
    """Neumann Laplacian: the coarsest matrix has the constants in its kernel.
    The cycle stays symmetric positive definite and finite, and CG converges
    on a consistent right-hand side."""
    A = neumann(16)
    H = hierarchy(A)
    B = full_basis(H, A.shape[0])
    assert bool(torch.isfinite(B).all())
    assert float((B - B.T).abs().max()) <= 1e-12 * float(B.abs().max())
    ev = torch.linalg.eigvalsh((B + B.T) / 2)
    assert float(ev.min()) > 0 and float(ev.max()) < 1e6
    val, row, col, shape = coo(A)
    b = torch.randn(shape[0], dtype=DT, generator=torch.Generator().manual_seed(7))
    b -= b.mean()
    r = pcg_solve_optimized(CachedSparseMatrix(val, row, col, shape), b, atol=0.0, rtol=1e-10,
                            maxiter=500, preconditioner=H)
    assert r.converged


def test_large_coarsest_level_is_factored_sparse(monkeypatch):
    """Above DENSE_COARSE_MAX rows the coarsest level is factored by SuperLU;
    the cycle equals the one with the dense inverse to round-off."""
    A = poisson(16)
    dense = two_level(A)
    monkeypatch.setattr(pyamg_backend, "DENSE_COARSE_MAX", 8)
    sparse = two_level(A)
    coarsest = sparse.levels[-1]
    assert coarsest.A.shape[0] > 8
    assert coarsest.A_dense_inv is None and coarsest.coarse_lu is not None
    X = torch.randn(A.shape[0], 2, dtype=DT, generator=torch.Generator().manual_seed(8))
    Y = sparse(X)
    assert float((Y - dense(X)).abs().max()) <= 1e-12 * float(Y.abs().max())
    assert torch.equal(sparse(X[:, 0]), sparse(X[:, 0].clone()))


def test_large_singular_coarsest_level_falls_back_to_the_pseudo_inverse(monkeypatch):
    """A singular coarsest level above DENSE_COARSE_MAX rows (the aggregates of
    a Neumann Laplacian keep the constants in the kernel): the dense
    pseudo-inverse after all, with a warning."""
    monkeypatch.setattr(pyamg_backend, "DENSE_COARSE_MAX", 8)
    with pytest.warns(UserWarning, match="pseudo-inverse"):
        H = two_level(neumann(16))
    assert H.levels[-1].A_dense_inv is not None
    B = full_basis(H, 256)
    assert bool(torch.isfinite(B).all())
    assert float((B - B.T).abs().max()) <= 1e-12 * float(B.abs().max())


def test_coarse_inverse():
    """Cholesky for a symmetric positive definite matrix, the pseudo-inverse
    for a singular symmetric one, LU for a nonsymmetric one; a fixed map."""
    G = torch.randn(6, 6, dtype=DT, generator=torch.Generator().manual_seed(10))
    S = G @ G.T + 6 * torch.eye(6, dtype=DT)
    Si = pyamg_backend._coarse_inverse(S)
    assert torch.equal(Si, Si.T)
    assert torch.allclose(Si @ S, torch.eye(6, dtype=DT), atol=1e-13)
    assert torch.equal(pyamg_backend._coarse_inverse(S.clone()), Si)
    M = torch.tensor([[4.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]], dtype=DT)
    assert torch.allclose(pyamg_backend._coarse_inverse(M) @ M, torch.eye(3, dtype=DT),
                          atol=1e-14)
    Z = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=DT)          # singular, symmetric
    assert torch.allclose(pyamg_backend._coarse_inverse(Z), torch.linalg.pinv(Z), atol=1e-14)
    assert torch.equal(pyamg_backend._coarse_inverse(torch.zeros(3, 3, dtype=DT)),
                       torch.zeros(3, 3, dtype=DT))
    with pytest.raises(ValueError, match="not finite"):
        pyamg_backend._coarse_inverse(torch.full((2, 2), float("nan"), dtype=DT))


# ---------------------------------------------------------------------- #
# On a GPU
# ---------------------------------------------------------------------- #
@needs_pyamg
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cycle_on_cuda_matches_cpu_and_repeats():
    """On CUDA the cycle is the same map as on the CPU. cuSPARSE's sparse
    products are not bitwise reproducible, so two applications agree to
    round-off rather than bitwise."""
    A = lagrange(2, 5, 3)
    val, row, col, shape = coo(A)
    Hc = PyAMGHierarchy.from_coo(val.cuda(), row.cuda(), col.cuda(), shape)
    H = hierarchy(A)
    b = torch.randn(shape[0], dtype=DT, generator=torch.Generator().manual_seed(9))
    y = Hc(b.cuda())
    assert y.device.type == "cuda"
    scale = float(y.abs().max())
    assert float((Hc(b.cuda()) - y).abs().max()) <= 1e-14 * scale
    assert float((y.cpu() - H(b)).abs().max()) <= 1e-12 * scale
    Y = Hc(torch.stack([b, -b], dim=1).cuda())
    assert float((Y[:, 0] + Y[:, 1]).abs().max()) <= 1e-14 * scale
