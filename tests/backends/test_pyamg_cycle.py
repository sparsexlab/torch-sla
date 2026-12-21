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


def jump(n, contrast=1e6, neumann=False):
    """-div(k grad u), 5-point cell-centred, k = contrast on a 4 x 4 checkerboard,
    with Dirichlet conditions or pure Neumann ones (singular: the constants)."""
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
    for b in () if neumann else (lin[0, :], lin[-1, :], lin[:, 0], lin[:, -1]):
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


def two_level(A, size=4, aggregates=None, **kw):
    """A two-level hierarchy without PyAMG: piecewise constant interpolation
    ``P`` on aggregates of ``size`` consecutive unknowns (or the aggregate of
    every unknown given), ``R = P^T``, ``A_c = P^T A P``."""
    n = A.shape[0]
    agg = np.arange(n) // size if aggregates is None else np.asarray(aggregates)
    P = sp.csr_matrix((np.ones(n), (np.arange(n), agg)), shape=(n, int(agg.max()) + 1))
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


def spectrum_on_range(A, B):
    """The nonzero eigenvalues of ``B A`` for ``A`` with the constants as its
    kernel: those of ``L^T Q^T B Q L``, ``Q`` an orthonormal basis of the
    complement of the constants and ``Q^T A Q = L L^T``."""
    n = A.shape[0]
    Q = torch.linalg.qr(torch.cat([torch.ones(n, 1, dtype=DT), torch.eye(n, dtype=DT)[:, :-1]],
                                  dim=1))[0][:, 1:]
    L = torch.linalg.cholesky(Q.T @ torch.from_numpy(A.toarray()) @ Q)
    return torch.linalg.eigvalsh(L.T @ (Q.T @ ((B + B.T) / 2) @ Q) @ L)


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
                                 {"omega": float("nan")}, {"omega": "1"}, {"omega": True},
                                 {"num_pre_smooth": -1}, {"num_post_smooth": -1},
                                 {"num_pre_smooth": 1.5}, {"num_post_smooth": True}])
def test_invalid_smoother_options_raise(bad):
    """Also on the hierarchy itself: a negative sweep count ran no sweep."""
    with pytest.raises(ValueError):
        two_level(poisson(8), **bad)
    with pytest.raises(ValueError):
        PyAMGHierarchy(**bad)


def test_zero_sweeps_are_allowed():
    H = two_level(poisson(8), num_pre_smooth=0, num_post_smooth=0)
    b = torch.ones(64, dtype=DT)
    coarse = H.levels[0].P @ (H.levels[1].A_dense_inv @ (H.levels[0].R @ b))
    assert torch.allclose(H(b), coarse, rtol=1e-14, atol=0)


@needs_pyamg
@pytest.mark.parametrize("bad", [{"smoother": "gauss_seidel"}, {"num_pre_smooth": -1}])
def test_invalid_smoother_options_raise_before_the_pyamg_setup(monkeypatch, bad):
    import pyamg
    monkeypatch.setattr(pyamg, "ruge_stuben_solver", None)    # not reached
    with pytest.raises(ValueError, match="smoother|non-negative"):
        hierarchy(poisson(8), **bad)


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
    with pytest.warns(UserWarning, match="singular or nearly so"):
        H = two_level(neumann(16))
    assert H.levels[-1].A_dense_inv is not None
    B = full_basis(H, 256)
    assert bool(torch.isfinite(B).all())
    assert float((B - B.T).abs().max()) <= 1e-12 * float(B.abs().max())


def tiles(n, t):
    """The aggregate of every cell of an ``n x n`` grid: ``t x t`` tiles."""
    i, j = np.indices((n, n))
    return ((i // t) * (n // t) + j // t).ravel()


NEUMANN_JUMP = {"two-level": lambda A: two_level(A, aggregates=tiles(12, 3)),
                "pyamg": pytest.param(hierarchy, marks=needs_pyamg)}


@pytest.mark.parametrize("build", list(NEUMANN_JUMP.values()), ids=list(NEUMANN_JUMP))
def test_round_off_kernel_of_the_coarsest_level_is_dropped_whatever_its_sign(build):
    """Pure Neumann conditions and a coefficient 10^6 on a checkerboard: the
    Galerkin products cancel entries of 10^6 into a coarsest matrix with
    entries of order 1, whose zero eigenvalue (the constants) comes out at the
    round-off of the cancelled entries -- negative here, -8e-11 on the tiles
    and -3.5e-10 with PyAMG's Ruge-Stuben hierarchy, far above ``n eps`` of
    the coarsest matrix itself. Its inverse made the cycle indefinite (an
    eigenvalue of about -1e11) and PCG stalled. The round-off floor of the
    Galerkin products drops it: the cycle is positive definite, the spectrum
    of ``B A`` on the range of ``A`` lies in ``(0, 1]``, and PCG converges."""
    A = jump(12, neumann=True)
    H = build(A)
    w = torch.linalg.eigvalsh(H.levels[-1].A.to_dense())
    assert abs(float(w[0])) <= 1e-8 * float(w[-1])               # numerically singular
    if build is NEUMANN_JUMP["two-level"]:
        assert float(w[0]) < -len(w) * torch.finfo(DT).eps * float(w.abs().max())
    B = full_basis(H, A.shape[0])
    assert float((B - B.T).abs().max()) <= 1e-12 * float(B.abs().max())
    assert float(torch.linalg.eigvalsh((B + B.T) / 2).min()) > 0
    ev = spectrum_on_range(A, B)
    assert float(ev.min()) > 0 and float(ev.max()) <= 1 + 1e-8
    val, row, col, shape = coo(A)
    b = torch.randn(shape[0], dtype=DT, generator=torch.Generator().manual_seed(11))
    b -= b.mean()
    r = pcg_solve_optimized(CachedSparseMatrix(val, row, col, shape), b, atol=0.0, rtol=1e-8,
                            maxiter=200, preconditioner=H)
    assert r.converged


def test_indefinite_coarsest_level_is_inverted_with_a_warning():
    """An indefinite problem (the Laplacian shifted past its three smallest
    eigenvalues) has an indefinite coarsest matrix. It is inverted -- the exact
    coarse solve, with which GMRES and BiCGStab converge as with torch-sla
    0.4.2 -- not raised on, with a warning that the cycle is not positive
    definite."""
    L = poisson(16)
    ev = np.linalg.eigvalsh(L.toarray())
    A = (L - (ev[2] + ev[3]) / 2 * sp.eye(L.shape[0])).tocsr()
    with pytest.warns(UserWarning, match="indefinite"):
        H = two_level(A)
    Ac = H.levels[-1].A.to_dense()
    assert float(torch.linalg.eigvalsh(Ac)[0]) < 0
    assert torch.allclose(H.levels[-1].A_dense_inv @ Ac, torch.eye(Ac.shape[0], dtype=DT),
                          rtol=0, atol=1e-12)


def islands(n, t):
    """Aggregates of the ``n x n`` grid of :func:`jump`: the islands of the
    large coefficient in the left half one aggregate each, those in the right
    half ``t x t`` tiles, the rest one aggregate per checkerboard block."""
    b = n // 4
    i, j = np.indices((n, n))
    split = (((i // b) + (j // b)) % 2 == 1) & (j >= n // 2)
    agg = np.where(split, (i // t) * (n // t) + j // t + 16, (i // b) * 4 + j // b)
    return np.unique(agg.ravel(), return_inverse=True)[1]


GENUINE = {"two-level": lambda A: two_level(A, aggregates=islands(24, 2)),
           "pyamg": pytest.param(hierarchy, marks=needs_pyamg)}


@pytest.mark.parametrize("neumann", [False, True], ids=["dirichlet", "neumann"])
@pytest.mark.parametrize("build", list(GENUINE.values()), ids=list(GENUINE))
def test_small_genuine_eigenvalues_of_the_coarsest_level_are_kept(build, neumann):
    """A coefficient of 10^8 on a checkerboard. Where an island of it is one
    coarse unknown, the Galerkin product cancels its entries of 10^8 into
    entries of order 1, and the round-off bound of the whole scaled coarsest
    matrix is large (5e-6 on the two levels); where an island has several
    coarse unknowns, its modes have scaled eigenvalues of 1e-9 to 1e-8,
    genuine and far above the round-off of their own eigenvectors (about
    1e-13). Judged by the bound, they were dropped (two levels: one with
    Dirichlet conditions, three besides the kernel with pure Neumann ones;
    PyAMG's hierarchy of the Neumann problem: seven), and the spectrum of
    ``B A`` reached down to 1e-9. Every eigenvalue is judged by the round-off
    of its own eigenvector: only the round-off kernel (scaled eigenvalues of
    1e-16) is dropped."""
    A = jump(24, 1e8, neumann=neumann)
    H = build(A)
    Ac, G = H.levels[-1].A.to_dense(), H.levels[-1].A_dense_inv
    r = torch.diagonal(Ac).abs().sqrt()
    w = torch.linalg.eigvalsh(Ac / r[:, None] / r[None, :])
    kept = r[:, None] * (G @ Ac) / r[None, :]        # S^+ S, the projection on what is kept
    assert round(float(torch.trace(kept))) == int((w.abs() > 1e-12).sum())
    assert int((w.abs() < 1e-7).sum()) > int((w.abs() < 1e-12).sum())  # small genuine ones
    B = full_basis(H, A.shape[0])
    ev = spectrum_on_range(A, B) if neumann else spectrum_of_BA(A, B)
    # (1 to the round-off of this spectrum, through a factor of entries 10^4)
    assert float(ev.min()) > 1e-3 and float(ev.max()) <= 1 + 1e-5


@needs_pyamg
def test_gmres_with_amg_preconditioner_on_an_indefinite_matrix():
    L = poisson(32)
    ev = np.linalg.eigvalsh(L.toarray())
    A = SparseTensor(*coo((L - (ev[2] + ev[3]) / 2 * sp.eye(L.shape[0])).tocsr()))
    b = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(12))
    with pytest.warns(UserWarning, match="indefinite"):
        x = solve(A, b, backend="pytorch", method="gmres", preconditioner="amg", atol=0.0,
                  rtol=1e-8, maxiter=500)
    assert float((b - A @ x).norm() / b.norm()) < 1e-7


def test_diagonal_contrast_is_not_singularity(monkeypatch):
    """The singularity tests compared unscaled pivots or eigenvalues with
    ``n eps``: ``diag(10^15, 1, ..., 1)`` was taken for singular, the rows of
    the 1s zeroed in the inverse, and above DENSE_COARSE_MAX rows SuperLU's
    factorization replaced by a dense pseudo-inverse. The test is made on the
    matrix scaled by its diagonal."""
    d = np.r_[1e15, np.ones(49)]
    inverse = pyamg_backend._coarse_inverse(torch.diag(torch.from_numpy(d)))
    assert torch.allclose(torch.diagonal(inverse), torch.from_numpy(1 / d), rtol=1e-14, atol=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        H = two_level(sp.diags(d).tocsr(), size=1)
        monkeypatch.setattr(pyamg_backend, "DENSE_COARSE_MAX", 10)
        dense_inv, lu = pyamg_backend._coarse_operator(sp.diags(d).tocsr(), dtype=DT,
                                                       device=torch.device("cpu"))
    assert not [w for w in caught if "singular" in str(w.message)]
    assert torch.allclose(torch.diagonal(H.levels[-1].A_dense_inv), torch.from_numpy(1 / d),
                          rtol=1e-14, atol=0)
    assert dense_inv is None and lu is not None
    assert np.allclose(lu.solve(np.ones(50)), 1 / d, rtol=1e-14, atol=0)
    # A two-level cycle of the Laplacian scaled by 10^7 on half of the unknowns:
    # the coarsest matrix has diagonal entries from 10 to 10^15.
    s = np.where(np.arange(256) < 128, 1e7, 1.0)
    A = (sp.diags(s) @ poisson(16) @ sp.diags(s)).tocsr()
    monkeypatch.setattr(pyamg_backend, "DENSE_COARSE_MAX", 4096)
    H = two_level(A)
    Ac, Ai = H.levels[-1].A.to_dense(), H.levels[-1].A_dense_inv
    r = torch.diagonal(Ac).sqrt()
    # D^{1/2} (A_c^{-1} A_c) D^{-1/2} = S^{-1} S: the identity to round-off
    assert torch.allclose(r[:, None] * (Ai @ Ac) / r[None, :], torch.eye(64, dtype=DT),
                          rtol=0, atol=1e-12)
    B = full_basis(H, 256)
    assert float((B - B.T).abs().max()) <= 1e-12 * float(B.abs().max())
    assert float(spectrum_of_BA(A, B).min()) > 0


def test_coarse_inverse():
    """Cholesky for a symmetric positive definite matrix, a symmetric
    generalized inverse for a singular symmetric one, LU for a nonsymmetric
    one; a fixed map."""
    G = torch.randn(6, 6, dtype=DT, generator=torch.Generator().manual_seed(10))
    S = G @ G.T + 6 * torch.eye(6, dtype=DT)
    Si = pyamg_backend._coarse_inverse(S)
    assert torch.equal(Si, Si.T)
    assert torch.allclose(Si @ S, torch.eye(6, dtype=DT), atol=1e-13)
    assert torch.equal(pyamg_backend._coarse_inverse(S.clone()), Si)
    M = torch.tensor([[4.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]], dtype=DT)
    assert torch.allclose(pyamg_backend._coarse_inverse(M) @ M, torch.eye(3, dtype=DT),
                          atol=1e-14)
    # Singular: the inverse of the scaled matrix on the complement of its
    # kernel, a symmetric reflexive generalized inverse G (Z G Z = Z, G Z G =
    # G), which makes the coarse-grid correction the same projection as the
    # Moore-Penrose pseudo-inverse would.
    Z = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=DT)
    Zi = pyamg_backend._coarse_inverse(Z)
    assert torch.equal(Zi, Zi.T)
    assert torch.allclose(Z @ Zi @ Z, Z, atol=1e-14)
    assert torch.allclose(Zi @ Z @ Zi, Zi, atol=1e-14)
    N = torch.tensor([[1.0, 2.0], [0.5, 1.0]], dtype=DT)          # singular, nonsymmetric
    Ni = pyamg_backend._coarse_inverse(N)
    assert torch.allclose(N @ Ni @ N, N, atol=1e-14)
    assert torch.allclose(Ni @ N @ Ni, Ni, atol=1e-14)
    assert torch.equal(pyamg_backend._coarse_inverse(torch.zeros(3, 3, dtype=DT)),
                       torch.zeros(3, 3, dtype=DT))
    with pytest.raises(ValueError, match="not finite"):
        pyamg_backend._coarse_inverse(torch.full((2, 2), float("nan"), dtype=DT))
    with pytest.warns(UserWarning, match="indefinite"):
        Ii = pyamg_backend._coarse_inverse(torch.tensor([[2.0, 1.0], [1.0, -3.0]], dtype=DT))
    assert torch.allclose(Ii @ torch.tensor([[2.0, 1.0], [1.0, -3.0]], dtype=DT),
                          torch.eye(2, dtype=DT), atol=1e-15)


# ---------------------------------------------------------------------- #
# Complex matrices
# ---------------------------------------------------------------------- #
CT = torch.complex128


def test_point_jacobi_keeps_the_complex_diagonal():
    """A complex matrix that is not Hermitian (a shifted Laplacian): point
    Jacobi divides by its complex diagonal; the imaginary part was dropped."""
    A = (poisson(8) + 1j * sp.eye(64)).tocsr()
    H = two_level(A, smoother="jacobi", dtype=CT)
    assert H.levels[0].D_inv.dtype == CT
    assert torch.allclose(H.levels[0].D_inv, torch.full((64,), 1 / (4 + 1j), dtype=CT),
                          rtol=1e-15, atol=0)


def test_ruge_stuben_refuses_complex_matrices():
    """PyAMG's Ruge-Stuben coarsening is real only (it failed inside PyAMG's
    C++ code); the refusal comes first, with or without PyAMG."""
    A = (poisson(8) + 1j * sp.eye(64)).tocsr()
    with pytest.raises(TypeError, match="real matrices only"):
        PyAMGHierarchy.from_scipy_csr(A, method="ruge_stuben")


def test_complex_matrix_keeps_its_dtype():
    """``from_scipy_csr`` builds the levels of a complex matrix in complex128
    by default (float64 before, without the imaginary part) and refuses a real
    dtype for it, before PyAMG's setup."""
    A = (poisson(8) + 1j * sp.eye(64)).tocsr()
    for dtype in (torch.float64, torch.float32):
        with pytest.raises(TypeError, match="imaginary part"):
            PyAMGHierarchy.from_scipy_csr(A, method="smoothed_aggregation", dtype=dtype)
    if is_pyamg_available():
        H = PyAMGHierarchy.from_scipy_csr(A, method="smoothed_aggregation")
        assert H.dtype == CT and all(level.A.dtype == CT for level in H.levels)
        assert PyAMGHierarchy.from_scipy_csr(poisson(8)).dtype == torch.float64


def hermitian(n):
    """A Hermitian positive definite matrix: the Laplacian plus an imaginary
    antisymmetric part."""
    K = sp.diags([np.ones(n * n - 1)], [1])
    return (poisson(n) + 0.5j * (K - K.T)).tocsr()


@needs_pyamg
def test_hermitian_positive_definite_complex_matrix():
    """Smoothed aggregation with l1-Jacobi: a Hermitian positive definite cycle."""
    A = hermitian(8)
    c = A.tocoo()
    val = torch.from_numpy(c.data.astype(np.complex128))
    row, col = torch.from_numpy(c.row.astype(np.int64)), torch.from_numpy(c.col.astype(np.int64))
    H = PyAMGHierarchy.from_coo(val, row, col, A.shape, method="smoothed_aggregation")
    B = H(torch.eye(64, dtype=CT))
    assert float((B - B.mH).abs().max()) <= 1e-12 * float(B.abs().max())
    L = torch.linalg.cholesky(torch.from_numpy(A.toarray()))
    ev = torch.linalg.eigvalsh(L.mH @ ((B + B.mH) / 2) @ L)
    assert float(ev.min()) > 0 and float(ev.max()) <= 1 + 1e-8
    # a lazy conjugate view (the values of A^H) is resolved, not refused by .numpy()
    Hc = PyAMGHierarchy.from_coo(val.conj(), row, col, A.shape, method="smoothed_aggregation")
    Hr = PyAMGHierarchy.from_coo(val.conj().resolve_conj(), row, col, A.shape,
                                 method="smoothed_aggregation")
    b = torch.randn(64, dtype=CT, generator=torch.Generator().manual_seed(13))
    assert torch.equal(Hc(b), Hr(b))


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
