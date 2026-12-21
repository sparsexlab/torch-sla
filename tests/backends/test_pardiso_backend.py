"""Tests for the PARDISO Cholesky backend (``backend="pardiso"``).

Two layers, as for the STRUMPACK backend:

1. **Integration, against a SciPy stand-in** -- runs everywhere. The stand-in
   replaces :class:`torch_sla.backends.pardiso_backend.PardisoCholesky` (the
   only class that calls MKL): it rebuilds the matrix from the upper triangle it
   is given and factorises it densely, so the torch-sla side -- the triangle and
   the checks handed to PARDISO, dispatch, gradients, factor reuse, the
   fallback -- is exercised without MKL.

2. **The real oneMKL PARDISO** -- the same tests (and a few of its own), skipped
   unless MKL's ``mkl_rt`` library can be loaded.
"""
from __future__ import annotations

import gc
import warnings

import numpy as np
import pytest
import torch

import torch_sla
from torch_sla import PardisoError, SparseFactorization, SparseTensor, SolverFallbackWarning
from torch_sla import factorization as _factorization
from torch_sla import linear_solve as _linear_solve
from torch_sla.backends import pardiso_backend as _pd
from torch_sla.backends import is_pardiso_available
from torch_sla.linear_solve import spsolve

MKL = is_pardiso_available()


class _StandIn:
    """``PardisoCholesky`` without MKL: dense Cholesky of the matrix rebuilt from
    the upper triangle (so only what PARDISO would read is used)."""

    created = 0

    def __init__(self, indptr, indices, data, n):
        _StandIn.created += 1
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        assert self.indptr.dtype == np.int64 and self.indices.dtype == np.int64
        self.dtype = np.asarray(data).dtype
        self.n = n
        self.freed = False
        self._factor(data)

    def _factor(self, data):
        import scipy.sparse as sp
        U = sp.csr_matrix((data, self.indices, self.indptr), shape=(self.n, self.n)).toarray()
        assert not np.tril(U, -1).any(), "PARDISO is handed the upper triangle only"
        A = np.triu(U) + np.triu(U, 1).conj().T
        try:
            self.L = np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            self.free()
            raise PardisoError("stand-in: not positive definite", -4, "factorization") from None

    @property
    def factor_nnz(self):
        return int(np.count_nonzero(self.L))

    @property
    def memory_bytes(self):
        return int(self.L.nbytes)

    def refactor(self, data):
        if self.freed:
            raise RuntimeError("the PARDISO factors were released")
        self._factor(np.asarray(data, dtype=self.dtype))

    def solve(self, B):
        if self.freed:
            raise RuntimeError("the PARDISO factors were released")
        import scipy.linalg as sla
        X = sla.cho_solve((self.L, True), np.asarray(B, dtype=self.dtype).T)
        return np.ascontiguousarray(X.T)

    def free(self):
        self.freed = True
        self.L = None


@pytest.fixture(params=["stand-in", "mkl"])
def engine(request, monkeypatch):
    if request.param == "stand-in":
        monkeypatch.setattr(_pd, "PardisoCholesky", _StandIn)
        monkeypatch.setattr(_factorization, "is_pardiso_available", lambda: True)
        monkeypatch.setattr(_linear_solve, "is_pardiso_available", lambda: True)
    elif not MKL:
        pytest.skip("Intel oneMKL (mkl_rt) is not installed")
    return request.param


# --------------------------------------------------------------------------- #
# Matrices
# --------------------------------------------------------------------------- #
def _graph(m, shift=0.5, complex_=False, seed=0):
    """COO of a weighted (complex: magnetic) graph Laplacian of an m x m grid plus
    ``shift * I``: symmetric / Hermitian, positive definite for ``shift > 0``,
    indefinite for ``-1 < shift < 0`` (with a positive diagonal)."""
    n = m * m
    idx = torch.arange(n).reshape(m, m)
    i = torch.cat([idx[:, :-1].reshape(-1), idx[:-1, :].reshape(-1)])
    j = torch.cat([idx[:, 1:].reshape(-1), idx[1:, :].reshape(-1)])
    g = torch.Generator().manual_seed(seed)
    w = 1.0 + torch.rand(i.numel(), generator=g, dtype=torch.float64)
    off = -w
    if complex_:
        off = torch.polar(w, 2 * torch.pi * torch.rand(i.numel(), generator=g, dtype=torch.float64))
        off = -off
    deg = torch.zeros(n, dtype=torch.float64).index_add_(0, i, w).index_add_(0, j, w)
    diag = (deg + shift).to(off.dtype)
    row = torch.cat([torch.arange(n), i, j])
    col = torch.cat([torch.arange(n), j, i])
    val = torch.cat([diag, off, off.conj()])
    return val, row, col, (n, n)


def _rhs(n, dtype, k=None, seed=1):
    g = torch.Generator().manual_seed(seed)
    shape = (n,) if k is None else (n, k)
    b = torch.rand(*shape, generator=g, dtype=torch.float64) - 0.3
    if dtype.is_complex:
        b = torch.complex(b, torch.rand(*shape, generator=g, dtype=torch.float64) - 0.6)
    return b.to(dtype)


def _reference(val, row, col, shape, b):
    """x by SciPy's SuperLU, in double precision."""
    wide = torch.complex128 if val.is_complex() else torch.float64
    return spsolve(val.to(wide), row, col, shape, b.to(wide), backend="scipy")


def _rel(x, ref):
    return float((x.to(ref.dtype) - ref).abs().max() / ref.abs().max())


TOL = {torch.float64: 1e-12, torch.complex128: 1e-12, torch.float32: 1e-4, torch.complex64: 1e-4}


# --------------------------------------------------------------------------- #
# Solves
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.complex128, torch.complex64])
@pytest.mark.parametrize("k", [None, 3])
def test_spsolve_matches_superlu(engine, dtype, k):
    val, row, col, shape = _graph(7, complex_=dtype.is_complex)
    val = val.to(dtype)
    b = _rhs(shape[0], dtype, k)
    info = {}
    x = spsolve(val, row, col, shape, b, backend="pardiso", info=info)
    assert x.shape == b.shape and x.dtype == dtype
    assert _rel(x, _reference(val, row, col, shape, b)) < TOL[dtype]
    assert info["backend"] == "pardiso" and info["method"] == "cholesky" and not info["fallback"]


def test_sparse_tensor_solve_and_combined_names(engine):
    val, row, col, shape = _graph(6)
    A = SparseTensor(val, row, col, shape)
    b = _rhs(shape[0], torch.float64)
    ref = _reference(val, row, col, shape, b)
    assert _rel(A.solve(b, backend="pardiso"), ref) < 1e-12
    assert _rel(A.solve(b, method="pardiso_cholesky"), ref) < 1e-12
    assert _rel(spsolve(val, row, col, shape, b, method="pardiso"), ref) < 1e-12


def test_duplicates_and_one_sided_explicit_zeros(engine):
    val, row, col, shape = _graph(5)
    # every entry split in two halves, plus an explicit zero below the diagonal only
    val2 = torch.cat([val / 2, val / 2, torch.zeros(1, dtype=val.dtype)])
    row2 = torch.cat([row, row, torch.tensor([shape[0] - 1])])
    col2 = torch.cat([col, col, torch.tensor([0])])
    b = _rhs(shape[0], torch.float64)
    x = spsolve(val2, row2, col2, shape, b, backend="pardiso")
    assert _rel(x, _reference(val, row, col, shape, b)) < 1e-12


def test_real_matrix_complex_rhs_and_batched(engine):
    val, row, col, shape = _graph(5)
    n = shape[0]
    with SparseTensor(val, row, col, shape).factorize(backend="pardiso") as fac:
        bc = _rhs(n, torch.complex128)
        xc = fac.solve(bc)
        ref = _reference(val.to(torch.complex128), row, col, shape, bc)
        assert xc.dtype == torch.complex128 and _rel(xc, ref) < 1e-12
        B = _rhs(n, torch.float64, 4).t().reshape(2, 2, n)
        X = fac.solve(B, batched=True)
        assert X.shape == B.shape
        for idx in [(0, 0), (1, 1)]:
            assert _rel(X[idx], _reference(val, row, col, shape, B[idx])) < 1e-12


# --------------------------------------------------------------------------- #
# Gradients
# --------------------------------------------------------------------------- #
def _class_map(n, complex_, seed=0):
    """A differentiable map P -> values of an SPD / HPD matrix on a fixed pattern:
    A(P) = P + P^H + (n + 1) I (positive definite by Gershgorin for |P_ij| < 1/2)."""
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(n, n, generator=g) < 0.4
    mask = mask | mask.t() | torch.eye(n, dtype=torch.bool)
    idx = mask.nonzero()
    row, col = idx[:, 0], idx[:, 1]
    P = torch.rand(n, n, generator=g, dtype=torch.float64) - 0.5
    if complex_:
        P = torch.complex(P, torch.rand(n, n, generator=g, dtype=torch.float64) - 0.5)
    eye = torch.eye(n, dtype=P.dtype)

    def values(P):
        return (P + P.conj().t() + (n + 1) * eye)[row, col]

    return P, values, row, col


@pytest.mark.parametrize("complex_", [False, True])
def test_gradcheck_along_the_class(engine, complex_):
    n = 6
    P, values, row, col = _class_map(n, complex_)
    P = P.requires_grad_(True)
    b = _rhs(n, P.dtype, 2).requires_grad_(True)

    def f(P, b):
        return spsolve(values(P), row, col, (n, n), b, backend="pardiso")

    assert torch.autograd.gradcheck(f, (P, b), eps=1e-6, atol=1e-7)


@pytest.mark.parametrize("complex_", [False, True])
def test_gradients_match_superlu(engine, complex_):
    val, row, col, shape = _graph(6, complex_=complex_)
    b = _rhs(shape[0], val.dtype, 2)
    w = _rhs(shape[0], val.dtype, 2, seed=5)
    grads = {}
    for backend in ("pardiso", "scipy"):
        v = val.clone().requires_grad_(True)
        bb = b.clone().requires_grad_(True)
        x = spsolve(v, row, col, shape, bb, backend=backend)
        (x * w.conj()).real.sum().backward()
        grads[backend] = (v.grad, bb.grad)
    for g_pardiso, g_scipy in zip(grads["pardiso"], grads["scipy"]):
        assert _rel(g_pardiso, g_scipy) < 1e-11


def test_factorization_reuse_adjoint_refactor_free(engine):
    val, row, col, shape = _graph(6)
    n = shape[0]
    A = SparseTensor(val, row, col, shape)
    fac = A.factorize(backend="pardiso")
    assert fac.backend == "pardiso" and fac.matrix_type == "spd" and fac.generation == 1
    created = _StandIn.created
    b = _rhs(n, torch.float64)
    x1 = fac.solve(b)
    x2 = fac.solve(b, adjoint=True)          # A^H = A
    assert torch.allclose(x1, x2, rtol=0, atol=1e-14)
    assert _rel(x1, _reference(val, row, col, shape, b)) < 1e-12
    info = fac.info()
    assert info["factor_nnz"] > 0 and info["memory_bytes"] > 0 and info["nnz"] == val.numel()
    if engine == "stand-in":
        assert _StandIn.created == created     # solves reuse the factors
    # new values of the same pattern: the numerical factorization only
    val2 = val * 2.0
    fac.refactor(val2)
    assert fac.generation == 2
    if engine == "stand-in":
        assert _StandIn.created == created
    assert _rel(fac.solve(b), _reference(val2, row, col, shape, b)) < 1e-12
    fac.free()
    assert fac.freed
    with pytest.raises(RuntimeError):
        fac.solve(b)


def test_gradient_through_a_dropped_factorization(engine):
    """spsolve keeps the factors for the backward pass and releases them after it."""
    val, row, col, shape = _graph(5)
    v = val.clone().requires_grad_(True)
    x = spsolve(v, row, col, shape, _rhs(shape[0], torch.float64), backend="pardiso")
    x.sum().backward()
    assert v.grad is not None and torch.isfinite(v.grad).all()
    del x
    gc.collect()


def test_residual_check(engine):
    val, row, col, shape = _graph(5)
    b = _rhs(shape[0], torch.float64)
    info = {}
    spsolve(val, row, col, shape, b, backend="pardiso", check_residual=1e-10, info=info)
    assert info["relative_residual"] < 1e-12


# --------------------------------------------------------------------------- #
# Matrices PARDISO's Cholesky must not take
# --------------------------------------------------------------------------- #
def test_indefinite_raises_or_falls_back(engine):
    val, row, col, shape = _graph(6, shift=-0.5)       # symmetric, indefinite, positive diagonal
    b = _rhs(shape[0], torch.float64)
    with pytest.raises(PardisoError) as err:
        spsolve(val, row, col, shape, b, backend="pardiso")
    assert err.value.error == -4 and err.value.phase == "factorization"
    assert "not positive definite" in str(err.value)
    with pytest.raises(PardisoError):
        SparseTensor(val, row, col, shape).factorize(backend="pardiso")
    info = {}
    with pytest.warns(SolverFallbackWarning, match="PARDISO raised PardisoError"):
        x = spsolve(val, row, col, shape, b, backend="pardiso", on_failure="fallback", info=info)
    assert info["backend"] == "scipy" and info["fallback"]
    assert _rel(x, _reference(val, row, col, shape, b)) < 1e-12


def test_non_positive_diagonal_is_caught_before_pardiso(engine):
    val, row, col, shape = _graph(4)
    val = val.clone()
    val[3] = -1.0                                      # a diagonal entry
    with pytest.raises(PardisoError, match=r"a\[3, 3\] = -1"):
        spsolve(val, row, col, shape, _rhs(shape[0], torch.float64), backend="pardiso")


def test_non_symmetric_matrix_is_refused(engine):
    val, row, col, shape = _graph(4)
    # a Dirichlet row imposed on the row only: the matrix is no longer symmetric
    keep = (row != 5) | (col == 5)
    val, row, col = val[keep].clone(), row[keep], col[keep]
    val[(row == 5) & (col == 5)] = 1.0
    with pytest.raises(ValueError, match="not symmetric"):
        spsolve(val, row, col, shape, _rhs(shape[0], torch.float64), backend="pardiso")


def test_complex_symmetric_is_not_hermitian(engine):
    val, row, col, shape = _graph(4, complex_=True)
    off = row != col
    val = torch.where(off, val.real.to(val.dtype) * (1 + 0.5j), val)   # A^T = A, A^H != A
    with pytest.raises(ValueError, match="not Hermitian"):
        SparseTensor(val, row, col, shape).factorize(backend="pardiso")


def test_matrix_types(engine):
    val, row, col, shape = _graph(4)
    A = SparseTensor(val, row, col, shape)
    for mt in ("general", "symmetric", "hermitian"):
        with pytest.raises(ValueError, match="Cholesky"):
            A.factorize(matrix_type=mt, backend="pardiso")
    with pytest.raises(ValueError, match="Cholesky"):
        A.solve(_rhs(shape[0], torch.float64), backend="pardiso", matrix_type="general")
    assert A.factorize(matrix_type="hpd", backend="pardiso").matrix_type == "hpd"
    Ac = SparseTensor(val.to(torch.complex128), row, col, shape)
    with pytest.raises(ValueError, match="hpd"):
        Ac.factorize(matrix_type="spd", backend="pardiso")
    assert Ac.factorize(backend="pardiso").matrix_type == "hpd"


# --------------------------------------------------------------------------- #
# Without MKL, and the registry
# --------------------------------------------------------------------------- #
def test_unavailable_backend_says_how_to_install(monkeypatch):
    monkeypatch.setattr(_pd, "_lib", None)
    monkeypatch.setattr(_pd, "_load_error", "Intel oneMKL's runtime library (mkl_rt) was not found")
    monkeypatch.setattr(_factorization, "is_pardiso_available", lambda: False)
    monkeypatch.setattr(_linear_solve, "is_pardiso_available", lambda: False)
    val, row, col, shape = _graph(3)
    b = _rhs(shape[0], torch.float64)
    with pytest.raises(RuntimeError, match="pip install mkl"):
        spsolve(val, row, col, shape, b, backend="pardiso")
    with pytest.raises(RuntimeError, match="pip install mkl"):
        SparseTensor(val, row, col, shape).factorize(backend="pardiso")


def test_registry_and_never_automatic():
    assert torch_sla.BACKEND_METHODS["pardiso"] == ["cholesky"]
    assert torch_sla.DEFAULT_METHODS["pardiso"] == "cholesky"
    assert torch_sla.select_backend(torch.device("cpu")) != "pardiso"
    assert ("pardiso" in torch_sla.get_available_backends()) == MKL
    val, row, col, shape = _graph(3)
    info = {}
    spsolve(val, row, col, shape, _rhs(shape[0], torch.float64), info=info)
    assert info["backend"] == "scipy"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_tensors_are_refused(engine):
    val, row, col, shape = _graph(3)
    b = _rhs(shape[0], torch.float64)
    with pytest.raises(ValueError, match="CPU"):
        spsolve(val.cuda(), row.cuda(), col.cuda(), shape, b.cuda(), backend="pardiso")
    with pytest.raises(ValueError, match="CPU"):
        SparseTensor(val, row, col, shape).cuda().factorize(backend="pardiso")


# --------------------------------------------------------------------------- #
# The real library only
# --------------------------------------------------------------------------- #
needs_mkl = pytest.mark.skipif(not MKL, reason="Intel oneMKL (mkl_rt) is not installed")


@needs_mkl
def test_mkl_reports_version_threads_and_memory():
    assert "Math Kernel Library" in _pd.mkl_version()
    assert _pd.max_threads() >= 1
    val, row, col, shape = _graph(20)
    A, upper = _pd.upper_triangle(val.numpy(), row.numpy(), col.numpy(), shape[0])
    f = _pd.PardisoCholesky(*upper, shape[0])
    assert f.factor_nnz >= upper[1].size and f.memory_bytes > 0
    f.free()
    f.free()                                            # idempotent
    with pytest.raises(RuntimeError, match="released"):
        f.solve(np.ones((1, shape[0])))


@needs_mkl
def test_mkl_factors_are_released_with_the_object():
    val, row, col, shape = _graph(10)
    _, upper = _pd.upper_triangle(val.numpy(), row.numpy(), col.numpy(), shape[0])
    f = _pd.PardisoCholesky(*upper, shape[0])
    pt = f._pt
    assert pt.any()
    del f
    gc.collect()
    assert not pt.any()                                 # phase -1 ran


@needs_mkl
def test_mkl_threads_do_not_share_a_handle():
    import threading
    val, row, col, shape = _graph(12)
    b = _rhs(shape[0], torch.float64, 3)
    ref = _reference(val, row, col, shape, b)
    fac = SparseTensor(val, row, col, shape).factorize(backend="pardiso")
    errors = []

    def work():
        try:
            for _ in range(5):
                assert _rel(fac.solve(b), ref) < 1e-12
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(4)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors
    fac.free()
