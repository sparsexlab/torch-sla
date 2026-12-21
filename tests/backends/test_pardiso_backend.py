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
import os
import sys
import warnings
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import torch_sla
from torch_sla import PardisoError, SparseFactorization, SparseTensor, SolverFallbackWarning
from torch_sla import SolveAccuracyError, SolveAccuracyWarning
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
# The factors spsolve makes: released on every way out but a returned graph
# --------------------------------------------------------------------------- #
class _Factors:
    """Weak references to the ``PardisoCholesky`` objects (stand-in or MKL) that
    spsolve makes, a switch that makes their solves fail (``"raise"``) or come
    out wrong (``"wrong"``: twice the solution, so a residual check fails), and
    which of them were released when the SuperLU fallback started."""

    def __init__(self):
        self.made, self.solve, self.at_fallback = [], "ok", []

    def released(self):
        """Per object made: its memory is gone (freed, or the object collected)."""
        return [r() is None or r().freed for r in self.made]


@pytest.fixture
def factors(engine, monkeypatch):
    rec = _Factors()
    base = _pd.PardisoCholesky

    class Recorded(base):
        def __init__(self, *args):
            super().__init__(*args)
            rec.made.append(weakref.ref(self))

        def solve(self, B):
            if rec.solve == "raise":
                raise PardisoError("injected failure of the solve", -1, "solve")
            X = super().solve(B)
            return 2 * X if rec.solve == "wrong" else X

    fallback = _linear_solve._fallback_to_scipy

    def recorded_fallback(*args, **kwargs):
        rec.at_fallback.append(rec.released())
        return fallback(*args, **kwargs)

    monkeypatch.setattr(_pd, "PardisoCholesky", Recorded)
    monkeypatch.setattr(_linear_solve, "_fallback_to_scipy", recorded_fallback)
    return rec


@pytest.mark.parametrize("grad", [False, True])
def test_failed_solve_releases_the_factors_before_the_fallback(factors, grad):
    val, row, col, shape = _graph(5)
    b = _rhs(shape[0], torch.float64)
    factors.solve = "raise"
    v = val.clone().requires_grad_(grad)
    with pytest.warns(SolverFallbackWarning, match="PARDISO raised PardisoError"):
        x = spsolve(v, row, col, shape, b, backend="pardiso", on_failure="fallback")
    assert factors.at_fallback == [[True]]      # not kept by the caught error's traceback
    assert _rel(x.detach(), _reference(val, row, col, shape, b)) < 1e-12


def test_failed_solve_releases_the_factors_before_raising(factors):
    val, row, col, shape = _graph(5)
    factors.solve = "raise"
    with pytest.raises(PardisoError, match="injected") as err:
        spsolve(val.clone().requires_grad_(True), row, col, shape,
                _rhs(shape[0], torch.float64), backend="pardiso")
    assert err.tb is not None                   # the traceback is alive, the factors are not
    assert factors.released() == [True]


def test_failed_check_releases_the_factors_before_the_fallback(factors):
    """The discarded result would keep the factors in its graph while SuperLU runs."""
    val, row, col, shape = _graph(5)
    b = _rhs(shape[0], torch.float64)
    factors.solve = "wrong"
    v = val.clone().requires_grad_(True)
    with pytest.warns(SolverFallbackWarning):
        x = spsolve(v, row, col, shape, b, backend="pardiso", check_residual=1e-8,
                    on_failure="fallback")
    assert factors.at_fallback == [[True]]
    assert _rel(x.detach(), _reference(val, row, col, shape, b)) < 1e-12
    x.sum().backward()                          # through SciPy
    assert torch.isfinite(v.grad).all()


def test_failed_check_releases_the_factors_before_raising(factors):
    val, row, col, shape = _graph(5)
    b = _rhs(shape[0], torch.float64)
    factors.solve = "wrong"
    v = val.clone().requires_grad_(True)
    with pytest.raises(SolveAccuracyError) as err:
        spsolve(v, row, col, shape, b, backend="pardiso", check_residual=1e-8)
    assert err.tb is not None and factors.released() == [True]
    # on_failure="warn" with the warning made an error: no result is returned either
    with warnings.catch_warnings():
        warnings.simplefilter("error", SolveAccuracyWarning)
        with pytest.raises(SolveAccuracyWarning):
            spsolve(v, row, col, shape, b, backend="pardiso", check_residual=1e-8,
                    on_failure="warn")
    assert factors.released() == [True, True]


def test_factors_are_kept_for_the_graph_of_a_returned_result(factors):
    val, row, col, shape = _graph(5)
    b = _rhs(shape[0], torch.float64)
    v = val.clone().requires_grad_(True)
    x = spsolve(v, row, col, shape, b, backend="pardiso", check_residual=1e-8)
    factors.solve = "wrong"
    with pytest.warns(SolveAccuracyWarning):
        y = spsolve(v, row, col, shape, b, backend="pardiso", check_residual=1e-8,
                    on_failure="warn")
    assert factors.released() == [False, False]
    factors.solve = "ok"
    (x.sum() + y.sum()).backward()
    assert torch.isfinite(v.grad).all()
    del x, y
    gc.collect()
    assert factors.released() == [True, True]   # with the graphs
    spsolve(val, row, col, shape, b, backend="pardiso")
    assert factors.released()[-1]               # no graph: at once
    assert factors.at_fallback == []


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
    assert _rel(x.detach(), _reference(val, row, col, shape, b)) < 1e-12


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


def _upper(A):
    """``upper_triangle`` of a dense array (its stored entries: the non-zeros)."""
    row, col = np.nonzero(A)
    return _pd.upper_triangle(A[row, col], row, col, A.shape[0])


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128, np.complex64])
def test_symmetry_is_checked_entry_wise_in_units_of_the_diagonal(dtype):
    """Accepted: |a_ij - conj(a_ji)| <= sqrt(eps) sqrt(|a_ii a_jj|), entry by entry."""
    tol = float(np.sqrt(np.finfo(dtype).eps))
    A = np.array([[4.0, -1.0, 0.0], [-1.0, 9.0, -2.0], [0.0, -2.0, 1.0]]).astype(dtype)
    if np.iscomplexobj(A):
        A[0, 1], A[1, 0] = -1.0 + 0.5j, -1.0 - 0.5j
    _upper(A)
    for factor, accepted in ((0.5, True), (2.0, False)):
        B = A.copy()
        B[2, 1] = B[2, 1] + factor * tol * np.sqrt(9.0 * 1.0)     # a_21 vs a_12, diagonal 9 and 1
        if accepted:
            _upper(B)
        else:
            with pytest.raises(ValueError, match=r"not (symmetric|Hermitian).*\((1, 2|2, 1)\)"):
                _upper(B)
        # a symmetric diagonal scaling D B D changes nothing (penalties, units)
        d = np.array([1e5, 1.0, 1e-5], dtype=np.float64).astype(B.real.dtype)
        if accepted:
            _upper(d[:, None] * B * d[None, :])
        else:
            with pytest.raises(ValueError):
                _upper(d[:, None] * B * d[None, :])


def test_symmetry_check_of_the_review_cases():
    # single precision: 0.45 % of a_01 (2.8e3 sqrt(eps)) is refused
    A = np.array([[4.0, 1.0], [0.9955, 4.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="not symmetric"):
        _upper(A)
    # a penalty of 1e10 on some rows does not hide a 1 % asymmetry elsewhere
    val, row, col, shape = _graph(5)
    A = np.zeros(shape)
    np.add.at(A, (row.numpy(), col.numpy()), val.numpy())
    A[[0, 1, 2], [0, 1, 2]] = 1e10
    A[12, 13] *= 1.01
    with pytest.raises(ValueError, match=r"\((12, 13|13, 12)\)"):
        _upper(A)


def test_symmetric_up_to_cancellation_is_accepted(engine):
    """A product in which large terms cancel is symmetric to round-off only: for
    TensorMesh's G^T A G (curl-curl + mass against the discrete gradient) the
    asymmetry is 2.5e4 eps in units of the diagonal, 1.4e4 eps of max |a|."""
    val, row, col, shape = _graph(6)
    v = val.clone()
    k = torch.nonzero((row == 7) & (col == 8)).item()
    v[k] = v[k] * (1 + 1e-10)
    eps = torch.finfo(torch.float64).eps
    defect = float((v[k] - val[k]).abs())
    diag = {int(i): float(a) for i, a in zip(row[row == col], v[row == col])}
    assert defect > 1e4 * eps * float(v.abs().max())          # the first version refused it
    assert defect < eps ** 0.5 * (diag[7] * diag[8]) ** 0.5   # accepted now
    b = _rhs(shape[0], torch.float64)
    x = spsolve(v, row, col, shape, b, backend="pardiso")
    assert _rel(x, _reference(v, row, col, shape, b)) < 1e-9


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


class _DllDirectory:
    """What ``os.add_dll_directory`` returns: removes the directory on ``close()``."""

    def __init__(self, events, path):
        self.events, self.path = events, path
        events.append(("add", path))

    def close(self):
        self.events.append(("close", self.path))


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_loading_keeps_the_dll_directory_of_the_library_on_windows(monkeypatch, platform):
    """Windows, mocked (it is not tested on a Windows machine): the directory of
    mkl_rt is added to the DLL search path before the library is opened and kept
    while it is used -- mkl_rt loads its other libraries from it later -- while
    the directory of a candidate that cannot be used is removed again."""
    events = []

    def cdll(path):
        events.append(("open", path))
        if path.startswith("/broken/"):
            raise OSError("not a valid library")
        lib = SimpleNamespace()
        if path.startswith("/mkl/"):
            lib.pardiso_64 = SimpleNamespace()
        return lib

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(os, "add_dll_directory", lambda path: _DllDirectory(events, path),
                        raising=False)
    monkeypatch.setattr(_pd.ctypes, "CDLL", cdll)
    monkeypatch.setattr(_pd, "_candidates", lambda: [
        "/broken/mkl_rt.2.dll", "/other/mkl_rt.2.dll", "/mkl/mkl_rt.2.dll", "mkl_rt.dll"])
    monkeypatch.setattr(_pd, "_lib", None)
    monkeypatch.setattr(_pd, "_load_error", None)
    monkeypatch.setattr(_pd, "_dll_directories", [])
    lib = _pd._load()
    assert hasattr(lib, "pardiso_64")
    if platform == "win32":
        assert events == [
            ("add", "/broken"), ("open", "/broken/mkl_rt.2.dll"), ("close", "/broken"),
            ("add", "/other"), ("open", "/other/mkl_rt.2.dll"), ("close", "/other"),
            ("add", "/mkl"), ("open", "/mkl/mkl_rt.2.dll")]
        assert [d.path for d in _pd._dll_directories] == ["/mkl"]     # kept, not closed
    else:
        assert events == [("open", "/broken/mkl_rt.2.dll"), ("open", "/other/mkl_rt.2.dll"),
                          ("open", "/mkl/mkl_rt.2.dll")]
        assert _pd._dll_directories == []


@pytest.mark.skipif(not hasattr(os, "RTLD_NOLOAD"), reason="no RTLD_NOLOAD on this platform")
def test_an_mkl_the_process_has_loaded_is_tried_first(monkeypatch):
    """With several MKL installations, an mkl_rt the process has loaded already
    (found with dlopen(RTLD_NOLOAD), which loads nothing) is tried first, so that
    the process runs one MKL; the other candidates keep their order."""
    names = ("libmkl_rt.so.3", "libmkl_rt.so.2", "libmkl_rt.so", "libmkl_rt.so.1")
    resident = set()
    probed = []

    def cdll(name, mode=0, **kwargs):
        assert mode & os.RTLD_NOLOAD, "only probes: nothing is loaded here"
        probed.append(name)
        if name not in resident:
            raise OSError(f"{name}: not loaded")
        return SimpleNamespace()

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(_pd, "_NAMES", names)
    monkeypatch.setattr(_pd.ctypes, "CDLL", cdll)
    before = _pd._candidates()
    assert probed == list(names) and _pd._resident() == []
    resident.add("libmkl_rt.so.2")
    after = _pd._candidates()
    assert after == ["libmkl_rt.so.2"] + [c for c in before if c != "libmkl_rt.so.2"]
    monkeypatch.setattr(sys, "platform", "win32")          # no such probe on Windows
    assert _pd._resident() == []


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
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="dlopen(RTLD_NOLOAD) by soname")
def test_mkl_the_loaded_library_is_found_as_resident():
    """Once mkl_rt is loaded, _resident() finds it by its soname, and opening that
    name gives the same copy (what a second torch-sla load in a process with an
    MKL already loaded relies on)."""
    import ctypes
    names = _pd._resident()
    assert names, "the loaded mkl_rt is not found with RTLD_NOLOAD"
    same = ctypes.CDLL(names[0])
    assert (ctypes.cast(same.pardiso_64, ctypes.c_void_p).value
            == ctypes.cast(_pd._lib.pardiso_64, ctypes.c_void_p).value)


_FEWER_THREADS = r"""
import ctypes, sys
import numpy as np, scipy.sparse as sp, torch
from torch_sla.backends import pardiso_backend as pd

def set_threads(k):
    if sys.argv[1] == "torch":          # with GNU OpenMP, MKL's threads are PyTorch's
        torch.set_num_threads(k)
    else:                               # MKL's own setting for PARDISO
        fn = pd._require().MKL_Domain_Set_Num_Threads
        fn.restype = ctypes.c_int
        fn(ctypes.c_int(k), ctypes.c_int(4))

m = 12
T = sp.diags([-np.ones(m - 1), 2.01 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1], format="csr")
I = sp.identity(m, format="csr")
A = (sp.kron(sp.kron(T, I), I) + sp.kron(sp.kron(I, T), I) + sp.kron(sp.kron(I, I), T)).tocsr()
C = A.tocoo()
set_threads(2)
_, U = pd.upper_triangle(C.data, C.row, C.col, A.shape[0])
f = pd.PardisoCholesky(*U, A.shape[0])
set_threads(1)
b = np.ones((2, A.shape[0]))
for _ in range(3):
    f.refactor(U[2])
    X = f.solve(b)
    assert np.abs(A @ X.T - b.T).max() < 1e-10
print(getattr(f, "threads", -1), pd.max_threads())
"""


@needs_mkl
@pytest.mark.parametrize("how", ["torch", "mkl"])
def test_mkl_refactor_after_the_thread_count_went_down(how):
    """Each factorization keeps the thread count of its analysis. PARDISO's
    numerical factorization on fewer threads than the analysis had crashed the
    process (MKL 2026.3: a segmentation fault from 2 threads to 1), so this
    runs in a separate process."""
    import subprocess
    env = dict(os.environ)
    here = os.path.dirname(os.path.dirname(os.path.abspath(torch_sla.__file__)))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (here, env.get("PYTHONPATH")) if p)
    run = subprocess.run([sys.executable, "-c", _FEWER_THREADS, how],
                         capture_output=True, text=True, timeout=300, env=env)
    assert run.returncode == 0, f"exit {run.returncode}: {run.stderr[-3000:]}"
    pinned, now = map(int, run.stdout.split())
    if how == "mkl":
        assert (pinned, now) == (2, 1)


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
