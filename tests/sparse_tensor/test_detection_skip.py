"""Symmetry / definiteness detection only when its result is used.

``SparseTensor.solve`` and ``solve_batch`` ran ``is_symmetric()`` and
``is_positive_definite()`` on every call, although only the automatic choice
of the method (and the verbose line of ``solve``) reads the result. Pinned
here, on the CPU unless marked:

* when the detection runs (counted calls), and that the rule follows
  ``spsolve``: it runs iff ``spsolve`` calls ``select_method``, or for
  ``verbose=True``;
* the ``matrix_type`` hint, every row of its table, for ``solve`` and
  ``solve_batch``, and the cuDSS dispatch of complex ``hermitian`` / ``hpd``
  in ``spsolve``;
* solutions and gradients bitwise equal to those of torch-sla 0.4.1, whose
  ``solve`` / ``solve_batch`` are reproduced here, and right against dense
  solves;
* ``_PAIRING_CACHE``: identity rule, limits, ``clear()``, inference tensors,
  answers equal to the 0.4.1 test with a cold and a warm cache, int32 keys
  that overflowed;
* CUDA with cuDSS: the complex ``hermitian`` / ``hpd`` hint against dense
  solves (forward and gradient), and the hint path against the detected path.
"""
from __future__ import annotations

import gc
import threading

import pytest
import torch

import torch_sla.linear_solve as linear_solve
from torch_sla import SparseTensor
from torch_sla.backends import is_cudss_available
from torch_sla.sparse_tensor import structural
from torch_sla.sparse_tensor.structural import _PAIRING_CACHE

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
needs_cudss = pytest.mark.skipif(not (torch.cuda.is_available() and is_cudss_available()),
                                 reason="needs CUDA and cuDSS (nvmath-python)")

N = 24
TYPES = ("general", "symmetric", "spd", "hermitian", "hpd")


@pytest.fixture(autouse=True)
def _fresh_pairing_cache():
    limits = (_PAIRING_CACHE.max_entries, _PAIRING_CACHE.max_bytes)
    _PAIRING_CACHE.clear()
    yield
    _PAIRING_CACHE.max_entries, _PAIRING_CACHE.max_bytes = limits
    _PAIRING_CACHE.clear()


# =====================================================================
# Matrices, references, and the solve of torch-sla 0.4.1
# =====================================================================

def _tridiagonal(kind, n=N, device="cpu", index_dtype=torch.int64):
    """``(val, row, col)`` of an ``n x n`` tridiagonal matrix, new tensors at
    every call: ``spd``, ``indefinite`` (real symmetric, eigenvalues of both
    signs), ``unsymmetric``, ``hermitian`` (complex, positive definite),
    ``hermitian_indefinite``, ``complex_symmetric`` (``A == A^T``, not
    Hermitian). All are strictly diagonally dominant in modulus."""
    k = torch.arange(n, dtype=torch.float64)
    ramp = torch.linspace(0.5, 1.5, n - 1, dtype=torch.float64)
    sign = 1.0 - 2.0 * (torch.arange(n) % 2).double()
    if kind == "spd":
        diag, upper, lower = 4.0 + 0.1 * k, -ramp, -ramp
    elif kind == "indefinite":
        diag, upper, lower = sign * (3.0 + 0.1 * k), -ramp, -ramp
    elif kind == "unsymmetric":
        diag, upper, lower = 4.0 + 0.1 * k, -ramp, 0.3 * ramp + 0.2
    elif kind in ("hermitian", "hermitian_indefinite"):
        scale = sign if kind == "hermitian_indefinite" else torch.ones(n, dtype=torch.float64)
        diag = scale * (3.0 + 0.2 * k)
        upper = ramp * (0.6 + 0.4j)
        lower = torch.conj_physical(upper)
    elif kind == "complex_symmetric":
        diag = (3.0 + 0.2 * k) + 0.7j
        upper = ramp * (1.0 + 0.5j)
        lower = upper
    else:
        raise ValueError(kind)
    i = torch.arange(n, dtype=index_dtype)
    row = torch.cat([i, i[:-1], i[1:]])
    col = torch.cat([i, i[1:], i[:-1]])
    val = torch.cat([diag.to(upper.dtype), upper, lower])
    return val.to(device), row.to(device), col.to(device)


def _rhs(n, dtype, device="cpu"):
    b = torch.linspace(1.0, 2.0, n, dtype=torch.float64, device=device)
    return b.to(dtype) * (1.0 - 0.3j) if dtype.is_complex else b.to(dtype)


def _weights(n, dtype, device="cpu"):
    w = torch.linspace(-1.0, 1.0, n, dtype=torch.float64, device=device)
    return w.to(dtype) * (0.5 + 1.0j) if dtype.is_complex else w.to(dtype)


def _loss(x, w):
    s = (x * w).sum()
    return s.abs() ** 2 if s.is_complex() else s


def _dense(val, row, col, n):
    return torch.zeros(n, n, dtype=val.dtype, device=val.device).index_put(
        (row.long(), col.long()), val, accumulate=True)


def _rel(x, y):
    return float((x - y).abs().max() / y.abs().max())


def _solve_0_4_1(A, b, backend="auto", method="auto", atol=1e-10, maxiter=10000, tol=1e-12,
                 verbose=False):
    """``SparseTensor.solve`` of torch-sla 0.4.1: it inspects the matrix at every call."""
    is_sym = A.is_symmetric().all().item() if A.is_batched else A.is_symmetric().item()
    is_pd = (A.is_positive_definite().all().item() if A.is_batched
             else A.is_positive_definite().item())
    is_spd = is_sym and is_pd and not A.values.is_complex()
    M, N_ = A.sparse_shape
    if A.is_batched:
        vals = A.values.reshape(-1, A.nnz)
        rhs = b.reshape(-1, M)
        xs = [linear_solve.spsolve(vals[i], A.row_indices, A.col_indices, (M, N_), rhs[i],
                                   backend=backend, method=method, atol=atol, maxiter=maxiter,
                                   tol=tol, is_symmetric=is_sym, is_spd=is_spd,
                                   verbose=verbose and i == 0)
              for i in range(vals.size(0))]
        return torch.stack(xs).reshape(*A.batch_shape, N_)
    return linear_solve.spsolve(A.values, A.row_indices, A.col_indices, (M, N_), b,
                                backend=backend, method=method, atol=atol, maxiter=maxiter,
                                tol=tol, is_symmetric=is_sym, is_spd=is_spd, verbose=verbose)


def _solve_batch_0_4_1(A, values, b, backend="auto", method="auto", atol=1e-10,
                       maxiter=10000, tol=1e-12):
    """``SparseTensor.solve_batch`` of torch-sla 0.4.1."""
    M, N_ = A.sparse_shape
    temp = SparseTensor(values[0] if values.dim() > 1 else values,
                        A.row_indices, A.col_indices, (M, N_))
    is_sym = temp.is_symmetric().item()
    is_pd = temp.is_positive_definite().item()
    is_spd = is_sym and is_pd and not temp.values.is_complex()
    if values.dim() > 1:
        vals = values.reshape(-1, A.nnz)
        rhs = b.reshape(-1, M)
        xs = [linear_solve.spsolve(vals[i], A.row_indices, A.col_indices, (M, N_), rhs[i],
                                   backend=backend, method=method, atol=atol, maxiter=maxiter,
                                   tol=tol, is_symmetric=is_sym, is_spd=is_spd)
              for i in range(vals.size(0))]
        return torch.stack(xs).reshape(*values.shape[:-1], N_)
    return linear_solve.spsolve(values, A.row_indices, A.col_indices, (M, N_), b,
                                backend=backend, method=method, atol=atol, maxiter=maxiter,
                                tol=tol, is_symmetric=is_sym, is_spd=is_spd)


def _pair_match_0_4_1(values, row, col, n, conjugate, atol=1e-8, rtol=1e-5):
    """``_check_pair_match`` of torch-sla 0.4.1 (keys in the dtype of the
    indices) for an ``n x n`` pattern: a bool, or a list of bools for values of
    shape ``[B, nnz]``."""
    forward_hash = row * n + col
    transpose_hash = col * n + row
    forward_order = forward_hash.argsort()
    transpose_order = transpose_hash.argsort()
    batched = values.dim() == 2
    if not torch.equal(forward_hash[forward_order], transpose_hash[transpose_order]):
        return [False] * values.shape[0] if batched else False
    vals_forward = values[..., forward_order]
    vals_transpose = values[..., transpose_order]
    if conjugate:
        vals_transpose = vals_transpose.conj()
    ok = ((vals_forward - vals_transpose).abs() <= atol + rtol * vals_forward.abs()).all(dim=-1)
    return ok.tolist() if batched else bool(ok)


# =====================================================================
# Spies
# =====================================================================

class _Detections:
    """Counts calls of the detection functions (and of the pattern pairing)."""

    def __init__(self, monkeypatch):
        self.calls = {"is_symmetric": 0, "is_hermitian": 0, "is_positive_definite": 0,
                      "pairing": 0}
        for name in ("is_symmetric", "is_hermitian", "is_positive_definite"):
            monkeypatch.setattr(SparseTensor, name, self._counted(name, getattr(SparseTensor, name)))
        monkeypatch.setattr(structural, "_pattern_pairing",
                            self._counted("pairing", structural._pattern_pairing))

    def _counted(self, name, function):
        def counted(*args, **kwargs):
            self.calls[name] += 1
            return function(*args, **kwargs)
        return counted

    @property
    def total(self):
        return sum(self.calls.values())


def _record_spsolve(monkeypatch):
    """The keyword arguments of every ``spsolve`` call made by ``SparseTensor``."""
    calls = []
    real = linear_solve.spsolve

    def recording(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(linear_solve, "spsolve", recording)
    return calls


def _record_select_method(monkeypatch):
    """The arguments of every ``select_method`` call made by ``spsolve``."""
    calls = []
    real = linear_solve.select_method

    def recording(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(linear_solve, "select_method", recording)
    return calls


def _record_generic_cudss(monkeypatch):
    """The matrix type of every ``SparseLinearSolveCuDSS`` solve ``spsolve`` starts."""
    types = []
    real = linear_solve.SparseLinearSolveCuDSS

    class Recording:
        @staticmethod
        def apply(*args):
            types.append(args[5])
            return real.apply(*args)

    monkeypatch.setattr(linear_solve, "SparseLinearSolveCuDSS", Recording)
    return types


def _tolerance(backend="auto", method="auto"):
    """Accuracy of a solve of the test matrices against a dense solve."""
    if backend == "pytorch" or method.startswith("pytorch"):
        return 1e-7                          # atol = rtol = 1e-10 on the residual
    if method in ("cg", "bicgstab", "gmres", "minres") or method.startswith("scipy_") \
            and method != "scipy_lu":
        return 1e-4                          # SciPy's default rtol, 1e-5
    return 1e-10


# =====================================================================
# 1. When the detection runs
# =====================================================================

NAMED = [("scipy", "lu"), ("auto", "lu"), ("scipy", "bicgstab"), ("auto", "bicgstab"),
         ("pytorch", "cg"), ("pytorch", "bicgstab"), ("auto", "scipy_lu"),
         ("auto", "pytorch_cg"), ("auto", "pytorch_bicgstab")]
AUTOMATIC = [("auto", "auto"), ("scipy", "auto"), ("pytorch", "auto"), ("auto", "scipy"),
             ("auto", "pytorch"), ("auto", "scipy_auto"), ("auto", "pytorch_auto")]


@pytest.mark.parametrize("backend,method", NAMED)
def test_a_named_method_detects_nothing(monkeypatch, backend, method):
    val, row, col = _tridiagonal("spd")
    b = _rhs(N, val.dtype)
    seen = _Detections(monkeypatch)
    x = SparseTensor(val, row, col, (N, N)).solve(b, backend=backend, method=method)
    assert seen.total == 0, seen.calls
    exact = torch.linalg.solve(_dense(val, row, col, N), b)
    assert _rel(x, exact) < _tolerance(backend, method)


@pytest.mark.parametrize("backend,method", AUTOMATIC)
def test_an_automatic_method_detects(monkeypatch, backend, method):
    val, row, col = _tridiagonal("spd")
    b = _rhs(N, val.dtype)
    seen = _Detections(monkeypatch)
    x = SparseTensor(val, row, col, (N, N)).solve(b, backend=backend, method=method)
    assert seen.calls == {"is_symmetric": 1, "is_hermitian": 0, "is_positive_definite": 1,
                          "pairing": 1}
    exact = torch.linalg.solve(_dense(val, row, col, N), b)
    assert _rel(x, exact) < _tolerance(backend, method)


@pytest.mark.parametrize("backend,method,detects", [
    ("auto", "cudss_lu", False), ("auto", "cudss_cholesky", False), ("auto", "cudss_ldlt", False),
    ("cudss", "lu", False), ("cudss", "auto", True), ("auto", "cudss", True),
    ("auto", "cudss_auto", True)])
def test_cudss_names(monkeypatch, backend, method, detects):
    """Combined and bare cuDSS names on CPU tensors: the detection follows the
    method, then ``spsolve`` refuses the device."""
    val, row, col = _tridiagonal("spd")
    seen = _Detections(monkeypatch)
    with pytest.raises(ValueError, match="CUDA"):
        SparseTensor(val, row, col, (N, N)).solve(_rhs(N, val.dtype), backend=backend,
                                                  method=method)
    expected = 1 if detects else 0
    assert seen.calls["is_symmetric"] == expected
    assert seen.calls["is_positive_definite"] == expected


@pytest.mark.parametrize("backend,method", NAMED[:3] + AUTOMATIC[:2])
def test_verbose_detects_and_prints_the_properties(monkeypatch, capsys, backend, method):
    val, row, col = _tridiagonal("spd")
    seen = _Detections(monkeypatch)
    SparseTensor(val, row, col, (N, N)).solve(_rhs(N, val.dtype), backend=backend, method=method,
                                              verbose=True)
    out = capsys.readouterr().out
    assert seen.calls["is_symmetric"] == 1 and seen.calls["is_positive_definite"] == 1
    assert out.count("[torch-sla] solve:") == 1
    assert "symmetric=True" in out and "spd=True" in out and "matrix_type" not in out


@pytest.mark.parametrize("matrix_type", TYPES)
@pytest.mark.parametrize("kwargs", [{}, {"backend": "pytorch"}, {"method": "scipy"},
                                    {"method": "lu"}, {"verbose": True}])
def test_a_hint_detects_nothing(monkeypatch, capsys, matrix_type, kwargs):
    val, row, col = _tridiagonal("spd")
    b = _rhs(N, val.dtype)
    seen = _Detections(monkeypatch)
    x = SparseTensor(val, row, col, (N, N)).solve(b, matrix_type=matrix_type, **kwargs)
    assert seen.total == 0, seen.calls
    exact = torch.linalg.solve(_dense(val, row, col, N), b)
    assert _rel(x, exact) < _tolerance(kwargs.get("backend", "auto"), kwargs.get("method", "auto"))
    if kwargs.get("verbose"):
        assert f"matrix_type={matrix_type}," in capsys.readouterr().out


@pytest.mark.parametrize("method,detects", [("auto", True), ("lu", False)])
def test_matrix_type_auto_is_none(monkeypatch, method, detects):
    val, row, col = _tridiagonal("spd")
    b = _rhs(N, val.dtype)
    calls = _record_spsolve(monkeypatch)
    seen = _Detections(monkeypatch)
    A = SparseTensor(val, row, col, (N, N))
    A.solve(b, method=method, matrix_type="auto")
    A.solve_batch(val[None], b[None], method=method, matrix_type="auto")
    assert seen.calls["is_symmetric"] == (2 if detects else 0)
    assert all("matrix_type" not in kwargs for kwargs in calls)


@pytest.mark.parametrize("backend,method,detects",
                         [(b, m, False) for b, m in NAMED] + [(b, m, True) for b, m in AUTOMATIC])
def test_solve_batch_detects_only_for_an_automatic_method(monkeypatch, backend, method, detects):
    val, row, col = _tridiagonal("spd")
    values = torch.stack([val, 1.5 * val])
    b = torch.stack([_rhs(N, val.dtype), 2.0 * _rhs(N, val.dtype)])
    seen = _Detections(monkeypatch)
    x = SparseTensor(val, row, col, (N, N)).solve_batch(values, b, backend=backend, method=method)
    expected = 1 if detects else 0
    assert seen.calls["is_symmetric"] == expected
    assert seen.calls["is_positive_definite"] == expected
    exact = torch.linalg.solve(_dense(val, row, col, N), b[0])
    assert _rel(x[0], exact) < _tolerance(backend, method)
    assert _rel(x[1], exact * (2.0 / 1.5)) < _tolerance(backend, method)


@pytest.mark.parametrize("backend,method,detects",
                         [(b, m, False) for b, m in NAMED[:5]] + [(b, m, True) for b, m in AUTOMATIC[:3]])
def test_batched_solve_detects_only_for_an_automatic_method(monkeypatch, backend, method, detects):
    val, row, col = _tridiagonal("spd")
    values = torch.stack([val, 1.5 * val])
    b = torch.stack([_rhs(N, val.dtype), 2.0 * _rhs(N, val.dtype)])
    seen = _Detections(monkeypatch)
    x = SparseTensor(values, row, col, (2, N, N)).solve(b, backend=backend, method=method)
    expected = 1 if detects else 0
    assert seen.calls["is_symmetric"] == expected
    assert seen.calls["is_positive_definite"] == expected
    exact = torch.linalg.solve(_dense(val, row, col, N), b[0])
    assert _rel(x[0], exact) < _tolerance(backend, method)


@pytest.mark.parametrize("kind,tests_definiteness", [
    ("spd", True), ("indefinite", True), ("unsymmetric", False), ("hermitian", False),
    ("complex_symmetric", False)])
def test_definiteness_only_where_it_can_matter(monkeypatch, kind, tests_definiteness):
    """``is_positive_definite()`` runs only for a symmetric matrix with real
    values; elsewhere its answer cannot change the method (the comparisons
    with 0.4.1 in section 3 pin the methods chosen)."""
    val, row, col = _tridiagonal(kind)
    b = _rhs(N, val.dtype)
    seen = _Detections(monkeypatch)
    A = SparseTensor(val, row, col, (N, N))
    A.solve(b)
    A.solve_batch(val[None], b[None])
    SparseTensor(val[None], row, col, (1, N, N)).solve(b[None])
    A.solve(b, method="lu", verbose=True)
    assert seen.calls["is_symmetric"] == 4
    assert seen.calls["is_positive_definite"] == (4 if tests_definiteness else 0)


@pytest.mark.parametrize("backend,method", [("auto", "auto"), ("auto", "lu"),
                                            ("pytorch", "auto"), ("pytorch", "bicgstab")])
def test_solve_batch_with_two_batch_dimensions(monkeypatch, backend, method):
    """``values`` of shape ``[B1, B2, nnz]``: the detection reads the first
    matrix of the batch (it read ``values[0]``, itself a batch, and failed)."""
    val, row, col = _tridiagonal("spd")
    scales = torch.tensor([[1.0, 1.5, 2.0], [0.5, 0.75, 3.0]], dtype=torch.float64)
    values = scales[..., None] * val
    b = torch.stack([torch.stack([(1.0 + i + j) * _rhs(N, val.dtype) for j in range(3)])
                     for i in range(2)])
    calls = _record_spsolve(monkeypatch)
    seen = _Detections(monkeypatch)
    x = SparseTensor(val, row, col, (N, N)).solve_batch(values, b, backend=backend, method=method)
    assert x.shape == (2, 3, N) and len(calls) == 6
    automatic = method == "auto"
    assert seen.calls["is_symmetric"] == (1 if automatic else 0)
    assert all((call["is_symmetric"], call["is_spd"]) == (automatic, automatic) for call in calls)
    dense = _dense(val, row, col, N)
    for i in range(2):
        for j in range(3):
            exact = torch.linalg.solve(scales[i, j] * dense, b[i, j])
            assert _rel(x[i, j], exact) < _tolerance(backend, method)


_ALL_BACKENDS = ["auto", "scipy", "pytorch", "cudss", "amgx", "strumpack", "pyamg"]
_ALL_METHODS = ["auto", "lu", "cg", "bicgstab", "minres", "nonsense", "scipy", "pytorch", "cudss",
                "amgx", "strumpack", "pyamg", "scipy_lu", "pytorch_cg", "cudss_lu", "pyamg_amg",
                "scipy_auto", "cudss_auto", "pyamg_auto", "scipy_nonsense"]


@pytest.mark.parametrize("backend", _ALL_BACKENDS)
@pytest.mark.parametrize("method", _ALL_METHODS)
def test_detection_follows_spsolve(monkeypatch, backend, method):
    """The detection runs exactly when ``spsolve`` calls ``select_method``:
    ``SparseTensor.solve`` parses combined and bare backend names as ``spsolve``
    does (whatever ``spsolve`` then makes of the combination)."""
    val, row, col = _tridiagonal("spd")
    selected = _record_select_method(monkeypatch)
    seen = _Detections(monkeypatch)
    try:
        SparseTensor(val, row, col, (N, N)).solve(_rhs(N, val.dtype), backend=backend,
                                                  method=method)
    except (ValueError, RuntimeError):
        pass
    assert seen.calls["is_symmetric"] in (0, 1)
    assert seen.calls["is_symmetric"] == len(selected), (seen.calls, selected)


# =====================================================================
# 2. The matrix_type hint
# =====================================================================

# (is_symmetric, is_spd) that spsolve is given
_REAL_FLAGS = {"general": (False, False), "symmetric": (True, False), "spd": (True, True),
               "hermitian": (True, False), "hpd": (True, True)}
_COMPLEX_FLAGS = {"general": (False, False), "symmetric": (True, False),
                  "hermitian": (False, False), "hpd": (False, False)}


@pytest.mark.parametrize("matrix_type", TYPES)
@pytest.mark.parametrize("kwargs", [{}, {"backend": "pytorch"}, {"method": "lu"}])
def test_hint_table_real_values(monkeypatch, matrix_type, kwargs):
    val, row, col = _tridiagonal("spd")
    b = _rhs(N, val.dtype)
    calls = _record_spsolve(monkeypatch)
    A = SparseTensor(val, row, col, (N, N))
    x = A.solve(b, matrix_type=matrix_type, **kwargs)
    xb = A.solve_batch(torch.stack([val, 2.0 * val]), torch.stack([b, b]),
                       matrix_type=matrix_type, **kwargs)
    xB = SparseTensor(torch.stack([val, 2.0 * val]), row, col, (2, N, N)).solve(
        torch.stack([b, b]), matrix_type=matrix_type, **kwargs)
    assert len(calls) == 5
    for call in calls:
        assert (call["is_symmetric"], call["is_spd"]) == _REAL_FLAGS[matrix_type]
        assert call["matrix_type"] == matrix_type
    exact = torch.linalg.solve(_dense(val, row, col, N), b)
    tol = _tolerance(kwargs.get("backend", "auto"), kwargs.get("method", "auto"))
    for result in (x, xb[0], xB[0], 2.0 * xb[1], 2.0 * xB[1]):
        assert _rel(result, exact) < tol


@pytest.mark.parametrize("matrix_type", ["general", "symmetric", "hermitian", "hpd"])
@pytest.mark.parametrize("kwargs", [{}, {"backend": "scipy"}, {"backend": "pytorch"},
                                    {"method": "lu"}, {"backend": "pytorch", "method": "gmres"}])
def test_hint_table_complex_values(monkeypatch, matrix_type, kwargs):
    """Complex ``hermitian`` / ``hpd`` off cuDSS: the method is chosen as for a
    general matrix, without an error."""
    kind = "complex_symmetric" if matrix_type == "symmetric" else "hermitian"
    val, row, col = _tridiagonal(kind)
    b = _rhs(N, val.dtype)
    calls = _record_spsolve(monkeypatch)
    selected = _record_select_method(monkeypatch)
    A = SparseTensor(val, row, col, (N, N))
    x = A.solve(b, matrix_type=matrix_type, **kwargs)
    xb = A.solve_batch(val[None], b[None], matrix_type=matrix_type, **kwargs)
    assert len(calls) == 2
    for call in calls:
        assert (call["is_symmetric"], call["is_spd"]) == _COMPLEX_FLAGS[matrix_type]
        assert call["matrix_type"] == matrix_type
    if kwargs.get("method", "auto") == "auto":
        flags = dict(zip(("is_symmetric", "is_spd"), _COMPLEX_FLAGS[matrix_type]))
        assert [kw for _, kw in selected] == [flags, flags]
    else:
        assert selected == []
    exact = torch.linalg.solve(_dense(val, row, col, N), b)
    tol = _tolerance(kwargs.get("backend", "auto"), kwargs.get("method", "auto"))
    assert _rel(x, exact) < tol and _rel(xb[0], exact) < tol


def test_spd_with_complex_values_is_refused():
    val, row, col = _tridiagonal("hermitian")
    A = SparseTensor(val, row, col, (N, N))
    b = _rhs(N, val.dtype)
    with pytest.raises(ValueError, match="hpd"):
        A.solve(b, matrix_type="spd")
    with pytest.raises(ValueError, match="hpd"):
        A.solve_batch(val[None], b[None], matrix_type="spd")
    with pytest.raises(ValueError, match="hpd"):
        A.solve(b, matrix_type="spd", backend="cudss")


@pytest.mark.parametrize("matrix_type", ["SPD", "Hermitian", "lu", "cholesky", "", "real", 3,
                                         ("spd",)])
def test_an_unknown_matrix_type_is_refused(matrix_type):
    val, row, col = _tridiagonal("spd")
    A = SparseTensor(val, row, col, (N, N))
    b = _rhs(N, val.dtype)
    with pytest.raises(ValueError, match="matrix_type"):
        A.solve(b, matrix_type=matrix_type)
    with pytest.raises(ValueError, match="matrix_type"):
        A.solve_batch(val[None], b[None], matrix_type=matrix_type)
    with pytest.raises(ValueError, match="matrix_type"):
        A.solve(b, matrix_type=matrix_type, method="lu")


def test_solve_batch_decides_from_its_values():
    real_val, row, col = _tridiagonal("spd")
    complex_val = real_val.to(torch.complex128)
    b = _rhs(N, torch.float64)
    with pytest.raises(ValueError, match="hpd"):       # real template, complex values
        SparseTensor(real_val, row, col, (N, N)).solve_batch(
            complex_val[None], b.to(torch.complex128)[None], matrix_type="spd")
    x = SparseTensor(complex_val, row, col, (N, N)).solve_batch(      # and the reverse
        real_val[None], b[None], matrix_type="spd")
    assert _rel(x[0], torch.linalg.solve(_dense(real_val, row, col, N), b)) < 1e-10


@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
@pytest.mark.parametrize("kwargs", [{"backend": "cudss"}, {"method": "cudss"},
                                    {"method": "cudss_auto"}])
def test_complex_hermitian_hint_goes_to_the_generic_cudss_solve(monkeypatch, matrix_type, kwargs):
    """cuDSS + automatic method + complex ``hermitian`` / ``hpd``: ``spsolve``
    does not choose a method; on CPU tensors its device check refuses next."""
    val, row, col = _tridiagonal("hermitian")
    selected = _record_select_method(monkeypatch)
    calls = _record_spsolve(monkeypatch)
    with pytest.raises(ValueError, match="CUDA"):
        SparseTensor(val, row, col, (N, N)).solve(_rhs(N, val.dtype), matrix_type=matrix_type,
                                                  **kwargs)
    assert selected == []
    assert calls[0]["matrix_type"] == matrix_type


@pytest.mark.parametrize("dtype,matrix_type,selects", [
    (torch.complex128, "hpd", False), (torch.complex128, "hermitian", False),
    (torch.complex128, "symmetric", True), (torch.complex128, "general", True),
    (torch.complex128, None, True), (torch.float64, "hpd", True), (torch.float64, "hermitian", True)])
def test_spsolve_cudss_dispatch_of_matrix_types(monkeypatch, dtype, matrix_type, selects):
    val, row, col = _tridiagonal("spd")
    selected = _record_select_method(monkeypatch)
    kwargs = {} if matrix_type is None else {"matrix_type": matrix_type}
    with pytest.raises(ValueError, match="CUDA"):
        linear_solve.spsolve(val.to(dtype), row, col, (N, N), _rhs(N, dtype), backend="cudss",
                             **kwargs)
    assert len(selected) == (1 if selects else 0)
    selected.clear()
    with pytest.raises(ValueError, match="CUDA"):                # a named method is kept
        linear_solve.spsolve(val.to(dtype), row, col, (N, N), _rhs(N, dtype), backend="cudss",
                             method="lu", **kwargs)
    assert selected == []


@pytest.mark.parametrize("matrix_type", TYPES)
def test_verbose_line_prints_the_hint(monkeypatch, capsys, matrix_type):
    val, row, col = _tridiagonal("spd")
    b = _rhs(N, val.dtype)
    seen = _Detections(monkeypatch)
    SparseTensor(val, row, col, (N, N)).solve(b, matrix_type=matrix_type, verbose=True)
    out = capsys.readouterr().out
    symmetric, spd = _REAL_FLAGS[matrix_type]
    assert out.count("[torch-sla] solve:") == 1
    assert f"symmetric={symmetric}, spd={spd}, matrix_type={matrix_type}, backend=scipy" in out
    SparseTensor(torch.stack([val, val]), row, col, (2, N, N)).solve(
        torch.stack([b, b]), matrix_type=matrix_type, verbose=True)
    out = capsys.readouterr().out
    assert out.count("[torch-sla] solve:") == 1 and f"matrix_type={matrix_type}," in out
    assert seen.total == 0


def test_torch_sla_solve_passes_a_matrix_type_only_when_given(monkeypatch, capsys):
    """``torch_sla.solve`` hands ``matrix_type`` on, and its verbose line shows
    it, only when one was given: as a keyword or through ``SolverConfig``."""
    import torch_sla
    val, row, col = _tridiagonal("spd")
    b = _rhs(N, val.dtype)
    A = SparseTensor(val, row, col, (N, N))
    calls = _record_spsolve(monkeypatch)
    lines = []

    def run(**kwargs):
        x = torch_sla.solve(A, b, verbose=True, **kwargs)
        lines.append(capsys.readouterr().out)
        assert _rel(x, torch.linalg.solve(_dense(val, row, col, N), b)) < 1e-10

    run()
    run(matrix_type="spd")
    with torch_sla.SolverConfig(matrix_type="symmetric"):
        run()
        run(matrix_type="general")                     # the keyword wins
    with torch_sla.SolverConfig(method="lu"):          # a scope without a type
        run()
    assert [call["matrix_type"] for call in calls] == [None, "spd", "symmetric", "general", None]
    assert all(out.count("[torch-sla] solve:") == 1 for out in lines)
    assert "matrix_type" not in lines[0] and "matrix_type" not in lines[4]
    assert "matrix_type=spd," in lines[1] and "matrix_type=symmetric," in lines[2]
    assert "matrix_type=general," in lines[3]


class _SaysCuda(torch.Tensor):
    """Values that say they live on a GPU, so that the cuDSS dispatch of
    ``spsolve`` runs on the CPU, against the fakes of ``_fake_cudss``."""

    @property
    def is_cuda(self):
        return True


_GENERIC, _LU, _CHOLESKY, _LDLT = ("SparseLinearSolveCuDSS", "SparseLinearSolveCuDSSLU",
                                   "SparseLinearSolveCuDSSCholesky", "SparseLinearSolveCuDSSLDLT")


def _fake_cudss(monkeypatch):
    """cuDSS "available", and its four autograd functions replaced by fakes that
    record ``(class name, matrix_type argument or None)``."""
    calls = []

    def fake(name):
        class Fake:
            @staticmethod
            def apply(val, row, col, shape, b, *rest):
                calls.append((name, rest[0] if rest else None))
                return torch.zeros_like(b)
        return Fake

    monkeypatch.setattr(linear_solve, "is_cudss_available", lambda: True)
    for name in (_GENERIC, _LU, _CHOLESKY, _LDLT):
        monkeypatch.setattr(linear_solve, name, fake(name))
    return calls


@pytest.mark.parametrize("dtype,matrix_type,method,expected", [
    (torch.complex128, "hermitian", "auto", (_GENERIC, "hermitian")),
    (torch.complex128, "hpd", "auto", (_GENERIC, "hpd")),
    (torch.complex128, "symmetric", "auto", (_LDLT, None)),
    (torch.complex128, "general", "auto", (_LU, None)),
    (torch.complex128, None, "auto", (_LU, None)),          # detected: not symmetric
    (torch.float64, "hermitian", "auto", (_LDLT, None)),
    (torch.float64, "hpd", "auto", (_CHOLESKY, None)),
    (torch.float64, "spd", "auto", (_CHOLESKY, None)),
    (torch.float64, None, "auto", (_CHOLESKY, None)),       # detected: SPD
    (torch.complex128, "hpd", "lu", (_LU, None)),
    (torch.complex128, "hermitian", "cholesky", (_CHOLESKY, None)),
    (torch.complex128, "hpd", "ldlt", (_LDLT, None)),
    (torch.float64, None, "lu", (_LU, None)),
    (torch.float64, None, "cholesky", (_CHOLESKY, None)),
    (torch.float64, None, "ldlt", (_LDLT, None))])
@pytest.mark.parametrize("route", ["backend", "name"])
def test_cudss_dispatch_on_the_cpu(monkeypatch, dtype, matrix_type, method, expected, route):
    """The cuDSS dispatch of ``spsolve``, reached from ``SparseTensor.solve``:
    the autograd function chosen and the matrix type it gets."""
    val, row, col = _tridiagonal("hermitian" if dtype.is_complex else "spd")
    calls = _fake_cudss(monkeypatch)
    if route == "backend":
        kwargs = {"backend": "cudss", "method": method}
    else:                                   # bare / combined names with backend="auto"
        kwargs = {"method": "cudss" if method == "auto" else "cudss_" + method}
    x = SparseTensor(val.as_subclass(_SaysCuda), row, col, (N, N)).solve(
        _rhs(N, dtype), matrix_type=matrix_type, **kwargs)
    assert calls == [expected]
    assert x.shape == (N,)


@pytest.mark.parametrize("matrix_type,expected", [
    ("hermitian", (_GENERIC, "hermitian")), ("hpd", (_GENERIC, "hpd")),
    ("symmetric", (_LU, None)), ("general", (_LU, None)), (None, (_LU, None))])
def test_spsolve_cudss_dispatch_on_the_cpu(monkeypatch, matrix_type, expected):
    """``spsolve`` alone, complex values, its default ``is_symmetric`` /
    ``is_spd``: only ``hermitian`` / ``hpd`` reach the generic cuDSS solve."""
    val, row, col = _tridiagonal("hermitian")
    calls = _fake_cudss(monkeypatch)
    kwargs = {} if matrix_type is None else {"matrix_type": matrix_type}
    linear_solve.spsolve(val.as_subclass(_SaysCuda), row, col, (N, N), _rhs(N, val.dtype),
                         backend="cudss", **kwargs)
    assert calls == [expected]


# =====================================================================
# 3. Solutions and gradients as in torch-sla 0.4.1
# =====================================================================

KINDS = ["spd", "indefinite", "unsymmetric", "hermitian", "complex_symmetric"]
CALLS = [{}, {"backend": "scipy"}, {"method": "lu"}, {"method": "scipy_lu"},
         {"backend": "pytorch"}, {"method": "pytorch"}, {"backend": "pytorch", "method": "bicgstab"},
         {"backend": "pytorch", "method": "gmres"}]


def _solve_and_grads(solve, values, row, col, b, shape):
    v = values.detach().clone().requires_grad_(True)
    rhs = b.detach().clone().requires_grad_(True)
    x = solve(SparseTensor(v, row, col, shape), rhs)
    _loss(x, _weights(shape[-1], values.dtype, values.device)).backward()
    return x.detach(), v.grad, rhs.grad


def _dense_solve_and_grads(values, row, col, b, n):
    v = values.detach().clone().requires_grad_(True)
    rhs = b.detach().clone().requires_grad_(True)
    if v.dim() == 1:
        x = torch.linalg.solve(_dense(v, row, col, n), rhs)
    else:
        x = torch.stack([torch.linalg.solve(_dense(v[i], row, col, n), rhs[i])
                         for i in range(v.shape[0])])
    _loss(x, _weights(n, values.dtype, values.device)).backward()
    return x.detach(), v.grad, rhs.grad


def _assert_as_before(new, old, dense, tol):
    for a, c in zip(new, old):
        assert torch.equal(a, c)
    for a, c in zip(new, dense):
        assert _rel(a, c) < tol


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("kwargs", CALLS)
def test_solve_as_before(kind, kwargs):
    val, row, col = _tridiagonal(kind)
    b = _rhs(N, val.dtype)
    new = _solve_and_grads(lambda A, rhs: A.solve(rhs, **kwargs), val, row, col, b, (N, N))
    old = _solve_and_grads(lambda A, rhs: _solve_0_4_1(A, rhs, **kwargs), val, row, col, b, (N, N))
    dense = _dense_solve_and_grads(val, row, col, b, N)
    _assert_as_before(new, old, dense, _tolerance(kwargs.get("backend", "auto"),
                                                  kwargs.get("method", "auto")))


@pytest.mark.parametrize("kind", ["spd", "unsymmetric", "hermitian", "mixed"])
@pytest.mark.parametrize("kwargs", [{}, {"method": "lu"}, {"backend": "pytorch"},
                                    {"backend": "pytorch", "method": "bicgstab"}])
def test_batched_solve_as_before(kind, kwargs):
    if kind == "mixed":          # one symmetric and one unsymmetric matrix of one pattern
        val, row, col = _tridiagonal("spd")
        values = torch.stack([val, _tridiagonal("unsymmetric")[0], 0.75 * val])
    else:
        val, row, col = _tridiagonal(kind)
        values = torch.stack([val, 1.5 * val, 0.75 * val])
    b = torch.stack([_rhs(N, val.dtype) * (1 + j) for j in range(3)])
    shape = (3, N, N)
    new = _solve_and_grads(lambda A, rhs: A.solve(rhs, **kwargs), values, row, col, b, shape)
    old = _solve_and_grads(lambda A, rhs: _solve_0_4_1(A, rhs, **kwargs), values, row, col, b,
                           shape)
    dense = _dense_solve_and_grads(values, row, col, b, N)
    _assert_as_before(new, old, dense, _tolerance(kwargs.get("backend", "auto"),
                                                  kwargs.get("method", "auto")))


def _batch_and_grads(solve_batch, val, row, col, values, b):
    v = values.detach().clone().requires_grad_(True)
    rhs = b.detach().clone().requires_grad_(True)
    x = solve_batch(SparseTensor(val, row, col, (N, N)), v, rhs)
    _loss(x, _weights(N, values.dtype)).backward()
    return x.detach(), v.grad, rhs.grad


@pytest.mark.parametrize("kind", KINDS + ["mixed"])
@pytest.mark.parametrize("kwargs", [{}, {"method": "lu"}, {"backend": "pytorch"},
                                    {"backend": "pytorch", "method": "bicgstab"}])
@pytest.mark.parametrize("batched", [True, False])
def test_solve_batch_as_before(kind, kwargs, batched):
    if kind == "mixed":          # detection reads the first element: the unsymmetric one
        val, row, col = _tridiagonal("unsymmetric")
        values = torch.stack([val, _tridiagonal("spd")[0]])
    else:
        val, row, col = _tridiagonal(kind)
        values = torch.stack([val, 1.5 * val])
    b = torch.stack([_rhs(N, val.dtype), 2.0 * _rhs(N, val.dtype)])
    if not batched:
        values, b = values[0], b[0]
    new = _batch_and_grads(lambda A, v, rhs: A.solve_batch(v, rhs, **kwargs),
                           val, row, col, values, b)
    old = _batch_and_grads(lambda A, v, rhs: _solve_batch_0_4_1(A, v, rhs, **kwargs),
                           val, row, col, values, b)
    dense = _dense_solve_and_grads(values, row, col, b, N)
    _assert_as_before(new, old, dense, _tolerance(kwargs.get("backend", "auto"),
                                                  kwargs.get("method", "auto")))


# =====================================================================
# 4. The pairing cache
# =====================================================================

def _random_matrix(kind, n=30, seed=0, duplicates=False):
    """A random pattern in shuffled COO order with values of the kind:
    ``symmetric``, ``near_symmetric`` (one entry off by 1e-7 relative),
    ``unsymmetric_values``, ``unsymmetric_pattern`` (one entry without its
    transposed partner), ``hermitian``, ``complex_symmetric``. With
    ``duplicates``, some entries are split into two COO entries."""
    g = torch.Generator().manual_seed(seed)
    off = ~torch.eye(n, dtype=torch.bool)
    mask = torch.rand(n, n, generator=g) < 0.2
    mask = mask | mask.T | ~off
    if kind == "unsymmetric_pattern":
        r, c = (mask & off).nonzero()[0].tolist()
        mask[r, c] = False
    row, col = mask.nonzero(as_tuple=True)
    perm = torch.randperm(row.numel(), generator=g)
    row, col = row[perm].contiguous(), col[perm].contiguous()
    x = torch.randn(n, n, generator=g, dtype=torch.float64)
    y = torch.randn(n, n, generator=g, dtype=torch.float64)
    if kind == "hermitian":
        z = torch.complex(x, y)
        dense = z + torch.conj_physical(z).T
    elif kind == "complex_symmetric":
        z = torch.complex(x, y)
        dense = z + z.T
    else:
        dense = x + x.T
    val = dense[row, col].clone()
    k = int((row != col).nonzero()[0])
    if kind == "near_symmetric":
        val[k] = val[k] * (1.0 + 1e-7)
    elif kind == "unsymmetric_values":
        val[k] = val[k] + 1.0
    if duplicates:
        split = torch.arange(6)
        half = val[split] / 2
        val = torch.cat([val, half])
        val[split] = half
        row = torch.cat([row, row[split]])
        col = torch.cat([col, col[split]])
    return val, row, col, n


_TOLERANCES = [(1e-8, 1e-5), (0.0, 0.0), (1e-3, 0.0), (0.0, 1e-9)]
_RANDOM_KINDS = ["symmetric", "near_symmetric", "unsymmetric_values", "unsymmetric_pattern",
                 "hermitian", "complex_symmetric"]


def _check(val, row, col, n, conjugate, **kwargs):
    A = SparseTensor(val, row, col, (n, n))
    return A.is_hermitian(**kwargs) if conjugate else A.is_symmetric(**kwargs)


@pytest.mark.parametrize("kind", _RANDOM_KINDS)
@pytest.mark.parametrize("duplicates", [False, True])
def test_answers_as_before_with_a_cold_and_a_warm_cache(kind, duplicates):
    val, row, col, n = _random_matrix(kind, duplicates=duplicates)
    expected = {(conjugate, atol, rtol): _pair_match_0_4_1(val, row, col, n, conjugate, atol, rtol)
                for conjugate in (False, True) for atol, rtol in _TOLERANCES}
    # cold: a fresh cache for every call; also force_recompute
    for (conjugate, atol, rtol), answer in expected.items():
        _PAIRING_CACHE.clear()
        for force in (False, True):
            result = _check(val, row, col, n, conjugate, atol=atol, rtol=rtol,
                            force_recompute=force)
            assert result.dtype == torch.bool and result.shape == ()
            assert bool(result) == answer
    # warm: one pairing, every later call only compares values
    _PAIRING_CACHE.clear()
    for (conjugate, atol, rtol), answer in expected.items():
        assert bool(_check(val, row, col, n, conjugate, atol=atol, rtol=rtol)) == answer
    assert _PAIRING_CACHE.misses == 1 and _PAIRING_CACHE.hits == len(expected) - 1
    for (conjugate, atol, rtol), answer in expected.items():    # warm, and recomputed
        assert bool(_check(val, row, col, n, conjugate, atol=atol, rtol=rtol,
                           force_recompute=True)) == answer
    assert _PAIRING_CACHE.misses == 1 and len(_PAIRING_CACHE) == 1


@pytest.mark.parametrize("kind", ["symmetric", "unsymmetric_pattern", "hermitian"])
def test_batched_answers_as_before(kind):
    val, row, col, n = _random_matrix(kind, seed=3)
    bad = val.clone()
    k = int((row != col).nonzero()[0])
    bad[k] = bad[k] + 1.0
    values = torch.stack([val, bad, 2.0 * val])
    for conjugate in (False, True):
        expected = _pair_match_0_4_1(values, row, col, n, conjugate)
        for _ in range(2):                                         # cold, then warm
            A = SparseTensor(values, row, col, (3, n, n))
            result = A.is_hermitian() if conjugate else A.is_symmetric()
            assert result.shape == (3,) and result.dtype == torch.bool
            assert result.tolist() == expected
    assert _PAIRING_CACHE.misses == 1 and _PAIRING_CACHE.hits == 3


def test_same_objects_hit_equal_copies_miss():
    val, row, col = _tridiagonal("spd")
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    assert (_PAIRING_CACHE.hits, _PAIRING_CACHE.misses, len(_PAIRING_CACHE)) == (0, 1, 1)
    assert _PAIRING_CACHE.nbytes == 4 * row.numel() * 8
    assert bool(SparseTensor(2.0 * val, row, col, (N, N)).is_symmetric())   # new values
    assert (_PAIRING_CACHE.hits, _PAIRING_CACHE.misses) == (1, 1)
    row_copy, col_copy = row.clone(), col.clone()
    assert bool(SparseTensor(val, row_copy, col_copy, (N, N)).is_symmetric())
    assert (_PAIRING_CACHE.hits, _PAIRING_CACHE.misses, len(_PAIRING_CACHE)) == (1, 2, 2)
    assert bool(SparseTensor(val, row, col, (N + 1, N + 1)).is_symmetric())  # another N
    assert (_PAIRING_CACHE.hits, _PAIRING_CACHE.misses, len(_PAIRING_CACHE)) == (1, 3, 3)
    assert bool(SparseTensor(val, row, col_copy, (N, N)).is_symmetric())     # mixed objects
    assert _PAIRING_CACHE.misses == 4


def test_index_tensors_changed_in_place_miss():
    val, row, col = _tridiagonal("spd")
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    k = int(((row == 0) & (col == 1)).nonzero()[0])
    col[k] = 2                       # (0, 1) moves to (0, 2): no longer symmetric
    assert not bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    assert (_PAIRING_CACHE.hits, _PAIRING_CACHE.misses, len(_PAIRING_CACHE)) == (0, 2, 1)
    assert not bool(SparseTensor(val, row, col, (N, N)).is_symmetric())   # stored as such
    assert (_PAIRING_CACHE.hits, _PAIRING_CACHE.nbytes) == (1, 2 * row.numel() * 8)
    col[k] = 1                       # and back
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    assert (_PAIRING_CACHE.misses, len(_PAIRING_CACHE)) == (3, 1)
    row[k], col[k] = 1, 0            # both tensors changed: a duplicate (1, 0)
    expected = _pair_match_0_4_1(val, row, col, N, False)
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric()) == expected


def test_a_change_through_data_is_detected_automatically():
    """Writes through ``.data`` do not move ``_version``, yet exact clone
    verification detects the changed pattern automatically without needing
    ``force_recompute=True``."""
    val, row, col = _tridiagonal("spd")
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    k = int(((row == 0) & (col == 1)).nonzero()[0])
    col.data[k] = 2
    assert not bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    assert not bool(SparseTensor(val, row, col, (N, N)).is_symmetric())   # entry refreshed
    assert len(_PAIRING_CACHE) == 1


def test_entries_go_with_their_index_tensors():
    val, row, col = _tridiagonal("spd")
    SparseTensor(val, row, col, (N, N)).is_symmetric()
    entry_bytes = 4 * row.numel() * 8
    assert len(_PAIRING_CACHE) == 1 and _PAIRING_CACHE.nbytes == entry_bytes
    del row
    gc.collect()
    assert len(_PAIRING_CACHE) == 0 and _PAIRING_CACHE.nbytes == 0


def test_row_is_col_goes_once():
    """``eye`` / ``diag`` pass one tensor as rows and columns: both weak
    references fire, the entry and its bytes go once (one shared clone +
    two order tensors = 3 * nnz * 8 bytes)."""
    A = SparseTensor.eye(N)
    assert A.row_indices is A.col_indices
    assert bool(A.is_symmetric())
    B = SparseTensor.diag(torch.arange(1.0, 5.0, dtype=torch.float64))
    assert bool(B.is_symmetric())
    assert len(_PAIRING_CACHE) == 2 and _PAIRING_CACHE.nbytes == 3 * (N + 4) * 8
    del A
    gc.collect()
    assert len(_PAIRING_CACHE) == 1 and _PAIRING_CACHE.nbytes == 3 * 4 * 8
    del B
    gc.collect()
    assert len(_PAIRING_CACHE) == 0 and _PAIRING_CACHE.nbytes == 0


def test_entry_limit_least_recently_used_first():
    assert _PAIRING_CACHE.max_entries == 8 and _PAIRING_CACHE.max_bytes == 512 * 2**20
    mats = [_tridiagonal("spd", n=10 + k) for k in range(9)]

    def query(k):
        val, row, col = mats[k]
        return bool(SparseTensor(val, row, col, (10 + k, 10 + k)).is_symmetric())

    for k in range(8):
        assert query(k)
    assert len(_PAIRING_CACHE) == 8 and _PAIRING_CACHE.misses == 8
    assert query(0) and _PAIRING_CACHE.hits == 1          # 0 is now the most recent
    assert query(8) and len(_PAIRING_CACHE) == 8          # evicts 1, the least recent
    assert query(0) and _PAIRING_CACHE.hits == 2
    assert query(2) and _PAIRING_CACHE.hits == 3
    assert query(1) and _PAIRING_CACHE.misses == 10       # was evicted
    assert len(_PAIRING_CACHE) == 8


def test_byte_limit():
    mats = [_tridiagonal("spd", n=20) for _ in range(3)]          # equal sizes, distinct objects
    entry_bytes = 4 * mats[0][1].numel() * 8
    _PAIRING_CACHE.max_bytes = 2 * entry_bytes + entry_bytes // 2  # two entries fit
    for val, row, col in mats:
        assert bool(SparseTensor(val, row, col, (20, 20)).is_symmetric())
        assert _PAIRING_CACHE.nbytes <= _PAIRING_CACHE.max_bytes
    assert len(_PAIRING_CACHE) == 2 and _PAIRING_CACHE.nbytes == 2 * entry_bytes
    val, row, col = mats[0]                                        # the evicted one
    assert bool(SparseTensor(val, row, col, (20, 20)).is_symmetric())
    assert _PAIRING_CACHE.misses == 4
    _PAIRING_CACHE.clear()                                         # larger than the limit
    _PAIRING_CACHE.max_bytes = entry_bytes - 1
    assert bool(SparseTensor(val, row, col, (20, 20)).is_symmetric())
    assert len(_PAIRING_CACHE) == 0 and _PAIRING_CACHE.nbytes == 0
    clone_bytes = 2 * mats[0][1].numel() * 8                       # a non-symmetric pattern
    _PAIRING_CACHE.max_bytes = clone_bytes                         # holds only index clones
    row2 = row.clone()
    row2[-1] = 0
    assert not bool(SparseTensor(val, row2, col, (20, 20)).is_symmetric())
    assert len(_PAIRING_CACHE) == 1 and _PAIRING_CACHE.nbytes == clone_bytes


def test_clear():
    val, row, col = _tridiagonal("spd")
    SparseTensor(val, row, col, (N, N)).is_symmetric()
    SparseTensor(val, row, col, (N, N)).is_symmetric()
    assert (len(_PAIRING_CACHE), _PAIRING_CACHE.hits, _PAIRING_CACHE.misses) == (1, 1, 1)
    _PAIRING_CACHE.clear()
    assert (len(_PAIRING_CACHE), _PAIRING_CACHE.nbytes, _PAIRING_CACHE.hits,
            _PAIRING_CACHE.misses) == (0, 0, 0, 0)
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    assert _PAIRING_CACHE.misses == 1


def test_inference_tensors_have_no_version_counter():
    """The premise of the inference guard, checked rather than assumed."""
    with torch.inference_mode():
        t = torch.arange(4)
    assert t.is_inference()
    with pytest.raises(RuntimeError):
        t._version


def test_index_tensors_from_inference_mode_are_not_cached():
    with torch.inference_mode():
        val, row, col = _tridiagonal("spd")
        b = _rhs(N, val.dtype)
        assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
        x = SparseTensor(val, row, col, (N, N)).solve(b)          # detects inside the block
        assert _rel(x, torch.linalg.solve(_dense(val, row, col, N), b)) < 1e-10
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())   # and outside it
    assert len(_PAIRING_CACHE) == 0 and _PAIRING_CACHE.misses == 0


def test_a_pairing_filled_in_inference_mode_serves_autograd_outside():
    val, row, col = _tridiagonal("spd")
    with torch.inference_mode():
        assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    assert len(_PAIRING_CACHE) == 1
    orders = next(iter(_PAIRING_CACHE._entries.values())).orders
    assert not any(t.is_inference() for t in orders)
    v = val.clone().requires_grad_(True)
    assert bool(SparseTensor(v, row, col, (N, N)).is_symmetric())   # indexes v with the orders
    assert _PAIRING_CACHE.hits == 1
    x = SparseTensor(v, row, col, (N, N)).solve(_rhs(N, val.dtype))
    assert _PAIRING_CACHE.hits == 2
    x.sum().backward()
    assert v.grad is not None and bool(torch.isfinite(v.grad).all())


@pytest.mark.parametrize("n", [46341, 65537])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_large_n_with_int32_indices(n, index_dtype):
    """``row * N + col`` overflowed int32 from N = 46 341 on, and from N = 65 537
    on two positions shared a key: (65 536, 1) and (1, 0), in the order below,
    were paired with the wrong partners. Tiny in nnz."""
    big = n - 1
    row = torch.tensor([1, big, 1, 0, big], dtype=index_dtype)
    col = torch.tensor([0, 1, big, 1, big], dtype=index_dtype)
    symmetric = torch.tensor([2.0, 3.0, 3.0, 2.0, 5.0], dtype=torch.float64)
    unsymmetric = torch.tensor([2.0, 3.0, 4.0, 2.0, 5.0], dtype=torch.float64)
    hermitian = torch.tensor([2 - 1j, 3 + 1j, 3 - 1j, 2 + 1j, 5], dtype=torch.complex128)
    for _ in range(2):                                              # cold, then warm
        assert bool(SparseTensor(symmetric, row, col, (n, n)).is_symmetric())
        assert not bool(SparseTensor(unsymmetric, row, col, (n, n)).is_symmetric())
        A = SparseTensor(hermitian, row, col, (n, n))
        assert bool(A.is_hermitian()) and not bool(A.is_symmetric())
        batched = SparseTensor(torch.stack([symmetric, unsymmetric]), row, col, (2, n, n))
        assert batched.is_symmetric().tolist() == [True, False]
    assert _PAIRING_CACHE.misses == 1
    forward, transpose = structural._pattern_pairing(row, col, n)
    assert torch.equal(row[forward], col[transpose]) and torch.equal(col[forward], row[transpose])


def test_threads_share_the_cache():
    mats = [_tridiagonal(kind, n=30 + k) for k, kind in enumerate(KINDS)]
    expected = [_pair_match_0_4_1(val, row, col, 30 + k, False)
                for k, (val, row, col) in enumerate(mats)]
    errors = []

    def work(k):
        try:
            val, row, col = mats[k]
            for _ in range(40):
                assert bool(SparseTensor(val, row, col, (30 + k, 30 + k)).is_symmetric()) \
                    == expected[k]
        except BaseException as exc:          # reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(len(mats))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert _PAIRING_CACHE.hits + _PAIRING_CACHE.misses == 40 * len(mats)
    assert len(_PAIRING_CACHE) == len(mats)


def test_threads_contend_for_one_key():
    """Eight threads look up and replace (``force_recompute``) the entry of one
    pattern at the same time: one entry, bytes counted once."""
    val, row, col = _tridiagonal("spd")
    entry_bytes = 4 * row.numel() * 8
    start = threading.Barrier(8)
    errors = []

    def work():
        try:
            start.wait()
            for _ in range(50):
                assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
                assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric(force_recompute=True))
        except BaseException as exc:          # reported below
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(_PAIRING_CACHE) == 1 and _PAIRING_CACHE.nbytes == entry_bytes


def test_threads_with_more_patterns_than_entries():
    """Twelve live patterns for eight entries (eviction), and in every thread
    patterns that die while the others use the cache (their entries go through
    the weak-reference callbacks)."""
    mats = [_tridiagonal("spd", n=10 + k) for k in range(12)]
    errors = []

    def work(offset):
        try:
            for _ in range(5):
                for k in range(12):
                    j = (k + offset) % 12
                    val, row, col = mats[j]
                    assert bool(SparseTensor(val, row, col, (10 + j, 10 + j)).is_symmetric())
                val, row, col = _tridiagonal("unsymmetric", n=15)    # gone at the next round
                assert not bool(SparseTensor(val, row, col, (15, 15)).is_symmetric())
        except BaseException as exc:          # reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(2 * t,)) for t in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    gc.collect()
    entries = list(_PAIRING_CACHE._entries.values())
    assert 0 < len(entries) <= 8
    assert _PAIRING_CACHE.nbytes == sum(entry.nbytes for entry in entries)
    assert all(entry.row_ref() is not None and entry.col_ref() is not None for entry in entries)


def test_an_entry_goes_when_only_col_dies():
    val, row, col = _tridiagonal("spd")
    SparseTensor(val, row, col, (N, N)).is_symmetric()
    assert len(_PAIRING_CACHE) == 1
    del col
    gc.collect()
    assert len(_PAIRING_CACHE) == 0 and _PAIRING_CACHE.nbytes == 0
    assert row.numel() == 3 * N - 2                    # row is still alive


def test_an_in_place_write_inside_inference_mode_moves_the_version():
    """Settles whether an in-place write to an ordinary (not inference) index
    tensor inside ``torch.inference_mode()`` moves its version counter, which
    is how the cache sees the change: directly, and through a base tensor."""
    val, row, col = _tridiagonal("spd")
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    k = int(((row == 0) & (col == 1)).nonzero()[0])
    version = col._version
    with torch.inference_mode():
        col[k] = 2
    assert col._version != version
    assert not bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    with torch.inference_mode():
        col[k] = 1
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    assert (_PAIRING_CACHE.hits, _PAIRING_CACHE.misses) == (0, 3)
    idx = torch.stack([row, col])
    r, c = idx[0], idx[1]
    assert bool(SparseTensor(val, r, c, (N, N)).is_symmetric())
    version = c._version
    with torch.inference_mode():
        idx[1, k] = 2
    assert c._version != version
    assert not bool(SparseTensor(val, r, c, (N, N)).is_symmetric())


def test_views_of_one_base_tensor():
    """``row, col = idx[0], idx[1]``: an in-place change of ``idx`` moves the
    version counter its views share."""
    val, row0, col0 = _tridiagonal("spd")
    idx = torch.stack([row0, col0])
    row, col = idx[0], idx[1]
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    assert (_PAIRING_CACHE.hits, _PAIRING_CACHE.misses) == (1, 1)
    k = int(((row == 0) & (col == 1)).nonzero()[0])
    idx[1, k] = 2
    assert not bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    assert _PAIRING_CACHE.misses == 2
    assert not bool(SparseTensor(val, idx[0], idx[1], (N, N)).is_symmetric())   # new objects
    assert _PAIRING_CACHE.misses == 3


def test_inference_index_tensors_with_values_that_require_grad():
    """Index tensors made in an inference block, values that require grad
    outside it: the orders computed from the indices can index the values."""
    with torch.inference_mode():
        _, row, col = _tridiagonal("spd")
    val = _tridiagonal("spd")[0].requires_grad_(True)
    assert row.is_inference() and not val.is_inference()
    assert bool(SparseTensor(val, row, col, (N, N)).is_symmetric())
    assert bool(SparseTensor(val, row, col, (N, N)).is_hermitian())
    assert len(_PAIRING_CACHE) == 0


class _NoVersionCounter(torch.Tensor):
    """A tensor wrapper whose version counter cannot be read."""

    @property
    def _version(self):
        raise RuntimeError("no version counter")


def test_index_tensors_without_a_version_counter_are_not_cached():
    val, row, col = _tridiagonal("spd")
    wrapped = col.as_subclass(_NoVersionCounter)
    assert _PAIRING_CACHE.versions(row, wrapped) is None
    for _ in range(2):
        assert bool(SparseTensor(val, row, wrapped, (N, N)).is_symmetric())
    assert len(_PAIRING_CACHE) == 0 and _PAIRING_CACHE.misses == 0


# =====================================================================
# 5. CUDA
# =====================================================================

def _hermitian_of(theta, indefinite=False, n=N):
    """A tridiagonal matrix that is Hermitian for every complex ``theta`` (a
    class-preserving map to differentiate through: cuDSS reads one triangle)."""
    device = theta.device
    k = torch.arange(n, dtype=torch.float64, device=device)
    ramp = torch.linspace(0.5, 1.5, n - 1, dtype=torch.float64, device=device)
    sign = 1.0 - 2.0 * (torch.arange(n, device=device) % 2).double() if indefinite \
        else torch.ones(n, dtype=torch.float64, device=device)
    diag = (sign * (3.0 + 0.2 * k) + 0.1 * theta.real).to(torch.complex128)
    upper = ramp * (0.6 + 0.4j) * theta
    lower = torch.conj_physical(upper)
    i = torch.arange(n, device=device)
    row = torch.cat([i, i[:-1], i[1:]])
    col = torch.cat([i, i[1:], i[:-1]])
    return torch.cat([diag, upper, lower]), row, col


@needs_cudss
@pytest.mark.parametrize("matrix_type,kind", [("hpd", "hermitian"), ("hermitian", "hermitian"),
                                              ("hermitian", "hermitian_indefinite")])
@pytest.mark.parametrize("kwargs", [{}, {"backend": "cudss"}, {"method": "cudss"}])
def test_complex_hermitian_hint_on_cudss(monkeypatch, matrix_type, kind, kwargs):
    val, row, col = _tridiagonal(kind, device="cuda")
    b = _rhs(N, val.dtype, "cuda")
    B = torch.stack([b, (2.0 - 1.0j) * b.flip(0)], dim=1)
    types = _record_generic_cudss(monkeypatch)
    seen = _Detections(monkeypatch)
    A = SparseTensor(val, row, col, (N, N))
    dense = _dense(val, row, col, N)
    x = A.solve(b, matrix_type=matrix_type, **kwargs)
    X = A.solve(B, matrix_type=matrix_type, **kwargs)
    xb = A.solve_batch(torch.stack([val, 2.0 * val]), torch.stack([b, b]),
                       matrix_type=matrix_type, **kwargs)
    assert types == [matrix_type] * 4 and seen.total == 0
    assert _rel(x, torch.linalg.solve(dense, b)) < 1e-10
    assert _rel(X, torch.linalg.solve(dense, B)) < 1e-10
    assert _rel(xb[1], torch.linalg.solve(2.0 * dense, b)) < 1e-10


@needs_cudss
@pytest.mark.parametrize("matrix_type,indefinite", [("hpd", False), ("hermitian", False),
                                                    ("hermitian", True)])
def test_complex_hermitian_hint_gradient_on_cudss(matrix_type, indefinite):
    """Gradient with respect to a complex parameter of the matrix and to ``b``,
    against the SciPy backend on the CPU (LU of the full matrix, no hint) and
    against central differences."""
    base = torch.tensor(0.8 + 0.3j, dtype=torch.complex128)

    def loss(theta, b, **kwargs):
        val, row, col = _hermitian_of(theta, indefinite)
        x = SparseTensor(val, row, col, (N, N)).solve(b, **kwargs)
        return _loss(x, _weights(N, val.dtype, val.device))

    theta_ref = base.clone().requires_grad_(True)
    b_ref = _rhs(N, torch.complex128).requires_grad_(True)
    loss(theta_ref, b_ref, backend="scipy").backward()
    theta = base.cuda().requires_grad_(True)
    b = _rhs(N, torch.complex128, "cuda").requires_grad_(True)
    loss(theta, b, matrix_type=matrix_type).backward()
    grad, reference = complex(theta.grad), complex(theta_ref.grad)
    assert abs(grad - reference) < 1e-8 * abs(reference), (grad, reference)
    assert _rel(b.grad.cpu(), b_ref.grad) < 1e-9
    h = 1e-6
    with torch.no_grad():
        t0, b0 = base.cuda(), b.detach()
        d_re = (loss(t0 + h, b0, matrix_type=matrix_type)
                - loss(t0 - h, b0, matrix_type=matrix_type)) / (2 * h)
        d_im = (loss(t0 + 1j * h, b0, matrix_type=matrix_type)
                - loss(t0 - 1j * h, b0, matrix_type=matrix_type)) / (2 * h)
    differences = complex(d_re, d_im)
    assert abs(grad - differences) < 1e-5 * abs(differences), (grad, differences)


@needs_cudss
@pytest.mark.parametrize("kind,matrix_type", [("spd", "spd"), ("indefinite", "symmetric"),
                                              ("unsymmetric", "general"), ("hermitian", "hpd"),
                                              ("hermitian", "hermitian"),
                                              ("complex_symmetric", "symmetric")])
def test_hint_and_detection_agree_on_cuda(kind, matrix_type):
    val, row, col = _tridiagonal(kind, device="cuda")
    b = _rhs(N, val.dtype, "cuda")
    detected = _solve_and_grads(lambda A, rhs: A.solve(rhs), val, row, col, b, (N, N))
    hinted = _solve_and_grads(lambda A, rhs: A.solve(rhs, matrix_type=matrix_type),
                              val, row, col, b, (N, N))
    for d, h in zip(detected, hinted):
        assert _rel(h, d) < 1e-9
    dense = _dense_solve_and_grads(val.cpu(), row.cpu(), col.cpu(), b.cpu(), N)
    for h, d in zip(hinted, dense):
        assert _rel(h.cpu(), d) < 1e-9
    values = torch.stack([val, 1.5 * val])
    B = torch.stack([b, 2.0 * b])
    A = SparseTensor(values, row, col, (2, N, N))
    assert _rel(A.solve(B, matrix_type=matrix_type), A.solve(B)) < 1e-9
    template = SparseTensor(val, row, col, (N, N))
    assert _rel(template.solve_batch(values, B, matrix_type=matrix_type),
                template.solve_batch(values, B)) < 1e-9


@needs_cudss
def test_spsolve_and_verbose_line_of_the_hermitian_route(monkeypatch, capsys):
    val, row, col = _tridiagonal("hermitian", device="cuda")
    b = _rhs(N, val.dtype, "cuda")
    types = _record_generic_cudss(monkeypatch)
    x = linear_solve.spsolve(val, row, col, (N, N), b, matrix_type="hpd")
    assert types == ["hpd"]
    assert _rel(x, torch.linalg.solve(_dense(val, row, col, N), b)) < 1e-10
    SparseTensor(val, row, col, (N, N)).solve(b, matrix_type="hermitian", verbose=True)
    out = capsys.readouterr().out
    assert "matrix_type=hermitian, backend=cudss, method=ldlh" in out


@needs_cuda
def test_pairing_cache_on_cuda():
    for kind in ("spd", "unsymmetric", "hermitian", "complex_symmetric"):
        val, row, col = _tridiagonal(kind, device="cuda")
        expected = tuple(_pair_match_0_4_1(val.cpu(), row.cpu(), col.cpu(), N, conjugate)
                         for conjugate in (False, True))
        for _ in range(2):                                         # cold, then warm
            A = SparseTensor(val, row, col, (N, N))
            assert (bool(A.is_symmetric()), bool(A.is_hermitian())) == expected
            assert A.is_symmetric().device.type == "cuda"
    assert _PAIRING_CACHE.misses == 4 and _PAIRING_CACHE.hits == 12
    gc.collect()                         # the index tensors of the first three kinds are gone
    assert len(_PAIRING_CACHE) == 1
    orders = next(iter(_PAIRING_CACHE._entries.values())).orders
    assert all(t.is_cuda for t in orders)
