"""Symmetry / definiteness detection only when it is used, the ``matrix_type`` hint,
and the pairing cache of ``is_symmetric`` / ``is_hermitian``.

Specification tests for PR 3 of the cuDSS factorisation-reuse design (section 8
with the clarifications C10, C11, C12, C18 and C19), written from the
specification alone:

* ``SparseTensor.solve`` and ``solve_batch`` run ``is_symmetric()`` /
  ``is_positive_definite()`` only when ``spsolve`` will resolve the method to
  ``"auto"`` (``method="auto"``, or ``backend="auto"`` with a bare backend name),
  or, for ``solve``, with ``verbose=True``; otherwise they pass
  ``is_symmetric=False, is_spd=False``;
* a ``matrix_type`` hint replaces detection (table of section 8 as amended by
  C11; ``"auto"`` is no hint); complex ``hermitian`` / ``hpd`` go to
  ``SparseLinearSolveCuDSS`` with that type on cuDSS with an automatic method
  (C10), and are ``general`` anywhere else;
* ``structural._PAIRING_CACHE`` keeps the pairing of entries with their
  transposes per identity of the ``row`` / ``col`` objects, bounded, released
  with the tensors (C12, C19); results stay those of a plain dense check; the
  pairing keys are int64.

Three groups: invariance tests (results that must not change) run on every
version; feature tests skip with "feature not implemented yet" while
``SparseTensor.solve`` has no ``matrix_type`` parameter or ``structural`` has no
``_PAIRING_CACHE``; CUDA tests also need CUDA and cuDSS.

Nothing private beyond what the specification names is used. Detection calls
are counted by wrapping the ``SparseTensor`` methods; the method selection and
the dispatch are observed by wrapping ``linear_solve.select_method`` /
``spsolve`` and by replacing the autograd functions of ``linear_solve`` with
recording stand-ins (the cuDSS branch is followed on the CPU with tensors that
report ``is_cuda``); a pairing-cache hit is told from a miss by counting sort
calls (``torch.overrides.TorchFunctionMode``): a miss pairs entries by sorting,
a hit "only gathers and compares the values". Where the specification needed a
reading, the test's docstring says "Reading: ...".
"""
from __future__ import annotations

import gc
import importlib
import inspect
import re
import sys
import threading
import weakref

import pytest
import torch

from torch_sla import SparseTensor

ls = importlib.import_module("torch_sla.linear_solve")
_backends = importlib.import_module("torch_sla.backends")
_linalg = importlib.import_module("torch_sla.sparse_tensor.linalg")
_structural = importlib.import_module("torch_sla.sparse_tensor.structural")
_convert = importlib.import_module("torch_sla.sparse_tensor.convert")

try:
    from torch.overrides import TorchFunctionMode
except ImportError:  # pragma: no cover - torch without function modes
    TorchFunctionMode = object


# =====================================================================
# Guards
# =====================================================================

def _accepts(fn, name):
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


HAS_HINT = _accepts(_linalg.solve, "matrix_type") or _accepts(SparseTensor.solve, "matrix_type")
HAS_PAIRING_CACHE = hasattr(_structural, "_PAIRING_CACHE")
HAS_FUNCTION_MODE = TorchFunctionMode is not object

NOT_YET = "feature not implemented yet"
needs_hint = pytest.mark.skipif(not HAS_HINT, reason=NOT_YET)
needs_pairing_cache = pytest.mark.skipif(not HAS_PAIRING_CACHE, reason=NOT_YET)
needs_function_mode = pytest.mark.skipif(not HAS_FUNCTION_MODE,
                                         reason="needs torch.overrides.TorchFunctionMode")
needs_cudss = pytest.mark.skipif(
    not (torch.cuda.is_available() and _backends.is_cudss_available()),
    reason="needs CUDA and cuDSS (nvmath-python)")


def _available_memory():
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


_MEMORY = _available_memory()
needs_memory = pytest.mark.skipif(_MEMORY is not None and _MEMORY < 6 * 2 ** 30,
                                  reason="needs about 4 GiB of free memory")


# =====================================================================
# Matrices
# =====================================================================

N = 12
COMPLEX_KINDS = ("herm", "herm_indef", "csym", "cgen", "creal")

# (is_symmetric, is_spd) that solve() derives by detection, unchanged since 0.4.1;
# a complex matrix never takes the SPD branch.
DETECTED = {
    "spd": (True, True),
    "sym_indef": (True, False),
    "unsym": (False, False),
    "herm": (False, False),
    "herm_indef": (False, False),
    "csym": (True, False),
    "cgen": (False, False),
    "creal": (True, False),
}


def _matrix(kind, n=N, device="cpu", index_dtype=torch.int64):
    """A strictly diagonally dominant tridiagonal matrix, COO without duplicates, entries
    in the order diagonal (0..n-1), upper (i, i+1) (n..2n-2), lower (i+1, i) (2n-1..3n-3).

    spd: real SPD; sym_indef: real symmetric indefinite; unsym: real unsymmetric;
    herm / herm_indef: complex Hermitian, positive definite / indefinite; csym: complex
    symmetric (Gershgorin-positive real part); cgen: complex general; creal: complex dtype,
    real SPD values.
    """
    i = torch.arange(n)
    row = torch.cat([i, i[:-1], i[1:]]).to(device=device, dtype=index_dtype)
    col = torch.cat([i, i[1:], i[:-1]]).to(device=device, dtype=index_dtype)
    k = torch.arange(n, dtype=torch.float64)
    ramp = torch.linspace(0.5, 1.5, n - 1, dtype=torch.float64)
    indefinite = 3.0 * (-1.0) ** k + 0.05 * k
    if kind == "spd":
        diag, upper, lower = 4.0 + 0.1 * k, -0.8 * ramp, -0.8 * ramp
    elif kind == "sym_indef":
        diag, upper, lower = indefinite, -0.5 * ramp, -0.5 * ramp
    elif kind == "unsym":
        diag, upper, lower = 4.0 + 0.1 * k, -1.0 * ramp, 0.5 * ramp
    elif kind in ("herm", "herm_indef"):
        diag = (4.0 + 0.1 * k) if kind == "herm" else indefinite
        upper = ramp * (0.6 + 0.4j)
        lower = upper.conj()
    elif kind == "csym":
        diag, upper = (4.0 + 0.1 * k) + 0.7j, ramp * (1.0 + 0.5j)
        lower = upper
    elif kind == "cgen":
        diag, upper, lower = (4.0 + 0.1 * k) + 0.3j, ramp * (1.0 + 0.5j), ramp * (-0.4 + 0.9j)
    elif kind == "creal":
        diag, upper, lower = 4.0 + 0.1 * k, -0.8 * ramp, -0.8 * ramp
    else:
        raise ValueError(kind)
    dtype = torch.complex128 if kind in COMPLEX_KINDS else torch.float64
    val = torch.cat([t.to(dtype) for t in (diag, upper, lower)]).to(device)
    return val, row, col, n


def _rhs(n, dtype, device="cpu"):
    base = torch.linspace(1.0, 2.0, n, dtype=torch.float64, device=device)
    if dtype.is_complex:
        return (base * (1.0 - 0.3j)).to(dtype)
    return base.to(dtype)


def _loss(x):
    w = torch.linspace(-1.0, 1.0, x.numel(), dtype=torch.float64, device=x.device).reshape(x.shape)
    if x.is_complex():
        w = w * (0.5 + 1.0j)
    return (x * w).sum().abs() ** 2


def _plain(t):
    if isinstance(t, torch.Tensor) and type(t) is not torch.Tensor:
        return t.as_subclass(torch.Tensor)
    return t


def _dense(val, row, col, n):
    val, row, col = _plain(val), _plain(row), _plain(col)
    return torch.zeros(n, n, dtype=val.dtype, device=val.device).index_put(
        (row.long(), col.long()), val, accumulate=True)


def _relerr(x, reference):
    x, reference = _plain(x).detach(), _plain(reference).detach()
    assert x.shape == reference.shape, (x.shape, reference.shape)
    return float((x - reference).abs().max() / reference.abs().max())


def _tolerance(backend="auto", method="auto"):
    """Relative accuracy expected of a solve: direct 1e-10; PyTorch Krylov (rtol 1e-10)
    1e-6; SciPy Krylov 1e-4 (torch-sla passes only ``atol``, SciPy's default ``rtol=1e-5``
    applies)."""
    if backend == "pytorch" or method.startswith("pytorch"):
        return 1e-6
    if method.split("_")[-1] in ("cg", "bicgstab", "gmres", "minres"):
        return 1e-4
    return 1e-10


class _CudaLooking(torch.Tensor):
    """A CPU tensor that reports ``is_cuda``: the cuDSS branch of ``spsolve`` is followed on
    the CPU while its autograd functions are replaced by stand-ins."""

    @property
    def is_cuda(self):
        return True


def _cuda_looking(t):
    return t.as_subclass(_CudaLooking)


def _cuda_looking_matrix(kind):
    val, row, col, n = _matrix(kind)
    return _cuda_looking(val), _cuda_looking(row), _cuda_looking(col), n


# =====================================================================
# Entry points
# =====================================================================

ENTRIES = ("solve", "batched", "solve_batch", "solve_batch_1d")
CALLS = {"solve": 1, "batched": 2, "solve_batch": 2, "solve_batch_1d": 1}   # spsolve calls


def _template_values(val):
    """Values for the template of ``solve_batch``: same dtype, unsymmetric and indefinite,
    so that a decision taken from the template instead of ``values`` shows."""
    plain = _plain(val)
    out = torch.linspace(-1.0, 2.0, plain.numel(), dtype=torch.float64)
    if plain.is_complex():
        out = out * (1.0 + 0.5j)
    return out.to(plain.dtype)


def _reference_solution(vals, row, col, n, bs):
    vals, bs = _plain(vals).detach(), _plain(bs).detach()
    with torch.no_grad():
        if vals.dim() == 1:
            return torch.linalg.solve(_dense(vals, row, col, n), bs)
        return torch.stack([torch.linalg.solve(_dense(v, row, col, n), bb)
                            for v, bb in zip(vals, bs)])


def _run(entry, val, row, col, n, **kwargs):
    """Solve through ``entry``; returns ``(x, dense reference)``.

    solve: ``A.solve(b)``; batched: a SparseTensor with a batch dimension of 2;
    solve_batch: ``template.solve_batch(values [2, nnz], b [2, n])``;
    solve_batch_1d: ``template.solve_batch(values [nnz], b [n])``.
    """
    b = _rhs(n, _plain(val).dtype)
    if isinstance(val, _CudaLooking):
        b = _cuda_looking(b)
    shape = (n, n)
    if entry in ("solve", "solve_batch_1d"):
        vals, bs = val, b
    else:
        vals, bs = torch.stack([val, 1.5 * val]), torch.stack([b, 2.0 * b])
    if entry == "solve":
        x = SparseTensor(val, row, col, shape).solve(b, **kwargs)
    elif entry == "batched":
        x = SparseTensor(vals, row, col, (2,) + shape).solve(bs, **kwargs)
    else:
        template = SparseTensor(_template_values(val), row, col, shape)
        x = template.solve_batch(vals, bs, **kwargs)
    return x, _reference_solution(vals, row, col, n, bs)


# =====================================================================
# Observation: detection calls, method selection, dispatch
# =====================================================================

_DETECTION = ("is_symmetric", "is_hermitian", "is_positive_definite", "_check_pair_match",
              "_check_pd_gershgorin", "_check_pd_cholesky", "_check_pd_eigenvalue")


@pytest.fixture
def detection_calls(monkeypatch):
    """Names of the detection routines called (class methods and the module functions
    behind them)."""
    calls = []

    def counting(name, original):
        def wrapper(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)
        return wrapper

    for name in _DETECTION:
        if hasattr(SparseTensor, name):
            monkeypatch.setattr(SparseTensor, name, counting(name, getattr(SparseTensor, name)))
        if hasattr(_structural, name):
            monkeypatch.setattr(_structural, name, counting(name, getattr(_structural, name)))
    monkeypatch.setattr(SparseTensor, "detect_matrix_type",
                        counting("detect_matrix_type", SparseTensor.detect_matrix_type))
    if hasattr(_convert, "detect_matrix_type"):
        monkeypatch.setattr(_convert, "detect_matrix_type",
                            counting("detect_matrix_type", _convert.detect_matrix_type))
    return calls


# linear_solve function -> (tag, (position, name) of its method / matrix-type argument)
_FUNCTIONS = {
    "SparseLinearSolveScipySuperLU": ("scipy", (5, "method")),
    "SparseLinearSolvePyTorch": ("pytorch", (5, "method")),
    "SparseLinearSolveCuDSS": ("cudss", (5, "matrix_type")),
    "SparseLinearSolveCuDSSLU": ("cudss_lu", None),
    "SparseLinearSolveCuDSSCholesky": ("cudss_cholesky", None),
    "SparseLinearSolveCuDSSLDLT": ("cudss_ldlt", None),
}


def _argument(args, kwargs, index):
    if index is None:
        return None
    position, name = index
    return args[position] if len(args) > position else kwargs.get(name)


class _Probe:
    def __init__(self):
        self.selected = []   # (backend, is_symmetric, is_spd) given to select_method
        self.spsolve = []    # arguments given explicitly to each spsolve call
        self.applied = []    # (function tag, its method / matrix type) finally applied

    def reset(self):
        del self.selected[:], self.spsolve[:], self.applied[:]


def _recording(probe, tag, index, original):
    def apply(*args, **kwargs):
        probe.applied.append((tag, _argument(args, kwargs, index)))
        return original(*args, **kwargs)
    return apply


def _stand_in(probe, tag, index):
    class StandIn:
        @staticmethod
        def apply(*args, **kwargs):
            probe.applied.append((tag, _argument(args, kwargs, index)))
            names = ("val", "row", "col", "shape", "b")
            given = dict(zip(names, args))
            given.update({k: v for k, v in kwargs.items() if k in names})
            val, row, col, shape, b = (given[k] for k in names)
            with torch.no_grad():
                return torch.linalg.solve(_dense(val, row, col, shape[0]), _plain(b))

    StandIn.__name__ = StandIn.__qualname__ = "StandIn_" + tag
    return StandIn


def _install_probe(monkeypatch, stand_ins):
    probe = _Probe()
    real_select = ls.select_method
    select_signature = inspect.signature(real_select)

    def select_method(*args, **kwargs):
        bound = select_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        probe.selected.append((a["backend"], bool(a["is_symmetric"]), bool(a["is_spd"])))
        return real_select(*args, **kwargs)

    monkeypatch.setattr(ls, "select_method", select_method)

    real_spsolve = ls.spsolve
    spsolve_signature = inspect.signature(real_spsolve)

    def spsolve(*args, **kwargs):
        probe.spsolve.append(dict(spsolve_signature.bind(*args, **kwargs).arguments))
        return real_spsolve(*args, **kwargs)

    monkeypatch.setattr(ls, "spsolve", spsolve)
    monkeypatch.setattr(_linalg, "spsolve", spsolve, raising=False)

    for name, (tag, index) in _FUNCTIONS.items():
        if stand_ins:
            monkeypatch.setattr(ls, name, _stand_in(probe, tag, index))
        else:
            cls = getattr(ls, name)
            monkeypatch.setattr(cls, "apply", _recording(probe, tag, index, cls.apply))
    return probe


@pytest.fixture
def probe(monkeypatch):
    """Selection and dispatch recorded; the autograd functions replaced by dense stand-ins."""
    return _install_probe(monkeypatch, stand_ins=True)


@pytest.fixture
def solving_probe(monkeypatch):
    """Selection and dispatch recorded; the real solvers run."""
    return _install_probe(monkeypatch, stand_ins=False)


@pytest.fixture
def fake_cudss(monkeypatch):
    """cuDSS reported available (with ``probe``, nothing reaches it)."""
    monkeypatch.setattr(_backends, "_cudss_available", True)


# =====================================================================
# Observation: pairing-cache hits and released tensors
# =====================================================================

class _SortCounter(TorchFunctionMode):
    """Counts the sort-like torch calls made inside the block."""

    NAMES = frozenset({"argsort", "sort", "msort", "unique", "unique_consecutive",
                       "searchsorted", "lexsort", "_unique", "_unique2", "topk", "kthvalue"})

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if getattr(func, "__name__", None) in self.NAMES:
            self.count += 1
        return func(*args, **(kwargs or {}))


class _TensorRecorder(TorchFunctionMode):
    """Weak references to every tensor of at least ``min_numel`` elements that a torch
    call returns inside the block."""

    def __init__(self, min_numel):
        super().__init__()
        self.min_numel = min_numel
        self.refs = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self._record(out)
        return out

    def _record(self, out):
        if isinstance(out, torch.Tensor):
            if out.numel() >= self.min_numel:
                self.refs.append(weakref.ref(out))
        elif isinstance(out, (tuple, list)):
            for item in out:
                self._record(item)


def _sorts(fn):
    """Sort calls made by ``fn()``: > 0 for a pairing-cache miss, 0 for a hit."""
    counter = _SortCounter()
    with counter:
        fn()
    return counter.count


def _query(vals, row, col, n, name="is_symmetric", **kwargs):
    """``name`` of a fresh SparseTensor on these objects (its own result cache is empty)."""
    return bool(getattr(SparseTensor(vals, row, col, (n, n)), name)(**kwargs))


@pytest.fixture
def pairing_cache():
    cache = _structural._PAIRING_CACHE
    cache.clear()
    yield cache
    cache.clear()


# =====================================================================
# Reference for is_symmetric / is_hermitian
# =====================================================================

def _reference_pair_match(vals, row, col, shape, conjugate, atol=1e-8, rtol=1e-5):
    """The check of 0.4.1, done densely: square; the set of stored (i, j) equal to its
    transpose; ``|a_ij - op(a_ji)| <= atol + rtol |a_ij|`` at every stored (i, j), with
    ``op`` the conjugation for Hermitian. Inputs without duplicate entries."""
    M, N_ = shape[-2], shape[-1]
    batch_shape = tuple(shape[:-2])
    vals = vals.detach().cpu()
    row, col = row.cpu().long(), col.cpu().long()
    flat = vals.reshape(-1, row.numel())
    out = []
    if M != N_:
        out = [False] * flat.shape[0]
    else:
        pairs = list(zip(row.tolist(), col.tolist()))
        structurally = sorted(pairs) == sorted((c, r) for r, c in pairs)
        stored = torch.zeros(N_, N_, dtype=torch.bool)
        stored[row, col] = True
        for v in flat:
            if not structurally:
                out.append(False)
                continue
            dense = torch.zeros(N_, N_, dtype=v.dtype).index_put((row, col), v)
            other = dense.transpose(0, 1)
            if conjugate:
                other = other.conj()
            ok = ((dense - other).abs() <= atol + rtol * dense.abs())[stored].all()
            out.append(bool(ok))
    return torch.tensor(out, dtype=torch.bool).reshape(batch_shape)


def _assert_same(result, expected):
    assert isinstance(result, torch.Tensor) and result.dtype == torch.bool, result
    assert tuple(result.shape) == tuple(expected.shape), (result.shape, expected.shape)
    assert torch.equal(result.cpu(), expected), (result, expected)


def _shuffled(vals, row, col, seed):
    perm = torch.randperm(row.numel(), generator=torch.Generator().manual_seed(seed))
    return vals[..., perm], row[perm], col[perm]


PAIR_CASES = (
    "spd", "unsym", "herm", "herm_indef", "csym", "cgen", "creal",
    "within_tolerance", "outside_tolerance_one_way", "structurally_unsymmetric",
    "explicit_zero_pair", "explicit_zero_unpaired", "hermitian_imaginary_diagonal",
    "eye_row_is_col", "batched_real", "batched_complex", "non_square", "one_by_one",
    "trailing_empty_rows", "int32_indices", "float32",
)


def _pair_case(name):
    """(vals, row, col, shape) of a named case; no duplicate entries."""
    if name in DETECTED:
        val, row, col, n = _matrix(name)
        val, row, col = _shuffled(val, row, col, seed=len(name))
        return val, row, col, (n, n)
    if name in ("within_tolerance", "outside_tolerance_one_way", "explicit_zero_pair"):
        val, row, col, n = _matrix("spd")
        val = val.clone()
        upper, lower = n, 2 * n - 1          # the entries (0, 1) and (1, 0)
        if name == "within_tolerance":
            val[lower] = val[upper] + 0.5 * (1e-8 + 1e-5 * abs(float(val[upper])))
        elif name == "outside_tolerance_one_way":
            # passes against the tolerance of the larger entry, fails against the smaller's
            val[upper], val[lower] = 1000.0, 1000.0 + 0.01000006
        else:
            val[upper], val[lower] = 0.0, 0.0
        return val, row, col, (n, n)
    if name in ("structurally_unsymmetric", "explicit_zero_unpaired"):
        n = 8
        i = torch.arange(n)
        if name == "structurally_unsymmetric":
            row, col = torch.cat([i, i[:-1]]), torch.cat([i, i[1:]])
        else:
            row, col = torch.cat([i, torch.tensor([0])]), torch.cat([i, torch.tensor([2])])
        val = torch.linspace(1.0, 2.0, row.numel(), dtype=torch.float64)
        if name == "explicit_zero_unpaired":
            val[-1] = 0.0
        return val, row, col, (n, n)
    if name == "hermitian_imaginary_diagonal":
        val, row, col, n = _matrix("herm")
        val = val.clone()
        val[3] = val[3] + 0.1j
        return val, row, col, (n, n)
    if name == "eye_row_is_col":
        A = SparseTensor.eye(6, dtype=torch.complex128)
        return A.values, A.row_indices, A.col_indices, (6, 6)
    if name == "batched_real":
        sym, row, col, n = _matrix("spd")
        uns = _matrix("unsym")[0]
        return torch.stack([sym, uns, 2.0 * sym]), row, col, (3, n, n)
    if name == "batched_complex":
        mats = [_matrix(k)[0] for k in ("herm", "csym", "creal", "cgen")]
        _, row, col, n = _matrix("herm")
        return torch.stack(mats).reshape(2, 2, -1), row, col, (2, 2, n, n)
    if name == "non_square":
        row, col = torch.tensor([0, 1, 2, 0]), torch.tensor([0, 1, 2, 4])
        return torch.ones(4, dtype=torch.float64), row, col, (3, 5)
    if name == "one_by_one":
        idx = torch.tensor([0])
        return torch.tensor([2.0 + 0.5j], dtype=torch.complex128), idx, idx.clone(), (1, 1)
    if name == "trailing_empty_rows":
        val, row, col, n = _matrix("csym", n=4)
        return val, row, col, (10, 10)
    if name == "int32_indices":
        val, row, col, n = _matrix("csym", index_dtype=torch.int32)
        val, row, col = _shuffled(val, row, col, seed=3)
        return val, row, col, (n, n)
    if name == "float32":
        val, row, col, n = _matrix("spd")
        return val.to(torch.float32), row, col, (n, n)
    raise ValueError(name)


# =====================================================================
# A. Invariance: what must not change (runs on every version)
# =====================================================================

_PLAIN_CALLS = [{}, {"backend": "scipy"}, {"method": "lu"}, {"method": "scipy_lu"},
                {"verbose": True}]
_PLAIN_IDS = ["default", "backend_scipy", "method_lu", "scipy_lu", "verbose"]


@pytest.mark.parametrize("call", _PLAIN_CALLS, ids=_PLAIN_IDS)
@pytest.mark.parametrize("kind", ["spd", "sym_indef", "unsym", "herm", "herm_indef", "csym",
                                  "cgen"])
def test_solution_and_gradients_without_hint_match_dense(kind, call, capsys):
    """Without ``matrix_type`` the solution and the gradients with respect to the values
    and ``b`` equal those of a dense solve, whether detection runs or not."""
    val0, row, col, n = _matrix(kind)
    val = val0.clone().requires_grad_(True)
    b = _rhs(n, val0.dtype).requires_grad_(True)
    x = SparseTensor(val, row, col, (n, n)).solve(b, **call)
    _loss(x).backward()
    val_ref = val0.clone().requires_grad_(True)
    b_ref = _rhs(n, val0.dtype).requires_grad_(True)
    x_ref = torch.linalg.solve(_dense(val_ref, row, col, n), b_ref)
    _loss(x_ref).backward()
    assert _relerr(x, x_ref) < 1e-10
    assert _relerr(val.grad, val_ref.grad) < 1e-9
    assert _relerr(b.grad, b_ref.grad) < 1e-9


@pytest.mark.parametrize("call", [{"backend": "pytorch"}, {"method": "pytorch"}],
                         ids=["backend_pytorch", "method_pytorch"])
@pytest.mark.parametrize("kind", ["spd", "unsym"])
def test_iterative_solution_without_hint_matches_dense(kind, call):
    """The PyTorch backend with an automatic method (CG for SPD, BiCGStab otherwise)."""
    val0, row, col, n = _matrix(kind)
    val = val0.clone().requires_grad_(True)
    x = SparseTensor(val, row, col, (n, n)).solve(_rhs(n, val0.dtype), **call)
    _loss(x).backward()
    val_ref = val0.clone().requires_grad_(True)
    x_ref = torch.linalg.solve(_dense(val_ref, row, col, n), _rhs(n, val0.dtype))
    _loss(x_ref).backward()
    assert _relerr(x, x_ref) < 1e-6
    assert _relerr(val.grad, val_ref.grad) < 1e-5


@pytest.mark.parametrize("kind", ["spd", "herm", "csym"])
def test_several_right_hand_sides_without_hint(kind):
    val0, row, col, n = _matrix(kind)
    b0 = torch.stack([_rhs(n, val0.dtype) * (j + 1) + j for j in range(3)], dim=1)
    val = val0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    x = SparseTensor(val, row, col, (n, n)).solve(b)
    _loss(x).backward()
    val_ref = val0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True)
    x_ref = torch.linalg.solve(_dense(val_ref, row, col, n), b_ref)
    _loss(x_ref).backward()
    assert _relerr(x, x_ref) < 1e-10
    assert _relerr(val.grad, val_ref.grad) < 1e-9
    assert _relerr(b.grad, b_ref.grad) < 1e-9


@pytest.mark.parametrize("kind", ["spd", "sym_indef", "unsym", "herm", "csym"])
def test_batched_tensor_without_hint(kind):
    """A SparseTensor with batch shape (2, 3): solutions and gradients per element."""
    val0, row, col, n = _matrix(kind)
    scales = torch.tensor([[1.0, 1.5, 2.0], [0.8, 1.2, 3.0]], dtype=torch.float64)
    vals0 = val0 * scales[..., None]
    b0 = torch.stack([_rhs(n, val0.dtype) * (j + 1) for j in range(6)]).reshape(2, 3, n)
    vals = vals0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    x = SparseTensor(vals, row, col, (2, 3, n, n)).solve(b)
    _loss(x).backward()
    vals_ref = vals0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True)
    x_ref = torch.stack([torch.linalg.solve(_dense(v, row, col, n), bb) for v, bb in
                         zip(vals_ref.reshape(6, -1), b_ref.reshape(6, n))]).reshape(2, 3, n)
    _loss(x_ref).backward()
    assert _relerr(x, x_ref) < 1e-10
    assert _relerr(vals.grad, vals_ref.grad) < 1e-9
    assert _relerr(b.grad, b_ref.grad) < 1e-9


@pytest.mark.parametrize("kind", ["spd", "unsym", "herm", "csym"])
def test_solve_batch_without_hint(kind):
    val0, row, col, n = _matrix(kind)
    vals0 = torch.stack([val0, 1.5 * val0, 0.7 * val0])
    b0 = torch.stack([_rhs(n, val0.dtype) * (j + 1) for j in range(3)])
    vals = vals0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    x = SparseTensor(_template_values(val0), row, col, (n, n)).solve_batch(vals, b)
    _loss(x).backward()
    vals_ref = vals0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True)
    x_ref = torch.stack([torch.linalg.solve(_dense(v, row, col, n), bb)
                         for v, bb in zip(vals_ref, b_ref)])
    _loss(x_ref).backward()
    assert _relerr(x, x_ref) < 1e-10
    assert _relerr(vals.grad, vals_ref.grad) < 1e-9
    assert _relerr(b.grad, b_ref.grad) < 1e-9


_AUTO_ROUTES = [("pytorch", "auto"), ("auto", "pytorch"), ("auto", "pytorch_auto")]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("backend, method", _AUTO_ROUTES,
                         ids=["backend_pytorch", "method_pytorch", "method_pytorch_auto"])
@pytest.mark.parametrize("kind", ["spd", "sym_indef", "unsym", "herm", "csym", "creal"])
def test_method_choice_without_hint_is_unchanged(entry, backend, method, kind, probe):
    """Without a hint the automatic method is chosen from detection as in 0.4.1 (CG for a
    real SPD matrix, BiCGStab otherwise; a complex matrix never counts as SPD), for
    ``solve``, a batched tensor and ``solve_batch``, which reads its ``values`` argument
    (the template here is unsymmetric and indefinite).

    Reading (section 8): detection runs when "the method that spsolve will resolve is
    auto". The enumeration after "that is" omits a combined name whose method part is
    ``auto`` (``"pytorch_auto"``), which spsolve resolves to "auto"; the general rule is
    taken.
    """
    val, row, col, n = _matrix(kind)
    _run(entry, val, row, col, n, backend=backend, method=method)
    expected = DETECTED[kind]
    assert probe.selected == [("pytorch",) + expected] * CALLS[entry]
    assert probe.applied == [("pytorch", "cg" if expected[1] else "bicgstab")] * CALLS[entry]


@pytest.mark.parametrize("template_kind, values_kind", [("spd", "unsym"), ("unsym", "spd")])
def test_solve_batch_detection_reads_the_values_argument(template_kind, values_kind, probe):
    """``solve_batch`` decides from ``values`` (the argument), not from ``self.values``."""
    template, row, col, n = _matrix(template_kind)
    val = _matrix(values_kind)[0]
    SparseTensor(template, row, col, (n, n)).solve_batch(
        torch.stack([val, 2.0 * val]), torch.stack([_rhs(n, val.dtype)] * 2), backend="pytorch")
    assert probe.selected == [("pytorch",) + DETECTED[values_kind]] * 2


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("method", ["auto", "lu", "scipy_lu"])
@pytest.mark.parametrize("kind", ["spd", "sym_indef", "unsym", "csym", "creal"])
def test_verbose_line_reports_detection_without_hint(kind, method, batched, capsys):
    """With ``verbose=True`` and no hint, ``solve`` detects also for a named method and the
    line shows what detection found."""
    val, row, col, n = _matrix(kind)
    _run("batched" if batched else "solve", val, row, col, n, method=method, verbose=True)
    out = capsys.readouterr().out
    sym, spd = DETECTED[kind]
    assert f"symmetric={sym}" in out and f"spd={spd}" in out, out


@pytest.mark.parametrize("first", ["is_symmetric", "is_hermitian"])
@pytest.mark.parametrize("case", PAIR_CASES)
def test_symmetry_queries_match_a_dense_check_cold_and_warm(case, first):
    """``is_symmetric`` / ``is_hermitian`` equal a plain dense check of the 0.4.1 rule, the
    first query with an empty pairing cache, the second (the other query, on a new
    SparseTensor over the same index objects) served from the entry the first made (no
    sort, checked when the cache exists). Same dtype and shape of the result as 0.4.1."""
    vals, row, col, shape = _pair_case(case)
    second = "is_hermitian" if first == "is_symmetric" else "is_symmetric"
    expected = {"is_symmetric": _reference_pair_match(vals, row, col, shape, False),
                "is_hermitian": _reference_pair_match(vals, row, col, shape, True)}
    if HAS_PAIRING_CACHE:
        _structural._PAIRING_CACHE.clear()
    _assert_same(getattr(SparseTensor(vals, row, col, shape), first)(), expected[first])
    warm = []

    def query():
        warm.append(getattr(SparseTensor(vals, row, col, shape), second)())

    if HAS_PAIRING_CACHE and HAS_FUNCTION_MODE:
        assert _sorts(query) == 0, "the second query is served by the entry of the first"
    else:
        query()
    _assert_same(warm[0], expected[second])


@pytest.mark.parametrize("atol, rtol", [(1e-3, 0.0), (0.0, 1e-3), (1e-12, 1e-12)])
def test_tolerances_apply_with_a_warm_pairing(atol, rtol):
    """Tolerances act on the value comparison, also when the pairing comes from the cache."""
    val, row, col, n = _matrix("herm")
    val = val.clone()
    val[n] = val[n] + 5e-4                       # (0, 1) moves away from conj(a_10)
    shape = (n, n)
    if HAS_PAIRING_CACHE:
        _structural._PAIRING_CACHE.clear()
    SparseTensor(val, row, col, shape).is_symmetric()                    # fills the entry
    for name, conjugate in (("is_hermitian", True), ("is_symmetric", False)):
        result = getattr(SparseTensor(val, row, col, shape), name)(atol=atol, rtol=rtol)
        _assert_same(result, _reference_pair_match(val, row, col, shape, conjugate, atol, rtol))


# =====================================================================
# B. Detection only when its result is used
# =====================================================================

_NAMED = [("auto", "lu"), ("scipy", "lu"), ("scipy", "cg"), ("pytorch", "cg"),
          ("pytorch", "bicgstab"), ("auto", "scipy_lu"), ("auto", "pytorch_cg"),
          ("auto", "pytorch_bicgstab")]


@needs_hint
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("backend, method", _NAMED, ids=[f"{b}-{m}" for b, m in _NAMED])
def test_no_detection_for_a_named_method(entry, backend, method, detection_calls,
                                         solving_probe):
    """A named method (also as a combined ``backend_method`` name): no detection call,
    ``is_symmetric=False, is_spd=False`` passed, no method selection, the right solution."""
    val, row, col, n = _matrix("spd")
    x, reference = _run(entry, val, row, col, n, backend=backend, method=method)
    assert detection_calls == []
    assert solving_probe.selected == []
    assert len(solving_probe.spsolve) == CALLS[entry]
    for call in solving_probe.spsolve:
        assert not call.get("is_symmetric", False) and not call.get("is_spd", False), call
    assert _relerr(x, reference) < _tolerance(backend, method)


_AUTO = [("auto", "auto"), ("scipy", "auto"), ("pytorch", "auto"), ("auto", "scipy"),
         ("auto", "pytorch")]


@needs_hint
@pytest.mark.parametrize("hint", [None, "auto"], ids=["no_hint", "hint_auto"])
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("backend, method", _AUTO, ids=[f"{b}-{m}" for b, m in _AUTO])
def test_detection_when_the_method_resolves_to_auto(entry, backend, method, hint,
                                                    detection_calls, solving_probe):
    """``method="auto"`` or a bare backend name with ``backend="auto"``: detection runs and
    its result reaches the method selection; ``matrix_type="auto"`` is the same as none."""
    val, row, col, n = _matrix("spd")
    kwargs = {} if hint is None else {"matrix_type": hint}
    x, reference = _run(entry, val, row, col, n, backend=backend, method=method, **kwargs)
    assert detection_calls, "no detection call"
    resolved = "pytorch" if "pytorch" in (backend, method) else "scipy"
    assert solving_probe.selected == [(resolved, True, True)] * CALLS[entry]
    assert _relerr(x, reference) < _tolerance(backend, method)


@needs_hint
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("backend, method", [("auto", "lu"), ("scipy", "lu"), ("pytorch", "cg"),
                                             ("auto", "scipy_lu")])
def test_verbose_runs_detection_for_a_named_method(batched, backend, method, detection_calls,
                                                   capsys):
    """``solve(verbose=True)`` without a hint detects, also for a named method."""
    val, row, col, n = _matrix("spd")
    _run("batched" if batched else "solve", val, row, col, n, backend=backend, method=method,
         verbose=True)
    assert detection_calls, "no detection call"
    out = capsys.readouterr().out
    assert "symmetric=True" in out and "spd=True" in out, out


@needs_hint
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("hint", ["general", "symmetric", "spd", "hermitian", "hpd"])
@pytest.mark.parametrize("backend, method", [("auto", "auto"), ("scipy", "lu"),
                                             ("auto", "pytorch_cg"), ("auto", "scipy")])
def test_no_detection_with_a_hint(entry, hint, backend, method, detection_calls):
    """A hint replaces detection, whatever the method."""
    val, row, col, n = _matrix("spd")
    x, reference = _run(entry, val, row, col, n, backend=backend, method=method,
                        matrix_type=hint)
    assert detection_calls == []
    assert _relerr(x, reference) < _tolerance(backend, method)


# =====================================================================
# C. The hint table (section 8, C10, C11, C18)
# =====================================================================

HINTS = ("general", "symmetric", "spd", "hermitian", "hpd")
DTYPES = [torch.float64, torch.complex128]


def _hint_kind(hint, dtype):
    """The matrix a hint is tried on: where possible one whose detected class differs from
    the hint, so that a hint that is not trusted, or detection run anyway, shows."""
    if not dtype.is_complex:
        return "spd" if hint == "general" else "unsym"
    return {"general": "csym", "symmetric": "cgen"}.get(hint, "herm")


def _table_flags(hint, complex_values):
    """(is_symmetric, is_spd) for the method selection: section 8 with C11 (complex
    ``hermitian`` / ``hpd`` outside cuDSS with an automatic method are ``general``)."""
    if complex_values and hint in ("hermitian", "hpd"):
        return (False, False)
    return {"general": (False, False), "symmetric": (True, False), "spd": (True, True),
            "hermitian": (True, False), "hpd": (True, True)}[hint]


@needs_hint
@pytest.mark.parametrize("backend", ["pytorch", "scipy"])
@pytest.mark.parametrize("hint", HINTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=["real", "complex"])
@pytest.mark.parametrize("entry", ENTRIES)
def test_hint_table_method_selection(entry, dtype, hint, backend, probe, detection_calls):
    """Each row of the table on a backend other than cuDSS with an automatic method: what
    the method selection receives, the method applied, and what ``spsolve`` is given (the
    flags of the table and, C18, ``matrix_type`` = the hint).

    Reading (C18): "pass matrix_type on to spsolve for every hint" means the hint string
    as the caller gave it. For complex ``hermitian`` / ``hpd`` only the method selection
    is checked (C11 says "for the method selection"; which flags spsolve itself gets is
    not specified).
    """
    val, row, col, n = _matrix(_hint_kind(hint, dtype))
    if dtype.is_complex and hint == "spd":
        with pytest.raises(ValueError, match="hpd"):
            _run(entry, val, row, col, n, backend=backend, matrix_type=hint)
        return
    _run(entry, val, row, col, n, backend=backend, matrix_type=hint)
    flags = _table_flags(hint, dtype.is_complex)
    calls = CALLS[entry]
    assert detection_calls == []
    assert probe.selected == [(backend,) + flags] * calls
    method = ("cg" if flags[1] else "bicgstab") if backend == "pytorch" else "lu"
    assert probe.applied == [(backend, method)] * calls
    assert len(probe.spsolve) == calls
    for call in probe.spsolve:
        assert call.get("matrix_type") == hint, call
        if not (dtype.is_complex and hint in ("hermitian", "hpd")):
            assert (bool(call.get("is_symmetric", False)),
                    bool(call.get("is_spd", False))) == flags, call


@needs_hint
@pytest.mark.parametrize("route", [{"backend": "cudss"}, {"method": "cudss"}],
                         ids=["backend_cudss", "method_cudss"])
@pytest.mark.parametrize("hint", HINTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=["real", "complex"])
@pytest.mark.parametrize("entry", ENTRIES)
def test_hint_table_on_cudss(entry, dtype, hint, route, probe, fake_cudss, detection_calls):
    """Each row on cuDSS with an automatic method, followed on the CPU: real hints select
    Cholesky / LDLᵀ / LU as ``spd`` / ``symmetric`` / ``general`` (``hpd`` / ``hermitian``
    as ``spd`` / ``symmetric``); complex ``hermitian`` / ``hpd`` skip the method selection
    and go to ``SparseLinearSolveCuDSS`` with that matrix type (C10); complex ``spd`` is
    refused. ``backend="auto"`` with ``method="cudss"`` resolves to the same."""
    val, row, col, n = _cuda_looking_matrix(_hint_kind(hint, dtype))
    calls = CALLS[entry]
    if dtype.is_complex and hint == "spd":
        with pytest.raises(ValueError, match="hpd"):
            _run(entry, val, row, col, n, matrix_type=hint, **route)
        return
    _run(entry, val, row, col, n, matrix_type=hint, **route)
    assert detection_calls == []
    if dtype.is_complex and hint in ("hermitian", "hpd"):
        assert probe.selected == []
        assert probe.applied == [("cudss", hint)] * calls
    else:
        flags = _table_flags(hint, dtype.is_complex)
        assert probe.selected == [("cudss",) + flags] * calls
        function = "cudss_cholesky" if flags[1] else "cudss_ldlt" if flags[0] else "cudss_lu"
        assert probe.applied == [(function, None)] * calls
    for call in probe.spsolve:
        assert call.get("matrix_type") == hint, call


_ELSEWHERE = [
    ("cudss", "lu", ("cudss_lu", None)),
    ("auto", "cudss_lu", ("cudss_lu", None)),
    ("cudss", "ldlt", ("cudss_ldlt", None)),
    ("cudss", "cholesky", ("cudss_cholesky", None)),
    ("scipy", "auto", ("scipy", "lu")),
    ("auto", "scipy_lu", ("scipy", "lu")),
    ("pytorch", "auto", ("pytorch", "bicgstab")),
    ("pytorch", "cg", ("pytorch", "cg")),
]


@needs_hint
@pytest.mark.parametrize("backend, method, applied", _ELSEWHERE,
                         ids=[f"{b}-{m}" for b, m, _ in _ELSEWHERE])
@pytest.mark.parametrize("hint", ["hermitian", "hpd"])
@pytest.mark.parametrize("entry", ENTRIES)
def test_complex_hermitian_hint_elsewhere_is_general(entry, hint, backend, method, applied,
                                                     probe, fake_cudss, detection_calls):
    """C11: complex values with ``hermitian`` / ``hpd`` on a backend other than cuDSS, or
    with a named method, are treated as ``general`` for the method selection, without an
    error; a named method is used as named."""
    on_cudss = backend == "cudss" or method.startswith("cudss")
    val, row, col, n = _cuda_looking_matrix("herm") if on_cudss else _matrix("herm")
    x, reference = _run(entry, val, row, col, n, backend=backend, method=method,
                        matrix_type=hint)
    calls = CALLS[entry]
    assert detection_calls == []
    assert probe.applied == [applied] * calls
    if method == "auto":
        assert probe.selected == [(backend, False, False)] * calls
    else:
        assert probe.selected == []
    assert _relerr(x, reference) < 1e-10


@needs_hint
@pytest.mark.parametrize("backend, method", [("auto", "auto"), ("scipy", "lu"),
                                             ("pytorch", "auto"), ("auto", "scipy_lu")])
@pytest.mark.parametrize("entry", ENTRIES)
def test_spd_hint_with_complex_values_raises(entry, backend, method):
    """``matrix_type="spd"`` with complex values is a ``ValueError`` pointing to ``hpd``,
    whatever the backend and method.

    Reading: "ValueError if the values are complex (use "hpd")" means the message names
    ``hpd`` (checked here and in the table tests).
    """
    val, row, col, n = _matrix("herm")
    with pytest.raises(ValueError, match="hpd"):
        _run(entry, val, row, col, n, backend=backend, method=method, matrix_type="spd")


@needs_hint
@pytest.mark.parametrize("method", ["auto", "lu"])
@pytest.mark.parametrize("hint", ["lu", "cholesky", "ldlt", "", "positive_definite", "complex"])
@pytest.mark.parametrize("entry", ENTRIES)
def test_unknown_hint_raises(entry, hint, method):
    val, row, col, n = _matrix("spd")
    with pytest.raises(ValueError):
        _run(entry, val, row, col, n, method=method, matrix_type=hint)


@needs_hint
@pytest.mark.parametrize("kind", ["spd", "csym"])
@pytest.mark.parametrize("entry", ENTRIES)
def test_auto_hint_is_the_same_as_no_hint(entry, kind, probe, detection_calls):
    """``matrix_type="auto"`` (C11): detection with an automatic method, none with a named
    one."""
    val, row, col, n = _matrix(kind)
    calls = CALLS[entry]
    _run(entry, val, row, col, n, backend="pytorch", matrix_type="auto")
    assert detection_calls, "no detection call"
    assert probe.selected == [("pytorch",) + DETECTED[kind]] * calls
    assert probe.applied == [("pytorch", "cg" if DETECTED[kind][1] else "bicgstab")] * calls
    del detection_calls[:]
    probe.reset()
    _run(entry, val, row, col, n, backend="pytorch", method="bicgstab", matrix_type="auto")
    assert detection_calls == []
    assert probe.selected == []
    assert probe.applied == [("pytorch", "bicgstab")] * calls


_VERBOSE_CASES = [("general", "spd"), ("symmetric", "unsym"), ("spd", "unsym"),
                  ("hermitian", "spd"), ("hpd", "spd"), ("hermitian", "herm"), ("hpd", "herm"),
                  ("general", "herm"), ("symmetric", "csym")]


@needs_hint
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("method", ["auto", "lu"])
@pytest.mark.parametrize("hint, kind", _VERBOSE_CASES, ids=[f"{h}-{k}" for h, k in _VERBOSE_CASES])
def test_verbose_line_prints_the_hint(hint, kind, method, batched, capsys, detection_calls):
    """With a hint, ``verbose=True`` runs no detection (C11) and the line prints the hint
    (section 8, C18).

    Reading: "prints the hint" = the hint word as given appears in the line apart from the
    fields ``symmetric=`` / ``spd=`` that the line already had.
    """
    val, row, col, n = _matrix(kind)
    _run("batched" if batched else "solve", val, row, col, n, backend="scipy", method=method,
         matrix_type=hint, verbose=True)
    lines = [line for line in capsys.readouterr().out.splitlines() if "[torch-sla]" in line]
    assert lines, "no verbose line"
    rest = re.sub(r"\b(symmetric|spd)=(True|False)\b", "", lines[0])
    assert re.search(r"\b%s\b" % hint, rest), lines[0]
    assert detection_calls == []


@needs_hint
def test_solve_batch_hint_reads_the_values_argument(probe, fake_cudss, detection_calls):
    """``solve_batch`` applies the hint table to ``values`` (the argument), not to
    ``self.values``.

    Reading: the template's own values play no part in ``solve_batch``, including their
    dtype (0.4.1 never reads them).
    """
    real, row, col, n = _matrix("spd")
    herm = _matrix("herm")[0]
    b_complex = torch.stack([_rhs(n, torch.complex128)] * 2)
    real_template = SparseTensor(real, row, col, (n, n))
    with pytest.raises(ValueError, match="hpd"):
        real_template.solve_batch(torch.stack([herm, herm]), b_complex, matrix_type="spd")
    SparseTensor(herm, row, col, (n, n)).solve_batch(
        torch.stack([real, real]), torch.stack([_rhs(n, torch.float64)] * 2),
        backend="pytorch", matrix_type="spd")
    assert probe.selected == [("pytorch", True, True)] * 2
    probe.reset()
    real_template.solve_batch(_cuda_looking(torch.stack([herm, herm])),
                              _cuda_looking(b_complex), backend="cudss", matrix_type="hermitian")
    assert probe.applied == [("cudss", "hermitian")] * 2
    assert detection_calls == []


_HINT_SOLVES = [("spd", "spd", {"backend": "pytorch"}), ("symmetric", "sym_indef", {}),
                ("general", "unsym", {}), ("hpd", "spd", {}), ("hermitian", "herm", {}),
                ("hpd", "herm", {"backend": "scipy"}), ("symmetric", "csym", {}),
                ("general", "cgen", {"method": "scipy_lu"})]


@needs_hint
@pytest.mark.parametrize("hint, kind, call", _HINT_SOLVES,
                         ids=[f"{h}-{k}-{'-'.join(c.values()) or 'auto'}"
                              for h, k, c in _HINT_SOLVES])
@pytest.mark.parametrize("entry", ENTRIES)
def test_solutions_with_a_hint_match_dense(entry, hint, kind, call):
    val, row, col, n = _matrix(kind)
    x, reference = _run(entry, val, row, col, n, matrix_type=hint, **call)
    assert _relerr(x, reference) < _tolerance(**call)


@needs_hint
@pytest.mark.parametrize("hint, kind", [("spd", "spd"), ("symmetric", "sym_indef"),
                                        ("hermitian", "herm"), ("hpd", "herm"),
                                        ("symmetric", "csym"), ("general", "cgen")])
def test_gradients_with_a_hint_match_dense(hint, kind):
    val0, row, col, n = _matrix(kind)
    val = val0.clone().requires_grad_(True)
    b = _rhs(n, val0.dtype).requires_grad_(True)
    x = SparseTensor(val, row, col, (n, n)).solve(b, matrix_type=hint)
    _loss(x).backward()
    val_ref = val0.clone().requires_grad_(True)
    b_ref = _rhs(n, val0.dtype).requires_grad_(True)
    _loss(torch.linalg.solve(_dense(val_ref, row, col, n), b_ref)).backward()
    assert _relerr(val.grad, val_ref.grad) < 1e-9
    assert _relerr(b.grad, b_ref.grad) < 1e-9


# =====================================================================
# D. The pairing cache (section 8, C12, C19)
# =====================================================================

pairing = [needs_pairing_cache, needs_function_mode]


def _apply_marks(marks):
    def decorate(fn):
        for mark in reversed(marks):
            fn = mark(fn)
        return fn
    return decorate


@_apply_marks(pairing)
def test_pairing_hit_by_identity_compares_the_new_values(pairing_cache):
    """A new SparseTensor on the same ``row`` and ``col`` objects reuses the pairing (no
    sort) and compares its own values; ``is_hermitian`` uses the entry ``is_symmetric``
    made."""
    val, row, col, n = _matrix("spd")
    out = []
    assert _sorts(lambda: out.append(_query(val, row, col, n))) > 0
    for kind, name in (("unsym", "is_symmetric"), ("herm", "is_hermitian"),
                       ("csym", "is_hermitian"), ("csym", "is_symmetric"),
                       ("herm", "is_symmetric")):
        values = _matrix(kind)[0]
        assert _sorts(lambda: out.append(_query(values, row, col, n, name))) == 0, (kind, name)
    assert out == [True, False, True, False, True, False]


@_apply_marks(pairing)
def test_equal_copies_miss(pairing_cache):
    """Hit only by identity: equal copies and views of the index tensors miss."""
    val, row, col, n = _matrix("spd")
    _query(val, row, col, n)
    for r, c in ((row.clone(), col.clone()), (row, col.clone()), (row.clone(), col),
                 (row[:], col[:])):
        assert _sorts(lambda: _query(val, r, c, n)) > 0
    assert _sorts(lambda: _query(val, row, col, n)) == 0


@_apply_marks(pairing)
def test_in_place_modification_misses(pairing_cache):
    """An in-place change of ``row`` or ``col`` (a new ``_version``) misses, also when the
    content is unchanged; after a change of the pattern the result is that of the new
    pattern."""
    val, row, col, n = _matrix("spd")
    _query(val, row, col, n)
    assert _sorts(lambda: _query(val, row, col, n)) == 0
    row[0] = row[0]
    assert _sorts(lambda: _query(val, row, col, n)) > 0
    assert _sorts(lambda: _query(val, row, col, n)) == 0
    col.add_(0)
    assert _sorts(lambda: _query(val, row, col, n)) > 0

    row4 = torch.tensor([0, 1, 2, 3, 0, 1])
    col4 = torch.tensor([0, 1, 2, 3, 1, 0])
    vals4 = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 5.0], dtype=torch.float64)
    assert _query(vals4, row4, col4, 4) is True
    col4[5] = 2                       # (1, 0) becomes (1, 2): no transpose for (0, 1), (1, 2)
    out = []
    assert _sorts(lambda: out.append(_query(vals4, row4, col4, 4))) > 0
    assert out == [False]


@_apply_marks(pairing)
def test_another_size_misses(pairing_cache):
    """The same index objects with another ``N`` miss."""
    val, row, col, n = _matrix("spd")
    _query(val, row, col, n)
    out = []
    assert _sorts(lambda: out.append(
        bool(SparseTensor(val, row, col, (n + 3, n + 3)).is_symmetric()))) > 0
    assert out == [True]


@_apply_marks(pairing)
def test_structurally_unsymmetric_pattern_is_cached_as_such(pairing_cache):
    """A pattern that is not structurally symmetric is remembered as such: False without
    a sort for any values, explicit zeros included."""
    n = 8
    i = torch.arange(n)
    row, col = torch.cat([i, i[:-1]]), torch.cat([i, i[1:]])
    vals = torch.linspace(1.0, 2.0, row.numel(), dtype=torch.float64)
    zeros_above = vals.clone()
    zeros_above[n:] = 0.0
    out = []
    assert _sorts(lambda: out.append(_query(vals, row, col, n))) > 0
    assert _sorts(lambda: out.append(_query(zeros_above, row, col, n))) == 0
    assert _sorts(lambda: out.append(
        _query(vals.to(torch.complex128), row, col, n, "is_hermitian"))) == 0
    assert out == [False, False, False]


def _equal_size_patterns():
    """N = 4, nnz = 6: P1 symmetric; P2 symmetric with another pairing and entry order;
    P3 not structurally symmetric. With the pairing of one applied to another, these
    values give the wrong answer."""
    p1 = (torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 5.0], dtype=torch.float64),
          torch.tensor([0, 1, 2, 3, 0, 1]), torch.tensor([0, 1, 2, 3, 1, 0]), True)
    p2 = (torch.tensor([6.0, 1.0, 2.0, 6.0, 3.0, 4.0], dtype=torch.float64),
          torch.tensor([2, 0, 1, 3, 2, 3]), torch.tensor([3, 0, 1, 2, 2, 3]), True)
    p3 = (torch.ones(6, dtype=torch.float64),
          torch.tensor([0, 1, 2, 3, 0, 2]), torch.tensor([0, 1, 2, 3, 1, 3]), False)
    return p1, p2, p3


@_apply_marks(pairing)
def test_patterns_of_equal_size_never_share_an_entry(pairing_cache):
    p1, p2, p3 = _equal_size_patterns()
    for order in ((p1, p2, p3), (p3, p1, p2), (p2, p3, p1)):
        pairing_cache.clear()
        for vals, row, col, expected in order:
            out = []
            assert _sorts(lambda: out.append(_query(vals, row, col, 4))) > 0
            assert out == [expected]


@_apply_marks(pairing)
def test_at_most_eight_entries_least_recently_used_first_out(pairing_cache):
    patterns = [_matrix("spd", n=5 + k) for k in range(9)]

    def sorts(p):
        return _sorts(lambda: _query(*p))

    for p in patterns[:8]:
        assert sorts(p) > 0
    assert sorts(patterns[0]) == 0          # patterns[0] becomes the most recently used
    assert sorts(patterns[8]) > 0           # a ninth entry: patterns[1] leaves
    assert sorts(patterns[0]) == 0
    assert sorts(patterns[8]) == 0
    for p in patterns[2:8]:
        assert sorts(p) == 0
    assert sorts(patterns[1]) > 0


def _diagonal_pattern(nnz):
    vals = torch.ones(1, dtype=torch.float32).expand(nnz)
    return vals, torch.arange(nnz), torch.arange(nnz), nnz


@_apply_marks(pairing + [needs_memory])
def test_an_entry_above_the_byte_limit_is_not_kept(pairing_cache):
    """A diagonal pattern with nnz = 2**25 + 2**20: its two order tensors exceed 256 MiB
    whether they are kept as int64 (553 MB) or int32 (277 MB), so nothing is kept.

    Reading: the bytes of an entry are those of its two order tensors (section 8: "256 MiB
    of order tensors"), of an integer dtype of 4 or 8 bytes.
    """
    pattern = _diagonal_pattern(2 ** 25 + 2 ** 20)
    out = []
    assert _sorts(lambda: out.append(_query(*pattern))) > 0
    assert _sorts(lambda: out.append(_query(*pattern))) > 0
    assert out == [True, True]


@_apply_marks(pairing + [needs_memory])
def test_total_bytes_bounded_least_recently_used_first_out(pairing_cache):
    """Six diagonal patterns of 6e6 entries: an entry is 96 MB of int64 orders (48 MB as
    int32), three (six) of them exceed 256 MiB. ``patterns[0]`` is used after every
    insertion, so ``patterns[1]`` is the first to leave and ``patterns[0]`` stays.

    Reading as in the previous test (4- or 8-byte orders; the scenario is chosen to hold
    for both).
    """
    patterns = [_diagonal_pattern(6_000_000) for _ in range(6)]

    def sorts(p):
        return _sorts(lambda: _query(*p))

    assert sorts(patterns[0]) > 0
    for p in patterns[1:]:
        assert sorts(p) > 0
        assert sorts(patterns[0]) == 0
    assert sorts(patterns[5]) == 0
    assert sorts(patterns[1]) > 0


@_apply_marks(pairing)
def test_clear_drops_every_entry(pairing_cache):
    val, row, col, n = _matrix("spd")
    _query(val, row, col, n)
    assert _sorts(lambda: _query(val, row, col, n)) == 0
    pairing_cache.clear()
    assert _sorts(lambda: _query(val, row, col, n)) > 0


@_apply_marks(pairing)
def test_entry_released_when_its_index_tensors_die(pairing_cache):
    """C12: the weak references carry callbacks that remove the entry when ``row`` or
    ``col`` dies; every nnz-sized tensor made while the entry was filled is then freed
    without any further use of the cache."""
    def fill():
        val, row, col, n = _matrix("spd", n=64)
        recorder = _TensorRecorder(min_numel=row.numel())
        with recorder:
            assert _query(val, row, col, n)
        assert _sorts(lambda: _query(val, row, col, n)) == 0
        kept = [r for r in recorder.refs if r() is not None and r() is not row and r() is not col]
        assert kept, "no tensor made by is_symmetric is kept: is the pairing cached at all?"
        return recorder.refs

    refs = fill()
    gc.collect()
    assert [r() for r in refs if r() is not None] == []


@_apply_marks(pairing)
def test_row_is_col(pairing_cache, monkeypatch):
    """C19: ``row is col`` (``SparseTensor.eye`` / ``diag``) is cached like any pattern,
    and its removal callback, which fires twice, raises nothing (exceptions in weak
    reference callbacks only reach ``sys.unraisablehook``)."""
    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)

    def fill():
        A = SparseTensor.eye(7, dtype=torch.complex128)
        idx = A.row_indices
        assert idx is A.col_indices
        recorder = _TensorRecorder(min_numel=idx.numel())
        with recorder:
            assert bool(A.is_symmetric()) and bool(A.is_hermitian())
        out = []
        assert _sorts(lambda: out.append(_query(A.values * 1j, idx, idx, 7, "is_hermitian"))) == 0
        assert _sorts(lambda: out.append(_query(A.values * 1j, idx, idx, 7))) == 0
        assert out == [False, True]
        return recorder.refs

    refs = fill()
    gc.collect()
    assert unraisable == []
    assert [r() for r in refs if r() is not None] == []


@_apply_marks(pairing)
def test_index_tensors_made_under_inference_mode_are_not_cached(pairing_cache):
    """C12: index tensors created under ``torch.inference_mode()`` are not cached (they have
    no ``_version``): every query pairs again, inside and outside inference mode."""
    with torch.inference_mode():
        val, row, col, n = _matrix("spd")
    assert row.is_inference() and col.is_inference()
    unsym = _matrix("unsym")[0]
    out = []
    for values in (val, unsym, val):
        assert _sorts(lambda: out.append(_query(values, row, col, n))) > 0
    with torch.inference_mode():
        for values in (val, unsym):
            assert _sorts(lambda: out.append(_query(values, row, col, n))) > 0
    assert out == [True, False, True, True, False]


@_apply_marks(pairing)
def test_entry_filled_under_inference_mode_serves_values_that_require_grad(pairing_cache):
    """C19: an entry first filled inside ``torch.inference_mode()`` (ordinary index
    tensors) is used outside it with values that require grad, and a differentiable solve
    on the pattern works."""
    val, row, col, n = _matrix("herm")
    with torch.inference_mode():
        assert _sorts(lambda: _query(val, row, col, n, "is_hermitian")) > 0
    values = val.clone().requires_grad_(True)
    out = []
    assert _sorts(lambda: out.extend([_query(values, row, col, n, "is_hermitian"),
                                      _query(values, row, col, n)])) == 0
    assert out == [True, False]
    x = SparseTensor(values, row, col, (n, n)).solve(_rhs(n, values.dtype))
    _loss(x).backward()
    assert values.grad is not None and bool(torch.isfinite(values.grad).all())


@_apply_marks(pairing)
def test_second_thread(pairing_cache):
    """The cache is module-level: an entry filled in one thread serves another; threads
    using it concurrently (with evictions) get correct results and no exception."""
    val, row, col, n = _matrix("spd")
    _query(val, row, col, n)
    unsym = _matrix("unsym")[0]
    seen = {}

    def other_thread():
        try:
            seen["sorts"] = _sorts(lambda: seen.setdefault("result", _query(unsym, row, col, n)))
        except BaseException as exc:   # noqa: BLE001 - reported below
            seen["error"] = exc

    thread = threading.Thread(target=other_thread)
    thread.start()
    thread.join()
    assert "error" not in seen, seen.get("error")
    assert seen["sorts"] == 0 and seen["result"] is False

    patterns = [(_matrix("spd" if k % 2 == 0 else "unsym", n=6 + k), k % 2 == 0)
                for k in range(12)]
    errors = []

    def worker(tid):
        try:
            for step in range(40):
                (v, r, c, m), expected = patterns[(tid * 5 + step) % len(patterns)]
                name = "is_symmetric" if step % 2 else "is_hermitian"
                if _query(v, r, c, m, name) is not expected:
                    errors.append((tid, step, name))
        except BaseException as exc:   # noqa: BLE001 - reported below
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


@pytest.mark.parametrize("index_dtype", [pytest.param(torch.int32, marks=needs_pairing_cache),
                                         torch.int64], ids=["int32", "int64"])
def test_large_matrix_with_int32_indices(index_dtype):
    """Pairing keys in int64: with N = 131071 (>= 46341), in int32 ``row * N + col``
    wraps around and (0, 1), (32769, 32768) look like a pair of transposes (keys 1 and
    131071 both ways). Tiny nnz. The int64 case runs on every version."""
    n = 131071
    row = torch.tensor([0, 32769], dtype=index_dtype)
    col = torch.tensor([1, 32768], dtype=index_dtype)
    vals = torch.tensor([1.0, 1.0], dtype=torch.float64)
    assert _query(vals, row, col, n) is False
    assert _query(vals.to(torch.complex128), row, col, n, "is_hermitian") is False
    row2 = torch.tensor([0, n - 1, 40000, 50000], dtype=index_dtype)
    col2 = torch.tensor([n - 1, 0, 50000, 40000], dtype=index_dtype)
    vals2 = torch.tensor([2.0, 2.0, 3.0, 3.0], dtype=torch.float64)
    assert _query(vals2, row2, col2, n) is True
    assert _query(vals2 * torch.tensor([1.0, 1.0, 1.0, 2.0], dtype=torch.float64),
                  row2, col2, n) is False


# =====================================================================
# E. CUDA and cuDSS
# =====================================================================

def _record_cudss_functions(monkeypatch):
    probe = _Probe()
    for name, (tag, index) in _FUNCTIONS.items():
        if tag.startswith("cudss"):
            cls = getattr(ls, name)
            monkeypatch.setattr(cls, "apply", _recording(probe, tag, index, cls.apply))
    return probe.applied


def _hermitian_family(theta, kind, device, n=40):
    """A complex Hermitian tridiagonal matrix depending on ``theta`` through a map that keeps
    it Hermitian; positive definite (herm) or indefinite (herm_indef)."""
    i = torch.arange(n, device=device)
    row = torch.cat([i, i[:-1], i[1:]])
    col = torch.cat([i, i[1:], i[:-1]])
    k = torch.arange(n, dtype=torch.float64, device=device)
    ramp = torch.linspace(0.5, 1.5, n - 1, dtype=torch.float64, device=device)
    diag = 4.0 + 0.1 * k if kind == "herm" else 3.0 * (-1.0) ** k + 0.05 * k
    upper = ramp * 0.6 * theta
    return torch.cat([diag.to(torch.complex128), upper, upper.conj()]), row, col, n


@needs_hint
@needs_cudss
@pytest.mark.parametrize("route", [{"backend": "cudss"}, {}, {"method": "cudss"}],
                         ids=["backend_cudss", "auto_on_cuda", "method_cudss"])
@pytest.mark.parametrize("hint, kind", [("hpd", "herm"), ("hermitian", "herm"),
                                        ("hermitian", "herm_indef")])
def test_cuda_complex_hermitian_hint_solution_and_gradient(hint, kind, route, monkeypatch):
    """C10 on cuDSS: the complex hint goes to ``SparseLinearSolveCuDSS`` with that type
    (LDLᴴ / Cholesky); the solution and the gradients with respect to a parameter of a
    Hermitian-preserving map and to ``b`` equal those of a dense solve."""
    applied = _record_cudss_functions(monkeypatch)
    theta0 = torch.tensor(0.8 + 0.3j, dtype=torch.complex128)
    theta = theta0.clone().cuda().requires_grad_(True)
    val, row, col, n = _hermitian_family(theta, kind, "cuda")
    b = _rhs(n, torch.complex128, "cuda").requires_grad_(True)
    x = SparseTensor(val, row, col, (n, n)).solve(b, matrix_type=hint, **route)
    assert applied == [("cudss", hint)]
    with torch.no_grad():
        exact = torch.linalg.solve(_dense(val.detach(), row, col, n), b.detach())
    assert x.is_cuda
    assert _relerr(x, exact) < 1e-10
    _loss(x).backward()
    theta_ref = theta0.clone().requires_grad_(True)
    val_r, row_r, col_r, _ = _hermitian_family(theta_ref, kind, "cpu")
    b_ref = _rhs(n, torch.complex128).requires_grad_(True)
    _loss(torch.linalg.solve(_dense(val_r, row_r, col_r, n), b_ref)).backward()
    grad, reference = complex(theta.grad), complex(theta_ref.grad)
    assert abs(grad - reference) < 1e-8 * abs(reference), (grad, reference)
    assert _relerr(b.grad.cpu(), b_ref.grad) < 1e-8


_AGREE = [("spd", "spd", "cudss_cholesky", "cudss_cholesky"),
          ("spd", "hpd", "cudss_cholesky", "cudss_cholesky"),
          ("sym_indef", "symmetric", "cudss_ldlt", "cudss_ldlt"),
          ("sym_indef", "hermitian", "cudss_ldlt", "cudss_ldlt"),
          ("unsym", "general", "cudss_lu", "cudss_lu"),
          ("csym", "symmetric", "cudss_ldlt", "cudss_ldlt"),
          ("cgen", "general", "cudss_lu", "cudss_lu"),
          ("herm", "hpd", "cudss_lu", "cudss"),
          ("herm", "hermitian", "cudss_lu", "cudss"),
          ("herm_indef", "hermitian", "cudss_lu", "cudss")]


@needs_hint
@needs_cudss
@pytest.mark.parametrize("kind, hint, detected, hinted", _AGREE,
                         ids=[f"{k}-{h}" for k, h, _, _ in _AGREE])
def test_cuda_hint_and_detection_agree(kind, hint, detected, hinted, monkeypatch):
    """On CUDA without a hint (detection) and with the hint that describes the matrix: the
    expected cuDSS functions, and both solutions equal the dense one."""
    applied = _record_cudss_functions(monkeypatch)
    val, row, col, n = _matrix(kind, device="cuda")
    b = _rhs(n, val.dtype, "cuda")
    x_detected = SparseTensor(val, row, col, (n, n)).solve(b)
    x_hinted = SparseTensor(val, row, col, (n, n)).solve(b, matrix_type=hint)
    assert [tag for tag, _ in applied] == [detected, hinted]
    exact = torch.linalg.solve(_dense(val, row, col, n), b)
    assert _relerr(x_detected, exact) < 1e-10
    assert _relerr(x_hinted, exact) < 1e-10
    assert _relerr(x_hinted, x_detected) < 1e-10


@needs_hint
@needs_cudss
@pytest.mark.parametrize("method, tag", [("lu", "cudss_lu"), ("cudss_lu", "cudss_lu")])
@pytest.mark.parametrize("hint", ["hermitian", "hpd"])
def test_cuda_complex_hermitian_hint_with_a_named_method(hint, method, tag, monkeypatch):
    """C11 on CUDA: with a named method the complex hint is ``general`` and the named
    method is used, without an error."""
    applied = _record_cudss_functions(monkeypatch)
    val, row, col, n = _matrix("herm", device="cuda")
    b = _rhs(n, val.dtype, "cuda")
    backend = "cudss" if method == "lu" else "auto"
    x = SparseTensor(val, row, col, (n, n)).solve(b, backend=backend, method=method,
                                                 matrix_type=hint)
    assert applied == [(tag, None)]
    assert _relerr(x, torch.linalg.solve(_dense(val, row, col, n), b)) < 1e-10


@needs_hint
@needs_cudss
@pytest.mark.parametrize("hint", ["hermitian", "hpd"])
def test_cuda_solve_batch_with_a_complex_hermitian_hint(hint, monkeypatch):
    applied = _record_cudss_functions(monkeypatch)
    val, row, col, n = _matrix("herm", device="cuda")
    vals = torch.stack([val, 1.5 * val])
    bs = torch.stack([_rhs(n, val.dtype, "cuda"), 2.0 * _rhs(n, val.dtype, "cuda")])
    template = SparseTensor(_template_values(val).cuda(), row, col, (n, n))
    x = template.solve_batch(vals, bs, matrix_type=hint)
    assert applied == [("cudss", hint)] * 2
    assert _relerr(x, _reference_solution(vals, row, col, n, bs)) < 1e-10


@needs_cudss
@pytest.mark.parametrize("case", ["herm", "csym", "cgen", "batched_complex", "eye_row_is_col",
                                  "structurally_unsymmetric"])
def test_cuda_symmetry_queries_match_a_dense_check(case):
    vals, row, col, shape = _pair_case(case)
    vals, row, col = vals.cuda(), row.cuda(), col.cuda()
    if case == "eye_row_is_col":
        col = row
    for name, conjugate in (("is_symmetric", False), ("is_hermitian", True),
                            ("is_symmetric", False)):
        result = getattr(SparseTensor(vals, row, col, shape), name)()
        _assert_same(result, _reference_pair_match(vals, row, col, shape, conjugate))
