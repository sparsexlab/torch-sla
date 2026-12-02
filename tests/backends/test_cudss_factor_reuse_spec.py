"""Specification tests for factorisation reuse on cuDSS (PR 1): ``CudssEngine``,
``CUDSS_CACHE``, ``nvmath_solve`` and the autograd functions that call it.

Written by the verifier from the design ``torch-sla-factor-reuse-design``
(sections 4, 5, 10 A and 10 C, with the clarifications C1 to C8 and C14 to C17 of
section 12), independently of the implementation.

* Suite A runs on the CPU against ``_cudss_standin.FakeCudss``, a functional
  stand-in of ``nvmath.bindings.cudss`` that reads the CSR arrays and dense
  right-hand sides through their pointers and factorises with SciPy. The
  ``fake`` fixture installs it through ``nvmath_backend._cudss``, resets
  ``_csr_takes_offset_type``, sets ``_ALLOW_HOST_TENSORS`` (C7) and resets
  ``CUDSS_CACHE``; everything is restored afterwards. Binding calls are counted
  through the stand-in's log and ``CUDSS_CACHE.stats()``, never by timing.
* The tests marked ``needs_cudss`` (suite C) run against the real cuDSS.

Readings of the specification that are not spelled out are marked "Reading:" in
the docstring of the test that relies on them.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading
import time
import warnings
import weakref

import numpy as np
import pytest
import torch

import torch_sla
from torch_sla.backends import is_cudss_available, nvmath_backend

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import _cudss_standin as standin  # noqa: E402

_FEATURE = (hasattr(torch_sla, "SparseFactorization") and hasattr(torch_sla, "CUDSS_CACHE")
            and hasattr(nvmath_backend, "CudssEngine"))
pytestmark = pytest.mark.skipif(not _FEATURE, reason="feature not implemented yet")

needs_cudss = pytest.mark.skipif(not (torch.cuda.is_available() and is_cudss_available()),
                                 reason="needs CUDA and cuDSS (nvmath-python)")

f32, f64, c64, c128 = torch.float32, torch.float64, torch.complex64, torch.complex128
_UNLIMITED = 2 ** 62          # stands for "no byte limit" when the default cannot be restored
GB = 10 ** 9
SLACK = 1 << 20               # bound on the bytes of an engine's own small tensors (n <= 12)
_COUNTERS = ("pattern_hits", "pattern_misses", "value_hits", "analyses", "factorizations",
             "solves", "evictions", "temporary", "oom_clears")
_STATS_KEYS = ("plans", "bytes", "max_plans", "max_bytes", "enabled") + _COUNTERS
_INFO_KEYS = ("matrix_type", "n", "nnz", "factor_nnz", "npivots", "device_memory_bytes",
              "generation", "analysis_seconds", "factorization_seconds", "has_twin")

# (kind of matrix, value dtype, matrix_type passed): every class of section 4.3
CASES = [
    ("general", f64, "general"),
    ("general", c128, "general"),
    ("symmetric", f64, "symmetric"),
    ("spd", f64, "spd"),
    ("hermitian", c128, "hermitian"),
    ("hpd", c128, "hpd"),
    ("csym", c128, "symmetric"),
    ("symmetric", f64, "hermitian"),        # real: normalised to symmetric (4.1)
    ("spd", f64, "hpd"),                    # real: normalised to spd (4.1)
]
CASE_IDS = [f"{k}-{str(d)[6:]}-{t}" for k, d, t in CASES]


# =====================================================================
# Fixtures and helpers
# =====================================================================

def _cache():
    return torch_sla.CUDSS_CACHE


@pytest.fixture
def fake():
    """The stand-in binding, installed as section 4.2 says, with a reset cache."""
    nb = nvmath_backend
    cache = _cache()
    stats = cache.stats()
    saved = (nb._cudss, nb._csr_takes_offset_type, getattr(nb, "_ALLOW_HOST_TENSORS", False),
             cache.enabled, stats["max_plans"], stats["max_bytes"])
    cache.clear()
    binding = standin.FakeCudss()
    nb._cudss = (binding, binding.mtype_map())
    nb._csr_takes_offset_type = None
    nb._ALLOW_HOST_TENSORS = True
    cache.enabled = True
    cache.set_limits(max_plans=8)
    try:
        yield binding
    finally:
        try:
            cache.enabled = True
            cache.clear()
            gc.collect()
            cache.clear()
        finally:
            nb._cudss, nb._csr_takes_offset_type, nb._ALLOW_HOST_TENSORS = saved[:3]
            cache.enabled = saved[3]
            cache.set_limits(max_plans=saved[4])
            if cache.stats()["max_bytes"] != saved[5]:
                # set_limits(max_bytes=None) leaves the limit unchanged: the default cannot be
                # restored through the public interface (reported as an ambiguity)
                cache.set_limits(max_bytes=saved[5] if saved[5] is not None else _UNLIMITED)
    assert not binding.violations, "binding protocol violations:\n" + "\n".join(binding.violations)


def _system(kind, dtype=f64, n=8, seed=0, index_dtype=torch.int64):
    lay = standin.SystemLayout(n, seed=seed, index_dtype=index_dtype)
    val = lay.values(kind, lay.theta0(kind, dtype, seed))
    return val, lay.row, lay.col, n


def _engine(val, row, col, n, matrix_type, **kw):
    return nvmath_backend.CudssEngine.from_coo(val, row, col, (n, n), matrix_type, **kw)


def _solve(val, row, col, n, b, matrix_type="general", **kw):
    return nvmath_backend.nvmath_solve(val, row, col, (n, n), b, matrix_type, **kw)


def _rows(n, k, dtype=f64, seed=7):
    """``[k, n]`` contiguous right-hand sides (row ``j`` is right-hand side ``j``)."""
    return standin.rhs(n, k, dtype, seed).t().contiguous()


def _ref(A, B, adjoint=False):
    """Dense solution of ``op(A) X = B`` for ``B`` of shape ``[K, n]``."""
    M = A.mH if adjoint else A
    return torch.linalg.solve(M, B.t()).t()


def _delta(before, after):
    return {k: after[k] - before[k] for k in _COUNTERS}


def _bytes(stats, device="cpu"):
    return int(stats["bytes"].get(str(torch.device(device)), 0))


def _csr(val, row, col, n):
    import scipy.sparse as sp
    m = sp.csr_matrix((val.detach().resolve_conj().numpy(), (row.numpy(), col.numpy())), shape=(n, n))
    m.sum_duplicates()
    m.sort_indices()
    return m


def _phase_regex(phase):
    return {"ANALYSIS": r"(?i)analy[sz]", "FACTORIZATION": r"(?i)factori[sz]",
            "SOLVE": r"(?i)solve"}[phase]


# =====================================================================
# Exports and defaults
# =====================================================================

def test_exports_and_exception_hierarchy():
    assert issubclass(torch_sla.CudssError, RuntimeError)
    assert issubclass(torch_sla.CudssFactorizationError, torch_sla.CudssError)
    assert nvmath_backend.CudssError is torch_sla.CudssError
    assert nvmath_backend.CudssFactorizationError is torch_sla.CudssFactorizationError
    assert isinstance(nvmath_backend._LOCK, type(threading.RLock()))


def test_host_tensors_flag_is_off_by_default():
    """C7: ``_ALLOW_HOST_TENSORS`` is ``False`` unless a stand-in fixture sets it."""
    assert nvmath_backend._ALLOW_HOST_TENSORS is False


def test_host_tensors_are_refused_without_the_flag(fake, monkeypatch):
    """C7: ``from_coo`` raises ``ValueError("cuDSS requires CUDA tensors")`` for host tensors
    when the flag is off, before any binding call; ``nvmath_solve`` therefore too."""
    monkeypatch.setattr(nvmath_backend, "_ALLOW_HOST_TENSORS", False)
    val, row, col, n = _system("general")
    with pytest.raises(ValueError, match="CUDA"):
        _engine(val, row, col, n, "general")
    with pytest.raises(ValueError, match="CUDA"):
        _solve(val, row, col, n, standin.rhs(n))
    assert fake.created_handles() == []
    assert len(_cache()) == 0


# =====================================================================
# CudssEngine: pattern, values, binding protocol (sections 4.1, 4.2)
# =====================================================================

@pytest.mark.parametrize("dtype,value_type", [(f32, 0), (f64, 1), (c64, 4), (c128, 5)])
def test_from_coo_builds_the_csr_pattern_and_descriptor(fake, dtype, value_type):
    """4.1 / 4.2: int32 CSR arrays of the merged pattern, the values gathered in CSR order,
    ``matrix_create_csr`` with the engine's own buffers, a ``[1, n]`` scratch pair, and no
    phase before the first ``factorize``."""
    val, row, col, n = _system("general", dtype)
    eng = _engine(val, row, col, n, "general")
    ref = _csr(val, row, col, n)
    assert eng.crow.dtype == torch.int32 and eng.ccol.dtype == torch.int32
    assert eng.crow.tolist() == ref.indptr.tolist()
    assert eng.ccol.tolist() == ref.indices.tolist()
    assert eng.cval.dtype == dtype
    assert np.array_equal(eng.cval.numpy(), ref.data)
    assert (eng.n, eng.dtype, eng.device, eng.matrix_type) == (n, dtype, torch.device("cpu"), "general")
    assert eng.generation == 0 and eng.freed is False
    assert fake.phases() == []
    (args,) = [c["args"] for c in fake.calls("matrix_create_csr")]
    assert len(args) == 13
    head = tuple(int(a) for a in args[:7])
    assert head == (n, n, ref.nnz, eng.crow.data_ptr(), 0, eng.ccol.data_ptr(), eng.cval.data_ptr())
    assert (int(args[7]), int(args[8]), int(args[9])) == (10, 10, value_type)
    assert (int(args[10]), int(args[11]), int(args[12])) == (
        standin.MatrixType.GENERAL, standin.MatrixViewType.FULL, standin.IndexBase.ZERO)
    scratch = fake.calls("matrix_create_dn")
    assert scratch and all(int(c["nrows"]) == n and int(c["ncols"]) == 1 for c in scratch)
    assert all(int(c["value_type"]) == value_type for c in scratch)
    eng.free()
    fake.assert_no_leaks()


def test_older_twelve_argument_binding(fake):
    """4.2: ``matrix_create_csr`` goes through ``_create_csr`` (12 arguments for older nvmath)."""
    fake.csr_arity = 12
    val, row, col, n = _system("spd")
    eng = _engine(val, row, col, n, "spd")
    eng.factorize()
    X = eng.solve(_rows(n, 2))
    assert standin.rel_err(X, _ref(standin.dense(val, row, col, n), _rows(n, 2))) < 1e-12
    assert nvmath_backend._csr_takes_offset_type is False
    eng.free()


@pytest.mark.parametrize("kind,dtype,given,expected,mtype", [
    ("general", f64, "general", "general", "GENERAL"),
    ("symmetric", f64, "symmetric", "symmetric", "SYMMETRIC"),
    ("spd", f64, "spd", "spd", "SPD"),
    ("symmetric", f64, "hermitian", "symmetric", "SYMMETRIC"),
    ("spd", f64, "hpd", "spd", "SPD"),
    ("hermitian", c128, "hermitian", "hermitian", "HERMITIAN"),
    ("hpd", c128, "hpd", "hpd", "HPD"),
    ("csym", c128, "symmetric", "symmetric", "SYMMETRIC"),
    ("hpd", c128, "spd", "hpd", "HPD"),            # C21: a complex Cholesky is the HPD one
])
def test_matrix_type_normalisation_and_view(fake, kind, dtype, given, expected, mtype):
    """4.1, C21: Hermitian types on real data are normalised away; complex ``spd`` means ``hpd``;
    the symmetric and Hermitian types use the LOWER view, ``general`` the FULL one."""
    val, row, col, n = _system(kind, dtype)
    eng = _engine(val, row, col, n, given)
    assert eng.matrix_type == expected
    rec = fake.record_for(eng)
    assert rec.mtype == mtype
    assert rec.mview == ("FULL" if mtype == "GENERAL" else "LOWER")
    eng.free()


def test_from_coo_validation(fake):
    """4.1 and C5: the stated exception types; nothing stays alive afterwards."""
    val, row, col, n = _system("general")
    E = nvmath_backend.CudssEngine
    bad_hi, bad_lo = col.clone(), row.clone()
    bad_hi[3] = n
    bad_lo[5] = -1
    value_errors = [
        lambda: E.from_coo(val, row, col, (n, n + 1), "general"),
        lambda: E.from_coo(val[:0], row[:0], col[:0], (0, 0), "general"),
        lambda: E.from_coo(val[:-1], row, col, (n, n), "general"),
        lambda: E.from_coo(val.reshape(2, -1), row, col, (n, n), "general"),
        lambda: E.from_coo(val, row, bad_hi, (n, n), "general"),
        lambda: E.from_coo(val, bad_lo, col, (n, n), "general"),
        lambda: E.from_coo(val[:0], row[:0], col[:0], (n, n), "general"),
        lambda: E.from_coo(val, row.to("meta"), col, (n, n), "general"),
    ]
    for make in value_errors:
        with pytest.raises(ValueError):
            make()
    for dtype in (torch.float16, torch.bfloat16, torch.int64):
        with pytest.raises(TypeError):
            E.from_coo(val.to(dtype), row, col, (n, n), "general")
    with pytest.raises((TypeError, ValueError)):     # "row, col integer": type not stated
        E.from_coo(val, row.double(), col, (n, n), "general")
    gc.collect()
    fake.assert_no_leaks()


def test_from_coo_refuses_more_than_int32_rows():
    """C5: ``n <= 2**31 - 1`` (``ValueError``). Run in a subprocess: an implementation that
    allocates the row offsets before checking would need gigabytes."""
    script = (
        "import sys; sys.path.insert(0, %r)\n"
        "import torch, _cudss_standin as s\n"
        "from torch_sla.backends import nvmath_backend as nb\n"
        "f = s.FakeCudss(); nb._cudss = (f, f.mtype_map()); nb._ALLOW_HOST_TENSORS = True\n"
        "v = torch.ones(3, dtype=torch.float64); i = torch.arange(3)\n"
        "try:\n"
        "    nb.CudssEngine.from_coo(v, i, i, (2**31, 2**31), 'general')\n"
        "    print('RESULT no-error')\n"
        "except Exception as e:\n"
        "    print('RESULT', type(e).__name__)\n" % _HERE)
    root = os.path.dirname(os.path.dirname(os.path.abspath(torch_sla.__file__)))
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.run([sys.executable, "-c", script], cwd=root, env=env, capture_output=True,
                          text=True, timeout=600)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")]
    assert lines == ["RESULT ValueError"], (proc.returncode, proc.stdout, proc.stderr[-2000:])


def test_factorize_runs_analysis_once_and_the_numeric_phase_always(fake):
    """4.1, D7: ANALYSIS once, FACTORIZATION at every ``factorize`` (never
    REFACTORIZATION), ``INFO`` read after every FACTORIZATION; ``generation`` and ``dirty``."""
    val, row, col, n = _system("spd")
    eng = _engine(val, row, col, n, "spd")
    for expected_phases, generation in ((["ANALYSIS", "FACTORIZATION"], 1), (["FACTORIZATION"], 2)):
        m = fake.mark()
        eng.factorize()
        assert fake.phases(m) == expected_phases
        assert eng.generation == generation and eng.dirty is False
        names = [(name, kw.get("phase"), kw.get("param")) for name, kw in fake.log[m:]]
        i_fact = names.index(("execute", "FACTORIZATION", None))
        assert ("data_get", None, "INFO") in names[i_fact + 1:]
    eng.free()


def test_set_values_semantics(fake):
    """4.1: equal values after a factorisation change nothing (no binding call, ``False``);
    new values are copied into the same buffer (``True``, ``dirty``); a dirty engine always
    takes the copy; the next FACTORIZATION reads the buffer through the original pointer."""
    val, row, col, n = _system("general")
    A = standin.dense(val, row, col, n)
    eng = _engine(val, row, col, n, "general")
    eng.factorize()
    ptr = eng.cval.data_ptr()
    m = fake.mark()
    assert eng.set_values(val.clone()) is False
    assert eng.dirty is False and eng.generation == 1 and fake.mark() == m
    val2 = val * 1.5
    assert eng.set_values(val2) is True
    assert eng.dirty is True and eng.cval.data_ptr() == ptr
    assert np.array_equal(eng.cval.numpy(), _csr(val2, row, col, n).data)
    assert fake.mark() == m                              # set_values never calls the binding
    with pytest.raises(RuntimeError):
        eng.solve(_rows(n, 1))                           # dirty
    assert eng.set_values(val) is True and eng.dirty is True
    eng.factorize()
    assert eng.generation == 2 and eng.dirty is False
    rec = fake.record_for(eng)
    assert np.array_equal(rec.values[-1], _csr(val, row, col, n).data)
    assert standin.rel_err(eng.solve(_rows(n, 2)), _ref(A, _rows(n, 2))) < 1e-12
    eng.set_values(val2)
    eng.factorize()
    A2 = standin.dense(val2, row, col, n)
    assert standin.rel_err(eng.solve(_rows(n, 2)), _ref(A2, _rows(n, 2))) < 1e-12
    assert len(fake.calls("matrix_create_csr")) == 1      # matrix_set_values is never used
    eng.free()


def test_set_values_validation(fake):
    """4.1: the engine's dtype, device and ``nnz_coo`` entries, else ``ValueError``."""
    val, row, col, n = _system("general")
    eng = _engine(val, row, col, n, "general")
    eng.factorize()
    for bad in (val.to(f32), val.to(c128), val[:-1], torch.cat([val, val[:1]]), val.to("meta")):
        with pytest.raises(ValueError):
            eng.set_values(bad)
    assert eng.dirty is False and eng.generation == 1
    eng.free()


def test_engine_solve_shapes_and_errors(fake):
    """4.3: ``[K, n]`` in and out, a new tensor; ``K = 0`` without a binding call;
    ``RuntimeError`` when never factorised / dirty / freed, ``ValueError`` on a wrong shape,
    dtype or device. Reading: the descriptors of ``b`` and ``x`` are destroyed after every solve
    ("per solve", table of 4.2)."""
    val, row, col, n = _system("general")
    A = standin.dense(val, row, col, n)
    eng = _engine(val, row, col, n, "general")
    B = _rows(n, 3)
    with pytest.raises(RuntimeError):
        eng.solve(B)
    eng.factorize()
    dense_before = fake.live()["dense"]
    X = eng.solve(B)
    assert X.shape == (3, n) and X.dtype == f64 and X.data_ptr() != B.data_ptr()
    assert standin.rel_err(X, _ref(A, B)) < 1e-12
    assert fake.live()["dense"] == dense_before
    Bcols = standin.rhs(n, 3, seed=3)
    X2 = eng.solve(Bcols.t())                                    # non-contiguous [K, n]
    assert standin.rel_err(X2, torch.linalg.solve(A, Bcols).t()) < 1e-12
    m = fake.mark()
    X0 = eng.solve(torch.zeros(0, n, dtype=f64))
    assert X0.shape == (0, n) and fake.mark() == m
    for bad in (B[0], torch.zeros(3, n + 1, dtype=f64), B.to(f32), B.to(c128), B.to("meta")):
        with pytest.raises(ValueError):
            eng.solve(bad)
    eng.free()
    with pytest.raises(RuntimeError):
        eng.solve(B)
    fake.assert_no_leaks()


@pytest.mark.parametrize("kind,dtype,mtype", CASES, ids=CASE_IDS)
def test_engine_forward_and_adjoint_match_dense(fake, kind, dtype, mtype):
    """4.3: ``A X = B`` and ``A^H X = B`` for every matrix class, against dense solves."""
    val, row, col, n = _system(kind, dtype)
    A = standin.dense(val, row, col, n)
    eng = _engine(val, row, col, n, mtype)
    eng.factorize()
    for K in (1, 3):
        B = _rows(n, K, dtype)
        assert standin.rel_err(eng.solve(B), _ref(A, B)) < 1e-12
        assert standin.rel_err(eng.solve(B, adjoint=True), _ref(A, B, adjoint=True)) < 1e-12
    eng.free()
    fake.assert_no_leaks()


@pytest.mark.parametrize("kind,dtype,mtype,conjugated", [
    ("symmetric", f64, "symmetric", False),
    ("spd", f64, "spd", False),
    ("symmetric", f64, "hermitian", False),
    ("hermitian", c128, "hermitian", False),
    ("hpd", c128, "hpd", False),
    ("csym", c128, "symmetric", True),
])
def test_adjoint_reuses_the_forward_factors(fake, kind, dtype, mtype, conjugated):
    """4.3 / D3: no further engine and no numeric phase for an adjoint solve of a symmetric
    or Hermitian type; the complex symmetric type solves with ``conj(B)`` and conjugates."""
    val, row, col, n = _system(kind, dtype)
    A = standin.dense(val, row, col, n)
    eng = _engine(val, row, col, n, mtype)
    eng.factorize()
    rec = fake.record_for(eng)
    B = _rows(n, 2, dtype)
    m = fake.mark()
    X = eng.solve(B, adjoint=True)
    assert fake.created_handles(m) == [] and fake.phases(m) == ["SOLVE"]
    expected_read = (B.conj() if conjugated else B).resolve_conj().t().numpy()
    assert np.array_equal(rec.rhs[-1], expected_read)
    assert standin.rel_err(X, _ref(A, B, adjoint=True)) < 1e-12
    assert eng.info()["has_twin"] is False
    eng.free()


@pytest.mark.parametrize("dtype", [f64, c128])
def test_general_adjoint_uses_a_lazy_twin(fake, dtype):
    """4.3: the twin (``A^H``, type general) is built at the first adjoint solve, refactorised
    lazily when the owner's generation moved, counted in the owner's memory, freed with it."""
    fake.memory_estimate = lambda n, nnz, dt, mt: 10_000_000
    val, row, col, n = _system("general", dtype)
    A = standin.dense(val, row, col, n)
    eng = _engine(val, row, col, n, "general")
    eng.factorize()
    owner = fake.record_for(eng)
    assert eng.info()["has_twin"] is False
    B = _rows(n, 2, dtype)
    m = fake.mark()
    X = eng.solve(B, adjoint=True)
    assert standin.rel_err(X, _ref(A, B, adjoint=True)) < 1e-12
    created = fake.created_handles(m)
    assert len(created) == 1
    twin = fake.record(created[0])
    assert (twin.mtype, twin.mview) == ("GENERAL", "FULL")
    assert twin.phases == ["ANALYSIS", "FACTORIZATION", "SOLVE"]
    assert np.array_equal(twin.dense(), A.mH.resolve_conj().numpy())
    ref_t = _csr(val.conj(), col, row, n)
    assert twin.pattern[0].tolist() == ref_t.indptr.tolist()
    assert twin.pattern[1].tolist() == ref_t.indices.tolist()
    info = eng.info()
    assert info["has_twin"] is True and info["device_memory_bytes"] >= 2 * 10_000_000
    m = fake.mark()
    eng.solve(B, adjoint=True)
    assert fake.phases(m) == ["SOLVE"] and fake.created_handles(m) == []
    val2 = val * 1.25
    eng.set_values(val2)
    m = fake.mark()
    eng.factorize()
    assert fake.phases(m) == ["FACTORIZATION"] and fake.count("FACTORIZATION", m, twin.id) == 0
    A2 = standin.dense(val2, row, col, n)
    m = fake.mark()
    X = eng.solve(B, adjoint=True)
    assert fake.count("FACTORIZATION", m, twin.id) == 1 and fake.count("ANALYSIS", m) == 0
    assert standin.rel_err(X, _ref(A2, B, adjoint=True)) < 1e-12
    assert standin.rel_err(eng.solve(B), _ref(A2, B)) < 1e-12
    eng.free()
    assert owner.destroyed is not None and twin.destroyed is not None
    fake.assert_no_leaks()


@pytest.mark.parametrize("failure", ["ANALYSIS", "FACTORIZATION", "SOLVE", "INFO"])
def test_failed_twin_is_dropped_and_the_owner_stays_usable(fake, failure):
    """C8 / C16: a twin whose construction, factorisation or solve fails is dropped
    (``has_twin`` False); the owner keeps solving forward; the next adjoint solve builds a
    new twin."""
    val, row, col, n = _system("general", c128)
    A = standin.dense(val, row, col, n)
    eng = _engine(val, row, col, n, "general")
    eng.factorize()
    B = _rows(n, 2, c128)
    if failure == "INFO":
        fake.info_queue.append(3)
    else:
        fake.fail_next(failure, RuntimeError("stand-in: twin failure"))
    with pytest.raises(torch_sla.CudssError):
        eng.solve(B, adjoint=True)
    assert eng.freed is False
    assert eng.info()["has_twin"] is False
    assert standin.rel_err(eng.solve(B), _ref(A, B)) < 1e-12
    m = fake.mark()
    assert standin.rel_err(eng.solve(B, adjoint=True), _ref(A, B, adjoint=True)) < 1e-12
    assert len(fake.created_handles(m)) == 1
    eng.free()
    gc.collect()
    fake.assert_no_leaks()


def test_lazy_conjugate_and_negative_bits_are_resolved(fake):
    """4.1 / C5 / section 2.1: tensors with the lazy conjugate or negative bit are made
    physical before their pointer is handed over, for values and right-hand sides."""
    val, row, col, n = _system("general", c128)
    A = standin.dense(val, row, col, n)
    eng = _engine(val.conj(), row, col, n, "general")                 # values: conjugate bit
    eng.factorize()
    Ac = A.conj().resolve_conj()
    B = _rows(n, 2, c128)
    for Bk in (B[:1], B):
        Bc = Bk.conj()
        assert Bc.is_conj()
        assert standin.rel_err(eng.solve(Bc), _ref(Ac, Bc.resolve_conj())) < 1e-12
    val2 = val * (1.5 - 0.25j)
    assert eng.set_values(val2.conj()) is True
    eng.factorize()
    A2c = standin.dense(val2, row, col, n).conj().resolve_conj()
    assert standin.rel_err(eng.solve(B), _ref(A2c, B)) < 1e-12
    eng.free()
    neg_view = getattr(torch, "_neg_view", None)
    if neg_view is None:
        return
    rval, rrow, rcol, rn = _system("general", f64)
    Ar = standin.dense(rval, rrow, rcol, rn)
    vn = neg_view(-rval)
    assert vn.is_neg()
    eng = _engine(vn, rrow, rcol, rn, "general")
    eng.factorize()
    Br = _rows(rn, 2)
    Bn = neg_view(-Br)
    assert Bn.is_neg() and Bn.is_contiguous()
    assert standin.rel_err(eng.solve(Bn), _ref(Ar, Br)) < 1e-12
    eng.free()


def test_nvmath_solve_resolves_lazy_bits_of_b_and_values(fake):
    """5.1: "a right-hand side carrying the lazy conjugate bit is solved correctly" (the
    0.4.1 defect for an ``[n]`` right-hand side ``b.conj()``)."""
    val, row, col, n = _system("csym", c128)
    A = standin.dense(val, row, col, n)
    for b in (standin.rhs(n, None, c128), standin.rhs(n, 2, c128)):
        x = _solve(val, row, col, n, b.conj(), "symmetric")
        assert standin.rel_err(x, torch.linalg.solve(A, b.conj().resolve_conj())) < 1e-12
    x = _solve(val.conj(), row, col, n, standin.rhs(n, None, c128), "symmetric")
    assert standin.rel_err(x, torch.linalg.solve(A.conj().resolve_conj(), standin.rhs(n, None, c128))) < 1e-12


def test_trailing_empty_rows(fake):
    """4.1: rows without entries, trailing ones included, are legal: ``crow`` has ``n + 1``
    entries and cuDSS reads a consistent pattern (the matrix is singular; cuDSS perturbs the
    pivot without an error, section 2.1)."""
    sub = standin.SystemLayout(5)
    val = sub.values("general", sub.theta0("general"))
    n = 8                                               # rows and columns 5, 6, 7 are empty
    eng = _engine(val, sub.row, sub.col, n, "general")
    nnz = _csr(val, sub.row, sub.col, n).nnz
    assert eng.crow.numel() == n + 1
    assert eng.crow.tolist() == _csr(val, sub.row, sub.col, n).indptr.tolist()
    assert eng.crow[-4:].tolist() == [nnz] * 4
    eng.factorize()
    rec = fake.record_for(eng)
    assert rec.pattern[0].tolist() == eng.crow.tolist()
    eng.free()


def test_duplicate_entries_are_summed(fake):
    """4.1: duplicate COO entries are summed (merged pattern, ``index_add_`` of the runs); a
    COO array with other duplicates that sums to the same CSR values is a value hit (C5: on
    the CPU)."""
    val, row, col, n = _system("general")
    val = torch.round(val * 8) / 8                      # dyadic values: exact sums
    positions = [0, 3, 5, 9, 12]
    vd, rd, cd = standin.split_duplicates(val, row, col, positions, fraction=0.5)
    eng = _engine(vd, rd, cd, n, "general")
    ref = _csr(val, row, col, n)
    assert eng.ccol.numel() == ref.nnz < vd.numel()
    assert eng.crow.tolist() == ref.indptr.tolist() and eng.ccol.tolist() == ref.indices.tolist()
    assert np.array_equal(eng.cval.numpy(), ref.data)
    eng.factorize()
    A = standin.dense(vd, rd, cd, n)
    assert standin.rel_err(eng.solve(_rows(n, 2)), _ref(A, _rows(n, 2))) < 1e-12
    vd2, _, _ = standin.split_duplicates(val, row, col, positions, fraction=0.25)
    assert not torch.equal(vd2, vd)
    assert eng.set_values(vd2) is False
    eng.free()


def test_out_of_range_indices_raise_in_nvmath_solve(fake):
    """5.1: out-of-range indices raise ``ValueError`` instead of reading out of bounds."""
    val, row, col, n = _system("general")
    for bad_value in (n, -1):
        bad = col.clone()
        bad[2] = bad_value
        with pytest.raises(ValueError):
            _solve(val, row, bad, n, standin.rhs(n))
    gc.collect()
    fake.assert_no_leaks()
    assert len(_cache()) == 0


def test_info_reports_the_factorisation(fake):
    """4.5: the keys, ``device_memory_bytes`` an int at least the permanent estimate."""
    fake.memory_estimate = lambda n, nnz, dt, mt: 123_456_789
    fake.lu_nnz = 1000
    val, row, col, n = _system("spd")
    eng = _engine(val, row, col, n, "hpd")
    eng.factorize()
    info = eng.info()
    assert set(_INFO_KEYS) <= set(info)
    assert info["matrix_type"] == "spd" and info["n"] == n and info["nnz"] == val.numel()
    assert info["generation"] == 1 and info["factor_nnz"] == 1000 and info["npivots"] == 0
    assert info["has_twin"] is False
    dmb = info["device_memory_bytes"]
    assert isinstance(dmb, int) and 123_456_789 <= dmb < 123_456_789 + SLACK
    assert info["analysis_seconds"] >= 0 and info["factorization_seconds"] >= 0
    eng.free()


@pytest.mark.parametrize("mode", ["missing", "exception", "huge"])
def test_unknown_memory_estimate_falls_back_to_the_factor_size(fake, mode):
    """4.2: a missing ``MEMORY_ESTIMATES``, an exception, or a value of 2**62 or more is
    unknown; then ``factor_nnz * itemsize`` is used."""
    fake.memory_estimates_mode = mode
    fake.lu_nnz = 10_000_000
    val, row, col, n = _system("general", c128)
    eng = _engine(val, row, col, n, "general")
    eng.factorize()
    dmb = eng.info()["device_memory_bytes"]
    assert isinstance(dmb, int) and 16 * 10_000_000 <= dmb < 16 * 10_000_000 + SLACK
    eng.free()


def test_unknown_estimate_and_factor_size(fake):
    """4.2 / 4.5: everything unknown: ``factor_nnz`` and ``npivots`` are ``None`` and
    ``device_memory_bytes`` is an int holding only the engine's own tensors."""
    fake.memory_estimates_mode = "missing"
    fake.lu_nnz_missing = True
    fake.npivots_missing = True
    val, row, col, n = _system("general")
    eng = _engine(val, row, col, n, "general")
    eng.factorize()
    info = eng.info()
    assert info["factor_nnz"] is None and info["npivots"] is None
    assert isinstance(info["device_memory_bytes"], int) and 0 <= info["device_memory_bytes"] < SLACK
    eng.free()


@pytest.mark.parametrize("kind,dtype,mtype,code", [
    ("symmetric", f64, "spd", None),         # indefinite matrix typed spd: cuDSS reports INFO = 1
    ("hermitian", c128, "hpd", None),
    ("general", f64, "general", 7),
    ("csym", c128, "symmetric", 5),
])
def test_info_nonzero_raises_and_frees_the_engine(fake, kind, dtype, mtype, code):
    """4.4 / D6: ``INFO != 0`` frees the engine and raises ``CudssFactorizationError`` with
    the code, the matrix type and, for spd / hpd, the positive-definiteness hint."""
    if code is not None:
        fake.info_queue.append(code)
    val, row, col, n = _system(kind, dtype)
    eng = _engine(val, row, col, n, mtype)
    with pytest.raises(torch_sla.CudssFactorizationError) as excinfo:
        eng.factorize()
    message = str(excinfo.value)
    assert str(code if code is not None else 1) in message and mtype in message
    if mtype in ("spd", "hpd"):
        assert "positive definite" in message.lower()
    assert eng.freed is True
    fake.assert_no_leaks()


@pytest.mark.parametrize("phase", ["ANALYSIS", "FACTORIZATION", "SOLVE"])
def test_execute_failure_frees_the_engine_and_raises_cudss_error(fake, phase):
    """4.4 and C2: an exception from ``execute`` frees the engine and is re-raised as
    ``CudssError`` naming the phase, ``from`` the original."""
    val, row, col, n = _system("general")
    eng = _engine(val, row, col, n, "general")
    if phase == "SOLVE":
        eng.factorize()
    exc = RuntimeError("stand-in: execute failed")
    fake.fail_next(phase, exc)
    with pytest.raises(torch_sla.CudssError, match=_phase_regex(phase)) as excinfo:
        if phase == "SOLVE":
            eng.solve(_rows(n, 1))
        else:
            eng.factorize()
    assert excinfo.value.__cause__ is exc
    assert eng.freed is True
    fake.assert_no_leaks()


def _oom_errors():
    makers = [standin.alloc_failed, lambda: RuntimeError("CUDA error: Out Of Memory (stand-in)")]
    if hasattr(torch, "OutOfMemoryError"):
        makers.append(lambda: torch.OutOfMemoryError("stand-in"))
    return makers


@pytest.mark.parametrize("phase", ["ANALYSIS", "FACTORIZATION", "SOLVE"])
@pytest.mark.parametrize("make", _oom_errors(), ids=["alloc_failed", "out_of_memory_text", "torch_oom"][:len(_oom_errors())])
def test_out_of_memory_is_reraised_unchanged(fake, phase, make):
    """4.2 / 4.4: an out-of-memory condition is re-raised unchanged after freeing the engine.
    Reading: the SOLVE phase follows the same rule (C2: "like the other phases")."""
    val, row, col, n = _system("general")
    eng = _engine(val, row, col, n, "general")
    if phase == "SOLVE":
        eng.factorize()
    exc = make()
    fake.fail_next(phase, exc)
    with pytest.raises(type(exc)) as excinfo:
        if phase == "SOLVE":
            eng.solve(_rows(n, 1))
        else:
            eng.factorize()
    assert excinfo.value is exc
    assert eng.freed is True
    fake.assert_no_leaks()


def test_free_destroys_in_order_and_is_idempotent(fake):
    """4.2 / 4.4: scratch descriptors, then ``data_destroy``, ``config_destroy``,
    ``matrix_destroy(A)``, ``destroy``; a second ``free`` calls nothing."""
    val, row, col, n = _system("general")
    eng = _engine(val, row, col, n, "general")
    eng.factorize()
    eng.solve(_rows(n, 2))
    rec = fake.record_for(eng)
    m = fake.mark()
    eng.free()
    log = fake.log[m:]

    def first(name, **match):
        for i, (nm, kw) in enumerate(log):
            if nm == name and all(kw.get(k) == v for k, v in match.items()):
                return i
        raise AssertionError(f"{name} {match} not called: {log}")

    i_data = first("data_destroy", handle=rec.id)
    i_config = first("config_destroy", config=rec.config)
    i_matrix = first("matrix_destroy", desc=rec.csr)
    i_handle = first("destroy", handle=rec.id)
    assert i_data < i_config < i_matrix < i_handle
    assert rec.scratch and all(first("matrix_destroy", desc=d) < i_data for d in rec.scratch)
    assert eng.freed is True
    m = fake.mark()
    eng.free()
    assert fake.mark() == m
    fake.assert_no_leaks()


def test_finaliser_releases_a_dropped_engine(fake):
    """4.4: a ``weakref.finalize`` destroys the handles when the engine is collected."""
    val, row, col, n = _system("general")
    eng = _engine(val, row, col, n, "general")
    eng.factorize()
    rec = fake.record_for(eng)
    del eng
    gc.collect()
    assert rec.destroyed is not None
    fake.assert_no_leaks()


@pytest.mark.parametrize("target", ["create", "config_create", "data_create", "matrix_create_csr",
                                    "matrix_create_dn"])
def test_failed_construction_leaves_nothing_alive(fake, target):
    """4.4 / C16: ``free()`` is safe after a failed construction: nothing stays alive."""
    fake.fail_next(target, RuntimeError("stand-in: construction failed"))
    val, row, col, n = _system("general")
    with pytest.raises(Exception):
        _engine(val, row, col, n, "general")
    gc.collect()
    fake.assert_no_leaks()


def test_engine_records_no_graph_and_keeps_none_alive(fake):
    """Section 4: everything runs under ``no_grad`` on detached inputs; the engine neither
    records a graph nor keeps the caller's graph alive."""
    lay = standin.SystemLayout(8)
    theta = lay.theta0("general")[0].clone().requires_grad_(True)
    theta_ref = weakref.ref(theta)
    val = theta * 1.0
    eng = _engine(val, lay.row, lay.col, 8, "general")
    assert eng.cval.requires_grad is False and eng.cval.grad_fn is None
    eng.factorize()
    B = _rows(8, 2).requires_grad_(True)
    X = eng.solve(B)
    assert X.requires_grad is False and X.grad_fn is None
    del theta, val
    gc.collect()
    assert theta_ref() is None
    eng.free()


def test_inference_mode_engine_can_be_updated_outside(fake):
    """C3: an engine created inside ``torch.inference_mode()`` can be updated outside one."""
    val, row, col, n = _system("general")
    with torch.inference_mode():
        vi, ri, ci = val.clone(), row.clone(), col.clone()
        eng = _engine(vi, ri, ci, n, "general")
        eng.factorize()
        Xi = eng.solve(_rows(n, 2))
    assert standin.rel_err(Xi, _ref(standin.dense(val, row, col, n), _rows(n, 2))) < 1e-12
    val2 = val * 2.0
    assert eng.set_values(val2) is True
    eng.factorize()
    assert standin.rel_err(eng.solve(_rows(n, 2)), _ref(standin.dense(val2, row, col, n), _rows(n, 2))) < 1e-12
    eng.free()


@pytest.mark.parametrize("kind,dtype,mtype", [("general", f32, "general"), ("spd", f32, "spd"),
                                              ("general", c64, "general"), ("hpd", c64, "hpd"),
                                              ("csym", c64, "symmetric")])
def test_single_precision(fake, kind, dtype, mtype):
    """float32 / complex64 values through the cache, forward and adjoint."""
    val, row, col, n = _system(kind, dtype)
    A = standin.dense(val, row, col, n).to(c128 if dtype.is_complex else f64)
    b = standin.rhs(n, 2, dtype)
    x = _solve(val, row, col, n, b, mtype)
    y = _solve(val, row, col, n, b, mtype, adjoint=True)
    assert x.dtype == dtype and y.dtype == dtype
    bw = b.to(A.dtype)
    assert standin.rel_err(x, torch.linalg.solve(A, bw)) < 1e-4
    assert standin.rel_err(y, torch.linalg.solve(A.mH, bw)) < 1e-4


# =====================================================================
# CUDSS_CACHE (section 5, C1 to C4, C14, C16)
# =====================================================================

def test_stats_keys_and_len(fake):
    cache = _cache()
    s = cache.stats()
    assert set(_STATS_KEYS) <= set(s)
    assert isinstance(s["bytes"], dict) and s["enabled"] is True and s["max_plans"] == 8
    val, row, col, n = _system("general")
    _solve(val, row, col, n, standin.rhs(n))
    s = cache.stats()
    assert len(cache) == s["plans"] == 1
    assert set(s["bytes"]) == {"cpu"} and _bytes(s) > 0                 # C8: keyed by str(device)


def test_three_costs_of_a_lease(fake):
    """5: same matrix -> nothing; same pattern -> numeric factorisation; new pattern ->
    analysis + factorisation; the counters."""
    cache = _cache()
    val, row, col, n = _system("spd")
    b = standin.rhs(n)
    s0 = cache.stats()
    runs = [((val, row, col, n), ["ANALYSIS", "FACTORIZATION", "SOLVE"]),
            ((val.clone(), row, col, n), ["SOLVE"]),
            ((val * 2.0, row, col, n), ["FACTORIZATION", "SOLVE"])]
    other = _system("spd", n=9)
    runs.append((other, ["ANALYSIS", "FACTORIZATION", "SOLVE"]))
    for (v, r, c, nn), phases in runs:
        m = fake.mark()
        x = _solve(v, r, c, nn, standin.rhs(nn), "spd")
        assert fake.phases(m) == phases
        assert standin.rel_err(x, torch.linalg.solve(standin.dense(v, r, c, nn), standin.rhs(nn))) < 1e-12
    d = _delta(s0, cache.stats())
    assert d["pattern_misses"] == 2 and d["pattern_hits"] == 2 and d["value_hits"] == 1
    assert d["analyses"] == 2 and d["factorizations"] == 3 and d["solves"] == 4
    assert d["temporary"] == 0 and d["evictions"] == 0
    assert len(cache) == cache.stats()["plans"] == 2


def test_equal_values_in_another_tensor_or_with_other_duplicates_are_value_hits(fake):
    """10 A: no numeric phase for equal values arriving in another tensor, or in a COO array
    with duplicates that sums to the same CSR values (C5: asserted on the CPU only)."""
    val, row, col, n = _system("general")
    val = torch.round(val * 8) / 8
    positions = [1, 4, 6]
    vd, rd, cd = standin.split_duplicates(val, row, col, positions, fraction=0.5)
    b = standin.rhs(n)
    _solve(vd, rd, cd, n, b)
    m = fake.mark()
    _solve(vd.clone(), rd, cd, n, b)
    vd2, _, _ = standin.split_duplicates(val, row, col, positions, fraction=0.25)
    x = _solve(vd2, rd, cd, n, b)
    assert fake.phases(m) == ["SOLVE", "SOLVE"]
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(vd, rd, cd, n), b)) < 1e-12


def test_pattern_lookup_by_identity_and_by_content(fake):
    """5: identical objects and equal copies hit; a permuted COO order of the same matrix
    and a different pattern with the same ``n`` and ``nnz`` miss (D4: the pattern is the
    content of ``(row, col)``), and each solve returns the solution of its own matrix."""
    val, row, col, n = _system("general")
    b = standin.rhs(n)
    _solve(val, row, col, n, b)
    for r, c in ((row, col), (row.clone(), col.clone())):
        m = fake.mark()
        _solve(val, r, c, n, b)
        assert fake.phases(m) == ["SOLVE"]
    p = torch.randperm(val.numel(), generator=torch.Generator().manual_seed(5))
    m = fake.mark()
    x = _solve(val[p], row[p], col[p], n, b)
    assert fake.count("ANALYSIS", m) == 1
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val, row, col, n), b)) < 1e-12
    # same n and nnz, another pattern: the coupling (1, n-3) moved to (2, n-2)
    r2, c2 = row.clone(), col.clone()
    r2[(row == 1) & (col == n - 3)] = 2
    c2[(row == 1) & (col == n - 3)] = n - 2
    c2[(row == n - 3) & (col == 1)] = 2
    r2[(row == n - 3) & (col == 1)] = n - 2
    m = fake.mark()
    x = _solve(val, r2, c2, n, b)
    assert fake.count("ANALYSIS", m) == 1
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val, r2, c2, n), b)) < 1e-12


def test_index_tensors_modified_in_place(fake):
    """5: an in-place change of ``row`` / ``col`` moves ``_version``, so the identity shortcut
    is not taken: a changed pattern misses, an unchanged content hits by comparison."""
    val, row, col, n = _system("general")
    row, col = row.clone(), col.clone()
    b = standin.rhs(n)
    _solve(val, row, col, n, b)
    p = torch.randperm(val.numel(), generator=torch.Generator().manual_seed(9))
    row.copy_(row[p].clone())
    col.copy_(col[p].clone())
    m = fake.mark()
    x = _solve(val[p], row, col, n, b)
    assert fake.count("ANALYSIS", m) == 1
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val[p], row, col, n), b)) < 1e-12
    row.add_(0)                                    # in place, same content
    m = fake.mark()
    x = _solve(val[p] * 1.0, row, col, n, b)
    assert fake.count("ANALYSIS", m) == 0
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val[p], row, col, n), b)) < 1e-12


def test_int32_and_int64_indices_are_separate_entries(fake):
    """5: the index dtypes are part of the key."""
    val, row, col, n = _system("general")
    b = standin.rhs(n)
    _solve(val, row, col, n, b)
    m = fake.mark()
    x = _solve(val, row.int(), col.int(), n, b)
    assert fake.count("ANALYSIS", m) == 1 and len(_cache()) == 2
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val, row, col, n), b)) < 1e-12


def test_key_separates_dtype_and_type_but_not_normalised_types(fake):
    """5: value dtype and normalised matrix type are in the key: real ``hpd`` is ``spd``."""
    val, row, col, n = _system("spd")
    b = standin.rhs(n)
    _solve(val, row, col, n, b, "spd")
    m = fake.mark()
    _solve(val, row, col, n, b, "hpd")
    assert fake.phases(m) == ["SOLVE"]
    m = fake.mark()
    _solve(val, row, col, n, b, "symmetric")
    _solve(val.to(c128), row, col, n, b.to(c128), "spd")
    assert fake.count("ANALYSIS", m) == 2 and len(_cache()) == 3


def test_inference_mode_index_tensors_are_looked_up_by_content(fake):
    """C3: ``row`` / ``col`` created under ``torch.inference_mode()``: no identity shortcut,
    lookup by content; values set outside the inference block work."""
    val, row, col, n = _system("general")
    b = standin.rhs(n)
    with torch.inference_mode():
        ri, ci, vi, bi = row.clone(), col.clone(), val.clone(), b.clone()
        x = _solve(vi, ri, ci, n, bi)
    A = standin.dense(val, row, col, n)
    assert standin.rel_err(x, torch.linalg.solve(A, b)) < 1e-12
    m = fake.mark()
    x = _solve(val * 2.0, ri, ci, n, b)
    assert fake.phases(m) == ["FACTORIZATION", "SOLVE"]
    assert standin.rel_err(x, torch.linalg.solve(A * 2.0, b)) < 1e-12
    p = torch.randperm(val.numel(), generator=torch.Generator().manual_seed(4))
    with torch.inference_mode():
        ri.copy_(ri[p].clone())
        ci.copy_(ci[p].clone())
    m = fake.mark()
    x = _solve(val[p], ri, ci, n, b)
    assert fake.count("ANALYSIS", m) == 1
    assert standin.rel_err(x, torch.linalg.solve(A, b)) < 1e-12


def test_cache_keeps_neither_values_nor_index_tensors_alive(fake):
    """5: weak references to ``row`` / ``col`` and private clones; the values are not kept."""
    lay = standin.SystemLayout(8)
    theta = lay.theta0("general")[0].clone().requires_grad_(True)
    row, col = lay.row.clone(), lay.col.clone()
    refs = [weakref.ref(t) for t in (theta, row, col)]
    x = _solve(theta * 1.0, row, col, 8, standin.rhs(8))
    del theta, row, col, x
    gc.collect()
    assert [r() for r in refs] == [None, None, None]
    m = fake.mark()
    _solve(lay.theta0("general")[0], lay.row.clone(), lay.col.clone(), 8, standin.rhs(8))
    assert fake.phases(m) == ["SOLVE"]


def _engine_of(system):
    """The cached engine of ``system`` (a lease that hits), kept alive by the caller: an
    evicted or cleared engine must be freed even while somebody still references it."""
    val, row, col, n = system
    with _cache().lease(val, row, col, (n, n), "general") as eng:
        return eng


def test_lru_eviction_with_max_plans(fake):
    """5: least recently used first, globally up to ``max_plans``; evicted plans are freed."""
    cache = _cache()
    cache.set_limits(max_plans=2)
    systems = {k: _system("general", n=k) for k in (6, 7, 8)}
    handles, engines = {}, {}
    for k in (6, 7):
        m = fake.mark()
        _solve(*systems[k], standin.rhs(k))
        handles[k] = fake.created_handles(m)[0]
        engines[k] = _engine_of(systems[k])
    _solve(*systems[6], standin.rhs(6))                      # 6 becomes most recently used
    s0 = cache.stats()
    _solve(*systems[8], standin.rhs(8))
    s1 = cache.stats()
    assert s1["plans"] == len(cache) == 2 and _delta(s0, s1)["evictions"] == 1
    assert engines[7].freed is True and fake.record(handles[7]).destroyed is not None
    assert engines[6].freed is False and fake.record(handles[6]).destroyed is None
    m = fake.mark()
    _solve(*systems[6], standin.rhs(6))
    assert fake.count("ANALYSIS", m) == 0
    m = fake.mark()
    _solve(*systems[7], standin.rhs(7))
    assert fake.count("ANALYSIS", m) == 1


def test_set_limits_validates_and_evicts_at_once(fake):
    """5: ``set_limits`` validates (``ValueError``), ``None`` leaves a limit unchanged, and it
    evicts at once."""
    cache = _cache()
    with pytest.raises(ValueError):
        cache.set_limits(max_plans=-1)
    with pytest.raises(ValueError):
        cache.set_limits(max_bytes=-1)
    for k in (6, 7, 8):
        _solve(*_system("general", n=k), standin.rhs(k))
    s0 = cache.stats()
    m = fake.mark()
    cache.set_limits(max_plans=1)
    s1 = cache.stats()
    assert len(cache) == s1["plans"] == 1 and s1["max_plans"] == 1
    assert _delta(s0, s1)["evictions"] == 2 and len(fake.destroyed_handles(m)) == 2
    cache.set_limits()
    assert cache.stats()["max_plans"] == 1
    cache.set_limits(max_bytes=123456789)
    assert cache.stats()["max_bytes"] == 123456789 and cache.stats()["max_plans"] == 1


def test_byte_budget(fake):
    """5: ``max_bytes`` (per device; one device here): least recently used entries are freed
    until the budget holds; ``stats()["bytes"]`` counts the kept plans."""
    cache = _cache()
    fake.memory_estimate = lambda n, nnz, dt, mt: n * GB // 10
    cache.set_limits(max_bytes=int(2.5 * GB))
    handles, engines = {}, {}
    for k in (10, 11):
        m = fake.mark()
        _solve(*_system("general", n=k), standin.rhs(k))
        handles[k] = fake.created_handles(m)[0]
        engines[k] = _engine_of(_system("general", n=k))
    s = cache.stats()
    assert s["plans"] == 2 and int(2.1 * GB) <= _bytes(s) < int(2.1 * GB) + SLACK
    s0 = s
    _solve(*_system("general", n=12), standin.rhs(12))
    s1 = cache.stats()
    assert s1["plans"] == 2 and _delta(s0, s1)["evictions"] == 1
    assert int(2.3 * GB) <= _bytes(s1) <= int(2.5 * GB)
    assert engines[10].freed is True and fake.record(handles[10]).destroyed is not None
    assert engines[11].freed is False and fake.record(handles[11]).destroyed is None


def test_oversized_plan_is_temporary_and_evicts_nothing(fake):
    """5: a plan that alone exceeds the budget is used by its lease and freed (0.4.1
    behaviour); the cached plans stay."""
    cache = _cache()
    fake.memory_estimate = lambda n, nnz, dt, mt: 5 * GB if n == 12 else GB // 10
    cache.set_limits(max_bytes=2 * GB)
    for k in (10, 11):
        _solve(*_system("general", n=k), standin.rhs(k))
    s0 = cache.stats()
    for _ in range(2):
        m = fake.mark()
        v, r, c, k = _system("general", n=12)
        x = _solve(v, r, c, k, standin.rhs(k))
        assert fake.phases(m) == ["ANALYSIS", "FACTORIZATION", "SOLVE"]
        (h,) = fake.created_handles(m)
        assert fake.record(h).destroyed is not None
        assert standin.rel_err(x, torch.linalg.solve(standin.dense(v, r, c, k), standin.rhs(k))) < 1e-12
    s1 = cache.stats()
    d = _delta(s0, s1)
    assert d["temporary"] == 2 and d["evictions"] == 0 and s1["plans"] == 2


def test_max_plans_zero_keeps_nothing(fake):
    """5: ``max_plans == 0``: every lease gets a temporary engine."""
    cache = _cache()
    cache.set_limits(max_plans=0)
    val, row, col, n = _system("general")
    s0 = cache.stats()
    for _ in range(2):
        m = fake.mark()
        _solve(val, row, col, n, standin.rhs(n))
        assert fake.phases(m) == ["ANALYSIS", "FACTORIZATION", "SOLVE"]
        assert len(fake.created_handles(m)) == len(fake.destroyed_handles(m)) == 1
    assert len(cache) == 0 and _delta(s0, cache.stats())["temporary"] == 2
    fake.assert_no_leaks()


def test_disabled_cache_keeps_nothing(fake):
    """5 / 5.1: setting ``enabled = False`` clears; then every call runs one analysis, one
    factorisation and one solve and keeps nothing, also for a general adjoint solve."""
    cache = _cache()
    val, row, col, n = _system("general", c128)
    A = standin.dense(val, row, col, n)
    b = standin.rhs(n, None, c128)
    m = fake.mark()
    _solve(val, row, col, n, b)
    (h,) = fake.created_handles(m)
    cache.enabled = False
    assert cache.enabled is False and len(cache) == 0
    assert fake.record(h).destroyed is not None
    for adjoint in (False, True, False):
        m = fake.mark()
        x = _solve(val, row, col, n, b, adjoint=adjoint)
        assert fake.phases(m) == ["ANALYSIS", "FACTORIZATION", "SOLVE"]
        assert len(fake.created_handles(m)) == len(fake.destroyed_handles(m)) == 1
        assert standin.rel_err(x, torch.linalg.solve(A.mH if adjoint else A, b)) < 1e-12
    assert len(cache) == 0
    fake.assert_no_leaks()


def test_environment_variable_and_defaults():
    """5: ``enabled`` is ``False`` initially iff ``TORCH_SLA_CUDSS_CACHE`` (lower-cased) is
    ``0``, ``false`` or ``off``; defaults ``max_plans == 8``, ``max_bytes is None``."""
    code = ("import json, torch_sla; c = torch_sla.CUDSS_CACHE; s = c.stats(); "
            "print('RESULT', json.dumps([c.enabled, s['max_plans'], s['max_bytes'], s['plans']]))")
    root = os.path.dirname(os.path.dirname(os.path.abspath(torch_sla.__file__)))
    cases = {None: True, "1": True, "0": False, "FALSE": False, "Off": False}
    procs = {}
    for value in cases:
        env = dict(os.environ)
        env.pop("TORCH_SLA_CUDSS_CACHE", None)
        if value is not None:
            env["TORCH_SLA_CUDSS_CACHE"] = value
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        procs[value] = subprocess.Popen([sys.executable, "-c", code], cwd=root, env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for value, proc in procs.items():
        out, err = proc.communicate(timeout=600)
        lines = [ln for ln in out.splitlines() if ln.startswith("RESULT ")]
        assert proc.returncode == 0 and lines, err[-2000:]
        enabled, max_plans, max_bytes, plans = json.loads(lines[-1][len("RESULT "):])
        assert enabled is cases[value], value
        assert (max_plans, max_bytes, plans) == (8, None, 0)


@pytest.mark.parametrize("target", ["create", "ANALYSIS", "FACTORIZATION"])
def test_out_of_memory_clears_unleased_plans_and_retries_once(fake, target):
    """5: an out-of-memory condition while building or factorising frees every unleased
    entry and tries once more."""
    cache = _cache()
    handles = []
    for k in (6, 7):
        m = fake.mark()
        _solve(*_system("general", n=k), standin.rhs(k))
        handles += fake.created_handles(m)
    s0 = cache.stats()
    fake.fail_next(target, standin.alloc_failed())
    v, r, c, k = _system("general", n=8)
    x = _solve(v, r, c, k, standin.rhs(k))
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(v, r, c, k), standin.rhs(k))) < 1e-12
    s1 = cache.stats()
    assert _delta(s0, s1)["oom_clears"] == 1 and s1["plans"] == 1
    assert all(fake.record(h).destroyed is not None for h in handles)
    assert fake.live()["handles"] == 1


def test_out_of_memory_twice_propagates(fake):
    """5: a second failure propagates; nothing leaks."""
    cache = _cache()
    _solve(*_system("general", n=6), standin.rhs(6))
    s0 = cache.stats()
    fake.fail_next("FACTORIZATION", standin.alloc_failed(), times=2)
    with pytest.raises(standin.cuDSSError, match="ALLOC_FAILED"):
        _solve(*_system("general", n=7), standin.rhs(7))
    s1 = cache.stats()
    assert _delta(s0, s1)["oom_clears"] == 1 and s1["plans"] == 0
    gc.collect()
    fake.assert_no_leaks()


def test_out_of_memory_while_refactorising_a_cached_entry(fake):
    """C2: a cached entry whose ``factorize`` fails is removed and its engine freed before the
    retry; the retry builds a new engine for the new values."""
    cache = _cache()
    val, row, col, n = _system("general")
    b = standin.rhs(n)
    m = fake.mark()
    _solve(val, row, col, n, b)
    (h,) = fake.created_handles(m)
    fake.fail_next("FACTORIZATION", standin.alloc_failed())
    m = fake.mark()
    x = _solve(val * 2.0, row, col, n, b)
    assert fake.phases(m) == ["FACTORIZATION", "ANALYSIS", "FACTORIZATION", "SOLVE"]
    assert fake.record(h).destroyed is not None and len(cache) == 1
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val * 2.0, row, col, n), b)) < 1e-12


def test_failed_refactorisation_of_a_cached_entry_removes_it(fake):
    """C2 / D6: ``INFO != 0`` on a cached entry: the entry leaves the cache with its bytes and
    its engine is destroyed; the next call builds a new engine."""
    cache = _cache()
    lay = standin.SystemLayout(8)
    good = lay.values("spd", lay.theta0("spd"))
    bad = lay.values("symmetric", lay.theta0("symmetric"))        # indefinite
    b = standin.rhs(8)
    _solve(good, lay.row, lay.col, 8, b, "spd")
    with pytest.raises(torch_sla.CudssFactorizationError):
        _solve(bad, lay.row, lay.col, 8, b, "spd")
    s = cache.stats()
    assert len(cache) == s["plans"] == 0 and _bytes(s) == 0
    fake.assert_no_leaks()
    m = fake.mark()
    x = _solve(good, lay.row, lay.col, 8, b, "spd")
    assert fake.count("ANALYSIS", m) == 1
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(good, lay.row, lay.col, 8), b)) < 1e-12


def test_failed_first_factorisation_leaves_nothing(fake):
    """C16: a newly built engine that fails before the lease body starts is freed."""
    lay = standin.SystemLayout(8)
    bad = lay.values("symmetric", lay.theta0("symmetric"))
    with pytest.raises(torch_sla.CudssFactorizationError):
        _solve(bad, lay.row, lay.col, 8, standin.rhs(8), "spd")
    assert len(_cache()) == 0
    gc.collect()
    fake.assert_no_leaks()


def test_solve_failure_removes_the_entry(fake):
    """C2: an exception in the SOLVE phase frees the engine and raises ``CudssError``; the
    entry leaves the cache with its bytes; the next call works."""
    cache = _cache()
    val, row, col, n = _system("general")
    b = standin.rhs(n)
    _solve(val, row, col, n, b)
    fake.fail_next("SOLVE", RuntimeError("stand-in: solve failed"))
    with pytest.raises(torch_sla.CudssError):
        _solve(val, row, col, n, b)
    s = cache.stats()
    assert len(cache) == s["plans"] == 0 and _bytes(s) == 0
    fake.assert_no_leaks()
    x = _solve(val, row, col, n, b)
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val, row, col, n), b)) < 1e-12


def test_lease_body_exception_unmarks_the_entry(fake):
    """C2: the body runs in ``try ... finally``; the entry stays cached and usable."""
    cache = _cache()
    val, row, col, n = _system("general")
    with pytest.raises(KeyError):
        with cache.lease(val, row, col, (n, n), "general") as eng:
            raise KeyError("body")
    assert len(cache) == 1 and eng.freed is False
    m = fake.mark()
    with cache.lease(val, row, col, (n, n), "general") as eng2:
        assert eng2 is eng
    assert fake.created_handles(m) == [] and fake.phases(m) == []


def test_engine_freed_inside_a_lease_leaves_the_cache(fake):
    """C2: an entry whose engine has become ``freed`` is removed from the cache with its bytes."""
    cache = _cache()
    val, row, col, n = _system("general")
    with cache.lease(val, row, col, (n, n), "general") as eng:
        eng.free()
    s = cache.stats()
    assert len(cache) == s["plans"] == 0 and _bytes(s) == 0
    m = fake.mark()
    with cache.lease(val, row, col, (n, n), "general") as eng2:
        assert eng2 is not eng and eng2.freed is False
    assert fake.count("ANALYSIS", m) == 1


@pytest.mark.parametrize("action", ["clear", "max_plans", "disable"])
def test_clear_and_eviction_while_leased(fake, action):
    """5 / C2 / C14: a leased entry is removed from the cache but not freed until its lease
    ends; counters and bytes stay consistent (no second removal at the end of the lease)."""
    cache = _cache()
    val, row, col, n = _system("general")
    _solve(*_system("general", n=9), standin.rhs(9))             # an unleased plan as well
    B = _rows(n, 2)
    with cache.lease(val, row, col, (n, n), "general") as eng:
        rec = fake.record_for(eng)
        if action == "clear":
            cache.clear()
        elif action == "max_plans":
            cache.set_limits(max_plans=0)
        else:
            cache.enabled = False
        s1 = cache.stats()
        assert len(cache) == s1["plans"] == 0 and _bytes(s1) == 0
        assert eng.freed is False and rec.destroyed is None
        assert standin.rel_err(eng.solve(B), _ref(standin.dense(val, row, col, n), B)) < 1e-12
    s2 = cache.stats()
    assert eng.freed is True and rec.destroyed is not None
    assert s2["plans"] == 0 and _bytes(s2) == 0 and s2["evictions"] == s1["evictions"]
    fake.assert_no_leaks()


def test_leased_entry_that_fails_after_clear_is_not_removed_twice(fake):
    """C14: an entry detached by ``clear()`` while leased, whose engine then fails, is not
    removed or counted a second time."""
    cache = _cache()
    val, row, col, n = _system("general")
    _solve(*_system("general", n=9), standin.rhs(9))
    with cache.lease(val, row, col, (n, n), "general") as eng:
        cache.clear()
        s1 = cache.stats()
        fake.fail_next("SOLVE", RuntimeError("stand-in: solve failed"))
        with pytest.raises(torch_sla.CudssError):
            eng.solve(_rows(n, 1))
        assert eng.freed is True
    s2 = cache.stats()
    assert s2["plans"] == 0 and _bytes(s2) == 0
    assert _delta(s1, s2)["evictions"] == 0
    m = fake.mark()
    _solve(val, row, col, n, standin.rhs(n))
    assert fake.count("ANALYSIS", m) == 1 and cache.stats()["plans"] == 1
    cache.clear()
    fake.assert_no_leaks()


def test_reentrant_lease_gets_a_temporary_engine(fake):
    """5 / C1: a request for a leased pattern gets a temporary engine; the leased engine is
    not changed; the temporary one is freed when its lease ends."""
    cache = _cache()
    val, row, col, n = _system("general")
    B = _rows(n, 2)
    s0 = cache.stats()
    with cache.lease(val, row, col, (n, n), "general") as outer:
        h_outer = fake.record_for(outer).id
        m = fake.mark()
        with cache.lease(val * 2.0, row, col, (n, n), "general") as inner:
            assert inner is not outer
            h_inner = fake.record_for(inner).id
            assert standin.rel_err(inner.solve(B), _ref(standin.dense(val * 2.0, row, col, n), B)) < 1e-12
        assert fake.record(h_inner).destroyed is not None
        assert fake.count("FACTORIZATION", m, h_outer) == 0
        assert standin.rel_err(outer.solve(B), _ref(standin.dense(val, row, col, n), B)) < 1e-12
    assert len(cache) == 1 and _delta(s0, cache.stats())["temporary"] == 1


def _run_with_timeout(fn, timeout=120):
    box = {}

    def target():
        try:
            box["result"] = fn()
        except BaseException as exc:          # pragma: no cover - reported below
            box["error"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), "deadlock: the call did not return"
    if "error" in box:
        raise box["error"]
    return box.get("result")


def test_factor_solve_many_runs_under_one_lease(fake):
    """5.1: one analysis and one factorisation, one SOLVE per chunk; a second call of the
    same matrix only solves; ``n_chunks == 0`` does nothing (reading: no binding call)."""
    val, row, col, n = _system("general")
    A = standin.dense(val, row, col, n)
    width = 3
    n_chunks = (n + width - 1) // width

    def run(v):
        X = torch.zeros(n, n, dtype=f64)

        def build_rhs(i):
            c0, c1 = i * width, min(n, (i + 1) * width)
            E = torch.zeros(n, c1 - c0, dtype=f64)
            E[torch.arange(c0, c1), torch.arange(c1 - c0)] = 1.0
            return E, (c0, c1)

        def gather(Xc, meta):
            X[:, meta[0]:meta[1]] = Xc

        nvmath_backend.nvmath_factor_solve_many(v, row, col, (n, n), build_rhs, n_chunks, gather,
                                                matrix_type="general")
        return X

    m = fake.mark()
    X = run(val)
    assert fake.phases(m) == ["ANALYSIS", "FACTORIZATION"] + ["SOLVE"] * n_chunks
    assert standin.rel_err(X, torch.linalg.inv(A)) < 1e-12
    m = fake.mark()
    run(val)
    assert fake.phases(m) == ["SOLVE"] * n_chunks
    v2, r2, c2, n2 = _system("general", n=9)
    called = []
    m = fake.mark()
    nvmath_backend.nvmath_factor_solve_many(v2, r2, c2, (n2, n2), lambda i: called.append(i), 0,
                                            lambda X, meta: None, matrix_type="general")
    assert called == [] and fake.mark() == m


def test_reentrant_solve_from_a_factor_solve_many_callback(fake):
    """10 A / C1: a solve of the same pattern from a callback of ``nvmath_factor_solve_many``
    gets a temporary engine and its own solution; no deadlock; the outer factors serve all
    chunks."""
    cache = _cache()
    val, row, col, n = _system("general")
    A, A2 = standin.dense(val, row, col, n), standin.dense(val * 2.0, row, col, n)
    b = standin.rhs(n)
    inner = []
    width = 4
    n_chunks = (n + width - 1) // width
    X = torch.zeros(n, n, dtype=f64)

    def build_rhs(i):
        inner.append(_solve(val * 2.0, row, col, n, b))
        c0, c1 = i * width, min(n, (i + 1) * width)
        E = torch.zeros(n, c1 - c0, dtype=f64)
        E[torch.arange(c0, c1), torch.arange(c1 - c0)] = 1.0
        return E, (c0, c1)

    def gather(Xc, meta):
        inner.append(_solve(val * 2.0, row, col, n, b))
        X[:, meta[0]:meta[1]] = Xc

    m = fake.mark()
    _run_with_timeout(lambda: nvmath_backend.nvmath_factor_solve_many(
        val, row, col, (n, n), build_rhs, n_chunks, gather, matrix_type="general"))
    assert standin.rel_err(X, torch.linalg.inv(A)) < 1e-12
    assert len(inner) == 2 * n_chunks
    for x in inner:
        assert standin.rel_err(x, torch.linalg.solve(A2, b)) < 1e-12
    outer = fake.created_handles(m)[0]
    assert fake.record(outer).phases == ["ANALYSIS", "FACTORIZATION"] + ["SOLVE"] * n_chunks
    assert len(cache) == 1 and fake.live()["handles"] == 1


def test_two_threads_solving_one_pattern_with_different_values(fake):
    """10 A / C1: each thread gets the solution of its own matrix."""
    fake.execute_delay = 0.002
    val, row, col, n = _system("general")
    b = standin.rhs(n)
    values = [val, val * 1.7 + 0.1]
    refs = [torch.linalg.solve(standin.dense(v, row, col, n), b) for v in values]
    barrier = threading.Barrier(2)
    results = {0: [], 1: []}
    errors = []

    def work(i):
        try:
            barrier.wait()
            for _ in range(12):
                results[i].append(_solve(values[i], row, col, n, b))
        except BaseException as exc:          # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(180)
    assert not any(t.is_alive() for t in threads), "deadlock"
    assert not errors, errors
    for i in range(2):
        assert len(results[i]) == 12
        assert max(standin.rel_err(x, refs[i]) for x in results[i]) < 1e-12
    assert fake.live()["handles"] == len(_cache())


def test_the_lock_guards_every_binding_call(fake):
    """D9 / C1: while another thread holds ``_LOCK``, no binding call is made."""
    val, row, col, n = _system("general")
    b = standin.rhs(n)
    box = {}
    lock = nvmath_backend._LOCK
    lock.acquire()
    try:
        t = threading.Thread(target=lambda: box.setdefault("x", _solve(val, row, col, n, b)), daemon=True)
        t.start()
        time.sleep(0.5)
        assert fake.log == [] and "x" not in box
    finally:
        lock.release()
    t.join(60)
    assert not t.is_alive() and "x" in box
    assert standin.rel_err(box["x"], torch.linalg.solve(standin.dense(val, row, col, n), b)) < 1e-12


def test_clear_frees_every_plan(fake):
    """5: ``clear()`` frees every plan now, also engines still referenced elsewhere."""
    cache = _cache()
    engines = []
    for k in (6, 7, 8):
        _solve(*_system("general", n=k), standin.rhs(k))
        engines.append(_engine_of(_system("general", n=k)))
    assert len(cache) == 3
    cache.clear()
    s = cache.stats()
    assert len(cache) == s["plans"] == 0 and _bytes(s) == 0
    assert all(e.freed for e in engines)
    fake.assert_no_leaks()


def test_the_lock_is_not_held_across_a_lease_body(fake):
    """C1: ``_LOCK`` is released before the body of a lease runs and between the chunks of
    ``nvmath_factor_solve_many``: another thread solves another pattern meanwhile."""
    val, row, col, n = _system("general")
    other = _system("general", n=9)
    b9 = standin.rhs(9)
    ref = torch.linalg.solve(standin.dense(*other), b9)
    box = {}

    def solve_elsewhere(key):
        t = threading.Thread(target=lambda: box.setdefault(key, _solve(*other, b9)), daemon=True)
        t.start()
        t.join(10)
        assert not t.is_alive(), "another thread could not solve: _LOCK is held (C1)"

    with _cache().lease(val, row, col, (n, n), "general"):
        solve_elsewhere("lease")

    def build_rhs(i):
        solve_elsewhere(i)
        return torch.eye(n, dtype=f64)[:, :2], None

    nvmath_backend.nvmath_factor_solve_many(val, row, col, (n, n), build_rhs, 2, lambda X, meta: None,
                                            matrix_type="general")
    assert sorted(box, key=str) == [0, 1, "lease"]
    assert all(standin.rel_err(x, ref) < 1e-12 for x in box.values())


def test_engine_methods_take_the_lock(fake):
    """C1: ``set_values`` (engine state) and ``info`` (binding) wait while ``_LOCK`` is held."""
    val, row, col, n = _system("general")
    eng = _engine(val, row, col, n, "general")
    eng.factorize()
    box = {}
    lock = nvmath_backend._LOCK
    lock.acquire()
    try:
        m = fake.mark()
        threads = [threading.Thread(target=lambda: box.setdefault("changed", eng.set_values(val * 2.0)), daemon=True),
                   threading.Thread(target=lambda: box.setdefault("info", eng.info()), daemon=True)]
        for t in threads:
            t.start()
        time.sleep(0.5)
        assert eng.dirty is False and box == {} and fake.mark() == m
    finally:
        lock.release()
    for t in threads:
        t.join(30)
    assert box.get("changed") is True and eng.dirty is True and "info" in box
    eng.free()


def test_different_devices_raise(fake):
    """5: ``val``, ``row``, ``col`` on different devices raise ``ValueError``."""
    val, row, col, n = _system("general")
    with pytest.raises(ValueError):
        with _cache().lease(val, row.to("meta"), col, (n, n), "general"):
            pass
    with pytest.raises(ValueError):
        _solve(val, row, col.to("meta"), n, standin.rhs(n))
    assert fake.created_handles() == []


# =====================================================================
# nvmath_solve and its callers (section 5.1)
# =====================================================================

@pytest.mark.parametrize("kind,dtype,mtype", CASES, ids=CASE_IDS)
def test_nvmath_solve_forward_and_adjoint(fake, kind, dtype, mtype):
    """5.1: ``b`` ``[m]`` or ``[m, nrhs]``; ``adjoint=True`` solves ``A^H x = b`` for the
    matrix given by ``val`` (the forward values)."""
    val, row, col, n = _system(kind, dtype)
    A = standin.dense(val, row, col, n)
    for b in (standin.rhs(n, None, dtype), standin.rhs(n, 3, dtype)):
        x = _solve(val, row, col, n, b, mtype)
        y = _solve(val, row, col, n, b, mtype, adjoint=True)
        assert x.shape == b.shape and y.shape == b.shape
        assert standin.rel_err(x, torch.linalg.solve(A, b)) < 1e-12
        assert standin.rel_err(y, torch.linalg.solve(A.mH, b)) < 1e-12


@pytest.mark.parametrize("dtype", [f64, c128])
def test_general_adjoint_is_its_own_cache_entry(fake, dtype):
    """5.1 / C4: ``adjoint=True`` for type general leases ``A^H`` itself
    (``conj(val)``, ``col``, ``row``) and solves forward: one engine, no twin."""
    cache = _cache()
    val, row, col, n = _system("general", dtype)
    A = standin.dense(val, row, col, n)
    b = standin.rhs(n, 2, dtype)
    m = fake.mark()
    y = _solve(val, row, col, n, b, adjoint=True)
    assert fake.phases(m) == ["ANALYSIS", "FACTORIZATION", "SOLVE"] and len(cache) == 1
    rec = fake.record(fake.created_handles(m)[0])
    assert np.array_equal(rec.dense(), A.mH.resolve_conj().numpy())
    assert standin.rel_err(y, torch.linalg.solve(A.mH, b)) < 1e-12
    m = fake.mark()
    x = _solve(val, row, col, n, b)
    assert fake.count("ANALYSIS", m) == 1 and len(cache) == 2
    assert standin.rel_err(x, torch.linalg.solve(A, b)) < 1e-12
    for adjoint in (True, False, True):
        m = fake.mark()
        _solve(val, row, col, n, b, adjoint=adjoint)
        assert fake.phases(m) == ["SOLVE"]


@pytest.mark.parametrize("kind,dtype,expected", [
    ("spd", f64, "SPD"), ("symmetric", f64, "SYMMETRIC"), ("general", f64, "GENERAL"),
    ("hpd", c128, "HPD"), ("hermitian", c128, "HERMITIAN"), ("csym", c128, "SYMMETRIC"),
    ("general", c128, "GENERAL")])
def test_nvmath_solve_auto_detects_the_type(fake, kind, dtype, expected):
    val, row, col, n = _system(kind, dtype)
    b = standin.rhs(n, None, dtype)
    m = fake.mark()
    x = _solve(val, row, col, n, b, "auto")
    assert fake.record(fake.created_handles(m)[0]).mtype == expected
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val, row, col, n), b)) < 1e-12


def test_nvmath_solve_unknown_type_raises(fake):
    val, row, col, n = _system("general")
    with pytest.raises(ValueError):
        _solve(val, row, col, n, standin.rhs(n), "banana")


@pytest.mark.parametrize("method,kind,dtype", [
    ("solve", "general", c128), ("lu", "general", f64), ("lu", "general", c128),
    ("cholesky", "spd", f64), ("ldlt", "symmetric", f64), ("ldlt", "csym", c128),
    ("ldlh", "hermitian", c128), ("ldlh", "hpd", c128), ("auto", "csym", c128),
    ("auto", "general", f64)])
def test_module_methods_pass_adjoint_on(fake, method, kind, dtype):
    """5.1: ``_NvmathCudssModule.solve / lu / cholesky / ldlt / ldlh / auto`` take ``adjoint``."""
    val, row, col, n = _system(kind, dtype)
    A = standin.dense(val, row, col, n)
    b = standin.rhs(n, 2, dtype)
    fn = getattr(nvmath_backend._NvmathCudssModule(), method)
    indices = torch.stack([row, col])
    for adjoint in (False, True):
        x = fn(indices, val, n, n, b, adjoint=adjoint)
        assert standin.rel_err(x, torch.linalg.solve(A.mH if adjoint else A, b)) < 1e-12


def _loss(x, w):
    return (x * w).real.sum() + 0.5 * (x.abs() ** 2).sum()


_FUNCTION_CASES = [
    ("SparseLinearSolveCuDSS", ("general",), "general", f64),
    ("SparseLinearSolveCuDSS", ("general",), "general", c128),
    ("SparseLinearSolveCuDSS", ("symmetric",), "symmetric", f64),
    ("SparseLinearSolveCuDSS", ("symmetric",), "csym", c128),
    ("SparseLinearSolveCuDSS", ("spd",), "spd", f64),
    ("SparseLinearSolveCuDSS", ("hermitian",), "hermitian", c128),
    ("SparseLinearSolveCuDSS", ("hpd",), "hpd", c128),
    ("SparseLinearSolveCuDSS", ("auto",), "csym", c128),
    ("SparseLinearSolveCuDSS", ("auto",), "hermitian", c128),
    ("SparseLinearSolveCuDSSLU", (), "general", f64),
    ("SparseLinearSolveCuDSSLU", (), "general", c128),
    ("SparseLinearSolveCuDSSCholesky", (), "spd", f64),
    ("SparseLinearSolveCuDSSLDLT", (), "symmetric", f64),
    ("SparseLinearSolveCuDSSLDLT", (), "csym", c128),
]


def _grads(fn, lay, kind, dtype, nrhs, seed=0):
    """Solution and gradients (class-preserving parameters, then ``b``) of ``_loss`` for
    ``x = fn(values, b)``; the same inputs for every ``fn``."""
    params = [p.clone().requires_grad_(True) for p in lay.theta0(kind, dtype, seed)]
    b = standin.rhs(lay.n, nrhs, dtype, seed=3, device=lay.device).requires_grad_(True)
    w = standin.rhs(lay.n, nrhs, dtype, seed=11, device=lay.device)
    x = fn(lay.values(kind, params), b)
    grads = torch.autograd.grad(_loss(x, w), params + [b])
    return x.detach(), grads


@pytest.mark.parametrize("nrhs", [None, 2])
@pytest.mark.parametrize("name,extra,kind,dtype", _FUNCTION_CASES,
                         ids=[f"{c[0][17:] or 'CuDSS'}-{'-'.join(c[1])}-{c[2]}-{str(c[3])[6:]}" for c in _FUNCTION_CASES])
def test_linear_solve_functions_gradients(fake, name, extra, kind, dtype, nrhs):
    """10 A: the autograd functions of ``linear_solve.py`` on the stand-in: solution and
    gradients (values through a class-preserving map, right-hand side) against dense."""
    from torch_sla import linear_solve
    Fn = getattr(linear_solve, name)
    lay = standin.SystemLayout(6)
    shape = (6, 6)
    x, grads = _grads(lambda v, b: Fn.apply(v, lay.row, lay.col, shape, b, *extra), lay, kind, dtype, nrhs)
    x_ref, grads_ref = _grads(lambda v, b: torch.linalg.solve(standin.dense(v, lay.row, lay.col, 6), b),
                              lay, kind, dtype, nrhs)
    assert standin.rel_err(x, x_ref) < 1e-12
    for g, g_ref in zip(grads, grads_ref):
        assert standin.rel_err(g, g_ref) < 1e-10


@pytest.mark.parametrize("name,extra,kind,dtype", [
    ("SparseLinearSolveCuDSS", ("symmetric",), "csym", c128),
    ("SparseLinearSolveCuDSS", ("hermitian",), "hermitian", c128),
    ("SparseLinearSolveCuDSSLU", (), "general", c128)])
def test_linear_solve_functions_gradcheck(fake, name, extra, kind, dtype):
    from torch_sla import linear_solve
    Fn = getattr(linear_solve, name)
    lay = standin.SystemLayout(5)
    params = [p.clone().requires_grad_(True) for p in lay.theta0(kind, dtype)]
    b = standin.rhs(5, 2, dtype, seed=3).requires_grad_(True)

    def f(*args):
        *ps, bb = args
        return Fn.apply(lay.values(kind, ps), lay.row, lay.col, (5, 5), bb, *extra)

    assert torch.autograd.gradcheck(f, (*params, b), eps=1e-6, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("name,extra,kind,dtype,expected", [
    ("SparseLinearSolveCuDSS", ("symmetric",), "csym", c128, (1, 1, 2)),
    ("SparseLinearSolveCuDSS", ("hermitian",), "hermitian", c128, (1, 1, 2)),
    ("SparseLinearSolveCuDSS", ("hpd",), "hpd", c128, (1, 1, 2)),
    ("SparseLinearSolveCuDSS", ("general",), "general", c128, (2, 2, 2)),
    ("SparseLinearSolveCuDSSLU", (), "general", f64, (2, 2, 2)),
    ("SparseLinearSolveCuDSSCholesky", (), "spd", f64, (1, 1, 2)),
    ("SparseLinearSolveCuDSSLDLT", (), "symmetric", f64, (1, 1, 2)),
    ("SparseLinearSolveCuDSSLDLT", (), "csym", c128, (1, 1, 2)),
])
def test_backward_reuses_the_forward_factors(fake, name, extra, kind, dtype, expected):
    """5.1 / D3: the backward pass calls ``nvmath_solve`` with the forward values, the same
    type and ``adjoint=True``: symmetric and Hermitian types reuse the forward plan (no
    numeric phase), a general matrix leases ``A^H`` (counts of ANALYSIS, FACTORIZATION,
    SOLVE for one forward and one backward pass)."""
    from torch_sla import linear_solve
    Fn = getattr(linear_solve, name)
    lay = standin.SystemLayout(8)
    val = lay.values(kind, lay.theta0(kind, dtype)).clone().requires_grad_(True)
    b = standin.rhs(8, None, dtype).requires_grad_(True)
    m = fake.mark()
    x = Fn.apply(val, lay.row, lay.col, (8, 8), b, *extra)
    _loss(x, standin.rhs(8, None, dtype, seed=11)).backward()
    got = (fake.count("ANALYSIS", m), fake.count("FACTORIZATION", m), fake.count("SOLVE", m))
    assert got == expected


def test_auto_type_is_resolved_once(fake, monkeypatch):
    """5.1: ``SparseLinearSolveCuDSS`` resolves ``"auto"`` once in ``forward`` and keeps it."""
    from torch_sla import linear_solve
    calls = []
    original = torch_sla.SparseTensor.detect_matrix_type

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch_sla.SparseTensor, "detect_matrix_type", counting)
    lay = standin.SystemLayout(8)
    val = lay.values("hermitian", lay.theta0("hermitian", c128)).clone().requires_grad_(True)
    b = standin.rhs(8, None, c128).requires_grad_(True)
    m = fake.mark()
    x = linear_solve.SparseLinearSolveCuDSS.apply(val, lay.row, lay.col, (8, 8), b, "auto")
    _loss(x, standin.rhs(8, None, c128, seed=11)).backward()
    assert len(calls) == 1
    assert {fake.record(h).mtype for h in fake.created_handles(m)} == {"HERMITIAN"}
    assert fake.count("ANALYSIS", m) == 1


@pytest.mark.parametrize("method,kind,dtype", [
    ("cudss_lu", "general", f64), ("cudss_lu", "general", c128), ("cudss_cholesky", "spd", f64),
    ("cudss_ldlt", "symmetric", f64), ("cudss_ldlt", "csym", c128)])
def test_batch_solve_cudss_branches(fake, method, kind, dtype):
    """5.1: the ``cudss_*`` branches of ``batch_solve.py`` on the stand-in, values and
    gradients against dense (``cudss_ldlt`` with a complex symmetric matrix is the adjoint
    defect of 0.4.1). Reading: ``BatchSparseLinearSolveSameLayout`` itself has no device
    check (C7 puts it in ``spsolve_batch_same_layout``)."""
    from torch_sla.batch_solve import BatchSparseLinearSolveSameLayout
    lay = standin.SystemLayout(6)
    nb = 3

    def run(fn):
        params = [[p.clone().requires_grad_(True) for p in lay.theta0(kind, dtype, seed=s)] for s in range(nb)]
        vals = torch.stack([lay.values(kind, ps) for ps in params])
        b = torch.stack([standin.rhs(6, None, dtype, seed=20 + s) for s in range(nb)]).requires_grad_(True)
        w = torch.stack([standin.rhs(6, None, dtype, seed=40 + s) for s in range(nb)])
        x = fn(vals, b)
        flat = [p for ps in params for p in ps]
        return x.detach(), torch.autograd.grad(_loss(x, w), flat + [b])

    x, grads = run(lambda v, b: BatchSparseLinearSolveSameLayout.apply(
        v, lay.row, lay.col, (6, 6), b, method, 1e-10, 100))
    x_ref, grads_ref = run(lambda v, b: torch.stack([
        torch.linalg.solve(standin.dense(v[i], lay.row, lay.col, 6), b[i]) for i in range(nb)]))
    assert standin.rel_err(x, x_ref) < 1e-12
    for g, g_ref in zip(grads, grads_ref):
        assert standin.rel_err(g, g_ref) < 1e-10


@pytest.mark.parametrize("method", ["cudss_lu", "cudss_cholesky", "cudss_ldlt"])
def test_batch_cudss_methods_require_cuda_tensors(fake, method):
    """C7: with the stand-in flag off, ``spsolve_batch_same_layout`` raises for ``cudss_*`` on
    host tensors like ``spsolve`` does, before any binding call. The flag is switched off here
    (the ``fake`` fixture restores it): while it is on, PR 2 (13.5 P4) lifts these gates, which
    the PR 2 tests check from the other side."""
    nvmath_backend._ALLOW_HOST_TENSORS = False
    lay = standin.SystemLayout(6)
    vals = torch.stack([lay.values("spd", lay.theta0("spd", seed=s)) for s in range(2)])
    b = torch.stack([standin.rhs(6, None, seed=s) for s in range(2)])
    with pytest.raises(ValueError):
        torch_sla.spsolve_batch_same_layout(vals, lay.row, lay.col, (6, 6), b, method=method)
    with pytest.raises(ValueError):
        torch_sla.spsolve(vals[0], lay.row, lay.col, (6, 6), b[0], backend="cudss")
    assert fake.log == []


def test_backward_after_the_forward_entry_was_evicted(fake):
    """10 A / C: the backward pass leases again when the forward plan is gone."""
    from torch_sla import linear_solve
    lay = standin.SystemLayout(6)
    kind, dtype = "csym", c128
    marks = {}

    def forward_then_evict(v, bb):
        x = linear_solve.SparseLinearSolveCuDSS.apply(v, lay.row, lay.col, (6, 6), bb, "symmetric")
        _cache().clear()
        marks["backward"] = fake.mark()
        return x

    _, grads = _grads(forward_then_evict, lay, kind, dtype, None)
    assert fake.count("ANALYSIS", marks["backward"]) == 1
    _, grads_ref = _grads(lambda v, bb: torch.linalg.solve(standin.dense(v, lay.row, lay.col, 6), bb),
                          lay, kind, dtype, None)
    for g, g_ref in zip(grads, grads_ref):
        assert standin.rel_err(g, g_ref) < 1e-10


def test_det_adjoint_backward_runs_through_factor_solve_many(fake):
    """10 A: ``DetAdjoint``'s CUDA backward (``is_cuda=True``) goes through
    ``nvmath_factor_solve_many``; driven on the CPU by the stand-in, without the dense
    fallback warning. ``d det / dA = det A^-T``: the factor ``A^-T`` (what the cuDSS path
    computes) is compared, so that the test does not depend on the sign of the determinant
    value, which comes from ``scipy_det`` (outside this design)."""
    from torch_sla.sparse_tensor import DetAdjoint
    lay = standin.SystemLayout(6)
    theta = lay.theta0("general")[0].clone().requires_grad_(True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        det = DetAdjoint.apply(theta, lay.row, lay.col, (6, 6), torch.device("cpu"), True)
        det.backward()
    assert not [w for w in caught if "DetAdjoint" in str(w.message)], [str(w.message) for w in caught]
    theta_ref = theta.detach().clone().requires_grad_(True)
    det_ref = torch.linalg.det(standin.dense(theta_ref, lay.row, lay.col, 6))
    det_ref.backward()
    assert standin.rel_err(theta.grad / det.detach(), theta_ref.grad / det_ref.detach()) < 1e-10
    assert fake.count("ANALYSIS") == 1 and fake.count("SOLVE") >= 1


# =====================================================================
# Suite C: the real cuDSS (CUDA-guarded)
# =====================================================================

@pytest.fixture
def cuda_cache():
    """A reset ``CUDSS_CACHE`` on the real binding."""
    cache = _cache()
    stats = cache.stats()
    saved = (cache.enabled, stats["max_plans"])
    cache.clear()
    cache.enabled = True
    cache.set_limits(max_plans=8)
    try:
        yield cache
    finally:
        cache.clear()
        cache.enabled = saved[0]
        cache.set_limits(max_plans=saved[1])


@pytest.fixture
def spy(cuda_cache):
    """A logging proxy in front of the real binding."""
    real, mtype_map = nvmath_backend._load_cudss()
    proxy = standin.SpyBinding(real)
    saved = nvmath_backend._cudss
    nvmath_backend._cudss = (proxy, mtype_map)
    try:
        yield proxy
    finally:
        cuda_cache.clear()
        gc.collect()
        nvmath_backend._cudss = saved


def _cuda_system(kind, dtype=f64, n=40, seed=0):
    lay = standin.SystemLayout(n, seed=seed, device="cuda")
    val = lay.values(kind, lay.theta0(kind, dtype, seed))
    return val, lay.row, lay.col, n


TOL = 1e-10


@needs_cudss
@pytest.mark.parametrize("kind,dtype,mtype", CASES, ids=CASE_IDS)
def test_cuda_nvmath_solve_forward_and_adjoint(cuda_cache, kind, dtype, mtype):
    val, row, col, n = _cuda_system(kind, dtype)
    A = standin.dense(val, row, col, n)
    for b in (standin.rhs(n, None, dtype, device="cuda"), standin.rhs(n, 3, dtype, device="cuda")):
        x = _solve(val, row, col, n, b, mtype)
        y = _solve(val, row, col, n, b, mtype, adjoint=True)
        assert x.is_cuda and x.shape == b.shape
        assert standin.rel_err(x, torch.linalg.solve(A, b)) < TOL
        assert standin.rel_err(y, torch.linalg.solve(A.mH, b)) < TOL


@needs_cudss
def test_cuda_cache_counters_across_repeated_solves_and_solve_batch(cuda_cache):
    """10 C: one analysis for a pattern, one factorisation per distinct values."""
    lay = standin.SystemLayout(40, device="cuda")
    val = lay.values("spd", lay.theta0("spd"))
    A = torch_sla.SparseTensor(val, lay.row, lay.col, (40, 40))
    b = standin.rhs(40, None, device="cuda")
    s0 = cuda_cache.stats()
    for _ in range(3):
        x = A.solve(b, backend="cudss", method="cholesky")
    d = _delta(s0, cuda_cache.stats())
    assert (d["analyses"], d["factorizations"], d["solves"], d["value_hits"]) == (1, 1, 3, 2)
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val, lay.row, lay.col, 40), b)) < TOL
    values = torch.stack([lay.values("spd", lay.theta0("spd", seed=s)) for s in (1, 2, 3)])
    bs = torch.stack([standin.rhs(40, None, seed=s, device="cuda") for s in range(3)])
    s1 = cuda_cache.stats()
    X = A.solve_batch(values, bs, backend="cudss", method="cholesky")
    d = _delta(s1, cuda_cache.stats())
    assert (d["analyses"], d["factorizations"], d["solves"]) == (0, 3, 3)
    for i in range(3):
        ref = torch.linalg.solve(standin.dense(values[i], lay.row, lay.col, 40), bs[i])
        assert standin.rel_err(X[i], ref) < TOL


@needs_cudss
def test_cuda_real_binding_counts_and_solve_failure(spy):
    """10 C on the real binding: one ANALYSIS / FACTORIZATION for repeated solves; a
    SOLVE-phase failure (injected in front of cuDSS) raises ``CudssError`` and empties the
    cache (C2)."""
    val, row, col, n = _cuda_system("general", c128)
    b = standin.rhs(n, 2, c128, device="cuda")
    m = spy.mark()
    for _ in range(3):
        x = _solve(val, row, col, n, b)
    assert (spy.count("ANALYSIS", m), spy.count("FACTORIZATION", m), spy.count("SOLVE", m)) == (1, 1, 3)
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val, row, col, n), b)) < TOL
    spy.fail_next("SOLVE", RuntimeError("injected solve failure"))
    with pytest.raises(torch_sla.CudssError):
        _solve(val, row, col, n, b)
    assert len(_cache()) == 0
    x = _solve(val, row, col, n, b)
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val, row, col, n), b)) < TOL


@needs_cudss
def test_cuda_out_of_memory_retry(spy):
    """5: an injected ``ALLOC_FAILED`` once clears the unleased plans and retries."""
    _solve(*_cuda_system("general", n=30), standin.rhs(30, device="cuda"))
    s0 = _cache().stats()
    spy.fail_next("FACTORIZATION", RuntimeError("cuDSSError: ALLOC_FAILED (2)"))
    val, row, col, n = _cuda_system("general", n=40)
    b = standin.rhs(n, device="cuda")
    x = _solve(val, row, col, n, b)
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(val, row, col, n), b)) < TOL
    s1 = _cache().stats()
    assert _delta(s0, s1)["oom_clears"] == 1 and s1["plans"] == 1


@needs_cudss
def test_cuda_backward_after_eviction(cuda_cache):
    """10 C: a backward pass after the forward engine was evicted."""
    lay = standin.SystemLayout(40, device="cuda")
    kind, dtype = "csym", c128

    def forward_then_evict(v, bb):
        x = torch_sla.SparseTensor(v, lay.row, lay.col, (40, 40)).solve(bb, backend="cudss", method="ldlt")
        cuda_cache.clear()
        return x

    _, grads = _grads(forward_then_evict, lay, kind, dtype, None)
    _, grads_ref = _grads(lambda v, bb: torch.linalg.solve(standin.dense(v, lay.row, lay.col, 40), bb),
                          lay, kind, dtype, None)
    for g, g_ref in zip(grads, grads_ref):
        assert standin.rel_err(g, g_ref) < 1e-9


def _laplacian_3d(m, device="cuda"):
    n = m ** 3
    idx = torch.arange(n, device=device).reshape(m, m, m)
    rows, cols = [idx.reshape(-1)], [idx.reshape(-1)]
    vals = [torch.full((n,), 6.0, dtype=f64, device=device)]
    for dim in range(3):
        a = idx.narrow(dim, 0, m - 1).reshape(-1)
        c = idx.narrow(dim, 1, m - 1).reshape(-1)
        rows += [a, c]
        cols += [c, a]
        vals += [torch.full((a.numel(),), -1.0, dtype=f64, device=device)] * 2
    return torch.cat(vals), torch.cat(rows), torch.cat(cols), n


@needs_cudss
def test_cuda_memory_returned_after_clear(cuda_cache):
    """10 C: a kept plan holds device memory; ``clear()`` returns it."""
    val, row, col, n = _laplacian_3d(40)                       # 64 000 unknowns, about 0.3 GiB
    A = torch_sla.SparseTensor(val, row, col, (n, n))
    b = torch.ones(n, dtype=f64, device="cuda")
    A.solve(b, backend="cudss", method="cholesky")             # warm-up: lazily loaded kernels stay
    cuda_cache.clear()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free0 = torch.cuda.mem_get_info()[0]
    x = A.solve(b, backend="cudss", method="cholesky")
    torch.cuda.synchronize()
    free1 = torch.cuda.mem_get_info()[0]
    assert free0 - free1 > 100 * 2 ** 20 and len(cuda_cache) == 1
    assert float((A @ x - b).abs().max()) < 1e-8
    cuda_cache.clear()
    del x
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free2 = torch.cuda.mem_get_info()[0]
    assert abs(free0 - free2) < 64 * 2 ** 20


@needs_cudss
@pytest.mark.parametrize("kind,given,expected", [("symmetric", "hermitian", "symmetric"), ("spd", "hpd", "spd")])
def test_cuda_hermitian_types_on_real_matrices(cuda_cache, kind, given, expected):
    """10 C / 4.1: ``hermitian`` and ``hpd`` on real matrices."""
    val, row, col, n = _cuda_system(kind)
    A = standin.dense(val, row, col, n)
    b = standin.rhs(n, 2, device="cuda")
    assert standin.rel_err(_solve(val, row, col, n, b, given), torch.linalg.solve(A, b)) < TOL
    assert standin.rel_err(_solve(val, row, col, n, b, given, adjoint=True), torch.linalg.solve(A, b)) < TOL
    eng = _engine(val, row, col, n, given)
    assert eng.matrix_type == expected
    eng.factorize()
    assert eng.info()["matrix_type"] == expected
    eng.free()


@needs_cudss
@pytest.mark.parametrize("kind,method", [("general", "lu"), ("csym", "ldlt"), ("general", None)])
def test_cuda_solve_with_a_lazily_conjugated_rhs(cuda_cache, kind, method):
    """10 C: ``A.solve(b.conj())`` (0.4.1 dropped the conjugation for an ``[n]`` ``b``)."""
    val, row, col, n = _cuda_system(kind, c128)
    A = torch_sla.SparseTensor(val, row, col, (n, n))
    Ad = standin.dense(val, row, col, n)
    kwargs = {"backend": "cudss"} if method is None else {"backend": "cudss", "method": method}
    for b in (standin.rhs(n, None, c128, device="cuda"), standin.rhs(n, 2, c128, device="cuda")):
        x = A.solve(b.conj(), **kwargs)
        assert standin.rel_err(x, torch.linalg.solve(Ad, b.conj().resolve_conj())) < TOL


@needs_cudss
def test_cuda_indefinite_matrix_typed_spd_raises(cuda_cache):
    """D6 on the real cuDSS: ``INFO = 1`` raises ``CudssFactorizationError``; nothing is kept;
    the next SPD matrix of the pattern is solved correctly."""
    lay = standin.SystemLayout(40, device="cuda")
    bad = lay.values("symmetric", lay.theta0("symmetric"))
    good = lay.values("spd", lay.theta0("spd"))
    b = standin.rhs(40, None, device="cuda")
    with pytest.raises(torch_sla.CudssFactorizationError, match="(?i)positive definite"):
        _solve(bad, lay.row, lay.col, 40, b, "spd")
    assert len(cuda_cache) == 0
    x = _solve(good, lay.row, lay.col, 40, b, "spd")
    assert standin.rel_err(x, torch.linalg.solve(standin.dense(good, lay.row, lay.col, 40), b)) < TOL


@needs_cudss
@pytest.mark.parametrize("dtype", [f64, c128])
def test_cuda_engine_refactorisation_and_twin(cuda_cache, dtype):
    """4.1 / 4.3 on the real cuDSS: values changed in place in the buffer the descriptor points
    at, then FACTORIZATION; the twin of a general engine."""
    val, row, col, n = _cuda_system("general", dtype)
    eng = _engine(val, row, col, n, "general")
    eng.factorize()
    B = standin.rhs(n, 3, dtype, device="cuda").t().contiguous()
    for v in (val, val * 1.5 + 0.25):
        if v is not val:
            assert eng.set_values(v) is True
            eng.factorize()
        A = standin.dense(v, row, col, n)
        assert standin.rel_err(eng.solve(B), _ref(A, B)) < TOL
        assert standin.rel_err(eng.solve(B, adjoint=True), _ref(A, B, adjoint=True)) < TOL
    assert eng.info()["has_twin"] is True and eng.generation == 2
    eng.free()
    assert eng.freed is True


@needs_cudss
@pytest.mark.parametrize("method,kind,dtype", [
    ("lu", "general", c128), ("cholesky", "spd", f64), ("ldlt", "csym", c128), ("ldlt", "symmetric", f64),
    (None, "hermitian", c128)])
def test_cuda_gradients_through_spsolve(cuda_cache, method, kind, dtype):
    """10 C: gradients of the cuDSS autograd functions against dense on the GPU."""
    lay = standin.SystemLayout(40, device="cuda")
    kwargs = {"backend": "cudss"} if method is None else {"backend": "cudss", "method": method}

    def solve(v, b):
        return torch_sla.SparseTensor(v, lay.row, lay.col, (40, 40)).solve(b, **kwargs)

    _, grads = _grads(solve, lay, kind, dtype, 2)
    _, grads_ref = _grads(lambda v, bb: torch.linalg.solve(standin.dense(v, lay.row, lay.col, 40), bb),
                          lay, kind, dtype, 2)
    for g, g_ref in zip(grads, grads_ref):
        assert standin.rel_err(g, g_ref) < 1e-9


@needs_cudss
def test_cuda_batch_ldlt_complex_symmetric_gradient(cuda_cache):
    """10 C / 5.1: ``spsolve_batch_same_layout(method="cudss_ldlt")`` on a complex symmetric
    matrix (the adjoint of 0.4.1 reused ``A``)."""
    lay = standin.SystemLayout(30, device="cuda")
    params = [[p.clone().requires_grad_(True) for p in lay.theta0("csym", c128, seed=s)] for s in range(2)]
    vals = torch.stack([lay.values("csym", ps) for ps in params])
    b = torch.stack([standin.rhs(30, None, c128, seed=s, device="cuda") for s in range(2)]).requires_grad_(True)
    w = torch.stack([standin.rhs(30, None, c128, seed=9 + s, device="cuda") for s in range(2)])
    x = torch_sla.spsolve_batch_same_layout(vals, lay.row, lay.col, (30, 30), b, method="cudss_ldlt")
    flat = [p for ps in params for p in ps]
    grads = torch.autograd.grad(_loss(x, w), flat + [b])
    params_r = [[p.detach().clone().requires_grad_(True) for p in ps] for ps in params]
    b_r = b.detach().clone().requires_grad_(True)
    x_r = torch.stack([torch.linalg.solve(standin.dense(lay.values("csym", params_r[i]), lay.row, lay.col, 30), b_r[i])
                       for i in range(2)])
    grads_r = torch.autograd.grad(_loss(x_r, w), [p for ps in params_r for p in ps] + [b_r])
    for g, g_ref in zip(grads, grads_r):
        assert standin.rel_err(g, g_ref) < 1e-9
