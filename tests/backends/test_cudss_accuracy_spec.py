"""Specification tests for PR 2 of the factor-reuse design: ``CudssOptions``, the residual check
and the fallback (section 13, with the amendments 13.5 P1 to P10, which override 13.1 to 13.4).

Written by the verifier from the specification alone. The CPU tests drive the cuDSS path through
the public entry points with the stand-in binding of ``_cudss_standin.py``: the ``fake`` fixture
sets ``nvmath_backend._ALLOW_HOST_TENSORS`` (13.5 P4 lifts the device and availability gates of
``spsolve``, ``spsolve_batch_same_layout`` and ``SparseTensor.factorize(backend="cudss")`` while
it is set). The stand-in's ``perturb`` adds a known error to the solutions it writes, so that a
residual check fails by a known amount. Tests marked ``needs_cudss`` run on the real cuDSS.

Readings of the specification that are not spelled out are marked "Reading:" in the docstring of
the test that relies on them.
"""
from __future__ import annotations

import contextlib
import dataclasses
import gc
import glob
import math
import os
import re
import sys
import warnings

import pytest
import torch

import torch_sla
from torch_sla.backends import is_cudss_available, nvmath_backend

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import _cudss_standin as standin  # noqa: E402

_FEATURE = (hasattr(torch_sla, "SparseFactorization") and hasattr(torch_sla, "CUDSS_CACHE")
            and hasattr(nvmath_backend, "CudssEngine") and hasattr(torch_sla, "CudssOptions"))
pytestmark = pytest.mark.skipif(not _FEATURE, reason="feature not implemented yet")

needs_cudss = pytest.mark.skipif(not (torch.cuda.is_available() and is_cudss_available()),
                                 reason="needs CUDA and cuDSS (nvmath-python)")

f32, f64, c128 = torch.float32, torch.float64, torch.complex128
RHO = 1e-6          # relative residual injected by the stand-in
TOL = 1e-8          # a tolerance that RHO fails and an exact solve passes
_COUNTERS = ("pattern_hits", "pattern_misses", "value_hits", "analyses", "factorizations", "solves",
             "evictions", "temporary", "oom_clears", "fallbacks")
FIELDS = ("ir_n_steps", "pivot_type", "pivot_threshold", "pivot_epsilon", "pivot_epsilon_alg", "matching",
          "reordering", "host_nthreads", "threading_lib", "extra")
KINDS = [("general", f64), ("symmetric", f64), ("spd", f64), ("hermitian", c128), ("hpd", c128), ("csym", c128)]

PIVOTS = {"auto": "PIVOT_AUTO", "none": "PIVOT_NONE", "col": "PIVOT_GLOBAL_COL", "row": "PIVOT_GLOBAL_ROW",
          "diagonal": "PIVOT_DIAGONAL", "local_block": "PIVOT_LOCAL_BLOCK", "bunch_kaufman": "PIVOT_BUNCH_KAUFMAN"}
EPSILON_ALGS = {"default": "DEFAULT", "scaled": "SCALED", "static": "STATIC"}
MATCHINGS = {s: s.upper() for s in ("auto", "none", "max_diag_count", "max_diag_product", "max_diag_sum",
                                     "max_min_diag", "max_min_diag_alt")}
REORDERINGS = {"default": "DEFAULT", "nd": "NESTED_DISSECTION", "amd": "AMD", "colamd": "COLAMD",
               "btf_colamd": "BTF_COLAMD", "none": "NONE"}


# =====================================================================
# Fixtures and helpers
# =====================================================================

def _cache():
    return torch_sla.CUDSS_CACHE


def _opts(**kw):
    return torch_sla.CudssOptions(**kw)


@pytest.fixture
def fake():
    """The stand-in binding with a reset cache; the cuDSS path open to host tensors (13.5 P4)."""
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
            cache.set_limits(max_plans=saved[4], max_bytes=saved[5] if saved[5] is not None else "auto")
    assert not binding.violations, "binding protocol violations:\n" + "\n".join(binding.violations)


@pytest.fixture
def no_threading_env(monkeypatch):
    monkeypatch.delenv("CUDSS_THREADING_LIB", raising=False)
    return monkeypatch


@contextlib.contextmanager
def _recorded():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught


_FOREIGN = re.compile(r"beta state|TypedStorage|is deprecated|non-writable")


def _ours(caught):
    """The recorded warnings without PyTorch's own notices (the sparse CSR "beta state" one and
    similar, which PR 1 emits as well)."""
    return [w for w in caught if not _FOREIGN.search(str(w.message))]


def _of(caught, category):
    return [w for w in caught if issubclass(w.category, category)]


_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _mentions(message, value, rel=0.02):
    """Whether ``message`` contains a number within ``rel`` of ``value`` (any formatting)."""
    for token in _NUMBER.findall(message):
        try:
            v = float(token)
        except ValueError:
            continue
        if math.isfinite(v) and abs(v - value) <= rel * abs(value):
            return True
    return False


def _system(kind="general", dtype=f64, n=8, seed=0):
    lay = standin.SystemLayout(n, seed=seed)
    return lay.values(kind, lay.theta0(kind, dtype, seed)), lay.row, lay.col, n


def _spsolve(val, row, col, n, b, **kw):
    kw.setdefault("backend", "cudss")
    kw.setdefault("method", "lu")
    return torch_sla.spsolve(val, row, col, (n, n), b, **kw)


def _exact(val, row, col, n, b, adjoint=False):
    A = standin.dense(val.resolve_conj(), row, col, n)
    return torch.linalg.solve(A.mH if adjoint else A, b.resolve_conj())


def _loss(x, w):
    return (x * w).real.sum() + 0.5 * (x.abs() ** 2).sum()


def _grads(fn, lay, kind, dtype, nrhs):
    params = [p.clone().requires_grad_(True) for p in lay.theta0(kind, dtype)]
    b = standin.rhs(lay.n, nrhs, dtype, seed=3, device=lay.device).requires_grad_(True)
    w = standin.rhs(lay.n, nrhs, dtype, seed=11, device=lay.device)
    x = fn(lay.values(kind, params), b)
    return x.detach(), torch.autograd.grad(_loss(x, w), params + [b])


def _dense_grads(lay, kind, dtype, nrhs, adjoint=False):
    return _grads(lambda v, bb: _exact(v, lay.row, lay.col, lay.n, bb, adjoint), lay, kind, dtype, nrhs)


def _storage_ops(tensor, fn):
    """Names of the torch calls made by ``fn`` that receive a tensor sharing the storage of ``tensor``."""
    target = tensor.untyped_storage().data_ptr()
    hits = []

    def shares(obj):
        if isinstance(obj, torch.Tensor):
            try:
                return obj.layout == torch.strided and obj.untyped_storage().data_ptr() == target
            except Exception:  # noqa: BLE001
                return False
        if isinstance(obj, (list, tuple)):
            return any(shares(o) for o in obj)
        if isinstance(obj, dict):
            return any(shares(o) for o in obj.values())
        return False

    class Spy(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if shares(args) or shares(kwargs):
                hits.append(getattr(func, "__name__", str(func)))
            return func(*args, **kwargs)

    with Spy():
        fn()
    return hits


# =====================================================================
# Exports, defaults (13.1, 13.3, 13.5 P3, P9)
# =====================================================================

def test_exports_and_defaults():
    for name in ("CudssOptions", "SolveAccuracyError", "SolveAccuracyWarning", "SolverFallbackWarning"):
        assert hasattr(torch_sla, name), name
    assert issubclass(torch_sla.SolveAccuracyError, RuntimeError)
    assert issubclass(torch_sla.SolveAccuracyWarning, UserWarning)
    assert issubclass(torch_sla.SolverFallbackWarning, UserWarning)
    assert dataclasses.is_dataclass(torch_sla.CudssOptions)
    names = {f.name for f in dataclasses.fields(torch_sla.CudssOptions)}
    assert set(FIELDS) <= names and not any("determin" in f for f in names)
    info = torch_sla.SolveInfo()
    assert info.fallback is False and math.isnan(info.relative_residual) and info.npivots is None
    cfg = torch_sla.SolverConfig()
    assert cfg.cudss_options is None and cfg.check_residual is None and cfg.on_failure is None
    assert _cache().stats()["fallbacks"] >= 0 and callable(_cache().reset_stats)


# =====================================================================
# CudssOptions (13.1, 13.5 P5, P6)
# =====================================================================

def test_options_defaults_frozen_hashable():
    o = _opts()
    for field in FIELDS[:-1]:
        assert getattr(o, field) is None, field
    assert o.extra == () and o.to_config() == ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        o.ir_n_steps = 1
    assert _opts(ir_n_steps=1) == _opts(ir_n_steps=1) and hash(_opts(ir_n_steps=1)) == hash(_opts(ir_n_steps=1))
    assert _opts(ir_n_steps=1) != _opts(ir_n_steps=2)


def test_every_documented_string_is_accepted():
    for field, table in (("pivot_type", PIVOTS), ("pivot_epsilon_alg", EPSILON_ALGS), ("matching", MATCHINGS),
                         ("reordering", REORDERINGS)):
        for s in table:
            assert getattr(_opts(**{field: s}), field) == s
    _opts(ir_n_steps=0, host_nthreads=1, pivot_threshold=0.0, pivot_epsilon=1e-300, threading_lib="/x.so")
    _opts(pivot_threshold=1, pivot_epsilon=0)


@pytest.mark.parametrize("kwargs", [
    dict(pivot_type="COL"), dict(pivot_type="column"), dict(pivot_type=""), dict(pivot_epsilon_alg="Scaled"),
    dict(matching="MAX_DIAG_PRODUCT"), dict(matching="max_diag"), dict(reordering="ND"), dict(reordering="metis"),
    dict(ir_n_steps=-1), dict(ir_n_steps=1.5), dict(ir_n_steps=True), dict(ir_n_steps="1"),
    dict(host_nthreads=0), dict(host_nthreads=2.5), dict(host_nthreads=True),
    dict(pivot_threshold=True), dict(pivot_threshold=float("inf")), dict(pivot_threshold=float("nan")),
    dict(pivot_epsilon=float("-inf")), dict(pivot_epsilon=False),
    dict(ir_n_steps=1, extra={"IR_N_STEPS": 2}), dict(pivot_type="none", extra={"pivot_type": 1}),
    dict(extra=(("ir_tol", 1e-12), ("IR_TOL", 1e-13))),
], ids=lambda kw: ",".join(f"{k}={v!r}" for k, v in kw.items()))
def test_invalid_options_raise_value_error(kwargs):
    """13.5 P5: exact lower-case strings, the closed set of ``matching``, integers (not bools),
    finite numbers (not bools), ``extra`` keys that neither repeat nor name a named field."""
    with pytest.raises(ValueError):
        _opts(**kwargs)


def test_extra_is_stored_sorted_and_upper_case():
    a = _opts(extra={"nd_nlevels": 3, "IR_TOL": 1e-12})
    b = _opts(extra=[("ND_NLEVELS", 3), ("ir_tol", 1e-12)])
    assert a.extra == (("IR_TOL", 1e-12), ("ND_NLEVELS", 3))
    assert a == b and hash(a) == hash(b)


def test_to_config_is_sorted_name_value_pairs(no_threading_env):
    """13.1 / 13.5 P6: upper-case names, numbers, enum-valued fields as their lower-case strings."""
    o = _opts(ir_n_steps=1, pivot_type="col", pivot_threshold=0.1, pivot_epsilon=1e-13, pivot_epsilon_alg="scaled",
              matching="max_diag_product", reordering="nd", extra={"ir_tol": 1e-12})
    assert o.to_config() == (("IR_N_STEPS", 1), ("IR_TOL", 1e-12), ("MATCHING_ALG", "max_diag_product"),
                             ("PIVOT_EPSILON", 1e-13), ("PIVOT_EPSILON_ALG", "scaled"), ("PIVOT_THRESHOLD", 0.1),
                             ("PIVOT_TYPE", "col"), ("REORDERING_ALG", "nd"))
    assert o.to_config() == _opts(**{f: getattr(o, f) for f in FIELDS}).to_config()


def test_threading_library_in_to_config(no_threading_env):
    """13.5 P6: the reserved pair ``("THREADING_LIB", path)`` sorted with the others; the path is
    ``threading_lib``, else the environment variable read when ``to_config()`` runs; ``host_nthreads``
    without either raises ``ValueError`` there, naming both. ``CudssOptions()`` gives ``()``.
    Reading: constructing such options does not raise; a threading library "applies" only with
    ``host_nthreads`` or ``threading_lib`` (the environment variable alone adds nothing)."""
    monkeypatch = no_threading_env
    assert _opts(threading_lib="/a/lib.so").to_config() == (("THREADING_LIB", "/a/lib.so"),)
    o = _opts(host_nthreads=4, ir_n_steps=1)
    with pytest.raises(ValueError) as excinfo:
        o.to_config()
    assert "threading_lib" in str(excinfo.value) and "CUDSS_THREADING_LIB" in str(excinfo.value)
    monkeypatch.setenv("CUDSS_THREADING_LIB", "/env/lib.so")
    assert o.to_config() == (("HOST_NTHREADS", 4), ("IR_N_STEPS", 1), ("THREADING_LIB", "/env/lib.so"))
    assert _opts(host_nthreads=4, threading_lib="/a/lib.so").to_config() == (("HOST_NTHREADS", 4),
                                                                             ("THREADING_LIB", "/a/lib.so"))
    assert _opts().to_config() == ()
    assert _opts(ir_n_steps=2).to_config() == (("IR_N_STEPS", 2),)


# =====================================================================
# Options reaching cuDSS (13.1, 13.4, 13.5 P5, P6)
# =====================================================================

def _named_cases():
    cases = [(dict(ir_n_steps=2), {"IR_N_STEPS": 2}), (dict(ir_n_steps=0), {"IR_N_STEPS": 0}),
             (dict(pivot_threshold=0.25), {"PIVOT_THRESHOLD": 0.25}), (dict(pivot_epsilon=1e-13), {"PIVOT_EPSILON": 1e-13})]
    for field, param, table, enum_cls in (("pivot_type", "PIVOT_TYPE", PIVOTS, standin.PivotType),
                                          ("pivot_epsilon_alg", "PIVOT_EPSILON_ALG", EPSILON_ALGS, standin.PivotEpsilonAlg),
                                          ("matching", "MATCHING_ALG", MATCHINGS, standin.MatchingAlg),
                                          ("reordering", "REORDERING_ALG", REORDERINGS, standin.ReorderingAlg)):
        for s, member in table.items():
            cases.append(({field: s}, {param: enum_cls[member].value}))
    return cases


@pytest.mark.parametrize("kwargs,expected", _named_cases(),
                         ids=lambda v: ",".join(f"{k}={x}" for k, x in v.items()) if isinstance(v, dict) else None)
def test_named_options_reach_config_set(fake, kwargs, expected):
    """13.1 / 13.4: every named option reaches ``config_set`` with ``get_config_param_dtype``'s dtype
    (the stand-in checks the byte count) and, for enum fields, the binding's member value (the
    stand-in's members have values of their own)."""
    val, row, col, n = _system()
    b = standin.rhs(n)
    m = fake.mark()
    x = _spsolve(val, row, col, n, b, cudss_options=_opts(**kwargs))
    (h,) = fake.created_handles(m)
    assert fake.config_values(h) == expected
    assert standin.rel_err(x, _exact(val, row, col, n, b)) < 1e-12


def test_all_named_options_and_extra_together(fake):
    val, row, col, n = _system("symmetric")
    opts = _opts(ir_n_steps=1, pivot_type="bunch_kaufman", pivot_threshold=0.5, pivot_epsilon=1e-12,
                 pivot_epsilon_alg="static", matching="max_min_diag_alt", reordering="btf_colamd",
                 extra={"ir_tol": 1e-14, "nd_nlevels": 2})
    m = fake.mark()
    _spsolve(val, row, col, n, standin.rhs(n), method="ldlt", cudss_options=opts)
    (h,) = fake.created_handles(m)
    assert fake.config_values(h) == {
        "IR_N_STEPS": 1, "PIVOT_TYPE": standin.PivotType.PIVOT_BUNCH_KAUFMAN.value, "PIVOT_THRESHOLD": 0.5,
        "PIVOT_EPSILON": 1e-12, "PIVOT_EPSILON_ALG": standin.PivotEpsilonAlg.STATIC.value,
        "MATCHING_ALG": standin.MatchingAlg.MAX_MIN_DIAG_ALT.value,
        "REORDERING_ALG": standin.ReorderingAlg.BTF_COLAMD.value, "IR_TOL": 1e-14, "ND_NLEVELS": 2}


def test_extra_reaches_config_set(fake):
    val, row, col, n = _system()
    m = fake.mark()
    _spsolve(val, row, col, n, standin.rhs(n), cudss_options=_opts(extra={"ir_tol": 1e-12, "ND_NLEVELS": 4}))
    (h,) = fake.created_handles(m)
    assert fake.config_values(h) == {"IR_TOL": 1e-12, "ND_NLEVELS": 4}


def test_unknown_extra_name_is_a_value_error_at_engine_build(fake):
    """13.5 P5: names in ``extra`` are not checked by ``CudssOptions``; a name the binding's
    ``ConfigParam`` lacks is a ``ValueError`` when the engine is built. Reading: nothing stays alive."""
    opts = _opts(extra={"NO_SUCH_PARAMETER": 1})
    val, row, col, n = _system()
    with pytest.raises(ValueError):
        _spsolve(val, row, col, n, standin.rhs(n), cudss_options=opts)
    gc.collect()
    fake.assert_no_leaks()
    assert len(_cache()) == 0


def test_missing_enum_member_is_a_cudss_error(fake):
    """13.5 P5: an enum member the binding lacks is a ``CudssError``; the engine is freed."""
    fake.drop_enum_member("PivotType", "PIVOT_BUNCH_KAUFMAN")
    val, row, col, n = _system()
    with pytest.raises(torch_sla.CudssError):
        _spsolve(val, row, col, n, standin.rhs(n), cudss_options=_opts(pivot_type="bunch_kaufman"))
    gc.collect()
    fake.assert_no_leaks()


@pytest.mark.parametrize("make", [lambda: standin.cuDSSError("NOT_SUPPORTED (4)"),
                                  lambda: RuntimeError("stand-in refuses")], ids=["cuDSSError", "RuntimeError"])
@pytest.mark.parametrize("target", ["config_set", "set_threading_layer"])
def test_refusing_config_set_or_threading_layer_is_a_cudss_error(fake, target, make):
    """13.5 P5: a ``config_set`` / ``set_threading_layer`` call that raises is a ``CudssError`` and the
    partially built engine is freed."""
    fake.fail_next(target, make())
    val, row, col, n = _system()
    opts = _opts(ir_n_steps=1, threading_lib="/opt/libcudss_mtlayer_gomp.so.1")
    with pytest.raises(torch_sla.CudssError):
        _spsolve(val, row, col, n, standin.rhs(n), cudss_options=opts)
    gc.collect()
    fake.assert_no_leaks()


def _assert_layer_set_first(fake, m, handle, path):
    """13.1 / 13.5 P6: ``set_threading_layer(handle, path)`` right after ``create()`` and before any
    ``config_set``. Reading: "immediately after create()" means before any other call that takes this
    handle (a call that does not, such as ``config_create``, may come in between)."""
    log = fake.log[m:]
    i_create = next(i for i, (nm, kw) in enumerate(log) if nm == "create" and kw.get("result") == handle)
    layer = [i for i, (nm, kw) in enumerate(log) if nm == "set_threading_layer" and kw.get("handle") == handle]
    assert len(layer) == 1, log
    i_layer = layer[0]
    assert log[i_layer][1]["path"] == path and i_create < i_layer
    assert [nm for nm, kw in log[i_create + 1:i_layer] if kw.get("handle") == handle] == []
    assert [kw["param"] for nm, kw in log[:i_layer] if nm == "config_set"] == []


def test_host_nthreads_with_a_library(fake, no_threading_env):
    """13.1 / 13.5 P6: ``set_threading_layer`` first, then ``HOST_NTHREADS``; the path from
    ``threading_lib`` or the environment; ``threading_lib`` alone only sets the layer."""
    monkeypatch = no_threading_env
    val, row, col, n = _system()
    b = standin.rhs(n)
    cases = [(_opts(host_nthreads=4, threading_lib="/opt/lib/libcudss_mtlayer_gomp.so.1"),
              "/opt/lib/libcudss_mtlayer_gomp.so.1", {"HOST_NTHREADS": 4}),
             (_opts(threading_lib="/opt/lib/other.so"), "/opt/lib/other.so", {}),
             (_opts(threading_lib="/opt/lib/other.so", ir_n_steps=2), "/opt/lib/other.so", {"IR_N_STEPS": 2})]
    for opts, path, expected in cases:
        m = fake.mark()
        _spsolve(val, row, col, n, b, cudss_options=opts)
        (h,) = fake.created_handles(m)
        _assert_layer_set_first(fake, m, h, path)
        assert fake.record(h).threading_layer == path and fake.config_values(h) == expected
    monkeypatch.setenv("CUDSS_THREADING_LIB", "/env/libcudss_mtlayer_gomp.so.1")
    m = fake.mark()
    _spsolve(val, row, col, n, b, cudss_options=_opts(host_nthreads=2))
    (h,) = fake.created_handles(m)
    _assert_layer_set_first(fake, m, h, "/env/libcudss_mtlayer_gomp.so.1")
    assert fake.config_values(h) == {"HOST_NTHREADS": 2}


def test_host_nthreads_without_a_library_raises_before_any_binding_call(fake, no_threading_env):
    """13.5 P6: ``ValueError`` naming both ways to give the library, before any cache lookup."""
    val, row, col, n = _system()
    with pytest.raises(ValueError, match="CUDSS_THREADING_LIB"):
        _spsolve(val, row, col, n, standin.rhs(n), cudss_options=_opts(host_nthreads=4))
    assert fake.log == [] and len(_cache()) == 0
    A = torch_sla.SparseTensor(val, row, col, (n, n))
    with pytest.raises(ValueError):
        A.factorize(matrix_type="general", backend="cudss", options=_opts(host_nthreads=4))
    gc.collect()
    fake.assert_no_leaks()


def test_options_reach_the_forward_and_the_adjoint_solve(fake):
    """13.1: the options reach the forward and the adjoint solve alike (A and A^H of a general matrix)."""
    lay = standin.SystemLayout(6)
    val = lay.values("general", lay.theta0("general")).clone().requires_grad_(True)
    b = standin.rhs(6).requires_grad_(True)
    m = fake.mark()
    x = torch_sla.spsolve(val, lay.row, lay.col, (6, 6), b, backend="cudss", method="lu",
                          cudss_options=_opts(ir_n_steps=3))
    _loss(x, standin.rhs(6, seed=11)).backward()
    created = fake.created_handles(m)
    assert len(created) == 2
    assert all(fake.config_values(h) == {"IR_N_STEPS": 3} for h in created)


_ENTRY_POINTS = ["spsolve", "SparseTensor.solve", "SparseTensor.solve_batch", "spsolve_batch_same_layout",
                 "spsolve_batch_different_layout", "torch_sla.solve", "SolverConfig", "factorize", "nvmath_solve",
                 "lease", "from_coo"]


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
def test_options_are_accepted_everywhere(fake, entry):
    """13.1: ``cudss_options=`` / ``options=`` / ``config=`` reach the engine from every entry point."""
    opts = _opts(ir_n_steps=2, reordering="amd")
    expected = {"IR_N_STEPS": 2, "REORDERING_ALG": standin.ReorderingAlg.AMD.value}
    val, row, col, n = _system("spd")
    b = standin.rhs(n)
    A = torch_sla.SparseTensor(val, row, col, (n, n))
    vals, bs = torch.stack([val, val * 1.5]), torch.stack([b, b])
    m = fake.mark()
    if entry == "spsolve":
        torch_sla.spsolve(val, row, col, (n, n), b, backend="cudss", method="cholesky", cudss_options=opts)
    elif entry == "SparseTensor.solve":
        A.solve(b, backend="cudss", method="cholesky", cudss_options=opts)
    elif entry == "SparseTensor.solve_batch":
        A.solve_batch(vals, bs, backend="cudss", method="cholesky", cudss_options=opts)
    elif entry == "spsolve_batch_same_layout":
        torch_sla.spsolve_batch_same_layout(vals, row, col, (n, n), bs, method="cudss_cholesky", cudss_options=opts)
    elif entry == "spsolve_batch_different_layout":
        torch_sla.spsolve_batch_different_layout([(val, row, col, (n, n))], [b], method="cudss_cholesky",
                                                 cudss_options=opts)
    elif entry == "torch_sla.solve":
        torch_sla.solve(A, b, backend="cudss", method="cholesky", cudss_options=opts)
    elif entry == "SolverConfig":
        with torch_sla.SolverConfig(cudss_options=opts):
            torch_sla.solve(A, b, backend="cudss", method="cholesky")
    elif entry == "factorize":
        A.factorize(matrix_type="spd", backend="cudss", options=opts).free()
    elif entry == "nvmath_solve":
        nvmath_backend.nvmath_solve(val, row, col, (n, n), b, "spd", config=opts)
    elif entry == "lease":
        with _cache().lease(val, row, col, (n, n), "spd", config=opts):
            pass
    else:
        nvmath_backend.CudssEngine.from_coo(val, row, col, (n, n), "spd", config=opts).free()
    created = fake.created_handles(m)
    assert created and all(fake.config_values(h) == expected for h in created)


def test_other_backends_ignore_cudss_options(fake, no_threading_env):
    """13.1: backends other than cuDSS ignore ``cudss_options``. Reading: also options that would raise
    when a cuDSS engine is built (``host_nthreads`` without a library)."""
    val, row, col, n = _system()
    b = standin.rhs(n)
    A = torch_sla.SparseTensor(val, row, col, (n, n))
    ref = _exact(val, row, col, n, b)
    for opts in (_opts(ir_n_steps=2, reordering="amd", threading_lib="/opt/x.so"), _opts(host_nthreads=2)):
        xs = [_spsolve(val, row, col, n, b, backend="scipy", cudss_options=opts),
              A.solve(b, backend="scipy", method="lu", cudss_options=opts),
              torch_sla.solve(A, b, backend="scipy", method="lu", cudss_options=opts)]
        fac = A.factorize(matrix_type="general", backend="scipy", options=opts)
        xs.append(fac.solve(b))
        fac.free()
        for x in xs:
            assert standin.rel_err(x, ref) < 1e-12
    assert fake.log == []


def test_auto_backend_still_resolves_from_the_device(fake):
    """13.5 P4: while the stand-in flag is set, ``backend="auto"`` still resolves from the device: host
    tensors do not reach cuDSS."""
    val, row, col, n = _system()
    b = standin.rhs(n)
    A = torch_sla.SparseTensor(val, row, col, (n, n))
    for x in (torch_sla.spsolve(val, row, col, (n, n), b), A.solve(b), torch_sla.solve(A, b)):
        assert standin.rel_err(x, _exact(val, row, col, n, b)) < 1e-6
    fac = A.factorize()
    assert fac.backend != "cudss"
    fac.free()
    assert fake.log == []


@pytest.mark.parametrize("method", ["cudss_lu", "cudss_cholesky", "cudss_ldlt"])
def test_host_tensors_reach_the_stand_in_while_the_flag_is_set(fake, method):
    """13.5 P4: while ``_ALLOW_HOST_TENSORS`` is ``True`` the ``is_cuda`` / ``is_cudss_available()`` gates
    of ``spsolve``, ``spsolve_batch_same_layout`` and ``SparseTensor.factorize(backend="cudss")`` are not
    applied: host tensors reach the binding and are solved. (The other side, the gates with the flag
    off, is PR 1's ``test_batch_cudss_methods_require_cuda_tensors``.)"""
    assert nvmath_backend._ALLOW_HOST_TENSORS is True
    kind = {"cudss_lu": "general", "cudss_cholesky": "spd", "cudss_ldlt": "symmetric"}[method]
    lay = standin.SystemLayout(6)
    vals = torch.stack([lay.values(kind, lay.theta0(kind, seed=s)) for s in range(2)])
    b = torch.stack([standin.rhs(6, seed=s) for s in range(2)])
    refs = torch.stack([_exact(vals[i], lay.row, lay.col, 6, b[i]) for i in range(2)])
    m = fake.mark()
    x = torch_sla.spsolve_batch_same_layout(vals, lay.row, lay.col, (6, 6), b, method=method)
    assert fake.count("SOLVE", m) == 2 and standin.rel_err(x, refs) < 1e-12
    m = fake.mark()
    x = torch_sla.spsolve(vals[0], lay.row, lay.col, (6, 6), b[0], backend="cudss", method=method[len("cudss_"):])
    assert fake.count("SOLVE", m) == 1 and standin.rel_err(x, refs[0]) < 1e-12
    m = fake.mark()
    fac = torch_sla.SparseTensor(vals[1], lay.row, lay.col, (6, 6)).factorize(matrix_type=standin.KIND_TYPE[kind],
                                                                             backend="cudss")
    assert fac.backend == "cudss" and fake.created_handles(m)
    assert standin.rel_err(fac.solve(b[1]), refs[1]) < 1e-12
    fac.free()


@pytest.mark.parametrize("bad", ["ir_n_steps=1", {"ir_n_steps": 1}, 1])
def test_options_of_the_wrong_type_raise_type_error_on_every_backend(fake, bad):
    """13.5 P5: neither ``None`` nor a ``CudssOptions`` is a ``TypeError`` on every backend, before
    dispatch."""
    val, row, col, n = _system()
    b = standin.rhs(n)
    A = torch_sla.SparseTensor(val, row, col, (n, n))

    def scoped():
        with torch_sla.SolverConfig(cudss_options=bad):
            torch_sla.solve(A, b, backend="scipy")

    calls = [lambda: torch_sla.spsolve(val, row, col, (n, n), b, backend="scipy", cudss_options=bad),
             lambda: torch_sla.spsolve(val, row, col, (n, n), b, backend="cudss", cudss_options=bad),
             lambda: A.solve(b, backend="scipy", cudss_options=bad),
             lambda: A.solve_batch(torch.stack([val, val]), torch.stack([b, b]), backend="scipy", cudss_options=bad),
             lambda: torch_sla.solve(A, b, backend="scipy", cudss_options=bad),
             scoped,
             lambda: torch_sla.spsolve_batch_same_layout(torch.stack([val, val]), row, col, (n, n),
                                                          torch.stack([b, b]), method="cudss_lu", cudss_options=bad),
             lambda: torch_sla.spsolve_batch_same_layout(torch.stack([val, val]), row, col, (n, n),
                                                          torch.stack([b, b]), method="bicgstab", cudss_options=bad),
             lambda: A.factorize(matrix_type="general", backend="scipy", options=bad),
             lambda: A.factorize(matrix_type="general", backend="cudss", options=bad)]
    for call in calls:
        with pytest.raises(TypeError):
            call()
    assert fake.log == []


def test_equal_options_share_a_plan_and_different_ones_do_not(fake, no_threading_env):
    """13.1 / 13.5 P6: the canonical config is part of the cache key; ``CudssOptions()`` is the key of
    ``None``; the threading library too."""
    val, row, col, n = _system()
    b = standin.rhs(n)

    def analyses(opts):
        m = fake.mark()
        _spsolve(val, row, col, n, b, cudss_options=opts)
        return fake.count("ANALYSIS", m)

    assert analyses(None) == 1
    assert analyses(_opts()) == 0
    assert analyses(_opts(ir_n_steps=1)) == 1
    assert analyses(_opts(ir_n_steps=1)) == 0
    assert analyses(_opts(ir_n_steps=2)) == 1
    assert analyses(_opts(extra={"ir_tol": 1e-12})) == 1
    assert analyses(_opts(extra=[("IR_TOL", 1e-12)])) == 0
    assert analyses(_opts(threading_lib="/a.so")) == 1
    assert analyses(_opts(threading_lib="/b.so")) == 1
    assert len(_cache()) == 6


# =====================================================================
# Nothing set: exactly PR 1 (13, 13.4, 13.5 P9)
# =====================================================================

@pytest.mark.parametrize("env", [False, True], ids=["no_env", "CUDSS_THREADING_LIB_set"])
def test_defaults_make_exactly_the_binding_calls_of_pr1(fake, no_threading_env, env):
    """13 / 13.4: with nothing set the binding calls are those of PR 1 (``nvmath_solve``): no
    ``config_set``, no threading layer, no ``NPIVOTS``, and no warning, also with
    ``CUDSS_THREADING_LIB`` in the environment. Reading: ``torch_sla.solve`` without
    ``return_info`` reads no ``NPIVOTS`` either."""
    if env:
        no_threading_env.setenv("CUDSS_THREADING_LIB", "/env/libcudss_mtlayer_gomp.so.1")
    val, row, col, n = _system()
    b = standin.rhs(n)
    A = torch_sla.SparseTensor(val, row, col, (n, n))

    def calls(fn):
        _cache().clear()
        m = fake.mark()
        with _recorded() as caught:
            fn()
        return [(name, kw.get("phase"), kw.get("param")) for name, kw in fake.log[m:]], _ours(caught)

    def pr1():
        return nvmath_backend.nvmath_solve(val, row, col, (n, n), b, "general")

    calls(pr1)                                               # warm-up: one-time probes of the binding
    reference, _ = calls(pr1)
    variants = [("spsolve", lambda: _spsolve(val, row, col, n, b)),
                ("cudss_options=None", lambda: _spsolve(val, row, col, n, b, cudss_options=None)),
                ("CudssOptions()", lambda: _spsolve(val, row, col, n, b, cudss_options=_opts())),
                ("check_residual=None", lambda: _spsolve(val, row, col, n, b, check_residual=None)),
                ("warn", lambda: _spsolve(val, row, col, n, b, on_failure="warn")),
                ("fallback", lambda: _spsolve(val, row, col, n, b, on_failure="fallback")),
                ("torch_sla.solve", lambda: torch_sla.solve(A, b, backend="cudss", method="lu"))]
    for name, fn in variants:
        seq, caught = calls(fn)
        assert seq == reference, name
        assert caught == [], (name, [str(w.message) for w in caught])


@pytest.mark.parametrize("backend", ["cudss", "scipy"])
def test_defaults_compute_no_residual(fake, backend):
    """13 / 13.4: with nothing set no residual is computed ("no extra product"). Observed through the
    torch calls that receive the matrix values or a view of them: the check's product reads ``val``
    (13.5 P7), so a checked solve makes more such calls than an unchecked one, and every way of
    setting nothing makes the same number."""
    if not hasattr(torch.overrides, "TorchFunctionMode"):
        pytest.skip("needs torch.overrides.TorchFunctionMode")
    val, row, col, n = _system()
    b = standin.rhs(n)

    def ops(**kw):
        _cache().clear()
        return _storage_ops(val, lambda: _spsolve(val, row, col, n, b, backend=backend, **kw))

    ops()                                                    # warm-up: one-time setup
    base = ops()
    checked = ops(check_residual=1e10)
    assert len(checked) > len(base), (base, checked)
    for kw in ({}, {"on_failure": "warn"}, {"on_failure": "fallback"}, {"cudss_options": _opts()}):
        assert len(ops(**kw)) == len(base), kw


def test_npivots_is_read_only_when_info_is_given(fake):
    """13.5 P9: PR 2 reads ``NPIVOTS`` from cuDSS only when ``info`` is given: without it a solve makes as
    many ``NPIVOTS`` reads as the PR 1 path (``nvmath_solve``), fresh factorisations each. Reading: the
    reads of PR 1 itself (``engine.info()`` reads ``NPIVOTS``, section 4.2) stay."""
    fake.npivots_value = 3
    val, row, col, n = _system()
    b = standin.rhs(n)
    A = torch_sla.SparseTensor(val, row, col, (n, n))

    def npivots_reads(fn):
        _cache().clear()
        m = fake.mark()
        fn()
        return len([kw for name, kw in fake.log[m:] if name == "data_get" and kw.get("param") == "NPIVOTS"])

    def pr1():
        return nvmath_backend.nvmath_solve(val, row, col, (n, n), b, "general")

    npivots_reads(pr1)                                       # warm-up: one-time probes of the binding
    base = npivots_reads(pr1)
    assert npivots_reads(lambda: _spsolve(val, row, col, n, b)) == base
    assert npivots_reads(lambda: _spsolve(val, row, col, n, b, check_residual=1e-10)) == base
    assert npivots_reads(lambda: _spsolve(val, row, col, n, b, on_failure="fallback")) == base
    assert npivots_reads(lambda: torch_sla.solve(A, b, backend="cudss", method="lu")) == base
    info = {}
    assert npivots_reads(lambda: _spsolve(val, row, col, n, b, info=info)) >= max(base, 1)
    assert info["npivots"] == 3


# =====================================================================
# The residual check and its outcomes in spsolve (13.2, 13.3, 13.5 P2, P8, P9, P10)
# =====================================================================

@pytest.mark.parametrize("kwargs", [dict(check_residual=-1e-3), dict(check_residual=float("inf")),
                                    dict(check_residual=float("nan")), dict(on_failure="ignore"),
                                    dict(on_failure="RAISE")])
def test_check_arguments_are_validated_before_any_work(fake, kwargs):
    """13.2: ``check_residual`` ``None`` or a finite number >= 0, ``on_failure`` one of the three
    strings, else ``ValueError`` before any work, on every entry point."""
    val, row, col, n = _system()
    b = standin.rhs(n)
    A = torch_sla.SparseTensor(val, row, col, (n, n))
    fac = A.factorize(matrix_type="general", backend="scipy")

    def scoped():
        with torch_sla.SolverConfig(**kwargs):
            torch_sla.solve(A, b, backend="cudss", method="lu")

    calls = [lambda: _spsolve(val, row, col, n, b, **kwargs),
             lambda: _spsolve(val, row, col, n, b, backend="scipy", **kwargs),
             lambda: A.solve(b, backend="cudss", method="lu", **kwargs),
             lambda: A.solve_batch(torch.stack([val, val]), torch.stack([b, b]), backend="cudss", method="lu", **kwargs),
             lambda: torch_sla.solve(A, b, backend="cudss", method="lu", **kwargs),
             scoped,
             lambda: fac.solve(b, **kwargs)]
    for call in calls:
        with pytest.raises(ValueError):
            call()
    assert fake.log == []
    fac.free()


def test_a_passing_check_returns_the_cudss_solution(fake):
    """Reading: ``info["method"]`` is the method of the call ("lu")."""
    val, row, col, n = _system()
    b = standin.rhs(n, 2)
    info = {}
    x = _spsolve(val, row, col, n, b, check_residual=1e-10, info=info)
    assert standin.rel_err(x, _exact(val, row, col, n, b)) < 1e-12
    assert info["backend"] == "cudss" and info["method"] == "lu" and info["fallback"] is False
    assert 0.0 <= info["relative_residual"] < 1e-12


def test_failed_check_with_raise(fake):
    """13.2: ``SolveAccuracyError`` with ``relative_residual``, ``tolerance``, ``backend``; ``"raise"`` is
    the default."""
    fake.perturb(rho=RHO)
    val, row, col, n = _system()
    for kwargs in ({}, {"on_failure": "raise"}):
        with pytest.raises(torch_sla.SolveAccuracyError) as excinfo:
            _spsolve(val, row, col, n, standin.rhs(n), check_residual=TOL, **kwargs)
        e = excinfo.value
        assert e.relative_residual == pytest.approx(RHO, rel=1e-6) and e.tolerance == TOL and e.backend == "cudss"


def test_failed_check_with_warn(fake):
    """13.2: a ``SolveAccuracyWarning`` carrying the numbers in its message; the result is returned."""
    fake.perturb(rho=RHO)
    val, row, col, n = _system()
    b = standin.rhs(n, 2)
    info = {}
    with _recorded() as caught:
        x = _spsolve(val, row, col, n, b, check_residual=TOL, on_failure="warn", info=info)
    found = _of(caught, torch_sla.SolveAccuracyWarning)
    assert len(found) == 1 and not _of(caught, torch_sla.SolverFallbackWarning)
    message = str(found[0].message)
    assert _mentions(message, RHO) and _mentions(message, TOL), message
    assert standin.rel_err(x, _exact(val, row, col, n, b)) > 1e-10
    assert info["relative_residual"] == pytest.approx(RHO, rel=1e-6) and info["fallback"] is False


@pytest.mark.parametrize("dtype,rho,tol,acc", [(f64, RHO, TOL, 1e-12), (c128, RHO, TOL, 1e-12),
                                               (f32, 1e-2, 1e-4, 1e-5)], ids=["float64", "complex128", "float32"])
@pytest.mark.parametrize("nrhs", [None, 3])
def test_failed_check_with_fallback(fake, dtype, rho, tol, acc, nrhs):
    """13.3 / 13.5 P2, P9: the SciPy answer on the device, in the dtype and in the shape of ``b``, one
    ``SolverFallbackWarning`` giving the residual and tolerance and no other warning, the counter, the
    ``info`` fields."""
    lay = standin.SystemLayout(8)
    val = lay.values("general", lay.theta0("general", dtype))
    row, col, n = lay.row, lay.col, 8
    b = standin.rhs(n, nrhs, dtype)
    fake.perturb(rho=rho)
    s0 = _cache().stats()
    info = {}
    with _recorded() as caught:
        x = _spsolve(val, row, col, n, b, check_residual=tol, on_failure="fallback", info=info)
    assert x.shape == b.shape and x.dtype == b.dtype and x.device == b.device
    assert standin.rel_err(x, _exact(val, row, col, n, b)) < acc
    ours = _ours(caught)
    assert len(ours) == 1 and issubclass(ours[0].category, torch_sla.SolverFallbackWarning), \
        [str(w.message) for w in ours]
    message = str(ours[0].message)
    assert _mentions(message, rho) and _mentions(message, tol), message
    assert _cache().stats()["fallbacks"] - s0["fallbacks"] == 1
    assert (info["backend"], info["method"], info["fallback"], info["npivots"]) == ("scipy", "lu", True, None)
    assert info["relative_residual"] <= tol


@pytest.mark.parametrize("failure", ["INFO", "SOLVE"])
@pytest.mark.parametrize("mode", ["raise", "warn"])
@pytest.mark.parametrize("check", [None, TOL])
def test_cudss_error_propagates_with_raise_and_warn(fake, failure, mode, check):
    """13.2: a ``CudssError`` (``INFO != 0`` or a failing phase) propagates with ``"raise"`` and
    ``"warn"`` (there is no result)."""
    if failure == "INFO":
        fake.info_queue.append(5)
    else:
        fake.fail_next("SOLVE", RuntimeError("stand-in: solve failed"))
    val, row, col, n = _system()
    s0 = _cache().stats()
    with _recorded() as caught:
        with pytest.raises(torch_sla.CudssError):
            _spsolve(val, row, col, n, standin.rhs(n), check_residual=check, on_failure=mode)
    assert not _of(caught, torch_sla.SolverFallbackWarning) and not _of(caught, torch_sla.SolveAccuracyWarning)
    assert _cache().stats()["fallbacks"] == s0["fallbacks"]


@pytest.mark.parametrize("failure", ["INFO", "SOLVE"])
@pytest.mark.parametrize("check", [None, TOL])
def test_cudss_error_falls_back(fake, failure, check):
    """13.2 / 13.3: ``"fallback"`` reacts to a ``CudssError`` also when ``check_residual`` is ``None``;
    the warning says why. Reading: it names cuDSS or carries the error's text."""
    if failure == "INFO":
        fake.info_queue.append(5)
    else:
        fake.fail_next("SOLVE", RuntimeError("stand-in: solve failed"))
    val, row, col, n = _system()
    b = standin.rhs(n)
    s0 = _cache().stats()
    info = {}
    with _recorded() as caught:
        x = _spsolve(val, row, col, n, b, check_residual=check, on_failure="fallback", info=info)
    found = _of(caught, torch_sla.SolverFallbackWarning)
    assert len(found) == 1 and re.search(r"(?i)cudss|stand-in", str(found[0].message))
    assert standin.rel_err(x, _exact(val, row, col, n, b)) < 1e-12
    assert _cache().stats()["fallbacks"] - s0["fallbacks"] == 1
    assert info["backend"] == "scipy" and info["fallback"] is True
    if check is None:
        assert math.isnan(info["relative_residual"])
    else:
        assert info["relative_residual"] < 1e-12


def test_out_of_memory_is_not_a_cudss_error_and_never_falls_back(fake):
    """13.2: an out-of-memory condition always propagates (the cache retries once, PR 1)."""
    fake.fail_next("FACTORIZATION", standin.alloc_failed(), times=2)
    val, row, col, n = _system()
    s0 = _cache().stats()
    with _recorded() as caught:
        with pytest.raises(standin.cuDSSError, match="ALLOC_FAILED"):
            _spsolve(val, row, col, n, standin.rhs(n), check_residual=TOL, on_failure="fallback")
    assert not _of(caught, torch_sla.SolverFallbackWarning)
    assert _cache().stats()["fallbacks"] == s0["fallbacks"]
    gc.collect()
    fake.assert_no_leaks()


def test_the_fallback_result_is_checked_too(fake):
    """13.3: failing the check after the fallback raises ``SolveAccuracyError`` with ``backend="scipy"``
    (a tolerance of 0 fails the rounding error of the SciPy solve)."""
    fake.perturb(rho=RHO)
    val, row, col, n = _system()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(torch_sla.SolveAccuracyError) as excinfo:
            _spsolve(val, row, col, n, standin.rhs(n), check_residual=0.0, on_failure="fallback")
    assert excinfo.value.backend == "scipy" and 0.0 < excinfo.value.relative_residual < 1e-12


def test_fallback_of_a_singular_matrix_raises_the_splu_error(fake):
    """13.5 P2: the fallback is strict SuperLU; an exactly singular matrix raises (cuDSS itself
    returns a finite answer with a perturbed pivot, section 2.1, which fails the check)."""
    sub = standin.SystemLayout(5)
    val = sub.values("general", sub.theta0("general"))
    n = 7                                               # rows and columns 5 and 6 are empty
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError) as excinfo:
            _spsolve(val, sub.row, sub.col, n, torch.ones(n, dtype=f64), check_residual=TOL, on_failure="fallback")
    assert not isinstance(excinfo.value, (torch_sla.SolveAccuracyError, torch_sla.CudssError))
    assert re.search(r"(?i)singular", str(excinfo.value))


@pytest.mark.parametrize("lazy", ["b", "val and b"])
def test_the_fallback_resolves_lazy_conjugates(fake, lazy):
    """13.5 P2: the fallback resolves lazy conjugates (complex inputs passed as ``conj()`` views)."""
    lay = standin.SystemLayout(8)
    v0 = lay.values("general", lay.theta0("general", c128))
    b = standin.rhs(8, 2, c128).conj()
    val = v0.conj() if lazy == "val and b" else v0
    assert b.is_conj()
    ref = _exact(val, lay.row, lay.col, 8, b)
    fake.perturb(rho=RHO)
    with pytest.warns(torch_sla.SolverFallbackWarning):
        x = torch_sla.spsolve(val, lay.row, lay.col, (8, 8), b, backend="cudss", method="lu",
                              check_residual=TOL, on_failure="fallback")
    assert standin.rel_err(x, ref) < 1e-12


@pytest.mark.parametrize("api", ["spsolve", "SparseFactorization"])
@pytest.mark.parametrize("mode", ["raise", "warn", "fallback"])
def test_the_check_is_not_applied_to_backward_solves(fake, api, mode):
    """13.2: the check is not applied to the adjoint solves of backward passes (here every solve of
    the backward pass is inaccurate)."""
    lay = standin.SystemLayout(6)
    val = lay.values("general", lay.theta0("general")).clone().requires_grad_(True)
    b = standin.rhs(6).requires_grad_(True)
    fac = None
    if api == "spsolve":
        x = torch_sla.spsolve(val, lay.row, lay.col, (6, 6), b, backend="cudss", method="lu",
                              check_residual=TOL, on_failure=mode)
    else:
        fac = torch_sla.SparseTensor(val, lay.row, lay.col, (6, 6)).factorize(matrix_type="general", backend="cudss")
        x = fac.solve(b, check_residual=TOL, on_failure=mode)
    fake.perturb(rho=RHO)
    s0 = _cache().stats()
    with _recorded() as caught:
        _loss(x, standin.rhs(6, seed=11)).backward()
    assert not _of(caught, torch_sla.SolveAccuracyWarning) and not _of(caught, torch_sla.SolverFallbackWarning)
    assert _cache().stats()["fallbacks"] == s0["fallbacks"]
    assert val.grad is not None and b.grad is not None
    if fac is not None:
        assert fac.info()["fallbacks"] == 0
        fac.free()


def test_zero_right_hand_sides(fake):
    """13.2 / 13.5 P8: ``rho = 0`` for ``b_j = 0`` and ``r_j = 0``, else ``inf``."""
    val, row, col, n = _system()
    b = torch.stack([standin.rhs(n), torch.zeros(n, dtype=f64)], 1)
    info = {}
    _spsolve(val, row, col, n, b, check_residual=1e-10, info=info)
    assert info["relative_residual"] < 1e-12
    fake.perturb(absolute=1e-3, rhs=[1])
    with pytest.raises(torch_sla.SolveAccuracyError) as excinfo:
        _spsolve(val, row, col, n, b, check_residual=1e10)
    assert excinfo.value.relative_residual == math.inf


@pytest.mark.parametrize("bad", ["nan solution", "inf solution", "inf rhs", "nan rhs"])
def test_non_finite_solutions_and_right_hand_sides_fail(fake, bad):
    """13.5 P8: ``rho = nan`` if an entry of ``x``, ``b`` or ``r`` is not finite; NaN fails any
    tolerance and is reported as ``relative_residual``."""
    val, row, col, n = _system()
    b = standin.rhs(n)
    if bad == "nan solution":
        fake.perturb(value=math.nan)
    elif bad == "inf solution":
        fake.perturb(value=math.inf)
    else:
        b = b.clone()
        b[2] = math.inf if bad == "inf rhs" else math.nan
    with pytest.raises(torch_sla.SolveAccuracyError) as excinfo:
        _spsolve(val, row, col, n, b, check_residual=1e10)
    assert math.isnan(excinfo.value.relative_residual)


@pytest.mark.parametrize("column", [0, 1])
def test_a_nan_in_any_right_hand_side_makes_the_maximum_nan(fake, column):
    """13.2: ``relative_residual`` is NaN if any ``rho_j`` is NaN, whichever column it is."""
    val, row, col, n = _system()
    b = standin.rhs(n, 2).clone()
    b[3, column] = math.nan
    with pytest.raises(torch_sla.SolveAccuracyError) as excinfo:
        _spsolve(val, row, col, n, b, check_residual=1e10)
    assert math.isnan(excinfo.value.relative_residual)


def test_several_right_hand_sides_report_the_maximum(fake):
    """13.2: ``rho_j`` per right-hand side with its own infinity norms; ``relative_residual`` is the
    maximum (the failing right-hand side is the one with the smallest, then the largest scale)."""
    val, row, col, n = _system()
    b = standin.rhs(n, 3) * torch.tensor([1.0, 1000.0, 0.01], dtype=f64)
    for j in (2, 1):
        fake.perturb(rho=1e-4, rhs=[j])
        with pytest.raises(torch_sla.SolveAccuracyError) as excinfo:
            _spsolve(val, row, col, n, b, check_residual=TOL)
        assert excinfo.value.relative_residual == pytest.approx(1e-4, rel=1e-6), j


@pytest.mark.parametrize("api", ["batched SparseTensor", "solve_batch"])
@pytest.mark.parametrize("mode", ["raise", "warn", "fallback"])
def test_batched_matrices_are_checked_system_by_system(fake, api, mode):
    """13.2 / 13.5 P10: each system is checked on its own: ``"raise"`` at the first failing system,
    ``"warn"`` once per failing system, ``"fallback"`` only for the failing systems (system 0 passes
    with a small visible error and keeps the cuDSS answer; systems 1 and 2 fail). Reading: the number
    of ``SolverFallbackWarning`` equals the counter's increment."""
    nb = 4
    lay = standin.SystemLayout(8)
    vals = torch.stack([lay.values("general", lay.theta0("general", seed=s)) for s in range(nb)])
    bs = torch.stack([standin.rhs(8, seed=s) for s in range(nb)])
    refs = [_exact(vals[i], lay.row, lay.col, 8, bs[i]) for i in range(nb)]
    fake.perturb(rho={0: 1e-11, 1: RHO, 2: 1e-4})           # SOLVE number i is the solve of system i

    def run():
        kwargs = dict(backend="cudss", method="lu", check_residual=TOL, on_failure=mode)
        if api == "solve_batch":
            return torch_sla.SparseTensor(vals[0], lay.row, lay.col, (8, 8)).solve_batch(vals, bs, **kwargs)
        return torch_sla.SparseTensor(vals, lay.row, lay.col, (nb, 8, 8)).solve(bs, **kwargs)

    s0 = _cache().stats()
    if mode == "raise":
        with pytest.raises(torch_sla.SolveAccuracyError) as excinfo:
            run()
        assert excinfo.value.relative_residual == pytest.approx(RHO, rel=1e-6)
        return
    with _recorded() as caught:
        x = run()
    assert x.shape == bs.shape
    assert 1e-13 < standin.rel_err(x[0], refs[0]) < 1e-9
    assert standin.rel_err(x[3], refs[3]) < 1e-12
    if mode == "warn":
        assert len(_of(caught, torch_sla.SolveAccuracyWarning)) == 2
        assert not _of(caught, torch_sla.SolverFallbackWarning)
        assert all(standin.rel_err(x[i], refs[i]) > 1e-10 for i in (1, 2))
    else:
        n_warn = len(_of(caught, torch_sla.SolverFallbackWarning))
        assert n_warn in (1, 2) and _cache().stats()["fallbacks"] - s0["fallbacks"] == n_warn
        assert not _of(caught, torch_sla.SolveAccuracyWarning)
        assert all(standin.rel_err(x[i], refs[i]) < 1e-12 for i in (1, 2))


@pytest.mark.parametrize("dtype", [f64, c128])
@pytest.mark.parametrize("nrhs", [None, 2])
def test_gradients_after_a_fallback_of_spsolve(fake, dtype, nrhs):
    """13.3 / 13.5 P2: after a fallback the backward pass runs on SciPy (every cuDSS solve, the adjoint
    ones included, is inaccurate here)."""
    fake.perturb(rho=RHO)
    lay = standin.SystemLayout(6)

    def solve(v, bb):
        return torch_sla.spsolve(v, lay.row, lay.col, (6, 6), bb, backend="cudss", method="lu",
                                 check_residual=TOL, on_failure="fallback")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, grads = _grads(solve, lay, "general", dtype, nrhs)
    x_ref, grads_ref = _dense_grads(lay, "general", dtype, nrhs)
    assert standin.rel_err(x, x_ref) < 1e-12
    for g, g_ref in zip(grads, grads_ref):
        assert standin.rel_err(g, g_ref) < 1e-10


def test_gradients_after_a_cudss_error_fallback(fake):
    """13.3: the gradient of a solve that fell back after ``INFO != 0``."""
    fake.info_queue.append(4)
    lay = standin.SystemLayout(6)

    def solve(v, bb):
        return torch_sla.spsolve(v, lay.row, lay.col, (6, 6), bb, backend="cudss", method="lu", on_failure="fallback")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, grads = _grads(solve, lay, "general", f64, 2)
    _, grads_ref = _dense_grads(lay, "general", f64, 2)
    for g, g_ref in zip(grads, grads_ref):
        assert standin.rel_err(g, g_ref) < 1e-10


def test_info_dict_of_spsolve(fake):
    """13.3 / 13.5 P9: ``info=`` with defaults (no check: NaN) and on the SciPy backend."""
    fake.npivots_value = 4
    val, row, col, n = _system()
    b = standin.rhs(n)
    info = {}
    _spsolve(val, row, col, n, b, info=info)
    assert (info["backend"], info["method"], info["fallback"], info["npivots"]) == ("cudss", "lu", False, 4)
    assert math.isnan(info["relative_residual"])
    info = {}
    _spsolve(val, row, col, n, b, backend="scipy", info=info)
    assert info["backend"] == "scipy" and info["fallback"] is False and info["npivots"] is None
    assert math.isnan(info["relative_residual"])


def test_torch_sla_solve_reports_the_new_solve_info_fields(fake):
    """13.3 / 13.5 P9: ``torch_sla.solve(return_info=True)``."""
    fake.npivots_value = 2
    val, row, col, n = _system()
    A = torch_sla.SparseTensor(val, row, col, (n, n))
    b = standin.rhs(n)
    _, info = torch_sla.solve(A, b, backend="cudss", method="lu", check_residual=1e-10, return_info=True)
    assert info.backend == "cudss" and info.fallback is False and info.npivots == 2
    assert info.relative_residual < 1e-12
    _, info = torch_sla.solve(A, b, backend="cudss", method="lu", return_info=True)
    assert math.isnan(info.relative_residual) and info.fallback is False
    fake.perturb(rho=RHO)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, info = torch_sla.solve(A, b, backend="cudss", method="lu", check_residual=TOL, on_failure="fallback",
                                  return_info=True)
    assert (info.fallback, info.backend, info.method, info.npivots) == (True, "scipy", "lu", None)
    assert info.relative_residual < 1e-12
    assert standin.rel_err(x, _exact(val, row, col, n, b)) < 1e-12


def test_solver_config_scopes_nest(fake):
    """13.5 P3: an inner scope that does not set a field leaves the outer scope's value in force;
    explicit keywords win; ``"raise"`` is the hard-coded default of ``on_failure``. Reading: an
    explicit ``check_residual=None`` on ``torch_sla.solve`` is a value (no check), not "unset"."""
    val, row, col, n = _system()
    A = torch_sla.SparseTensor(val, row, col, (n, n))
    b = standin.rhs(n)
    fake.perturb(rho=RHO)
    with torch_sla.SolverConfig(check_residual=TOL, on_failure="warn"):
        with torch_sla.SolverConfig(cudss_options=_opts(ir_n_steps=1)):
            m = fake.mark()
            with pytest.warns(torch_sla.SolveAccuracyWarning):
                torch_sla.solve(A, b, backend="cudss", method="lu")
            (h,) = fake.created_handles(m)
            assert fake.config_values(h) == {"IR_N_STEPS": 1}
            with pytest.raises(torch_sla.SolveAccuracyError):
                torch_sla.solve(A, b, backend="cudss", method="lu", on_failure="raise")
        with torch_sla.SolverConfig(on_failure="raise"):
            with pytest.raises(torch_sla.SolveAccuracyError):
                torch_sla.solve(A, b, backend="cudss", method="lu")
        with _recorded() as caught:
            torch_sla.solve(A, b, backend="cudss", method="lu", check_residual=None)
        assert _ours(caught) == []
    with torch_sla.SolverConfig(check_residual=TOL):
        with pytest.raises(torch_sla.SolveAccuracyError):
            torch_sla.solve(A, b, backend="cudss", method="lu")
    with _recorded() as caught:
        torch_sla.solve(A, b, backend="cudss", method="lu")
    assert _ours(caught) == []


def test_reset_stats_zeroes_every_counter(fake):
    """13.3 / 13.5 P9: ``reset_stats()`` zeroes every counter, ``fallbacks`` included. Reading: the
    number of plans is a gauge and stays."""
    fake.perturb(rho=RHO)
    val, row, col, n = _system()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _spsolve(val, row, col, n, standin.rhs(n), check_residual=TOL, on_failure="fallback")
    assert _cache().stats()["fallbacks"] >= 1
    plans = len(_cache())
    _cache().reset_stats()
    s = _cache().stats()
    assert all(s[k] == 0 for k in _COUNTERS), {k: s[k] for k in _COUNTERS}
    assert s["plans"] == plans


def test_scipy_backend_checks_and_never_falls_back(fake):
    """13.2 / 13.3 / 13.4: the check on the SciPy backend; ``"fallback"`` behaves as ``"raise"`` there.
    (A tolerance of 0 fails the rounding error of any solve.)"""
    val, row, col, n = _system()
    b = standin.rhs(n)
    info = {}
    _spsolve(val, row, col, n, b, backend="scipy", check_residual=1e-10, info=info)
    assert info["relative_residual"] < 1e-12
    with pytest.raises(torch_sla.SolveAccuracyError) as excinfo:
        _spsolve(val, row, col, n, b, backend="scipy", check_residual=0.0)
    assert excinfo.value.backend == "scipy" and excinfo.value.relative_residual > 0.0
    with pytest.warns(torch_sla.SolveAccuracyWarning):
        x = _spsolve(val, row, col, n, b, backend="scipy", check_residual=0.0, on_failure="warn")
    assert standin.rel_err(x, _exact(val, row, col, n, b)) < 1e-12
    s0 = _cache().stats()
    with _recorded() as caught:
        with pytest.raises(torch_sla.SolveAccuracyError):
            _spsolve(val, row, col, n, b, backend="scipy", check_residual=0.0, on_failure="fallback")
    assert not _of(caught, torch_sla.SolverFallbackWarning)
    assert _cache().stats()["fallbacks"] == s0["fallbacks"]
    assert fake.log == []


# =====================================================================
# SparseFactorization (13.2, 13.3, 13.5 P1, P7, P9)
# =====================================================================

def _factor(kind="general", dtype=f64, backend="cudss", n=8, seed=0, grad=False):
    lay = standin.SystemLayout(n, seed=seed)
    params = [p.clone().requires_grad_(grad) for p in lay.theta0(kind, dtype, seed)]
    val = lay.values(kind, params)
    A = torch_sla.SparseTensor(val, lay.row, lay.col, (n, n))
    return A.factorize(matrix_type=standin.KIND_TYPE[kind], backend=backend), A, lay, params


def test_factorization_check_with_raise_and_warn(fake):
    """13.2 / 13.5 P9: the check of ``fac.solve``; ``info()["relative_residual"]`` is set also by a
    checked solve that then raises."""
    fac, A, lay, _ = _factor()
    b = standin.rhs(8)
    fake.perturb(rho=RHO)
    with pytest.raises(torch_sla.SolveAccuracyError) as excinfo:
        fac.solve(b, check_residual=TOL)
    assert excinfo.value.backend == "cudss" and excinfo.value.relative_residual == pytest.approx(RHO, rel=1e-6)
    assert fac.info()["relative_residual"] == pytest.approx(RHO, rel=1e-6)
    with _recorded() as caught:
        x = fac.solve(b, check_residual=TOL, on_failure="warn")
    found = _of(caught, torch_sla.SolveAccuracyWarning)
    assert len(found) == 1 and _mentions(str(found[0].message), RHO)
    assert standin.rel_err(x, _exact(A.values, lay.row, lay.col, 8, b)) > 1e-10
    assert fac.info()["fallbacks"] == 0 and fac.freed is False
    fac.free()


def test_factorization_falls_back_and_keeps_trying_cudss_first(fake):
    """13.5 P1: a failed check with ``"fallback"`` gives the SciPy answer, warns and counts in
    ``fac.info()["fallbacks"]`` (cumulative) but not in ``CUDSS_CACHE.stats()["fallbacks"]``; the object
    stays usable and every later solve tries cuDSS first. Reading: ``relative_residual`` is then
    that of the fallback's own check (the last checked solve)."""
    fac, A, lay, _ = _factor()
    b = standin.rhs(8, 2)
    ref = _exact(A.values, lay.row, lay.col, 8, b)
    s0 = _cache().stats()
    for expected_fallbacks in (1, 2):
        fake.perturb(rho=RHO, which=[0])
        m = fake.mark()
        with pytest.warns(torch_sla.SolverFallbackWarning):
            x = fac.solve(b, check_residual=TOL, on_failure="fallback")
        assert fake.count("SOLVE", m) == 1
        assert standin.rel_err(x, ref) < 1e-12
        assert fac.info()["fallbacks"] == expected_fallbacks and fac.freed is False
        assert fac.info()["relative_residual"] < 1e-12
        m = fake.mark()
        with _recorded() as caught:
            x = fac.solve(b, check_residual=TOL, on_failure="fallback")
        assert _ours(caught) == [] and fake.count("SOLVE", m) == 1 and standin.rel_err(x, ref) < 1e-12
    assert _cache().stats()["fallbacks"] == s0["fallbacks"]
    fac.free()


@pytest.mark.parametrize("mode", ["raise", "warn", "fallback"])
def test_factorization_cudss_error_frees_and_propagates(fake, mode):
    """13.5 P1: a ``CudssError`` in ``fac.solve`` frees the object and propagates whatever
    ``on_failure`` says."""
    fac, A, lay, _ = _factor()
    fake.fail_next("SOLVE", RuntimeError("stand-in: solve failed"))
    with _recorded() as caught:
        with pytest.raises(torch_sla.CudssError):
            fac.solve(standin.rhs(8), check_residual=TOL, on_failure=mode)
    assert not _of(caught, torch_sla.SolverFallbackWarning)
    assert fac.freed is True
    with pytest.raises(RuntimeError):
        fac.solve(standin.rhs(8))
    gc.collect()
    fake.assert_no_leaks()


def test_factorization_fallback_engine_is_discarded_by_refactor(fake):
    """13.5 P1, P9: ``refactor()`` discards the SciPy fallback engine (the next fallback solves the new
    matrix) and resets ``relative_residual`` to NaN."""
    fac, A, lay, _ = _factor()
    b = standin.rhs(8)
    v0 = A.values.detach().clone()
    fake.perturb(rho=RHO)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x0 = fac.solve(b, check_residual=TOL, on_failure="fallback")
        assert standin.rel_err(x0, _exact(v0, lay.row, lay.col, 8, b)) < 1e-12
        v1 = v0 * 1.5 + 0.1
        fac.refactor(v1)
        assert math.isnan(fac.info()["relative_residual"])
        x1 = fac.solve(b, check_residual=TOL, on_failure="fallback")
    assert standin.rel_err(x1, _exact(v1, lay.row, lay.col, 8, b)) < 1e-12
    assert fac.info()["fallbacks"] == 2
    fac.free()


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("dtype", [f64, c128])
def test_factorization_gradients_after_a_fallback(fake, adjoint, dtype):
    """13.3: the backward pass of a solve that fell back uses the SciPy engine (every cuDSS solve is
    inaccurate here)."""
    fake.perturb(rho=RHO)
    lay = standin.SystemLayout(6)
    keep = []

    def solve(v, bb):
        fac = torch_sla.SparseTensor(v, lay.row, lay.col, (6, 6)).factorize(matrix_type="general", backend="cudss")
        keep.append(fac)
        return fac.solve(bb, adjoint=adjoint, check_residual=TOL, on_failure="fallback")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, grads = _grads(solve, lay, "general", dtype, 2)
    x_ref, grads_ref = _dense_grads(lay, "general", dtype, 2, adjoint=adjoint)
    assert standin.rel_err(x, x_ref) < 1e-12
    for g, g_ref in zip(grads, grads_ref):
        assert standin.rel_err(g, g_ref) < 1e-10
    for fac in keep:
        fac.free()


@pytest.mark.parametrize("backend", ["scipy", "cudss"])
@pytest.mark.parametrize("kind,dtype", KINDS, ids=[k for k, _ in KINDS])
def test_factorization_check_and_fallback_use_the_engines_copy(fake, backend, kind, dtype):
    """13.5 P1, P7: the residual of ``fac.solve`` uses the engine's own copy of the matrix and the SciPy
    fallback engine is built from the cuDSS engine's copy, for every matrix class: the caller's
    values may change after factorising (here they are doubled in place)."""
    lay = standin.SystemLayout(8)
    v = lay.values(kind, lay.theta0(kind, dtype)).clone()
    original = v.clone()
    fac = torch_sla.SparseTensor(v, lay.row, lay.col, (8, 8)).factorize(matrix_type=standin.KIND_TYPE[kind],
                                                                        backend=backend)
    v.mul_(2.0)
    b = standin.rhs(8, 2, dtype)
    ref = _exact(original, lay.row, lay.col, 8, b)
    x = fac.solve(b, check_residual=1e-10)
    assert standin.rel_err(x, ref) < 1e-12
    if backend == "cudss":
        fake.perturb(rho=RHO, which=[0])
        with pytest.warns(torch_sla.SolverFallbackWarning):
            x = fac.solve(b, check_residual=TOL, on_failure="fallback")
        assert standin.rel_err(x, ref) < 1e-12
        assert fac.info()["fallbacks"] == 1
    fac.free()


@pytest.mark.parametrize("backend", ["scipy", "cudss"])
def test_factorization_adjoint_residual(fake, backend):
    """13.2: ``op(A) = A^H`` for an adjoint solve of ``SparseFactorization``."""
    fac, A, lay, _ = _factor("general", c128, backend)
    b = standin.rhs(8, 2, c128)
    y = fac.solve(b, adjoint=True, check_residual=1e-10)
    assert fac.info()["relative_residual"] < 1e-12
    assert standin.rel_err(y, _exact(A.values, lay.row, lay.col, 8, b, adjoint=True)) < 1e-12
    fac.free()


def test_scipy_factorization_fallback_behaves_as_raise(fake):
    """13.3: only cuDSS falls back."""
    fac, A, lay, _ = _factor(backend="scipy")
    with _recorded() as caught:
        with pytest.raises(torch_sla.SolveAccuracyError) as excinfo:
            fac.solve(standin.rhs(8), check_residual=0.0, on_failure="fallback")
    assert excinfo.value.backend == "scipy" and not _of(caught, torch_sla.SolverFallbackWarning)
    assert fac.info()["fallbacks"] == 0 and fac.freed is False
    fac.free()


@pytest.mark.parametrize("backend", ["scipy", "cudss"])
def test_factorization_info_fields(fake, backend):
    """13.3 / 13.5 P9: ``relative_residual`` (NaN before any checked solve, set by each checked solve,
    left alone by unchecked ones, reset by ``refactor()``) and ``fallbacks``."""
    fac, A, lay, _ = _factor(backend=backend)
    b = standin.rhs(8)
    info = fac.info()
    assert math.isnan(info["relative_residual"]) and info["fallbacks"] == 0
    fac.solve(b)
    assert math.isnan(fac.info()["relative_residual"])
    fac.solve(b, check_residual=1e-10)
    rr = fac.info()["relative_residual"]
    assert 0.0 <= rr < 1e-12
    fac.solve(b * 3.0)
    assert fac.info()["relative_residual"] == rr
    fac.refactor(A.values * 2.0)
    assert math.isnan(fac.info()["relative_residual"])
    fac.free()


@pytest.mark.parametrize("backend", ["scipy", "cudss"])
def test_factorization_relative_residual_of_no_right_hand_side(fake, backend):
    """13.2: ``relative_residual`` is ``0.0`` for no right-hand side."""
    fac, A, lay, _ = _factor(backend=backend)
    x = fac.solve(torch.zeros(8, 0, dtype=f64), check_residual=1e-10)
    assert tuple(x.shape) == (8, 0) and fac.info()["relative_residual"] == 0.0
    fac.free()


# =====================================================================
# Suite C: the real cuDSS (CUDA-guarded)
# =====================================================================

POOR_TOL = 1e-10


@pytest.fixture
def cuda_cache():
    cache = _cache()
    cache.clear()
    try:
        yield cache
    finally:
        cache.clear()


def _laplacian_2d(k, device="cuda"):
    n = k * k
    idx = torch.arange(n, device=device).reshape(k, k)
    rows, cols = [idx.reshape(-1)], [idx.reshape(-1)]
    vals = [torch.full((n,), 4.0, dtype=f64, device=device)]
    for dim in range(2):
        a = idx.narrow(dim, 0, k - 1).reshape(-1)
        c = idx.narrow(dim, 1, k - 1).reshape(-1)
        rows += [a, c]
        cols += [c, a]
        vals += [torch.full((a.numel(),), -1.0, dtype=f64, device=device)] * 2
    return torch.cat(vals), torch.cat(rows), torch.cat(cols), n


def _poor_system(device="cuda"):
    """A symmetric indefinite saddle-point matrix with a poor default cuDSS residual: a 30 x 30 grid
    Laplacian (900 unknowns) coupled to 225 multipliers (three random couplings each) with a ``-1e-8``
    diagonal. Measured on a GH200 with nvmath 1.0 (verifier's probe, job 4091300), ``b`` from 1 to 2:
    default residual 1.1e-7 to 1.4e-7 (LDLT and LU, three factorisations each), ``ir_n_steps=1`` at
    most 3e-15, SciPy 1.8e-14."""
    g = torch.Generator().manual_seed(0)
    val, row, col, n1 = _laplacian_2d(30, device="cpu")
    m = n1 // 4
    br = torch.arange(m).repeat_interleave(3)
    bc = torch.randint(0, n1, (3 * m,), generator=g)
    bv = torch.rand(3 * m, generator=g, dtype=f64) + 0.5
    rows = torch.cat([row, n1 + br, bc, n1 + torch.arange(m)])
    cols = torch.cat([col, bc, n1 + br, n1 + torch.arange(m)])
    vals = torch.cat([val, bv, bv, torch.full((m,), -1e-8, dtype=f64)])
    return vals.to(device), rows.to(device), cols.to(device), n1 + m


def _rhs_linspace(n, device="cuda"):
    return torch.linspace(1.0, 2.0, n, dtype=f64, device=device)


def _residual(val, row, col, n, x, b):
    Ax = torch.zeros_like(b).index_add_(0, row.long(), val * x[col.long()])
    return float((b - Ax).abs().max() / b.abs().max())


def _overlay_threading_library():
    path = os.environ.get("CUDSS_THREADING_LIB")
    if path and os.path.exists(path):
        return path
    for p in sys.path:
        for sub in ("cu13", "cu12", "cudss"):
            hits = sorted(glob.glob(os.path.join(p, "nvidia", sub, "lib", "libcudss_mtlayer_gomp.so*")))
            if hits:
                return hits[0]
    return None


@needs_cudss
@pytest.mark.parametrize("method", ["ldlt", "lu"])
def test_cuda_ir_n_steps_on_a_poorly_scaled_indefinite_system(cuda_cache, method):
    """13.4: ``ir_n_steps=1`` lowers the residual of a system with a known poor default residual below
    a tolerance that the default misses."""
    val, row, col, n = _poor_system()
    b = _rhs_linspace(n)
    x0 = torch_sla.spsolve(val, row, col, (n, n), b, backend="cudss", method=method)
    assert _residual(val, row, col, n, x0, b) > POOR_TOL
    with pytest.raises(torch_sla.SolveAccuracyError) as excinfo:
        torch_sla.spsolve(val, row, col, (n, n), b, backend="cudss", method=method, check_residual=POOR_TOL)
    assert excinfo.value.backend == "cudss" and excinfo.value.relative_residual > POOR_TOL
    info = {}
    x1 = torch_sla.spsolve(val, row, col, (n, n), b, backend="cudss", method=method,
                           cudss_options=_opts(ir_n_steps=1), check_residual=POOR_TOL, info=info)
    assert _residual(val, row, col, n, x1, b) < POOR_TOL
    assert info["backend"] == "cudss" and info["fallback"] is False and info["relative_residual"] < POOR_TOL


@needs_cudss
def test_cuda_failed_check_falls_back_to_scipy(cuda_cache):
    """13.4 / 13.5 P2: ``check_residual`` with ``"fallback"`` on that system gives the SciPy answer (on
    the device of ``b``) and one warning."""
    val, row, col, n = _poor_system()
    b = _rhs_linspace(n)
    s0 = cuda_cache.stats()
    info = {}
    with _recorded() as caught:
        x = torch_sla.spsolve(val, row, col, (n, n), b, backend="cudss", method="ldlt", check_residual=POOR_TOL,
                              on_failure="fallback", info=info)
    ours = _ours(caught)
    assert len(ours) == 1 and issubclass(ours[0].category, torch_sla.SolverFallbackWarning), \
        [str(w.message) for w in ours]
    assert x.device == b.device and x.dtype == b.dtype and x.shape == b.shape
    assert _residual(val, row, col, n, x, b) < POOR_TOL
    ref_fac = torch_sla.SparseTensor(val.cpu(), row.cpu(), col.cpu(), (n, n)).factorize(matrix_type="general",
                                                                                       backend="scipy")
    ref = ref_fac.solve(b.cpu())
    ref_fac.free()
    assert standin.rel_err(x, ref) < 1e-8
    assert (info["backend"], info["method"], info["fallback"]) == ("scipy", "lu", True)
    assert info["relative_residual"] < POOR_TOL
    assert cuda_cache.stats()["fallbacks"] - s0["fallbacks"] == 1


@needs_cudss
def test_cuda_factorization_falls_back_on_a_failed_check(cuda_cache):
    """13.5 P1 on the real cuDSS: the fallback engine built from the cuDSS engine's copy (a symmetric
    matrix type); with ``ir_n_steps=1`` the same check passes without a fallback."""
    val, row, col, n = _poor_system()
    b = _rhs_linspace(n)
    A = torch_sla.SparseTensor(val, row, col, (n, n))
    fac = A.factorize(matrix_type="symmetric", backend="cudss")
    with pytest.warns(torch_sla.SolverFallbackWarning):
        x = fac.solve(b, check_residual=POOR_TOL, on_failure="fallback")
    assert x.device == b.device and _residual(val, row, col, n, x, b) < POOR_TOL
    assert fac.info()["fallbacks"] == 1 and fac.freed is False
    fac.free()
    fac = A.factorize(matrix_type="symmetric", backend="cudss", options=_opts(ir_n_steps=1))
    x = fac.solve(b, check_residual=POOR_TOL)
    assert _residual(val, row, col, n, x, b) < POOR_TOL and fac.info()["fallbacks"] == 0
    fac.free()


@needs_cudss
@pytest.mark.parametrize("pivot_type", ["bunch_kaufman", "col"])
def test_cuda_options_cudss_refuses_surface_as_cudss_errors(cuda_cache, pivot_type):
    """13.1: what cuDSS refuses surfaces as ``CudssError`` (both refused with NOT_SUPPORTED in the
    verifier's probe, job 4091300; skipped if this cuDSS accepts it); with ``"fallback"`` the SciPy
    answer."""
    val, row, col, n = _poor_system()
    b = _rhs_linspace(n)
    kw = dict(backend="cudss", method="ldlt", cudss_options=_opts(pivot_type=pivot_type))
    try:
        torch_sla.spsolve(val, row, col, (n, n), b, **kw)
    except torch_sla.CudssError:
        pass
    else:
        pytest.skip(f"this cuDSS accepts pivot_type={pivot_type!r}")
    with pytest.warns(torch_sla.SolverFallbackWarning):
        x = torch_sla.spsolve(val, row, col, (n, n), b, on_failure="fallback", **kw)
    assert _residual(val, row, col, n, x, b) < POOR_TOL


@needs_cudss
def test_cuda_host_nthreads_with_the_overlay_library(cuda_cache):
    """13.4: ``host_nthreads`` with the threading library of the installation (skipped without it)."""
    lib = _overlay_threading_library()
    if lib is None:
        pytest.skip("libcudss_mtlayer_gomp not found")
    val, row, col, n = _laplacian_2d(60)
    b = torch.ones(n, dtype=f64, device="cuda")
    for opts in (_opts(host_nthreads=4, threading_lib=lib), _opts(host_nthreads=16, threading_lib=lib),
                 _opts(threading_lib=lib)):
        x = torch_sla.spsolve(val, row, col, (n, n), b, backend="cudss", method="cholesky", cudss_options=opts)
        assert _residual(val, row, col, n, x, b) < 1e-10, opts


@needs_cudss
@pytest.mark.parametrize("kwargs", [dict(reordering="amd"), dict(reordering="nd"), dict(ir_n_steps=1),
                                    dict(pivot_type="none"), dict(pivot_threshold=0.1), dict(pivot_epsilon=1e-13),
                                    dict(pivot_epsilon_alg="scaled"), dict(matching="max_diag_product")],
                         ids=lambda kw: ",".join(f"{k}={v}" for k, v in kw.items()))
def test_cuda_named_options_on_a_well_conditioned_system(cuda_cache, kwargs):
    """13.4: ``reordering="amd"`` and other named options accepted by cuDSS give the solution."""
    val, row, col, n = _laplacian_2d(30)
    val = val.clone()
    val[row == col] += 0.5
    b = _rhs_linspace(n)
    for method in ("cholesky", "ldlt", "lu"):
        x = torch_sla.spsolve(val, row, col, (n, n), b, backend="cudss", method=method, cudss_options=_opts(**kwargs))
        assert _residual(val, row, col, n, x, b) < 1e-10, (method, kwargs)


@needs_cudss
def test_cuda_info_reports_npivots(cuda_cache):
    """13.3: ``npivots`` from cuDSS when ``info`` is given."""
    val, row, col, n = _laplacian_2d(20)
    info = {}
    torch_sla.spsolve(val, row, col, (n, n), torch.ones(n, dtype=f64, device="cuda"), backend="cudss",
                      method="cholesky", info=info)
    assert isinstance(info["npivots"], int) and info["npivots"] >= 0 and info["backend"] == "cudss"
