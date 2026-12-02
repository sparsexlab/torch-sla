"""Accuracy controls of the cuDSS path: ``CudssOptions``, the residual check, the SciPy fallback.

* **On the CPU (CI)** the stand-in binding of ``test_cudss_factor_reuse`` is
  extended (:class:`AccFake`) with the members PR 2 uses -- the full
  ``ConfigParam`` set with its dtypes, the enums the options map to,
  ``set_threading_layer`` -- and with knobs that make a solve inaccurate
  (``solve_error``: every solution is returned as ``x * (1 + eps)``, so that
  ``rho = |eps|``; iterative refinement, ``IR_N_STEPS >= 1``, removes it) or
  make a member raise. The SciPy backend runs without any stand-in.
* **On CUDA with cuDSS** the measured behaviour of the real library: refinement
  repairs a saddle-point system whose default residual is poor, the fallback,
  the threading layer, AMD reordering, the pivotings cuDSS refuses.
* **The matrix-type hint** (``matrix_type="hermitian"`` / ``"hpd"`` of complex
  values, solved by the generic cuDSS solve with that type) with the controls
  above, on the stand-in and on CUDA: options, plan sharing, the check, the
  fallback and its gradients, ``info`` / ``SolveInfo`` (the factorisation's
  name), the adjoint on the forward factors, ``solve_batch``; ``matrix_type``
  with a check on the SciPy backend.
"""
from __future__ import annotations

import contextlib
import enum
import fractions
import gc
import glob
import math
import os
import pathlib
import subprocess
import sys
import threading
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

import torch_sla
from torch_sla import (CUDSS_CACHE, CudssError, CudssFactorizationError, CudssOptions,
                       SolveAccuracyError, SolveAccuracyWarning, SolverConfig,
                       SolverFallbackWarning, SparseTensor, spsolve)
from torch_sla import accuracy
from torch_sla.backends import is_cudss_available, nvmath_backend
from torch_sla.backends.nvmath_backend import CudssEngine, nvmath_solve

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import test_cudss_factor_reuse as base  # noqa: E402  (the PR 1 stand-in and matrix builders)

f64, c128 = torch.float64, torch.complex128
_matrix, _dense, _rhs, _params, _close = base._matrix, base._dense, base._rhs, base._params, base._close


# =====================================================================
# The extended stand-in
# =====================================================================

class AccFake(base.FakeCudss):
    """The PR 1 stand-in plus the members of ``nvmath.bindings.cudss`` PR 2 uses."""

    class ConfigParam(enum.IntEnum):
        REORDERING_ALG = 0
        FACTORIZATION_ALG = 1
        SOLVE_ALG = 2
        MATCHING_ALG = 3
        SOLVE_MODE = 4
        IR_N_STEPS = 5
        IR_TOL = 6
        PIVOT_TYPE = 7
        PIVOT_THRESHOLD = 8
        PIVOT_EPSILON = 9
        MAX_LU_NNZ = 10
        HOST_NTHREADS = 14
        PIVOT_EPSILON_ALG = 16
        DETERMINISTIC_MODE = 22

    # values distinct across the enums, so that a value taken from the wrong enum shows
    class PivotType(enum.IntEnum):
        PIVOT_AUTO = 10
        PIVOT_NONE = 11
        PIVOT_GLOBAL_COL = 12
        PIVOT_GLOBAL_ROW = 13
        PIVOT_DIAGONAL = 14
        PIVOT_LOCAL_BLOCK = 15
        PIVOT_BUNCH_KAUFMAN = 16

    class PivotEpsilonAlg(enum.IntEnum):
        DEFAULT = 20
        SCALED = 21
        STATIC = 22

    class MatchingAlg(enum.IntEnum):
        AUTO = 30
        NONE = 31
        MAX_DIAG_COUNT = 32
        MAX_DIAG_PRODUCT = 33
        MAX_DIAG_SUM = 34
        MAX_MIN_DIAG = 35
        MAX_MIN_DIAG_ALT = 36

    class ReorderingAlg(enum.IntEnum):
        DEFAULT = 40
        NESTED_DISSECTION = 41
        AMD = 42
        COLAMD = 43
        BTF_COLAMD = 44
        NONE = 45

    # dtypes of nvmath 1.0 (measured on the real binding: float64 / int64 / int32)
    _FLOAT = ("IR_TOL", "PIVOT_THRESHOLD", "PIVOT_EPSILON")
    _INT64 = ("MAX_LU_NNZ",)

    def __init__(self):
        super().__init__()
        self.solve_error = None         # eps of every solution (scalar or one per column); None: exact
        self.solve_errors = []          # eps of the next SOLVEs (FIFO, before solve_error)
        self.solve_offset = 0.0         # added to every solution
        self.npivots_value = 0
        self.refined = 0                # solves whose error IR_N_STEPS >= 1 removed
        self.float32_params = set()     # parameters given as float32 (none in nvmath 1.0)

    def get_config_param_dtype(self, param):
        name = self.ConfigParam(int(param)).name
        if name in self.float32_params:
            return np.dtype(np.float32)
        if name in self._FLOAT:
            return np.dtype(np.float64)
        if name in self._INT64:
            return np.dtype(np.int64)
        return np.dtype(np.int32)

    def config_set(self, config, param, ptr, nbytes):
        self._maybe_raise("config_set")
        super().config_set(config, param, ptr, nbytes)

    def set_threading_layer(self, h, path):
        assert self.live.get(h) == "handle", "set_threading_layer on a dead handle"
        self._maybe_raise("set_threading_layer")
        self.log.append(("set_threading_layer", h, path))

    def execute(self, h, phase, config, data, A, x, b):
        super().execute(h, phase, config, data, A, x, b)
        if self.Phase(int(phase)).name != "SOLVE":
            return
        err = self.solve_errors.pop(0) if self.solve_errors else self.solve_error
        if err is None and not self.solve_offset:
            return
        if self.objects[config]["values"].get(int(self.ConfigParam.IR_N_STEPS), 0) >= 1:
            self.refined += 1
            return
        xd = self.objects[x]
        n, K = xd["rows"], xd["cols"]
        dtype = base._NP_OF_VALUE_TYPE[xd["value_type"]]
        X = base._read(xd["ptr"], n * K, dtype).reshape(K, n)
        eps = np.broadcast_to(np.asarray(0.0 if err is None else err, dtype=np.float64), (K,))
        base._write(xd["ptr"], (X * (1.0 + eps)[:, None] + self.solve_offset).astype(dtype))

    def data_get(self, h, d, param, ptr, nbytes, written_ptr):
        if self.DataParam(int(param)).name == "NPIVOTS":
            self.log.append(("data_get", "NPIVOTS"))
            out = np.array([self.npivots_value], dtype=np.int32)
            base._write(ptr, out)
            base._write(written_ptr, np.array([out.nbytes], dtype=np.uint64))
            return
        super().data_get(h, d, param, ptr, nbytes, written_ptr)


def _install(monkeypatch):
    binding = AccFake()
    monkeypatch.setattr(nvmath_backend, "_cudss", (binding, binding.mtype_map()))
    monkeypatch.setattr(nvmath_backend, "_csr_takes_offset_type", None)
    monkeypatch.setattr(nvmath_backend, "_ALLOW_HOST_TENSORS", True)
    CUDSS_CACHE.clear()
    CUDSS_CACHE.enabled = True
    CUDSS_CACHE.set_limits(max_plans=8)
    CUDSS_CACHE.max_bytes = None
    CUDSS_CACHE.reset_stats()
    return binding


@pytest.fixture
def afake(monkeypatch):
    """A fresh extended stand-in, host tensors allowed, an empty cache, no threading-layer variable."""
    monkeypatch.delenv("CUDSS_THREADING_LIB", raising=False)
    saved = (CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans, CUDSS_CACHE.max_bytes)
    binding = _install(monkeypatch)
    yield binding
    CUDSS_CACHE.clear()
    CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans = saved[0], saved[1]
    CUDSS_CACHE.max_bytes = saved[2]


def _config_sets(fake):
    """``{ConfigParam name: value}`` of every ``config_set`` the stand-in saw."""
    return {fake.ConfigParam(e[2]).name: e[3] for e in fake.log if e[0] == "config_set"}


def _trace(fake):
    """The binding calls in order, without object ids."""
    out = []
    for e in fake.log:
        if e[0] in ("execute", "data_get", "new"):
            out.append((e[0], e[1]))
        else:
            out.append((e[0],))
    return out


def _cudss(val, row, col, n, b, **kw):
    return spsolve(val, row, col, (n, n), b, backend="cudss", method="lu", **kw)


def _count(records, category):
    return sum(1 for w in records if issubclass(w.category, category))


@contextlib.contextmanager
def _record():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        yield w


# =====================================================================
# CudssOptions: validation without the binding
# =====================================================================

def test_options_default_to_no_configuration_and_are_hashable():
    o = CudssOptions()
    assert o.to_config() == ()
    assert CudssOptions(ir_n_steps=1) == CudssOptions(ir_n_steps=1)
    assert hash(CudssOptions(ir_n_steps=1)) == hash(CudssOptions(ir_n_steps=1))
    assert CudssOptions(ir_n_steps=1) != CudssOptions(ir_n_steps=2)
    with pytest.raises(Exception):                       # frozen
        o.ir_n_steps = 1
    assert {CudssOptions(reordering="amd"): 1}[CudssOptions(reordering="amd")] == 1


def test_to_config_names_values_and_order(monkeypatch):
    monkeypatch.delenv("CUDSS_THREADING_LIB", raising=False)
    o = CudssOptions(ir_n_steps=2, pivot_type="col", pivot_threshold=0.5, pivot_epsilon=1e-12,
                     pivot_epsilon_alg="static", matching="max_min_diag_alt", reordering="nd",
                     host_nthreads=16, threading_lib="/lib/libcudss_mtlayer_gomp.so.1",
                     extra={"ir_tol": 1e-14, "Max_Lu_Nnz": 7})
    assert o.to_config() == (
        ("HOST_NTHREADS", 16), ("IR_N_STEPS", 2), ("IR_TOL", 1e-14), ("MATCHING_ALG", "max_min_diag_alt"),
        ("MAX_LU_NNZ", 7), ("PIVOT_EPSILON", 1e-12), ("PIVOT_EPSILON_ALG", "static"),
        ("PIVOT_THRESHOLD", 0.5), ("PIVOT_TYPE", "col"), ("REORDERING_ALG", "nd"),
        ("THREADING_LIB", "/lib/libcudss_mtlayer_gomp.so.1"))
    assert o.extra == (("IR_TOL", 1e-14), ("MAX_LU_NNZ", 7))
    # a mapping and pairs in any order are the same options
    assert CudssOptions(extra=[("MAX_LU_NNZ", 7), ("IR_TOL", 1e-14)]) == CudssOptions(
        extra={"IR_TOL": 1e-14, "max_lu_nnz": 7})
    # numpy scalars and ints for float fields are normalised
    assert CudssOptions(ir_n_steps=np.int64(1), pivot_threshold=1) == CudssOptions(
        ir_n_steps=1, pivot_threshold=1.0)


@pytest.mark.parametrize("kw", [
    dict(pivot_type="AUTO"), dict(pivot_type="global_col"), dict(pivot_type=1),
    dict(pivot_epsilon_alg="Scaled"), dict(matching="max_diag"), dict(matching="NONE"),
    dict(reordering="nested_dissection"), dict(reordering="metis"),
    dict(ir_n_steps=-1), dict(ir_n_steps=True), dict(ir_n_steps=1.0), dict(ir_n_steps="1"),
    dict(host_nthreads=0), dict(host_nthreads=False), dict(host_nthreads=2.5),
    dict(pivot_threshold=float("nan")), dict(pivot_threshold=float("inf")), dict(pivot_threshold=True),
    dict(pivot_epsilon=float("-inf")), dict(pivot_epsilon="1e-13"),
    dict(threading_lib=""), dict(threading_lib=3),
    dict(extra={"IR_TOL": 1e-14, "ir_tol": 1e-13}),              # repeated (case-insensitively)
    dict(ir_n_steps=1, extra={"IR_N_STEPS": 2}),                 # a field sets it too
    dict(reordering="amd", extra={"reordering_alg": 3}),
    dict(extra={"THREADING_LIB": 1}),                            # reserved
    dict(extra={"IR_TOL": "small"}), dict(extra={"IR_N_STEPS": True}),
    dict(extra={"IR_TOL": float("nan")}), dict(extra={3: 1}), dict(extra="IR_N_STEPS=1"),
    dict(extra=[("IR_N_STEPS",)]),
    dict(extra={"HOST_NTHREADS": 16}), dict(extra={"pivot_type": 3}),    # fields' parameters
    dict(pivot_threshold=10 ** 400), dict(extra={"IR_TOL": fractions.Fraction(10 ** 400, 1)}),
    dict(extra={pathlib.Path("IR_TOL"): 1e-14}),                 # .name only for enum members
])
def test_invalid_options_raise_value_error(kw):
    with pytest.raises(ValueError):
        CudssOptions(**kw)


def test_extra_refuses_every_parameter_a_field_sets():
    """``extra`` cannot name a parameter a field can set, set or not, nor ``THREADING_LIB``
    (else ``extra={"HOST_NTHREADS": 16}`` would bypass the threading-layer rule, the range
    checks and the canonical configuration); the message names the field to use."""
    from torch_sla.backends.cudss_options import _FIELDS
    for field, param in _FIELDS:
        for name in (param, param.lower()):
            with pytest.raises(ValueError, match=field):
                CudssOptions(extra={name: 1})
    with pytest.raises(ValueError, match="threading_lib"):
        CudssOptions(extra={"THREADING_LIB": 1})
    # names of enum members are accepted (and nothing else with a .name)
    assert CudssOptions(extra={AccFake.ConfigParam.IR_TOL: 1e-14}).extra == (("IR_TOL", 1e-14),)


def test_overflowing_numbers_are_value_errors():
    with pytest.raises(ValueError):
        accuracy.check_arguments(10 ** 400, "raise")
    val, row, col, n = _matrix("general")
    with pytest.raises(ValueError):
        spsolve(val, row, col, (n, n), _rhs(n, f64), check_residual=10 ** 400)
    with pytest.raises(ValueError):
        CudssOptions(pivot_epsilon=fractions.Fraction(-10 ** 400, 1))


def test_freeze_config_rules():
    freeze = nvmath_backend._freeze_config
    for bad in ({"IR_N_STEPS": True}, {"IR_N_STEPS": np.bool_(True)},
                [("IR_N_STEPS", 1), ("ir_n_steps", 2)],
                [("THREADING_LIB", "/a.so"), ("THREADING_LIB", "/b.so")],
                {"IR_TOL": float("nan")}, {"PIVOT_THRESHOLD": float("inf")},
                {"THREADING_LIB": ""}, {"THREADING_LIB": 3}, {pathlib.Path("IR_TOL"): 1e-14}):
        with pytest.raises(ValueError):
            freeze(bad)
    assert freeze({"THREADING_LIB": pathlib.Path("/x/lib.so")}) == (("THREADING_LIB", "/x/lib.so"),)
    assert freeze({AccFake.ConfigParam.IR_TOL: 1e-14, "ir_n_steps": 1}) == (
        ("IR_N_STEPS", 1), ("IR_TOL", 1e-14))


def test_threading_library_rules(monkeypatch):
    monkeypatch.delenv("CUDSS_THREADING_LIB", raising=False)
    o = CudssOptions(host_nthreads=4)                       # constructs ...
    with pytest.raises(ValueError, match="threading_lib") as err:
        o.to_config()                                        # ... only to_config() raises
    assert "CUDSS_THREADING_LIB" in str(err.value)
    # threading_lib alone installs the layer only
    assert CudssOptions(threading_lib="/a/lib.so").to_config() == (("THREADING_LIB", "/a/lib.so"),)
    # the environment variable is read at every to_config() call
    monkeypatch.setenv("CUDSS_THREADING_LIB", "/env/lib.so")
    assert o.to_config() == (("HOST_NTHREADS", 4), ("THREADING_LIB", "/env/lib.so"))
    assert CudssOptions(host_nthreads=4, threading_lib="/own/lib.so").to_config()[-1] == (
        "THREADING_LIB", "/own/lib.so")
    # the variable alone changes nothing
    assert CudssOptions().to_config() == () and CudssOptions(ir_n_steps=1).to_config() == (("IR_N_STEPS", 1),)


# =====================================================================
# The engine: config_set, enums, the threading layer, failures at build
# =====================================================================

def test_every_named_option_reaches_config_set_with_its_dtype(afake):
    F = afake
    o = CudssOptions(ir_n_steps=2, pivot_type="local_block", pivot_threshold=0.25, pivot_epsilon=1e-13,
                     pivot_epsilon_alg="scaled", matching="max_diag_product", reordering="amd",
                     host_nthreads=4, threading_lib="/x/libcudss_mtlayer_gomp.so.1",
                     extra={"ir_tol": 1e-14, "MAX_LU_NNZ": 123})
    val, row, col, n = _matrix("general")
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general", config=o)
    # the stand-in reads every value with get_config_param_dtype and asserts the byte count
    assert _config_sets(F) == {
        "IR_N_STEPS": 2, "PIVOT_TYPE": int(F.PivotType.PIVOT_LOCAL_BLOCK), "PIVOT_THRESHOLD": 0.25,
        "PIVOT_EPSILON": 1e-13, "PIVOT_EPSILON_ALG": int(F.PivotEpsilonAlg.SCALED),
        "MATCHING_ALG": int(F.MatchingAlg.MAX_DIAG_PRODUCT), "REORDERING_ALG": int(F.ReorderingAlg.AMD),
        "HOST_NTHREADS": 4, "IR_TOL": 1e-14, "MAX_LU_NNZ": 123}
    assert isinstance(_config_sets(F)["PIVOT_THRESHOLD"], float)
    assert eng.config == o.to_config()
    eng.free()
    assert not F.live


_ENUM_CASES = (
    [("pivot_type", s, "PivotType", m) for s, m in (
        ("auto", "PIVOT_AUTO"), ("none", "PIVOT_NONE"), ("col", "PIVOT_GLOBAL_COL"),
        ("row", "PIVOT_GLOBAL_ROW"), ("diagonal", "PIVOT_DIAGONAL"), ("local_block", "PIVOT_LOCAL_BLOCK"),
        ("bunch_kaufman", "PIVOT_BUNCH_KAUFMAN"))]
    + [("pivot_epsilon_alg", s, "PivotEpsilonAlg", s.upper()) for s in ("default", "scaled", "static")]
    + [("matching", s, "MatchingAlg", s.upper()) for s in (
        "auto", "none", "max_diag_count", "max_diag_product", "max_diag_sum", "max_min_diag",
        "max_min_diag_alt")]
    + [("reordering", s, "ReorderingAlg", m) for s, m in (
        ("default", "DEFAULT"), ("nd", "NESTED_DISSECTION"), ("amd", "AMD"), ("colamd", "COLAMD"),
        ("btf_colamd", "BTF_COLAMD"), ("none", "NONE"))]
)


@pytest.mark.parametrize("field,value,enum_name,member", _ENUM_CASES)
def test_option_strings_map_to_the_binding_enums(afake, field, value, enum_name, member):
    param = {"pivot_type": "PIVOT_TYPE", "pivot_epsilon_alg": "PIVOT_EPSILON_ALG",
             "matching": "MATCHING_ALG", "reordering": "REORDERING_ALG"}[field]
    val, row, col, n = _matrix("general")
    CudssEngine.from_coo(val, row, col, (n, n), "general", config=CudssOptions(**{field: value})).free()
    assert _config_sets(afake) == {param: int(getattr(getattr(afake, enum_name), member))}


def test_threading_layer_right_after_create_and_before_any_config_set(afake):
    lib = "/x/libcudss_mtlayer_gomp.so.1"
    val, row, col, n = _matrix("general")
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general",
                               config=CudssOptions(host_nthreads=8, ir_n_steps=1, threading_lib=lib))
    calls = [e for e in afake.log if e[0] != "new"]
    names = [e[0] for e in calls]
    i = names.index("create")
    assert names[i + 1] == "set_threading_layer" and calls[i + 1] == ("set_threading_layer", calls[i][1], lib)
    assert names.index("set_threading_layer") < names.index("config_set")
    assert _config_sets(afake) == {"HOST_NTHREADS": 8, "IR_N_STEPS": 1}
    eng.free()
    # threading_lib alone: the layer, no HOST_NTHREADS
    afake.log.clear()
    CudssEngine.from_coo(val, row, col, (n, n), "general", config=CudssOptions(threading_lib=lib)).free()
    assert afake.count("set_threading_layer") == 1 and afake.count("config_set") == 0
    # nothing set: no layer
    afake.log.clear()
    CudssEngine.from_coo(val, row, col, (n, n), "general", config=CudssOptions()).free()
    assert afake.count("set_threading_layer") == 0 and afake.count("config_set") == 0
    assert not afake.live


def test_host_nthreads_without_a_library_raises_before_any_binding_call(afake):
    val, row, col, n = _matrix("general")
    b = _rhs(n, f64)
    o = CudssOptions(host_nthreads=4)
    for call in (lambda: _cudss(val, row, col, n, b, cudss_options=o),
                 lambda: nvmath_solve(val, row, col, (n, n), b, "general", config=o),
                 lambda: SparseTensor(val, row, col, (n, n)).factorize(backend="cudss", options=o),
                 lambda: SparseTensor(val, row, col, (n, n)).solve(b, backend="cudss", cudss_options=o)):
        with pytest.raises(ValueError, match="CUDSS_THREADING_LIB"):
            call()
    assert afake.log == []


def test_threading_library_from_the_environment(afake, monkeypatch):
    monkeypatch.setenv("CUDSS_THREADING_LIB", "/env/libcudss_mtlayer_gomp.so.1")
    val, row, col, n = _matrix("general")
    b = _rhs(n, f64)
    _close(_cudss(val, row, col, n, b, cudss_options=CudssOptions(host_nthreads=2)),
           torch.linalg.solve(_dense(val, row, col, n), b))
    assert [e[2] for e in afake.log if e[0] == "set_threading_layer"] == ["/env/libcudss_mtlayer_gomp.so.1"]


def test_unknown_extra_name_is_a_value_error_and_leaves_nothing_live(afake):
    val, row, col, n = _matrix("general")
    o = CudssOptions(extra={"NO_SUCH_PARAMETER": 1})
    with pytest.raises(ValueError, match="NO_SUCH_PARAMETER"):
        CudssEngine.from_coo(val, row, col, (n, n), "general", config=o)
    with pytest.raises(ValueError):
        _cudss(val, row, col, n, _rhs(n, f64), cudss_options=o, on_failure="fallback")
    gc.collect()
    assert not afake.live and afake.count("create") == 0


def test_enum_member_missing_in_the_binding_is_a_cudss_error(afake, monkeypatch):
    val, row, col, n = _matrix("general")
    monkeypatch.setattr(afake, "MatchingAlg", enum.IntEnum("MatchingAlg", {"AUTO": 30}))
    with pytest.raises(CudssError, match="MAX_DIAG_SUM"):
        CudssEngine.from_coo(val, row, col, (n, n), "general", config=CudssOptions(matching="max_diag_sum"))
    monkeypatch.setattr(afake, "PivotEpsilonAlg", None)       # no such enum at all
    with pytest.raises(CudssError):
        CudssEngine.from_coo(val, row, col, (n, n), "general",
                             config=CudssOptions(pivot_epsilon_alg="scaled"))
    gc.collect()
    assert not afake.live


@pytest.mark.parametrize("member", ["config_set", "set_threading_layer"])
def test_a_refused_setting_is_a_cudss_error_and_frees_the_engine(afake, member):
    val, row, col, n = _matrix("general")
    afake.raise_on[member] = [RuntimeError("cuDSSError: NOT_SUPPORTED (8)")]
    with pytest.raises(CudssError, match="NOT_SUPPORTED") as err:
        CudssEngine.from_coo(val, row, col, (n, n), "general",
                             config=CudssOptions(pivot_type="bunch_kaufman", threading_lib="/x/lib.so"))
    assert err.value.phase == "setup"
    gc.collect()
    assert not afake.live and afake.count("create") == 1


def test_equal_options_share_a_plan_and_different_ones_do_not(afake):
    val, row, col, n = _matrix("general")
    b = _rhs(n, f64)
    analyses = lambda: afake.count("execute", "ANALYSIS")  # noqa: E731
    nvmath_solve(val, row, col, (n, n), b, "general", config=CudssOptions(ir_n_steps=1))
    nvmath_solve(val, row, col, (n, n), b, "general", config=CudssOptions(ir_n_steps=1))
    assert analyses() == 1
    _cudss(val, row, col, n, b, cudss_options=CudssOptions(ir_n_steps=1))
    assert analyses() == 1                                      # spsolve takes the same plan
    nvmath_solve(val, row, col, (n, n), b, "general", config=CudssOptions(ir_n_steps=2))
    assert analyses() == 2
    nvmath_solve(val, row, col, (n, n), b, "general", config=CudssOptions())
    nvmath_solve(val, row, col, (n, n), b, "general")
    nvmath_solve(val, row, col, (n, n), b, "general", config=None)
    assert analyses() == 3                                      # CudssOptions() is config=None
    nvmath_solve(val, row, col, (n, n), b, "general", config={"IR_N_STEPS": 1})
    assert analyses() == 3                                      # the raw form of ir_n_steps=1


def test_the_type_of_a_config_value_is_part_of_the_key(afake):
    """``1``, ``1.0`` and ``True`` are equal in Python but never share a plan, so a value the
    binding refuses cannot ride on the plan of an accepted equal one."""
    val, row, col, n = _matrix("general")
    b = _rhs(n, f64)
    analyses = lambda: afake.count("execute", "ANALYSIS")  # noqa: E731
    nvmath_solve(val, row, col, (n, n), b, "general", config={"IR_N_STEPS": 1})
    with pytest.raises(ValueError, match="integer"):
        nvmath_solve(val, row, col, (n, n), b, "general", config={"IR_N_STEPS": 1.0})
    with pytest.raises(ValueError, match="bool"):
        nvmath_solve(val, row, col, (n, n), b, "general", config={"IR_N_STEPS": True})
    assert analyses() == 1
    nvmath_solve(val, row, col, (n, n), b, "general", config={"PIVOT_THRESHOLD": 1})
    nvmath_solve(val, row, col, (n, n), b, "general", config={"PIVOT_THRESHOLD": 1.0})
    assert analyses() == 3                                      # int and float: two plans
    assert sum(1 for e in afake.log
               if e[0] == "config_set" and afake.ConfigParam(e[2]).name == "PIVOT_THRESHOLD") == 2


def test_raw_config_floats_must_be_finite_and_fit_their_dtype(afake):
    val, row, col, n = _matrix("general")
    afake.float32_params = {"IR_TOL"}
    with pytest.raises(ValueError, match="overflows"):
        CudssEngine.from_coo(val, row, col, (n, n), "general", config={"IR_TOL": 1e300})
    with pytest.raises(ValueError):
        CudssEngine.from_coo(val, row, col, (n, n), "general", config={"IR_TOL": float("inf")})
    CudssEngine.from_coo(val, row, col, (n, n), "general", config={"IR_TOL": 1e-10}).free()
    assert not afake.live


def test_raw_threading_lib_takes_a_path_like(afake):
    val, row, col, n = _matrix("general")
    CudssEngine.from_coo(val, row, col, (n, n), "general",
                         config={"THREADING_LIB": pathlib.Path("/x/lib.so")}).free()
    assert [e[2] for e in afake.log if e[0] == "set_threading_layer"] == ["/x/lib.so"]


def test_options_reach_the_backward_solves(afake):
    n = 8
    P = _params(n, f64).requires_grad_(True)
    val, row, col, _ = _matrix("general", n=n, P=P)
    b = _rhs(n, f64).requires_grad_(True)
    o = CudssOptions(ir_n_steps=1, reordering="amd")
    x = _cudss(val, row, col, n, b, cudss_options=o)
    x.sum().backward()
    handles = [e for e in afake.log if e[0] == "create"]
    assert len(handles) == 2                                     # A and A^H
    assert afake.count("config_set") == 4                        # both settings on both
    P2 = P.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    v2, _, _, _ = _matrix("general", n=n, P=P2)
    torch.linalg.solve(_dense(v2, row, col, n), b2).sum().backward()
    _close(P.grad, P2.grad)
    _close(b.grad, b2.grad)


def test_batch_entry_points_pass_options(afake):
    val, row, col, n = _matrix("spd")
    vals = torch.stack([val * (1 + 0.1 * i) for i in range(3)])
    B = torch.stack([_rhs(n, f64, seed=i) for i in range(3)])
    o = CudssOptions(ir_n_steps=1)
    X = torch_sla.spsolve_batch_same_layout(vals, row, col, (n, n), B, method="cudss_cholesky",
                                            cudss_options=o)
    for i in range(3):
        _close(X[i], torch.linalg.solve(_dense(vals[i], row, col, n), B[i]))
    assert _config_sets(afake) == {"IR_N_STEPS": 1}
    afake.log.clear()
    CUDSS_CACHE.clear()
    torch_sla.spsolve_batch_different_layout([(val, row, col, (n, n))], [B[0]], method="cudss_cholesky",
                                             cudss_options=CudssOptions(reordering="colamd"))
    assert _config_sets(afake) == {"REORDERING_ALG": int(afake.ReorderingAlg.COLAMD)}


# =====================================================================
# The defaults: exactly the binding calls of PR 1
# =====================================================================

def _pr1_sequence(solve):
    val, row, col, n = _matrix("general")
    b = _rhs(n, f64)
    solve(val, row, col, n, b)
    solve(val, row, col, n, b)                      # the same matrix: SOLVE only
    solve(val * 1.5, row, col, n, b)                # new values: FACTORIZATION + SOLVE


def test_defaults_make_exactly_the_binding_calls_of_pr1(monkeypatch):
    monkeypatch.delenv("CUDSS_THREADING_LIB", raising=False)
    saved = (CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans, CUDSS_CACHE.max_bytes)

    def boom(*a, **k):
        raise AssertionError("a residual product ran although no check was asked for")

    monkeypatch.setattr(accuracy, "apply_coo", boom)
    monkeypatch.setattr(accuracy, "relative_residual", boom)
    try:
        traces = []
        runs = [
            lambda v, r, c, n, b: nvmath_solve(v, r, c, (n, n), b, "general"),        # PR 1's primitive
            lambda v, r, c, n, b: _cudss(v, r, c, n, b),
            lambda v, r, c, n, b: _cudss(v, r, c, n, b, cudss_options=None, check_residual=None,
                                         on_failure="fallback", info=None),
            lambda v, r, c, n, b: _cudss(v, r, c, n, b, cudss_options=CudssOptions()),
            lambda v, r, c, n, b: SparseTensor(v, r, c, (n, n)).solve(b, backend="cudss", method="lu"),
            lambda v, r, c, n, b: torch_sla.solve(SparseTensor(v, r, c, (n, n)), b, backend="cudss",
                                                  method="lu"),
        ]
        for k, run in enumerate(runs):
            if k == 3:
                monkeypatch.setenv("CUDSS_THREADING_LIB", "/nowhere/libcudss_mtlayer_gomp.so.1")
            fake = _install(monkeypatch)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                _pr1_sequence(run)
            traces.append(_trace(fake))
        assert all(t == traces[0] for t in traces[1:])
        assert ("set_threading_layer",) not in traces[0] and ("config_set",) not in traces[0]
        # info= adds one NPIVOTS read per call, nothing else
        fake = _install(monkeypatch)
        _pr1_sequence(lambda v, r, c, n, b: _cudss(v, r, c, n, b, info={}))
        extra = [e for e in _trace(fake) if e == ("data_get", "NPIVOTS")]
        base_reads = [e for e in traces[0] if e == ("data_get", "NPIVOTS")]
        assert len(extra) == len(base_reads) + 3
        assert [e for e in _trace(fake) if e != ("data_get", "NPIVOTS")] == [
            e for e in traces[0] if e != ("data_get", "NPIVOTS")]
    finally:
        CUDSS_CACHE.clear()
        CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans = saved[0], saved[1]
        CUDSS_CACHE.max_bytes = saved[2]


# =====================================================================
# The residual check: every cell of the table
# =====================================================================

@pytest.fixture
def system():
    val, row, col, n = _matrix("general", n=10)
    return val, row, col, n, _rhs(n, f64)


def test_a_passing_check_reports_its_residual(afake, system):
    val, row, col, n, b = system
    info = {}
    x = _cudss(val, row, col, n, b, check_residual=1e-12, info=info)
    _close(x, torch.linalg.solve(_dense(val, row, col, n), b))
    assert info["backend"] == "cudss" and info["method"] == "lu" and info["fallback"] is False
    assert 0 <= info["relative_residual"] < 1e-13 and info["npivots"] == 0


def test_failed_check_raise(afake, system):
    val, row, col, n, b = system
    afake.solve_error = 1e-6
    info = {}
    with pytest.raises(SolveAccuracyError) as err:
        _cudss(val, row, col, n, b, check_residual=1e-8, info=info)
    e = err.value
    assert isinstance(e, RuntimeError) and e.backend == "cudss" and e.tolerance == 1e-8
    assert 0.9e-6 < e.relative_residual < 1.1e-6 and info["relative_residual"] == e.relative_residual
    assert repr(e.relative_residual) in str(e) and repr(1e-8) in str(e)


def test_failed_check_warn(afake, system):
    val, row, col, n, b = system
    afake.solve_error = 1e-6
    with pytest.warns(SolveAccuracyWarning) as rec:
        x = _cudss(val, row, col, n, b, check_residual=1e-8, on_failure="warn")
    w = rec[0].message
    assert w.backend == "cudss" and w.tolerance == 1e-8 and 0.9e-6 < w.relative_residual < 1.1e-6
    assert repr(w.relative_residual) in str(w) and repr(1e-8) in str(w)
    ref = torch.linalg.solve(_dense(val, row, col, n), b)
    _close(x, ref * (1 + 1e-6))                                   # the result as returned by cuDSS


def test_failed_check_fallback(afake, system):
    val, row, col, n, b = system
    afake.solve_error = 1e-6
    afake.npivots_value = 2
    info = {}
    with _record() as rec:
        x = _cudss(val, row, col, n, b, check_residual=1e-8, on_failure="fallback", info=info)
    falls = [w.message for w in rec if issubclass(w.category, SolverFallbackWarning)]
    assert len(falls) == 1 and len(rec) == 1                      # no other warning (no "moving to CPU")
    assert repr(1e-8) in str(falls[0]) and repr(falls[0].relative_residual) in str(falls[0])
    _close(x, torch.linalg.solve(_dense(val, row, col, n), b), 1e-12)
    assert x.device == b.device and x.dtype == b.dtype and x.shape == b.shape
    assert info["backend"] == "scipy" and info["method"] == "lu" and info["fallback"] is True
    assert info["npivots"] is None and info["relative_residual"] < 1e-13
    assert CUDSS_CACHE.stats()["fallbacks"] == 1


@pytest.mark.parametrize("on_failure", ["raise", "warn"])
@pytest.mark.parametrize("cause", ["info", "solve"])
def test_cudss_error_propagates_unless_fallback(afake, system, on_failure, cause):
    val, row, col, n, b = system
    if cause == "info":
        afake.forced_info = 3
        expected = CudssFactorizationError
    else:
        afake.raise_on["SOLVE"] = [RuntimeError("cuDSSError: EXECUTION_FAILED (7)")]
        expected = CudssError
    with _record() as rec, pytest.raises(expected):
        _cudss(val, row, col, n, b, check_residual=1e-8, on_failure=on_failure)
    assert _count(rec, UserWarning) == 0 and CUDSS_CACHE.stats()["fallbacks"] == 0


@pytest.mark.parametrize("check", [None, 1e-8])
@pytest.mark.parametrize("cause", ["info", "solve", "setup"])
def test_cudss_error_falls_back_with_or_without_a_check(afake, system, check, cause):
    val, row, col, n, b = system
    kw = {}
    if cause == "info":
        afake.forced_info = 3
        text = "INFO = 3"
    elif cause == "solve":
        afake.raise_on["SOLVE"] = [RuntimeError("cuDSSError: EXECUTION_FAILED (7)")]
        text = "EXECUTION_FAILED"
    else:
        afake.raise_on["config_set"] = [RuntimeError("cuDSSError: NOT_SUPPORTED (8)")]
        kw = dict(cudss_options=CudssOptions(pivot_type="bunch_kaufman"))
        text = "NOT_SUPPORTED"
    info = {}
    with pytest.warns(SolverFallbackWarning) as rec:
        x = _cudss(val, row, col, n, b, check_residual=check, on_failure="fallback", info=info, **kw)
    w = rec[0].message
    assert text in str(w) and isinstance(w.error, CudssError) and str(w.error) in str(w)
    _close(x, torch.linalg.solve(_dense(val, row, col, n), b), 1e-12)
    assert info["fallback"] is True and info["backend"] == "scipy" and info["method"] == "lu"
    if check is None:
        assert math.isnan(info["relative_residual"])
    else:
        assert info["relative_residual"] < 1e-13
    assert CUDSS_CACHE.stats()["fallbacks"] == 1
    gc.collect()
    assert not afake.live and CUDSS_CACHE.stats()["plans"] == 0     # the failed solver was released


def test_out_of_memory_is_not_a_cudss_error_and_never_falls_back(afake, system):
    val, row, col, n, b = system
    afake.raise_on["FACTORIZATION"] = [RuntimeError("cuDSSError: ALLOC_FAILED (2)"),
                                       RuntimeError("cuDSSError: ALLOC_FAILED (2)")]
    with _record() as rec, pytest.raises(RuntimeError, match="ALLOC_FAILED") as err:
        _cudss(val, row, col, n, b, check_residual=1e-8, on_failure="fallback")
    assert not isinstance(err.value, CudssError)
    assert _count(rec, SolverFallbackWarning) == 0 and CUDSS_CACHE.stats()["fallbacks"] == 0


def test_the_fallback_result_is_checked_too(afake, system):
    val, row, col, n, b = system
    b = b.clone()
    b[3] = float("nan")                         # no solver can pass this check
    info = {}
    with pytest.warns(SolverFallbackWarning), pytest.raises(SolveAccuracyError) as err:
        _cudss(val, row, col, n, b, check_residual=1e-8, on_failure="fallback", info=info)
    assert err.value.backend == "scipy" and math.isnan(err.value.relative_residual)
    assert info["fallback"] is True and info["backend"] == "scipy"
    assert CUDSS_CACHE.stats()["fallbacks"] == 1


def test_non_finite_and_zero_right_hand_sides(afake, system):
    val, row, col, n, b = system
    info = {}
    _cudss(val, row, col, n, torch.zeros(n, dtype=f64), check_residual=0.0, info=info)
    assert info["relative_residual"] == 0.0                       # b = 0, r = 0
    afake.solve_offset = 1.0                                       # b = 0, r != 0
    with pytest.raises(SolveAccuracyError) as err:
        _cudss(val, row, col, n, torch.zeros(n, dtype=f64), check_residual=1e10)
    assert err.value.relative_residual == math.inf
    afake.solve_offset = 0.0
    binf = b.clone()
    binf[0] = math.inf
    with pytest.raises(SolveAccuracyError) as err:
        _cudss(val, row, col, n, binf, check_residual=1e10)
    assert math.isnan(err.value.relative_residual)
    afake.solve_error = float("nan")                               # non-finite solution
    with pytest.raises(SolveAccuracyError) as err:
        _cudss(val, row, col, n, b, check_residual=1e10)
    assert math.isnan(err.value.relative_residual)


def test_several_right_hand_sides_report_the_maximum(afake, system):
    val, row, col, n, _ = system
    B = _rhs(n, f64, K=3)
    afake.solve_error = [0.0, 1e-6, 1e-9]
    info = {}
    X = _cudss(val, row, col, n, B, check_residual=1e-3, info=info)
    assert X.shape == (n, 3) and 0.9e-6 < info["relative_residual"] < 1.1e-6
    with pytest.raises(SolveAccuracyError):
        _cudss(val, row, col, n, B, check_residual=1e-7)
    afake.solve_error = [0.0, float("nan"), 1e-9]                  # NaN dominates
    with pytest.raises(SolveAccuracyError) as err:
        _cudss(val, row, col, n, B, check_residual=1e-3)
    assert math.isnan(err.value.relative_residual)


def test_relative_residual_rules():
    B = torch.tensor([[1.0, -2.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    X = torch.tensor([[1.0, 1.0], [0.0, 0.0], [5.0, 5.0], [math.nan, 1.0], [1.0, 1.0]])
    AX = torch.tensor([[1.0, -1.5], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, math.inf]])
    rho = [accuracy.relative_residual(B[i:i + 1], X[i:i + 1], AX[i:i + 1]) for i in range(5)]
    assert rho[0] == 0.25 and rho[1] == 0.0 and rho[2] == math.inf
    assert math.isnan(rho[3]) and math.isnan(rho[4])
    assert math.isnan(accuracy.relative_residual(B, X, AX))
    assert accuracy.relative_residual(B[:3], X[:3], AX[:3]) == math.inf
    assert accuracy.relative_residual(B[:0], X[:0], AX[:0]) == 0.0
    assert accuracy.passes(0.0, 0.0) and not accuracy.passes(math.nan, 1.0)


# =====================================================================
# Batched matrices: each system on its own
# =====================================================================

@pytest.mark.parametrize("entry", ["solve", "solve_batch"])
def test_batched_systems_are_checked_one_by_one(afake, entry):
    val, row, col, n = _matrix("general")
    vals = torch.stack([val * (1 + 0.1 * i) for i in range(3)])
    B = torch.stack([_rhs(n, f64, seed=i) for i in range(3)])
    refs = [torch.linalg.solve(_dense(vals[i], row, col, n), B[i]) for i in range(3)]
    if entry == "solve":
        A = SparseTensor(vals, row, col, (3, n, n))
        run = lambda **kw: A.solve(B, backend="cudss", method="lu", **kw)          # noqa: E731
    else:
        A = SparseTensor(val, row, col, (n, n))
        run = lambda **kw: A.solve_batch(vals, B, backend="cudss", method="lu", **kw)  # noqa: E731

    afake.solve_errors = [None, 1e-6, None]
    with pytest.raises(SolveAccuracyError):
        run(check_residual=1e-8)
    assert afake.count("execute", "SOLVE") == 2                  # stopped at the failing system

    afake.solve_errors = [1e-6, None, 1e-6]
    with _record() as rec:
        X = run(check_residual=1e-8, on_failure="warn")
    assert _count(rec, SolveAccuracyWarning) == 2 and X.shape == (3, n)

    afake.solve_errors = [1e-6, None, 1e-6]
    CUDSS_CACHE.reset_stats()
    with _record() as rec:
        X = run(check_residual=1e-8, on_failure="fallback")
    assert _count(rec, SolverFallbackWarning) == 2 and CUDSS_CACHE.stats()["fallbacks"] == 2
    for i in range(3):
        _close(X[i], refs[i], 1e-12)


# =====================================================================
# Gradients after a fallback
# =====================================================================

@pytest.mark.parametrize("dtype", [f64, c128])
def test_spsolve_gradients_after_a_fallback(afake, dtype):
    n = 9
    val, row, col, _ = _matrix("general", n=n, dtype=dtype)
    val = val.detach().requires_grad_(True)
    b = _rhs(n, dtype, K=2).requires_grad_(True)
    w = _rhs(n, dtype, K=2, seed=5)
    afake.solve_error = 1e-6
    with pytest.warns(SolverFallbackWarning):
        x = _cudss(val, row, col, n, b, check_residual=1e-10, on_failure="fallback")
    solves = afake.count("execute", "SOLVE")
    (x * w).real.sum().backward()
    assert afake.count("execute", "SOLVE") == solves              # the backward pass ran on SciPy
    v2 = val.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    (torch.linalg.solve(_dense(v2, row, col, n), b2) * w).real.sum().backward()
    _close(val.grad, v2.grad)
    _close(b.grad, b2.grad)


@pytest.mark.parametrize("adjoint", [False, True])
def test_factorization_gradients_after_a_fallback(afake, adjoint):
    n = 9
    P = _params(n, c128).requires_grad_(True)
    val, row, col, _ = _matrix("general", n=n, dtype=c128, P=P)
    fac = SparseTensor(val, row, col, (n, n)).factorize(matrix_type="general", backend="cudss")
    b = _rhs(n, c128).requires_grad_(True)
    w = _rhs(n, c128, seed=7)
    afake.solve_error = 1e-6
    with pytest.warns(SolverFallbackWarning):
        x = fac.solve(b, adjoint=adjoint, check_residual=1e-10, on_failure="fallback")
    solves = afake.count("execute", "SOLVE")
    (x * w).real.sum().backward()
    assert afake.count("execute", "SOLVE") == solves              # the SciPy engine's backward
    P2 = P.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    v2, _, _, _ = _matrix("general", n=n, dtype=c128, P=P2)
    A2 = _dense(v2, row, col, n)
    A2 = A2.conj().transpose(0, 1) if adjoint else A2
    (torch.linalg.solve(A2, b2) * w).real.sum().backward()
    _close(P.grad, P2.grad)
    _close(b.grad, b2.grad)
    fac.free()


# =====================================================================
# SparseFactorization: options, check, fallback, info
# =====================================================================

def test_factorization_takes_options_and_keeps_them_for_new_engines(afake):
    val, row, col, n = _matrix("general")
    A = SparseTensor(val, row, col, (n, n))
    fac = A.factorize(backend="cudss", options=CudssOptions(ir_n_steps=1))     # P4: the stand-in on the CPU
    assert fac.backend == "cudss" and _config_sets(afake) == {"IR_N_STEPS": 1}
    afake.solve_error = 1e-6                                     # refinement removes it
    b = _rhs(n, f64)
    x = fac.solve(b, check_residual=1e-12)
    assert afake.refined == 1 and fac.info()["relative_residual"] < 1e-13
    _close(x, torch.linalg.solve(_dense(val, row, col, n), b), 1e-12)
    y = fac.solve(b, adjoint=True, check_residual=1e-12)         # the A^H twin has the setting too
    assert afake.refined == 2 and afake.count("config_set") == 2
    _close(y, torch.linalg.solve(_dense(val, row, col, n).t(), b), 1e-12)
    # the out-of-memory rebuild of a refactor keeps the configuration
    afake.raise_on["FACTORIZATION"] = [RuntimeError("cuDSSError: ALLOC_FAILED (2)")]
    fac.refactor(val * 2.0)
    assert afake.count("config_set") == 3
    fac.free()
    with pytest.raises(TypeError):
        A.factorize(backend="cudss", options={"IR_N_STEPS": 1})


def test_factorization_falls_back_on_a_failed_check(afake):
    val, row, col, n = _matrix("general")
    b = _rhs(n, f64)
    ref = torch.linalg.solve(_dense(val, row, col, n), b)
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    info = fac.info()
    assert math.isnan(info["relative_residual"]) and info["fallbacks"] == 0
    afake.solve_error = 1e-6
    with pytest.raises(SolveAccuracyError) as err:
        fac.solve(b, check_residual=1e-8)
    assert err.value.backend == "cudss"
    assert fac.info()["relative_residual"] == err.value.relative_residual      # set although it raised
    with pytest.warns(SolveAccuracyWarning):
        fac.solve(b, check_residual=1e-8, on_failure="warn")
    with pytest.warns(SolverFallbackWarning) as rec:
        x = fac.solve(b, check_residual=1e-8, on_failure="fallback")
    assert repr(1e-8) in str(rec[0].message)
    _close(x, ref, 1e-12)
    info = fac.info()
    assert info["fallbacks"] == 1 and info["relative_residual"] < 1e-13       # the fallback's own check
    assert CUDSS_CACHE.stats()["fallbacks"] == 0 and not fac.freed
    fallback = fac._fallback
    solves = afake.count("execute", "SOLVE")
    with pytest.warns(SolverFallbackWarning):
        fac.solve(b, check_residual=1e-8, on_failure="fallback")
    assert afake.count("execute", "SOLVE") == solves + 1       # cuDSS is tried first every time
    assert fac._fallback is fallback and fac.info()["fallbacks"] == 2        # kept
    afake.solve_error = None
    fac.solve(b, check_residual=1e-8, on_failure="fallback")  # passes on cuDSS: no fallback
    assert fac.info()["fallbacks"] == 2
    fac.refactor(val * 2.0)
    assert fac._fallback is None and math.isnan(fac.info()["relative_residual"])
    assert fac.info()["fallbacks"] == 2                         # cumulative
    afake.solve_error = 1e-6
    with pytest.warns(SolverFallbackWarning):
        x2 = fac.solve(b, check_residual=1e-8, on_failure="fallback")
    _close(x2, torch.linalg.solve(_dense(val * 2.0, row, col, n), b), 1e-12)   # SciPy of the new values
    fac.free()
    assert fac._fallback is None


def test_factorization_cudss_error_propagates_and_frees_whatever_on_failure(afake):
    val, row, col, n = _matrix("general")
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    afake.raise_on["SOLVE"] = [RuntimeError("cuDSSError: EXECUTION_FAILED (7)")]
    with _record() as rec, pytest.raises(CudssError):
        fac.solve(_rhs(n, f64), check_residual=1e-8, on_failure="fallback")
    assert fac.freed and _count(rec, SolverFallbackWarning) == 0 and fac.info()["fallbacks"] == 0
    gc.collect()
    assert not afake.live


def test_factorization_adjoint_check_uses_the_adjoint(afake):
    n = 8
    val, row, col, _ = _matrix("general", n=n, dtype=c128)
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    b = _rhs(n, c128)
    y = fac.solve(b, adjoint=True, check_residual=1e-12)         # rho of A^H y = b
    A = _dense(val, row, col, n)
    assert float((b - A @ y).abs().max() / b.abs().max()) > 1e-3     # A y = b is far off
    afake.solve_error = 1e-6
    with pytest.raises(SolveAccuracyError) as err:
        fac.solve(b, adjoint=True, check_residual=1e-8)
    assert 0.9e-6 < err.value.relative_residual < 1.1e-6
    fac.free()


def test_factorization_check_shapes_and_mixed_dtypes(afake):
    n = 7
    val, row, col, _ = _matrix("general", n=n)
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    A = _dense(val, row, col, n)
    bc = _rhs(n, c128, K=2)
    X = fac.solve(bc, check_residual=1e-12)                      # real matrix, complex b
    _close(X, torch.linalg.solve(A.to(c128), bc), 1e-12)
    Bb = _rhs(n, f64, K=3).t().contiguous()                      # [3, n] batch
    fac.solve(Bb, batched=True, check_residual=1e-12)
    out = fac.solve(torch.zeros(n, 0, dtype=f64), check_residual=0.0)
    assert out.shape == (n, 0) and fac.info()["relative_residual"] == 0.0
    fac.free()


# =====================================================================
# SolveInfo, info=, NPIVOTS
# =====================================================================

def test_solve_info_reports_backend_method_fallback_residual_npivots(afake, system):
    val, row, col, n, b = system
    A = SparseTensor(val, row, col, (n, n))
    afake.npivots_value = 3
    x, info = torch_sla.solve(A, b, backend="cudss", method="lu", check_residual=1e-12, return_info=True)
    assert (info.backend, info.method, info.fallback, info.npivots) == ("cudss", "lu", False, 3)
    assert info.relative_residual < 1e-13
    x, info = torch_sla.solve(A, b, backend="cudss", method="lu", return_info=True)
    assert math.isnan(info.relative_residual) and info.npivots == 3
    afake.solve_error = 1e-6
    with pytest.warns(SolverFallbackWarning):
        x, info = torch_sla.solve(A, b, backend="cudss", method="lu", check_residual=1e-8,
                                  on_failure="fallback", return_info=True)
    assert (info.backend, info.method, info.fallback, info.npivots) == ("scipy", "lu", True, None)
    assert info.relative_residual < 1e-13
    s = torch_sla.SolveInfo()
    assert s.fallback is False and math.isnan(s.relative_residual) and s.npivots is None


def test_npivots_is_read_only_when_info_is_given(afake, system):
    val, row, col, n, b = system
    _cudss(val, row, col, n, b)                                  # the miss (PR 1 reads its own)
    reads = lambda: sum(1 for e in afake.log if e[:2] == ("data_get", "NPIVOTS"))  # noqa: E731
    before = reads()
    _cudss(val, row, col, n, b, check_residual=1e-12)
    assert reads() == before
    info = {}
    _cudss(val, row, col, n, b, info=info)
    assert reads() == before + 1 and info["npivots"] == 0


def test_reset_stats_zeroes_counters_not_gauges(afake, system):
    val, row, col, n, b = system
    CUDSS_CACHE.set_limits(max_plans=5)
    afake.solve_error = 1e-6
    with pytest.warns(SolverFallbackWarning):
        _cudss(val, row, col, n, b, check_residual=1e-8, on_failure="fallback")
    s = CUDSS_CACHE.stats()
    assert s["fallbacks"] == 1 and s["plans"] == 1
    CUDSS_CACHE.reset_stats()
    s = CUDSS_CACHE.stats()
    assert s["fallbacks"] == 0 and s["solves"] == 0 and s["plans"] == 1 and s["max_plans"] == 5
    assert s["enabled"] is True and s["bytes"]["cpu"] > 0


# =====================================================================
# Validation before any work, types, scopes, other backends
# =====================================================================

@pytest.mark.parametrize("kw", [
    dict(check_residual=-1.0), dict(check_residual=float("nan")), dict(check_residual=float("inf")),
    dict(check_residual=True), dict(check_residual="1e-8"), dict(on_failure="Raise"),
    dict(on_failure="ignore"), dict(on_failure=None),
])
def test_bad_check_arguments_raise_before_any_work(afake, kw):
    val, row, col, n = _matrix("general")
    b = _rhs(n, f64)
    A = SparseTensor(val, row, col, (n, n))
    fac = A.factorize(backend="cudss")
    calls = len(afake.log)
    for call in (lambda: _cudss(val, row, col, n, b, **kw),
                 lambda: A.solve(b, backend="cudss", **kw),
                 lambda: A.solve_batch(val[None], b[None], backend="cudss", **kw),
                 lambda: torch_sla.solve(A, b, backend="cudss", **kw),
                 lambda: fac.solve(b, **kw)):
        with pytest.raises(ValueError):
            call()
    assert len(afake.log) == calls
    if "on_failure" not in kw or kw["on_failure"] is not None:
        with pytest.raises(ValueError):
            SolverConfig(**kw)
    fac.free()


@pytest.mark.parametrize("bad", [{"IR_N_STEPS": 1}, 1, "ir_n_steps=1", (("IR_N_STEPS", 1),)])
def test_options_of_another_type_are_a_type_error_on_every_backend(bad):
    val, row, col, n = _matrix("spd")
    b = _rhs(n, f64)
    A = SparseTensor(val, row, col, (n, n))
    for call in (lambda: spsolve(val, row, col, (n, n), b, cudss_options=bad),
                 lambda: spsolve(val, row, col, (n, n), b, backend="pytorch", method="cg", cudss_options=bad),
                 lambda: A.solve(b, cudss_options=bad),
                 lambda: A.solve_batch(val[None], b[None], cudss_options=bad),
                 lambda: torch_sla.solve(A, b, cudss_options=bad),
                 lambda: SolverConfig(cudss_options=bad),
                 lambda: A.factorize(options=bad),
                 lambda: torch_sla.spsolve_batch_same_layout(val[None], row, col, (n, n), b[None],
                                                             method="cg", cudss_options=bad),
                 lambda: torch_sla.spsolve_batch_different_layout([(val, row, col, (n, n))], [b],
                                                                  cudss_options=bad)):
        with pytest.raises(TypeError):
            call()


def test_other_backends_ignore_cudss_options_even_without_a_threading_library(monkeypatch):
    monkeypatch.delenv("CUDSS_THREADING_LIB", raising=False)
    o = CudssOptions(host_nthreads=8)              # its to_config() would raise
    val, row, col, n = _matrix("spd")
    b = _rhs(n, f64)
    ref = torch.linalg.solve(_dense(val, row, col, n), b)
    A = SparseTensor(val, row, col, (n, n))
    _close(spsolve(val, row, col, (n, n), b, backend="scipy", cudss_options=o), ref)
    _close(A.solve(b, cudss_options=o), ref)
    with SolverConfig(cudss_options=o):
        _close(torch_sla.solve(A, b), ref)
    with A.factorize(options=o) as fac:
        _close(fac.solve(b), ref)
    X = torch_sla.spsolve_batch_same_layout(val[None], row, col, (n, n), b[None], method="cg",
                                            cudss_options=o)
    _close(X[0], ref, 1e-5)                        # batched CG stops at its own tolerance


def test_solver_config_scopes_the_accuracy_controls(afake, system):
    val, row, col, n, b = system
    A = SparseTensor(val, row, col, (n, n))
    with SolverConfig(backend="cudss", method="lu", cudss_options=CudssOptions(reordering="amd")):
        torch_sla.solve(A, b)
    assert _config_sets(afake) == {"REORDERING_ALG": int(afake.ReorderingAlg.AMD)}
    afake.solve_error = 1e-6
    with SolverConfig(backend="cudss", method="lu", check_residual=1e-8, on_failure="warn"):
        with pytest.warns(SolveAccuracyWarning):
            torch_sla.solve(A, b)
        with SolverConfig(on_failure="raise"):                  # check_residual stays in force
            with pytest.raises(SolveAccuracyError):
                torch_sla.solve(A, b)
        with SolverConfig(on_failure="fallback"):
            with pytest.warns(SolverFallbackWarning):
                _close(torch_sla.solve(A, b), torch.linalg.solve(_dense(val, row, col, n), b), 1e-12)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            torch_sla.solve(A, b, check_residual=None)          # an explicit None switches it off
    assert SolverConfig(check_residual=1e-8).check_residual == 1e-8
    assert SolverConfig().on_failure is None and SolverConfig().cudss_options is None


# =====================================================================
# The SciPy backend (no stand-in)
# =====================================================================

def test_scipy_backend_check_raise_warn_and_fallback_as_raise():
    val, row, col, n = _matrix("general")
    b = _rhs(n, f64)
    info = {}
    x = spsolve(val, row, col, (n, n), b, backend="scipy", check_residual=1e-12, info=info)
    _close(x, torch.linalg.solve(_dense(val, row, col, n), b))
    assert info == {**info, "backend": "scipy", "method": "lu", "fallback": False, "npivots": None}
    assert info["relative_residual"] < 1e-13
    bn = b.clone()
    bn[2] = float("nan")
    with pytest.raises(SolveAccuracyError) as err:
        spsolve(val, row, col, (n, n), bn, backend="scipy", check_residual=1e-12)
    assert err.value.backend == "scipy" and math.isnan(err.value.relative_residual)
    with pytest.warns(SolveAccuracyWarning):
        spsolve(val, row, col, (n, n), bn, backend="scipy", check_residual=1e-12, on_failure="warn")
    with _record() as rec, pytest.raises(SolveAccuracyError):
        spsolve(val, row, col, (n, n), bn, backend="scipy", check_residual=1e-12, on_failure="fallback")
    assert _count(rec, SolverFallbackWarning) == 0


def test_scipy_factorization_check_and_fallback_as_raise():
    val, row, col, n = _matrix("general")
    b = _rhs(n, f64)
    with SparseTensor(val, row, col, (n, n)).factorize() as fac:
        assert fac.backend == "scipy"
        fac.solve(b, check_residual=1e-12)
        assert fac.info()["relative_residual"] < 1e-13 and fac.info()["fallbacks"] == 0
        y = fac.solve(b, adjoint=True, check_residual=1e-12)
        _close(y, torch.linalg.solve(_dense(val, row, col, n).t(), b))
        bn = b.clone()
        bn[0] = float("nan")
        with pytest.raises(SolveAccuracyError) as err:
            fac.solve(bn, check_residual=1e-12, on_failure="fallback")
        assert err.value.backend == "scipy" and math.isnan(fac.info()["relative_residual"])
        with pytest.warns(SolveAccuracyWarning):
            fac.solve(bn, check_residual=1e-12, on_failure="warn")


def test_an_iterative_backend_is_checked_too():
    val, row, col, n = _matrix("spd")
    b = _rhs(n, f64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(SolveAccuracyError) as err:
            spsolve(val, row, col, (n, n), b, backend="pytorch", method="cg", maxiter=1,
                    check_residual=1e-12, on_failure="fallback")
    assert err.value.backend == "pytorch" and err.value.relative_residual > 1e-12


def test_exports():
    for name in ("CudssOptions", "SolveAccuracyError", "SolveAccuracyWarning", "SolverFallbackWarning"):
        assert name in torch_sla.__all__ and hasattr(torch_sla, name)
    assert issubclass(SolveAccuracyError, RuntimeError)
    assert issubclass(SolveAccuracyWarning, UserWarning) and issubclass(SolverFallbackWarning, UserWarning)
    assert "fallbacks" in CUDSS_CACHE.stats()


# =====================================================================
# torch_sla.solve: validation first; distributed matrices
# =====================================================================

def test_solve_validates_the_accuracy_controls_before_any_coercion():
    calls = []

    def operator(x):                       # a matrix-free callable: probing it is work
        calls.append(1)
        return x

    b = torch.ones(3, dtype=f64)
    with pytest.raises(ValueError):
        torch_sla.solve(operator, b, shape=(3, 3), check_residual=-1.0)
    with pytest.raises(ValueError):
        torch_sla.solve(operator, b, shape=(3, 3), on_failure="ignore")
    with pytest.raises(TypeError):
        torch_sla.solve(operator, b, shape=(3, 3), cudss_options={"IR_N_STEPS": 1})
    assert calls == []


def test_solve_refuses_check_residual_on_a_distributed_matrix():
    from torch_sla import DSparseTensor
    D = object.__new__(DSparseTensor)
    D._spec = object()                     # what routes solve() to the distributed shard solver
    with pytest.raises(NotImplementedError, match="check_residual"):
        torch_sla.solve(D, torch.ones(3, dtype=f64), check_residual=1e-8)


# =====================================================================
# The residual of huge complex values
# =====================================================================

def test_relative_residual_of_complex_values_whose_modulus_overflows():
    """Finite components, overflowing modulus (|1e308 + 1e308j| > max double): neither a
    false pass with rho = 0 nor a false failure with NaN."""
    X = torch.zeros(1, 1, dtype=c128)
    B = torch.tensor([[1e308 + 1e308j]], dtype=c128)
    AX = B - 1e300                                      # r = 1e300: rho = 1e300 / |b| = 7.07e-9
    rho = accuracy.relative_residual(B, X, AX)
    assert abs(rho - 1e300 / (math.sqrt(2) * 1e308)) < 1e-15, rho
    assert not accuracy.passes(rho, 1e-10)
    B2 = torch.tensor([[1.5e308 + 1.5e308j]], dtype=c128)
    AX2 = torch.tensor([[0.1e308 + 0.1e308j]], dtype=c128)   # |r| = |1.4e308 (1 + 1j)| overflows too
    rho2 = accuracy.relative_residual(B2, X, AX2)
    assert abs(rho2 - 1.4 / 1.5) < 1e-12, rho2
    Bf = torch.tensor([[3e38 + 3e38j]], dtype=torch.complex64)  # |b| = 4.2e38 > float32 max
    rho3 = accuracy.relative_residual(Bf, X.to(torch.complex64), Bf - 1e34)
    assert 1e-6 < rho3 < 1e-4, rho3                      # 1e34 / 4.2e38 = 2.4e-5


# =====================================================================
# The fallback warns and counts once SciPy has solved
# =====================================================================

def test_a_singular_fallback_raises_without_a_warning_or_a_count(afake):
    val, row, col, n = _matrix("general", n=8)
    val = val.clone()
    val[(row == 3) | (col == 3)] = 0.0                  # an exactly singular matrix
    with _record() as rec, pytest.raises(RuntimeError, match="(?i)singular") as err:
        _cudss(val, row, col, n, _rhs(n, f64), check_residual=1e-8, on_failure="fallback")
    assert not isinstance(err.value, (SolveAccuracyError, CudssError))
    assert _count(rec, SolverFallbackWarning) == 0 and CUDSS_CACHE.stats()["fallbacks"] == 0


def test_a_failing_factorization_fallback_raises_without_a_warning_or_a_count(afake, monkeypatch):
    val, row, col, n = _matrix("general")
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    afake.solve_error = 1e-6

    def singular(*args, **kwargs):
        raise RuntimeError("Factor is exactly singular")

    monkeypatch.setattr(spla, "splu", singular)
    with _record() as rec, pytest.raises(RuntimeError, match="singular"):
        fac.solve(_rhs(n, f64), check_residual=1e-8, on_failure="fallback")
    assert _count(rec, SolverFallbackWarning) == 0 and fac.info()["fallbacks"] == 0
    assert fac._fallback is None and not fac.freed
    fac.free()


def test_missing_scipy_is_the_usual_runtime_error(afake, monkeypatch):
    val, row, col, n = _matrix("general")
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    afake.solve_error = 1e-6
    monkeypatch.setattr(torch_sla.linear_solve, "is_scipy_available", lambda: False)
    monkeypatch.setattr(torch_sla.factorization, "is_scipy_available", lambda: False)
    with _record() as rec:
        with pytest.raises(RuntimeError, match="pip install scipy"):
            _cudss(val, row, col, n, _rhs(n, f64), check_residual=1e-8, on_failure="fallback")
        with pytest.raises(RuntimeError, match="pip install scipy"):
            fac.solve(_rhs(n, f64), check_residual=1e-8, on_failure="fallback")
    assert _count(rec, SolverFallbackWarning) == 0
    assert CUDSS_CACHE.stats()["fallbacks"] == 0 and fac.info()["fallbacks"] == 0
    fac.free()


# =====================================================================
# SparseFactorization: generations, copies, threads
# =====================================================================

def test_the_fallback_copies_the_values(afake):
    val, row, col, n = _matrix("general")
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    afake.solve_error = 1e-6
    with pytest.warns(SolverFallbackWarning):
        fac.solve(_rhs(n, f64), check_residual=1e-8, on_failure="fallback")
    engine_values = fac._core.engine.cval.numpy()          # host tensors: .numpy() aliases
    assert not np.shares_memory(fac._fallback.A.data, engine_values)
    assert fac._fallback.generation == fac.generation
    fac.free()


def test_a_refactor_while_the_fallback_is_built_is_detected(afake, monkeypatch):
    val, row, col, n = _matrix("general")
    b = _rhs(n, f64)
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    afake.solve_error = 1e-6
    real_splu = spla.splu

    def racing_splu(A, *args, **kwargs):
        monkeypatch.setattr(spla, "splu", real_splu)
        fac.refactor(val * 2.0)                          # another thread, in effect
        return real_splu(A, *args, **kwargs)

    monkeypatch.setattr(spla, "splu", racing_splu)
    with _record() as rec, pytest.raises(RuntimeError, match="refactored"):
        fac.solve(b, check_residual=1e-8, on_failure="fallback")
    assert fac._fallback is None and _count(rec, SolverFallbackWarning) == 0
    fac.free()


def test_a_refactor_before_the_residual_is_detected(afake):
    val, row, col, n = _matrix("general")
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    core = fac._core
    original = core.residual

    def racing_residual(B, X, adjoint, generation):
        fac.refactor(val * 2.0)
        return original(B, X, adjoint, generation)

    core.residual = racing_residual
    with pytest.raises(RuntimeError, match="refactored"):
        fac.solve(_rhs(n, f64), check_residual=1e-8)
    fac.free()


def test_fallback_core_without_factors_or_pattern_raises_in_backward(afake):
    n = 8
    P = _params(n, f64).requires_grad_(True)
    val, row, col, _ = _matrix("general", n=n, P=P)
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    afake.solve_error = 1e-6
    with pytest.warns(SolverFallbackWarning):
        x = fac.solve(_rhs(n, f64), check_residual=1e-8, on_failure="fallback")
    fac._fallback.row = None                 # what a concurrent free() leaves after the check
    with pytest.raises(RuntimeError, match="freed"):
        x.sum().backward()
    with pytest.warns(SolverFallbackWarning):
        x = fac.solve(_rhs(n, f64), check_residual=1e-8, on_failure="fallback")
    fac._fallback.free()
    with pytest.raises(RuntimeError, match="released"):
        x.sum().backward()
    fac.free()


def test_the_checked_rows_are_built_once_and_released(afake):
    val, row, col, n = _matrix("general")
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    b = _rhs(n, f64)
    assert fac._core._csr_coo is None
    fac.solve(b, check_residual=1e-12)
    rows = fac._core._csr_coo
    assert rows is not None and rows[0].dtype == torch.int64 and rows[0].numel() == fac.info()["nnz"]
    fac.solve(b, check_residual=1e-12)
    assert fac._core._csr_coo is rows
    fac.refactor(val * 2.0)                                   # same pattern: kept
    assert fac._core._csr_coo is rows
    fac.free()
    assert fac._core._csr_coo is None


def test_solves_from_several_threads(afake):
    val, row, col, n = _matrix("general")
    fac = SparseTensor(val, row, col, (n, n)).factorize(backend="cudss")
    A = _dense(val, row, col, n)
    errors, results = [], []

    def work(seed):
        try:
            for k in range(5):
                b = _rhs(n, f64, seed=seed * 10 + k)
                x = fac.solve(b, check_residual=1e-12)
                results.append(float((x - torch.linalg.solve(A, b)).abs().max()))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(s,)) for s in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and len(results) == 20 and max(results) < 1e-12
    fac.free()


# =====================================================================
# The matrix-type hint: complex "hermitian" / "hpd" on the generic cuDSS solve
# =====================================================================

#: What ``info["method"]`` and the verbose line call the generic cuDSS solve of a
#: complex matrix typed "hermitian" / "hpd" (the method chosen automatically).
_HERMITIAN_NAMES = {"hermitian": "ldlh", "hpd": "cholesky"}


def _hermitian_system(matrix_type, n=10, P=None, K=None, device="cpu", kind=None):
    """A complex matrix of the class ``kind`` (default: the one ``matrix_type`` names;
    ``_matrix``: Hermitian, positive definite for "hpd") and a right-hand side."""
    val, row, col, n = _matrix(kind or matrix_type, n=n, dtype=c128, device=device, P=P)
    return val, row, col, n, _rhs(n, c128, K=K, device=device)


def _csr_types(fake):
    """The matrix types, by name, of the CSR matrices the stand-in was given."""
    return {fake.MatrixType(fake.objects[e[1]]["mtype"]).name
            for e in fake.log if e[0] == "matrix_create_csr"}


def _dense_gradients(P, b, w, kind, row, col, n):
    """The gradients of ``Re sum(w * A(P)^{-1} b)`` with respect to ``P`` and ``b`` by a
    dense solve, ``A(P)`` the matrix ``_matrix(kind, P=P)`` builds."""
    P2 = P.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    v2 = _matrix(kind, n=n, dtype=P.dtype, device=P.device, P=P2)[0]
    (torch.linalg.solve(_dense(v2, row, col, n), b2) * w).real.sum().backward()
    return P2.grad, b2.grad


def test_the_generic_cudss_solve_is_named_by_its_factorisation():
    """``info["method"]`` and the verbose line of the generic cuDSS solve (method still
    "auto") name the factorisation of the normalised matrix type, not "auto"."""
    from torch_sla.linear_solve import _cudss_factorisation
    cases = [(None, f64, "lu"), ("general", c128, "lu"), ("symmetric", f64, "ldlt"),
             ("symmetric", c128, "ldlt"), ("spd", f64, "cholesky"), ("spd", c128, "cholesky"),
             ("hermitian", f64, "ldlt"), ("hpd", f64, "cholesky"), ("hermitian", c128, "ldlh"),
             ("hpd", c128, "cholesky"), ("HPD", c128, "cholesky"), ("auto", c128, "auto")]
    for matrix_type, dtype, expected in cases:
        assert _cudss_factorisation(matrix_type, dtype) == expected, (matrix_type, dtype)


@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_hermitian_hint_takes_options_and_equal_options_share_the_plan(afake, matrix_type):
    """``SparseTensor.solve(matrix_type="hermitian" / "hpd")`` of complex values reaches
    cuDSS with that type; its ``cudss_options`` reach ``config_set``, equal options
    share the plan and the factors (also from ``torch_sla.solve``), other options get
    a plan of their own."""
    val, row, col, n, b = _hermitian_system(matrix_type)
    A = SparseTensor(val, row, col, (n, n))
    ref = torch.linalg.solve(_dense(val, row, col, n), b)
    kw = dict(backend="cudss", matrix_type=matrix_type)
    analyses = lambda: afake.count("execute", "ANALYSIS")  # noqa: E731
    _close(A.solve(b, cudss_options=CudssOptions(ir_n_steps=1, reordering="amd"), **kw), ref)
    assert _csr_types(afake) == {matrix_type.upper()}
    assert _config_sets(afake) == {"IR_N_STEPS": 1, "REORDERING_ALG": int(afake.ReorderingAlg.AMD)}
    _close(A.solve(b, cudss_options=CudssOptions(reordering="amd", ir_n_steps=1), **kw), ref)
    _close(torch_sla.solve(A, b, cudss_options=CudssOptions(ir_n_steps=1, reordering="amd"), **kw), ref)
    assert analyses() == 1 and afake.count("execute", "FACTORIZATION") == 1
    assert afake.count("config_set") == 2                       # nothing set again
    A.solve(b, cudss_options=CudssOptions(ir_n_steps=2), **kw)
    assert analyses() == 2
    A.solve(b, **kw)                                            # no options: a plan of its own ...
    A.solve(b, cudss_options=CudssOptions(), **kw)              # ... which CudssOptions() shares
    assert analyses() == 3 and CUDSS_CACHE.stats()["plans"] == 3
    assert _csr_types(afake) == {matrix_type.upper()}


@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_hermitian_hint_check_raise_warn_and_fallback(afake, matrix_type):
    """The residual check of the hinted solve: a pass, each ``on_failure``, the fallback
    after a failed check and after a CudssError (with or without a check), and one
    refinement step that makes the check pass on cuDSS."""
    val, row, col, n, b = _hermitian_system(matrix_type)
    A = SparseTensor(val, row, col, (n, n))
    ref = torch.linalg.solve(_dense(val, row, col, n), b)
    kw = dict(backend="cudss", matrix_type=matrix_type)
    _close(A.solve(b, check_residual=1e-12, **kw), ref)
    afake.solve_error = 1e-6
    with pytest.raises(SolveAccuracyError) as err:
        A.solve(b, check_residual=1e-8, **kw)
    assert err.value.backend == "cudss" and 0.9e-6 < err.value.relative_residual < 1.1e-6
    with pytest.warns(SolveAccuracyWarning) as rec:
        x = A.solve(b, check_residual=1e-8, on_failure="warn", **kw)
    assert rec[0].message.backend == "cudss"
    _close(x, ref * (1 + 1e-6))                                  # cuDSS's result, returned
    with _record() as rec:
        x = A.solve(b, check_residual=1e-8, on_failure="fallback", **kw)
    assert _count(rec, SolverFallbackWarning) == 1 and CUDSS_CACHE.stats()["fallbacks"] == 1
    _close(x, ref)
    afake.solve_error = None
    afake.forced_info = 3                                        # CudssFactorizationError
    CUDSS_CACHE.clear()
    for check in (None, 1e-8):
        with pytest.warns(SolverFallbackWarning, match="INFO = 3"):
            x = A.solve(b, check_residual=check, on_failure="fallback", **kw)
        _close(x, ref)
    assert CUDSS_CACHE.stats()["fallbacks"] == 3
    afake.forced_info = None
    afake.solve_error = 1e-6
    x = A.solve(b, check_residual=1e-8, on_failure="fallback", cudss_options=CudssOptions(ir_n_steps=1),
                **kw)
    _close(x, ref)
    assert afake.refined == 1 and CUDSS_CACHE.stats()["fallbacks"] == 3


@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_hermitian_hint_gradients_after_a_fallback(afake, matrix_type):
    n = 9
    P = _params(n, c128).requires_grad_(True)
    val, row, col, _, b = _hermitian_system(matrix_type, n=n, P=P, K=2)
    b = b.requires_grad_(True)
    w = _rhs(n, c128, K=2, seed=5)
    afake.solve_error = 1e-6
    with pytest.warns(SolverFallbackWarning):
        x = SparseTensor(val, row, col, (n, n)).solve(b, backend="cudss", matrix_type=matrix_type,
                                                      check_residual=1e-10, on_failure="fallback")
    solves = afake.count("execute", "SOLVE")
    (x * w).real.sum().backward()
    assert afake.count("execute", "SOLVE") == solves              # the backward pass ran on SciPy
    gP, gb = _dense_gradients(P, b, w, matrix_type, row, col, n)
    _close(P.grad, gP)
    _close(b.grad, gb)


@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_hermitian_hint_backward_uses_the_forward_factors(afake, matrix_type):
    """``A^H = A``: the adjoint solve runs on the forward plan and factors, with its
    options (one handle, one analysis, one factorization, two SOLVEs on them)."""
    n = 9
    P = _params(n, c128).requires_grad_(True)
    val, row, col, _, b = _hermitian_system(matrix_type, n=n, P=P, K=2)
    b = b.requires_grad_(True)
    w = _rhs(n, c128, K=2, seed=5)
    x = SparseTensor(val, row, col, (n, n)).solve(b, backend="cudss", matrix_type=matrix_type,
                                                  cudss_options=CudssOptions(ir_n_steps=1))
    (x * w).real.sum().backward()
    solves = [e[2:] for e in afake.log if e[:2] == ("execute", "SOLVE")]
    assert afake.count("create") == 1 and len(solves) == 2 and solves[0] == solves[1]
    assert afake.count("execute", "ANALYSIS") == 1 and afake.count("execute", "FACTORIZATION") == 1
    assert _config_sets(afake) == {"IR_N_STEPS": 1} and afake.count("config_set") == 1
    gP, gb = _dense_gradients(P, b, w, matrix_type, row, col, n)
    _close(P.grad, gP)
    _close(b.grad, gb)


@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_hermitian_hint_info_and_verbose_name_the_factorisation(afake, capsys, matrix_type):
    """``info=``, ``SolveInfo`` and the verbose line name the factorisation that ran
    ("ldlh" / "cholesky"); a named method is named as given; after a fallback,
    SciPy's "lu"."""
    name = _HERMITIAN_NAMES[matrix_type]
    val, row, col, n, b = _hermitian_system(matrix_type)
    A = SparseTensor(val, row, col, (n, n))
    afake.npivots_value = 2
    info = {}
    spsolve(val, row, col, (n, n), b, backend="cudss", matrix_type=matrix_type, check_residual=1e-12,
            info=info)
    assert (info["backend"], info["method"], info["fallback"], info["npivots"]) == ("cudss", name, False, 2)
    assert info["relative_residual"] < 1e-13
    _, si = torch_sla.solve(A, b, backend="cudss", matrix_type=matrix_type, return_info=True)
    assert (si.backend, si.method, si.fallback, si.npivots) == ("cudss", name, False, 2)
    assert math.isnan(si.relative_residual)
    A.solve(b, backend="cudss", matrix_type=matrix_type, verbose=True)
    torch_sla.solve(A, b, backend="cudss", matrix_type=matrix_type, verbose=True)
    out = capsys.readouterr().out
    assert out.count(f"matrix_type={matrix_type}, backend=cudss, method={name}") == 2, out
    assert "method=auto" not in out
    info = {}
    spsolve(val, row, col, (n, n), b, backend="cudss", method="lu", matrix_type=matrix_type, info=info)
    assert info["method"] == "lu"
    afake.solve_error = 1e-6
    with pytest.warns(SolverFallbackWarning):
        _, si = torch_sla.solve(A, b, backend="cudss", matrix_type=matrix_type, check_residual=1e-8,
                                on_failure="fallback", return_info=True)
    assert (si.backend, si.method, si.fallback, si.npivots) == ("scipy", "lu", True, None)
    assert si.relative_residual < 1e-13


@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_hermitian_hint_solve_batch(afake, matrix_type):
    """``solve_batch(matrix_type=...)``: one plan of that type with the options for the
    batch, each system checked on its own and only the failing one falling back; a
    batched ``SparseTensor`` the same."""
    val, row, col, n, _ = _hermitian_system(matrix_type)
    vals = torch.stack([val * (1 + 0.1 * i) for i in range(3)])
    B = torch.stack([_rhs(n, c128, seed=i) for i in range(3)])
    refs = [torch.linalg.solve(_dense(vals[i], row, col, n), B[i]) for i in range(3)]
    A = SparseTensor(val, row, col, (n, n))
    kw = dict(backend="cudss", matrix_type=matrix_type)
    X = A.solve_batch(vals, B, cudss_options=CudssOptions(ir_n_steps=1), check_residual=1e-12, **kw)
    for i in range(3):
        _close(X[i], refs[i])
    assert _csr_types(afake) == {matrix_type.upper()} and _config_sets(afake) == {"IR_N_STEPS": 1}
    assert afake.count("execute", "ANALYSIS") == 1 and afake.count("execute", "FACTORIZATION") == 3
    afake.solve_errors = [None, 1e-6, None]
    with _record() as rec:
        X = A.solve_batch(vals, B, check_residual=1e-8, on_failure="fallback", **kw)
    assert _count(rec, SolverFallbackWarning) == 1 and CUDSS_CACHE.stats()["fallbacks"] == 1
    for i in range(3):
        _close(X[i], refs[i])
    afake.solve_errors = [None, None, 1e-6]
    with pytest.raises(SolveAccuracyError):
        SparseTensor(vals, row, col, (3, n, n)).solve(B, check_residual=1e-8, **kw)
    assert _csr_types(afake) == {matrix_type.upper()}


@pytest.mark.parametrize("dtype,matrix_type", [(f64, "general"), (f64, "symmetric"), (f64, "spd"),
                                               (f64, "hpd"), (c128, "hermitian"), (c128, "hpd")])
def test_scipy_backend_takes_a_matrix_type_with_a_check(dtype, matrix_type):
    """``matrix_type`` with ``check_residual`` on the SciPy backend (CPU, no stand-in):
    SuperLU whatever the type; the check reported, raised, warned, per system in a
    batch; "fallback" is cuDSS's and raises here."""
    kind = matrix_type if dtype.is_complex else {"hpd": "spd"}.get(matrix_type, matrix_type)
    val, row, col, n = _matrix(kind, dtype=dtype)
    b = _rhs(n, dtype)
    A = SparseTensor(val, row, col, (n, n))
    ref = torch.linalg.solve(_dense(val, row, col, n), b)
    kw = dict(backend="scipy", matrix_type=matrix_type, check_residual=1e-10)
    _close(A.solve(b, **kw), ref)
    info = {}
    _close(spsolve(val, row, col, (n, n), b, info=info, **kw), ref)
    assert (info["backend"], info["method"], info["fallback"], info["npivots"]) == ("scipy", "lu", False, None)
    assert info["relative_residual"] < 1e-10
    _, si = torch_sla.solve(A, b, return_info=True, **kw)
    assert (si.backend, si.method, si.fallback) == ("scipy", "lu", False) and si.relative_residual < 1e-10
    vals = torch.stack([val, 2.0 * val])
    X = A.solve_batch(vals, torch.stack([b, b]), **kw)
    _close(X[0], ref)
    _close(X[1], ref / 2)
    bn = b.clone()
    bn[2] = float("nan")
    with pytest.raises(SolveAccuracyError) as err:
        A.solve(bn, **kw)
    assert err.value.backend == "scipy" and math.isnan(err.value.relative_residual)
    with _record() as rec:
        X = A.solve_batch(vals, torch.stack([b, bn]), on_failure="warn", **kw)
    assert _count(rec, SolveAccuracyWarning) == 1
    _close(X[0], ref)
    with _record() as rec, pytest.raises(SolveAccuracyError):
        A.solve(bn, on_failure="fallback", **kw)
    assert _count(rec, SolverFallbackWarning) == 0


# =====================================================================
# CUDA with cuDSS
# =====================================================================

needs_cudss = pytest.mark.skipif(not (torch.cuda.is_available() and is_cudss_available()),
                                 reason="needs CUDA and cuDSS (nvmath-python)")


def _threading_library():
    """cuDSS's GNU OpenMP threading layer that belongs to the libcudss in use:
    ``$CUDSS_THREADING_LIB``, else ``libcudss_mtlayer_gomp.so*`` next to the libcudss
    this process has loaded (read from /proc/self/maps); None if absent."""
    path = os.environ.get("CUDSS_THREADING_LIB")
    if path and os.path.exists(path):
        return path
    cudss = nvmath_backend._load_cudss()[0]
    cudss.destroy(cudss.create())                 # libcudss is loaded from here on
    try:
        with open("/proc/self/maps") as maps:
            loaded = sorted({line.split()[-1] for line in maps if "libcudss.so" in line})
    except OSError:
        return None
    for lib in loaded:
        hits = sorted(glob.glob(os.path.join(os.path.dirname(lib), "libcudss_mtlayer_gomp.so*")))
        if hits:
            return hits[0]
    return None


def saddle_point(m=30, eps=1e-8, device="cuda"):
    """A symmetric indefinite saddle-point system: the 5-point Laplacian of an
    ``m x m`` grid (Dirichlet) and one multiplier per 2 x 2 block of grid nodes
    (a row of ones over its four nodes) with ``-eps`` on the multipliers'
    diagonal; ``n = m^2 + (m/2)^2`` (1125 for ``m = 30``)."""
    idx = torch.arange(m * m).reshape(m, m)
    rows, cols, vals = [idx.flatten()], [idx.flatten()], [torch.full((m * m,), 4.0, dtype=f64)]
    for a, c in ((idx[:-1, :], idx[1:, :]), (idx[:, :-1], idx[:, 1:])):
        a, c = a.flatten(), c.flatten()
        rows += [a, c]
        cols += [c, a]
        vals += [torch.full((a.numel(),), -1.0, dtype=f64)] * 2
    k = m // 2
    blk = torch.arange(k * k)
    bi, bj = blk // k, blk % k
    nodes = torch.stack([idx[2 * bi, 2 * bj], idx[2 * bi + 1, 2 * bj], idx[2 * bi, 2 * bj + 1],
                         idx[2 * bi + 1, 2 * bj + 1]], 1).flatten()
    mult = (m * m + blk)[:, None].expand(-1, 4).flatten()
    rows += [mult, nodes, m * m + blk]
    cols += [nodes, mult, m * m + blk]
    vals += [torch.ones(mult.numel(), dtype=f64)] * 2 + [torch.full((k * k,), -eps, dtype=f64)]
    n = m * m + k * k
    return (torch.cat(vals).to(device), torch.cat(rows).to(device), torch.cat(cols).to(device), n)


def _residual(val, row, col, b, x):
    return accuracy.coo_relative_residual(row, col, val, accuracy.as_rows(b), accuracy.as_rows(x))


@pytest.fixture
def real_cache():
    saved = (CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans, CUDSS_CACHE.max_bytes)
    CUDSS_CACHE.clear()
    CUDSS_CACHE.enabled = True
    CUDSS_CACHE.reset_stats()
    yield CUDSS_CACHE
    CUDSS_CACHE.clear()
    CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans = saved[0], saved[1]
    CUDSS_CACHE.max_bytes = saved[2]


def _scipy_solution(val, row, col, n, b):
    A = sp.coo_matrix((val.cpu().numpy(), (row.cpu().numpy(), col.cpu().numpy())), shape=(n, n)).tocsc()
    return torch.from_numpy(spla.splu(A).solve(b.cpu().numpy()))


@needs_cudss
def test_cuda_one_refinement_step_repairs_a_poor_default_residual(real_cache):
    val, row, col, n = saddle_point()
    g = torch.Generator().manual_seed(0)
    b = torch.randn(n, generator=g, dtype=f64).cuda()
    x0 = spsolve(val, row, col, (n, n), b, backend="cudss", method="ldlt")
    x1 = spsolve(val, row, col, (n, n), b, backend="cudss", method="ldlt",
                 cudss_options=CudssOptions(ir_n_steps=1))
    r0, r1 = _residual(val, row, col, b, x0), _residual(val, row, col, b, x1)
    rs = _residual(val, row, col, b, _scipy_solution(val, row, col, n, b).cuda())
    print(f"[fact] saddle point n={n}: default {r0:.2e}, ir_n_steps=1 {r1:.2e}, SciPy {rs:.2e}")
    tol = 1e-11
    assert r1 < 1e-13 and rs < 1e-12 and r0 > tol          # measured: 1e-7, 3e-15, 1.8e-14
    with pytest.raises(SolveAccuracyError):
        spsolve(val, row, col, (n, n), b, backend="cudss", method="ldlt", check_residual=tol)
    info = {}
    spsolve(val, row, col, (n, n), b, backend="cudss", method="ldlt", check_residual=tol,
            cudss_options=CudssOptions(ir_n_steps=1), info=info)
    assert info["relative_residual"] < tol and info["backend"] == "cudss" and info["npivots"] is not None
    # the same through a factorization
    with SparseTensor(val, row, col, (n, n)).factorize("symmetric", options=CudssOptions(ir_n_steps=1)) as fac:
        fac.solve(b, check_residual=tol)


@needs_cudss
def test_cuda_fallback_gives_the_scipy_answer(real_cache):
    val, row, col, n = saddle_point()
    g = torch.Generator().manual_seed(0)
    b = torch.randn(n, generator=g, dtype=f64).cuda()
    info = {}
    with _record() as rec:
        x = spsolve(val, row, col, (n, n), b, backend="cudss", method="ldlt", check_residual=1e-11,
                    on_failure="fallback", info=info)
    assert [w.category for w in rec] == [SolverFallbackWarning]
    assert x.device == b.device and info["fallback"] is True and info["relative_residual"] < 1e-11
    ref = _scipy_solution(val, row, col, n, b)
    assert float((x.cpu() - ref).abs().max() / ref.abs().max()) < 1e-12
    assert real_cache.stats()["fallbacks"] == 1
    with SparseTensor(val, row, col, (n, n)).factorize("symmetric") as fac:
        with pytest.warns(SolverFallbackWarning):
            y = fac.solve(b, check_residual=1e-11, on_failure="fallback")
        assert fac.info()["fallbacks"] == 1 and fac.info()["relative_residual"] < 1e-11
        assert float((y.cpu() - ref).abs().max() / ref.abs().max()) < 1e-10


@needs_cudss
@pytest.mark.parametrize("threads", [1, 4, 16])
def test_cuda_host_threads_with_the_threading_layer(real_cache, threads):
    lib = _threading_library()
    if lib is None:
        pytest.skip("cuDSS's threading layer (libcudss_mtlayer_gomp) is not installed")
    print(f"[fact] threading layer {lib}")
    val, row, col, n = base._laplacian(16)
    b = torch.ones(n, dtype=f64, device="cuda")
    o = CudssOptions(host_nthreads=threads, threading_lib=lib)
    x = spsolve(val, row, col, (n, n), b, backend="cudss", method="cholesky", cudss_options=o)
    assert _residual(val, row, col, b, x) < 1e-12
    with SparseTensor(val, row, col, (n, n)).factorize("spd", options=o) as fac:
        assert _residual(val, row, col, b, fac.solve(b)) < 1e-12


@needs_cudss
def test_cuda_amd_reordering_and_named_options(real_cache):
    """The settings section 9.2 of the design measured on LDL^T (job 4088697)."""
    val, row, col, n = base._laplacian(12)
    b = torch.ones(n, dtype=f64, device="cuda")
    for o in (CudssOptions(reordering="amd"), CudssOptions(pivot_type="none"),
              CudssOptions(matching="max_diag_product", pivot_threshold=0.1, pivot_epsilon=1e-13)):
        x = spsolve(val, row, col, (n, n), b, backend="cudss", method="ldlt", cudss_options=o)
        assert _residual(val, row, col, b, x) < 1e-12, o


@needs_cudss
@pytest.mark.parametrize("pivot", ["bunch_kaufman", "col"])
def test_cuda_refused_pivoting_is_a_cudss_error_and_can_fall_back(real_cache, pivot):
    """Measured (job 4091300): cuDSS refuses ``bunch_kaufman`` at ``config_set`` and the
    global ``col`` pivoting at ANALYSIS for a symmetric matrix, with NOT_SUPPORTED."""
    val, row, col, n = base._laplacian(10)
    b = torch.ones(n, dtype=f64, device="cuda")
    o = CudssOptions(pivot_type=pivot)
    with pytest.raises(CudssError, match="NOT_SUPPORTED"):
        spsolve(val, row, col, (n, n), b, backend="cudss", method="ldlt", cudss_options=o)
    with pytest.warns(SolverFallbackWarning, match="NOT_SUPPORTED"):
        x = spsolve(val, row, col, (n, n), b, backend="cudss", method="ldlt", cudss_options=o,
                    on_failure="fallback")
    assert _residual(val, row, col, b, x) < 1e-12


@needs_cudss
def test_cuda_defaults_warn_nothing_and_info_reads_npivots(real_cache):
    val, row, col, n = base._laplacian(10)
    b = torch.ones(n, dtype=f64, device="cuda")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spsolve(val, row, col, (n, n), b, backend="cudss", method="cholesky")
    info = {}
    spsolve(val, row, col, (n, n), b, backend="cudss", method="ldlt", info=info)
    assert info["npivots"] == 0 and info["backend"] == "cudss" and info["method"] == "ldlt"


@needs_cudss
def test_cuda_every_option_name_exists_in_the_binding():
    """Every ConfigParam and enum member name CudssOptions can produce exists in
    nvmath.bindings.cudss; the enum-valued parameters take integers, the two float
    fields floats, the integer fields integers."""
    import nvmath.bindings.cudss as cudss
    from torch_sla.backends.cudss_options import _FIELDS, ENUM_PARAMS
    floats = {"PIVOT_THRESHOLD", "PIVOT_EPSILON"}
    for field, param in _FIELDS:
        member = getattr(cudss.ConfigParam, param, None)
        assert member is not None, param
        dtype = np.dtype(cudss.get_config_param_dtype(member))
        assert np.issubdtype(dtype, np.floating if param in floats else np.integer), (param, dtype)
    for param, (enum_name, members) in ENUM_PARAMS.items():
        enum_cls = getattr(cudss, enum_name, None)
        assert enum_cls is not None, enum_name
        for option, member_name in members.items():
            assert hasattr(enum_cls, member_name), (enum_name, member_name, option)


def _zero_row_and_column(m=6, k=7):
    """A 7-point Laplacian with row and column ``k`` stored as zeros (exactly singular)."""
    val, row, col, n = base._laplacian(m)
    val = val.clone()
    val[(row == k) | (col == k)] = 0.0
    return val, row, col, n


@needs_cudss
@pytest.mark.parametrize("mtype", ["general", "symmetric"])
def test_cuda_npivots_is_kept_across_solves(real_cache, mtype):
    """Claim the code relies on: NPIVOTS read after a SOLVE is the count of the last
    factorization, also on a value hit that runs no factorization (section 2.1: a zero
    row and column gives NPIVOTS = 1)."""
    val, row, col, n = _zero_row_and_column()
    b = torch.ones(n, dtype=f64, device="cuda")
    eng = CudssEngine.from_coo(val, row, col, (n, n), mtype)
    eng.factorize()
    v0 = eng.npivots()                       # right after the factorization
    eng.free()
    first, hit = {}, {}
    nvmath_solve(val, row, col, (n, n), b, mtype, info=first)
    factorizations = real_cache.stats()["factorizations"]
    nvmath_solve(val, row, col, (n, n), b, mtype, info=hit)
    assert real_cache.stats()["factorizations"] == factorizations      # a value hit
    print(f"[fact] NPIVOTS ({mtype}, zero row and column): after FACTORIZATION {v0}, after the "
          f"first SOLVE {first['npivots']}, after a value hit {hit['npivots']}")
    assert v0 == first["npivots"] == hit["npivots"] == 1


@needs_cudss
def test_cuda_threading_variable_alone_changes_nothing():
    """Claim: with CUDSS_THREADING_LIB pointing at no file and no option given, cuDSS
    solves (it does not read the variable by itself). Run in a fresh process, so that
    cuDSS is loaded with the variable set."""
    code = ("import torch, torch_sla\n"
            "n = 64\n"
            "i = torch.arange(n, device='cuda')\n"
            "A = torch_sla.SparseTensor(torch.full((n,), 2.0, dtype=torch.float64, device='cuda'),"
            " i, i, (n, n))\n"
            "x = A.solve(torch.ones(n, dtype=torch.float64, device='cuda'), backend='cudss',"
            " method='lu')\n"
            "print('SOLVED', float((x - 0.5).abs().max()))\n")
    env = dict(os.environ, CUDSS_THREADING_LIB="/nonexistent/libcudss_mtlayer_gomp.so.1")
    root = os.path.dirname(os.path.dirname(_HERE))
    proc = subprocess.run([sys.executable, "-c", code], env=env, cwd=root, capture_output=True,
                          text=True, timeout=900)
    print(f"[fact] CUDSS_THREADING_LIB=/nonexistent, no option: exit {proc.returncode}, "
          f"{proc.stdout.strip()[-200:]!r}, stderr {proc.stderr.strip()[-300:]!r}")
    assert proc.returncode == 0
    solved = [line for line in proc.stdout.splitlines() if line.startswith("SOLVED ")]
    assert solved and float(solved[-1].split()[1]) < 1e-12


class _HandleSpy:
    """The real binding, with the handles it created and destroyed recorded."""

    def __init__(self, real):
        self._real = real
        self.created, self.destroyed = [], []

    def __getattr__(self, name):
        return getattr(self._real, name)

    def create(self):
        handle = self._real.create()
        self.created.append(handle)
        return handle

    def destroy(self, handle):
        self.destroyed.append(handle)
        return self._real.destroy(handle)


@needs_cudss
def test_cuda_missing_threading_library_is_a_cudss_error(real_cache, monkeypatch):
    """Claim: a threading-layer path that does not exist, with host_nthreads set, makes
    cuDSS fail; the engine reports CudssError and leaves no live handle."""
    real, mtypes = nvmath_backend._load_cudss()
    spy = _HandleSpy(real)
    monkeypatch.setattr(nvmath_backend, "_cudss", (spy, mtypes))
    val, row, col, n = base._laplacian(6)
    b = torch.ones(n, dtype=f64, device="cuda")
    o = CudssOptions(host_nthreads=4, threading_lib="/nonexistent/libcudss_mtlayer_gomp.so.1")
    with pytest.raises(CudssError) as err:
        spsolve(val, row, col, (n, n), b, backend="cudss", method="cholesky", cudss_options=o)
    print(f"[fact] missing threading layer: CudssError in phase {err.value.phase}: {err.value}")
    gc.collect()
    assert spy.created and sorted(spy.created) == sorted(spy.destroyed)
    real_cache.clear()


@needs_cudss
def test_cuda_residual_product_under_deterministic_algorithms(real_cache):
    """What PyTorch does with the residual product (index_add_ on CUDA) under
    torch.use_deterministic_algorithms(True): it either refuses with a RuntimeError
    about determinism, or computes the same residual; the log records which."""
    val, row, col, n = base._laplacian(8)
    b = torch.ones(n, dtype=f64, device="cuda")
    x = spsolve(val, row, col, (n, n), b, backend="cudss", method="cholesky")
    B, X = accuracy.as_rows(b), accuracy.as_rows(x)
    expected = accuracy.coo_relative_residual(row, col, val, B, X)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        try:
            got = accuracy.coo_relative_residual(row, col, val, B, X)
            outcome = f"computed {got:.3e} (without the flag {expected:.3e})"
            assert abs(got - expected) <= 1e-12 + 1e-6 * expected
        except RuntimeError as exc:
            outcome = f"refused: {exc}"
            assert "determinis" in str(exc)
    finally:
        torch.use_deterministic_algorithms(previous)
    print(f"[fact] index_add_ on CUDA under use_deterministic_algorithms(True): {outcome}")


# ---------------------------------------------------------------------
# The matrix-type hint on CUDA: complex "hermitian" / "hpd" (an HPD matrix for
# both types, so that every residual is at rounding level)
# ---------------------------------------------------------------------

class _ConfigSpy(_HandleSpy):
    """The real binding, with the matrix type of every CSR matrix it created and every
    configuration value it was given recorded."""

    def __init__(self, real):
        super().__init__(real)
        self.mtypes, self.settings = [], []

    def matrix_create_csr(self, *args):
        desc = self._real.matrix_create_csr(*args)
        self.mtypes.append(int(args[-3]))                  # (..., value_type, mtype, mview, base)
        return desc

    def config_set(self, config, param, ptr, nbytes):
        member = self._real.ConfigParam(int(param))
        dtype = np.dtype(self._real.get_config_param_dtype(member))
        self.settings.append((member.name, base._read(ptr, 1, dtype)[0].item()))
        return self._real.config_set(config, param, ptr, nbytes)


@needs_cudss
@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_cuda_hermitian_hint_takes_options_and_equal_options_share_the_plan(real_cache, monkeypatch,
                                                                            matrix_type):
    real, mtypes = nvmath_backend._load_cudss()
    assert hasattr(real.MatrixType, matrix_type.upper())     # the binding has the type itself
    spy = _ConfigSpy(real)
    monkeypatch.setattr(nvmath_backend, "_cudss", (spy, mtypes))
    val, row, col, n, b = _hermitian_system(matrix_type, n=30, device="cuda", kind="hpd")
    A = SparseTensor(val, row, col, (n, n))
    ref = torch.linalg.solve(_dense(val, row, col, n), b)
    kw = dict(backend="cudss", matrix_type=matrix_type)
    _close(A.solve(b, cudss_options=CudssOptions(ir_n_steps=1, reordering="amd"), **kw), ref, 1e-9)
    assert spy.mtypes == [int(getattr(real.MatrixType, matrix_type.upper()))]
    assert sorted(spy.settings) == [("IR_N_STEPS", 1), ("REORDERING_ALG", int(real.ReorderingAlg.AMD))]
    _close(A.solve(b, cudss_options=CudssOptions(reordering="amd", ir_n_steps=1), **kw), ref, 1e-9)
    s = real_cache.stats()
    assert (s["analyses"], s["factorizations"], s["value_hits"], s["plans"]) == (1, 1, 1, 1)
    assert len(spy.settings) == 2 and len(spy.mtypes) == 1
    A.solve(b, cudss_options=CudssOptions(ir_n_steps=2), **kw)
    assert real_cache.stats()["analyses"] == 2 and spy.settings[-1] == ("IR_N_STEPS", 2)
    real_cache.clear()


@needs_cudss
@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_cuda_hermitian_hint_check_and_a_differentiable_fallback(real_cache, matrix_type):
    n = 30
    P = _params(n, c128, device="cuda").requires_grad_(True)
    val, row, col, _, b = _hermitian_system(matrix_type, n=n, P=P, K=2, device="cuda", kind="hpd")
    b = b.requires_grad_(True)
    w = _rhs(n, c128, K=2, seed=5, device="cuda")
    A = SparseTensor(val, row, col, (n, n))
    kw = dict(backend="cudss", matrix_type=matrix_type)
    with _record() as rec:
        A.solve(b, check_residual=1e-10, **kw)
    assert _count(rec, SolveAccuracyWarning) == 0 and _count(rec, SolverFallbackWarning) == 0
    with pytest.raises(SolveAccuracyError) as err:
        A.solve(b, check_residual=0.0, **kw)                      # rounding: rho > 0
    assert err.value.backend == "cudss" and 0.0 < err.value.relative_residual < 1e-10
    with pytest.warns(SolveAccuracyWarning):
        A.solve(b, check_residual=0.0, on_failure="warn", **kw)
    # cuDSS refuses bunch_kaufman at config_set (job 4091300): a CudssError, SciPy's answer
    with pytest.warns(SolverFallbackWarning, match="NOT_SUPPORTED"):
        x = A.solve(b, check_residual=1e-10, on_failure="fallback",
                    cudss_options=CudssOptions(pivot_type="bunch_kaufman"), **kw)
    assert x.device == b.device and real_cache.stats()["fallbacks"] == 1
    (x * w).real.sum().backward()
    gP, gb = _dense_gradients(P, b, w, "hpd", row, col, n)
    _close(P.grad, gP, 1e-9)
    _close(b.grad, gb, 1e-9)


@needs_cudss
@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_cuda_hermitian_hint_backward_uses_the_forward_factors(real_cache, monkeypatch, matrix_type):
    real, mtypes = nvmath_backend._load_cudss()
    spy = _HandleSpy(real)
    monkeypatch.setattr(nvmath_backend, "_cudss", (spy, mtypes))
    n = 30
    P = _params(n, c128, device="cuda").requires_grad_(True)
    val, row, col, _, b = _hermitian_system(matrix_type, n=n, P=P, K=2, device="cuda", kind="hpd")
    b = b.requires_grad_(True)
    w = _rhs(n, c128, K=2, seed=5, device="cuda")
    x = SparseTensor(val, row, col, (n, n)).solve(b, backend="cudss", matrix_type=matrix_type,
                                                  cudss_options=CudssOptions(ir_n_steps=1))
    (x * w).real.sum().backward()
    s = real_cache.stats()
    assert (s["analyses"], s["factorizations"], s["solves"], s["plans"]) == (1, 1, 2, 1)
    assert len(spy.created) == 1                               # no plan of A^H
    gP, gb = _dense_gradients(P, b, w, "hpd", row, col, n)
    _close(P.grad, gP, 1e-9)
    _close(b.grad, gb, 1e-9)
    real_cache.clear()


@needs_cudss
@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_cuda_hermitian_hint_info_and_verbose_name_the_factorisation(real_cache, capsys, matrix_type):
    name = _HERMITIAN_NAMES[matrix_type]
    val, row, col, n, b = _hermitian_system(matrix_type, n=30, device="cuda", kind="hpd")
    A = SparseTensor(val, row, col, (n, n))
    info = {}
    spsolve(val, row, col, (n, n), b, backend="cudss", matrix_type=matrix_type, check_residual=1e-10,
            info=info)
    assert (info["backend"], info["method"], info["fallback"]) == ("cudss", name, False)
    assert info["relative_residual"] < 1e-10 and info["npivots"] is not None and info["npivots"] >= 0
    _, si = torch_sla.solve(A, b, backend="cudss", matrix_type=matrix_type, return_info=True)
    assert (si.backend, si.method, si.fallback, si.npivots) == ("cudss", name, False, info["npivots"])
    A.solve(b, backend="cudss", matrix_type=matrix_type, verbose=True)
    out = capsys.readouterr().out
    assert f"matrix_type={matrix_type}, backend=cudss, method={name}" in out, out


@needs_cudss
@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_cuda_hermitian_hint_solve_batch(real_cache, matrix_type):
    val, row, col, n, _ = _hermitian_system(matrix_type, n=30, device="cuda", kind="hpd")
    vals = torch.stack([val * (1 + 0.1 * i) for i in range(3)])
    B = torch.stack([_rhs(n, c128, seed=i, device="cuda") for i in range(3)])
    A = SparseTensor(val, row, col, (n, n))
    kw = dict(backend="cudss", matrix_type=matrix_type, check_residual=1e-10,
              cudss_options=CudssOptions(ir_n_steps=1))
    X = A.solve_batch(vals, B, **kw)
    for i in range(3):
        _close(X[i], torch.linalg.solve(_dense(vals[i], row, col, n), B[i]), 1e-9)
    s = real_cache.stats()
    assert (s["analyses"], s["factorizations"], s["plans"]) == (1, 3, 1)
    X2 = SparseTensor(vals, row, col, (3, n, n)).solve(B, **kw)
    _close(X2, X, 1e-12)
    assert real_cache.stats()["analyses"] == 1                 # the same plan again
