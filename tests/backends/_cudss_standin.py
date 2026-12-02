"""Functional stand-in for ``nvmath.bindings.cudss`` and shared builders for the
factorisation-reuse specification tests (verifier's helper, not a test module).

The stand-in implements the binding protocol of section 4.2 of the design
(``torch-sla-factor-reuse-design``) and nothing else, on the CPU:

* every pointer it receives is a host address (``tensor.data_ptr()`` of a CPU
  tensor or ``ndarray.ctypes.data``); it reads the CSR arrays and the dense
  right-hand sides through these pointers and writes the solutions back;
* ANALYSIS reads and validates the pattern only; FACTORIZATION re-reads the value
  buffer every time (the pointer given to ``matrix_create_csr`` stays the same,
  its contents change in place), honours the ``LOWER`` view of the symmetric and
  Hermitian types by mirroring the lower triangle (conjugated for the Hermitian
  types) and factorises with SciPy; SOLVE uses the factors of the last
  FACTORIZATION, never the value buffer;
* ``data_get`` answers ``INFO``, ``LU_NNZ``, ``NPIVOTS`` and ``MEMORY_ESTIMATES``
  with configurable values; ``config_set`` / ``get_config_param_dtype`` work;
* it can be told to fail (``INFO != 0``, an exception from any member, an
  ``ALLOC_FAILED`` error a given number of times), emulates cuDSS on a singular
  matrix (no error, ``NPIVOTS = 1``) and on an indefinite matrix of type
  ``spd`` / ``hpd`` (``INFO = 1``, NaN solution), as measured in section 2.1;
* it counts live handles, configs, data objects and matrix descriptors, checks the
  destroy order of section 4.2, records protocol violations in ``violations``
  and logs every call in ``log``.

Only use it with CPU tensors: a CUDA pointer read through ctypes crashes the
process. ``SpyBinding`` is the CUDA counterpart: a proxy that forwards to the
real binding, logs the phases and can inject failures.
"""
from __future__ import annotations

import ctypes
import enum
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:  # SciPy is a test dependency of torch-sla; the stand-in factorises with it
    import scipy.sparse as _sp
    import scipy.sparse.linalg as _spla
except ImportError:  # pragma: no cover - the tests that need it skip
    _sp = None
    _spla = None

CUDA_R_32I = 10
VALUE_TYPES = {0: np.float32, 1: np.float64, 4: np.complex64, 5: np.complex128}
TORCH_VALUE_TYPES = {torch.float32: 0, torch.float64: 1, torch.complex64: 4, torch.complex128: 5}


# =====================================================================
# Enums (values are the stand-in's own; members are those of nvmath 1.0)
# =====================================================================

class Phase(enum.IntEnum):
    REORDERING = 1
    SYMBOLIC_FACTORIZATION = 2
    ANALYSIS = 3
    FACTORIZATION = 4
    REFACTORIZATION = 8
    SOLVE_FWD_PERM = 16
    SOLVE_FWD = 32
    SOLVE_DIAG = 64
    SOLVE_BWD = 128
    SOLVE_BWD_PERM = 256
    SOLVE_REFINEMENT = 512
    SOLVE = 1008


class Layout(enum.IntEnum):
    COL_MAJOR = 0
    ROW_MAJOR = 1


class IndexBase(enum.IntEnum):
    ZERO = 0
    ONE = 1


class MatrixType(enum.IntEnum):
    GENERAL = 0
    SYMMETRIC = 1
    HERMITIAN = 2
    SPD = 3
    HPD = 4


class MatrixViewType(enum.IntEnum):
    FULL = 0
    LOWER = 1
    UPPER = 2


class DataParam(enum.IntEnum):
    INFO = 0
    LU_NNZ = 1
    NPIVOTS = 2
    INERTIA = 3
    PERM_REORDER_ROW = 4
    PERM_REORDER_COL = 5
    PERM_ROW = 6
    PERM_COL = 7
    DIAG = 8
    USER_PERM = 9
    HYBRID_DEVICE_MEMORY_MIN = 10
    COMM_DEVICE = 11
    MEMORY_ESTIMATES = 12


class ConfigParam(enum.IntEnum):
    """The members of nvmath 1.0's ``ConfigParam`` (values as in ``cudss_data_types.h``)."""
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
    HYBRID_MEMORY_MODE = 11
    HYBRID_DEVICE_MEMORY_LIMIT = 12
    USE_CUDA_REGISTER_MEMORY = 13
    HOST_NTHREADS = 14
    HYBRID_EXECUTE_MODE = 15
    PIVOT_EPSILON_ALG = 16
    ND_NLEVELS = 17
    UBATCH_SIZE = 18
    UBATCH_INDEX = 19
    USE_SUPERPANELS = 20
    DEVICE_COUNT = 21
    DEVICE_INDICES = 22
    SCHUR_MODE = 23
    DETERMINISTIC_MODE = 24
    ND_UBFACTOR = 25


# Enum-valued configuration: the members of nvmath 1.0 with DISTINCTIVE values (not cuDSS's), so that
# only a lookup by name in the binding (section 13.1) gives the value the stand-in accepts.
class PivotType(enum.IntEnum):
    PIVOT_AUTO = 40
    PIVOT_NONE = 41
    PIVOT_GLOBAL_COL = 42
    PIVOT_GLOBAL_ROW = 43
    PIVOT_DIAGONAL = 44
    PIVOT_LOCAL_BLOCK = 45
    PIVOT_BUNCH_KAUFMAN = 46


class PivotEpsilonAlg(enum.IntEnum):
    DEFAULT = 50
    SCALED = 51
    STATIC = 52


class MatchingAlg(enum.IntEnum):
    NONE = 60
    MAX_DIAG_COUNT = 61
    MAX_MIN_DIAG = 62
    MAX_MIN_DIAG_ALT = 63
    MAX_DIAG_SUM = 64
    MAX_DIAG_PRODUCT = 65
    AUTO = 66


class ReorderingAlg(enum.IntEnum):
    DEFAULT = 70
    BTF_COLAMD = 71
    COLAMD = 72
    AMD = 73
    NESTED_DISSECTION = 74
    NONE = 75


_ENUM_OF_PARAM = {"PIVOT_TYPE": "PivotType", "PIVOT_EPSILON_ALG": "PivotEpsilonAlg",
                  "MATCHING_ALG": "MatchingAlg", "REORDERING_ALG": "ReorderingAlg"}

# dtypes of ``get_config_param_dtype`` as measured on nvmath 1.0 (verifier's GPU probe, job 4091300);
# int32 where not listed
_CONFIG_DTYPES = {
    ConfigParam.IR_TOL: np.float64,
    ConfigParam.PIVOT_THRESHOLD: np.float64,
    ConfigParam.PIVOT_EPSILON: np.float64,
    ConfigParam.MAX_LU_NNZ: np.int64,
    ConfigParam.HYBRID_DEVICE_MEMORY_LIMIT: np.int64,
    ConfigParam.DEVICE_INDICES: np.int64,
}


class cuDSSError(Exception):
    """Mirror of ``nvmath.bindings.cudss.cuDSSError`` (``str()`` is ``"NAME (code)"``)."""


class StandinProtocolError(AssertionError):
    """A call that the binding protocol of section 4.2 does not allow."""


def alloc_failed() -> cuDSSError:
    """The exception nvmath raises when cuDSS cannot allocate (section 4.2)."""
    return cuDSSError("ALLOC_FAILED (2)")


# =====================================================================
# Raw memory access
# =====================================================================

def _read(ptr: int, count: int, dtype) -> np.ndarray:
    dtype = np.dtype(dtype)
    if count == 0:
        return np.empty(0, dtype)
    if not ptr:
        raise StandinProtocolError("null pointer handed to the binding")
    raw = (ctypes.c_char * (count * dtype.itemsize)).from_address(int(ptr))
    return np.frombuffer(raw, dtype=dtype, count=count).copy()


def _write(ptr: int, array: np.ndarray) -> None:
    arr = np.ascontiguousarray(array)
    if arr.nbytes:
        ctypes.memmove(int(ptr), arr.ctypes.data, arr.nbytes)


# =====================================================================
# Bookkeeping objects
# =====================================================================

class HandleRecord:
    """Everything the stand-in saw for one cuDSS handle."""

    def __init__(self, hid: int, seq: int):
        self.id = hid
        self.created = seq
        self.destroyed: Optional[int] = None
        self.data: Optional[int] = None
        self.config: Optional[int] = None
        self.csr: Optional[int] = None
        self.scratch: set = set()
        self.phases: List[str] = []
        self.pattern: Optional[Tuple[np.ndarray, np.ndarray]] = None   # (crow, ccol) at ANALYSIS
        self.matrices: list = []      # scipy CSR matrix (as factorised) at every FACTORIZATION
        self.values: list = []        # raw value buffer read at every FACTORIZATION
        self.rhs: list = []           # [n, K] right-hand sides read at every SOLVE
        self.solutions: list = []     # [n, K] solutions written at every SOLVE
        self.n: Optional[int] = None
        self.nnz: Optional[int] = None
        self.dtype = None
        self.mtype: Optional[str] = None
        self.mview: Optional[str] = None
        self.stream_calls = 0
        self.threading_layer: Optional[str] = None   # path given to set_threading_layer

    def count(self, phase: str) -> int:
        return sum(1 for p in self.phases if p == phase)

    def dense(self, k: int = -1) -> np.ndarray:
        """The matrix factorised at FACTORIZATION number ``k`` (dense)."""
        return self.matrices[k].toarray()

    def __repr__(self) -> str:
        return (f"HandleRecord(id={self.id}, n={self.n}, mtype={self.mtype}, mview={self.mview}, "
                f"phases={self.phases}, destroyed={self.destroyed is not None})")


class _Data:
    def __init__(self, did: int, handle: int):
        self.id = did
        self.handle = handle
        self.analyzed = False
        self.pattern = None
        self.factor = None          # ("lu", SuperLU) or ("nan", None)
        self.matrix = None          # the matrix of the last FACTORIZATION (scipy CSR)
        self.factorized = False
        self.info = 0
        self.npivots = 0
        self.lu_nnz = 0
        self.n = 0
        self.nnz = 0
        self.dtype = None
        self.mtype = None


class _Csr:
    def __init__(self, mid, n, nnz, crow_ptr, ccol_ptr, cval_ptr, dtype, mtype, mview, seq):
        self.id = mid
        self.n = n
        self.nnz = nnz
        self.crow_ptr = crow_ptr
        self.ccol_ptr = ccol_ptr
        self.cval_ptr = cval_ptr
        self.dtype = dtype
        self.mtype = mtype
        self.mview = mview
        self.created = seq
        self.handle: Optional[int] = None


class _Dense:
    def __init__(self, mid, nrows, ncols, ld, ptr, dtype, seq):
        self.id = mid
        self.nrows = nrows
        self.ncols = ncols
        self.ld = ld
        self.ptr = ptr
        self.dtype = dtype
        self.created = seq
        self.handle: Optional[int] = None


# =====================================================================
# The stand-in binding
# =====================================================================

class FakeCudss:
    """Stand-in for ``nvmath.bindings.cudss`` (members of section 4.2 only).

    Knobs (set them before the call that should see them):

    ``memory_estimate``         callable ``(n, nnz, numpy dtype, mtype name) -> int``: entry 0 of
                                ``MEMORY_ESTIMATES`` (bytes)
    ``memory_estimates_mode``   ``"value"`` | ``"missing"`` (cuDSSError) | ``"exception"`` (RuntimeError)
                                | ``"huge"`` (2**62 + 5, i.e. "unknown")
    ``lu_nnz``                  ``None`` (SciPy's L + U non-zeros) or an int; ``lu_nnz_missing``
    ``npivots_missing``
    ``info_queue``              INFO values reported by the next FACTORIZATIONs (FIFO)
    ``npivots_value``           ``None`` (computed) or the NPIVOTS reported by later factorisations
    ``execute_delay``           seconds slept inside every ``execute`` (outside the stand-in's lock)
    ``fail_next(target, exc)``  raise ``exc`` at the next call of ``target`` (a member name, or a
                                phase name for ``execute``)
    ``perturb(...)``            add a known error to the solutions of later SOLVEs (PR 2 tests)
    ``drop_enum_member(e, m)``  make the binding lack ``e.m`` (PR 2 tests)
    """

    Phase = Phase
    Layout = Layout
    IndexBase = IndexBase
    MatrixType = MatrixType
    MatrixViewType = MatrixViewType
    DataParam = DataParam
    ConfigParam = ConfigParam
    PivotType = PivotType
    PivotEpsilonAlg = PivotEpsilonAlg
    MatchingAlg = MatchingAlg
    ReorderingAlg = ReorderingAlg
    cuDSSError = cuDSSError

    def __init__(self, csr_arity: int = 13):
        self.csr_arity = csr_arity
        self._mutex = threading.RLock()
        self._next_id = {"handle": 0x1000, "config": 0x2000, "data": 0x3000, "matrix": 0x4000}
        self.log: List[Tuple[str, Dict[str, Any]]] = []
        self.violations: List[str] = []
        self.handles: Dict[int, HandleRecord] = {}       # every handle ever created
        self.live_handles: set = set()
        self.configs: Dict[int, Dict[int, Any]] = {}     # live configs -> {param: value}
        self.config_handle: Dict[int, int] = {}
        self.datas: Dict[int, _Data] = {}                # live data objects
        self.matrices: Dict[int, Any] = {}               # live descriptors
        self.all_csr: Dict[int, _Csr] = {}               # every CSR descriptor ever created
        # knobs
        self.memory_estimate: Callable[..., int] = lambda n, nnz, dtype, mtype: 64 * (n + nnz)
        self.memory_estimates_mode = "value"
        self.lu_nnz: Optional[int] = None
        self.lu_nnz_missing = False
        self.npivots_missing = False
        self.info_queue: List[int] = []
        self.npivots_value: Optional[int] = None
        self.execute_delay = 0.0
        self._fail: Dict[str, List[BaseException]] = {}
        self._pending_csr_handle: Optional[int] = None
        self._perturb: Optional[Dict[str, Any]] = None
        # PR 2 bookkeeping, kept apart from the associations of the PR 1 destroy-order checks
        self.config_log: Dict[int, Dict[str, Any]] = {}  # every config ever created -> {name: value}
        self.config_created_at: Dict[int, int] = {}      # config -> log index of its config_create
        self.config_hint: Dict[int, int] = {}            # config -> handle (provisional, at config_create)
        self.executed_config: Dict[int, int] = {}        # handle -> config of its last execute

    # ------------------------------------------------------------------
    # PR 2 knobs
    # ------------------------------------------------------------------
    def perturb(self, rho: Any = None, absolute: Optional[float] = None, value: Any = None,
                which: Optional[Sequence[int]] = None, rhs: Optional[Sequence[int]] = None) -> None:
        """Add an error to entry 0 of the solutions written by later SOLVEs.

        ``rho``: the relative residual ``||b_j - A x_j||_inf / ||b_j||_inf`` of the chosen right-hand
        sides becomes ``rho`` (up to the tiny residual of the exact solve), using the factorised matrix;
        a dict ``{SOLVE index: rho}`` gives each chosen SOLVE its own value (and chooses them);
        ``absolute``: add this number; ``value``: overwrite with it (``nan``, ``inf``).
        ``which``: indices of the SOLVE calls, counted from the next one (``None``: all later ones);
        ``rhs``: column indices (``None``: all)."""
        if isinstance(rho, dict):
            which = sorted(rho) if which is None else which
        with self._mutex:
            self._perturb = dict(rho=rho, absolute=absolute, value=value, count=0,
                                 which=None if which is None else set(which),
                                 rhs=None if rhs is None else set(rhs))

    def stop_perturbing(self) -> None:
        with self._mutex:
            self._perturb = None

    def drop_enum_member(self, enum_name: str, member: str) -> None:
        """This binding lacks ``enum_name.member`` (a smaller enum class on this instance)."""
        old = getattr(type(self), enum_name)
        members = {k: int(v) for k, v in old.__members__.items() if k != member}
        setattr(self, enum_name, enum.IntEnum(enum_name, members))

    def config_values(self, handle: int) -> Dict[str, Any]:
        """``{ConfigParam name: value}`` set on the config that ``handle`` executed with (before any
        execute: the config created after it)."""
        with self._mutex:
            cid = self.executed_config.get(handle)
            if cid is None:
                cid = next((c for c, h in self.config_hint.items() if h == handle), None)
            return dict(self.config_log.get(cid, {}))

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def mtype_map(self) -> Dict[str, Tuple[int, int]]:
        """The map ``nvmath_backend._load_cudss`` builds from a binding."""
        lower, full = MatrixViewType.LOWER.value, MatrixViewType.FULL.value
        return {
            "general": (MatrixType.GENERAL.value, full),
            "symmetric": (MatrixType.SYMMETRIC.value, lower),
            "spd": (MatrixType.SPD.value, lower),
            "hermitian": (MatrixType.HERMITIAN.value, lower),
            "hpd": (MatrixType.HPD.value, lower),
        }

    def fail_next(self, target: str, exc: BaseException, times: int = 1) -> None:
        """Raise ``exc`` at the next ``times`` calls of ``target``."""
        with self._mutex:
            self._fail.setdefault(target, []).extend([exc] * times)

    def _maybe_fail(self, target: str) -> None:
        with self._mutex:
            queue = self._fail.get(target)
            exc = queue.pop(0) if queue else None
        if exc is not None:
            self._log("injected_failure", target=target, exc=repr(exc))
            raise exc

    def _new_id(self, kind: str) -> int:
        self._next_id[kind] += 1
        return self._next_id[kind]

    def _log(self, name: str, **kw) -> int:
        with self._mutex:
            self.log.append((name, kw))
            return len(self.log)

    def _violation(self, message: str) -> None:
        with self._mutex:
            self.violations.append(message)
            self.log.append(("violation", {"message": message}))

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        self._violation(f"binding member {name!r} is not part of the protocol of section 4.2")
        raise AttributeError(f"stand-in binding has no member {name!r}")

    # ------------------------------------------------------------------
    # queries for the tests
    # ------------------------------------------------------------------
    def mark(self) -> int:
        """Position in the log; pass it as ``since`` to the queries below."""
        return len(self.log)

    def calls(self, name: str, since: int = 0) -> List[Dict[str, Any]]:
        return [kw for n, kw in self.log[since:] if n == name]

    def phases(self, since: int = 0, handle: Optional[int] = None) -> List[str]:
        return [kw["phase"] for n, kw in self.log[since:]
                if n == "execute" and (handle is None or kw["handle"] == handle)]

    def count(self, phase: str, since: int = 0, handle: Optional[int] = None) -> int:
        return sum(1 for p in self.phases(since, handle) if p == phase)

    def created_handles(self, since: int = 0) -> List[int]:
        return [kw["result"] for n, kw in self.log[since:] if n == "create"]

    def destroyed_handles(self, since: int = 0) -> List[int]:
        return [kw["handle"] for n, kw in self.log[since:] if n == "destroy"]

    def live(self) -> Dict[str, int]:
        with self._mutex:
            return {
                "handles": len(self.live_handles),
                "configs": len(self.configs),
                "data": len(self.datas),
                "csr": sum(1 for m in self.matrices.values() if isinstance(m, _Csr)),
                "dense": sum(1 for m in self.matrices.values() if isinstance(m, _Dense)),
            }

    def assert_no_leaks(self) -> None:
        live = self.live()
        assert all(v == 0 for v in live.values()), f"cuDSS objects still alive: {live}"

    def record(self, handle: int) -> HandleRecord:
        return self.handles[handle]

    def record_for(self, engine) -> HandleRecord:
        """The handle record of a ``CudssEngine``: found through the value pointer, since
        ``engine.cval`` is the buffer handed to ``matrix_create_csr`` (section 4.2)."""
        ptr = engine.cval.data_ptr()
        candidates = [c for c in self.all_csr.values() if c.cval_ptr == ptr]
        live = [c for c in candidates if c.id in self.matrices]
        chosen = (live or candidates)
        assert chosen, "no CSR descriptor points at engine.cval"
        csr = max(chosen, key=lambda c: c.created)
        assert csr.handle is not None, "CSR descriptor not associated with a handle"
        return self.handles[csr.handle]

    # ------------------------------------------------------------------
    # handle / config / data
    # ------------------------------------------------------------------
    def create(self):
        self._maybe_fail("create")
        with self._mutex:
            hid = self._new_id("handle")
            rec = HandleRecord(hid, len(self.log))
            self.handles[hid] = rec
            self.live_handles.add(hid)
            self._log("create", result=hid)
        return hid

    def destroy(self, handle):
        self._log("destroy", handle=handle)
        self._maybe_fail("destroy")
        with self._mutex:
            if handle not in self.live_handles:
                self._violation(f"destroy({handle}): not a live handle")
                return
            rec = self.handles[handle]
            if rec.data is not None and rec.data in self.datas:
                self._violation(f"destroy({handle}) before data_destroy")
            if rec.config is not None and rec.config in self.configs:
                self._violation(f"destroy({handle}) before config_destroy")
            if rec.csr is not None and rec.csr in self.matrices:
                self._violation(f"destroy({handle}) before matrix_destroy of its CSR matrix")
            self.live_handles.discard(handle)
            rec.destroyed = len(self.log)

    def set_stream(self, handle, stream_ptr):
        self._log("set_stream", handle=handle, stream=stream_ptr)
        self._violation("set_stream called for host tensors (section 4.2: CUDA tensors only)")
        with self._mutex:
            if handle in self.handles:
                self.handles[handle].stream_calls += 1

    def set_threading_layer(self, handle, path):
        self._log("set_threading_layer", handle=handle, path=path)
        self._maybe_fail("set_threading_layer")
        with self._mutex:
            if handle not in self.live_handles:
                self._violation(f"set_threading_layer({handle}): not a live handle")
                raise cuDSSError("INVALID_VALUE (3)")
            if not isinstance(path, str) or not path:
                self._violation(f"set_threading_layer: path {path!r} is not a file name")
            rec = self.handles[handle]
            late = [kw["param"] for name, kw in self.log[rec.created:]
                    if name == "config_set" and self.config_created_at.get(kw["config"], -1) >= rec.created]
            if late:
                self._violation(f"set_threading_layer({handle}) after config_set of {late} "
                                f"(13.5 P6: before any config_set)")
            rec.threading_layer = path

    def config_create(self):
        self._maybe_fail("config_create")
        with self._mutex:
            cid = self._new_id("config")
            self.configs[cid] = {}
            self.config_log[cid] = {}
            self.config_created_at[cid] = len(self.log)
            # provisionally the config of the most recent live handle without one (execute confirms)
            taken = set(self.config_hint.values())
            free = [h for h in self.live_handles if h not in taken]
            if free:
                self.config_hint[cid] = max(free)
            self._log("config_create", result=cid)
        return cid

    def config_destroy(self, config):
        self._log("config_destroy", config=config)
        with self._mutex:
            if config not in self.configs:
                self._violation(f"config_destroy({config}): not a live config")
                return
            handle = self.config_handle.get(config)
            if handle is not None:
                rec = self.handles[handle]
                if rec.data is not None and rec.data in self.datas:
                    self._violation(f"config_destroy({config}) before data_destroy of handle {handle}")
            del self.configs[config]

    def data_create(self, handle):
        self._maybe_fail("data_create")
        with self._mutex:
            if handle not in self.live_handles:
                self._violation(f"data_create({handle}): not a live handle")
                raise cuDSSError("INVALID_VALUE (3)")
            did = self._new_id("data")
            self.datas[did] = _Data(did, handle)
            self.handles[handle].data = did
            self._log("data_create", handle=handle, result=did)
        return did

    def data_destroy(self, handle, data):
        self._log("data_destroy", handle=handle, data=data)
        with self._mutex:
            st = self.datas.get(data)
            if st is None:
                self._violation(f"data_destroy({handle}, {data}): not a live data object")
                return
            if st.handle != handle:
                self._violation(f"data_destroy: data {data} belongs to handle {st.handle}, not {handle}")
            if handle not in self.live_handles:
                self._violation(f"data_destroy({handle}, {data}) after destroy of the handle")
            rec = self.handles.get(st.handle)
            if rec is not None:
                alive = [d for d in rec.scratch if d in self.matrices]
                if alive:
                    self._violation(f"data_destroy of handle {handle} before matrix_destroy of its "
                                    f"scratch descriptors {alive} (section 4.2)")
            del self.datas[data]

    # ------------------------------------------------------------------
    # configuration
    # ------------------------------------------------------------------
    def get_config_param_dtype(self, param):
        try:
            p = ConfigParam(int(param))
        except ValueError:
            self._violation(f"get_config_param_dtype: unknown parameter {param!r}")
            raise
        self._log("get_config_param_dtype", param=p.name)
        return np.dtype(_CONFIG_DTYPES.get(p, np.int32))

    def config_set(self, config, param, value_ptr, nbytes):
        try:
            p = ConfigParam(int(param))
        except ValueError:
            self._violation(f"config_set: unknown parameter {param!r}")
            raise cuDSSError("INVALID_VALUE (3)")
        dtype = np.dtype(_CONFIG_DTYPES.get(p, np.int32))
        if int(nbytes) != dtype.itemsize:
            self._violation(f"config_set({p.name}): {nbytes} bytes for a {dtype} parameter "
                            f"(the dtype of get_config_param_dtype)")
        value = _read(value_ptr, 1, dtype)[0].item()
        self._log("config_set", config=config, param=p.name, value=value, nbytes=int(nbytes))
        self._maybe_fail("config_set")
        enum_name = _ENUM_OF_PARAM.get(p.name)
        if enum_name is not None:
            valid = {int(v) for v in getattr(self, enum_name).__members__.values()}
            if value not in valid:
                self._violation(f"config_set({p.name}) = {value}: not a member value of the binding's {enum_name}")
        with self._mutex:
            if config not in self.configs:
                self._violation(f"config_set({config}): not a live config")
                return
            self.configs[config][p] = value
            self.config_log.setdefault(config, {})[p.name] = value

    # ------------------------------------------------------------------
    # matrices
    # ------------------------------------------------------------------
    def matrix_create_csr(self, *args):
        self._log("matrix_create_csr", args=args)
        if len(args) != self.csr_arity:
            raise TypeError(f"matrix_create_csr() takes exactly {self.csr_arity} positional "
                            f"arguments ({len(args)} given)")
        self._maybe_fail("matrix_create_csr")
        if self.csr_arity == 13:
            (nrows, ncols, nnz, row_start, row_end, col_idx, values, offset_type, index_type,
             value_type, mtype, mview, index_base) = args
        else:
            (nrows, ncols, nnz, row_start, row_end, col_idx, values, index_type,
             value_type, mtype, mview, index_base) = args
            offset_type = index_type
        problems = []
        if int(nrows) != int(ncols) or int(nrows) < 1:
            problems.append(f"shape {nrows} x {ncols}")
        if int(nnz) < 1:
            problems.append(f"nnz = {nnz}")
        if int(row_end) != 0:
            problems.append("row-end pointer must be 0 (one CSR row-offset array)")
        if int(offset_type) != CUDA_R_32I or int(index_type) != CUDA_R_32I:
            problems.append(f"index types {offset_type}, {index_type} (expected CUDA_R_32I = 10)")
        if int(value_type) not in VALUE_TYPES:
            problems.append(f"value type {value_type}")
        try:
            mt = MatrixType(int(mtype))
            mv = MatrixViewType(int(mview))
        except ValueError:
            problems.append(f"matrix type / view {mtype} / {mview}")
            mt = mv = None
        if int(index_base) != IndexBase.ZERO:
            problems.append(f"index base {index_base}")
        if not (row_start and col_idx and values):
            problems.append("null pointer")
        if mt is not None and mv is not None:
            if mt == MatrixType.GENERAL and mv != MatrixViewType.FULL:
                problems.append("type GENERAL with a view other than FULL")
            if mt != MatrixType.GENERAL and mv != MatrixViewType.LOWER:
                problems.append(f"type {mt.name} with view {mv.name} (section 4.1: LOWER)")
            if (mt in (MatrixType.HERMITIAN, MatrixType.HPD)
                    and int(value_type) in (0, 1)):
                problems.append(f"type {mt.name} with real values (section 4.1 normalises it away)")
        if problems:
            self._violation("matrix_create_csr: " + "; ".join(problems))
            raise cuDSSError("INVALID_VALUE (3)")
        with self._mutex:
            mid = self._new_id("matrix")
            csr = _Csr(mid, int(nrows), int(nnz), int(row_start), int(col_idx), int(values),
                       VALUE_TYPES[int(value_type)], mt.name, mv.name, len(self.log))
            # the CSR matrix belongs to the most recently created live handle without one
            # (construction runs under the library's lock, section 12 C1); confirmed at execute
            free_handles = [h for h in self.live_handles if self.handles[h].csr is None]
            csr.handle = max(free_handles) if free_handles else None
            if csr.handle is not None:
                rec = self.handles[csr.handle]
                rec.csr = mid
                rec.n, rec.nnz, rec.dtype, rec.mtype, rec.mview = csr.n, csr.nnz, csr.dtype, mt.name, mv.name
            self.matrices[mid] = csr
            self.all_csr[mid] = csr
            self.log[-1][1]["result"] = mid
        return mid

    def matrix_create_dn(self, nrows, ncols, ld, ptr, value_type, layout):
        self._log("matrix_create_dn", nrows=nrows, ncols=ncols, ld=ld, ptr=ptr,
                  value_type=value_type, layout=layout)
        self._maybe_fail("matrix_create_dn")
        problems = []
        if int(layout) != Layout.COL_MAJOR:
            problems.append(f"layout {layout} (section 4.2: COL_MAJOR)")
        if int(value_type) not in VALUE_TYPES:
            problems.append(f"value type {value_type}")
        if int(nrows) < 1 or int(ncols) < 1 or int(ld) < int(nrows):
            problems.append(f"dims {nrows} x {ncols}, ld {ld}")
        if not ptr:
            problems.append("null pointer")
        if problems:
            self._violation("matrix_create_dn: " + "; ".join(problems))
            raise cuDSSError("INVALID_VALUE (3)")
        with self._mutex:
            mid = self._new_id("matrix")
            self.matrices[mid] = _Dense(mid, int(nrows), int(ncols), int(ld), int(ptr),
                                        VALUE_TYPES[int(value_type)], len(self.log))
            self.log[-1][1]["result"] = mid
        return mid

    def matrix_destroy(self, desc):
        self._log("matrix_destroy", desc=desc)
        with self._mutex:
            m = self.matrices.get(desc)
            if m is None:
                self._violation(f"matrix_destroy({desc}): not a live descriptor")
                return
            if isinstance(m, _Csr) and m.handle is not None:
                rec = self.handles[m.handle]
                if rec.config is not None and rec.config in self.configs:
                    self._violation(f"matrix_destroy of the CSR matrix of handle {m.handle} before "
                                    f"config_destroy (section 4.2 order)")
                if rec.data is not None and rec.data in self.datas:
                    self._violation(f"matrix_destroy of the CSR matrix of handle {m.handle} before "
                                    f"data_destroy (section 4.2 order)")
            del self.matrices[desc]

    # ------------------------------------------------------------------
    # execute
    # ------------------------------------------------------------------
    def execute(self, handle, phase, config, data, A, x, b):
        try:
            ph = Phase(int(phase))
        except ValueError:
            self._violation(f"execute: unknown phase {phase!r}")
            raise cuDSSError("INVALID_VALUE (3)")
        self._log("execute", handle=handle, phase=ph.name, config=config, data=data, A=A, x=x, b=b)
        with self._mutex:
            problems = []
            if handle not in self.live_handles:
                problems.append(f"handle {handle} not live")
            if config not in self.configs:
                problems.append(f"config {config} not live")
            st = self.datas.get(data)
            if st is None:
                problems.append(f"data {data} not live")
            elif st.handle != handle:
                problems.append(f"data {data} belongs to handle {st.handle}")
            csr = self.matrices.get(A)
            if not isinstance(csr, _Csr):
                problems.append(f"A = {A} is not a live CSR descriptor")
            xd, bd = self.matrices.get(x), self.matrices.get(b)
            if not isinstance(xd, _Dense) or not isinstance(bd, _Dense):
                problems.append("x / b are not live dense descriptors")
            if ph not in (Phase.ANALYSIS, Phase.FACTORIZATION, Phase.SOLVE):
                problems.append(f"phase {ph.name} is not used by the design (section 4.2, D7)")
            if problems:
                self._violation("execute: " + "; ".join(problems))
                raise cuDSSError("INVALID_VALUE (3)")
            rec = self.handles[handle]
            rec.phases.append(ph.name)
            self.executed_config[handle] = config
            # associations for the destroy-order checks
            self.config_handle.setdefault(config, handle)
            if rec.config is None:
                rec.config = config
            if csr.handle is None:
                csr.handle = handle
                rec.csr = A
            elif csr.handle != handle:
                self._violation(f"CSR descriptor {A} used with handles {csr.handle} and {handle}")
            for d in (xd, bd):
                if d.handle is None:
                    d.handle = handle
            if ph != Phase.SOLVE:
                rec.scratch.update([x, b])
                for d in (xd, bd):
                    if d.nrows != csr.n:
                        self._violation(f"{ph.name}: scratch descriptor with {d.nrows} rows, n = {csr.n}")
        self._maybe_fail(ph.name)
        if self.execute_delay:
            time.sleep(self.execute_delay)
        if ph == Phase.ANALYSIS:
            self._analysis(rec, st, csr)
        elif ph == Phase.FACTORIZATION:
            self._factorization(rec, st, csr)
        else:
            self._solve(rec, st, csr, xd, bd)

    def _read_pattern(self, csr: _Csr) -> Tuple[np.ndarray, np.ndarray]:
        n, nnz = csr.n, csr.nnz
        crow = _read(csr.crow_ptr, n + 1, np.int32).astype(np.int64)
        ccol = _read(csr.ccol_ptr, nnz, np.int32).astype(np.int64)
        problems = []
        if crow[0] != 0:
            problems.append(f"crow[0] = {crow[0]}")
        if crow[-1] != nnz:
            problems.append(f"crow[n] = {crow[-1]} != nnz = {nnz} (crow too short or wrong)")
        if np.any(np.diff(crow) < 0):
            problems.append("crow is not non-decreasing")
        if ccol.size and (ccol.min() < 0 or ccol.max() >= n):
            problems.append("column index out of range")
        if not problems:
            rows = np.repeat(np.arange(n), np.diff(crow))
            keys = rows * n + ccol
            if np.unique(keys).size != keys.size:
                problems.append("duplicate (row, col) entries in the CSR pattern (section 4.1: merged)")
        if problems:
            self._violation("CSR pattern: " + "; ".join(problems))
            raise cuDSSError("INVALID_VALUE (3)")
        return crow, ccol

    def _analysis(self, rec: HandleRecord, st: _Data, csr: _Csr) -> None:
        crow, ccol = self._read_pattern(csr)
        with self._mutex:
            st.analyzed = True
            st.pattern = (crow, ccol)
            st.factor = None
            st.factorized = False
            st.n, st.nnz, st.dtype, st.mtype = csr.n, csr.nnz, csr.dtype, csr.mtype
            st.lu_nnz = 2 * csr.nnz
            rec.pattern = (crow.copy(), ccol.copy())

    def _assemble(self, crow, ccol, vals, n, mtype, mview):
        rows = np.repeat(np.arange(n), np.diff(crow))
        if mview == "FULL":
            return _sp.csr_matrix((vals, (rows, ccol)), shape=(n, n))
        keep = ccol <= rows if mview == "LOWER" else ccol >= rows
        r, c, v = rows[keep], ccol[keep], vals[keep]
        diag = r == c
        off = _sp.csr_matrix((v[~diag], (r[~diag], c[~diag])), shape=(n, n))
        d = np.zeros(n, dtype=vals.dtype)
        d[r[diag]] = v[diag]
        if mtype in ("HERMITIAN", "HPD"):
            d = d.real.astype(vals.dtype)
            mirrored = off.conj().T
        else:
            mirrored = off.T
        return (off + mirrored + _sp.diags(d)).tocsr()

    def _factorization(self, rec: HandleRecord, st: _Data, csr: _Csr) -> None:
        if not st.analyzed:
            self._violation("FACTORIZATION before ANALYSIS")
            raise cuDSSError("INVALID_VALUE (3)")
        crow, ccol = self._read_pattern(csr)
        if not (np.array_equal(crow, st.pattern[0]) and np.array_equal(ccol, st.pattern[1])):
            self._violation("the CSR pattern changed after ANALYSIS (section 4.2: ANALYSIS reads it)")
        vals = _read(csr.cval_ptr, csr.nnz, csr.dtype)          # re-read at every FACTORIZATION
        A = self._assemble(crow, ccol, vals, csr.n, csr.mtype, csr.mview)
        info, npivots, factor = 0, 0, None
        if csr.mtype in ("SPD", "HPD") and not (csr.mtype == "SPD" and np.iscomplexobj(vals)):
            try:
                np.linalg.cholesky(A.toarray())
            except np.linalg.LinAlgError:
                info = 1                                         # section 2.1: INFO = 1, NaN solution
        if info == 0:
            try:
                factor = _spla.splu(A.tocsc())
            except RuntimeError:                                 # exactly singular: perturbed pivot
                delta = 1e-12 * max(1.0, float(abs(A).max()))
                factor = _spla.splu((A + delta * _sp.identity(csr.n, dtype=A.dtype)).tocsc())
                npivots = 1
        with self._mutex:
            if self.info_queue:
                info = int(self.info_queue.pop(0))
            st.info = info
            st.npivots = npivots if self.npivots_value is None else int(self.npivots_value)
            st.factor = ("nan", None) if info != 0 else ("lu", factor)
            st.matrix = A
            st.factorized = True
            st.lu_nnz = (int(factor.L.nnz + factor.U.nnz) if factor is not None else 2 * csr.nnz)
            rec.matrices.append(A.copy())
            rec.values.append(vals.copy())

    def _apply_perturbation(self, st: _Data, B: np.ndarray, X: np.ndarray) -> None:
        with self._mutex:
            p = self._perturb
            if p is None:
                return
            k = p["count"]
            p["count"] += 1
            if p["which"] is not None and k not in p["which"]:
                return
        A = st.matrix.tocsc()
        col_norm = float(abs(A[:, 0]).max())
        rho = p["rho"].get(k) if isinstance(p["rho"], dict) else p["rho"]
        for j in range(X.shape[1]):
            if p["rhs"] is not None and j not in p["rhs"]:
                continue
            if p["value"] is not None:
                X[0, j] = p["value"]
            elif rho is not None:
                X[0, j] += rho * float(np.abs(B[:, j]).max()) / col_norm
            elif p["absolute"] is not None:
                X[0, j] += p["absolute"]

    def _solve(self, rec: HandleRecord, st: _Data, csr: _Csr, xd: _Dense, bd: _Dense) -> None:
        if not st.factorized:
            self._violation("SOLVE before any FACTORIZATION")
            raise cuDSSError("INVALID_VALUE (3)")
        n = csr.n
        problems = []
        if bd.nrows != n or xd.nrows != n:
            problems.append(f"rows {bd.nrows} / {xd.nrows} for n = {n}")
        if bd.ncols != xd.ncols:
            problems.append(f"b has {bd.ncols} columns, x {xd.ncols}")
        if bd.dtype != csr.dtype or xd.dtype != csr.dtype:
            problems.append("value type of b / x differs from the matrix")
        if bd.ptr == xd.ptr:
            problems.append("x and b alias")
        if problems:
            self._violation("SOLVE: " + "; ".join(problems))
            raise cuDSSError("INVALID_VALUE (3)")
        K, ld = bd.ncols, bd.ld
        raw = _read(bd.ptr, ld * (K - 1) + n, csr.dtype)
        B = np.stack([raw[k * ld:k * ld + n] for k in range(K)], axis=1)       # [n, K]
        kind, factor = st.factor
        if kind == "nan":
            X = np.full((n, K), np.nan, dtype=csr.dtype)
        else:
            X = np.asarray(factor.solve(np.asfortranarray(B)), dtype=csr.dtype).reshape(n, K)
        self._apply_perturbation(st, B, X)
        xld = xd.ld
        for k in range(K):
            _write(xd.ptr + k * xld * np.dtype(csr.dtype).itemsize, X[:, k])
        with self._mutex:
            rec.rhs.append(B.copy())
            rec.solutions.append(X.copy())

    # ------------------------------------------------------------------
    # data parameters
    # ------------------------------------------------------------------
    def data_get(self, handle, data, param, value_ptr, nbytes, size_written_ptr):
        try:
            p = DataParam(int(param))
        except ValueError:
            self._violation(f"data_get: unknown parameter {param!r}")
            raise cuDSSError("INVALID_VALUE (3)")
        self._log("data_get", handle=handle, data=data, param=p.name, nbytes=nbytes)
        self._maybe_fail("data_get")
        self._maybe_fail("data_get:" + p.name)
        with self._mutex:
            st = self.datas.get(data)
            if st is None or st.handle != handle or handle not in self.live_handles:
                self._violation(f"data_get({handle}, {data}): not a live handle / data pair")
                raise cuDSSError("INVALID_VALUE (3)")
            if not size_written_ptr:
                self._violation("data_get: size_written_ptr must address a valid uint64 (section 4.2)")
            if p == DataParam.INFO:
                arr = np.array([st.info], dtype=np.int32)
            elif p == DataParam.LU_NNZ:
                if self.lu_nnz_missing:
                    raise cuDSSError("NOT_SUPPORTED (6)")
                arr = np.array([self.lu_nnz if self.lu_nnz is not None else st.lu_nnz], dtype=np.int64)
            elif p == DataParam.NPIVOTS:
                if self.npivots_missing:
                    raise cuDSSError("NOT_SUPPORTED (6)")
                arr = np.array([st.npivots], dtype=np.int32)
            elif p == DataParam.MEMORY_ESTIMATES:
                mode = self.memory_estimates_mode
                if mode == "missing":
                    raise cuDSSError("NOT_SUPPORTED (6)")
                if mode == "exception":
                    raise RuntimeError("stand-in: MEMORY_ESTIMATES failed")
                arr = np.zeros(16, dtype=np.uint64)
                if mode == "huge":
                    arr[0] = 2 ** 62 + 5
                else:
                    arr[0] = int(self.memory_estimate(st.n, st.nnz, st.dtype, st.mtype))
                arr[1] = arr[0]
            else:
                self._violation(f"data_get({p.name}) is not used by the design (section 4.2)")
                raise cuDSSError("INVALID_VALUE (3)")
            if int(nbytes) < arr.nbytes:
                self._violation(f"data_get({p.name}): buffer of {nbytes} bytes, needs {arr.nbytes}")
                raise cuDSSError("INVALID_VALUE (3)")
        _write(value_ptr, arr)
        if size_written_ptr:
            _write(size_written_ptr, np.array([arr.nbytes], dtype=np.uint64))


# =====================================================================
# A logging proxy for the real binding (CUDA tests)
# =====================================================================

class SpyBinding:
    """Forwards every member to the real ``nvmath.bindings.cudss``; logs ``create``,
    ``destroy`` and the phase of every ``execute``; ``fail_next(phase, exc)`` raises
    ``exc`` instead of running that phase once."""

    def __init__(self, real):
        self._real = real
        self.log: List[Tuple[str, Any]] = []
        self._fail: Dict[str, List[BaseException]] = {}
        self._names = {int(getattr(real.Phase, n)): n for n in ("ANALYSIS", "FACTORIZATION", "SOLVE")}

    def __getattr__(self, name):
        return getattr(self._real, name)

    def fail_next(self, phase: str, exc: BaseException, times: int = 1) -> None:
        self._fail.setdefault(phase, []).extend([exc] * times)

    def create(self):
        h = self._real.create()
        self.log.append(("create", h))
        return h

    def destroy(self, handle):
        self.log.append(("destroy", handle))
        return self._real.destroy(handle)

    def execute(self, handle, phase, *args):
        name = self._names.get(int(phase), str(int(phase)))
        self.log.append(("execute", name, handle))
        queue = self._fail.get(name)
        if queue:
            raise queue.pop(0)
        return self._real.execute(handle, phase, *args)

    def mark(self) -> int:
        return len(self.log)

    def count(self, phase: str, since: int = 0) -> int:
        return sum(1 for e in self.log[since:] if e[0] == "execute" and e[1] == phase)

    def creates(self, since: int = 0) -> int:
        return sum(1 for e in self.log[since:] if e[0] == "create")

    def destroys(self, since: int = 0) -> int:
        return sum(1 for e in self.log[since:] if e[0] == "destroy")


# =====================================================================
# Test systems: small, well-conditioned, class-preserving parameterisations
# =====================================================================

KIND_TYPE = {"general": "general", "symmetric": "symmetric", "spd": "spd",
             "hermitian": "hermitian", "hpd": "hpd", "csym": "symmetric"}
COMPLEX_KINDS = ("hermitian", "hpd", "csym")


class SystemLayout:
    """A structurally symmetric pattern (path graph plus two long-range couplings),
    stored as the full matrix in a shuffled COO order: diagonal, upper and lower
    entries are interleaved so that nothing relies on sorted input."""

    def __init__(self, n: int = 6, seed: int = 0, shuffle: bool = True,
                 index_dtype: torch.dtype = torch.int64, device="cpu"):
        assert n >= 5
        # two long-range couplings that never repeat a path edge (no duplicate entries)
        edges = [(i, i + 1) for i in range(n - 1)] + [(0, n - 1), (1, n - 3) if n > 5 else (1, 3)]
        self.n = n
        self.edges = edges
        self.n_edges = len(edges)
        up_r = [i for i, _ in edges]
        up_c = [j for _, j in edges]
        diag = list(range(n))
        row0 = torch.tensor(diag + up_r + up_c, dtype=torch.int64)
        col0 = torch.tensor(diag + up_c + up_r, dtype=torch.int64)
        nnz = row0.numel()
        if shuffle:
            perm = torch.randperm(nnz, generator=torch.Generator().manual_seed(1000 + seed))
        else:
            perm = torch.arange(nnz)
        self.perm = perm.to(device)
        self.row = row0[perm].to(dtype=index_dtype, device=device)
        self.col = col0[perm].to(dtype=index_dtype, device=device)
        self.nnz = nnz
        self.device = torch.device(device)

    def values(self, kind: str, params: Sequence[torch.Tensor]) -> torch.Tensor:
        """COO values of the matrix of class ``kind`` for parameters ``params``
        (differentiable; symmetric / Hermitian classes are preserved)."""
        if kind == "general":
            (g,) = params
            return g
        d, u = params
        if kind in ("hermitian", "hpd"):
            lower = torch.conj_physical(u)
            d = d.to(u.dtype)
        else:
            lower = u
        val0 = torch.cat([d, u, lower])
        return val0[self.perm]

    def theta0(self, kind: str, dtype: torch.dtype = torch.float64, seed: int = 0):
        """A well-conditioned point (strictly diagonally dominant, condition number
        below 5) of the class ``kind``: indefinite for ``symmetric`` / ``hermitian``."""
        g = torch.Generator().manual_seed(seed)
        n, E = self.n, self.n_edges
        f64 = torch.float64

        def uni(*size):
            return torch.rand(*size, generator=g, dtype=f64) * 2 - 1

        cplx = dtype.is_complex
        cdt = dtype if cplx else torch.complex128
        rdt = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
        dev = self.device
        if kind == "general":
            diag = 4.0 + 0.5 * torch.rand(n, generator=g, dtype=f64)
            off = 0.8 * uni(2 * E)
            if cplx:
                diag = diag + 0.3j * uni(n)
                off = 0.8 * (uni(2 * E) + 1j * uni(2 * E)) / 2 ** 0.5
            val0 = torch.cat([diag.to(cdt) if cplx else diag, off.to(cdt) if cplx else off])
            return (val0[self.perm.cpu()].to(dtype=dtype, device=dev),)
        signs = torch.ones(n, dtype=f64)
        if kind in ("symmetric", "hermitian"):
            signs[1::2] = -1.0
        d = signs * (4.0 + 0.5 * torch.rand(n, generator=g, dtype=f64))
        if kind in ("symmetric", "spd"):
            u = 0.8 * uni(E)
            return (d.to(dtype=dtype, device=dev), u.to(dtype=dtype, device=dev))
        u = (0.8 * (uni(E) + 1j * uni(E)) / 2 ** 0.5).to(cdt)
        if kind == "csym":
            dc = (d + 0.5j * uni(n)).to(cdt)
            return (dc.to(dtype=dtype, device=dev), u.to(dtype=dtype, device=dev))
        return (d.to(dtype=rdt, device=dev), u.to(dtype=dtype, device=dev))

    def system(self, kind: str, dtype: torch.dtype = torch.float64, seed: int = 0):
        """``(val, row, col, n)`` of a matrix of class ``kind``."""
        val = self.values(kind, self.theta0(kind, dtype, seed))
        return val, self.row, self.col, self.n


def dense(val: torch.Tensor, row: torch.Tensor, col: torch.Tensor, n: int) -> torch.Tensor:
    """Dense matrix of a COO triple, duplicates summed (differentiable in ``val``)."""
    out = torch.zeros(n, n, dtype=val.dtype, device=val.device)
    return out.index_put((row.long(), col.long()), val, accumulate=True)


def rhs(n: int, k: Optional[int] = None, dtype: torch.dtype = torch.float64, seed: int = 7,
        device="cpu") -> torch.Tensor:
    """A deterministic right-hand side ``[n]`` (``k is None``) or ``[n, k]``."""
    g = torch.Generator().manual_seed(seed)
    shape = (n,) if k is None else (n, k)
    if dtype.is_complex:
        real = torch.float32 if dtype == torch.complex64 else torch.float64
        x = torch.complex(torch.randn(*shape, generator=g, dtype=real), torch.randn(*shape, generator=g, dtype=real))
    else:
        x = torch.randn(*shape, generator=g, dtype=dtype)
    return x.to(device)


def rel_err(x: torch.Tensor, ref: torch.Tensor) -> float:
    """``max |x - ref| / max |ref|`` in double precision, on the CPU."""
    assert tuple(x.shape) == tuple(ref.shape), (tuple(x.shape), tuple(ref.shape))
    if ref.numel() == 0:
        return 0.0
    x = x.detach().cpu()
    ref = ref.detach().cpu()
    wide = torch.complex128 if (x.is_complex() or ref.is_complex()) else torch.float64
    x = x.resolve_conj().to(wide)
    ref = ref.resolve_conj().to(wide)
    return float((x - ref).abs().max()) / max(float(ref.abs().max()), 1e-300)


def split_duplicates(val: torch.Tensor, row: torch.Tensor, col: torch.Tensor,
                     positions: Sequence[int], fraction: float = 0.5):
    """COO with duplicates: each entry at ``positions`` is split into ``fraction * v``
    (kept in place) and ``(1 - fraction) * v`` (appended). Use dyadic values and
    fractions for bitwise-equal sums."""
    pos = torch.tensor(list(positions), dtype=torch.long, device=val.device)
    keep = val.clone()
    keep[pos] = val[pos] * fraction
    extra = val[pos] * (1 - fraction)
    return (torch.cat([keep, extra]), torch.cat([row, row[pos]]), torch.cat([col, col[pos]]))
