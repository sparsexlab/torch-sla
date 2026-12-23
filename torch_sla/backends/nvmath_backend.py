"""
nvmath-python backend for cuDSS (NVIDIA Direct Sparse Solver)

Supports solving linear systems with pure Python calls to nvmath.bindings.cudss.
Provides LU, Cholesky, LDLT, and LDLH factorizations for sparse linear systems
on CUDA, including complex-valued matrices.

The solver state cuDSS builds for a matrix -- the symbolic analysis (reordering
and symbolic factorization) and the numeric factors -- lives in a
:class:`CudssEngine`. :func:`nvmath_solve` takes its engines from
:data:`torch_sla.CUDSS_CACHE`, which keeps them per sparsity pattern, so that a
second solve with the same matrix costs only the triangular solves and a matrix
with new values of a known pattern only the numeric factorization.
:class:`torch_sla.SparseFactorization` owns an engine of its own.

Requirements:
    pip install nvmath-python[cu12]
"""

import contextlib
import math
import numbers
import os
import sys
import threading
import time
import weakref
from collections.abc import Mapping

import numpy as np
import torch


# cudaDataType constants (stable, independent of nvmath version)
# Real
CUDA_R_32F = 0
CUDA_R_64F = 1
# Integer (for CSR row/col offsets)
CUDA_R_32I = 10
# Complex
CUDA_C_32F = 4
CUDA_C_64F = 5

# Map torch dtype to cudaDataType (real + complex)
_DTYPE_MAP = {
    torch.float32: CUDA_R_32F,
    torch.float64: CUDA_R_64F,
    torch.complex64: CUDA_C_32F,
    torch.complex128: CUDA_C_64F,
}

# Supported matrix-type strings (validated before any nvmath import so the
# detect-only paths work in environments without cuDSS / on CPU-only CI).
_VALID_MATRIX_TYPES = ("general", "symmetric", "spd", "hermitian", "hpd")

# cuDSS is called with 32-bit row offsets and column indices.
_INT32_MAX = 2 ** 31 - 1

# Index dtypes accepted for ``row`` / ``col``. The unsigned 16/32/64-bit dtypes
# are left out: their reductions and the int64 casts the pattern map relies on
# are not exercised end to end (a uint64 index >= 2**63 would wrap negative).
_INDEX_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)


# nvmath is imported lazily so ``detect_matrix_type`` (a thin delegate to
# ``SparseTensor.detect_matrix_type``) can run anywhere, even without a
# CUDA toolkit. The cuDSS solve call itself does require nvmath -- that
# import happens inside ``nvmath_solve``.
_cudss = None  # set on first solve

# Host (CPU) tensors are refused by :meth:`CudssEngine.from_coo`: their
# addresses would reach the real cuDSS, which reads device memory. Tests that
# install a stand-in binding reading host memory set this flag (and restore it).
_ALLOW_HOST_TENSORS = False

# cuDSS is not thread safe, and PyTorch runs the backward pass of CUDA graphs in
# worker threads. Every ``CudssEngine`` method that touches the binding or the
# engine's state, and every read or change of ``CUDSS_CACHE``'s state, holds
# this lock. It is not held while the body of a cache lease runs.
_LOCK = threading.RLock()


def _load_cudss():
    """Lazily import nvmath.bindings.cudss and build the matrix-type map."""
    global _cudss
    if _cudss is not None:
        return _cudss
    import nvmath.bindings.cudss as cudss  # may raise ImportError

    def _mt(name, fallback):
        """Resolve a MatrixType enum value with a graceful fallback for older
        nvmath releases that may not expose HERMITIAN / HPD."""
        enum_val = getattr(cudss.MatrixType, name, None)
        return enum_val.value if enum_val is not None else fallback

    lower = cudss.MatrixViewType.LOWER.value
    full = cudss.MatrixViewType.FULL.value
    mtype_map = {
        "general":   (cudss.MatrixType.GENERAL.value, full),
        "symmetric": (cudss.MatrixType.SYMMETRIC.value, lower),
        "spd":       (cudss.MatrixType.SPD.value, lower),
        "hermitian": (_mt("HERMITIAN", fallback=cudss.MatrixType.SYMMETRIC.value), lower),
        "hpd":       (_mt("HPD",       fallback=cudss.MatrixType.SPD.value), lower),
    }
    _cudss = (cudss, mtype_map)
    return _cudss


# Whether ``cudss.matrix_create_csr`` takes the type of the row offsets as an
# argument of its own (``offset_type``, nvmath-python >= 1.0) or one integer
# type for offsets and column indices (earlier releases). Decided at the first
# call; ``None`` until then.
_csr_takes_offset_type = None


def _create_csr(cudss, m, n, nnz, crow, ccol, cval, value_type, mtype, mview):
    """``cudss.matrix_create_csr`` for int32 CSR arrays, across nvmath releases.

    nvmath-python 1.0 inserted ``offset_type`` before ``index_type`` (cuDSS
    can take 64-bit row offsets); calling it with the earlier twelve
    arguments raises ``TypeError: matrix_create_csr() takes exactly 13
    positional arguments (12 given)``. The newer form is tried first and the
    outcome is remembered, so only the first call can pay for a failed
    attempt (an argument-count ``TypeError`` is raised before cuDSS is
    entered and has no side effect).
    """
    global _csr_takes_offset_type
    head = (m, n, nnz, crow.data_ptr(), 0, ccol.data_ptr(), cval.data_ptr())
    tail = (value_type, mtype, mview, _ev(cudss.IndexBase.ZERO))
    if _csr_takes_offset_type is not False:
        try:
            desc = cudss.matrix_create_csr(*head, CUDA_R_32I, CUDA_R_32I, *tail)
        except TypeError:
            if _csr_takes_offset_type:      # that form has worked before: a real error
                raise
            _csr_takes_offset_type = False
        else:
            _csr_takes_offset_type = True
            return desc
    return cudss.matrix_create_csr(*head, CUDA_R_32I, *tail)


# ============================================================================
# Errors
# ============================================================================

class CudssError(RuntimeError):
    """A cuDSS phase failed.

    Raised when a call into cuDSS fails while a solver is set up or while one
    of its phases (``ANALYSIS``, ``FACTORIZATION``, ``SOLVE``) runs. The
    original exception is chained as ``__cause__``. The solver state involved
    has been released when this is raised; the next solve builds a new one.

    An out-of-memory condition is not wrapped: it propagates as raised
    (``torch.OutOfMemoryError`` or nvmath's ``cuDSSError: ALLOC_FAILED``).

    Attributes
    ----------
    phase : str or None
        ``"setup"``, ``"ANALYSIS"``, ``"FACTORIZATION"`` or ``"SOLVE"``.
    """

    phase = None


class CudssFactorizationError(CudssError):
    """cuDSS completed a numeric factorization and reported it as failed.

    cuDSS returns from ``FACTORIZATION`` without an exception when, for
    instance, a Cholesky factorization meets a non-positive pivot; its
    ``INFO`` parameter is then non-zero and the factors (and any solution
    computed from them) are garbage. torch-sla reads ``INFO`` after every
    factorization and raises this error instead of returning such a solution.
    The solver state is released (cuDSS cannot reuse it).

    Attributes
    ----------
    info : int
        The ``INFO`` code cuDSS reported.
    matrix_type : str
        The matrix type the factorization was run with.
    """

    phase = "FACTORIZATION"
    info = None
    matrix_type = None


class _IndexDtypeError(TypeError, ValueError):
    """Index tensors that are not integer tensors (a ``TypeError`` and a ``ValueError``)."""


def _cudss_error(message, phase, cause=None):
    err = CudssError(message)
    err.phase = phase
    if cause is not None:
        err.__cause__ = cause
    return err


# ============================================================================
# Helpers
# ============================================================================

def _ev(member):
    """The integer of a binding enum member (an ``IntEnum``, an object with
    ``.value``, or a plain integer)."""
    return int(getattr(member, "value", member))


def _physical(t):
    """``t`` made physical (no lazy conjugate / negative bit) and contiguous.

    ``contiguous()`` alone keeps a lazy conjugate bit, and ``data_ptr()`` then
    addresses the unconjugated values.
    """
    from .._materialize import materialize_tensor
    return materialize_tensor(t, contiguous=True)


def _is_oom(exc):
    """Whether ``exc`` is an out-of-memory condition: a ``torch.OutOfMemoryError``
    or an error whose text contains ``ALLOC_FAILED`` or ``out of memory``."""
    for name in ("OutOfMemoryError",):
        for owner in (torch, getattr(torch, "cuda", None)):
            cls = getattr(owner, name, None) if owner is not None else None
            if isinstance(cls, type) and isinstance(exc, cls):
                return True
    text = str(exc).lower()
    return "alloc_failed" in text or "out of memory" in text


def _is_inference(t):
    probe = getattr(t, "is_inference", None)
    return bool(probe()) if probe is not None else False


def _square_size(shape):
    """``n`` of a square ``shape`` ``(n, n)`` of integers with ``n >= 1`` (``ValueError`` otherwise)."""
    try:
        m, n = shape
    except (TypeError, ValueError):
        raise ValueError(f"shape must be a pair (n, n), got {shape!r}") from None
    for d in (m, n):
        if isinstance(d, bool) or not isinstance(d, numbers.Integral):
            raise ValueError(f"shape must be a pair of integers, got {shape!r}")
    m, n = int(m), int(n)
    if m != n:
        raise ValueError(f"cuDSS needs a square matrix, got shape ({m}, {n})")
    if n < 1:
        raise ValueError(f"the matrix must have at least one row, got shape ({m}, {n})")
    return n


def _check_coo(val, row, col, n, *, bounds=True):
    """Validate a COO triple for an ``n x n`` cuDSS matrix.

    The checks without a device synchronisation always run; ``bounds=True``
    also checks that every index lies in ``[0, n)`` (one synchronisation).

    Raises
    ------
    TypeError
        A value dtype cuDSS does not support, or index tensors that are not
        integer tensors (that error is also a ``ValueError``).
    ValueError
        Inputs that are not one-dimensional, of unequal length or on different
        devices, host tensors (cuDSS reads device memory), an empty pattern,
        ``n`` above ``2**31 - 1``, or indices out of range.
    """
    for name, t in (("val", val), ("row", row), ("col", col)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
        if t.dim() != 1:
            raise ValueError(f"{name} must be one-dimensional, got shape {tuple(t.shape)}")
    if not (val.numel() == row.numel() == col.numel()):
        raise ValueError(
            f"val, row and col must have the same length, got "
            f"{val.numel()}, {row.numel()} and {col.numel()}")
    if not (val.device == row.device == col.device):
        raise ValueError(
            f"val, row and col must be on one device, got {val.device}, {row.device} "
            f"and {col.device}")
    if val.device.type != "cuda" and not _ALLOW_HOST_TENSORS:
        raise ValueError("cuDSS requires CUDA tensors")
    if val.dtype not in _DTYPE_MAP:
        raise TypeError(
            f"cuDSS backend does not support dtype {val.dtype}; "
            f"supported: {sorted(str(d) for d in _DTYPE_MAP)}")
    if row.dtype not in _INDEX_DTYPES or col.dtype not in _INDEX_DTYPES:
        raise _IndexDtypeError(
            f"row and col must be integer tensors, got {row.dtype} and {col.dtype}")
    if row.numel() == 0:
        raise ValueError("the matrix has no stored entries (empty pattern)")
    if n > _INT32_MAX:
        raise ValueError(f"cuDSS is called with 32-bit indices: n = {n} exceeds 2**31 - 1")
    if bounds:
        with _plain_tensors():
            lo_hi = torch.stack([row.min().long(), col.min().long(),
                                 row.max().long(), col.max().long()]).tolist()
        if min(lo_hi) < 0 or max(lo_hi) >= n:
            raise ValueError(
                f"indices out of range for shape ({n}, {n}): row in [{lo_hi[0]}, {lo_hi[2]}], "
                f"col in [{lo_hi[1]}, {lo_hi[3]}]")


def _normalise_matrix_type(matrix_type, dtype):
    """Lower-case and validate a matrix type.

    For a real dtype ``hermitian`` is ``symmetric`` and ``hpd`` is ``spd`` (the
    same matrices). For a complex dtype ``spd`` is ``hpd``, the only meaning a
    complex Cholesky factorization has: cuDSS 0.8 given the type SPD with
    complex values solves a different matrix without reporting an error
    (measured: relative error 0.06 to 0.15 on a Hermitian positive definite
    matrix, 1.5e-15 as HPD).
    """
    if not isinstance(matrix_type, str):
        raise ValueError(f"matrix_type must be a string, got {matrix_type!r}")
    mt = matrix_type.lower()
    if mt not in _VALID_MATRIX_TYPES:
        raise ValueError(
            f"Unknown matrix_type {matrix_type!r}; "
            f"expected one of {list(_VALID_MATRIX_TYPES) + ['auto']}"
        )
    if dtype.is_complex:
        mt = {"spd": "hpd"}.get(mt, mt)
    else:
        mt = {"hermitian": "symmetric", "hpd": "spd"}.get(mt, mt)
    return mt


def _freeze_config(config):
    """A hashable form of a solver configuration.

    ``config`` is ``None``, a :class:`~torch_sla.CudssOptions` (its
    :meth:`~torch_sla.CudssOptions.to_config`), a mapping ``{ConfigParam name:
    value}`` or a sequence of ``(ConfigParam name, value)`` pairs; names are cuDSS
    ``ConfigParam`` member names (``"IR_N_STEPS"``, or an enum member of the
    binding) or the reserved ``"THREADING_LIB"`` (the path of the threading
    layer, a ``str`` or ``os.PathLike``). The result is a tuple of ``(NAME,
    value)`` pairs: mapping items sorted by the upper-cased name, sequences in
    their order.

    Raises ``ValueError`` for a name given twice (case-insensitively,
    ``THREADING_LIB`` included), a ``bool`` value, a non-finite float, an empty
    or non-path ``THREADING_LIB`` and an unhashable value.
    """
    if config is None:
        return ()
    from .cudss_options import THREADING_LIB, CudssOptions, config_name
    if isinstance(config, CudssOptions):
        return config.to_config()
    if isinstance(config, Mapping):
        items = sorted(config.items(), key=lambda kv: str(config_name(kv[0])).upper())
    else:
        try:
            items = list(config)
        except TypeError:
            raise ValueError(
                "config must be None, a mapping of cuDSS ConfigParam names to values or a "
                f"sequence of (name, value) pairs, got {type(config).__name__}") from None
    frozen = []
    seen = set()
    for item in items:
        try:
            name, value = item
        except (TypeError, ValueError):
            raise ValueError(f"config entries must be (name, value) pairs, got {item!r}") from None
        name = config_name(name)
        if not isinstance(name, str) or not name:
            raise ValueError(f"config names must be cuDSS ConfigParam names, got {name!r}")
        name = name.upper()
        if name in seen:
            raise ValueError(f"the cuDSS configuration names {name} more than once")
        seen.add(name)
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"config value of {name} must be a number, not a bool: {value!r}")
        if name == THREADING_LIB:
            try:
                value = os.fspath(value)
            except TypeError:
                raise ValueError(f"{THREADING_LIB} must be a path, got {value!r}") from None
            if not isinstance(value, str) or not value:
                raise ValueError(f"{THREADING_LIB} must be a non-empty path, got {value!r}")
        elif isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
            raise ValueError(f"config value of {name} must be finite, got {value!r}")
        try:
            hash(value)
        except TypeError:
            raise ValueError(f"config value of {name} must be hashable, got {value!r}") from None
        frozen.append((name, value))
    return tuple(frozen)


def _enum_value(cudss, name, value):
    """The integer of the binding's enum member an option string stands for.

    ``ValueError`` for a parameter that takes no string or an unknown string;
    :class:`CudssError` when the binding lacks the enum or the member.
    """
    from .cudss_options import ENUM_PARAMS
    spec = ENUM_PARAMS.get(name)
    if spec is None:
        raise ValueError(f"cuDSS parameter {name} takes a number, got {value!r}")
    enum_name, members = spec
    member_name = members.get(value)
    if member_name is None:
        raise ValueError(
            f"unknown value {value!r} for cuDSS parameter {name}; expected one of {sorted(members)}")
    enum_cls = getattr(cudss, enum_name, None)
    member = getattr(enum_cls, member_name, None) if enum_cls is not None else None
    if member is None:
        raise _cudss_error(
            f"this cuDSS binding has no {enum_name}.{member_name} (needed for {name}={value!r})",
            "setup")
    return _ev(member)


def _resolve_config(cudss, frozen):
    """The threading-layer path and ``[(ConfigParam member, one-element NumPy
    buffer)]`` for ``config_set``: ``(path or None, params)``.

    The reserved name ``THREADING_LIB`` gives the path (a non-empty string).
    String values of the enum-valued parameters (``PIVOT_TYPE``,
    ``PIVOT_EPSILON_ALG``, ``MATCHING_ALG``, ``REORDERING_ALG``) are the
    lower-case option strings of :class:`~torch_sla.CudssOptions`, resolved to
    the binding's enum members here.

    Raises ``ValueError`` for an unknown name or option string, and for a value
    the parameter's dtype cannot hold exactly: a ``bool``, a non-integral number
    or one out of range for an integer parameter, a non-number or a value that
    is not finite (also after the conversion to the parameter's dtype) for a
    floating-point one; :class:`CudssError` for an enum member the binding
    lacks. Nothing is created here, so nothing needs releasing.
    """
    from .cudss_options import THREADING_LIB, finite_float
    resolved = []
    library = None
    with _LOCK:
        for name, value in frozen:
            if name == THREADING_LIB:
                try:
                    value = os.fspath(value)
                except TypeError:
                    value = None
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{THREADING_LIB} must be the path of the threading layer, "
                                     f"got {value!r}")
                library = value
                continue
            param = getattr(cudss.ConfigParam, name, None)
            if param is None:
                raise ValueError(f"unknown cuDSS configuration parameter {name!r}")
            if isinstance(value, str):
                value = _enum_value(cudss, name, value)
            dtype = np.dtype(cudss.get_config_param_dtype(param))
            if np.issubdtype(dtype, np.integer):
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
                    raise ValueError(f"cuDSS parameter {name} takes an integer, got {value!r}")
                info = np.iinfo(dtype)
                if not info.min <= int(value) <= info.max:
                    raise ValueError(
                        f"cuDSS parameter {name} takes an integer in [{info.min}, {info.max}], "
                        f"got {value!r}")
            elif (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                    or finite_float(value) is None):
                raise ValueError(f"cuDSS parameter {name} takes a finite number, got {value!r}")
            buf = np.zeros(1, dtype=dtype)
            try:
                with np.errstate(over="ignore"):
                    buf[0] = value
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"cuDSS parameter {name} cannot take {value!r}: {exc}") from None
            if np.issubdtype(dtype, np.inexact) and not np.isfinite(buf[0]):
                raise ValueError(f"cuDSS parameter {name} cannot take {value!r}: it overflows {dtype}")
            resolved.append((param, buf))
    return library, resolved


def _device_context(device):
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        return torch.cuda.device(index)
    return contextlib.nullcontext()


@contextlib.contextmanager
def _plain_tensors():
    """Tensors made here are ordinary tensors without autograd history, also
    inside a ``torch.inference_mode()`` block."""
    with torch.inference_mode(False), torch.no_grad():
        yield


def _quietly(fn, *args):
    try:
        fn(*args)
    except Exception:  # noqa: BLE001 -- releasing must not raise (e.g. CUDA context gone at exit)
        pass


class _Resources:
    """The cuDSS objects of one engine, as the finaliser sees them (not the engine)."""

    __slots__ = ("cudss", "device", "handle", "config", "data", "matrix",
                 "scratch_x", "scratch_b", "keep")

    def __init__(self, cudss, device):
        self.cudss = cudss
        self.device = device
        self.handle = None
        self.config = None
        self.data = None
        self.matrix = None
        self.scratch_x = None
        self.scratch_b = None
        self.keep = None     # tensors cuDSS points at; alive until the descriptors are gone


def _destroy_steps(res):
    cudss = res.cudss
    if res.scratch_x is not None:
        desc, res.scratch_x = res.scratch_x, None
        _quietly(cudss.matrix_destroy, desc)
    if res.scratch_b is not None:
        desc, res.scratch_b = res.scratch_b, None
        _quietly(cudss.matrix_destroy, desc)
    if res.data is not None:
        data, res.data = res.data, None
        _quietly(cudss.data_destroy, res.handle, data)
    if res.config is not None:
        config, res.config = res.config, None
        _quietly(cudss.config_destroy, config)
    if res.matrix is not None:
        matrix, res.matrix = res.matrix, None
        _quietly(cudss.matrix_destroy, matrix)
    if res.handle is not None:
        handle, res.handle = res.handle, None
        _quietly(cudss.destroy, handle)


def _destroy(res):
    """Destroy an engine's cuDSS objects (idempotent; never raises).

    Order: the scratch descriptors, ``data_destroy``, ``config_destroy``,
    ``matrix_destroy`` of the matrix, ``destroy`` of the handle. Errors are
    swallowed: at interpreter exit the CUDA context may already be gone.
    """
    lock = contextlib.nullcontext() if sys.is_finalizing() else _LOCK
    with lock:
        try:
            with _device_context(res.device):
                _destroy_steps(res)
        except Exception:  # noqa: BLE001 -- e.g. no CUDA context any more
            _destroy_steps(res)
        res.keep = None


# ============================================================================
# CudssEngine: one live cuDSS solver
# ============================================================================

class CudssEngine:
    """One live cuDSS solver: the analysis and the factors of one matrix.

    Internal class shared by :data:`torch_sla.CUDSS_CACHE`,
    :class:`torch_sla.SparseFactorization` and the tests. Build one with
    :meth:`from_coo`; then :meth:`factorize` (analysis on first use, numeric
    factorization always), :meth:`solve` any number of times,
    :meth:`set_values` + :meth:`factorize` for new values of the same pattern,
    and :meth:`free` (or let the finaliser do it).

    Everything the engine does with tensors runs under ``torch.no_grad()`` on
    detached inputs and never records or keeps a graph. Its own tensors are
    ordinary tensors also when it is used inside ``torch.inference_mode()``.

    Attributes
    ----------
    n : int
        Order of the matrix.
    dtype : torch.dtype
        Value dtype (float32, float64, complex64 or complex128).
    device : torch.device
        Device of the engine's tensors.
    matrix_type : str
        Normalised matrix type: ``general``, ``symmetric``, ``spd`` (real dtypes
        only), ``hermitian`` or ``hpd`` (complex dtypes only; a complex ``spd``
        becomes ``hpd``).
    config : tuple
        The frozen configuration, ``((ConfigParam name, value), ...)``.
    nnz : int
        Number of COO entries :meth:`set_values` expects.
    nnz_csr : int
        Number of stored entries after duplicates are merged.
    crow, ccol : torch.Tensor
        int32 CSR pattern cuDSS points at.
    cval : torch.Tensor
        ``[nnz_csr]`` values cuDSS points at; updated in place.
    generation : int
        0 before the first factorization, +1 at every numeric factorization.
    dirty : bool
        ``cval`` changed since the last factorization (also before the first one).
    freed : bool
        The cuDSS objects were destroyed; the engine cannot be used any more.
    """

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_coo(cls, val, row, col, shape, matrix_type, *, config=None):
        """Build an engine for the COO matrix ``(val, row, col, shape)``.

        Validates the input once, computes the CSR pattern and the map of COO
        entries to CSR slots (duplicates are summed, as ``coalesce()`` does),
        creates the cuDSS handle, configuration, data and matrix descriptors.
        Neither the analysis nor the factorization runs here.

        Parameters
        ----------
        val : torch.Tensor
            ``[nnz]`` values (float32, float64, complex64 or complex128).
        row, col : torch.Tensor
            ``[nnz]`` integer indices in ``[0, n)``.
        shape : tuple of int
            ``(n, n)``.
        matrix_type : str
            ``general``, ``symmetric``, ``spd``, ``hermitian``, ``hpd`` or ``auto``.
            The symmetric and Hermitian types read the lower triangle only.
        config : CudssOptions, mapping or sequence of pairs, optional
            cuDSS settings: a :class:`~torch_sla.CudssOptions` or raw
            ``{ConfigParam name: value}``, applied with ``config_set`` once at
            construction. The reserved name ``"THREADING_LIB"`` installs cuDSS's
            threading layer from that path (``set_threading_layer`` right after
            ``create()``, before any ``config_set``).

        Returns
        -------
        CudssEngine

        Raises
        ------
        TypeError
            Unsupported value dtype, or index tensors that are not integer
            tensors (that error is also a ``ValueError``).
        ValueError
            A shape that is not square, inputs that are not one-dimensional, of
            unequal length or on different devices, host tensors (cuDSS reads
            device memory), an empty pattern, indices out of range, ``n`` or the
            number of stored entries above ``2**31 - 1``, an unknown matrix type,
            configuration parameter or option string; ``host_nthreads`` without
            a threading layer.
        CudssError
            cuDSS failed while the solver was set up (also a ``config_set`` or
            ``set_threading_layer`` call that raised, and an enum member the
            binding lacks); nothing stays allocated.
        """
        n = _square_size(shape)
        _check_coo(val, row, col, n, bounds=True)
        nnz = row.numel()
        device = val.device
        if isinstance(matrix_type, str) and matrix_type.lower() == "auto":
            matrix_type = detect_matrix_type(val, row, col, (n, n))
        mtype = _normalise_matrix_type(matrix_type, val.dtype)
        frozen = _freeze_config(config)
        cudss, mtype_map = _load_cudss()
        library, params = _resolve_config(cudss, frozen)

        with _plain_tensors():
            key = row.long() * n + col.long()
            sorted_key, order = torch.sort(key, stable=True)
            unique, counts = torch.unique_consecutive(sorted_key, return_counts=True)
            nnz_csr = int(unique.numel())
            if nnz_csr > _INT32_MAX:
                raise ValueError(
                    f"cuDSS is called with 32-bit indices: {nnz_csr} stored entries exceed 2**31 - 1")
            ccol = (unique % n).to(torch.int32)
            crow = torch.zeros(n + 1, dtype=torch.int32, device=device)
            crow[1:] = torch.cumsum(torch.bincount(unique // n, minlength=n), 0)
            slot = None
            if nnz_csr != nnz:
                slot = torch.repeat_interleave(torch.arange(nnz_csr, device=device), counts)
            del key, sorted_key, unique, counts

        self = object.__new__(cls)
        self.n = n
        self.dtype = val.dtype
        self.device = device
        self.matrix_type = mtype
        self.config = frozen
        self.nnz = nnz
        self.nnz_csr = nnz_csr
        self.crow = crow
        self.ccol = ccol
        self._order = order
        self._slot = slot
        self.generation = 0
        self.dirty = True
        self.freed = False
        self.n_analyses = 0
        self.n_factorizations = 0
        self.n_solves = 0
        self.analysis_seconds = None
        self.factorization_seconds = None
        self._analysed = False
        self._twin = None
        self._twin_generation = None
        self._cudss = cudss
        self._mtype_map = mtype_map
        self._value_type = _DTYPE_MAP[val.dtype]
        self._res = None
        self._finalizer = None
        with _plain_tensors():
            self.cval = self._csr_values(val)
            self._scratch_x = torch.zeros(1, n, dtype=val.dtype, device=device)
            self._scratch_b = torch.zeros(1, n, dtype=val.dtype, device=device)
        self._construct(params, library)
        return self

    def _construct(self, params, library=None):
        cudss = self._cudss
        res = _Resources(cudss, self.device)
        res.keep = (self.crow, self.ccol, self.cval, self._scratch_x, self._scratch_b)
        self._res = res
        self._finalizer = weakref.finalize(self, _destroy, res)
        try:
            with _LOCK, _device_context(self.device):
                res.handle = cudss.create()
                if library is not None:
                    # the threading layer goes in before any configuration
                    cudss.set_threading_layer(res.handle, library)
                if self._on_cuda:
                    cudss.set_stream(res.handle, self._stream())
                res.config = cudss.config_create()
                res.data = cudss.data_create(res.handle)
                mtype, mview = self._mtype_map[self.matrix_type]
                res.matrix = _create_csr(cudss, self.n, self.n, self.nnz_csr, self.crow, self.ccol,
                                         self.cval, self._value_type, mtype, mview)
                for param, buf in params:
                    cudss.config_set(res.config, _ev(param), buf.ctypes.data, buf.nbytes)
                layout = _ev(cudss.Layout.COL_MAJOR)
                res.scratch_x = cudss.matrix_create_dn(
                    self.n, 1, self.n, self._scratch_x.data_ptr(), self._value_type, layout)
                res.scratch_b = cudss.matrix_create_dn(
                    self.n, 1, self.n, self._scratch_b.data_ptr(), self._value_type, layout)
        except BaseException as exc:
            self.free()
            if not isinstance(exc, Exception) or _is_oom(exc):
                raise
            raise _cudss_error(f"cuDSS failed while setting up the solver: {exc}", "setup", exc) from exc

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    @property
    def _on_cuda(self):
        return self.device.type == "cuda"

    def _stream(self):
        return torch.cuda.current_stream(self.device).cuda_stream

    def _csr_values(self, val):
        """CSR values of COO values ``val`` (resolved before the gather)."""
        from .._materialize import materialize_tensor
        v = materialize_tensor(val.detach())[self._order]
        if self._slot is not None:
            v = torch.zeros(self.nnz_csr, dtype=self.dtype, device=self.device).index_add_(
                0, self._slot, v)
        return v.contiguous()

    def _check_alive(self):
        if self.freed:
            raise RuntimeError(
                "this cuDSS solver was freed (by free(), a failed phase or the cache); "
                "build a new one")

    def _execute(self, phase_name, x_desc=None, b_desc=None, free_on_error=True):
        """Run one cuDSS phase; on any failure the engine is freed (unless the
        caller does it, ``free_on_error=False``) and the error is re-raised (as
        ``CudssError`` unless it is an out-of-memory condition)."""
        cudss, res = self._cudss, self._res
        try:
            phase = _ev(getattr(cudss.Phase, phase_name))
            if self._on_cuda:
                cudss.set_stream(res.handle, self._stream())
            t0 = time.perf_counter()
            cudss.execute(res.handle, phase, res.config, res.data, res.matrix,
                          res.scratch_x if x_desc is None else x_desc,
                          res.scratch_b if b_desc is None else b_desc)
            if self._on_cuda:
                torch.cuda.synchronize(self.device)
            return time.perf_counter() - t0
        except BaseException as exc:
            if free_on_error:
                self.free()
            if not isinstance(exc, Exception) or _is_oom(exc):
                raise
            raise _cudss_error(f"cuDSS {phase_name.lower()} failed (phase {phase_name}): {exc}",
                               phase_name, exc) from exc

    def _data_get(self, param, buf):
        written = np.zeros(1, dtype=np.uint64)
        self._cudss.data_get(self._res.handle, self._res.data, _ev(param), buf.ctypes.data,
                             buf.nbytes, written.ctypes.data)
        return buf

    def _data_get_int(self, name, dtype):
        """A non-negative integer data parameter, or None (missing, failed, negative)."""
        param = getattr(self._cudss.DataParam, name, None)
        if param is None:
            return None
        try:
            value = int(self._data_get(param, np.zeros(1, dtype=dtype))[0])
        except Exception:  # noqa: BLE001 -- "cuDSS gives nothing"
            return None
        return value if value >= 0 else None

    def _memory_estimate(self):
        """Permanent device memory cuDSS estimates (``MEMORY_ESTIMATES`` entry 0), or None."""
        param = getattr(self._cudss.DataParam, "MEMORY_ESTIMATES", None)
        if param is None:
            return None
        try:
            value = int(self._data_get(param, np.zeros(16, dtype=np.uint64))[0])
        except Exception:  # noqa: BLE001
            return None
        return value if value < 2 ** 62 else None

    def _own_bytes(self):
        tensors = (self.crow, self.ccol, self.cval, self._order, self._slot,
                   self._scratch_x, self._scratch_b)
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)

    # ------------------------------------------------------------------ #
    # values and factorization
    # ------------------------------------------------------------------ #
    def set_values(self, val_coo):
        """Load new COO values (same pattern, same entry order as ``from_coo``).

        Parameters
        ----------
        val_coo : torch.Tensor
            ``[nnz]`` values of the engine's dtype and device.

        Returns
        -------
        bool
            ``False`` if the engine was factorised, is not dirty and the values
            equal the current ones (nothing changes); else ``True``: the values
            were copied into the buffer cuDSS points at and the engine is dirty.

        Raises
        ------
        ValueError
            Wrong dtype, device or number of entries.
        RuntimeError
            The engine was freed.
        """
        with _LOCK:
            self._check_alive()
            if not isinstance(val_coo, torch.Tensor):
                raise TypeError(f"values must be a torch.Tensor, got {type(val_coo).__name__}")
            if val_coo.dtype != self.dtype:
                raise ValueError(f"values must have dtype {self.dtype}, got {val_coo.dtype}")
            if val_coo.device != self.device:
                raise ValueError(f"values must be on {self.device}, got {val_coo.device}")
            if val_coo.dim() != 1 or val_coo.numel() != self.nnz:
                raise ValueError(
                    f"values must have shape [{self.nnz}], got {tuple(val_coo.shape)}")
            with _plain_tensors():
                new = self._csr_values(val_coo)
                if self.generation > 0 and not self.dirty and torch.equal(new, self.cval):
                    return False
                self.cval.copy_(new)
            self.dirty = True
            return True

    def factorize(self):
        """Analysis (first call only), then the numeric factorization (always).

        Raises
        ------
        CudssFactorizationError
            cuDSS reported ``INFO != 0``; the engine is freed.
        CudssError
            A phase raised; the engine is freed. (An out-of-memory condition is
            re-raised unchanged, also after freeing the engine.)
        RuntimeError
            The engine was freed before.
        """
        with _LOCK:
            self._check_alive()
            with _plain_tensors(), _device_context(self.device):
                if not self._analysed:
                    seconds = self._execute("ANALYSIS")
                    self._analysed = True
                    self.n_analyses += 1
                    self.analysis_seconds = seconds
                seconds = self._execute("FACTORIZATION")
                try:
                    code = int(self._data_get(self._cudss.DataParam.INFO, np.zeros(1, dtype=np.int32))[0])
                except BaseException as exc:
                    self.free()
                    if not isinstance(exc, Exception) or _is_oom(exc):
                        raise
                    raise _cudss_error(f"cuDSS factorization (phase FACTORIZATION): reading INFO "
                                       f"failed: {exc}", "FACTORIZATION", exc) from exc
                if code != 0:
                    self.free()
                    hint = ""
                    if self.matrix_type in ("spd", "hpd"):
                        hint = (" The matrix is probably not positive definite: factorise it as "
                                "'symmetric' / 'hermitian' (LDL^T / LDL^H) or 'general' (LU).")
                    err = CudssFactorizationError(
                        f"cuDSS reported a failed factorization (phase FACTORIZATION, INFO = {code}) "
                        f"for a matrix of type '{self.matrix_type}' (n = {self.n}); the solver was "
                        f"released.{hint}")
                    err.info = code
                    err.matrix_type = self.matrix_type
                    raise err
                self.generation += 1
                self.dirty = False
                self.n_factorizations += 1
                self.factorization_seconds = seconds

    # ------------------------------------------------------------------ #
    # solving
    # ------------------------------------------------------------------ #
    def solve(self, B, *, adjoint=False):
        """Solve ``A X = B`` (or ``A^H X = B``) with the current factors.

        Parameters
        ----------
        B : torch.Tensor
            ``[K, n]``: row ``k`` is right-hand side ``k`` (cuDSS's column-major
            ``[n, K]``), of the engine's dtype and device.
        adjoint : bool
            Solve with ``A^H``. Hermitian types and real symmetric matrices use
            the same factors; a complex symmetric matrix conjugates the
            right-hand side and the result; a general matrix uses a second engine
            for ``A^H`` (the twin), built at the first adjoint solve.

        Returns
        -------
        torch.Tensor
            ``X``, a new ``[K, n]`` contiguous tensor.

        Raises
        ------
        RuntimeError
            The engine was freed, has never been factorised, or its values
            changed since the last factorization.
        ValueError
            ``B`` has a wrong shape, dtype or device.
        CudssError
            The SOLVE phase failed; the engine is freed.
        """
        with _LOCK:
            self._check_alive()
            if self.generation == 0:
                raise RuntimeError("the cuDSS solver has not been factorised yet; call factorize()")
            if self.dirty:
                raise RuntimeError(
                    "the values changed since the last factorization; call factorize() first")
            if not isinstance(B, torch.Tensor):
                raise TypeError(f"B must be a torch.Tensor, got {type(B).__name__}")
            if B.dim() != 2 or B.shape[1] != self.n:
                raise ValueError(f"B must have shape [K, {self.n}], got {tuple(B.shape)}")
            if B.dtype != self.dtype:
                raise ValueError(f"B must have dtype {self.dtype}, got {B.dtype}")
            if B.device != self.device:
                raise ValueError(f"B must be on {self.device}, got {B.device}")
            with _plain_tensors():
                if B.shape[0] == 0:
                    return torch.empty(0, self.n, dtype=self.dtype, device=self.device)
                if adjoint:
                    if self.matrix_type == "general":
                        return self._twin_solve(B)
                    if self.matrix_type == "symmetric" and self.dtype.is_complex:
                        return torch.conj_physical(self._solve(torch.conj_physical(B.detach())))
                return self._solve(B)

    def _solve(self, B):
        """One SOLVE phase. Any failure in it (buffers, descriptors, ``execute``)
        destroys the per-solve descriptors, then frees the engine; an
        out-of-memory condition is re-raised unchanged, anything else as
        ``CudssError``."""
        cudss = self._cudss
        descs = []
        with _device_context(self.device):
            try:
                try:
                    B = _physical(B.detach())
                    K = B.shape[0]
                    X = torch.empty(K, self.n, dtype=self.dtype, device=self.device)
                    layout = _ev(cudss.Layout.COL_MAJOR)
                    descs.append(cudss.matrix_create_dn(self.n, K, self.n, B.data_ptr(),
                                                        self._value_type, layout))
                    descs.append(cudss.matrix_create_dn(self.n, K, self.n, X.data_ptr(),
                                                        self._value_type, layout))
                except BaseException as exc:
                    if not isinstance(exc, Exception) or _is_oom(exc):
                        raise
                    raise _cudss_error(f"cuDSS solve failed (phase SOLVE) while its dense "
                                       f"descriptors were created: {exc}", "SOLVE", exc) from exc
                b_desc, x_desc = descs
                self._execute("SOLVE", x_desc, b_desc, free_on_error=False)
            except BaseException:
                while descs:
                    _quietly(cudss.matrix_destroy, descs.pop())
                self.free()
                raise
            finally:
                while descs:
                    _quietly(cudss.matrix_destroy, descs.pop())
        self.n_solves += 1
        return X

    def _build_twin(self):
        """A general engine for ``A^H``: the transposed pattern with conjugated values."""
        with _plain_tensors():
            rows = torch.repeat_interleave(
                torch.arange(self.n, device=self.device), (self.crow[1:] - self.crow[:-1]).long())
            cols = self.ccol.long()
            vals = torch.conj_physical(self.cval)
        return CudssEngine.from_coo(vals, cols, rows, (self.n, self.n), "general", config=self.config)

    def _twin_solve(self, B):
        twin = self._twin
        try:
            if twin is None or twin.freed:
                twin = self._build_twin()
                self._twin = twin
                self._twin_generation = None
            elif self._twin_generation != self.generation:
                with _plain_tensors():
                    twin.set_values(torch.conj_physical(self.cval))
            if self._twin_generation != self.generation:
                twin.factorize()
                self._twin_generation = self.generation
            X = twin._solve(B)
            self.n_solves += 1
            return X
        except BaseException:
            # A twin that cannot be built, factorised or used is dropped; the
            # owner stays usable for forward solves.
            if twin is not None:
                twin.free()
            self._twin = None
            self._twin_generation = None
            raise

    # ------------------------------------------------------------------ #
    # information and release
    # ------------------------------------------------------------------ #
    def info(self):
        """Statistics of the engine.

        Returns
        -------
        dict
            ``matrix_type``, ``n``, ``nnz`` (stored entries after duplicates are
            merged), ``factor_nnz`` and ``npivots`` (``None`` where cuDSS gives
            nothing), ``device_memory_bytes`` (always an ``int``: cuDSS's
            permanent device estimate -- or ``factor_nnz * itemsize`` when that
            is unknown, or 0 -- plus the engine's own tensors and the twin's
            memory), ``generation``, ``analysis_seconds``,
            ``factorization_seconds`` (the last one) and ``has_twin``.
        """
        with _LOCK:
            factor_nnz = npivots = estimate = None
            alive = not self.freed and self._res is not None
            if alive and self._analysed:
                with _device_context(self.device):
                    factor_nnz = self._data_get_int("LU_NNZ", np.int64)
                    if self.generation > 0:
                        npivots = self._data_get_int("NPIVOTS", np.int32)
                    estimate = self._memory_estimate()
            if estimate is None:
                itemsize = torch.empty(0, dtype=self.dtype).element_size()
                estimate = factor_nnz * itemsize if factor_nnz is not None else 0
            own = self._own_bytes() if alive else 0
            if self._twin is not None and self._twin.freed:
                self._twin = None
                self._twin_generation = None
            twin = self._twin
            twin_bytes = twin.info()["device_memory_bytes"] if twin is not None else 0
            return {
                "matrix_type": self.matrix_type,
                "n": self.n,
                "nnz": self.nnz_csr,
                "factor_nnz": factor_nnz,
                "npivots": npivots,
                "device_memory_bytes": int(estimate) + int(own) + int(twin_bytes),
                "generation": self.generation,
                "analysis_seconds": self.analysis_seconds,
                "factorization_seconds": self.factorization_seconds,
                "has_twin": twin is not None,
            }

    def npivots(self):
        """cuDSS's count of perturbed pivots of the last factorization (one
        ``data_get`` of ``NPIVOTS``), or ``None`` when it is unknown (not
        factorised yet, freed, or cuDSS gives nothing)."""
        with _LOCK:
            if self.freed or self._res is None or self.generation == 0:
                return None
            with _device_context(self.device):
                return self._data_get_int("NPIVOTS", np.int32)

    def free(self):
        """Destroy the cuDSS objects and release the engine's buffers now.

        Idempotent, safe after a failed construction, never raises (errors of a
        CUDA context that is already gone at interpreter exit are swallowed).
        """
        lock = contextlib.nullcontext() if sys.is_finalizing() else _LOCK
        with lock:
            twin = getattr(self, "_twin", None)
            self._twin = None
            if twin is not None:
                twin.free()
            finalizer = getattr(self, "_finalizer", None)
            if finalizer is not None:
                finalizer()
            self.freed = True
            # the buffers cuDSS pointed at can go now that the descriptors are gone
            self.cval = None
            self.crow = None
            self.ccol = None
            self._order = None
            self._slot = None
            self._scratch_x = None
            self._scratch_b = None

    def __repr__(self):
        return (f"CudssEngine(n={self.n}, nnz={self.nnz_csr}, dtype={self.dtype}, "
                f"device={self.device}, matrix_type={self.matrix_type!r}, "
                f"generation={self.generation}, freed={self.freed})")


# ============================================================================
# Auto matrix-type detection
# ============================================================================

def detect_matrix_type(val, row, col, shape):
    """Return the most specialised cuDSS matrix-type string the matrix
    satisfies. Specialisation order is

        general -> symmetric -> spd               (real)
        general -> symmetric -> hermitian -> hpd  (complex)

    Picking the most specialised label lets cuDSS use the cheapest
    factorisation (Cholesky / LDL^H instead of LU). The positive-definiteness
    test is Gershgorin-based (sufficient, not necessary); a Cholesky
    factorization that fails nevertheless raises
    :class:`CudssFactorizationError`.

    Backend-internal wrapper around
    :meth:`torch_sla.SparseTensor.detect_matrix_type`; kept as a free
    function so :func:`nvmath_solve` can resolve ``matrix_type='auto'``
    without going through the SparseTensor API.
    """
    from ..sparse_tensor import SparseTensor
    return SparseTensor(val.detach(), row, col, shape).detect_matrix_type()


# ============================================================================
# Solve
# ============================================================================

def nvmath_solve(val, row, col, shape, b, matrix_type="general", *, adjoint=False, config=None,
                 info=None):
    """Solve the sparse linear system ``A x = b`` (or ``A^H x = b``) with cuDSS.

    The cuDSS solver comes from :data:`torch_sla.CUDSS_CACHE`: the analysis
    and the factors of a pattern are kept, so a repeated solve with the same
    matrix runs only the SOLVE phase, and new values of a known pattern only
    the numeric factorization. With the cache disabled every call analyses,
    factorises and solves, as in torch-sla 0.4.1.

    Parameters
    ----------
    val : torch.Tensor
        ``[nnz]`` non-zero values (CUDA). Real or complex.
    row, col : torch.Tensor
        ``[nnz]`` COO row and column indices (CUDA). Duplicates are summed.
    shape : tuple of (int, int)
        Matrix dimensions; must be square.
    b : torch.Tensor
        Right-hand side ``[n]`` or ``[n, nrhs]`` of ``val``'s dtype (CUDA).
    matrix_type : str
        ``general``, ``symmetric``, ``spd``, ``hermitian``, ``hpd`` or ``auto``
        (inspects the matrix and picks the most specialised type).
    adjoint : bool, optional
        Solve ``A^H x = b`` for the matrix given by ``val`` (pass the forward
        values, not conjugated ones). A general matrix uses a cache entry of
        its own for ``A^H``.
    config : CudssOptions, mapping or sequence of pairs, optional
        cuDSS settings (a :class:`~torch_sla.CudssOptions` or raw
        ``{ConfigParam name: value}``); part of the cache key.
    info : dict, optional
        If given, ``info["npivots"]`` is set to cuDSS's count of perturbed pivots
        of the factorization used (``None`` if unknown). Reading it is one
        binding call, made only when ``info`` is given.

    Returns
    -------
    torch.Tensor
        Solution ``x`` with the shape of ``b``.

    Raises
    ------
    CudssFactorizationError
        cuDSS reported the factorization as failed (``INFO != 0``), e.g. a
        Cholesky factorization of a matrix that is not positive definite.
    CudssError
        A cuDSS phase failed.
    ValueError
        Shapes, devices or indices that do not fit.
    """
    n = _square_size(shape)
    config = _freeze_config(config)                # options are checked before any work
    auto = isinstance(matrix_type, str) and matrix_type.lower() == "auto"
    _check_coo(val, row, col, n, bounds=auto)      # the lease checks the bounds on a miss
    if auto:
        matrix_type = detect_matrix_type(val, row, col, (n, n))
    mtype = _normalise_matrix_type(matrix_type, val.dtype)
    if not isinstance(b, torch.Tensor):
        raise TypeError(f"b must be a torch.Tensor, got {type(b).__name__}")
    if b.dim() not in (1, 2) or b.shape[0] != n:
        raise ValueError(f"b must have shape [{n}] or [{n}, nrhs], got {tuple(b.shape)}")
    if b.dtype != val.dtype:
        raise ValueError(f"b must have the dtype of the values ({val.dtype}), got {b.dtype}")
    if b.device != val.device:
        raise ValueError(f"b must be on the device of the values ({val.device}), got {b.device}")
    one = b.dim() == 1
    B = b.unsqueeze(0) if one else b.t()        # [K, n]: cuDSS's column-major [n, K]

    from .cudss_cache import CUDSS_CACHE
    if adjoint and mtype == "general":
        # A^H is a system of its own: transposed pattern, conjugated values.
        with _plain_tensors():
            val_h = torch.conj_physical(val.detach()) if val.is_complex() else val.detach()
        with CUDSS_CACHE.lease(val_h, col, row, (n, n), "general", config) as engine:
            X = engine.solve(B)
            if info is not None:
                info["npivots"] = engine.npivots()
    else:
        with CUDSS_CACHE.lease(val, row, col, (n, n), mtype, config) as engine:
            X = engine.solve(B, adjoint=adjoint)
            if info is not None:
                info["npivots"] = engine.npivots()
    return X[0] if one else X.t().contiguous()


def nvmath_factor_solve_many(val, row, col, shape, build_rhs,
                              n_chunks, gather_per_chunk,
                              matrix_type="general"):
    """Factor A once via cuDSS, then solve A X = E for each E chunk.

    Used by :class:`DetAdjoint.backward` on CUDA: we need n_uc solves of
    ``A^T y = e_c`` and want to share the factorisation across all of them.
    The whole sequence runs under one lease of :data:`torch_sla.CUDSS_CACHE`:
    the analysis and the factorization run at most once (not at all when the
    cache already holds the matrix), then one SOLVE per chunk. The cache lock
    is not held while the callbacks run.

    Parameters
    ----------
    val, row, col, shape : COO triple on CUDA + matrix dimensions.
    build_rhs : callable ``i -> (E_chunk, meta)``. ``E_chunk`` is a
        ``[m, width]`` CUDA tensor (one column per RHS). ``meta`` is an
        opaque object passed back to ``gather_per_chunk``.
    n_chunks : number of times to call ``build_rhs`` (0: nothing happens).
    gather_per_chunk : callable ``(X_chunk, meta) -> None``. ``X_chunk``
        is the ``[m, width]`` solution; the gatherer is expected to slice
        out whatever entries the caller needs and store them.
    matrix_type : str, optional
        cuDSS matrix type (``"general"`` by default, or ``"auto"``).

    Notes
    -----
    Each chunk only pays the SOLVE phase cost, which for sparse LU is
    O(nnz(L) + nnz(U)) per RHS column.
    """
    n_chunks = int(n_chunks)
    if n_chunks <= 0:
        return
    n = _square_size(shape)
    auto = isinstance(matrix_type, str) and matrix_type.lower() == "auto"
    _check_coo(val, row, col, n, bounds=auto)      # the lease checks the bounds on a miss
    if auto:
        matrix_type = detect_matrix_type(val, row, col, (n, n))
    mtype = _normalise_matrix_type(matrix_type, val.dtype)

    from .cudss_cache import CUDSS_CACHE
    with CUDSS_CACHE.lease(val, row, col, (n, n), mtype) as engine:
        for i in range(n_chunks):
            E_chunk, meta = build_rhs(i)
            if not isinstance(E_chunk, torch.Tensor) or E_chunk.dim() != 2 or E_chunk.shape[0] != n:
                raise ValueError(
                    f"build_rhs must return a [{n}, width] tensor, got "
                    f"{tuple(E_chunk.shape) if isinstance(E_chunk, torch.Tensor) else type(E_chunk)}")
            X = engine.solve(E_chunk.t())       # [width, n]
            gather_per_chunk(X.t().contiguous(), meta)


class _NvmathCudssModule:
    """Drop-in replacement for the JIT-compiled C++ cudss_spsolve module.

    Exposes the same interface: solve(), lu(), cholesky(), ldlt(), ldlh().
    Each method accepts (indices, values, m, n, b, ...) matching the C++
    signatures, and ``adjoint=True`` for a solve with ``A^H`` (the forward
    values are passed). ``solve(..., matrix_type="auto")`` triggers automatic
    matrix-type detection.
    """

    def solve(self, indices, values, m, n, b, matrix_type="general", reorder="default",
              adjoint=False):
        row, col = indices[0], indices[1]
        return nvmath_solve(values, row, col, (m, n), b, matrix_type, adjoint=adjoint)

    def lu(self, indices, values, m, n, b, adjoint=False):
        row, col = indices[0], indices[1]
        return nvmath_solve(values, row, col, (m, n), b, "general", adjoint=adjoint)

    def cholesky(self, indices, values, m, n, b, adjoint=False):
        """SPD (real) Cholesky factorisation: LL^T."""
        row, col = indices[0], indices[1]
        return nvmath_solve(values, row, col, (m, n), b, "spd", adjoint=adjoint)

    def ldlt(self, indices, values, m, n, b, adjoint=False):
        """Symmetric (real symmetric or complex-symmetric) LDL^T."""
        row, col = indices[0], indices[1]
        return nvmath_solve(values, row, col, (m, n), b, "symmetric", adjoint=adjoint)

    def ldlh(self, indices, values, m, n, b, adjoint=False):
        """Hermitian LDL^H factorisation. Use for complex Hermitian (or HPD)
        matrices where A = A^H."""
        row, col = indices[0], indices[1]
        return nvmath_solve(values, row, col, (m, n), b, "hermitian", adjoint=adjoint)

    def auto(self, indices, values, m, n, b, adjoint=False):
        """Detect the matrix type from the data and dispatch to the best
        factorisation cuDSS supports for it."""
        row, col = indices[0], indices[1]
        return nvmath_solve(values, row, col, (m, n), b, "auto", adjoint=adjoint)
