"""Named cuDSS options: :class:`CudssOptions`.

A :class:`CudssOptions` names the cuDSS settings worth changing from Python --
iterative refinement, pivoting, matching, reordering and the host threads of
the reordering -- validates them without the binding, and turns them into the
frozen ``config`` of :class:`~torch_sla.backends.nvmath_backend.CudssEngine`
(:meth:`CudssOptions.to_config`), which is also part of the key of a plan in
:data:`torch_sla.CUDSS_CACHE`. Nothing here imports nvmath.
"""
import enum
import math
import numbers
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, Tuple, Union

__all__ = ["CudssOptions"]

#: Reserved configuration name (not a cuDSS ``ConfigParam``): the path of cuDSS's
#: threading-layer library. The engine consumes the pair with
#: ``set_threading_layer(handle, path)`` right after ``create()``.
THREADING_LIB = "THREADING_LIB"

#: Environment variable read for the threading-layer path when
#: ``CudssOptions.threading_lib`` is not set.
THREADING_LIB_ENV = "CUDSS_THREADING_LIB"

# Lower-case option strings -> member names of the binding's enums.
PIVOT_TYPES = {
    "auto": "PIVOT_AUTO",
    "none": "PIVOT_NONE",
    "col": "PIVOT_GLOBAL_COL",
    "row": "PIVOT_GLOBAL_ROW",
    "diagonal": "PIVOT_DIAGONAL",
    "local_block": "PIVOT_LOCAL_BLOCK",
    "bunch_kaufman": "PIVOT_BUNCH_KAUFMAN",
}
PIVOT_EPSILON_ALGS = {"default": "DEFAULT", "scaled": "SCALED", "static": "STATIC"}
MATCHING_ALGS = {
    "auto": "AUTO",
    "none": "NONE",
    "max_diag_count": "MAX_DIAG_COUNT",
    "max_diag_product": "MAX_DIAG_PRODUCT",
    "max_diag_sum": "MAX_DIAG_SUM",
    "max_min_diag": "MAX_MIN_DIAG",
    "max_min_diag_alt": "MAX_MIN_DIAG_ALT",
}
REORDERING_ALGS = {
    "default": "DEFAULT",
    "nd": "NESTED_DISSECTION",
    "amd": "AMD",
    "colamd": "COLAMD",
    "btf_colamd": "BTF_COLAMD",
    "none": "NONE",
}

#: ``ConfigParam`` name -> (enum class of the binding, {option string: member name}).
#: A configuration value given as a string for one of these parameters is
#: resolved to the enum member when an engine is built.
ENUM_PARAMS = {
    "PIVOT_TYPE": ("PivotType", PIVOT_TYPES),
    "PIVOT_EPSILON_ALG": ("PivotEpsilonAlg", PIVOT_EPSILON_ALGS),
    "MATCHING_ALG": ("MatchingAlg", MATCHING_ALGS),
    "REORDERING_ALG": ("ReorderingAlg", REORDERING_ALGS),
}

# Named field -> the cuDSS ``ConfigParam`` it sets.
_FIELDS = (
    ("ir_n_steps", "IR_N_STEPS"),
    ("pivot_type", "PIVOT_TYPE"),
    ("pivot_threshold", "PIVOT_THRESHOLD"),
    ("pivot_epsilon", "PIVOT_EPSILON"),
    ("pivot_epsilon_alg", "PIVOT_EPSILON_ALG"),
    ("matching", "MATCHING_ALG"),
    ("reordering", "REORDERING_ALG"),
    ("host_nthreads", "HOST_NTHREADS"),
)


def _int_field(name, value, minimum):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"CudssOptions.{name} must be an integer >= {minimum}, got {value!r}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"CudssOptions.{name} must be an integer >= {minimum}, got {value}")
    return value


def finite_float(value):
    """``float(value)``, or None when that overflows or is not finite."""
    try:
        value = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def _float_field(name, value):
    if value is None:
        return None
    converted = None
    if not isinstance(value, bool) and isinstance(value, numbers.Real):
        converted = finite_float(value)
    if converted is None:
        raise ValueError(f"CudssOptions.{name} must be a finite number, got {value!r}")
    return converted


def config_name(key):
    """A configuration name: a string, or the name of an enum member (a binding's
    ``ConfigParam``); anything else is returned unchanged (and refused by the caller)."""
    return key.name if isinstance(key, enum.Enum) else key


def _choice_field(name, value, choices):
    if value is None:
        return None
    if not isinstance(value, str) or value not in choices:
        raise ValueError(
            f"CudssOptions.{name} must be one of {sorted(choices)} (exact lower case), got {value!r}")
    return value


def _extra_pairs(extra, named):
    """``extra`` as a sorted tuple of ``(NAME, number)`` pairs (``ValueError`` if invalid).

    ``named`` maps the ``ConfigParam`` names the named fields can set to the field
    names: ``extra`` may not name them (nor ``THREADING_LIB``), whether or not
    the field is set, so that their checks, the threading-layer rule and the
    canonical configuration cannot be bypassed.
    """
    if extra is None:
        return ()
    if isinstance(extra, Mapping):
        items = list(extra.items())
    elif isinstance(extra, (str, bytes)):
        raise ValueError(f"CudssOptions.extra must be a mapping or (name, value) pairs, got {extra!r}")
    else:
        try:
            items = list(extra)
        except TypeError:
            raise ValueError(
                f"CudssOptions.extra must be a mapping or (name, value) pairs, got {extra!r}") from None
    seen = set()
    pairs = []
    for item in items:
        try:
            key, value = item
        except (TypeError, ValueError):
            raise ValueError(f"CudssOptions.extra entries must be (name, value) pairs, got {item!r}") from None
        key = config_name(key)
        if not isinstance(key, str) or not key:
            raise ValueError(f"CudssOptions.extra names must be cuDSS ConfigParam names, got {key!r}")
        name = key.upper()
        if name in seen:
            raise ValueError(f"CudssOptions.extra names {name} more than once")
        seen.add(name)
        if name == THREADING_LIB:
            raise ValueError("CudssOptions.extra cannot set THREADING_LIB: use the field 'threading_lib'")
        if name in named:
            raise ValueError(f"CudssOptions.extra cannot set {name}: use the field {named[name]!r}")
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"CudssOptions.extra value of {name} must be a number, got {value!r}")
        if isinstance(value, numbers.Integral):
            value = int(value)
        else:
            value = finite_float(value)
            if value is None:
                raise ValueError(f"CudssOptions.extra value of {name} must be a finite number, "
                                 f"got {item[1]!r}")
        pairs.append((name, value))
    return tuple(sorted(pairs))


@dataclass(frozen=True)
class CudssOptions:
    """Named cuDSS settings for the solves and factorizations that run on cuDSS.

    Pass it as ``cudss_options=`` to :meth:`SparseTensor.solve`,
    :meth:`SparseTensor.solve_batch`, :func:`torch_sla.spsolve`,
    :func:`torch_sla.solve`, :class:`torch_sla.SolverConfig` and the
    ``spsolve_batch_*`` functions, or as ``options=`` to
    :meth:`SparseTensor.factorize`. It applies to the forward and to the adjoint
    (backward) solves alike. Backends other than cuDSS ignore it.

    Every field left at ``None`` keeps cuDSS's default; ``CudssOptions()``
    changes nothing (it is the same plan as no options at all). The options
    are part of the key of a plan in :data:`torch_sla.CUDSS_CACHE`: equal
    options share the analysis and the factors of a pattern, different ones do
    not.

    Parameters
    ----------
    ir_n_steps : int, optional
        Steps of iterative refinement cuDSS runs at every solve (``>= 0``; cuDSS's
        default is 0). One step costs about a triangular solve plus a sparse
        product (measured: +8 to 16 % per factorize + solve, 1.5 to 1.9 times a
        solve with kept factors) and is the remedy for an inaccurate solve: on
        1344 complex symmetric Maxwell systems one step brought the worst
        relative residuals from about 1e-10 to 4e-14, on a saddle-point system
        from 5e-8 to 5e-16, and more steps did not improve further.
    pivot_type : str, optional
        ``"auto"``, ``"none"``, ``"col"``, ``"row"``, ``"diagonal"``,
        ``"local_block"`` or ``"bunch_kaufman"`` (``PIVOT_TYPE``). cuDSS 0.8
        refuses ``"bunch_kaufman"`` and the global ``"col"`` / ``"row"``
        pivoting with ``NOT_SUPPORTED`` for the symmetric types and the default
        reordering, which surfaces as :class:`~torch_sla.CudssError`.
    pivot_threshold : float, optional
        ``PIVOT_THRESHOLD`` (finite).
    pivot_epsilon : float, optional
        ``PIVOT_EPSILON``: the value a too small pivot is replaced by (finite).
    pivot_epsilon_alg : str, optional
        ``"default"``, ``"scaled"`` or ``"static"`` (``PIVOT_EPSILON_ALG``).
    matching : str, optional
        ``"auto"``, ``"none"``, ``"max_diag_count"``, ``"max_diag_product"``,
        ``"max_diag_sum"``, ``"max_min_diag"`` or ``"max_min_diag_alt"``
        (``MATCHING_ALG``).
    reordering : str, optional
        ``"default"``, ``"nd"`` (nested dissection), ``"amd"``, ``"colamd"``,
        ``"btf_colamd"`` or ``"none"`` (``REORDERING_ALG``).
    host_nthreads : int, optional
        Host threads of cuDSS's reordering (``>= 1``, ``HOST_NTHREADS``); needs
        cuDSS's threading layer, see ``threading_lib``. Measured: 16 threads
        made the reordering 2.4 to 5.4 times faster, which is most of the cost of
        the first solve of a new pattern.
    threading_lib : str, optional
        Path of cuDSS's threading-layer library (``libcudss_mtlayer_gomp.so.1``,
        shipped next to ``libcudss``). Defaults to the environment variable
        ``CUDSS_THREADING_LIB`` when ``host_nthreads`` is set; ``host_nthreads``
        without either raises ``ValueError`` from :meth:`to_config` (that is,
        when a solve uses the options). ``threading_lib`` alone only installs
        the layer.
    extra : mapping or sequence of (str, number) pairs, optional
        Further raw settings ``{ConfigParam name: value}`` passed through as
        they are, e.g. ``{"IR_TOL": 1e-14}``. Names are upper-cased and stored
        sorted; a name the binding does not know raises ``ValueError`` when an
        engine is built, a value cuDSS refuses raises
        :class:`~torch_sla.CudssError`. The parameters the fields above set
        (and ``THREADING_LIB``) are refused here, set or not: use the field.
        This passes anything else through at the caller's risk:
        ``DETERMINISTIC_MODE = 1`` aborted the process with an
        illegal-instruction error on cuDSS 0.8 here, which is why it is not
        offered as a field.

    Raises
    ------
    ValueError
        A string option that is not one of the listed exact lower-case values;
        a ``bool``, a non-integer or a value out of range for ``ir_n_steps`` /
        ``host_nthreads``; a ``bool`` or a non-finite number for
        ``pivot_threshold`` / ``pivot_epsilon``; ``extra`` names that repeat
        (case-insensitively) or that a field sets (the message names the
        field), or values that are not finite numbers.

    Examples
    --------
    >>> from torch_sla import CudssOptions
    >>> opts = CudssOptions(ir_n_steps=1)                   # one refinement step per solve
    >>> x = A.solve(b, backend="cudss", cudss_options=opts)  # doctest: +SKIP
    >>> opts.to_config()
    (('IR_N_STEPS', 1),)
    >>> CudssOptions(host_nthreads=16, threading_lib="/path/libcudss_mtlayer_gomp.so.1").to_config()
    (('HOST_NTHREADS', 16), ('THREADING_LIB', '/path/libcudss_mtlayer_gomp.so.1'))
    """

    ir_n_steps: Optional[int] = None
    pivot_type: Optional[str] = None
    pivot_threshold: Optional[float] = None
    pivot_epsilon: Optional[float] = None
    pivot_epsilon_alg: Optional[str] = None
    matching: Optional[str] = None
    reordering: Optional[str] = None
    host_nthreads: Optional[int] = None
    threading_lib: Optional[str] = None
    extra: Tuple[Tuple[str, Union[int, float]], ...] = ()

    def __post_init__(self):
        set_ = object.__setattr__
        set_(self, "ir_n_steps", _int_field("ir_n_steps", self.ir_n_steps, 0))
        set_(self, "host_nthreads", _int_field("host_nthreads", self.host_nthreads, 1))
        set_(self, "pivot_threshold", _float_field("pivot_threshold", self.pivot_threshold))
        set_(self, "pivot_epsilon", _float_field("pivot_epsilon", self.pivot_epsilon))
        _choice_field("pivot_type", self.pivot_type, PIVOT_TYPES)
        _choice_field("pivot_epsilon_alg", self.pivot_epsilon_alg, PIVOT_EPSILON_ALGS)
        _choice_field("matching", self.matching, MATCHING_ALGS)
        _choice_field("reordering", self.reordering, REORDERING_ALGS)
        lib = self.threading_lib
        if lib is not None:
            try:
                lib = os.fspath(lib)
            except TypeError:
                raise ValueError(
                    f"CudssOptions.threading_lib must be a path, got {self.threading_lib!r}") from None
            if not isinstance(lib, str) or not lib:
                raise ValueError(
                    f"CudssOptions.threading_lib must be a non-empty path, got {self.threading_lib!r}")
            set_(self, "threading_lib", lib)
        named = {param: field for field, param in _FIELDS}
        set_(self, "extra", _extra_pairs(self.extra, named))

    def _threading_library(self):
        """The path of the threading layer to install, or None when none applies."""
        if self.host_nthreads is None and self.threading_lib is None:
            return None
        path = self.threading_lib or os.environ.get(THREADING_LIB_ENV) or None
        if path is None:
            raise ValueError(
                "CudssOptions(host_nthreads=...) needs cuDSS's threading layer: set "
                "CudssOptions(threading_lib=<path of libcudss_mtlayer_*.so>) or the environment "
                f"variable {THREADING_LIB_ENV}")
        return path

    def to_config(self):
        """The frozen cuDSS configuration of these options.

        Returns
        -------
        tuple
            ``(NAME, value)`` pairs sorted by name: the upper-case cuDSS
            ``ConfigParam`` names with their integer / float values, the
            enum-valued options as their lower-case strings (resolved to the
            binding's enum members when an engine is built), the ``extra``
            pairs, and -- when a threading layer applies (``host_nthreads`` or
            ``threading_lib`` set) -- the reserved pair
            ``("THREADING_LIB", path)``. ``CudssOptions().to_config()`` is
            ``()``, the configuration of no options at all.

        Raises
        ------
        ValueError
            ``host_nthreads`` is set and neither ``threading_lib`` nor the
            environment variable ``CUDSS_THREADING_LIB`` gives the threading
            layer (read here, at every call).
        """
        pairs = [(param, getattr(self, field)) for field, param in _FIELDS
                 if getattr(self, field) is not None]
        pairs.extend(self.extra)
        lib = self._threading_library()
        if lib is not None:
            pairs.append((THREADING_LIB, lib))
        return tuple(sorted(pairs, key=lambda kv: kv[0]))


def check_options(options, name="cudss_options"):
    """``options`` if it is ``None`` or a :class:`CudssOptions` (``TypeError`` otherwise)."""
    if options is not None and not isinstance(options, CudssOptions):
        raise TypeError(f"{name} must be None or a torch_sla.CudssOptions, got {type(options).__name__}")
    return options
