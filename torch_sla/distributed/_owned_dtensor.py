"""Owned-aware ``Shard(0)`` DTensor subclass for :class:`DSparseTensor`.

A plain PyTorch ``DTensor[Shard(0)]`` assumes uniform ``torch.chunk``
shards laid out in rank order. That assumption breaks in two ways for
:class:`~torch_sla.distributed.DSparseTensor` vectors:

1. **Irregular / uneven shard sizes** (``n % world_size != 0``, or
   unbalanced ``rcb`` / ``hilbert`` / ``metis`` partitions): without an
   explicit global ``shape``, ``DTensor.from_local`` computes a wrong,
   rank-inconsistent ``.shape``, and plain ``DTensor.full_tensor()``
   aborts in Gloo/NCCL on mismatched collective byte counts. Even with
   ``shape`` set, ``DTensor``'s uniform-chunk assumptions make ops like
   ``mean()`` silently wrong on non-``torch.chunk`` shard sizes.
2. **Non-monotone global node order** (``rcb`` / ``hilbert`` / ``metis``):
   each rank owns an arbitrary subset ``Partition.owned_nodes`` of
   global indices, so rank-order concatenation returns a silently
   permuted vector.

:class:`_OwnedShardDTensor` carries ``_owned_nodes`` and ``_n_global``,
sets the true global ``shape=(n_global,)`` / ``stride=(1,)`` on every
rank, overrides ``full_tensor()`` and ``redistribute()``, and enforces a
strict allowlist via ``__torch_function__`` (with ``__torch_dispatch__``
as defense-in-depth). Overriding ``__torch_function__`` is essential
because PyTorch 2.10's C++ DTensor fast path intercepts ``DTensor``
subclasses before ``__torch_dispatch__`` is reached, whereas
``__torch_function__`` runs consistently across PyTorch 2.0--2.16+:

* **Elementwise unary / binary / ternary / in-place ops** execute on the
  rank-local owned slices and preserve the ``_OwnedShardDTensor``
  subclass and partition metadata, checking partition compatibility
  across operands.
* **Exact full-vector scalar reductions** (``sum``, ``mean``, ``norm`` /
  ``linalg.vector_norm``, ``dot``, ``vdot``, ``min``/``amin``,
  ``max``/``amax``, ``prod``, ``any``, ``all``, ``equal``, ``allclose``)
  reduce directly across the mesh so they are exact for arbitrary
  uneven shards (including empty local shards) and non-monotone
  partitions.
* **Every other operation** (reshapes, views, indexing, slicing,
  concatenation, order-dependent ops, non-scalar reductions with
  ``keepdim=True``, cross-device moves, mixing with incompatible
  partitions or non-scalar plain tensors) fails loudly with a clear
  ``NotImplementedError``, ``ValueError``, or ``RuntimeError``.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

import torch
from torch.utils._pytree import tree_flatten, tree_map

try:
    import torch.distributed as dist

    DIST_AVAILABLE = True
except ImportError:
    dist = None  # type: ignore[assignment]
    DIST_AVAILABLE = False

# DTensor support (PyTorch 2.0+). On torch >=2.2 these live under
# ``torch.distributed.tensor``; torch 2.0-2.1 still keeps them under the
# private ``_tensor`` namespace.
try:
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.placement_types import Partial, Replicate, Shard

    DTENSOR_AVAILABLE = True
    _dtensor_module: Optional[str] = "torch.distributed.tensor"
except ImportError:
    try:
        from torch.distributed._tensor import DTensor  # type: ignore[no-redef]
        from torch.distributed._tensor.placement_types import (  # type: ignore[no-redef]
            Partial,
            Replicate,
            Shard,
        )

        DTENSOR_AVAILABLE = True
        _dtensor_module = "torch.distributed._tensor"
    except ImportError:
        DTENSOR_AVAILABLE = False
        DTensor = None  # type: ignore[assignment,misc]
        Shard = None  # type: ignore[assignment,misc]
        Replicate = None  # type: ignore[assignment,misc]
        Partial = None  # type: ignore[assignment,misc]
        _dtensor_module = None


def _is_dtensor(x: Any) -> bool:
    """Check if ``x`` is a ``DTensor`` instance."""
    if not DTENSOR_AVAILABLE or DTensor is None:
        return False
    return isinstance(x, DTensor)


def _mesh_group(mesh: Any) -> Any:
    """Return the 1-D process group for ``mesh``, or ``None``."""
    if mesh is not None and hasattr(mesh, "get_group"):
        return mesh.get_group()
    return None


def _mesh_size(mesh: Any) -> int:
    if mesh is not None and hasattr(mesh, "size"):
        return int(mesh.size())
    if DIST_AVAILABLE and dist.is_initialized():
        return int(dist.get_world_size())
    return 1


def _is_distributed_mesh(mesh: Any) -> bool:
    return bool(DIST_AVAILABLE and dist.is_initialized() and _mesh_size(mesh) > 1)


def _all_reduce_sum(t: torch.Tensor, mesh: Any) -> torch.Tensor:
    """In-place-safe SUM all-reduce across ``mesh``, handling complex dtypes."""
    if not _is_distributed_mesh(mesh):
        return t
    group = _mesh_group(mesh)
    if t.is_complex():
        # view_as_real is zero-copy and works on every backend (Gloo + NCCL).
        real_view = torch.view_as_real(t.resolve_conj().contiguous()).clone()
        dist.all_reduce(real_view, op=dist.ReduceOp.SUM, group=group)
        return torch.view_as_complex(real_view)
    out = t.clone()
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
    return out


def _all_reduce_op(t: torch.Tensor, op: Any, mesh: Any) -> torch.Tensor:
    """All-reduce a real/int scalar tensor across ``mesh`` with ``op``."""
    if not _is_distributed_mesh(mesh):
        return t
    out = t.clone()
    dist.all_reduce(out, op=op, group=_mesh_group(mesh))
    return out


def _collect_aten_ops(specs: Sequence[Tuple[str, str]]) -> frozenset:
    """Resolve ``(op_name, overload)`` pairs against ``torch.ops.aten``,
    silently skipping overloads absent in the installed PyTorch build."""
    aten = torch.ops.aten
    ops = []
    for name, overload in specs:
        packet = getattr(aten, name, None)
        if packet is None:
            continue
        fn = getattr(packet, overload, None)
        if fn is not None:
            ops.append(fn)
    return frozenset(ops)


def _collect_torch_funcs(
    torch_names: Sequence[str] = (),
    tensor_names: Sequence[str] = (),
    extra: Sequence[Any] = (),
) -> frozenset:
    """Resolve Python-level ``torch.<name>`` and ``torch.Tensor.<name>``
    callables, silently skipping any absent in the installed PyTorch build."""
    funcs = []
    for name in torch_names:
        fn = getattr(torch, name, None)
        if fn is not None:
            funcs.append(fn)
    for name in tensor_names:
        fn = getattr(torch.Tensor, name, None)
        if fn is not None:
            funcs.append(fn)
    for fn in extra:
        if fn is not None:
            funcs.append(fn)
    return frozenset(funcs)


def _collect_tensor_getters(prop_names: Sequence[str]) -> frozenset:
    """Collect ``__get__`` method wrappers of read-only metadata descriptors
    on ``torch.Tensor``."""
    getters = []
    for name in prop_names:
        desc = getattr(torch.Tensor, name, None)
        if desc is not None and hasattr(desc, "__get__"):
            getters.append(desc.__get__)
    return frozenset(getters)


# ---------------------------------------------------------------------------
# Strict allowlist of Python-level (__torch_function__) ops provably invariant
# to arbitrary vertex permutations and arbitrary uneven shard sizes.
# ---------------------------------------------------------------------------

_TF_META_PASSTHROUGH = _collect_torch_funcs(
    tensor_names=(
        "size",
        "numel",
        "dim",
        "ndimension",
        "stride",
        "is_contiguous",
        "is_complex",
        "is_floating_point",
        "is_signed",
        "element_size",
        "get_device",
        "is_pinned",
        "is_shared",
        "is_inference",
        "is_set_to",
        "__len__",
        "__bool__",
        "__format__",
        "__hash__",
    ),
) | _collect_tensor_getters(
    (
        "shape",
        "ndim",
        "dtype",
        "device",
        "layout",
        "requires_grad",
        "grad",
        "grad_fn",
        "is_leaf",
        "is_cuda",
        "is_cpu",
        "is_meta",
        "is_mps",
        "is_xpu",
        "is_nested",
        "is_sparse",
        "is_sparse_csr",
        "is_quantized",
        "is_conj",
        "is_neg",
        "output_nr",
        "retains_grad",
        "names",
    )
)

_ELEMENTWISE_COMMON_NAMES: Tuple[str, ...] = (
    # Binary arithmetic
    "add",
    "sub",
    "subtract",
    "rsub",
    "mul",
    "multiply",
    "div",
    "divide",
    "true_divide",
    "floor_divide",
    "remainder",
    "fmod",
    "pow",
    "float_power",
    "atan2",
    "arctan2",
    "hypot",
    "copysign",
    "xlogy",
    "maximum",
    "minimum",
    "fmax",
    "fmin",
    # Ternary elementwise
    "lerp",
    "addcmul",
    "addcdiv",
    # Comparisons & predicates
    "eq",
    "ne",
    "not_equal",
    "lt",
    "less",
    "le",
    "less_equal",
    "gt",
    "greater",
    "ge",
    "greater_equal",
    "isclose",
    "isnan",
    "isinf",
    "isposinf",
    "isneginf",
    "isfinite",
    # Logical & bitwise
    "logical_and",
    "logical_or",
    "logical_xor",
    "logical_not",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bitwise_not",
    # Unary math & activations & clamping
    "neg",
    "negative",
    "positive",
    "abs",
    "absolute",
    "reciprocal",
    "square",
    "sqrt",
    "rsqrt",
    "sign",
    "sgn",
    "signbit",
    "floor",
    "ceil",
    "trunc",
    "fix",
    "round",
    "frac",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log10",
    "log1p",
    "sin",
    "cos",
    "tan",
    "asin",
    "arcsin",
    "acos",
    "arccos",
    "atan",
    "arctan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "arcsinh",
    "acosh",
    "arccosh",
    "atanh",
    "arctanh",
    "erf",
    "erfc",
    "erfinv",
    "lgamma",
    "sigmoid",
    "relu",
    "clamp",
    "clip",
    "clamp_min",
    "clamp_max",
    "nan_to_num",
    # Complex unary
    "conj",
    "conj_physical",
    "resolve_conj",
    "angle",
    # Copy / detach / contiguous
    "clone",
    "detach",
)

_TF_ELEMENTWISE_DUNDERS: Tuple[str, ...] = (
    "__add__",
    "__radd__",
    "__sub__",
    "__rsub__",
    "__mul__",
    "__rmul__",
    "__truediv__",
    "__rtruediv__",
    "__div__",
    "__rdiv__",
    "__floordiv__",
    "__rfloordiv__",
    "__mod__",
    "__rmod__",
    "__pow__",
    "__rpow__",
    "__neg__",
    "__pos__",
    "__abs__",
    "__invert__",
    "__and__",
    "__rand__",
    "__or__",
    "__ror__",
    "__xor__",
    "__rxor__",
    "__eq__",
    "__ne__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
)

_TF_DTYPE_CAST_TENSOR_METHODS: Tuple[str, ...] = (
    "float",
    "double",
    "half",
    "bfloat16",
    "cfloat",
    "cdouble",
    "chalf",
    "int",
    "long",
    "short",
    "char",
    "byte",
    "bool",
    "contiguous",
)

_TF_DEVICE_GUARDED_FUNCS = _collect_torch_funcs(
    torch_names=("zeros_like", "ones_like", "empty_like", "full_like"),
    tensor_names=("to", "cpu", "cuda"),
)

_TF_ELEMENTWISE_FUNCS = _collect_torch_funcs(
    torch_names=_ELEMENTWISE_COMMON_NAMES + ("zeros_like", "ones_like", "empty_like", "full_like"),
    tensor_names=_ELEMENTWISE_COMMON_NAMES
    + _TF_ELEMENTWISE_DUNDERS
    + _TF_DTYPE_CAST_TENSOR_METHODS
    + ("to", "cpu", "cuda"),
    extra=(
        getattr(torch.nn.functional, "relu", None),
        getattr(torch.nn.functional, "gelu", None),
        getattr(torch.nn.functional, "silu", None),
        getattr(torch.nn.functional, "softplus", None),
        getattr(torch.nn.functional, "sigmoid", None),
    ),
)

_TF_INPLACE_FUNCS = _collect_torch_funcs(
    tensor_names=(
        "__iadd__",
        "__isub__",
        "__imul__",
        "__itruediv__",
        "__ifloordiv__",
        "__imod__",
        "__ipow__",
        "__iand__",
        "__ior__",
        "__ixor__",
        "add_",
        "sub_",
        "subtract_",
        "mul_",
        "multiply_",
        "div_",
        "divide_",
        "true_divide_",
        "floor_divide_",
        "remainder_",
        "fmod_",
        "pow_",
        "neg_",
        "negative_",
        "abs_",
        "absolute_",
        "reciprocal_",
        "sqrt_",
        "rsqrt_",
        "exp_",
        "exp2_",
        "expm1_",
        "log_",
        "log2_",
        "log10_",
        "log1p_",
        "sin_",
        "cos_",
        "tan_",
        "asin_",
        "acos_",
        "atan_",
        "sinh_",
        "cosh_",
        "tanh_",
        "asinh_",
        "acosh_",
        "atanh_",
        "erf_",
        "erfc_",
        "sigmoid_",
        "relu_",
        "clamp_",
        "clip_",
        "clamp_min_",
        "clamp_max_",
        "zero_",
        "fill_",
        "copy_",
        "lerp_",
        "addcmul_",
        "addcdiv_",
        "nan_to_num_",
        "conj_physical_",
        "detach_",
    ),
)

_TF_SUM_FUNCS = _collect_torch_funcs(("sum",), ("sum",))
_TF_MEAN_FUNCS = _collect_torch_funcs(("mean",), ("mean",))
_TF_NORM_FUNCS = _collect_torch_funcs(
    ("norm",),
    ("norm",),
    extra=(
        getattr(torch.linalg, "norm", None),
        getattr(torch.linalg, "vector_norm", None),
    ),
)
_TF_DOT_FUNCS = _collect_torch_funcs(("dot",), ("dot",))
_TF_VDOT_FUNCS = _collect_torch_funcs(("vdot",), ("vdot",))
_TF_MATMUL_FUNCS = _collect_torch_funcs(("matmul",), ("matmul", "__matmul__"))
_TF_MIN_FUNCS = _collect_torch_funcs(("min",), ("min",))
_TF_MAX_FUNCS = _collect_torch_funcs(("max",), ("max",))
_TF_AMIN_FUNCS = _collect_torch_funcs(("amin",), ("amin",))
_TF_AMAX_FUNCS = _collect_torch_funcs(("amax",), ("amax",))
_TF_PROD_FUNCS = _collect_torch_funcs(("prod",), ("prod",))
_TF_ANY_FUNCS = _collect_torch_funcs(("any",), ("any",))
_TF_ALL_FUNCS = _collect_torch_funcs(("all",), ("all",))
_TF_EQUAL_FUNCS = _collect_torch_funcs(("equal",), ("equal",))
_TF_ALLCLOSE_FUNCS = _collect_torch_funcs(("allclose",), ("allclose",))

# ---------------------------------------------------------------------------
# Matching aten-level allowlist (__torch_dispatch__ defense-in-depth).
# ---------------------------------------------------------------------------

_ELEMENTWISE_OP_SPECS: Tuple[Tuple[str, str], ...] = (
    ("add", "Tensor"),
    ("add", "Scalar"),
    ("sub", "Tensor"),
    ("sub", "Scalar"),
    ("rsub", "Tensor"),
    ("rsub", "Scalar"),
    ("mul", "Tensor"),
    ("mul", "Scalar"),
    ("div", "Tensor"),
    ("div", "Scalar"),
    ("div", "Tensor_mode"),
    ("div", "Scalar_mode"),
    ("true_divide", "Tensor"),
    ("true_divide", "Scalar"),
    ("floor_divide", "default"),
    ("floor_divide", "Scalar"),
    ("remainder", "Tensor"),
    ("remainder", "Scalar"),
    ("fmod", "Tensor"),
    ("fmod", "Scalar"),
    ("pow", "Tensor_Scalar"),
    ("pow", "Tensor_Tensor"),
    ("pow", "Scalar"),
    ("atan2", "default"),
    ("hypot", "default"),
    ("copysign", "Tensor"),
    ("copysign", "Scalar"),
    ("xlogy", "Tensor"),
    ("xlogy", "Scalar_Self"),
    ("xlogy", "Scalar_Other"),
    ("maximum", "default"),
    ("minimum", "default"),
    ("fmax", "default"),
    ("fmin", "default"),
    ("lerp", "Tensor"),
    ("lerp", "Scalar"),
    ("addcmul", "default"),
    ("addcdiv", "default"),
    ("where", "self"),
    ("eq", "Tensor"),
    ("eq", "Scalar"),
    ("ne", "Tensor"),
    ("ne", "Scalar"),
    ("lt", "Tensor"),
    ("lt", "Scalar"),
    ("le", "Tensor"),
    ("le", "Scalar"),
    ("gt", "Tensor"),
    ("gt", "Scalar"),
    ("ge", "Tensor"),
    ("ge", "Scalar"),
    ("isclose", "default"),
    ("isnan", "default"),
    ("isinf", "default"),
    ("isposinf", "default"),
    ("isneginf", "default"),
    ("isfinite", "default"),
    ("logical_and", "default"),
    ("logical_or", "default"),
    ("logical_xor", "default"),
    ("logical_not", "default"),
    ("bitwise_and", "Tensor"),
    ("bitwise_and", "Scalar"),
    ("bitwise_or", "Tensor"),
    ("bitwise_or", "Scalar"),
    ("bitwise_xor", "Tensor"),
    ("bitwise_xor", "Scalar"),
    ("bitwise_not", "default"),
    ("neg", "default"),
    ("positive", "default"),
    ("abs", "default"),
    ("reciprocal", "default"),
    ("square", "default"),
    ("sqrt", "default"),
    ("rsqrt", "default"),
    ("sign", "default"),
    ("sgn", "default"),
    ("signbit", "default"),
    ("floor", "default"),
    ("ceil", "default"),
    ("trunc", "default"),
    ("round", "default"),
    ("round", "decimals"),
    ("frac", "default"),
    ("exp", "default"),
    ("exp2", "default"),
    ("expm1", "default"),
    ("log", "default"),
    ("log2", "default"),
    ("log10", "default"),
    ("log1p", "default"),
    ("sin", "default"),
    ("cos", "default"),
    ("tan", "default"),
    ("asin", "default"),
    ("acos", "default"),
    ("atan", "default"),
    ("sinh", "default"),
    ("cosh", "default"),
    ("tanh", "default"),
    ("asinh", "default"),
    ("acosh", "default"),
    ("atanh", "default"),
    ("erf", "default"),
    ("erfc", "default"),
    ("erfinv", "default"),
    ("lgamma", "default"),
    ("sigmoid", "default"),
    ("relu", "default"),
    ("gelu", "default"),
    ("silu", "default"),
    ("softplus", "default"),
    ("clamp", "default"),
    ("clamp", "Tensor"),
    ("clamp_min", "default"),
    ("clamp_min", "Tensor"),
    ("clamp_max", "default"),
    ("clamp_max", "Tensor"),
    ("nan_to_num", "default"),
    ("_conj", "default"),
    ("conj_physical", "default"),
    ("resolve_conj", "default"),
    ("angle", "default"),
    ("real", "default"),
    ("imag", "default"),
    ("clone", "default"),
    ("detach", "default"),
    ("alias", "default"),
    ("_to_copy", "default"),
    ("zeros_like", "default"),
    ("ones_like", "default"),
    ("empty_like", "default"),
    ("full_like", "default"),
)

_INPLACE_OP_SPECS: Tuple[Tuple[str, str], ...] = (
    ("add_", "Tensor"),
    ("add_", "Scalar"),
    ("sub_", "Tensor"),
    ("sub_", "Scalar"),
    ("mul_", "Tensor"),
    ("mul_", "Scalar"),
    ("div_", "Tensor"),
    ("div_", "Scalar"),
    ("div_", "Tensor_mode"),
    ("div_", "Scalar_mode"),
    ("floor_divide_", "Tensor"),
    ("floor_divide_", "Scalar"),
    ("remainder_", "Tensor"),
    ("remainder_", "Scalar"),
    ("fmod_", "Tensor"),
    ("fmod_", "Scalar"),
    ("pow_", "Tensor"),
    ("pow_", "Scalar"),
    ("neg_", "default"),
    ("abs_", "default"),
    ("reciprocal_", "default"),
    ("sqrt_", "default"),
    ("rsqrt_", "default"),
    ("exp_", "default"),
    ("log_", "default"),
    ("sin_", "default"),
    ("cos_", "default"),
    ("tanh_", "default"),
    ("sigmoid_", "default"),
    ("relu_", "default"),
    ("clamp_", "default"),
    ("clamp_", "Tensor"),
    ("clamp_min_", "default"),
    ("clamp_min_", "Tensor"),
    ("clamp_max_", "default"),
    ("clamp_max_", "Tensor"),
    ("zero_", "default"),
    ("fill_", "Scalar"),
    ("fill_", "Tensor"),
    ("copy_", "default"),
    ("lerp_", "Tensor"),
    ("lerp_", "Scalar"),
    ("addcmul_", "default"),
    ("addcdiv_", "default"),
    ("nan_to_num_", "default"),
    ("conj_physical_", "default"),
    ("detach_", "default"),
)

_DEVICE_GUARDED_OP_SPECS: Tuple[Tuple[str, str], ...] = (
    ("_to_copy", "default"),
    ("zeros_like", "default"),
    ("ones_like", "default"),
    ("empty_like", "default"),
    ("full_like", "default"),
)

_SUM_OPS = _collect_aten_ops((("sum", "default"), ("sum", "dim_IntList")))
_MEAN_OPS = _collect_aten_ops((("mean", "default"), ("mean", "dim")))
_NORM_OPS = _collect_aten_ops(
    (
        ("linalg_vector_norm", "default"),
        ("norm", "Scalar"),
        ("norm", "ScalarOpt_dtype"),
        ("norm", "ScalarOpt_dim"),
    )
)
_DOT_OPS = _collect_aten_ops((("dot", "default"), ("vdot", "default")))
_MIN_OPS = _collect_aten_ops((("min", "default"), ("amin", "default")))
_MAX_OPS = _collect_aten_ops((("max", "default"), ("amax", "default")))
_PROD_OPS = _collect_aten_ops((("prod", "default"), ("prod", "dim_IntList")))
_ANY_OPS = _collect_aten_ops((("any", "default"), ("any", "dim")))
_ALL_OPS = _collect_aten_ops((("all", "default"), ("all", "dim")))
_BOOL_COMPARE_OPS = _collect_aten_ops((("equal", "default"), ("allclose", "default")))

_ELEMENTWISE_OPS = _collect_aten_ops(_ELEMENTWISE_OP_SPECS)
_INPLACE_OPS = _collect_aten_ops(_INPLACE_OP_SPECS)
_DEVICE_GUARDED_OPS = _collect_aten_ops(_DEVICE_GUARDED_OP_SPECS)


def _check_reduction_dim_and_keepdim(func: Any, dim: Any, keepdim: bool) -> None:
    """Validate that a reduction on a 1-D owned-shard vector collapses to a
    scalar (``keepdim=False`` and ``dim`` is empty/None/0/-1)."""
    if keepdim:
        raise NotImplementedError(
            f"Operation {func} with keepdim=True is not supported on "
            f"owned-shard DTensor because the result is a non-scalar 1-D "
            f"tensor rather than an owned-shard vector. Call .full_tensor() "
            f"first."
        )
    if dim is None:
        return
    if isinstance(dim, int):
        dims = [dim]
    else:
        dims = list(dim)
    for d in dims:
        if d not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of [-1, 0], " f"but got {d})"
            )


def _check_target_device(func: Any, cur_device: torch.device, target: Any) -> None:
    if target is None:
        return
    target_dev = torch.device(target)
    if target_dev.type != cur_device.type or (
        target_dev.index is not None
        and cur_device.index is not None
        and target_dev.index != cur_device.index
    ):
        raise NotImplementedError(
            f"Operation {func} cannot move an owned-shard DTensor from "
            f"{cur_device} to {target_dev} without leaving its DeviceMesh. "
            f"Call .full_tensor().to({target_dev!r}) or "
            f".to_local().to({target_dev!r}) instead."
        )


def _check_device_for_tf(func: Any, cur_device: torch.device, args: tuple, kwargs: dict) -> None:
    """Guard cross-device moves for ``to``, ``cpu``, ``cuda``, ``*_like``."""
    if func is torch.Tensor.cpu:
        _check_target_device(func, cur_device, "cpu")
        return
    if func is torch.Tensor.cuda:
        dev_arg = args[1] if len(args) > 1 else kwargs.get("device", None)
        if dev_arg is None:
            _check_target_device(func, cur_device, "cuda")
        elif isinstance(dev_arg, int):
            _check_target_device(func, cur_device, torch.device("cuda", dev_arg))
        else:
            _check_target_device(func, cur_device, dev_arg)
        return
    if "device" in kwargs:
        _check_target_device(func, cur_device, kwargs["device"])
    if func is torch.Tensor.to:
        for arg in args[1:]:
            if isinstance(arg, (torch.device, str)):
                _check_target_device(func, cur_device, arg)
            elif isinstance(arg, int) and not isinstance(arg, bool):
                _check_target_device(func, cur_device, torch.device("cuda", arg))
            elif isinstance(arg, torch.Tensor):
                _check_target_device(func, cur_device, arg.device)


def _real_dtype_for_norm(dtype: torch.dtype) -> torch.dtype:
    if dtype == torch.complex128:
        return torch.float64
    if dtype == torch.complex64:
        return torch.float32
    if dtype == torch.complex32:
        return torch.float16
    if dtype.is_floating_point:
        return dtype
    raise RuntimeError(
        f"linalg_vector_norm expected a floating point or complex tensor, " f"got {dtype}"
    )


if DTENSOR_AVAILABLE and DTensor is not None:

    def _wrap_replicated_scalar(scalar: torch.Tensor, mesh: Any) -> DTensor:
        """Wrap a 0-D global scalar tensor as ``DTensor[Replicate()]``."""
        if scalar.ndim != 0:
            scalar = scalar.reshape(())
        return DTensor.from_local(scalar, mesh, [Replicate()])

    def _check_owned_nodes_equal(
        owned_a: torch.Tensor,
        owned_b: torch.Tensor,
        mesh: Any,
        device: torch.device,
        context: str,
    ) -> None:
        """Verify two owned-node maps agree across every rank in ``mesh``."""
        if owned_a is owned_b:
            return
        local_match = owned_a.shape == owned_b.shape and torch.equal(owned_a.cpu(), owned_b.cpu())
        if _is_distributed_mesh(mesh):
            flag = torch.tensor(1 if local_match else 0, dtype=torch.int64, device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=_mesh_group(mesh))
            global_match = bool(flag.item() == 1)
        else:
            global_match = local_match
        if not global_match:
            raise ValueError(
                f"Cannot {context}: operands come from different partitions "
                f"(owned_nodes do not match across all ranks)."
            )

    def _check_compatible_owned_shards(
        ref: "_OwnedShardDTensor", other: "_OwnedShardDTensor"
    ) -> None:
        """Ensure ``other`` shares ``ref``'s mesh, global length, and
        owned-node partition map on every rank."""
        if (
            other._owned_nodes is ref._owned_nodes
            and other._n_global == ref._n_global
            and other._spec.mesh == ref._spec.mesh
        ):
            return
        if other._spec.mesh != ref._spec.mesh:
            raise ValueError(
                f"Cannot combine owned-shard DTensors on different "
                f"DeviceMeshes: {ref._spec.mesh} vs {other._spec.mesh}."
            )
        if other._n_global != ref._n_global:
            raise ValueError(
                f"Cannot combine owned-shard DTensors with different global "
                f"shapes: ({ref._n_global},) vs ({other._n_global},)."
            )
        _check_owned_nodes_equal(
            ref._owned_nodes,
            other._owned_nodes,
            ref._spec.mesh,
            ref._local_tensor.device,
            context="combine owned-shard DTensors",
        )

    def _check_owned_shard_matches_partition(
        vec: Any,
        partition: Any,
        mesh: Any,
        n_global: int,
        context: str = "apply DSparseTensor to owned-shard DTensor",
    ) -> None:
        """Validate that an ``_OwnedShardDTensor`` matches a
        :class:`DSparseTensor`'s partition before matvec / solve."""
        if not isinstance(vec, _OwnedShardDTensor):
            return
        if (
            vec._owned_nodes is partition.owned_nodes
            and vec._n_global == int(n_global)
            and vec._spec.mesh == mesh
        ):
            return
        if vec._spec.mesh != mesh:
            raise ValueError(
                f"Cannot {context}: DeviceMesh mismatch " f"({vec._spec.mesh} vs {mesh})."
            )
        if vec._n_global != int(n_global):
            raise ValueError(
                f"Cannot {context}: global size mismatch " f"({vec._n_global} vs {int(n_global)})."
            )
        _check_owned_nodes_equal(
            vec._owned_nodes,
            partition.owned_nodes,
            mesh,
            vec._local_tensor.device,
            context=context,
        )

    def _compute_sum(
        local: torch.Tensor,
        mesh: Any,
        dim: Any,
        keepdim: bool,
        dtype: Any,
        func: Any,
    ) -> DTensor:
        _check_reduction_dim_and_keepdim(func, dim, keepdim)
        local_sum = local.sum(dtype=dtype) if dtype is not None else local.sum()
        return _wrap_replicated_scalar(_all_reduce_sum(local_sum, mesh), mesh)

    def _compute_mean(
        local: torch.Tensor,
        mesh: Any,
        n_global: int,
        dim: Any,
        keepdim: bool,
        dtype: Any,
        func: Any,
    ) -> DTensor:
        _check_reduction_dim_and_keepdim(func, dim, keepdim)
        eff_dtype = dtype if dtype is not None else local.dtype
        if not (eff_dtype.is_floating_point or eff_dtype.is_complex):
            raise RuntimeError(
                f"mean(): could not infer output dtype. Input dtype "
                f"must be either a floating point or complex dtype. "
                f"Got: {eff_dtype}"
            )
        if n_global == 0:
            val = torch.tensor(float("nan"), dtype=eff_dtype, device=local.device)
            return _wrap_replicated_scalar(val, mesh)
        local_sum = local.sum(dtype=eff_dtype)
        global_sum = _all_reduce_sum(local_sum, mesh)
        return _wrap_replicated_scalar(global_sum / float(n_global), mesh)

    def _compute_norm(
        local: torch.Tensor,
        mesh: Any,
        n_global: int,
        ord_val: Any,
        dim: Any,
        keepdim: bool,
        dtype: Any,
        func: Any,
    ) -> DTensor:
        _check_reduction_dim_and_keepdim(func, dim, keepdim)
        if ord_val is None or ord_val == "fro":
            p = 2.0
        else:
            p = float(ord_val)
        if dtype is not None:
            work = local.to(dtype)
            out_dtype = _real_dtype_for_norm(dtype)
        else:
            work = local
            out_dtype = _real_dtype_for_norm(local.dtype)
        dev = work.device
        if n_global == 0:
            init_v = float("inf") if (p < 0 or p == float("-inf")) else 0.0
            res = torch.tensor(init_v, dtype=out_dtype, device=dev)
            return _wrap_replicated_scalar(res, mesh)
        if p == 2.0:
            if work.is_complex():
                local_sq = (work.real * work.real + work.imag * work.imag).sum()
            else:
                local_sq = (work * work).sum()
            res = _all_reduce_sum(local_sq, mesh).sqrt()
        elif p == 1.0:
            res = _all_reduce_sum(work.abs().sum(), mesh)
        elif p == 0.0:
            res = _all_reduce_sum((work != 0).sum().to(out_dtype), mesh)
        elif math.isinf(p) and p > 0:
            local_m = (
                work.abs().max()
                if work.numel() > 0
                else torch.tensor(0.0, dtype=out_dtype, device=dev)
            )
            res = _all_reduce_op(local_m, dist.ReduceOp.MAX, mesh)
        elif math.isinf(p) and p < 0:
            local_m = (
                work.abs().min()
                if work.numel() > 0
                else torch.tensor(float("inf"), dtype=out_dtype, device=dev)
            )
            res = _all_reduce_op(local_m, dist.ReduceOp.MIN, mesh)
        else:
            local_p = (
                work.abs().pow(p).sum()
                if work.numel() > 0
                else torch.tensor(0.0, dtype=out_dtype, device=dev)
            )
            res = _all_reduce_sum(local_p, mesh).pow(1.0 / p)
        return _wrap_replicated_scalar(res.to(out_dtype), mesh)

    def _compute_minmax(
        local: torch.Tensor,
        mesh: Any,
        n_global: int,
        is_min: bool,
        dim: Any,
        keepdim: bool,
        func: Any,
    ) -> DTensor:
        _check_reduction_dim_and_keepdim(func, dim, keepdim)
        if local.is_complex():
            raise RuntimeError(f"{func} is not implemented for complex tensors.")
        if n_global == 0:
            raise RuntimeError(
                f"{func}: Expected reduction dim to be specified for " f"input.numel() == 0."
            )
        op = dist.ReduceOp.MIN if is_min else dist.ReduceOp.MAX
        if local.dtype == torch.bool:
            if local.numel() > 0:
                val_i = int((local.min() if is_min else local.max()).item())
            else:
                val_i = 1 if is_min else 0
            t = torch.tensor(val_i, dtype=torch.int64, device=local.device)
            return _wrap_replicated_scalar(_all_reduce_op(t, op, mesh).to(torch.bool), mesh)
        if local.numel() > 0:
            local_ext = local.min() if is_min else local.max()
        elif local.is_floating_point():
            ident = float("inf") if is_min else float("-inf")
            local_ext = torch.tensor(ident, dtype=local.dtype, device=local.device)
        else:
            info = torch.iinfo(local.dtype)
            ident = info.max if is_min else info.min
            local_ext = torch.tensor(ident, dtype=local.dtype, device=local.device)
        return _wrap_replicated_scalar(_all_reduce_op(local_ext, op, mesh), mesh)

    def _compute_prod(
        local: torch.Tensor,
        mesh: Any,
        dim: Any,
        keepdim: bool,
        dtype: Any,
        func: Any,
    ) -> DTensor:
        _check_reduction_dim_and_keepdim(func, dim, keepdim)
        eff_dtype = dtype if dtype is not None else local.dtype
        if eff_dtype.is_complex:
            raise NotImplementedError(
                "prod() on complex owned-shard DTensor is not supported; "
                "call .full_tensor().prod() instead."
            )
        local_prod = local.prod(dtype=dtype) if dtype is not None else local.prod()
        return _wrap_replicated_scalar(
            _all_reduce_op(local_prod, dist.ReduceOp.PRODUCT, mesh), mesh
        )

    def _compute_any_all(
        local: torch.Tensor,
        mesh: Any,
        is_any: bool,
        dim: Any,
        keepdim: bool,
        func: Any,
    ) -> DTensor:
        _check_reduction_dim_and_keepdim(func, dim, keepdim)
        if local.numel() > 0:
            flag_val = int((local.any() if is_any else local.all()).item())
        else:
            flag_val = 0 if is_any else 1
        t = torch.tensor(flag_val, dtype=torch.int64, device=local.device)
        op = dist.ReduceOp.MAX if is_any else dist.ReduceOp.MIN
        return _wrap_replicated_scalar(_all_reduce_op(t, op, mesh).to(torch.bool), mesh)

    class _OwnedShardDTensor(DTensor):
        """``DTensor[Shard(0)]`` carrying irregular ``owned_nodes`` metadata.

        Preserves exact global ``.shape`` on every rank, propagates its
        subclass across elementwise arithmetic and in-place ops, computes
        exact scalar reductions for arbitrary uneven/non-monotone
        partitions, reconstructs global vectors in global node order via
        :meth:`full_tensor`, and fails loudly on unsupported ops or
        mismatched partitions.
        """

        _owned_nodes: torch.Tensor
        _n_global: int

        @staticmethod
        def _wrap(
            local_slice: torch.Tensor,
            mesh: Any,
            owned_nodes: torch.Tensor,
            n_global: int,
        ) -> "_OwnedShardDTensor":
            if local_slice.ndim != 1:
                raise ValueError(
                    f"_OwnedShardDTensor requires a 1-D local slice, "
                    f"got shape {tuple(local_slice.shape)}."
                )
            if int(local_slice.shape[0]) != int(owned_nodes.numel()):
                raise ValueError(
                    f"_OwnedShardDTensor local slice length "
                    f"({int(local_slice.shape[0])}) does not match "
                    f"owned_nodes length ({int(owned_nodes.numel())})."
                )
            n_glob = int(n_global)
            obj = DTensor.from_local(
                local_slice,
                mesh,
                [Shard(0)],
                shape=torch.Size((n_glob,)),
                stride=(1,),
            )
            obj.__class__ = _OwnedShardDTensor
            obj._owned_nodes = owned_nodes  # type: ignore[attr-defined]
            obj._n_global = n_glob  # type: ignore[attr-defined]
            return obj  # type: ignore[return-value]

        @property
        def real(self) -> "_OwnedShardDTensor":  # type: ignore[override]
            if not self._local_tensor.is_complex():
                return self
            return _OwnedShardDTensor._wrap(
                self._local_tensor.real.contiguous(),
                self._spec.mesh,
                self._owned_nodes,
                self._n_global,
            )

        @property
        def imag(self) -> "_OwnedShardDTensor":  # type: ignore[override]
            if not self._local_tensor.is_complex():
                raise RuntimeError("imag is not implemented for tensors with non-complex dtypes.")
            return _OwnedShardDTensor._wrap(
                self._local_tensor.imag.contiguous(),
                self._spec.mesh,
                self._owned_nodes,
                self._n_global,
            )

        def full_tensor(
            self, *, grad_placements: Any = None
        ) -> torch.Tensor:  # type: ignore[override]
            from .collectives import gather_owned_to_global

            local = self.to_local().resolve_conj().contiguous()
            owned = self._owned_nodes.to(device=local.device, dtype=torch.int64)
            return gather_owned_to_global(
                owned,
                local,
                self._n_global,
                group=_mesh_group(self._spec.mesh),
            )

        def redistribute(  # type: ignore[override]
            self,
            device_mesh: Any = None,
            placements: Any = None,
            *,
            async_op: bool = False,
            forward_dtype: Any = None,
            backward_dtype: Any = None,
        ) -> DTensor:
            target_mesh = self._spec.mesh if device_mesh is None else device_mesh
            if placements is None:
                raise RuntimeError("placements is needed for redistribute!")
            placements_t = tuple(placements)
            if (
                target_mesh == self._spec.mesh
                and placements_t == (Replicate(),)
                and not async_op
                and forward_dtype is None
                and backward_dtype is None
            ):
                full = self.full_tensor()
                return DTensor.from_local(full, target_mesh, [Replicate()])
            raise NotImplementedError(
                f"redistribute(device_mesh={target_mesh}, "
                f"placements={placements_t}, async_op={async_op}) is not "
                f"supported on owned-shard DTensor; only synchronous "
                f"redistribution to [Replicate()] on the same mesh (or "
                f".full_tensor()) is supported."
            )

        @classmethod
        def _unwrap_arg(cls, arg: Any, ref: "_OwnedShardDTensor", func: Any) -> Any:
            if isinstance(arg, _OwnedShardDTensor):
                _check_compatible_owned_shards(ref, arg)
                return arg._local_tensor
            if isinstance(arg, DTensor):
                if arg.ndim == 0:
                    if arg._spec.mesh != ref._spec.mesh:
                        raise ValueError(
                            f"Cannot combine owned-shard DTensor with scalar "
                            f"DTensor on a different DeviceMesh: "
                            f"{ref._spec.mesh} vs {arg._spec.mesh}."
                        )
                    if any(isinstance(p, Partial) for p in arg.placements):
                        return arg.full_tensor()
                    return arg._local_tensor
                raise RuntimeError(
                    f"Operation {func} cannot combine an owned-shard DTensor "
                    f"with a plain {arg.ndim}-D DTensor "
                    f"(placements={arg.placements}, shape={tuple(arg.shape)}): "
                    f"plain DTensors do not carry an owned-node partition map."
                )
            if isinstance(arg, torch.Tensor):
                if arg.ndim == 0:
                    return arg
                raise RuntimeError(
                    f"Operation {func} cannot combine an owned-shard DTensor "
                    f"(global shape {tuple(ref.shape)}) with a plain "
                    f"{arg.ndim}-D torch.Tensor (shape {tuple(arg.shape)}). "
                    f"Scatter global vectors with D.scatter(v) first, or "
                    f"operate on .to_local() slices."
                )
            return arg

        @classmethod
        def _run_elementwise(
            cls,
            func: Any,
            ref: "_OwnedShardDTensor",
            args: tuple,
            kwargs: dict,
        ) -> "_OwnedShardDTensor":
            if "out" in kwargs and kwargs["out"] is not None:
                raise NotImplementedError(
                    f"Operation {func} with out= is not supported on " f"owned-shard DTensor."
                )
            unwrapped_args = tree_map(lambda x: cls._unwrap_arg(x, ref, func), args)
            unwrapped_kwargs = tree_map(lambda x: cls._unwrap_arg(x, ref, func), kwargs)
            out_local = func(*unwrapped_args, **unwrapped_kwargs)
            if (
                not isinstance(out_local, torch.Tensor)
                or out_local.ndim != 1
                or out_local.shape != ref._local_tensor.shape
            ):
                got_desc = (
                    tuple(out_local.shape)
                    if isinstance(out_local, torch.Tensor)
                    else type(out_local).__name__
                )
                raise NotImplementedError(
                    f"Operation {func} produced local shape {got_desc}, "
                    f"expected {tuple(ref._local_tensor.shape)} for "
                    f"owned-shard DTensor."
                )
            return cls._wrap(
                out_local,
                ref._spec.mesh,
                ref._owned_nodes,
                ref._n_global,
            )

        @classmethod
        def _run_inplace(cls, func: Any, args: tuple, kwargs: dict) -> "_OwnedShardDTensor":
            target = args[0]
            if not isinstance(target, _OwnedShardDTensor):
                raise RuntimeError(
                    f"In-place operation {func} requires an owned-shard "
                    f"DTensor target, got {type(target).__name__}."
                )
            if "out" in kwargs and kwargs["out"] is not None:
                raise NotImplementedError(
                    f"Operation {func} with out= is not supported on " f"owned-shard DTensor."
                )
            unwrapped_args = tree_map(lambda x: cls._unwrap_arg(x, target, func), args)
            unwrapped_kwargs = tree_map(lambda x: cls._unwrap_arg(x, target, func), kwargs)
            func(*unwrapped_args, **unwrapped_kwargs)
            return target

        @classmethod
        def _run_dot(
            cls,
            func: Any,
            local_fn: Any,
            mesh: Any,
            args: tuple,
            kwargs: dict,
        ) -> DTensor:
            if "out" in kwargs and kwargs["out"] is not None:
                raise NotImplementedError(
                    f"Operation {func} with out= is not supported on " f"owned-shard DTensor."
                )
            if len(args) != 2:
                raise NotImplementedError(
                    f"Operation {func} is only supported for two 1-D " f"owned-shard DTensors."
                )
            a_arg, b_arg = args[0], args[1]
            if not (
                isinstance(a_arg, _OwnedShardDTensor) and isinstance(b_arg, _OwnedShardDTensor)
            ):
                raise RuntimeError(
                    f"Operation {func} requires both operands to be "
                    f"owned-shard DTensors with matching partitions."
                )
            _check_compatible_owned_shards(a_arg, b_arg)
            local_dot = local_fn(a_arg._local_tensor, b_arg._local_tensor)
            return _wrap_replicated_scalar(_all_reduce_sum(local_dot, mesh), mesh)

        @classmethod
        def _run_bool_compare(
            cls,
            func: Any,
            local_fn: Any,
            mesh: Any,
            args: tuple,
            kwargs: dict,
        ) -> bool:
            a_arg, b_arg = args[0], args[1]
            if not (
                isinstance(a_arg, _OwnedShardDTensor) and isinstance(b_arg, _OwnedShardDTensor)
            ):
                raise RuntimeError(
                    f"Operation {func} requires both operands to be "
                    f"owned-shard DTensors with matching partitions."
                )
            _check_compatible_owned_shards(a_arg, b_arg)
            local_ok = bool(
                local_fn(
                    a_arg._local_tensor,
                    b_arg._local_tensor,
                    *args[2:],
                    **kwargs,
                )
            )
            if not _is_distributed_mesh(mesh):
                return local_ok
            flag = torch.tensor(
                1 if local_ok else 0,
                dtype=torch.int64,
                device=a_arg._local_tensor.device,
            )
            return bool(_all_reduce_op(flag, dist.ReduceOp.MIN, mesh).item() == 1)

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):  # type: ignore[override]
            kw = {} if kwargs is None else dict(kwargs)

            # Fast passthrough for read-only metadata / descriptors.
            if func in _TF_META_PASSTHROUGH:
                return torch._C._disabled_torch_function_impl(func, types, args, kw)

            flat_inputs, _ = tree_flatten((args, kw))
            ref: Optional[_OwnedShardDTensor] = None
            for item in flat_inputs:
                if isinstance(item, _OwnedShardDTensor):
                    ref = item
                    break
            if ref is None:
                return torch._C._disabled_torch_function_impl(func, types, args, kw)

            mesh = ref._spec.mesh
            local = ref._local_tensor
            n_global = ref._n_global

            # 1. Exact full-vector scalar reductions.
            if func in _TF_SUM_FUNCS:
                dim = args[1] if len(args) > 1 else kw.get("dim", None)
                keepdim = bool(args[2]) if len(args) > 2 else bool(kw.get("keepdim", False))
                return _compute_sum(local, mesh, dim, keepdim, kw.get("dtype", None), func)

            if func in _TF_MEAN_FUNCS:
                dim = args[1] if len(args) > 1 else kw.get("dim", None)
                keepdim = bool(args[2]) if len(args) > 2 else bool(kw.get("keepdim", False))
                return _compute_mean(
                    local,
                    mesh,
                    n_global,
                    dim,
                    keepdim,
                    kw.get("dtype", None),
                    func,
                )

            if func in _TF_NORM_FUNCS:
                if func in (
                    getattr(torch.linalg, "norm", None),
                    getattr(torch.linalg, "vector_norm", None),
                ):
                    ord_val = args[1] if len(args) > 1 else kw.get("ord", None)
                    dim = args[2] if len(args) > 2 else kw.get("dim", None)
                    keepdim = bool(args[3]) if len(args) > 3 else bool(kw.get("keepdim", False))
                else:
                    ord_val = args[1] if len(args) > 1 else kw.get("p", None)
                    dim = args[2] if len(args) > 2 else kw.get("dim", None)
                    keepdim = bool(args[3]) if len(args) > 3 else bool(kw.get("keepdim", False))
                return _compute_norm(
                    local,
                    mesh,
                    n_global,
                    ord_val,
                    dim,
                    keepdim,
                    kw.get("dtype", None),
                    func,
                )

            if func in _TF_DOT_FUNCS or func in _TF_MATMUL_FUNCS:
                return cls._run_dot(func, torch.dot, mesh, args, kw)

            if func in _TF_VDOT_FUNCS:
                return cls._run_dot(func, torch.vdot, mesh, args, kw)

            if func in _TF_MIN_FUNCS or func in _TF_MAX_FUNCS:
                is_min = func in _TF_MIN_FUNCS
                if len(args) == 2 and isinstance(args[1], torch.Tensor):
                    elem_fn = torch.minimum if is_min else torch.maximum
                    return cls._run_elementwise(elem_fn, ref, args, kw)
                if len(args) > 1 or "dim" in kw or "keepdim" in kw:
                    raise NotImplementedError(
                        f"Operation {func} with dim=... returns positional "
                        f"indices and is not supported on owned-shard DTensor; "
                        f"use amin()/amax() for values or call .full_tensor() "
                        f"first."
                    )
                return _compute_minmax(local, mesh, n_global, is_min, None, False, func)

            if func in _TF_AMIN_FUNCS or func in _TF_AMAX_FUNCS:
                is_min = func in _TF_AMIN_FUNCS
                dim = args[1] if len(args) > 1 else kw.get("dim", None)
                keepdim = bool(args[2]) if len(args) > 2 else bool(kw.get("keepdim", False))
                return _compute_minmax(local, mesh, n_global, is_min, dim, keepdim, func)

            if func in _TF_PROD_FUNCS:
                dim = args[1] if len(args) > 1 else kw.get("dim", None)
                keepdim = bool(args[2]) if len(args) > 2 else bool(kw.get("keepdim", False))
                return _compute_prod(local, mesh, dim, keepdim, kw.get("dtype", None), func)

            if func in _TF_ANY_FUNCS or func in _TF_ALL_FUNCS:
                is_any = func in _TF_ANY_FUNCS
                dim = args[1] if len(args) > 1 else kw.get("dim", None)
                keepdim = bool(args[2]) if len(args) > 2 else bool(kw.get("keepdim", False))
                return _compute_any_all(local, mesh, is_any, dim, keepdim, func)

            if func in _TF_EQUAL_FUNCS:
                return cls._run_bool_compare(func, torch.equal, mesh, args, kw)

            if func in _TF_ALLCLOSE_FUNCS:
                return cls._run_bool_compare(func, torch.allclose, mesh, args, kw)

            # 2. 3-argument torch.where(cond, x, y) (1-arg returns indices -> reject).
            if func is torch.where or func is torch.Tensor.where:
                if func is torch.where and len(args) == 1 and not kw:
                    raise NotImplementedError(
                        "1-argument torch.where(condition) returns indices "
                        "and is not supported on owned-shard DTensor. Call "
                        ".full_tensor() first."
                    )
                return cls._run_elementwise(func, ref, args, kw)

            # 3. In-place elementwise ops.
            if func in _TF_INPLACE_FUNCS:
                return cls._run_inplace(func, args, kw)

            # 4. Out-of-place elementwise / copy / cast / like-constructors.
            if func in _TF_ELEMENTWISE_FUNCS:
                if func in _TF_DEVICE_GUARDED_FUNCS:
                    _check_device_for_tf(func, local.device, args, kw)
                return cls._run_elementwise(func, ref, args, kw)

            # 5. Everything else fails loudly.
            raise NotImplementedError(
                f"Operation {func} is not supported on owned-shard DTensor "
                f"(global shape {tuple(ref.shape)}): the result would not "
                f"preserve the 1-D owned-node partition layout or depends on "
                f"global node ordering. Call .full_tensor() first for global "
                f"operations, or .to_local() for rank-local operations."
            )

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):  # type: ignore[override]
            kw = {} if kwargs is None else dict(kwargs)

            flat_inputs, _ = tree_flatten((args, kw))
            ref: Optional[_OwnedShardDTensor] = None
            for item in flat_inputs:
                if isinstance(item, _OwnedShardDTensor):
                    ref = item
                    break
            if ref is None:
                return super().__torch_dispatch__(func, types, args, kw)

            mesh = ref._spec.mesh
            local = ref._local_tensor
            n_global = ref._n_global

            if func in _SUM_OPS:
                dim = args[1] if len(args) > 1 else kw.get("dim", None)
                keepdim = bool(args[2]) if len(args) > 2 else bool(kw.get("keepdim", False))
                return _compute_sum(local, mesh, dim, keepdim, kw.get("dtype", None), func)
            if func in _MEAN_OPS:
                dim = args[1] if len(args) > 1 else kw.get("dim", None)
                keepdim = bool(args[2]) if len(args) > 2 else bool(kw.get("keepdim", False))
                return _compute_mean(
                    local,
                    mesh,
                    n_global,
                    dim,
                    keepdim,
                    kw.get("dtype", None),
                    func,
                )
            if func in _NORM_OPS:
                if func is getattr(torch.ops.aten.linalg_vector_norm, "default", None):
                    ord_val = args[1] if len(args) > 1 else kw.get("ord", 2.0)
                else:
                    ord_val = args[1] if len(args) > 1 else kw.get("p", 2.0)
                dim = args[2] if len(args) > 2 else kw.get("dim", None)
                keepdim = bool(args[3]) if len(args) > 3 else bool(kw.get("keepdim", False))
                return _compute_norm(
                    local,
                    mesh,
                    n_global,
                    ord_val,
                    dim,
                    keepdim,
                    kw.get("dtype", None),
                    func,
                )
            if func in _DOT_OPS:
                return cls._run_dot(func, func, mesh, args, kw)
            if func in _MIN_OPS or func in _MAX_OPS:
                dim = args[1] if len(args) > 1 else kw.get("dim", None)
                keepdim = bool(args[2]) if len(args) > 2 else bool(kw.get("keepdim", False))
                return _compute_minmax(
                    local,
                    mesh,
                    n_global,
                    func in _MIN_OPS,
                    dim,
                    keepdim,
                    func,
                )
            if func in _PROD_OPS:
                dim = args[1] if len(args) > 1 else kw.get("dim", None)
                keepdim = bool(args[2]) if len(args) > 2 else bool(kw.get("keepdim", False))
                return _compute_prod(local, mesh, dim, keepdim, kw.get("dtype", None), func)
            if func in _ANY_OPS or func in _ALL_OPS:
                dim = args[1] if len(args) > 1 else kw.get("dim", None)
                keepdim = bool(args[2]) if len(args) > 2 else bool(kw.get("keepdim", False))
                return _compute_any_all(local, mesh, func in _ANY_OPS, dim, keepdim, func)
            if func in _BOOL_COMPARE_OPS:
                return cls._run_bool_compare(func, func, mesh, args, kw)
            if func in _INPLACE_OPS:
                return cls._run_inplace(func, args, kw)
            if func in _ELEMENTWISE_OPS:
                if func in _DEVICE_GUARDED_OPS and "device" in kw:
                    _check_target_device(func, local.device, kw["device"])
                return cls._run_elementwise(func, ref, args, kw)

            raise NotImplementedError(
                f"Operation {func} is not supported on owned-shard DTensor "
                f"(global shape {tuple(ref.shape)}): the result would not "
                f"preserve the 1-D owned-node partition layout or depends on "
                f"global node ordering. Call .full_tensor() first for global "
                f"operations, or .to_local() for rank-local operations."
            )

else:
    _OwnedShardDTensor = None  # type: ignore[assignment,misc]

    def _check_owned_shard_matches_partition(  # type: ignore[misc]
        vec: Any,
        partition: Any,
        mesh: Any,
        n_global: int,
        context: str = "apply DSparseTensor to owned-shard DTensor",
    ) -> None:
        return None


def _wrap_owned_shard(
    local_slice: torch.Tensor,
    mesh: Any,
    partition: Any,
    n_global: int,
) -> Any:
    """Build an owned-aware ``DTensor[Shard(0)]`` if DTensor is available."""
    if _OwnedShardDTensor is not None:
        return _OwnedShardDTensor._wrap(local_slice, mesh, partition.owned_nodes, n_global)
    return DTensor.from_local(
        local_slice,
        mesh,
        [Shard(0)],
        shape=torch.Size((int(n_global),)),
        stride=(1,),
    )
