"""Owned-aware ``Shard(0)`` DTensor subclass for :class:`DSparseTensor`.

A plain PyTorch ``DTensor[Shard(0)]`` assumes uniform ``torch.chunk``
shards laid out in rank order. That assumption breaks in two ways for
:class:`~torch_sla.distributed.DSparseTensor` vectors:

1. **Irregular / uneven shard sizes** (``n % world_size != 0``, or
   unbalanced ``rcb`` / ``hilbert`` / ``metis`` partitions): without an
   explicit global ``shape``, ``DTensor.from_local`` computes a wrong,
   rank-inconsistent ``.shape``, and plain ``DTensor.full_tensor()``
   aborts in Gloo or hangs/mismatches in NCCL. Even with ``shape`` set,
   ``DTensor``'s uniform-chunk assumptions make ops like ``mean()``
   silently wrong on non-``torch.chunk`` shard sizes.
2. **Non-monotone global node order** (``rcb`` / ``hilbert`` / ``metis``):
   each rank owns an arbitrary subset ``Partition.owned_nodes`` of
   global indices, so rank-order concatenation returns a silently
   permuted vector.

:class:`_OwnedShardDTensor` carries ``_owned_nodes``, ``_n_global``, and
a deterministic cross-rank partition fingerprint ``_part_key``, sets the
true global ``shape=(n_global,)`` / ``stride=(1,)`` on every rank,
overrides ``full_tensor()`` and ``redistribute()``, and enforces a
single strict allowlist in ``__torch_function__`` with a fail-closed
``__torch_dispatch__`` guard. Overriding ``__torch_function__`` is
essential because PyTorch 2.10's C++ DTensor fast path intercepts
``DTensor`` subclasses before ``__torch_dispatch__`` is reached.
``_OwnedShardDTensor`` itself is tested on PyTorch 2.1.2 (using
``torch.distributed._tensor.device_mesh``), 2.2.2, 2.4.1, 2.8.0, 2.10.0,
and 2.16.0; the distributed examples and the rest of
``tests/distributed/`` require PyTorch >= 2.2 (where
``torch.distributed.device_mesh`` was introduced). GitHub Actions CI
exercises the PyTorch >= 2.5 fast construction branch; the 2.2--2.4 and
2.1 branches are verified locally.

* **Elementwise unary / binary / ternary / in-place ops** execute on the
  rank-local owned slices, validate partition compatibility via the
  deterministic ``_part_key`` (no conditional collectives), and preserve
  ``_OwnedShardDTensor`` metadata and first-order autograd (in-place ops
  with ``requires_grad=True`` operands raise ``RuntimeError`` under
  autograd; ``backward()`` must be called collectively on all ranks;
  double backward / ``create_graph=True`` raises ``RuntimeError``).
* **Exact full-vector scalar reductions** (``sum``, ``mean``, ``norm`` /
  ``linalg.norm`` / ``linalg.vector_norm``, ``dot`` / ``inner`` / ``@``,
  ``vdot``, ``min``/``amin``, ``max``/``amax``, ``prod``, ``any``,
  ``all``, ``nansum``, ``count_nonzero``, ``equal``, ``allclose``)
  reduce directly across the mesh with NaN propagation, empty-shard
  handling, and autograd support, returning a 0-D ``DTensor[Replicate()]``
  (or Python ``bool`` for ``equal``/``allclose``).
* **Every other operation** (reshapes, views, indexing, slicing,
  concatenation, order-dependent ops, ``keepdim=True`` reductions,
  ``out=`` arguments, cross-device moves, or mixing incompatible
  partitions / non-scalar plain tensors) fails loudly with
  ``NotImplementedError``, ``ValueError``, or ``RuntimeError``.
"""

from __future__ import annotations

import hashlib
import inspect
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

# DTensor support (PyTorch 2.0+). PyTorch >=2.4 exposes
# ``torch.distributed.tensor`` with ``Partial``; PyTorch 2.1--2.3 use
# ``torch.distributed._tensor`` where ``Partial`` was named ``_Partial``
# (2.1--2.2) or ``Partial`` (2.3+).
try:
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.placement_types import Partial, Replicate, Shard

    try:
        from torch.distributed.tensor._dtensor_spec import (
            DTensorSpec as _DTensorSpec,
            TensorMeta as _TensorMeta,
        )
    except ImportError:
        _DTensorSpec = None  # type: ignore[assignment,misc]
        _TensorMeta = None  # type: ignore[assignment,misc]

    DTENSOR_AVAILABLE = True
    _dtensor_module: Optional[str] = "torch.distributed.tensor"
except ImportError:
    _DTensorSpec = None  # type: ignore[assignment,misc]
    _TensorMeta = None  # type: ignore[assignment,misc]
    try:
        from torch.distributed._tensor import DTensor  # type: ignore[no-redef]
        from torch.distributed._tensor.placement_types import (  # type: ignore[no-redef]
            Replicate,
            Shard,
        )

        try:
            from torch.distributed._tensor.placement_types import (  # type: ignore[no-redef]
                Partial,
            )
        except ImportError:
            from torch.distributed._tensor.placement_types import (  # type: ignore[attr-defined,no-redef]
                _Partial as Partial,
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

_FROM_LOCAL_HAS_SHAPE: bool = bool(
    DTENSOR_AVAILABLE
    and DTensor is not None
    and "shape" in inspect.signature(DTensor.from_local).parameters
)


def _is_dtensor(x: Any) -> bool:
    """Check if ``x`` is a ``DTensor`` instance."""
    if not DTENSOR_AVAILABLE or DTensor is None:
        return False
    return isinstance(x, DTensor)


def _mesh_group(mesh: Any) -> Any:
    if mesh is not None and hasattr(mesh, "get_group"):
        return mesh.get_group()
    return None


def _mesh_size(mesh: Any) -> int:
    if mesh is None:
        return 1
    if hasattr(mesh, "size"):
        return int(mesh.size())
    return 1


def _is_distributed_mesh(mesh: Any) -> bool:
    return bool(
        mesh is not None and DIST_AVAILABLE and dist.is_initialized() and _mesh_size(mesh) > 1
    )


def _mesh_comm_device(mesh: Any, fallback: Optional[torch.device] = None) -> torch.device:
    """Return the local device compatible with ``mesh``'s process-group backend."""
    if (
        fallback is not None
        and mesh is not None
        and getattr(mesh, "device_type", None) == fallback.type
    ):
        return fallback
    if (
        mesh is not None
        and getattr(mesh, "device_type", None) == "cuda"
        and torch.cuda.is_available()
    ):
        return torch.device("cuda", torch.cuda.current_device())
    if fallback is not None:
        return fallback
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Deterministic global partition fingerprint (_part_key).
#
# Every rank holds the exact same 16-byte digest of all ranks' owned_nodes
# in rank order. Partition compatibility is therefore a pure local O(1)
# bytes equality check -- never a conditional collective driven by
# rank-local object identity (eliminating collective deadlock hazards).
# ---------------------------------------------------------------------------


def _hash_owned_local(owned_nodes: torch.Tensor) -> bytes:
    arr = owned_nodes.detach().cpu().to(torch.int64).contiguous()
    return hashlib.blake2b(arr.numpy().tobytes(), digest_size=16).digest()


def compute_part_key_from_ids(partition_ids: torch.Tensor, world_size: int) -> bytes:
    """Compute the global partition key locally in a single O(N) pass when
    every rank holds the identical ``partition_ids`` vector (zero
    communication). Produces the exact same 16-byte digest as
    :func:`compute_part_key_collective`."""
    import numpy as np

    ws = int(world_size)
    pids = partition_ids.detach().cpu().to(torch.int64).contiguous()
    n = int(pids.numel())
    if n == 0:
        empty_digest = hashlib.blake2b(b"", digest_size=16).digest()
        return hashlib.blake2b(empty_digest * ws, digest_size=16).digest()

    chunk = 1 << 20
    # Fast single-pass path when partition_ids is non-decreasing (e.g. simple).
    if n == 1 or bool((pids[1:] >= pids[:-1]).all().item()):
        counts = torch.bincount(pids, minlength=ws).tolist()
        digests = []
        off = 0
        for r in range(ws):
            c = int(counts[r])
            h = hashlib.blake2b(digest_size=16)
            end_r = off + c
            while off < end_r:
                nxt = min(off + chunk, end_r)
                h.update(np.arange(off, nxt, dtype=np.int64).tobytes())
                off = nxt
            digests.append(h.digest())
        return hashlib.blake2b(b"".join(digests), digest_size=16).digest()

    # General non-monotone single-pass O(N) bucket sort (independent of P).
    hashers = [hashlib.blake2b(digest_size=16) for _ in range(ws)]
    try:
        from scipy.sparse import coo_matrix

        pids_np = pids.numpy()
        ones = np.ones(min(chunk, n), dtype=np.int8)
        local_cols = np.arange(min(chunk, n), dtype=np.int32)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            m = end - start
            sub = pids_np[start:end].astype(np.int32, copy=False)
            csr = coo_matrix((ones[:m], (sub, local_cols[:m])), shape=(ws, m)).tocsr()
            indptr = csr.indptr
            idx64 = csr.indices.astype(np.int64) + start
            for r in range(ws):
                a, b = int(indptr[r]), int(indptr[r + 1])
                if b > a:
                    hashers[r].update(idx64[a:b].tobytes())
    except ImportError:
        order = torch.argsort(pids, stable=True)
        counts = torch.bincount(pids, minlength=ws).tolist()
        off = 0
        for r in range(ws):
            c = int(counts[r])
            if c:
                hashers[r].update(order[off : off + c].numpy().tobytes())
                off += c
    return hashlib.blake2b(b"".join(h.digest() for h in hashers), digest_size=16).digest()


def compute_part_key_collective(
    owned_nodes: torch.Tensor,
    mesh: Any,
    device: Optional[torch.device] = None,
) -> bytes:
    """Compute the exact same global partition key via a single 16-byte
    ``uint8`` ``all_gather`` across ``mesh``."""
    local_digest = _hash_owned_local(owned_nodes)
    if not _is_distributed_mesh(mesh):
        return hashlib.blake2b(local_digest, digest_size=16).digest()
    comm_dev = _mesh_comm_device(mesh, fallback=device)
    t = torch.tensor(list(local_digest), dtype=torch.uint8, device=comm_dev)
    world = _mesh_size(mesh)
    gathered = [torch.empty_like(t) for _ in range(world)]
    dist.all_gather(gathered, t, group=_mesh_group(mesh))
    joined = b"".join(bytes(g.cpu().tolist()) for g in gathered)
    return hashlib.blake2b(joined, digest_size=16).digest()


def ensure_partition_key(
    partition: Any,
    mesh: Any,
    device: Optional[torch.device] = None,
    *,
    partition_ids: Optional[torch.Tensor] = None,
) -> bytes:
    """Return (and cache on ``partition._part_key``) the global partition key."""
    key = getattr(partition, "_part_key", None)
    if isinstance(key, bytes):
        return key
    if partition_ids is not None:
        key = compute_part_key_from_ids(partition_ids, _mesh_size(mesh))
    else:
        key = compute_part_key_collective(partition.owned_nodes, mesh, device=device)
    try:
        partition._part_key = key
    except Exception:
        pass
    return key


# ---------------------------------------------------------------------------
# Collective primitives (handling complex, bool, int16, NaN, and autograd).
# ---------------------------------------------------------------------------


def _all_reduce_sum_raw(t: torch.Tensor, mesh: Any) -> torch.Tensor:
    if not _is_distributed_mesh(mesh):
        return t
    group = _mesh_group(mesh)
    if t.is_complex():
        real_view = torch.view_as_real(t.resolve_conj().contiguous()).clone()
        dist.all_reduce(real_view, op=dist.ReduceOp.SUM, group=group)
        return torch.view_as_complex(real_view)
    if t.dtype == torch.int16:
        w = t.to(torch.int32)
        dist.all_reduce(w, op=dist.ReduceOp.SUM, group=group)
        return w.to(torch.int16)
    out = t.clone()
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
    return out


def _all_reduce_op_raw(t: torch.Tensor, op: Any, mesh: Any) -> torch.Tensor:
    if not _is_distributed_mesh(mesh):
        return t
    group = _mesh_group(mesh)
    if t.dtype == torch.int16:
        w = t.to(torch.int32)
        dist.all_reduce(w, op=op, group=group)
        return w.to(torch.int16)
    out = t.clone()
    dist.all_reduce(out, op=op, group=group)
    return out


class _BroadcastScalarToShardFn(torch.autograd.Function):
    """Differentiable broadcast of a replicated 0-D scalar into a rank-local
    owned-shard computation. Forward is a view; backward sums every rank's
    partial cotangent via ``all_reduce(SUM)`` so the replicated scalar
    receives the exact global gradient."""

    @staticmethod
    def forward(ctx, s: torch.Tensor, mesh: Any) -> torch.Tensor:  # type: ignore[override]
        ctx.mesh = mesh
        return s.view_as(s)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        if grad_output is None:
            return None, None
        return _all_reduce_sum_raw(grad_output, ctx.mesh), None


class _DifferentiableAllReduceSum(torch.autograd.Function):
    """All-reduce SUM matching PyTorch DTensor's ``Partial('sum') -> Replicate()``
    backward semantics (identity on ``grad_output`` because every rank
    differentiates the same logical global scalar)."""

    @staticmethod
    def forward(ctx, t: torch.Tensor, mesh: Any) -> torch.Tensor:  # type: ignore[override]
        return _all_reduce_sum_raw(t.detach(), mesh)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        return grad_output, None


def _all_reduce_sum(t: torch.Tensor, mesh: Any) -> torch.Tensor:
    if torch.is_grad_enabled() and t.requires_grad:
        out: torch.Tensor = _DifferentiableAllReduceSum.apply(t, mesh)
        return out
    return _all_reduce_sum_raw(t, mesh)


def _global_has_nan(work: torch.Tensor, mesh: Any) -> bool:
    if not (work.is_floating_point() or work.is_complex()):
        return False
    local_nan = bool(work.numel() > 0 and torch.isnan(work.detach()).any().item())
    if not _is_distributed_mesh(mesh):
        return local_nan
    flag = torch.tensor(1 if local_nan else 0, dtype=torch.int64, device=work.device)
    return bool(_all_reduce_op_raw(flag, dist.ReduceOp.MAX, mesh).item() == 1)


class _DifferentiableGlobalExtremum(torch.autograd.Function):
    """Differentiable global min / max / amin / amax / norm(±inf) with exact
    NaN propagation and tie-splitting across all ranks."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        local: torch.Tensor,
        mesh: Any,
        is_min: bool,
        use_abs: bool,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        work = local.detach().abs() if use_abs else local.detach()
        if _global_has_nan(work, mesh):
            ctx.save_for_backward(local.detach())
            ctx.is_nan = True
            ctx.use_abs = use_abs
            ctx.mesh = mesh
            return torch.tensor(float("nan"), dtype=out_dtype, device=local.device)

        op = dist.ReduceOp.MIN if is_min else dist.ReduceOp.MAX
        if work.numel() > 0:
            local_ext = work.min() if is_min else work.max()
        elif use_abs:
            ident = float("inf") if is_min else 0.0
            local_ext = torch.tensor(ident, dtype=out_dtype, device=local.device)
        else:
            ident = float("inf") if is_min else float("-inf")
            local_ext = torch.tensor(ident, dtype=out_dtype, device=local.device)
        global_ext = _all_reduce_op_raw(local_ext, op, mesh).to(out_dtype)
        ctx.save_for_backward(local.detach(), global_ext)
        ctx.is_nan = False
        ctx.use_abs = use_abs
        ctx.mesh = mesh
        return global_ext

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        if grad_output is None:
            return None, None, None, None, None
        if ctx.is_nan:
            (local,) = ctx.saved_tensors
            return torch.full_like(local, float("nan")), None, None, None, None
        local, global_ext = ctx.saved_tensors
        work = local.abs() if ctx.use_abs else local
        mask = (work == global_ext).to(work.dtype)
        local_cnt = mask.sum()
        global_cnt = _all_reduce_sum_raw(local_cnt, ctx.mesh).clamp_min(1.0)
        if ctx.use_abs:
            unit = local.sgn() if local.is_complex() else local.sign()
            grad_local = grad_output * mask * unit / global_cnt
        else:
            grad_local = grad_output * mask / global_cnt
        return grad_local, None, None, None, None


class _DifferentiableGlobalProd(torch.autograd.Function):
    """Differentiable global product across ranks (exact even with zeros)."""

    @staticmethod
    def forward(ctx, local_prod: torch.Tensor, mesh: Any) -> torch.Tensor:  # type: ignore[override]
        lp = local_prod.detach()
        if not _is_distributed_mesh(mesh):
            ctx.other_prod = torch.ones_like(lp)
            return lp
        world = _mesh_size(mesh)
        rank = dist.get_rank(group=_mesh_group(mesh))
        gathered = [torch.empty_like(lp) for _ in range(world)]
        dist.all_gather(gathered, lp, group=_mesh_group(mesh))
        # Product of all ranks and product of all ranks except this one.
        full = gathered[0]
        for g in gathered[1:]:
            full = full * g
        others = [g for i, g in enumerate(gathered) if i != rank]
        other_prod = others[0]
        for g in others[1:]:
            other_prod = other_prod * g
        ctx.other_prod = other_prod
        return full

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        if grad_output is None:
            return None, None
        return grad_output * ctx.other_prod, None


# ---------------------------------------------------------------------------
# Single-source-of-truth Python-level (__torch_function__) allowlist.
# ---------------------------------------------------------------------------


def _collect_torch_funcs(
    torch_names: Sequence[str] = (),
    tensor_names: Sequence[str] = (),
    extra: Sequence[Any] = (),
) -> frozenset:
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
    getters = []
    for name in prop_names:
        desc = getattr(torch.Tensor, name, None)
        if desc is not None and hasattr(desc, "__get__"):
            getters.append(desc.__get__)
    return frozenset(getters)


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
    # Unary math / activations / clamping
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
    # Copy / detach / 1-D transpose no-op
    "clone",
    "detach",
    "t",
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
        "square_",
        "sqrt_",
        "rsqrt_",
        "sign_",
        "floor_",
        "ceil_",
        "trunc_",
        "round_",
        "frac_",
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
    ),
)

_TF_SUM_FUNCS = _collect_torch_funcs(("sum",), ("sum",))
_TF_NANSUM_FUNCS = _collect_torch_funcs(("nansum",), ("nansum",))
_TF_MEAN_FUNCS = _collect_torch_funcs(("mean",), ("mean",))
_TF_NORM_FUNCS = _collect_torch_funcs(
    ("norm",),
    ("norm",),
    extra=(
        getattr(torch.linalg, "norm", None),
        getattr(torch.linalg, "vector_norm", None),
    ),
)
_TF_DOT_FUNCS = _collect_torch_funcs(("dot", "inner"), ("dot", "inner"))
_TF_VDOT_FUNCS = _collect_torch_funcs(("vdot",), ("vdot",))
_TF_MATMUL_FUNCS = _collect_torch_funcs(("matmul",), ("matmul", "__matmul__"))
_TF_MIN_FUNCS = _collect_torch_funcs(("min",), ("min",))
_TF_MAX_FUNCS = _collect_torch_funcs(("max",), ("max",))
_TF_AMIN_FUNCS = _collect_torch_funcs(("amin",), ("amin",))
_TF_AMAX_FUNCS = _collect_torch_funcs(("amax",), ("amax",))
_TF_PROD_FUNCS = _collect_torch_funcs(("prod",), ("prod",))
_TF_ANY_FUNCS = _collect_torch_funcs(("any",), ("any",))
_TF_ALL_FUNCS = _collect_torch_funcs(("all",), ("all",))
_TF_COUNT_NONZERO_FUNCS = _collect_torch_funcs(("count_nonzero",), ("count_nonzero",))
_TF_EQUAL_FUNCS = _collect_torch_funcs(("equal",), ("equal",))
_TF_ALLCLOSE_FUNCS = _collect_torch_funcs(("allclose",), ("allclose",))
_TF_REAL_FUNCS = _collect_torch_funcs(("real",), ())
_TF_IMAG_FUNCS = _collect_torch_funcs(("imag",), ())
_TF_TYPE_AS_FUNCS = _collect_torch_funcs((), ("type_as",))
_TF_REQUIRES_GRAD_FUNCS = _collect_torch_funcs((), ("requires_grad_",))


# ---------------------------------------------------------------------------
# Argument parsers & validators (positional AND keyword forms unified).
# ---------------------------------------------------------------------------


def _extract_input_arg(
    args: tuple, kw: dict, input_keys: Tuple[str, ...] = ("input", "self")
) -> Tuple[Any, tuple, dict]:
    """Return ``(inp, rest_args, rest_kw)`` supporting positional or keyword input."""
    if len(args) >= 1:
        return args[0], args[1:], dict(kw)
    rem = dict(kw)
    for k in input_keys:
        if k in rem:
            return rem.pop(k), (), rem
    raise TypeError("Missing required input tensor argument.")


def _check_reduction_dim_and_keepdim(func: Any, dim: Any, keepdim: bool) -> None:
    if keepdim:
        raise NotImplementedError(
            f"Operation {func} with keepdim=True is not supported on "
            f"owned-shard DTensor because the result is a non-scalar 1-D "
            f"tensor rather than an owned-shard vector. Call .full_tensor() "
            f"first."
        )
    if dim is None:
        return
    dims = [dim] if isinstance(dim, int) else list(dim)
    for d in dims:
        if d not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of [-1, 0], " f"but got {d})"
            )


def _parse_reduction_args(
    func: Any,
    args: tuple,
    kw: dict,
    *,
    input_keys: Tuple[str, ...] = ("input", "self"),
    has_ord: bool = False,
    ord_kw: str = "p",
    has_dtype: bool = True,
    has_keepdim: bool = True,
) -> Tuple[Any, Any, Any, bool, Any]:
    """Unified positional/keyword parser for all 1-D scalar reductions.

    Returns ``(inp, ord_val, dim, keepdim, dtype)`` and rejects unknown
    keyword arguments instead of silently ignoring them.
    """
    inp, rest, rem = _extract_input_arg(args, kw, input_keys=input_keys)
    ord_val = None
    dim = None
    keepdim = False
    dtype = None
    idx = 0

    if has_ord:
        if idx < len(rest):
            ord_val = rest[idx]
            idx += 1
        elif ord_kw in rem:
            ord_val = rem.pop(ord_kw)
        elif ord_kw == "ord" and "p" in rem:
            ord_val = rem.pop("p")

    if idx < len(rest):
        # e.g. torch.sum(x, dtype=...) vs torch.sum(x, 0, False, dtype=...)
        if isinstance(rest[idx], torch.dtype) and has_dtype:
            dtype = rest[idx]
            idx += 1
        else:
            dim = rest[idx]
            idx += 1
    elif "dim" in rem:
        dim = rem.pop("dim")
    elif "axis" in rem:
        dim = rem.pop("axis")

    if has_keepdim:
        if idx < len(rest):
            keepdim = bool(rest[idx])
            idx += 1
        elif "keepdim" in rem:
            keepdim = bool(rem.pop("keepdim"))

    if has_dtype:
        if idx < len(rest):
            dtype = rest[idx]
            idx += 1
        elif "dtype" in rem:
            dtype = rem.pop("dtype")

    if idx < len(rest):
        raise TypeError(f"{func} received unexpected extra positional arguments: {rest[idx:]}")
    if rem:
        raise TypeError(f"{func} received unexpected keyword argument(s): {sorted(rem)}")

    _check_reduction_dim_and_keepdim(func, dim, keepdim)
    return inp, ord_val, dim, keepdim, dtype


def _check_target_device(func: Any, cur_device: torch.device, target: Any) -> None:
    if target is None:
        return
    target_dev = torch.device(target)
    if target_dev.type == "cuda" and target_dev.index is None and torch.cuda.is_available():
        target_dev = torch.device("cuda", torch.cuda.current_device())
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


def _check_device_for_tf(func: Any, cur_device: torch.device, args: tuple, kw: dict) -> None:
    if func is torch.Tensor.cpu:
        _check_target_device(func, cur_device, "cpu")
        return
    if func is torch.Tensor.cuda:
        dev_arg = args[1] if len(args) > 1 else kw.get("device", None)
        if dev_arg is None:
            _check_target_device(func, cur_device, "cuda")
        elif isinstance(dev_arg, int):
            _check_target_device(func, cur_device, torch.device("cuda", dev_arg))
        else:
            _check_target_device(func, cur_device, dev_arg)
        return
    if "device" in kw:
        _check_target_device(func, cur_device, kw["device"])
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

    _SHARD0_TUPLE = (Shard(0),)
    _SHARD0_LIST = [Shard(0)]
    _REPLICATE_LIST = [Replicate()]

    def _build_owned_dtensor_raw(
        local_slice: torch.Tensor,
        mesh: Any,
        owned_nodes: torch.Tensor,
        n_glob: int,
        part_key: bytes,
        *,
        requires_grad: bool = False,
        ref_spec: Any = None,
    ) -> "_OwnedShardDTensor":
        """Construct an ``_OwnedShardDTensor`` without creating an autograd
        node (called directly when no grad is needed, or inside
        ``_FromLocalOwned.forward``)."""
        lt = local_slice.detach() if local_slice.requires_grad else local_slice
        if (
            _DTensorSpec is not None
            and _TensorMeta is not None
            and mesh is not None
            and (lt.is_meta or lt.device.type == mesh.device_type)
        ):
            if (
                ref_spec is not None
                and ref_spec.tensor_meta is not None
                and ref_spec.tensor_meta.dtype == lt.dtype
            ):
                spec = ref_spec
            else:
                spec = _DTensorSpec(
                    mesh,
                    _SHARD0_TUPLE,
                    tensor_meta=_TensorMeta(torch.Size((n_glob,)), (1,), lt.dtype),
                )
            obj = DTensor.__new__(_OwnedShardDTensor, lt, spec, requires_grad=requires_grad)
            obj._owned_nodes = owned_nodes  # type: ignore[attr-defined]
            obj._n_global = n_glob  # type: ignore[attr-defined]
            obj._part_key = part_key  # type: ignore[attr-defined]
            return obj  # type: ignore[return-value]

        if _FROM_LOCAL_HAS_SHAPE:
            with torch.no_grad():
                obj = DTensor.from_local(
                    lt,
                    mesh,
                    _SHARD0_LIST,
                    run_check=False,
                    shape=torch.Size((n_glob,)),
                    stride=(1,),
                )
            if requires_grad:
                obj.requires_grad_(True)
        else:
            # PyTorch 2.0--2.1: DTensor.from_local lacked shape=/stride=,
            # while DTensor.__new__ accepts them directly.
            if mesh is not None and not lt.is_meta and lt.device.type != mesh.device_type:
                lt = lt.to(mesh.device_type)
            if requires_grad:
                lt = lt.view_as(lt).requires_grad_(True)
            obj = DTensor(
                lt,
                mesh,
                _SHARD0_TUPLE,
                shape=torch.Size((n_glob,)),
                dtype=lt.dtype,
                requires_grad=requires_grad,
                stride=(1,),
            )
        obj.__class__ = _OwnedShardDTensor
        obj._owned_nodes = owned_nodes  # type: ignore[attr-defined]
        obj._n_global = n_glob  # type: ignore[attr-defined]
        obj._part_key = part_key  # type: ignore[attr-defined]
        return obj  # type: ignore[return-value]

    class _FromLocalOwned(torch.autograd.Function):
        @staticmethod
        def forward(  # type: ignore[override]
            ctx,
            local_slice: torch.Tensor,
            mesh: Any,
            owned_nodes: torch.Tensor,
            n_glob: int,
            part_key: bytes,
        ) -> "_OwnedShardDTensor":
            return _build_owned_dtensor_raw(
                local_slice, mesh, owned_nodes, n_glob, part_key, requires_grad=False
            )

        @staticmethod
        def backward(ctx, grad_output: Any):  # type: ignore[override]
            if grad_output is None:
                return None, None, None, None, None
            grad_local = (
                grad_output._local_tensor if isinstance(grad_output, DTensor) else grad_output
            )
            return grad_local, None, None, None, None

    class _ToLocalOwned(torch.autograd.Function):
        @staticmethod
        def forward(ctx, dt: "_OwnedShardDTensor") -> torch.Tensor:  # type: ignore[override]
            ctx.mesh = dt._spec.mesh
            ctx.owned_nodes = dt._owned_nodes
            ctx.n_global = dt._n_global
            ctx.part_key = dt._part_key
            lt = dt._local_tensor
            return lt.view_as(lt)

        @staticmethod
        def backward(ctx, grad_local: torch.Tensor):  # type: ignore[override]
            if grad_local is None:
                return None
            return _OwnedShardDTensor._wrap(
                grad_local,
                ctx.mesh,
                ctx.owned_nodes,
                ctx.n_global,
                part_key=ctx.part_key,
            )

    _DTENSOR_HAS_FULL_TENSOR: bool = hasattr(DTensor, "full_tensor")

    if not _DTENSOR_HAS_FULL_TENSOR:

        class _CompatReplicatedDTensor(DTensor):
            """PyTorch 2.0--2.1 shim adding ``.full_tensor()`` to replicated
            scalar DTensors returned by owned-shard reductions."""

            __torch_function__ = torch._C._disabled_torch_function_impl  # type: ignore[assignment]

            def full_tensor(self, *, grad_placements: Any = None) -> torch.Tensor:
                return self.to_local()

    def _finalize_replicated_scalar(dt: DTensor) -> DTensor:
        if not _DTENSOR_HAS_FULL_TENSOR:
            dt.__class__ = _CompatReplicatedDTensor  # type: ignore[assignment]
        return dt

    class _WrapReplicatedScalarFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, scalar: torch.Tensor, mesh: Any) -> DTensor:  # type: ignore[override]
            with torch.no_grad():
                dt = DTensor.from_local(scalar.detach(), mesh, [Replicate()], run_check=False)
            return _finalize_replicated_scalar(dt)

        @staticmethod
        def backward(ctx, grad_output: Any):  # type: ignore[override]
            if grad_output is None:
                return None, None
            grad_s = grad_output._local_tensor if isinstance(grad_output, DTensor) else grad_output
            return grad_s, None

    def _wrap_replicated_scalar(scalar: torch.Tensor, mesh: Any) -> DTensor:
        if scalar.ndim != 0:
            scalar = scalar.reshape(())
        if torch.is_grad_enabled() and scalar.requires_grad:
            out: DTensor = _WrapReplicatedScalarFn.apply(scalar, mesh)
            return out
        dt = DTensor.from_local(scalar, mesh, [Replicate()], run_check=False)
        return _finalize_replicated_scalar(dt)

    def _unwrap_local(dt: "_OwnedShardDTensor") -> torch.Tensor:
        if torch.is_grad_enabled() and dt.requires_grad:
            out: torch.Tensor = _ToLocalOwned.apply(dt)
            return out
        return dt._local_tensor

    def _check_compatible_owned_shards(
        ref: "_OwnedShardDTensor", other: "_OwnedShardDTensor"
    ) -> None:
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
        if other._part_key != ref._part_key:
            raise ValueError(
                "Cannot combine owned-shard DTensors: operands come from "
                "different partitions (owned_nodes do not match across all ranks)."
            )

    def _check_owned_shard_matches_partition(
        vec: Any,
        partition: Any,
        mesh: Any,
        n_global: int,
        context: str = "apply DSparseTensor to owned-shard DTensor",
    ) -> None:
        if not isinstance(vec, _OwnedShardDTensor):
            return
        if vec._spec.mesh != mesh:
            raise ValueError(f"Cannot {context}: DeviceMesh mismatch ({vec._spec.mesh} vs {mesh}).")
        if vec._n_global != int(n_global):
            raise ValueError(
                f"Cannot {context}: global size mismatch ({vec._n_global} vs {int(n_global)})."
            )
        part_key = ensure_partition_key(partition, mesh, device=vec._local_tensor.device)
        if vec._part_key != part_key:
            raise ValueError(
                f"Cannot {context}: operands come from different partitions "
                f"(owned_nodes do not match across all ranks)."
            )

    # -----------------------------------------------------------------------
    # Reduction implementations (exact on uneven, empty, NaN, and autograd).
    # -----------------------------------------------------------------------

    def _compute_sum(
        local: torch.Tensor, mesh: Any, dtype: Any, *, nansum: bool = False
    ) -> DTensor:
        if nansum:
            ls = local.nansum(dtype=dtype) if dtype is not None else local.nansum()
        else:
            ls = local.sum(dtype=dtype) if dtype is not None else local.sum()
        return _wrap_replicated_scalar(_all_reduce_sum(ls, mesh), mesh)

    def _compute_mean(local: torch.Tensor, mesh: Any, n_global: int, dtype: Any) -> DTensor:
        eff_dtype = dtype if dtype is not None else local.dtype
        if not (eff_dtype.is_floating_point or eff_dtype.is_complex):
            raise RuntimeError(
                f"mean(): could not infer output dtype. Input dtype must be "
                f"either a floating point or complex dtype. Got: {eff_dtype}"
            )
        if n_global == 0:
            val = torch.tensor(float("nan"), dtype=eff_dtype, device=local.device)
            return _wrap_replicated_scalar(val, mesh)
        ls = local.sum(dtype=eff_dtype)
        return _wrap_replicated_scalar(_all_reduce_sum(ls, mesh) / float(n_global), mesh)

    def _compute_norm(
        local: torch.Tensor,
        mesh: Any,
        n_global: int,
        ord_val: Any,
        dtype: Any,
    ) -> DTensor:
        p = 2.0 if (ord_val is None or ord_val == "fro") else float(ord_val)
        if dtype is not None:
            work = local.to(dtype)
            out_dtype = _real_dtype_for_norm(dtype)
        else:
            work = local
            out_dtype = _real_dtype_for_norm(local.dtype)
        dev = work.device
        if n_global == 0:
            if math.isinf(p) or p < 0:
                raise RuntimeError(
                    f"linalg.vector_norm cannot compute the {ord_val} norm on "
                    f"an empty tensor because the operation does not have an identity"
                )
            return _wrap_replicated_scalar(torch.tensor(0.0, dtype=out_dtype, device=dev), mesh)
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
        elif math.isinf(p):
            is_min = p < 0
            if torch.is_grad_enabled() and work.requires_grad:
                res = _DifferentiableGlobalExtremum.apply(work, mesh, is_min, True, out_dtype)
            elif _global_has_nan(work, mesh):
                res = torch.tensor(float("nan"), dtype=out_dtype, device=dev)
            else:
                op = dist.ReduceOp.MIN if is_min else dist.ReduceOp.MAX
                if work.numel() > 0:
                    local_m = work.abs().min() if is_min else work.abs().max()
                else:
                    ident = float("inf") if is_min else 0.0
                    local_m = torch.tensor(ident, dtype=out_dtype, device=dev)
                res = _all_reduce_op_raw(local_m, op, mesh)
        else:
            local_p = work.abs().pow(p).sum()
            res = _all_reduce_sum(local_p, mesh).pow(1.0 / p)
        return _wrap_replicated_scalar(res.to(out_dtype), mesh)

    def _compute_minmax(
        local: torch.Tensor, mesh: Any, n_global: int, is_min: bool, func: Any
    ) -> DTensor:
        if local.is_complex():
            raise RuntimeError(f"{func} is not implemented for complex tensors.")
        if n_global == 0:
            raise RuntimeError(
                f"{func}: Expected reduction dim to be specified for " f"input.numel() == 0."
            )
        if torch.is_grad_enabled() and local.requires_grad:
            res = _DifferentiableGlobalExtremum.apply(local, mesh, is_min, False, local.dtype)
            return _wrap_replicated_scalar(res, mesh)
        op = dist.ReduceOp.MIN if is_min else dist.ReduceOp.MAX
        if local.dtype == torch.bool:
            val_i = (
                int((local.min() if is_min else local.max()).item())
                if local.numel() > 0
                else (1 if is_min else 0)
            )
            t = torch.tensor(val_i, dtype=torch.int64, device=local.device)
            return _wrap_replicated_scalar(_all_reduce_op_raw(t, op, mesh).to(torch.bool), mesh)
        if _global_has_nan(local, mesh):
            return _wrap_replicated_scalar(
                torch.tensor(float("nan"), dtype=local.dtype, device=local.device),
                mesh,
            )
        if local.numel() > 0:
            local_ext = local.min() if is_min else local.max()
        elif local.is_floating_point():
            ident = float("inf") if is_min else float("-inf")
            local_ext = torch.tensor(ident, dtype=local.dtype, device=local.device)
        else:
            info = torch.iinfo(local.dtype)
            ident = info.max if is_min else info.min
            local_ext = torch.tensor(ident, dtype=local.dtype, device=local.device)
        return _wrap_replicated_scalar(_all_reduce_op_raw(local_ext, op, mesh), mesh)

    def _compute_prod(local: torch.Tensor, mesh: Any, dtype: Any) -> DTensor:
        eff_dtype = dtype if dtype is not None else local.dtype
        if eff_dtype.is_complex:
            raise NotImplementedError(
                "prod() on complex owned-shard DTensor is not supported; "
                "call .full_tensor().prod() instead."
            )
        lp = local.prod(dtype=dtype) if dtype is not None else local.prod()
        if torch.is_grad_enabled() and lp.requires_grad:
            res = _DifferentiableGlobalProd.apply(lp, mesh)
        else:
            res = _all_reduce_op_raw(lp, dist.ReduceOp.PRODUCT, mesh)
        return _wrap_replicated_scalar(res, mesh)

    def _compute_any_all(local: torch.Tensor, mesh: Any, is_any: bool) -> DTensor:
        if local.numel() > 0:
            flag_val = int((local.any() if is_any else local.all()).item())
        else:
            flag_val = 0 if is_any else 1
        t = torch.tensor(flag_val, dtype=torch.int64, device=local.device)
        op = dist.ReduceOp.MAX if is_any else dist.ReduceOp.MIN
        out_dtype = torch.uint8 if local.dtype == torch.uint8 else torch.bool
        return _wrap_replicated_scalar(_all_reduce_op_raw(t, op, mesh).to(out_dtype), mesh)

    class _OwnedShardDTensor(DTensor):
        """``DTensor[Shard(0)]`` carrying irregular ``owned_nodes`` metadata.

        Preserves exact global ``.shape`` on every rank, propagates its
        subclass and autograd across elementwise arithmetic, computes exact
        scalar reductions for arbitrary uneven/non-monotone/NaN inputs,
        reconstructs global vectors in global node order via
        :meth:`full_tensor`, and fails loudly on unsupported ops or
        mismatched partitions.

        Note: on complex tensors, :attr:`real` and :attr:`imag` return
        contiguous copies rather than views.
        """

        _owned_nodes: torch.Tensor
        _n_global: int
        _part_key: bytes

        @staticmethod
        def _wrap(
            local_slice: torch.Tensor,
            mesh: Any,
            owned_nodes: torch.Tensor,
            n_global: int,
            *,
            part_key: Optional[bytes] = None,
            ref_spec: Any = None,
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
            if part_key is None:
                part_key = compute_part_key_collective(owned_nodes, mesh, device=local_slice.device)
            if local_slice.requires_grad and torch.is_grad_enabled():
                out: _OwnedShardDTensor = _FromLocalOwned.apply(
                    local_slice, mesh, owned_nodes, n_glob, part_key
                )
                return out
            return _build_owned_dtensor_raw(
                local_slice,
                mesh,
                owned_nodes,
                n_glob,
                part_key,
                requires_grad=bool(local_slice.requires_grad),
                ref_spec=ref_spec,
            )

        @property
        def real(self) -> "_OwnedShardDTensor":  # type: ignore[override]
            """Real part as an owned-shard DTensor (returns a contiguous copy
            on complex tensors; returns ``self`` on real tensors)."""
            if not self._local_tensor.is_complex():
                return self
            local = _unwrap_local(self)
            return _OwnedShardDTensor._wrap(
                local.real.contiguous(),
                self._spec.mesh,
                self._owned_nodes,
                self._n_global,
                part_key=self._part_key,
            )

        @property
        def imag(self) -> "_OwnedShardDTensor":  # type: ignore[override]
            """Imaginary part as an owned-shard DTensor (returns a contiguous
            copy on complex tensors; raises ``RuntimeError`` on non-complex)."""
            if not self._local_tensor.is_complex():
                raise RuntimeError("imag is not implemented for tensors with non-complex dtypes.")
            local = _unwrap_local(self)
            return _OwnedShardDTensor._wrap(
                local.imag.contiguous(),
                self._spec.mesh,
                self._owned_nodes,
                self._n_global,
                part_key=self._part_key,
            )

        def to_local(self, *, grad_placements: Any = None) -> torch.Tensor:  # type: ignore[override]
            if grad_placements is None:
                return _unwrap_local(self)
            return super().to_local(grad_placements=grad_placements)

        def full_tensor(
            self, *, grad_placements: Any = None
        ) -> torch.Tensor:  # type: ignore[override]
            from .collectives import gather_owned_to_global

            local = _unwrap_local(self).resolve_conj().contiguous()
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
                return DTensor.from_local(
                    self.full_tensor(), target_mesh, [Replicate()], run_check=False
                )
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
                return _unwrap_local(arg)
            if isinstance(arg, DTensor):
                if arg.ndim == 0:
                    if arg._spec.mesh != ref._spec.mesh:
                        raise ValueError(
                            f"Cannot combine owned-shard DTensor with scalar "
                            f"DTensor on a different DeviceMesh: "
                            f"{ref._spec.mesh} vs {arg._spec.mesh}."
                        )
                    if any(isinstance(p, Partial) for p in arg.placements):
                        p0 = arg.placements[0] if len(arg.placements) == 1 else None
                        ro = getattr(p0, "reduce_op", None)
                        is_sum_partial = isinstance(p0, Partial) and (
                            ro == "sum"
                            or ro == dist.ReduceOp.SUM
                            or str(ro).lower().endswith("sum")
                        )
                        if is_sum_partial:
                            s_loc = (
                                arg.to_local()
                                if (torch.is_grad_enabled() and arg.requires_grad)
                                else arg._local_tensor
                            )
                            s = _all_reduce_sum(s_loc, ref._spec.mesh)
                        else:
                            s = (
                                arg.full_tensor()
                                if hasattr(arg, "full_tensor")
                                else arg.redistribute(arg._spec.mesh, [Replicate()]).to_local()
                            )
                    elif torch.is_grad_enabled() and arg.requires_grad:
                        s = arg.to_local()
                    else:
                        s = arg._local_tensor
                    if torch.is_grad_enabled() and s.requires_grad:
                        return _BroadcastScalarToShardFn.apply(s, ref._spec.mesh)
                    return s
                raise RuntimeError(
                    f"Operation {func} cannot combine an owned-shard DTensor "
                    f"with a plain {arg.ndim}-D DTensor "
                    f"(placements={arg.placements}, shape={tuple(arg.shape)}): "
                    f"plain DTensors do not carry an owned-node partition map."
                )
            if isinstance(arg, torch.Tensor):
                if arg.ndim == 0:
                    if (
                        torch.is_grad_enabled()
                        and arg.requires_grad
                        and _is_distributed_mesh(ref._spec.mesh)
                    ):
                        raise RuntimeError(
                            f"Operation {func} cannot combine an owned-shard "
                            f"DTensor with a plain 0-D torch.Tensor that "
                            f"requires grad on a distributed mesh because a "
                            f"plain tensor carries no placement (replicated vs. "
                            f"rank-local). Keep reduction results as DTensors "
                            f"(e.g. x / x.norm() instead of "
                            f"x / x.norm().full_tensor()), wrap a replicated "
                            f"differentiable scalar explicitly with "
                            f"DTensor.from_local(s, mesh, [Replicate()]), or "
                            f"operate on .to_local() slices for rank-local "
                            f"scalars."
                        )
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
        def _unwrap_seq(cls, args: tuple, ref: "_OwnedShardDTensor", func: Any) -> tuple:
            out = []
            for x in args:
                tx = type(x)
                if tx is cls:
                    if (
                        x._part_key != ref._part_key
                        or x._n_global != ref._n_global
                        or x._spec.mesh != ref._spec.mesh
                    ):
                        _check_compatible_owned_shards(ref, x)
                    out.append(
                        _ToLocalOwned.apply(x)
                        if (x.requires_grad and torch.is_grad_enabled())
                        else x._local_tensor
                    )
                elif tx is float or tx is int or tx is bool or x is None:
                    out.append(x)
                elif tx is list or tx is tuple or tx is dict:
                    out.append(tree_map(lambda item: cls._unwrap_arg(item, ref, func), x))
                else:
                    out.append(cls._unwrap_arg(x, ref, func))
            return tuple(out)

        @classmethod
        def _run_elementwise(
            cls, func: Any, ref: "_OwnedShardDTensor", args: tuple, kw: dict
        ) -> "_OwnedShardDTensor":
            unwrapped_args = cls._unwrap_seq(args, ref, func)
            if kw:
                unwrapped_kw = {
                    k: (
                        v
                        if (type(v) is float or type(v) is int or type(v) is bool or v is None)
                        else (
                            tree_map(lambda item: cls._unwrap_arg(item, ref, func), v)
                            if type(v) in (list, tuple, dict)
                            else cls._unwrap_arg(v, ref, func)
                        )
                    )
                    for k, v in kw.items()
                }
                out_local = func(*unwrapped_args, **unwrapped_kw)
            else:
                out_local = func(*unwrapped_args)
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
            if out_local.device != ref._local_tensor.device:
                raise NotImplementedError(
                    f"Operation {func} moved owned-shard DTensor local data "
                    f"from {ref._local_tensor.device} to {out_local.device}. "
                    f"Call .full_tensor().to(...) or .to_local().to(...) instead."
                )
            return cls._wrap(
                out_local,
                ref._spec.mesh,
                ref._owned_nodes,
                ref._n_global,
                part_key=ref._part_key,
                ref_spec=ref._spec,
            )

        @classmethod
        def _run_inplace(cls, func: Any, args: tuple, kw: dict) -> "_OwnedShardDTensor":
            target = args[0] if len(args) >= 1 else kw.get("input")
            if not isinstance(target, _OwnedShardDTensor):
                raise RuntimeError(
                    f"In-place operation {func} requires an owned-shard "
                    f"DTensor target, got {type(target).__name__}."
                )
            grad_on = torch.is_grad_enabled()
            if grad_on and target.requires_grad:
                raise RuntimeError(
                    f"In-place operation {func} is not supported on an "
                    f"owned-shard DTensor with requires_grad=True under "
                    f"autograd; use the out-of-place equivalent instead."
                )
            unwrapped_args = cls._unwrap_seq(args, target, func)
            unwrapped_kw = (
                {
                    k: (
                        v
                        if (type(v) is float or type(v) is int or type(v) is bool or v is None)
                        else (
                            tree_map(lambda item: cls._unwrap_arg(item, target, func), v)
                            if type(v) in (list, tuple, dict)
                            else cls._unwrap_arg(v, target, func)
                        )
                    )
                    for k, v in kw.items()
                }
                if kw
                else {}
            )
            if grad_on and (
                any(isinstance(x, torch.Tensor) and x.requires_grad for x in unwrapped_args)
                or any(
                    isinstance(x, torch.Tensor) and x.requires_grad for x in unwrapped_kw.values()
                )
            ):
                raise RuntimeError(
                    f"In-place operation {func} is not supported on an "
                    f"owned-shard DTensor when autograd is active and an "
                    f"operand requires grad; use the out-of-place equivalent instead."
                )
            if unwrapped_kw:
                func(*unwrapped_args, **unwrapped_kw)
            else:
                func(*unwrapped_args)
            return target

        @classmethod
        def _extract_two_owned(
            cls, func: Any, args: tuple, kw: dict, second_keys: Tuple[str, ...]
        ) -> Tuple["_OwnedShardDTensor", "_OwnedShardDTensor", tuple, dict]:
            a_arg, rest, rem = _extract_input_arg(args, kw)
            if len(rest) >= 1:
                b_arg, rest = rest[0], rest[1:]
            else:
                b_arg = None
                for k in second_keys:
                    if k in rem:
                        b_arg = rem.pop(k)
                        break
            if not (
                isinstance(a_arg, _OwnedShardDTensor) and isinstance(b_arg, _OwnedShardDTensor)
            ):
                raise RuntimeError(
                    f"Operation {func} requires both operands to be "
                    f"owned-shard DTensors with matching partitions."
                )
            _check_compatible_owned_shards(a_arg, b_arg)
            return a_arg, b_arg, rest, rem

        @classmethod
        def _run_dot(cls, func: Any, local_fn: Any, mesh: Any, args: tuple, kw: dict) -> DTensor:
            a_arg, b_arg, rest, rem = cls._extract_two_owned(
                func, args, kw, second_keys=("other", "tensor")
            )
            if rest or rem:
                raise TypeError(f"Operation {func} received unexpected extra arguments.")
            local_dot = local_fn(_unwrap_local(a_arg), _unwrap_local(b_arg))
            return _wrap_replicated_scalar(_all_reduce_sum(local_dot, mesh), mesh)

        @classmethod
        def _run_bool_compare(
            cls, func: Any, local_fn: Any, mesh: Any, args: tuple, kw: dict
        ) -> bool:
            a_arg, b_arg, rest, rem = cls._extract_two_owned(func, args, kw, second_keys=("other",))
            local_ok = bool(local_fn(a_arg._local_tensor, b_arg._local_tensor, *rest, **rem))
            if not _is_distributed_mesh(mesh):
                return local_ok
            flag = torch.tensor(
                1 if local_ok else 0,
                dtype=torch.int64,
                device=a_arg._local_tensor.device,
            )
            return bool(_all_reduce_op_raw(flag, dist.ReduceOp.MIN, mesh).item() == 1)

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):  # type: ignore[override]
            if func in _TF_META_PASSTHROUGH:
                return torch._C._disabled_torch_function_impl(
                    func, types, args, {} if kwargs is None else kwargs
                )

            if kwargs:
                # Central out= rejection across every op & reduction (B2).
                if "out" in kwargs:
                    if kwargs["out"] is not None:
                        raise NotImplementedError(
                            f"Operation {func} with out= is not supported on "
                            f"owned-shard DTensor."
                        )
                    # Some wrappers (e.g. torch.functional.norm) forward out=None.
                    kw = dict(kwargs)
                    kw.pop("out", None)
                else:
                    kw = kwargs
            else:
                kw = {}

            ref: Optional[_OwnedShardDTensor] = None
            for item in args:
                if type(item) is cls:
                    ref = item
                    break
            if ref is None:
                flat_inputs, _ = tree_flatten((args, kw) if kw else args)
                for item in flat_inputs:
                    if isinstance(item, _OwnedShardDTensor):
                        ref = item
                        break
            if ref is None:
                return torch._C._disabled_torch_function_impl(func, types, args, kw)

            mesh = ref._spec.mesh
            n_global = ref._n_global

            # --- requires_grad_ ---
            if func in _TF_REQUIRES_GRAD_FUNCS:
                target = args[0]
                if not isinstance(target, _OwnedShardDTensor):
                    raise RuntimeError(f"{func} target must be an owned-shard DTensor.")
                mode = bool(args[1]) if len(args) > 1 else bool(kw.get("requires_grad", True))
                torch._C._disabled_torch_function_impl(func, types, (target, mode), {})
                if target.is_leaf:
                    target._local_tensor.requires_grad_(mode)
                return target

            # --- torch.real / torch.imag ---
            if func in _TF_REAL_FUNCS:
                inp, rest, rem = _extract_input_arg(args, kw)
                if rest or rem or not isinstance(inp, _OwnedShardDTensor):
                    raise TypeError(f"{func} expects a single owned-shard DTensor.")
                return inp.real
            if func in _TF_IMAG_FUNCS:
                inp, rest, rem = _extract_input_arg(args, kw)
                if rest or rem or not isinstance(inp, _OwnedShardDTensor):
                    raise TypeError(f"{func} expects a single owned-shard DTensor.")
                return inp.imag

            # --- type_as ---
            if func in _TF_TYPE_AS_FUNCS:
                inp, rest, rem = _extract_input_arg(args, kw)
                if rest:
                    other, rest = rest[0], rest[1:]
                elif "other" in rem:
                    other = rem.pop("other")
                elif "tensor" in rem:
                    other = rem.pop("tensor")
                else:
                    other = None
                if (
                    rest
                    or rem
                    or not isinstance(inp, _OwnedShardDTensor)
                    or not isinstance(other, torch.Tensor)
                ):
                    raise TypeError("type_as expects a tensor argument.")
                _check_target_device(func, inp._local_tensor.device, other.device)
                return cls._wrap(
                    _unwrap_local(inp).to(dtype=other.dtype),
                    inp._spec.mesh,
                    inp._owned_nodes,
                    inp._n_global,
                    part_key=inp._part_key,
                )

            # --- Exact full-vector scalar reductions ---
            if func in _TF_SUM_FUNCS:
                inp, _, _, _, dtype = _parse_reduction_args(func, args, kw)
                return _compute_sum(_unwrap_local(inp), mesh, dtype, nansum=False)

            if func in _TF_NANSUM_FUNCS:
                inp, _, _, _, dtype = _parse_reduction_args(func, args, kw)
                return _compute_sum(_unwrap_local(inp), mesh, dtype, nansum=True)

            if func in _TF_MEAN_FUNCS:
                inp, _, _, _, dtype = _parse_reduction_args(func, args, kw)
                return _compute_mean(_unwrap_local(inp), mesh, n_global, dtype)

            if func in _TF_NORM_FUNCS:
                is_linalg = func in (
                    getattr(torch.linalg, "norm", None),
                    getattr(torch.linalg, "vector_norm", None),
                )
                inp, ord_val, _, _, dtype = _parse_reduction_args(
                    func,
                    args,
                    kw,
                    input_keys=("input", "x", "A", "self"),
                    has_ord=True,
                    ord_kw="ord" if is_linalg else "p",
                )
                return _compute_norm(_unwrap_local(inp), mesh, n_global, ord_val, dtype)

            if func in _TF_DOT_FUNCS or func in _TF_MATMUL_FUNCS:
                return cls._run_dot(func, torch.dot, mesh, args, kw)

            if func in _TF_VDOT_FUNCS:
                return cls._run_dot(func, torch.vdot, mesh, args, kw)

            if func in _TF_MIN_FUNCS or func in _TF_MAX_FUNCS:
                is_min = func in _TF_MIN_FUNCS
                inp, rest, rem = _extract_input_arg(args, kw)
                # 2-tensor elementwise form: positional OR keyword other= (B1).
                has_kw_other = "other" in rem
                has_pos_other = len(rest) >= 1 and isinstance(rest[0], torch.Tensor)
                if has_kw_other or has_pos_other:
                    other = rem.pop("other") if has_kw_other else rest[0]
                    extra_pos = rest[1:] if has_pos_other else rest
                    if extra_pos or rem:
                        raise TypeError(f"{func} received unexpected extra arguments.")
                    elem_fn = torch.minimum if is_min else torch.maximum
                    return cls._run_elementwise(elem_fn, ref, (inp, other), {})
                if rest or "dim" in rem or "keepdim" in rem:
                    raise NotImplementedError(
                        f"Operation {func} with dim=... returns positional "
                        f"indices and is not supported on owned-shard DTensor; "
                        f"use amin()/amax() for values or call .full_tensor() first."
                    )
                if rem:
                    raise TypeError(
                        f"{func} received unexpected keyword argument(s): {sorted(rem)}"
                    )
                return _compute_minmax(_unwrap_local(inp), mesh, n_global, is_min, func)

            if func in _TF_AMIN_FUNCS or func in _TF_AMAX_FUNCS:
                is_min = func in _TF_AMIN_FUNCS
                inp, _, _, _, _ = _parse_reduction_args(func, args, kw, has_dtype=False)
                return _compute_minmax(_unwrap_local(inp), mesh, n_global, is_min, func)

            if func in _TF_PROD_FUNCS:
                inp, _, _, _, dtype = _parse_reduction_args(func, args, kw)
                return _compute_prod(_unwrap_local(inp), mesh, dtype)

            if func in _TF_ANY_FUNCS or func in _TF_ALL_FUNCS:
                is_any = func in _TF_ANY_FUNCS
                inp, _, _, _, _ = _parse_reduction_args(func, args, kw, has_dtype=False)
                return _compute_any_all(_unwrap_local(inp), mesh, is_any)

            if func in _TF_COUNT_NONZERO_FUNCS:
                inp, _, _, _, _ = _parse_reduction_args(
                    func, args, kw, has_dtype=False, has_keepdim=False
                )
                cnt = torch.count_nonzero(inp._local_tensor).to(torch.int64)
                return _wrap_replicated_scalar(_all_reduce_sum_raw(cnt, mesh), mesh)

            if func in _TF_EQUAL_FUNCS:
                return cls._run_bool_compare(func, torch.equal, mesh, args, kw)

            if func in _TF_ALLCLOSE_FUNCS:
                return cls._run_bool_compare(func, torch.allclose, mesh, args, kw)

            # --- 3-arg torch.where(cond, x, y); 1-arg returns indices -> reject ---
            if func is torch.where or func is torch.Tensor.where:
                if (
                    func is torch.where
                    and len(args) <= 1
                    and not ({"input", "other", "x", "y"} & set(kw))
                ):
                    raise NotImplementedError(
                        "1-argument torch.where(condition) returns indices "
                        "and is not supported on owned-shard DTensor. Call "
                        ".full_tensor() first."
                    )
                return cls._run_elementwise(func, ref, args, kw)

            # --- In-place elementwise ops ---
            if func in _TF_INPLACE_FUNCS:
                return cls._run_inplace(func, args, kw)

            # --- Out-of-place elementwise / copy / cast / like-constructors ---
            if func in _TF_ELEMENTWISE_FUNCS:
                if func in _TF_DEVICE_GUARDED_FUNCS:
                    _check_device_for_tf(func, ref._local_tensor.device, args, kw)
                return cls._run_elementwise(func, ref, args, kw)

            # --- Everything else fails loudly ---
            raise NotImplementedError(
                f"Operation {func} is not supported on owned-shard DTensor "
                f"(global shape {tuple(ref.shape)}): the result would not "
                f"preserve the 1-D owned-node partition layout or depends on "
                f"global node ordering. Call .full_tensor() first for global "
                f"operations, or .to_local() for rank-local operations."
            )

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):  # type: ignore[override]
            # Fail-closed guard: all user operations are handled in
            # __torch_function__ above. Only the tiny set of ATen ops invoked
            # internally by PyTorch's C++ autograd engine to accumulate
            # fan-out/leaf gradients on _OwnedShardDTensor are permitted here.
            kw = {} if kwargs is None else kwargs
            flat_inputs, _ = tree_flatten((args, kw))
            ref: Optional[_OwnedShardDTensor] = None
            for item in flat_inputs:
                if isinstance(item, _OwnedShardDTensor):
                    ref = item
                    break
            if ref is None:
                return super().__torch_dispatch__(func, types, args, kw)

            aten = torch.ops.aten
            if func in (
                aten.add.Tensor,
                aten.zeros_like.default,
                aten.detach.default,
                aten.clone.default,
            ):
                u_args = tree_map(lambda x: cls._unwrap_arg(x, ref, func), args)
                u_kw = tree_map(lambda x: cls._unwrap_arg(x, ref, func), kw)
                out_local = func(*u_args, **u_kw)
                if out_local.device != ref._local_tensor.device:
                    raise NotImplementedError(
                        f"Direct ATen dispatch {func} moved owned-shard DTensor "
                        f"local data from {ref._local_tensor.device} to "
                        f"{out_local.device}."
                    )
                return _build_owned_dtensor_raw(
                    out_local,
                    ref._spec.mesh,
                    ref._owned_nodes,
                    ref._n_global,
                    ref._part_key,
                    requires_grad=False,
                )
            if func in (aten.add_.Tensor, aten.copy_.default):
                target = args[0]
                if not isinstance(target, _OwnedShardDTensor):
                    raise NotImplementedError(f"Direct ATen dispatch {func} is not supported.")
                u_args = tree_map(lambda x: cls._unwrap_arg(x, target, func), args)
                u_kw = tree_map(lambda x: cls._unwrap_arg(x, target, func), kw)
                func(*u_args, **u_kw)
                return target

            raise NotImplementedError(
                f"Direct ATen dispatch {func} is not supported on "
                f"owned-shard DTensor (global shape {tuple(ref.shape)}). "
                f"Use public torch/Tensor ops, .full_tensor(), or .to_local()."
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
        part_key = ensure_partition_key(partition, mesh, device=local_slice.device)
        return _OwnedShardDTensor._wrap(
            local_slice, mesh, partition.owned_nodes, n_global, part_key=part_key
        )
    return DTensor.from_local(local_slice, mesh, [Shard(0)])
