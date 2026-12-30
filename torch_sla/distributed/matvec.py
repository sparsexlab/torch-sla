"""Distributed sparse matrix-vector multiplication for
:class:`~torch_sla.distributed.DSparseTensor`.

Two entry points exposed on the class:

* ``D @ x``  -> :func:`matmul_spec`        -- DTensor-aware dispatcher.
* ``D._shard_matvec(x_owned)`` -> :func:`shard_matvec`  -- hot inner loop
  used by :mod:`distributed_solve` Krylov routines (no dtype/dispatch
  overhead; caller already in Shard(0) space).

Free functions, mirroring :mod:`distributed_solve` / :mod:`distributed_eigsh`.
"""
from __future__ import annotations

from typing import Any

import torch

try:
    import torch.distributed as dist
    _DIST_AVAILABLE = True
except ImportError:
    _DIST_AVAILABLE = False


def halo_exchange(D, x: torch.Tensor, partition) -> torch.Tensor:
    """Exchange ghost-node values with neighbours in-place on ``x``.

    Buffers + send/recv index tensors are cached on ``D`` so the hot
    path does nothing but ``index_select`` (gather), ``batch_isend_irecv``
    (async NCCL) / send-recv (gloo), and ``index_copy_`` (scatter).
    Per-rank caches are keyed by ``(neighbor_id, dtype)``.
    """
    if not _DIST_AVAILABLE or not dist.is_initialized():
        return x

    device = x.device
    dtype = x.dtype

    send_bufs, recv_bufs = {}, {}
    send_idxs, recv_idxs = {}, {}
    for nid in partition.neighbor_partitions:
        key = (nid, dtype)
        entry = D._halo_send_buffers.get(key)
        if entry is None:
            idx = partition.send_indices[nid].to(device=device, dtype=torch.int64)
            buf = torch.empty(int(idx.numel()), dtype=dtype, device=device)
            entry = (buf, idx)
            D._halo_send_buffers[key] = entry
        send_bufs[nid], send_idxs[nid] = entry

        entry = D._halo_recv_buffers.get(key)
        if entry is None:
            ridx = partition.recv_indices[nid].to(device=device, dtype=torch.int64)
            buf = torch.empty(int(ridx.numel()), dtype=dtype, device=device)
            entry = (buf, ridx)
            D._halo_recv_buffers[key] = entry
        recv_bufs[nid], recv_idxs[nid] = entry

    for nid in partition.neighbor_partitions:
        torch.index_select(x, 0, send_idxs[nid], out=send_bufs[nid])

    # batch_isend_irecv on NCCL avoids the rank-id ordering dance and
    # lets the CPU return immediately. gloo lacks the batched API, so
    # fall back to ordered synchronous send/recv (rank-id ordering
    # prevents the legacy two-rank deadlock).
    backend = dist.get_backend()
    my_id = int(partition.partition_id)
    ordered = sorted(partition.neighbor_partitions, key=int)
    if backend == "nccl":
        ops = []
        for nid in ordered:
            ops.append(dist.P2POp(dist.isend, send_bufs[nid], int(nid)))
            ops.append(dist.P2POp(dist.irecv, recv_bufs[nid], int(nid)))
        # batch_isend_irecv([]) crashes with IndexError -- skip when this
        # rank has no neighbours (single-rank world, or fully owned
        # subdomain with no halo).
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
    else:
        for nid in ordered:
            nid_i = int(nid)
            if my_id < nid_i:
                dist.send(send_bufs[nid], dst=nid_i)
                dist.recv(recv_bufs[nid], src=nid_i)
            else:
                dist.recv(recv_bufs[nid], src=nid_i)
                dist.send(send_bufs[nid], dst=nid_i)

    for nid in partition.neighbor_partitions:
        x.index_copy_(0, recv_idxs[nid], recv_bufs[nid])
    return x


def reverse_halo_exchange(D, w: torch.Tensor, partition) -> torch.Tensor:
    """Reverse of :func:`halo_exchange` for transpose matvecs.

    In the forward ``A @ x`` matvec each rank pulls owned-node values
    from neighbours into its halo slots (``recv_indices``). In a
    transpose ``Aᵀ @ y`` the local product produces *contributions*
    sitting in this rank's halo slots that actually belong to the
    neighbour who owns those nodes; they must be sent back and
    **accumulated** into the owner's owned slots.

    Communication is the mirror image of the forward exchange:

    * we now **send** the values sitting at ``recv_indices[nid]``
      (our halo slots for neighbour ``nid``) back to ``nid``;
    * we **receive** into a scratch buffer and ``index_add_`` them onto
      ``send_indices[nid]`` (the owned slots neighbour ``nid`` pulled
      from us in the forward direction).

    This relies on the graph being structurally symmetric (an edge
    ``i->j`` implies ``j->i`` in the sparsity pattern), which holds for
    every PDE stencil here. ``w`` is modified in place on the owned
    slots and returned.
    """
    if not _DIST_AVAILABLE or not dist.is_initialized():
        return w

    device = w.device
    dtype = w.dtype

    backend = dist.get_backend()
    my_id = int(partition.partition_id)
    ordered = sorted(partition.neighbor_partitions, key=int)

    # Build per-neighbour send buffers (values at OUR halo slots) and
    # recv scratch buffers (incoming contributions to OUR owned slots).
    send_bufs, send_locs = {}, {}
    recv_bufs, recv_locs = {}, {}
    for nid in partition.neighbor_partitions:
        # In forward exchange recv_indices[nid] are local halo slots we
        # filled from nid; send_indices[nid] are local owned slots we
        # sent to nid. For the reverse we swap the two.
        halo_loc = partition.recv_indices[nid].to(device=device, dtype=torch.int64)
        owned_loc = partition.send_indices[nid].to(device=device, dtype=torch.int64)
        send_locs[nid] = halo_loc
        recv_locs[nid] = owned_loc
        send_bufs[nid] = torch.empty(int(halo_loc.numel()), dtype=dtype, device=device)
        recv_bufs[nid] = torch.empty(int(owned_loc.numel()), dtype=dtype, device=device)

    for nid in partition.neighbor_partitions:
        torch.index_select(w, 0, send_locs[nid], out=send_bufs[nid])

    if backend == "nccl":
        ops = []
        for nid in ordered:
            ops.append(dist.P2POp(dist.isend, send_bufs[nid], int(nid)))
            ops.append(dist.P2POp(dist.irecv, recv_bufs[nid], int(nid)))
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
    else:
        for nid in ordered:
            nid_i = int(nid)
            if my_id < nid_i:
                dist.send(send_bufs[nid], dst=nid_i)
                dist.recv(recv_bufs[nid], src=nid_i)
            else:
                dist.recv(recv_bufs[nid], src=nid_i)
                dist.send(send_bufs[nid], dst=nid_i)

    # Accumulate incoming contributions onto our owned slots. Zero the
    # halo slots afterwards (they have been shipped off; the owned-row
    # slice is what the caller keeps anyway).
    for nid in partition.neighbor_partitions:
        w.index_add_(0, recv_locs[nid], recv_bufs[nid])
    return w


class _HaloExchangePadFn(torch.autograd.Function):
    """Differentiable owned -> padded-local halo exchange for ``D @ x``.

    Forward pads ``x_owned`` to ``(num_local,)`` and fills halo slots via
    :func:`halo_exchange`. Backward ships halo-slot gradients back to their
    owning ranks via :func:`reverse_halo_exchange` and returns the owned slice.
    """

    @staticmethod
    def forward(ctx, x_owned: torch.Tensor, D, partition, num_owned: int, num_local: int):  # type: ignore[override]
        ctx.D = D
        ctx.partition = partition
        ctx.num_owned = num_owned
        x_padded = torch.zeros(num_local, dtype=x_owned.dtype, device=x_owned.device)
        x_padded[:num_owned] = x_owned.detach()
        halo_exchange(D, x_padded, partition)
        return x_padded

    @staticmethod
    def backward(ctx, grad_x_padded: torch.Tensor):  # type: ignore[override]
        if grad_x_padded is None:
            return None, None, None, None, None
        w = grad_x_padded.clone()
        reverse_halo_exchange(ctx.D, w, ctx.partition)
        return w[: ctx.num_owned].contiguous(), None, None, None, None


def matmul_row_shard(D, x: Any) -> Any:
    """Row-sharded ``D @ x``. Pad owned -> local, halo exchange, local
    SpMV, slice back to owned-row range. Returns ``DTensor[Shard(0)]``
    if ``x`` is a DTensor, else a plain owned-row tensor."""
    from .core import (
        _check_owned_shard_matches_partition,
        _is_dtensor,
        _wrap_owned_shard,
    )

    partition = D._spec.placement.partition
    if partition is None:
        raise RuntimeError("row-shard matvec requires spec.placement.partition")
    num_owned = int(partition.owned_nodes.numel())
    num_local = int(partition.local_to_global.numel())

    if _is_dtensor(x):
        _check_owned_shard_matches_partition(
            x, partition, D._spec.mesh, int(D._spec.global_shape[0]),
            context="multiply DSparseTensor by owned-shard DTensor")
        x_local = x.to_local()
    else:
        x_local = x

    needs_grad = bool(
        torch.is_grad_enabled()
        and (x_local.requires_grad or D._local_tensor.values.requires_grad)
    )
    if x_local.shape[0] == num_owned:
        if needs_grad:
            x_padded = _HaloExchangePadFn.apply(
                x_local, D, partition, num_owned, num_local
            )
        else:
            x_padded = torch.zeros(num_local, dtype=x_local.dtype, device=x_local.device)
            x_padded[:num_owned] = x_local
            halo_exchange(D, x_padded, partition)
    elif x_local.shape[0] == num_local:
        if needs_grad:
            raise RuntimeError(
                "Autograd through D @ x_local with pre-padded length num_local "
                "is not supported; pass an owned-length vector (num_owned)."
            )
        x_padded = x_local
        halo_exchange(D, x_padded, partition)
    else:
        raise ValueError(
            f"x has shape[0]={x_local.shape[0]}, expected num_owned "
            f"({num_owned}) or num_local ({num_local}).")

    y_owned = (D._local_tensor @ x_padded)[:num_owned]

    if _is_dtensor(x):
        return _wrap_owned_shard(
            y_owned, D._spec.mesh, partition, int(D._spec.global_shape[0]))
    return y_owned


def matmul_col_shard(D, x: Any) -> Any:
    """Col-storage matvec (``VertexShardReplicated``). Not implemented.

    Each rank's local A is ``A[:, owned_cols]``; matvec gives a partial
    sum that needs ``all_reduce(SUM)`` to land Replicated. End-to-end
    plumbing isn't done -- only transpose-heavy code paths need this.
    """
    raise NotImplementedError(
        "VertexShardReplicated matvec is not implemented; use VertexShard.")


def matmul_spec(D, x: Any) -> Any:
    """``D @ x`` dispatcher. Routes on the vertex-shard layout flavour."""
    from .core import VertexShard, VertexShardReplicated

    if D._local_tensor is None:
        raise RuntimeError(
            "DSparseTensor matvec requires a SparseTensor backing. "
            "Build via .partition(...) / .from_sparse_local(...).")
    placement = D._spec.placement
    if isinstance(placement, VertexShard):
        return matmul_row_shard(D, x)
    if isinstance(placement, VertexShardReplicated):
        return matmul_col_shard(D, x)
    raise RuntimeError(
        f"matmul_spec expects a VertexShard placement; "
        f"got {type(placement).__name__}")


def shard_matvec(D, x_owned: torch.Tensor) -> torch.Tensor:
    """Hot-path Shard(0) matvec used by the Krylov solvers. Pads
    owned -> local, halo-exchanges, runs a cached CSR ``torch.mv``,
    slices back to owned-row range.

    Caches: ``D._local_csr_cache`` (CSR with int32 indices when safe),
    ``D._x_padded_cache`` ((num_local,) scratch), ``D._y_full_cache``
    ((num_local,) output). Call
    :func:`~torch_sla.distributed.invalidate_precond_cache` collectively on all
    ranks after mutating ``D._local_tensor`` in place.
    """
    partition = D._spec.placement.partition
    num_owned = int(partition.owned_nodes.numel())
    num_local = int(partition.local_to_global.numel())
    dtype, device = x_owned.dtype, x_owned.device

    if x_owned.shape[0] == num_owned:
        xp = getattr(D, "_x_padded_cache", None)
        if (xp is None or xp.shape[0] != num_local
                or xp.dtype != dtype or xp.device != device):
            xp = torch.zeros(num_local, dtype=dtype, device=device)
            D._x_padded_cache = xp
        xp[:num_owned].copy_(x_owned)
        x_padded = xp
    elif x_owned.shape[0] == num_local:
        x_padded = x_owned
    else:
        raise ValueError(
            f"x shape[0]={x_owned.shape[0]}, expected num_owned={num_owned} or num_local={num_local}")
    halo_exchange(D, x_padded, partition)

    # Cache local CSR. int32 indices when num_local < 2^31 to halve
    # col_indices storage + improve cuSPARSE L1 hit rate.
    #
    # On the int32 path we go COO -> bincount/cumsum -> CSR directly
    # without materialising the int64 ``to_sparse_csr()`` intermediate.
    # For an SpMV at 500M nnz this saves ~8 GB of temporary GPU memory
    # plus the matching memcpy. Output is identical.
    csr = getattr(D, "_local_csr_cache", None)
    if csr is None:
        st = D._local_tensor
        indices = torch.stack([st.row_indices.to(torch.int64),
                               st.col_indices.to(torch.int64)])
        coo = torch.sparse_coo_tensor(indices, st.values, tuple(st.shape)).coalesce()
        idx64 = coo.indices()          # [2, nnz] int64, row-major sorted
        vals = coo.values()            # zero-copy view of values
        idx_dtype = torch.int32 if num_local < 2_147_483_647 else torch.int64
        if idx_dtype is torch.int32:
            # Cast col to int32 once; rows go straight into bincount,
            # then we cumsum to crow32 -- never materialise int64 col.
            col32 = idx64[1].to(torch.int32)
            counts = torch.bincount(idx64[0], minlength=num_local)
            crow32 = torch.empty(num_local + 1, dtype=torch.int32,
                                 device=device)
            crow32[0] = 0
            crow32[1:] = counts.cumsum(0).to(torch.int32)
            csr = torch.sparse_csr_tensor(
                crow32, col32, vals, (num_local, num_local),
            )
        else:
            csr = coo.to_sparse_csr()
        D._local_csr_cache = csr

    # Pre-alloc output (required for any future CUDA Graphs capture).
    yf = getattr(D, "_y_full_cache", None)
    if (yf is None or yf.shape[0] != num_local
            or yf.dtype != dtype or yf.device != device):
        yf = torch.empty(num_local, dtype=dtype, device=device)
        D._y_full_cache = yf
    torch.mv(csr, x_padded, out=yf)
    return yf[:num_owned]


def shard_rmatvec(D, y_owned: torch.Tensor) -> torch.Tensor:
    """Hot-path transpose matvec ``Aᵀ @ y`` in Shard(0) space.

    Mirror of :func:`shard_matvec` using the **reverse** halo exchange.
    The local block is ``A_local`` of shape ``(num_owned, num_local)``
    (owned rows, owned+halo cols). Its transpose maps an owned-row
    vector to a length-``num_local`` contribution vector whose halo
    entries belong to neighbouring ranks; those are shipped back and
    accumulated via :func:`reverse_halo_exchange`.

    Steps:
      1. ``w_full = A_localᵀ @ y_owned``         (num_local entries)
      2. reverse-halo-exchange: send halo-slot contributions to owners,
         accumulate incoming contributions onto owned slots
      3. slice ``[:num_owned]`` -> the owned-row slice of ``Aᵀ y``

    Caches the transposed local CSR on ``D._local_csrT_cache``. Call
    :func:`~torch_sla.distributed.invalidate_precond_cache` collectively on all
    ranks after mutating ``D._local_tensor`` in place.
    """
    partition = D._spec.placement.partition
    num_owned = int(partition.owned_nodes.numel())
    num_local = int(partition.local_to_global.numel())
    dtype, device = y_owned.dtype, y_owned.device

    if y_owned.shape[0] != num_owned:
        raise ValueError(
            f"y shape[0]={y_owned.shape[0]}, expected num_owned={num_owned}")

    # Cache A^H (equals A^T on real tensors) as a (num_local, num_owned) CSR:
    # swap (row, col) and conjugate values for complex. Mirrors the forward
    # CSR-build path.
    csrT = getattr(D, "_local_csrT_cache", None)
    if csrT is None:
        st = D._local_tensor
        # Conjugate transpose: rows <- cols (range num_local), cols <- rows (num_owned)
        indices = torch.stack([st.col_indices.to(torch.int64),
                               st.row_indices.to(torch.int64)])
        if st.values.is_complex():
            from .._materialize import materialize_tensor
            vals = materialize_tensor(st.values.conj())
        else:
            vals = st.values
        coo = torch.sparse_coo_tensor(
            indices, vals, (num_local, num_owned)).coalesce()
        csrT = coo.to_sparse_csr()
        D._local_csrT_cache = csrT

    w_full = torch.mv(csrT, y_owned)        # (num_local,)
    reverse_halo_exchange(D, w_full, partition)
    return w_full[:num_owned].contiguous()


def matmul_batch_shard(D, x):
    """Embarrassingly-parallel matvec for ``BatchShard(axis=k)``.

    Every rank computes ``A_local @ x_local`` on its own batch slice;
    no halo exchange, no cross-rank reduction. ``x`` may be a
    same-spec DSparseTensor (already sharded along the same axis) or
    a plain ``torch.Tensor`` whose batch axis is full-extent (in which
    case we slice it).
    """
    from .core import DSparseTensor, BatchShard
    placement = D._spec.placement
    assert isinstance(placement, BatchShard)
    if isinstance(x, DSparseTensor):
        x_local = x._local_tensor.values
    elif hasattr(x, 'to_local'):  # DTensor input
        x_local = x.to_local()
    else:
        x_local = x.narrow(placement.axis, placement.start,
                           placement.end - placement.start)
    return D._local_tensor @ x_local
