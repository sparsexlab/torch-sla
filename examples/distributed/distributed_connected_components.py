#!/usr/bin/env python
"""Distributed connected components via ``DSparseTensor.connected_components``.

Row-shards a block-diagonal adjacency (several disjoint path graphs) and
runs distributed label propagation with boundary-label halo exchange.
Each rank gets its owned slice of the contiguous component labelling; the
global component count and the induced node partition are cross-checked
against a single-process ``scipy.sparse.csgraph.connected_components`` on
the full graph, so any divergence fails the example.

Device-aware: selects NCCL + CUDA (pinning one GPU per ``LOCAL_RANK``
before ``init_process_group``) when CUDA is available, and falls back to
Gloo + CPU otherwise. Raises a clear error if ``LOCAL_WORLD_SIZE`` exceeds
the visible GPU count (set ``CUDA_VISIBLE_DEVICES=''`` to force CPU).

Run::

    # single node (recommended: explicit loopback rendezvous; on CPU also
    # set GLOO_SOCKET_IFNAME=lo0 on macOS or GLOO_SOCKET_IFNAME=lo on Linux)
    GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 \
        --nproc_per_node=4 distributed_connected_components.py

    # multi-node template (untested; run on every node with reachable HEAD_NODE_IP)
    torchrun --nnodes=2 --nproc_per_node=4 \
        --rdzv-id=sla-connected_components --rdzv-backend=c10d \
        --rdzv-endpoint=HEAD_NODE_IP:29500 distributed_connected_components.py
"""

import gc
import os
import time
import torch
import torch.distributed as dist


def _init_distributed():
    """Select NCCL+CUDA or Gloo+CPU and pin one GPU per rank before init."""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    use_cuda = torch.cuda.is_available()

    if use_cuda:
        n_gpus = torch.cuda.device_count()
        if local_world_size > n_gpus or local_rank >= n_gpus:
            raise RuntimeError(
                f"Cannot pin 1 GPU per rank: LOCAL_WORLD_SIZE={local_world_size} "
                f"(LOCAL_RANK={local_rank}) exceeds available CUDA devices "
                f"({n_gpus}). Pass --nproc_per_node<={n_gpus}, or run on CPU "
                f"with CUDA_VISIBLE_DEVICES=''."
            )
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        backend = "nccl"
        mesh_device = "cuda"
        try:
            dist.init_process_group(backend=backend, device_id=device)
        except TypeError:
            dist.init_process_group(backend=backend)
    else:
        device = torch.device("cpu")
        backend = "gloo"
        mesh_device = "cpu"
        dist.init_process_group(backend=backend)

    return dist.get_rank(), dist.get_world_size(), device, mesh_device, backend


def build_block_path_graph(block_sizes, device: torch.device):
    """Symmetric adjacency of disjoint path graphs with sizes ``block_sizes``.

    Each block is a contiguous path graph with no edges to other blocks.
    Each node also carries a self-loop so every row is present (self-loops
    are ignored by connectivity but keep the partition map well-defined).
    Returns a :class:`SparseTensor`.
    """
    from torch_sla import SparseTensor

    rows, cols = [], []
    base = 0
    for size in block_sizes:
        for i in range(size):
            node = base + i
            rows.append(node)  # self-loop (diagonal)
            cols.append(node)
            if i + 1 < size:
                nxt = base + i + 1
                rows.append(node)  # forward edge
                cols.append(nxt)
                rows.append(nxt)  # backward edge (undirected)
                cols.append(node)
        base += size
    n = base
    row = torch.tensor(rows, dtype=torch.int64, device=device)
    col = torch.tensor(cols, dtype=torch.int64, device=device)
    val = torch.ones(row.numel(), dtype=torch.float64, device=device)
    return SparseTensor(val, row, col, shape=(n, n))


def _run(
    rank: int,
    world_size: int,
    device: torch.device,
    mesh_device: str,
    backend: str,
) -> None:
    if rank == 0:
        print(
            f"{'=' * 60}\nDistributed connected_components  "
            f"(world={world_size}, backend={backend}, device={mesh_device})"
            f"\n{'=' * 60}"
        )

    from torch.distributed.device_mesh import init_device_mesh
    from torch_sla import DSparseTensor
    from torch_sla.distributed import gather_owned_to_global

    # Known graph: 5 disjoint path blocks of unequal sizes (n = 120).
    # Unequal block sizes avoid aligning with contiguous simple partitions, so
    # components cross rank boundaries for every world size from 2 to 119.
    block_sizes = (19, 23, 25, 26, 27)
    num_blocks = len(block_sizes)
    n = sum(block_sizes)
    A = build_block_path_graph(block_sizes, device)

    mesh = init_device_mesh(mesh_device, (world_size,))
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    part = D.spec.placement.partition
    owned = part.owned_nodes.to(device=device, dtype=torch.int64)
    local_halo = int(part.halo_nodes.numel())
    local_neighbors = len(part.neighbor_partitions)
    total_halo_t = torch.tensor([local_halo], dtype=torch.int64, device=device)
    dist.all_reduce(total_halo_t, op=dist.ReduceOp.SUM)
    total_halo = int(total_halo_t.item())

    # Distributed connected components -- collective; every rank runs it.
    labels_owned, num_components = D.connected_components()

    # Assemble the global label vector on every rank for the cross-check.
    labels_global = gather_owned_to_global(owned, labels_owned, n).cpu()

    print(
        f"[rank {rank}] device={device} owned={owned.numel()} "
        f"halo_nodes={local_halo} neighbors={local_neighbors} "
        f"local_labels(min..max)="
        f"{int(labels_owned.min())}..{int(labels_owned.max())} "
        f"num_components={num_components}"
    )

    # Cross-check on rank 0 against scipy (the canonical reference). We
    # compare the *induced partition*, which is invariant to how each
    # method numbers its components.
    if rank == 0:
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components as scc

        A_cpu = A.to("cpu")
        A_sp = sp.coo_matrix(
            (A_cpu.values.numpy(), (A_cpu.row_indices.numpy(), A_cpu.col_indices.numpy())),
            shape=(n, n),
        ).tocsr()
        ref_n, ref_labels = scc(A_sp, directed=False)

        ours = labels_global.numpy()

        def canonical(lab):
            # Relabel by first-appearance order so two equivalent
            # partitions compare equal regardless of component numbering.
            remap, out = {}, np.empty_like(lab)
            for i, v in enumerate(lab):
                if v not in remap:
                    remap[v] = len(remap)
                out[i] = remap[v]
            return out

        same_partition = bool(np.array_equal(canonical(ours), canonical(ref_labels)))

        print(f"\n     cross-rank halo endpoints  = {total_halo}")
        print(f"     distributed num_components = {num_components}")
        print(f"     scipy       num_components = {ref_n}  (expected {num_blocks})")
        print(f"     induced partition matches scipy = {same_partition}")

        if world_size > 1:
            assert total_halo > 0, (
                f"expected cross-rank halo edges for world_size={world_size}, got 0"
            )
        assert num_components == ref_n == num_blocks, (
            f"component count mismatch: dist={num_components} "
            f"scipy={ref_n} expected={num_blocks}"
        )
        assert same_partition, "distributed labelling disagrees with scipy"
        print("\nDistributed connected_components verified.")


def main():
    rank, world_size, device, mesh_device, backend = _init_distributed()
    ok = False
    try:
        _run(rank, world_size, device, mesh_device, backend)
        ok = True
    finally:
        if dist.is_initialized():
            if ok:
                dist.barrier()
                dist.destroy_process_group()
            elif backend == "gloo":
                dist.destroy_process_group()
        gc.collect()
        if backend == "gloo":
            # Give surviving Gloo runLoop threads a brief GIL-free window to park
            # before interpreter exit (pytorch/pytorch#179238).
            time.sleep(0.05)


if __name__ == "__main__":
    main()
