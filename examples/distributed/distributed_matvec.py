#!/usr/bin/env python
"""Distributed matrix-vector multiplication via ``DSparseTensor``.

Each rank holds a row-sharded slice of the same global matrix and runs
``D @ x`` with automatic NCCL/gloo halo exchange. Result is compared
against the single-process baseline so any drift fails the example.

Device-aware: selects NCCL + CUDA (pinning one GPU per ``LOCAL_RANK``
before ``init_process_group``) when CUDA is available, and falls back to
Gloo + CPU otherwise. Raises a clear error if ``LOCAL_WORLD_SIZE`` exceeds
the visible GPU count (set ``CUDA_VISIBLE_DEVICES=''`` to force CPU).

Run::

    # single node (recommended: explicit loopback rendezvous; on CPU also
    # set GLOO_SOCKET_IFNAME=lo0 on macOS or GLOO_SOCKET_IFNAME=lo on Linux)
    GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 \
        --nproc_per_node=4 distributed_matvec.py

    # multi-node template (untested; run on every node with reachable HEAD_NODE_IP)
    torchrun --nnodes=2 --nproc_per_node=4 \
        --rdzv-id=sla-matvec --rdzv-backend=c10d \
        --rdzv-endpoint=HEAD_NODE_IP:29500 distributed_matvec.py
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


def _run(
    rank: int,
    world_size: int,
    device: torch.device,
    mesh_device: str,
    backend: str,
) -> None:
    if rank == 0:
        print(
            f"{'=' * 60}\nDistributed Matvec: y = A @ x  "
            f"(world={world_size}, backend={backend}, device={mesh_device})"
            f"\n{'=' * 60}"
        )

    from torch.distributed.device_mesh import init_device_mesh
    from torch_sla import DSparseTensor, SparseTensor

    # One-line SPD tridiagonal -- diag=4, off=-1.
    n = 200
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0).to(device)

    # Row-shard across the device mesh.
    mesh = init_device_mesh(mesh_device, (world_size,))
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    # Scatter a global x to Shard(0) DTensor, run matvec, gather.
    torch.manual_seed(0)
    x_global = torch.randn(n, dtype=torch.float64, device=device)
    x_dt = D.scatter(x_global)
    y_dt = D @ x_dt
    y_global = y_dt.full_tensor()

    # Collective reductions must run on EVERY rank.
    global_nnz = D.global_nnz()
    err = (A @ x_global - y_global).abs().max().item()

    owned_count = D.spec.placement.partition.owned_nodes.numel()
    print(
        f"[rank {rank}] device={device} owned={owned_count} "
        f"local_nnz={D.nnz} max|y_dist - y_ref|={err:.2e}"
    )

    if rank == 0:
        assert err < 1e-12, f"distributed matvec diverged ({err:.2e})"
        print(f"\nDistributed matvec completed. global nnz={global_nnz}")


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
