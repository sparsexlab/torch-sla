#!/usr/bin/env python
"""Distributed ``DSparseTensor`` save / load round-trip.

Each rank writes its own shard (``partition_<rank>.safetensors``) to
``OUT_DIR`` (defaults to ``./distributed_save/``) and then reads it back.
The reloaded shard tensors match bit-for-bit and reproduce the original
matvec to machine precision (CUDA SpMV reductions can vary by ~1e-15).
Rank 0 also writes a ``metadata.json`` sidecar that single inspector
processes can read via ``torch_sla.load_metadata`` /
``torch_sla.load_sparse_shard``.

Directory handling: rank 0 creates ``OUT_DIR`` with ``exist_ok=True`` and
removes only pre-existing ``metadata.json`` and ``partition_*.safetensors``
files in ``OUT_DIR`` before writing so stale shards from an earlier run
with a different world size are not left behind; unrelated files and
subdirectories in ``OUT_DIR`` are preserved.

Shared-filesystem requirement: rank 0 creates ``OUT_DIR`` and writes
``metadata.json``, which every rank reads during ``DSparseTensor.load``.
For multi-node runs, set ``OUT_DIR`` to a directory on a shared filesystem
(e.g., NFS / Lustre) visible to all nodes.

Device-aware: selects NCCL + CUDA (pinning one GPU per ``LOCAL_RANK``
before ``init_process_group``) when CUDA is available, and falls back to
Gloo + CPU otherwise. Raises a clear error if ``LOCAL_WORLD_SIZE`` exceeds
the visible GPU count (set ``CUDA_VISIBLE_DEVICES=''`` to force CPU).

Run::

    # single node (recommended: explicit loopback rendezvous; on CPU also
    # set GLOO_SOCKET_IFNAME=lo0 on macOS or GLOO_SOCKET_IFNAME=lo on Linux)
    GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 \
        --nproc_per_node=4 distributed_persistence.py

    # multi-node template (untested; OUT_DIR must be on shared storage)
    OUT_DIR=/path/to/shared/distributed_save torchrun --nnodes=2 --nproc_per_node=4 \
        --rdzv-id=sla-persistence --rdzv-backend=c10d \
        --rdzv-endpoint=HEAD_NODE_IP:29500 distributed_persistence.py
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
    from torch.distributed.device_mesh import init_device_mesh
    from torch_sla import DSparseTensor, SparseTensor, load_metadata

    n = 200
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0).to(device)

    mesh = init_device_mesh(mesh_device, (world_size,))
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    out_dir = os.environ.get("OUT_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "distributed_save"
    )
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        for name in os.listdir(out_dir):
            if name == "metadata.json" or (
                name.startswith("partition_") and name.endswith(".safetensors")
            ):
                path = os.path.join(out_dir, name)
                if os.path.isfile(path):
                    os.remove(path)
    dist.barrier()

    # Each rank persists its own shard.
    D.save(out_dir)
    dist.barrier()

    # Each rank reads its own shard back onto the active device.
    D2 = DSparseTensor.load(out_dir, mesh=mesh, device=device)

    # Verify bit-for-bit shard reload and machine-precision matvec agreement
    # (collective work; every rank runs this).
    assert torch.equal(D.values, D2.values), "reloaded values differ"
    assert torch.equal(D.row_indices, D2.row_indices), "reloaded row_indices differ"
    assert torch.equal(D.col_indices, D2.col_indices), "reloaded col_indices differ"
    torch.manual_seed(0)
    x_global = torch.randn(n, dtype=torch.float64, device=device)
    y_ref = (D @ D.scatter(x_global)).full_tensor()
    y_back = (D2 @ D2.scatter(x_global)).full_tensor()
    err = (y_ref - y_back).abs().max().item()

    print(f"[rank {rank}] device={device} round-trip err={err:.2e}")

    if rank == 0:
        meta = load_metadata(out_dir)
        print(
            f"{'=' * 60}\nDistributed persistence  "
            f"(world={world_size}, backend={backend}, device={mesh_device})"
            f"\n{'=' * 60}"
        )
        print(
            f"metadata: shape={meta['shape']} dtype={meta['dtype']} "
            f"num_partitions={meta['num_partitions']}"
        )
        print(f"out_dir : {out_dir}")
        print(f"round-trip max |y - y'| = {err:.2e}")
        # CUDA SpMV atomic reductions can vary by ~1e-15 across calls.
        assert err < 1e-12, f"persistence matvec drift ({err:.2e})"
        print("\nLoad round-trip verified.")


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
