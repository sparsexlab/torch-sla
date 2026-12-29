#!/usr/bin/env python
"""Distributed linear solve via ``DSparseTensor`` + unified ``solve``.

Demonstrates the row-sharded CG / BiCGStab / GMRES family on the same
SPD tridiagonal matrix, with Jacobi preconditioning. Verified against a
scipy single-process CG so any drift fails the example.

Device-aware: selects NCCL + CUDA (pinning one GPU per ``LOCAL_RANK``
before ``init_process_group``) when CUDA is available, and falls back to
Gloo + CPU otherwise. Raises a clear error if ``LOCAL_WORLD_SIZE`` exceeds
the visible GPU count (set ``CUDA_VISIBLE_DEVICES=''`` to force CPU).

Run::

    # single node (recommended: explicit loopback rendezvous; on CPU also
    # set GLOO_SOCKET_IFNAME=lo0 on macOS or GLOO_SOCKET_IFNAME=lo on Linux)
    GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 \
        --nproc_per_node=4 distributed_solve.py

    # multi-node template (untested; run on every node with reachable HEAD_NODE_IP)
    torchrun --nnodes=2 --nproc_per_node=4 \
        --rdzv-id=sla-solve --rdzv-backend=c10d \
        --rdzv-endpoint=HEAD_NODE_IP:29500 distributed_solve.py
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
            f"{'=' * 60}\nDistributed Solve: Ax = b  "
            f"(world={world_size}, backend={backend}, device={mesh_device})"
            f"\n{'=' * 60}"
        )

    from torch.distributed.device_mesh import init_device_mesh
    from torch_sla import DSparseTensor, SparseTensor, solve, SolverConfig

    # SPD tridiagonal A, deterministic b.
    n = 256
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0).to(device)

    mesh = init_device_mesh(mesh_device, (world_size,))
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    torch.manual_seed(0)
    b_global = torch.randn(n, dtype=torch.float64, device=device)
    b_dt = D.scatter(b_global)

    # Unified API: solve auto-routes on the DSparseTensor type.
    with SolverConfig(
        method="cg",
        preconditioner="jacobi",
        atol=1e-12,
        rtol=1e-10,
        maxiter=2000,
    ):
        x_dt = solve(D, b_dt)

    # Relative residual ||b - A x|| / ||b||, computed from the local owned
    # slices via dist.all_reduce. This is an example workaround for an existing
    # torch-sla library limitation (tracked separately): full_tensor() on the
    # result of DTensor arithmetic such as (b_dt - D @ x_dt) is not reliable yet
    # and fails on uneven shards.
    r_local = b_dt.to_local() - (D @ x_dt).to_local()
    b_local = b_dt.to_local()
    r_sq = (r_local * r_local).sum()
    b_sq = (b_local * b_local).sum()
    dist.all_reduce(r_sq, op=dist.ReduceOp.SUM)
    dist.all_reduce(b_sq, op=dist.ReduceOp.SUM)
    rel_resid = float((r_sq.sqrt() / b_sq.sqrt()).item())

    # Gather full solution collectively on all ranks before rank-0 scipy check.
    x_full = x_dt.full_tensor().cpu()
    print(f"[rank {rank}] device={device} rel residual={rel_resid:.2e}")

    # Cross-check against a scipy CG on rank 0 (CPU/numpy only).
    if rank == 0:
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        A_cpu = A.to("cpu")
        A_sp = sp.coo_matrix(
            (A_cpu.values.numpy(), (A_cpu.row_indices.numpy(), A_cpu.col_indices.numpy())),
            shape=(n, n),
        ).tocsr()
        x_ref, _ = spla.cg(A_sp, b_global.cpu().numpy(), rtol=1e-12, maxiter=2000)
        x_ref_t = torch.from_numpy(x_ref)
        rel_to_scipy = ((x_ref_t - x_full).norm() / (x_ref_t.norm() + 1e-12)).item()

        print(f"\n     rel residual         = {rel_resid:.2e}")
        print(f"     rel diff vs scipy CG = {rel_to_scipy:.2e}")
        assert rel_resid < 1e-8 and rel_to_scipy < 1e-6, "distributed solve diverged"
        print("\nDistributed CG converged.")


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
