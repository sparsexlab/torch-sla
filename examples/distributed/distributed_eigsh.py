#!/usr/bin/env python
"""Distributed eigenvalue computation via ``DSparseTensor.eigsh``.

Distributed LOBPCG on a tridiagonal SPD matrix. Each rank holds the
full Ritz basis ``X`` (replicated); the distributed step is the
column-wise matvec via Shard(0). Spectrum compared against scipy.

Device-aware: selects NCCL + CUDA (pinning one GPU per ``LOCAL_RANK``
before ``init_process_group``) when CUDA is available, and falls back to
Gloo + CPU otherwise. Raises a clear error if ``LOCAL_WORLD_SIZE`` exceeds
the visible GPU count (set ``CUDA_VISIBLE_DEVICES=''`` to force CPU).

Run::

    # single node (recommended: explicit loopback rendezvous; on CPU also
    # set GLOO_SOCKET_IFNAME=lo0 on macOS or GLOO_SOCKET_IFNAME=lo on Linux)
    GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 \
        --nproc_per_node=4 distributed_eigsh.py

    # multi-node template (untested; run on every node with reachable HEAD_NODE_IP)
    torchrun --nnodes=2 --nproc_per_node=4 \
        --rdzv-id=sla-eigsh --rdzv-backend=c10d \
        --rdzv-endpoint=HEAD_NODE_IP:29500 distributed_eigsh.py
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
            f"{'=' * 60}\nDistributed eigsh: A v = lambda v  "
            f"(world={world_size}, backend={backend}, device={mesh_device})"
            f"\n{'=' * 60}"
        )

    from torch.distributed.device_mesh import init_device_mesh
    from torch_sla import DSparseTensor, SparseTensor

    # SPD tridiagonal matrix, known spectrum.
    n = 200
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0).to(device)

    mesh = init_device_mesh(mesh_device, (world_size,))
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    # Distributed LOBPCG: 5 smallest-magnitude eigenpairs. SM is chosen
    # for the demo because the tridiag(4, -1) spectrum is *very* dense
    # near its upper end (top-5 within ~1e-4 of each other), so LM
    # converges slowly without a shift; SM has well-separated eigenvalues.
    # Every rank participates -- eigsh is collective.
    k = 5
    evals, evecs = D.eigsh(k=k, which="SM", maxiter=400, tol=1e-10)

    print(
        f"[rank {rank}] device={device} evals = {[f'{v:.4f}' for v in evals.tolist()]} "
        f"evec0 norm={evecs[:, 0].norm().item():.6f}"
    )

    # Cross-check against scipy on rank 0 only (post-solve, no comm).
    # scipy is CPU/numpy only, so bring the matrix back to CPU first.
    if rank == 0:
        import numpy as np
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        A_cpu = A.to("cpu")
        A_sp = sp.coo_matrix(
            (A_cpu.values.numpy(), (A_cpu.row_indices.numpy(), A_cpu.col_indices.numpy())),
            shape=(n, n),
        ).tocsr()
        ref_vals, _ = spla.eigsh(A_sp, k=k, which="SM")
        ref_vals = np.sort(ref_vals)
        got = sorted(evals.tolist())

        print("\n     rank  distributed       scipy            rel err")
        print("     ----  ----------------  ----------------  --------")
        for i, (g, r) in enumerate(zip(got, ref_vals)):
            rel = abs(g - r) / max(1e-12, abs(r))
            print(f"     {i:>4d}  {g:>16.10f}  {r:>16.10f}  {rel:.2e}")
            # LOBPCG without a preconditioner converges slowly on
            # close-spaced spectra (tridiag(4,-1) has 1e-3 gaps near
            # both endpoints); 1e-3 relative is the realistic bar here.
            assert rel < 1e-3, f"eigenvalue {i} drifted (rel={rel:.2e})"
        print("\nDistributed eigsh converged.")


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
