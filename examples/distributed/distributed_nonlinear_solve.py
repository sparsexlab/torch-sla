#!/usr/bin/env python
"""Distributed nonlinear solve via ``DSparseTensor.nonlinear_solve``.

Solves a 1-D Bratu-type semilinear system ``F(u) = A u - lam * exp(u) = 0``
in row-sharded Shard(0) space. ``A`` is the SPD tridiagonal operator and
the nonlinearity is pointwise (diagonal Jacobian shift), the structure the
distributed Newton solver expects. Each Newton step solves ``J du = -F``
with ``J v = A v + d * v``, ``d = -lam * exp(u)``, via distributed GMRES.

Correctness gate: the converged ``u*`` is gathered to a global vector and
the global residual ``||F(u*)||`` is asserted small; rank 0 also
cross-checks against a single-process dense Newton solve of the same
global system.

Device-aware: selects NCCL + CUDA (pinning one GPU per ``LOCAL_RANK``
before ``init_process_group``) when CUDA is available, and falls back to
Gloo + CPU otherwise. Raises a clear error if ``LOCAL_WORLD_SIZE`` exceeds
the visible GPU count (set ``CUDA_VISIBLE_DEVICES=''`` to force CPU).

Run::

    # single node (recommended: explicit loopback rendezvous; on CPU also
    # set GLOO_SOCKET_IFNAME=lo0 on macOS or GLOO_SOCKET_IFNAME=lo on Linux)
    GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 \
        --nproc_per_node=4 distributed_nonlinear_solve.py

    # multi-node template (untested; run on every node with reachable HEAD_NODE_IP)
    torchrun --nnodes=2 --nproc_per_node=4 \
        --rdzv-id=sla-nonlinear_solve --rdzv-backend=c10d \
        --rdzv-endpoint=HEAD_NODE_IP:29500 distributed_nonlinear_solve.py
"""

import gc
import os
import time
import torch
import torch.distributed as dist

# Bratu nonlinearity strength. Small enough that Newton converges from
# u = 0 (the lower branch of the Bratu bifurcation).
LAM = 0.5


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
            f"{'=' * 60}\nDistributed nonlinear_solve: A u - lam*exp(u) = 0  "
            f"(world={world_size}, backend={backend}, device={mesh_device})"
            f"\n{'=' * 60}"
        )

    from torch.distributed.device_mesh import init_device_mesh
    from torch_sla import DSparseTensor, SparseTensor

    n = 256
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0).to(device)

    mesh = init_device_mesh(mesh_device, (world_size,))
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    # F(u) = A u - lam exp(u) on the owned slice. D @ u_owned performs the
    # distributed matvec with halo exchange; exp(u) is pointwise on owned rows.
    def residual_fn(u_owned, dist_op):
        return (dist_op @ u_owned) - LAM * torch.exp(u_owned)

    # Diagonal Jacobian shift d such that J v = A v + d * v, i.e.
    # d = -d/du(lam exp(u)) = -lam exp(u).
    def jac_diag_fn(u_owned, _dist_op):
        return -LAM * torch.exp(u_owned)

    u0_dt = D.scatter(torch.zeros(n, dtype=torch.float64, device=device))

    # Distributed Newton -- collective; every rank participates.
    # Passing a Shard(0) DTensor returns a matching Shard(0) DTensor.
    u_dt = D.nonlinear_solve(
        residual_fn,
        u0_dt,
        jac_diag_fn=jac_diag_fn,
        tol=1e-10,
        atol=1e-12,
        max_iter=50,
    )

    # Global residual norm ||F(u*)|| in Shard(0) space via all_reduce.
    F_owned = residual_fn(u_dt.to_local(), D)
    sq_norm = (F_owned * F_owned).sum()
    dist.all_reduce(sq_norm, op=dist.ReduceOp.SUM)
    global_resid = float(sq_norm.sqrt().item())

    # Assemble the global solution collectively for the rank-0 cross-check.
    u_global = u_dt.full_tensor().cpu()
    num_owned = int(D.spec.placement.partition.owned_nodes.numel())

    print(
        f"[rank {rank}] device={device} owned={num_owned} "
        f"global ||F(u*)||={global_resid:.2e}"
    )

    if rank == 0:
        # Single-process reference Newton on the full global system using
        # a dense operator (n is small) -- independent of the distributed
        # code path.
        import scipy.sparse as sp

        A_cpu = A.to("cpu")
        A_sp = sp.coo_matrix(
            (A_cpu.values.numpy(), (A_cpu.row_indices.numpy(), A_cpu.col_indices.numpy())),
            shape=(n, n),
        ).tocsr()
        A_dense = torch.from_numpy(A_sp.toarray())

        u_ref = torch.zeros(n, dtype=torch.float64)
        for _ in range(50):
            F = A_dense @ u_ref - LAM * torch.exp(u_ref)
            if float(F.norm()) < 1e-12:
                break
            J = A_dense - torch.diag(LAM * torch.exp(u_ref))
            u_ref = u_ref - torch.linalg.solve(J, F)
        ref_resid = float((A_dense @ u_ref - LAM * torch.exp(u_ref)).norm())
        rel_to_ref = float((u_global - u_ref).norm() / (u_ref.norm() + 1e-12))

        print(f"\n     distributed ||F(u*)|| = {global_resid:.2e}")
        print(f"     reference   ||F(u*)|| = {ref_resid:.2e}")
        print(f"     ||u_dist - u_ref|| / ||u_ref|| = {rel_to_ref:.2e}")

        assert global_resid < 1e-8, f"distributed Newton residual too large ({global_resid:.2e})"
        assert rel_to_ref < 1e-6, (
            f"distributed solution disagrees with reference ({rel_to_ref:.2e})"
        )
        print("\nDistributed nonlinear_solve converged.")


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
