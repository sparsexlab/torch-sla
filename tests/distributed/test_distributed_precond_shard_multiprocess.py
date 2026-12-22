#!/usr/bin/env python
"""End-to-end preconditioner family via the unified ``solve`` API.

Each (precond, method, benchmark) combo is parametrized through a
single worker. SolverConfig carries the precond -- if the scope
weren't being read, no test in this file would converge.

Correctness contract:

* Every preconditioner keeps PCG on the SPD Poisson stencil
  converging.
* Block-Jacobi / Jacobi make BiCGStab converge on the non-symmetric
  Peclet=10 convdiff stencil.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.distributed as dist


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _mp_helpers import run_multiprocess


def _precond_worker(rank: int, world_size: int,
                    precond: object, method: str,
                    bench_key: str, maxiter: int) -> dict:
    from torch.distributed.device_mesh import init_device_mesh

    from torch_sla import (DSparseTensor, SparseTensor, solve,
                             SolverConfig)
    from torch_sla.datasets import Synthetic

    bench = Synthetic[bench_key]
    A = SparseTensor(bench.val, bench.row, bench.col, bench.shape)
    mesh = init_device_mesh("cpu", (world_size,))
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    torch.manual_seed(0)
    b_global = torch.randn(A.shape[0], dtype=torch.float64)
    b_dt = D.scatter(b_global)

    with SolverConfig(method=method, preconditioner=precond,
                      atol=1e-10, rtol=1e-10,
                      maxiter=maxiter, restart=30):
        x_dt = solve(D, b_dt)

    r_dt = b_dt - D @ x_dt
    rel_res = float(
        (r_dt.full_tensor().norm() / b_dt.full_tensor().norm()).item())

    return {"rank": rank, "rel_residual": rel_res}


def _run(precond, method, bench_key, maxiter, world_size=2):
    return run_multiprocess(
        _precond_worker,
        world_size=world_size,
        args=(precond, method, bench_key, maxiter),
        timeout=120.0,
    )


@pytest.mark.parametrize("precond", [
    None,
    "none",
    "jacobi",
    "jacobi_l1",
    "block_jacobi",
    "ssor",
    "polynomial",
])
@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_precond_on_pcg_drives_residual_small(precond):
    """Every preconditioner choice keeps PCG on the SPD Poisson stencil
    converging (``||r||/||b|| < 1e-5``)."""
    results = _run(precond, method="cg",
                   bench_key="poisson_2d_16", maxiter=2000)
    for r in results:
        assert r["rel_residual"] < 1e-5, \
            f"{precond}/{r['rank']}: rel-residual {r['rel_residual']:.2e}"


@pytest.mark.parametrize("precond", [
    "jacobi",
    "block_jacobi",
])
@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_precond_on_pbicgstab_converges_on_convdiff(precond):
    """Jacobi / block-Jacobi preconditioned BiCGStab converges on the
    non-symmetric Peclet=10 convdiff stencil inside 1000 iters."""
    results = _run(precond, method="bicgstab",
                   bench_key="convdiff_2d_64_peclet_10",
                   maxiter=1000)
    for r in results:
        assert r["rel_residual"] < 1e-5, \
            f"{precond}/{r['rank']}: rel-residual {r['rel_residual']:.2e}"


if __name__ == "__main__":
    test_precond_on_pcg_drives_residual_small("jacobi")
    print("OK")
