#!/usr/bin/env python
"""Verify the unified :func:`torch_sla.solve` recognises
:class:`DSparseTensor` inputs and routes to ``solve_distributed_shard``.

Before this PR the only path to the Shard(0) distributed solver was to
call ``D.solve_distributed_shard(b, ...)`` directly. After it::

    x = solve(D, b)                          # auto-routes to shard solve
    x = solve(D, b, method="bicgstab")       # kwarg overrides
    with SolverConfig.spd().gpu():           # scope flows in
        x = solve(D, b)
"""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.distributed as dist


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _mp_helpers import run_multiprocess


def _unified_worker(rank: int, world_size: int, kind: str) -> dict:
    """``kind`` selects which dispatch path to exercise:

    * ``"explicit"``  -- ``solve(D, b, method="bicgstab", preconditioner="block_jacobi")``
    * ``"scope"``     -- explicit kwargs absent, settings come from
                         ``SolverConfig`` scope
    * ``"default"``   -- no kwargs and no scope; ``solve`` falls back to
                         its hard-coded defaults inside the shard solver
                         (cg + identity precond on an SPD matrix)
    """
    from torch.distributed.device_mesh import init_device_mesh

    from torch_sla import (DSparseTensor, SparseTensor, solve,
                            SolverConfig)
    from torch_sla.datasets import Synthetic

    # SPD Poisson works with every path (cg/bicgstab/gmres);
    # convdiff would also work but BiCGStab is fine on Poisson too.
    bench = Synthetic["poisson_2d_16"]
    A = SparseTensor(bench.val, bench.row, bench.col, bench.shape)
    mesh = init_device_mesh("cpu", (world_size,))
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    torch.manual_seed(0)
    b_global = torch.randn(A.shape[0], dtype=torch.float64)
    b_dt = D.scatter(b_global)

    if kind == "explicit":
        x_dt = solve(D, b_dt,
                     method="bicgstab",
                     preconditioner="block_jacobi",
                     atol=1e-10, rtol=1e-10, maxiter=2000)
    elif kind == "scope":
        with SolverConfig(method="bicgstab",
                          preconditioner="block_jacobi",
                          atol=1e-10, rtol=1e-10, maxiter=2000):
            x_dt = solve(D, b_dt)
    elif kind == "default":
        # No kwargs, no scope -- shard solver picks cg / identity.
        x_dt = solve(D, b_dt, atol=1e-10, rtol=1e-10, maxiter=2000)
    else:
        raise ValueError(kind)

    # Result must be a DTensor (so the rest of the FSDP / TP
    # ecosystem can compose with it).
    assert hasattr(x_dt, "to_local"), \
        f"{kind}: solve(D, b) didn't return a DTensor"

    # Residual via public ops only -- no _shard_matvec, no raw
    # dist.all_reduce.
    r_dt = b_dt - D @ x_dt
    rel_res = float(
        (r_dt.full_tensor().norm() / b_dt.full_tensor().norm()).item())

    return {"rank": rank, "kind": kind, "rel_residual": rel_res}


@pytest.mark.parametrize("kind", ["explicit", "scope", "default"])
@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_unified_solve_routes_to_dsparse_shard(kind):
    """Each dispatch path -- explicit kwargs, ``SolverConfig`` scope,
    and hard-coded defaults -- must drive the residual below 1e-5 on
    the 256-DOF Poisson stencil. Proves ``solve(D, b)`` actually
    reached ``solve_distributed_shard`` (a bypass would either error or
    diverge)."""
    results = run_multiprocess(
        _unified_worker,
        world_size=2,
        args=(kind,),
        timeout=120.0,
    )
    for r in results:
        assert r["rel_residual"] < 1e-5, \
            f"{kind}/{r['rank']}: rel-residual {r['rel_residual']:.2e}"


if __name__ == "__main__":
    for k in ("explicit", "scope", "default"):
        test_unified_solve_routes_to_dsparse_shard(k)
        print(f"OK: solve(D, b) routes correctly under {k!r} dispatch path")
