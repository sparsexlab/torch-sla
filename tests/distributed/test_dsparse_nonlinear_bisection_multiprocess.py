#!/usr/bin/env python
"""Distributed Newton solve with the bisection line search.

``F(u) = A u + u / sqrt(1 + u^2) - c`` with ``A = 0.1 tridiag(-1, 2, -1)`` is
the gradient of the convex energy ``1/2 u^T A u + sum sqrt(1 + u_i^2) - c.u``.
From ``u0 = 6`` full Newton steps overshoot, so the bisection line search
(``line_search="bisection"``, PETSc's ``SNESLINESEARCHBISECTION``) has to
bisect in the first iterations. Its scalars are all-reduced directional
derivatives, so every rank must take the same branches and evaluate the
residual the same number of times.

Asserts:

* the distributed solution matches the single-process
  ``SparseTensor.nonlinear_solve(line_search="bisection")``;
* the line search did bisect (more residual evaluations than one per
  Newton step could account for);
* every rank evaluated the residual equally often.

Run with::

    pytest tests/distributed/test_dsparse_nonlinear_bisection_multiprocess.py -v
"""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MAX_ITER = 50


def _problem(n):
    i = torch.arange(n)
    row = torch.cat([i, i[1:], i[:-1]])
    col = torch.cat([i, i[:-1], i[1:]])
    val = 0.1 * torch.cat([torch.full((n,), 2.0, dtype=torch.float64),
                           torch.full((2 * n - 2,), -1.0, dtype=torch.float64)])
    c = torch.linspace(-0.4, 0.5, n, dtype=torch.float64)
    return val, row, col, c


def _worker(rank, world_size, port, part, n, out_queue):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.device_mesh import init_device_mesh

        from torch_sla import DSparseTensor, SparseTensor
        from torch_sla.distributed.collectives import gather_owned_to_global

        val, row, col, c = _problem(n)
        A = SparseTensor(val, row, col, (n, n))
        mesh = init_device_mesh("cpu", (world_size,))
        if part == "rcb":
            idx = torch.arange(n)
            coords = torch.stack(
                [(idx % 20).to(torch.float64),
                 (idx // 20).to(torch.float64)], dim=1)
            D = DSparseTensor.partition(
                A, mesh, partition_method="rcb", coords=coords)
        else:
            D = DSparseTensor.partition(A, mesh, partition_method=part)

        owned = D._spec.placement.partition.owned_nodes.to(torch.int64)
        c_owned = c[owned]
        evaluations = [0]

        def residual(u_owned, Dop):
            evaluations[0] += 1
            return (Dop._shard_matvec(u_owned)
                    + u_owned / torch.sqrt(1.0 + u_owned**2) - c_owned)

        def jac_diag(u_owned, Dop):
            return (1.0 + u_owned**2) ** -1.5

        u0 = D.scatter(torch.full((n,), 6.0, dtype=torch.float64))
        u_dt = D.nonlinear_solve_distributed_shard(
            residual, u0, jac_diag_fn=jac_diag, max_iter=MAX_ITER,
            line_search="bisection")
        u_g = gather_owned_to_global(owned, u_dt.to_local().contiguous(), n)

        # ---- single-process reference ---------------------------------- #
        def _resid(u, Asp, cc):
            return Asp @ u + u / torch.sqrt(1.0 + u**2) - cc
        u_sp = A.nonlinear_solve(
            _resid, torch.full((n,), 6.0, dtype=torch.float64), c,
            line_search="bisection", tol=1e-12, linear_method="lu")
        res_sp = _resid(u_sp, A, c).norm().item()
        res_dist = _resid(u_g, A, c).norm().item()
        rel_sp = ((u_g - u_sp).norm() / (u_sp.norm() + 1e-30)).item()

        out_queue.put({
            "rank": rank, "rel_singleproc": rel_sp, "res_dist": res_dist,
            "res_singleproc": res_sp, "evaluations": evaluations[0],
        })
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("part,world_size,port", [
    ("simple", 2, 29634),
    ("simple", 4, 29635),
    ("rcb",    4, 29636),
])
@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_shard_newton_bisection_line_search(part, world_size, port):
    """Distributed Newton with the bisection line search matches the
    single-process solver, bisects, and keeps the ranks in step."""
    n = 200
    ctx = mp.get_context("spawn")
    out_queue = ctx.Queue()
    procs = []
    try:
        for rank in range(world_size):
            p = ctx.Process(target=_worker,
                            args=(rank, world_size, port, part, n, out_queue))
            p.start()
            procs.append(p)
        results = [out_queue.get(timeout=300) for _ in range(world_size)]
        for p in procs:
            p.join(timeout=300)
            assert p.exitcode == 0, f"rank exited with {p.exitcode}"

        for r in results:
            assert r["res_singleproc"] < 1e-8, \
                f"single-proc reference not converged: {r['res_singleproc']:.2e}"
            assert r["res_dist"] < 1e-7, \
                f"{part}/rank {r['rank']}: residual {r['res_dist']:.2e}"
            assert r["rel_singleproc"] < 1e-7, \
                f"{part}/rank {r['rank']}: vs single-proc {r['rel_singleproc']:.2e}"
            # one initial evaluation and one trial per Newton step if the
            # line search never bisected
            assert r["evaluations"] > 1 + MAX_ITER, \
                f"{part}/rank {r['rank']}: only {r['evaluations']} residual " \
                "evaluations, the line search did not bisect"
        assert len({r["evaluations"] for r in results}) == 1, \
            f"ranks out of step: {[r['evaluations'] for r in results]}"
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)


if __name__ == "__main__":
    test_shard_newton_bisection_line_search("rcb", 4, 29636)
    print("OK")
