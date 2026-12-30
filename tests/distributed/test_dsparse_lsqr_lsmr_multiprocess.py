#!/usr/bin/env python
"""Distributed least-squares Krylov (LSQR / LSMR) on ``DSparseTensor``.

LSQR and LSMR are the Golub-Kahan bidiagonalisation least-squares
solvers. They need both ``A @ x`` and ``Aᵀ @ y`` -- the latter via the
new transpose-shard matvec (``D._shard_rmatvec`` / reverse halo
exchange). Here we solve the square but **non-symmetric**
``advection_diffusion_2d`` problem (which exercises the ``Aᵀ`` path,
since for a non-symmetric ``A`` LSQR ≠ CG) and assert that the
distributed solution matches scipy's single-process ``lsqr`` / ``lsmr``
to solver tolerance.

Verified rank-count invariant (world 2 and 4) and on a non-monotone
``rcb`` partition (owned node ids out of rank order -> exercises the
``owned_nodes`` gather in ``full_tensor`` / ``scatter``).

Run with::

    pytest tests/distributed/test_dsparse_lsqr_lsmr_multiprocess.py -v
"""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.distributed as dist


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _mp_helpers import run_multiprocess


def _coords_2d(m: int) -> torch.Tensor:
    ii, jj = torch.meshgrid(torch.arange(m), torch.arange(m), indexing="ij")
    return torch.stack([ii.flatten(), jj.flatten()], dim=1).to(torch.float64)


def _lsqr_worker(rank, world_size, method, part, m):
    from torch.distributed.device_mesh import init_device_mesh

    from torch_sla import DSparseTensor, SparseTensor, solve, SolverConfig
    import torch_sla.datasets as d

    prob = d.advection_diffusion_2d(m)
    A = SparseTensor(prob.val, prob.row, prob.col, prob.shape)
    mesh = init_device_mesh("cpu", (world_size,))
    if part == "rcb":
        D = DSparseTensor.partition(
            A, mesh, partition_method="rcb", coords=_coords_2d(m))
    else:
        D = DSparseTensor.partition(A, mesh, partition_method=part)

    torch.manual_seed(0)
    b_global = torch.randn(A.shape[0], dtype=torch.float64)
    b_dt = D.scatter(b_global)

    with SolverConfig(method=method, atol=1e-12, rtol=1e-12, maxiter=2000):
        x_dt = solve(D, b_dt)

    r_dt = b_dt - D @ x_dt
    r_full = r_dt.full_tensor()
    b_full = b_dt.full_tensor()
    assert tuple(b_dt.shape) == (A.shape[0],)
    assert tuple(r_dt.shape) == (A.shape[0],)
    rel_res = float((r_full.norm() / b_full.norm()).item())

    # scipy single-process reference
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    A_sp = sp.coo_matrix(
        (prob.val.numpy(), (prob.row.numpy(), prob.col.numpy())),
        shape=prob.shape).tocsr()
    if method == "lsqr":
        x_ref = spla.lsqr(A_sp, b_global.numpy(),
                          atol=1e-12, btol=1e-12, iter_lim=2000)[0]
    else:
        x_ref = spla.lsmr(A_sp, b_global.numpy(),
                          atol=1e-12, btol=1e-12, maxiter=2000)[0]
    x_ref = torch.from_numpy(x_ref)
    x_full = x_dt.full_tensor()
    rel_to_scipy = float(
        ((x_full - x_ref).norm() / (x_ref.norm() + 1e-12)).item())

    # Entry-by-entry check in global node order (a norm alone cannot detect
    # a silent permutation on non-monotone partitions like ``rcb``).
    r0_full = (b_dt - D @ b_dt).full_tensor()
    r0_ref = b_global - torch.from_numpy(A_sp @ b_global.numpy())
    r0_entry_err = float((r0_full - r0_ref).abs().max().item())
    r_ref = b_global - torch.from_numpy(A_sp @ x_full.numpy())
    r_entry_err = float((r_full - r_ref).abs().max().item())

    # Confirm the rcb partition genuinely exercises the owned<->global
    # mapping, i.e. that ``full_tensor`` cannot just rank-order
    # concatenate the owned slices. The relevant non-monotonicity is
    # *global* (across ranks), not within a single rank's owned_nodes:
    # ``rcb`` sorts ids within each rank, so the old within-rank check
    # ``owned[1:] < owned[:-1]`` was always False and never fired.
    #
    # Each rank advertises the [min, max] span of its owned ids; in
    # rank order these spans must be strictly increasing & disjoint for
    # the layout to be rank-monotone (rank-order concat == sorted). If
    # any later rank's span overlaps/precedes an earlier rank's, the
    # rank-order concatenation is a non-identity permutation of the
    # global vector -- exactly what owned_nodes / gather_owned_to_global
    # must undo. Detect that collectively.
    owned = D._spec.placement.partition.owned_nodes
    span = torch.tensor(
        [int(owned.min().item()), int(owned.max().item())]
        if owned.numel() > 0 else [-1, -1],
        dtype=torch.int64,
    )
    spans = [torch.zeros(2, dtype=torch.int64) for _ in range(world_size)]
    dist.all_gather(spans, span)
    mins = [int(s[0].item()) for s in spans]
    maxs = [int(s[1].item()) for s in spans]
    # rank-monotone iff spans are non-overlapping and ordered by rank.
    nonmono = any(maxs[r] > mins[r + 1] for r in range(world_size - 1))

    return {
        "rank": rank, "method": method, "part": part,
        "rel_residual": rel_res, "rel_to_scipy": rel_to_scipy,
        "r0_entry_err": r0_entry_err, "r_entry_err": r_entry_err,
        "nonmono": nonmono,
    }


@pytest.mark.parametrize("method,part,world_size", [
    ("lsqr", "simple", 2),
    ("lsqr", "simple", 4),
    ("lsqr", "rcb",    4),
    ("lsmr", "simple", 2),
    ("lsmr", "simple", 4),
    ("lsmr", "rcb",    4),
])
@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_shard_lsqr_lsmr_matches_scipy(method, part, world_size):
    """Distributed LSQR/LSMR on the non-symmetric advection-diffusion
    problem must match scipy single-process to solver tolerance, for
    world 2 & 4 and for a non-monotone rcb partition."""
    m = 16
    results = run_multiprocess(
        _lsqr_worker,
        world_size=world_size,
        args=(method, part, m),
        timeout=300.0,
    )

    for r in results:
        assert r["rel_residual"] < 1e-6, \
            f"{method}/{part}/rank {r['rank']}: rel-residual " \
            f"{r['rel_residual']:.2e}"
        assert r["rel_to_scipy"] < 1e-6, \
            f"{method}/{part}/rank {r['rank']}: vs scipy " \
            f"{r['rel_to_scipy']:.2e}"
        assert r["r0_entry_err"] < 1e-11, \
            f"{method}/{part}/rank {r['rank']}: (b - D @ b) entrywise err " \
            f"{r['r0_entry_err']:.2e}"
        assert r["r_entry_err"] < 1e-11, \
            f"{method}/{part}/rank {r['rank']}: (b - D @ x) entrywise err " \
            f"{r['r_entry_err']:.2e}"
    if part == "rcb":
        assert any(r["nonmono"] for r in results), \
            "rcb partition is rank-monotone; non-monotone path not exercised"


if __name__ == "__main__":
    test_shard_lsqr_lsmr_matches_scipy("lsqr", "rcb", 4)
    print("OK")
