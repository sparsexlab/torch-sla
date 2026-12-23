#!/usr/bin/env python
"""End-to-end Krylov methods via the unified ``solve`` API.

Worker bodies read like example user code: ``A`` →
``DSparseTensor.partition`` → ``D.scatter(b_global)`` → ``solve(D, b)``
→ residual via ``D @ x_dt`` (all public ops, no ``_shard_matvec`` /
no raw ``dist.all_reduce`` for inner products).

Covered methods:

* BiCGStab + GMRES + FGMRES on the non-symmetric
  ``Synthetic["convdiff_2d_64_peclet_10"]`` benchmark -- exercises
  the indefinite path.
* MINRES on the SPD ``Synthetic["poisson_2d_16"]`` benchmark.

Run with::

    python tests/test_distributed_krylov_shard_multiprocess.py
    pytest tests/test_distributed_krylov_shard_multiprocess.py -v
"""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.distributed as dist


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _mp_helpers import run_multiprocess


def _krylov_worker(rank: int, world_size: int,
                   bench_key: str, method: str,
                   atol: float, rtol: float, maxiter: int,
                   restart: int) -> dict:
    from torch.distributed.device_mesh import init_device_mesh

    from torch_sla import (DSparseTensor, SparseTensor, solve,
                             SolverConfig)
    from torch_sla.datasets import Synthetic

    # ---- user-side setup ---------------------------------------- #
    bench = Synthetic[bench_key]
    A = SparseTensor(bench.val, bench.row, bench.col, bench.shape)

    mesh = init_device_mesh("cpu", (world_size,))
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    torch.manual_seed(0)
    b_global = torch.randn(A.shape[0], dtype=torch.float64)
    b_dt = D.scatter(b_global)

    # ---- distributed solve via the unified API ------------------ #
    # ``restart`` only matters for gmres / fgmres but the kwarg
    # is harmless elsewhere.
    with SolverConfig(method=method,
                      atol=atol, rtol=rtol,
                      maxiter=maxiter, restart=restart):
        x_dt = solve(D, b_dt)

    # ---- residual via public ops only --------------------------- #
    r_dt = b_dt - D @ x_dt
    rel_residual = float(
        (r_dt.full_tensor().norm() / b_dt.full_tensor().norm()).item())

    # ---- sanity overlay vs SciPy single-process reference ------- #
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    A_sp = sp.coo_matrix(
        (bench.val.numpy(), (bench.row.numpy(), bench.col.numpy())),
        shape=bench.shape).tocsr()
    if method == "minres":
        scipy_kwargs = dict(rtol=1e-12, maxiter=maxiter)
    else:
        scipy_kwargs = dict(rtol=1e-12, atol=1e-12, maxiter=maxiter)
    scipy_fn = {
        "bicgstab": spla.bicgstab,
        "gmres":    lambda *a, **kw: spla.gmres(*a, restart=restart, **kw),
        "fgmres":   lambda *a, **kw: spla.gmres(*a, restart=restart, **kw),
        "minres":   spla.minres,
    }[method]
    x_ref_np, _ = scipy_fn(A_sp, b_global.numpy(), **scipy_kwargs)

    x_full = x_dt.full_tensor()
    x_ref = torch.from_numpy(x_ref_np).to(x_full.dtype)
    rel_to_scipy = float(
        ((x_full - x_ref).norm() / (x_ref.norm() + 1e-12)).item())

    return {
        "rank": rank,
        "method": method,
        "rel_residual": rel_residual,
        "rel_to_scipy": rel_to_scipy,
    }


@pytest.mark.parametrize("method,bench_key", [
    ("bicgstab", "convdiff_2d_64_peclet_10"),
    ("gmres",    "convdiff_2d_64_peclet_10"),
    ("fgmres",   "convdiff_2d_64_peclet_10"),
    ("minres",   "poisson_2d_16"),
])
@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_shard_krylov_matches_scipy(method, bench_key):
    """Each Krylov method, run in Shard(0) space across 2 ranks, must
    drive ``||b - A x|| / ||b|| < 1e-5`` and produce a global solution
    that matches scipy's single-process result to rel-err 1e-2.
    """
    world_size = 2
    maxiter = 4000 if bench_key.startswith("convdiff") else 2000

    results = run_multiprocess(
        _krylov_worker,
        world_size=world_size,
        args=(bench_key, method, 1e-10, 1e-10, maxiter, 50),
        timeout=300.0,
    )

    by_rank = {r["rank"]: r for r in results}
    assert set(by_rank) == set(range(world_size))

    for r in results:
        assert r["rel_residual"] < 1e-5, \
            f"{method}/rank {r['rank']}: rel-residual " \
            f"{r['rel_residual']:.2e}"
        assert r["rel_to_scipy"] < 1e-2, \
            f"{method}/rank {r['rank']}: distributed vs scipy " \
            f"rel-err {r['rel_to_scipy']:.2e}"


# ---------------------------------------------------------------------- #
# SolverConfig scope integration
# ---------------------------------------------------------------------- #
def _solverconfig_scope_worker(rank: int, world_size: int) -> dict:
    """Verify that the unified ``solve(D, b)`` entry point honours the
    active :class:`SolverConfig` scope. The non-symmetric convdiff
    benchmark is deliberate -- the hard-coded default ``method="cg"``
    does not converge here, so a passing residual proves the scope was
    actually consulted."""
    from torch.distributed.device_mesh import init_device_mesh

    from torch_sla import (DSparseTensor, SparseTensor, solve,
                             SolverConfig)
    from torch_sla.datasets import Synthetic

    bench = Synthetic["convdiff_2d_64_peclet_10"]
    A = SparseTensor(bench.val, bench.row, bench.col, bench.shape)
    mesh = init_device_mesh("cpu", (world_size,))
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    torch.manual_seed(0)
    b_global = torch.randn(A.shape[0], dtype=torch.float64)
    b_dt = D.scatter(b_global)

    # Under SolverConfig(method="bicgstab"), the unified entry
    # point must pick bicgstab. If the scope were ignored, ``solve``
    # would fall back to its default ``cg`` and explode on convdiff.
    with SolverConfig(method="bicgstab", atol=1e-10, rtol=1e-10,
                      maxiter=4000):
        x_dt = solve(D, b_dt)

    r_dt = b_dt - D @ x_dt
    rel_res = float(
        (r_dt.full_tensor().norm() / b_dt.full_tensor().norm()).item())

    return {"rank": rank, "rel_residual_under_scope": rel_res}


@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_solverconfig_scope_propagates_to_shard_solve():
    """``SolverConfig(method=..., atol=..., ...)`` scope MUST be picked
    up by the unified ``solve(D, b)`` entry point -- otherwise the
    convdiff matrix silently runs through CG and produces garbage."""
    results = run_multiprocess(
        _solverconfig_scope_worker,
        world_size=2,
        timeout=120.0,
    )

    for r in results:
        assert r["rel_residual_under_scope"] < 1e-5, \
            f"rank {r['rank']}: scope=bicgstab but residual=" \
            f"{r['rel_residual_under_scope']:.2e}; scope likely ignored."


# ---------------------------------------------------------------------- #
# Regression tests for bicgstab_shard buffer aliasing (real non-symmetric)
# ---------------------------------------------------------------------- #
def _make_convdiff_1d(n: int, peclet: float):
    h = 1.0 / (n + 1)
    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(2.0 / h**2 + peclet / h)
        if i + 1 < n:
            rows.append(i)
            cols.append(i + 1)
            vals.append(-1.0 / h**2)
        if i - 1 >= 0:
            rows.append(i)
            cols.append(i - 1)
            vals.append(-1.0 / h**2 - peclet / h)
    scale = 2.0 / h**2 + peclet / h
    vals = [v / scale for v in vals]
    return (
        torch.tensor(vals, dtype=torch.float64),
        torch.tensor(rows, dtype=torch.long),
        torch.tensor(cols, dtype=torch.long),
        (n, n),
    )


def _make_convdiff_2d(nx: int, ny: int, bx: float, by: float):
    n = nx * ny
    rows, cols, vals = [], [], []

    def idx(ix: int, iy: int) -> int:
        return iy * nx + ix

    for iy in range(ny):
        for ix in range(nx):
            i = idx(ix, iy)
            diag = 4.0 + abs(bx) + abs(by)
            rows.append(i)
            cols.append(i)
            vals.append(diag)
            if ix + 1 < nx:
                rows.append(i)
                cols.append(idx(ix + 1, iy))
                vals.append(-1.0 + min(bx, 0.0))
            if ix - 1 >= 0:
                rows.append(i)
                cols.append(idx(ix - 1, iy))
                vals.append(-1.0 - max(bx, 0.0))
            if iy + 1 < ny:
                rows.append(i)
                cols.append(idx(ix, iy + 1))
                vals.append(-1.0 + min(by, 0.0))
            if iy - 1 >= 0:
                rows.append(i)
                cols.append(idx(ix, iy - 1))
                vals.append(-1.0 - max(by, 0.0))
    return (
        torch.tensor(vals, dtype=torch.float64),
        torch.tensor(rows, dtype=torch.long),
        torch.tensor(cols, dtype=torch.long),
        (n, n),
    )


def _bicgstab_aliasing_worker(rank: int, world_size: int) -> dict:
    """Verify bicgstab_shard matches single-process BiCGStab and dense
    reference within a tight iteration bound on real non-symmetric systems.

    Before fixing the D._y_full_cache aliasing of ``v`` in ``bicgstab_shard``,
    1D_convdiff_n20_Pe5 takes ~961 iters (vs ~20 single-process),
    1D_convdiff_n64_Pe10 fails to converge within 1000 iters (1.45% rel err),
    and 2D_convdiff_8x8_b2 takes ~91 iters (vs ~20 single-process).
    """
    from torch.distributed.device_mesh import init_device_mesh

    from torch_sla import DSparseTensor, SparseTensor
    from torch_sla.backends.pytorch_backend import pbicgstab_solve

    mesh = init_device_mesh("cpu", (world_size,))
    gen = torch.Generator().manual_seed(42)
    problems = [
        ("1D_convdiff_n20_Pe5", _make_convdiff_1d(20, 5.0), 40),
        ("1D_convdiff_n64_Pe10", _make_convdiff_1d(64, 10.0), 100),
        ("2D_convdiff_8x8_b2", _make_convdiff_2d(8, 8, 2.0, -1.5), 40),
    ]

    metrics = {}
    for name, (val, row, col, shape), max_expected_iters in problems:
        b = torch.randn(shape[0], dtype=torch.float64, generator=gen)
        A = SparseTensor(val, row, col, shape)
        A_dense = torch.zeros(shape, dtype=torch.float64)
        A_dense.index_put_((row, col), val, accumulate=True)
        x_dense = torch.linalg.solve(A_dense, b)
        x_sp, sp_iters, _ = pbicgstab_solve(
            val, row, col, shape, b,
            atol=1e-10, rtol=1e-10, maxiter=1000,
            preconditioner="none", warn=False,
        )

        D = DSparseTensor.partition(A, mesh, partition_method="simple")
        orig_mv = D._shard_matvec
        mv_count = [0]

        def counting_mv(x_ow, _orig=orig_mv, _cnt=mv_count):
            _cnt[0] += 1
            return _orig(x_ow)

        D._shard_matvec = counting_mv
        x_dist = D.solve(
            D.scatter(b),
            method="bicgstab",
            preconditioner="none",
            atol=1e-10,
            rtol=1e-10,
            maxiter=1000,
        ).full_tensor()
        # 1 initial matvec (r = b - A x0) + 2 matvecs per full iteration
        # (or 1 on a half-iteration early exit).
        dist_iters = (mv_count[0] - 1 + 1) // 2

        b_norm = float(b.norm().item())
        x_dense_norm = float(x_dense.norm().item())
        metrics[name] = {
            "dist_iters": dist_iters,
            "sp_iters": int(sp_iters),
            "max_expected_iters": max_expected_iters,
            "rel_res": float(((b - A_dense @ x_dist).norm() / b_norm).item()),
            "rel_err_dense": float(((x_dist - x_dense).norm() / x_dense_norm).item()),
            "rel_err_sp": float(((x_dist - x_sp).norm() / x_dense_norm).item()),
        }

    # Also verify polynomial preconditioner, whose M_apply(s) itself invokes
    # D._shard_matvec between v = D._shard_matvec(p_hat) and t = D._shard_matvec(s_hat).
    val, row, col, shape = _make_convdiff_1d(20, 5.0)
    b = torch.randn(shape[0], dtype=torch.float64, generator=torch.Generator().manual_seed(99))
    A = SparseTensor(val, row, col, shape)
    A_dense = torch.zeros(shape, dtype=torch.float64)
    A_dense.index_put_((row, col), val, accumulate=True)
    x_dense = torch.linalg.solve(A_dense, b)
    D_poly = DSparseTensor.partition(A, mesh, partition_method="simple")
    x_poly = D_poly.solve(
        D_poly.scatter(b),
        method="bicgstab",
        preconditioner="polynomial",
        atol=1e-10,
        rtol=1e-10,
        maxiter=100,
    ).full_tensor()
    metrics["1D_convdiff_n20_Pe5_poly"] = {
        "rel_res": float(((b - A_dense @ x_poly).norm() / b.norm()).item()),
        "rel_err_dense": float(((x_poly - x_dense).norm() / x_dense.norm()).item()),
    }

    return {"rank": rank, "metrics": metrics}


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_bicgstab_shard_no_buffer_aliasing_real_nonsymmetric(world_size):
    """Regression test: ``bicgstab_shard`` must not alias ``v`` into
    ``D._y_full_cache`` across ``M_apply(s)`` and ``t = D._shard_matvec(s_hat)``."""
    results = run_multiprocess(
        _bicgstab_aliasing_worker,
        world_size=world_size,
        timeout=120.0,
    )
    assert {r["rank"] for r in results} == set(range(world_size))

    failures = []
    for r in results:
        for name in ("1D_convdiff_n20_Pe5", "1D_convdiff_n64_Pe10", "2D_convdiff_8x8_b2"):
            m = r["metrics"][name]
            if not (m["rel_res"] < 1e-8):
                failures.append(
                    f"{name} (ws={world_size}, rank={r['rank']}): "
                    f"rel_res={m['rel_res']:.2e}"
                )
            if not (m["rel_err_dense"] < 1e-8):
                failures.append(
                    f"{name} (ws={world_size}, rank={r['rank']}): "
                    f"rel_err_dense={m['rel_err_dense']:.2e}"
                )
            if not (m["rel_err_sp"] < 1e-8):
                failures.append(
                    f"{name} (ws={world_size}, rank={r['rank']}): "
                    f"rel_err_sp={m['rel_err_sp']:.2e}"
                )
            # check_every=10 allows up to ~10 overshoot iterations over 1-proc BiCGStab
            if not (m["dist_iters"] <= m["max_expected_iters"]):
                failures.append(
                    f"{name} (ws={world_size}, rank={r['rank']}): "
                    f"dist_iters={m['dist_iters']} > {m['max_expected_iters']} "
                    f"(single-process BiCGStab took {m['sp_iters']} iters)"
                )
            if not (m["dist_iters"] <= m["sp_iters"] + 20):
                failures.append(
                    f"{name} (ws={world_size}, rank={r['rank']}): "
                    f"dist_iters={m['dist_iters']} far above sp_iters={m['sp_iters']}"
                )

        mp = r["metrics"]["1D_convdiff_n20_Pe5_poly"]
        if not (mp["rel_res"] < 1e-8):
            failures.append(
                f"poly (ws={world_size}, rank={r['rank']}): rel_res={mp['rel_res']:.2e}"
            )
        if not (mp["rel_err_dense"] < 1e-8):
            failures.append(
                f"poly (ws={world_size}, rank={r['rank']}): "
                f"rel_err_dense={mp['rel_err_dense']:.2e}"
            )

    assert not failures, "\n".join(failures)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="bicgstab")
    parser.add_argument("--bench",  default="convdiff_2d_64_peclet_10")
    args = parser.parse_args()
    test_shard_krylov_matches_scipy(args.method, args.bench)
    print(f"OK: shard-{args.method} matches scipy on {args.bench}")
