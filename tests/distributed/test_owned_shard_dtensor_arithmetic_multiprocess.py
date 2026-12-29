#!/usr/bin/env python
"""Regression & contract tests for ``_OwnedShardDTensor`` arithmetic,
reductions, uneven shards, non-monotone partitions, and loud-error guards.

Covers the defects previously present on ``_OwnedShardDTensor``:

1. Uneven shards (``n % world_size != 0``, plus heavily unbalanced and
   empty local shards): ``.shape`` must equal ``(n_global,)`` on every
   rank, and arithmetic followed by ``.full_tensor()`` must reconstruct
   the exact global vector in global node order without aborting in Gloo
   or NCCL.
2. Non-monotone partitions (``rcb``, ``hilbert``, and ``metis`` when
   ``pymetis`` is installed), with both equal and unequal shard sizes:
   arithmetic followed by ``.full_tensor()`` must match the single-process
   reference **entry by entry in global node order** on every rank (never
   norm-only, which cannot detect permutations).
3. Exact scalar reductions (``sum``, ``mean``, ``norm``, ``dot``,
   ``vdot``, ``min``, ``max``, ``prod``, ``any``, ``all``, ``equal``,
   ``allclose``) on irregular/uneven/non-monotone partitions.
4. Loud errors (``ValueError``, ``TypeError``, ``NotImplementedError``)
   when mixing vectors from different partitions, mixing with non-scalar
   plain tensors/DTensors, or invoking operations that do not preserve
   the 1-D owned-node layout.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _mp_helpers import run_multiprocess


def _is_nonmonotone_across_ranks(owned: torch.Tensor, world_size: int) -> bool:
    """Return True iff rank-order concatenation of ``owned`` differs from
    ``0..N-1`` (i.e. global ownership is not rank-monotone)."""
    local_len = torch.tensor([int(owned.numel())], dtype=torch.int64)
    all_lens = [torch.zeros(1, dtype=torch.int64) for _ in range(world_size)]
    dist.all_gather(all_lens, local_len)
    lens = [int(t.item()) for t in all_lens]
    max_n = max(lens)
    pad = torch.full((max_n,), -1, dtype=torch.int64)
    pad[: owned.numel()] = owned.cpu().to(torch.int64)
    gathered = [torch.zeros_like(pad) for _ in range(world_size)]
    dist.all_gather(gathered, pad)
    concat = torch.cat([g[:l] for g, l in zip(gathered, lens)])
    expected = torch.arange(concat.numel(), dtype=torch.int64)
    return not bool(torch.equal(concat, expected))


def _interleaved_coords(n: int) -> torch.Tensor:
    """2-D coordinates that force genuinely non-monotone ``rcb`` and
    ``hilbert`` partitions on a 1-D tridiagonal graph."""
    idx = torch.arange(n, dtype=torch.float64)
    # Interleave x across 5 stripes and reverse y on odd nodes so neither
    # RCB nor Hilbert aligns with node index order.
    x = (idx % 5) * 10.0 + ((idx * 7) % 11) * 0.1
    y = torch.where((torch.arange(n) % 2) == 0, idx, (n - 1 - idx))
    return torch.stack([x, y], dim=1)


def _check_entrywise_ops(D, A, b_global: torch.Tensor, y_global: torch.Tensor) -> dict:
    """Exercise arithmetic, unary, in-place, complex, scalar reductions,
    and redistribute on ``D``, asserting entry-by-entry equality against
    the single-process reference on this rank."""
    from torch.distributed.tensor.placement_types import Replicate

    n = int(A.shape[0])
    b_dt = D.scatter(b_global)
    y_dt = D.scatter(y_global)
    Ab_dt = D @ b_dt

    # Reference values computed in single process
    A_dense = A.to_dense()
    Ab_ref = A_dense @ b_global

    # Compute distributed residual and check entry-by-entry FIRST so a
    # regression to plain DTensor fails directly on SIGABRT (uneven shards)
    # or on entrywise permutation error (non-monotone even shards).
    r_dt = b_dt - Ab_dt
    r_full = r_dt.full_tensor()
    r_ref = b_global - Ab_ref
    assert tuple(r_full.shape) == (n,), f"sub_matvec: got shape {tuple(r_full.shape)} != ({n},)"
    r_err = float((r_full - r_ref).abs().max().item())
    assert r_err < 1e-11, f"sub_matvec: max entrywise err = {r_err:.3e}"

    # Shape / metadata invariants on every rank
    assert tuple(b_dt.shape) == (n,), f"b_dt.shape={tuple(b_dt.shape)} != ({n},)"
    assert len(b_dt) == n
    assert b_dt.numel() == n
    assert tuple(Ab_dt.shape) == (n,)
    assert tuple(r_dt.shape) == (n,)
    assert type(r_dt).__name__ == "_OwnedShardDTensor"

    checks = {
        "scatter": (b_dt.full_tensor(), b_global),
        "matvec": (Ab_dt.full_tensor(), Ab_ref),
        "sub_matvec": (r_full, r_ref),
        "add_vec": ((b_dt + y_dt).full_tensor(), b_global + y_global),
        "mul_vec": ((b_dt * y_dt).full_tensor(), b_global * y_global),
        "div_vec": ((b_dt / (y_dt.abs() + 1.0)).full_tensor(), b_global / (y_global.abs() + 1.0)),
        "rmul_scalar": ((2.5 * b_dt).full_tensor(), 2.5 * b_global),
        "mul_scalar": ((b_dt * -3.0).full_tensor(), b_global * -3.0),
        "add_scalar": ((b_dt + 1.25).full_tensor(), b_global + 1.25),
        "rsub_scalar": ((1.0 - b_dt).full_tensor(), 1.0 - b_global),
        "rdiv_scalar": ((2.0 / (b_dt.abs() + 1.0)).full_tensor(), 2.0 / (b_global.abs() + 1.0)),
        "neg": ((-b_dt).full_tensor(), -b_global),
        "abs": (b_dt.abs().full_tensor(), b_global.abs()),
        "pow2": ((b_dt**2).full_tensor(), b_global**2),
        "sqrt": ((b_dt.abs() + 1.0).sqrt().full_tensor(), (b_global.abs() + 1.0).sqrt()),
        "exp": ((b_dt * 0.1).exp().full_tensor(), (b_global * 0.1).exp()),
        "clamp": (b_dt.clamp(min=-0.5, max=0.5).full_tensor(), b_global.clamp(min=-0.5, max=0.5)),
        "where": (
            torch.where(b_dt > 0.0, b_dt, y_dt).full_tensor(),
            torch.where(b_global > 0.0, b_global, y_global),
        ),
        "clone": (b_dt.clone().full_tensor(), b_global),
        "detach": (b_dt.detach().full_tensor(), b_global),
        "to_f32": (b_dt.to(torch.float32).full_tensor().double(), b_global.float().double()),
        "zeros_like": (torch.zeros_like(b_dt).full_tensor(), torch.zeros_like(b_global)),
        "ones_like": (torch.ones_like(b_dt).full_tensor(), torch.ones_like(b_global)),
        "scalar_tensor_mul": (
            (torch.tensor(3.0, dtype=b_global.dtype) * b_dt).full_tensor(),
            3.0 * b_global,
        ),
        "div_by_norm": ((b_dt / b_dt.norm()).full_tensor(), b_global / b_global.norm()),
        "sub_mean": ((b_dt - b_dt.mean()).full_tensor(), b_global - b_global.mean()),
        "redistribute_rep": (b_dt.redistribute(placements=[Replicate()]).to_local(), b_global),
        "sub_redistribute_rep": (
            r_dt.redistribute(placements=[Replicate()]).to_local(),
            b_global - Ab_ref,
        ),
    }

    # Bool comparison full_tensor
    gt_full = (b_dt > y_dt).full_tensor()
    assert gt_full.dtype == torch.bool
    assert torch.equal(gt_full, b_global > y_global)

    # In-place variants preserve subclass, shape, and global values
    c_dt = b_dt.clone()
    c_ref = b_global.clone()
    c_dt += y_dt
    c_ref += y_global
    c_dt -= 0.5
    c_ref -= 0.5
    c_dt *= 2.0
    c_ref *= 2.0
    c_dt /= 4.0
    c_ref /= 4.0
    c_dt.add_(y_dt, alpha=-0.25)
    c_ref.add_(y_global, alpha=-0.25)
    c_dt.neg_()
    c_ref.neg_()
    assert type(c_dt).__name__ == "_OwnedShardDTensor"
    assert tuple(c_dt.shape) == (n,)
    checks["inplace_chain"] = (c_dt.full_tensor(), c_ref)

    c_dt.fill_(7.0)
    checks["fill_"] = (c_dt.full_tensor(), torch.full_like(b_global, 7.0))
    c_dt.zero_()
    checks["zero_"] = (c_dt.full_tensor(), torch.zeros_like(b_global))
    c_dt.copy_(y_dt)
    checks["copy_"] = (c_dt.full_tensor(), y_global)

    # Complex arithmetic, .conj(), .real, .imag, torch.vdot
    zc_global = b_global + 1j * y_global
    zc_dt = b_dt + 1j * y_dt
    assert type(zc_dt).__name__ == "_OwnedShardDTensor"
    assert tuple(zc_dt.shape) == (n,)
    checks["complex_lincomb"] = (zc_dt.full_tensor(), zc_global)
    checks["complex_conj"] = (zc_dt.conj().full_tensor(), zc_global.conj())
    checks["complex_real"] = (zc_dt.real.full_tensor(), zc_global.real)
    checks["complex_imag"] = (zc_dt.imag.full_tensor(), zc_global.imag)
    checks["complex_abs"] = (zc_dt.abs().full_tensor(), zc_global.abs())

    max_errs = {}
    for name, (got, ref) in checks.items():
        assert tuple(got.shape) == (n,), f"{name}: got shape {tuple(got.shape)} != ({n},)"
        err = float((got - ref).abs().max().item())
        max_errs[name] = err
        assert err < 1e-11, f"{name}: max entrywise err = {err:.3e}"

    # Scalar reductions (exact for uneven & non-monotone shards)
    scalar_checks = {
        "sum": (b_dt.sum().full_tensor(), b_global.sum()),
        "mean": (b_dt.mean().full_tensor(), b_global.mean()),
        "norm2": (b_dt.norm().full_tensor(), b_global.norm()),
        "norm1": (b_dt.norm(p=1).full_tensor(), b_global.norm(p=1)),
        "norm_inf": (b_dt.norm(p=float("inf")).full_tensor(), b_global.norm(p=float("inf"))),
        "norm_neg_inf": (b_dt.norm(p=float("-inf")).full_tensor(), b_global.norm(p=float("-inf"))),
        "norm0": (b_dt.norm(p=0).full_tensor(), b_global.norm(p=0)),
        "r_norm": (r_dt.norm().full_tensor(), (b_global - Ab_ref).norm()),
        "dot": (torch.dot(b_dt, y_dt).full_tensor(), torch.dot(b_global, y_global)),
        "matmul_dot": ((b_dt @ y_dt).full_tensor(), torch.dot(b_global, y_global)),
        "vdot": (torch.vdot(zc_dt, zc_dt).full_tensor(), torch.vdot(zc_global, zc_global)),
        "min": (b_dt.min().full_tensor(), b_global.min()),
        "max": (b_dt.max().full_tensor(), b_global.max()),
        "amin": (b_dt.amin().full_tensor(), b_global.amin()),
        "amax": (b_dt.amax().full_tensor(), b_global.amax()),
        "prod": ((b_dt * 0.01 + 1.0).prod().full_tensor(), (b_global * 0.01 + 1.0).prod()),
        "complex_sum": (zc_dt.sum().full_tensor(), zc_global.sum()),
        "complex_mean": (zc_dt.mean().full_tensor(), zc_global.mean()),
        "complex_norm": (zc_dt.norm().full_tensor(), zc_global.norm()),
    }
    for name, (got, ref) in scalar_checks.items():
        assert got.ndim == 0, f"{name}: expected 0-D scalar, got shape {tuple(got.shape)}"
        err = float((got - ref).abs().item())
        scale = max(1.0, float(ref.abs().item()))
        assert err <= 1e-11 * scale, f"{name}: err={err:.3e} (got={got}, ref={ref})"

    # Boolean reductions & comparisons
    assert bool((b_dt > 0).any().full_tensor().item()) == bool((b_global > 0).any().item())
    assert bool((b_dt > -1e9).all().full_tensor().item()) == bool((b_global > -1e9).all().item())
    assert bool((b_dt > 1e9).any().full_tensor().item()) is False
    assert bool(b_dt.isfinite().all().full_tensor().item()) is True
    assert bool(torch.equal(b_dt, b_dt.clone())) is True
    assert bool(torch.equal(b_dt, b_dt + 1.0)) is False
    assert bool(torch.allclose(b_dt, b_dt + 1e-12, atol=1e-8)) is True

    return {
        "max_err": max(max_errs.values()),
        "local_len": int(b_dt.to_local().numel()),
        "shape": tuple(b_dt.shape),
    }


# ---------------------------------------------------------------------------
# 1. Uneven shards: world_size=3 (n=256) and world_size=5 (n=257)
# ---------------------------------------------------------------------------


def _uneven_worker(rank: int, world_size: int, n: int) -> dict:
    from torch.distributed.device_mesh import init_device_mesh
    from torch_sla import DSparseTensor, SparseTensor, solve, SolverConfig

    mesh = init_device_mesh("cpu", (world_size,))
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0)
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    torch.manual_seed(42)
    b_global = torch.randn(n, dtype=torch.float64)
    y_global = torch.randn(n, dtype=torch.float64)

    info = _check_entrywise_ops(D, A, b_global, y_global)

    # Also test full solve -> residual (b_dt - D @ x_dt).full_tensor() entrywise
    b_dt = D.scatter(b_global)
    with SolverConfig(method="cg", preconditioner="jacobi", atol=1e-12, rtol=1e-12, maxiter=2000):
        x_dt = solve(D, b_dt)
    assert tuple(x_dt.shape) == (n,)
    x_full = x_dt.full_tensor()
    r_dt = b_dt - (D @ x_dt)
    assert tuple(r_dt.shape) == (n,)
    r_full = r_dt.full_tensor()
    r_ref = b_global - (A.to_dense() @ x_full)
    solve_r_entry_err = float((r_full - r_ref).abs().max().item())
    assert solve_r_entry_err < 1e-11, f"solve residual entrywise err={solve_r_entry_err:.3e}"
    assert float(r_full.norm().item() / b_global.norm().item()) < 1e-9

    info["rank"] = rank
    info["solve_r_entry_err"] = solve_r_entry_err
    return info


@pytest.mark.parametrize("world_size,n", [(3, 256), (5, 257)])
@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
def test_uneven_shards_arithmetic_and_shape(world_size: int, n: int):
    results = run_multiprocess(_uneven_worker, world_size=world_size, args=(n,), timeout=120.0)
    local_lens = [r["local_len"] for r in results]
    assert len(set(local_lens)) > 1, f"Expected uneven local lengths, got {local_lens}"
    assert sum(local_lens) == n
    for r in results:
        assert r["shape"] == (n,)
        assert r["max_err"] < 1e-11
        assert r["solve_r_entry_err"] < 1e-11


# ---------------------------------------------------------------------------
# 2. Heavily unbalanced shards (e.g. [1, 1, 23]) + empty local shard ([2, 1, 0])
# ---------------------------------------------------------------------------


def _unbalanced_and_empty_worker(rank: int, world_size: int) -> dict:
    from torch.distributed.device_mesh import init_device_mesh
    from torch_sla import DSparseTensor, SparseTensor
    from torch_sla.partition import build_partition

    mesh = init_device_mesh("cpu", (world_size,))

    # Case A: heavily unbalanced non-chunk sizes [1, 1, 23] (n=25, ws=3),
    # also non-monotone: rank 0 owns [12], rank 1 owns [5], rank 2 owns the rest.
    n = 25
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0)
    part_ids = torch.full((n,), 2, dtype=torch.int64)
    part_ids[12] = 0
    part_ids[5] = 1
    part = build_partition(A.row_indices, A.col_indices, n, part_ids, rank)
    local_st = A.extract_partition(part)
    D = DSparseTensor.from_sparse_local(local_st, mesh, part, global_shape=(n, n))

    torch.manual_seed(7)
    b_global = torch.randn(n, dtype=torch.float64)
    # Give the tiny ranks huge values to prove mean() is NOT an unweighted
    # average of per-rank means (plain DTensor.mean() gets this wrong).
    b_global[12] = 100.0
    b_global[5] = 200.0
    y_global = torch.randn(n, dtype=torch.float64)

    info = _check_entrywise_ops(D, A, b_global, y_global)

    # Case B: empty local shard on rank 2 -> sizes [2, 1, 0] (n=3, ws=3)
    n_small = 3
    A_s = SparseTensor.tridiagonal(n_small, diag=4.0, off_diag=-1.0)
    part_ids_s = torch.tensor([0, 1, 0], dtype=torch.int64)
    part_s = build_partition(A_s.row_indices, A_s.col_indices, n_small, part_ids_s, rank)
    D_s = DSparseTensor.from_sparse_local(
        A_s.extract_partition(part_s), mesh, part_s, global_shape=(n_small, n_small)
    )
    bs = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float64)
    ys = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    bs_dt = D_s.scatter(bs)
    ys_dt = D_s.scatter(ys)
    assert tuple(bs_dt.shape) == (n_small,)
    assert torch.allclose((bs_dt - ys_dt).full_tensor(), bs - ys, atol=1e-12)
    assert torch.allclose((bs_dt - D_s @ bs_dt).full_tensor(), bs - A_s.to_dense() @ bs, atol=1e-12)
    assert abs(bs_dt.sum().full_tensor().item() - bs.sum().item()) < 1e-12
    assert abs(bs_dt.mean().full_tensor().item() - bs.mean().item()) < 1e-12
    assert abs(bs_dt.norm().full_tensor().item() - bs.norm().item()) < 1e-12
    assert (
        abs(bs_dt.norm(p=float("inf")).full_tensor().item() - bs.norm(p=float("inf")).item())
        < 1e-12
    )
    assert abs(bs_dt.min().full_tensor().item() - bs.min().item()) < 1e-12
    assert abs(bs_dt.max().full_tensor().item() - bs.max().item()) < 1e-12
    assert abs(torch.dot(bs_dt, ys_dt).full_tensor().item() - torch.dot(bs, ys).item()) < 1e-12
    assert bool((bs_dt > 15.0).any().full_tensor().item()) is True
    assert bool((bs_dt > 5.0).all().full_tensor().item()) is True

    info["rank"] = rank
    info["empty_rank_local_len"] = int(bs_dt.to_local().numel())
    return info


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
def test_heavily_unbalanced_and_empty_shard():
    results = run_multiprocess(_unbalanced_and_empty_worker, world_size=3, timeout=120.0)
    by_rank = {r["rank"]: r for r in results}
    assert [by_rank[i]["local_len"] for i in range(3)] == [1, 1, 23]
    assert [by_rank[i]["empty_rank_local_len"] for i in range(3)] == [2, 1, 0]
    for r in results:
        assert r["shape"] == (25,)
        assert r["max_err"] < 1e-11


# ---------------------------------------------------------------------------
# 3. Non-monotone partitions: rcb and hilbert (equal AND unequal shards)
# ---------------------------------------------------------------------------


def _nonmonotone_worker(rank: int, world_size: int, method: str, n: int) -> dict:
    from torch.distributed.device_mesh import init_device_mesh
    from torch_sla import DSparseTensor, SparseTensor

    mesh = init_device_mesh("cpu", (world_size,))
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0)
    coords = _interleaved_coords(n)
    D = DSparseTensor.partition(A, mesh, partition_method=method, coords=coords)

    owned = D.spec.placement.partition.owned_nodes
    nonmono = _is_nonmonotone_across_ranks(owned, world_size)

    # Use strictly distinct global entries so ANY permutation causes O(1) error.
    b_global = torch.arange(1, n + 1, dtype=torch.float64) * 0.5
    y_global = torch.arange(n, 0, -1, dtype=torch.float64) * 0.25 + 1.0

    info = _check_entrywise_ops(D, A, b_global, y_global)
    info["rank"] = rank
    info["nonmono"] = nonmono
    return info


@pytest.mark.parametrize(
    "method,world_size,n,expect_uneven",
    [
        ("rcb", 2, 20, False),
        ("rcb", 3, 25, True),
        ("hilbert", 2, 20, False),
        ("hilbert", 3, 25, True),
    ],
)
@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
def test_nonmonotone_partitions_entrywise(
    method: str, world_size: int, n: int, expect_uneven: bool
):
    results = run_multiprocess(
        _nonmonotone_worker,
        world_size=world_size,
        args=(method, n),
        timeout=120.0,
    )
    local_lens = [r["local_len"] for r in results]
    assert sum(local_lens) == n
    if expect_uneven:
        assert (
            len(set(local_lens)) > 1
        ), f"Expected uneven shards for {method} n={n}, got {local_lens}"
    else:
        assert (
            len(set(local_lens)) == 1
        ), f"Expected equal shards for {method} n={n}, got {local_lens}"
    assert all(r["nonmono"] for r in results), f"{method} partition was rank-monotone!"
    for r in results:
        assert r["shape"] == (n,)
        assert r["max_err"] < 1e-11


# ---------------------------------------------------------------------------
# 4. METIS partition (skipped cleanly when pymetis is not installed)
# ---------------------------------------------------------------------------


def _metis_worker(rank: int, world_size: int, n: int) -> dict:
    from torch.distributed.device_mesh import init_device_mesh
    from torch_sla import DSparseTensor, SparseTensor

    mesh = init_device_mesh("cpu", (world_size,))
    # 2-D grid graph so METIS has a real graph to partition non-monotonely
    m = 5
    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(5.0)
        for j in (i - 1, i + 1, i - m, i + m):
            if 0 <= j < n and j != i:
                rows.append(i)
                cols.append(j)
                vals.append(-1.0)
    A = SparseTensor(
        torch.tensor(vals, dtype=torch.float64),
        torch.tensor(rows, dtype=torch.int64),
        torch.tensor(cols, dtype=torch.int64),
        (n, n),
    )
    D = DSparseTensor.partition(A, mesh, partition_method="metis")
    b_global = torch.arange(1, n + 1, dtype=torch.float64)
    y_global = torch.arange(n, 0, -1, dtype=torch.float64)
    info = _check_entrywise_ops(D, A, b_global, y_global)
    info["rank"] = rank
    return info


@pytest.mark.parametrize("world_size,n", [(2, 20), (3, 25)])
@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
def test_metis_partition_entrywise(world_size: int, n: int):
    pytest.importorskip("pymetis")
    results = run_multiprocess(_metis_worker, world_size=world_size, args=(n,), timeout=120.0)
    for r in results:
        assert r["shape"] == (n,)
        assert r["max_err"] < 1e-11


# ---------------------------------------------------------------------------
# 5. Loud errors: mismatched partitions, mixed tensor types, invalid ops
# ---------------------------------------------------------------------------


def _loud_errors_worker(rank: int, world_size: int) -> dict:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.placement_types import Partial, Replicate, Shard
    from torch_sla import DSparseTensor, SparseTensor, solve
    from torch_sla.partition import build_partition

    mesh = init_device_mesh("cpu", (world_size,))
    n = 25
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0)
    coords = _interleaved_coords(n)

    D_simple = DSparseTensor.partition(A, mesh, partition_method="simple")
    D_rcb = DSparseTensor.partition(A, mesh, partition_method="rcb", coords=coords)

    b_global = torch.arange(1, n + 1, dtype=torch.float64)
    b_simple = D_simple.scatter(b_global)
    b_rcb = D_rcb.scatter(b_global)

    # Separately constructed DSparseTensor with IDENTICAL partition must succeed.
    D_simple2 = DSparseTensor.partition(A, mesh, partition_method="simple")
    b_simple2 = D_simple2.scatter(b_global)
    assert torch.allclose((b_simple + b_simple2).full_tensor(), 2.0 * b_global, atol=1e-12)

    # Mixing different partitions (simple vs rcb) -> ValueError on every rank
    with pytest.raises(ValueError, match="different partitions"):
        _ = b_simple + b_rcb
    with pytest.raises(ValueError, match="different partitions"):
        _ = b_simple - b_rcb
    with pytest.raises(ValueError, match="different partitions"):
        _ = torch.dot(b_simple, b_rcb)
    with pytest.raises(ValueError, match="different partitions"):
        _ = D_simple @ b_rcb
    with pytest.raises(ValueError, match="different partitions"):
        _ = solve(D_simple, b_rcb)

    # In-place op with mismatched partition must raise BEFORE mutating target
    before = b_simple.to_local().clone()
    with pytest.raises(ValueError, match="different partitions"):
        b_simple += b_rcb
    assert torch.equal(b_simple.to_local(), before)
    with pytest.raises(ValueError, match="different partitions"):
        b_simple.copy_(b_rcb)
    assert torch.equal(b_simple.to_local(), before)

    # Partitions that AGREE on rank 0 but DIFFER on ranks 1 & 2 must still
    # raise ValueError on ALL ranks (including rank 0!).
    # n=25, ws=3: rank 0 owns 0..8 in both; rank 1 & 2 swap nodes 9 and 17.
    ids_a = torch.tensor([0] * 9 + [1] * 8 + [2] * 8, dtype=torch.int64)
    ids_b = ids_a.clone()
    ids_b[9] = 2
    ids_b[17] = 1
    part_a = build_partition(A.row_indices, A.col_indices, n, ids_a, rank)
    part_b = build_partition(A.row_indices, A.col_indices, n, ids_b, rank)
    D_a = DSparseTensor.from_sparse_local(
        A.extract_partition(part_a), mesh, part_a, global_shape=(n, n)
    )
    D_b = DSparseTensor.from_sparse_local(
        A.extract_partition(part_b), mesh, part_b, global_shape=(n, n)
    )
    va = D_a.scatter(b_global)
    vb = D_b.scatter(b_global)
    with pytest.raises(ValueError, match="different partitions"):
        _ = va + vb
    with pytest.raises(ValueError, match="different partitions"):
        _ = D_a @ vb

    # Different global sizes -> ValueError
    A2 = SparseTensor.tridiagonal(17, diag=4.0, off_diag=-1.0)
    D2 = DSparseTensor.partition(A2, mesh, partition_method="simple")
    b2 = D2.scatter(torch.ones(17, dtype=torch.float64))
    with pytest.raises(ValueError, match="different global shapes"):
        _ = b_simple + b2

    # Mixing with non-scalar plain torch.Tensor -> RuntimeError
    with pytest.raises(RuntimeError, match="plain 1-D torch.Tensor"):
        _ = b_simple + torch.ones(n, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="plain 1-D torch.Tensor"):
        _ = b_simple + torch.ones_like(b_simple.to_local())

    # Mixing with non-scalar plain DTensor -> RuntimeError
    plain_dt = DTensor.from_local(
        torch.ones_like(b_simple.to_local()),
        mesh,
        [Shard(0)],
        shape=torch.Size((n,)),
        stride=(1,),
    )
    with pytest.raises(RuntimeError, match="plain 1-D DTensor"):
        _ = b_simple + plain_dt

    # Unsupported ops that break 1-D owned-shard layout -> NotImplementedError
    unsupported_calls = [
        ("reshape", lambda: b_simple.reshape(5, 5)),
        ("view", lambda: b_simple.view(5, 5)),
        ("unsqueeze", lambda: b_simple.unsqueeze(0)),
        ("index_int", lambda: b_simple[0]),
        ("slice", lambda: b_simple[:5]),
        ("bool_mask_index", lambda: b_simple[b_simple > 5.0]),
        ("cat", lambda: torch.cat([b_simple, b_simple])),
        ("stack", lambda: torch.stack([b_simple, b_simple])),
        ("flip", lambda: b_simple.flip(0)),
        ("roll", lambda: b_simple.roll(1)),
        ("sort", lambda: b_simple.sort()),
        ("argsort", lambda: b_simple.argsort()),
        ("cumsum", lambda: b_simple.cumsum(0)),
        ("diff", lambda: torch.diff(b_simple)),
        ("argmax", lambda: b_simple.argmax()),
        ("argmin", lambda: b_simple.argmin()),
        ("min_dim", lambda: b_simple.min(dim=0)),
        ("max_dim", lambda: b_simple.max(dim=0)),
        ("sum_keepdim", lambda: b_simple.sum(dim=0, keepdim=True)),
        ("mean_keepdim", lambda: b_simple.mean(dim=0, keepdim=True)),
        ("norm_keepdim", lambda: b_simple.norm(dim=0, keepdim=True)),
        ("var", lambda: b_simple.var()),
        ("std", lambda: b_simple.std()),
        ("topk", lambda: b_simple.topk(3)),
        ("outer", lambda: torch.outer(b_simple, b_simple)),
        ("nonzero", lambda: torch.nonzero(b_simple)),
        ("redistribute_partial", lambda: b_simple.redistribute(placements=[Partial()])),
        (
            "redistribute_async",
            lambda: b_simple.redistribute(placements=[Replicate()], async_op=True),
        ),
    ]
    for name, fn in unsupported_calls:
        with pytest.raises(NotImplementedError, match="not supported"):
            fn()

    # Cross-dtype .imag on real tensor raises RuntimeError like torch.Tensor
    with pytest.raises(RuntimeError, match="non-complex"):
        _ = b_simple.imag

    # Invalid scatter shape raises ValueError
    with pytest.raises(ValueError, match="1-D tensor"):
        D_simple.scatter(torch.ones(n, 2, dtype=torch.float64))

    return {"rank": rank, "checked_unsupported": len(unsupported_calls)}


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
def test_loud_errors_on_invalid_ops_and_mismatched_partitions():
    results = run_multiprocess(_loud_errors_worker, world_size=3, timeout=120.0)
    assert len(results) == 3
    for r in results:
        assert r["checked_unsupported"] == 28


if __name__ == "__main__":
    pytest.main([__file__, "-xvs"])
