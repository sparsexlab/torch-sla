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
4. Loud errors (``ValueError``, ``RuntimeError``, ``NotImplementedError``)
   when mixing vectors from different partitions, mixing with non-scalar
   plain tensors/DTensors, or invoking operations that do not preserve
   the 1-D owned-node layout.
5. Regression coverage for keyword-argument forms (B1), central ``out=``
   rejection (B2), NaN/inf propagation in reductions (B3), autograd
   entry-by-entry parity on uneven/non-monotone shards including
   ``D @ x`` and ``requires_grad_`` (B4), cross-version PyTorch DTensor
   compatibility (B5), empty-global-vector ``norm`` semantics (B6), and
   deterministic partition-key identity without conditional collectives
   (B7).
"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _mp_helpers import run_multiprocess


def _init_mesh(device_type: str, world_size: int):
    try:
        from torch.distributed.device_mesh import init_device_mesh
    except ImportError:
        from torch.distributed._tensor.device_mesh import init_device_mesh
    return init_device_mesh(device_type, (world_size,))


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
    from torch_sla.distributed._owned_dtensor import Replicate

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
    from torch_sla import DSparseTensor, SparseTensor, solve, SolverConfig

    mesh = _init_mesh("cpu", world_size)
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
    from torch_sla import DSparseTensor, SparseTensor
    from torch_sla.partition import build_partition

    mesh = _init_mesh("cpu", world_size)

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
    from torch_sla import DSparseTensor, SparseTensor

    mesh = _init_mesh("cpu", world_size)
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
    from torch_sla import DSparseTensor, SparseTensor

    mesh = _init_mesh("cpu", world_size)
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
    from torch_sla import DSparseTensor, SparseTensor, solve
    from torch_sla.distributed._owned_dtensor import (
        DTensor,
        Partial,
        Replicate,
        Shard,
        _FROM_LOCAL_HAS_SHAPE,
    )
    from torch_sla.partition import build_partition

    mesh = _init_mesh("cpu", world_size)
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
    if _FROM_LOCAL_HAS_SHAPE:
        plain_dt = DTensor.from_local(
            torch.ones_like(b_simple.to_local()),
            mesh,
            [Shard(0)],
            run_check=False,
            shape=torch.Size((n,)),
            stride=(1,),
        )
    else:
        plain_dt = DTensor(
            torch.ones_like(b_simple.to_local()),
            mesh,
            (Shard(0),),
            shape=torch.Size((n,)),
            dtype=b_simple.dtype,
            requires_grad=False,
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
        ("detach_", lambda: b_simple.detach_()),
        ("bool_cast", lambda: bool(b_simple)),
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
        assert r["checked_unsupported"] == 30


# ---------------------------------------------------------------------------
# 6. Regression tests for review findings B1, B2, B3, B6, B7 & added ops
# ---------------------------------------------------------------------------


def _review_b1_b2_b3_b6_b7_worker(rank: int, world_size: int) -> dict:
    import math

    from torch_sla import DSparseTensor, SparseTensor
    from torch_sla.distributed._owned_dtensor import _OwnedShardDTensor
    from torch_sla.partition import build_partition

    mesh = _init_mesh("cpu", world_size)
    n = 11
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0)
    coords = _interleaved_coords(n)
    D = DSparseTensor.partition(A, mesh, partition_method="rcb", coords=coords)

    b = torch.arange(1, n + 1, dtype=torch.float64) - 5.5
    y = torch.arange(n, 0, -1, dtype=torch.float64) * 0.5 - 2.0
    b_dt = D.scatter(b)
    y_dt = D.scatter(y)
    zc = b + 1j * y
    zc_dt = b_dt + 1j * y_dt

    # --- B1: keyword arguments must match positional semantics ---
    assert torch.allclose(torch.min(b_dt, other=y_dt).full_tensor(), torch.minimum(b, y))
    assert torch.allclose(torch.max(b_dt, other=y_dt).full_tensor(), torch.maximum(b, y))
    assert torch.allclose(torch.min(input=b_dt, other=y_dt).full_tensor(), torch.minimum(b, y))
    assert torch.allclose(torch.max(input=b_dt, other=y_dt).full_tensor(), torch.maximum(b, y))
    assert torch.allclose(torch.min(b_dt, y_dt).full_tensor(), torch.minimum(b, y))
    assert torch.allclose(torch.max(b_dt, y_dt).full_tensor(), torch.maximum(b, y))
    assert abs(torch.sum(input=b_dt, dim=0).full_tensor().item() - b.sum().item()) < 1e-12
    assert (
        abs(torch.mean(input=b_dt, dtype=torch.float64).full_tensor().item() - b.mean().item())
        < 1e-12
    )
    assert abs(torch.norm(input=b_dt, p=1).full_tensor().item() - b.norm(p=1).item()) < 1e-12
    assert (
        abs(
            torch.linalg.vector_norm(x=b_dt, ord=float("inf")).full_tensor().item()
            - torch.linalg.vector_norm(b, ord=float("inf")).item()
        )
        < 1e-12
    )
    assert (
        abs(torch.dot(input=b_dt, tensor=y_dt).full_tensor().item() - torch.dot(b, y).item())
        < 1e-12
    )
    assert (
        abs(torch.inner(input=b_dt, other=y_dt).full_tensor().item() - torch.inner(b, y).item())
        < 1e-12
    )
    assert (
        abs(torch.vdot(input=zc_dt, other=zc_dt).full_tensor().item() - torch.vdot(zc, zc).item())
        < 1e-11
    )
    assert torch.allclose(
        torch.where(condition=b_dt > 0, input=b_dt, other=y_dt).full_tensor(),
        torch.where(b > 0, b, y),
    )
    assert torch.allclose(b_dt.add(other=y_dt, alpha=2.5).full_tensor(), b.add(y, alpha=2.5))
    assert torch.allclose(b_dt.clamp(min=-1.0, max=1.5).full_tensor(), b.clamp(min=-1.0, max=1.5))
    assert torch.allclose(b_dt.pow(exponent=2.0).full_tensor(), b.pow(2.0))

    # --- B2: out= rejected centrally without modifying the buffer ---
    buf_s = torch.tensor(-999.0, dtype=torch.float64)
    buf_b = torch.tensor(False)
    buf_i = torch.tensor(-999, dtype=torch.int64)
    buf_v = torch.full((n,), -999.0, dtype=torch.float64)
    out_calls = [
        lambda: torch.sum(b_dt, dim=0, out=buf_s),
        lambda: torch.nansum(b_dt, dim=0, out=buf_s),
        lambda: torch.mean(b_dt, dim=0, out=buf_s),
        lambda: torch.norm(b_dt, out=buf_s),
        lambda: torch.linalg.vector_norm(b_dt, out=buf_s),
        lambda: torch.amin(b_dt, dim=0, out=buf_s),
        lambda: torch.amax(b_dt, dim=0, out=buf_s),
        lambda: torch.min(b_dt, out=buf_s),
        lambda: torch.max(b_dt, out=buf_s),
        lambda: torch.prod(b_dt, dim=0, out=buf_s),
        lambda: torch.any(b_dt > 0, dim=0, out=buf_b),
        lambda: torch.all(b_dt > 0, dim=0, out=buf_b),
        lambda: torch.dot(b_dt, y_dt, out=buf_s),
        lambda: torch.add(b_dt, y_dt, out=buf_v),
        lambda: torch.min(b_dt, other=y_dt, out=buf_v),
    ]
    for fn in out_calls:
        with pytest.raises(NotImplementedError, match="out="):
            fn()
    assert buf_s.item() == -999.0
    assert buf_b.item() is False
    assert buf_i.item() == -999
    assert (buf_v == -999.0).all()

    # --- B3: NaN and inf propagation across ranks ---
    D_s = DSparseTensor.partition(A, mesh, partition_method="simple")
    # Put NaN on rank 0 (idx 1), rank 1 (idx 5), rank 2 (idx 9) separately
    for nan_idx in (1, 5, 9):
        v_nan = torch.arange(1, n + 1, dtype=torch.float64)
        v_nan[nan_idx] = float("nan")
        v_dt = D_s.scatter(v_nan)
        for name, val in [
            ("min", v_dt.min().full_tensor().item()),
            ("max", v_dt.max().full_tensor().item()),
            ("amin", v_dt.amin().full_tensor().item()),
            ("amax", v_dt.amax().full_tensor().item()),
            ("norm_inf", v_dt.norm(p=float("inf")).full_tensor().item()),
            ("norm_ninf", v_dt.norm(p=float("-inf")).full_tensor().item()),
            ("sum", v_dt.sum().full_tensor().item()),
            ("mean", v_dt.mean().full_tensor().item()),
            ("prod", (v_dt * 0.1).prod().full_tensor().item()),
            ("norm2", v_dt.norm().full_tensor().item()),
            ("norm1", v_dt.norm(p=1).full_tensor().item()),
            ("dot", torch.dot(v_dt, D_s.scatter(y)).full_tensor().item()),
        ]:
            assert math.isnan(val), f"nan_idx={nan_idx} {name}: expected NaN, got {val}"
        # nansum ignores NaN
        assert abs(torch.nansum(v_dt).full_tensor().item() - torch.nansum(v_nan).item()) < 1e-12
        # allclose equal_nan=True vs False
        assert torch.allclose(v_dt, v_dt.clone(), equal_nan=True) is True
        assert torch.allclose(v_dt, v_dt.clone(), equal_nan=False) is False

    # +/-inf propagation
    v_inf = torch.arange(1, n + 1, dtype=torch.float64)
    v_inf[5] = float("inf")
    v_inf[9] = float("-inf")
    v_inf_dt = D_s.scatter(v_inf)
    assert (
        math.isinf(v_inf_dt.max().full_tensor().item()) and v_inf_dt.max().full_tensor().item() > 0
    )
    assert (
        math.isinf(v_inf_dt.min().full_tensor().item()) and v_inf_dt.min().full_tensor().item() < 0
    )
    assert math.isinf(v_inf_dt.norm(p=float("inf")).full_tensor().item())
    assert abs(v_inf_dt.norm(p=float("-inf")).full_tensor().item() - 1.0) < 1e-12

    # --- B6: empty global vector (n_global == 0) ---
    empty_local = torch.empty(0, dtype=torch.float64)
    empty_owned = torch.empty(0, dtype=torch.int64)
    empty_dt = _OwnedShardDTensor._wrap(empty_local, mesh, empty_owned, 0)
    assert tuple(empty_dt.shape) == (0,)
    for bad_p in (float("inf"), float("-inf"), -2.0):
        with pytest.raises(RuntimeError):
            _ = empty_dt.norm(p=bad_p)
    for ok_p in (0.0, 1.0, 2.0):
        assert empty_dt.norm(p=ok_p).full_tensor().item() == 0.0
    for fn in (empty_dt.min, empty_dt.max, empty_dt.amin, empty_dt.amax):
        with pytest.raises(RuntimeError):
            _ = fn()
    assert empty_dt.sum().full_tensor().item() == 0.0
    assert math.isnan(empty_dt.mean().full_tensor().item())

    # --- B7: rank-asymmetric owned_nodes object identity must not deadlock ---
    owned = D_s.spec.placement.partition.owned_nodes
    owned_b = owned.clone() if rank == 1 else owned
    loc = torch.arange(1, owned.numel() + 1, dtype=torch.float64)
    dt1 = _OwnedShardDTensor._wrap(loc, mesh, owned, n)
    dt2 = _OwnedShardDTensor._wrap(loc * 2.0, mesh, owned_b, n)
    # Without B7 fix, rank 0/2 skip collective while rank 1 enters MIN -> deadlock!
    s_asym = (dt1 + dt2).sum().full_tensor().item()
    assert abs(s_asym - 3.0 * dt1.sum().full_tensor().item()) < 1e-12

    # --- Notes 3 & 5: int16/short, real/imag funcs, type_as, new ops, uint8 any/all ---
    b_int = torch.arange(1, n + 1, dtype=torch.int16)
    bi_dt = D.scatter(b_int)
    assert bi_dt.dtype == torch.int16
    assert torch.equal(bi_dt.full_tensor(), b_int)
    assert torch.equal(b_dt.short().full_tensor(), b.short())
    assert bi_dt.min().full_tensor().item() == 1
    assert bi_dt.max().full_tensor().item() == n
    assert bi_dt.sum().full_tensor().item() == int(b_int.sum().item())
    assert bi_dt.sum(dtype=torch.int16).full_tensor().item() == int(
        b_int.sum(dtype=torch.int16).item()
    )

    assert torch.allclose(torch.real(zc_dt).full_tensor(), torch.real(zc))
    assert torch.allclose(torch.imag(zc_dt).full_tensor(), torch.imag(zc))
    assert b_dt.type_as(b_dt.float()).dtype == torch.float32
    assert torch.allclose(b_dt.type_as(b_dt.float()).full_tensor(), b.float())
    # Keyword form type_as(other=...)
    assert b_dt.type_as(other=b_dt.float()).dtype == torch.float32
    assert torch.allclose(b_dt.type_as(other=b_dt.float()).full_tensor(), b.float())
    assert torch.allclose(b_dt.t().full_tensor(), b.t())
    assert torch.count_nonzero(b_dt > 0).full_tensor().item() == int(
        torch.count_nonzero(b > 0).item()
    )
    u8_dt = (b_dt > 0).to(torch.uint8)
    assert u8_dt.any().dtype == torch.uint8 and u8_dt.any().full_tensor().item() == 1
    assert u8_dt.all().dtype == torch.uint8 and u8_dt.all().full_tensor().item() == 0

    # Single-pass compute_part_key_from_ids matches compute_part_key_collective
    # identically across monotone (simple), non-monotone (rcb), empty-shard, and n=0.
    from torch_sla.distributed._owned_dtensor import (
        compute_part_key_collective,
        compute_part_key_from_ids,
    )
    from torch_sla.partition import resolve_partition_ids

    for pm, pm_coords in [("simple", None), ("rcb", coords), ("hilbert", coords)]:
        pids_check = resolve_partition_ids(
            A.row_indices, A.col_indices, n, world_size, method=pm, coords=pm_coords
        )
        part_check = build_partition(A.row_indices, A.col_indices, n, pids_check, rank)
        k_ids = compute_part_key_from_ids(pids_check, world_size)
        k_col = compute_part_key_collective(part_check.owned_nodes, mesh)
        assert k_ids == k_col, f"part_key mismatch for {pm}"

    # Empty local shard [5, 4, 0] and empty global n=0 part_key parity
    pids_empty_rank = torch.tensor([0] * 5 + [1] * 4, dtype=torch.int64)
    owned_er = (pids_empty_rank == rank).nonzero().squeeze(-1)
    assert compute_part_key_from_ids(pids_empty_rank, world_size) == compute_part_key_collective(
        owned_er, mesh
    )
    assert compute_part_key_from_ids(
        torch.empty(0, dtype=torch.int64), world_size
    ) == compute_part_key_collective(torch.empty(0, dtype=torch.int64), mesh)

    # __torch_dispatch__ device guard for aten.zeros_like(..., device="meta")
    with pytest.raises(NotImplementedError, match="moved owned-shard"):
        with torch._C.DisableTorchFunctionSubclass():
            _ = torch.ops.aten.zeros_like.default(b_dt, device=torch.device("meta"))

    # Newly added in-place ops
    ip_dt = b_dt.clone()
    ip_ref = b.clone()
    for op_name in ("square_", "floor_", "ceil_", "round_", "trunc_", "frac_", "sign_"):
        d_tmp = b_dt.clone()
        r_tmp = b.clone()
        getattr(d_tmp, op_name)()
        getattr(r_tmp, op_name)()
        assert torch.allclose(d_tmp.full_tensor(), r_tmp, atol=1e-12), f"failed {op_name}"
    ip_dt.square_()
    ip_ref.square_()
    assert torch.allclose(ip_dt.full_tensor(), ip_ref, atol=1e-12)

    return {"rank": rank, "ok": True}


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
def test_regression_b1_b2_b3_b6_b7_and_new_ops():
    results = run_multiprocess(_review_b1_b2_b3_b6_b7_worker, world_size=3, timeout=120.0)
    assert len(results) == 3
    assert all(r["ok"] for r in results)


# ---------------------------------------------------------------------------
# 7. Regression test for B4: autograd entry-by-entry parity
# ---------------------------------------------------------------------------


def _review_b4_autograd_worker(rank: int, world_size: int, method: str) -> dict:
    from torch_sla import DSparseTensor, SparseTensor

    mesh = _init_mesh("cpu", world_size)
    n = 11
    # Non-symmetric matrix so halo reverse-exchange is exercised properly.
    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(4.0)
        if i + 1 < n:
            rows.append(i)
            cols.append(i + 1)
            vals.append(-1.25)
        if i - 1 >= 0:
            rows.append(i)
            cols.append(i - 1)
            vals.append(-0.75)
    row_t = torch.tensor(rows, dtype=torch.int64)
    col_t = torch.tensor(cols, dtype=torch.int64)
    val_t = torch.tensor(vals, dtype=torch.float64)
    A = SparseTensor(val_t, row_t, col_t, (n, n))
    coords = _interleaved_coords(n) if method != "simple" else None
    D = DSparseTensor.partition(A, mesh, partition_method=method, coords=coords)
    A_dense = A.to_dense()

    torch.manual_seed(123)
    b0 = torch.randn(n, dtype=torch.float64)
    y0 = torch.randn(n, dtype=torch.float64)
    w0 = torch.randn(n, dtype=torch.float64)

    def _gather_grad(local_b_grad: torch.Tensor) -> torch.Tensor:
        # Each rank differentiates the global scalar wrt its owned entries of b,
        # so summing rank-local grads reconstructs the full gradient.
        g = local_b_grad.clone()
        dist.all_reduce(g, op=dist.ReduceOp.SUM)
        return g

    # 1. Exact reviewer reproducer: (D.scatter(b) * 2.0).sum().full_tensor().backward()
    b_dist = b0.clone().requires_grad_(True)
    loss_d = (D.scatter(b_dist) * 2.0).sum().full_tensor()
    loss_d.backward()
    assert b_dist.grad is not None
    b_ref = b0.clone().requires_grad_(True)
    (b_ref * 2.0).sum().backward()
    assert torch.allclose(_gather_grad(b_dist.grad), b_ref.grad, atol=1e-12)

    # 2. Elementwise chain + mean + norm(2) + norm(1) + dot + full_tensor()
    b_dist = b0.clone().requires_grad_(True)
    y_dist = y0.clone().requires_grad_(True)
    b_dt = D.scatter(b_dist)
    y_dt = D.scatter(y_dist)
    z_dt = 2.0 * b_dt - y_dt + (b_dt * b_dt + 1.0).sqrt()
    loss_d = (
        z_dt.mean().full_tensor()
        + z_dt.norm().full_tensor()
        + z_dt.norm(p=1).full_tensor()
        + torch.dot(z_dt, y_dt).full_tensor()
        + (z_dt.full_tensor() * w0).sum()
    )
    loss_d.backward()

    b_ref = b0.clone().requires_grad_(True)
    y_ref = y0.clone().requires_grad_(True)
    z_ref = 2.0 * b_ref - y_ref + (b_ref * b_ref + 1.0).sqrt()
    loss_r = (
        z_ref.mean() + z_ref.norm() + z_ref.norm(p=1) + torch.dot(z_ref, y_ref) + (z_ref * w0).sum()
    )
    loss_r.backward()
    assert torch.allclose(_gather_grad(b_dist.grad), b_ref.grad, atol=1e-11)
    assert torch.allclose(_gather_grad(y_dist.grad), y_ref.grad, atol=1e-11)

    # 3. Extremum (min / max / norm(inf)) with cross-rank ties
    b_tie = torch.tensor(
        [1.0, 5.0, -3.0, 2.0, 5.0, -3.0, 0.5, 4.0, -3.0, 5.0, 1.5], dtype=torch.float64
    )
    for fn_d, fn_r in [
        (lambda x: x.max().full_tensor(), lambda x: x.max()),
        (lambda x: x.min().full_tensor(), lambda x: x.min()),
        (lambda x: x.norm(p=float("inf")).full_tensor(), lambda x: x.norm(p=float("inf"))),
    ]:
        bd = b_tie.clone().requires_grad_(True)
        fn_d(D.scatter(bd)).backward()
        br = b_tie.clone().requires_grad_(True)
        fn_r(br).backward()
        assert torch.allclose(_gather_grad(bd.grad), br.grad, atol=1e-12)

    # 4. Product (including a zero entry on one rank)
    b_prod = torch.arange(1, n + 1, dtype=torch.float64) * 0.25
    b_prod[5] = 0.0
    bd = b_prod.clone().requires_grad_(True)
    D.scatter(bd).prod().full_tensor().backward()
    br = b_prod.clone().requires_grad_(True)
    br.prod().backward()
    assert torch.allclose(_gather_grad(bd.grad), br.grad, atol=1e-11)

    # 5. Distributed matvec D @ x_dt: gradients wrt BOTH x AND D.values
    val_leaf = val_t.clone().requires_grad_(True)
    D_grad = DSparseTensor.partition(
        SparseTensor(val_leaf, row_t, col_t, (n, n)),
        mesh,
        partition_method=method,
        coords=coords,
    )
    x_dist = b0.clone().requires_grad_(True)
    r_dt = D_grad @ D_grad.scatter(x_dist)
    loss_mv = (r_dt.full_tensor() * w0).sum()
    loss_mv.backward()

    x_ref = b0.clone().requires_grad_(True)
    loss_mv_ref = ((A_dense @ x_ref) * w0).sum()
    loss_mv_ref.backward()
    assert torch.allclose(_gather_grad(x_dist.grad), x_ref.grad, atol=1e-11)
    # Check global val_leaf.grad against reference: d(w^T A x)/d(A_ij) = w_i * x_j
    assert val_leaf.grad is not None
    expected_val_grad = w0[row_t] * b0[col_t]
    assert torch.allclose(_gather_grad(val_leaf.grad), expected_val_grad, atol=1e-11)

    # 6. requires_grad_ on a leaf owned-shard DTensor (including grad accumulation)
    v_leaf = D.scatter(b0.clone()).requires_grad_(True)
    assert v_leaf.requires_grad is True
    (v_leaf * 3.0).sum().full_tensor().backward()
    (v_leaf * 2.0).sum().full_tensor().backward()
    assert v_leaf.grad is not None
    assert torch.allclose(v_leaf.grad.full_tensor(), torch.full((n,), 5.0, dtype=torch.float64))

    # 7. In-place op with requires_grad=True fails loudly (no silent grad loss),
    # including when target does not require grad but the RHS operand does.
    b_rg = D.scatter(b0.clone().requires_grad_(True))
    with pytest.raises(RuntimeError, match="In-place"):
        b_rg += 1.0
    c_no_grad = torch.zeros_like(b_rg.detach())
    with pytest.raises(RuntimeError, match="In-place"):
        c_no_grad += b_rg
    with pytest.raises(RuntimeError, match="In-place"):
        c_no_grad += b_rg.sum()

    # 8. R1: Replicated 0-D scalar (Replicate, Partial; left/right,
    # ternary, keyword, and 1-step CG) combined with owned-shard vector;
    # F1: plain 0-D torch.Tensor with requires_grad=True raises RuntimeError.
    from torch_sla.distributed._owned_dtensor import DTensor, Partial, Replicate

    def _gather_cgrad(g: torch.Tensor) -> torch.Tensor:
        out = g.clone()
        if out.is_complex():
            dist.all_reduce(torch.view_as_real(out), op=dist.ReduceOp.SUM)
        else:
            dist.all_reduce(out, op=dist.ReduceOp.SUM)
        return out

    def _check_r1_r2_on_partition(Dp, A_dp, n_p: int, check_empty_pnorms: bool = False) -> None:
        torch.manual_seed(321)
        bp = torch.randn(n_p, dtype=torch.float64)
        yp = torch.randn(n_p, dtype=torch.float64)
        wp = torch.randn(n_p, dtype=torch.float64)

        # R1 expressions: x/norm, x-mean, x*sum, sum*x, keyword forms, ternary where/lerp
        r1_cases = [
            ("x/norm", lambda x, y: x / x.norm(), lambda x, y: x / x.norm()),
            ("x-mean", lambda x, y: x - x.mean(), lambda x, y: x - x.mean()),
            ("x*sum", lambda x, y: x * x.sum(), lambda x, y: x * x.sum()),
            ("sum*x", lambda x, y: x.sum() * x, lambda x, y: x.sum() * x),
            ("kw_mul", lambda x, y: x.mul(other=x.sum()), lambda x, y: x.mul(other=x.sum())),
            (
                "kw_add",
                lambda x, y: torch.add(input=x, other=x.mean()),
                lambda x, y: torch.add(input=x, other=x.mean()),
            ),
            (
                "where_scalar",
                lambda x, y: torch.where(x > 0, x, x.mean()),
                lambda x, y: torch.where(x > 0, x, x.mean()),
            ),
            (
                "lerp_scalar",
                lambda x, y: torch.lerp(x, y, x.mean().sigmoid()),
                lambda x, y: torch.lerp(x, y, x.mean().sigmoid()),
            ),
        ]
        for cname, fn_d, fn_r in r1_cases:
            bd = bp.clone().requires_grad_(True)
            yd = yp.clone().requires_grad_(True)
            (fn_d(Dp.scatter(bd), Dp.scatter(yd)).full_tensor() * wp).sum().backward()
            br = bp.clone().requires_grad_(True)
            yr = yp.clone().requires_grad_(True)
            (fn_r(br, yr) * wp).sum().backward()
            assert torch.allclose(
                _gather_cgrad(bd.grad), br.grad, atol=1e-10
            ), f"R1 {cname} failed on method={method}"

        # R1: Explicitly wrapped replicated 0-D leaf parameter `DTensor.from_local(lam, mesh, [Replicate()])`
        for swapped in (False, True):
            lam_d = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
            lam_dt = DTensor.from_local(lam_d, mesh, [Replicate()], run_check=False)
            bd = bp.clone().requires_grad_(True)
            xd = Dp.scatter(bd)
            expr_d = (xd * lam_dt) if swapped else (lam_dt * xd)
            (expr_d.full_tensor() * wp).sum().backward()
            lam_r = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
            br = bp.clone().requires_grad_(True)
            ((br * lam_r if swapped else lam_r * br) * wp).sum().backward()
            assert torch.allclose(lam_d.grad, lam_r.grad, atol=1e-11)
            assert torch.allclose(_gather_cgrad(bd.grad), br.grad, atol=1e-11)

        # F1: Plain 0-D torch.Tensor with requires_grad=True raises RuntimeError on distributed mesh
        bd_f1 = bp.clone().requires_grad_(True)
        x_f1 = Dp.scatter(bd_f1)
        with pytest.raises(RuntimeError, match="plain 0-D torch.Tensor"):
            _ = x_f1 / x_f1.norm().full_tensor()
        with pytest.raises(RuntimeError, match="plain 0-D torch.Tensor"):
            _ = x_f1.to_local().sum() * x_f1
        lam_plain = torch.tensor(float(rank + 1), dtype=torch.float64, requires_grad=True)
        with pytest.raises(RuntimeError, match="plain 0-D torch.Tensor"):
            _ = lam_plain * x_f1
        with pytest.raises(RuntimeError, match="plain 0-D torch.Tensor"):
            _ = x_f1 * lam_plain
        # Plain 0-D with requires_grad=False or under torch.no_grad() remains allowed
        lam_ng = torch.tensor(2.5, dtype=torch.float64, requires_grad=False)
        assert torch.allclose((lam_ng * x_f1).full_tensor(), 2.5 * bp, atol=1e-11)
        with torch.no_grad():
            assert torch.allclose(
                (lam_plain * x_f1.detach()).to_local(),
                float(rank + 1) * x_f1.detach().to_local(),
                atol=1e-11,
            )

        # R1: Partial("sum") 0-D DTensor combined with owned-shard vector (left & right)
        for swapped in (False, True):
            bd = bp.clone().requires_grad_(True)
            xd = Dp.scatter(bd)
            s_part = DTensor.from_local(xd.to_local().sum(), mesh, [Partial()], run_check=False)
            prod_d = (s_part * xd) if swapped else (xd * s_part)
            (prod_d.full_tensor() * wp).sum().backward()
            br = bp.clone().requires_grad_(True)
            ((br.sum() * br if swapped else br * br.sum()) * wp).sum().backward()
            assert torch.allclose(_gather_cgrad(bd.grad), br.grad, atol=1e-10)

        # R1: 1-step hand-written CG loss `(r1 * r1).sum()`
        bd = bp.clone().requires_grad_(True)
        r0 = Dp.scatter(bd)
        Ap = Dp @ r0
        alpha = torch.dot(r0, r0) / torch.dot(r0, Ap)
        r1 = r0 - alpha * Ap
        (r1 * r1).sum().full_tensor().backward()

        br = bp.clone().requires_grad_(True)
        Apr = A_dp @ br
        alpha_r = torch.dot(br, br) / torch.dot(br, Apr)
        r1_r = br - alpha_r * Apr
        (r1_r * r1_r).sum().backward()
        assert torch.allclose(_gather_cgrad(bd.grad), br.grad, atol=1e-10)

        # R2: Complex norm(p=+-inf) backward (with cross-rank ties + zero for -inf)
        z0 = bp + 1j * yp
        z_tie = z0.clone()
        z_tie[1] = 3.0 + 4.0j
        z_tie[n_p - 2] = -3.0 - 4.0j
        z_zero = z0.clone()
        z_zero[0] = 0.0 + 0.0j
        for z_case in (z0, z_tie, z_zero):
            for p_inf in (float("inf"), float("-inf")):
                zd = z_case.clone().requires_grad_(True)
                Dp.scatter(zd).norm(p=p_inf).full_tensor().backward()
                zr = z_case.clone().requires_grad_(True)
                zr.norm(p=p_inf).backward()
                assert torch.allclose(_gather_cgrad(zd.grad), zr.grad, atol=1e-10)

        # R3: Empty local shard backward for finite p not in {0, 1, 2} (real & complex)
        if check_empty_pnorms:
            b_pos = torch.arange(1, n_p + 1, dtype=torch.float64) * 0.4 + 0.5
            z_pos = b_pos + 1j * (torch.arange(n_p, 0, -1, dtype=torch.float64) * 0.2 + 0.3)
            for p_fin in (3.0, 0.5, -2.0):
                bd = b_pos.clone().requires_grad_(True)
                Dp.scatter(bd).norm(p=p_fin).full_tensor().backward()
                br = b_pos.clone().requires_grad_(True)
                br.norm(p=p_fin).backward()
                assert torch.allclose(_gather_cgrad(bd.grad), br.grad, atol=1e-10)

                zd = z_pos.clone().requires_grad_(True)
                Dp.scatter(zd).norm(p=p_fin).full_tensor().backward()
                zr = z_pos.clone().requires_grad_(True)
                zr.norm(p=p_fin).backward()
                assert torch.allclose(_gather_cgrad(zd.grad), zr.grad, atol=1e-10)

    _check_r1_r2_on_partition(D, A_dense, n, check_empty_pnorms=False)

    # Also test R1, R2, R3 on an empty-local-shard partition [5, 4, 0] (run once on method=='simple')
    if method == "simple":
        from torch_sla.partition import build_partition

        n_e = 9
        A_e = SparseTensor.tridiagonal(n_e, diag=4.0, off_diag=-1.0)
        pids_e = torch.tensor([0] * 5 + [1] * 4, dtype=torch.int64)
        part_e = build_partition(A_e.row_indices, A_e.col_indices, n_e, pids_e, rank)
        D_e = DSparseTensor.from_sparse_local(
            A_e.extract_partition(part_e), mesh, part_e, global_shape=(n_e, n_e)
        )
        _check_r1_r2_on_partition(D_e, A_e.to_dense(), n_e, check_empty_pnorms=True)

    return {"rank": rank, "ok": True}


@pytest.mark.parametrize("method", ["simple", "rcb"])
@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
def test_regression_b4_autograd_uneven_and_nonmonotone(method: str):
    results = run_multiprocess(
        _review_b4_autograd_worker, world_size=3, args=(method,), timeout=120.0
    )
    assert len(results) == 3
    assert all(r["ok"] for r in results)


# ---------------------------------------------------------------------------
# 8. Regression test for R4: mesh=None must never enter a collective
# ---------------------------------------------------------------------------


def _review_r4_mesh_none_worker(rank: int, world_size: int, tmp_dir: str) -> dict:
    from torch_sla import DSparseTensor, SparseTensor
    from torch_sla.partition import build_partition

    mesh = _init_mesh("cpu", world_size)
    n = 10
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0)
    D = DSparseTensor.partition(A, mesh, partition_method="simple")
    has_safetensors = True
    try:
        import safetensors  # noqa: F401
    except ImportError:
        has_safetensors = False

    if has_safetensors:
        D.save(tmp_dir)
    dist.barrier()

    # Only rank 0 performs mesh=None load, from_sparse_local, and full_tensor.
    # If mesh=None entered a collective on the default process group, this
    # would deadlock until timeout.
    if rank == 0:
        if has_safetensors:
            D_loaded = DSparseTensor.load(tmp_dir, mesh=None, target_world_size=1, device="cpu")
            assert D_loaded.shape == (n, n)
            assert D_loaded.full_tensor().shape == (n, n)
        pids_one = torch.zeros(n, dtype=torch.int64)
        part_one = build_partition(A.row_indices, A.col_indices, n, pids_one, 0)
        D_local = DSparseTensor.from_sparse_local(
            A.extract_partition(part_one), mesh=None, partition=part_one, global_shape=(n, n)
        )
        assert D_local.shape == (n, n)
        assert D_local.full_tensor().shape == (n, n)

    dist.barrier()
    return {"rank": rank, "ok": True}


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
def test_regression_r4_mesh_none_no_collective_deadlock(tmp_path):
    results = run_multiprocess(
        _review_r4_mesh_none_worker,
        world_size=2,
        args=(str(tmp_path),),
        timeout=30.0,
    )
    assert len(results) == 2
    assert all(r["ok"] for r in results)


# ---------------------------------------------------------------------------
# 9. Regression test for F1: asymmetric plain 0-D requires_grad fails fast
#    (never hangs), while single-process (world_size=1) allows plain 0-D
# ---------------------------------------------------------------------------


def _review_f1_asym_worker(rank: int, world_size: int) -> dict:
    from torch_sla import DSparseTensor, SparseTensor

    mesh = _init_mesh("cpu", world_size)
    n = 10
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0)
    D = DSparseTensor.partition(A, mesh, partition_method="simple")
    b0 = torch.arange(1, n + 1, dtype=torch.float64)
    lam = torch.tensor(2.5, dtype=torch.float64, requires_grad=(rank == 0))
    loss = (lam * D.scatter(b0)).sum().full_tensor()
    if loss.requires_grad:
        loss.backward()
    return {"rank": rank}


def _review_f1_single_proc_worker(rank: int, world_size: int) -> dict:
    from torch_sla import DSparseTensor, SparseTensor

    mesh = _init_mesh("cpu", world_size)
    n = 10
    A = SparseTensor.tridiagonal(n, diag=4.0, off_diag=-1.0)
    D = DSparseTensor.partition(A, mesh, partition_method="simple")
    torch.manual_seed(0)
    b0 = torch.randn(n, dtype=torch.float64)
    w0 = torch.randn(n, dtype=torch.float64)
    lam = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    bd = b0.clone().requires_grad_(True)
    ((lam * D.scatter(bd)).full_tensor() * w0).sum().backward()

    lam_r = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    br = b0.clone().requires_grad_(True)
    ((lam_r * br) * w0).sum().backward()
    assert torch.allclose(lam.grad, lam_r.grad, atol=1e-12)
    assert torch.allclose(bd.grad, br.grad, atol=1e-12)
    return {"rank": rank, "ok": True}


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
def test_regression_f1_plain_scalar_asymmetric_no_hang_and_single_proc():
    # On world_size=2 with requires_grad=(rank==0), rank 0 must fail loudly
    # in forward with RuntimeError and the harness must tear down quickly
    # (AssertionError with RuntimeError, NOT TimeoutError).
    with pytest.raises(AssertionError, match="plain 0-D torch.Tensor"):
        run_multiprocess(_review_f1_asym_worker, world_size=2, timeout=15.0)

    # On a single-process mesh (world_size=1, consistent with R4), there is no
    # placement ambiguity so plain 0-D requires_grad=True scalars succeed.
    res = run_multiprocess(_review_f1_single_proc_worker, world_size=1, timeout=30.0)
    assert len(res) == 1 and res[0]["ok"]


def test_regression_b5_dtensor_version_compat():
    from torch_sla.distributed._owned_dtensor import (
        DTENSOR_AVAILABLE,
        DTensor,
        Partial,
        Replicate,
        Shard,
    )

    assert DTENSOR_AVAILABLE is True
    assert DTensor is not None
    assert Shard is not None
    assert Replicate is not None
    assert Partial is not None


if __name__ == "__main__":
    pytest.main([__file__, "-xvs"])
