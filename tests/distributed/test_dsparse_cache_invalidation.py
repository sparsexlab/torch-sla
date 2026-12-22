"""Tests for DSparseTensor per-instance cache invalidation.

Verifies that ``invalidate_precond_cache(D)`` clears every per-instance cache
on ``DSparseTensor``:
* ``_local_csr_cache`` (``shard_matvec``)
* ``_local_csrT_cache`` (``shard_rmatvec``)
* ``_owned_block_cache`` (``block_jacobi``, ``ssor``, ``polynomial``)
* ``_amg_hierarchy_cache`` (``amg`` / ``pyamg`` when PyAMG is installed)
* ``_full_tensor_cache`` (``is_symmetric``, ``is_hermitian``,
  ``is_positive_definite``, ``det``)
* ``_global_nnz_cache`` (``global_nnz``)
* Both single-process and 2-rank multi-process (gloo) end-to-end solves after
  in-place, ``.data``, and NumPy-buffer edits to ``D._local_tensor.values``.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _mp_helpers import run_multiprocess

from torch_sla import DSparseTensor, SparseTensor
from torch_sla.backends import is_pyamg_available
from torch_sla.distributed.core import DSparseSpec, VertexShard
from torch_sla.distributed.matvec import shard_matvec, shard_rmatvec
from torch_sla.distributed.solve import invalidate_precond_cache, make_preconditioner
from torch_sla.partition import Partition


def _make_single_rank_dsparse(n: int = 8, numpy_backed: bool = False):
    i = torch.arange(n, dtype=torch.int64)
    val0 = torch.cat([
        torch.full((n,), 4.0, dtype=torch.float64),
        torch.full((n - 1,), -1.0, dtype=torch.float64),
        torch.full((n - 1,), -1.0, dtype=torch.float64),
    ])
    row = torch.cat([i, i[:-1], i[1:]])
    col = torch.cat([i, i[1:], i[:-1]])
    if numpy_backed:
        arr = val0.numpy().copy()
        val = torch.from_numpy(arr)
    else:
        val = val0.clone()
        arr = None

    part = Partition(
        partition_id=0,
        local_nodes=torch.arange(n, dtype=torch.long),
        owned_nodes=torch.arange(n, dtype=torch.long),
        halo_nodes=torch.empty(0, dtype=torch.long),
        neighbor_partitions=[],
        send_indices={},
        recv_indices={},
        global_to_local=torch.arange(n, dtype=torch.long),
        local_to_global=torch.arange(n, dtype=torch.long),
    )
    D = DSparseTensor.__new__(DSparseTensor)
    D._shape = (n, n)
    D._device = torch.device("cpu")
    D._spec = DSparseSpec(placement=VertexShard(partition=part), mesh=None, global_shape=(n, n))
    D._local_tensor = SparseTensor(val, row, col, (n, n))
    D._halo_send_buffers = {}
    D._halo_recv_buffers = {}
    return D, arr


@pytest.mark.parametrize("edit_kind", ["inplace", "dot_data", "numpy"])
def test_invalidate_precond_cache_clears_all_local_and_global_caches(edit_kind):
    n = 8
    D, arr = _make_single_rank_dsparse(n=n, numpy_backed=(edit_kind == "numpy"))
    x = torch.linspace(1.0, 2.0, n, dtype=torch.float64)

    # Populate every per-instance cache on D.
    y_before = shard_matvec(D, x).clone()
    yt_before = shard_rmatvec(D, x).clone()
    _ = make_preconditioner(D, "block_jacobi")(x)
    if is_pyamg_available():
        _ = make_preconditioner(D, "amg")(x)
    assert D.is_symmetric() is True
    assert D.is_positive_definite() is True
    assert D.global_nnz() == 3 * n - 2
    assert D._local_csr_cache is not None
    assert D._local_csrT_cache is not None
    assert D._owned_block_cache is not None
    assert D._full_tensor_cache is not None
    assert D._global_nnz_cache is not None

    # Mutate local values (breaks symmetry too).
    if edit_kind == "inplace":
        D._local_tensor.values[0] = 40.0
        D._local_tensor.values[n] = 15.0
    elif edit_kind == "dot_data":
        D._local_tensor.values.data[0] = 40.0
        D._local_tensor.values.data[n] = 15.0
    else:
        arr[0] = 40.0
        arr[n] = 15.0

    invalidate_precond_cache(D)

    assert D._local_csr_cache is None
    assert D._local_csrT_cache is None
    assert D._owned_block_cache is None
    assert D._amg_hierarchy_cache is None
    assert D._amgx_solver_cache is None
    assert D._amgx_solver_handle is None
    assert D._full_tensor_cache is None
    assert D._global_nnz_cache is None

    # Recomputed results match the updated matrix exactly.
    A_dense = D._local_tensor.to_dense()
    y_after = shard_matvec(D, x)
    yt_after = shard_rmatvec(D, x)
    assert not torch.allclose(y_after, y_before)
    assert not torch.allclose(yt_after, yt_before)
    assert torch.allclose(y_after, A_dense @ x, atol=1e-12, rtol=1e-12)
    assert torch.allclose(yt_after, A_dense.T @ x, atol=1e-12, rtol=1e-12)

    z_bj = make_preconditioner(D, "block_jacobi")(x)
    assert torch.allclose(z_bj, torch.linalg.solve(A_dense, x), atol=1e-10, rtol=1e-10)
    assert D.is_symmetric() is False


def test_single_rank_krylov_solve_after_invalidate_precond_cache(monkeypatch):
    """End-to-end cg_shard / bicgstab_shard solve after in-place value edits
    and ``invalidate_precond_cache(D)`` (runs without spawning a process group)."""
    from torch_sla.distributed.solve import bicgstab_shard, cg_shard

    n = 8
    D, _ = _make_single_rank_dsparse(n=n)
    monkeypatch.setattr(D, "_shard_dot", lambda a, b: torch.dot(a, b))
    monkeypatch.setattr(D, "_shard_norm", lambda a: a.norm())
    b = torch.linspace(1.0, 2.0, n, dtype=torch.float64)

    # Warm _local_csr_cache and _owned_block_cache with an initial PCG solve.
    M1 = make_preconditioner(D, "block_jacobi")
    x1 = cg_shard(D, b, M_apply=M1, atol=1e-12, rtol=1e-12, maxiter=200, verbose=False)
    ref1 = torch.linalg.solve(D._local_tensor.to_dense(), b)
    assert torch.allclose(x1, ref1, atol=1e-9, rtol=1e-9)

    # Mutate values in place (breaks symmetry too) and invalidate.
    D._local_tensor.values[0] = 25.0
    D._local_tensor.values[n] = 3.0
    invalidate_precond_cache(D)

    M2 = make_preconditioner(D, "block_jacobi")
    x2 = bicgstab_shard(D, b, M_apply=M2, atol=1e-12, rtol=1e-12, maxiter=200, verbose=False)
    ref2 = torch.linalg.solve(D._local_tensor.to_dense(), b)
    assert torch.allclose(x2, ref2, atol=1e-9, rtol=1e-9)


def _mp_worker(rank: int, world_size: int) -> dict:
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (world_size,))
    n = 16
    i = torch.arange(n, dtype=torch.int64)
    val = torch.cat([
        torch.full((n,), 4.0, dtype=torch.float64),
        torch.full((n - 1,), -1.0, dtype=torch.float64),
        torch.full((n - 1,), -1.0, dtype=torch.float64),
    ])
    row = torch.cat([i, i[:-1], i[1:]])
    col = torch.cat([i, i[1:], i[:-1]])
    A = SparseTensor(val, row, col, (n, n))
    D = DSparseTensor.partition(A, mesh, partition_method="simple")

    b_global = torch.linspace(1.0, 2.0, n, dtype=torch.float64)
    b_dt = D.scatter(b_global)

    # Warm CSR, preconditioner, and global-view caches.
    x1 = D.solve(b_dt, method="cg", preconditioner="block_jacobi",
                 atol=1e-10, rtol=1e-10, maxiter=200).full_tensor()
    ref1 = torch.linalg.solve(A.to_dense(), b_global)
    assert torch.allclose(x1, ref1, atol=1e-8, rtol=1e-8)
    assert D.is_symmetric() is True
    assert D._local_csr_cache is not None
    assert D._owned_block_cache is not None
    assert D._full_tensor_cache is not None

    # Edit values in place on every rank (scale entire matrix by 3).
    D._local_tensor.values.mul_(3.0)
    invalidate_precond_cache(D)
    assert D._local_csr_cache is None
    assert D._local_csrT_cache is None
    assert D._owned_block_cache is None
    assert D._full_tensor_cache is None
    assert D._global_nnz_cache is None

    x2 = D.solve(b_dt, method="cg", preconditioner="block_jacobi",
                 atol=1e-10, rtol=1e-10, maxiter=200).full_tensor()
    ref2 = ref1 / 3.0
    assert torch.allclose(x2, ref2, atol=1e-8, rtol=1e-8)

    # Also check matvec and full_tensor after invalidation.
    y2 = (D @ D.scatter(b_global)).full_tensor()
    A3_dense = 3.0 * A.to_dense()
    assert torch.allclose(y2, A3_dense @ b_global, atol=1e-10, rtol=1e-10)
    full_after = D._global_view().to_dense()
    assert torch.allclose(full_after, A3_dense, atol=1e-12, rtol=1e-12)

    return {
        "rank": rank,
        "solve_err": float((x2 - ref2).abs().max().item()),
        "matvec_err": float((y2 - A3_dense @ b_global).abs().max().item()),
        "global_view_err": float((full_after - A3_dense).abs().max().item()),
    }


@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_multiprocess_invalidate_precond_cache_refreshes_solve_and_views():
    world_size = 2
    results = run_multiprocess(_mp_worker, world_size=world_size, timeout=120.0)
    assert {r["rank"] for r in results} == set(range(world_size))
    for r in results:
        assert r["solve_err"] < 1e-8, r
        assert r["matvec_err"] < 1e-10, r
        assert r["global_view_err"] < 1e-12, r
