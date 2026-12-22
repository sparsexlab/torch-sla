#!/usr/bin/env python
"""Distributed Hutchinson log-det -- no full_tensor() gather in the
inner loop, only ``_shard_matvec`` + a single ``all_gather`` per probe.
"""
from __future__ import annotations

import math
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _logdet_worker(rank: int, world: int, port: int, q: mp.Queue):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        from torch_sla import SparseTensor, DetConfig
        from torch_sla.datasets import Synthetic

        bench = Synthetic["poisson_2d_16"]
        A = SparseTensor(bench.val, bench.row, bench.col, bench.shape)
        D = A.partition_for_rank(rank=rank, world_size=world)

        with DetConfig(method="hutchinson", num_probes=40, lanczos_iter=40):
            ld = float(D.logdet())

        # Single-process reference
        with DetConfig(method="hutchinson", num_probes=40, lanczos_iter=40):
            ld_ref = float(A.logdet())
        q.put({"rank": rank, "ld": ld, "ld_ref": ld_ref})
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(),
                    reason="torch.distributed not available")
def test_dsparse_logdet_hutchinson_2procs():
    world_size = 2
    port = 29730
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs = [ctx.Process(target=_logdet_worker,
                         args=(rank, world_size, port, q))
             for rank in range(world_size)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)

    results = []
    while not q.empty():
        results.append(q.get())
    assert len(results) == world_size

    # All ranks should converge to the same estimate (same seed).
    # Hutchinson noise: expect ~few % spread across probes; we use 40 so
    # rel-err vs the single-process estimate should be small.
    for r in results:
        rel = abs(r["ld"] - r["ld_ref"]) / max(1e-12, abs(r["ld_ref"]))
        assert rel < 0.10, (
            f"rank {r['rank']}: D.logdet={r['ld']:.4f} ref={r['ld_ref']:.4f} "
            f"rel={rel:.2%}"
        )

    print(f"\n[OK] distributed Hutchinson logdet on 2 procs:")
    for r in sorted(results, key=lambda x: x["rank"]):
        print(f"  rank {r['rank']}: D.logdet={r['ld']:.4f} ref={r['ld_ref']:.4f}")


def test_sparse_tensor_logdet_modes():
    """Smoke test the dispatcher modes on a single-process SPD matrix."""
    from torch_sla import SparseTensor, DetConfig

    A = SparseTensor.tridiagonal(64, 4.0, -1.0)
    ld_ref = math.log(abs(float(A.det())))

    with DetConfig(method="hutchinson", num_probes=80, lanczos_iter=40):
        ld_h = float(A.logdet())
    with DetConfig(method="lu"):
        ld_lu = float(A.logdet())

    assert abs(ld_lu - ld_ref) < 1e-9
    assert abs(ld_h - ld_ref) / abs(ld_ref) < 0.05


def test_det_block_per_block():
    """``A.det()`` on a block-sparse SparseTensor returns one scalar
    per stored block. Pattern unchanged, ``block_shape`` collapsed."""
    from torch_sla import SparseTensor

    nnz, K = 3, 3
    torch.manual_seed(0)
    block_vals = torch.randn(nnz, K, K, dtype=torch.float64) + 5 * torch.eye(K)
    row = torch.tensor([0, 0, 1])
    col = torch.tensor([0, 1, 1])
    A = SparseTensor(block_vals, row, col, shape=(2, 2, K, K), sparse_dim=(0, 1))
    assert A.block_shape == (K, K)

    D = A.det()
    assert D.shape == (2, 2)
    assert D.sparse_shape == (2, 2)
    assert D.block_shape == ()
    assert D.values.shape == (nnz,)

    ref = torch.stack([torch.linalg.det(b) for b in block_vals])
    assert torch.allclose(D.values, ref)


def test_det_block_batched():
    """Batched block-sparse: ``[B, M_blk, N_blk, K, K]`` -> det values
    have shape ``[B, nnz]``."""
    from torch_sla import SparseTensor

    nnz, K, B = 3, 3, 2
    torch.manual_seed(1)
    block_vals = torch.randn(B, nnz, K, K, dtype=torch.float64) + 5 * torch.eye(K)
    row = torch.tensor([0, 0, 1])
    col = torch.tensor([0, 1, 1])
    A = SparseTensor(block_vals, row, col,
                     shape=(B, 2, 2, K, K), sparse_dim=(1, 2))
    D = A.det()
    assert D.batch_shape == (B,)
    assert D.sparse_shape == (2, 2)
    assert D.values.shape == (B, nnz)
    for b in range(B):
        ref = torch.stack([torch.linalg.det(blk) for blk in block_vals[b]])
        assert torch.allclose(D.values[b], ref)


def test_det_components_disconnected():
    """Block-diagonal sparse matrix -> det = product of block dets."""
    from torch_sla import SparseTensor, DetConfig

    # Two disconnected 4x4 tridiagonal blocks.
    A1 = SparseTensor.tridiagonal(4, 4.0, -1.0)
    A2 = SparseTensor.tridiagonal(4, 5.0, -2.0)
    # Build the block-diagonal SparseTensor by hand.
    val = torch.cat([A1.values, A2.values])
    row = torch.cat([A1.row_indices, A2.row_indices + 4])
    col = torch.cat([A1.col_indices, A2.col_indices + 4])
    A = SparseTensor(val, row, col, shape=(8, 8))

    with DetConfig(method="components"):
        d = float(A.det())
    expected = float(A1.det()) * float(A2.det())
    assert abs(d - expected) / abs(expected) < 1e-9


def test_logdet_hutchinson_backward_cosine_match():
    """Hutchinson logdet backward gives grad with high cosine similarity
    to the exact ``(A^-1)^T`` sampled at A's nnz pattern.

    Uses ``Synthetic['poisson_2d_16']`` (n=256 SPD 5-pt Laplacian) so
    the test exercises a real PDE matrix rather than a hand-rolled
    tridiagonal.
    """
    import numpy as np
    from torch_sla import SparseTensor, DetConfig
    from torch_sla.datasets import Synthetic

    bench = Synthetic["poisson_2d_16"]
    val = bench.val.detach().clone().requires_grad_(True)
    A = SparseTensor(val, bench.row, bench.col, bench.shape)
    n = int(bench.shape[0])

    # n=256 -> 1216 nnz; Hutchinson stderr scales ~1/sqrt(M), so we
    # need more probes than the toy n=32 case to hit cos > 0.985.
    with DetConfig(method="hutchinson", num_probes=800, lanczos_iter=30):
        ld = A.logdet()
    ld.backward()

    # Exact gradient: (A^-1)^T sampled at (row, col).
    A_dense = np.zeros((n, n), dtype=np.float64)
    A_dense[bench.row.numpy(), bench.col.numpy()] = bench.val.numpy()
    A_inv = np.linalg.inv(A_dense)
    grad_exact = torch.from_numpy(
        A_inv[bench.col.numpy(), bench.row.numpy()]
    )

    cos = torch.nn.functional.cosine_similarity(
        val.grad.unsqueeze(0).double(), grad_exact.unsqueeze(0)
    ).item()
    assert cos > 0.985, (
        f"cosine similarity {cos:.4f} on {bench.name!r} too low; "
        f"Hutchinson noise too high (raise num_probes or check variance)"
    )


def _logdet_backward_worker(rank: int, world: int, port: int, q: mp.Queue):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        from torch_sla import SparseTensor, DetConfig
        from torch_sla.datasets import Synthetic

        bench = Synthetic["poisson_2d_16"]
        A = SparseTensor(bench.val, bench.row, bench.col, bench.shape)
        D = A.partition_for_rank(rank=rank, world_size=world)

        # Make the local values trainable, run distributed Hutchinson +
        # backprop. Just verifying gradient flows through; the numeric
        # match check lives in the single-process test where there's no
        # rank/partition partitioning noise.
        D._local_tensor.values.requires_grad_(True)
        with DetConfig(method="hutchinson", num_probes=20, lanczos_iter=20):
            ld = D.logdet()
        ld.backward()

        grad = D._local_tensor.values.grad
        q.put({"rank": rank,
               "has_grad": grad is not None,
               "grad_nonzero": int((grad != 0).sum()) if grad is not None else 0,
               "grad_shape": list(grad.shape) if grad is not None else None})
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(),
                    reason="torch.distributed not available")
def test_dsparse_logdet_backward_2procs():
    """Distributed Hutchinson logdet is differentiable: each rank's
    local values get a non-trivial gradient on .backward()."""
    world_size = 2
    port = 29744
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs = [ctx.Process(target=_logdet_backward_worker,
                         args=(rank, world_size, port, q))
             for rank in range(world_size)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)

    results = []
    while not q.empty():
        results.append(q.get())
    assert len(results) == world_size
    for r in results:
        assert r["has_grad"], f"rank {r['rank']} got no gradient"
        assert r["grad_nonzero"] > 0, f"rank {r['rank']} grad all-zero"


def _complex_hpd_tridiag(n: int = 6):
    i = torch.arange(n)
    row = torch.cat([i, i[:-1], i[1:]])
    col = torch.cat([i, i[1:], i[:-1]])
    u = 0.3 + 1.2j
    val = torch.cat([
        torch.full((n,), 4.5 + 0.0j, dtype=torch.complex128),
        torch.full((n - 1,), u, dtype=torch.complex128),
        torch.full((n - 1,), u.conjugate(), dtype=torch.complex128),
    ])
    return val, row, col, (n, n)


def _complex_hpd_worker(rank: int, world: int, port: int, q: mp.Queue):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        from torch_sla import SparseTensor
        from torch_sla.distributed import DSparseTensor
        from torch_sla.distributed.solve import cg_shard

        val, row, col, shape = _complex_hpd_tridiag(6)
        A_sp = SparseTensor(val.clone(), row, col, shape)
        D = DSparseTensor.from_global_distributed(
            val.clone(), row, col, shape, rank=rank, world_size=world
        )

        # 1. Distributed CG on complex HPD
        b_global = torch.tensor(
            [1 + 2j, -0.5 + 1j, 2 - 0.3j, 0.7 + 0.9j, -1.2 - 0.4j, 0.3 + 1.5j],
            dtype=torch.complex128,
        )
        owned = D._spec.placement.partition.owned_nodes.long()
        x_owned = cg_shard(
            D, b_global[owned], M_apply=lambda r: r,
            atol=1e-12, rtol=1e-12, maxiter=200, verbose=False,
        )
        x_ref = torch.linalg.solve(A_sp.to_dense(), b_global)[owned]
        cg_err = float((x_owned - x_ref).abs().max().item())

        # 2. Distributed Hutchinson logdet forward & backward
        D._local_tensor.values.requires_grad_(True)
        ld = D.logdet(
            method="hutchinson", num_probes=60, lanczos_iter=6,
            distribution="rademacher", seed=0,
        )
        ld.backward()
        local_g = D._local_tensor.values.grad.detach().clone()
        l2g = D._spec.placement.partition.local_to_global.long()
        g_row = l2g[D._local_tensor.row_indices.long()]
        g_col = l2g[D._local_tensor.col_indices.long()]

        # 3. Distributed eigsh returns real eigenvalues on complex HPD
        D_ev = DSparseTensor.from_global_distributed(
            val.clone(), row, col, shape, rank=rank, world_size=world
        )
        ev, _ = D_ev.eigsh(k=2, which="LA", maxiter=200, tol=1e-8)

        q.put({
            "rank": rank,
            "cg_err": cg_err,
            "ld": float(ld.item()),
            "ld_dtype": str(ld.dtype),
            "grad_entries": list(zip(g_row.tolist(), g_col.tolist(), local_g.tolist())),
            "ev": ev.tolist(),
            "ev_dtype": str(ev.dtype),
        })
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(),
                    reason="torch.distributed not available")
def test_dsparse_complex_hpd_cg_logdet_and_eigsh_2procs():
    """2-rank complex HPD test: distributed CG, Hutchinson logdet forward
    and off-diagonal Wirtinger gradient vs single-process, and distributed
    eigsh real eigenvalues."""
    import socket
    from torch_sla import SparseTensor

    val, row, col, shape = _complex_hpd_tridiag(6)
    val_sp = val.clone().requires_grad_(True)
    A_sp = SparseTensor(val_sp, row, col, shape)
    ld_sp = A_sp.logdet(
        method="hutchinson", num_probes=60, lanczos_iter=6,
        distribution="rademacher", seed=0,
    )
    ld_sp.backward()
    sp_grad = {
        (int(r), int(c)): g
        for r, c, g in zip(row.tolist(), col.tolist(), val_sp.grad.tolist())
    }
    exact_ev = torch.linalg.eigvalsh(A_sp.to_dense().detach())[-2:].flip(0).tolist()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    world_size = 2
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_complex_hpd_worker, args=(rank, world_size, port, q))
        for rank in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)
    for p in procs:
        if p.is_alive():
            p.terminate()
            pytest.fail("2-rank complex distributed worker timed out")
        assert p.exitcode == 0, f"worker exited with code {p.exitcode}"

    results = [q.get() for _ in range(world_size)]
    dist_grad = {}
    for r in results:
        assert r["cg_err"] < 1e-10, f"rank {r['rank']} cg_err={r['cg_err']}"
        assert r["ld_dtype"] == "torch.float64"
        assert abs(r["ld"] - float(ld_sp.item())) < 1e-10
        assert r["ev_dtype"] == "torch.float64"
        for a, b in zip(r["ev"], exact_ev):
            assert abs(a - b) < 1e-6
        for gr, gc, gv in r["grad_entries"]:
            dist_grad[(gr, gc)] = gv

    assert set(dist_grad.keys()) == set(sp_grad.keys())
    # Verify off-diagonal Wirtinger gradient (including imaginary sign) matches
    # single-process closely.
    for key, expected in sp_grad.items():
        assert abs(dist_grad[key] - expected) < 1e-7, (
            f"entry {key}: dist={dist_grad[key]} vs sp={expected}"
        )
    assert abs(dist_grad[(0, 1)].imag) > 1e-2


if __name__ == "__main__":
    pytest.main([__file__, "-xvs"])
