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


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _mp_helpers import run_multiprocess


def _logdet_worker(rank: int, world: int):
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
    return {"rank": rank, "ld": ld, "ld_ref": ld_ref}


@pytest.mark.skipif(not dist.is_available(),
                    reason="torch.distributed not available")
def test_dsparse_logdet_hutchinson_2procs():
    results = run_multiprocess(_logdet_worker, world_size=2, timeout=180.0)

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


def _logdet_backward_worker(rank: int, world: int):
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
    return {"rank": rank,
            "has_grad": grad is not None,
            "grad_nonzero": int((grad != 0).sum()) if grad is not None else 0,
            "grad_shape": list(grad.shape) if grad is not None else None}


@pytest.mark.skipif(not dist.is_available(),
                    reason="torch.distributed not available")
def test_dsparse_logdet_backward_2procs():
    """Distributed Hutchinson logdet is differentiable: each rank's
    local values get a non-trivial gradient on .backward()."""
    results = run_multiprocess(_logdet_backward_worker, world_size=2, timeout=180.0)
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


def _complex_hpd_worker(rank: int, world: int):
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

    return {
        "rank": rank,
        "cg_err": cg_err,
        "ld": float(ld.item()),
        "ld_dtype": str(ld.dtype),
        "grad_entries": list(zip(g_row.tolist(), g_col.tolist(), local_g.tolist())),
        "ev": ev.tolist(),
        "ev_dtype": str(ev.dtype),
    }


@pytest.mark.skipif(not dist.is_available(),
                    reason="torch.distributed not available")
def test_dsparse_complex_hpd_cg_logdet_and_eigsh_2procs():
    """2-rank complex HPD test: distributed CG, Hutchinson logdet forward
    and off-diagonal Wirtinger gradient vs single-process, and distributed
    eigsh real eigenvalues."""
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

    results = run_multiprocess(_complex_hpd_worker, world_size=2, timeout=180.0)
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


def _complex_entry_points_worker(rank: int, world: int):
    from torch_sla import SparseTensor
    from torch_sla.distributed import DSparseTensor

    out = {"rank": rank, "errors": {}, "refusals": {}}

    # 1. 6x6 complex HPD tridiagonal (CG + preconditioners + gather fallbacks)
    val_hpd, row6, col6, shape6 = _complex_hpd_tridiag(6)
    A_hpd = SparseTensor(val_hpd.clone(), row6, col6, shape6)
    D_hpd = DSparseTensor.from_global_distributed(
        val_hpd.clone(), row6, col6, shape6, rank=rank, world_size=world
    )
    owned6 = D_hpd._spec.placement.partition.owned_nodes.long()
    b6 = torch.tensor(
        [1 + 2j, -0.5 + 1j, 2 - 0.3j, 0.7 + 0.9j, -1.2 - 0.4j, 0.3 + 1.5j],
        dtype=torch.complex128,
    )
    x_hpd_ref = torch.linalg.solve(A_hpd.to_dense(), b6)[owned6]

    # shard_matvec (D @ x)
    y_mv = (D_hpd @ D_hpd.scatter(b6)).to_local()
    y_mv_ref = (A_hpd.to_dense() @ b6)[owned6]
    out["errors"]["shard_matvec"] = float((y_mv - y_mv_ref).abs().max().item())

    # CG / PCG with supported preconditioners (including neumann alias)
    for pre_name, pre_arg in [
        ("none", "none"),
        ("block_jacobi", "block_jacobi"),
        ("polynomial", "polynomial"),
        ("neumann", "neumann"),
        ("callable", lambda r: 0.5 * r),
    ]:
        x = D_hpd.solve(b6[owned6], method="cg", preconditioner=pre_arg, atol=1e-12, rtol=1e-12, maxiter=300)
        out["errors"][f"cg_{pre_name}"] = float((x - x_hpd_ref).abs().max().item())
    x_pcg = D_hpd.solve(b6[owned6], method="pcg", preconditioner="block_jacobi", atol=1e-12, rtol=1e-12, maxiter=300)
    out["errors"]["pcg_block_jacobi"] = float((x_pcg - x_hpd_ref).abs().max().item())

    # Refused preconditioners on complex must raise TypeError naming the precond
    for pre_bad in ("jacobi", "jacobi_l1", "ssor", "amg", "pyamg", "amgx", "torch_amgx"):
        try:
            D_hpd.solve(b6[owned6], method="cg", preconditioner=pre_bad)
            out["refusals"][f"pre_{pre_bad}"] = "UNEXPECTED_PASS"
        except TypeError as exc:
            out["refusals"][f"pre_{pre_bad}"] = str(exc)

    # Refused method='minres' on complex must raise TypeError naming minres
    try:
        D_hpd.solve(b6[owned6], method="minres", preconditioner="none")
        out["refusals"]["method_minres"] = "UNEXPECTED_PASS"
    except TypeError as exc:
        out["refusals"]["method_minres"] = str(exc)

    # Gather fallbacks and distributed utilities on complex
    out["errors"]["det"] = float((D_hpd.det() - A_hpd.det()).abs().item())
    _, S_d, _ = D_hpd.svd(k=2)
    out["svd_S_dtype"] = str(S_d.dtype)
    out["cond_dtype"] = str(D_hpd.condition_number().dtype)
    out["norm_err"] = float((D_hpd.norm() - A_hpd.to_dense().norm()).abs().item())
    out["is_herm"] = bool(D_hpd.is_hermitian())
    out["errors"]["lu_solve"] = float((D_hpd.lu().solve(b6) - torch.linalg.solve(A_hpd.to_dense(), b6)).abs().max().item())
    out["errors"]["T_matvec"] = float(((D_hpd.T() @ D_hpd.scatter(b6)).to_local() - (A_hpd.to_dense().T @ b6)[owned6]).abs().max().item())
    out["errors"]["H_matvec"] = float(((D_hpd.H() @ D_hpd.scatter(b6)).to_local() - (A_hpd.to_dense().mH @ b6)[owned6]).abs().max().item())
    _, n_comp = D_hpd.connected_components()
    out["n_comp"] = int(n_comp)

    # BatchShard solve_batch on complex HPD
    A_bat = SparseTensor(torch.stack([val_hpd, 1.5 * val_hpd]), row6, col6, (2, 6, 6))
    B_bat = torch.stack([b6, b6 * (0.5 - 0.5j)])
    D_bat = DSparseTensor.partition_batch(A_bat, mesh=None, axis=0)
    X_bat = D_bat.solve_batch(B_bat, method="cg", atol=1e-11, maxiter=300)
    X_bat_ref = torch.stack([
        torch.linalg.solve(A_hpd.to_dense(), B_bat[0]),
        torch.linalg.solve(1.5 * A_hpd.to_dense(), B_bat[1]),
    ])
    b_start, b_end = D_bat._spec.placement.start, D_bat._spec.placement.end
    out["errors"]["batch_shard_cg"] = float((X_bat - X_bat_ref[b_start:b_end]).abs().max().item())

    # 2. 4x4 block-diagonal [[1j, 1], [1, 1j]] with b=[1, 0, 0, 0]:
    #    beta=1 exact, H[0,0]=1j, H[1,0]=1 -> real Givens gives sqrt(i^2 + 1^2) = 0
    #    exact and returns a 70.7% wrong solution in gmres/fgmres/gmres_shard_op;
    #    unitary Givens gives machine precision!
    B2 = torch.tensor([[1j, 1.0], [1.0, 1j]], dtype=torch.complex128)
    A_ij_d = torch.block_diag(B2, B2)
    st_ij = SparseTensor.from_dense(A_ij_d)
    D_ij = DSparseTensor.from_global_distributed(
        st_ij.values.clone(), st_ij.row_indices, st_ij.col_indices, (4, 4),
        rank=rank, world_size=world,
    )
    owned4 = D_ij._spec.placement.partition.owned_nodes.long()
    b4_givens = torch.tensor([1.0 + 0j, 0.0 + 0j, 0.0 + 0j, 0.0 + 0j], dtype=torch.complex128)
    x_ij_g_ref = torch.linalg.solve(A_ij_d, b4_givens)[owned4]
    for m in ("gmres", "fgmres"):
        x = D_ij.solve(b4_givens[owned4], method=m, preconditioner="none", atol=1e-12, rtol=1e-12, maxiter=200)
        out["errors"][f"ij_{m}"] = float((x - x_ij_g_ref).abs().max().item())
    # Also exercise gmres_shard_op via D_ij.nonlinear_solve on b4_givens:
    # a linear residual with line_search=False must converge in max_iter=1
    # when gmres_shard_op is exact.
    u_ij_nl = D_ij.nonlinear_solve(
        lambda u_o, D_: D_._shard_matvec(u_o) - b4_givens[owned4],
        torch.zeros_like(b4_givens[owned4]),
        jac_diag_fn=lambda u_o, D_: torch.zeros_like(u_o),
        tol=1e-12, atol=1e-12, max_iter=1, line_search=False,
    )
    out["errors"]["ij_nl_gmres_op"] = float((u_ij_nl - x_ij_g_ref).abs().max().item())

    # Diagonal complex system where t = A s = [4/9, -4i/9, 4/9, -4i/9] has
    # t^T t = 0 (unconjugated torch.dot -> omega=NaN on iter 0) while Hermitian
    # t^H t = 64/81 converges in 1 step (kills bicgstab_shard _local_dot mutation).
    A_diag4 = torch.diag(torch.tensor([1.0 + 0j, 2.0 + 0j, 1.0 + 0j, 2.0 + 0j], dtype=torch.complex128))
    st_d4 = SparseTensor.from_dense(A_diag4)
    D_d4 = DSparseTensor.from_global_distributed(
        st_d4.values.clone(), st_d4.row_indices, st_d4.col_indices, (4, 4),
        rank=rank, world_size=world,
    )
    owned_d4 = D_d4._spec.placement.partition.owned_nodes.long()
    b_d4 = torch.tensor([1.0 + 0j, 2.0j, 1.0 + 0j, 2.0j], dtype=torch.complex128)
    x_d4_ref = torch.linalg.solve(A_diag4, b_d4)[owned_d4]
    x_d4_bicg = D_d4.solve(b_d4[owned_d4], method="bicgstab", preconditioner="none", atol=1e-12, rtol=1e-12, maxiter=50)
    out["errors"]["d4_bicgstab_tTt0"] = float((x_d4_bicg - x_d4_ref).abs().max().item())

    # 3. 6x6 complex Hermitian indefinite (GMRES / FGMRES / BiCGStab)
    i6, o6 = torch.arange(6), torch.arange(5)
    u6 = torch.full((5,), -0.4 + 0.7j, dtype=torch.complex128)
    v_hind = torch.cat([
        torch.tensor([3.0, -2.5, 4.0, -3.5, 2.0, -1.5], dtype=torch.complex128), u6, u6.conj()
    ])
    A_hind = SparseTensor(v_hind.clone(), row6, col6, shape6)
    D_hind = DSparseTensor.from_global_distributed(
        v_hind.clone(), row6, col6, shape6, rank=rank, world_size=world
    )
    owned_hi = D_hind._spec.placement.partition.owned_nodes.long()
    x_hi_ref = torch.linalg.solve(A_hind.to_dense(), b6)[owned_hi]
    for m in ("gmres", "fgmres", "bicgstab"):
        x = D_hind.solve(b6[owned_hi], method=m, preconditioner="none", atol=1e-12, rtol=1e-12, maxiter=300)
        out["errors"][f"hind_{m}"] = float((x - x_hi_ref).abs().max().item())

    # 4. 6x6 general complex non-Hermitian (BiCGStab + preconds, GMRES/FGMRES,
    #    LSQR/LSMR via A^H shard_rmatvec, and nonlinear_solve + adjoint_dLdu)
    v_nh = torch.cat([
        torch.tensor([4.5 + 0.6j, 5.0 - 0.8j, 4.2 + 0.5j, 4.8 - 0.4j, 5.1 + 0.7j, 4.6 - 0.5j],
                     dtype=torch.complex128),
        torch.full((5,), -0.4 + 0.9j, dtype=torch.complex128),
        torch.full((5,), -0.3 + 0.6j, dtype=torch.complex128),
    ])
    A_nh = SparseTensor(v_nh.clone(), row6, col6, shape6)
    D_nh = DSparseTensor.from_global_distributed(
        v_nh.clone(), row6, col6, shape6, rank=rank, world_size=world
    )
    owned_nh = D_nh._spec.placement.partition.owned_nodes.long()
    A_nh_d = A_nh.to_dense()
    x_nh_ref = torch.linalg.solve(A_nh_d, b6)[owned_nh]

    for pre_name, pre_arg in [
        ("none", "none"),
        ("block_jacobi", "block_jacobi"),
        ("polynomial", "polynomial"),
        ("callable", lambda r: 0.25 * r),
    ]:
        for m in ("bicgstab", "gmres", "fgmres"):
            x = D_nh.solve(
                b6[owned_nh], method=m, preconditioner=pre_arg,
                atol=1e-12, rtol=1e-12, maxiter=300,
            )
            out["errors"][f"nh_{m}_{pre_name}"] = float((x - x_nh_ref).abs().max().item())

    # LSQR and LSMR (via D.solve and D.lsqr / D.lsmr sugar)
    x_lsqr = D_nh.solve(b6[owned_nh], method="lsqr", atol=1e-12, rtol=1e-12, maxiter=500)
    x_lsmr = D_nh.solve(b6[owned_nh], method="lsmr", atol=1e-12, rtol=1e-12, maxiter=500)
    x_lsqr_s = D_nh.lsqr(b6[owned_nh], atol=1e-12, btol=1e-12, maxiter=500)
    x_lsmr_s = D_nh.lsmr(b6[owned_nh], atol=1e-12, btol=1e-12, maxiter=500)
    out["errors"]["nh_lsqr"] = float((x_lsqr - x_nh_ref).abs().max().item())
    out["errors"]["nh_lsmr"] = float((x_lsmr - x_nh_ref).abs().max().item())
    out["errors"]["nh_lsqr_sugar"] = float((x_lsqr_s - x_nh_ref).abs().max().item())
    out["errors"]["nh_lsmr_sugar"] = float((x_lsmr_s - x_nh_ref).abs().max().item())

    # Distributed nonlinear_solve + adjoint_dLdu on complex non-Hermitian with complex diag shift
    c_nl = 0.1 + 0.15j
    b_own = b6[owned_nh]
    dLdu_global = torch.tensor(
        [0.5 - 0.8j, 1.2 + 0.3j, -0.4 + 0.9j, 0.7 - 0.6j, -1.0 - 0.2j, 0.3 + 1.1j],
        dtype=torch.complex128,
    )
    u_nl, lam_nl = D_nh.nonlinear_solve(
        lambda u_o, D_: D_._shard_matvec(u_o) + c_nl * (u_o ** 2) - b_own,
        torch.zeros_like(b_own),
        jac_diag_fn=lambda u_o, D_: 2.0 * c_nl * u_o,
        adjoint_dLdu=dLdu_global[owned_nh],
        tol=1e-12, atol=1e-12, max_iter=30,
    )
    # Dense Newton + J^H adjoint reference
    u_ref = torch.zeros(6, dtype=torch.complex128)
    for _ in range(30):
        F_r = A_nh_d @ u_ref + c_nl * (u_ref ** 2) - b6
        if F_r.norm() < 1e-13:
            break
        J_r = A_nh_d + torch.diag(2.0 * c_nl * u_ref)
        u_ref = u_ref - torch.linalg.solve(J_r, F_r)
    J_star = A_nh_d + torch.diag(2.0 * c_nl * u_ref)
    lam_ref = torch.linalg.solve(J_star.mH, dLdu_global)[owned_nh]
    out["errors"]["nl_fwd"] = float((u_nl - u_ref[owned_nh]).abs().max().item())
    out["errors"]["nl_adjoint"] = float((lam_nl - lam_ref).abs().max().item())

    # Distributed nonlinear_solve with line_search='bisection' on complex HPD
    # (exercises Hermitian directional derivative .real in newton_shard)
    u_bis, lam_bis = D_hpd.nonlinear_solve(
        lambda u_o, D_: D_._shard_matvec(u_o) - b6[owned6],
        torch.zeros_like(b6[owned6]),
        jac_diag_fn=lambda u_o, D_: torch.zeros_like(u_o),
        adjoint_dLdu=dLdu_global[owned6],
        line_search="bisection",
        tol=1e-12, atol=1e-12, max_iter=10,
    )
    lam_hpd_ref = torch.linalg.solve(A_hpd.to_dense().mH, dLdu_global)[owned6]
    out["errors"]["nl_bisection_u"] = float((u_bis - x_hpd_ref).abs().max().item())
    out["errors"]["nl_bisection_lam"] = float((lam_bis - lam_hpd_ref).abs().max().item())

    return out


@pytest.mark.skipif(not dist.is_available(),
                    reason="torch.distributed not available")
def test_dsparse_complex_entry_points_and_refusals_2procs():
    """2-rank comprehensive test of every distributed complex entry point:
    supported methods/preconditioners match single-process dense references;
    unsupported ones refuse cleanly at entry with TypeError."""
    results = run_multiprocess(_complex_entry_points_worker, world_size=2, timeout=180.0)
    assert len(results) == 2
    for r in results:
        for k, err in r["errors"].items():
            assert err < 1e-9, f"rank {r['rank']} {k}: err={err:.3e}"
        assert r["svd_S_dtype"] == "torch.float64"
        assert r["cond_dtype"] == "torch.float64"
        assert r["norm_err"] < 1e-12
        assert r["is_herm"] is True
        assert r["n_comp"] == 1
        for k, msg in r["refusals"].items():
            assert msg != "UNEXPECTED_PASS", f"rank {r['rank']} {k} should have raised TypeError"
            assert "real" in msg.lower(), f"rank {r['rank']} {k}: unclear message {msg!r}"
        assert "minres" in r["refusals"]["method_minres"].lower()
        for pre_bad in ("jacobi", "jacobi_l1", "ssor", "amg", "pyamg", "amgx", "torch_amgx"):
            assert pre_bad in r["refusals"][f"pre_{pre_bad}"].lower()


if __name__ == "__main__":
    pytest.main([__file__, "-xvs"])
