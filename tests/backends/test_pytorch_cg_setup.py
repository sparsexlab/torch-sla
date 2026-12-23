"""Tests for B1 (CachedSparseMatrix direct CSR fast path & fallback index release)."""
from __future__ import annotations

import pytest
import torch
from torch_sla import SparseTensor, solve
from torch_sla.backends import pytorch_backend as pb
from torch_sla.backends.pytorch_backend import (
    CachedSparseMatrix,
    _coo_to_csr,
    _is_sorted_unique_coo,
)


def _ref_csr(val: torch.Tensor, row: torch.Tensor, col: torch.Tensor, shape):
    indices = torch.stack([row, col], dim=0)
    coo = torch.sparse_coo_tensor(indices, val, shape, device=val.device, dtype=val.dtype)
    return coo.to_sparse_csr()


def _assert_csr_bitwise_equal(got: torch.Tensor, ref: torch.Tensor, x: torch.Tensor | None = None):
    assert got.shape == ref.shape
    assert got.crow_indices().dtype == ref.crow_indices().dtype == torch.int64
    assert got.col_indices().dtype == ref.col_indices().dtype == torch.int64
    assert got.values().dtype == ref.values().dtype
    assert torch.equal(got.crow_indices(), ref.crow_indices())
    assert torch.equal(got.col_indices(), ref.col_indices())
    assert torch.equal(got.values(), ref.values())
    if x is not None and got.shape[0] > 0 and got.shape[1] > 0:
        assert torch.equal(torch.mv(got, x), torch.mv(ref, x))


def _spd_tridiag(n: int, dtype: torch.dtype, device: str = "cpu", index_dtype: torch.dtype = torch.int64):
    rows, cols, vals = [], [], []
    is_c = dtype.is_complex
    for i in range(n):
        if i > 0:
            rows.append(i)
            cols.append(i - 1)
            vals.append(-1.0 + 0.1j if is_c else -1.0)
        rows.append(i)
        cols.append(i)
        vals.append(4.0 + 0.0j if is_c else 4.0)
        if i + 1 < n:
            rows.append(i)
            cols.append(i + 1)
            vals.append(-1.0 - 0.1j if is_c else -1.0)
    return (
        torch.tensor(vals, dtype=dtype, device=device),
        torch.tensor(rows, dtype=index_dtype, device=device),
        torch.tensor(cols, dtype=index_dtype, device=device),
        (n, n),
    )


class TestCachedSparseMatrixFastPath:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
    @pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
    def test_sorted_unique_all_dtypes_and_index_dtypes(self, dtype, index_dtype):
        val, row, col, shape = _spd_tridiag(12, dtype, index_dtype=index_dtype)
        assert _is_sorted_unique_coo(row, col, *shape)
        cm = CachedSparseMatrix(val, row, col, shape)
        ref = _ref_csr(val, row, col, shape)
        x = torch.arange(1, 13, dtype=torch.float64).to(dtype)
        _assert_csr_bitwise_equal(cm._csr, ref, x)
        # Direct path shares contiguous int64 col and val storage
        assert cm._csr.values().data_ptr() == val.data_ptr()
        if index_dtype == torch.int64:
            assert cm._csr.col_indices().data_ptr() == col.data_ptr()

    @pytest.mark.parametrize(
        "shape,r,c,v",
        [
            ((0, 0), [], [], []),
            ((0, 4), [], [], []),
            ((4, 0), [], [], []),
            ((5, 5), [], [], []),
            ((1, 1), [0], [0], [3.5]),
            ((1, 6), [0, 0, 0], [0, 2, 5], [1.0, -2.0, 4.0]),
            ((6, 1), [0, 3, 5], [0, 0, 0], [1.0, 2.0, 3.0]),
            # Empty rows at start (0), middle (2), and end (4, 5)
            ((6, 4), [1, 1, 3, 3], [0, 3, 1, 2], [1.0, 2.0, 3.0, 4.0]),
            # Explicit zeros preserved identically
            ((4, 4), [0, 0, 1, 2, 3], [0, 2, 1, 2, 3], [2.0, 0.0, 0.0, 3.0, 4.0]),
        ],
    )
    def test_structural_edge_cases(self, shape, r, c, v):
        val = torch.tensor(v, dtype=torch.float64)
        row = torch.tensor(r, dtype=torch.int64)
        col = torch.tensor(c, dtype=torch.int64)
        assert _is_sorted_unique_coo(row, col, *shape)
        got = _coo_to_csr(val, row, col, shape)
        ref = _ref_csr(val, row, col, shape)
        x = torch.arange(1, shape[1] + 1, dtype=torch.float64) if shape[1] > 0 else None
        _assert_csr_bitwise_equal(got, ref, x)

    @pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
    def test_non_contiguous_strided_tensors(self, index_dtype):
        # Strided slices with non-zero junk in between elements
        r_buf = torch.tensor([0, 99, 0, 99, 1, 99, 3, 99], dtype=index_dtype)
        c_buf = torch.tensor([0, 99, 2, 99, 1, 99, 2, 99], dtype=index_dtype)
        v_buf = torch.tensor([1.0, 99.0, 2.0, 99.0, 3.0, 99.0, 4.0, 99.0], dtype=torch.float64)
        row, col, val = r_buf[::2], c_buf[::2], v_buf[::2]
        assert not row.is_contiguous() and not col.is_contiguous() and not val.is_contiguous()
        shape = (4, 4)
        assert _is_sorted_unique_coo(row, col, *shape)
        got = _coo_to_csr(val, row, col, shape)
        ref = _ref_csr(val, row, col, shape)
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
        _assert_csr_bitwise_equal(got, ref, x)
        assert got.crow_indices().is_contiguous()
        assert got.col_indices().is_contiguous()
        assert got.values().is_contiguous()

    def test_chunk_boundary_unsorted_and_duplicate_detected(self, monkeypatch):
        # Force tiny chunks so boundary pairs are exercised deterministically
        monkeypatch.setattr(pb, "_CSR_CHECK_CHUNK", 3)
        val, row, col, shape = _spd_tridiag(8, torch.float64)
        assert _is_sorted_unique_coo(row, col, *shape)
        # Swap across chunk boundary (index 2 and 3)
        row_u, col_u = row.clone(), col.clone()
        row_u[2], row_u[3] = row_u[3].item(), row_u[2].item()
        col_u[2], col_u[3] = col_u[3].item(), col_u[2].item()
        assert not _is_sorted_unique_coo(row_u, col_u, *shape)
        got_u = _coo_to_csr(val, row_u, col_u, shape)
        ref_u = _ref_csr(val, row_u, col_u, shape)
        _assert_csr_bitwise_equal(got_u, ref_u, torch.ones(8, dtype=torch.float64))

        # Duplicate right across chunk boundary (index 2 == index 3)
        row_d, col_d = row.clone(), col.clone()
        row_d[3] = row_d[2]
        col_d[3] = col_d[2]
        assert not _is_sorted_unique_coo(row_d, col_d, *shape)
        got_d = _coo_to_csr(val, row_d, col_d, shape)
        ref_d = _ref_csr(val, row_d, col_d, shape)
        _assert_csr_bitwise_equal(got_d, ref_d, torch.ones(8, dtype=torch.float64))

    def test_unsorted_and_duplicates_fallback_releases_2xnnz_storage(self):
        # Duplicate entries + unsorted order
        row = torch.tensor([2, 0, 1, 0, 2, 1], dtype=torch.int64)
        col = torch.tensor([2, 0, 1, 0, 1, 2], dtype=torch.int64)
        val = torch.tensor([4.0, 1.5, 3.0, 2.5, -0.5, -0.5], dtype=torch.float64)
        shape = (3, 3)
        assert not _is_sorted_unique_coo(row, col, *shape)
        got = _coo_to_csr(val, row, col, shape)
        ref = _ref_csr(val, row, col, shape)
        x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        _assert_csr_bitwise_equal(got, ref, x)
        # Fallback releases the [2, nnz] coalesced COO index storage
        col_ind = got.col_indices()
        assert col_ind.untyped_storage().nbytes() == col_ind.numel() * col_ind.element_size()

    @pytest.mark.parametrize(
        "r,c",
        [
            ([-1, 0], [0, 1]),
            ([0, 3], [0, 1]),
            ([0, 1], [-1, 1]),
            ([0, 1], [0, 3]),
        ],
    )
    def test_out_of_range_and_negative_indices_match_reference(self, r, c):
        row = torch.tensor(r, dtype=torch.int64)
        col = torch.tensor(c, dtype=torch.int64)
        val = torch.tensor([1.0, 2.0], dtype=torch.float64)
        shape = (3, 3)
        assert not _is_sorted_unique_coo(row, col, *shape)
        # With invariant checks enabled, both must raise the same exception type
        prev = torch.sparse.check_sparse_tensor_invariants.is_enabled()
        try:
            torch.sparse.check_sparse_tensor_invariants.enable()
            ref_err = None
            try:
                _ref_csr(val, row, col, shape)
            except (RuntimeError, ValueError, IndexError) as exc:
                ref_err = type(exc)
            got_err = None
            try:
                _coo_to_csr(val, row, col, shape)
            except (RuntimeError, ValueError, IndexError) as exc:
                got_err = type(exc)
            assert got_err is ref_err
        finally:
            if not prev:
                torch.sparse.check_sparse_tensor_invariants.disable()

    def test_direct_path_avoids_coo_coalesce_and_stack(self, monkeypatch):
        val, row, col, shape = _spd_tridiag(16, torch.float64)
        orig_stack = torch.stack
        orig_coo = torch.sparse_coo_tensor

        def fail_stack(*args, **kwargs):
            raise AssertionError("direct CSR path should not call torch.stack")

        def fail_coo(*args, **kwargs):
            raise AssertionError("direct CSR path should not call torch.sparse_coo_tensor")

        monkeypatch.setattr(torch, "stack", fail_stack)
        monkeypatch.setattr(torch, "sparse_coo_tensor", fail_coo)
        cm = CachedSparseMatrix(val, row, col, shape)
        monkeypatch.setattr(torch, "stack", orig_stack)
        monkeypatch.setattr(torch, "sparse_coo_tensor", orig_coo)
        ref = _ref_csr(val, row, col, shape)
        _assert_csr_bitwise_equal(cm._csr, ref, torch.ones(16, dtype=torch.float64))

    @pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
    def test_autograd_first_and_second_derivatives_and_inplace_between_solves(self, dtype):
        val, row, col, shape = _spd_tridiag(10, dtype)
        val.requires_grad_(True)
        b = torch.linspace(1.0, 2.0, 10, dtype=dtype, requires_grad=True)
        A = SparseTensor(val, row, col, shape)
        x = solve(A, b, backend="pytorch", method="cg", preconditioner="jacobi", rtol=1e-12, atol=0.0)
        loss = (x.abs() ** 2).sum()
        g_val, g_b = torch.autograd.grad(loss, (val, b), create_graph=True)
        h_val, h_b = torch.autograd.grad((g_val.abs() ** 2).sum() + (g_b.abs() ** 2).sum(), (val, b))
        assert torch.isfinite(h_val).all() and torch.isfinite(h_b).all()

        # In-place edit of values between solves (no CachedSparseMatrix survives across calls)
        val2 = val.detach().clone()
        A2 = SparseTensor(val2, row, col, shape)
        b2 = b.detach().clone()
        x1 = solve(A2, b2, backend="pytorch", method="cg", preconditioner="jacobi", rtol=1e-12, atol=0.0)
        val2.mul_(2.0)
        x2 = solve(A2, b2, backend="pytorch", method="cg", preconditioner="jacobi", rtol=1e-12, atol=0.0)
        assert torch.allclose(x2, 0.5 * x1, rtol=1e-10, atol=1e-10)

    def test_all_cached_sparse_matrix_consumers(self):
        val, row, col, shape = _spd_tridiag(12, torch.float64)
        A = SparseTensor(val, row, col, shape)
        b = torch.linspace(1.0, 3.0, 12, dtype=torch.float64)
        x_ref = torch.linalg.solve(A.to_dense(), b)
        for method in ("cg", "bicgstab", "gmres", "minres", "lsqr", "lsmr"):
            pc = "none" if method in ("lsqr", "lsmr") else "jacobi"
            x = solve(A, b, backend="pytorch", method=method, preconditioner=pc, rtol=1e-10, atol=0.0)
            assert torch.allclose(x, x_ref, rtol=1e-7, atol=1e-7), method
        # Multi-RHS CG (batched_cg_solve & pytorch_solve b.dim()==2)
        B = torch.stack([b, b * 2.0], dim=1)
        res = pb.batched_cg_solve(val, row, col, shape, B, preconditioner="jacobi", rtol=1e-10, atol=0.0)
        assert torch.allclose(res.X[:, 0], x_ref, rtol=1e-7, atol=1e-7)
        assert torch.allclose(res.X[:, 1], 2.0 * x_ref, rtol=1e-7, atol=1e-7)
        X = solve(A, B, backend="pytorch", method="cg", preconditioner="none", rtol=1e-10, atol=0.0)
        assert torch.allclose(X[:, 0], x_ref, rtol=1e-7, atol=1e-7)
        assert torch.allclose(X[:, 1], 2.0 * x_ref, rtol=1e-7, atol=1e-7)

    @pytest.mark.cuda
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
    def test_cuda_direct_and_fallback_paths(self, index_dtype):
        val, row, col, shape = _spd_tridiag(32, torch.float64, device="cuda", index_dtype=index_dtype)
        assert _is_sorted_unique_coo(row, col, *shape)
        got = _coo_to_csr(val, row, col, shape)
        ref = _ref_csr(val, row, col, shape)
        x = torch.arange(1, 33, dtype=torch.float64, device="cuda")
        _assert_csr_bitwise_equal(got, ref, x)
        if index_dtype == torch.int64:
            assert got.col_indices().data_ptr() == col.data_ptr()
        # Unsorted fallback on CUDA releases [2, nnz]
        perm = torch.randperm(val.numel(), device="cuda")
        got_u = _coo_to_csr(val[perm], row[perm], col[perm], shape)
        _assert_csr_bitwise_equal(got_u, ref, x)
        col_ind = got_u.col_indices()
        assert col_ind.untyped_storage().nbytes() == col_ind.numel() * col_ind.element_size()


class TestPCGNoWastedPreconditionerCall:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
    @pytest.mark.parametrize("definite", [False, True])
    def test_converged_calls_preconditioner_k_times_for_k_iters(self, dtype, definite):
        val, row, col, shape = _spd_tridiag(16, dtype)
        cm = CachedSparseMatrix(val, row, col, shape)
        b = torch.linspace(1.0, 2.0, 16, dtype=torch.float64).to(dtype)
        if dtype.is_complex:
            b = b + 0.5j * torch.linspace(0.5, 1.5, 16, dtype=torch.float64).to(dtype)
        diag = cm.diagonal
        calls = 0

        def precond(r):
            nonlocal calls
            calls += 1
            return r / diag

        report = {}
        rtol = 1e-5 if dtype in (torch.float32, torch.complex64) else 1e-10
        res = pb.pcg_solve_optimized(
            cm, b, atol=0.0, rtol=rtol, maxiter=200, preconditioner=precond,
            definite=definite, report=report, warn=False,
        )
        assert res.converged
        assert res.num_iters > 1
        assert calls == res.num_iters
        assert len(report["residual_norms"]) == res.num_iters + 1
        assert report["breakdown"] is None

    @pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
    def test_zero_calls_when_already_converged_zero_rhs_or_maxiter_zero(self, dtype):
        val, row, col, shape = _spd_tridiag(10, dtype)
        cm = CachedSparseMatrix(val, row, col, shape)
        b = torch.linspace(1.0, 2.0, 10, dtype=torch.float64).to(dtype)
        x_exact = torch.linalg.solve(SparseTensor(val, row, col, shape).to_dense(), b)
        calls = 0

        def precond(r):
            nonlocal calls
            calls += 1
            return r * 0.25

        # 1. Zero RHS
        r0 = {}
        res0 = pb.pcg_solve_optimized(
            cm, torch.zeros_like(b), atol=0.0, rtol=1e-8, maxiter=50,
            preconditioner=precond, definite=True, report=r0, warn=False,
        )
        assert res0.converged and res0.num_iters == 0 and calls == 0
        assert r0["residual_norms"] == [0.0]

        # 2. Already-converged initial guess x0
        rx = {}
        resx = pb.pcg_solve_optimized(
            cm, b, x0=x_exact, atol=0.0, rtol=1e-8, maxiter=50,
            preconditioner=precond, definite=True, report=rx, warn=False,
        )
        assert resx.converged and resx.num_iters == 0 and calls == 0
        assert torch.equal(resx.x, x_exact)
        assert len(rx["residual_norms"]) == 1

        # 3. maxiter=0
        rm = {}
        resm = pb.pcg_solve_optimized(
            cm, b, atol=0.0, rtol=1e-8, maxiter=0,
            preconditioner=precond, definite=True, report=rm, warn=False,
        )
        assert not resm.converged and resm.num_iters == 0 and calls == 0
        assert len(rm["residual_norms"]) == 1

        # 4. Non-finite initial residual
        b_nan = b.clone()
        b_nan[0] = float("nan")
        rn = {}
        resn = pb.pcg_solve_optimized(
            cm, b_nan, atol=0.0, rtol=1e-8, maxiter=10,
            preconditioner=precond, definite=True, report=rn, warn=False,
        )
        assert not resn.converged and resn.num_iters == 0 and calls == 0
        assert rn["breakdown"] == "the residual is not finite"

    def test_maxiter_hit_calls_preconditioner_maxiter_times(self):
        val, row, col, shape = _spd_tridiag(24, torch.float64)
        cm = CachedSparseMatrix(val, row, col, shape)
        b = torch.linspace(1.0, 3.0, 24, dtype=torch.float64)
        calls = 0

        def precond(r):
            nonlocal calls
            calls += 1
            return r * 0.25

        report = {}
        res = pb.pcg_solve_optimized(
            cm, b, atol=0.0, rtol=1e-14, maxiter=3, preconditioner=precond,
            definite=True, report=report, warn=False,
        )
        assert not res.converged
        assert res.num_iters == 3
        assert calls == 3
        assert len(report["residual_norms"]) == 4

    def test_public_solve_callable_preconditioner_single_and_multi_rhs(self):
        val, row, col, shape = _spd_tridiag(12, torch.float64)
        A = SparseTensor(val, row, col, shape)
        b = torch.linspace(1.0, 2.0, 12, dtype=torch.float64)
        calls = 0

        def precond(r):
            nonlocal calls
            calls += 1
            return r * 0.25

        x, info = solve(
            A, b, backend="pytorch", method="cg", preconditioner=precond,
            rtol=1e-10, atol=0.0, return_info=True,
        )
        assert info.converged
        assert calls == info.iter_count

        # Multi-RHS with callable preconditioner (column loop in pytorch_solve)
        calls = 0
        B = torch.stack([b, 2.0 * b, torch.zeros_like(b)], dim=1)
        X = solve(
            A, B, backend="pytorch", method="cg", preconditioner=precond,
            rtol=1e-10, atol=0.0,
        )
        assert torch.allclose(X[:, 0], x, rtol=1e-12, atol=1e-12)
        assert torch.allclose(X[:, 1], 2.0 * x, rtol=1e-12, atol=1e-12)
        assert torch.equal(X[:, 2], torch.zeros_like(b))
        # 2 identical-converging non-zero columns + 0 calls for zero column
        assert calls == 2 * info.iter_count

    @pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
    def test_breakdowns_rz_and_pap(self, dtype):
        val, row, col, shape = _spd_tridiag(8, dtype)
        cm = CachedSparseMatrix(val, row, col, shape)
        b = torch.linspace(1.0, 2.0, 8, dtype=torch.float64).to(dtype)

        # 1. r^H z < 0 at initial residual (definite=True)
        calls = 0

        def neg_precond(r):
            nonlocal calls
            calls += 1
            return -r

        rep1 = {}
        res1 = pb.pcg_solve_optimized(
            cm, b, atol=0.0, rtol=1e-8, maxiter=20, preconditioner=neg_precond,
            definite=True, report=rep1, warn=False,
        )
        assert not res1.converged and res1.num_iters == 0 and calls == 1
        assert torch.equal(res1.x, torch.zeros_like(b))
        assert "r^H z" in rep1["breakdown"] and "initial residual" in rep1["breakdown"]
        assert len(rep1["residual_norms"]) == 1

        # 2. r^H z < 0 after iteration 1 (definite=True)
        calls = 0

        def flip_precond(r):
            nonlocal calls
            calls += 1
            return r * 0.25 if calls == 1 else -r

        rep2 = {}
        res2 = pb.pcg_solve_optimized(
            cm, b, atol=0.0, rtol=1e-8, maxiter=20, preconditioner=flip_precond,
            definite=True, report=rep2, warn=False,
        )
        assert not res2.converged and res2.num_iters == 1 and calls == 2
        assert "r^H z" in rep2["breakdown"] and "after iteration 1" in rep2["breakdown"]
        assert len(rep2["residual_norms"]) == 2

        # 3. r^H z == 0 (definite=False)
        rep3 = {}
        res3 = pb.pcg_solve_optimized(
            cm, b, atol=0.0, rtol=1e-8, maxiter=20,
            preconditioner=lambda r: torch.zeros_like(r),
            definite=False, report=rep3, warn=False,
        )
        assert not res3.converged and res3.num_iters == 0
        assert "r^H z" in rep3["breakdown"]

        # 4. p^H A p <= 0 (negative definite matrix, definite=True)
        cm_neg = CachedSparseMatrix(-val, row, col, shape)
        calls = 0

        def id_precond(r):
            nonlocal calls
            calls += 1
            return r

        rep4 = {}
        res4 = pb.pcg_solve_optimized(
            cm_neg, b, atol=0.0, rtol=1e-8, maxiter=20, preconditioner=id_precond,
            definite=True, report=rep4, warn=False,
        )
        assert not res4.converged and res4.num_iters == 0 and calls == 1
        assert torch.equal(res4.x, torch.zeros_like(b))
        assert "p^H A p" in rep4["breakdown"]

    @pytest.mark.parametrize("definite", [False, True])
    def test_single_host_sync_per_iteration(self, definite, monkeypatch):
        """Verify exactly k + 2 host scalar transfers for a k-iteration solve
        (1 for ||b||, 1 for ||r_0||^2, and 1 per iteration for ||r_i||^2)."""
        val, row, col, shape = _spd_tridiag(16, torch.float64)
        cm = CachedSparseMatrix(val, row, col, shape)
        b = torch.linspace(1.0, 2.0, 16, dtype=torch.float64)
        syncs = 0
        orig_item = torch.Tensor.item
        orig_tolist = torch.Tensor.tolist

        def count_item(self):
            nonlocal syncs
            syncs += 1
            return orig_item(self)

        def count_tolist(self):
            nonlocal syncs
            syncs += 1
            return orig_tolist(self)

        monkeypatch.setattr(torch.Tensor, "item", count_item)
        monkeypatch.setattr(torch.Tensor, "tolist", count_tolist)
        res = pb.pcg_solve_optimized(
            cm, b, atol=0.0, rtol=1e-10, maxiter=200,
            preconditioner=lambda r: r * 0.25, definite=definite, warn=False,
        )
        assert res.converged
        assert syncs == res.num_iters + 2

    @pytest.mark.cuda
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_preconditioner_call_count(self):
        val, row, col, shape = _spd_tridiag(32, torch.float64, device="cuda")
        A = SparseTensor(val, row, col, shape)
        b = torch.linspace(1.0, 2.0, 32, dtype=torch.float64, device="cuda")
        calls = 0

        def precond(r):
            nonlocal calls
            calls += 1
            return r * 0.25

        _, info = solve(
            A, b, backend="pytorch", method="cg", preconditioner=precond,
            rtol=1e-10, atol=0.0, return_info=True,
        )
        assert info.converged
        assert calls == info.iter_count

