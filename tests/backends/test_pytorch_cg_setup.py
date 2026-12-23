"""Tests for B1 (CachedSparseMatrix direct CSR fast path & fallback index release)."""
from __future__ import annotations

import math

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

    def test_unsorted_and_duplicates_fallback_matches_reference(self):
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

    def test_prefix_fast_fail_and_middle_row_bounds(self, monkeypatch):
        # Prefix fast-fail catches inversions in the first _CSR_PREFIX_CHUNK
        # entries without needing to read later chunks, while inversions right
        # at the prefix boundary or later are still caught by the main loop.
        monkeypatch.setattr(pb, "_CSR_PREFIX_CHUNK", 4)
        _, row, col, shape = _spd_tridiag(8, torch.float64)
        assert _is_sorted_unique_coo(row, col, *shape)
        # Transposed pattern has an inversion inside the first 4 entries and must
        # reject in the prefix prefilter without entering the main chunk loop.
        orig_amin = torch.Tensor.amin

        def fail_amin(self, *args, **kwargs):
            raise AssertionError("prefix prefilter should reject before main chunk loop")

        monkeypatch.setattr(torch.Tensor, "amin", fail_amin)
        assert not _is_sorted_unique_coo(col, row, *shape)
        # Inversion ONLY on the very last pair inside the prefix (index 2 -> 3):
        # catches any off-by-one shortening of _CSR_PREFIX_CHUNK.
        r_last, c_last = row.clone(), col.clone()
        r_last[2], r_last[3] = r_last[3].item(), r_last[2].item()
        c_last[2], c_last[3] = c_last[3].item(), c_last[2].item()
        assert not _is_sorted_unique_coo(r_last, c_last, *shape)
        # Duplicate inside the prefix (index 2 == index 3) must also reject in prefix.
        r_pdup, c_pdup = row.clone(), col.clone()
        r_pdup[3] = r_pdup[2]
        c_pdup[3] = c_pdup[2]
        assert not _is_sorted_unique_coo(r_pdup, c_pdup, *shape)
        monkeypatch.setattr(torch.Tensor, "amin", orig_amin)

        # Input shorter than or equal to the prefix (nnz <= _CSR_PREFIX_CHUNK)
        # bypasses the prefix and is still checked exactly by the main loop.
        assert _is_sorted_unique_coo(row[:3], col[:3], *shape)
        assert not _is_sorted_unique_coo(col[:3], row[:3], *shape)
        assert _is_sorted_unique_coo(row[:4], col[:4], *shape)

        # Inversion right across prefix boundary (index 3 and 4)
        r_b, c_b = row.clone(), col.clone()
        r_b[3], r_b[4] = r_b[4].item(), r_b[3].item()
        c_b[3], c_b[4] = c_b[4].item(), c_b[3].item()
        assert not _is_sorted_unique_coo(r_b, c_b, *shape)

        # Out-of-bounds row in the middle (r[0] >= 0 and r[-1] < m still hold,
        # but monotonicity rejects it)
        assert not _is_sorted_unique_coo(
            torch.tensor([0, -1, 1], dtype=torch.int64),
            torch.tensor([0, 0, 0], dtype=torch.int64),
            3, 3,
        )
        assert not _is_sorted_unique_coo(
            torch.tensor([0, 5, 1], dtype=torch.int64),
            torch.tensor([0, 0, 0], dtype=torch.int64),
            3, 3,
        )
        # Verify deterministic algorithms allow amin/amax bounds check
        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            assert _is_sorted_unique_coo(row, col, *shape)
        finally:
            torch.use_deterministic_algorithms(prev_det)

    def test_sorted_prefix_1024_with_later_inversion_and_duplicate(self):
        # Unpatched _CSR_PREFIX_CHUNK (1024): first 1024 entries strictly sorted,
        # defect right at boundary (1023 -> 1024) and well past prefix (1100 -> 1101).
        val, row, col, shape = _spd_tridiag(400, torch.float64)
        assert row.numel() > pb._CSR_PREFIX_CHUNK
        assert _is_sorted_unique_coo(row, col, *shape)

        for idx in (pb._CSR_PREFIX_CHUNK - 1, pb._CSR_PREFIX_CHUNK + 50):
            r_inv, c_inv = row.clone(), col.clone()
            r_inv[idx], r_inv[idx + 1] = r_inv[idx + 1].item(), r_inv[idx].item()
            c_inv[idx], c_inv[idx + 1] = c_inv[idx + 1].item(), c_inv[idx].item()
            assert not _is_sorted_unique_coo(r_inv, c_inv, *shape)
            _assert_csr_bitwise_equal(_coo_to_csr(val, r_inv, c_inv, shape), _ref_csr(val, r_inv, c_inv, shape))

            r_dup, c_dup = row.clone(), col.clone()
            r_dup[idx + 1] = r_dup[idx]
            c_dup[idx + 1] = c_dup[idx]
            assert not _is_sorted_unique_coo(r_dup, c_dup, *shape)
            _assert_csr_bitwise_equal(_coo_to_csr(val, r_dup, c_dup, shape), _ref_csr(val, r_dup, c_dup, shape))

    @pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize(
        "r,c",
        [
            ([-1, 0], [0, 1]),
            ([0, 3], [0, 1]),
            ([0, 1], [-1, 1]),
            ([0, 1], [0, 3]),
            ([0, 1, 2], [1, -1, 1]),
            ([0, 1, 2], [1, 5, 1]),
        ],
    )
    def test_out_of_range_and_negative_indices_match_reference(self, index_dtype, r, c):
        row = torch.tensor(r, dtype=index_dtype)
        col = torch.tensor(c, dtype=index_dtype)
        val = torch.arange(1, len(r) + 1, dtype=torch.float64)
        shape = (3, 3)
        assert not _is_sorted_unique_coo(row, col, *shape)
        # With invariant checks enabled, both must raise the same exception type
        # (or return bitwise-identical CSR tensors if PyTorch does not raise).
        prev = torch.sparse.check_sparse_tensor_invariants.is_enabled()
        try:
            torch.sparse.check_sparse_tensor_invariants.enable()
            ref_err = None
            ref_res = None
            try:
                ref_res = _ref_csr(val, row, col, shape)
            except (RuntimeError, ValueError, IndexError) as exc:
                ref_err = type(exc)
            got_err = None
            got_res = None
            try:
                got_res = _coo_to_csr(val, row, col, shape)
            except (RuntimeError, ValueError, IndexError) as exc:
                got_err = type(exc)
            assert got_err is ref_err
            if ref_err is None:
                _assert_csr_bitwise_equal(got_res, ref_res)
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

    @pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
    @pytest.mark.parametrize("sorted_input", [True, False])
    def test_direct_grad_tracked_real_and_complex_match_reference(self, dtype, sorted_input):
        val0, row, col, shape = _spd_tridiag(6, dtype)
        if not sorted_input:
            perm = torch.arange(val0.numel() - 1, -1, -1)
            val0, row, col = val0[perm], row[perm], col[perm]
        base = val0.clone().requires_grad_(True)
        val = base * 2.0  # non-leaf tensor requiring grad

        with torch.enable_grad():
            if dtype.is_complex:
                with pytest.raises(RuntimeError) as ref_exc:
                    _ref_csr(val, row, col, shape)
                with pytest.raises(RuntimeError) as got_exc:
                    _coo_to_csr(val, row, col, shape)
                assert type(got_exc.value) is type(ref_exc.value)
            else:
                ref = _ref_csr(val, row, col, shape)
                got = _coo_to_csr(val, row, col, shape)
                assert type(got.grad_fn) is type(ref.grad_fn)
                g_ref = torch.autograd.grad(ref.values().sum(), base, create_graph=True)[0]
                g_got = torch.autograd.grad(got.values().sum(), base, create_graph=True)[0]
                assert g_got.requires_grad == g_ref.requires_grad
                assert torch.equal(g_got, g_ref)

    def test_public_solve_requires_grad_keeps_direct_fast_path(self, monkeypatch):
        val, row, col, shape = _spd_tridiag(12, torch.float64)
        val.requires_grad_(True)
        b = torch.linspace(1.0, 2.0, 12, dtype=torch.float64, requires_grad=True)
        A = SparseTensor(val, row, col, shape)

        orig_stack = torch.stack
        orig_coo = torch.sparse_coo_tensor

        def fail_stack(*args, **kwargs):
            raise AssertionError("forward solve() with requires_grad must keep direct CSR path")

        def fail_coo(*args, **kwargs):
            raise AssertionError("forward solve() with requires_grad must keep direct CSR path")

        monkeypatch.setattr(torch, "stack", fail_stack)
        monkeypatch.setattr(torch, "sparse_coo_tensor", fail_coo)
        x = solve(A, b, backend="pytorch", method="cg", preconditioner="jacobi", rtol=1e-12, atol=0.0)
        monkeypatch.setattr(torch, "stack", orig_stack)
        monkeypatch.setattr(torch, "sparse_coo_tensor", orig_coo)

        g_val, g_b = torch.autograd.grad((x ** 2).sum(), (val, b), create_graph=True)
        h_val, h_b = torch.autograd.grad((g_val ** 2).sum() + (g_b ** 2).sum(), (val, b))
        assert torch.isfinite(h_val).all() and torch.isfinite(h_b).all()

    def test_int32_large_m_uses_int64_boundaries(self, monkeypatch):
        class _StopAfterCheck(Exception):
            pass

        seen = {}
        orig_arange = torch.arange

        def capture_arange(*args, **kwargs):
            seen["args"] = args
            seen["dtype"] = kwargs.get("dtype")
            raise _StopAfterCheck()

        row = torch.tensor([0], dtype=torch.int32)
        col = torch.tensor([0], dtype=torch.int32)
        val = torch.tensor([1.0], dtype=torch.float64)
        m = (1 << 31) - 1
        monkeypatch.setattr(torch, "arange", capture_arange)
        with pytest.raises(_StopAfterCheck):
            _coo_to_csr(val, row, col, (m, 1))
        monkeypatch.setattr(torch, "arange", orig_arange)
        assert seen["dtype"] == torch.int64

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
        # Unsorted fallback on CUDA matches reference bit-for-bit
        perm = torch.randperm(val.numel(), device="cuda")
        got_u = _coo_to_csr(val[perm], row[perm], col[perm], shape)
        _assert_csr_bitwise_equal(got_u, ref, x)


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

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
    def test_maxiter_zero_residual_bitwise_matches_torch_norm(self, dtype):
        val, row, col, shape = _spd_tridiag(16, dtype)
        cm = CachedSparseMatrix(val, row, col, shape)
        b_real = torch.linspace(1.0, 2.0, 16, dtype=torch.float64)
        if dtype.is_complex:
            b = b_real.to(dtype) + 0.5j * torch.linspace(0.5, 1.5, 16, dtype=torch.float64).to(dtype)
        else:
            b = b_real.to(dtype)
        calls = 0

        def precond(r):
            nonlocal calls
            calls += 1
            return r * 0.25

        # Unconverged maxiter=0: residual matches torch.norm(r).item() bit-for-bit
        rep = {}
        res = pb.pcg_solve_optimized(
            cm, b, atol=0.0, rtol=1e-10, maxiter=0,
            preconditioner=precond, definite=True, report=rep, warn=False,
        )
        expected = torch.norm(b).item()
        assert not res.converged and res.num_iters == 0 and calls == 0
        assert res.residual == expected
        assert rep["residual_norms"] == [expected]

        # Converged x0 with maxiter=0: residual still matches torch.norm(r_0).item()
        x_exact = torch.linalg.solve(SparseTensor(val, row, col, shape).to_dense(), b)
        r0 = b - cm.matvec(x_exact)
        expected_conv = torch.norm(r0).item()
        rep_c = {}
        rtol = 1e-5 if dtype in (torch.float32, torch.complex64) else 1e-10
        res_c = pb.pcg_solve_optimized(
            cm, b, x0=x_exact, atol=0.0, rtol=rtol, maxiter=0,
            preconditioner=precond, definite=True, report=rep_c, warn=False,
        )
        assert res_c.converged and res_c.num_iters == 0 and calls == 0
        assert res_c.residual == expected_conv
        assert rep_c["residual_norms"] == [expected_conv]

        # Verify this test distinguishes float32-precision torch.norm(r) from
        # float64 math.sqrt(vdot(r, r)) on every architecture (float32/complex64
        # sqrt rounds to 24-bit mantissa before widening to Python float).
        if dtype in (torch.float32, torch.complex64):
            vdot_res = math.sqrt(
                (torch.vdot(b, b).real if dtype.is_complex else torch.vdot(b, b)).item()
            )
            assert expected != vdot_res

    def test_definite_beta_breakdown_nonhermitian_and_underflow_overflow(self):
        # 1. Complex non-Hermitian preconditioner: rz_0 = 1+1j, rz_1 = 1-1j =>
        #    Re(r^H z) > 0 but beta = -1j has Re(beta) = 0 -> rz_breakdown after iter 1.
        val_c, row_c, col_c, sh_c = _spd_tridiag(4, torch.complex128)
        cm_c = CachedSparseMatrix(val_c, row_c, col_c, sh_c)
        b_c = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.complex128)
        cnt_c = [0]

        def nonherm_pc(r):
            cnt_c[0] += 1
            return r * (1.0 + 1.0j) if cnt_c[0] == 1 else r * (1.0 - 1.0j)

        rep_nh = {}
        res_nh = pb.pcg_solve_optimized(
            cm_c, b_c, atol=0.0, rtol=1e-10, maxiter=5,
            preconditioner=nonherm_pc, definite=True, report=rep_nh, warn=False,
        )
        assert not res_nh.converged and res_nh.num_iters == 1
        assert rep_nh["breakdown"] is not None
        assert "r^H z" in rep_nh["breakdown"] and "after iteration 1" in rep_nh["breakdown"]

        # 2. beta underflow (1e140 then 1e-200) and overflow (1e-140 then 1e200):
        #    iteration 0 succeeds (pAp_0 ~ 1e+-280 is finite and positive),
        #    rz_1 > 0 is finite, but beta = rz_1 / rz_0 underflows to 0 or
        #    overflows to inf -> must report rz_breakdown after iteration 1
        #    (not pap_breakdown).
        val_r, row_r, col_r, sh_r = _spd_tridiag(16, torch.float64)
        cm_r = CachedSparseMatrix(val_r, row_r, col_r, sh_r)
        b_r = torch.tensor([1.0 / 3.0, 1.0 / 7.0, 1.0 / 11.0, 1.0 / 13.0] * 4, dtype=torch.float64)
        for s0, s1 in [(1e140, 1e-200), (1e-140, 1e200)]:
            cnt = [0]

            def scale_pc(r, s0=s0, s1=s1, cnt=cnt):
                cnt[0] += 1
                return r * (s0 if cnt[0] == 1 else s1)

            rep_s = {}
            res_s = pb.pcg_solve_optimized(
                cm_r, b_r, atol=0.0, rtol=1e-10, maxiter=5,
                preconditioner=scale_pc, definite=True, report=rep_s, warn=False,
            )
            assert not res_s.converged and res_s.num_iters == 1
            assert rep_s["breakdown"] is not None
            assert "r^H z" in rep_s["breakdown"] and "after iteration 1" in rep_s["breakdown"]

        # Reverse order (1e-200 then 1e140) underflows p^H A p on iteration 0 -> pap_breakdown
        cnt_rev = [0]

        def rev_pc(r):
            cnt_rev[0] += 1
            return r * (1e-200 if cnt_rev[0] == 1 else 1e140)

        rep_rev = {}
        res_rev = pb.pcg_solve_optimized(
            cm_r, b_r, atol=0.0, rtol=1e-10, maxiter=5,
            preconditioner=rev_pc, definite=True, report=rep_rev, warn=False,
        )
        assert not res_rev.converged and res_rev.num_iters == 0
        assert rep_rev["breakdown"] is not None and "p^H A p" in rep_rev["breakdown"]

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

