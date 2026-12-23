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
