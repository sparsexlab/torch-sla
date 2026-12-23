"""Regression tests for sparse determinant sign, value, edge cases, and gradients.

SuperLU factors ``P_r A P_c = L U`` with both row (``perm_r``) and column
(``perm_c``) permutations, so ``det(A) = sign(perm_r) * sign(perm_c) * prod(diag(U))``.
"""
from __future__ import annotations

import os
import sys
import warnings
import zlib

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.distributed as dist

from torch_sla import DetConfig, SparseTensor, SparseTensorList
from torch_sla.backends.scipy_backend import scipy_det

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _mp_helpers import run_multiprocess


def _perm_sign(perm) -> int:
    perm_list = [int(x) for x in perm]
    n = len(perm_list)
    sign = 1
    visited = [False] * n
    for i in range(n):
        if not visited[i]:
            j = i
            cycle_len = 0
            while not visited[j]:
                visited[j] = True
                j = perm_list[j]
                cycle_len += 1
            if cycle_len > 1 and (cycle_len - 1) % 2 == 1:
                sign = -sign
    return sign


def _make_sparse(rng: np.random.Generator, n: int, kind: str) -> sp.coo_matrix:
    density = min(0.6, max(4.0 / n, 3.0 / n)) if n > 6 else 0.5
    nnz_off = max(n, int(round(density * n * n / 2)))
    rows = rng.integers(0, n, size=nnz_off)
    cols = rng.integers(0, n, size=nnz_off)
    mask = rows != cols
    rows, cols = rows[mask], cols[mask]
    if kind == "spd":
        vals = rng.normal(0.0, 0.05, size=len(rows))
        B = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        B = 0.5 * (B + B.T)
        row_sum = np.abs(B).sum(axis=1).A1
        diag = 1.0 + row_sum * 1.1
        scale = np.exp(np.mean(np.log(diag)))
        A = (B + sp.diags(diag)) / scale
    elif kind == "sym_indef":
        vals = rng.normal(0.0, 0.05, size=len(rows))
        B = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        B = 0.5 * (B + B.T)
        row_sum = np.abs(B).sum(axis=1).A1
        signs = rng.choice([-1.0, 1.0], size=n)
        diag = signs * (1.0 + row_sum * 1.1)
        scale = np.exp(np.mean(np.log(np.abs(diag))))
        A = (B + sp.diags(diag)) / scale
    elif kind == "nonsym":
        vals = rng.normal(0.0, 0.05, size=len(rows))
        B = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        row_sum = np.abs(B).sum(axis=1).A1
        signs = rng.choice([-1.0, 1.0], size=n)
        diag = signs * (1.0 + row_sum * 1.1)
        scale = np.exp(np.mean(np.log(np.abs(diag))))
        A = (B + sp.diags(diag)) / scale
    elif kind == "complex_hpd":
        vals = rng.normal(0.0, 0.05, size=len(rows)) + 1j * rng.normal(0.0, 0.05, size=len(rows))
        B = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        B = 0.5 * (B + B.conj().T)
        row_sum = np.abs(B).sum(axis=1).A1
        diag = (1.0 + row_sum * 1.1).astype(np.complex128)
        scale = np.exp(np.mean(np.log(np.abs(diag))))
        A = (B + sp.diags(diag)) / scale
    elif kind == "complex_general":
        vals = rng.normal(0.0, 0.05, size=len(rows)) + 1j * rng.normal(0.0, 0.05, size=len(rows))
        B = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        row_sum = np.abs(B).sum(axis=1).A1
        phases = np.exp(1j * rng.uniform(0, 2 * np.pi, size=n))
        diag = phases * (1.0 + row_sum * 1.1)
        scale = np.exp(np.mean(np.log(np.abs(diag))))
        A = (B + sp.diags(diag)) / scale
    else:
        raise ValueError(kind)
    return A.tocoo()


@pytest.mark.parametrize("n", list(range(1, 13)))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tridiagonal_spd_det_positive_and_matches_dense(n, dtype):
    """SPD tridiagonal matrices must have positive determinant matching dense."""
    A = SparseTensor.tridiagonal(n, 5.0, -0.5, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d_sparse = A.det()
    d_dense = torch.linalg.det(A.to_dense())
    assert d_sparse.item() > 0.0
    rtol = 1e-5 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(d_sparse, d_dense, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_permuted_identities_known_parity(dtype):
    """Permuted identity matrices have det = +/-1 equal to permutation parity."""
    rng = np.random.default_rng(123)
    for n in [2, 3, 4, 5, 6, 7, 10, 15, 20]:
        # Reversal permutation: floor(n/2) transpositions
        rev = np.arange(n - 1, -1, -1, dtype=np.int64)
        expected_rev = -1.0 if ((n // 2) % 2 == 1) else 1.0
        # Cyclic shift by 1: parity (-1)^(n-1)
        cyc = np.roll(np.arange(n, dtype=np.int64), -1)
        expected_cyc = -1.0 if ((n - 1) % 2 == 1) else 1.0
        # Random permutations
        perms = [
            (rev, expected_rev),
            (cyc, expected_cyc),
        ]
        for _ in range(5):
            p = rng.permutation(n).astype(np.int64)
            perms.append((p, float(_perm_sign(p))))

        for p, expected in perms:
            val = torch.ones(n, dtype=dtype)
            row = torch.arange(n, dtype=torch.int64)
            col = torch.from_numpy(p)
            A = SparseTensor(val, row, col, (n, n))
            with DetConfig(method="lu", detect_components=False):
                d = A.det()
            ref = torch.tensor(expected, dtype=dtype)
            torch.testing.assert_close(d, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_exact_known_determinants_with_odd_perm_c(dtype):
    """Exact closed-form determinants on sparse matrices that force sign(perm_c) == -1.

    Uses the exact integer recurrence for tridiagonal(n, 4, -1):
        D_0 = 1, D_1 = 4, D_k = 4 * D_{k-1} - D_{k-2}
    giving D_4 = 209, D_5 = 780, D_6 = 2911, D_7 = 10864, plus signed row/column
    permutations applied to them so both positive and negative exact values are
    checked without depending on ``torch.linalg.det``.
    """
    exact_tridiag = {4: 209.0, 5: 780.0, 6: 2911.0, 7: 10864.0}
    rtol = 1e-5 if dtype in (torch.float32, torch.complex64) else 1e-11

    for n, exact_det in exact_tridiag.items():
        base = SparseTensor.tridiagonal(n, 4.0, -1.0, dtype=dtype)
        lu = spla.splu(sp.csc_matrix(base.to_dense().numpy()))
        assert _perm_sign(lu.perm_c) == -1, f"expected odd perm_c for tridiag({n})"

        with DetConfig(method="lu", detect_components=False):
            d_base = base.det()
        torch.testing.assert_close(
            d_base, torch.tensor(exact_det, dtype=dtype), rtol=rtol, atol=1e-6
        )

        # Apply a known odd row permutation (single swap 0 <-> 1) and signed
        # diagonal scaling (negate row 0, or multiply by 1j for complex) to
        # check known negative / imaginary exact determinants under odd perm_c.
        dense_perm = base.to_dense().clone()
        dense_perm = dense_perm[[1, 0, *range(2, n)]]  # row swap: factor -1
        scale = -1.0j if dtype.is_complex else -1.0
        dense_perm[0] = dense_perm[0] * scale
        expected_signed = exact_det * (-1.0) * scale

        lu_p = spla.splu(sp.csc_matrix(dense_perm.numpy()))
        assert _perm_sign(lu_p.perm_c) == -1
        A_p = SparseTensor.from_dense(dense_perm)
        with DetConfig(method="lu", detect_components=False):
            d_p = A_p.det()
        torch.testing.assert_close(
            d_p, torch.tensor(expected_signed, dtype=dtype), rtol=rtol, atol=1e-6
        )


def test_forces_all_four_row_and_column_permutation_sign_combinations():
    """Verify all four combinations of (sign(perm_r), sign(perm_c)) in {-1, +1}^2."""
    rng = np.random.default_rng(7)
    seen = set()
    for trial in range(200):
        n = 8
        # Build sparse matrix with many zero diagonals to force row pivoting,
        # plus asymmetric sparsity to trigger column permutation.
        p_row = rng.permutation(n)
        rows = list(range(n))
        cols = list(p_row)
        vals = list(rng.choice([-2.0, -1.0, 1.0, 2.0], size=n))
        # Add sparse off-pattern entries
        for _ in range(14):
            r, c = int(rng.integers(0, n)), int(rng.integers(0, n))
            rows.append(r)
            cols.append(c)
            vals.append(float(rng.normal(0.0, 0.3)))
        A_coo = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
        try:
            lu = spla.splu(A_coo)
        except RuntimeError:
            continue
        sr = _perm_sign(lu.perm_r)
        sc = _perm_sign(lu.perm_c)
        seen.add((sr, sc))
        A_coo = A_coo.tocoo()
        val_t = torch.from_numpy(A_coo.data.astype(np.float64))
        row_t = torch.from_numpy(A_coo.row.astype(np.int64))
        col_t = torch.from_numpy(A_coo.col.astype(np.int64))
        d_sp = scipy_det(val_t, row_t, col_t, (n, n))
        d_ref = torch.linalg.det(torch.from_numpy(A_coo.toarray()))
        torch.testing.assert_close(d_sp, d_ref, rtol=1e-10, atol=1e-12)
        if len(seen) == 4 and trial >= 40:
            break
    assert seen == {(1, 1), (1, -1), (-1, 1), (-1, -1)}, f"only saw {seen}"


@pytest.mark.parametrize("kind", ["spd", "sym_indef", "nonsym", "complex_hpd", "complex_general"])
@pytest.mark.parametrize("precision", ["single", "double"])
def test_random_matrices_sign_and_value_match_dense(kind, precision):
    """Random sparse matrices across classes, sizes, and precisions match dense det."""
    seed = zlib.crc32(f"{kind}:{precision}".encode()) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    is_complex = "complex" in kind
    dtype = (
        (torch.complex64 if precision == "single" else torch.complex128)
        if is_complex
        else (torch.float32 if precision == "single" else torch.float64)
    )
    rtol = 1e-4 if precision == "single" else 1e-10
    atol = 1e-5 if precision == "single" else 1e-12

    for n in [2, 3, 4, 5, 10, 25, 60]:
        for _ in range(10):
            A_coo = _make_sparse(rng, n, kind)
            val = torch.from_numpy(A_coo.data).to(dtype)
            row = torch.from_numpy(A_coo.row.astype(np.int64))
            col = torch.from_numpy(A_coo.col.astype(np.int64))
            A = SparseTensor(val, row, col, (n, n))
            with DetConfig(method="lu", detect_components=False):
                d_sp = A.det()
            A_dense = torch.from_numpy(A_coo.toarray()).to(dtype)
            d_ref = torch.linalg.det(A_dense)
            torch.testing.assert_close(d_sp, d_ref, rtol=rtol, atol=atol)


def test_large_sparse_matrices_sign_matches_slogdet():
    """Sizes up to n=400 match torch.linalg.slogdet in sign and log-magnitude."""
    rng = np.random.default_rng(2026)
    for kind in ["spd", "sym_indef", "nonsym", "complex_general"]:
        is_complex = "complex" in kind
        dtype = torch.complex128 if is_complex else torch.float64
        for n in [100, 250, 400]:
            A_coo = _make_sparse(rng, n, kind)
            val = torch.from_numpy(A_coo.data).to(dtype)
            row = torch.from_numpy(A_coo.row.astype(np.int64))
            col = torch.from_numpy(A_coo.col.astype(np.int64))
            A = SparseTensor(val, row, col, (n, n))
            with DetConfig(method="lu", detect_components=False):
                d_sp = A.det()
            s_ref, ld_ref = torch.linalg.slogdet(torch.from_numpy(A_coo.toarray()).to(dtype))
            s_sp = d_sp / d_sp.abs()
            torch.testing.assert_close(s_sp, s_ref, rtol=1e-9, atol=1e-9)
            torch.testing.assert_close(d_sp.abs().log(), ld_ref, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_empty_1x1_and_nearly_singular(dtype):
    """Edge cases: 0x0, 1x1, and nearly singular matrices."""
    # 0x0 empty matrix -> det = 1
    A0 = SparseTensor(
        torch.zeros(0, dtype=dtype),
        torch.zeros(0, dtype=torch.int64),
        torch.zeros(0, dtype=torch.int64),
        (0, 0),
    )
    d0 = A0.det()
    assert d0.dtype == dtype
    torch.testing.assert_close(d0, torch.ones((), dtype=dtype))

    # 1x1 non-zero
    v1 = torch.tensor([-3.5 + 1.25j] if dtype.is_complex else [-3.5], dtype=dtype)
    A1 = SparseTensor(v1, torch.tensor([0]), torch.tensor([0]), (1, 1))
    torch.testing.assert_close(A1.det(), v1[0])

    # Nearly singular 5x5 tridiagonal-like with small first row
    # (n=5 tridiagonal triggers sign(perm_c) == -1)
    eps = 1e-4 if dtype in (torch.float32, torch.complex64) else 1e-10
    A_ns_dense = SparseTensor.tridiagonal(5, 5.0, -0.5, dtype=dtype).to_dense()
    A_ns_dense[0] = A_ns_dense[0] * eps
    A_ns = SparseTensor.from_dense(A_ns_dense)
    with DetConfig(method="lu", detect_components=False):
        d_ns = A_ns.det()
    d_ns_ref = torch.linalg.det(A_ns_dense)
    rtol = 1e-4 if dtype in (torch.float32, torch.complex64) else 1e-10
    torch.testing.assert_close(d_ns, d_ns_ref, rtol=rtol, atol=0.0)


def test_singular_and_nonfinite_propagate_superlu_error():
    """Exact singular and non-finite inputs keep main's SuperLU RuntimeError."""
    # Connected rank-deficient 4x4 (row 1 = 2 * row 0)
    dense_sing = torch.tensor(
        [
            [1.0, 2.0, 0.0, 0.0],
            [2.0, 4.0, 0.0, 0.0],
            [0.0, 1.0, 3.0, -1.0],
            [0.0, 0.0, -1.0, 5.0],
        ],
        dtype=torch.float64,
    )
    A_sing = SparseTensor.from_dense(dense_sing)
    with DetConfig(method="lu", detect_components=False):
        with pytest.raises(RuntimeError, match="singular"):
            A_sing.det()

    # NaN diagonal entry
    A_nan = SparseTensor.tridiagonal(4, 5.0, -0.5, dtype=torch.float64).to_dense()
    A_nan[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="singular"):
        SparseTensor.from_dense(A_nan).det()

    # Duplicate COO entries summing inf + (-inf) -> nan
    val_dup = torch.tensor([float("inf"), float("-inf"), 1.0], dtype=torch.float64)
    row_dup = torch.tensor([0, 0, 1], dtype=torch.int64)
    col_dup = torch.tensor([0, 0, 1], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="singular"):
        scipy_det(val_dup, row_dup, col_dup, (2, 2))

    # Inf elimination ([[1, inf], [1, inf]])
    A_inf = torch.tensor([[1.0, float("inf")], [1.0, float("inf")]], dtype=torch.float64)
    with pytest.raises(RuntimeError, match="singular"):
        SparseTensor.from_dense(A_inf).det()


def _dsparse_det_worker(rank: int, world: int):
    import warnings
    import torch
    from torch_sla import SparseTensor

    A4 = SparseTensor.tridiagonal(4, 5.0, -0.5, dtype=torch.float64)
    D = A4.partition_for_rank(rank=rank, world_size=world)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = float(D.det())
    return {"rank": rank, "det": d}


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
def test_dsparse_det_sign_multiprocess():
    """DSparseTensor.det() across 2 ranks returns the correct positive sign."""
    A4 = SparseTensor.tridiagonal(4, 5.0, -0.5, dtype=torch.float64)
    ref4 = torch.linalg.det(A4.to_dense()).item()
    results = run_multiprocess(_dsparse_det_worker, world_size=2, timeout=120.0)
    for r in results:
        assert r["det"] > 0.0
        assert abs(r["det"] - ref4) / abs(ref4) < 1e-11


def test_public_entry_points_batched_list_and_components():
    """Batched, SparseTensorList, and disconnected-component det return correct sign."""
    # n=4 and n=5 tridiagonal both have sign(perm_c) == -1 under SuperLU COLAMD.
    A4 = SparseTensor.tridiagonal(4, 5.0, -0.5, dtype=torch.float64)
    A5 = SparseTensor.tridiagonal(5, 5.0, -0.5, dtype=torch.float64)
    ref4 = torch.linalg.det(A4.to_dense())
    ref5 = torch.linalg.det(A5.to_dense())

    # Batched SparseTensor.det()
    val_batch = torch.stack([A4.values, A4.values * 2.0, -A4.values])
    A_batch = SparseTensor(val_batch, A4.row_indices, A4.col_indices, (3, 4, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d_batch = A_batch.det()
    expected_batch = torch.stack([ref4, ref4 * (2.0**4), ref4 * ((-1.0) ** 4)])
    torch.testing.assert_close(d_batch, expected_batch, rtol=1e-11, atol=1e-12)

    # SparseTensorList.det()
    stl = SparseTensorList([A4, A5])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dets = stl.det()
    torch.testing.assert_close(dets[0], ref4, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(dets[1], ref5, rtol=1e-11, atol=1e-12)

    # Disconnected components (odd count = 3 components, each with sign(perm_c) == -1)
    blocks = [
        SparseTensor.tridiagonal(4, 4.0, -1.0, dtype=torch.float64),
        SparseTensor.tridiagonal(4, 5.0, -0.5, dtype=torch.float64),
        SparseTensor.tridiagonal(5, 6.0, -1.0, dtype=torch.float64),
    ]
    vals, rows, cols = [], [], []
    offset = 0
    ref_prod = 1.0
    for blk in blocks:
        vals.append(blk.values)
        rows.append(blk.row_indices + offset)
        cols.append(blk.col_indices + offset)
        offset += blk.sparse_shape[0]
        ref_prod *= torch.linalg.det(blk.to_dense()).item()
    A_disc = SparseTensor(torch.cat(vals), torch.cat(rows), torch.cat(cols), (offset, offset))
    with DetConfig(method="components"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d_disc = A_disc.det()
    assert d_disc.item() > 0.0
    torch.testing.assert_close(
        d_disc, torch.tensor(ref_prod, dtype=torch.float64), rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_det_gradient_sign_matches_dense_when_perm_c_is_odd(dtype):
    """DetAdjoint backward multiplies by det_val: gradient sign must match dense."""
    # n=5 tridiagonal triggers sign(perm_c) == -1 under SuperLU.
    base = SparseTensor.tridiagonal(5, 5.0, -0.5, dtype=dtype)
    if dtype.is_complex:
        # Add imaginary part so both real and imag gradient components are non-trivial.
        rng = np.random.default_rng(9)
        imag_vals = torch.from_numpy(rng.normal(0.0, 0.2, size=base.values.shape)).to(
            torch.float32 if dtype == torch.complex64 else torch.float64
        )
        init_vals = base.values + 1j * imag_vals
        w = torch.tensor(0.7 - 0.4j, dtype=dtype)
    else:
        init_vals = base.values.clone()
        w = torch.tensor(1.0, dtype=dtype)

    v_sp = init_vals.clone().requires_grad_(True)
    with DetConfig(method="lu", detect_components=False):
        d_sp = SparseTensor(v_sp, base.row_indices, base.col_indices, (5, 5)).det()
    (d_sp * w).real.backward()

    # Compute dense autograd reference in double precision so it is accurate
    # and unaffected by global torch.get_default_dtype() state across tests.
    ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
    A_dense = torch.zeros((5, 5), dtype=ref_dtype)
    A_dense[base.row_indices, base.col_indices] = init_vals.to(ref_dtype)
    A_dense = A_dense.detach().clone().requires_grad_(True)
    d_ref = torch.linalg.det(A_dense)
    (d_ref * w.to(ref_dtype)).real.backward()
    g_ref = A_dense.grad[base.row_indices, base.col_indices].to(dtype)
    d_ref = d_ref.detach().to(dtype)

    rtol = 1e-4 if dtype in (torch.float32, torch.complex64) else 1e-10
    atol = 1e-4 if dtype in (torch.float32, torch.complex64) else 1e-10
    torch.testing.assert_close(d_sp.detach(), d_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(v_sp.grad, g_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_det_gradcheck_with_nontrivial_perm_r_and_perm_c(dtype):
    """gradcheck passes on a nonsymmetric matrix with odd perm_c and non-identity perm_r."""
    # Construct a 5x5 matrix where perm_c is odd (tridiagonal sparsity) and row 0,1 swapped
    # to force row pivoting as well.
    dense = SparseTensor.tridiagonal(5, 5.0, -0.5, dtype=dtype).to_dense()
    dense = dense[[1, 0, 2, 3, 4]]  # swap rows 0 and 1
    if dtype.is_complex:
        dense = dense + 0.15j * torch.eye(5, dtype=dtype)
    idx = dense.nonzero(as_tuple=False).t().contiguous()
    row, col = idx[0], idx[1]
    val = dense[row, col].detach().clone().requires_grad_(True)

    # Confirm both permutations are non-trivial (perm_c has odd parity)
    lu = spla.splu(sp.csc_matrix(dense.detach().numpy()))
    assert _perm_sign(lu.perm_c) == -1

    def fn(v):
        with DetConfig(method="lu", detect_components=False):
            return SparseTensor(v, row, col, (5, 5)).det()

    assert torch.autograd.gradcheck(fn, (val,), eps=1e-6, atol=1e-5, rtol=1e-4)
    # Also verify against dense reference (gradcheck alone cannot detect a global sign flip)
    d_sp = fn(val)
    d_ref = torch.linalg.det(dense)
    torch.testing.assert_close(d_sp.detach(), d_ref.detach(), rtol=1e-10, atol=1e-12)
