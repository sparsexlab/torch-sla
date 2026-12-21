"""``torch_sla.galerkin_product``: ``R A P`` (``P^H A P``) in blocks of rows.

Checked against the dense product (values, the order of the entries, the
gradients), on a finite-element pair (a Q1 Laplacian and the interpolation
from the grid of twice the mesh size) for symmetry, with blocks of every size
down to one row, and with products that run out of memory (simulated) and are
split. The sparse-sparse product of ``SparseTensor`` (``@``) no longer sorts
operands that are sorted already: same results.
"""
import numpy as np
import pytest
import scipy.sparse as sp
import torch

import torch_sla
from torch_sla import SparseTensor, galerkin_product
from torch_sla.sparse_tensor.autograd import _coalesced_coo

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


def _random(m, n, density, dtype=torch.float64, layout="sorted", seed=0, device="cpu"):
    """A random sparse matrix as (SparseTensor, dense); ``layout``: entries
    sorted, shuffled, or each split into two shuffled duplicates."""
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(m, n, generator=g) < density
    dense = torch.randn(m, n, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        dense = torch.complex(dense, torch.randn(m, n, generator=g, dtype=torch.float64))
    dense = (dense * mask).to(dtype)
    row, col = mask.nonzero().T
    val = dense[row, col]
    if layout == "duplicates":
        row, col, val = torch.cat([row, row]), torch.cat([col, col]), torch.cat([0.25 * val, 0.75 * val])
    if layout in ("shuffled", "duplicates"):
        perm = torch.randperm(row.numel(), generator=g)
        row, col, val = row[perm], col[perm], val[perm]
    return SparseTensor(val.to(device), row.to(device), col.to(device), (m, n)), dense.to(device)


def _sla(M, dtype=torch.float64):
    M = M.tocoo()
    return SparseTensor(torch.as_tensor(M.data, dtype=dtype), torch.as_tensor(M.row, dtype=torch.long),
                        torch.as_tensor(M.col, dtype=torch.long), M.shape)


def _fem_pair(m=8):
    """Q1 matrix of -Laplace(u) + u on m x m squares of the unit square (no
    boundary condition: symmetric positive definite), and the bilinear
    interpolation from the grid of m/2 x m/2 squares."""
    h = 1.0 / m
    e = np.ones(m + 1)
    K = sp.diags([-e[1:], 2 * e, -e[1:]], [-1, 0, 1]).tolil() / h
    K[0, 0] = K[m, m] = 1.0 / h
    M = sp.diags([e[1:], 4 * e, e[1:]], [-1, 0, 1]).tolil() * h / 6
    M[0, 0] = M[m, m] = h / 3
    A = sp.kron(K, M) + sp.kron(M, K) + sp.kron(M, M)
    rows, cols, vals = [], [], []
    for i in range(m + 1):
        if i % 2 == 0:
            rows.append(i)
            cols.append(i // 2)
            vals.append(1.0)
        else:
            rows += [i, i]
            cols += [i // 2, i // 2 + 1]
            vals += [0.5, 0.5]
    P1 = sp.csr_matrix((vals, (rows, cols)), shape=(m + 1, m // 2 + 1))
    return sp.csr_matrix(A), sp.csr_matrix(sp.kron(P1, P1))


def _assert_sorted_unique(C):
    key = C.row_indices * C.sparse_shape[1] + C.col_indices
    assert bool((key[1:] > key[:-1]).all())


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


# ---------------------------------------------------------------------- #
# The product
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128, torch.float32])
@pytest.mark.parametrize("layout", ["sorted", "shuffled", "duplicates"])
@pytest.mark.parametrize("max_products", [None, 1, 7, 10 ** 9])
def test_equals_the_dense_product(dtype, layout, max_products):
    A, Ad = _random(30, 30, 0.2, dtype, layout, seed=1)
    P, Pd = _random(30, 8, 0.3, dtype, layout, seed=2)
    R, Rd = _random(6, 30, 0.3, dtype, layout, seed=3)
    tol = 1e-5 if dtype == torch.float32 else 1e-13
    C = galerkin_product(A, P, max_products=max_products)
    assert C.sparse_shape == (8, 8) and C.dtype == dtype
    _assert_sorted_unique(C)
    assert _rel(C.to_dense(), Pd.conj().T @ Ad @ Pd) < tol
    C = galerkin_product(A, P, R, max_products=max_products)
    assert C.sparse_shape == (6, 8)
    _assert_sorted_unique(C)
    assert _rel(C.to_dense(), Rd @ Ad @ Pd) < tol


def test_same_entries_as_the_product_of_sparse_tensors():
    """Same pattern as ``P^H @ (A @ P)``, same values up to round-off."""
    A, _ = _random(40, 40, 0.15, layout="shuffled", seed=4)
    P, _ = _random(40, 12, 0.25, layout="shuffled", seed=5)
    plain = P.H() @ (A @ P)
    C = galerkin_product(A, P, max_products=20)
    key = plain.row_indices * 12 + plain.col_indices
    order = torch.argsort(key)
    assert torch.equal(C.row_indices, plain.row_indices[order])
    assert torch.equal(C.col_indices, plain.col_indices[order])
    assert _rel(C.values, plain.values[order]) < 1e-14


def test_finite_element_pair_symmetric_to_round_off():
    A, P = _fem_pair()
    C = galerkin_product(_sla(A), _sla(P), max_products=50)
    reference = (P.T @ A @ P).toarray()
    dense = C.to_dense().numpy()
    assert np.abs(dense - reference).max() < 1e-14 * np.abs(reference).max()
    # not symmetrised: symmetric up to round-off
    assert np.abs(dense - dense.T).max() <= 1e-15 * np.abs(dense).max()
    assert (np.diag(dense) > 0).all()


def test_docstring_example():
    assert "galerkin_product" in torch_sla.__all__
    A = torch_sla.SparseTensor.tridiagonal(6, 2.0, -1.0)
    P = torch_sla.SparseTensor(torch.ones(6, dtype=torch.float64), torch.arange(6),
                               torch.arange(6) // 2, (6, 3))
    expected = torch.tensor([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]], dtype=torch.float64)
    assert torch.equal(torch_sla.galerkin_product(A, P).to_dense(), expected)


def test_entries_that_cancel_stay():
    """A pattern entry whose products sum to zero is kept (as by ``@``)."""
    A = SparseTensor(torch.tensor([1.0, 1.0], dtype=torch.float64), torch.tensor([0, 1]),
                     torch.tensor([0, 1]), (2, 2))
    P = SparseTensor(torch.tensor([1.0, 1.0, 1.0, -1.0], dtype=torch.float64),
                     torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1]), (2, 2))
    C = galerkin_product(A, P)
    assert C.nnz == 4 and torch.equal(C.to_dense(), torch.tensor([[2.0, 0.0], [0.0, 2.0]],
                                                                 dtype=torch.float64))


def test_empty():
    A = SparseTensor(torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.long),
                     torch.zeros(0, dtype=torch.long), (5, 5))
    P, _ = _random(5, 3, 0.5, seed=6)
    C = galerkin_product(A, P)
    assert C.sparse_shape == (3, 3) and C.nnz == 0


def test_dtypes_are_promoted():
    A, Ad = _random(20, 20, 0.3, torch.float32, seed=7)
    P, Pd = _random(20, 5, 0.4, torch.float64, seed=8)
    C = galerkin_product(A, P)
    assert C.dtype == torch.float64
    assert _rel(C.to_dense(), Pd.T @ Ad.double() @ Pd) < 1e-6


# ---------------------------------------------------------------------- #
# Gradients
# ---------------------------------------------------------------------- #
def _dense_of(values, row, col, shape):
    return torch.zeros(shape, dtype=values.dtype).index_put((row, col), values, accumulate=True)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("with_r", [False, True])
@pytest.mark.parametrize("layout", ["sorted", "duplicates"])
@pytest.mark.parametrize("max_products", [None, 2])
def test_gradients_equal_those_of_the_dense_product(dtype, with_r, layout, max_products):
    A, _ = _random(25, 25, 0.2, dtype, layout, seed=9)
    P, _ = _random(25, 7, 0.3, dtype, layout, seed=10)
    R, _ = _random(5, 25, 0.3, dtype, layout, seed=11)
    leaves = [M.values.detach().clone().requires_grad_(True) for M in (A, P, R)]
    a, p, r = leaves
    C = galerkin_product(SparseTensor(a, A.row_indices, A.col_indices, A.shape),
                         SparseTensor(p, P.row_indices, P.col_indices, P.shape),
                         SparseTensor(r, R.row_indices, R.col_indices, R.shape) if with_r else None,
                         max_products=max_products)
    w = torch.randn(C.values.shape, dtype=dtype, generator=torch.Generator().manual_seed(12))

    def loss(values):
        return (values * w).real.sum() + 0.1 * (values.abs() ** 2).sum()

    wanted = leaves if with_r else leaves[:2]
    got = torch.autograd.grad(loss(C.values), wanted)
    dense = [M.values.detach().clone().requires_grad_(True) for M in (A, P, R)]
    Ad = _dense_of(dense[0], A.row_indices, A.col_indices, A.shape)
    Pd = _dense_of(dense[1], P.row_indices, P.col_indices, P.shape)
    Rd = _dense_of(dense[2], R.row_indices, R.col_indices, R.shape) if with_r else Pd.conj().T
    expected = torch.autograd.grad(loss((Rd @ Ad @ Pd)[C.row_indices, C.col_indices]),
                                   dense if with_r else dense[:2])
    for g, e in zip(got, expected):
        assert _rel(g, e) < 1e-13


def test_gradcheck():
    A, _ = _random(8, 8, 0.4, layout="duplicates", seed=13)
    P, _ = _random(8, 3, 0.5, seed=14)

    def f(a, p):
        return galerkin_product(SparseTensor(a, A.row_indices, A.col_indices, A.shape),
                                SparseTensor(p, P.row_indices, P.col_indices, P.shape),
                                max_products=3).values

    assert torch.autograd.gradcheck(f, (A.values.clone().requires_grad_(True),
                                        P.values.clone().requires_grad_(True)))


def test_values_changed_in_place_before_backward_raise():
    A, _ = _random(10, 10, 0.3, seed=15)
    P, _ = _random(10, 4, 0.4, seed=16)
    a = A.values.clone().requires_grad_(True)
    x = a * 1.0
    C = galerkin_product(SparseTensor(x, A.row_indices, A.col_indices, A.shape), P)
    with torch.no_grad():
        x.mul_(2.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        C.values.sum().backward()


# ---------------------------------------------------------------------- #
# Blocks that run out of memory
# ---------------------------------------------------------------------- #
def _failing_mm(monkeypatch, rows_that_fit, message):
    """``torch.sparse.mm`` that fails like cuSPARSE when its left operand has
    more than ``rows_that_fit`` rows; returns the list of the row counts."""
    real_mm = torch.sparse.mm
    calls = []

    def mm(a, b):
        calls.append(a.shape[0])
        if a.shape[0] > rows_that_fit:
            raise RuntimeError(message)
        return real_mm(a, b)

    monkeypatch.setattr(torch.sparse, "mm", mm)
    return calls


@pytest.mark.parametrize("message", [
    "CUDA error: CUSPARSE_STATUS_INSUFFICIENT_RESOURCES when calling `cusparseSpGEMM_compute`",
    "CUDA out of memory. Tried to allocate 21.52 GiB.",
    "[enforce fail at alloc_cpu.cpp:117] DefaultCPUAllocator: not enough memory",
])
def test_a_block_that_runs_out_of_memory_is_split(monkeypatch, message):
    A, Ad = _random(30, 30, 0.2, seed=17)
    P, Pd = _random(30, 9, 0.3, seed=18)
    calls = _failing_mm(monkeypatch, 3, message)
    C = galerkin_product(A, P, max_products=10 ** 9)            # one block of 9 rows at first
    assert calls[0] == 9 and max(c for c in calls[1:]) <= 9
    assert _rel(C.to_dense(), Pd.T @ Ad @ Pd) < 1e-13


def test_default_blocks_are_capped_and_fit_in_the_free_memory(monkeypatch):
    """Without ``max_products`` (on a GPU): blocks of ``_BLOCK_PRODUCTS`` products at most,
    fewer if half the free memory holds fewer."""
    from torch_sla.sparse_tensor import galerkin as module

    A, Ad = _random(30, 30, 0.2, seed=30)
    P, Pd = _random(30, 9, 0.3, seed=31)
    per_product = module._INDEX_BYTES_PER_PRODUCT + 8

    def first_block_rows(cap, free):
        monkeypatch.setattr(module, "_BLOCK_PRODUCTS", cap)
        monkeypatch.setattr(module, "_free_memory", lambda device: free)
        calls = _failing_mm(monkeypatch, 10 ** 9, "")
        C = galerkin_product(A, P)
        assert _rel(C.to_dense(), Pd.T @ Ad @ Pd) < 1e-13
        return calls[0]

    plenty = 10 ** 12
    assert first_block_rows(10 ** 9, plenty) == 9                  # one block
    capped = first_block_rows(12, plenty)
    assert 1 <= capped < 9
    assert first_block_rows(10 ** 9, 2 * 12 * per_product) == capped  # half the free memory: 12 products
    assert first_block_rows(12, 2 * 10 ** 9 * per_product) == capped
    assert first_block_rows(10 ** 9, None) == 9                    # not a GPU: at once


def test_a_single_row_that_runs_out_of_memory_raises(monkeypatch):
    A, _ = _random(10, 10, 0.3, seed=19)
    P, _ = _random(10, 4, 0.4, seed=20)
    _failing_mm(monkeypatch, 0, "CUSPARSE_STATUS_INSUFFICIENT_RESOURCES")
    with pytest.raises(RuntimeError, match="INSUFFICIENT_RESOURCES"):
        galerkin_product(A, P)


def test_other_errors_are_not_retried(monkeypatch):
    A, _ = _random(10, 10, 0.3, seed=21)
    P, _ = _random(10, 4, 0.4, seed=22)
    calls = _failing_mm(monkeypatch, 0, "some other failure")
    with pytest.raises(RuntimeError, match="some other failure"):
        galerkin_product(A, P)
    assert len(calls) == 1


# ---------------------------------------------------------------------- #
# Arguments
# ---------------------------------------------------------------------- #
def test_arguments_are_checked():
    A, _ = _random(6, 6, 0.5, seed=23)
    P, _ = _random(6, 2, 0.5, seed=24)
    with pytest.raises(ValueError, match="A has 6 columns but P has 5 rows"):
        galerkin_product(A, _random(5, 2, 0.5)[0])
    with pytest.raises(ValueError, match="A must be square"):
        galerkin_product(_random(6, 5, 0.5)[0], _random(5, 2, 0.5)[0])
    with pytest.raises(ValueError, match="R has 4 columns but A has 6 rows"):
        galerkin_product(A, P, _random(2, 4, 0.5)[0])
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="max_products"):
            galerkin_product(A, P, max_products=bad)
    batched = SparseTensor(A.values.expand(2, -1).clone(), A.row_indices, A.col_indices, (2, 6, 6))
    with pytest.raises(ValueError, match="batched or block"):
        galerkin_product(batched, P)
    with pytest.raises(TypeError, match="must be a SparseTensor"):
        galerkin_product(A.to_dense(), P)


# ---------------------------------------------------------------------- #
# The sort-free coalescing of the sparse-sparse product
# ---------------------------------------------------------------------- #
def test_sorted_operands_are_flagged_and_not_sorted_again():
    A, Ad = _random(12, 9, 0.4, seed=25)
    coo = _coalesced_coo(A.row_indices, A.col_indices, A.values, (12, 9))
    assert coo.is_coalesced()
    assert coo._values().data_ptr() == A.values.data_ptr()       # no copy: no sort
    S, _ = _random(12, 9, 0.4, layout="duplicates", seed=25)
    coo = _coalesced_coo(S.row_indices, S.col_indices, S.values, (12, 9))
    assert coo.is_coalesced() and torch.allclose(coo.to_dense(), Ad)


@pytest.mark.parametrize("layout", ["sorted", "shuffled", "duplicates"])
def test_sparse_sparse_product_unchanged(layout):
    A, Ad = _random(15, 11, 0.3, layout=layout, seed=26)
    B, Bd = _random(11, 7, 0.3, layout=layout, seed=27)
    a = A.values.clone().requires_grad_(True)
    b = B.values.clone().requires_grad_(True)
    C = SparseTensor(a, A.row_indices, A.col_indices, A.shape) @ \
        SparseTensor(b, B.row_indices, B.col_indices, B.shape)
    assert torch.allclose(C.to_dense(), Ad @ Bd, rtol=1e-13, atol=1e-14)
    C.values.sum().backward()
    ones = torch.zeros(15, 7, dtype=torch.float64)
    ones[C.row_indices, C.col_indices] = 1.0
    grad_a = (ones @ Bd.T)[A.row_indices, A.col_indices]
    grad_b = (Ad.T @ ones)[B.row_indices, B.col_indices]
    assert torch.allclose(a.grad, grad_a) and torch.allclose(b.grad, grad_b)


# ---------------------------------------------------------------------- #
# CUDA
# ---------------------------------------------------------------------- #
@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_cuda(dtype):
    A, Ad = _random(40, 40, 0.15, dtype, "duplicates", seed=28, device="cuda")
    P, Pd = _random(40, 10, 0.3, dtype, "shuffled", seed=29, device="cuda")
    a = A.values.clone().requires_grad_(True)
    for max_products in (None, 5):                                # the budget of the free memory, small blocks
        C = galerkin_product(SparseTensor(a, A.row_indices, A.col_indices, A.shape), P,
                             max_products=max_products)
        assert C.values.device.type == "cuda"
        _assert_sorted_unique(C)
        assert _rel(C.to_dense(), Pd.conj().T @ Ad @ Pd) < 1e-13
    (grad,) = torch.autograd.grad(C.values.real.sum(), a)
    a_cpu = a.detach().cpu().requires_grad_(True)
    C_cpu = galerkin_product(SparseTensor(a_cpu, A.row_indices.cpu(), A.col_indices.cpu(), A.shape),
                             SparseTensor(P.values.cpu(), P.row_indices.cpu(), P.col_indices.cpu(), P.shape))
    (grad_cpu,) = torch.autograd.grad(C_cpu.values.real.sum(), a_cpu)
    assert grad.device.type == "cuda" and _rel(grad.cpu(), grad_cpu) < 1e-13
