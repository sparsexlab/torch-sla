"""Tests for logdet dtype consistency across methods and differentiability of direct logdet."""
from __future__ import annotations

import math
import sys
import types

import numpy as np
import pytest
import torch

from torch_sla import DetConfig, SparseTensor


@pytest.fixture
def fake_cholmod(monkeypatch):
    """Inject a minimal sksparse.cholmod stand-in returning real float logdet."""

    class _FakeFactor:
        def __init__(self, A):
            _, ld = np.linalg.slogdet(A.toarray())
            self._ld = float(ld)

        def logdet(self):
            return self._ld

    fake_pkg = types.ModuleType("sksparse")
    fake_mod = types.ModuleType("sksparse.cholmod")
    fake_mod.cholesky = lambda A: _FakeFactor(A)
    monkeypatch.setitem(sys.modules, "sksparse", fake_pkg)
    monkeypatch.setitem(sys.modules, "sksparse.cholmod", fake_mod)


@pytest.mark.parametrize(
    "dtype,expected_real_dtype",
    [
        (torch.float32, torch.float32),
        (torch.float64, torch.float64),
        (torch.complex64, torch.float32),
        (torch.complex128, torch.float64),
    ],
)
@pytest.mark.parametrize("method", ["lu", "cholesky"])
def test_logdet_returns_real_dtype_consistently(fake_cholmod, dtype, expected_real_dtype, method):
    """Both method='lu' and method='cholesky' return a real scalar matching slogdet."""
    torch.manual_seed(0)
    n = 6
    M = torch.randn(n, n, dtype=dtype)
    H = M @ M.conj().t() + n * torch.eye(n, dtype=dtype)
    A = SparseTensor.from_dense(H)

    with DetConfig(method=method):
        ld = A.logdet()

    _, ld_ref = torch.linalg.slogdet(H)
    assert ld.dtype == expected_real_dtype
    assert not ld.is_complex()
    rtol = 1e-4 if expected_real_dtype == torch.float32 else 1e-10
    torch.testing.assert_close(ld, ld_ref, rtol=rtol, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("method", ["lu", "cholesky"])
def test_logdet_direct_is_differentiable_and_matches_slogdet(fake_cholmod, dtype, method):
    """method='lu' and method='cholesky' propagate exact gradients matching slogdet."""
    torch.manual_seed(3)
    n = 5
    if method == "cholesky":
        M = torch.randn(n, n, dtype=dtype)
        A0 = M @ M.conj().t() + n * torch.eye(n, dtype=dtype)
    else:
        # Nonsymmetric general matrix for LU
        A0 = torch.randn(n, n, dtype=dtype) + 4.0 * torch.eye(n, dtype=dtype)
    idx = A0.nonzero(as_tuple=False).t().contiguous()
    row, col = idx[0], idx[1]
    val = A0[row, col].detach().clone().requires_grad_(True)

    with DetConfig(method=method):
        ld = SparseTensor(val, row, col, (n, n)).logdet()
    assert ld.requires_grad
    assert ld.grad_fn is not None
    (ld * 1.7).backward()

    A_ref = A0.detach().clone().requires_grad_(True)
    _, ld_ref = torch.linalg.slogdet(A_ref)
    (ld_ref * 1.7).backward()
    g_ref = A_ref.grad[row, col]

    torch.testing.assert_close(ld.detach(), ld_ref.detach(), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(val.grad, g_ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_logdet_lu_gradcheck(dtype):
    """torch.autograd.gradcheck passes on logdet(method='lu') for real and complex."""
    torch.manual_seed(11)
    n = 5
    base = SparseTensor.tridiagonal(n, 5.0, -0.5, dtype=dtype).to_dense()
    base = base[[1, 0, 2, 3, 4]]
    if dtype.is_complex:
        base = base + 0.2j * torch.eye(n, dtype=dtype)
    idx = base.nonzero(as_tuple=False).t().contiguous()
    row, col = idx[0], idx[1]
    val = base[row, col].detach().clone().requires_grad_(True)

    def fn(v):
        with DetConfig(method="lu"):
            return SparseTensor(v, row, col, (n, n)).logdet()

    assert torch.autograd.gradcheck(fn, (val,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_logdet_lu_does_not_overflow_on_large_matrix():
    """logdet(method='lu') sums log|diag(U)| directly instead of calling det().abs().log()."""
    # n=600 tridiagonal with diagonal 5.0 has det ~ 5^600 ~ 1e419 > float64 max (~1.8e308).
    A = SparseTensor.tridiagonal(600, 5.0, -0.5, dtype=torch.float64)
    with DetConfig(method="lu"):
        ld = A.logdet()
    assert torch.isfinite(ld)
    _, ld_ref = torch.linalg.slogdet(A.to_dense())
    torch.testing.assert_close(ld, ld_ref, rtol=1e-11, atol=1e-11)


def test_logdet_lu_singular_and_empty():
    """Singular matrix gives -inf (and zero grad); 0x0 gives 0.0."""
    A0 = SparseTensor(
        torch.zeros(0, dtype=torch.float64),
        torch.zeros(0, dtype=torch.int64),
        torch.zeros(0, dtype=torch.int64),
        (0, 0),
    )
    with DetConfig(method="lu"):
        assert A0.logdet().item() == 0.0

    dense_sing = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=torch.float64)
    idx = dense_sing.nonzero(as_tuple=False).t().contiguous()
    val = dense_sing[idx[0], idx[1]].clone().requires_grad_(True)
    with DetConfig(method="lu"):
        ld = SparseTensor(val, idx[0], idx[1], (2, 2)).logdet()
    assert math.isinf(ld.item()) and ld.item() < 0
    ld.backward()
    assert torch.equal(val.grad, torch.zeros_like(val))
