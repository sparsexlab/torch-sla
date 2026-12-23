"""Tests for logdet(method="cholesky") real dtype on complex HPD inputs."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch

from torch_sla import DetConfig, SparseTensor


@pytest.fixture
def fake_cholmod(monkeypatch):
    """Minimal sksparse.cholmod stand-in returning a real float logdet."""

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
def test_logdet_direct_returns_real_dtype_matching_slogdet(
    fake_cholmod, dtype, expected_real_dtype, method
):
    """method='cholesky' and method='lu' both return real scalar matching slogdet."""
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


@pytest.mark.parametrize("method", ["lu", "cholesky"])
def test_logdet_direct_remains_detached(fake_cholmod, method):
    """Direct logdet ('lu' and 'cholesky') returns a detached tensor (no grad)."""
    A = SparseTensor.tridiagonal(6, 5.0, -0.5, dtype=torch.float64)
    val = A.values.clone().requires_grad_(True)
    A_g = SparseTensor(val, A.row_indices, A.col_indices, (6, 6))
    with DetConfig(method=method):
        ld = A_g.logdet()
    assert not ld.requires_grad
    assert ld.grad_fn is None
