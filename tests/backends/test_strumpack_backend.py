"""Tests for the STRUMPACK direct-solver backend (``backend="strumpack"``).

Two layers:

1. **Adapter / autograd logic** -- runs everywhere. We inject a SciPy-SuperLU
   stand-in for torch-strumpack's ``factor`` / ``solve`` / ``solve_transpose``
   primitives so the torch-sla integration (COO->CSR, dispatch, the adjoint in
   ``SparseLinearSolveStrumpack``) is exercised *without* a compiled STRUMPACK
   extension. This verifies our code, not STRUMPACK's numerics.

2. **Real STRUMPACK smoke test** -- skipped unless a torch-strumpack wheel with
   the compiled extension is installed (the cpu / cuda / rocm path). On a GPU
   box this is the portable (incl. AMD ROCm) direct-solver check.
"""
from __future__ import annotations

import pytest
import torch

from torch_sla import SparseTensor, solve
from torch_sla.backends import is_strumpack_available


def _spd(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    M = torch.randn(n, n, generator=g, dtype=torch.float64)
    return M @ M.t() + n * torch.eye(n, dtype=torch.float64)


# --------------------------------------------------------------------------- #
# 1. Adapter + autograd, against a SciPy stand-in (no real STRUMPACK needed)
# --------------------------------------------------------------------------- #
@pytest.fixture
def strumpack_stand_in(monkeypatch):
    sp = pytest.importorskip("scipy.sparse")
    spla = pytest.importorskip("scipy.sparse.linalg")

    class _Fac:
        def __init__(self, A_csc):
            self.lu = spla.splu(A_csc)

    stats = {"factor": 0, "solve": 0, "solve_transpose": 0}

    def _np(t):
        return t.detach().cpu().to(torch.float64).numpy()

    def factor(crow, col, values, n):
        import torch_sla.backends.strumpack_backend as spb
        spb._check_real(values, "values")
        stats["factor"] += 1
        A = sp.csr_matrix(
            (_np(values), col.detach().cpu().numpy(), crow.detach().cpu().numpy()),
            shape=(n, n),
        )
        return _Fac(A.tocsc())

    def solve(fac, b):
        import torch_sla.backends.strumpack_backend as spb
        spb._check_real(b, "b")
        stats["solve"] += 1
        x = fac.lu.solve(_np(b))
        return torch.from_numpy(x).to(device=b.device, dtype=b.dtype)

    def solve_transpose(fac, b):
        import torch_sla.backends.strumpack_backend as spb
        spb._check_real(b, "b")
        stats["solve_transpose"] += 1
        x = fac.lu.solve(_np(b), trans="T")
        return torch.from_numpy(x).to(device=b.device, dtype=b.dtype)

    import torch_sla.backends.strumpack_backend as spb
    import torch_sla.linear_solve as ls
    monkeypatch.setattr(spb, "factor", factor)
    monkeypatch.setattr(spb, "solve", solve)
    monkeypatch.setattr(spb, "solve_transpose", solve_transpose)
    monkeypatch.setattr(ls, "is_strumpack_available", lambda: True)
    return stats


def test_strumpack_forward(strumpack_stand_in):
    n = 8
    A = _spd(n)
    b = torch.randn(n, dtype=torch.float64)
    x = solve(SparseTensor.from_dense(A), b, backend="strumpack")
    assert torch.allclose(x, torch.linalg.solve(A, b), atol=1e-9)


def test_strumpack_multi_rhs(strumpack_stand_in):
    n, k = 7, 4
    A = _spd(n, seed=3)
    B = torch.randn(n, k, dtype=torch.float64)
    X = solve(SparseTensor.from_dense(A), B, backend="strumpack")
    assert torch.allclose(X, torch.linalg.solve(A, B), atol=1e-9)


@pytest.mark.parametrize("k", [None, 3])
def test_strumpack_gradcheck(strumpack_stand_in, k):
    n = 6
    A = _spd(n, seed=1)
    idx = A.nonzero(as_tuple=False).t()
    row, col = idx[0], idx[1]
    val = A[row, col].clone().requires_grad_(True)
    shape = (n, n)
    b_shape = (n,) if k is None else (n, k)
    b = torch.randn(*b_shape, dtype=torch.float64, requires_grad=True)

    def f(v, b_):
        return solve(SparseTensor(v, row, col, shape), b_, backend="strumpack")

    assert torch.autograd.gradcheck(f, (val, b), atol=1e-5, rtol=1e-3)


def test_strumpack_batched_backward_factors_once_and_matches_single(strumpack_stand_in):
    """Batched STRUMPACK backward uses the same transpose convention as single
    solve: swaps (col, row), factors A^T once per system, and calls solve()
    (never solve_transpose(), which would factor a second time)."""
    from torch_sla import spsolve_batch_same_layout

    g = torch.Generator().manual_seed(7)
    n, B = 6, 2
    # Nonsymmetric invertible matrices so A != A^T and wrong transpose would fail.
    M0 = torch.randn(n, n, generator=g, dtype=torch.float64) + 4.0 * torch.eye(n, dtype=torch.float64)
    M1 = torch.randn(n, n, generator=g, dtype=torch.float64) + 5.0 * torch.eye(n, dtype=torch.float64)
    idx = torch.ones((n, n), dtype=torch.bool).nonzero(as_tuple=False).t()
    row, col = idx[0], idx[1]
    val_batch = torch.stack([M0[row, col], M1[row, col]]).requires_grad_(True)
    b_batch = torch.randn(B, n, generator=g, dtype=torch.float64, requires_grad=True)

    strumpack_stand_in["factor"] = 0
    strumpack_stand_in["solve"] = 0
    strumpack_stand_in["solve_transpose"] = 0

    x_batch = spsolve_batch_same_layout(
        val_batch, row, col, (n, n), b_batch, method="strumpack"
    )
    assert strumpack_stand_in["factor"] == B
    assert strumpack_stand_in["solve"] == B
    assert strumpack_stand_in["solve_transpose"] == 0

    w = torch.randn(B, n, generator=g, dtype=torch.float64)
    (x_batch * w).sum().backward()
    # Backward must factor A^T exactly once per batch element and never call solve_transpose.
    assert strumpack_stand_in["factor"] == 2 * B
    assert strumpack_stand_in["solve"] == 2 * B
    assert strumpack_stand_in["solve_transpose"] == 0

    # Compare against dense autograd reference (validates A^T convention on nonsymmetric A).
    A_dense = torch.stack([M0, M1]).clone().requires_grad_(True)
    b_ref = b_batch.detach().clone().requires_grad_(True)
    x_ref = torch.linalg.solve(A_dense, b_ref)
    (x_ref * w).sum().backward()
    torch.testing.assert_close(x_batch.detach(), x_ref.detach(), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(b_batch.grad, b_ref.grad, rtol=1e-10, atol=1e-12)
    g_ref = torch.stack([A_dense.grad[0, row, col], A_dense.grad[1, row, col]])
    torch.testing.assert_close(val_batch.grad, g_ref, rtol=1e-10, atol=1e-12)


def _hpd(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    M = torch.randn(n, n, generator=g, dtype=torch.complex128)
    return M @ M.conj().t() + n * torch.eye(n, dtype=torch.complex128)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_strumpack_refuses_complex_inputs(strumpack_stand_in, dtype):
    """STRUMPACK backend refuses complex inputs rather than silently dropping
    imaginary parts inside torch-strumpack."""
    from torch_sla import spsolve, spsolve_batch_same_layout
    from torch_sla.backends import strumpack_backend as spb

    n = 5
    A = _hpd(n).to(dtype)
    idx = A.nonzero(as_tuple=False).t()
    row, col = idx[0], idx[1]
    val = A[row, col]
    b = torch.randn(n, dtype=dtype)
    real_val = val.real.clone()
    real_b = b.real.clone()

    # Single solve: complex A & b
    with pytest.raises(ValueError, match="complex"):
        solve(SparseTensor(val, row, col, (n, n)), b, backend="strumpack")
    with pytest.raises(ValueError, match="complex"):
        spsolve(val, row, col, (n, n), b, backend="strumpack", method="lu")

    # Batched solve: complex A or complex b
    with pytest.raises(ValueError, match="complex"):
        spsolve_batch_same_layout(val[None], row, col, (n, n), b[None], method="strumpack")
    with pytest.raises(ValueError, match="complex"):
        spsolve_batch_same_layout(real_val[None], row, col, (n, n), b[None], method="strumpack")
    with pytest.raises(ValueError, match="complex"):
        spsolve_batch_same_layout(val[None], row, col, (n, n), real_b[None], method="strumpack")

    # Direct backend helpers refuse complex values or complex RHS
    with pytest.raises(ValueError, match="complex"):
        spb._coo_to_csr(val, row, col, (n, n))
    crow, ccol, cvals = spb._coo_to_csr(real_val, row, col, (n, n))
    fac = spb.factor(crow, ccol, cvals, n)
    with pytest.raises(ValueError, match="complex"):
        spb.solve(fac, b)
    with pytest.raises(ValueError, match="complex"):
        spb.solve_transpose(fac, b)


# --------------------------------------------------------------------------- #
# 2. Real STRUMPACK (only when the compiled extension is installed)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not is_strumpack_available(),
                    reason="torch-strumpack (compiled extension) not installed")
def test_strumpack_real_extension():
    n = 12
    A = _spd(n, seed=5)
    b = torch.randn(n, dtype=torch.float64)
    x = solve(SparseTensor.from_dense(A), b, backend="strumpack")
    assert torch.allclose(x, torch.linalg.solve(A, b), atol=1e-8)
