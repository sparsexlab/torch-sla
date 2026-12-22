"""Tests for tolerance (atol / rtol) forwarding in spsolve_batch_same_layout."""
from __future__ import annotations

import pytest
import torch

from torch_sla import (
    ParallelBatchSolver,
    SparseTensor,
    spsolve,
    spsolve_batch_different_layout,
    spsolve_batch_same_layout,
)


def _tridiag_batch(n: int = 200, batch_size: int = 2, scale_b: float = 1e3):
    A = SparseTensor.tridiagonal(n, 2.01, -1.0, dtype=torch.float64)
    g = torch.Generator().manual_seed(42)
    val_batch = torch.stack([A.values * (1.0 + 0.1 * i) for i in range(batch_size)])
    b_batch = torch.randn(batch_size, n, generator=g, dtype=torch.float64) * scale_b
    return val_batch, A.row_indices, A.col_indices, (n, n), b_batch


@pytest.mark.parametrize("method", ["cg", "bicgstab", "gmres"])
def test_batch_same_layout_default_rtol_matches_single_solve(method):
    """With default rtol (None -> 1e-10), batched solve stops at <= 1e-10 relative
    residual rather than the stale 1e-6 backend default."""
    val_batch, row, col, shape, b_batch = _tridiag_batch(n=150, batch_size=2, scale_b=1e3)
    x_batch = spsolve_batch_same_layout(
        val_batch, row, col, shape, b_batch, method=method, atol=1e-12, maxiter=10000
    )
    for i in range(val_batch.size(0)):
        A_i = SparseTensor(val_batch[i], row, col, shape)
        res = (A_i @ x_batch[i] - b_batch[i]).norm().item()
        bnorm = b_batch[i].norm().item()
        assert res / bnorm < 1e-9, f"{method} batch {i}: rel res {res/bnorm:.2e} >= 1e-9"

        x_single = spsolve(
            val_batch[i], row, col, shape, b_batch[i],
            backend="pytorch", method=method, atol=1e-12, maxiter=10000,
        )
        torch.testing.assert_close(x_batch[i], x_single, rtol=1e-8, atol=1e-8)


def test_batch_same_layout_cg_tight_atol_with_rtol_zero():
    """Passing rtol=0.0 lets a tight atol control stopping even when ||b|| is large."""
    val_batch, row, col, shape, b_batch = _tridiag_batch(n=150, batch_size=2, scale_b=1e2)
    x_batch = spsolve_batch_same_layout(
        val_batch, row, col, shape, b_batch,
        method="cg", atol=1e-11, rtol=0.0, maxiter=10000,
    )
    for i in range(val_batch.size(0)):
        A_i = SparseTensor(val_batch[i], row, col, shape)
        res = (A_i @ x_batch[i] - b_batch[i]).norm().item()
        assert res <= 1e-10, f"batch {i}: ||r|| = {res:.3e} > 1e-10"


def test_batch_same_layout_cg_explicit_rtol_takes_effect():
    """Explicit rtol controls accuracy in both loose and tight regimes."""
    val_batch, row, col, shape, b_batch = _tridiag_batch(n=200, batch_size=2, scale_b=1e2)
    x_loose = spsolve_batch_same_layout(
        val_batch, row, col, shape, b_batch,
        method="cg", atol=0.0, rtol=1e-3, maxiter=10000,
    )
    x_tight = spsolve_batch_same_layout(
        val_batch, row, col, shape, b_batch,
        method="cg", atol=0.0, rtol=1e-12, maxiter=10000,
    )
    A0 = SparseTensor(val_batch[0], row, col, shape)
    rel_loose = (A0 @ x_loose[0] - b_batch[0]).norm().item() / b_batch[0].norm().item()
    rel_tight = (A0 @ x_tight[0] - b_batch[0]).norm().item() / b_batch[0].norm().item()
    assert rel_tight < 1e-11
    assert rel_loose > 1e-6  # genuinely stopped near 1e-3


def test_batch_same_layout_cg_zero_rhs():
    """b = 0 returns exact zero immediately without dividing by zero."""
    val_batch, row, col, shape, _ = _tridiag_batch(n=20, batch_size=2)
    b_zero = torch.zeros(2, 20, dtype=torch.float64)
    x = spsolve_batch_same_layout(
        val_batch, row, col, shape, b_zero, method="cg", atol=0.0, rtol=0.0
    )
    assert torch.equal(x, b_zero)


def test_parallel_batch_solver_and_different_layout_forward_rtol():
    """ParallelBatchSolver.solve and spsolve_batch_different_layout accept rtol."""
    val_batch, row, col, shape, b_batch = _tridiag_batch(n=80, batch_size=2, scale_b=1e2)
    solver = ParallelBatchSolver(row, col, shape, method="cg", device="cpu")
    x_p = solver.solve(val_batch, b_batch, atol=0.0, rtol=1e-12, maxiter=10000)
    A0 = SparseTensor(val_batch[0], row, col, shape)
    assert (A0 @ x_p[0] - b_batch[0]).norm().item() / b_batch[0].norm().item() < 1e-11

    x_diff = spsolve_batch_different_layout(
        [(val_batch[0], row, col, shape), (val_batch[1], row, col, shape)],
        [b_batch[0], b_batch[1]],
        method="cg",
        atol=0.0,
        rtol=1e-12,
        maxiter=10000,
    )
    assert (A0 @ x_diff[0] - b_batch[0]).norm().item() / b_batch[0].norm().item() < 1e-11
