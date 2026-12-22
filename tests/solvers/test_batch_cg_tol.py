"""Tests for tolerance (atol / rtol) forwarding in spsolve_batch_same_layout."""
from __future__ import annotations

import pytest
import torch

from torch_sla import (
    ParallelBatchSolver,
    SparseTensor,
    spsolve,
    spsolve_batch_same_layout,
)


def _tridiag_batch(n: int = 200, batch_size: int = 2, scale_b: float = 1e3):
    A = SparseTensor.tridiagonal(n, 2.01, -1.0, dtype=torch.float64)
    g = torch.Generator().manual_seed(42)
    val_batch = torch.stack([A.values * (1.0 + 0.1 * i) for i in range(batch_size)])
    b_batch = torch.randn(batch_size, n, generator=g, dtype=torch.float64) * scale_b
    return val_batch, A.row_indices, A.col_indices, (n, n), b_batch


@pytest.mark.parametrize("method", ["cg", "bicgstab", "gmres"])
def test_batch_same_layout_default_rtol_unchanged_at_1e6(method):
    """Omitting rtol keeps the existing default rtol=1e-6 (bitwise identical)."""
    val_batch, row, col, shape, b_batch = _tridiag_batch(n=150, batch_size=2, scale_b=1e3)
    x_default = spsolve_batch_same_layout(
        val_batch, row, col, shape, b_batch, method=method, atol=1e-12, maxiter=10000
    )
    x_explicit = spsolve_batch_same_layout(
        val_batch, row, col, shape, b_batch, method=method, atol=1e-12, maxiter=10000, rtol=1e-6
    )
    assert torch.equal(x_default, x_explicit)


@pytest.mark.parametrize("method", ["cg", "bicgstab", "gmres"])
def test_batch_same_layout_explicit_rtol_matches_single_solve(method):
    """Passing rtol=1e-10 matches single-solve spsolve on the PyTorch backend."""
    val_batch, row, col, shape, b_batch = _tridiag_batch(n=150, batch_size=2, scale_b=1e3)
    x_batch = spsolve_batch_same_layout(
        val_batch, row, col, shape, b_batch, method=method, atol=1e-12, maxiter=10000, rtol=1e-10
    )
    for i in range(val_batch.size(0)):
        A_i = SparseTensor(val_batch[i], row, col, shape)
        res = (A_i @ x_batch[i] - b_batch[i]).norm().item()
        bnorm = b_batch[i].norm().item()
        assert res / bnorm < 1e-9, f"{method} batch {i}: rel res {res/bnorm:.2e} >= 1e-9"

        x_single = spsolve(
            val_batch[i], row, col, shape, b_batch[i],
            backend="pytorch", method=method, atol=1e-12, maxiter=10000, rtol=1e-10,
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


@pytest.mark.parametrize("method", ["cg", "bicgstab"])
def test_batch_same_layout_explicit_rtol_takes_effect_forward_and_backward(method):
    """Explicit rtol controls both forward accuracy and backward (adjoint) gradient accuracy."""
    val_batch, row, col, shape, b_batch = _tridiag_batch(n=150, batch_size=2, scale_b=1e2)
    x_loose = spsolve_batch_same_layout(
        val_batch, row, col, shape, b_batch,
        method=method, atol=0.0, rtol=1e-3, maxiter=10000,
    )
    x_tight = spsolve_batch_same_layout(
        val_batch, row, col, shape, b_batch,
        method=method, atol=0.0, rtol=1e-12, maxiter=10000,
    )
    A0 = SparseTensor(val_batch[0], row, col, shape)
    rel_loose = (A0 @ x_loose[0] - b_batch[0]).norm().item() / b_batch[0].norm().item()
    rel_tight = (A0 @ x_tight[0] - b_batch[0]).norm().item() / b_batch[0].norm().item()
    assert rel_tight < 1e-11
    assert rel_loose > 1e-6

    # Backward rtol verification: on n=200 tridiagonal, rtol=1e-12 must yield
    # gradient error < 1e-10 vs dense (dropping rtol in backward falls back to
    # rtol=1e-6 and stops ~60 iterations early with gradient error ~1e-6).
    val_g, row_g, col_g, shape_g, b_g = _tridiag_batch(n=200, batch_size=2, scale_b=1.0)
    val_g = val_g.clone().requires_grad_(True)
    b_g = b_g.clone().requires_grad_(True)
    x_g = spsolve_batch_same_layout(
        val_g, row_g, col_g, shape_g, b_g,
        method=method, atol=1e-14, rtol=1e-12, maxiter=10000,
    )
    g_w = torch.Generator().manual_seed(99)
    w = torch.randn(x_g.shape, generator=g_w, dtype=torch.float64)
    (x_g * w).sum().backward()

    # Dense autograd reference
    n_g = shape_g[0]
    A_dense = torch.zeros(2, n_g, n_g, dtype=torch.float64)
    A_dense[:, row_g, col_g] = val_g.detach()
    A_dense.requires_grad_(True)
    b_ref = b_g.detach().clone().requires_grad_(True)
    x_ref = torch.linalg.solve(A_dense, b_ref)
    (x_ref * w).sum().backward()
    gval_ref = A_dense.grad[:, row_g, col_g]

    rel_gval = (val_g.grad - gval_ref).norm().item() / gval_ref.norm().item()
    rel_gb = (b_g.grad - b_ref.grad).norm().item() / b_ref.grad.norm().item()
    assert rel_gval < 1e-10, f"{method} backward val grad rel err {rel_gval:.2e} >= 1e-10"
    assert rel_gb < 1e-10, f"{method} backward b grad rel err {rel_gb:.2e} >= 1e-10"


def test_parallel_batch_solver_forwards_rtol():
    """ParallelBatchSolver.solve forwards rtol to spsolve_batch_same_layout."""
    val_batch, row, col, shape, b_batch = _tridiag_batch(n=150, batch_size=2, scale_b=1e2)
    solver = ParallelBatchSolver(row, col, shape, method="cg", device="cpu")
    x_tight = solver.solve(val_batch, b_batch, atol=0.0, rtol=1e-12, maxiter=10000)
    x_loose = solver.solve(val_batch, b_batch, atol=0.0, rtol=1e-3, maxiter=10000)
    A0 = SparseTensor(val_batch[0], row, col, shape)
    rel_tight = (A0 @ x_tight[0] - b_batch[0]).norm().item() / b_batch[0].norm().item()
    rel_loose = (A0 @ x_loose[0] - b_batch[0]).norm().item() / b_batch[0].norm().item()
    assert rel_tight < 1e-11
    assert rel_loose > 1e-6
