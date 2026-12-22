"""Regression tests for SparseTensor structural predicates and _PAIRING_CACHE.

Covers:
* Exact detection of in-place value edits, ``.data`` edits/reassignments, and
  shared NumPy buffer edits in ``is_symmetric``, ``is_hermitian``, and
  ``is_positive_definite`` (``gershgorin``, ``cholesky``, ``eigenvalue``).
* Tolerance arguments (``atol``, ``rtol``) and ``method`` arguments never
  returning a verdict cached for another tolerance or method.
* Exact ``_PAIRING_CACHE`` verification against index clones (``.data`` and
  shared NumPy buffer edits to ``row_indices`` / ``col_indices``).
* Exact-verified caching for the dense ``cholesky`` / ``eigenvalue`` modes of
  ``is_positive_definite`` (hits on unchanged matrices, no autograd graph
  retention, no mutation corruption of returned tensors).
* End-to-end ``SparseTensor.solve`` with default ``matrix_type`` after in-place
  value edits turning an SPD matrix into an asymmetric / indefinite one (CPU
  PyTorch backend and CUDA cuDSS backend).
"""
from __future__ import annotations

import gc
import weakref

import pytest
import torch

from torch_sla import SparseTensor
from torch_sla.backends import is_cudss_available
from torch_sla.sparse_tensor.structural import _PAIRING_CACHE


needs_cudss = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_cudss_available()),
    reason="CUDA + cuDSS not available",
)


def _tridiagonal_spd(n: int = 8, dtype=torch.float64, device="cpu"):
    i = torch.arange(n, dtype=torch.int64, device=device)
    val = torch.cat([
        torch.full((n,), 4.0, dtype=dtype, device=device),
        torch.full((n - 1,), -1.0, dtype=dtype, device=device),
        torch.full((n - 1,), -1.0, dtype=dtype, device=device),
    ])
    row = torch.cat([i, i[:-1], i[1:]])
    col = torch.cat([i, i[1:], i[:-1]])
    return val, row, col, (n, n)


def _rel_err(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x - ref).norm() / ref.norm())


# =====================================================================
# In-place, .data, and NumPy value edits on structural predicates
# =====================================================================
@pytest.mark.parametrize("edit_kind", ["inplace", "dot_data", "dot_data_reassign", "numpy"])
def test_structural_predicates_detect_value_edits(edit_kind):
    val0, row, col, shape = _tridiagonal_spd(n=6)
    if edit_kind == "numpy":
        arr = val0.numpy().copy()
        val = torch.from_numpy(arr)
    else:
        val = val0.clone()
        arr = None
    A = SparseTensor(val, row, col, shape)
    assert A.is_symmetric().item() is True
    assert A.is_hermitian().item() is True
    assert A.is_positive_definite(method="gershgorin").item() is True
    assert A.is_positive_definite(method="cholesky").item() is True
    assert A.is_positive_definite(method="eigenvalue").item() is True

    # Break symmetry and positive definiteness in place.
    if edit_kind == "inplace":
        A.values[6] = 100.0
        A.values[0] = -2.0
    elif edit_kind == "dot_data":
        A.values.data[6] = 100.0
        A.values.data[0] = -2.0
    elif edit_kind == "dot_data_reassign":
        new_v = A.values.detach().clone()
        new_v[6] = 100.0
        new_v[0] = -2.0
        A.values.data = new_v
    else:
        arr[6] = 100.0
        arr[0] = -2.0

    assert A.is_symmetric().item() is False
    assert A.is_hermitian().item() is False
    assert A.is_positive_definite(method="gershgorin").item() is False
    assert A.is_positive_definite(method="cholesky").item() is False
    assert A.is_positive_definite(method="eigenvalue").item() is False


def test_is_hermitian_detects_complex_in_place_edit():
    val = torch.tensor([4.0 + 0j, 1.0 + 2.0j, 1.0 - 2.0j, 4.0 + 0j], dtype=torch.complex128)
    row = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    col = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    A = SparseTensor(val, row, col, (2, 2))
    assert A.is_hermitian().item() is True
    assert A.is_symmetric().item() is False

    # Make diagonal imaginary -> no longer Hermitian.
    A.values[0] = 4.0 + 1.0j
    assert A.is_hermitian().item() is False


# =====================================================================
# Tolerance and method arguments are never conflated
# =====================================================================
def test_is_symmetric_and_is_hermitian_respect_tolerances():
    val = torch.tensor([4.0, -1.0, -1.0 + 1e-3, 4.0], dtype=torch.float64)
    row = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    col = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    A = SparseTensor(val, row, col, (2, 2))

    assert A.is_symmetric(atol=1e-2).item() is True
    assert A.is_symmetric(atol=1e-8).item() is False
    assert A.is_symmetric(atol=0.0, rtol=1e-2).item() is True
    assert A.is_symmetric(atol=0.0, rtol=1e-6).item() is False

    cval = torch.tensor([4.0 + 0j, -1.0 + 1j, -1.0 - 1j + 1e-3j, 4.0 + 0j], dtype=torch.complex128)
    Ac = SparseTensor(cval, row, col, (2, 2))
    assert Ac.is_hermitian(atol=1e-2).item() is True
    assert Ac.is_hermitian(atol=1e-8).item() is False


def test_is_positive_definite_respects_method_argument():
    # SPD matrix (eigenvalues 7, 1, 1) that is NOT diagonally dominant (3 < 2 + 2):
    # Gershgorin returns False, Cholesky and eigenvalue return True.
    dense = torch.tensor(
        [[3.0, 2.0, 2.0], [2.0, 3.0, 2.0], [2.0, 2.0, 3.0]],
        dtype=torch.float64,
    )
    A = SparseTensor.from_dense(dense)
    assert A.is_positive_definite(method="gershgorin").item() is False
    assert A.is_positive_definite(method="cholesky").item() is True
    assert A.is_positive_definite(method="eigenvalue").item() is True
    # Calling gershgorin again after cholesky/eigenvalue still returns Gershgorin's verdict.
    assert A.is_positive_definite(method="gershgorin").item() is False


def test_dense_pd_cache_hits_and_does_not_retain_grad_or_corrupt_return(monkeypatch):
    val, row, col, shape = _tridiagonal_spd(n=6)

    def make_with_grad():
        leaf = val.clone().requires_grad_(True)
        A = SparseTensor(leaf * 1.0, row, col, shape)
        assert A.is_positive_definite(method="cholesky").item() is True
        return A, weakref.ref(leaf)

    A, leaf_ref = make_with_grad()
    # A.values holds leaf*1.0, so clear A.values to confirm the cache clone
    # itself holds no reference to the autograd graph.
    cached_clone = A._is_positive_definite_cache[0]
    assert not cached_clone.requires_grad and cached_clone.grad_fn is None
    del A
    gc.collect()
    assert leaf_ref() is None

    # Verify cache hit skips recomputing _check_pd_cholesky on an unchanged matrix
    # and mutating the returned bool tensor cannot corrupt the cached verdict.
    A2 = SparseTensor(val.clone(), row, col, shape)
    calls = 0
    orig = SparseTensor._check_pd_cholesky

    def spy(self):
        nonlocal calls
        calls += 1
        return orig(self)

    monkeypatch.setattr(SparseTensor, "_check_pd_cholesky", spy)
    r1 = A2.is_positive_definite(method="cholesky")
    assert r1.item() is True and calls == 1
    r1.fill_(False)  # mutate returned tensor in place
    r2 = A2.is_positive_definite(method="cholesky")
    assert r2.item() is True and calls == 1

    # force_recompute bypasses the cache.
    r3 = A2.is_positive_definite(method="cholesky", force_recompute=True)
    assert r3.item() is True and calls == 2

    # Gershgorin never populates _is_positive_definite_cache.
    A3 = SparseTensor(val.clone(), row, col, shape)
    assert A3.is_positive_definite(method="gershgorin").item() is True
    assert A3._is_positive_definite_cache is None

    # Warming dense cholesky inside inference_mode stores a plain tensor.
    A4 = SparseTensor(val.clone(), row, col, shape)
    with torch.inference_mode():
        assert A4.is_positive_definite(method="cholesky").item() is True
    assert not A4._is_positive_definite_cache[3]["cholesky"].is_inference()
    r_out = A4.is_positive_definite(method="cholesky")
    assert not r_out.is_inference()
    r_out.fill_(False)
    assert A4.is_positive_definite(method="cholesky").item() is True


# =====================================================================
# _PAIRING_CACHE exact verification (.data and NumPy index edits)
# =====================================================================
@pytest.mark.parametrize("edit_kind", ["dot_data", "dot_data_reassign", "numpy"])
def test_pairing_cache_detects_non_versioned_index_edits(edit_kind):
    _PAIRING_CACHE.clear()
    val, row0, col0, shape = _tridiagonal_spd(n=8)
    n = shape[0]
    row = row0.clone()
    if edit_kind == "numpy":
        col_np = col0.numpy().copy()
        col = torch.from_numpy(col_np)
    else:
        col = col0.clone()
        col_np = None

    # Warm _PAIRING_CACHE with symmetric pattern.
    assert SparseTensor(val, row, col, shape).is_symmetric().item() is True
    assert len(_PAIRING_CACHE) == 1

    # Mutate entry (0, 1) -> (0, 2) without moving _version.
    if edit_kind == "dot_data":
        col.data[n] = 2
    elif edit_kind == "dot_data_reassign":
        new_col = col.detach().clone()
        new_col[n] = 2
        col.data = new_col
    else:
        col_np[n] = 2

    # Must detect the pattern change automatically (no force_recompute needed).
    assert SparseTensor(val, row, col, shape).is_symmetric().item() is False
    assert SparseTensor(val, row, col, shape).is_hermitian().item() is False
    _PAIRING_CACHE.clear()


# =====================================================================
# End-to-end solve() after in-place value edits (CPU + CUDA/cuDSS)
# =====================================================================
def test_solve_cpu_pytorch_after_in_place_edit_breaks_spd():
    """After an SPD matrix is edited in place into a strongly asymmetric,
    indefinite matrix, A.solve(b, backend='pytorch') with default method='auto'
    and matrix_type=None must re-inspect and pick BiCGStab rather than failing
    in CG."""
    val, row, col, shape = _tridiagonal_spd(n=8)
    A = SparseTensor(val, row, col, shape)
    b = torch.ones(8, dtype=torch.float64)

    x1 = A.solve(b, backend="pytorch")
    assert _rel_err(x1, torch.linalg.solve(A.to_dense(), b)) < 1e-8

    # Turn A into a strongly asymmetric, indefinite matrix in place.
    A.values[8] = 100.0   # (0, 1) = 100 while (1, 0) = -1
    A.values[0] = -2.0    # negative diagonal
    x2 = A.solve(b, backend="pytorch")
    ref2 = torch.linalg.solve(A.to_dense(), b)
    assert _rel_err(x2, ref2) < 1e-8


@pytest.mark.cuda
@needs_cudss
def test_solve_cuda_cudss_after_in_place_edit_breaks_spd():
    """On CUDA with cuDSS (default backend/method/matrix_type), editing an SPD
    matrix in place into an asymmetric (still diagonally positive) or
    indefinite matrix must not reuse stale SPD/Cholesky verdicts."""
    val, row, col, shape = _tridiagonal_spd(n=12, device="cuda")
    A = SparseTensor(val, row, col, shape)
    b = torch.ones(12, dtype=torch.float64, device="cuda")

    x1 = A.solve(b, backend="cudss")
    assert _rel_err(x1, torch.linalg.solve(A.to_dense(), b)) < 1e-10

    # Asymmetric edit: stale Cholesky would silently read one triangle and return
    # the wrong answer with no error.
    A.values[12] = 50.0   # (0, 1) = 50 while (1, 0) = -1
    x2 = A.solve(b, backend="cudss")
    assert _rel_err(x2, torch.linalg.solve(A.to_dense(), b)) < 1e-10

    # Indefinite edit: stale Cholesky would fail with CudssFactorizationError.
    A.values[0] = -2.0
    x3 = A.solve(b, backend="cudss")
    assert _rel_err(x3, torch.linalg.solve(A.to_dense(), b)) < 1e-10
