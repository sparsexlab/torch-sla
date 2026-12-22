"""Tests for the STRUMPACK direct-solver backend (``backend="strumpack"``).

Two layers:

1. **Adapter / autograd logic** -- runs everywhere. We inject a faithful
   stand-in for the optional ``torch_strumpack`` package at the module boundary
   (``strumpack_backend._ts``), modelling the exact semantics of
   ``sparsexlab/torch-strumpack@4ab4cde`` (``src/strumpack_ext.cpp`` and
   ``torch_strumpack/_core.py``): real ``float64``-only C++ solver (inputs
   cast via ``.to(torch.float64)``, outputs cast back to ``(fac.device,
   fac.dtype)``), and ``solve_transpose`` lazily building and factoring
   ``A^T`` a second time. All ``torch_sla/backends/strumpack_backend.py``
   wrapper functions (including ``_check_real``) execute directly.

2. **Real STRUMPACK smoke test** -- skipped unless a torch-strumpack wheel with
   the compiled extension is installed (the cpu / cuda / rocm path).
"""
from __future__ import annotations

import types

import pytest
import torch

from torch_sla import (
    ParallelBatchSolver,
    SparseTensor,
    solve,
    spsolve,
    spsolve_batch_different_layout,
    spsolve_batch_same_layout,
)
from torch_sla.backends import is_strumpack_available


def _spd(n, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    M = torch.randn(n, n, generator=g, dtype=torch.float64)
    return (M @ M.t() + n * torch.eye(n, dtype=torch.float64)).to(dtype)


# --------------------------------------------------------------------------- #
# 1. Adapter + autograd, against a faithful torch_strumpack@4ab4cde stand-in
# --------------------------------------------------------------------------- #
@pytest.fixture
def strumpack_stand_in(monkeypatch):
    """Inject a stand-in for ``torch_strumpack`` at ``strumpack_backend._ts``.

    Faithfully mirrors ``sparsexlab/torch-strumpack@4ab4cde``:
    - ``_np_csr`` / ``solve`` cast via ``.detach().cpu().to(torch.float64).numpy()``
      (no complex guard inside ``torch_strumpack``; real ``double`` only).
    - ``_back`` casts solutions back to ``(fac.device, fac.dtype)``.
    - ``solve_transpose`` lazily transposes CSR and calls ``factorize`` a second
      time (incrementing ``stats["factorize"]``).
    """
    sp = pytest.importorskip("scipy.sparse")
    spla = pytest.importorskip("scipy.sparse.linalg")

    stats = {"factorize": 0, "solve": 0, "solve_transpose": 0}

    def _np_csr(crow, col, values):
        return (
            crow.detach().cpu().numpy().astype("int32"),
            col.detach().cpu().numpy().astype("int32"),
            values.detach().cpu().to(torch.float64).numpy(),
        )

    def _require_c_contig(arr, name):
        # Match nanobind's nb::c_contig requirement in src/strumpack_ext.cpp:22-23.
        if not arr.flags.c_contiguous:
            raise TypeError(f"{name} must be C-contiguous (matching nanobind nb::c_contig)")
        return arr

    def _ext_factorize(indptr, indices, data, n):
        _require_c_contig(indptr, "indptr")
        _require_c_contig(indices, "indices")
        _require_c_contig(data, "data")
        stats["factorize"] += 1
        A = sp.csr_matrix((data, indices, indptr), shape=(n, n))
        return spla.splu(A.tocsc())

    class _Factorization:
        def __init__(self, ef, crow, col, values, n):
            self._ef = ef
            self.crow, self.col, self.values, self.n = crow, col, values, n
            self.dtype, self.device = values.dtype, values.device
            self._ef_t = None

    def _back(x, fac):
        return torch.from_numpy(x).to(device=fac.device, dtype=fac.dtype)

    def factor(crow, col, values, n):
        indptr, indices, data = _np_csr(crow, col, values)
        return _Factorization(_ext_factorize(indptr, indices, data, n), crow, col, values, n)

    def solve_fn(fac, b):
        stats["solve"] += 1
        b_np = _require_c_contig(b.detach().cpu().to(torch.float64).numpy(), "b")
        x = fac._ef.solve(b_np)
        return _back(x, fac)

    def solve_transpose(fac, b):
        stats["solve_transpose"] += 1
        if fac._ef_t is None:
            At = (
                torch.sparse_csr_tensor(fac.crow, fac.col, fac.values, (fac.n, fac.n))
                .to_sparse_coo()
                .t()
                .coalesce()
                .to_sparse_csr()
            )
            indptr, indices, data = _np_csr(At.crow_indices(), At.col_indices(), At.values())
            fac._ef_t = _ext_factorize(indptr, indices, data, fac.n)
        b_np = _require_c_contig(b.detach().cpu().to(torch.float64).numpy(), "b")
        x = fac._ef_t.solve(b_np)
        return _back(x, fac)

    fake_mod = types.ModuleType("torch_strumpack")
    fake_mod.is_available = lambda: True
    fake_mod.factor = factor
    fake_mod.solve = solve_fn
    fake_mod.solve_transpose = solve_transpose

    import torch_sla.backends as backends_pkg
    import torch_sla.backends.strumpack_backend as spb

    monkeypatch.setattr(spb, "_ts", fake_mod)
    monkeypatch.setattr(backends_pkg, "_strumpack_available", None)
    return stats


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_strumpack_forward(strumpack_stand_in, dtype):
    n = 8
    A = _spd(n, dtype=dtype)
    b = torch.randn(n, dtype=dtype)
    x = solve(SparseTensor.from_dense(A), b, backend="strumpack")
    assert x.dtype == dtype
    atol = 1e-5 if dtype == torch.float32 else 1e-9
    assert torch.allclose(x, torch.linalg.solve(A, b), atol=atol)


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_strumpack_batched_backward_factors_once_and_matches_single(strumpack_stand_in, dtype):
    """Batched STRUMPACK backward uses the same transpose convention as single
    solve: swaps (col, row), factors A^T once per system, and calls solve()
    (never solve_transpose(), which would factor a second time)."""
    g = torch.Generator().manual_seed(7)
    n, B = 6, 2
    # Nonsymmetric invertible matrices so A != A^T and wrong transpose would fail.
    M0 = (
        torch.randn(n, n, generator=g, dtype=torch.float64)
        + 4.0 * torch.eye(n, dtype=torch.float64)
    ).to(dtype)
    M1 = (
        torch.randn(n, n, generator=g, dtype=torch.float64)
        + 5.0 * torch.eye(n, dtype=torch.float64)
    ).to(dtype)
    idx = torch.ones((n, n), dtype=torch.bool).nonzero(as_tuple=False).t()
    row, col = idx[0], idx[1]
    val_batch = torch.stack([M0[row, col], M1[row, col]]).requires_grad_(True)
    b_batch = torch.randn(B, n, generator=g, dtype=torch.float64).to(dtype).requires_grad_(True)

    strumpack_stand_in["factorize"] = 0
    strumpack_stand_in["solve"] = 0
    strumpack_stand_in["solve_transpose"] = 0

    x_batch = spsolve_batch_same_layout(
        val_batch, row, col, (n, n), b_batch, method="strumpack"
    )
    assert x_batch.dtype == dtype
    assert strumpack_stand_in["factorize"] == B
    assert strumpack_stand_in["solve"] == B
    assert strumpack_stand_in["solve_transpose"] == 0

    w = torch.randn(B, n, generator=g, dtype=torch.float64).to(dtype)
    (x_batch * w).sum().backward()
    # Backward must factor A^T exactly once per batch element and never call solve_transpose.
    assert strumpack_stand_in["factorize"] == 2 * B
    assert strumpack_stand_in["solve"] == 2 * B
    assert strumpack_stand_in["solve_transpose"] == 0

    # Compare against single solve (STRUMPACK) and dense autograd reference.
    rtol = 1e-4 if dtype == torch.float32 else 1e-10
    atol = 1e-5 if dtype == torch.float32 else 1e-12
    for i, Mi in enumerate([M0, M1]):
        vi = Mi[row, col].clone().requires_grad_(True)
        bi = b_batch.detach()[i].clone().requires_grad_(True)
        xi = spsolve(vi, row, col, (n, n), bi, backend="strumpack", method="lu")
        (xi * w[i]).sum().backward()
        torch.testing.assert_close(x_batch.detach()[i], xi.detach(), rtol=rtol, atol=atol)
        torch.testing.assert_close(val_batch.grad[i], vi.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(b_batch.grad[i], bi.grad, rtol=rtol, atol=atol)

    A_dense = torch.stack([M0.double(), M1.double()]).clone().requires_grad_(True)
    b_ref = b_batch.detach().double().clone().requires_grad_(True)
    x_ref = torch.linalg.solve(A_dense, b_ref)
    (x_ref * w.double()).sum().backward()
    torch.testing.assert_close(x_batch.detach(), x_ref.detach().to(dtype), rtol=rtol, atol=atol)
    torch.testing.assert_close(b_batch.grad, b_ref.grad.to(dtype), rtol=rtol, atol=atol)
    g_ref = torch.stack([A_dense.grad[0, row, col], A_dense.grad[1, row, col]]).to(dtype)
    torch.testing.assert_close(val_batch.grad, g_ref, rtol=rtol, atol=atol)


def _hpd(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    M = torch.randn(n, n, generator=g, dtype=torch.complex128)
    return M @ M.conj().t() + n * torch.eye(n, dtype=torch.complex128)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_strumpack_refuses_complex_on_all_routes(strumpack_stand_in, dtype):
    """STRUMPACK refuses complex inputs through every entry point and direct
    wrapper (running real strumpack_backend.py code, never touching _ext)."""
    from torch_sla.backends import strumpack_backend as spb

    n = 5
    A = _hpd(n).to(dtype)
    idx = A.nonzero(as_tuple=False).t()
    row, col = idx[0], idx[1]
    val = A[row, col]
    b = torch.randn(n, dtype=dtype)
    real_val = val.real.clone()
    real_b = b.real.clone()

    strumpack_stand_in["factorize"] = 0

    # Single solve routes
    with pytest.raises(TypeError, match="complex"):
        solve(SparseTensor(val, row, col, (n, n)), b, backend="strumpack")
    with pytest.raises(TypeError, match="complex"):
        SparseTensor(val, row, col, (n, n)).solve(b, backend="strumpack")
    with pytest.raises(TypeError, match="complex"):
        spsolve(val, row, col, (n, n), b, backend="strumpack", method="lu")

    # Batched solve routes (same layout, different layout, ParallelBatchSolver)
    with pytest.raises(TypeError, match="complex"):
        spsolve_batch_same_layout(val[None], row, col, (n, n), b[None], method="strumpack")
    with pytest.raises(TypeError, match="complex"):
        spsolve_batch_same_layout(real_val[None], row, col, (n, n), b[None], method="strumpack")
    with pytest.raises(TypeError, match="complex"):
        spsolve_batch_same_layout(val[None], row, col, (n, n), real_b[None], method="strumpack")
    with pytest.raises(TypeError, match="complex"):
        spsolve_batch_different_layout([(val, row, col, (n, n))], [b], method="strumpack")
    with pytest.raises(TypeError, match="complex"):
        ParallelBatchSolver(row, col, (n, n), method="strumpack", device="cpu").solve(
            val[None], b[None]
        )

    # Factorization object refuses strumpack cleanly (unsupported backend)
    with pytest.raises(ValueError, match="strumpack"):
        SparseTensor(val, row, col, (n, n)).factorize(backend="strumpack")

    # Direct strumpack_backend.py wrapper functions (exercises real wrapper code)
    with pytest.raises(TypeError, match="complex"):
        spb._coo_to_csr(val, row, col, (n, n))
    crow, ccol, cvals_real = spb._coo_to_csr(real_val, row, col, (n, n))
    with pytest.raises(TypeError, match="complex"):
        spb.factor(crow, ccol, val, n)
    assert strumpack_stand_in["factorize"] == 0  # never called extension with complex!

    fac = spb.factor(crow, ccol, cvals_real, n)
    with pytest.raises(TypeError, match="complex"):
        spb.solve(fac, b)
    with pytest.raises(TypeError, match="complex"):
        spb.solve_transpose(fac, b)

    # backend="auto" on complex input must NOT select strumpack; succeeds accurately
    x_auto = solve(SparseTensor(val, row, col, (n, n)), b, backend="auto")
    rtol = 1e-4 if dtype == torch.complex64 else 1e-10
    torch.testing.assert_close(x_auto, torch.linalg.solve(A, b), rtol=rtol, atol=1e-5)


def test_strumpack_refuses_complex_even_without_extension(monkeypatch):
    """Complex refusal in spsolve happens before is_strumpack_available()."""
    import torch_sla.backends as backends_pkg
    import torch_sla.backends.strumpack_backend as spb

    monkeypatch.setattr(spb, "_ts", None)
    monkeypatch.setattr(backends_pkg, "_strumpack_available", False)

    A = _hpd(4)
    idx = A.nonzero(as_tuple=False).t()
    row, col = idx[0], idx[1]
    val = A[row, col]
    b = torch.randn(4, dtype=torch.complex128)
    with pytest.raises(TypeError, match="complex"):
        spsolve(val, row, col, (4, 4), b, backend="strumpack", method="lu")
    with pytest.raises(TypeError, match="complex"):
        spsolve_batch_same_layout(val[None], row, col, (4, 4), b[None], method="strumpack")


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
