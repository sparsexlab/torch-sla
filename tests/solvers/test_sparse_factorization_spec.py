"""Specification tests for ``SparseTensor.factorize()`` / ``SparseFactorization`` (PR 1).

Written by the verifier from section 6 of the design ``torch-sla-factor-reuse-design``
(with the clarifications C5, C6, C8, C15 and C17 of section 12), independently of the
implementation. Suite B runs on the CPU against the SciPy engine (real numerics); the
tests parameterised with ``cudss`` and the ones marked ``needs_cudss`` are suite C and
run against the real cuDSS. Gradients are checked by ``gradcheck`` / ``gradgradcheck``
through class-preserving parameterisations ``theta -> A(theta)`` (section 6.3) and
against dense references differentiated by autograd.

Readings of the specification that are not spelled out are marked "Reading:" in the
docstring of the test that relies on them.
"""
from __future__ import annotations

import gc
import os
import sys
import threading
import time
import weakref

import pytest
import torch

import torch_sla
from torch_sla import SparseTensor
from torch_sla.backends import is_cudss_available, nvmath_backend

_BACKENDS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backends")
if _BACKENDS_DIR not in sys.path:
    sys.path.insert(0, _BACKENDS_DIR)
import _cudss_standin as standin  # noqa: E402

_FEATURE = (hasattr(torch_sla, "SparseFactorization") and hasattr(torch_sla, "CUDSS_CACHE")
            and hasattr(nvmath_backend, "CudssEngine"))
pytestmark = pytest.mark.skipif(not _FEATURE, reason="feature not implemented yet")

_CUDSS_OK = torch.cuda.is_available() and is_cudss_available()
needs_cudss = pytest.mark.skipif(not _CUDSS_OK, reason="needs CUDA and cuDSS (nvmath-python)")
DEVICES = [pytest.param("cpu", id="scipy"), pytest.param("cuda", id="cudss", marks=needs_cudss)]
BACKEND = {"cpu": "scipy", "cuda": "cudss"}
TOL = {"cpu": 1e-12, "cuda": 1e-10}
NONDET = {"cpu": 0.0, "cuda": 1e-10}      # cuDSS solves are not bitwise reproducible (section 2.2)

f32, f64, c64, c128 = torch.float32, torch.float64, torch.complex64, torch.complex128
_SCIPY_INFO_KEYS = ("matrix_type", "n", "nnz", "factor_nnz", "generation")
_ENGINE_INFO_KEYS = ("matrix_type", "n", "nnz", "factor_nnz", "npivots", "device_memory_bytes",
                     "generation", "analysis_seconds", "factorization_seconds", "has_twin")

# (kind, value dtype, matrix_type): real general, real symmetric (indefinite), real SPD,
# complex Hermitian (indefinite), complex HPD, complex symmetric, complex general
GRAD_CASES = [
    ("general", f64, "general"),
    ("symmetric", f64, "symmetric"),
    ("spd", f64, "spd"),
    ("hermitian", c128, "hermitian"),
    ("hpd", c128, "hpd"),
    ("csym", c128, "symmetric"),
    ("general", c128, "general"),
]
GRAD_IDS = [f"{k}-{str(d)[6:]}" for k, d, _ in GRAD_CASES]


def _matrix(kind, dtype=f64, device="cpu", n=6, seed=0, grad=False):
    lay = standin.SystemLayout(n, seed=seed, device=device)
    params = [p.clone().requires_grad_(grad) for p in lay.theta0(kind, dtype, seed)]
    A = SparseTensor(lay.values(kind, params), lay.row, lay.col, (n, n))
    return A, lay, params


def _dense(A):
    return standin.dense(A.values, A.row_indices, A.col_indices, A.sparse_shape[0])


def _rhs(n, k=None, dtype=f64, device="cpu", seed=7):
    return standin.rhs(n, k, dtype, seed, device=device)


def _loss(x, w):
    return (x * w).real.sum() + 0.5 * (x.abs() ** 2).sum()


@pytest.fixture(autouse=True)
def _clean_cuda_cache():
    """``SparseFactorization`` never uses ``CUDSS_CACHE`` (section 6), but an out-of-memory
    retry clears it (C8): start and end every test with an empty cache on the GPU."""
    if _FEATURE and _CUDSS_OK:
        torch_sla.CUDSS_CACHE.clear()
    yield
    if _FEATURE and _CUDSS_OK:
        torch_sla.CUDSS_CACHE.clear()
        gc.collect()


# =====================================================================
# Construction and attributes (section 6, 6.1)
# =====================================================================

def test_exports():
    assert isinstance(torch_sla.SparseFactorization, type)
    assert callable(getattr(SparseTensor, "factorize", None))
    assert issubclass(torch_sla.CudssFactorizationError, torch_sla.CudssError)
    assert issubclass(torch_sla.CudssError, RuntimeError)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind,dtype,detected", [
    ("general", f64, "general"), ("symmetric", f64, "symmetric"), ("spd", f64, "spd"),
    ("hermitian", c128, "hermitian"), ("hpd", c128, "hpd"), ("csym", c128, "symmetric"),
    ("general", c128, "general")])
def test_factorize_detects_the_type_and_sets_the_attributes(device, kind, dtype, detected):
    """6 / 6.1: ``backend="auto"`` is SciPy on the CPU and cuDSS on CUDA; ``"auto"`` calls
    ``detect_matrix_type``; attributes and ``info()``."""
    A, lay, _ = _matrix(kind, dtype, device)
    assert A.detect_matrix_type() == detected
    fac = A.factorize()
    try:
        assert isinstance(fac, torch_sla.SparseFactorization)
        assert fac.backend == BACKEND[device] and fac.matrix_type == detected
        assert tuple(fac.shape) == (6, 6) and fac.dtype == dtype and fac.device == A.device
        assert fac.generation == 1 and fac.freed is False
        info = fac.info()
        keys = _SCIPY_INFO_KEYS if device == "cpu" else _ENGINE_INFO_KEYS
        assert set(keys) <= set(info)
        assert info["n"] == 6 and info["generation"] == 1
        if device == "cpu":
            assert info["matrix_type"] == detected and info["nnz"] == A.nnz
    finally:
        fac.free()


def test_factorize_validation():
    """6: the stated exception types."""
    A, lay, _ = _matrix("general")
    val, row, col = A.values, A.row_indices, A.col_indices
    with pytest.raises(ValueError):
        SparseTensor(val, row, col, (6, 7)).factorize()
    with pytest.raises(NotImplementedError):
        SparseTensor(torch.stack([val, val]), row, col, (2, 6, 6)).factorize()
    with pytest.raises(NotImplementedError):
        SparseTensor(val[:, None, None].expand(-1, 2, 2).clone(), row, col, (6, 6, 2, 2),
                     sparse_dim=(0, 1)).factorize()
    for dtype in (torch.float16, torch.int64):
        with pytest.raises(TypeError):
            SparseTensor(val.to(dtype), row, col, (6, 6)).factorize()
    with pytest.raises(ValueError):
        SparseTensor(val.to("meta"), row.to("meta"), col.to("meta"), (6, 6)).factorize(matrix_type="general")
    for backend in ("cudss", "banana", "pytorch"):
        with pytest.raises(ValueError):
            A.factorize(backend=backend)
    for matrix_type in ("banana", "lu", "cholesky"):
        with pytest.raises(ValueError):
            A.factorize(matrix_type=matrix_type)
    Ac, _, _ = _matrix("hpd", c128)
    with pytest.raises(ValueError, match="hpd"):
        Ac.factorize(matrix_type="spd")


def test_given_matrix_type_is_trusted_without_detection(monkeypatch):
    """6: "the caller's word is trusted (no check)"; on SciPy the factorisation is always LU
    of the full matrix, whatever the type."""
    A, lay, _ = _matrix("general")
    Ad = _dense(A)
    b = _rhs(6)

    def forbidden(*args, **kwargs):
        raise AssertionError("detection must not run when the type is given")

    for name in ("detect_matrix_type", "is_symmetric", "is_hermitian", "is_positive_definite"):
        monkeypatch.setattr(SparseTensor, name, forbidden)
    for matrix_type in ("general", "symmetric", "spd", "hermitian", "hpd"):
        with A.factorize(matrix_type=matrix_type) as fac:
            assert fac.matrix_type == matrix_type and fac.backend == "scipy"
            assert standin.rel_err(fac.solve(b), torch.linalg.solve(Ad, b)) < 1e-12


def test_singular_matrix_raises_at_construction():
    """6.4: a ``RuntimeError`` from ``splu`` (exactly singular matrix) propagates."""
    A, lay, _ = _matrix("general")
    with pytest.raises(RuntimeError):
        SparseTensor(torch.zeros_like(A.values), lay.row, lay.col, (6, 6)).factorize(matrix_type="general")


def test_lu_on_the_cpu_is_unchanged():
    """6: ``SparseTensor.lu()`` on the CPU still returns ``LUFactorization``."""
    A, _, _ = _matrix("general")
    lu = A.lu()
    assert isinstance(lu, torch_sla.LUFactorization)
    assert not isinstance(lu, torch_sla.SparseFactorization)


# =====================================================================
# solve: shapes and dtypes (6.2)
# =====================================================================

@pytest.mark.parametrize("device", DEVICES)
def test_solve_shapes(device):
    """6.2: ``[N]`` / ``[N, K]`` keep their shape; ``batched=True`` takes ``[..., N]`` (0, 1
    or 2 leading dimensions, empty batches); a square ``b`` shows rows versus columns."""
    n = 6
    A, _, _ = _matrix("general", f64, device, n)
    Ad = _dense(A)
    tol = TOL[device]
    with A.factorize() as fac:
        b = _rhs(n, None, device=device)
        x = fac.solve(b)
        assert x.shape == (n,) and standin.rel_err(x, torch.linalg.solve(Ad, b)) < tol
        B = _rhs(n, 3, device=device)
        X = fac.solve(B)
        assert X.shape == (n, 3) and standin.rel_err(X, torch.linalg.solve(Ad, B)) < tol
        assert fac.solve(torch.zeros(n, 0, dtype=f64, device=device)).shape == (n, 0)
        x = fac.solve(b, batched=True)
        assert x.shape == (n,) and standin.rel_err(x, torch.linalg.solve(Ad, b)) < tol
        Bb = _rhs(n, 4, device=device).t().contiguous()                       # [4, n]
        Xb = fac.solve(Bb, batched=True)
        assert Xb.shape == (4, n) and standin.rel_err(Xb, torch.linalg.solve(Ad, Bb.t()).t()) < tol
        B3 = _rhs(n, 6, device=device).t().reshape(2, 3, n)
        X3 = fac.solve(B3, batched=True)
        ref3 = torch.linalg.solve(Ad, B3.reshape(6, n).t()).t().reshape(2, 3, n)
        assert X3.shape == (2, 3, n) and standin.rel_err(X3, ref3) < tol
        for shape in ((0, n), (3, 0, n)):
            assert fac.solve(torch.zeros(*shape, dtype=f64, device=device), batched=True).shape == shape
        S = _rhs(n, n, device=device, seed=13)                                 # square b
        assert standin.rel_err(fac.solve(S), torch.linalg.solve(Ad, S)) < tol
        assert standin.rel_err(fac.solve(S, batched=True), torch.linalg.solve(Ad, S.t()).t()) < tol
        bad = [(torch.tensor(1.0, dtype=f64, device=device), False),
               (torch.tensor(1.0, dtype=f64, device=device), True),
               (_rhs(n + 1, None, device=device), False),
               (_rhs(n + 1, 2, device=device), False),
               (torch.zeros(n, 2, 2, dtype=f64, device=device), False),
               (torch.zeros(4, n + 1, dtype=f64, device=device), True)]
        for bb, batched in bad:
            with pytest.raises(ValueError):
                fac.solve(bb, batched=batched)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("matrix_dtype,b_dtype", [
    (f64, f64), (c128, c128), (c128, f64), (f64, c128), (f32, f32), (c64, c64), (c64, f32), (f32, c64)])
def test_solve_dtype_promotion(device, matrix_dtype, b_dtype):
    """6.2: the four combinations per precision; the result has the promoted dtype; the
    real-matrix / complex-``b`` case solves real and imaginary parts."""
    n = 6
    A, _, _ = _matrix("general", matrix_dtype, device, n)
    result = torch.promote_types(matrix_dtype, b_dtype)
    wide = c128 if result.is_complex else f64
    Ad = _dense(A).to(wide)
    tol = 1e-5 if result in (f32, c64) else TOL[device]
    with A.factorize() as fac:
        for b in (_rhs(n, None, b_dtype, device), _rhs(n, 3, b_dtype, device)):
            for adjoint in (False, True):
                x = fac.solve(b, adjoint=adjoint)
                assert x.dtype == result and x.shape == b.shape
                ref = torch.linalg.solve(Ad.mH if adjoint else Ad, b.to(wide))
                assert standin.rel_err(x, ref) < tol
        Bb = _rhs(n, 2, b_dtype, device).t().contiguous()
        Xb = fac.solve(Bb, batched=True)
        assert Xb.dtype == result
        assert standin.rel_err(Xb, torch.linalg.solve(Ad, Bb.to(wide).t()).t()) < tol


@pytest.mark.cuda
@pytest.mark.parametrize("device", DEVICES)
def test_solve_rejects_other_precisions_and_devices(device):
    """6.2: the precision of ``b`` must be the matrix's (``TypeError``); ``b`` on another
    device is a ``ValueError``."""
    n = 6
    A, _, _ = _matrix("general", f64, device, n)
    Ac, _, _ = _matrix("general", c128, device, n)
    with A.factorize() as fac, Ac.factorize() as facc:
        for f, bad_dtypes in ((fac, (f32, c64, torch.int64)), (facc, (f32, c64, torch.int64))):
            for dtype in bad_dtypes:
                with pytest.raises(TypeError):
                    f.solve(_rhs(n, None, f64, device).to(dtype))
        with pytest.raises(ValueError):
            fac.solve(_rhs(n).to("meta"))
        other = "cpu" if device == "cuda" else ("cuda" if torch.cuda.is_available() else None)
        if other is not None:
            with pytest.raises(ValueError):
                fac.solve(_rhs(n, None, f64, other))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind,dtype,mtype", GRAD_CASES + [("symmetric", f64, "hermitian"), ("spd", f64, "hpd")],
                         ids=GRAD_IDS + ["symmetric-as-hermitian", "spd-as-hpd"])
def test_forward_and_adjoint_solves(device, kind, dtype, mtype):
    """6 / 6.2: ``A x = b`` and ``A^H y = b`` for every class, ``[N]``, ``[N, K]`` and batched."""
    n = 6
    A, _, _ = _matrix(kind, dtype, device, n)
    Ad = _dense(A)
    with A.factorize(matrix_type=mtype) as fac:
        for adjoint in (False, True):
            M = Ad.mH if adjoint else Ad
            for b in (_rhs(n, None, dtype, device), _rhs(n, 3, dtype, device)):
                assert standin.rel_err(fac.solve(b, adjoint=adjoint), torch.linalg.solve(M, b)) < TOL[device]
            Bb = _rhs(n, 2, dtype, device).t().contiguous()
            ref = torch.linalg.solve(M, Bb.t()).t()
            assert standin.rel_err(fac.solve(Bb, batched=True, adjoint=adjoint), ref) < TOL[device]


@pytest.mark.parametrize("device", DEVICES)
def test_lazy_conjugate_and_negative_bits(device):
    """C5 / C6: values and right-hand sides with the lazy conjugate or negative bit."""
    n = 6
    A, lay, _ = _matrix("general", c128, device, n)
    Ad = _dense(A)
    Ac = SparseTensor(A.values.conj(), lay.row, lay.col, (n, n))
    Adc = Ad.conj().resolve_conj()
    b = _rhs(n, None, c128, device)
    with Ac.factorize(matrix_type="general") as fac:
        for bb in (b, _rhs(n, 2, c128, device)):
            for adjoint in (False, True):
                ref = torch.linalg.solve(Adc.mH if adjoint else Adc, bb.conj().resolve_conj())
                assert standin.rel_err(fac.solve(bb.conj(), adjoint=adjoint), ref) < TOL[device]
        v2 = A.values * (1.25 - 0.5j)
        fac.refactor(v2.conj())
        ref = torch.linalg.solve(standin.dense(v2, lay.row, lay.col, n).conj().resolve_conj(), b)
        assert standin.rel_err(fac.solve(b), ref) < TOL[device]
    Ar, lr, _ = _matrix("general", f64, device, n)
    Ard = _dense(Ar)
    with Ar.factorize(matrix_type="general") as fac:                    # C6: real matrix, b.conj()
        for bb in (b, _rhs(n, 2, c128, device)):
            for adjoint in (False, True):
                M = Ard.to(c128)
                ref = torch.linalg.solve(M.mH if adjoint else M, bb.conj().resolve_conj())
                assert standin.rel_err(fac.solve(bb.conj(), adjoint=adjoint), ref) < TOL[device]
    neg_view = getattr(torch, "_neg_view", None)
    if neg_view is not None:
        vn = neg_view(-Ar.values)
        assert vn.is_neg()
        br = _rhs(n, None, f64, device)
        with SparseTensor(vn, lr.row, lr.col, (n, n)).factorize(matrix_type="general") as fac:
            assert standin.rel_err(fac.solve(neg_view(-br)), torch.linalg.solve(Ard, br)) < TOL[device]


# =====================================================================
# refactor, free, context manager (6.1, 6.3, 6.4)
# =====================================================================

@pytest.mark.parametrize("device", DEVICES)
def test_refactor(device):
    """6.3: new values (a tensor or a ``SparseTensor`` of the same pattern) and equal values
    all run the numeric factorisation and increment ``generation``; ``refactor`` returns the
    object. Reading: a refused argument leaves the object usable (only a failing
    factorisation frees it)."""
    n = 6
    A, lay, _ = _matrix("general", f64, device, n)
    v0, row, col = A.values, A.row_indices, A.col_indices
    b = _rhs(n, None, f64, device)
    v1 = v0 * 1.5 + 0.1
    fac = A.factorize()
    try:
        assert fac.refactor(v1) is fac and fac.generation == 2
        ref1 = torch.linalg.solve(standin.dense(v1, row, col, n), b)
        assert standin.rel_err(fac.solve(b), ref1) < TOL[device]
        fac.refactor(v1.clone())
        assert fac.generation == 3
        fac.refactor(SparseTensor(v0, row, col, (n, n)))
        assert fac.generation == 4
        assert standin.rel_err(fac.solve(b), torch.linalg.solve(_dense(A), b)) < TOL[device]
        fac.refactor(SparseTensor(v1, row.clone(), col.clone(), (n, n)))
        assert fac.generation == 5
        assert standin.rel_err(fac.solve(b), ref1) < TOL[device]
        p = torch.randperm(v1.numel(), generator=torch.Generator().manual_seed(3)).to(device)
        value_errors = [SparseTensor(v1[p], row[p], col[p], (n, n)),
                        SparseTensor(v1, row, col, (n + 1, n + 1)),
                        SparseTensor(torch.stack([v1, v1]), row, col, (2, n, n)),
                        v1[:-1], torch.cat([v1, v1[:1]]), v1.to("meta")]
        for bad in value_errors:
            with pytest.raises(ValueError):
                fac.refactor(bad)
        for bad in (v1.to(f32), v1.to(c128)):
            with pytest.raises(TypeError):
                fac.refactor(bad)
        assert fac.generation == 5 and fac.freed is False
        assert standin.rel_err(fac.solve(b), ref1) < TOL[device]
    finally:
        fac.free()


def test_refactor_failure_frees_the_object_scipy():
    """6.3 / 6.4: a failing factorisation (``RuntimeError`` from ``splu``) frees the object."""
    A, lay, _ = _matrix("general")
    fac = A.factorize()
    with pytest.raises(RuntimeError):
        fac.refactor(torch.zeros_like(A.values))
    assert fac.freed is True
    with pytest.raises(RuntimeError):
        fac.solve(_rhs(6))
    with pytest.raises(RuntimeError):
        fac.refactor(A.values)


@pytest.mark.parametrize("device", DEVICES)
def test_free_and_context_manager(device):
    """6.1: ``free()`` is idempotent; ``solve`` / ``refactor`` on a freed object raise
    ``RuntimeError``; ``with A.factorize() as fac`` frees at exit."""
    A, _, _ = _matrix("general", f64, device)
    b = _rhs(6, None, f64, device)
    fac = A.factorize()
    fac.free()
    fac.free()
    assert fac.freed is True
    with pytest.raises(RuntimeError):
        fac.solve(b)
    with pytest.raises(RuntimeError):
        fac.refactor(A.values)
    with A.factorize() as fac2:
        assert isinstance(fac2, torch_sla.SparseFactorization) and fac2.freed is False
        assert standin.rel_err(fac2.solve(b), torch.linalg.solve(_dense(A), b)) < TOL[device]
    assert fac2.freed is True


# =====================================================================
# Gradients (6.3)
# =====================================================================

def _fac_fn(lay, kind, mtype, keep, **solve_kw):
    n = lay.n

    def f(*args):
        *params, b = args
        A = SparseTensor(lay.values(kind, params), lay.row, lay.col, (n, n))
        fac = A.factorize(matrix_type=mtype)
        keep.append(fac)                    # the factorisations stay alive for the backward passes
        return fac.solve(b, **solve_kw)

    return f


def _free_all(keep):
    for fac in keep:
        fac.free()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("nrhs", [None, 2])
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("kind,dtype,mtype", GRAD_CASES, ids=GRAD_IDS)
def test_gradcheck(device, kind, dtype, mtype, adjoint, nrhs):
    """6.3: ``gradcheck`` with respect to the values (class-preserving map) and ``b``."""
    lay = standin.SystemLayout(5, device=device)
    params = [p.clone().requires_grad_(True) for p in lay.theta0(kind, dtype)]
    b = _rhs(5, nrhs, dtype, device, seed=3).requires_grad_(True)
    keep = []
    try:
        assert torch.autograd.gradcheck(_fac_fn(lay, kind, mtype, keep, adjoint=adjoint), (*params, b),
                                        eps=1e-6, atol=1e-6, rtol=1e-4, nondet_tol=NONDET[device])
    finally:
        _free_all(keep)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("kind,dtype,mtype", [("general", c128, "general"), ("csym", c128, "symmetric"),
                                              ("hermitian", c128, "hermitian"), ("spd", f64, "spd"),
                                              ("general", f64, "general")])
def test_gradgradcheck(device, kind, dtype, mtype, adjoint):
    """6.3: the backward pass is written with differentiable operations (second derivatives)."""
    lay = standin.SystemLayout(5, device=device)
    params = [p.clone().requires_grad_(True) for p in lay.theta0(kind, dtype)]
    b = _rhs(5, 2, dtype, device, seed=3).requires_grad_(True)
    keep = []
    try:
        assert torch.autograd.gradgradcheck(_fac_fn(lay, kind, mtype, keep, adjoint=adjoint), (*params, b),
                                            eps=1e-6, atol=1e-5, rtol=1e-3, nondet_tol=NONDET[device])
    finally:
        _free_all(keep)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("kind,dtype,mtype", GRAD_CASES, ids=GRAD_IDS)
def test_gradients_match_dense_and_spsolve(device, kind, dtype, mtype, adjoint):
    """6.3 / 10 B / 10 C: solution and gradients against a dense solve differentiated by
    autograd, and (forward solves) against ``A.solve`` with the SciPy backend on the CPU and
    with the cached cuDSS path on CUDA."""
    n = 8
    lay = standin.SystemLayout(n, device=device)
    keep = []

    def grads(solve):
        params = [p.clone().requires_grad_(True) for p in lay.theta0(kind, dtype)]
        b = _rhs(n, 2, dtype, device, seed=3).requires_grad_(True)
        w = _rhs(n, 2, dtype, device, seed=11)
        x = solve(lay.values(kind, params), b)
        return x.detach(), torch.autograd.grad(_loss(x, w), params + [b])

    def via_factorization(v, b):
        fac = SparseTensor(v, lay.row, lay.col, (n, n)).factorize(matrix_type=mtype)
        keep.append(fac)
        return fac.solve(b, adjoint=adjoint)

    def via_dense(v, b):
        Ad = standin.dense(v, lay.row, lay.col, n)
        return torch.linalg.solve(Ad.mH if adjoint else Ad, b)

    try:
        x, g = grads(via_factorization)
        x_ref, g_ref = grads(via_dense)
        tol = 1e-10 if device == "cpu" else 1e-9
        assert standin.rel_err(x, x_ref) < TOL[device]
        for gi, gr in zip(g, g_ref):
            assert standin.rel_err(gi, gr) < tol
        if not adjoint:
            backend = "scipy" if device == "cpu" else "cudss"
            x_s, g_s = grads(lambda v, b: SparseTensor(v, lay.row, lay.col, (n, n)).solve(b, backend=backend))
            assert standin.rel_err(x, x_s) < TOL[device]
            for gi, gs in zip(g, g_s):
                assert standin.rel_err(gi, gs) < tol
    finally:
        _free_all(keep)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("kind,matrix_dtype,b_dtype,mtype", [
    ("general", f64, c128, "general"), ("spd", f64, c128, "spd"), ("general", c128, f64, "general"),
    ("hermitian", c128, f64, "hermitian"), ("csym", c128, f64, "symmetric")])
def test_mixed_dtype_gradients(device, kind, matrix_dtype, b_dtype, mtype, adjoint):
    """6.2: the promotion and the real / imaginary split are ordinary differentiable
    operations outside the autograd function: ``gradcheck`` and a dense reference."""
    n = 5
    lay = standin.SystemLayout(n, device=device)
    params = [p.clone().requires_grad_(True) for p in lay.theta0(kind, matrix_dtype)]
    b = _rhs(n, 2, b_dtype, device, seed=3).requires_grad_(True)
    keep = []
    try:
        fn = _fac_fn(lay, kind, mtype, keep, adjoint=adjoint)
        assert torch.autograd.gradcheck(fn, (*params, b), eps=1e-6, atol=1e-6, rtol=1e-4,
                                        nondet_tol=NONDET[device])
        w = _rhs(n, 2, c128, device, seed=11)
        g = torch.autograd.grad(_loss(fn(*params, b), w), params + [b])
        params_r = [p.detach().clone().requires_grad_(True) for p in params]
        b_r = b.detach().clone().requires_grad_(True)
        Ad = standin.dense(lay.values(kind, params_r), lay.row, lay.col, n).to(c128)
        x_r = torch.linalg.solve(Ad.mH if adjoint else Ad, b_r.to(c128))
        g_r = torch.autograd.grad(_loss(x_r, w), params_r + [b_r])
        for gi, gr in zip(g, g_r):
            assert gi.dtype == gr.dtype
            assert standin.rel_err(gi, gr) < (1e-10 if device == "cpu" else 1e-9)
    finally:
        _free_all(keep)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("shape", [(2, 5), (2, 1, 5)])
def test_batched_gradcheck(device, shape, adjoint):
    """6.2 / 6.3: ``batched=True`` right-hand sides."""
    lay = standin.SystemLayout(5, device=device)
    params = [p.clone().requires_grad_(True) for p in lay.theta0("general", c128)]
    b = _rhs(10, None, c128, device, seed=3)[: shape[0] * 5].reshape(shape).clone().requires_grad_(True)
    keep = []
    try:
        assert torch.autograd.gradcheck(_fac_fn(lay, "general", "general", keep, batched=True, adjoint=adjoint),
                                        (*params, b), eps=1e-6, atol=1e-6, rtol=1e-4, nondet_tol=NONDET[device])
    finally:
        _free_all(keep)


@pytest.mark.parametrize("device", DEVICES)
def test_no_graph_unless_needed(device):
    """6.3: no graph under ``torch.no_grad()`` or when neither ``b`` nor the values require
    grad; only the inputs that require grad receive gradients."""
    n = 6
    A, lay, _ = _matrix("general", c128, device, n)
    b = _rhs(n, None, c128, device)
    with A.factorize() as fac:
        x = fac.solve(b)
        assert x.requires_grad is False and x.grad_fn is None
        bg = b.clone().requires_grad_(True)
        x = fac.solve(bg)
        assert x.requires_grad is True
        (gb,) = torch.autograd.grad(_loss(x, b), [bg])
        assert gb.shape == b.shape
    Ag, lay, params = _matrix("general", c128, device, n, grad=True)
    with Ag.factorize() as fac:
        with torch.no_grad():
            x = fac.solve(b.clone().requires_grad_(True))
        assert x.requires_grad is False and x.grad_fn is None
        x = fac.solve(b)
        assert x.requires_grad is True
        g = torch.autograd.grad(_loss(x, b), params)
        assert all(gi is not None for gi in g)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("what", ["values", "rhs"])
def test_stale_graph_raises(device, what):
    """6.3: a backward pass through a solve whose factorisation has since been refactored or
    freed raises ``RuntimeError`` saying so, also when only ``b`` requires grad; in particular
    after leaving ``with A.factorize() as fac``; before that it works."""
    n = 6
    grad_values = what == "values"
    A, lay, params = _matrix("general", c128, device, n, grad=grad_values)
    b = _rhs(n, 2, c128, device).requires_grad_(not grad_values)
    inputs = params if grad_values else [b]
    w = _rhs(n, 2, c128, device, seed=11)
    plain = A.values.detach().clone()
    stale = r"(?i)refactor|freed|free"
    fac = A.factorize(matrix_type="general")
    x = fac.solve(b)
    fac.refactor(plain * 1.0)
    with pytest.raises(RuntimeError, match=stale):
        torch.autograd.grad(_loss(x, w), inputs)
    fac.free()
    fac = A.factorize(matrix_type="general")
    x = fac.solve(b)
    fac.free()
    with pytest.raises(RuntimeError, match=stale):
        torch.autograd.grad(_loss(x, w), inputs)
    with A.factorize(matrix_type="general") as fac:
        x = fac.solve(b)
        y = fac.solve(b)
        grads = torch.autograd.grad(_loss(y, w), inputs, retain_graph=True)
        assert all(g is not None for g in grads)
    with pytest.raises(RuntimeError, match=stale):
        torch.autograd.grad(_loss(x, w), inputs)


@pytest.mark.parametrize("device", DEVICES)
def test_several_solves_share_the_values_graph(device):
    """6.3: solves differentiated separately need ``retain_graph=True`` for the shared values
    subgraph; the gradients are those of a dense reference."""
    n = 6
    A, lay, params = _matrix("general", c128, device, n, grad=True)
    b1, b2 = _rhs(n, None, c128, device, seed=1), _rhs(n, None, c128, device, seed=2)
    w = _rhs(n, None, c128, device, seed=11)
    with A.factorize(matrix_type="general") as fac:
        x1, x2 = fac.solve(b1), fac.solve(b2)
        g1 = torch.autograd.grad(_loss(x1, w), params, retain_graph=True)
        g2 = torch.autograd.grad(_loss(x2, w), params)
    for bb, g in ((b1, g1), (b2, g2)):
        pr = [p.detach().clone().requires_grad_(True) for p in params]
        xr = torch.linalg.solve(standin.dense(lay.values("general", pr), lay.row, lay.col, n), bb)
        gr = torch.autograd.grad(_loss(xr, w), pr)
        for gi, gri in zip(g, gr):
            assert standin.rel_err(gi, gri) < (1e-10 if device == "cpu" else 1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_values_are_kept_only_when_they_require_grad(device):
    """6.1 / 6.3: the object holds the values tensor only if it requires grad (and then until
    ``refactor()`` / ``free()``); otherwise nothing of the caller's is kept alive."""
    n = 6
    lay = standin.SystemLayout(n, device=device)
    v = lay.theta0("general")[0].clone()
    A = SparseTensor(v, lay.row, lay.col, (n, n))
    fac = A.factorize(matrix_type="general")
    ref = weakref.ref(v)
    del A, v
    gc.collect()
    assert ref() is None
    fac.free()
    theta = lay.theta0("general")[0].clone().requires_grad_(True)
    for release in ("free", "refactor"):
        v = theta * 1.0
        A = SparseTensor(v, lay.row, lay.col, (n, n))
        fac = A.factorize(matrix_type="general")
        ref = weakref.ref(v)
        del A, v
        gc.collect()
        assert ref() is not None
        if release == "free":
            fac.free()
        else:
            fac.refactor(theta.detach() * 2.0)
        gc.collect()
        assert ref() is None
        fac.free()


@pytest.mark.parametrize("device", DEVICES)
def test_refactor_switches_the_differentiated_values(device):
    """6.3: gradients go to the values of the last ``refactor`` if they require grad."""
    n = 6
    A, lay, _ = _matrix("general", f64, device, n)
    b = _rhs(n, None, f64, device)
    w = _rhs(n, None, f64, device, seed=11)
    with A.factorize(matrix_type="general") as fac:
        theta = (A.values * 1.5).detach().requires_grad_(True)
        fac.refactor(theta * 1.0)
        (g,) = torch.autograd.grad(_loss(fac.solve(b), w), [theta])
        theta_r = theta.detach().clone().requires_grad_(True)
        xr = torch.linalg.solve(standin.dense(theta_r, lay.row, lay.col, n), b)
        (gr,) = torch.autograd.grad(_loss(xr, w), [theta_r])
        assert standin.rel_err(g, gr) < (1e-10 if device == "cpu" else 1e-9)
        fac.refactor(A.values)
        assert fac.solve(b).requires_grad is False


@pytest.mark.parametrize("device", DEVICES)
def test_backward_through_a_temporary_factorization(device):
    """Reading (6.1 / 6.3): the graph of a solve keeps its factorisation alive, so
    ``A.factorize().solve(b)`` without a name for the object can be differentiated."""
    n = 6
    lay = standin.SystemLayout(n, device=device)
    params = [p.clone().requires_grad_(True) for p in lay.theta0("csym", c128)]
    b = _rhs(n, 2, c128, device).requires_grad_(True)
    w = _rhs(n, 2, c128, device, seed=11)
    x = SparseTensor(lay.values("csym", params), lay.row, lay.col, (n, n)).factorize(matrix_type="symmetric").solve(b)
    gc.collect()
    g = torch.autograd.grad(_loss(x, w), params + [b])
    pr = [p.detach().clone().requires_grad_(True) for p in params]
    br = b.detach().clone().requires_grad_(True)
    xr = torch.linalg.solve(standin.dense(lay.values("csym", pr), lay.row, lay.col, n), br)
    gr = torch.autograd.grad(_loss(xr, w), pr + [br])
    for gi, gri in zip(g, gr):
        assert standin.rel_err(gi, gri) < (1e-10 if device == "cpu" else 1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_empty_right_hand_sides(device):
    """6.2 / C17: ``K = 0`` or an empty batch returns an empty tensor of the result dtype,
    attached to the graph of ``b`` (not to the values')."""
    n = 6
    A, lay, params = _matrix("general", f64, device, n, grad=True)
    with A.factorize(matrix_type="general") as fac:
        for shape, batched in (((n, 0), False), ((0, n), True), ((3, 0, n), True)):
            for b_dtype, result in ((f64, f64), (c128, c128)):
                b0 = torch.zeros(*shape, dtype=b_dtype, device=device, requires_grad=True)
                x = fac.solve(b0, batched=batched)
                assert x.shape == shape and x.dtype == result
                assert x.requires_grad is True
                (g,) = torch.autograd.grad(x.real.sum() if x.is_complex() else x.sum(), [b0])
                assert g.shape == shape
                x = fac.solve(b0.detach(), batched=batched)
                assert x.shape == shape and x.dtype == result and x.requires_grad is False


# =====================================================================
# Suite C: SparseFactorization on cuDSS (CUDA-guarded)
# =====================================================================

@pytest.fixture
def spy():
    """A logging proxy in front of the real binding (engines created while it is installed
    use it)."""
    real, mtype_map = nvmath_backend._load_cudss()
    proxy = standin.SpyBinding(real)
    saved = nvmath_backend._cudss
    nvmath_backend._cudss = (proxy, mtype_map)
    try:
        yield proxy
    finally:
        torch_sla.CUDSS_CACHE.clear()
        gc.collect()
        nvmath_backend._cudss = saved


@needs_cudss
def test_cuda_backend_choice_and_errors(monkeypatch):
    """6: ``"scipy"`` on a CUDA matrix is a ``ValueError``; ``"cudss"`` without cuDSS is a
    ``RuntimeError`` with the install hint."""
    A, _, _ = _matrix("general", f64, "cuda")
    with pytest.raises(ValueError):
        A.factorize(backend="scipy")
    with A.factorize(backend="cudss") as fac:
        assert fac.backend == "cudss"
    monkeypatch.setattr(torch_sla.backends, "_cudss_available", False)
    with pytest.raises(RuntimeError, match="(?i)install"):
        A.factorize(backend="cudss")


@needs_cudss
def test_cuda_lu_returns_a_factorization():
    """6: ``SparseTensor.lu()`` on CUDA returns ``self.factorize(matrix_type="general")``."""
    A, _, _ = _matrix("general", c128, "cuda")
    fac = A.lu()
    try:
        assert isinstance(fac, torch_sla.SparseFactorization)
        assert fac.matrix_type == "general" and fac.backend == "cudss"
        b = _rhs(6, 2, c128, "cuda")
        assert standin.rel_err(fac.solve(b), torch.linalg.solve(_dense(A), b)) < TOL["cuda"]
    finally:
        fac.free()


@needs_cudss
@pytest.mark.parametrize("kind,dtype,mtype", [("general", f32, "general"), ("spd", f32, "spd"),
                                              ("general", c64, "general"), ("hpd", c64, "hpd"),
                                              ("csym", c64, "symmetric")])
def test_cuda_single_precision_values(kind, dtype, mtype):
    """10 C: float32 / complex64 through cuDSS (values only)."""
    A, _, _ = _matrix(kind, dtype, "cuda", n=30)
    wide = c128 if dtype.is_complex else f64
    Ad = _dense(A).to(wide)
    b = _rhs(30, 2, dtype, "cuda")
    with A.factorize(matrix_type=mtype) as fac:
        for adjoint in (False, True):
            x = fac.solve(b, adjoint=adjoint)
            assert x.dtype == dtype
            assert standin.rel_err(x, torch.linalg.solve(Ad.mH if adjoint else Ad, b.to(wide))) < 1e-4


@needs_cudss
@pytest.mark.parametrize("kind,given,normalised", [("symmetric", "hermitian", "symmetric"), ("spd", "hpd", "spd")])
def test_cuda_hermitian_types_on_real_matrices(kind, given, normalised):
    """10 C / 4.1: the object records the type as given; the engine normalises it."""
    A, _, _ = _matrix(kind, f64, "cuda", n=30)
    Ad = _dense(A)
    b = _rhs(30, 2, f64, "cuda")
    with A.factorize(matrix_type=given) as fac:
        assert fac.matrix_type == given and fac.info()["matrix_type"] == normalised
        for adjoint in (False, True):
            assert standin.rel_err(fac.solve(b, adjoint=adjoint), torch.linalg.solve(Ad, b)) < TOL["cuda"]


@needs_cudss
def test_cuda_factorization_phases_twin_and_empty_rhs(spy):
    """6 / 4.3 / C17 on the real binding: one analysis; ``refactor`` always runs the numeric
    phase; the twin of a general matrix is built at the first adjoint solve and refactorised
    lazily; ``K = 0`` makes no binding call; ``CUDSS_CACHE`` is not used."""
    A, lay, _ = _matrix("general", c128, "cuda", n=30)
    b = _rhs(30, 2, c128, "cuda")
    m = spy.mark()
    fac = A.factorize(matrix_type="general")
    try:
        assert (spy.creates(m), spy.count("ANALYSIS", m), spy.count("FACTORIZATION", m)) == (1, 1, 1)
        m = spy.mark()
        fac.solve(b)
        fac.solve(b)
        fac.refactor(A.values)
        assert (spy.count("SOLVE", m), spy.count("FACTORIZATION", m), spy.count("ANALYSIS", m)) == (2, 1, 0)
        assert fac.generation == 2
        m = spy.mark()
        y = fac.solve(b, adjoint=True)
        assert (spy.creates(m), spy.count("ANALYSIS", m), spy.count("FACTORIZATION", m)) == (1, 1, 1)
        assert standin.rel_err(y, torch.linalg.solve(_dense(A).mH, b)) < TOL["cuda"]
        m = spy.mark()
        fac.solve(b, adjoint=True)
        assert spy.log[m:] == [e for e in spy.log[m:] if e[0] == "execute" and e[1] == "SOLVE"]
        v2 = A.values * 1.5
        m = spy.mark()
        fac.refactor(v2)
        assert spy.count("FACTORIZATION", m) == 1
        y = fac.solve(b, adjoint=True)
        assert spy.count("FACTORIZATION", m) == 2
        assert standin.rel_err(y, torch.linalg.solve(standin.dense(v2, lay.row, lay.col, 30).mH, b)) < TOL["cuda"]
        assert fac.info()["has_twin"] is True
        m = spy.mark()
        assert fac.solve(torch.zeros(30, 0, dtype=c128, device="cuda")).shape == (30, 0)
        assert spy.log[m:] == []
        assert len(torch_sla.CUDSS_CACHE) == 0
    finally:
        m = spy.mark()
        fac.free()
    assert spy.destroys(m) == 2


@needs_cudss
def test_cuda_complex_symmetric_adjoint_needs_no_twin(spy):
    A, lay, _ = _matrix("csym", c128, "cuda", n=30)
    b = _rhs(30, 2, c128, "cuda")
    with A.factorize(matrix_type="symmetric") as fac:
        m = spy.mark()
        y = fac.solve(b, adjoint=True)
        assert spy.creates(m) == 0 and spy.count("SOLVE", m) == 1
        assert standin.rel_err(y, torch.linalg.solve(_dense(A).mH, b)) < TOL["cuda"]


@needs_cudss
def test_cuda_finaliser_releases_a_dropped_factorization(spy):
    """6.1: a finaliser releases the factors when the object is collected."""
    A, _, _ = _matrix("general", f64, "cuda", n=30)
    fac = A.factorize(matrix_type="general")
    m = spy.mark()
    del fac
    gc.collect()
    assert spy.destroys(m) == 1


@needs_cudss
def test_cuda_indefinite_matrix_typed_spd(spy):
    """D6 / 6.3 on the real cuDSS: ``INFO != 0`` raises ``CudssFactorizationError``; a failing
    ``refactor`` frees the object."""
    lay = standin.SystemLayout(30, device="cuda")
    good = lay.values("spd", lay.theta0("spd"))
    bad = lay.values("symmetric", lay.theta0("symmetric"))
    with pytest.raises(torch_sla.CudssFactorizationError):
        SparseTensor(bad, lay.row, lay.col, (30, 30)).factorize(matrix_type="spd")
    fac = SparseTensor(good, lay.row, lay.col, (30, 30)).factorize(matrix_type="spd")
    with pytest.raises(torch_sla.CudssFactorizationError):
        fac.refactor(bad)
    assert fac.freed is True
    with pytest.raises(RuntimeError):
        fac.solve(_rhs(30, None, f64, "cuda"))


@needs_cudss
def test_cuda_out_of_memory_while_factorizing_clears_the_cache_and_retries(spy):
    """C8: an out-of-memory condition while ``SparseFactorization`` builds its engine clears
    the unleased entries of ``CUDSS_CACHE`` and retries once."""
    small = standin.SystemLayout(20, device="cuda")
    v = small.values("general", small.theta0("general"))
    nvmath_backend.nvmath_solve(v, small.row, small.col, (20, 20), _rhs(20, None, f64, "cuda"), "general")
    assert len(torch_sla.CUDSS_CACHE) == 1
    A, _, _ = _matrix("general", f64, "cuda", n=30)
    spy.fail_next("FACTORIZATION", RuntimeError("cuDSSError: ALLOC_FAILED (2)"))
    with A.factorize(matrix_type="general") as fac:
        assert len(torch_sla.CUDSS_CACHE) == 0
        b = _rhs(30, None, f64, "cuda")
        assert standin.rel_err(fac.solve(b), torch.linalg.solve(_dense(A), b)) < TOL["cuda"]


@needs_cudss
def test_cuda_generation_grows_through_an_out_of_memory_retry(spy):
    """C15: the retry of a ``refactor`` builds a new engine; ``generation`` continues and the
    graphs of earlier solves are stale."""
    A, lay, params = _matrix("general", c128, "cuda", n=30, grad=True)
    b = _rhs(30, None, c128, "cuda")
    w = _rhs(30, None, c128, "cuda", seed=11)
    fac = A.factorize(matrix_type="general")
    try:
        x = fac.solve(b)
        v2 = A.values.detach() * 1.5
        spy.fail_next("FACTORIZATION", RuntimeError("cuDSSError: ALLOC_FAILED (2)"))
        m = spy.mark()
        fac.refactor(v2)
        assert spy.creates(m) == 1 and fac.generation == 2 and fac.freed is False
        assert standin.rel_err(fac.solve(b), torch.linalg.solve(standin.dense(v2, lay.row, lay.col, 30), b)) < TOL["cuda"]
        with pytest.raises(RuntimeError, match=r"(?i)refactor|freed|free"):
            torch.autograd.grad(_loss(x, w), params)
    finally:
        fac.free()


@needs_cudss
def test_cuda_factorization_engine_calls_take_the_lock(spy):
    """6 / D9: all engine calls of a cuDSS ``SparseFactorization`` run under ``_LOCK``."""
    A, _, _ = _matrix("general", f64, "cuda", n=30)
    b = _rhs(30, None, f64, "cuda")
    with A.factorize(matrix_type="general") as fac:
        box = {}
        m = spy.mark()
        lock = nvmath_backend._LOCK
        lock.acquire()
        try:
            t = threading.Thread(target=lambda: box.setdefault("x", fac.solve(b)), daemon=True)
            t.start()
            time.sleep(0.5)
            assert spy.log[m:] == [] and "x" not in box
        finally:
            lock.release()
        t.join(60)
        assert "x" in box and standin.rel_err(box["x"], torch.linalg.solve(_dense(A), b)) < TOL["cuda"]


def _laplacian_3d(m, device="cuda"):
    n = m ** 3
    idx = torch.arange(n, device=device).reshape(m, m, m)
    rows, cols = [idx.reshape(-1)], [idx.reshape(-1)]
    vals = [torch.full((n,), 6.0, dtype=f64, device=device)]
    for dim in range(3):
        a = idx.narrow(dim, 0, m - 1).reshape(-1)
        c = idx.narrow(dim, 1, m - 1).reshape(-1)
        rows += [a, c]
        cols += [c, a]
        vals += [torch.full((a.numel(),), -1.0, dtype=f64, device=device)] * 2
    return torch.cat(vals), torch.cat(rows), torch.cat(cols), n


@needs_cudss
def test_cuda_memory_returned_after_free():
    """10 C: the factors of a ``SparseFactorization`` hold device memory until ``free()``."""
    val, row, col, n = _laplacian_3d(40)
    A = SparseTensor(val, row, col, (n, n))
    A.factorize(matrix_type="spd").free()                         # warm-up
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free0 = torch.cuda.mem_get_info()[0]
    fac = A.factorize(matrix_type="spd")
    torch.cuda.synchronize()
    free1 = torch.cuda.mem_get_info()[0]
    assert free0 - free1 > 100 * 2 ** 20
    b = torch.ones(n, dtype=f64, device="cuda")
    assert float((A @ fac.solve(b) - b).abs().max()) < 1e-8
    fac.free()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    assert abs(torch.cuda.mem_get_info()[0] - free0) < 64 * 2 ** 20
