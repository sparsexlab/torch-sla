"""``SparseTensor.factorize()`` -> ``SparseFactorization``: kept, differentiable factors.

On the CPU the SciPy (SuperLU) engine runs everywhere CI runs: shapes, dtypes,
adjoint solves, ``refactor``, lifetime, the stale-graph errors, and gradients by
``gradcheck`` / ``gradgradcheck`` and against ``A.solve(b, backend="scipy")``
for real general, real symmetric, complex Hermitian, complex symmetric and
complex general matrices (through class-preserving maps ``P -> A(P)``). The
CUDA-guarded half runs the same checks through cuDSS.
"""
from __future__ import annotations

import gc
import weakref

import pytest
import torch

import torch_sla
from torch_sla import CUDSS_CACHE, LUFactorization, SparseFactorization, SparseTensor
from torch_sla.backends import is_cudss_available

needs_cudss = pytest.mark.skipif(not (torch.cuda.is_available() and is_cudss_available()),
                                 reason="needs CUDA and cuDSS (nvmath-python)")


# =====================================================================
# Matrices of five classes, as differentiable maps P -> A(P)
# =====================================================================

# class name -> (dtype, matrix_type given to factorize)
CLASSES = {
    "real_general": (torch.float64, "general"),
    "real_symmetric": (torch.float64, "symmetric"),
    "complex_hermitian": (torch.complex128, "hermitian"),
    "complex_symmetric": (torch.complex128, "symmetric"),
    "complex_general": (torch.complex128, "general"),
}


def _pattern(n, seed=0, density=0.4, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(n, n, generator=g) < density
    mask = mask | mask.t() | torch.eye(n, dtype=torch.bool)
    idx = mask.nonzero()
    return idx[:, 0].to(device), idx[:, 1].to(device)


def _params(n, dtype, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(100 + seed)
    p = torch.rand(n, n, generator=g, dtype=torch.float64) - 0.5
    if dtype.is_complex:
        p = torch.complex(p, torch.rand(n, n, generator=g, dtype=torch.float64) - 0.5)
    return p.to(dtype=dtype, device=device)


def _dense_of(cls, P):
    n = P.shape[0]
    eye = torch.eye(n, dtype=P.dtype, device=P.device)
    if cls in ("real_general", "complex_general"):
        return P + 3.0 * eye
    if cls == "real_symmetric":
        return P + P.t() + 0.3 * eye
    if cls == "complex_symmetric":
        return P + P.t() + (0.3 + 0.5j) * eye
    return P + P.conj().t() + 0.3 * eye           # complex Hermitian (indefinite)


def _values(cls, P, row, col):
    return _dense_of(cls, P)[row, col]


def _dense(val, row, col, n):
    return torch.zeros(n, n, dtype=val.dtype, device=val.device).index_put_((row, col), val, accumulate=True)


def _rhs(n, dtype, shape=None, seed=1, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    shape = (n,) if shape is None else shape
    b = torch.rand(*shape, generator=g, dtype=torch.float64) + 0.5
    if dtype.is_complex:
        b = torch.complex(b, torch.rand(*shape, generator=g, dtype=torch.float64))
    return b.to(dtype=dtype, device=device)


def _close(x, ref, tol=1e-10):
    x, ref = x.detach(), ref.detach()
    err = float((x - ref).abs().max() / ref.abs().max())
    assert err < tol, err


def _matrix(cls, n=8, seed=0, device="cpu"):
    dtype, mtype = CLASSES[cls]
    row, col = _pattern(n, seed, device=device)
    val = _values(cls, _params(n, dtype, seed, device), row, col)
    return SparseTensor(val, row, col, (n, n)), mtype


def _loss(x):
    w = torch.linspace(-1.0, 2.0, x.numel(), dtype=torch.float64, device=x.device).reshape(x.shape)
    s = (x * w.to(x.dtype)).sum()
    return s.abs() ** 2 if x.is_complex() else s ** 2


# =====================================================================
# Construction and validation
# =====================================================================

def test_factorize_returns_a_scipy_factorization_on_the_cpu():
    A, mtype = _matrix("real_general")
    fac = A.factorize()
    assert isinstance(fac, SparseFactorization) and isinstance(fac, torch_sla.SparseFactorization)
    assert fac.backend == "scipy" and fac.generation == 1 and not fac.freed
    assert fac.shape == (8, 8) and fac.dtype == torch.float64 and fac.device == torch.device("cpu")
    assert fac.matrix_type == A.detect_matrix_type() == "general"
    info = fac.info()
    assert set(info) >= {"matrix_type", "n", "nnz", "factor_nnz", "generation"}
    assert info["n"] == 8 and info["nnz"] == A.nnz and info["factor_nnz"] >= A.nnz
    assert info["generation"] == 1
    assert "SparseFactorization" in repr(fac)
    assert A.factorize("SYMMETRIC", backend="SciPy").matrix_type == "symmetric"


def test_factorize_validation():
    A, _ = _matrix("real_general", n=6)
    row, col = A.row_indices, A.col_indices
    with pytest.raises(ValueError):
        SparseTensor(A.values, row, col, (6, 7)).factorize()
    with pytest.raises(NotImplementedError):
        SparseTensor(A.values.expand(2, -1).clone(), row, col, (2, 6, 6)).factorize()
    with pytest.raises(NotImplementedError):
        SparseTensor(torch.randn(A.nnz, 2, 2, dtype=torch.float64), row, col, (6, 6, 2, 2)).factorize()
    with pytest.raises(TypeError):
        SparseTensor(A.values.to(torch.float16), row, col, (6, 6)).factorize()
    with pytest.raises(TypeError):
        SparseTensor(A.values.to(torch.int64), row, col, (6, 6)).factorize("general")
    with pytest.raises(ValueError):
        A.factorize(backend="cudss")                  # a CPU matrix
    with pytest.raises(ValueError):
        A.factorize(backend="pytorch")
    with pytest.raises(ValueError):
        A.factorize(matrix_type="cholesky")
    C, _ = _matrix("complex_hermitian", n=6)
    with pytest.raises(ValueError, match="hpd"):
        C.factorize(matrix_type="spd")
    assert C.factorize("hpd").matrix_type == "hpd"


def test_lu_on_the_cpu_is_unchanged():
    A, _ = _matrix("real_general", n=6)
    lu = A.lu()
    assert isinstance(lu, LUFactorization)
    b = _rhs(6, torch.float64)
    _close(lu.solve(b), torch.linalg.solve(A.to_dense(), b))


@pytest.mark.cuda
def test_pattern_is_validated_before_anything_is_copied():
    A, _ = _matrix("real_general", n=6)
    v, r, c = A.values, A.row_indices, A.col_indices
    with pytest.raises(TypeError):
        SparseTensor(v, r.double(), c, (6, 6)).factorize()
    with pytest.raises(TypeError):
        SparseTensor(v, r, c.bool(), (6, 6)).factorize("general")
    for bad_row, bad_col in ((r.clone().fill_(6), c), (r, c.clone().fill_(-1))):
        with pytest.raises(ValueError, match="out of range"):
            SparseTensor(v, bad_row, bad_col, (6, 6)).factorize()
    with pytest.raises(ValueError):
        SparseTensor(v[:0], r[:0], c[:0], (6, 6)).factorize("general")       # empty pattern
    with pytest.raises(ValueError):
        SparseTensor(v, r[:-1], c, (6, 6)).factorize()                      # unequal lengths
    if torch.cuda.is_available():
        with pytest.raises(ValueError):
            SparseTensor(v, r.cuda(), c.cuda(), (6, 6)).factorize()           # indices elsewhere


@pytest.mark.cuda
def test_free_releases_the_index_copies_and_refactor_checks_index_tensors():
    v = torch.tensor([2.0, 3.0], dtype=torch.float64)
    idx = torch.tensor([0, 1])
    fac = SparseTensor(v, idx, idx, (2, 2)).factorize()
    with pytest.raises(ValueError):                         # bool indices equal to [0, 1] after a cast
        fac.refactor(SparseTensor(v, idx.bool(), idx.bool(), (2, 2)))
    if torch.cuda.is_available():
        with pytest.raises(ValueError):                     # indices on another device
            fac.refactor(SparseTensor(v, idx.cuda(), idx.cuda(), (2, 2)))
    fac.refactor(SparseTensor(v * 2.0, idx.clone(), idx.clone(), (2, 2)))
    _close(fac.solve(torch.tensor([4.0, 6.0], dtype=torch.float64)),
           torch.tensor([1.0, 1.0], dtype=torch.float64))
    fac.free()
    core = fac._core
    assert core.row is None and core.col is None and core._row_np is None and core._col_np is None


# =====================================================================
# Shapes and dtypes
# =====================================================================

@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("cls", list(CLASSES))
def test_shapes(cls, adjoint):
    A, mtype = _matrix(cls, n=7)
    n = 7
    dense = A.to_dense()
    op = dense.conj().t() if adjoint else dense
    fac = A.factorize(mtype)
    dtype = A.dtype
    b = _rhs(n, dtype)
    x = fac.solve(b, adjoint=adjoint)
    assert x.shape == (n,)
    _close(x, torch.linalg.solve(op, b))
    B = _rhs(n, dtype, (n, 3))
    X = fac.solve(B, adjoint=adjoint)
    assert X.shape == (n, 3)
    _close(X, torch.linalg.solve(op, B))
    for lead in ((), (4,), (2, 3)):
        Bb = _rhs(n, dtype, lead + (n,))
        Xb = fac.solve(Bb, adjoint=adjoint, batched=True)
        assert Xb.shape == Bb.shape
        ref = torch.linalg.solve(op, Bb.reshape(-1, n).t()).t().reshape(Bb.shape)
        _close(Xb, ref)


def test_empty_right_hand_sides():
    A, _ = _matrix("real_general", n=5)
    fac = A.factorize()
    b = torch.zeros(5, 0, dtype=torch.float64, requires_grad=True)
    x = fac.solve(b)
    assert x.shape == (5, 0) and x.dtype == torch.float64 and x.requires_grad and x.grad_fn is not None
    xb = fac.solve(torch.zeros(0, 5, dtype=torch.float64), batched=True)
    assert xb.shape == (0, 5)
    xc = fac.solve(torch.zeros(2, 0, 5, dtype=torch.complex128), batched=True)
    assert xc.shape == (2, 0, 5) and xc.dtype == torch.complex128


@pytest.mark.cuda
def test_bad_shapes_dtypes_devices():
    A, _ = _matrix("real_general", n=5)
    fac = A.factorize()
    with pytest.raises(ValueError):
        fac.solve(torch.tensor(1.0, dtype=torch.float64))
    with pytest.raises(ValueError):
        fac.solve(torch.ones(4, dtype=torch.float64))
    with pytest.raises(ValueError):
        fac.solve(torch.ones(5, 2, 2, dtype=torch.float64))
    with pytest.raises(ValueError):
        fac.solve(torch.ones(3, 4, dtype=torch.float64), batched=True)
    with pytest.raises(ValueError):
        fac.solve(torch.tensor(1.0, dtype=torch.float64), batched=True)
    with pytest.raises(TypeError):
        fac.solve(torch.ones(5, dtype=torch.float32))
    with pytest.raises(TypeError):
        fac.solve(torch.ones(5, dtype=torch.complex64))
    with pytest.raises(TypeError):
        fac.solve(torch.ones(5, dtype=torch.int64))
    if torch.cuda.is_available():
        with pytest.raises(ValueError):
            fac.solve(torch.ones(5, dtype=torch.float64, device="cuda"))


@pytest.mark.parametrize("adjoint", [False, True])
def test_mixed_dtypes(adjoint):
    n = 7
    R, _ = _matrix("real_general", n=n)
    C, _ = _matrix("complex_general", n=n)
    Rd, Cd = R.to_dense(), C.to_dense()
    op = (lambda d: d.conj().t()) if adjoint else (lambda d: d)
    bc = _rhs(n, torch.complex128, (n, 2))
    br = _rhs(n, torch.float64, (n, 2))
    # real matrix, complex b: real and imaginary parts as 2K real right-hand sides
    x = R.factorize().solve(bc, adjoint=adjoint)
    assert x.dtype == torch.complex128
    _close(x, torch.linalg.solve(op(Rd).to(torch.complex128), bc))
    # also with the lazy conjugate bit
    x = R.factorize().solve(bc.conj(), adjoint=adjoint)
    _close(x, torch.linalg.solve(op(Rd).to(torch.complex128), bc.conj_physical()))
    # complex matrix, real b
    x = C.factorize().solve(br, adjoint=adjoint)
    assert x.dtype == torch.complex128
    _close(x, torch.linalg.solve(op(Cd), br.to(torch.complex128)))
    # float32 / complex64
    x32 = R.to(dtype=torch.float32).factorize().solve(bc.to(torch.complex64), adjoint=adjoint)
    assert x32.dtype == torch.complex64
    _close(x32, torch.linalg.solve(op(Rd).to(torch.complex128), bc), 1e-4)


def test_lazily_conjugated_rhs():
    A, mtype = _matrix("complex_general", n=6)
    b = _rhs(6, torch.complex128)
    _close(A.factorize().solve(b.conj()), torch.linalg.solve(A.to_dense(), b.conj_physical()))


# =====================================================================
# refactor, free, the context manager, stale graphs
# =====================================================================

@pytest.mark.cuda
def test_refactor():
    A, _ = _matrix("real_general", n=6)
    fac = A.factorize()
    b = _rhs(6, torch.float64)
    new = A.values * 2.0
    assert fac.refactor(new) is fac and fac.generation == 2
    _close(fac.solve(b), torch.linalg.solve(_dense(new, A.row_indices, A.col_indices, 6), b))
    fac.refactor(new.clone())                       # equal values: still a factorization
    assert fac.generation == 3
    fac.refactor(SparseTensor(A.values, A.row_indices, A.col_indices, (6, 6)))   # same index objects
    fac.refactor(SparseTensor(A.values, A.row_indices.clone(), A.col_indices.int(), (6, 6)))
    assert fac.generation == 5
    _close(fac.solve(b), torch.linalg.solve(A.to_dense(), b))
    other_row = A.row_indices.flip(0)
    with pytest.raises(ValueError):
        fac.refactor(SparseTensor(A.values, other_row, A.col_indices, (6, 6)))
    with pytest.raises(ValueError):
        fac.refactor(SparseTensor(A.values.expand(2, -1).clone(), A.row_indices, A.col_indices, (2, 6, 6)))
    with pytest.raises(TypeError):
        fac.refactor(A.values.float())
    with pytest.raises(TypeError):
        fac.refactor(A.values.to(torch.complex128))
    with pytest.raises(ValueError):
        fac.refactor(A.values[:-1])
    with pytest.raises(ValueError):
        fac.refactor(A.values[None])
    if torch.cuda.is_available():
        with pytest.raises(ValueError):
            fac.refactor(A.values.cuda())
    assert fac.generation == 5 and not fac.freed


@pytest.mark.parametrize("edit_kind", ["dot_data", "dot_data_reassign", "numpy"])
def test_refactor_rejects_non_versioned_index_edits(edit_kind):
    """Mutating row/col through ``.data`` or a shared NumPy buffer does not move
    ``_version``; ``refactor(SparseTensor)`` must still compare contents and
    reject the changed sparsity pattern."""
    A, _ = _matrix("real_general", n=6)
    row = A.row_indices.clone()
    if edit_kind == "numpy":
        col_np = A.col_indices.numpy().copy()
        col = torch.from_numpy(col_np)
    else:
        col = A.col_indices.clone()
        col_np = None

    A0 = SparseTensor(A.values.clone(), row, col, (6, 6))
    fac = A0.factorize()
    try:
        # Find an entry whose column index can be moved to another valid column.
        k = 0
        new_col_val = (int(col[k].item()) + 1) % 6
        if edit_kind == "dot_data":
            col.data[k] = new_col_val
        elif edit_kind == "dot_data_reassign":
            c_new = col.detach().clone()
            c_new[k] = new_col_val
            col.data = c_new
        else:
            col_np[k] = new_col_val

        A_mut = SparseTensor(A.values.clone(), row, col, (6, 6))
        with pytest.raises(ValueError, match="pattern"):
            fac.refactor(A_mut)
    finally:
        fac.free()


def test_a_failing_refactor_frees_the_object():
    A, _ = _matrix("real_general", n=6)
    fac = A.factorize()
    with pytest.raises(RuntimeError):
        fac.refactor(torch.zeros_like(A.values))      # exactly singular
    assert fac.freed
    with pytest.raises(RuntimeError):
        fac.solve(_rhs(6, torch.float64))
    with pytest.raises(RuntimeError):
        fac.refactor(A.values)


def test_free_and_context_manager():
    A, _ = _matrix("real_general", n=6)
    b = _rhs(6, torch.float64)
    with A.factorize() as fac:
        x = fac.solve(b)
    assert fac.freed
    fac.free()                                        # idempotent
    with pytest.raises(RuntimeError, match="freed"):
        fac.solve(b)
    with pytest.raises(RuntimeError, match="freed"):
        fac.refactor(A.values)
    _close(x, torch.linalg.solve(A.to_dense(), b))
    assert fac.info()["generation"] == 1 and fac.info()["factor_nnz"] is None


def test_stale_graphs_raise():
    A, _ = _matrix("real_general", n=6)
    val = A.values.clone().requires_grad_(True)
    fac = SparseTensor(val, A.row_indices, A.col_indices, (6, 6)).factorize()
    b = _rhs(6, torch.float64).requires_grad_(True)
    x = fac.solve(b)
    fac.refactor(val.detach() * 2.0)
    with pytest.raises(RuntimeError, match="refactored"):
        x.sum().backward()
    x = fac.solve(b)
    with A.factorize() as fac2:
        y = fac2.solve(b)
    with pytest.raises(RuntimeError, match="freed"):
        y.sum().backward()
    x.sum().backward()                                # the current generation still works
    assert b.grad is not None


def test_only_values_that_require_grad_are_kept():
    A, _ = _matrix("real_general", n=6)
    val = A.values.clone()
    row, col = A.row_indices.clone(), A.col_indices.clone()
    refs = [weakref.ref(t) for t in (val, row, col)]
    fac = SparseTensor(val, row, col, (6, 6)).factorize()
    del val, row, col
    gc.collect()
    assert all(r() is None for r in refs)
    val = A.values.clone().requires_grad_(True)
    ref = weakref.ref(val)
    fac2 = SparseTensor(val, A.row_indices, A.col_indices, (6, 6)).factorize()
    del val
    gc.collect()
    assert ref() is not None                          # kept for the gradient
    fac2.free()
    gc.collect()
    assert ref() is None
    fac.free()


def test_no_graph_under_no_grad():
    A, _ = _matrix("real_general", n=6)
    val = A.values.clone().requires_grad_(True)
    fac = SparseTensor(val, A.row_indices, A.col_indices, (6, 6)).factorize()
    b = _rhs(6, torch.float64).requires_grad_(True)
    with torch.no_grad():
        assert not fac.solve(b).requires_grad
    assert not A.factorize().solve(b.detach()).requires_grad
    assert fac.solve(b.detach()).requires_grad        # through the values


# =====================================================================
# Gradients
# =====================================================================

def _solve_fn(cls, row, col, n, adjoint, backend="scipy", batched=False):
    """``(P, b) -> x``: a new factorization of A(P) per call (finite differences see P);
    not freed here, the graph of ``x`` keeps the factors for the backward pass."""
    dtype, mtype = CLASSES[cls]

    def fn(P, b):
        A = SparseTensor(_values(cls, P, row, col), row, col, (n, n))
        return A.factorize(mtype, backend=backend).solve(b, adjoint=adjoint, batched=batched)
    return fn


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("cls", list(CLASSES))
def test_gradcheck_and_gradgradcheck(cls, adjoint):
    n = 5
    dtype, _ = CLASSES[cls]
    row, col = _pattern(n)
    P = _params(n, dtype).requires_grad_(True)
    b = _rhs(n, dtype, (n, 2)).requires_grad_(True)
    fn = _solve_fn(cls, row, col, n, adjoint)
    assert torch.autograd.gradcheck(fn, (P, b))
    assert torch.autograd.gradgradcheck(fn, (P, b))


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("cls", list(CLASSES))
def test_gradients_against_the_scipy_solve(cls, adjoint):
    n = 9
    dtype, mtype = CLASSES[cls]
    row, col = _pattern(n, seed=2)
    P = _params(n, dtype, seed=2).requires_grad_(True)
    b = _rhs(n, dtype, (n, 3)).requires_grad_(True)
    x = _solve_fn(cls, row, col, n, adjoint)(P, b)
    g = torch.autograd.grad(_loss(x), [P, b])
    val = _values(cls, P, row, col)
    A_ref = (SparseTensor(val.conj_physical(), col, row, (n, n)) if adjoint
             else SparseTensor(val, row, col, (n, n)))
    x_ref = A_ref.solve(b, backend="scipy")
    _close(x.detach(), x_ref.detach())
    g_ref = torch.autograd.grad(_loss(x_ref), [P, b])
    for a, r in zip(g, g_ref):
        _close(a, r, 1e-9)


@pytest.mark.parametrize("adjoint", [False, True])
def test_gradcheck_mixed_dtypes(adjoint):
    n = 5
    row, col = _pattern(n)
    Pr = _params(n, torch.float64).requires_grad_(True)
    Pc = _params(n, torch.complex128).requires_grad_(True)
    br = _rhs(n, torch.float64, (n, 2)).requires_grad_(True)
    bc = _rhs(n, torch.complex128, (n, 2)).requires_grad_(True)
    real_matrix = _solve_fn("real_general", row, col, n, adjoint)
    complex_matrix = _solve_fn("complex_general", row, col, n, adjoint)
    assert torch.autograd.gradcheck(real_matrix, (Pr, bc))
    assert torch.autograd.gradcheck(complex_matrix, (Pc, br))
    assert torch.autograd.gradgradcheck(real_matrix, (Pr, bc))


def test_batched_gradients():
    n = 6
    row, col = _pattern(n)
    P = _params(n, torch.float64).requires_grad_(True)
    B = _rhs(n, torch.float64, (2, 3, n)).requires_grad_(True)
    fn = _solve_fn("real_general", row, col, n, False, batched=True)
    assert torch.autograd.gradcheck(fn, (P, B))


def test_two_solves_differentiated_separately_need_retain_graph():
    A, _ = _matrix("real_general", n=6)
    P = _params(6, torch.float64).requires_grad_(True)
    row, col = A.row_indices, A.col_indices
    fac = SparseTensor(_values("real_general", P, row, col), row, col, (6, 6)).factorize()
    b = _rhs(6, torch.float64)
    fac.solve(b).sum().backward(retain_graph=True)
    g1 = P.grad.clone()
    fac.solve(2 * b).sum().backward(retain_graph=True)     # the solve is linear in b
    _close(P.grad, 3 * g1)
    fac.solve(b).sum().backward()                          # frees the shared subgraph of the values
    with pytest.raises(RuntimeError):
        fac.solve(b).sum().backward()


# =====================================================================
# Through cuDSS
# =====================================================================

@pytest.fixture
def cache_guard():
    before = CUDSS_CACHE.stats()
    yield
    after = CUDSS_CACHE.stats()
    # SparseFactorization's engines are private: the cache is not touched
    for key in ("analyses", "factorizations", "solves", "plans"):
        assert after[key] == before[key], key


@needs_cudss
def test_cuda_factorize_defaults_and_validation(cache_guard):
    A, _ = _matrix("real_general", n=20, device="cuda")
    fac = A.factorize()
    assert fac.backend == "cudss" and fac.device.type == "cuda"
    info = fac.info()
    assert info["device_memory_bytes"] > 0 and info["generation"] == 1 and info["has_twin"] is False
    lu = A.lu()
    assert isinstance(lu, SparseFactorization) and lu.matrix_type == "general"
    with pytest.raises(ValueError):
        A.factorize(backend="scipy")
    fac.free()
    lu.free()


@needs_cudss
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("cls", list(CLASSES))
def test_cuda_gradcheck(cls, adjoint, cache_guard):
    n = 5
    dtype, _ = CLASSES[cls]
    row, col = _pattern(n, device="cuda")
    P = _params(n, dtype, device="cuda").requires_grad_(True)
    b = _rhs(n, dtype, (n, 2), device="cuda").requires_grad_(True)
    fn = _solve_fn(cls, row, col, n, adjoint, backend="cudss")
    # cuDSS's SOLVE phase is not bitwise reproducible: two backward passes
    # differ in the last bits, which gradcheck's reentrancy check must allow
    assert torch.autograd.gradcheck(fn, (P, b), nondet_tol=1e-10)
    if cls in ("real_general", "complex_symmetric"):
        assert torch.autograd.gradgradcheck(fn, (P, b), nondet_tol=1e-10)


@needs_cudss
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("cls", list(CLASSES))
def test_cuda_agrees_with_scipy_and_the_cached_solve(cls, adjoint):
    n = 60
    dtype, mtype = CLASSES[cls]
    A_cpu, _ = _matrix(cls, n=n, seed=4)
    A = A_cpu.cuda()
    b_cpu = _rhs(n, dtype, (n, 2))
    b = b_cpu.cuda()
    analyses = CUDSS_CACHE.stats()["analyses"]
    with A.factorize(mtype) as fac:
        x = fac.solve(b, adjoint=adjoint)
        assert fac.info()["has_twin"] is (adjoint and mtype == "general")
    assert CUDSS_CACHE.stats()["analyses"] == analyses      # private factors: not the cache's
    with A_cpu.factorize(mtype) as ref:
        x_ref = ref.solve(b_cpu, adjoint=adjoint)
    _close(x.cpu(), x_ref)
    if not adjoint:
        _close(A.solve(b, backend="cudss").cpu(), x_ref)   # the cached path
        assert CUDSS_CACHE.stats()["analyses"] == analyses + 1
        CUDSS_CACHE.clear()


@needs_cudss
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_cuda_single_precision_values(dtype, cache_guard):
    n = 40
    cls = "real_general" if dtype == torch.float32 else "complex_general"
    A64, _ = _matrix(cls, n=n, device="cuda")
    A = A64.to(dtype=dtype)
    b = _rhs(n, dtype, (n, 2), device="cuda")
    for adjoint in (False, True):
        x = A.factorize().solve(b, adjoint=adjoint)
        d = A64.to_dense()
        ref = torch.linalg.solve(d.conj().t() if adjoint else d, b.to(d.dtype))
        _close(x.to(ref.dtype), ref, 1e-4)


@needs_cudss
def test_cuda_refactor_and_twin(cache_guard):
    n = 30
    A, _ = _matrix("complex_general", n=n, device="cuda")
    fac = A.factorize("general")
    b = _rhs(n, torch.complex128, device="cuda")
    y = fac.solve(b, adjoint=True)
    _close(y, torch.linalg.solve(A.to_dense().conj().t(), b))
    new = A.values * (1.0 + 0.5j)
    fac.refactor(new)
    assert fac.generation == 2
    d = _dense(new, A.row_indices, A.col_indices, n)
    _close(fac.solve(b, adjoint=True), torch.linalg.solve(d.conj().t(), b))
    _close(fac.solve(b), torch.linalg.solve(d, b))
    fac.free()
    assert fac.freed and fac.info()["device_memory_bytes"] == 0
