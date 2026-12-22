"""Factorizations kept by the caller: :class:`SparseFactorization`.

``A.factorize()`` factorises a :class:`~torch_sla.SparseTensor` once and returns
an object whose :meth:`~SparseFactorization.solve` reuses the factors for any
number of right-hand sides, solves with ``A^H`` too, accepts new values of the
same pattern through :meth:`~SparseFactorization.refactor`, and is
differentiable with respect to the right-hand side and the matrix values. On a
CUDA matrix the factors are cuDSS's (they stay on the GPU); on a CPU matrix
they are SciPy's SuperLU factors, so code written against it runs unchanged on
both devices. ``backend="pardiso"`` factorises a symmetric / Hermitian positive
definite CPU matrix with Intel oneMKL PARDISO's Cholesky instead (optional).
"""

import weakref

import numpy as np
import torch
from torch.autograd.function import Function

from . import accuracy as _acc
from .backends import is_cudss_available, is_pardiso_available, is_scipy_available
from .backends import nvmath_backend as _nvb
from .backends.cudss_options import check_options

__all__ = ["SparseFactorization"]

_FLOAT_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)
_MATRIX_TYPES = ("general", "symmetric", "spd", "hermitian", "hpd")
_REAL_OF = {torch.complex64: torch.float32, torch.complex128: torch.float64}

_FREED = "this SparseFactorization was freed"
_FREED_IN_BACKWARD = (
    "the backward pass of a SparseFactorization.solve needs the factors the solve "
    "used, but the factorization was freed (free(), the end of its `with` block, or "
    "a failed cuDSS phase) before the backward pass ran; run backward first")


def _precision(dtype):
    return _REAL_OF.get(dtype, dtype)


def _oom_clear(device):
    from .backends.cudss_cache import CUDSS_CACHE
    CUDSS_CACHE._oom_clear(device)


def _check_pattern(values, row, col, n):
    """The COO data of a matrix to factorise, checked before anything is copied.

    Raises ``ValueError`` for tensors that are not one-dimensional, of unequal
    length or on different devices, ``n < 1``, an empty pattern or indices out of
    range, and ``TypeError`` for index tensors that are not integer tensors.
    """
    for name, t in (("values", values), ("row indices", row), ("column indices", col)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"the {name} must be a torch.Tensor, got {type(t).__name__}")
        if t.dim() != 1:
            raise ValueError(f"the {name} must be one-dimensional, got shape {tuple(t.shape)}")
    if not (values.numel() == row.numel() == col.numel()):
        raise ValueError(
            f"values, row and column indices must have the same length, got "
            f"{values.numel()}, {row.numel()} and {col.numel()}")
    if not (values.device == row.device == col.device):
        raise ValueError(
            f"values, row and column indices must be on one device, got {values.device}, "
            f"{row.device} and {col.device}")
    if row.dtype not in _nvb._INDEX_DTYPES or col.dtype not in _nvb._INDEX_DTYPES:
        raise TypeError(
            f"row and column indices must be integer tensors, got {row.dtype} and {col.dtype}")
    if n < 1:
        raise ValueError(f"the matrix must have at least one row, got n = {n}")
    if row.numel() == 0:
        raise ValueError("the matrix has no stored entries (empty pattern)")
    with _nvb._plain_tensors():
        lo_hi = torch.stack([row.min().long(), col.min().long(),
                             row.max().long(), col.max().long()]).tolist()
    if min(lo_hi) < 0 or max(lo_hi) >= n:
        raise ValueError(
            f"indices out of range for shape ({n}, {n}): row in [{lo_hi[0]}, {lo_hi[2]}], "
            f"col in [{lo_hi[1]}, {lo_hi[3]}]")


def _superlu_solve(lu, B, adjoint, n, device, dtype):
    """``X = A^{-1} B`` (or ``A^{-H} B``) with SuperLU factors; ``B`` / ``X`` as ``[K, n]``."""
    from ._materialize import to_numpy
    Bn = to_numpy(B)      # [K, n]
    Xn = lu.solve(np.asfortranarray(Bn.T), trans="H" if adjoint else "N")
    Xn = np.asarray(Xn).reshape(n, -1)
    return torch.from_numpy(np.ascontiguousarray(Xn.T)).to(device=device, dtype=dtype)


def _csc_relative_residual(A, dtype, B, X, adjoint):
    """``max_j rho_j`` (see :mod:`torch_sla.accuracy`) for a SciPy matrix ``A`` of
    torch dtype ``dtype``, ``B`` / ``X`` as ``[K, n]``; computed on the CPU."""
    from ._materialize import to_numpy
    with torch.no_grad():
        work = _acc._promoted(torch.empty(0, dtype=dtype), B, X)
        Bc = B.detach().to(device="cpu", dtype=work)
        Xc = X.detach().to(device="cpu", dtype=work)
        if Bc.shape[0] == 0:
            return 0.0
        op = A.conj().transpose() if adjoint else A
        Xn = to_numpy(Xc)
        AX = torch.from_numpy(np.ascontiguousarray(np.asarray(op @ Xn.T).T)).to(work)
        return _acc.relative_residual(Bc, Xc, AX)


# ============================================================================
# Engines behind a SparseFactorization
# ============================================================================

class _Core:
    """What a solve and its backward pass need: the factors, the COO pattern
    (private int64 copies) and the object's generation counter."""

    backend = None

    def __init__(self, row, col, n, dtype, device, matrix_type):
        with _nvb._plain_tensors():
            self.row = row.detach().to(torch.int64, copy=True)
            self.col = col.detach().to(torch.int64, copy=True)
        self.nnz = int(self.row.numel())
        self.n = n
        self.dtype = dtype
        self.device = device
        self.matrix_type = matrix_type
        self.generation = 0
        self._freed = False

    @property
    def freed(self):
        return self._freed

    def check(self, generation, during_backward=False):
        if self.freed:
            raise RuntimeError(_FREED_IN_BACKWARD if during_backward else _FREED)
        if self.generation != generation:
            raise RuntimeError(
                f"the SparseFactorization was refactored after this solve (generation "
                f"{generation} -> {self.generation}); its backward pass would use the factors of "
                f"other values. Run the backward pass before refactor()")


class _CudssCore(_Core):
    backend = "cudss"

    def __init__(self, values, row, col, n, matrix_type, config=None):
        super().__init__(row, col, n, values.dtype, values.device, matrix_type)
        self.engine = None
        self.config = config
        self._csr_coo = None            # (rows, cols) of the CSR pattern as int64, for checks
        with _nvb._LOCK:
            try:
                self.engine = self._build(values)
            except Exception as exc:  # noqa: BLE001
                if not _nvb._is_oom(exc):
                    raise
                _oom_clear(self.device)
                self.engine = self._build(values)
        self.generation = 1

    def _build(self, values):
        engine = _nvb.CudssEngine.from_coo(values, self.row, self.col, (self.n, self.n),
                                           self.matrix_type, config=self.config)
        try:
            engine.factorize()
        except BaseException:
            engine.free()
            raise
        return engine

    @property
    def freed(self):
        return self._freed or self.engine is None or self.engine.freed

    def solve(self, B, adjoint, generation):
        with _nvb._LOCK:
            self.check(generation)
            try:
                return self.engine.solve(B, adjoint=adjoint)
            except BaseException:
                if self.engine.freed:          # a failed SOLVE phase released the factors
                    self.free()
                raise

    def refactor(self, values):
        with _nvb._LOCK:
            self.check(self.generation)
            engine = self.engine
            try:
                try:
                    engine.set_values(values)
                    engine.factorize()
                except Exception as exc:  # noqa: BLE001
                    if not _nvb._is_oom(exc):
                        raise
                    # Memory pressure: drop the failed engine, free the cache's idle
                    # plans and PyTorch's cached blocks, build a new engine once.
                    engine.free()
                    _oom_clear(self.device)
                    self.engine = self._build(values)
            except BaseException:
                self.free()
                raise
            self.generation += 1

    def residual(self, B, X, adjoint, generation):
        """``max_j rho_j`` of a solve of generation ``generation`` against the
        engine's own CSR copy of the matrix (all stored entries, as given), on its
        device. The stale ``RuntimeError`` if the values moved on, before or while
        the product ran. The expanded CSR rows are built once (without a device
        synchronisation) and kept until :meth:`free`."""
        with _nvb._LOCK:
            self.check(generation)
            engine = self.engine
            if self._csr_coo is None:
                crow = engine.crow
                with _nvb._plain_tensors():
                    rows = torch.repeat_interleave(
                        torch.arange(self.n, device=crow.device), (crow[1:] - crow[:-1]).long(),
                        output_size=engine.nnz_csr)
                    self._csr_coo = (rows, engine.ccol.long())
            rows, cols = self._csr_coo
            cval = engine.cval
        rr = _acc.coo_relative_residual(rows, cols, cval, B, X, adjoint)
        with _nvb._LOCK:
            self.check(generation)
        return rr

    def info(self):
        with _nvb._LOCK:
            out = self.engine.info() if self.engine is not None else {
                "matrix_type": self.matrix_type, "n": self.n, "nnz": None, "factor_nnz": None,
                "npivots": None, "device_memory_bytes": 0, "generation": self.generation,
                "analysis_seconds": None, "factorization_seconds": None, "has_twin": False}
            out["generation"] = self.generation
            return out

    def free(self):
        with _nvb._LOCK:
            self._freed = True
            if self.engine is not None:
                self.engine.free()
            self.row = self.col = None
            self._csr_coo = None


class _ScipyCore(_Core):
    """SuperLU of the CSC matrix (duplicates summed, the full matrix whatever the type)."""

    backend = "scipy"

    def __init__(self, values, row, col, n, matrix_type):
        super().__init__(row, col, n, values.dtype, values.device, matrix_type)
        from ._materialize import to_numpy
        self._row_np = to_numpy(self.row)
        self._col_np = to_numpy(self.col)
        self.lu = None
        self.A = None
        self.csc_nnz = None
        self._factor(values)
        self.generation = 1

    def _factor(self, values):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        from ._materialize import to_numpy
        v = to_numpy(values)
        A = sp.coo_matrix((v, (self._row_np, self._col_np)), shape=(self.n, self.n)).tocsc()
        A.sum_duplicates()
        self.lu = spla.splu(A)
        self.A = A                      # the matrix of the residual checks (P7)
        self.csc_nnz = int(A.nnz)

    def solve(self, B, adjoint, generation):
        self.check(generation)
        lu = self.lu                    # a local reference: free() may run concurrently
        if lu is None:
            raise RuntimeError(_FREED)
        return _superlu_solve(lu, B, adjoint, self.n, self.device, self.dtype)

    def residual(self, B, X, adjoint, generation):
        """``max_j rho_j`` of a solve of generation ``generation`` against the kept
        CSC matrix (on the CPU); the stale ``RuntimeError`` if the values moved on."""
        self.check(generation)
        A = self.A
        if A is None:
            raise RuntimeError(_FREED)
        rr = _csc_relative_residual(A, self.dtype, B, X, adjoint)
        self.check(generation)
        return rr

    def refactor(self, values):
        self.check(self.generation)
        try:
            self._factor(values)
        except BaseException:
            self.free()
            raise
        self.generation += 1

    def info(self):
        lu = self.lu
        return {
            "matrix_type": self.matrix_type,
            "n": self.n,
            "nnz": self.csc_nnz,
            "factor_nnz": int(lu.L.nnz + lu.U.nnz) if lu is not None else None,
            "generation": self.generation,
        }

    def free(self):
        self._freed = True
        self.lu = None
        self.A = None
        self.row = self.col = None
        self._row_np = self._col_np = None


class _PardisoCore(_Core):
    """Cholesky factors from oneMKL PARDISO of the upper triangle of a symmetric /
    Hermitian positive definite matrix (duplicates summed; the matrix is checked
    to be symmetric / Hermitian to round-off). The full matrix is kept for the
    residual checks. ``A^H = A``: the adjoint solve is the same solve."""

    backend = "pardiso"

    def __init__(self, values, row, col, n, matrix_type):
        super().__init__(row, col, n, values.dtype, values.device, matrix_type)
        from .backends import pardiso_backend as _pd
        self._pd = _pd
        from ._materialize import to_numpy
        self._row_np = to_numpy(self.row)
        self._col_np = to_numpy(self.col)
        self.factor = None
        self.A = None
        A, upper = self._upper(values)
        self.factor = _pd.PardisoCholesky(*upper, n)
        self.A = A                      # the matrix of the residual checks
        self.generation = 1

    def _upper(self, values):
        from ._materialize import to_numpy
        v = to_numpy(values)
        return self._pd.upper_triangle(v, self._row_np, self._col_np, self.n)

    def solve(self, B, adjoint, generation):
        self.check(generation)
        factor = self.factor            # a local reference: free() may run concurrently
        if factor is None:
            raise RuntimeError(_FREED)
        from ._materialize import to_numpy
        Xn = factor.solve(to_numpy(B))
        return torch.from_numpy(Xn).to(device=self.device, dtype=self.dtype)

    def residual(self, B, X, adjoint, generation):
        """``max_j rho_j`` of a solve of generation ``generation`` against the kept
        CSR matrix (on the CPU); the stale ``RuntimeError`` if the values moved on."""
        self.check(generation)
        A = self.A
        if A is None:
            raise RuntimeError(_FREED)
        rr = _csc_relative_residual(A, self.dtype, B, X, adjoint)
        self.check(generation)
        return rr

    def refactor(self, values):
        self.check(self.generation)
        try:
            A, (indptr, indices, data) = self._upper(values)
            factor = self.factor
            if (factor is None or not np.array_equal(indptr, factor.indptr)
                    or not np.array_equal(indices, factor.indices)):
                raise RuntimeError("the pattern of the upper triangle changed")
            factor.refactor(data)       # the numerical factorization only
            self.A = A
        except BaseException:
            self.free()
            raise
        self.generation += 1

    def info(self):
        factor, A = self.factor, self.A
        alive = factor is not None and not factor.freed
        return {
            "matrix_type": self.matrix_type,
            "n": self.n,
            "nnz": int(A.nnz) if A is not None else None,
            "factor_nnz": factor.factor_nnz if alive else None,
            "memory_bytes": factor.memory_bytes if alive else 0,
            "generation": self.generation,
        }

    def free(self):
        self._freed = True
        factor, self.factor = self.factor, None
        if factor is not None:
            factor.free()
        self.A = None
        self.row = self.col = None
        self._row_np = self._col_np = None


class _FallbackCore:
    """SuperLU of a cuDSS core's own CSR copy of the matrix: what a
    :class:`SparseFactorization` on cuDSS falls back to after a failed residual
    check (``on_failure="fallback"``).

    Built at the first fallback, kept for later ones, discarded by the owner's
    ``refactor()`` / ``free()``. It factorises all stored entries as given (the
    matrix of the residual check) with LU, solves on the CPU and returns results
    on the owner's device and dtype. The generation, the CSR values (copied) and
    the COO pattern are read in one acquisition of the lock, so the factors
    always belong to :attr:`generation`; its graphs are checked against the
    owner's generation, so the backward pass of a fallen-back solve uses these
    factors and raises after a refactor or free like any other.
    """

    backend = "scipy"

    def __init__(self, owner):
        if not is_scipy_available():
            raise RuntimeError("SciPy is not available. Install with: pip install scipy")
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        with _nvb._LOCK:
            if owner.freed:
                raise RuntimeError(_FREED)
            generation = owner.generation
            engine = owner.engine
            from ._materialize import to_numpy
            with _nvb._plain_tensors():
                # copies: on host tensors .cpu().numpy() would alias the engine's buffers
                crow = to_numpy(engine.crow, copy=True).astype(np.int64)
                ccol = to_numpy(engine.ccol, copy=True).astype(np.int64)
                cval = to_numpy(engine.cval, copy=True)
            row, col = owner.row, owner.col
        n = owner.n
        A = sp.csr_matrix((cval, ccol, crow), shape=(n, n)).tocsc()
        self.lu = spla.splu(A)
        self.A = A
        self.owner = owner
        self.row, self.col = row, col      # the COO pattern of the values (for gradients)
        self.n = n
        self.dtype = owner.dtype
        self.device = owner.device
        self.generation = generation

    @property
    def freed(self):
        return self.lu is None or self.owner.freed

    def check(self, generation, during_backward=False):
        self.owner.check(generation, during_backward)
        if self.generation != generation:
            raise RuntimeError("the SciPy fallback factors belong to another generation of this "
                               "SparseFactorization")
        if self.lu is None:
            raise RuntimeError("the SciPy fallback factors of this SparseFactorization were released")

    def solve(self, B, adjoint, generation):
        self.check(generation)
        lu = self.lu                    # a local reference: free() may run concurrently
        if lu is None:
            raise RuntimeError("the SciPy fallback factors of this SparseFactorization were released")
        return _superlu_solve(lu, B, adjoint, self.n, self.device, self.dtype)

    def residual(self, B, X, adjoint, generation):
        self.check(generation)
        A = self.A
        if A is None:
            raise RuntimeError("the SciPy fallback factors of this SparseFactorization were released")
        return _csc_relative_residual(A, self.dtype, B, X, adjoint)

    def free(self):
        self.lu = None
        self.A = None
        self.row = self.col = None


# ============================================================================
# Autograd
# ============================================================================

class _FactorizationSolve(Function):
    """``X = A^{-1} B`` (or ``A^{-H} B``) with kept factors, ``B`` and ``X`` of
    shape ``[K, n]`` and the matrix dtype.

    Backward, with ``G`` the incoming gradient: ``Lambda = A^{-H} G`` (one
    solve with the opposite ``adjoint`` flag, same factors), ``dB = Lambda``,
    ``dval[k] = -sum_j Lambda[j, row_k] conj(X[j, col_k])``; for the adjoint
    solve ``M = A^{-1} G``, ``dB = M``, ``dval[k] = -sum_j conj(M[j, col_k]) X[j, row_k]``.
    The backward pass calls this function again, so ``create_graph=True`` gives
    second derivatives.
    """

    @staticmethod
    def forward(ctx, values, B, core, generation, adjoint):
        X = core.solve(B, adjoint, generation)
        ctx.core = core
        ctx.generation = generation
        ctx.adjoint = adjoint
        need_values = ctx.needs_input_grad[0]
        ctx.save_for_backward(values if need_values else None, X if need_values else None)
        return X

    @staticmethod
    def backward(ctx, grad_X):
        values, X = ctx.saved_tensors
        core = ctx.core
        need_values, need_B = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_values or need_B):
            return None, None, None, None, None
        core.check(ctx.generation, during_backward=True)
        # local references: a concurrent free() must give a RuntimeError, not a
        # None index (which would broadcast into a wrongly shaped gradient)
        row, col = core.row, core.col
        if row is None or col is None:
            core.check(ctx.generation, during_backward=True)
            raise RuntimeError(_FREED_IN_BACKWARD)
        L = _FactorizationSolve.apply(values if need_values else None, grad_X, core,
                                      ctx.generation, not ctx.adjoint)
        grad_values = None
        if need_values:
            if not ctx.adjoint:
                grad_values = -(L[:, row] * X[:, col].conj()).sum(0)
            else:
                grad_values = -(L[:, col].conj() * X[:, row]).sum(0)
        return grad_values, (L if need_B else None), None, None, None


# ============================================================================
# SparseFactorization
# ============================================================================

_BACKENDS = "'auto', 'cudss', 'scipy' or 'pardiso'"


def _resolve_backend(backend, device, device_checks=True):
    if not isinstance(backend, str):
        raise ValueError(f"backend must be {_BACKENDS}, got {backend!r}")
    bk = backend.lower()
    if bk == "auto":
        bk = "cudss" if device.type == "cuda" else "scipy"
    if bk == "cudss":
        # The stand-in binding of the tests reads host memory: while it is
        # installed (_ALLOW_HOST_TENSORS), the device and availability gates
        # are not applied.
        if device_checks and not _nvb._ALLOW_HOST_TENSORS:
            if device.type != "cuda":
                raise ValueError(
                    f"backend='cudss' needs a CUDA matrix, got one on {device}; use backend='scipy' "
                    "or 'auto' for a CPU matrix")
            if not is_cudss_available():
                raise RuntimeError(
                    "cuDSS backend is not available. Install with: pip install nvmath-python[cu12]")
    elif bk == "scipy":
        if device.type != "cpu":
            raise ValueError(
                f"backend='scipy' needs a CPU matrix, got one on {device}; use backend='cudss' "
                "or 'auto' for a CUDA matrix")
        if not is_scipy_available():
            raise RuntimeError("SciPy is not available. Install with: pip install scipy")
    elif bk == "pardiso":
        if device.type != "cpu":
            raise ValueError(
                f"backend='pardiso' needs a CPU matrix, got one on {device}; use backend='cudss' "
                "or 'auto' for a CUDA matrix")
        if not is_scipy_available():
            raise RuntimeError("SciPy is not available. Install with: pip install scipy")
        if not is_pardiso_available():
            from .backends import pardiso_backend
            pardiso_backend._require()          # RuntimeError: what is missing, how to install it
    else:
        raise ValueError(f"backend must be {_BACKENDS}, got {backend!r}")
    return bk


def _resolve_matrix_type(matrix_type, A):
    if not isinstance(matrix_type, str):
        raise ValueError(f"matrix_type must be a string, got {matrix_type!r}")
    mt = matrix_type.lower()
    if mt == "auto":
        return A.detect_matrix_type()
    if mt not in _MATRIX_TYPES:
        raise ValueError(
            f"Unknown matrix_type {matrix_type!r}; expected 'auto' or one of {list(_MATRIX_TYPES)}")
    if mt == "spd" and A.dtype.is_complex:
        raise ValueError(
            "matrix_type='spd' is for real matrices; a complex Hermitian positive definite "
            "matrix is 'hpd'")
    return mt


def _pardiso_matrix_type(matrix_type, A):
    """The type of a matrix factorised by PARDISO: ``"auto"`` is ``"spd"`` (real)
    / ``"hpd"`` (complex); a type that is not positive definite is refused."""
    if not isinstance(matrix_type, str):
        raise ValueError(f"matrix_type must be a string, got {matrix_type!r}")
    mt = matrix_type.lower()
    if mt == "auto":
        return "hpd" if A.dtype.is_complex else "spd"
    mt = _resolve_matrix_type(mt, A)
    if mt not in ("spd", "hpd"):
        raise ValueError(
            f"backend='pardiso' runs a Cholesky factorization, for symmetric / Hermitian positive "
            f"definite matrices only ('spd' / 'hpd'), got matrix_type={matrix_type!r}; use "
            "backend='scipy' for other matrices")
    return mt


class SparseFactorization:
    r"""Factors of a sparse matrix, kept for repeated, differentiable solves.

    Created by :meth:`SparseTensor.factorize` (or ``SparseFactorization(A)``).
    On a CUDA matrix the factors are cuDSS's and stay on the GPU; on a CPU
    matrix they are SciPy's SuperLU factors, or, with ``backend="pardiso"``,
    the Cholesky factors of Intel oneMKL PARDISO for a symmetric / Hermitian
    positive definite matrix. The interface, the shapes, the dtype rules and
    the gradients are the same on all.

    .. code-block:: python

        fac = A.factorize()                 # analysis + numeric factorization, once
        x = fac.solve(b)                    # b: [N] or [N, K]
        X = fac.solve(B, batched=True)      # B: [..., N], a batch of vectors
        y = fac.solve(b, adjoint=True)      # A^H y = b
        fac.refactor(new_values)            # same pattern, new values
        fac.free()                          # or: with A.factorize() as fac: ...

    Parameters
    ----------
    A : SparseTensor
        A square, non-batched, non-block matrix of dtype float32, float64,
        complex64 or complex128, on the CPU or a CUDA device.
    matrix_type : str, optional
        ``"auto"`` (default: :meth:`SparseTensor.detect_matrix_type`) or one of
        ``"general"``, ``"symmetric"``, ``"spd"``, ``"hermitian"``, ``"hpd"``.
        The caller's word is trusted (no check). cuDSS uses LU, LDLᵀ, Cholesky,
        LDLᴴ or Cholesky accordingly and reads only the lower triangle of the
        symmetric and Hermitian types. The SciPy backend records the type and
        always uses sparse LU. The PARDISO backend takes ``"auto"`` (meaning
        ``"spd"`` / ``"hpd"``), ``"spd"`` or ``"hpd"``, reads the upper
        triangle, and checks first that the matrix is symmetric / Hermitian up
        to round-off.
    backend : str, optional
        ``"auto"`` (default: ``"cudss"`` for a CUDA matrix, ``"scipy"`` for a
        CPU matrix), ``"cudss"``, ``"scipy"`` or ``"pardiso"`` (CPU, optional:
        Intel oneMKL's runtime ``mkl_rt``, ``pip install mkl``; never chosen
        by ``"auto"``).
    options : CudssOptions, optional
        Named cuDSS settings of the factorization and of every solve with it
        (e.g. ``CudssOptions(ir_n_steps=1)``); the SciPy backend ignores them.

    Attributes
    ----------
    shape : tuple of int
        ``(N, N)``.
    dtype : torch.dtype
        Dtype of the matrix.
    device : torch.device
        Device of the matrix.
    matrix_type : str
        The type as given or detected (``info()["matrix_type"]`` on cuDSS is the
        engine's normalised type: a real ``"hermitian"`` shows ``"symmetric"``).
    backend : str
        ``"cudss"``, ``"scipy"`` or ``"pardiso"``.
    generation : int
        1 after construction, +1 per :meth:`refactor`.
    freed : bool
        The factors were released; :meth:`solve` and :meth:`refactor` raise.

    Raises
    ------
    ValueError
        ``A`` not square; ``A`` on a device other than CPU or CUDA; an unknown
        ``backend`` or one that does not match the device; values and indices
        that are not one-dimensional, of unequal length or on different
        devices, an empty pattern, indices out of range; an unknown
        ``matrix_type``, or ``"spd"`` for a complex matrix (use ``"hpd"``).
        With ``backend="pardiso"``: a type other than ``"spd"`` / ``"hpd"``,
        a matrix that is not symmetric / Hermitian, values that are not
        finite.
    NotImplementedError
        ``A`` is batched or block-sparse.
    TypeError
        ``A`` has a dtype other than float32, float64, complex64, complex128,
        index tensors that are not integer tensors, or ``options`` that is not a
        :class:`~torch_sla.CudssOptions`.
    RuntimeError
        ``backend="cudss"`` and cuDSS (nvmath-python) is not installed, or
        ``backend="pardiso"`` and MKL is not; or the factorization failed
        (:class:`~torch_sla.CudssFactorizationError` when cuDSS reports it,
        e.g. ``spd`` for a matrix that is not positive definite;
        :class:`~torch_sla.PardisoError` for a matrix that is not positive
        definite on PARDISO; SciPy's ``RuntimeError`` for an exactly singular
        matrix).

    Notes
    -----
    **Gradients.** :meth:`solve` is differentiable with respect to the
    right-hand side and, when the values ``A`` was built from (or last
    refactored with) require grad, with respect to those values; one solve with
    the same factors gives both (``A^{-H}`` for :meth:`solve`, ``A^{-1}`` for
    the adjoint solve), and ``create_graph=True`` gives second derivatives.
    For the symmetric and Hermitian types cuDSS reads the lower triangle only,
    so the solve depends on the lower-triangle values, while the gradient is
    that of ``A -> A^{-1} b`` with respect to every stored entry. The two agree
    for every perturbation that keeps the matrix in its class (the gradient acts
    on its symmetric / Hermitian part), the convention of
    :meth:`SparseTensor.solve`.

    **The factors are a snapshot** of the values at construction /
    :meth:`refactor`. A backward pass through a solve whose factorization was
    refactored or freed since raises ``RuntimeError``: in particular, run the
    backward pass before a ``with A.factorize() as fac:`` block is left. When
    the values require grad, the object keeps them (and their graph) alive until
    :meth:`refactor` or :meth:`free`; two solves that are differentiated
    separately then share that subgraph and need ``retain_graph=True`` as usual.
    Otherwise nothing of the caller's is kept alive.

    **Lifetime.** :meth:`free` releases the factors now (idempotent); leaving a
    ``with`` block calls it; otherwise they are released when neither this
    object nor the graph of one of its solves refers to them any more (so
    ``A.factorize().solve(b)`` can be differentiated although the object itself
    is gone). A solve phase that fails on cuDSS releases the factors too. A
    general matrix on cuDSS needs factors of ``A^H`` for adjoint solves and
    backward passes: they are built at the first such solve and count as this
    object's memory (:meth:`info`). The cuDSS factors are private: they do not
    come from :data:`~torch_sla.CUDSS_CACHE` and do not count against its
    budget.

    **Accuracy.** ``solve(b, check_residual=tol)`` checks
    ``||b_j - op(A) x_j||_inf / ||b_j||_inf <= tol`` for every right-hand side
    against the object's own copy of the matrix (all stored entries as given).
    With ``on_failure="fallback"`` a cuDSS factorization that fails the check
    solves again with SciPy's SuperLU of that copy (built at the first fallback
    and kept until :meth:`refactor` / :meth:`free`; the cuDSS factors stay in
    use for later solves), and the backward pass of such a solve uses the
    SuperLU factors. A :class:`~torch_sla.CudssError` during a solve still
    releases the factors and propagates. :meth:`info` reports the last check's
    ``relative_residual`` and the number of ``fallbacks``.

    **Threads.** :meth:`solve` may run from several threads at once (the calls
    into cuDSS are serialised). :meth:`refactor` and :meth:`free` must not run
    while a solve of the same object is in progress; if one does, the solve,
    its residual check, its fallback or a later backward pass raises the
    ``RuntimeError`` of a refactored or freed factorization rather than return
    results that belong to other values.

    Examples
    --------
    >>> import torch
    >>> from torch_sla import SparseTensor
    >>> A = SparseTensor.tridiagonal(4, diag=4.0, off_diag=-1.0)
    >>> with A.factorize() as fac:
    ...     x = fac.solve(torch.ones(4, dtype=torch.float64))
    ...     X = fac.solve(torch.ones(3, 4, dtype=torch.float64), batched=True)
    >>> X.shape
    torch.Size([3, 4])
    """

    def __init__(self, A, matrix_type="auto", backend="auto", options=None):
        self._setup(A, matrix_type, backend, device_checks=True, options=options)

    def _setup(self, A, matrix_type, backend, device_checks=True, options=None):
        from .sparse_tensor import SparseTensor
        self._core = None
        self._values = None
        self._fallback = None
        self._relative_residual = float("nan")
        self._fallbacks = 0
        check_options(options, "options")
        self.options = options
        if not isinstance(A, SparseTensor):
            raise TypeError(f"A must be a SparseTensor, got {type(A).__name__}")
        if not A.is_square:
            raise ValueError(f"the matrix must be square, got sparse shape {A.sparse_shape}")
        if A.is_batched or A.is_block:
            raise NotImplementedError(
                "factorize() supports one non-batched, non-block matrix; got "
                f"batch_shape={A.batch_shape}, block_shape={A.block_shape}")
        if A.dtype not in _FLOAT_DTYPES:
            raise TypeError(
                f"factorize() supports float32, float64, complex64 and complex128, got {A.dtype}")
        device = A.device
        if device.type not in ("cpu", "cuda"):
            raise ValueError(f"factorize() supports CPU and CUDA matrices, got one on {device}")
        bk = _resolve_backend(backend, device, device_checks)
        n = int(A.sparse_shape[0])
        values = A.values
        # cuDSS only: the configuration (ValueError for host_nthreads without a
        # threading layer) before anything is built; other backends ignore it.
        config = options.to_config() if (bk == "cudss" and options is not None) else None
        _check_pattern(values, A.row_indices, A.col_indices, n)
        if bk == "pardiso":
            mtype = _pardiso_matrix_type(matrix_type, A)
        else:
            mtype = _resolve_matrix_type(matrix_type, A)
        if bk == "cudss":
            core = _CudssCore(values, A.row_indices, A.col_indices, n, mtype, config)
        elif bk == "pardiso":
            core = _PardisoCore(values, A.row_indices, A.col_indices, n, mtype)
        else:
            core = _ScipyCore(values, A.row_indices, A.col_indices, n, mtype)
        self._core = core
        self.shape = (n, n)
        self.dtype = A.dtype
        self.device = device
        self.matrix_type = mtype
        self.backend = bk
        self._values = values if values.requires_grad else None
        self._remember_pattern(A.row_indices, A.col_indices)

    # ------------------------------------------------------------------ #
    @property
    def generation(self):
        """1 after construction, +1 per :meth:`refactor`."""
        return self._core.generation

    @property
    def freed(self):
        """Whether the factors were released."""
        return self._core is None or self._core.freed

    def info(self):
        """Statistics of the factorization.

        Returns
        -------
        dict
            cuDSS: ``matrix_type`` (the engine's normalised type, which cuDSS was
            asked for: for real values ``"hermitian"`` shows ``"symmetric"`` and
            ``"hpd"`` shows ``"spd"``, while :attr:`matrix_type` keeps the type as
            given or detected), ``n``, ``nnz`` (stored entries, duplicates
            merged), ``factor_nnz``, ``npivots``, ``device_memory_bytes`` (factors,
            the engine's buffers and the ``A^H`` factors if built), ``generation``
            (this object's counter), ``analysis_seconds``,
            ``factorization_seconds``, ``has_twin``.
            SciPy: ``matrix_type`` (as given or detected), ``n``, ``nnz``,
            ``factor_nnz``, ``generation``.
            PARDISO: ``matrix_type``, ``n``, ``nnz``, ``factor_nnz`` (of ``L``),
            ``memory_bytes`` (PARDISO's own peak for the analysis, the
            factorization and the solves), ``generation``.
            All: ``relative_residual`` (``max_j rho_j`` of the last solve with
            ``check_residual``, also one that raised -- after a fallback that of
            the fallback's result; NaN before any checked solve and after
            :meth:`refactor`) and ``fallbacks`` (solves redone by SciPy over the
            object's life).
        """
        out = dict(self._core.info())
        out["relative_residual"] = self._relative_residual
        out["fallbacks"] = self._fallbacks
        return out

    # ------------------------------------------------------------------ #
    def solve(self, b, *, adjoint=False, batched=False, check_residual=None, on_failure="raise"):
        r"""Solve ``A x = b`` (or ``A^H x = b``) with the kept factors.

        Parameters
        ----------
        b : torch.Tensor
            ``batched=False``: ``[N]`` or ``[N, K]`` (``K`` right-hand sides as
            columns). ``batched=True``: ``[..., N]``, a batch of vectors with any
            number of leading dimensions (also none). Its precision must be the
            matrix's (float32 / complex64 or float64 / complex128); a real ``b``
            with a complex matrix and a complex ``b`` with a real matrix are
            allowed. On the matrix's device.
        adjoint : bool, optional
            Solve with the conjugate transpose ``A^H``.
        batched : bool, optional
            Interpret ``b`` as a batch of vectors (last dimension ``N``).
        check_residual : float, optional
            Check the result: ``||b_j - op(A) x_j||_inf / ||b_j||_inf <=
            check_residual`` for every right-hand side ``j`` (``op(A) = A^H`` for
            an adjoint solve), against the object's own copy of the matrix and
            without recording a graph; every entry must be finite. On cuDSS the
            product sums with ``index_add_``, which adds atomically on CUDA;
            under ``torch.use_deterministic_algorithms(True)`` PyTorch uses its
            deterministic implementation instead (measured with PyTorch 2.12).
        on_failure : {"raise", "warn", "fallback"}, optional
            What a failed check does: raise
            :class:`~torch_sla.SolveAccuracyError` (default), warn
            (:class:`~torch_sla.SolveAccuracyWarning`) and return the result,
            or -- on cuDSS -- solve again with SciPy's SuperLU
            (:class:`~torch_sla.SolverFallbackWarning`; the result is checked
            too). On the SciPy and PARDISO backends ``"fallback"`` raises.

        Returns
        -------
        torch.Tensor
            ``x`` with the shape of ``b`` and the promoted dtype (complex if
            either is complex). Differentiable with respect to ``b`` and, if
            they require grad, the matrix values (see the class notes).

        Raises
        ------
        ValueError
            A 0-dimensional ``b``, a shape that does not fit, or ``b`` on another
            device; an invalid ``check_residual`` / ``on_failure``.
        TypeError
            ``b`` of another precision (or not floating point / complex).
        RuntimeError
            The factorization was freed.
        SolveAccuracyError
            A failed check with ``on_failure="raise"``, or a fallback whose
            result failed it too.
        """
        check_residual, on_failure = _acc.check_arguments(check_residual, on_failure)
        if self.freed:
            raise RuntimeError("solve() on a freed SparseFactorization")
        if not isinstance(b, torch.Tensor):
            raise TypeError(f"b must be a torch.Tensor, got {type(b).__name__}")
        n = self.shape[0]
        if batched:
            if b.dim() == 0 or b.shape[-1] != n:
                raise ValueError(f"with batched=True b must have shape [..., {n}], got {tuple(b.shape)}")
        elif b.dim() not in (1, 2) or b.shape[0] != n:
            raise ValueError(f"b must have shape [{n}] or [{n}, K], got {tuple(b.shape)}")
        if b.dtype not in _FLOAT_DTYPES:
            raise TypeError(f"b must be a floating point or complex tensor, got {b.dtype}")
        if _precision(b.dtype) != _precision(self.dtype):
            raise TypeError(
                f"b must have the precision of the matrix ({self.dtype}), got {b.dtype}")
        if b.device != self.device:
            raise ValueError(f"b must be on {self.device}, got {b.device}")
        result_dtype = torch.promote_types(self.dtype, b.dtype)
        if b.numel() == 0:
            if check_residual is not None:
                self._relative_residual = 0.0          # no right-hand side
            return b.to(result_dtype).clone()

        if batched:
            B = b.reshape(-1, n)
            shape = b.shape

            def finish(X):
                return X.reshape(shape)
        elif b.dim() == 1:
            B = b.unsqueeze(0)

            def finish(X):
                return X.reshape(n)
        else:
            B = b.t()

            def finish(X):
                return X.t()

        generation = self._core.generation      # everything below belongs to this generation
        X = self._solve_rows(self._core, B, adjoint, generation)
        if check_residual is not None:
            X = self._checked(X, B, adjoint, check_residual, on_failure, generation)
        return finish(X)

    def _solve_rows(self, core, B, adjoint, generation):
        """``X`` (``[K, n]``) for right-hand sides ``B`` (``[K, n]``, any dtype of the precision)."""
        if self.dtype.is_complex and not B.dtype.is_complex:
            return self._apply(core, B.to(self.dtype), adjoint, generation)
        if not self.dtype.is_complex and B.dtype.is_complex:
            from ._materialize import materialize_tensor
            K = B.shape[0]
            R = materialize_tensor(B)
            X2 = self._apply(core, torch.cat([R.real, R.imag], dim=0), adjoint, generation)
            return torch.complex(X2[:K], X2[K:])
        return self._apply(core, B, adjoint, generation)

    def _checked(self, X, B, adjoint, tol, on_failure, generation):
        """The residual check of :meth:`solve` (of generation ``generation``) and
        what a failure does. The fallback warns and counts once SciPy has solved."""
        rr = self._core.residual(B, X, adjoint, generation)
        self._relative_residual = rr
        if _acc.passes(rr, tol):
            return X
        if on_failure == "fallback" and self.backend == "cudss":
            fallback = self._fallback_core(generation)
            X = self._solve_rows(fallback, B, adjoint, generation)
            _acc.warn_fallback(rr, tol, stacklevel=4)
            with _nvb._LOCK:
                self._fallbacks += 1
            rr = fallback.residual(B, X, adjoint, generation)
            self._relative_residual = rr
            if not _acc.passes(rr, tol):
                raise _acc.accuracy_error(rr, tol, "scipy")
            return X
        if on_failure == "warn":
            _acc.warn_accuracy(rr, tol, self.backend, stacklevel=4)
            return X
        raise _acc.accuracy_error(rr, tol, self.backend)

    def _fallback_core(self, generation):
        """The SciPy fallback factors of generation ``generation``: the kept ones,
        or new ones, installed only while the object is alive and still at that
        generation (else they are freed and the stale ``RuntimeError`` raised)."""
        with _nvb._LOCK:
            kept = self._fallback
            if kept is not None and not kept.freed and kept.generation == generation:
                return kept
        new = _FallbackCore(self._core)             # SuperLU runs outside the lock
        with _nvb._LOCK:
            core = self._core
            if core.freed or core.generation != generation or new.generation != generation:
                new.free()
                core.check(generation)
                raise RuntimeError(
                    "the SparseFactorization changed while its SciPy fallback was built")
            old, self._fallback = self._fallback, new
        if old is not None:
            old.free()
        return new

    def _apply(self, core, B, adjoint, generation):
        values = self._values
        try:
            if torch.is_grad_enabled() and (B.requires_grad or (values is not None and values.requires_grad)):
                return _FactorizationSolve.apply(values, B, core, generation, bool(adjoint))
            return core.solve(B, bool(adjoint), generation)
        except BaseException:
            if self._core.freed:               # a failed solve released the factors
                self._values = None
                self._drop_fallback()
            raise

    def _drop_fallback(self):
        with _nvb._LOCK:
            fallback, self._fallback = self._fallback, None
        if fallback is not None:
            fallback.free()

    # ------------------------------------------------------------------ #
    def refactor(self, values):
        """Factorise new values of the same pattern (the numeric phase only).

        Parameters
        ----------
        values : torch.Tensor or SparseTensor
            ``[nnz]`` values in the entry order of the matrix this object was
            built from, or a non-batched, non-block :class:`SparseTensor` of the
            same shape and pattern (the same index tensors, or equal ones).

        Returns
        -------
        SparseFactorization
            ``self``. The numeric factorization always runs (also for equal
            values) and :attr:`generation` grows by one; graphs of earlier
            solves become stale.

        Raises
        ------
        TypeError
            Values of another dtype.
        ValueError
            Values on another device or of another length; a SparseTensor of
            another shape or pattern, or batched / block-sparse.
        RuntimeError
            The object was freed, or the factorization failed -- the object is
            then freed and the error propagates.
        """
        if self.freed:
            raise RuntimeError("refactor() on a freed SparseFactorization")
        from .sparse_tensor import SparseTensor
        new_row = new_col = None
        if isinstance(values, SparseTensor):
            sp = values
            if sp.is_batched or sp.is_block:
                raise ValueError("refactor() takes a non-batched, non-block SparseTensor")
            if tuple(sp.shape) != self.shape:
                raise ValueError(f"refactor() needs a matrix of shape {self.shape}, got {tuple(sp.shape)}")
            if sp.dtype != self.dtype:
                raise TypeError(f"refactor() needs values of dtype {self.dtype}, got {sp.dtype}")
            if sp.device != self.device:
                raise ValueError(f"refactor() needs values on {self.device}, got {sp.device}")
            if not self._same_pattern(sp.row_indices, sp.col_indices):
                raise ValueError("refactor() needs a matrix with the pattern of the factorised one")
            new_row, new_col = sp.row_indices, sp.col_indices
            values = sp.values
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"values must be a torch.Tensor or SparseTensor, got {type(values).__name__}")
        if values.dtype != self.dtype:
            raise TypeError(f"refactor() needs values of dtype {self.dtype}, got {values.dtype}")
        if values.device != self.device:
            raise ValueError(f"refactor() needs values on {self.device}, got {values.device}")
        if values.dim() != 1 or values.numel() != self._core.nnz:
            raise ValueError(
                f"refactor() needs values of shape [{self._core.nnz}], got {tuple(values.shape)}")
        self._values = None
        self._drop_fallback()                  # SciPy factors of the old values
        self._relative_residual = float("nan")
        self._core.refactor(values)
        self._values = values if values.requires_grad else None
        if new_row is not None:
            self._remember_pattern(new_row, new_col)
        return self

    def _remember_pattern(self, row, col):
        if _nvb._is_inference(row) or _nvb._is_inference(col):
            self._row_ref = self._col_ref = None
            self._row_version = self._col_version = None
        else:
            self._row_ref, self._col_ref = weakref.ref(row), weakref.ref(col)
            self._row_version, self._col_version = row._version, col._version

    def _same_pattern(self, row, col):
        if (self._row_ref is not None and not _nvb._is_inference(row) and not _nvb._is_inference(col)
                and self._row_ref() is row and self._col_ref() is col
                and row._version == self._row_version and col._version == self._col_version):
            return True
        core = self._core
        if not (isinstance(row, torch.Tensor) and isinstance(col, torch.Tensor)):
            return False
        if row.dim() != 1 or col.dim() != 1 or row.numel() != core.nnz or col.numel() != core.nnz:
            return False
        if row.dtype not in _nvb._INDEX_DTYPES or col.dtype not in _nvb._INDEX_DTYPES:
            return False                       # bool and floating-point indices included
        if row.device != core.device or col.device != core.device:
            return False
        return bool(torch.equal(row.to(torch.int64), core.row)
                    and torch.equal(col.to(torch.int64), core.col))

    # ------------------------------------------------------------------ #
    def free(self):
        """Release the factors now (idempotent). Later :meth:`solve` /
        :meth:`refactor` calls, and backward passes of earlier solves, raise."""
        if self._core is not None:
            self._core.free()
        self._drop_fallback()
        self._values = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.free()
        return False

    def __repr__(self):
        if self._core is None:
            return "SparseFactorization(<not built>)"
        return (f"SparseFactorization(shape={self.shape}, dtype={self.dtype}, device={self.device}, "
                f"matrix_type={self.matrix_type!r}, backend={self.backend!r}, "
                f"generation={self.generation}, freed={self.freed})")
