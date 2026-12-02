"""Factorizations kept by the caller: :class:`SparseFactorization`.

``A.factorize()`` factorises a :class:`~torch_sla.SparseTensor` once and returns
an object whose :meth:`~SparseFactorization.solve` reuses the factors for any
number of right-hand sides, solves with ``A^H`` too, accepts new values of the
same pattern through :meth:`~SparseFactorization.refactor`, and is
differentiable with respect to the right-hand side and the matrix values. On a
CUDA matrix the factors are cuDSS's (they stay on the GPU); on a CPU matrix
they are SciPy's SuperLU factors, so code written against it runs unchanged on
both devices.
"""

import weakref

import numpy as np
import torch
from torch.autograd.function import Function

from .backends import is_cudss_available, is_scipy_available
from .backends import nvmath_backend as _nvb

__all__ = ["SparseFactorization"]

_FLOAT_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)
_MATRIX_TYPES = ("general", "symmetric", "spd", "hermitian", "hpd")
_REAL_OF = {torch.complex64: torch.float32, torch.complex128: torch.float64}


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
            if during_backward:
                raise RuntimeError(
                    "the backward pass of a SparseFactorization.solve needs the factors the solve "
                    "used, but the factorization was freed (free(), the end of its `with` block, or "
                    "a failed cuDSS phase) before the backward pass ran; run backward first")
            raise RuntimeError("this SparseFactorization was freed")
        if self.generation != generation:
            raise RuntimeError(
                f"the SparseFactorization was refactored after this solve (generation "
                f"{generation} -> {self.generation}); its backward pass would use the factors of "
                f"other values. Run the backward pass before refactor()")


class _CudssCore(_Core):
    backend = "cudss"

    def __init__(self, values, row, col, n, matrix_type):
        super().__init__(row, col, n, values.dtype, values.device, matrix_type)
        self.engine = None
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
                                           self.matrix_type)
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


class _ScipyCore(_Core):
    """SuperLU of the CSC matrix (duplicates summed, the full matrix whatever the type)."""

    backend = "scipy"

    def __init__(self, values, row, col, n, matrix_type):
        super().__init__(row, col, n, values.dtype, values.device, matrix_type)
        self._row_np = self.row.cpu().numpy()
        self._col_np = self.col.cpu().numpy()
        self.lu = None
        self.csc_nnz = None
        self._factor(values)
        self.generation = 1

    def _factor(self, values):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        v = values.detach().resolve_conj().resolve_neg().cpu().numpy()
        A = sp.coo_matrix((v, (self._row_np, self._col_np)), shape=(self.n, self.n)).tocsc()
        A.sum_duplicates()
        self.lu = spla.splu(A)
        self.csc_nnz = int(A.nnz)

    def solve(self, B, adjoint, generation):
        self.check(generation)
        Bn = B.detach().resolve_conj().resolve_neg().cpu().numpy()      # [K, n]
        Xn = self.lu.solve(np.asfortranarray(Bn.T), trans="H" if adjoint else "N")
        Xn = np.asarray(Xn).reshape(self.n, -1)
        return torch.from_numpy(np.ascontiguousarray(Xn.T)).to(device=self.device, dtype=self.dtype)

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
        self.row = self.col = None
        self._row_np = self._col_np = None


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
        L = _FactorizationSolve.apply(values if need_values else None, grad_X, core,
                                      ctx.generation, not ctx.adjoint)
        grad_values = None
        if need_values:
            if not ctx.adjoint:
                grad_values = -(L[:, core.row] * X[:, core.col].conj()).sum(0)
            else:
                grad_values = -(L[:, core.col].conj() * X[:, core.row]).sum(0)
        return grad_values, (L if need_B else None), None, None, None


# ============================================================================
# SparseFactorization
# ============================================================================

def _resolve_backend(backend, device, device_checks=True):
    if not isinstance(backend, str):
        raise ValueError(f"backend must be 'auto', 'cudss' or 'scipy', got {backend!r}")
    bk = backend.lower()
    if bk == "auto":
        bk = "cudss" if device.type == "cuda" else "scipy"
    if bk == "cudss":
        if device_checks:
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
    else:
        raise ValueError(f"backend must be 'auto', 'cudss' or 'scipy', got {backend!r}")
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


class SparseFactorization:
    r"""Factors of a sparse matrix, kept for repeated, differentiable solves.

    Created by :meth:`SparseTensor.factorize` (or ``SparseFactorization(A)``).
    On a CUDA matrix the factors are cuDSS's and stay on the GPU; on a CPU
    matrix they are SciPy's SuperLU factors. The interface, the shapes, the
    dtype rules and the gradients are the same on both.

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
        always uses sparse LU.
    backend : str, optional
        ``"auto"`` (default: ``"cudss"`` for a CUDA matrix, ``"scipy"`` for a
        CPU matrix), ``"cudss"`` or ``"scipy"``.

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
        ``"cudss"`` or ``"scipy"``.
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
    NotImplementedError
        ``A`` is batched or block-sparse.
    TypeError
        ``A`` has a dtype other than float32, float64, complex64, complex128,
        or index tensors that are not integer tensors.
    RuntimeError
        ``backend="cudss"`` and cuDSS (nvmath-python) is not installed, or the
        factorization failed (:class:`~torch_sla.CudssFactorizationError` when
        cuDSS reports it, e.g. ``spd`` for a matrix that is not positive
        definite; SciPy's ``RuntimeError`` for an exactly singular matrix).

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

    def __init__(self, A, matrix_type="auto", backend="auto"):
        self._setup(A, matrix_type, backend, device_checks=True)

    def _setup(self, A, matrix_type, backend, device_checks=True):
        from .sparse_tensor import SparseTensor
        self._core = None
        self._values = None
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
        _check_pattern(values, A.row_indices, A.col_indices, n)
        mtype = _resolve_matrix_type(matrix_type, A)
        if bk == "cudss":
            core = _CudssCore(values, A.row_indices, A.col_indices, n, mtype)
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
        """
        return self._core.info()

    # ------------------------------------------------------------------ #
    def solve(self, b, *, adjoint=False, batched=False):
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

        Returns
        -------
        torch.Tensor
            ``x`` with the shape of ``b`` and the promoted dtype (complex if
            either is complex). Differentiable with respect to ``b`` and, if
            they require grad, the matrix values (see the class notes).

        Raises
        ------
        ValueError
            A 0-dimensional ``b``, a shape that does not fit, or ``b`` on another device.
        TypeError
            ``b`` of another precision (or not floating point / complex).
        RuntimeError
            The factorization was freed.
        """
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

        if self.dtype.is_complex and not b.dtype.is_complex:
            X = self._apply(B.to(self.dtype), adjoint)
        elif not self.dtype.is_complex and b.dtype.is_complex:
            K = B.shape[0]
            R = B.resolve_conj().resolve_neg()
            X2 = self._apply(torch.cat([R.real, R.imag], dim=0), adjoint)
            X = torch.complex(X2[:K], X2[K:])
        else:
            X = self._apply(B, adjoint)
        return finish(X)

    def _apply(self, B, adjoint):
        core = self._core
        values = self._values
        try:
            if torch.is_grad_enabled() and (B.requires_grad or (values is not None and values.requires_grad)):
                return _FactorizationSolve.apply(values, B, core, core.generation, bool(adjoint))
            return core.solve(B, bool(adjoint), core.generation)
        except BaseException:
            if core.freed:                     # a failed solve released the factors
                self._values = None
            raise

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
