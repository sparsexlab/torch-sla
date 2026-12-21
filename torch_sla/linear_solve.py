"""
Sparse Linear Solve module for PyTorch

This module provides differentiable sparse linear equation solvers with multiple backends.

Backends:
---------
- 'scipy': SciPy backend (CPU only) - Direct solvers via LU/UMFPACK
- 'pytorch': PyTorch-native (CPU / CUDA / ROCm) - Iterative solvers for large-scale problems
- 'strumpack': STRUMPACK multifrontal direct (CPU / CUDA / ROCm)
- 'cudss': NVIDIA cuDSS (CUDA only) - Direct solvers (LU, Cholesky, LDLT)

Methods:
--------
Direct solvers:
- 'lu': LU factorization (scipy, strumpack, cudss)
- 'umfpack': UMFPACK direct solver (CPU only, via scipy/scikit-umfpack; no GPU/ROCm build)
- 'lu': LU decomposition
- 'cholesky': Cholesky decomposition (SPD matrices)
- 'ldlt': LDLT decomposition (symmetric matrices, cudss)

Iterative solvers:
- 'cg': Conjugate Gradient (SPD matrices)
- 'bicgstab': BiCGStab (general matrices)
- 'gmres': GMRES (general matrices)
- 'minres': MINRES (symmetric matrices, scipy)

Usage:
------
    # Auto-select backend and method based on device and problem size
    x = spsolve(val, row, col, shape, b)

    # Specify backend and method
    x = spsolve(val, row, col, shape, b, backend='scipy', method='lu')
    x = spsolve(val, row, col, shape, b, backend='cudss', method='lu')
    x = spsolve(val, row, col, shape, b, backend='pytorch', method='cg')  # GPU iterative
"""

import warnings
from collections.abc import MutableMapping

import torch
from torch.autograd.function import Function
from typing import Tuple, Optional, Union, Literal

from . import accuracy as _acc
from .backends.cudss_options import check_options
from .backends import (
    is_scipy_available,
    is_pytorch_available,
    is_cudss_available,
    is_pyamg_available,
    is_amgx_available,
    is_strumpack_available,
    is_pardiso_available,
    select_backend,
    select_method,
    BACKEND_METHODS,
    CUDA_ITERATIVE_THRESHOLD,
    BackendType,
    MethodType,
)
from .backends.scipy_backend import scipy_solve
from .backends.pytorch_backend import pytorch_solve
from .backends import nvmath_backend as _nvmath


# ============================================================================
# Adjoint right-hand-side scaling
# ============================================================================

def _adjoint_solve(solve_fn, gradu, dim=0):
    """Run an adjoint solve on a unit-norm right-hand side and undo the scaling.

    The adjoint system ``A^H lambda = dL/dx`` is linear in its right-hand side,
    so ``lambda`` must scale exactly with ``||dL/dx||``. Iterative backends stop
    on ``max(atol, rtol * ||b||)`` -- or, for AmgX, on an absolute ``tolerance``
    -- and that absolute floor does not scale.

    The floor is the right convention for the *forward* solve: there ``b`` is
    data with a meaningful absolute scale and ``atol`` is the accuracy the
    caller asked for. It is wrong for the adjoint, whose right-hand side is a
    gradient. As an optimisation converges ``||dL/dx||`` shrinks, the floor
    takes over, and once ``||dL/dx|| < atol`` the solver's first residual check
    passes before it has done any work and it returns its zero initial guess:
    the gradient silently becomes zero -- finite, correctly shaped and wrong --
    precisely when training is going well. Well above that cliff the same
    mechanism stops the iteration early and returns a partially converged
    adjoint (measured: 6e-4 relative error for ``pytorch+cg`` on 2-D Poisson
    while the result still looked entirely healthy).

    Normalising restores the scale invariance the adjoint method requires. It
    costs one norm, one divide and one multiply, needs no device sync, and is a
    no-op in exact arithmetic for the direct backends that share this path.

    A 2-D gradient is normalised per solution vector, so one large vector cannot
    mask a small one; an all-zero vector stays zero. ``dim`` is the axis the
    solution vector runs along -- 0 for the ``[n, nrhs]`` multi-RHS layout used
    here, 1 for the ``[batch, n]`` layout in :mod:`torch_sla.batch_solve`.
    """
    scale = gradu.norm() if gradu.dim() == 1 else gradu.norm(dim=dim, keepdim=True)
    # Guard the divide. A zero right-hand side must give a zero adjoint, which
    # the ``* scale`` below restores without branching on a device scalar.
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    return solve_fn(gradu / safe) * scale


# ============================================================================
# Autograd Functions for gradient support
# ============================================================================


class SparseLinearSolveScipySuperLU(Function):
    """SciPy SuperLU solver with gradient support"""

    @staticmethod
    def forward(ctx, val, row, col, shape, b, method, atol, maxiter):
        u = scipy_solve(val, row, col, shape, b, method=method, atol=atol, maxiter=maxiter)
        ctx.save_for_backward(val, row, col, u)
        ctx.shape = shape
        ctx.method = method
        ctx.atol = atol
        ctx.maxiter = maxiter
        return u

    @staticmethod
    def backward(ctx, gradu):
        val, row, col, u = ctx.saved_tensors
        shape = ctx.shape
        method = ctx.method
        atol = ctx.atol
        maxiter = ctx.maxiter

        # Solve the adjoint system A^H * gradb = gradu (conjugate transpose,
        # not just A^T). For real matrices .conj() is a no-op; for complex it
        # makes the Wirtinger gradient correct.
        gradb = _adjoint_solve(
            lambda rhs: scipy_solve(torch.conj_physical(val), col, row,
                                    (shape[1], shape[0]), rhs,
                                    method=method, atol=atol, maxiter=maxiter),
            gradu)
        gradval = -gradb[row] * torch.conj_physical(u[col])
        if gradval.dim() == 2:
            gradval = gradval.sum(-1)
        return gradval, None, None, None, gradb, None, None, None


class SparseLinearSolveAmgX(Function):
    """NVIDIA AmgX (via torch-amgx) GPU solver with gradient support.

    Forward: build AmgX resources/config/matrix/solver (consulting
    ``SOLVER_CACHE``), run ``solver.solve`` on the right-hand side.
    Backward: build the conjugate-transpose system, solve via the same
    AmgX path, assemble the adjoint gradient.
    """

    @staticmethod
    def forward(ctx, val, row, col, shape, b, tol, maxiter, method,
                preconditioner):
        from .backends.amgx_backend import amgx_solve
        u = amgx_solve(val, row, col, shape, b,
                       tol=tol, maxiter=maxiter, method=method,
                       preconditioner=preconditioner)
        ctx.save_for_backward(val, row, col, u)
        ctx.shape = shape
        ctx.tol = tol
        ctx.maxiter = maxiter
        ctx.method = method
        ctx.preconditioner = preconditioner
        return u

    @staticmethod
    def backward(ctx, gradu):
        from .backends.amgx_backend import amgx_solve
        val, row, col, u = ctx.saved_tensors
        shape = ctx.shape
        gradb = _adjoint_solve(
            lambda rhs: amgx_solve(torch.conj_physical(val), col, row,
                                   (shape[1], shape[0]), rhs,
                                   tol=ctx.tol, maxiter=ctx.maxiter,
                                   method=ctx.method,
                                   preconditioner=ctx.preconditioner),
            gradu)
        gradval = -gradb[row] * torch.conj_physical(u[col])
        if gradval.dim() == 2:
            gradval = gradval.sum(-1)
        return gradval, None, None, None, gradb, None, None, None, None


class SparseLinearSolvePyAMG(Function):
    """PyAMG-hybrid standalone solver with gradient support.

    Forward: build a multigrid hierarchy via PyAMG on CPU, run V-cycle
    iterations on whatever device the inputs live on.  Backward: same
    AMG hierarchy on the transpose (real symmetric -> reuse; complex
    or non-symmetric -> rebuild on the conjugate transpose).
    """

    @staticmethod
    def forward(ctx, val, row, col, shape, b, tol, maxiter, method):
        from .backends.pyamg_backend import pyamg_solve
        u = pyamg_solve(val, row, col, shape, b,
                        tol=tol, maxiter=maxiter, method=method)
        ctx.save_for_backward(val, row, col, u)
        ctx.shape = shape
        ctx.tol = tol
        ctx.maxiter = maxiter
        ctx.method = method
        return u

    @staticmethod
    def backward(ctx, gradu):
        from .backends.pyamg_backend import pyamg_solve
        val, row, col, u = ctx.saved_tensors
        shape = ctx.shape
        gradb = _adjoint_solve(
            lambda rhs: pyamg_solve(torch.conj_physical(val), col, row,
                                    (shape[1], shape[0]), rhs,
                                    tol=ctx.tol, maxiter=ctx.maxiter,
                                    method=ctx.method),
            gradu)
        gradval = -gradb[row] * torch.conj_physical(u[col])
        if gradval.dim() == 2:
            gradval = gradval.sum(-1)
        return gradval, None, None, None, gradb, None, None, None


def _cudss_backward(val, row, col, shape, u, gradu, matrix_type, config=None):
    """Gradients of a cuDSS solve ``A u = b`` of the given matrix type.

    The adjoint system ``A^H gradb = gradu`` is solved by ``nvmath_solve`` with
    the forward values, the forward configuration (``config``: the cuDSS
    options apply to the adjoint solve as well) and ``adjoint=True``: Hermitian
    types and real symmetric matrices reuse the forward factors as they are,
    complex symmetric ones by conjugating the right-hand side and the result
    (``A^H = conj(A)``), and a general matrix uses the plan of ``A^H`` (a second
    cache entry). With ``CUDSS_CACHE`` enabled no analysis runs for a pattern
    the forward pass has seen.
    """
    gradb = _adjoint_solve(
        lambda rhs: _nvmath.nvmath_solve(val, row, col, shape, rhs, matrix_type, adjoint=True,
                                         config=config),
        gradu)
    gradval = -gradb[row] * u[col].conj()
    if gradval.dim() == 2:
        gradval = gradval.sum(-1)
    return gradval, gradb


class SparseLinearSolveCuDSS(Function):
    """cuDSS solver of a given matrix type (or ``"auto"``) with gradient support.

    ``matrix_type="auto"`` is resolved once in ``forward``; the backward pass
    solves the adjoint system with the same type and the same cuDSS plan.
    ``config`` is the frozen cuDSS configuration (``CudssOptions.to_config()``)
    of both solves; ``report``, a dict or ``None``, receives ``npivots``.
    """

    @staticmethod
    def forward(ctx, val, row, col, shape, b, matrix_type, config=None, report=None):
        if isinstance(matrix_type, str) and matrix_type.lower() == "auto":
            matrix_type = _nvmath.detect_matrix_type(val, row, col, shape)
        u = _nvmath.nvmath_solve(val, row, col, shape, b, matrix_type, config=config, info=report)
        ctx.save_for_backward(val, row, col, u)
        ctx.A_shape = shape
        ctx.matrix_type = matrix_type
        ctx.config = config
        return u

    @staticmethod
    def backward(ctx, gradu):
        val, row, col, u = ctx.saved_tensors
        gradval, gradb = _cudss_backward(val, row, col, ctx.A_shape, u, gradu, ctx.matrix_type,
                                         ctx.config)
        return gradval, None, None, None, gradb, None, None, None


class SparseLinearSolveCuDSSLU(Function):
    """cuDSS LU solver with gradient support"""

    @staticmethod
    def forward(ctx, val, row, col, shape, b, config=None, report=None):
        u = _nvmath.nvmath_solve(val, row, col, shape, b, "general", config=config, info=report)
        ctx.save_for_backward(val, row, col, u)
        ctx.A_shape = shape
        ctx.config = config
        return u

    @staticmethod
    def backward(ctx, gradu):
        val, row, col, u = ctx.saved_tensors
        # A^H through the cached plan of A^H (cuDSS cannot transpose its factors).
        gradval, gradb = _cudss_backward(val, row, col, ctx.A_shape, u, gradu, "general", ctx.config)
        return gradval, None, None, None, gradb, None, None


class SparseLinearSolveCuDSSCholesky(Function):
    """cuDSS Cholesky solver with gradient support"""

    @staticmethod
    def forward(ctx, val, row, col, shape, b, config=None, report=None):
        u = _nvmath.nvmath_solve(val, row, col, shape, b, "spd", config=config, info=report)
        ctx.save_for_backward(val, row, col, u)
        ctx.A_shape = shape
        ctx.config = config
        return u

    @staticmethod
    def backward(ctx, gradu):
        val, row, col, u = ctx.saved_tensors
        # Cholesky is Hermitian PD: A^H = A, the forward factors solve the adjoint.
        gradval, gradb = _cudss_backward(val, row, col, ctx.A_shape, u, gradu, "spd", ctx.config)
        return gradval, None, None, None, gradb, None, None


class SparseLinearSolveCuDSSLDLT(Function):
    """cuDSS LDLT solver with gradient support"""

    @staticmethod
    def forward(ctx, val, row, col, shape, b, config=None, report=None):
        u = _nvmath.nvmath_solve(val, row, col, shape, b, "symmetric", config=config, info=report)
        ctx.save_for_backward(val, row, col, u)
        ctx.A_shape = shape
        ctx.config = config
        return u

    @staticmethod
    def backward(ctx, gradu):
        val, row, col, u = ctx.saved_tensors
        # LDL^T is for symmetric matrices (A^T = A), real or complex: A^H =
        # conj(A), solved with the forward factors on a conjugated right-hand
        # side (a no-op for real dtypes).
        gradval, gradb = _cudss_backward(val, row, col, ctx.A_shape, u, gradu, "symmetric",
                                         ctx.config)
        return gradval, None, None, None, gradb, None, None


class SparseLinearSolvePyTorch(Function):
    """PyTorch-native iterative solver with gradient support (works on CPU & CUDA)"""

    @staticmethod
    def forward(ctx, val, row, col, shape, b, method, atol, rtol, maxiter, preconditioner, mixed_precision):
        u = pytorch_solve(val, row, col, shape, b, method=method, atol=atol, rtol=rtol,
                          maxiter=maxiter, preconditioner=preconditioner, mixed_precision=mixed_precision)
        # Convert back to input dtype if mixed precision was used
        if mixed_precision and u.dtype != val.dtype:
            u = u.to(val.dtype)
        ctx.save_for_backward(val, row, col, u)
        ctx.shape = shape
        ctx.method = method
        ctx.atol = atol
        ctx.rtol = rtol
        ctx.maxiter = maxiter
        ctx.preconditioner = preconditioner
        ctx.mixed_precision = mixed_precision
        return u

    @staticmethod
    def backward(ctx, gradu):
        val, row, col, u = ctx.saved_tensors
        shape = ctx.shape
        method = ctx.method
        atol = ctx.atol
        rtol = ctx.rtol
        maxiter = ctx.maxiter
        preconditioner = ctx.preconditioner
        mixed_precision = ctx.mixed_precision

        # Solve the adjoint system A^H * gradb = gradu (conjugate transpose);
        # .conj is a no-op for real, correct Wirtinger gradient for complex.
        gradb = _adjoint_solve(
            lambda rhs: pytorch_solve(torch.conj_physical(val), col, row,
                                      (shape[1], shape[0]), rhs,
                                      method=method, atol=atol, rtol=rtol,
                                      maxiter=maxiter, preconditioner=preconditioner,
                                      mixed_precision=mixed_precision),
            gradu)
        if gradb.dtype != val.dtype:
            gradb = gradb.to(val.dtype)
        gradval = -gradb[row] * torch.conj_physical(u[col])
        if gradval.dim() == 2:
            gradval = gradval.sum(-1)
        return gradval, None, None, None, gradb, None, None, None, None, None, None


class SparseLinearSolveStrumpack(Function):
    """STRUMPACK sparse direct solver (CPU / CUDA / ROCm) with gradient support.

    Forward factors the (coalesced) matrix once via torch-strumpack's
    multifrontal LU and solves. Backward reuses the cached factorization for
    the transpose solve ``A^T grad_b = grad_u`` and assembles the adjoint
    ``grad_val[k] = -grad_b[row[k]] * u[col[k]]`` on the original COO pattern.

    Real float64 and complex128 (STRUMPACK builds both ``double`` and
    ``complex<double>``); this is torch-sla's portable direct path on AMD ROCm
    where cuDSS (NVIDIA-only) is unavailable.
    """

    @staticmethod
    def forward(ctx, val, row, col, shape, b):
        from .backends import strumpack_backend as _sp
        crow, ccol, cvals = _sp._coo_to_csr(val, row, col, shape)
        fac = _sp.factor(crow, ccol, cvals, shape[0])
        u = _sp.solve(fac, b)
        ctx.save_for_backward(val, row, col, u)
        ctx.shape = shape
        ctx.b_dim = b.dim()
        return u

    @staticmethod
    def backward(ctx, grad_u):
        from .backends import strumpack_backend as _sp
        val, row, col, u = ctx.saved_tensors
        n = ctx.shape[0]
        # Adjoint: solve A^H grad_b = grad_u, then grad_val = -grad_b[i] conj(u[j]).
        # A^H = conj(A)^T -> COO (col, row, conj(val)). ``.conj()`` is a no-op on
        # real (recovers the A^T / -grad_b[row]*u[col] real adjoint), correct for
        # complex. STRUMPACK re-factors A^H (a different matrix when complex).
        crow, ccol, cvals = _sp._coo_to_csr(torch.conj_physical(val), col, row, (n, n))
        fac_h = _sp.factor(crow, ccol, cvals, n)
        grad_b = _adjoint_solve(lambda rhs: _sp.solve(fac_h, rhs), grad_u)
        if ctx.b_dim == 1:
            grad_val = -(grad_b[row] * torch.conj_physical(u[col]))
        else:  # multiple RHS: sum over the rhs columns
            grad_val = -(grad_b[row, :] * torch.conj_physical(u[col, :])).sum(dim=1)
        return grad_val, None, None, None, grad_b


# ============================================================================
# Main solve function
# ============================================================================

def spsolve(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: Tuple[int, int],
    b: torch.Tensor,
    backend: BackendType = "auto",
    method: MethodType = "auto",
    atol: float = 1e-10,
    maxiter: int = 10000,
    tol: float = 1e-12,
    matrix_type: Optional[str] = None,
    is_symmetric: bool = False,
    is_spd: bool = False,
    preconditioner: str = "jacobi",
    mixed_precision: bool = False,
    verbose: bool = False,
    cudss_options=None,
    check_residual: Optional[float] = None,
    on_failure: str = "raise",
    info: Optional[dict] = None,
) -> torch.Tensor:
    """
    Solve the Sparse Linear Equation Ax = b with gradient support.

    Supports multiple backends for CPU and CUDA tensors.

    Parameters
    ----------
    val : torch.Tensor
        [nnz] Non-zero values of sparse matrix A in COO format
    row : torch.Tensor
        [nnz] Row indices
    col : torch.Tensor
        [nnz] Column indices
    shape : Tuple[int, int]
        (m, n) Shape of sparse matrix A
    b : torch.Tensor
        [m] or [m, K] Right-hand side vector (or matrix for multiple RHS)
    backend : str, optional
        Backend to use:
        - 'auto': Auto-select based on device and problem size (default)
        - 'scipy': SciPy (CPU only, uses LU/UMFPACK)
        - 'pytorch': PyTorch-native (CPU / CUDA / ROCm, iterative) - best for large problems
        - 'strumpack': STRUMPACK multifrontal direct (CPU / CUDA / ROCm)
        - 'cudss': NVIDIA cuDSS (CUDA only, direct)
    method : str, optional
        Solver method. Available methods depend on backend:
        - 'auto': Auto-select based on matrix properties
        - 'lu': LU factorization (scipy, strumpack, cudss)
        - 'umfpack': UMFPACK direct solver (CPU only, via scipy/scikit-umfpack;
          there is no GPU/ROCm UMFPACK -- for portable direct solves use 'strumpack')
        - 'cholesky', 'ldlt': Direct solvers (cudss)
        - 'cg', 'cgs', 'bicgstab', 'gmres': Iterative solvers
    atol : float, optional
        Absolute tolerance for iterative solvers, by default 1e-10
    maxiter : int, optional
        Maximum iterations for iterative solvers, by default 10000
    tol : float, optional
        Tolerance for direct solvers, by default 1e-12
    matrix_type : str, optional
        Matrix type for cuDSS: 'general', 'symmetric', 'spd', 'hermitian',
        'hpd'; by default None (not given: 'general'). With method 'auto' on
        the cuDSS backend, a complex matrix typed 'hermitian' or 'hpd' is
        factorised with that type (LDL^H / Cholesky) instead of a method
        chosen from ``is_symmetric`` / ``is_spd``. A type given is printed
        by ``verbose``.
    is_symmetric : bool, optional
        Hint that matrix is symmetric (for auto method selection)
    is_spd : bool, optional
        Hint that matrix is symmetric positive definite
    cudss_options : CudssOptions, optional
        Named cuDSS settings (iterative refinement, pivoting, reordering, host
        threads, ...) for the cuDSS backend, applied to the forward and the
        adjoint solve. Other backends ignore it. See :class:`~torch_sla.CudssOptions`.
    check_residual : float, optional
        Check the result: for every right-hand side ``j``, ``rho_j = ||b_j -
        A x_j||_inf / ||b_j||_inf`` (computed after the solve, without a graph;
        one sparse product) must be ``<= check_residual``, and every entry
        finite. ``None`` (default): no check. The product sums with
        ``index_add_``, which adds atomically on CUDA (the residual may differ
        in its last bits between calls); under
        ``torch.use_deterministic_algorithms(True)`` PyTorch uses its
        deterministic implementation instead (measured with PyTorch 2.12: the
        check runs, it is not refused).
    on_failure : {"raise", "warn", "fallback"}, optional
        What a failed check does: ``"raise"`` (default) raises
        :class:`~torch_sla.SolveAccuracyError`; ``"warn"`` warns
        (:class:`~torch_sla.SolveAccuracyWarning`) and returns the result;
        ``"fallback"`` solves the system again with SciPy's SuperLU on the CPU
        (:class:`~torch_sla.SolverFallbackWarning`, counted in
        ``CUDSS_CACHE.stats()["fallbacks"]`` on cuDSS; its result is checked
        too and is differentiable through SciPy) -- on the cuDSS backend, also
        after a :class:`~torch_sla.CudssError`, with or without a check; on the
        PARDISO backend, also after a :class:`~torch_sla.PardisoError` (for
        instance a matrix that is not positive definite). Any other backend
        treats ``"fallback"`` as ``"raise"``. An out-of-memory condition always
        propagates.
    info : dict, optional
        Filled with ``backend`` and ``method`` (those that produced the result:
        ``"scipy"`` / ``"lu"`` after a fallback; for a complex matrix typed
        ``"hermitian"`` / ``"hpd"`` on cuDSS with an automatic method, the
        factorisation, ``"ldlh"`` / ``"cholesky"``), ``fallback`` (bool),
        ``relative_residual`` (``max_j rho_j`` of the check, NaN when none ran)
        and ``npivots`` (cuDSS's count of perturbed pivots, read only when
        ``info`` is given; ``None`` on other backends and after a fallback).

    Returns
    -------
    torch.Tensor
        [n] or [n, K] Solution vector (or matrix for multiple RHS)

    Raises
    ------
    TypeError
        ``cudss_options`` that is not ``None`` or a ``CudssOptions``.
    ValueError
        ``check_residual`` that is not ``None`` or a finite number ``>= 0``, an
        unknown ``on_failure`` (both before any work).
    SolveAccuracyError
        The check failed with ``on_failure="raise"`` (or the result of a fallback
        failed it).

    Examples
    --------
    >>> import torch
    >>> from torch_sla import spsolve
    >>>
    >>> # Create a simple SPD matrix
    >>> val = torch.tensor([4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0], dtype=torch.float64)
    >>> row = torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.int64)
    >>> col = torch.tensor([0, 1, 0, 1, 2, 1, 2], dtype=torch.int64)
    >>> shape = (3, 3)
    >>> b = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    >>>
    >>> # Auto-select backend and method
    >>> x = spsolve(val, row, col, shape, b)
    >>>
    >>> # Specify backend and method
    >>> x = spsolve(val, row, col, shape, b, backend='scipy', method='lu')
    >>>
    >>> # On CUDA
    >>> val_cuda = val.cuda()
    >>> row_cuda = row.cuda()
    >>> col_cuda = col.cuda()
    >>> b_cuda = b.cuda()
    >>> x_cuda = spsolve(val_cuda, row_cuda, col_cuda, shape, b_cuda, backend='cudss', method='lu')
    """
    # The accuracy controls are checked before any work, on every backend.
    check_options(cudss_options)
    check_residual, on_failure = _acc.check_arguments(check_residual, on_failure)
    if info is not None and not isinstance(info, MutableMapping):
        raise TypeError(f"info must be None or a dict, got {type(info).__name__}")

    # Input validation
    assert val.dim() == 1, f"val must be 1D tensor, got {val.dim()}"
    assert row.dim() == 1, f"row must be 1D tensor, got {row.dim()}"
    assert col.dim() == 1, f"col must be 1D tensor, got {col.dim()}"
    assert b.dim() in (1, 2), f"b must be 1D or 2D tensor, got {b.dim()}"
    assert shape[0] > 0, f"shape[0] must be positive, got {shape[0]}"
    assert shape[1] > 0, f"shape[1] must be positive, got {shape[1]}"
    assert val.size(0) == row.size(0), "val and row must have same size"
    assert val.size(0) == col.size(0), "val and col must have same size"
    assert b.size(0) == shape[0], "b and shape[0] must have same size"
    assert val.dtype == b.dtype, "val and b must have same dtype"

    device = val.device
    n = shape[0]  # Problem size (DOF)

    # Parse combined backend_method strings (e.g., "cudss_lu" → backend="cudss", method="lu")
    if backend == "auto" and method != "auto":
        for bk in BACKEND_METHODS:
            prefix = bk + "_"
            if method.startswith(prefix):
                backend = bk
                method = method[len(prefix):]
                break
            if method == bk:
                backend = bk
                method = "auto"
                break

    # Auto-select backend based on device and problem size
    if backend == "auto":
        backend = select_backend(device, n=n)

    # Auto-select method. A complex matrix declared Hermitian (matrix_type
    # "hermitian" / "hpd") keeps "auto" on cuDSS and is factorised with that
    # type by the generic cuDSS solve below (LDL^H / Cholesky); the methods
    # select_method picks from treat a matrix as symmetric, not Hermitian.
    if method == "auto" and not (backend == "cudss" and val.is_complex()
                                 and matrix_type in ("hermitian", "hpd")):
        method = select_method(backend, is_symmetric=is_symmetric, is_spd=is_spd)

    # Validate backend-method combination
    valid_methods = BACKEND_METHODS.get(backend, [])
    if method not in valid_methods and method != "auto":
        raise ValueError(f"Method '{method}' not supported by backend '{backend}'. "
                        f"Available methods: {valid_methods}")

    # The generic cuDSS solve (method still "auto") factorises with the matrix
    # type: the verbose line and ``info`` name that factorisation.
    shown_method = method
    if backend == "cudss" and method not in ("lu", "cholesky", "ldlt"):
        shown_method = _cudss_factorisation(matrix_type, val.dtype)

    if verbose:
        dtype_str = str(val.dtype).replace("torch.", "")
        given = "" if matrix_type is None else f", matrix_type={matrix_type}"
        print(
            f"[torch-sla] solve: n={n}, nnz={val.numel()}, dtype={dtype_str}, "
            f"device={device.type}, symmetric={bool(is_symmetric)}, spd={bool(is_spd)}{given}, "
            f"backend={backend}, method={shown_method}"
        )

    # What produced the result, for ``info`` (updated after a fallback).
    report = {"backend": backend, "method": shown_method, "fallback": False,
              "relative_residual": float("nan"), "npivots": None}

    # ========================================================================
    # cuDSS backend (CUDA): options, checked solve, fallback to SciPy
    # ========================================================================
    if backend == "cudss":
        # The stand-in binding of the tests reads host memory (P4: the device and
        # availability gates are not applied while it is installed).
        if not _nvmath._ALLOW_HOST_TENSORS:
            if not val.is_cuda:
                raise ValueError("cuDSS backend requires CUDA tensors")
            if not is_cudss_available():
                raise RuntimeError("cuDSS backend is not available. Install with: pip install nvmath-python[cu12]")
        # ValueError (host_nthreads without a threading layer) before any cache lookup
        config = cudss_options.to_config() if cudss_options is not None else None
        cudss_report = {} if info is not None else None
        try:
            if method == "lu":
                x = SparseLinearSolveCuDSSLU.apply(val, row, col, shape, b, config, cudss_report)
            elif method == "cholesky":
                x = SparseLinearSolveCuDSSCholesky.apply(val, row, col, shape, b, config, cudss_report)
            elif method == "ldlt":
                x = SparseLinearSolveCuDSSLDLT.apply(val, row, col, shape, b, config, cudss_report)
            else:
                # The generic solver with the matrix type: reached with method
                # "auto" for a complex matrix typed "hermitian" / "hpd" (LDL^H /
                # Cholesky); a type not given is "general".
                x = SparseLinearSolveCuDSS.apply(val, row, col, shape, b, matrix_type or "general",
                                                 config, cudss_report)
        except _nvmath.CudssError as exc:
            if on_failure != "fallback":
                raise
            return _fallback_to_scipy(val, row, col, shape, b, check_residual, report, info,
                                      error=exc)
        if cudss_report is not None:
            report["npivots"] = cudss_report.get("npivots")
        if check_residual is not None:
            rr = _acc.coo_relative_residual(row, col, val, _acc.as_rows(b), _acc.as_rows(x))
            report["relative_residual"] = rr
            if not _acc.passes(rr, check_residual):
                if on_failure == "fallback":
                    return _fallback_to_scipy(val, row, col, shape, b, check_residual, report, info,
                                              failed_residual=rr)
                _publish(info, report)
                if on_failure == "warn":
                    _acc.warn_accuracy(rr, check_residual, "cudss")
                else:
                    raise _acc.accuracy_error(rr, check_residual, "cudss")
        _publish(info, report)
        return x

    # ========================================================================
    # PARDISO backend (CPU, optional): Cholesky of an SPD / HPD matrix
    # ========================================================================
    if backend == "pardiso":
        if val.device.type != "cpu" or b.device.type != "cpu":
            raise ValueError(f"PARDISO backend requires CPU tensors, got them on {val.device}")
        if not is_pardiso_available():
            from .backends import pardiso_backend
            pardiso_backend._require()      # RuntimeError: what is missing, how to install it
        from .backends.pardiso_backend import PardisoError
        try:
            x, fac = _pardiso_solve(val, row, col, shape, b, matrix_type)
        except PardisoError as exc:         # the factors are released already
            if on_failure != "fallback":
                raise
            return _fallback_to_scipy(val, row, col, shape, b, check_residual, report, info,
                                      error=exc, solver="PARDISO")
        # The factors outlive this call only in the graph of a returned x: on any
        # other way out they are released here, before SuperLU runs and before a
        # traceback (which would keep x and its graph) leaves.
        try:
            if check_residual is not None:
                rr = _acc.coo_relative_residual(row, col, val, _acc.as_rows(b), _acc.as_rows(x))
                report["relative_residual"] = rr
                if not _acc.passes(rr, check_residual):
                    if on_failure == "fallback":
                        del x
                        fac.free()
                        return _fallback_to_scipy(val, row, col, shape, b, check_residual, report,
                                                  info, failed_residual=rr, solver="PARDISO")
                    _publish(info, report)
                    if on_failure == "warn":
                        _acc.warn_accuracy(rr, check_residual, "pardiso")
                    else:
                        raise _acc.accuracy_error(rr, check_residual, "pardiso")
            _publish(info, report)
        except BaseException:
            fac.free()
            raise
        return x

    # ========================================================================
    # SciPy backend (CPU)
    # ========================================================================
    if backend == "scipy":
        if val.is_cuda:
            warnings.warn("SciPy backend requires CPU, moving tensors to CPU")
            val = val.cpu()
            row = row.cpu()
            col = col.cpu()
            b = b.cpu()

        if not is_scipy_available():
            raise RuntimeError("SciPy is not available. Install with: pip install scipy")

        x = SparseLinearSolveScipySuperLU.apply(
            val, row, col, shape, b, method, atol, maxiter
        )

    # ========================================================================
    # PyTorch backend (CPU & CUDA - iterative)
    # ========================================================================
    elif backend == "pytorch":
        # PyTorch-native iterative solvers work on both CPU and CUDA
        if val.dtype != torch.float64:
            warnings.warn("Using float64 is recommended for good precision with iterative solvers")

        rtol = 1e-10  # Relative tolerance (stricter for better accuracy)
        x = SparseLinearSolvePyTorch.apply(val, row, col, shape, b, method, atol, rtol, maxiter, preconditioner, mixed_precision)

    # ========================================================================
    # AmgX backend (Linux + Windows + NVIDIA CUDA only)
    # ========================================================================
    elif backend == "amgx":
        if not val.is_cuda:
            raise ValueError("AmgX backend requires CUDA tensors")
        if not is_amgx_available():
            raise RuntimeError(
                "AmgX backend is not available. Install with: "
                "pip install torch-sla[amgx]    "
                "# pulls torch-amgx wheel (Linux/Windows + NVIDIA CUDA)"
            )
        amgx_method = "pbicgstab" if method == "auto" else method
        # ``preconditioner`` propagated from the public solve() API:
        # "none" (Krylov w/o preconditioner), "jacobi"/"jacobi_l1",
        # "block_jacobi", "multicolor_dilu" (etc.), default "amg".
        amgx_pc = getattr(preconditioner, "kind", preconditioner) or "amg"
        if amgx_pc == "jacobi":   # torch-sla's generic name -> AmgX
            amgx_pc = "jacobi_l1"
        report["method"] = amgx_method
        x = SparseLinearSolveAmgX.apply(val, row, col, shape, b,
                                        atol, maxiter, amgx_method,
                                        amgx_pc)

    # ========================================================================
    # PyAMG-hybrid backend (CPU setup + torch.sparse V-cycle; cross-platform)
    # ========================================================================
    elif backend == "pyamg":
        if not is_pyamg_available():
            raise RuntimeError(
                "PyAMG backend is not available. Install with: pip install pyamg"
            )
        # PyAMG drives both the CPU coarsening setup and the V-cycle as a
        # standalone iterative solver. ``method`` selects the AMG variant
        # (Ruge-Stuben classical = default; smoothed_aggregation as a
        # plug-in for unstructured / vector PDEs).
        amg_method = "ruge_stuben" if method in ("auto", "amg",
                                                 "ruge_stuben") else method
        if amg_method == "sa":
            amg_method = "smoothed_aggregation"
        report["method"] = amg_method
        x = SparseLinearSolvePyAMG.apply(val, row, col, shape, b,
                                         atol, maxiter, amg_method)

    # ========================================================================
    # STRUMPACK backend (sparse direct; CPU / CUDA / ROCm via torch-strumpack)
    # ========================================================================
    elif backend == "strumpack":
        if not is_strumpack_available():
            raise RuntimeError(
                "STRUMPACK backend is not available. Install with: "
                "pip install torch-strumpack    "
                "# cpu / cuda / rocm wheel (portable direct solver, incl. AMD)"
            )
        x = SparseLinearSolveStrumpack.apply(val, row, col, shape, b)

    else:
        raise ValueError(
            f"Unknown backend: {backend}. "
            f"Available: scipy, pytorch, cudss, pyamg, amgx, strumpack, pardiso"
        )

    # The residual check of the other backends ("fallback" is cuDSS's only).
    if check_residual is not None:
        rr = _acc.coo_relative_residual(row, col, val, _acc.as_rows(b), _acc.as_rows(x))
        report["relative_residual"] = rr
        if not _acc.passes(rr, check_residual):
            _publish(info, report)
            if on_failure == "warn":
                _acc.warn_accuracy(rr, check_residual, backend)
            else:
                raise _acc.accuracy_error(rr, check_residual, backend)
    _publish(info, report)
    return x


def _publish(info, report):
    if info is not None:
        info.update(report)


# The factorisation the generic cuDSS solve runs for a (normalised) matrix type.
_CUDSS_FACTORISATIONS = {"general": "lu", "symmetric": "ldlt", "spd": "cholesky",
                         "hermitian": "ldlh", "hpd": "cholesky"}


def _cudss_factorisation(matrix_type, dtype):
    """``"lu"``, ``"ldlt"``, ``"cholesky"`` or ``"ldlh"``: what the generic cuDSS
    solve factorises with for ``matrix_type`` (``None``: general) and values of
    ``dtype`` (a complex ``spd`` is ``hpd``, a real ``hermitian`` / ``hpd`` is
    ``symmetric`` / ``spd``); ``"auto"`` while a type is still to be detected."""
    mt = "general" if matrix_type is None else matrix_type
    if isinstance(mt, str) and mt.lower() == "auto":
        return "auto"
    return _CUDSS_FACTORISATIONS[_nvmath._normalise_matrix_type(mt, dtype)]


def _pardiso_solve(val, row, col, shape, b, matrix_type):
    """``x = A^{-1} b`` with a PARDISO Cholesky factorization made for this solve.

    Returns ``x`` and the :class:`~torch_sla.SparseFactorization`. The gradient
    with respect to ``val`` and ``b`` reuses its factors (one more solve), which
    are released once neither the result's graph nor anything else refers to
    them -- at once when ``x`` needs no graph, and before an error of the solve
    propagates (its traceback would keep them alive).
    """
    from .sparse_tensor import SparseTensor
    from .factorization import SparseFactorization
    fac = SparseFactorization(SparseTensor(val, row, col, tuple(shape)),
                              matrix_type="auto" if matrix_type is None else matrix_type,
                              backend="pardiso")
    try:
        x = fac.solve(b)
    except BaseException:
        fac.free()
        raise
    if not x.requires_grad:
        fac.free()                     # no graph refers to the factors
    return x, fac


def _fallback_to_scipy(val, row, col, shape, b, check_residual, report, info,
                       failed_residual=float("nan"), error=None, solver="cuDSS"):
    """The fallback of a cuDSS or PARDISO solve: strict SuperLU of the same system on the CPU.

    ``SparseTensor(val.cpu(), row.cpu(), col.cpu(), shape).factorize("general",
    backend="scipy").solve(b.cpu())``, moved back to the device of ``b``: the
    shapes ``[n]`` / ``[n, K]`` are kept, lazy conjugates resolved, and the
    result is differentiable with respect to ``val`` and ``b`` through ordinary
    autograd, so its backward pass runs on SciPy too. An error of ``splu`` (an
    exactly singular matrix) propagates, without a warning and without being
    counted; missing SciPy is a ``RuntimeError``. Once SciPy has solved, the
    ``SolverFallbackWarning`` (the failed check's residual, or ``error``) is
    issued and the fallback counted (cuDSS only); then the result is checked
    when a check was requested (``SolveAccuracyError`` with ``backend="scipy"``
    if it fails).
    """
    from .sparse_tensor import SparseTensor
    from .backends.cudss_cache import CUDSS_CACHE
    if not is_scipy_available():
        raise RuntimeError("SciPy is not available. Install with: pip install scipy")
    fac = SparseTensor(val.cpu(), row.cpu(), col.cpu(), tuple(shape)).factorize(
        matrix_type="general", backend="scipy")
    x = fac.solve(b.cpu())
    if not x.requires_grad:
        fac.free()                     # no graph refers to the factors
    x = x.to(b.device)
    _acc.warn_fallback(failed_residual, float("nan") if check_residual is None else check_residual,
                       error=error, stacklevel=4, solver=solver)
    if solver == "cuDSS":
        CUDSS_CACHE._count_fallback()
    report.update(backend="scipy", method="lu", fallback=True, npivots=None,
                  relative_residual=float("nan"))
    if check_residual is not None:
        rr = _acc.coo_relative_residual(row, col, val, _acc.as_rows(b), _acc.as_rows(x))
        report["relative_residual"] = rr
        if not _acc.passes(rr, check_residual):
            _publish(info, report)
            raise _acc.accuracy_error(rr, check_residual, "scipy")
    _publish(info, report)
    return x


def spsolve_coo(A: torch.Tensor, b: torch.Tensor, **kwargs) -> torch.Tensor:
    """Solve Ax = b where A is a sparse COO tensor

    Parameters
    ----------
    A : torch.Tensor
        Sparse COO tensor representing the matrix
    b : torch.Tensor
        Right-hand side vector
    **kwargs
        Additional arguments passed to spsolve()

    Returns
    -------
    torch.Tensor
        Solution vector x
    """
    assert A.is_sparse, "A must be a sparse tensor"
    assert A.layout == torch.sparse_coo, "A must be in COO format"

    indices = A._indices()
    values = A._values()
    shape = tuple(A.shape)

    row = indices[0]
    col = indices[1]

    return spsolve(values, row, col, shape, b, **kwargs)


def spsolve_csr(A: torch.Tensor, b: torch.Tensor, **kwargs) -> torch.Tensor:
    """Solve Ax = b where A is a sparse CSR tensor

    Parameters
    ----------
    A : torch.Tensor
        Sparse CSR tensor representing the matrix
    b : torch.Tensor
        Right-hand side vector
    **kwargs
        Additional arguments passed to spsolve()

    Returns
    -------
    torch.Tensor
        Solution vector x
    """
    # Convert CSR to COO
    A_coo = A.to_sparse_coo()
    return spsolve_coo(A_coo, b, **kwargs)
