"""
Batch Sparse Linear Solve for PyTorch

This module provides batch solving capabilities for sparse linear equations:
1. Same-layout batch solve: All matrices share the same sparsity pattern
2. Different-layout batch solve: Each matrix can have different sparsity pattern

For same-layout batches, we can leverage optimized batch operations.
For different-layout batches, we solve each system independently.

Device support
--------------
- ``cg`` / ``bicgstab`` / ``gmres`` / ``minres`` / ``lsqr`` / ``lsmr``: PyTorch-native
  and device-agnostic, so they run on **CPU, CUDA, and ROCm/HIP** out of the box.
- ``strumpack``: multifrontal sparse direct, also **CPU / CUDA / ROCm** (needs the
  optional ``torch-strumpack`` package).
- ``cudss_*``: NVIDIA cuDSS direct solver, **CUDA only**.
"""

import torch
from torch.autograd.function import Function
from typing import Tuple, List, Optional, Union, Literal
import warnings

from .linear_solve import _adjoint_solve, _first_derivative_only
from .backends import (
    is_cudss_available,
    BACKEND_METHODS,
)
from .backends import nvmath_backend as _nvmath
from .backends.cudss_options import check_options

# PyTorch-native methods are device-agnostic (CPU / CUDA / ROCm).
_PYTORCH_METHODS = set(BACKEND_METHODS.get(
    'pytorch', ['cg', 'bicgstab', 'gmres', 'minres', 'lsqr', 'lsmr']))

# cuDSS methods and the matrix type each factorises with. All systems of a
# same-layout batch share one cuDSS plan (CUDSS_CACHE): the analysis runs once,
# each system pays its numeric factorization.
_CUDSS_MATRIX_TYPES = {
    'cudss_lu': 'general',
    'cudss_cholesky': 'spd',
    'cudss_ldlt': 'symmetric',
}


MethodType = Literal[
    # PyTorch-native, device-agnostic (CPU / CUDA / ROCm)
    'cg', 'bicgstab', 'gmres', 'minres', 'lsqr', 'lsmr',
    # multifrontal direct, device-agnostic (CPU / CUDA / ROCm)
    'strumpack',
    # NVIDIA cuDSS direct (CUDA only)
    'cudss', 'cudss_lu', 'cudss_cholesky', 'cudss_ldlt',
]


class BatchSparseLinearSolveSameLayout(Function):
    """
    Batch solve for matrices with the same sparsity pattern.
    
    All matrices share the same (row, col) indices, but have different values.
    This is common in optimization and neural network applications where
    the matrix structure is fixed but values change.
    """

    @staticmethod
    def forward(ctx,
                val_batch: torch.Tensor,  # [batch, nnz]
                row: torch.Tensor,         # [nnz]
                col: torch.Tensor,         # [nnz]
                shape: Tuple[int, int],
                b_batch: torch.Tensor,     # [batch, m]
                method: str,
                atol: float,
                maxiter: int,
                config=None,               # frozen cuDSS configuration (cudss_* only)
                rtol: float = 1e-6):
        ctx.config = config

        batch_size = val_batch.size(0)
        m, n = shape

        # Fast path: CG is *truly* batched (single scatter matvec over the shared
        # pattern, all systems iterate together) -- no Python loop. Device-agnostic.
        if method == 'cg':
            from .backends.pytorch_backend import batched_cg_same_pattern
            u_batch = batched_cg_same_pattern(
                val_batch, row, col, (m, n), b_batch,
                atol=atol, rtol=rtol, maxiter=maxiter)
            ctx.save_for_backward(val_batch, row, col, u_batch)
            ctx.A_shape = shape
            ctx.method = method
            ctx.atol = atol
            ctx.rtol = rtol
            ctx.maxiter = maxiter
            return u_batch

        if method == 'strumpack':
            from .backends import strumpack_backend as _sp
            _sp._check_real(val_batch, "val_batch")
            _sp._check_real(b_batch, "b_batch")

        # Other methods: solve each system independently (no batched kernel yet).
        results = []
        for i in range(batch_size):
            val = val_batch[i]
            b = b_batch[i]

            if method in _PYTORCH_METHODS:
                # device-agnostic: CPU / CUDA / ROCm
                from .backends.pytorch_backend import pytorch_solve
                x = pytorch_solve(
                    val, row, col, (m, n), b,
                    method=method, atol=atol, rtol=rtol, maxiter=maxiter)
            elif method == 'strumpack':
                # multifrontal direct, device-agnostic (CPU / CUDA / ROCm)
                from .backends import strumpack_backend as _sp
                crow, ccol, cval = _sp._coo_to_csr(val, row, col, (m, n))
                x = _sp.solve(_sp.factor(crow, ccol, cval, n), b)
            elif method in _CUDSS_MATRIX_TYPES:
                x = _nvmath.nvmath_solve(val, row, col, (m, n), b, _CUDSS_MATRIX_TYPES[method],
                                         config=config)
            else:
                raise ValueError(f"Unknown method: {method}")
            
            results.append(x)
        
        u_batch = torch.stack(results, dim=0)
        
        ctx.save_for_backward(val_batch, row, col, u_batch)
        ctx.A_shape = shape
        ctx.method = method
        ctx.atol = atol
        ctx.rtol = rtol
        ctx.maxiter = maxiter
        
        return u_batch

    @staticmethod
    def backward(ctx, gradu_batch):
        val_batch, row, col, u_batch = ctx.saved_tensors
        m, n = ctx.A_shape
        method = ctx.method
        atol = ctx.atol
        rtol = ctx.rtol
        maxiter = ctx.maxiter
        
        batch_size = val_batch.size(0)

        # Second derivatives for the PyTorch iterative methods: differentiate
        # through a recursive BatchSparseLinearSolveSameLayout.apply on the
        # adjoint system A_i^H gradb_i = gradu_i (same pattern as
        # SparseLinearSolvePyTorch). When create_graph=False we stay on the
        # no-grad path below so first derivatives are bitwise unchanged.
        if torch.is_grad_enabled() and method in _PYTORCH_METHODS:
            gradb_batch = _adjoint_solve(
                lambda rhs: BatchSparseLinearSolveSameLayout.apply(
                    val_batch.conj(), col, row, (n, m), rhs,
                    method, atol, maxiter, None, rtol),
                gradu_batch, dim=1)
            gradval_batch = -gradb_batch[:, row] * u_batch[:, col].conj()
            return gradval_batch, None, None, None, gradb_batch, None, None, None, None, None

        # Fast path: batched adjoint. Solve A_i^H gradb_i = gradu_i for all i at
        # once (conjugate transpose = conj + swap row/col; no-op on real), then
        # the COO-value gradient is a single batched gather:
        # dL/dval_i = -gradb_i[row] * conj(u_i[col]).
        if method == 'cg':
            from .backends.pytorch_backend import batched_cg_same_pattern
            with torch.no_grad():
                gradb_batch = _adjoint_solve(
                    lambda rhs: batched_cg_same_pattern(
                        val_batch.conj(), col, row, (n, m), rhs,
                        atol=atol, rtol=rtol, maxiter=maxiter),
                    gradu_batch, dim=1)
                gradval_batch = -gradb_batch[:, row] * u_batch[:, col].conj()
            return gradval_batch, None, None, None, gradb_batch, None, None, None, None, None

        gradval_list = []
        gradb_list = []

        with torch.no_grad():
            for i in range(batch_size):
                val = val_batch[i]
                u = u_batch[i]
                gradu = gradu_batch[i]

                # Adjoint solves A^H * gradb = gradu (conjugate transpose). For real
                # dtypes .conj() is a no-op; for complex it is required for a correct
                # gradient. The cuDSS methods solve it with the forward values and
                # adjoint=True: Cholesky reuses its factors (A^H = A), LDL^T solves
                # conj(A) through the same factors, LU uses the plan of A^H.
                if method in _PYTORCH_METHODS:
                    # transpose = swap (row, col); device-agnostic (CPU / CUDA / ROCm)
                    from .backends.pytorch_backend import pytorch_solve
                    gradb = _adjoint_solve(
                        lambda rhs: pytorch_solve(val.conj(), col, row, (n, m), rhs,
                                                  method=method, atol=atol, rtol=rtol,
                                                  maxiter=maxiter),
                        gradu)
                elif method == 'strumpack':
                    # Match single solve (SparseLinearSolveStrumpack.backward): build
                    # A^T directly in COO by swapping (col, row), factor once, and solve.
                    from .backends import strumpack_backend as _sp
                    crow, ccol, cval = _sp._coo_to_csr(val, col, row, (n, m))
                    fac_t = _sp.factor(crow, ccol, cval, n)
                    gradb = _adjoint_solve(lambda rhs: _sp.solve(fac_t, rhs), gradu)
                elif method in _CUDSS_MATRIX_TYPES:
                    mtype = _CUDSS_MATRIX_TYPES[method]
                    gradb = _adjoint_solve(
                        lambda rhs: _nvmath.nvmath_solve(val, row, col, (m, n), rhs, mtype,
                                                         adjoint=True, config=ctx.config),
                        gradu)
                else:
                    raise ValueError(f"Unknown method: {method}")

                gradval = -gradb[row] * u[col].conj()
                gradval_list.append(gradval)
                gradb_list.append(gradb)

            gradval_batch = torch.stack(gradval_list, dim=0)
            gradb_batch = torch.stack(gradb_list, dim=0)

        if torch.is_grad_enabled():
            what = f"A batch solve with spsolve_batch_same_layout (method '{method}')"
            reason = (
                "its backward pass solves the adjoint system outside the autograd graph, "
                "so a second derivative (create_graph=True) would leave the terms through "
                "that solve out. Use a PyTorch iterative method in spsolve_batch_same_layout "
                "('cg', 'bicgstab', 'gmres', 'minres', 'lsqr', 'lsmr'), or "
                "SparseTensor.solve_batch with backend='pytorch', 'pyamg', or 'pardiso'."
            )
            gradval_batch = _first_derivative_only(
                what, gradval_batch, val_batch, gradu_batch, u_batch, reason=reason)
            gradb_batch = _first_derivative_only(
                what, gradb_batch, val_batch, gradu_batch, reason=reason)
        return gradval_batch, None, None, None, gradb_batch, None, None, None, None, None


def spsolve_batch_same_layout(
    val_batch: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: Tuple[int, int],
    b_batch: torch.Tensor,
    method: MethodType = "bicgstab",
    atol: float = 1e-10,
    maxiter: int = 10000,
    cudss_options=None,
    rtol: Optional[float] = None,
) -> torch.Tensor:
    """
    Batch solve sparse linear systems with the SAME sparsity pattern.
    
    .. note::
        ``method='cg'`` runs a **truly batched** solver (one scatter matvec over
        the shared pattern, all systems iterate together) -- this is the fast
        path on GPU / ROCm. Other methods (bicgstab/gmres/minres/lsqr/lsmr,
        strumpack, cudss_*) currently solve each system in a Python loop.

    All matrices A_i share the same (row, col) structure but have different values.
    This is efficient when the sparsity pattern is fixed (e.g., FEM with fixed mesh).
    
    Solves: A_i @ x_i = b_i for i = 0, 1, ..., batch_size-1
    
    Parameters
    ----------
    val_batch : torch.Tensor
        [batch_size, nnz] Non-zero values for each matrix
    row : torch.Tensor
        [nnz] Row indices (shared across batch)
    col : torch.Tensor
        [nnz] Column indices (shared across batch)
    shape : Tuple[int, int]
        (m, n) Shape of each sparse matrix
    b_batch : torch.Tensor
        [batch_size, m] Right-hand side vectors
    method : str
        Solver method (same options as spsolve)
    atol : float
        Absolute tolerance for iterative solvers (default ``1e-10``).
        Combined with ``rtol`` as documented below; ignored by direct methods
        (``strumpack``, ``cudss_*``).
    maxiter : int
        Maximum iterations for iterative solvers
    cudss_options : CudssOptions, optional
        Named cuDSS settings of the ``cudss_*`` methods (forward and adjoint
        solves); ignored by the other methods.
    rtol : float, optional
        Relative tolerance for PyTorch iterative solvers. Defaults to ``1e-6``
        (preserving the existing default). For ``cg``, ``bicgstab``, and
        ``gmres`` the loop stops once ``||r||_2 <= max(atol, rtol * ||b||_2)``
        (``bicgstab`` uses strict ``<``); ``minres`` uses its backward-error
        criterion and ``lsqr`` / ``lsmr`` use Paige--Saunders criteria. Because
        the default ``rtol`` is ``1e-6``, passing a tight ``atol`` alone has no
        effect whenever ``1e-6 * ||b||_2 > atol`` — pass ``rtol=1e-10`` (to
        match single-solve :func:`~torch_sla.spsolve`) or ``rtol=0.0`` (to stop
        on ``atol`` alone).

    Returns
    -------
    torch.Tensor
        [batch_size, n] Solution vectors

    Example
    -------
    >>> import torch
    >>> from torch_sla import spsolve_batch_same_layout
    >>>
    >>> batch_size = 10
    >>> n = 100
    >>> nnz = 500
    >>> 
    >>> # Same sparsity pattern, different values
    >>> row = torch.randint(0, n, (nnz,))
    >>> col = torch.randint(0, n, (nnz,))
    >>> val_batch = torch.randn(batch_size, nnz, dtype=torch.float64)
    >>> b_batch = torch.randn(batch_size, n, dtype=torch.float64)
    >>>
    >>> x_batch = spsolve_batch_same_layout(val_batch, row, col, (n, n), b_batch)
    """
    
    check_options(cudss_options)

    # Validation
    assert val_batch.dim() == 2, f"val_batch must be 2D [batch, nnz], got {val_batch.dim()}D"
    assert b_batch.dim() == 2, f"b_batch must be 2D [batch, m], got {b_batch.dim()}D"
    assert val_batch.size(0) == b_batch.size(0), "Batch sizes must match"
    assert val_batch.size(1) == row.size(0), "val_batch[1] must equal nnz"
    assert val_batch.size(1) == col.size(0), "val_batch[1] must equal nnz"
    assert b_batch.size(1) == shape[0], "b_batch[1] must equal m"

    config = None
    if method in _CUDSS_MATRIX_TYPES:
        # Not applied while the tests' stand-in binding is installed (it reads host memory).
        if not _nvmath._ALLOW_HOST_TENSORS:
            if not val_batch.is_cuda:
                raise ValueError("cuDSS backend requires CUDA tensors")
            if not is_cudss_available():
                raise RuntimeError("cuDSS backend is not available. Install with: pip install nvmath-python[cu12]")
        config = cudss_options.to_config() if cudss_options is not None else None

    if method == "strumpack":
        from .backends import strumpack_backend as _sp
        _sp._check_real(val_batch, "val_batch")
        _sp._check_real(b_batch, "b_batch")

    eff_rtol = 1e-6 if rtol is None else float(rtol)
    return BatchSparseLinearSolveSameLayout.apply(
        val_batch, row, col, shape, b_batch, method, atol, maxiter, config, eff_rtol
    )


def spsolve_batch_different_layout(
    matrices: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]],
    b_list: List[torch.Tensor],
    method: MethodType = "bicgstab",
    atol: float = 1e-10,
    maxiter: int = 10000,
    cudss_options=None,
) -> List[torch.Tensor]:
    """
    Batch solve sparse linear systems with DIFFERENT sparsity patterns.
    
    .. deprecated::
        Use SparseTensorList.solve() instead for a more Pythonic interface:
        
        >>> matrices = SparseTensorList([A1, A2, A3])
        >>> x_list = matrices.solve([b1, b2, b3])
    
    Each matrix can have a different structure. This is useful when dealing
    with heterogeneous problems or adaptive mesh refinement.
    
    Parameters
    ----------
    matrices : List[Tuple[val, row, col, shape]]
        List of sparse matrices, each as (values, row_indices, col_indices, shape)
    b_list : List[torch.Tensor]
        List of right-hand side vectors
    method : str
        Solver method (same options as spsolve)
    atol : float
        Absolute tolerance forwarded to :func:`~torch_sla.spsolve` (which
        dispatches with ``backend="auto"``, selecting SciPy on CPU where
        Krylov methods use SciPy's own relative tolerance defaults).
    maxiter : int
        Maximum iterations for iterative solvers
    cudss_options : CudssOptions, optional
        Named cuDSS settings of the ``cudss_*`` methods; ignored by the others.

    Returns
    -------
    List[torch.Tensor]
        List of solution vectors

    Example
    -------
    >>> import torch
    >>> from torch_sla import spsolve_batch_different_layout
    >>>
    >>> # Different matrices with different sizes/patterns
    >>> matrices = []
    >>> b_list = []
    >>> for n in [50, 100, 150]:
    ...     nnz = n * 5
    ...     val = torch.randn(nnz, dtype=torch.float64)
    ...     row = torch.randint(0, n, (nnz,))
    ...     col = torch.randint(0, n, (nnz,))
    ...     matrices.append((val, row, col, (n, n)))
    ...     b_list.append(torch.randn(n, dtype=torch.float64))
    >>>
    >>> x_list = spsolve_batch_different_layout(matrices, b_list)
    """
    from .linear_solve import spsolve

    check_options(cudss_options)
    assert len(matrices) == len(b_list), "Number of matrices must equal number of RHS vectors"

    results = []
    for (val, row, col, shape), b in zip(matrices, b_list):
        x = spsolve(val, row, col, shape, b, method=method, atol=atol, maxiter=maxiter,
                    cudss_options=cudss_options)
        results.append(x)
    
    return results


def spsolve_batch_coo_same_layout(
    A_template: torch.Tensor,
    val_batch: torch.Tensor,
    b_batch: torch.Tensor,
    method: MethodType = "bicgstab",
    **kwargs
) -> torch.Tensor:
    """
    Batch solve using a template sparse COO tensor for the structure.
    
    Parameters
    ----------
    A_template : torch.Tensor
        Sparse COO tensor defining the sparsity pattern
    val_batch : torch.Tensor
        [batch_size, nnz] Values for each matrix
    b_batch : torch.Tensor
        [batch_size, m] Right-hand side vectors
    method : str
        Solver method
    **kwargs
        Additional arguments passed to spsolve_batch_same_layout
        
    Returns
    -------
    torch.Tensor
        [batch_size, n] Solution vectors
    """
    assert A_template.is_sparse, "A_template must be sparse"
    
    indices = A_template._indices()
    row = indices[0]
    col = indices[1]
    shape = tuple(A_template.shape)
    
    return spsolve_batch_same_layout(val_batch, row, col, shape, b_batch, method, **kwargs)


def spsolve_batch_coo_different_layout(
    A_list: List[torch.Tensor],
    b_list: List[torch.Tensor],
    method: MethodType = "bicgstab",
    **kwargs
) -> List[torch.Tensor]:
    """
    Batch solve using sparse COO tensors with different structures.
    
    Parameters
    ----------
    A_list : List[torch.Tensor]
        List of sparse COO tensors
    b_list : List[torch.Tensor]
        List of right-hand side vectors
    method : str
        Solver method
    **kwargs
        Additional arguments passed to spsolve_batch_different_layout
        
    Returns
    -------
    List[torch.Tensor]
        List of solution vectors
    """
    matrices = []
    for A in A_list:
        assert A.is_sparse, "All matrices must be sparse"
        indices = A._indices()
        val = A._values()
        row = indices[0]
        col = indices[1]
        shape = tuple(A.shape)
        matrices.append((val, row, col, shape))
    
    return spsolve_batch_different_layout(matrices, b_list, method, **kwargs)


# Parallel batch solver for better GPU utilization
class ParallelBatchSolver:
    """
    High-performance parallel batch solver.
    
    This class pre-analyzes the sparsity pattern and caches factorization
    information for repeated solves with the same structure.
    
    Example
    -------
    >>> solver = ParallelBatchSolver(row, col, shape, method='cudss_lu')
    >>> 
    >>> # Solve multiple batches efficiently
    >>> for val_batch, b_batch in data_loader:
    ...     x_batch = solver.solve(val_batch, b_batch)
    """
    
    def __init__(
        self,
        row: torch.Tensor,
        col: torch.Tensor,
        shape: Tuple[int, int],
        method: MethodType = "bicgstab",
        device: Optional[str] = None
    ):
        """
        Initialize the parallel batch solver.
        
        Parameters
        ----------
        row : torch.Tensor
            [nnz] Row indices
        col : torch.Tensor
            [nnz] Column indices
        shape : Tuple[int, int]
            (m, n) Matrix shape
        method : str
            Solver method
        device : str, optional
            Device for computation
        """
        self.row = row
        self.col = col
        self.shape = shape
        self.method = method
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Move indices to device
        self.row = self.row.to(self.device)
        self.col = self.col.to(self.device)
    
    def solve(
        self,
        val_batch: torch.Tensor,
        b_batch: torch.Tensor,
        atol: float = 1e-10,
        maxiter: int = 10000,
        rtol: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Solve batch of linear systems.
        
        Parameters
        ----------
        val_batch : torch.Tensor
            [batch_size, nnz] Matrix values
        b_batch : torch.Tensor
            [batch_size, m] Right-hand side vectors
        atol : float
            Absolute tolerance for iterative solvers
        maxiter : int
            Maximum iterations
        rtol : float, optional
            Relative tolerance for iterative solvers (default ``1e-6``; pass
            ``rtol=1e-10`` or ``rtol=0.0`` to tighten).
            
        Returns
        -------
        torch.Tensor
            [batch_size, n] Solution vectors
        """
        val_batch = val_batch.to(self.device)
        b_batch = b_batch.to(self.device)
        
        return spsolve_batch_same_layout(
            val_batch, self.row, self.col, self.shape, b_batch,
            method=self.method, atol=atol, maxiter=maxiter, rtol=rtol
        )
    
    def __call__(self, val_batch: torch.Tensor, b_batch: torch.Tensor, **kwargs) -> torch.Tensor:
        """Callable interface for the solver."""
        return self.solve(val_batch, b_batch, **kwargs)

