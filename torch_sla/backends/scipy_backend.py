"""
SciPy backend for CPU sparse linear algebra operations.

SciPy provides highly optimized sparse solvers that are generally faster
and more stable than custom implementations.

Methods:
- 'lu': LU factorization via SuperLU (default)
- 'umfpack': UMFPACK direct solver (requires scikit-umfpack)
- 'cg': Conjugate Gradient (for SPD matrices)
- 'bicgstab': BiCGStab (for general matrices)
- 'gmres': GMRES (for general matrices)
- 'lgmres': LGMRES (for general matrices)
- 'minres': MINRES (for symmetric matrices)
- 'qmr': QMR (for general matrices)
"""

import torch
import numpy as np
from typing import Tuple, Optional, Literal, Union
import warnings

from .._materialize import to_numpy

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# Check for UMFPACK
try:
    from scikits.umfpack import spsolve as umfpack_solve
    UMFPACK_AVAILABLE = True
except ImportError:
    UMFPACK_AVAILABLE = False


def is_scipy_available() -> bool:
    """Check if SciPy is available"""
    return SCIPY_AVAILABLE


def is_umfpack_available() -> bool:
    """Check if UMFPACK is available"""
    return UMFPACK_AVAILABLE


def torch_coo_to_scipy_csr(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: Tuple[int, int]
) -> "sp.csr_matrix":
    """Convert PyTorch COO tensors to SciPy CSR matrix"""
    if not SCIPY_AVAILABLE:
        raise ImportError("SciPy is required for CPU sparse operations")
    
    val_np = to_numpy(val)
    row_np = to_numpy(row)
    col_np = to_numpy(col)
    
    coo = sp.coo_matrix((val_np, (row_np, col_np)), shape=shape)
    return coo.tocsr()


def scipy_solve(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: Tuple[int, int],
    b: torch.Tensor,
    method: str = "lu",
    atol: float = 1e-10,
    maxiter: int = 10000,
    M: Optional[torch.Tensor] = None,
    *,
    report: Optional[dict] = None,
    warn: bool = True,
) -> torch.Tensor:
    """
    Solve sparse linear system using SciPy.
    
    Parameters
    ----------
    val : torch.Tensor
        Non-zero values
    row, col : torch.Tensor
        Row and column indices
    shape : Tuple[int, int]
        Matrix shape
    b : torch.Tensor
        Right-hand side
    method : str
        Solver method:
        Direct solvers:
        - 'lu': LU factorization via SuperLU (default)
        - 'umfpack': UMFPACK LU factorization
        Iterative solvers:
        - 'cg': Conjugate Gradient (SPD)
        - 'bicgstab': BiCGStab
        - 'gmres': GMRES
        - 'lgmres': LGMRES
        - 'minres': MINRES (symmetric)
        - 'qmr': QMR
    atol : float
        Tolerance for iterative solvers
    maxiter : int
        Maximum iterations
    M : torch.Tensor, optional
        Preconditioner
    report : dict, optional
        Receives, for the iterative methods, ``iter_count`` (the iterations
        SciPy's loop took, counted by its ``callback``: inner iterations of
        GMRES, outer ones of LGMRES; for ``[n, K]`` the largest over the
        columns), ``converged`` (SciPy's ``info == 0`` for every column) and
        ``residual`` (``||b - A x||_2`` of the worst column, computed only when
        one did not converge). The direct methods leave it alone.
    warn : bool
        Warn when an iterative method does not converge (default).
        
    Returns
    -------
    torch.Tensor
        Solution vector
    """
    if not SCIPY_AVAILABLE:
        raise ImportError("SciPy is required for CPU sparse operations")
    if b.is_complex() and not val.is_complex():
        raise TypeError(
            f"scipy_solve with a real matrix (dtype={val.dtype}) cannot solve "
            f"for a complex right-hand side (dtype={b.dtype}): the imaginary "
            "part would be dropped; cast the matrix to a complex dtype first."
        )
    if M is not None and M.is_complex() and not val.is_complex():
        raise TypeError(
            f"scipy_solve with a real matrix (dtype={val.dtype}) cannot use a "
            f"complex preconditioner (dtype={M.dtype}): the imaginary part "
            "would be dropped."
        )
    
    # Convert to SciPy
    A = torch_coo_to_scipy_csr(val, row, col, shape)
    b_np = to_numpy(b)
    
    # Preconditioner
    M_scipy = None
    if M is not None:
        M_np = to_numpy(M)
        M_scipy = spla.LinearOperator(shape, matvec=lambda x: M_np @ x)
    
    # Helper for iterative solvers: they only accept 1D b, so loop over columns.
    # The callback counts the iterations (it does not change the computation;
    # GMRES calls it per inner iteration with callback_type="pr_norm", which
    # unlike "legacy" keeps maxiter counting restart cycles, as without one).
    def _iterative_solve(solver_fn, A, b_np, **kwargs):
        if solver_fn is spla.gmres:
            kwargs = dict(kwargs, callback_type="pr_norm")
        columns = [b_np] if b_np.ndim == 1 else [b_np[:, k] for k in range(b_np.shape[1])]
        xs, counts, residual = [], [], 0.0
        converged = True
        for k, rhs in enumerate(columns):
            steps = [0]

            def count(*_):
                steps[0] += 1

            x_k, info = solver_fn(A, rhs, callback=count, **kwargs)
            if info != 0:
                converged = False
                residual = max(residual, float(np.linalg.norm(rhs - A @ x_k)))
                if warn:
                    where = f" for column {k}" if b_np.ndim == 2 else ""
                    warnings.warn(f"{solver_fn.__name__} did not converge{where} (info={info})")
            xs.append(x_k)
            counts.append(steps[0])
        if report is not None:
            report.update(iter_count=max(counts), converged=converged, breakdown=None)
            if not converged:
                report["residual"] = residual
        return xs[0] if b_np.ndim == 1 else np.column_stack(xs)

    # Direct solvers (spla.spsolve natively supports 2D b)
    if method in ("lu", "superlu"):
        try:
            x_np = np.asarray(spla.spsolve(A, b_np, use_umfpack=False))
        except Exception as e:
            warnings.warn(f"SuperLU solver failed: {e}, falling back to iterative")
            x_np = _iterative_solve(spla.bicgstab, A, b_np, atol=atol, maxiter=maxiter, M=M_scipy)

    elif method == "umfpack":
        if not UMFPACK_AVAILABLE:
            warnings.warn("UMFPACK not available, falling back to SuperLU")
            x_np = np.asarray(spla.spsolve(A, b_np, use_umfpack=False))
        else:
            try:
                x_np = np.asarray(spla.spsolve(A, b_np, use_umfpack=True))
            except Exception as e:
                warnings.warn(f"UMFPACK solver failed: {e}, falling back to SuperLU")
                x_np = np.asarray(spla.spsolve(A, b_np, use_umfpack=False))

    # Iterative solvers (single-RHS API, column-loop for 2D b)
    elif method == "cg":
        x_np = _iterative_solve(spla.cg, A, b_np, atol=atol, maxiter=maxiter, M=M_scipy)

    elif method == "bicgstab":
        x_np = _iterative_solve(spla.bicgstab, A, b_np, atol=atol, maxiter=maxiter, M=M_scipy)

    elif method == "gmres":
        x_np = _iterative_solve(spla.gmres, A, b_np, atol=atol, maxiter=maxiter, M=M_scipy)

    elif method == "lgmres":
        x_np = _iterative_solve(spla.lgmres, A, b_np, atol=atol, maxiter=maxiter, M=M_scipy)

    elif method == "minres":
        if np.iscomplexobj(A) or np.iscomplexobj(b_np):
            import re as _re
            import scipy as _scipy
            _parts = []
            for _seg in _scipy.__version__.split(".")[:2]:
                _m = _re.match(r"\d+", _seg)
                if _m is not None:
                    _parts.append(int(_m.group(0)))
            _ver = tuple(_parts)
            if _ver < (1, 18):
                raise TypeError(
                    f"scipy backend method='minres' requires SciPy >= 1.18 for "
                    f"complex inputs (installed: {_scipy.__version__}); use "
                    f"backend='pytorch', method='minres', or method='gmres' / 'lu'."
                )
        # scipy>=1.14 removed the ``tol`` kwarg on minres; it takes ``rtol``.
        x_np = _iterative_solve(spla.minres, A, b_np, rtol=atol, maxiter=maxiter, M=M_scipy)

    elif method == "qmr":
        x_np = _iterative_solve(spla.qmr, A, b_np, atol=atol, maxiter=maxiter, M1=M_scipy)

    # Legacy method names for backward compatibility
    elif method == "spsolve" or method == "auto":
        x_np = np.asarray(spla.spsolve(A, b_np))

    else:
        raise ValueError(f"Unknown method: {method}. Available: lu, umfpack, cg, bicgstab, gmres, lgmres, minres, qmr")

    return torch.from_numpy(np.ascontiguousarray(x_np)).to(dtype=val.dtype, device=val.device)


def scipy_eigs(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: Tuple[int, int],
    k: int = 6,
    which: str = "LM",
    sigma: Optional[float] = None,
    return_eigenvectors: bool = True
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Compute eigenvalues and eigenvectors using SciPy.
    
    Parameters
    ----------
    val, row, col : torch.Tensor
        COO format sparse matrix
    shape : Tuple[int, int]
        Matrix shape
    k : int
        Number of eigenvalues
    which : str
        Which eigenvalues: 'LM', 'SM', 'LA', 'SA', 'BE'
    sigma : float, optional
        Shift for shift-invert mode
    return_eigenvectors : bool
        Whether to return eigenvectors
        
    Returns
    -------
    eigenvalues : torch.Tensor
    eigenvectors : torch.Tensor or None
    """
    if not SCIPY_AVAILABLE:
        raise ImportError("SciPy is required")
    
    A = torch_coo_to_scipy_csr(val, row, col, shape)
    complex_dtype = (
        torch.complex64
        if val.dtype in (torch.float32, torch.complex64)
        else torch.complex128
    )

    if return_eigenvectors:
        eigenvalues, eigenvectors = spla.eigs(A, k=k, which=which, sigma=sigma)
        return (
            torch.from_numpy(np.ascontiguousarray(eigenvalues)).to(dtype=complex_dtype),
            torch.from_numpy(np.ascontiguousarray(eigenvectors)).to(dtype=complex_dtype),
        )
    else:
        eigenvalues = spla.eigs(A, k=k, which=which, sigma=sigma, return_eigenvectors=False)
        return torch.from_numpy(np.ascontiguousarray(eigenvalues)).to(dtype=complex_dtype), None


def scipy_eigsh(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: Tuple[int, int],
    k: int = 6,
    which: str = "LM",
    sigma: Optional[float] = None,
    return_eigenvectors: bool = True
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Compute eigenvalues for symmetric / Hermitian matrices using SciPy.
    """
    if not SCIPY_AVAILABLE:
        raise ImportError("SciPy is required")
    
    A = torch_coo_to_scipy_csr(val, row, col, shape)
    # Eigenvalues of symmetric/Hermitian matrices are always real (matching
    # torch.linalg.eigh).
    real_dtype = torch.empty(0, dtype=val.dtype).real.dtype
    
    if return_eigenvectors:
        eigenvalues, eigenvectors = spla.eigsh(A, k=k, which=which, sigma=sigma)
        return (
            torch.from_numpy(eigenvalues).to(dtype=real_dtype),
            torch.from_numpy(eigenvectors).to(dtype=val.dtype)
        )
    else:
        eigenvalues = spla.eigsh(A, k=k, which=which, sigma=sigma, return_eigenvectors=False)
        return torch.from_numpy(eigenvalues).to(dtype=real_dtype), None


def scipy_svds(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: Tuple[int, int],
    k: int = 6,
    which: str = "LM"
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute singular values and vectors using SciPy.
    
    Returns
    -------
    U, S, Vt : torch.Tensor
    """
    if not SCIPY_AVAILABLE:
        raise ImportError("SciPy is required")
    
    A = torch_coo_to_scipy_csr(val, row, col, shape)
    U, S, Vt = spla.svds(A, k=k, which=which)
    
    # SciPy may return arrays with negative strides, need to copy. Singular
    # values are always real (matching torch.linalg.svd).
    real_dtype = torch.empty(0, dtype=val.dtype).real.dtype
    return (
        torch.from_numpy(U.copy()).to(dtype=val.dtype),
        torch.from_numpy(S.copy()).to(dtype=real_dtype),
        torch.from_numpy(Vt.copy()).to(dtype=val.dtype)
    )


def scipy_norm(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: Tuple[int, int],
    ord: Literal['fro', 1, -1, 2, -2, float('inf'), float('-inf')] = 'fro'
) -> torch.Tensor:
    """
    Compute matrix norm using SciPy.
    """
    if not SCIPY_AVAILABLE:
        raise ImportError("SciPy is required")
    
    A = torch_coo_to_scipy_csr(val, row, col, shape)
    
    norm_val = spla.norm(A, ord=ord)
    real_dtype = torch.empty(0, dtype=val.dtype).real.dtype
    return torch.tensor(norm_val, dtype=real_dtype)


def scipy_lu(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: Tuple[int, int]
):
    """
    Compute LU decomposition using SciPy (SuperLU).
    
    Returns
    -------
    lu : scipy.sparse.linalg.SuperLU
        LU factorization object that can be used for solving
    """
    if not SCIPY_AVAILABLE:
        raise ImportError("SciPy is required")
    
    A = torch_coo_to_scipy_csr(val, row, col, shape)
    return spla.splu(A.tocsc())


def scipy_ilu(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: Tuple[int, int],
    drop_tol: float = 1e-4,
    fill_factor: float = 10.0
):
    """
    Compute incomplete LU decomposition (preconditioner).
    
    Returns
    -------
    ilu : scipy.sparse.linalg.SuperLU
        ILU factorization that can be used as preconditioner
    """
    if not SCIPY_AVAILABLE:
        raise ImportError("SciPy is required")
    
    A = torch_coo_to_scipy_csr(val, row, col, shape)
    return spla.spilu(A.tocsc(), drop_tol=drop_tol, fill_factor=fill_factor)


def _permutation_sign(perm) -> int:
    """Return the parity (+1 or -1) of a 0-based permutation array."""
    perm_list = perm.tolist()
    n = len(perm_list)
    sign = 1
    visited = [False] * n
    for i in range(n):
        if not visited[i]:
            j = i
            cycle_length = 0
            while not visited[j]:
                visited[j] = True
                j = perm_list[j]
                cycle_length += 1
            if cycle_length > 1 and (cycle_length - 1) % 2 == 1:
                sign = -sign
    return sign


def scipy_det(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: Tuple[int, int]
) -> torch.Tensor:
    """
    Compute determinant of sparse matrix using LU decomposition.
    
    For a square matrix A, SuperLU computes the factorization
    ``P_r A P_c = L U`` where ``P_r`` and ``P_c`` are row and column
    permutation matrices, ``L`` is unit lower triangular (det = 1), and
    ``U`` is upper triangular (det = product of diagonal elements).
    Therefore::

        det(A) = det(P_r) * det(P_c) * prod(diag(U))
    
    Parameters
    ----------
    val : torch.Tensor
        Non-zero values
    row, col : torch.Tensor
        Row and column indices
    shape : Tuple[int, int]
        Matrix shape (must be square)
        
    Returns
    -------
    torch.Tensor
        Determinant value (scalar tensor)
        
    Raises
    ------
    ValueError
        If matrix is not square
    ImportError
        If SciPy is not available
        
    Notes
    -----
    - For large matrices, the determinant can overflow/underflow
    - Consider using log-determinant for numerical stability
    - This uses LU decomposition via SuperLU
    """
    if not SCIPY_AVAILABLE:
        raise ImportError("SciPy is required for determinant computation")
    
    if shape[0] != shape[1]:
        raise ValueError(f"Matrix must be square for determinant, got shape {shape}")

    if shape[0] == 0:
        return torch.ones((), dtype=val.dtype, device=val.device)
    
    # Convert to SciPy CSC format (required for splu)
    A = torch_coo_to_scipy_csr(val, row, col, shape)
    A_csc = A.tocsc()
    
    # Compute LU decomposition: P_r @ A @ P_c = L @ U
    lu = spla.splu(A_csc)
    
    # Determinant from LU factorization:
    # P_r A P_c = L U  =>  det(A) = det(P_r) * det(P_c) * det(L) * det(U)
    # det(L) = 1 (unit diagonal), det(U) = prod(diag(U)),
    # det(P_r) = sign(perm_r), det(P_c) = sign(perm_c).
    diag_U = lu.U.diagonal()
    det_U = np.prod(diag_U)

    sign = _permutation_sign(lu.perm_r) * _permutation_sign(lu.perm_c)

    det_val = sign * det_U
    
    return torch.tensor(det_val, dtype=val.dtype, device=val.device)
