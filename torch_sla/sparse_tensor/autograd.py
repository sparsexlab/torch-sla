"""Autograd ``Function`` classes for differentiable sparse ops.

* :class:`DetAdjoint`            -- ``det(A)`` (implicit-diff gradient).
* :class:`EigshAdjoint`          -- ``eigsh`` (implicit-diff gradient).
* :class:`SparseSolveFunction`   -- scipy-backed differentiable solve.
* :class:`SparseSparseMatmulFunction` -- ``A @ B`` sparse-sparse with sparse gradients.

Lifted from ``sparse_tensor.core`` as part of the file split. All four are
used internally by :class:`~torch_sla.sparse_tensor.SparseTensor` methods.
"""
from __future__ import annotations

from typing import Tuple

import torch
from torch.autograd.function import Function


# =============================================================================
# Adjoint Determinant Solver
# =============================================================================

def _det_backward_cuda_cudss(val, row, col, shape, det_val, grad_output):
    """CUDA chunked det backward via cuDSS multi-RHS solve.

    Same chunking strategy as the CPU path (factor-once, solve in
    ~64 MB chunks, gather at A's nnz positions). Raises if cuDSS /
    nvmath-python is missing -- caller falls back to dense.

    Returns
    -------
    grad_val : torch.Tensor
        Shape ``[nnz]``, on the same device/dtype as ``val``.
    """
    from ..backends.nvmath_backend import nvmath_factor_solve_many

    device = val.device
    N = int(shape[0])
    unique_cols, col_inv = torch.unique(col, return_inverse=True)
    n_uc = int(unique_cols.numel())

    # Same 64 MB target as CPU; bytes_per_col = N * 16 (E + Y both live).
    CHUNK_BYTES = 64 * 1024 * 1024
    bytes_per_col = N * 8 * 2
    chunk_cols = max(1, min(n_uc, CHUNK_BYTES // max(1, bytes_per_col)))

    # Sort nnz by col_inv so chunks map to contiguous slices.
    order = torch.argsort(col_inv, stable=True)
    col_inv_sorted = col_inv[order]
    row_sorted = row[order].to(torch.int64)

    nnz_starts = torch.searchsorted(
        col_inv_sorted, torch.arange(n_uc, device=device, dtype=col_inv_sorted.dtype),
    )
    nnz_starts = torch.cat([
        nnz_starts,
        torch.tensor([row.numel()], device=device, dtype=nnz_starts.dtype),
    ])

    gathered = torch.empty(row.numel(), dtype=val.dtype, device=device)
    unique_cols_i64 = unique_cols.to(torch.int64)

    n_chunks = (n_uc + chunk_cols - 1) // chunk_cols

    def build_rhs(i):
        c0 = i * chunk_cols
        c1 = min(c0 + chunk_cols, n_uc)
        width = c1 - c0
        E = torch.zeros(N, width, dtype=val.dtype, device=device)
        rows_i = unique_cols_i64[c0:c1]
        cols_i = torch.arange(width, device=device, dtype=torch.int64)
        E[rows_i, cols_i] = 1.0
        return E, (c0, c1)

    def gather_chunk(X, meta):
        c0, c1 = meta
        lo = int(nnz_starts[c0].item())
        hi = int(nnz_starts[c1].item())
        sub_inv = col_inv_sorted[lo:hi] - c0
        sub_row = row_sorted[lo:hi]
        gathered[order[lo:hi]] = X[sub_row, sub_inv.to(torch.int64)]

    # Solve A^T y = e_c by swapping (row, col) -> A^T's COO triple.
    nvmath_factor_solve_many(
        val, col, row, shape, build_rhs, n_chunks, gather_chunk,
        matrix_type="general",
    )

    # ``.conj()`` on the geometric factor (det * A^{-T} entries) makes the
    # adjoint correct for complex A; it is a no-op on real tensors. The
    # upstream ``grad_output`` is NOT conjugated (PyTorch VJP convention).
    return (det_val * gathered).conj() * grad_output


class DetAdjoint(Function):
    """
    Adjoint-based differentiable determinant computation.
    
    Uses implicit differentiation to compute gradients:
    For matrix A with determinant d = det(A):
        ∂d/∂A = d * (A^{-1})^T
    
    This means:
        ∂d/∂A_ij = d * (A^{-1})_ji
    
    The gradient computation requires solving a linear system,
    which is done efficiently using the existing solve infrastructure.
    """
    
    @staticmethod
    def forward(ctx, val, row, col, shape, device, is_cuda):
        """Forward pass via the DetConfig dispatcher.

        Routing (CPU=SuperLU LU, CUDA=copy-to-CPU+SuperLU by default,
        SPD=Cholesky if scikit-sparse is installed, disconnected matrices
        factored per-component) lives in :mod:`torch_sla.det`.
        """
        from ..sparse_tensor import SparseTensor
        from ..det import _det_dispatch
        # Build a no-grad SparseTensor view so the dispatcher can look
        # at properties (is_pd / connected_components / ...).
        A = SparseTensor(val.detach(), row, col, shape)
        det_val = _det_dispatch(A)
        if not torch.is_tensor(det_val):
            det_val = torch.tensor(det_val, dtype=val.dtype, device=device)
        elif det_val.device != device:
            det_val = det_val.to(device)
        ctx.save_for_backward(val, row, col, det_val)
        ctx.shape = shape
        ctx.device = device
        ctx.is_cuda = is_cuda
        return det_val
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass: compute gradient using adjoint method.
        
        Gradient formula: ∂L/∂A_ij = ∂L/∂d * d * (A^{-1})_ji
        """
        val, row, col, det_val = ctx.saved_tensors
        shape = ctx.shape
        device = ctx.device
        is_cuda = ctx.is_cuda

        with torch.no_grad():
            if abs(det_val.item()) < 1e-15:
                grad_val = torch.zeros_like(val)
            elif is_cuda:
                # On CUDA: prefer cuDSS multi-RHS chunked solve (mirrors the CPU
                # SuperLU path, factor-once / solve-many). Falls back to dense
                # inverse if cuDSS / nvmath-python is unavailable.
                try:
                    grad_val = _det_backward_cuda_cudss(
                        val, row, col, shape, det_val, grad_output)
                except Exception:
                    # Fall back: dense inverse. Materialises (n, n) -- OK only
                    # at small n; warn so users notice.
                    import warnings
                    warnings.warn(
                        "DetAdjoint CUDA backward: cuDSS path unavailable, "
                        "falling back to dense torch.linalg.inv. Install "
                        "nvmath-python (with cuDSS) to avoid the (n,n) alloc.",
                        RuntimeWarning, stacklevel=2,
                    )
                    indices = torch.stack([row, col], dim=0).to(device)
                    sparse_coo = torch.sparse_coo_tensor(
                        indices, val, shape, device=device)
                    dense = sparse_coo.to_dense()
                    A_inv = torch.linalg.inv(dense)
                    grad_val = (det_val * A_inv[col.to(torch.int64),
                                                row.to(torch.int64)]).conj() * grad_output
            else:
                # CPU sparse path -- single SuperLU, chunked batched solve.
                #
                # For each unique col c we need column c of A^-T, then we gather
                # at (row[k], col_inv[k]). The full Y has shape (N, n_uc), which
                # at n_uc ~ N is N^2 doubles -- 5 GB at n=25600. Chunking RHS
                # keeps the peak at (N * CHUNK_COLS), gathering per chunk into
                # the final 1-D grad buffer.
                from ..backends.scipy_backend import torch_coo_to_scipy_csr
                from .._materialize import to_numpy
                import scipy.sparse.linalg as spla
                import numpy as np

                A_T_csc = torch_coo_to_scipy_csr(val, row, col, shape).T.tocsc()
                unique_cols, col_inv = torch.unique(col, return_inverse=True)
                unique_cols_np = to_numpy(unique_cols)
                n_uc = int(unique_cols_np.shape[0])
                N = int(shape[0])
                np_dtype = to_numpy(val[:0]).dtype

                # Target ~64 MB per chunk (8 bytes/double, both E and Y live).
                CHUNK_BYTES = 64 * 1024 * 1024
                bytes_per_col = N * 8 * 2
                chunk_cols = max(1, min(n_uc, CHUNK_BYTES // max(1, bytes_per_col)))

                lu = spla.splu(A_T_csc)
                row_np = to_numpy(row).astype(np.int64)
                col_inv_np = to_numpy(col_inv).astype(np.int64)

                # Sort nnz by col_inv so each chunk handles a contiguous slice.
                order = np.argsort(col_inv_np, kind="stable")
                col_inv_sorted = col_inv_np[order]
                row_sorted = row_np[order]
                gathered_np = np.empty(row_np.shape[0], dtype=np_dtype)

                nnz_starts = np.searchsorted(col_inv_sorted, np.arange(n_uc))
                # Append sentinel so [start_k, start_{k+1}) works.
                nnz_starts = np.concatenate([nnz_starts, [row_np.shape[0]]])

                E_buf = np.zeros((N, chunk_cols), dtype=np_dtype)
                for c0 in range(0, n_uc, chunk_cols):
                    c1 = min(c0 + chunk_cols, n_uc)
                    width = c1 - c0
                    E = E_buf[:, :width]
                    E.fill(0.0)
                    E[unique_cols_np[c0:c1], np.arange(width)] = 1.0
                    Y = lu.solve(E)                       # (N, width)
                    nnz_lo = nnz_starts[c0]
                    nnz_hi = nnz_starts[c1]
                    sub_inv = col_inv_sorted[nnz_lo:nnz_hi] - c0
                    sub_row = row_sorted[nnz_lo:nnz_hi]
                    gathered_np[order[nnz_lo:nnz_hi]] = Y[sub_row, sub_inv]

                gathered = torch.from_numpy(gathered_np).to(dtype=val.dtype, device=device)
                # ``.conj()`` on the geometric factor (det * A^{-T} entries) makes the
                # adjoint correct for complex A; no-op on real. ``grad_output`` is not
                # conjugated (PyTorch VJP convention).
                grad_val = (det_val * gathered).conj() * grad_output

        if torch.is_grad_enabled():
            from ..linear_solve import _first_derivative_only
            grad_val = _first_derivative_only(
                "SparseTensor.det()", grad_val, val, grad_output, det_val,
                reason="its backward pass computes A^{-T} outside the autograd graph, "
                       "so a second derivative (create_graph=True) would be wrong.")
        return grad_val, None, None, None, None, None


# =============================================================================
# Adjoint Eigenvalue Solver
# =============================================================================

def _eigh_dense_topk(sparse_coo, k, largest):
    """Small-n CPU fallback: dense eigh + slice top/bottom k."""
    A_dense = sparse_coo.to_dense()
    evals_all, evecs_all = torch.linalg.eigh(A_dense)
    if largest:
        return evals_all[-k:], evecs_all[:, -k:]
    return evals_all[:k], evecs_all[:, :k]


class EigshAdjoint(Function):
    """
    Adjoint-based differentiable eigenvalue solver.
    
    Uses implicit differentiation to compute gradients with O(1) graph nodes,
    regardless of the number of iterations in the forward solve.
    
    For symmetric matrix A with eigenvalue λ and eigenvector v:
        A @ v = λ * v
    
    The gradient is:
        ∂λ/∂A = v vᴴ   (analytic conj(v)⊗v conjugated by PyTorch's VJP;
                                v vᵀ for real symmetric A)
        ∂v/∂A requires solving a linear system (more complex)
    """
    
    @staticmethod
    def forward(ctx, val, row, col, shape, k, which, return_eigenvectors, device):
        """Forward pass: compute eigenvalues using LOBPCG or dense fallback."""
        n = shape[0]
        
        # Detach for forward computation
        val_detached = val.detach()
        
        # Build sparse matrix for matvec
        indices = torch.stack([row, col], dim=0).to(device)
        sparse_coo = torch.sparse_coo_tensor(indices, val_detached, shape, device=device)
        
        def matvec(x):
            if x.dim() == 1:
                return torch.sparse.mm(sparse_coo, x.unsqueeze(1)).squeeze(1)
            return torch.sparse.mm(sparse_coo, x)
        
        # Compute eigenvalues
        if device.type == 'cuda':
            # Use LOBPCG on CUDA
            largest = which in ('LM', 'LA')
            eigenvalues, eigenvectors = _lobpcg_eigsh(
                matvec, n, k, val.dtype, device, largest=largest
            )
        else:
            # CPU path. For n > 1024 dispatch to scipy.sparse.linalg.eigsh
            # (ARPACK Lanczos) -- truly O(nnz*k*iter), no dense n*n alloc.
            # For small n we still use torch.linalg.eigh on the dense
            # tensor: LAPACK is faster than ARPACK's setup cost, and
            # scipy isn't a hard dep at that scale.
            largest = which in ('LM', 'LA')
            if n > 1024:
                from ..backends.scipy_backend import SCIPY_AVAILABLE, scipy_eigsh
                if SCIPY_AVAILABLE:
                    which_arpack = {'LM': 'LM', 'SM': 'SM', 'LA': 'LA', 'SA': 'SA'}[which]
                    eigenvalues, eigenvectors = scipy_eigsh(
                        val_detached, row, col, shape,
                        k=k, which=which_arpack, sigma=None,
                        return_eigenvectors=True,
                    )
                    eigenvalues = eigenvalues.to(device=device)
                    eigenvectors = eigenvectors.to(device=device)
                else:
                    eigenvalues, eigenvectors = _eigh_dense_topk(
                        sparse_coo, k, largest)
            else:
                eigenvalues, eigenvectors = _eigh_dense_topk(
                    sparse_coo, k, largest)
        
        # Save for backward
        ctx.save_for_backward(val, eigenvalues, eigenvectors)
        ctx.row = row
        ctx.col = col
        ctx.shape = shape
        ctx.k = k
        ctx.return_eigenvectors = return_eigenvectors
        
        if return_eigenvectors:
            return eigenvalues, eigenvectors
        return eigenvalues, None
    
    @staticmethod
    def backward(ctx, grad_eigenvalues, grad_eigenvectors):
        """
        Backward pass using adjoint method.
        
        For eigenvalue λ_i with eigenvector v_i (Hermitian A):
            grad[j,k] = Σ_i (∂L/∂λ_i) * v_i[j] * conj(v_i[k])   (PyTorch VJP)

        ``.conj()`` is a no-op on real tensors (recovers v_i[j] * v_i[k]) and
        makes the gradient correct -- and global-phase invariant -- for
        complex Hermitian A. This gives us O(1) graph nodes.
        """
        val, eigenvalues, eigenvectors = ctx.saved_tensors
        row = ctx.row
        col = ctx.col
        k = ctx.k
        
        if grad_eigenvalues is None:
            return None, None, None, None, None, None, None, None
        
        # Compute gradient w.r.t. values.
        # PyTorch VJP: grad[i,j] = Σ_m (∂L/∂λ_m) * v_m[i] * conj(v_m[j])
        # For sparse: grad_val[idx] = Σ_m (∂L/∂λ_m) * v_m[row] * conj(v_m[col])

        with torch.no_grad():
            grad_val = torch.zeros_like(val)

            for m in range(k):
                if grad_eigenvalues[m] != 0:
                    # v_m[row] * conj(v_m[col]) -- PyTorch's VJP conjugates the
                    # analytic conj(v_m[row]) * v_m[col]; no-op on real, correct
                    # and phase-invariant for complex Hermitian.
                    v_m = eigenvectors[:, m]
                    grad_val += grad_eigenvalues[m] * v_m[row] * v_m[col].conj()
        
        # Handle eigenvector gradients if needed (more complex, skip for now)
        # The eigenvector gradient requires solving (A - λI) @ dv = ...
        if torch.is_grad_enabled():
            if ctx.shape == (1, 1):
                # For a 1x1 matrix the sole eigenvector is constant ([1]), so
                # dv/dA == 0 and the eigenvalue is linear in val.
                grad_val = grad_eigenvalues[0].to(val.dtype).expand_as(val).clone()
            else:
                from ..linear_solve import _first_derivative_only
                grad_val = _first_derivative_only(
                    "SparseTensor.eigsh() / eigs()", grad_val, val, grad_eigenvalues,
                    reason="its backward pass differentiates eigenvalues only (not eigenvectors), "
                           "so a second derivative (create_graph=True) would be wrong.")
        
        return grad_val, None, None, None, None, None, None, None



# =============================================================================
# Autograd Functions
# =============================================================================

class SparseSolveFunction(Function):
    """
    Differentiable sparse solve using scipy for CPU.
    
    Solves Ax = b and computes gradients for both A's values and b.
    """
    
    @staticmethod
    def forward(ctx, val, row, col, shape, b, method, atol, maxiter):
        from ..backends.scipy_backend import scipy_solve
        u = scipy_solve(val, row, col, shape, b, method=method, atol=atol, maxiter=maxiter)
        ctx.save_for_backward(val, row, col, u, b)
        ctx.shape = shape
        ctx.method = method
        ctx.atol = atol
        ctx.maxiter = maxiter
        return u
    
    @staticmethod
    def backward(ctx, grad_u):
        from ..backends.scipy_backend import scipy_solve
        val, row, col, u, b = ctx.saved_tensors
        shape = ctx.shape
        method = ctx.method
        atol = ctx.atol
        maxiter = ctx.maxiter
        # Adjoint system uses the conjugate transpose A^H (= conj(A)^T), not
        # just A^T. For real matrices .conj() is a no-op so this is unchanged;
        # for complex it makes the Wirtinger gradient correct.
        with torch.no_grad():
            grad_b = scipy_solve(val.conj(), col, row, (shape[1], shape[0]), grad_u,
                                method=method, atol=atol, maxiter=maxiter)
            grad_val = -grad_b[row] * u[col].conj()
            if grad_val.dim() == 2:
                grad_val = grad_val.sum(dim=-1)
        if torch.is_grad_enabled():
            from ..linear_solve import _first_derivative_only
            what = f"SparseSolveFunction with backend='scipy' (method '{method}')"
            grad_val = _first_derivative_only(what, grad_val, val, grad_u, u)
            grad_b = _first_derivative_only(what, grad_b, val, grad_u)
        return grad_val, None, None, None, grad_b, None, None, None


class NonlinearSolveFunction(Function):
    """Differentiable nonlinear solve ``F(u, A, theta) = 0`` via Newton +
    implicit-function-theorem gradients.

    Forward runs Newton's method *detached* (no autograd graph through the
    iterations -> O(1) graph nodes). Each Newton step solves the sparse
    Jacobian system ``J du = -F`` through :func:`spsolve`. Convergence is
    on the absolute residual ``||F||``.

    Backward uses the implicit function theorem. At the converged ``u*``,
    ``F(u*, theta) = 0`` implies ``dF/du . du + dF/dtheta . dtheta = 0``,
    so for an upstream cotangent ``g = dL/du`` we solve the **adjoint**
    system once

        J^T lambda = g

    and then ``dL/dtheta = -(dF/dtheta)^T lambda``, obtained for every
    differentiable parameter (including ``A``'s values) by a single
    ``torch.autograd.grad`` VJP through ``F`` evaluated at ``u*``. This
    mirrors :class:`SparseSolveFunction` / :class:`DetAdjoint`: the
    iterative forward never enters the graph, gradients flow through one
    linear solve with the Jacobian transpose.

    The residual passed in here has signature ``residual_fn(u, val, *params)``
    where ``val`` is ``A``'s value tensor; the caller wires the SparseTensor
    structure (row/col/shape) into the closure so ``val`` carries the
    gradient path to ``A``.

    Inputs (positional, to satisfy ``Function.apply``):
        u0, num_params, residual_fn, jac_fn, row, col, shape,
        newton_tol, newton_atol, max_iter, line_search, verbose,
        linear_solver, linear_method, val, *params

    ``val`` (A's values) and every tensor in ``*params`` are differentiable;
    everything else returns a ``None`` gradient.
    """

    @staticmethod
    def forward(ctx, u0, num_params, residual_fn, jac_fn, row, col, shape,
                newton_tol, newton_atol, max_iter, line_search, verbose,
                linear_solver, linear_method, val, *params):
        from ..linear_solve import spsolve
        from .._line_search import (bisection_line_search, directional_derivative,
                                    resolve_line_search)

        # ``line_search`` is the (kind, options) pair of ``resolve_line_search``
        # or, from a direct ``apply``, the public bool / string.
        if not isinstance(line_search, tuple):
            line_search = resolve_line_search(line_search, None, "nonlinear_solve")
        ls_kind, ls_opts = line_search
        ls_failed = False

        n = u0.numel()
        val_d = val.detach()
        params_d = tuple(p.detach() if torch.is_tensor(p) else p for p in params)

        def F_eval(u):
            return residual_fn(u, val_d, *params_d)

        def jacobian(u):
            """Return (jval, jrow, jcol, jshape) of dF/du at u.

            When ``jac_fn`` is ``None`` and ``u`` is complex, returns the
            ``(2n, 2n)`` real Jacobian over ``(Re u, Im u)`` -> ``(Re F, Im F)``.
            This avoids PyTorch's Wirtinger conjugation in
            ``torch.autograd.functional.jacobian`` and is exact for both
            holomorphic and non-holomorphic complex residuals.
            """
            if jac_fn is not None:
                return jac_fn(u, val_d, *params_d)
            if u.is_complex():
                from .._materialize import materialize_tensor
                with torch.enable_grad():
                    u_real = torch.view_as_real(
                        materialize_tensor(u.detach(), contiguous=True)
                    ).reshape(2 * n).requires_grad_(True)
                    J = torch.autograd.functional.jacobian(
                        lambda ur: torch.view_as_real(
                            materialize_tensor(
                                residual_fn(torch.view_as_complex(ur.reshape(n, 2)), val_d, *params_d),
                                contiguous=True,
                            )
                        ).reshape(2 * n),
                        u_real,
                        create_graph=False, vectorize=True,
                    )
                J = J.reshape(2 * n, 2 * n)
                jrow, jcol = torch.nonzero(J.abs() > 0, as_tuple=True)
                if jrow.numel() == 0:
                    jrow = torch.arange(2 * n, device=J.device)
                    jcol = jrow.clone()
                jval = J[jrow, jcol]
                return jval, jrow, jcol, (2 * n, 2 * n)
            # Dense autograd Jacobian, then sparsify (robust default).
            with torch.enable_grad():
                u_var = u.detach().requires_grad_(True)
                J = torch.autograd.functional.jacobian(
                    lambda uu: residual_fn(uu, val_d, *params_d), u_var,
                    create_graph=False, vectorize=True,
                )
            J = J.reshape(n, n)
            jrow, jcol = torch.nonzero(J.abs() > 0, as_tuple=True)
            if jrow.numel() == 0:
                jrow = torch.arange(n, device=J.device)
                jcol = jrow.clone()
            jval = J[jrow, jcol]
            return jval, jrow, jcol, (n, n)

        u = u0.detach().clone()
        F = F_eval(u)
        f0 = float(torch.linalg.vector_norm(F))
        converged = False
        for it in range(max_iter):
            fnorm = float(torch.linalg.vector_norm(F))
            if verbose:
                print(f"  Newton iter {it}: ||F|| = {fnorm:.3e}")
            if fnorm < newton_atol or (it > 0 and fnorm < newton_tol * f0):
                converged = True
                break
            jval, jrow, jcol, jshape = jacobian(u)
            if jac_fn is None and u.is_complex():
                from .._materialize import materialize_tensor
                rhs_r = torch.view_as_real(
                    materialize_tensor(-F, contiguous=True)
                ).reshape(2 * n)
                du_r = spsolve(jval, jrow, jcol, jshape, rhs_r,
                               backend=linear_solver, method=linear_method)
                du = torch.view_as_complex(du_r.reshape(n, 2).contiguous()).reshape_as(u)
            else:
                du = spsolve(jval, jrow, jcol, jshape, -F,
                             backend=linear_solver, method=linear_method)
            if ls_kind == "bisection":
                # Bisection on the directional derivative F(u + alpha * du) . du
                # (PETSc's SNESLINESEARCHBISECTION); assumes F is a gradient.
                def trial(lam, u=u, du=du):
                    u_t = u + lam * du
                    F_t = F_eval(u_t)
                    return directional_derivative(F_t, du), (u_t, F_t)

                alpha, state, reason, bisections = bisection_line_search(
                    trial, directional_derivative(F, du),
                    float(torch.linalg.vector_norm(du)), **ls_opts)
                if verbose:
                    print(f"    line search: lambda = {alpha:.6g} ({reason}, "
                          f"{bisections} bisections)")
                if reason == "nan":
                    import warnings
                    warnings.warn(
                        f"NonlinearSolve (Newton) stopped at iteration {it}: the "
                        "directional derivative is not finite in the bisection line "
                        f"search (lambda = {alpha:g}), ||F|| = {fnorm:.3e}",
                        RuntimeWarning, stacklevel=2,
                    )
                    ls_failed = True
                    break
                u, F = state  # the residual at the accepted step is already known
                continue
            # Armijo backtracking on ||F||.
            if ls_kind == "backtracking":
                alpha = 1.0
                for _ in range(30):
                    Fn = F_eval(u + alpha * du)
                    if float(torch.linalg.vector_norm(Fn)) <= (1 - 1e-4 * alpha) * fnorm:
                        break
                    alpha *= 0.5
            else:
                alpha = 1.0
            u = u + alpha * du
            F = F_eval(u)
        else:
            fnorm = float(torch.linalg.vector_norm(F))

        if not converged and not ls_failed and float(torch.linalg.vector_norm(F)) >= max(
                newton_atol, newton_tol * f0):
            import warnings
            warnings.warn(
                f"NonlinearSolve (Newton) did not converge in {max_iter} "
                f"iters: ||F|| = {float(torch.linalg.vector_norm(F)):.3e}",
                RuntimeWarning, stacklevel=2,
            )

        ctx.save_for_backward(u, val, *[p for p in params if torch.is_tensor(p)])
        ctx.residual_fn = residual_fn
        ctx.jac_fn = jac_fn
        ctx.row = row
        ctx.col = col
        ctx.shape = shape
        ctx.linear_solver = linear_solver
        ctx.linear_method = linear_method
        ctx.num_params = num_params
        ctx.params_is_tensor = [torch.is_tensor(p) for p in params]
        ctx.params_nontensor = [None if torch.is_tensor(p) else p for p in params]
        ctx.n = n
        return u.detach()

    @staticmethod
    def backward(ctx, grad_u):
        from ..linear_solve import _adjoint_solve, _first_derivative_only, spsolve

        saved = ctx.saved_tensors
        u = saved[0]
        val = saved[1]
        tensor_params = list(saved[2:])
        residual_fn = ctx.residual_fn
        jac_fn = ctx.jac_fn
        n = ctx.n

        # Rebuild the full params tuple (tensors + cached non-tensors).
        params = []
        ti = 0
        for is_t, nt in zip(ctx.params_is_tensor, ctx.params_nontensor):
            if is_t:
                params.append(tensor_params[ti]); ti += 1
            else:
                params.append(nt)
        params = tuple(params)

        if grad_u is None:
            n_extra = len(ctx.params_is_tensor)
            return (None,) * (14 + 1 + n_extra)

        # --- Jacobian J = dF/du at u* (detached) for the adjoint solve. ---
        val_d = val.detach()
        params_d = tuple(p.detach() if torch.is_tensor(p) else p for p in params)
        with torch.no_grad():
            if jac_fn is not None:
                jval, jrow, jcol, jshape = jac_fn(u, val_d, *params_d)
                # Adjoint solve  J^H lambda = grad_u  (swap row/col, conj for complex).
                # Scale-invariant: grad_u is a gradient, so an absolute stopping floor
                # must not reach it (see linear_solve._adjoint_solve).
                lam = _adjoint_solve(
                    lambda rhs: spsolve(jval.conj(), jcol, jrow, (jshape[1], jshape[0]), rhs,
                                        backend=ctx.linear_solver, method=ctx.linear_method),
                    grad_u)
            elif u.is_complex():
                # 2n x 2n real Jacobian J_R over (Re u, Im u) -> (Re F, Im F):
                # solves J_R^T lambda_R = grad_u_R so both holomorphic and
                # non-holomorphic complex residuals satisfy the exact IFT.
                from .._materialize import materialize_tensor
                with torch.enable_grad():
                    u_real = torch.view_as_real(
                        materialize_tensor(u.detach(), contiguous=True)
                    ).reshape(2 * n).requires_grad_(True)
                    J = torch.autograd.functional.jacobian(
                        lambda ur: torch.view_as_real(
                            materialize_tensor(
                                residual_fn(torch.view_as_complex(ur.reshape(n, 2)), val_d, *params_d),
                                contiguous=True,
                            )
                        ).reshape(2 * n),
                        u_real,
                        create_graph=False, vectorize=True,
                    )
                J = J.reshape(2 * n, 2 * n)
                jrow, jcol = torch.nonzero(J.abs() > 0, as_tuple=True)
                if jrow.numel() == 0:
                    jrow = torch.arange(2 * n, device=J.device)
                    jcol = jrow.clone()
                jval = J[jrow, jcol]
                jshape = (2 * n, 2 * n)
                grad_u_r = torch.view_as_real(
                    materialize_tensor(grad_u.detach(), contiguous=True)
                ).reshape(2 * n)
                lam_r = _adjoint_solve(
                    lambda rhs: spsolve(jval, jcol, jrow, (jshape[1], jshape[0]), rhs,
                                        backend=ctx.linear_solver, method=ctx.linear_method),
                    grad_u_r)
                lam = torch.view_as_complex(lam_r.reshape(n, 2).contiguous()).reshape_as(grad_u)
            else:
                with torch.enable_grad():
                    u_var = u.detach().requires_grad_(True)
                    J = torch.autograd.functional.jacobian(
                        lambda uu: residual_fn(uu, val_d, *params_d), u_var,
                        create_graph=False, vectorize=True,
                    )
                J = J.reshape(n, n)
                jrow, jcol = torch.nonzero(J.abs() > 0, as_tuple=True)
                if jrow.numel() == 0:
                    jrow = torch.arange(n, device=J.device)
                    jcol = jrow.clone()
                jval = J[jrow, jcol]
                jshape = (n, n)
                lam = _adjoint_solve(
                    lambda rhs: spsolve(jval.conj(), jcol, jrow, (jshape[1], jshape[0]), rhs,
                                        backend=ctx.linear_solver, method=ctx.linear_method),
                    grad_u)

        # dL/dtheta = -(dF/dtheta)^T lambda  via one VJP through F at u*.
        with torch.enable_grad():
            u_const = u.detach()
            diff_inputs = []
            input_map = []  # ('val',) or ('param', idx)
            val_var = val.detach().requires_grad_(True) if val.requires_grad else None
            if val_var is not None:
                diff_inputs.append(val_var)
                input_map.append(('val', None))
            param_vars = []
            for i, p in enumerate(params):
                if torch.is_tensor(p) and p.requires_grad:
                    pv = p.detach().requires_grad_(True)
                    param_vars.append(pv)
                    diff_inputs.append(pv)
                    input_map.append(('param', i))
                else:
                    param_vars.append(p)

            grad_val = None
            grad_params_map = {}
            if diff_inputs:
                F = residual_fn(u_const, val_var if val_var is not None else val_d,
                                *param_vars)
                grads = torch.autograd.grad(
                    F, diff_inputs, grad_outputs=lam,
                    retain_graph=False, allow_unused=True,
                )
                for (kind, idx), g in zip(input_map, grads):
                    g = None if g is None else -g
                    if kind == 'val':
                        grad_val = g
                    else:
                        grad_params_map[idx] = g

        if torch.is_grad_enabled():
            from ..linear_solve import _first_derivative_only
            what = "SparseTensor.nonlinear_solve()"
            reason = (
                "its backward pass evaluates the implicit-function adjoint outside the "
                "autograd graph, so a second derivative (create_graph=True) is not supported."
            )
            deps = (grad_u, val, *tensor_params)
            grad_val = _first_derivative_only(what, grad_val, *deps, reason=reason)
            for idx, g in list(grad_params_map.items()):
                grad_params_map[idx] = _first_derivative_only(what, g, *deps, reason=reason)

        # Assemble output gradient tuple aligned with forward's signature:
        # (u0, num_params, residual_fn, jac_fn, row, col, shape,
        #  newton_tol, newton_atol, max_iter, line_search, verbose,
        #  linear_solver, linear_method, val, *params)
        out = [None] * 14
        out.append(grad_val)               # grad w.r.t. val (A's values)
        for i in range(len(params)):
            out.append(grad_params_map.get(i, None))
        return tuple(out)


class SparseSparseMatmulFunction(Function):
    """
    Differentiable Sparse @ Sparse multiplication with SPARSE gradients.
    
    Forward: C = A @ B where A is [M, K], B is [K, N], C is [M, N]
    
    Backward:
    - grad_A_values = (grad_C @ B^H)[A_row, A_col]  (sparse gradient at A's positions)
    - grad_B_values = (A^H @ grad_C)[B_row, B_col]  (sparse gradient at B's positions)
    
    The gradients are computed only at the original non-zero positions,
    keeping memory usage proportional to nnz rather than M*N.
    """
    
    @staticmethod
    def forward(ctx, val_a, row_a, col_a, shape_a, val_b, row_b, col_b, shape_b):
        M, K = shape_a
        K2, N = shape_b
        assert K == K2, f"Inner dimensions must match: {K} vs {K2}"
        
        from .._materialize import materialize_tensor
        # Create torch sparse tensors for multiplication (coalesced: sorted
        # only if they are not sorted already). materialize_tensor() is a no-op
        # on regular tensors and materialises any lazy conjugate/negative bit
        # before torch.sparse.mm.
        A_coo = _coalesced_coo(row_a, col_a, materialize_tensor(val_a), (M, K))
        B_coo = _coalesced_coo(row_b, col_b, materialize_tensor(val_b), (K, N))
        
        # Sparse @ Sparse -> Sparse
        with torch.no_grad():
            C_coo = torch.sparse.mm(A_coo, B_coo).coalesce()
        
        # Extract result
        C_indices = C_coo._indices()
        C_values = C_coo._values()
        
        # Save for backward
        ctx.save_for_backward(val_a, row_a, col_a, val_b, row_b, col_b, 
                              C_indices[0], C_indices[1], C_values)
        ctx.shape_a = shape_a
        ctx.shape_b = shape_b
        
        return C_values, C_indices[0], C_indices[1]
    
    @staticmethod
    def backward(ctx, grad_C_values, grad_row_c, grad_col_c):
        (val_a, row_a, col_a, val_b, row_b, col_b,
         row_c, col_c, val_c) = ctx.saved_tensors
        M, K = ctx.shape_a
        K2, N = ctx.shape_b

        grad_val_a = None
        grad_val_b = None

        if torch.is_grad_enabled():
            # Differentiable sparse-sparse backward via recursive
            # SparseSparseMatmulFunction.apply: gives exact derivatives of
            # every order (2nd, 3rd, ...) for real and complex sparse-sparse
            # products, keeping memory O(nnz) and handling duplicates and
            # empty products. For real tensors .conj() is a no-op; for complex
            # tensors it forms B^H and A^H per PyTorch's Wirtinger convention.
            if ctx.needs_input_grad[0]:
                ga_v, ga_r, ga_c = SparseSparseMatmulFunction.apply(
                    grad_C_values, row_c, col_c, (M, N),
                    val_b.conj(), col_b, row_b, (N, K),
                )
                grad_val_a = _gather_coo_at_coords(ga_r, ga_c, ga_v, row_a, col_a, K)

            if ctx.needs_input_grad[4]:
                gb_v, gb_r, gb_c = SparseSparseMatmulFunction.apply(
                    val_a.conj(), col_a, row_a, (K, M),
                    grad_C_values, row_c, col_c, (M, N),
                )
                grad_val_b = _gather_coo_at_coords(gb_r, gb_c, gb_v, row_b, col_b, N)

            return grad_val_a, None, None, None, grad_val_b, None, None, None

        from .._materialize import materialize_tensor
        with torch.no_grad():
            if ctx.needs_input_grad[0]:
                # grad_A = (grad_C @ B^H)[A_row, A_col]
                # Keep sparse end-to-end; never materialise an (M, K) dense.
                grad_C_coo = _coalesced_coo(row_c, col_c, materialize_tensor(grad_C_values), (M, N))
                B_H_coo = torch.sparse_coo_tensor(
                    torch.stack([col_b, row_b]), materialize_tensor(val_b.conj()), (N, K)
                ).coalesce()
                grad_A_sparse = torch.sparse.mm(grad_C_coo, B_H_coo)
                grad_val_a = _gather_sparse_at_coords(grad_A_sparse, row_a, col_a, K)

            if ctx.needs_input_grad[4]:
                # grad_B = (A^H @ grad_C)[B_row, B_col]
                A_H_coo = torch.sparse_coo_tensor(
                    torch.stack([col_a, row_a]), materialize_tensor(val_a.conj()), (K, M)
                ).coalesce()
                grad_C_coo = _coalesced_coo(row_c, col_c, materialize_tensor(grad_C_values), (M, N))
                grad_B_sparse = torch.sparse.mm(A_H_coo, grad_C_coo)
                grad_val_b = _gather_sparse_at_coords(grad_B_sparse, row_b, col_b, N)

        return grad_val_a, None, None, None, grad_val_b, None, None, None


def _coalesced_coo(row, col, values, shape):
    """``torch.sparse_coo_tensor(...).coalesce()`` of the entries -- without
    its sort when they are sorted by row and then column already, without
    duplicates (as the result of a product, or a matrix that comes from CSR),
    which one pass over the indices tells: then they are only flagged as
    coalesced. Same indices and values either way."""
    coo = torch.sparse_coo_tensor(torch.stack([row, col]), values, shape)
    if row.numel() > 1:
        key = row.long() * shape[1] + col.long()
        if bool((key[1:] > key[:-1]).all()):
            return coo._coalesced_(True)
    return coo.coalesce()


def _gather_coo_at_coords(i_c, j_c, v_c, row_q, col_q, n_cols):
    """Differentiable gather from lexicographically sorted, duplicate-free COO
    parts ``(i_c, j_c, v_c)`` at query positions ``(row_q, col_q)``."""
    if v_c.numel() == 0:
        return v_c.new_zeros(row_q.shape[0])

    pos_c = i_c.to(torch.int64) * n_cols + j_c.to(torch.int64)
    pos_q = row_q.to(torch.int64) * n_cols + col_q.to(torch.int64)

    idx = torch.searchsorted(pos_c, pos_q)
    idx_clamped = idx.clamp(max=pos_c.numel() - 1)
    found = (idx < pos_c.numel()) & (pos_c[idx_clamped] == pos_q)
    return torch.where(
        found, v_c[idx_clamped],
        v_c.new_zeros(row_q.shape[0]),
    )


def _gather_sparse_at_coords(C_sparse, row_q, col_q, n_cols):
    """Gather sparse tensor C at positions (row_q[i], col_q[i]).

    Positions outside C's sparsity pattern return 0. No dense intermediate
    is materialised; cost is O((nnz(C) + nnz(query)) log nnz(C)).

    Used in SparseSparseMatmul backward to extract grad at A/B's nnz
    positions from the sparse product (grad_C @ B^T) / (A^T @ grad_C).
    """
    C_coo = C_sparse.coalesce()
    return _gather_coo_at_coords(
        C_coo.indices()[0], C_coo.indices()[1], C_coo.values(),
        row_q, col_q, n_cols,
    )


class SvdAdjoint(Function):
    """Differentiable truncated SVD for sparse matrices.

    Forward runs detached (ARPACK / dense / power-iteration) so the
    iterative process never enters the autograd graph. Backward uses the
    Townsend & Wendland (2014) closed form sampled at A's nnz pattern.

    Gradient support (this first implementation):

    * Singular-value gradient (``∂L/∂σ_i``) — full support. Closed form
      ``∂σ_i/∂A = u_i v_iᵀ`` gathered at A's pattern; cost O(nnz · k).
    * Singular-vector gradient (``∂L/∂U`` / ``∂L/∂V``) — NOT YET
      implemented. If non-zero gradient flows back through U or V,
      emits a ``RuntimeWarning`` and treats those contributions as zero.

    Most use cases (spectral regularisation, nuclear norm penalty,
    PCA-style targets) only need σ gradients; full Townsend formula for
    U/V is tracked as a separate follow-up.
    """

    @staticmethod
    def forward(ctx, val, row, col, shape, k, svd_fn, gather_fn):
        with torch.no_grad():
            U, S, Vt = svd_fn(val.detach(), row, col, shape, k)
        ctx.save_for_backward(val, U, S, Vt)
        ctx.gather_fn = gather_fn
        ctx.shape = shape
        return U.detach(), S.detach(), Vt.detach()

    @staticmethod
    def backward(ctx, grad_U, grad_S, grad_Vt):
        val, U, S, Vt = ctx.saved_tensors

        # Singular-vector gradient not yet supported; warn if any flow.
        u_norm = float(grad_U.abs().max()) if grad_U is not None else 0.0
        v_norm = float(grad_Vt.abs().max()) if grad_Vt is not None else 0.0
        if u_norm > 0 or v_norm > 0:
            import warnings
            warnings.warn(
                "SvdAdjoint: gradient through singular vectors (U, V) "
                "is not yet implemented in the first SvdAdjoint release; "
                "only ∂L/∂σ contributions are propagated to A. The U/V "
                "Townsend cross-term will land in a follow-up PR. "
                "Treating ∂L/∂U / ∂L/∂V as zero for now.",
                RuntimeWarning, stacklevel=2,
            )

        with torch.no_grad():
            if grad_S is None or float(grad_S.abs().max()) == 0.0:
                grad_val = torch.zeros_like(val)
            else:
                # ∂σ_i / ∂A = u_i v_i^T, so for each nnz (row[k], col[k]):
                #   grad_val[k] = Σ_i grad_S[i] * U[row[k], i] * Vt[i, col[k]]
                # gather_fn implements this; for distributed it maps local CSR
                # row/col into global indices before indexing U / Vt.
                grad_val = ctx.gather_fn(U, S, Vt, grad_S)

        if torch.is_grad_enabled():
            from ..linear_solve import _first_derivative_only
            grad_val = _first_derivative_only(
                "SparseTensor.svd()", grad_val, val, grad_S, grad_U, grad_Vt,
                reason="its backward pass differentiates singular values only "
                       "(not singular vectors), so a second derivative "
                       "(create_graph=True) would be wrong.")
        return grad_val, None, None, None, None, None, None


def _sparse_sparse_matmul_with_sparse_grad(
    val_a: torch.Tensor, row_a: torch.Tensor, col_a: torch.Tensor, shape_a: Tuple[int, int],
    val_b: torch.Tensor, row_b: torch.Tensor, col_b: torch.Tensor, shape_b: Tuple[int, int]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """
    Sparse @ Sparse with sparse gradients.
    
    Parameters
    ----------
    val_a, row_a, col_a : torch.Tensor
        COO representation of matrix A.
    shape_a : Tuple[int, int]
        Shape of matrix A (M, K).
    val_b, row_b, col_b : torch.Tensor
        COO representation of matrix B.
    shape_b : Tuple[int, int]
        Shape of matrix B (K, N).
    
    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]
        (values, row_indices, col_indices, shape) of result C = A @ B.
    """
    M, K = shape_a
    K2, N = shape_b
    
    C_values, C_row, C_col = SparseSparseMatmulFunction.apply(
        val_a, row_a, col_a, shape_a,
        val_b, row_b, col_b, shape_b
    )
    
    return C_values, C_row, C_col, (M, N)


# =============================================================================
# LOBPCG and Power Iteration for CUDA
# =============================================================================


# Thin shim: the LOBPCG algorithmic core lives in
# :mod:`torch_sla.sparse_tensor.linalg` so both the autograd path
# (``EigshAdjoint`` below) and the distributed wrapper
# (``torch_sla.distributed.eigsh.eigsh_shard``) share one
# implementation.

def _lobpcg_eigsh(
    A_matvec,
    n: int,
    k: int,
    dtype: torch.dtype,
    device: torch.device,
    largest: bool = True,
    maxiter: int = 1000,
    tol: float = 1e-8,
    T_apply=None,
    seed: Optional[int] = None,
):
    """LOBPCG eigsh -- delegates to :func:`linalg._lobpcg_core`."""
    from .linalg import _lobpcg_core
    return _lobpcg_core(
        A_matvec, n, k,
        dtype=dtype, device=device,
        largest=largest, maxiter=maxiter, tol=tol,
        T_apply=T_apply, seed=seed,
    )

