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
from .backends.pytorch_backend import (
    pytorch_solve,
    is_callable_preconditioner,
    CALLABLE_PRECONDITIONER_METHODS,
)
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
    mask a small one. ``dim`` is the axis the solution vector runs along -- 0
    for the ``[n, nrhs]`` multi-RHS layout used here, 1 for the ``[batch, n]``
    layout in :mod:`torch_sla.batch_solve`.

    The scale is a constant (detached), so the result is linear in ``dL/dx``,
    as the adjoint is. When the backward pass is itself differentiated
    (``create_graph=True``, with a differentiable ``solve_fn``), the derivative
    with respect to ``dL/dx`` is therefore the adjoint solve, also where
    ``dL/dx = 0``: at a stationary point of the loss, or in a zero column of a
    multi-RHS gradient. Were the scale differentiated, the result would be a
    product with ``||dL/dx||``, whose derivative is zero there: the second
    derivatives would silently vanish at the minimum of a least-squares loss.
    """
    g = gradu.detach()
    scale = g.norm() if g.dim() == 1 else g.norm(dim=dim, keepdim=True)
    # Guard the divide without branching on a device scalar. A zero vector is
    # solved as it is: the solvers return zero for a zero right-hand side.
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    return solve_fn(gradu / safe) * safe


_DEFAULT_FIRST_DERIVATIVE_REASON = (
    "its backward pass solves the adjoint system outside the autograd graph, so a second "
    "derivative (create_graph=True) would leave the terms through that solve out. "
    "backend='pytorch', backend='pyamg', backend='pardiso' and "
    "SparseTensor.factorize().solve() give second derivatives."
)


class _FirstDerivativeOnly(Function):
    """``out`` (a copy) with a derivative that raises; see
    :func:`_first_derivative_only`."""

    @staticmethod
    def forward(ctx, what, reason, out, *deps):
        ctx.what = what
        ctx.reason = reason
        return out.clone()

    @staticmethod
    def backward(ctx, grad):
        raise RuntimeError(f"{ctx.what} can be differentiated once only: {ctx.reason}")


def _first_derivative_only(what, out, *deps, reason=None):
    """``out``, a result of a backward pass computed without a graph, made to
    raise when it is differentiated (``create_graph=True``).

    ``deps`` are the tensors it was computed from. The error node is connected
    to them, so ``torch.autograd.grad`` with respect to any input reaches it.
    ``@once_differentiable`` hangs its error node off detached copies, which
    only ``.backward()`` reaches: ``torch.autograd.grad`` then leaves the terms
    through the operation out without an error (or returns ``None`` with
    ``allow_unused=True``).
    """
    if out is None or not torch.is_grad_enabled():
        return out
    active = tuple(d for d in deps if torch.is_tensor(d) and d.requires_grad)
    if not active:
        return out
    msg = _DEFAULT_FIRST_DERIVATIVE_REASON if reason is None else reason
    return _FirstDerivativeOnly.apply(what, msg, out.detach(), *active)


# ============================================================================
# Autograd Functions for gradient support
# ============================================================================


class SparseLinearSolveScipySuperLU(Function):
    """SciPy solver (SuperLU, UMFPACK or a Krylov method) with gradient support.

    ``report``, a dict or ``None``, receives what the loop of an iterative
    method reports (``iter_count``, ``converged``) for the forward solve and,
    when a backward pass runs, for the adjoint solve (``adjoint_iter_count``,
    ``adjoint_converged``); an adjoint solve that does not converge warns.

    Differentiable once: the adjoint solve runs in SciPy, outside the graph, so
    differentiating the gradients again (``create_graph=True``) raises instead
    of leaving out the terms that pass through it.
    """

    @staticmethod
    def forward(ctx, val, row, col, shape, b, method, atol, maxiter, report=None):
        u = scipy_solve(val, row, col, shape, b, method=method, atol=atol, maxiter=maxiter,
                        report=report)
        ctx.save_for_backward(val, row, col, u)
        ctx.shape = shape
        ctx.method = method
        ctx.atol = atol
        ctx.maxiter = maxiter
        ctx.report = report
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
        adjoint = {}
        with torch.no_grad():
            gradb = _adjoint_solve(
                lambda rhs: scipy_solve(torch.conj_physical(val), col, row,
                                        (shape[1], shape[0]), rhs,
                                        method=method, atol=atol, maxiter=maxiter,
                                        report=adjoint, warn=False),
                gradu)
            gradval = -gradb[row] * torch.conj_physical(u[col])
            if gradval.dim() == 2:
                gradval = gradval.sum(-1)
        _report_adjoint(ctx.report, adjoint, f"SciPy {method}",
                        f"atol {atol:.1e} and SciPy's default rtol, maxiter {maxiter}")
        what = f"A solve with backend='scipy' (method '{method}')"
        gradval = _first_derivative_only(what, gradval, val, gradu, u)
        gradb = _first_derivative_only(what, gradb, val, gradu)
        return gradval, None, None, None, gradb, None, None, None, None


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
        with torch.no_grad():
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
        what = f"A solve with backend='amgx' (method '{ctx.method}')"
        gradval = _first_derivative_only(what, gradval, val, gradu, u)
        gradb = _first_derivative_only(what, gradb, val, gradu)
        return gradval, None, None, None, gradb, None, None, None, None


class SparseLinearSolvePyAMG(Function):
    """PyAMG-hybrid standalone solver with gradient support.

    Forward: build a multigrid hierarchy via PyAMG on CPU, run V-cycle
    iterations on whatever device the inputs live on.  Backward: same
    AMG hierarchy on the transpose (real symmetric -> reuse; complex
    or non-symmetric -> rebuild on the conjugate transpose).

    ``report``, a dict or ``None``, receives the cycle count and convergence of
    the forward solve (``iter_count``, ``converged``) and of the adjoint solve
    (``adjoint_iter_count``, ``adjoint_converged``). A solve, forward or
    adjoint, that has not converged warns (``warn=False``: the adjoint solve,
    which warns as such).

    Second derivatives: with ``create_graph=True`` the adjoint solve is this
    Function, so the gradients are differentiable with respect to the values
    and ``b`` by the same adjoint method (the cycles are not differentiated).
    """

    @staticmethod
    def forward(ctx, val, row, col, shape, b, tol, maxiter, method, report=None, warn=True):
        from .backends.pyamg_backend import pyamg_solve
        u, out = _pyamg_columns(pyamg_solve, val, row, col, shape, b, tol, maxiter, method)
        if report is not None:
            report.update(iter_count=out["iter_count"], converged=out["converged"],
                          breakdown=None)
            if not warn:
                # the adjoint solve: its residual goes into the warning of the
                # backward pass
                report.update(residual=out["relative_residual"])
        if warn and not out["converged"]:
            warnings.warn(f"PyAMG did not converge in {maxiter} cycles (relative residual "
                          f"{out['relative_residual']:.2e}, tolerance {tol:.1e})")
        ctx.save_for_backward(val, row, col, u)
        ctx.shape = shape
        ctx.tol = tol
        ctx.maxiter = maxiter
        ctx.method = method
        ctx.report = report
        return u

    @staticmethod
    def backward(ctx, gradu):
        from .backends.pyamg_backend import pyamg_solve
        val, row, col, u = ctx.saved_tensors
        shape = ctx.shape
        adjoint = {}

        if torch.is_grad_enabled():
            # create_graph=True: a solve that is differentiable again
            def solve_adjoint(rhs):
                return SparseLinearSolvePyAMG.apply(
                    torch.conj_physical(val), col, row, (shape[1], shape[0]), rhs, ctx.tol,
                    ctx.maxiter, ctx.method, adjoint, False)
        else:
            def solve_adjoint(rhs):
                x, out = _pyamg_columns(pyamg_solve, torch.conj_physical(val), col, row,
                                        (shape[1], shape[0]), rhs, ctx.tol, ctx.maxiter,
                                        ctx.method)
                adjoint.update(iter_count=out["iter_count"], converged=out["converged"],
                               residual=out["relative_residual"])
                return x

        gradb = _adjoint_solve(solve_adjoint, gradu)
        _report_adjoint(ctx.report, adjoint, f"PyAMG {ctx.method}",
                        f"relative tolerance {ctx.tol:.1e}, maxiter {ctx.maxiter}")
        gradval = -gradb[row] * torch.conj_physical(u[col])
        if gradval.dim() == 2:
            gradval = gradval.sum(-1)
        return gradval, None, None, None, gradb, None, None, None, None, None


def _pyamg_columns(pyamg_solve, val, row, col, shape, b, tol, maxiter, method):
    """``pyamg_solve`` of ``[n]`` or ``[n, K]`` right-hand sides (one column at a
    time) and its report: the largest cycle count (``iter_count``), whether
    every column converged (``converged``), and the largest relative residual
    ``||b - A x|| / ||b||`` of a column (``relative_residual``, with ``||b||``
    taken as 1 for a zero column)."""
    columns = [b] if b.dim() == 1 else [b[:, k] for k in range(b.shape[1])]
    xs, counts, stopped, rels = [], [], [], []
    for rhs in columns:
        x, out = pyamg_solve(val, row, col, shape, rhs, tol=tol, maxiter=maxiter, method=method,
                             return_info=True)
        xs.append(x)
        counts.append(int(out["iter_count"]))
        stopped.append(bool(out["converged"]))
        b_norm = float(rhs.detach().norm().item()) or 1.0
        rels.append(float(out["residual"]) / b_norm)
    x = xs[0] if b.dim() == 1 else torch.stack(xs, dim=1)
    worst = float("nan") if any(r != r for r in rels) else max(rels)
    return x, {"iter_count": max(counts),
               "converged": all(stopped), "relative_residual": worst}


def _cudss_backward(val, row, col, shape, u, gradu, matrix_type, config=None, label=None):
    """Gradients of a cuDSS solve ``A u = b`` of the given matrix type.

    The adjoint system ``A^H gradb = gradu`` is solved by ``nvmath_solve`` with
    the forward values, the forward configuration (``config``: the cuDSS
    options apply to the adjoint solve as well) and ``adjoint=True``: Hermitian
    types and real symmetric matrices reuse the forward factors as they are,
    complex symmetric ones by conjugating the right-hand side and the result
    (``A^H = conj(A)``), and a general matrix uses the plan of ``A^H`` (a second
    cache entry). With ``CUDSS_CACHE`` enabled no analysis runs for a pattern
    the forward pass has seen.

    Differentiable once: the adjoint solve runs in cuDSS outside the autograd
    graph, so differentiating the gradients again (``create_graph=True``)
    raises instead of returning wrong numbers. Use
    :meth:`~torch_sla.SparseTensor.factorize` with ``backend='cudss'`` for
    second derivatives on cuDSS.
    """
    with torch.no_grad():
        gradb = _adjoint_solve(
            lambda rhs: _nvmath.nvmath_solve(val, row, col, shape, rhs, matrix_type, adjoint=True,
                                             config=config),
            gradu)
        gradval = -gradb[row] * u[col].conj()
        if gradval.dim() == 2:
            gradval = gradval.sum(-1)
    detail = f"matrix_type '{matrix_type}'" if label is None else label
    what = f"A solve with backend='cudss' ({detail})"
    gradval = _first_derivative_only(what, gradval, val, gradu, u)
    gradb = _first_derivative_only(what, gradb, val, gradu)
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
        gradval, gradb = _cudss_backward(val, row, col, ctx.A_shape, u, gradu, "general",
                                         ctx.config, label="method 'lu'")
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
        gradval, gradb = _cudss_backward(val, row, col, ctx.A_shape, u, gradu, "spd", ctx.config,
                                         label="method 'cholesky'")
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
                                         ctx.config, label="method 'ldlt'")
        return gradval, None, None, None, gradb, None, None


class SparseLinearSolvePyTorch(Function):
    """PyTorch-native iterative solver with gradient support (works on CPU & CUDA).

    ``preconditioner`` is a name or a map ``r -> z`` (applied without a graph);
    the backward pass solves ``A^H lambda = dL/dx`` with the same method,
    tolerances and preconditioner (the map as it is: for CG and MINRES it is
    self-adjoint, for BiCGStab and GMRES it is applied as a right preconditioner
    of ``A^H``, which changes the rate of convergence, and not the solution if
    the adjoint solve converges).
    ``x0`` is the initial guess of the forward solve. ``report``, a dict or
    ``None``, receives the forward loop's ``iter_count``, ``converged``,
    ``residual`` and ``breakdown`` (CG: ``residual_norms`` too), and, when a
    backward pass runs, the adjoint solve's as ``adjoint_iter_count``,
    ``adjoint_converged`` and ``adjoint_breakdown``. An adjoint solve that does
    not converge warns. The adjoint solve stops at ``max(atol, rtol)``
    relative to ``||dL/dx||``, or at ``adjoint_rtol`` when it is given.
    ``warn=False`` leaves the warnings of the loop out (the adjoint solve, which
    warns as such).

    Second derivatives: with ``create_graph=True`` the adjoint solve is this
    Function, so the gradients are differentiable with respect to the values
    and ``b`` by the same adjoint method (the iterations, which update their
    vectors in place, are not differentiated).
    """

    @staticmethod
    def forward(ctx, val, row, col, shape, b, method, atol, rtol, maxiter, preconditioner,
                mixed_precision, x0=None, report=None, adjoint_rtol=None, warn=True):
        loop = {} if report is not None else None
        u = pytorch_solve(val, row, col, shape, b, method=method, atol=atol, rtol=rtol,
                          maxiter=maxiter, x0=x0, preconditioner=preconditioner,
                          mixed_precision=mixed_precision, report=loop, warn=warn)
        if loop is not None:
            report.update(loop)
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
        ctx.report = report
        ctx.adjoint_rtol = adjoint_rtol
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
        # The loop does not warn: a solve that does not converge is reported
        # below, as the adjoint solve it is.
        # Its right-hand side has norm 1 (_adjoint_solve): it stops at
        # max(atol, rtol), or at adjoint_rtol when that is given.
        if ctx.adjoint_rtol is not None:
            atol, rtol = 0.0, ctx.adjoint_rtol
            limits = f"adjoint_rtol {rtol:.1e}, maxiter {maxiter}"
        else:
            limits = f"atol {atol:.1e}, rtol {rtol:.1e}, maxiter {maxiter}"
        adjoint = {}
        if torch.is_grad_enabled():
            # create_graph=True: a solve that is differentiable again
            def solve_adjoint(rhs):
                return SparseLinearSolvePyTorch.apply(
                    torch.conj_physical(val), col, row, (shape[1], shape[0]), rhs, method,
                    atol, rtol, maxiter, preconditioner, mixed_precision, None, adjoint, None,
                    False)
        else:
            def solve_adjoint(rhs):
                return pytorch_solve(torch.conj_physical(val), col, row, (shape[1], shape[0]),
                                     rhs, method=method, atol=atol, rtol=rtol, maxiter=maxiter,
                                     preconditioner=preconditioner,
                                     mixed_precision=mixed_precision, report=adjoint, warn=False)
        gradb = _adjoint_solve(solve_adjoint, gradu)
        _report_adjoint(ctx.report, adjoint, method, limits)
        if gradb.dtype != val.dtype:
            gradb = gradb.to(val.dtype)
        gradval = -gradb[row] * torch.conj_physical(u[col])
        if gradval.dim() == 2:
            gradval = gradval.sum(-1)
        return (gradval, None, None, None, gradb, None, None, None, None, None, None, None, None,
                None, None)


def _report_adjoint(report, adjoint, what, limits):
    """Publish what the loop of an adjoint solve reported (``adjoint_*`` keys of
    ``report``, when given) and warn when it did not converge.

    ``what`` names the solver, ``limits`` its tolerances and iteration limit.
    """
    if report is not None and "iter_count" in adjoint:
        report["adjoint_iter_count"] = adjoint["iter_count"]
        if "converged" in adjoint:
            report["adjoint_converged"] = adjoint["converged"]
            report["adjoint_breakdown"] = adjoint.get("breakdown")
    if adjoint.get("converged", True):
        return
    what = f"the adjoint solve of the backward pass ({what} on A^H lambda = dL/dx)"
    if adjoint.get("breakdown"):
        warnings.warn(f"{what} broke down after {adjoint['iter_count']} iterations: "
                      f"{adjoint['breakdown']}; the gradients are not accurate")
    else:
        warnings.warn(f"{what} did not converge in {adjoint['iter_count']} iterations "
                      f"(residual {adjoint.get('residual', float('nan')):.2e} for dL/dx scaled to "
                      f"norm 1; {limits}); the gradients are not accurate")


class SparseLinearSolveStrumpack(Function):
    """STRUMPACK sparse direct solver (CPU / CUDA / ROCm) with gradient support.

    Forward factors the (coalesced) matrix once via torch-strumpack's
    multifrontal LU and solves. Backward factors ``A^T`` once directly from
    swapped COO indices ``(col, row)`` and solves ``A^T grad_b = grad_u``,
    then assembles ``grad_val[k] = -grad_b[row[k]] * u[col[k]]``.

    Real precision only (``torch-strumpack`` only instantiates real
    ``double``); complex inputs raise ``TypeError``. This is torch-sla's
    portable direct path on AMD ROCm where cuDSS (NVIDIA-only) is unavailable.
    """

    @staticmethod
    def forward(ctx, val, row, col, shape, b):
        from .backends import strumpack_backend as _sp
        _sp._check_real(val, "val")
        _sp._check_real(b, "b")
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
        # Adjoint for real A: solve A^T grad_b = grad_u, then
        # grad_val = -grad_b[i] * u[j]. Build A^T directly in COO by swapping
        # (col, row) and factor once.
        with torch.no_grad():
            crow, ccol, cvals = _sp._coo_to_csr(val, col, row, (n, n))
            fac_t = _sp.factor(crow, ccol, cvals, n)
            grad_b = _adjoint_solve(lambda rhs: _sp.solve(fac_t, rhs), grad_u)
            if ctx.b_dim == 1:
                grad_val = -(grad_b[row] * u[col])
            else:  # multiple RHS: sum over the rhs columns
                grad_val = -(grad_b[row, :] * u[col, :]).sum(dim=1)
        what = "A solve with backend='strumpack'"
        grad_val = _first_derivative_only(what, grad_val, val, grad_u, u)
        grad_b = _first_derivative_only(what, grad_b, val, grad_u)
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
    rtol: Optional[float] = None,
    x0: Optional[torch.Tensor] = None,
    adjoint_rtol: Optional[float] = None,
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
        Absolute tolerance for iterative solvers, by default 1e-10. The
        PyTorch backend stops at ``||r||_2 < max(atol, rtol * ||b||_2)``.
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
    preconditioner : str or callable, optional
        Preconditioner of the iterative methods: a name (PyTorch backend:
        ``"jacobi"`` (default), ``"ssor"``, ``"ic0"``, ``"amg"``, ``"none"``,
        ...; AmgX: its preconditioners), or a callable ``r -> z``, a linear map
        on vectors of ``b``'s dtype and device applied to one ``[n]`` vector at a
        time without a graph (it is not differentiated through); do not modify
        ``A`` in place while a solve is running. A callable is
        used by the PyTorch backend's ``"cg"`` and ``"minres"`` (the map must be
        symmetric -- Hermitian -- positive definite; CG stops when
        ``r^H z <= 0`` or ``p^H A p <= 0`` shows that the map or ``A`` is not,
        MINRES when ``r^H z = 0`` for ``r != 0``, but the symmetry is not
        checked) and ``"bicgstab"`` and ``"gmres"`` (right preconditioning, any
        nonsingular map); ``backend="auto"`` then means ``"pytorch"``. The
        backward pass applies the same map to the adjoint system ``A^H lambda
        = dL/dx``: exact for CG and MINRES, whose map is self-adjoint; for
        BiCGStab and GMRES the map is not conjugate-transposed (it cannot be,
        being a callable), which changes how fast the adjoint solve converges
        -- it can stall -- and not its solution if it converges (the
        ``adjoint_converged`` entry of ``info``; one that does not converge
        warns). Any other backend or method raises ``ValueError``, as does
        ``mixed_precision=True``.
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
        The PyTorch backend adds what its loop reports: ``iter_count`` (for
        ``[n, K]`` the largest over the columns), ``converged``, ``residual``
        (the final ``||r||_2`` of the iteration) and ``breakdown`` (``None``, or
        why the iteration stopped early: a residual that is not finite, a step
        that would divide by zero, ``r^H z <= 0`` / ``p^H A p <= 0`` with a
        callable preconditioner, ...; LSQR / LSMR report ``iter_count`` only);
        CG with one right-hand side adds ``residual_norms``, the list
        ``||r_0||_2, ..., ||r_k||_2`` of its (recursively updated) residuals.
        PyAMG and SciPy's iterative methods add ``iter_count`` and
        ``converged`` (and ``breakdown=None``). When a backward pass runs, its
        adjoint solve adds
        ``adjoint_iter_count``, ``adjoint_converged`` and ``adjoint_breakdown``
        to the same dict (a later backward pass overwrites them). Forward and
        adjoint solves that do not converge or break down warn
        (``UserWarning``).
    rtol : float, optional
        Relative tolerance of the PyTorch backend's iterative methods; default
        ``None``: ``1e-10`` (as before this argument existed). Other backends
        ignore it. The adjoint solve of the backward pass uses ``atol``,
        ``rtol`` and ``maxiter`` too, for ``dL/dx`` scaled to norm 1 (so that
        the gradients do not depend on the scale of the loss), so it stops at
        ``max(atol, rtol)`` relative to ``||dL/dx||``.
    x0 : torch.Tensor, optional
        Initial guess of the PyTorch backend's iterative methods, of the shape
        of ``b`` (default zero). Other backends ignore it. The solution does
        not depend on it (no gradient flows to it).
    adjoint_rtol : float, optional
        Relative tolerance of the adjoint solve of the PyTorch backend: it then
        stops at ``||r||_2 < adjoint_rtol * ||dL/dx||_2``, whatever ``atol``
        (whose units are those of ``b``, not of ``dL/dx``). Default ``None``:
        ``max(atol, rtol)``, as above. Other backends ignore it.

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
        unknown ``on_failure`` (both before any work); ``val`` of more than one
        dimension (a batch of matrices).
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
    if val.dim() != 1:
        raise ValueError(
            f"spsolve and solve take one matrix, values of shape [nnz]; got values of shape "
            f"{tuple(val.shape)}: solve a batched SparseTensor with A.solve(b), which loops "
            f"over the batch, or one matrix at a time")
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

    if x0 is not None:
        if not isinstance(x0, torch.Tensor) or tuple(x0.shape) != tuple(b.shape):
            raise ValueError(
                f"x0 must be a tensor of the shape of b {tuple(b.shape)}, got "
                f"{tuple(x0.shape) if isinstance(x0, torch.Tensor) else type(x0).__name__}")
        if x0.is_complex() and not b.is_complex():
            raise TypeError(
                f"spsolve initial guess x0 is complex ({x0.dtype}) for a real "
                f"system (dtype={b.dtype}): the imaginary part would be dropped; "
                "pass a real x0."
            )
        x0 = x0.detach().to(dtype=b.dtype, device=b.device)
    if adjoint_rtol is not None:
        try:
            adjoint_rtol = float(adjoint_rtol)
        except (TypeError, ValueError):
            adjoint_rtol = float("nan")
        if not (adjoint_rtol >= 0.0 and adjoint_rtol != float("inf")):
            raise ValueError("adjoint_rtol must be None or a finite number >= 0")

    user_preconditioner = is_callable_preconditioner(preconditioner)
    if user_preconditioner and backend == "auto":
        # Only the PyTorch backend's Krylov methods take a map.
        backend = "pytorch"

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
    if user_preconditioner and (backend != "pytorch"
                                or method not in CALLABLE_PRECONDITIONER_METHODS):
        raise ValueError(
            "a preconditioner given as a callable is used by the PyTorch backend's methods "
            f"{', '.join(CALLABLE_PRECONDITIONER_METHODS)}; got backend={backend!r}, "
            f"method={method!r}")
    if user_preconditioner and mixed_precision:
        raise ValueError("a preconditioner given as a callable cannot be combined with "
                         "mixed_precision=True")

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
            val, row, col, shape, b, method, atol, maxiter, info
        )

    # ========================================================================
    # PyTorch backend (CPU & CUDA - iterative)
    # ========================================================================
    elif backend == "pytorch":
        # PyTorch-native iterative solvers work on both CPU and CUDA
        if val.dtype not in (torch.float64, torch.complex128):
            warnings.warn("Using float64 is recommended for good precision with iterative solvers")

        if rtol is None:
            rtol = 1e-10  # Relative tolerance (stricter for better accuracy)
        x = SparseLinearSolvePyTorch.apply(val, row, col, shape, b, method, atol, float(rtol),
                                           maxiter, preconditioner, mixed_precision, x0, info,
                                           adjoint_rtol)

    # ========================================================================
    # AmgX backend (Linux + Windows + NVIDIA CUDA only)
    # ========================================================================
    elif backend == "amgx":
        if val.is_complex() or b.is_complex():
            raise TypeError(
                f"backend='amgx' only supports real float32/float64 inputs, got "
                f"val.dtype={val.dtype}, b.dtype={b.dtype}; use backend='cudss' "
                "or backend='pytorch' for complex matrices."
            )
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
                                         atol, maxiter, amg_method, info)

    # ========================================================================
    # STRUMPACK backend (sparse direct; CPU / CUDA / ROCm via torch-strumpack)
    # ========================================================================
    elif backend == "strumpack":
        from .backends import strumpack_backend as _sp
        _sp._check_real(val, "val")
        _sp._check_real(b, "b")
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
