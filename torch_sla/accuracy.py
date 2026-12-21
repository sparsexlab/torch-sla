"""Opt-in residual checks of a solve, and what happens when one fails.

``check_residual=tol`` on :func:`torch_sla.spsolve`, :meth:`SparseTensor.solve`,
:meth:`SparseTensor.solve_batch`, :func:`torch_sla.solve`,
:class:`torch_sla.SolverConfig` and :meth:`SparseFactorization.solve` computes,
after the solve and without recording a graph, for every right-hand side ``j``

.. math::

    \\rho_j = \\frac{\\lVert b_j - \\operatorname{op}(A)\\,x_j\\rVert_\\infty}
                   {\\lVert b_j\\rVert_\\infty}

(``op(A) = A^H`` for an adjoint solve of a factorization, ``A`` otherwise;
``rho_j`` is NaN if ``x_j``, ``b_j`` or the residual has a non-finite entry,
0 for ``b_j = 0`` and ``r_j = 0``, infinite for ``b_j = 0`` and ``r_j != 0``).
The solve passes iff every ``rho_j <= tol``; ``on_failure`` says what a failed
check does: ``"raise"`` (:class:`SolveAccuracyError`), ``"warn"``
(:class:`SolveAccuracyWarning`, the result is returned) or ``"fallback"`` (a
cuDSS solve is redone by SciPy's SuperLU on the CPU, with a
:class:`SolverFallbackWarning`; any other backend raises).
"""
import math
import numbers
import warnings

import torch

__all__ = ["SolveAccuracyError", "SolveAccuracyWarning", "SolverFallbackWarning"]

ON_FAILURE = ("raise", "warn", "fallback")

# Bound on the entries of one ``X[:, col] * val`` block of the residual product.
_PRODUCT_CHUNK = 1 << 24


class SolveAccuracyError(RuntimeError):
    """A solve failed its residual check (``check_residual``).

    Attributes
    ----------
    relative_residual : float
        ``max_j rho_j`` of the solve (NaN if a solution or residual was not finite).
    tolerance : float
        The ``check_residual`` it was checked against.
    backend : str
        The backend whose result failed (``"scipy"`` after a fallback).
    """

    def __init__(self, message="", relative_residual=float("nan"), tolerance=float("nan"),
                 backend=None):
        super().__init__(message)
        self.relative_residual = relative_residual
        self.tolerance = tolerance
        self.backend = backend


class SolveAccuracyWarning(UserWarning):
    """A solve failed its residual check with ``on_failure="warn"``; the result
    was returned. Carries the attributes of :class:`SolveAccuracyError`."""

    def __init__(self, message="", relative_residual=float("nan"), tolerance=float("nan"),
                 backend=None):
        super().__init__(message)
        self.relative_residual = relative_residual
        self.tolerance = tolerance
        self.backend = backend


class SolverFallbackWarning(UserWarning):
    """A cuDSS or PARDISO solve failed (its residual check, or with a
    :class:`~torch_sla.CudssError` / :class:`~torch_sla.PardisoError`) and was
    redone by SciPy's SuperLU on the CPU (``on_failure="fallback"``).

    Attributes
    ----------
    relative_residual : float
        The failed check's ``max_j rho_j`` (NaN when an error caused the fallback).
    tolerance : float
        ``check_residual`` (NaN when no check was requested).
    error : Exception or None
        The ``CudssError`` / ``PardisoError`` that caused the fallback, if one did.
    """

    def __init__(self, message="", relative_residual=float("nan"), tolerance=float("nan"),
                 error=None):
        super().__init__(message)
        self.relative_residual = relative_residual
        self.tolerance = tolerance
        self.error = error


def check_arguments(check_residual, on_failure):
    """Validate ``check_residual`` / ``on_failure`` before any work.

    Returns
    -------
    (float or None, str)

    Raises
    ------
    ValueError
        ``check_residual`` that is not ``None`` or a finite number ``>= 0``, or
        ``on_failure`` not one of ``"raise"``, ``"warn"``, ``"fallback"``.
    """
    if check_residual is not None:
        tol = None
        if not isinstance(check_residual, bool) and isinstance(check_residual, numbers.Real):
            tol = _finite_float(check_residual)       # None for an overflow or a non-finite value
        if tol is None or tol < 0:
            raise ValueError(
                f"check_residual must be None or a finite number >= 0, got {check_residual!r}")
        check_residual = tol
    if not isinstance(on_failure, str) or on_failure not in ON_FAILURE:
        raise ValueError(f"on_failure must be one of {list(ON_FAILURE)}, got {on_failure!r}")
    return check_residual, on_failure


def _finite_float(value):
    try:
        value = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def passes(relative_residual, tolerance):
    """Whether a check passes (NaN fails)."""
    return relative_residual <= tolerance


# ----------------------------------------------------------------------
# The residual
# ----------------------------------------------------------------------

def _promoted(*tensors):
    dtype = tensors[0].dtype
    for t in tensors[1:]:
        dtype = torch.promote_types(dtype, t.dtype)
    return dtype


def apply_coo(rows, cols, vals, X, size, adjoint=False):
    """``op(A) x`` for every row ``x`` of ``X`` (``[K, *]``), ``A`` given by COO arrays.

    ``op(A) = A^H`` with ``adjoint=True``. Duplicate entries are summed. The
    result has ``size`` columns and the dtype of ``X`` (promote first).
    """
    rows, cols = rows.long(), cols.long()
    if adjoint:
        rows, cols = cols, rows
        vals = torch.conj_physical(vals) if vals.is_complex() else vals
    vals = vals.to(X.dtype)
    K = X.shape[0]
    Y = torch.zeros(K, size, dtype=X.dtype, device=X.device)
    step = max(1, _PRODUCT_CHUNK // max(int(vals.numel()), 1))
    for k in range(0, K, step):
        Y[k:k + step].index_add_(1, rows, X[k:k + step, cols] * vals)
    return Y


def relative_residual(B, X, AX):
    """``max_j rho_j`` of right-hand sides ``B``, solutions ``X`` and products
    ``AX = op(A) X`` (``[K, n]`` each, rows are the vectors).

    NaN if any ``rho_j`` is NaN, ``0.0`` for ``K = 0``. One device synchronisation.
    For complex data each right-hand side and its residual are divided by
    ``max(|Re b_j|, |Im b_j|)`` before the moduli are taken, so that finite
    components whose modulus would overflow (``|1e308 + 1e308j|``) give the true
    ratio instead of 0 or NaN.
    """
    if B.shape[0] == 0:
        return 0.0
    R = B - AX
    finite = torch.isfinite(X).all(1) & torch.isfinite(B).all(1) & torch.isfinite(R).all(1)
    if B.is_complex():
        scale = torch.maximum(B.real.abs(), B.imag.abs()).amax(1)
        scale = torch.where((scale > 0) & torch.isfinite(scale), scale, torch.ones_like(scale))
        B = B / scale[:, None]
        R = R / scale[:, None]
    rnorm = R.abs().amax(1)
    bnorm = B.abs().amax(1)
    positive = bnorm > 0
    rho = torch.where(positive, rnorm / torch.where(positive, bnorm, torch.ones_like(bnorm)),
                      torch.where(rnorm == 0, torch.zeros_like(rnorm), torch.full_like(rnorm, math.inf)))
    rho = torch.where(finite, rho, torch.full_like(rho, math.nan))
    worst = torch.where(torch.isnan(rho).any(), torch.full_like(rho[0], math.nan), rho.max())
    return float(worst)


def coo_relative_residual(rows, cols, vals, B, X, adjoint=False):
    """``max_j rho_j`` for ``A`` given by COO arrays, ``B`` as ``[K, m]`` and ``X``
    as ``[K, n]`` (``op(A)`` is ``m x n``).

    Runs without recording a graph, in the promoted dtype, on the device of ``X``.
    """
    with torch.no_grad():
        dtype = _promoted(vals, B, X)
        X = X.detach().to(dtype)
        B = B.detach().to(device=X.device, dtype=dtype)
        if B.shape[0] == 0:
            return 0.0
        device = X.device
        AX = apply_coo(rows.to(device), cols.to(device), vals.detach().to(device), X,
                       B.shape[1], adjoint)
        return relative_residual(B, X, AX)


def as_rows(t):
    """A right-hand side / solution of ``spsolve`` (``[n]`` or ``[n, K]``) as ``[K, n]``."""
    return t.unsqueeze(0) if t.dim() == 1 else t.t()


# ----------------------------------------------------------------------
# Messages
# ----------------------------------------------------------------------

def _numbers(relative_residual, tolerance):
    return f"relative residual {float(relative_residual)!r} > check_residual={float(tolerance)!r}"


def failure_message(relative_residual, tolerance, backend):
    return (f"the {backend} solve failed its residual check: "
            f"{_numbers(relative_residual, tolerance)} (max_j ||b_j - A x_j||_inf / ||b_j||_inf)")


def accuracy_error(relative_residual, tolerance, backend):
    return SolveAccuracyError(failure_message(relative_residual, tolerance, backend),
                              relative_residual, tolerance, backend)


def warn_accuracy(relative_residual, tolerance, backend, stacklevel=3):
    warnings.warn(SolveAccuracyWarning(failure_message(relative_residual, tolerance, backend),
                                       relative_residual, tolerance, backend),
                  stacklevel=stacklevel)


def warn_fallback(relative_residual=float("nan"), tolerance=float("nan"), error=None, stacklevel=3,
                  solver="cuDSS"):
    if error is not None:
        reason = f"{solver} raised {type(error).__name__}: {error}"
    else:
        reason = f"the {solver} solve failed its residual check: {_numbers(relative_residual, tolerance)}"
    warnings.warn(SolverFallbackWarning(f"{reason}; solved again by SciPy's SuperLU on the CPU",
                                        relative_residual, tolerance, error),
                  stacklevel=stacklevel)
