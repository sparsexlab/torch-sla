"""
Line searches shared by the Newton solvers (``vi_solve``, ``nonlinear_solve``,
``SparseTensor.nonlinear_solve`` and the distributed ``newton_shard``).

The bisection line search follows PETSc's ``SNESLINESEARCHBISECTION``
(``src/snes/linesearch/impls/bisection/linesearchbisection.c``). It assumes the
residual is a gradient, ``F = grad E``, and looks for a root of the directional
derivative ``F(u + lam * d) . d`` on ``lam in [0, 1]``: a stationary point of
the energy along the Newton direction ``d``. Unlike a backtracking on the
residual norm, it does not need the norm to decrease, which is what makes
Newton's method robust for non-convex energies such as phase-field fracture.

The kernel only sees scalars. The caller's ``evaluate(lam)`` closure owns the
trial point, the residual evaluation and the inner product, so one loop serves
a plain dot product, the inactive-set dot product of a bound-constrained solve
and a distributed (all-reduced) dot product.
"""

import math
import numbers
from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch
from torch import Tensor

__all__ = ["BISECTION_DEFAULTS", "resolve_line_search", "directional_derivative",
           "bisection_line_search"]

#: rtol and atol are the defaults of PETSc's SNESLINESEARCHBISECTION. PETSc bounds the
#: search by ltol = 1e-6 (about 20 bisections of [0, 1]); without ltol, max_iter = 20 does.
BISECTION_DEFAULTS: Dict[str, Any] = {"rtol": 1e-8, "atol": 1e-6, "max_iter": 20}

_KINDS = ("backtracking", "bisection")


def resolve_line_search(line_search: Union[bool, str, None],
                        line_search_kwargs: Optional[Dict[str, Any]] = None,
                        who: str = "line search") -> Tuple[Optional[str], Dict[str, Any]]:
    """Normalise the public ``line_search`` / ``line_search_kwargs`` arguments.

    ``line_search`` is ``False``/``None`` (off), ``True`` or ``"backtracking"``
    (Armijo backtracking on the residual norm) or ``"bisection"``.
    ``line_search_kwargs`` configures the bisection with ``rtol``, ``atol`` and
    ``max_iter``.

    Returns ``(kind, options)`` with ``kind`` in ``{None, "backtracking",
    "bisection"}`` and ``options`` the complete bisection options (empty for
    the other kinds).
    """
    if line_search is None or line_search is False:
        kind = None
    elif line_search is True:
        kind = "backtracking"
    elif isinstance(line_search, str) and line_search in _KINDS:
        kind = line_search
    else:
        raise ValueError(f"{who}: line_search must be a bool, 'backtracking' or 'bisection', "
                         f"got {line_search!r}")
    given = dict(line_search_kwargs or {})
    if kind != "bisection":
        if given:
            raise ValueError(f"{who}: line_search_kwargs is only used with line_search='bisection'")
        return kind, {}
    unknown = sorted(set(given) - set(BISECTION_DEFAULTS))
    if unknown:
        raise ValueError(f"{who}: unknown line_search_kwargs {unknown}; "
                         f"valid keys are {sorted(BISECTION_DEFAULTS)}")
    opts = {**BISECTION_DEFAULTS, **given}
    for key in ("rtol", "atol"):
        value = opts[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not value >= 0:
            raise ValueError(f"{who}: line_search_kwargs {key} must be a non-negative number, "
                             f"got {value!r}")
        opts[key] = float(value)
    value = opts["max_iter"]
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
        raise ValueError(f"{who}: line_search_kwargs max_iter must be a non-negative integer, "
                         f"got {value!r}")
    opts["max_iter"] = int(value)
    return kind, opts


def directional_derivative(F: Tensor, d: Tensor) -> float:
    """``F . d`` as a Python float; for complex tensors ``Re(d^H F)``, the derivative of
    a real energy of a complex variable (the real part of PETSc's ``VecDot(F, Y)``)."""
    return float(torch.vdot(d.reshape(-1), F.reshape(-1)).real)


def bisection_line_search(evaluate: Callable[[float], Tuple[float, Any]], fty0: float, dnorm: float,
                          rtol: float = BISECTION_DEFAULTS["rtol"],
                          atol: float = BISECTION_DEFAULTS["atol"],
                          max_iter: int = BISECTION_DEFAULTS["max_iter"],
                          ) -> Tuple[float, Any, str, int]:
    """Bisection on the directional derivative along a search direction ``d``.

    Parameters
    ----------
    evaluate : Callable
        ``evaluate(lam) -> (fty, state)``: the directional derivative
        ``F(u + lam * d) . d`` at the trial step ``lam`` and anything the
        caller wants back for the accepted step (trial point, residual, ...).
    fty0 : float
        The directional derivative at ``lam = 0``.
    dnorm : float
        ``||d||``, which scales the absolute tolerance.
    rtol, atol : float
        Stop once ``|fty| <= rtol * |fty0|`` or ``|fty| <= atol * ||d||``.
    max_iter : int
        Maximum number of bisections. As in PETSc the test is ``it >
        max_iter``, so up to ``max_iter + 1`` bisections are taken.

    Returns
    -------
    (lam, state, reason, bisections)
        The accepted step in ``[0, 1]``, the ``state`` of ``evaluate`` at that
        step, and why the search stopped:

        - ``"full_step"``: the derivative has the same sign at 0 and 1, the
          full step is taken without bisecting;
        - ``"atol"`` / ``"rtol"``: a tolerance is met;
        - ``"max_iter"``: the bisection count is exhausted, ``lam`` is the
          last midpoint;
        - ``"nan"``: the derivative at ``lam`` is NaN or infinite; the caller
          should not take the step.

    The ``state`` returned is always the one evaluated at the returned
    ``lam``, so the caller needs no further residual evaluation.
    """
    lam_left, lam_right, lam = 0.0, 1.0, 1.0
    fty_left = fty_initial = fty0

    fty, state = evaluate(lam)
    if math.isfinite(fty) and fty_left * fty > 0.0:
        return lam, state, "full_step", 0

    it = 0
    while True:
        if not math.isfinite(fty):
            return lam, state, "nan", it
        if abs(fty) <= atol * dnorm:
            return lam, state, "atol", it
        # written as a product so that fty_initial == 0 cannot divide by zero
        if abs(fty) <= rtol * abs(fty_initial):
            return lam, state, "rtol", it
        if it > max_iter:
            return lam, state, "max_iter", it
        # which half holds the sign change (the first pass bisects [0, 1])
        if it > 0:
            if fty * fty_left <= 0.0:
                lam_right = lam
            else:
                lam_left, fty_left = lam, fty
        lam = 0.5 * (lam_left + lam_right)
        fty, state = evaluate(lam)
        it += 1
