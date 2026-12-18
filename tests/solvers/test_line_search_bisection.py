"""Tests for the bisection line search (PETSc's ``SNESLINESEARCHBISECTION``).

Covers:
  * the scalar kernel against hand-traced step sequences of the PETSc loop:
    the full-step shortcut, both tolerances, the iteration cap and NaN,
  * ``vi_solve``: the directional derivative over the inactive set of the
    trial point (``SNESVIComputeInactiveSetFtY``), the info dict, gradients,
  * ``nonlinear_solve`` and ``SparseTensor.nonlinear_solve``: a convex energy
    on which full Newton steps diverge,
  * the ``line_search`` / ``line_search_kwargs`` arguments.
"""
import math
import sys
import warnings

import pytest
import torch

from torch_sla import SparseTensor, nonlinear_solve, vi_solve
from torch_sla._line_search import (BISECTION_DEFAULTS, bisection_line_search,
                                    directional_derivative, resolve_line_search)

torch.set_default_dtype(torch.float64)


def _traced(g):
    """``evaluate`` for the kernel that records the trial steps; the state is the step."""
    steps = []

    def evaluate(lam):
        steps.append(lam)
        return g(lam), lam

    return evaluate, steps


def _tridiag(n, diag=2.0, off=-1.0):
    i = torch.arange(n)
    row = torch.cat([i, i[1:], i[:-1]])
    col = torch.cat([i, i[:-1], i[1:]])
    val = torch.cat([torch.full((n,), diag), torch.full((2 * n - 2,), off)])
    return SparseTensor(val, row, col, (n, n))


# --------------------------------------------------------------------------- #
# Kernel                                                                      #
# --------------------------------------------------------------------------- #

def test_kernel_full_step_without_sign_change():
    evaluate, steps = _traced(lambda lam: -1.0 - lam)
    lam, state, reason, bisections = bisection_line_search(evaluate, -1.0, 1.0)
    assert (lam, state, reason, bisections) == (1.0, 1.0, "full_step", 0)
    assert steps == [1.0]


def test_kernel_step_sequence_and_iteration_cap():
    """fty(lam) = lam - 0.3: the interval halves around 0.3. As in PETSc the cap
    is tested as ``it > max_iter``, so max_iter = 4 allows five bisections."""
    evaluate, steps = _traced(lambda lam: lam - 0.3)
    lam, state, reason, bisections = bisection_line_search(evaluate, -0.3, 1.0, rtol=0.0, atol=0.0,
                                                           max_iter=4)
    assert steps == [1.0, 0.5, 0.25, 0.375, 0.3125, 0.28125]
    assert (lam, state, reason, bisections) == (0.28125, 0.28125, "max_iter", 5)


def test_kernel_max_iter_zero_takes_one_bisection():
    evaluate, steps = _traced(lambda lam: lam - 0.3)
    lam, _, reason, bisections = bisection_line_search(evaluate, -0.3, 1.0, rtol=0.0, atol=0.0,
                                                       max_iter=0)
    assert steps == [1.0, 0.5] and (lam, reason, bisections) == (0.5, "max_iter", 1)


def test_kernel_relative_tolerance():
    """|fty| <= 0.1 * |fty(0)| = 0.03 first holds at lam = 0.3125."""
    evaluate, steps = _traced(lambda lam: lam - 0.3)
    lam, state, reason, bisections = bisection_line_search(evaluate, -0.3, 1.0, rtol=0.1, atol=0.0)
    assert (lam, state, reason, bisections) == (0.3125, 0.3125, "rtol", 4)
    assert steps == [1.0, 0.5, 0.25, 0.375, 0.3125]


def test_kernel_absolute_tolerance_scales_with_direction_norm():
    """|fty| <= atol * ||d||: 0.1 with ||d|| = 2 (met at 0.25), 0.02 with ||d|| = 0.4."""
    evaluate, _ = _traced(lambda lam: lam - 0.3)
    lam, _, reason, bisections = bisection_line_search(evaluate, -0.3, 2.0, rtol=0.0, atol=0.05)
    assert (lam, reason, bisections) == (0.25, "atol", 2)
    evaluate, _ = _traced(lambda lam: lam - 0.3)
    lam, _, reason, bisections = bisection_line_search(evaluate, -0.3, 0.4, rtol=0.0, atol=0.05)
    assert (lam, reason, bisections) == (0.3125, "atol", 4)


def test_kernel_tolerance_met_at_full_step_keeps_full_step():
    """A sign change with a derivative already within tolerance at lam = 1 (a
    Newton step that lands on the stationary point) is not bisected."""
    evaluate, steps = _traced(lambda lam: 1e-9 * (lam - 0.5))
    lam, _, reason, bisections = bisection_line_search(evaluate, -0.5e-9, 1.0)
    assert (lam, reason, bisections) == (1.0, "atol", 0) and steps == [1.0]


def test_kernel_root_at_midpoint():
    evaluate, steps = _traced(lambda lam: lam - 0.5)
    lam, _, reason, bisections = bisection_line_search(evaluate, -0.5, 1.0, rtol=0.0, atol=0.0)
    assert (lam, reason, bisections) == (0.5, "atol", 1) and steps == [1.0, 0.5]


def test_kernel_converges_to_root_from_either_sign():
    for sign in (1.0, -1.0):
        evaluate, _ = _traced(lambda lam: sign * (math.atan(4.0 * lam) - 0.9))
        lam, _, reason, _ = bisection_line_search(evaluate, sign * -0.9, 1.0, rtol=0.0, atol=1e-12,
                                                  max_iter=200)
        assert reason == "atol"
        assert abs(lam - math.tan(0.9) / 4.0) < 1e-11


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_kernel_not_finite(bad):
    evaluate, steps = _traced(lambda lam: bad)
    lam, _, reason, bisections = bisection_line_search(evaluate, -1.0, 1.0)
    assert (lam, reason, bisections) == (1.0, "nan", 0) and steps == [1.0]

    evaluate, steps = _traced(lambda lam: bad if lam == 0.25 else lam - 0.3)
    lam, state, reason, bisections = bisection_line_search(evaluate, -0.3, 1.0, rtol=0.0, atol=0.0)
    assert (lam, state, reason, bisections) == (0.25, 0.25, "nan", 2)


def test_directional_derivative():
    F, d = torch.tensor([1.0, -2.0, 3.0]), torch.tensor([0.5, 1.0, 2.0])
    assert directional_derivative(F, d) == pytest.approx(4.5)
    Fc, dc = torch.tensor([1.0 + 2.0j, 3.0j]), torch.tensor([2.0 - 1.0j, 1.0 + 1.0j])
    assert directional_derivative(Fc, dc) == pytest.approx(float((Fc * dc.conj()).sum().real))


# --------------------------------------------------------------------------- #
# Arguments                                                                   #
# --------------------------------------------------------------------------- #

def test_resolve_line_search():
    assert resolve_line_search(False) == (None, {})
    assert resolve_line_search(None) == (None, {})
    assert resolve_line_search(True) == ("backtracking", {})
    assert resolve_line_search("backtracking") == ("backtracking", {})
    assert resolve_line_search("bisection") == ("bisection", BISECTION_DEFAULTS)
    assert BISECTION_DEFAULTS == {"rtol": 1e-8, "atol": 1e-6, "max_iter": 20}
    kind, opts = resolve_line_search("bisection", {"rtol": 1e-3, "max_iter": 7})
    assert kind == "bisection" and opts == {"rtol": 1e-3, "atol": 1e-6, "max_iter": 7}


@pytest.mark.parametrize("line_search,kwargs,match", [
    ("newton", None, "line_search must be"),
    (1, None, "line_search must be"),
    ("bisection", {"ltol": 1e-6}, "unknown line_search_kwargs"),
    ("bisection", {"rtol": -1.0}, "non-negative"),
    ("bisection", {"max_iter": 2.5}, "max_iter"),
    (True, {"rtol": 1e-3}, "only used with"),
    (False, {"rtol": 1e-3}, "only used with"),
])
def test_invalid_arguments(line_search, kwargs, match):
    with pytest.raises(ValueError, match=match):
        resolve_line_search(line_search, kwargs)
    A = _tridiag(3)
    f = torch.ones(3)
    with pytest.raises(ValueError, match=match):
        vi_solve(lambda u, f: A @ u - f, torch.zeros(3), f, jacobian_fn=lambda u, f: A,
                 line_search=line_search, line_search_kwargs=kwargs)
    with pytest.raises(ValueError, match=match):
        nonlinear_solve(lambda u, f: u - f, torch.zeros(3), f,
                        line_search=line_search, line_search_kwargs=kwargs)
    with pytest.raises(ValueError, match=match):
        A.nonlinear_solve(lambda u, A, f: A @ u - f, torch.zeros(3), f,
                          line_search=line_search, line_search_kwargs=kwargs)


# --------------------------------------------------------------------------- #
# vi_solve                                                                    #
# --------------------------------------------------------------------------- #

def _two_dof_qp():
    """min 1/2 u^T A u - f^T u with A = [[2, -1], [-1, 2]], f = (1, 1), u_1 <= 0.5.

    From u = 0 the Newton direction is d = (1, 1), the unconstrained minimizer.
    Along the projected path u(lam) = (min(lam, 0.5), lam):

      lam <  0.5 :  F . d = 2 lam - 2
      lam >= 0.5 :  u_1 rests on its bound with F_1 = -lam < 0, so it is active;
                    inactive set:  F_2 d_2             = 2 lam - 1.5
                    all components: F_1 d_1 + F_2 d_2  =   lam - 1.5

    At lam = 1 the inactive-set derivative is +0.5 (a sign change: bisect, root
    at 0.75, the constrained minimizer (0.5, 0.75)); the unmasked dot product is
    -0.5, which would wrongly accept the full step to (0.5, 1).
    """
    A = SparseTensor(torch.tensor([2.0, -1.0, -1.0, 2.0]), torch.tensor([0, 0, 1, 1]),
                     torch.tensor([0, 1, 0, 1]), (2, 2))
    f = torch.tensor([1.0, 1.0])
    upper = torch.tensor([0.5, math.inf])
    return A, f, upper


def test_vi_directional_derivative_uses_inactive_set_of_trial_point(capsys):
    A, f, upper = _two_dof_qp()
    u, info = vi_solve(lambda u, f: A @ u - f, torch.zeros(2), f, upper=upper,
                       jacobian_fn=lambda u, f: A, line_search="bisection",
                       max_iter=1, verbose=True, return_info=True)
    # trial steps 1, 0.5, 0.75: one Newton iteration, one initial and three trial evaluations
    assert "lambda = 0.75 (atol, 2 bisections)" in capsys.readouterr().out
    assert torch.allclose(u, torch.tensor([0.5, 0.75]), atol=1e-14)
    assert info["converged"] and info["iterations"] == 1
    assert info["function_evaluations"] == 4 and info["active"] == 1
    assert info["line_search_max_iter_hits"] == 0

    # without a line search the first step is the full one, to (0.5, 1)
    with pytest.warns(UserWarning, match="did not converge"):
        u_full = vi_solve(lambda u, f: A @ u - f, torch.zeros(2), f, upper=upper,
                          jacobian_fn=lambda u, f: A, max_iter=1)
    assert torch.allclose(u_full, torch.tensor([0.5, 1.0]), atol=1e-14)


def test_vi_iteration_cap_is_counted_and_newton_goes_on():
    A, f, upper = _two_dof_qp()
    u, info = vi_solve(lambda u, f: A @ u - f, torch.zeros(2), f, upper=upper,
                       jacobian_fn=lambda u, f: A, line_search="bisection",
                       line_search_kwargs={"rtol": 0.0, "atol": 0.0, "max_iter": 0},
                       return_info=True)
    assert info["converged"] and info["line_search_max_iter_hits"] == 1
    assert info["iterations"] == 2  # (0.5, 0.5) after the capped search, then (0.5, 0.75)
    assert torch.allclose(u, torch.tensor([0.5, 0.75]), atol=1e-14)


def test_vi_bisection_rescues_overshooting_newton():
    """E(u) = sum sqrt(1 + u_i^2) - c . u is convex, but the Newton iteration
    for its gradient diverges from |u| > 1 (u -> -u^3 for c = 0)."""
    c = torch.tensor([0.3, -0.2, 0.0, 0.5])

    def residual(u, c):
        return u / torch.sqrt(1.0 + u**2) - c

    def jacobian(u, c):
        i = torch.arange(4)
        return (1.0 + u**2) ** -1.5, i, i, (4, 4)

    u0 = torch.full((4,), 3.0)
    exact = c / torch.sqrt(1.0 - c**2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _, info_plain = vi_solve(residual, u0, c, lower=-1e3, upper=1e3, jacobian_fn=jacobian,
                                     max_iter=30, return_info=True)
            assert not info_plain["converged"]
        except RuntimeError:  # or the iterates overflow
            pass
    u, info = vi_solve(residual, u0, c, lower=-1e3, upper=1e3, jacobian_fn=jacobian,
                       line_search="bisection", return_info=True)
    assert info["converged"]
    assert torch.allclose(u, exact, atol=1e-9)


def test_vi_bisection_with_bounds_matches_plain_newton_and_its_gradients():
    """The line search only changes the path of the forward iteration: the
    solution and the adjoint gradients agree with those of full steps. (No
    gradcheck here: a bisected step can leave a component within ``zero_tol``
    of its bound instead of exactly on it, which finite differences resolve.)"""
    n = 6
    A = _tridiag(n, diag=3.0)
    f = torch.tensor([-4.0, 0.2, 0.1, -0.15, 3.0, 0.05], requires_grad=True)
    lo = torch.full((n,), -0.5, requires_grad=True)
    hi = torch.full((n,), 0.6, requires_grad=True)

    def solve(f, lo, hi, **kwargs):
        return vi_solve(lambda u, f: A @ u - f, torch.zeros(n), f, lower=lo, upper=hi,
                        jacobian_fn=lambda u, f: A, **kwargs)

    w = torch.linspace(1.0, 2.0, n)
    ref = solve(f, lo, hi)
    grads_ref = torch.autograd.grad((w * ref).sum(), (f, lo, hi))
    u = solve(f, lo, hi, line_search="bisection")
    grads = torch.autograd.grad((w * u).sum(), (f, lo, hi))
    assert torch.allclose(u, ref, atol=1e-8)
    assert (u.detach() <= lo.detach() + 1e-8).any() and (u.detach() >= hi.detach() - 1e-8).any()
    for g, g_ref in zip(grads, grads_ref):
        assert torch.allclose(g, g_ref, atol=1e-8)


def test_vi_bisection_jacobian_free_and_fixed_components():
    n = 8
    A = _tridiag(n, diag=2.5)
    f = torch.linspace(-1.0, 2.0, n)
    lo = torch.full((n,), -0.2)
    hi = torch.full((n,), 0.4)
    lo[0] = hi[0] = 0.1  # a Dirichlet value

    def residual(u, f):
        return A @ u + u**3 - f

    ref = vi_solve(residual, torch.zeros(n), f, lower=lo, upper=hi,
                   jacobian_fn=lambda u, f: (A.to_dense() + torch.diag(3 * u**2)).to_sparse_coo())
    u = vi_solve(residual, torch.zeros(n), f, lower=lo, upper=hi, line_search="bisection")
    assert u[0] == 0.1
    assert torch.allclose(u, ref, atol=1e-8)


def test_vi_not_finite_derivative_raises():
    def residual(u):
        return torch.where(u > 1.0, torch.full_like(u, math.nan), u - 2.0)

    def jacobian(u):
        i = torch.arange(3)
        return torch.ones(3), i, i, (3, 3)

    with pytest.raises(RuntimeError, match="directional derivative is not finite"):
        vi_solve(residual, torch.zeros(3), jacobian_fn=jacobian, line_search="bisection")


# --------------------------------------------------------------------------- #
# nonlinear_solve                                                             #
# --------------------------------------------------------------------------- #

def _sqrt_energy(n=5):
    """Gradient of E(u) = sum sqrt(1 + u_i^2) + 0.05 u^T A u - c . u (convex)."""
    A = _tridiag(n)
    c = torch.linspace(-0.4, 0.5, n)

    def residual(u, A, c):
        return u / torch.sqrt(1.0 + u**2) + 0.1 * (A @ u) - c

    def jac(u, A, c):
        i = torch.arange(n)
        return (torch.cat([(1.0 + u**2) ** -1.5, 0.1 * A.values]),
                torch.cat([i, A.row_indices]), torch.cat([i, A.col_indices]), (n, n))

    return A, c, residual, jac


def test_sparse_tensor_nonlinear_solve_bisection():
    A, c, residual, jac = _sqrt_energy()
    u0 = torch.full((5,), 6.0)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        A.nonlinear_solve(residual, u0, c, jac_fn=jac, line_search=False, max_iter=20,
                          linear_method="lu")
    u = A.nonlinear_solve(residual, u0, c, jac_fn=jac, line_search="bisection",
                          linear_method="lu")
    assert torch.linalg.vector_norm(residual(u, A, c)) < 1e-8
    ref = A.nonlinear_solve(residual, u0, c, jac_fn=jac, linear_method="lu")  # backtracking
    assert torch.allclose(u, ref, atol=1e-7)


def test_sparse_tensor_nonlinear_solve_options_and_aliases(capsys):
    A, c, residual, jac = _sqrt_energy()
    u0 = torch.full((5,), 6.0)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        A.nonlinear_solve(residual, u0, c, jac_fn=jac, line_search="bisection", max_iter=1,
                          verbose=True, linear_method="lu",
                          line_search_kwargs={"rtol": 0.0, "atol": 0.0, "max_iter": 3})
    assert "(max_iter, 4 bisections)" in capsys.readouterr().out
    u_true = A.nonlinear_solve(residual, u0, c, jac_fn=jac, line_search=True, linear_method="lu")
    u_name = A.nonlinear_solve(residual, u0, c, jac_fn=jac, line_search="backtracking",
                               linear_method="lu")
    assert torch.equal(u_true, u_name)


def test_bisection_float32():
    A, c, residual, jac = _sqrt_energy()
    A32, c32 = SparseTensor(A.values.float(), A.row_indices, A.col_indices, (5, 5)), c.float()
    u = A32.nonlinear_solve(residual, torch.full((5,), 6.0, dtype=torch.float32), c32,
                            jac_fn=jac, line_search="bisection", tol=1e-5, atol=1e-5,
                            linear_method="lu")
    assert u.dtype == torch.float32
    assert torch.linalg.vector_norm(residual(u, A32, c32)) < 1e-4


def test_sparse_tensor_nonlinear_solve_bisection_gradcheck():
    A, c, residual, jac = _sqrt_energy()
    c = c.clone().requires_grad_(True)

    def solve(c):
        return A.nonlinear_solve(residual, torch.full((5,), 6.0), c, jac_fn=jac,
                                 line_search="bisection", tol=1e-12, linear_method="lu")

    assert torch.autograd.gradcheck(solve, (c,), eps=1e-6, atol=1e-6)


def test_sparse_tensor_nonlinear_solve_not_finite_warns():
    A = _tridiag(3)

    def residual(u, A):
        return torch.where(u > 1.0, torch.full_like(u, math.nan), u - 2.0)

    def jac(u, A):
        i = torch.arange(3)
        return torch.ones(3), i, i, (3, 3)

    with pytest.warns(RuntimeWarning, match="directional derivative is not finite") as record:
        u = A.nonlinear_solve(residual, torch.zeros(3), jac_fn=jac, line_search="bisection",
                              linear_method="lu")
    assert not any("did not converge" in str(w.message) for w in record)
    assert torch.equal(u, torch.zeros(3))  # the step is not taken


def test_functional_nonlinear_solve_bisection(monkeypatch):
    A, c, residual, jac = _sqrt_energy()

    def res(u, c):
        return residual(u, A, c)

    def jacobian(u, c):
        return jac(u, A, c)

    u0 = torch.full((5,), 6.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u_plain = nonlinear_solve(res, u0, c, jacobian_fn=jacobian, line_search=False, max_iter=20,
                                  linear_solver="scipy", linear_method="lu")
    assert not torch.linalg.vector_norm(res(u_plain, c)) < 1e-6
    calls = []

    def counted(u, c):
        calls.append(1)
        return res(u, c)

    c_grad = c.clone().requires_grad_(True)
    u = nonlinear_solve(counted, u0, c_grad, jacobian_fn=jacobian, line_search="bisection",
                        tol=1e-10, linear_solver="scipy", linear_method="lu", verbose=False)
    assert torch.linalg.vector_norm(res(u.detach(), c)) < 1e-8
    forward_calls = len(calls)
    # adjoint gradient against the one of SparseTensor.nonlinear_solve
    (g,) = torch.autograd.grad(u.sum(), c_grad)
    c_ref = c.clone().requires_grad_(True)
    u_ref = A.nonlinear_solve(residual, u0, c_ref, jac_fn=jac, line_search="bisection",
                              tol=1e-12, linear_method="lu")
    (g_ref,) = torch.autograd.grad(u_ref.sum(), c_ref)
    assert torch.allclose(g, g_ref, atol=1e-6)

    # the residual at the accepted step is reused: one evaluation per trial step, plus the first
    trials = []
    from torch_sla import _line_search

    def spy(evaluate, *args, **kwargs):
        def wrapped(lam):
            trials.append(lam)
            return evaluate(lam)
        return _line_search.bisection_line_search(wrapped, *args, **kwargs)

    # the submodule, which the package attribute of the same name (the function) hides
    monkeypatch.setattr(sys.modules["torch_sla.nonlinear_solve"], "bisection_line_search", spy)
    calls.clear()
    nonlinear_solve(counted, u0, c, jacobian_fn=jacobian, line_search="bisection",
                    tol=1e-10, linear_solver="scipy", linear_method="lu")
    assert len(calls) == forward_calls == len(trials) + 1


def test_functional_nonlinear_solve_not_finite_warns():
    def residual(u):
        return torch.where(u > 1.0, torch.full_like(u, math.nan), u - 2.0)

    def jacobian(u):
        i = torch.arange(3)
        return torch.ones(3), i, i, (3, 3)

    with pytest.warns(UserWarning, match="directional derivative is not finite"):
        u = nonlinear_solve(residual, torch.zeros(3), jacobian_fn=jacobian, line_search="bisection",
                            linear_solver="scipy", linear_method="lu")
    assert torch.equal(u, torch.zeros(3))
