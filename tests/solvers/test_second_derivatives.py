"""Second derivatives through ``solve``: the gradients differentiated again
(``create_graph=True``, Hessian-vector products).

The PyTorch and PyAMG backends solve the adjoint system of the backward pass
with the same autograd Function, so the gradients are differentiable again by
the adjoint method: ``torch.autograd.gradgradcheck`` compares the second
derivatives with finite differences of the gradients, for every method of the
PyTorch backend with no, a named and a callable preconditioner, and a
Hessian-vector product is compared with central differences. At a stationary
point of the loss (``dL/dx = 0``, or a zero column of an ``[n, K]`` right-hand
side) the Hessian-vector products and third derivatives are compared with a
dense solve, and ``gradgradcheck`` checks the derivatives with respect to a
zero cotangent. The SciPy backend solves outside the graph: differentiating its
gradients raises, through ``torch.autograd.grad`` (also with
``allow_unused=True``, and when the loss reaches the values by another path
too) as well as ``.backward()``.
"""

import warnings

import pytest
import torch
from torch.autograd import gradgradcheck

from torch_sla import SparseTensor, solve
from torch_sla.backends import is_pyamg_available, is_scipy_available

N = 6
TIGHT = dict(rtol=1e-13, atol=0.0, maxiter=500)

needs_pyamg = pytest.mark.skipif(not is_pyamg_available(), reason="pyamg not installed")
needs_scipy = pytest.mark.skipif(not is_scipy_available(), reason="scipy not installed")


def _pattern(n=N):
    """Tridiagonal pattern: the diagonal, then the upper, then the lower band."""
    i = torch.arange(n)
    return torch.cat([i, i[:-1], i[1:]]), torch.cat([i, i[1:], i[:-1]])


def _inputs(symmetric, dtype=torch.float64, n=N, seed=0, columns=1):
    """Diagonally dominant tridiagonal values and a right-hand side (``[n]``,
    or ``[n, columns]``). Symmetric (Hermitian) matrices are given by their
    diagonal and upper band, so that a perturbation of the inputs keeps them
    so."""
    g = torch.Generator().manual_seed(seed)
    real = torch.empty(0, dtype=dtype).real.dtype

    def rnd(m, scale=1.0):
        t = scale * torch.rand(m, generator=g, dtype=real)
        if dtype.is_complex:
            t = t + 1j * scale * torch.rand(m, generator=g, dtype=real)
        return t.to(dtype)

    d = (4.0 + torch.rand(n, generator=g, dtype=real)).to(dtype if not symmetric else real)
    upper = rnd(n - 1, 0.5) - 1.0
    b = rnd(n * columns) + 0.5
    if columns > 1:
        b = b.reshape(n, columns)
    if symmetric:
        return (d, upper, b)
    return (d.to(dtype), upper, rnd(n - 1, 0.5) - 1.0, b)


def _values(symmetric, *parts):
    if symmetric:
        d, upper = parts
        return torch.cat([d.to(upper.dtype), upper, upper.conj()])
    return torch.cat(parts)


def _jacobi_like(symmetric, inputs):
    """A fixed positive diagonal map r -> r / w (w: the diagonal of the
    unperturbed matrix, times 1.3): not the Jacobi preconditioner of the
    perturbed matrices, so it differs from the named one."""
    w = 1.3 * inputs[0].detach().real.to(inputs[-1].dtype)
    return lambda r: r / w


METHODS = [("cg", True), ("minres", True), ("bicgstab", False), ("gmres", False)]


@pytest.mark.parametrize("method,symmetric", METHODS)
@pytest.mark.parametrize("preconditioner", [None, "jacobi", "callable"])
def test_second_derivatives_pytorch_backend(method, symmetric, preconditioner):
    inputs = _inputs(symmetric)
    pc = _jacobi_like(symmetric, inputs) if preconditioner == "callable" else preconditioner
    row, col = _pattern()

    def f(*args):
        *parts, b = args
        A = SparseTensor(_values(symmetric, *parts), row, col, (N, N))
        return solve(A, b, backend="pytorch", method=method, preconditioner=pc, **TIGHT)

    args = tuple(t.clone().requires_grad_(True) for t in inputs)
    assert gradgradcheck(f, args, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("method,symmetric", [("cg", True), ("gmres", False)])
def test_second_derivatives_complex(method, symmetric):
    """Complex values (Wirtinger derivatives): Hermitian for CG, general for
    GMRES, with a callable map."""
    inputs = _inputs(symmetric, dtype=torch.complex128)
    pc = _jacobi_like(symmetric, inputs)
    row, col = _pattern()

    def f(*args):
        *parts, b = args
        A = SparseTensor(_values(symmetric, *parts), row, col, (N, N))
        return solve(A, b, backend="pytorch", method=method, preconditioner=pc, **TIGHT)

    args = tuple(t.clone().requires_grad_(True) for t in inputs)
    assert gradgradcheck(f, args, atol=1e-6, rtol=1e-4)


def _hvp_against_central_differences(n, symmetric, **kwargs):
    """The second derivative of L = |x|^2 / 2 along (dv, db) by autograd and by
    central differences of the gradients: the relative errors (values, b)."""
    g = torch.Generator().manual_seed(1)
    i = torch.arange(n)
    row, col = torch.cat([i, i[:-1], i[1:]]), torch.cat([i, i[1:], i[:-1]])
    lower = -1.0 if symmetric else -0.5
    v0 = torch.cat([4.0 + 0.1 * i, -torch.ones(n - 1), torch.full((n - 1,), lower)]).double()
    b0 = torch.randn(n, generator=g, dtype=torch.float64)
    dv = torch.randn(v0.shape, generator=g, dtype=torch.float64)
    db = torch.randn(n, generator=g, dtype=torch.float64)

    def grads(v, b, create_graph):
        x = solve(SparseTensor(v, row, col, (n, n)), b, **kwargs)
        return torch.autograd.grad(0.5 * (x ** 2).sum(), (v, b), create_graph=create_graph)

    v, b = v0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    g_v, g_b = grads(v, b, True)
    h_v, h_b = torch.autograd.grad((g_v * dv).sum() + (g_b * db).sum(), (v, b))
    h = 1e-5
    plus = grads((v0 + h * dv).requires_grad_(True), (b0 + h * db).requires_grad_(True), False)
    minus = grads((v0 - h * dv).requires_grad_(True), (b0 - h * db).requires_grad_(True), False)
    f_v, f_b = ((p - m) / (2 * h) for p, m in zip(plus, minus))
    return ((h_v - f_v).norm() / f_v.norm()).item(), ((h_b - f_b).norm() / f_b.norm()).item()


@pytest.mark.parametrize("method,symmetric", METHODS)
def test_hessian_vector_product_with_a_callable(method, symmetric):
    """30 unknowns, the identity as a callable preconditioner: the
    Hessian-vector product of |x|^2 / 2 matches central differences (it was
    18-56 % off for BiCGStab, GMRES and MINRES, and CG raised an internal
    error)."""
    err_v, err_b = _hvp_against_central_differences(
        30, symmetric, backend="pytorch", method=method, preconditioner=lambda r: r,
        rtol=1e-12, atol=0.0, maxiter=2000)
    assert err_v < 1e-6 and err_b < 1e-6, (err_v, err_b)


@needs_pyamg
@pytest.mark.parametrize("symmetric", [True, False])
def test_hessian_vector_product_pyamg(symmetric):
    """PyAMG: right with respect to b before, 30-60 % off with respect to the
    values (the adjoint cycles were differentiated, not their matrix)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")        # torch.sparse beta warnings of the cycle
        err_v, err_b = _hvp_against_central_differences(
            30, symmetric, backend="pyamg", atol=1e-12, maxiter=500)
    assert err_v < 1e-6 and err_b < 1e-6, (err_v, err_b)


@needs_pyamg
def test_second_derivatives_pyamg():
    from torch_sla.solver_cache import SOLVER_CACHE
    inputs = _inputs(True, n=12)
    row, col = _pattern(12)

    def f(d, upper, b):
        # A fresh hierarchy for every evaluation: the cache key samples the
        # values, and perturbations of single entries can share one.
        SOLVER_CACHE.clear()
        A = SparseTensor(_values(True, d, upper), row, col, (12, 12))
        return solve(A, b, backend="pyamg", atol=1e-13, maxiter=500)

    args = tuple(t.clone().requires_grad_(True) for t in inputs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # nondet_tol: two identical PyAMG solves can differ in the last bits on
        # some platforms (up to 1e-14 seen on Linux x86_64, first derivatives
        # and plain solves included), which the check of reentrancy would flag
        assert gradgradcheck(f, args, atol=1e-6, rtol=1e-4, nondet_tol=1e-12)


def test_first_derivatives_unchanged_by_create_graph():
    """create_graph=True gives the gradients of a plain backward pass."""
    inputs = _inputs(False)
    row, col = _pattern()
    pc = _jacobi_like(False, inputs)
    out = []
    for create_graph in (False, True):
        args = [t.clone().requires_grad_(True) for t in inputs]
        x = solve(SparseTensor(_values(False, *args[:-1]), row, col, (N, N)), args[-1],
                  backend="pytorch", method="bicgstab", preconditioner=pc, **TIGHT)
        out.append(torch.autograd.grad((x ** 3).sum(), args, create_graph=create_graph))
    for a, b in zip(*out):
        torch.testing.assert_close(a, b.detach(), rtol=1e-12, atol=1e-14)


# The solvers with second derivatives: every method of the PyTorch backend, and
# PyAMG with a symmetric and a general matrix (Ruge-Stuben for real matrices,
# smoothed aggregation for complex ones).
SECOND_ORDER = [pytest.param(dict(backend="pytorch", method=m, **TIGHT), s, id=m)
                for m, s in METHODS] + [
    pytest.param(dict(backend="pyamg", atol=1e-13, maxiter=500), s,
                 marks=[needs_pyamg, pytest.mark.filterwarnings("ignore")],
                 id="pyamg-" + ("symmetric" if s else "general")) for s in (True, False)]


def _solver(kwargs, symmetric, inputs, dtype):
    """``solve`` with ``kwargs``. Complex systems of the PyTorch backend take a
    callable map, as in ``test_second_derivatives_complex``; complex PyAMG uses
    smoothed aggregation (Ruge-Stuben is real only), and PyAMG builds a fresh
    hierarchy for every solve, as in ``test_second_derivatives_pyamg``."""
    if kwargs["backend"] == "pytorch" and dtype.is_complex:
        kwargs = dict(kwargs, preconditioner=_jacobi_like(symmetric, inputs))
    elif kwargs["backend"] == "pyamg" and dtype.is_complex:
        kwargs = dict(kwargs, method="smoothed_aggregation")

    def run(A, b):
        if kwargs["backend"] == "pyamg":
            from torch_sla.solver_cache import SOLVER_CACHE
            SOLVER_CACHE.clear()
        return solve(A, b, **kwargs)
    return run


def _dot(a, b):
    """``Re(a^H b)``."""
    return (a.conj() * b).real.sum()


def _derivatives_at_a_stationary_point(kwargs, symmetric, dtype, columns, n=12):
    """``L = |x - x*|^2 / 2`` at ``x = x*`` (``x*`` held constant), so
    ``dL/dx = 0``: the first derivatives, the Hessian-vector product along
    random directions ``u`` of all inputs and the third derivative
    ``T(u, u, .)``, by autograd through ``solve`` and through
    ``torch.linalg.solve`` on the dense matrix. With two columns the first is
    stationary and the second enters linearly, ``L = |x_0 - x_0*|^2 / 2 +
    Re(w^H x_1)``."""
    inputs = _inputs(symmetric, dtype, n=n, columns=columns)
    row, col = _pattern(n)
    g = torch.Generator().manual_seed(2)
    real = torch.empty(0, dtype=dtype).real.dtype

    def randn_like(t):
        r = torch.randn(t.shape, generator=g, dtype=real)
        if t.is_complex():
            r = (r + 1j * torch.randn(t.shape, generator=g, dtype=real)).to(t.dtype)
        return r

    u = [randn_like(t) for t in inputs]
    w = randn_like(inputs[-1])
    sparse_solve = _solver(kwargs, symmetric, inputs, dtype)
    out = []
    for dense in (False, True):
        args = [t.clone().requires_grad_(True) for t in inputs]
        v = _values(symmetric, *args[:-1])
        if dense:
            A = torch.zeros(n, n, dtype=v.dtype).index_put((row, col), v, accumulate=True)
            x = torch.linalg.solve(A, args[-1])
        else:
            x = sparse_solve(SparseTensor(v, row, col, (n, n)), args[-1])
        x0 = x if columns == 1 else x[:, 0]
        loss = 0.5 * _dot(x0 - x0.detach(), x0 - x0.detach())
        if columns > 1:
            loss = loss + _dot(w[:, 1], x[:, 1])
        first = torch.autograd.grad(loss, args, create_graph=True)
        hvp = torch.autograd.grad(sum(_dot(a, b) for a, b in zip(first, u)), args,
                                  create_graph=True)
        third = torch.autograd.grad(sum(_dot(a, b) for a, b in zip(hvp, u)), args)
        out.append(([t.detach() for t in first], [t.detach() for t in hvp], third))
    return out


def _relative_errors(got, expected):
    """Norm-wise relative errors per input, and per column for ``[n, K]``."""
    errors = []
    for a, b in zip(got, expected):
        pairs = [(a, b)] if a.dim() == 1 else [(a[:, k], b[:, k]) for k in range(a.shape[1])]
        errors += [((p - q).norm() / q.norm()).item() for p, q in pairs]
    return errors


@pytest.mark.parametrize("columns", [1, 2], ids=["n", "n-by-2"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128], ids=["real", "complex"])
@pytest.mark.parametrize("kwargs,symmetric", SECOND_ORDER)
def test_derivatives_at_a_stationary_point(kwargs, symmetric, dtype, columns):
    """``dL/dx = 0``, where a second-order optimiser converges: the Hessian of
    a least-squares loss at its minimum is the Gauss-Newton term ``J^H J``. The
    adjoint is exactly zero there, and the Hessian-vector product and the third
    derivative match a dense solve. They were zero and NaN (the adjoint's
    right-hand side was scaled by its norm inside the graph), and with two
    columns those through the zero column were."""
    (first, hvp, third), (_, hvp_dense, third_dense) = _derivatives_at_a_stationary_point(
        kwargs, symmetric, dtype, columns)
    adjoint = first[-1] if columns == 1 else first[-1][:, 0]
    assert torch.equal(adjoint, torch.zeros_like(adjoint))
    if columns == 1:
        assert all(torch.equal(t, torch.zeros_like(t)) for t in first)
    errors = _relative_errors(hvp, hvp_dense) + _relative_errors(third, third_dense)
    assert all(e < 1e-8 for e in errors), errors        # not max(): NaN compares False


@pytest.mark.parametrize("columns", [1, 2], ids=["n", "n-by-2"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128], ids=["real", "complex"])
@pytest.mark.parametrize("kwargs,symmetric", SECOND_ORDER)
def test_gradgradcheck_at_a_stationary_point(kwargs, symmetric, dtype, columns):
    """``gradgradcheck`` with a zero cotangent of ``x`` (its first column, for
    two columns): the derivatives with respect to the cotangent, those of the
    adjoint solve, are checked at zero, where they were zero."""
    n = 12 if kwargs["backend"] == "pyamg" else N
    inputs = _inputs(symmetric, dtype, n=n, columns=columns)
    row, col = _pattern(n)
    sparse_solve = _solver(kwargs, symmetric, inputs, dtype)

    def f(*args):
        *parts, b = args
        return sparse_solve(SparseTensor(_values(symmetric, *parts), row, col, (n, n)), b)

    cotangent = torch.zeros_like(inputs[-1])
    if columns > 1:
        cotangent[:, 1] = torch.linspace(-1.0, 1.0, n, dtype=torch.float64)
    args = tuple(t.clone().requires_grad_(True) for t in inputs)
    # nondet_tol: PyAMG, see test_second_derivatives_pyamg
    assert gradgradcheck(f, args, grad_outputs=(cotangent.requires_grad_(True),),
                         atol=1e-6, rtol=1e-4,
                         nondet_tol=1e-12 if kwargs["backend"] == "pyamg" else 0.0)


SCIPY_METHODS = ["lu", "umfpack", "cg", "bicgstab", "gmres", "lgmres", "minres", "qmr"]


def _scipy_gradients(method, extra_path=False):
    d, upper, b = (t.clone().requires_grad_(True) for t in _inputs(True))
    row, col = _pattern()
    kwargs = {} if method in ("lu", "umfpack") else dict(atol=1e-12, maxiter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")        # UMFPACK missing: SuperLU instead
        x = solve(SparseTensor(_values(True, d, upper), row, col, (N, N)), b,
                  backend="scipy", method=method, **kwargs)
    loss = 0.5 * (x ** 2).sum() + ((d ** 3).sum() if extra_path else 0.0)
    g_d, g_u, g_b = torch.autograd.grad(loss, (d, upper, b), create_graph=True)
    return (d, upper, b), (g_d, g_u, g_b)


@needs_scipy
@pytest.mark.parametrize("method", SCIPY_METHODS)
def test_scipy_backend_refuses_second_derivatives(method):
    match = "differentiated once only"
    inputs, (g_d, g_u, g_b) = _scipy_gradients(method)
    with pytest.raises(RuntimeError, match=match):
        torch.autograd.grad(g_b.sum(), inputs[2])
    inputs, (g_d, g_u, g_b) = _scipy_gradients(method)
    with pytest.raises(RuntimeError, match=match):
        torch.autograd.grad((g_d * g_d).sum(), inputs, allow_unused=True)
    inputs, (g_d, g_u, g_b) = _scipy_gradients(method)
    with pytest.raises(RuntimeError, match=match):
        (g_u.sum() + g_b.sum()).backward()
    # the loss reaches the values by another path as well: not a partial result
    inputs, (g_d, g_u, g_b) = _scipy_gradients(method, extra_path=True)
    with pytest.raises(RuntimeError, match=match):
        torch.autograd.grad(g_d.sum(), inputs[0])


@needs_scipy
def test_scipy_backend_first_derivatives_with_create_graph():
    """create_graph=True alone still works (and differentiating with respect to
    a tensor that does not reach the solve does not raise)."""
    _, plain = _scipy_gradients("lu")
    inputs, graph = _scipy_gradients("lu")
    for a, b in zip(plain, graph):
        torch.testing.assert_close(a.detach(), b.detach(), rtol=0, atol=0)
    theta = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    (d_theta,) = torch.autograd.grad((graph[0] * theta).sum(), theta)
    torch.testing.assert_close(d_theta, graph[0].detach().sum())
