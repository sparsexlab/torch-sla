"""Second derivatives through ``solve``: the gradients differentiated again
(``create_graph=True``, Hessian-vector products).

The PyTorch and PyAMG backends solve the adjoint system of the backward pass
with the same autograd Function, so the gradients are differentiable again by
the adjoint method: ``torch.autograd.gradgradcheck`` compares the second
derivatives with finite differences of the gradients, for every method of the
PyTorch backend with no, a named and a callable preconditioner, and a
Hessian-vector product is compared with central differences. The SciPy
backend solves outside the graph: differentiating its gradients raises, through
``torch.autograd.grad`` (also with ``allow_unused=True``, and when the loss
reaches the values by another path too) as well as ``.backward()``.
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


def _inputs(symmetric, dtype=torch.float64, n=N, seed=0):
    """Diagonally dominant tridiagonal values and a right-hand side. Symmetric
    (Hermitian) matrices are given by their diagonal and upper band, so that a
    perturbation of the inputs keeps them so."""
    g = torch.Generator().manual_seed(seed)
    real = torch.empty(0, dtype=dtype).real.dtype

    def rnd(m, scale=1.0):
        t = scale * torch.rand(m, generator=g, dtype=real)
        if dtype.is_complex:
            t = t + 1j * scale * torch.rand(m, generator=g, dtype=real)
        return t.to(dtype)

    d = (4.0 + torch.rand(n, generator=g, dtype=real)).to(dtype if not symmetric else real)
    upper = rnd(n - 1, 0.5) - 1.0
    b = rnd(n) + 0.5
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
