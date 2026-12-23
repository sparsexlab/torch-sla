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

from torch_sla import (
    SparseTensor,
    galerkin_product,
    nonlinear_solve,
    solve,
    spsolve,
    spsolve_batch_same_layout,
    vi_solve,
)
from torch_sla.backends import (
    is_amgx_available,
    is_cudss_available,
    is_pardiso_available,
    is_pyamg_available,
    is_scipy_available,
    is_strumpack_available,
)
from torch_sla.linear_solve import SparseLinearSolveAmgX, SparseLinearSolveStrumpack
from torch_sla.sparse_tensor.autograd import SparseSolveFunction

N = 6
TIGHT = dict(rtol=1e-13, atol=0.0, maxiter=500)

needs_pyamg = pytest.mark.skipif(not is_pyamg_available(), reason="pyamg not installed")
needs_scipy = pytest.mark.skipif(not is_scipy_available(), reason="scipy not installed")
needs_pardiso = pytest.mark.skipif(not is_pardiso_available(), reason="MKL PARDISO not installed")
needs_strumpack = pytest.mark.skipif(
    not is_strumpack_available(), reason="torch-strumpack not installed"
)
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
needs_cudss = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_cudss_available()),
    reason="CUDA + cuDSS not available",
)
needs_amgx = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_amgx_available()),
    reason="CUDA + AmgX not available",
)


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


# =====================================================================
# Shared refusal checker: all four differentiation routes + 1st derivs
# =====================================================================

def _scalar_objective(grads):
    """Real scalar combining every gradient tensor so complex and real work alike."""
    return sum((g.real.sum() + (g.imag.sum() if g.is_complex() else 0.0)) for g in grads)


# Real cuDSS solves exhibit run-to-run variation between identical calls:
# measured over 250 repeats on A100 and RTX 3090 with cuDSS 0.8.0.10 across
# float32/float64/complex64/complex128, the max scale-normalized difference is
# below 1 ULP at N=6 (0.05-0.94 ULP) and up to 12.3 ULP at N=64 (9.8-12.3 ULP).
# Use a tight ULP-scaled tolerance of 64 ULP (rtol = 64 * eps, atol = 64 * eps
# * max(|a|), ~1.4e-14 in float64 — ~5x headroom above the worst N=64
# measurement) for every test whose call graph can reach real cuDSS, while
# keeping bitwise equality (rtol=0, atol=0) for every deterministic backend.
_CUDSS_ULP_TOL = 64


def _assert_refuses_all_routes(make_run, match, check_bitwise=True, ulp_tol=None):
    """Verify that ``make_run(create_graph, extra_path) -> (inputs, grads)``:
    1. raises RuntimeError(match) through ``torch.autograd.grad``,
    2. raises RuntimeError(match) through ``torch.autograd.grad(..., allow_unused=True)``,
    3. raises RuntimeError(match) through ``.backward()``,
    4. raises RuntimeError(match) when an extra differentiable path also reaches
       the inputs (never silently drops the op's contribution),
    5. still computes first derivatives matching ``create_graph=False`` bitwise
       (or within ``ulp_tol * eps`` relative to tensor scale when ``ulp_tol``
       is given for non-deterministic GPU kernels such as real cuDSS),
       and allows differentiating with respect to an unrelated tensor ``theta``.
    """
    # Route 1: torch.autograd.grad
    inputs, grads = make_run(True, False)
    with pytest.raises(RuntimeError, match=match):
        torch.autograd.grad(_scalar_objective(grads), inputs)

    # Route 2: allow_unused=True
    inputs, grads = make_run(True, False)
    with pytest.raises(RuntimeError, match=match):
        torch.autograd.grad(_scalar_objective(grads), inputs, allow_unused=True)

    # Route 3: .backward()
    inputs, grads = make_run(True, False)
    with pytest.raises(RuntimeError, match=match):
        _scalar_objective(grads).backward()

    # Route 4: extra differentiable path to inputs[0]
    inputs, grads = make_run(True, True)
    with pytest.raises(RuntimeError, match=match):
        torch.autograd.grad(_scalar_objective(grads), inputs[0])

    # Route 5: create_graph=True first derivatives match create_graph=False
    _, plain = make_run(False, False)
    _, graph = make_run(True, False)
    for a, b in zip(plain, graph):
        if ulp_tol is not None:
            eps = torch.finfo(a.real.dtype).eps
            scale = float(a.detach().abs().max().item())
            torch.testing.assert_close(
                a.detach(), b.detach(),
                rtol=ulp_tol * eps,
                atol=ulp_tol * eps * scale,
            )
        elif check_bitwise:
            torch.testing.assert_close(a.detach(), b.detach(), rtol=0, atol=0)
        else:
            torch.testing.assert_close(a.detach(), b.detach(), rtol=1e-12, atol=1e-12)
    theta = torch.tensor(2.0, dtype=graph[0].real.dtype, device=graph[0].device,
                         requires_grad=True)
    (d_theta,) = torch.autograd.grad((graph[0].real * theta).sum(), theta)
    torch.testing.assert_close(d_theta, graph[0].detach().real.sum())


def _dense_ref_solve(val0, row, col, shape, b0, dv, db):
    v = val0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    A = torch.zeros(shape, dtype=v.dtype, device=v.device).index_put((row, col), v, accumulate=True)
    x = torch.linalg.solve(A, b)
    gv, gb = torch.autograd.grad(0.5 * _dot(x, x), (v, b), create_graph=True)
    return torch.autograd.grad(_dot(gv, dv) + _dot(gb, db), (v, b))


# =====================================================================
# Additional exact paths: PyTorch lsqr/lsmr, PARDISO, SparseFactorization
# =====================================================================

@pytest.mark.parametrize("method", ["lsqr", "lsmr"])
def test_second_derivatives_pytorch_lsqr_lsmr(method):
    inputs = _inputs(False)
    row, col = _pattern()

    def f(*args):
        *parts, b = args
        A = SparseTensor(_values(False, *parts), row, col, (N, N))
        return solve(A, b, backend="pytorch", method=method, **TIGHT)

    args = tuple(t.clone().requires_grad_(True) for t in inputs)
    assert gradgradcheck(f, args, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128], ids=["real", "complex"])
@pytest.mark.parametrize("adjoint", [False, True])
def test_sparse_factorization_stationary_point(dtype, adjoint):
    """``SparseFactorization`` (SciPy) gives exact 2nd and 3rd derivatives even
    at a stationary point (``dL/dx = 0``), real and complex, forward and adjoint."""
    inputs = _inputs(False, dtype=dtype, columns=2)
    row, col = _pattern()
    g = torch.Generator().manual_seed(11)
    real = torch.empty(0, dtype=dtype).real.dtype

    def randn_like(t):
        r = torch.randn(t.shape, generator=g, dtype=real)
        if t.is_complex():
            r = (r + 1j * torch.randn(t.shape, generator=g, dtype=real)).to(t.dtype)
        return r

    u = [randn_like(t) for t in inputs]
    out = []
    for dense in (False, True):
        args = [t.clone().requires_grad_(True) for t in inputs]
        v = _values(False, *args[:-1])
        if dense:
            A = torch.zeros((N, N), dtype=v.dtype).index_put((row, col), v, accumulate=True)
            if adjoint:
                A = A.mH
            x = torch.linalg.solve(A, args[-1])
        else:
            x = SparseTensor(v, row, col, (N, N)).factorize("general", backend="scipy").solve(
                args[-1], adjoint=adjoint)
        loss = 0.5 * _dot(x - x.detach(), x - x.detach())
        first = torch.autograd.grad(loss, args, create_graph=True)
        hvp = torch.autograd.grad(sum(_dot(a, b) for a, b in zip(first, u)), args,
                                  create_graph=True)
        third = torch.autograd.grad(sum(_dot(a, b) for a, b in zip(hvp, u)), args)
        out.append((hvp, third))
    errs = _relative_errors(out[0][0], out[1][0]) + _relative_errors(out[0][1], out[1][1])
    assert all(e < 1e-10 for e in errs), errs


@needs_pardiso
@pytest.mark.parametrize("via_factorize", [False, True], ids=["spsolve", "factorize"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128], ids=["real", "complex"])
def test_second_derivatives_pardiso(via_factorize, dtype):
    """PARDISO (``spsolve(..., backend='pardiso')`` and ``SparseFactorization``)
    routes through ``_FactorizationSolve`` and gives exact second derivatives."""
    inputs = _inputs(True, dtype=dtype)
    row, col = _pattern()

    def f(d, upper, b):
        A = SparseTensor(_values(True, d, upper), row, col, (N, N))
        if via_factorize:
            return A.factorize("auto", backend="pardiso").solve(b)
        return solve(A, b, backend="pardiso")

    args = tuple(t.clone().requires_grad_(True) for t in inputs)
    assert gradgradcheck(f, args, atol=1e-6, rtol=1e-4)


# =====================================================================
# Refused linear-solve backends: cuDSS, AmgX, STRUMPACK, SparseSolveFunction
# =====================================================================

@pytest.fixture
def fake_cudss(monkeypatch):
    """Install the host stand-in cuDSS binding from test_cudss_factor_reuse."""
    from tests.backends.test_cudss_factor_reuse import FakeCudss
    from torch_sla.backends import nvmath_backend
    from torch_sla.backends.cudss_cache import CUDSS_CACHE

    binding = FakeCudss()
    monkeypatch.setattr(nvmath_backend, "_cudss", (binding, binding.mtype_map()))
    monkeypatch.setattr(nvmath_backend, "_csr_takes_offset_type", None)
    monkeypatch.setattr(nvmath_backend, "_ALLOW_HOST_TENSORS", True)
    saved = (CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans, CUDSS_CACHE.max_bytes)
    CUDSS_CACHE.clear()
    CUDSS_CACHE.enabled = True
    CUDSS_CACHE.set_limits(max_plans=8)
    CUDSS_CACHE.max_bytes = None
    yield binding
    CUDSS_CACHE.clear()
    CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans = saved[0], saved[1]
    CUDSS_CACHE.max_bytes = saved[2]


@needs_scipy
@pytest.mark.parametrize(
    "method,matrix_type,dtype",
    [
        ("lu", None, torch.float64),
        ("cholesky", None, torch.float64),
        ("ldlt", None, torch.float64),
        ("auto", "hpd", torch.complex128),
        ("auto", "hermitian", torch.complex128),
    ],
    ids=["lu", "cholesky", "ldlt", "generic-hpd", "generic-hermitian"],
)
def test_cudss_refuses_second_derivatives_standin(fake_cudss, method, matrix_type, dtype):
    """All four cuDSS autograd Functions refuse second derivatives across all routes."""
    row, col = _pattern()
    base = _inputs(True, dtype=dtype)

    def run(create_graph, extra_path):
        d, upper, b = (t.clone().requires_grad_(True) for t in base)
        v = _values(True, d, upper)
        x = spsolve(v, row, col, (N, N), b, backend="cudss", method=method,
                    matrix_type=matrix_type)
        loss = 0.5 * _dot(x, x) + ((d ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (d, upper, b), create_graph=create_graph)
        return (d, upper, b), grads

    _assert_refuses_all_routes(run, r"backend='cudss'.*differentiated once only")


@needs_scipy
def test_amgx_refuses_second_derivatives_mocked(monkeypatch):
    """``SparseLinearSolveAmgX`` refuses second derivatives across all routes."""
    from torch_sla.backends import amgx_backend
    from torch_sla.backends.scipy_backend import scipy_solve

    monkeypatch.setattr(
        amgx_backend,
        "amgx_solve",
        lambda val, r, c, sh, b, **kw: scipy_solve(val, r, c, sh, b, method="lu"),
    )
    row, col = _pattern()
    base = _inputs(True)

    def run(create_graph, extra_path):
        d, upper, b = (t.clone().requires_grad_(True) for t in base)
        v = _values(True, d, upper)
        x = SparseLinearSolveAmgX.apply(v, row, col, (N, N), b, 1e-12, 500, "pbicgstab", "amg")
        loss = 0.5 * (x ** 2).sum() + ((d ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (d, upper, b), create_graph=create_graph)
        return (d, upper, b), grads

    _assert_refuses_all_routes(run, r"backend='amgx'.*differentiated once only")


@needs_scipy
def test_strumpack_refuses_second_derivatives_mocked(monkeypatch):
    """``SparseLinearSolveStrumpack`` refuses second derivatives across all routes."""
    from torch_sla.backends import strumpack_backend
    from torch_sla.backends.scipy_backend import scipy_solve

    monkeypatch.setattr(strumpack_backend, "_coo_to_csr", lambda val, r, c, sh: (val, r, c))
    monkeypatch.setattr(
        strumpack_backend, "factor", lambda val, r, c, n: (val.detach().clone(), r, c, (n, n))
    )
    monkeypatch.setattr(
        strumpack_backend,
        "solve",
        lambda fac, b: scipy_solve(fac[0], fac[1], fac[2], fac[3], b, method="lu"),
    )
    row, col = _pattern()
    base = _inputs(True)

    def run(create_graph, extra_path):
        d, upper, b = (t.clone().requires_grad_(True) for t in base)
        v = _values(True, d, upper)
        x = SparseLinearSolveStrumpack.apply(v, row, col, (N, N), b)
        loss = 0.5 * (x ** 2).sum() + ((d ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (d, upper, b), create_graph=create_graph)
        return (d, upper, b), grads

    _assert_refuses_all_routes(run, r"backend='strumpack'.*differentiated once only")


@needs_strumpack
def test_strumpack_refuses_second_derivatives_real():
    """Real STRUMPACK backend refuses second derivatives across all routes."""
    row, col = _pattern()
    base = _inputs(True)

    def run(create_graph, extra_path):
        d, upper, b = (t.clone().requires_grad_(True) for t in base)
        v = _values(True, d, upper)
        x = spsolve(v, row, col, (N, N), b, backend="strumpack")
        loss = 0.5 * (x ** 2).sum() + ((d ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (d, upper, b), create_graph=create_graph)
        return (d, upper, b), grads

    _assert_refuses_all_routes(run, r"backend='strumpack'.*differentiated once only")


@needs_scipy
def test_sparse_solve_function_refuses_second_derivatives():
    """Legacy ``SparseSolveFunction`` refuses second derivatives across all routes."""
    row, col = _pattern()
    base = _inputs(True)

    def run(create_graph, extra_path):
        d, upper, b = (t.clone().requires_grad_(True) for t in base)
        v = _values(True, d, upper)
        x = SparseSolveFunction.apply(v, row, col, (N, N), b, "lu", 1e-12, 500)
        loss = 0.5 * (x ** 2).sum() + ((d ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (d, upper, b), create_graph=create_graph)
        return (d, upper, b), grads

    _assert_refuses_all_routes(run, r"SparseSolveFunction.*differentiated once only")


# =====================================================================
# Batch solve: BatchSparseLinearSolveSameLayout
#   - PyTorch iterative methods: exact second derivatives
#   - cuDSS / STRUMPACK methods: refused cleanly across all routes
# =====================================================================

@pytest.mark.parametrize("method", ["cg", "bicgstab", "gmres", "minres", "lsqr", "lsmr"])
@pytest.mark.parametrize("loss_kind", ["linear", "quad", "stationary"])
def test_batch_same_layout_pytorch_second_derivatives(method, loss_kind):
    """PyTorch iterative methods in ``spsolve_batch_same_layout`` compute exact
    second derivatives (including at stationary points) while keeping first
    derivatives bitwise identical to ``create_graph=False``."""
    symmetric = method in ("cg", "minres")
    row, col = _pattern()
    base = _inputs(symmetric)
    v0 = _values(symmetric, *base[:-1])
    b0 = base[-1]
    vb0 = torch.stack([v0, v0 * 1.15])
    bb0 = torch.stack([b0, b0 * 0.8])

    g = torch.Generator().manual_seed(31)
    w = torch.randn(bb0.shape, generator=g, dtype=torch.float64)
    dv = torch.randn(vb0.shape, generator=g, dtype=torch.float64)
    db = torch.randn(bb0.shape, generator=g, dtype=torch.float64)

    def dense_hvp():
        vb = vb0.clone().requires_grad_(True)
        bb = bb0.clone().requires_grad_(True)
        xs = []
        for k in range(2):
            A = torch.zeros((N, N), dtype=torch.float64).index_put(
                (row, col), vb[k], accumulate=True)
            xs.append(torch.linalg.solve(A, bb[k]))
        x = torch.stack(xs, dim=0)
        if loss_kind == "linear":
            loss = (w * x).sum()
        elif loss_kind == "quad":
            loss = 0.5 * (x ** 2).sum()
        else:
            loss = 0.5 * ((x - x.detach()) ** 2).sum()
        gv, gb = torch.autograd.grad(loss, (vb, bb), create_graph=True)
        return torch.autograd.grad((gv * dv).sum() + (gb * db).sum(), (vb, bb))

    hv_ref, hb_ref = dense_hvp()

    vb_p = vb0.clone().requires_grad_(True)
    bb_p = bb0.clone().requires_grad_(True)
    x_p = spsolve_batch_same_layout(
        vb_p, row, col, (N, N), bb_p, method=method, atol=1e-13, maxiter=500)
    if loss_kind == "linear":
        loss_p = (w * x_p).sum()
    elif loss_kind == "quad":
        loss_p = 0.5 * (x_p ** 2).sum()
    else:
        loss_p = 0.5 * ((x_p - x_p.detach()) ** 2).sum()
    gv_plain, gb_plain = torch.autograd.grad(loss_p, (vb_p, bb_p), create_graph=False)

    vb = vb0.clone().requires_grad_(True)
    bb = bb0.clone().requires_grad_(True)
    x = spsolve_batch_same_layout(
        vb, row, col, (N, N), bb, method=method, atol=1e-13, maxiter=500)
    if loss_kind == "linear":
        loss = (w * x).sum()
    elif loss_kind == "quad":
        loss = 0.5 * (x ** 2).sum()
    else:
        loss = 0.5 * ((x - x.detach()) ** 2).sum()
    gv, gb = torch.autograd.grad(loss, (vb, bb), create_graph=True)
    torch.testing.assert_close(gv.detach(), gv_plain, rtol=0, atol=0)
    torch.testing.assert_close(gb.detach(), gb_plain, rtol=0, atol=0)

    hv, hb = torch.autograd.grad((gv * dv).sum() + (gb * db).sum(), (vb, bb), create_graph=True)
    # Default rtol=1e-6 in pytorch_solve / batched_cg_same_pattern sets the
    # accuracy envelope for non-exact-termination Krylov methods.
    torch.testing.assert_close(hv, hv_ref, rtol=5e-5, atol=1e-6)
    torch.testing.assert_close(hb, hb_ref, rtol=5e-5, atol=1e-6)

    # Third derivatives also match dense reference
    if loss_kind == "quad":
        tv, tb = torch.autograd.grad((hv * dv).sum() + (hb * db).sum(), (vb, bb))
        vb_r = vb0.clone().requires_grad_(True)
        bb_r = bb0.clone().requires_grad_(True)
        x_r = torch.stack([
            torch.linalg.solve(
                torch.zeros((N, N), dtype=torch.float64).index_put(
                    (row, col), vb_r[k], accumulate=True),
                bb_r[k])
            for k in range(2)
        ])
        gv_r, gb_r = torch.autograd.grad(0.5 * (x_r ** 2).sum(), (vb_r, bb_r), create_graph=True)
        hv_r, hb_r = torch.autograd.grad(
            (gv_r * dv).sum() + (gb_r * db).sum(), (vb_r, bb_r), create_graph=True)
        tv_ref, tb_ref = torch.autograd.grad((hv_r * dv).sum() + (hb_r * db).sum(), (vb_r, bb_r))
        torch.testing.assert_close(tv, tv_ref, rtol=5e-5, atol=1e-6)
        torch.testing.assert_close(tb, tb_ref, rtol=5e-5, atol=1e-6)


@pytest.mark.parametrize("method", ["minres", "bicgstab", "gmres", "lsqr", "lsmr"])
def test_batch_same_layout_pytorch_complex_second_derivatives(method):
    symmetric = method == "minres"
    row, col = _pattern()
    base = _inputs(symmetric, dtype=torch.complex128)
    v0 = _values(symmetric, *base[:-1])
    b0 = base[-1]
    scale_v = 1.15 if symmetric else (1.1 + 0.15j)
    vb0 = torch.stack([v0, v0 * scale_v])
    bb0 = torch.stack([b0, b0 * (0.8 - 0.1j)])

    g = torch.Generator().manual_seed(37)
    dv = (torch.randn(vb0.shape, generator=g, dtype=torch.float64)
          + 1j * torch.randn(vb0.shape, generator=g, dtype=torch.float64))
    db = (torch.randn(bb0.shape, generator=g, dtype=torch.float64)
          + 1j * torch.randn(bb0.shape, generator=g, dtype=torch.float64))

    vb_r = vb0.clone().requires_grad_(True)
    bb_r = bb0.clone().requires_grad_(True)
    x_r = torch.stack([
        torch.linalg.solve(
            torch.zeros((N, N), dtype=torch.complex128).index_put(
                (row, col), vb_r[k], accumulate=True),
            bb_r[k])
        for k in range(2)
    ])
    gv_r, gb_r = torch.autograd.grad(0.5 * _dot(x_r, x_r), (vb_r, bb_r), create_graph=True)
    hv_ref, hb_ref = torch.autograd.grad(_dot(gv_r, dv) + _dot(gb_r, db), (vb_r, bb_r),
                                         create_graph=True)
    tv_ref, tb_ref = torch.autograd.grad(_dot(hv_ref, dv) + _dot(hb_ref, db), (vb_r, bb_r))

    vb_p = vb0.clone().requires_grad_(True)
    bb_p = bb0.clone().requires_grad_(True)
    x_p = spsolve_batch_same_layout(
        vb_p, row, col, (N, N), bb_p, method=method, atol=1e-13, maxiter=500)
    gv_plain, gb_plain = torch.autograd.grad(0.5 * _dot(x_p, x_p), (vb_p, bb_p), create_graph=False)

    vb = vb0.clone().requires_grad_(True)
    bb = bb0.clone().requires_grad_(True)
    x = spsolve_batch_same_layout(
        vb, row, col, (N, N), bb, method=method, atol=1e-13, maxiter=500)
    gv, gb = torch.autograd.grad(0.5 * _dot(x, x), (vb, bb), create_graph=True)
    torch.testing.assert_close(gv.detach(), gv_plain, rtol=0, atol=0)
    torch.testing.assert_close(gb.detach(), gb_plain, rtol=0, atol=0)
    hv, hb = torch.autograd.grad(_dot(gv, dv) + _dot(gb, db), (vb, bb), create_graph=True)
    tv, tb = torch.autograd.grad(_dot(hv, dv) + _dot(hb, db), (vb, bb))
    torch.testing.assert_close(hv, hv_ref, rtol=5e-5, atol=1e-6)
    torch.testing.assert_close(hb, hb_ref, rtol=5e-5, atol=1e-6)
    torch.testing.assert_close(tv, tv_ref, rtol=5e-5, atol=1e-6)
    torch.testing.assert_close(tb, tb_ref, rtol=5e-5, atol=1e-6)


def test_batch_same_layout_cg_complex_refuses_second_derivatives():
    """Complex ``spsolve_batch_same_layout(..., method='cg')`` keeps first
    derivatives bitwise identical to ``create_graph=False`` and refuses higher
    derivatives cleanly across all routes."""
    row, col = _pattern()
    base = _inputs(True, dtype=torch.complex128)
    v0 = _values(True, *base[:-1])
    b0 = base[-1]
    vb0 = torch.stack([v0, v0 * 1.1])
    bb0 = torch.stack([b0, b0 * 0.9])

    def run(create_graph, extra_path):
        vb = vb0.clone().requires_grad_(True)
        bb = bb0.clone().requires_grad_(True)
        x = spsolve_batch_same_layout(
            vb, row, col, (N, N), bb, method="cg", atol=1e-13, maxiter=500)
        loss = 0.5 * _dot(x, x) + ((vb.real ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (vb, bb), create_graph=create_graph)
        return (vb, bb), grads

    _assert_refuses_all_routes(
        run, r"spsolve_batch_same_layout \(method 'cg', complex\).*differentiated once only"
    )


@needs_scipy
@pytest.mark.parametrize("method", ["cudss_lu", "cudss_cholesky", "cudss_ldlt"])
def test_batch_same_layout_cudss_refuses_second_derivatives_standin(fake_cudss, method):
    row, col = _pattern()
    d0, u0, b0 = _inputs(True)
    v0 = _values(True, d0, u0)
    vb0 = torch.stack([v0, v0 * 1.15])
    bb0 = torch.stack([b0, b0 * 0.8])

    def run(create_graph, extra_path):
        vb = vb0.clone().requires_grad_(True)
        bb = bb0.clone().requires_grad_(True)
        x = spsolve_batch_same_layout(vb, row, col, (N, N), bb, method=method)
        loss = 0.5 * (x ** 2).sum() + ((vb ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (vb, bb), create_graph=create_graph)
        return (vb, bb), grads

    _assert_refuses_all_routes(
        run,
        r"spsolve_batch_same_layout.*differentiated once only.*SparseTensor\.solve_batch",
    )


@needs_scipy
def test_batch_same_layout_strumpack_refuses_second_derivatives_mocked(monkeypatch):
    from torch_sla.backends import strumpack_backend
    from torch_sla.backends.scipy_backend import scipy_solve

    monkeypatch.setattr(strumpack_backend, "_coo_to_csr", lambda val, r, c, sh: (val, r, c))
    monkeypatch.setattr(
        strumpack_backend, "factor", lambda val, r, c, n: (val.detach().clone(), r, c, (n, n))
    )
    monkeypatch.setattr(
        strumpack_backend,
        "solve",
        lambda fac, b: scipy_solve(fac[0], fac[1], fac[2], fac[3], b, method="lu"),
    )
    monkeypatch.setattr(
        strumpack_backend,
        "solve_transpose",
        lambda fac, b: scipy_solve(fac[0], fac[2], fac[1], fac[3], b, method="lu"),
    )
    row, col = _pattern()
    d0, u0, b0 = _inputs(True)
    v0 = _values(True, d0, u0)
    vb0 = torch.stack([v0, v0 * 1.15])
    bb0 = torch.stack([b0, b0 * 0.8])

    def run(create_graph, extra_path):
        vb = vb0.clone().requires_grad_(True)
        bb = bb0.clone().requires_grad_(True)
        x = spsolve_batch_same_layout(vb, row, col, (N, N), bb, method="strumpack")
        loss = 0.5 * (x ** 2).sum() + ((vb ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (vb, bb), create_graph=create_graph)
        return (vb, bb), grads

    _assert_refuses_all_routes(
        run,
        r"spsolve_batch_same_layout.*differentiated once only.*SparseTensor\.solve_batch",
    )


# =====================================================================
# Sparse-tensor ops: galerkin_product (refused), SparseTensor @ SparseTensor
#   - Real SparseTensor @ SparseTensor: exact 2nd and 3rd derivatives
#   - Complex SparseTensor @ SparseTensor: refused cleanly
# =====================================================================

@pytest.mark.parametrize("explicit_r", [False, True], ids=["PtAP", "RAP"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128], ids=["real", "complex"])
def test_galerkin_product_refuses_second_derivatives(explicit_r, dtype):
    """``galerkin_product`` refuses second derivatives through every route
    (replacing ``@once_differentiable``, which left ``autograd.grad`` gaps)."""
    row, col = _pattern()
    d0, u0, _ = _inputs(True, dtype=dtype)
    v0 = _values(True, d0, u0)
    p_row = torch.arange(N)
    p_col = torch.arange(N) // 2
    g = torch.Generator().manual_seed(3)
    p0 = torch.randn(N, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        p0 = (p0 + 1j * torch.randn(N, generator=g, dtype=torch.float64)).to(dtype)
    r0 = p0.conj().clone()

    def run(create_graph, extra_path):
        av = v0.clone().requires_grad_(True)
        pv = p0.clone().requires_grad_(True)
        A = SparseTensor(av, row, col, (N, N))
        P = SparseTensor(pv, p_row, p_col, (N, N // 2))
        if explicit_r:
            rv = r0.clone().requires_grad_(True)
            R = SparseTensor(rv, p_col, p_row, (N // 2, N))
            C = galerkin_product(A, P, R)
            inps = (av, pv, rv)
        else:
            C = galerkin_product(A, P)
            inps = (av, pv)
        loss = 0.5 * _dot(C.values, C.values) + (
            (av.real ** 3).sum() if extra_path else 0.0
        )
        grads = torch.autograd.grad(loss, inps, create_graph=create_graph)
        return inps, grads

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _assert_refuses_all_routes(run, r"galerkin_product.*differentiated once only")


def test_sparse_sparse_matmul_real_second_and_third_derivatives():
    """Real ``SparseTensor @ SparseTensor`` computes exact 2nd and 3rd
    derivatives across generic, rectangular+duplicate, ``nnz==1`` and empty
    products, keeping first derivatives bitwise identical."""
    # 1. Generic rectangular + duplicates in both A and B (gradgradcheck)
    ra = torch.tensor([0, 0, 1, 2, 2])
    ca = torch.tensor([0, 0, 1, 2, 0])
    va = torch.tensor([1.2, 0.7, -0.5, 2.1, 0.4], dtype=torch.float64, requires_grad=True)
    rb = torch.tensor([0, 1, 1, 2])
    cb = torch.tensor([0, 1, 1, 0])
    vb = torch.tensor([0.9, -1.3, 0.6, 1.5], dtype=torch.float64, requires_grad=True)
    assert gradgradcheck(
        lambda a, b: (SparseTensor(a, ra, ca, (3, 3)) @ SparseTensor(b, rb, cb, (3, 2))).values,
        (va, vb),
    )

    # 2. 2nd AND 3rd derivatives against dense reference on N x N @ N x (N//2)
    row, col = _pattern()
    d0, u0, l0, _ = _inputs(False)
    v0 = _values(False, d0, u0, l0)
    p_row = torch.arange(N)
    p_col = torch.arange(N) // 2
    p0 = torch.linspace(0.5, 1.5, N, dtype=torch.float64)
    g = torch.Generator().manual_seed(41)
    da = torch.randn(v0.shape, generator=g, dtype=torch.float64)
    db = torch.randn(p0.shape, generator=g, dtype=torch.float64)

    # Bitwise first-derivative equality between create_graph=False and True
    av_f, pv_f = v0.clone().requires_grad_(True), p0.clone().requires_grad_(True)
    C_f = SparseTensor(av_f, row, col, (N, N)) @ SparseTensor(pv_f, p_row, p_col, (N, N // 2))
    ga_f, gb_f = torch.autograd.grad((C_f.values ** 3).sum(), (av_f, pv_f), create_graph=False)

    av, pv = v0.clone().requires_grad_(True), p0.clone().requires_grad_(True)
    C = SparseTensor(av, row, col, (N, N)) @ SparseTensor(pv, p_row, p_col, (N, N // 2))
    ga, gb = torch.autograd.grad((C.values ** 3).sum(), (av, pv), create_graph=True)
    torch.testing.assert_close(ga.detach(), ga_f, rtol=0, atol=0)
    torch.testing.assert_close(gb.detach(), gb_f, rtol=0, atol=0)
    ha, hb = torch.autograd.grad((ga * da).sum() + (gb * db).sum(), (av, pv), create_graph=True)
    ta, tb = torch.autograd.grad((ha * da).sum() + (hb * db).sum(), (av, pv))

    av_r, pv_r = v0.clone().requires_grad_(True), p0.clone().requires_grad_(True)
    Ad = torch.zeros((N, N), dtype=torch.float64).index_put((row, col), av_r, accumulate=True)
    Pd = torch.zeros((N, N // 2), dtype=torch.float64).index_put((p_row, p_col), pv_r, accumulate=True)
    Cd = (Ad @ Pd)[C.row_indices, C.col_indices]
    ga_r, gb_r = torch.autograd.grad((Cd ** 3).sum(), (av_r, pv_r), create_graph=True)
    ha_r, hb_r = torch.autograd.grad((ga_r * da).sum() + (gb_r * db).sum(), (av_r, pv_r), create_graph=True)
    ta_r, tb_r = torch.autograd.grad((ha_r * da).sum() + (hb_r * db).sum(), (av_r, pv_r))
    torch.testing.assert_close(ha, ha_r, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(hb, hb_r, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ta, ta_r, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(tb, tb_r, rtol=1e-12, atol=1e-12)

    # 3. Empty product (disjoint patterns) and empty operand (nnz == 0)
    ra_e = torch.tensor([0])
    ca_e = torch.tensor([0])
    rb_e = torch.tensor([1])
    cb_e = torch.tensor([0])
    va_e = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    vb_e = torch.tensor([3.0], dtype=torch.float64, requires_grad=True)
    assert gradgradcheck(
        lambda a, b: (SparseTensor(a, ra_e, ca_e, (2, 2)) @ SparseTensor(b, rb_e, cb_e, (2, 2))).values.sum()
                     + (a ** 2).sum() + (b ** 2).sum(),
        (va_e, vb_e),
    )
    empty_idx = torch.empty(0, dtype=torch.long)
    va_0 = torch.empty(0, dtype=torch.float64, requires_grad=True)
    assert gradgradcheck(
        lambda a, b: (SparseTensor(a, empty_idx, empty_idx, (2, 2)) @ SparseTensor(b, rb_e, cb_e, (2, 2))).values.sum()
                     + (b ** 2).sum(),
        (va_0, vb_e),
    )


def test_sparse_sparse_matmul_complex_refuses_second_derivatives():
    """Complex ``SparseTensor @ SparseTensor`` refuses second derivatives
    across all routes while leaving constant-first-derivative linear losses
    unblocked."""
    row, col = _pattern()
    d0, u0, _ = _inputs(True, dtype=torch.complex128)
    v0 = _values(True, d0, u0)
    p_row = torch.arange(N)
    p_col = torch.arange(N) // 2
    p0 = torch.linspace(0.5, 1.5, N, dtype=torch.float64) + 0.3j * torch.linspace(-1.0, 1.0, N, dtype=torch.float64)

    def run(create_graph, extra_path):
        av = v0.clone().requires_grad_(True)
        pv = p0.clone().requires_grad_(True)
        C = SparseTensor(av, row, col, (N, N)) @ SparseTensor(pv, p_row, p_col, (N, N // 2))
        loss = 0.5 * _dot(C.values, C.values) + ((av.real ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (av, pv), create_graph=create_graph)
        return (av, pv), grads

    _assert_refuses_all_routes(
        run, r"SparseTensor @ SparseTensor \(complex\).*differentiated once only"
    )

    # Constant first derivative (A-only linear loss) does not fire a refusal
    av_l = v0.clone().requires_grad_(True)
    C_l = SparseTensor(av_l, row, col, (N, N)) @ SparseTensor(p0, p_row, p_col, (N, N // 2))
    (ga_l,) = torch.autograd.grad(C_l.values.real.sum() + (av_l.real ** 3).sum(), (av_l,), create_graph=True)
    (ha_l,) = torch.autograd.grad(ga_l.real.sum(), (av_l,))
    torch.testing.assert_close(ha_l.real, 6.0 * av_l.detach().real)


# =====================================================================
# Refused spectral / determinant / SVD routines
# =====================================================================

@needs_scipy
@pytest.mark.parametrize(
    "mode",
    ["linear", "quadratic", "stationary", "near-zero-det"],
)
def test_det_refuses_second_derivatives(mode):
    row, col = _pattern()
    d0, u0, _ = _inputs(True)
    v0 = _values(True, d0, u0)
    if mode == "near-zero-det":
        # Non-singular for SuperLU, but |det(A)| ~ 1e-18 < 1e-15 (hits the
        # near-zero det branch of DetAdjoint.backward).
        v0 = v0 * 1e-4

    def run(create_graph, extra_path):
        v = v0.clone().requires_grad_(True)
        det_val = SparseTensor(v, row, col, (N, N)).det()
        if mode == "quadratic":
            base_loss = 0.5 * det_val ** 2
        elif mode == "stationary":
            base_loss = 0.5 * (det_val - det_val.detach()) ** 2
        else:
            base_loss = det_val
        loss = base_loss + ((v ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (v,), create_graph=create_graph)
        return (v,), grads

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _assert_refuses_all_routes(run, r"SparseTensor\.det\(\).*differentiated once only")


@pytest.mark.parametrize(
    "mode",
    ["linear", "quadratic", "stationary", "1x1-stationary", "1x1-clamped"],
)
def test_hutchinson_logdet_refuses_second_derivatives(mode):
    if mode.startswith("1x1"):
        row = torch.tensor([0])
        col = torch.tensor([0])
        v0 = torch.tensor([-4.5 if mode == "1x1-clamped" else 4.5], dtype=torch.float64)
        shape = (1, 1)
    else:
        row, col = _pattern()
        d0, u0, _ = _inputs(True)
        v0 = _values(True, d0, u0)
        shape = (N, N)

    def run(create_graph, extra_path):
        v = v0.clone().requires_grad_(True)
        ld = SparseTensor(v, row, col, shape).logdet(
            method="hutchinson", num_probes=6, lanczos_iter=6
        )
        if mode == "quadratic":
            base_loss = 0.5 * ld ** 2
        elif mode in ("stationary", "1x1-stationary", "1x1-clamped"):
            base_loss = 0.5 * (ld - ld.detach()) ** 2
        else:
            base_loss = ld
        loss = base_loss + ((v ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (v,), create_graph=create_graph)
        return (v,), grads

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _assert_refuses_all_routes(
            run, r"logdet\(method='hutchinson'\).*differentiated once only"
        )


@pytest.mark.parametrize("quadratic", [False, True], ids=["linear", "quadratic"])
def test_eigsh_refuses_second_derivatives(quadratic):
    row, col = _pattern()
    d0, u0, _ = _inputs(True)
    v0 = _values(True, d0, u0)

    def run(create_graph, extra_path):
        v = v0.clone().requires_grad_(True)
        ev, _ = SparseTensor(v, row, col, (N, N)).eigsh(k=2, which="LA")
        loss = (0.5 * (ev ** 2).sum() if quadratic else ev.sum()) + (
            (v ** 3).sum() if extra_path else 0.0
        )
        grads = torch.autograd.grad(loss, (v,), create_graph=create_graph)
        return (v,), grads

    _assert_refuses_all_routes(
        run, r"SparseTensor\.eigsh\(\) / eigs\(\).*differentiated once only"
    )


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128], ids=["real", "complex"])
def test_eigsh_1x1_stays_exact(dtype):
    """On a 1x1 matrix the sole eigenvector is structurally constant, so
    ``eigsh`` has exact 2nd and 3rd derivatives."""
    v0 = torch.tensor([4.5], dtype=dtype)
    r = torch.tensor([0])
    assert gradgradcheck(
        lambda x: SparseTensor(x, r, r, (1, 1)).eigsh(k=1, which="LA")[0],
        (v0.clone().requires_grad_(True),),
    )
    # 3rd derivative of (lambda^3) = 6, plus bitwise 1st-deriv equality
    vf = v0.clone().requires_grad_(True)
    (gf,) = torch.autograd.grad((SparseTensor(vf, r, r, (1, 1)).eigsh(k=1, which="LA")[0] ** 3).sum(), (vf,))
    vt = v0.clone().requires_grad_(True)
    (gt,) = torch.autograd.grad(
        (SparseTensor(vt, r, r, (1, 1)).eigsh(k=1, which="LA")[0] ** 3).sum(),
        (vt,), create_graph=True)
    torch.testing.assert_close(gt.detach(), gf, rtol=0, atol=0)
    (ht,) = torch.autograd.grad(gt.real.sum(), (vt,), create_graph=True)
    (tt,) = torch.autograd.grad(ht.real.sum(), (vt,))
    torch.testing.assert_close(tt.real, torch.tensor([6.0], dtype=torch.float64))


@needs_scipy
@pytest.mark.parametrize("mode", ["linear", "quadratic", "stationary"])
def test_svd_refuses_second_derivatives(mode):
    row, col = _pattern()
    d0, u0, _ = _inputs(True)
    v0 = _values(True, d0, u0)

    def run(create_graph, extra_path):
        v = v0.clone().requires_grad_(True)
        _, S, _ = SparseTensor(v, row, col, (N, N)).svd(k=2)
        if mode == "linear":
            base_loss = S.sum()
        elif mode == "quadratic":
            base_loss = 0.5 * (S ** 2).sum()
        else:
            base_loss = 0.5 * ((S - S.detach()) ** 2).sum()
        loss = base_loss + ((v ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (v,), create_graph=create_graph)
        return (v,), grads

    # ARPACK svds draws a fresh random starting vector per call, so two calls
    # agree to ~1e-14 rather than bitwise.
    _assert_refuses_all_routes(
        run, r"SparseTensor\.svd\(\).*differentiated once only", check_bitwise=False
    )


# =====================================================================
# Refused nonlinear and variational-inequality solves
# =====================================================================

@pytest.mark.parametrize("explicit_jac", [False, True], ids=["jfree", "explicit-jac"])
def test_nonlinear_solve_refuses_second_derivatives(explicit_jac):
    """``torch_sla.nonlinear_solve`` refuses second derivatives across all routes."""
    row, col = _pattern()
    d0, u0, b0 = _inputs(True)
    v0 = _values(True, d0, u0)
    A_dense = torch.zeros((N, N), dtype=torch.float64).index_put((row, col), v0, accumulate=True)
    diag_mask = row == col

    def res(u, rhs):
        return A_dense @ u + 0.1 * u ** 3 - rhs

    def jac(u, rhs):
        jv = v0.clone()
        jv[diag_mask] = jv[diag_mask] + 0.3 * u[row[diag_mask]] ** 2
        return jv, row, col, (N, N)

    def run(create_graph, extra_path):
        b = b0.clone().requires_grad_(True)
        u = nonlinear_solve(
            res, torch.zeros(N, dtype=torch.float64), b,
            jacobian_fn=jac if explicit_jac else None,
            method="newton", tol=1e-10, atol=1e-10,
            linear_solver="pytorch", linear_method="cg",
        )
        loss = 0.5 * (u ** 2).sum() + ((b ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (b,), create_graph=create_graph)
        return (b,), grads

    _assert_refuses_all_routes(run, r"nonlinear_solve.*differentiated once only")


def test_solve_adjoint_system_detaches_norm_scale():
    """``_solve_adjoint_system`` does not scale by ``rhs.norm()`` inside the
    graph and stays scale-invariant (also for ``rhs = 0``)."""
    from torch_sla.nonlinear_solve import _solve_adjoint_system

    row, col = _pattern()
    d0, u0, b0 = _inputs(True)
    v0 = _values(True, d0, u0)
    A_dense = torch.zeros((N, N), dtype=torch.float64).index_put((row, col), v0, accumulate=True)
    u_star = torch.linalg.solve(A_dense, b0)

    def res(u, rhs):
        return A_dense @ u - rhs

    rhs = b0.clone().requires_grad_(True)
    lam = _solve_adjoint_system(
        u_star, (b0,), res, None, rhs,
        linear_solver="pytorch", linear_method="cg", tol=1e-12, atol=1e-12,
    )
    assert not lam.requires_grad
    lam_scaled = _solve_adjoint_system(
        u_star, (b0,), res, None, (rhs * 1e-8).requires_grad_(True),
        linear_solver="pytorch", linear_method="cg", tol=1e-12, atol=1e-12,
    )
    torch.testing.assert_close(lam_scaled, lam * 1e-8, rtol=1e-10, atol=1e-18)
    lam_zero = _solve_adjoint_system(
        u_star, (b0,), res, None, torch.zeros_like(b0, requires_grad=True),
        linear_solver="pytorch", linear_method="cg", tol=1e-12, atol=1e-12,
    )
    assert not lam_zero.requires_grad and torch.equal(lam_zero, torch.zeros_like(b0))


@needs_scipy
@pytest.mark.parametrize("explicit_jac", [False, True], ids=["autograd-jac", "explicit-jac"])
def test_sparse_tensor_nonlinear_solve_refuses_second_derivatives(explicit_jac):
    """``SparseTensor.nonlinear_solve`` refuses second derivatives across all routes."""
    row, col = _pattern()
    d0, u0, b0 = _inputs(True)
    v0 = _values(True, d0, u0)
    diag_mask = row == col

    def res(u, A, rhs):
        return A @ u + 0.1 * u ** 3 - rhs

    def jac(u, A, rhs):
        jv = A.values.clone()
        jv[diag_mask] = jv[diag_mask] + 0.3 * u[row[diag_mask]] ** 2
        return jv, row, col, (N, N)

    def run(create_graph, extra_path):
        v = v0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        u = SparseTensor(v, row, col, (N, N)).nonlinear_solve(
            res, torch.zeros(N, dtype=torch.float64), b,
            jac_fn=jac if explicit_jac else None,
            tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
        )
        loss = 0.5 * (u ** 2).sum() + ((v ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (v, b), create_graph=create_graph)
        return (v, b), grads

    _assert_refuses_all_routes(
        run, r"SparseTensor\.nonlinear_solve\(\).*differentiated once only"
    )


@pytest.mark.parametrize(
    "linear_solver,linear_method",
    [
        ("pytorch", "cg"),
        pytest.param("scipy", "lu", marks=needs_scipy),
    ],
    ids=["pytorch-cg", "scipy-lu"],
)
def test_vi_solve_exact_second_derivatives_linear_and_nonlinear(linear_solver, linear_method):
    """``vi_solve`` with an explicit differentiable ``jacobian_fn`` and a
    built-in ``linear_solver`` computes exact second derivatives w.r.t.
    parameters, matrix values, lower/upper bounds, and fixed components."""
    n = 5
    idx = torch.arange(n)
    row = torch.cat([idx, idx[:-1], idx[1:]])
    col = torch.cat([idx, idx[1:], idx[:-1]])
    val0 = torch.cat([
        torch.full((n,), 4.0, dtype=torch.float64),
        torch.full((2 * n - 2,), -0.6, dtype=torch.float64),
    ])
    A0 = SparseTensor(val0, row, col, (n, n))
    b0 = torch.tensor([0.8, 1.1, 0.5, 1.3, 0.9], dtype=torch.float64)
    u0 = torch.zeros(n, dtype=torch.float64)
    u_free = solve(A0, b0, backend="pytorch", method="cg", **TIGHT)
    lo0 = torch.full((n,), -10.0, dtype=torch.float64)
    lo0[0] = u_free[0] + 0.08
    up0 = torch.full((n,), 10.0, dtype=torch.float64)
    up0[n - 1] = u_free[n - 1] - 0.08
    lkw = TIGHT if linear_solver == "pytorch" else {}

    # 1. Linear VI w.r.t. (b, lower, upper)
    assert gradgradcheck(
        lambda b, l, up: vi_solve(
            lambda x, rhs: A0 @ x - rhs, u0, b, lower=l, upper=up,
            jacobian_fn=lambda x, rhs: A0,
            tol=1e-12, atol=1e-12,
            linear_solver=linear_solver, linear_method=linear_method,
            linear_kwargs=lkw,
        ),
        (b0.clone().requires_grad_(True), lo0.clone().requires_grad_(True),
         up0.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-4,
    )

    # 2. Nonlinear VI w.r.t. (c, b, lower, upper) + bitwise 1st-deriv check
    c0 = torch.tensor(0.35, dtype=torch.float64)

    def nl_res(x, c, rhs):
        return A0 @ x + c * x ** 3 - rhs

    def nl_jac(x, c, rhs):
        return SparseTensor(
            torch.cat([val0, 3.0 * c * x ** 2]),
            torch.cat([row, idx]), torch.cat([col, idx]), (n, n),
        )

    assert gradgradcheck(
        lambda c, b, l, up: vi_solve(
            nl_res, u0, c, b, lower=l, upper=up, jacobian_fn=nl_jac,
            tol=1e-12, atol=1e-12,
            linear_solver=linear_solver, linear_method=linear_method,
            linear_kwargs=lkw,
        ),
        (c0.clone().requires_grad_(True), b0.clone().requires_grad_(True),
         lo0.clone().requires_grad_(True), up0.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-4,
    )

    # Bitwise equality between create_graph=False and create_graph=True 1st derivs
    inps_f = tuple(t.clone().requires_grad_(True) for t in (c0, b0, lo0, up0))
    u_f = vi_solve(nl_res, u0, inps_f[0], inps_f[1], lower=inps_f[2], upper=inps_f[3],
                   jacobian_fn=nl_jac, tol=1e-12, atol=1e-12,
                   linear_solver=linear_solver, linear_method=linear_method,
                   linear_kwargs=lkw)
    g_false = torch.autograd.grad(0.5 * (u_f ** 2).sum(), inps_f, create_graph=False)
    inps_t = tuple(t.clone().requires_grad_(True) for t in (c0, b0, lo0, up0))
    u_t = vi_solve(nl_res, u0, inps_t[0], inps_t[1], lower=inps_t[2], upper=inps_t[3],
                   jacobian_fn=nl_jac, tol=1e-12, atol=1e-12,
                   linear_solver=linear_solver, linear_method=linear_method,
                   linear_kwargs=lkw)
    g_true = torch.autograd.grad(0.5 * (u_t ** 2).sum(), inps_t, create_graph=True)
    for gf, gt in zip(g_false, g_true):
        torch.testing.assert_close(gt.detach(), gf, rtol=0, atol=0)


@needs_scipy
def test_vi_solve_exact_second_derivatives_matrix_values_fixed_and_scalar_bound():
    """``vi_solve`` second derivatives also work for differentiable matrix
    values, fixed Dirichlet components (``lower == upper``), and scalar
    broadcast bounds."""
    n = 5
    idx = torch.arange(n)
    row = torch.cat([idx, idx[:-1], idx[1:]])
    col = torch.cat([idx, idx[1:], idx[:-1]])
    val0 = torch.cat([
        torch.full((n,), 4.0, dtype=torch.float64),
        torch.full((2 * n - 2,), -0.6, dtype=torch.float64),
    ])
    A0 = SparseTensor(val0, row, col, (n, n))
    b0 = torch.tensor([0.8, 1.1, 0.5, 1.3, 0.9], dtype=torch.float64)
    u0 = torch.zeros(n, dtype=torch.float64)
    u_free = solve(A0, b0, backend="scipy", method="lu")
    lo0 = torch.full((n,), -10.0, dtype=torch.float64)
    lo0[0] = u_free[0] + 0.08

    # Matrix values + b + lower
    assert gradgradcheck(
        lambda v, b, l: vi_solve(
            lambda x, vv, rhs: SparseTensor(vv, row, col, (n, n)) @ x - rhs,
            u0, v, b, lower=l,
            jacobian_fn=lambda x, vv, rhs: SparseTensor(vv, row, col, (n, n)),
            tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
        ),
        (val0.clone().requires_grad_(True), b0.clone().requires_grad_(True),
         lo0.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-4,
    )

    # Fixed component (lower == upper == d_fix) and scalar broadcast lower
    d_fix = torch.tensor(u_free[2].item() + 0.05, dtype=torch.float64, requires_grad=True)
    up0 = torch.full((n,), 10.0, dtype=torch.float64)

    def fn_fixed(d, b):
        lo_ = torch.stack([lo0[0], lo0[1], d, lo0[3], lo0[4]])
        up_ = torch.stack([up0[0], up0[1], d, up0[3], up0[4]])
        return vi_solve(
            lambda x, rhs: A0 @ x - rhs, u0, b, lower=lo_, upper=up_,
            jacobian_fn=lambda x, rhs: A0,
            tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
        )

    assert gradgradcheck(fn_fixed, (d_fix, b0.clone().requires_grad_(True)),
                         eps=1e-6, atol=1e-5, rtol=1e-4)

    lo_scalar = torch.tensor(u_free.min().item() + 0.03, dtype=torch.float64, requires_grad=True)
    assert gradgradcheck(
        lambda ls, b: vi_solve(
            lambda x, rhs: A0 @ x - rhs, u0, b, lower=ls,
            jacobian_fn=lambda x, rhs: A0,
            tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
        ),
        (lo_scalar, b0.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-4,
    )


def test_vi_solve_third_derivatives():
    """``vi_solve`` third derivatives are exact with a twice-differentiable
    ``linear_solver`` (``pytorch``) and raise cleanly with a once-differentiable
    backend (``scipy``)."""
    n = 5
    idx = torch.arange(n)
    row = torch.cat([idx, idx[:-1], idx[1:]])
    col = torch.cat([idx, idx[1:], idx[:-1]])
    val0 = torch.cat([
        torch.full((n,), 4.0, dtype=torch.float64),
        torch.full((2 * n - 2,), -0.6, dtype=torch.float64),
    ])
    A0 = SparseTensor(val0, row, col, (n, n))
    b0 = torch.tensor([0.8, 1.1, 0.5, 1.3, 0.9], dtype=torch.float64)
    c0 = torch.tensor(0.35, dtype=torch.float64)
    u0 = torch.zeros(n, dtype=torch.float64)
    u_free = solve(A0, b0, backend="pytorch", method="cg", **TIGHT)
    lo0 = torch.full((n,), -10.0, dtype=torch.float64)
    lo0[0] = u_free[0] + 0.08

    def nl_res(x, c, rhs):
        return A0 @ x + c * x ** 3 - rhs

    def nl_jac(x, c, rhs):
        return SparseTensor(
            torch.cat([val0, 3.0 * c * x ** 2]),
            torch.cat([row, idx]), torch.cat([col, idx]), (n, n),
        )

    g = torch.Generator().manual_seed(61)
    dc = torch.tensor(0.7, dtype=torch.float64)
    db = torch.randn(b0.shape, generator=g, dtype=torch.float64)
    dl = torch.randn(lo0.shape, generator=g, dtype=torch.float64)

    def hvp_pytorch(c_in, b_in, lo_in, create_graph=False):
        c_ = c_in.clone().requires_grad_(True)
        b_ = b_in.clone().requires_grad_(True)
        lo_ = lo_in.clone().requires_grad_(True)
        u = vi_solve(
            nl_res, u0, c_, b_, lower=lo_, jacobian_fn=nl_jac,
            tol=1e-13, atol=1e-13,
            linear_solver="pytorch", linear_method="cg", linear_kwargs=TIGHT,
        )
        gc, gb, gl = torch.autograd.grad(0.5 * (u ** 2).sum(), (c_, b_, lo_), create_graph=True)
        s = gc * dc + (gb * db).sum() + (gl * dl).sum()
        return (c_, b_, lo_), torch.autograd.grad(s, (c_, b_, lo_), create_graph=create_graph)

    inps, (hc, hb, hl) = hvp_pytorch(c0, b0, lo0, create_graph=True)
    tc, tb, tl = torch.autograd.grad(hc * dc + (hb * db).sum() + (hl * dl).sum(), inps)

    eps = 1e-6
    _, hp = hvp_pytorch(c0 + eps * dc, b0 + eps * db, lo0 + eps * dl)
    _, hm = hvp_pytorch(c0 - eps * dc, b0 - eps * db, lo0 - eps * dl)
    tc_fd, tb_fd, tl_fd = ((p - m) / (2 * eps) for p, m in zip(hp, hm))
    torch.testing.assert_close(tc, tc_fd, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(tb, tb_fd, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(tl, tl_fd, rtol=1e-6, atol=1e-7)

    # With once-differentiable linear_solver="scipy", 3rd derivative raises cleanly
    if is_scipy_available():
        c_ = c0.clone().requires_grad_(True)
        b_ = b0.clone().requires_grad_(True)
        lo_ = lo0.clone().requires_grad_(True)
        u = vi_solve(
            nl_res, u0, c_, b_, lower=lo_, jacobian_fn=nl_jac,
            tol=1e-13, atol=1e-13, linear_solver="scipy", linear_method="lu",
        )
        gc, gb, gl = torch.autograd.grad(0.5 * (u ** 2).sum(), (c_, b_, lo_), create_graph=True)
        s = gc * dc + (gb * db).sum() + (gl * dl).sum()
        hc, hb, hl = torch.autograd.grad(s, (c_, b_, lo_), create_graph=True)
        with pytest.raises(RuntimeError, match=r"backend='scipy'.*differentiated once only"):
            torch.autograd.grad(hc * dc + (hb * db).sum() + (hl * dl).sum(), (c_, b_, lo_))


@pytest.mark.parametrize("mode", ["jfree", "callable-solver"])
@pytest.mark.parametrize("only_bound", [False, True], ids=["params-and-bound", "only-bound"])
def test_vi_solve_refuses_second_derivatives_jfree_and_callable(mode, only_bound):
    """``vi_solve`` refuses second derivatives across all routes when
    ``jacobian_fn=None`` (matrix-free) or ``linear_solver`` is a callable."""
    row, col = _pattern()
    d0, u0, b0 = _inputs(True)
    v0 = _values(True, d0, u0)
    A_sp = SparseTensor(v0, row, col, (N, N))

    def res(u, rhs):
        return A_sp @ u - rhs

    def jac(u, rhs):
        return A_sp

    def custom_solver(val, r, c, sh, rhs):
        return spsolve(val.detach(), r, c, sh, rhs.detach(), backend="pytorch", method="cg", **TIGHT)

    def run(create_graph, extra_path):
        b = b0.clone().requires_grad_(not only_bound)
        lower = torch.full_like(b0, 0.25).requires_grad_(True)
        u = vi_solve(
            res, torch.zeros(N, dtype=torch.float64), b,
            lower=lower,
            jacobian_fn=None if mode == "jfree" else jac,
            linear_solver=custom_solver if mode == "callable-solver" else "pytorch",
            linear_method="cg",
        )
        inps = (lower,) if only_bound else (b, lower)
        loss = 0.5 * (u ** 2).sum() + ((inps[0] ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, inps, create_graph=create_graph)
        return inps, grads

    pattern = (r"vi_solve without jacobian_fn.*differentiated once only"
               if mode == "jfree"
               else r"vi_solve with a callable linear_solver.*differentiated once only")
    _assert_refuses_all_routes(run, pattern)


# =====================================================================
# CUDA tests (run on real CUDA GPUs and in CI's simulated-GPU job)
# =====================================================================

@needs_cuda
@pytest.mark.parametrize("method,symmetric", METHODS)
def test_second_derivatives_pytorch_backend_cuda(method, symmetric):
    """PyTorch backend second derivatives match dense reference on CUDA."""
    device = torch.device("cuda")
    row, col = (t.to(device) for t in _pattern())
    base = tuple(t.to(device) for t in _inputs(symmetric))
    v0 = _values(symmetric, *base[:-1])
    b0 = base[-1]
    g = torch.Generator().manual_seed(21)
    dv = torch.randn(v0.shape, generator=g, dtype=torch.float64).to(device)
    db = torch.randn(b0.shape, generator=g, dtype=torch.float64).to(device)

    hv_ref, hb_ref = _dense_ref_solve(v0, row, col, (N, N), b0, dv, db)
    v = v0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    x = solve(SparseTensor(v, row, col, (N, N)), b, backend="pytorch", method=method, **TIGHT)
    gv, gb = torch.autograd.grad(0.5 * (x ** 2).sum(), (v, b), create_graph=True)
    hv, hb = torch.autograd.grad((gv * dv).sum() + (gb * db).sum(), (v, b))
    torch.testing.assert_close(hv, hv_ref, rtol=1e-7, atol=1e-9)
    torch.testing.assert_close(hb, hb_ref, rtol=1e-7, atol=1e-9)


@needs_cuda
@pytest.mark.parametrize("method", ["cg", "bicgstab", "gmres"])
def test_batch_same_layout_pytorch_second_derivatives_cuda(method):
    """PyTorch iterative methods in ``spsolve_batch_same_layout`` compute exact
    second derivatives on CUDA."""
    device = torch.device("cuda")
    row, col = (t.to(device) for t in _pattern())
    d0, u0, b0 = _inputs(True)
    v0 = _values(True, d0, u0).to(device)
    b0 = b0.to(device)
    vb0 = torch.stack([v0, v0 * 1.15])
    bb0 = torch.stack([b0, b0 * 0.8])
    g = torch.Generator().manual_seed(43)
    dv = torch.randn(vb0.shape, generator=g, dtype=torch.float64).to(device)
    db = torch.randn(bb0.shape, generator=g, dtype=torch.float64).to(device)

    vb_r = vb0.clone().requires_grad_(True)
    bb_r = bb0.clone().requires_grad_(True)
    x_r = torch.stack([
        torch.linalg.solve(
            torch.zeros((N, N), dtype=torch.float64, device=device).index_put(
                (row, col), vb_r[k], accumulate=True),
            bb_r[k])
        for k in range(2)
    ])
    gv_r, gb_r = torch.autograd.grad(0.5 * (x_r ** 2).sum(), (vb_r, bb_r), create_graph=True)
    hv_ref, hb_ref = torch.autograd.grad((gv_r * dv).sum() + (gb_r * db).sum(), (vb_r, bb_r))

    vb = vb0.clone().requires_grad_(True)
    bb = bb0.clone().requires_grad_(True)
    x = spsolve_batch_same_layout(
        vb, row, col, (N, N), bb, method=method, atol=1e-13, maxiter=500)
    gv, gb = torch.autograd.grad(0.5 * (x ** 2).sum(), (vb, bb), create_graph=True)
    hv, hb = torch.autograd.grad((gv * dv).sum() + (gb * db).sum(), (vb, bb))
    torch.testing.assert_close(hv, hv_ref, rtol=5e-5, atol=1e-6)
    torch.testing.assert_close(hb, hb_ref, rtol=5e-5, atol=1e-6)


@needs_cuda
def test_sparse_sparse_matmul_and_vi_solve_second_derivatives_cuda():
    """Real ``SparseTensor @ SparseTensor`` and explicit-Jacobian ``vi_solve``
    compute exact second derivatives on CUDA."""
    device = torch.device("cuda")
    row, col = (t.to(device) for t in _pattern())
    d0, u0, b0 = _inputs(True)
    v0 = _values(True, d0, u0).to(device)
    b0 = b0.to(device)
    p_row = torch.arange(N, device=device)
    p_col = torch.arange(N, device=device) // 2
    p0 = torch.linspace(0.5, 1.5, N, dtype=torch.float64, device=device)
    g = torch.Generator().manual_seed(47)
    da = torch.randn(v0.shape, generator=g, dtype=torch.float64).to(device)
    dp = torch.randn(p0.shape, generator=g, dtype=torch.float64).to(device)

    # SparseTensor @ SparseTensor (real) on CUDA
    av = v0.clone().requires_grad_(True)
    pv = p0.clone().requires_grad_(True)
    C = SparseTensor(av, row, col, (N, N)) @ SparseTensor(pv, p_row, p_col, (N, N // 2))
    ga, gp = torch.autograd.grad((C.values ** 3).sum(), (av, pv), create_graph=True)
    ha, hp = torch.autograd.grad((ga * da).sum() + (gp * dp).sum(), (av, pv))

    av_r = v0.clone().requires_grad_(True)
    pv_r = p0.clone().requires_grad_(True)
    Ad = torch.zeros((N, N), dtype=torch.float64, device=device).index_put((row, col), av_r, accumulate=True)
    Pd = torch.zeros((N, N // 2), dtype=torch.float64, device=device).index_put((p_row, p_col), pv_r, accumulate=True)
    Cd = (Ad @ Pd)[C.row_indices, C.col_indices]
    ga_r, gp_r = torch.autograd.grad((Cd ** 3).sum(), (av_r, pv_r), create_graph=True)
    ha_r, hp_r = torch.autograd.grad((ga_r * da).sum() + (gp_r * dp).sum(), (av_r, pv_r))
    torch.testing.assert_close(ha, ha_r, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(hp, hp_r, rtol=1e-12, atol=1e-12)

    # vi_solve (explicit jacobian_fn, pytorch/cg) on CUDA
    A_sp = SparseTensor(v0, row, col, (N, N))
    u_free = solve(A_sp, b0, backend="pytorch", method="cg", **TIGHT)
    lo0 = torch.full((N,), -10.0, dtype=torch.float64, device=device)
    lo0[0] = u_free[0] + 0.08
    b = b0.clone().requires_grad_(True)
    lo = lo0.clone().requires_grad_(True)
    u = vi_solve(
        lambda x, rhs: A_sp @ x - rhs,
        torch.zeros(N, dtype=torch.float64, device=device), b,
        lower=lo, jacobian_fn=lambda x, rhs: A_sp,
        tol=1e-12, atol=1e-12,
        linear_solver="pytorch", linear_method="cg", linear_kwargs=TIGHT,
    )
    gb, gl = torch.autograd.grad(0.5 * (u ** 2).sum(), (b, lo), create_graph=True)
    db = torch.randn(b0.shape, generator=g, dtype=torch.float64).to(device)
    dl = torch.randn(lo0.shape, generator=g, dtype=torch.float64).to(device)
    hb, hl = torch.autograd.grad((gb * db).sum() + (gl * dl).sum(), (b, lo))
    assert torch.isfinite(hb).all() and torch.isfinite(hl).all() and hb.norm() > 0 and hl.norm() > 0


@needs_cuda
def test_sparse_ops_refuse_second_derivatives_cuda():
    """``galerkin_product``, complex ``SparseTensor @ SparseTensor``, ``det``,
    ``logdet`` (Hutchinson), ``eigsh``, ``nonlinear_solve`` and matrix-free
    ``vi_solve`` refuse second derivatives on CUDA."""
    device = torch.device("cuda")
    row, col = (t.to(device) for t in _pattern())
    d0, u0, b0 = _inputs(True)
    v0 = _values(True, d0, u0).to(device)
    b0 = b0.to(device)
    p_row = torch.arange(N, device=device)
    p_col = torch.arange(N, device=device) // 2
    p0 = torch.linspace(0.5, 1.5, N, dtype=torch.float64, device=device)
    dc0, uc0, _ = _inputs(True, dtype=torch.complex128)
    vc0 = _values(True, dc0, uc0).to(device)
    pc0 = (torch.linspace(0.5, 1.5, N, dtype=torch.float64)
           + 0.3j * torch.linspace(-1.0, 1.0, N, dtype=torch.float64)).to(device)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        def run_gal(cg, ep):
            av = v0.clone().requires_grad_(True)
            pv = p0.clone().requires_grad_(True)
            C = galerkin_product(
                SparseTensor(av, row, col, (N, N)),
                SparseTensor(pv, p_row, p_col, (N, N // 2)),
            )
            loss = 0.5 * (C.values ** 2).sum() + ((av ** 3).sum() if ep else 0.0)
            return (av, pv), torch.autograd.grad(loss, (av, pv), create_graph=cg)

        _assert_refuses_all_routes(run_gal, r"galerkin_product.*differentiated once only")

        def run_mm_complex(cg, ep):
            av = vc0.clone().requires_grad_(True)
            pv = pc0.clone().requires_grad_(True)
            C = SparseTensor(av, row, col, (N, N)) @ SparseTensor(pv, p_row, p_col, (N, N // 2))
            loss = 0.5 * _dot(C.values, C.values) + ((av.real ** 3).sum() if ep else 0.0)
            return (av, pv), torch.autograd.grad(loss, (av, pv), create_graph=cg)

        _assert_refuses_all_routes(
            run_mm_complex, r"SparseTensor @ SparseTensor \(complex\).*differentiated once only"
        )

        def run_det(cg, ep):
            v = v0.clone().requires_grad_(True)
            d = SparseTensor(v, row, col, (N, N)).det()
            loss = d + ((v ** 3).sum() if ep else 0.0)
            return (v,), torch.autograd.grad(loss, (v,), create_graph=cg)

        _assert_refuses_all_routes(
            run_det,
            r"SparseTensor\.det\(\).*differentiated once only",
            ulp_tol=_CUDSS_ULP_TOL,  # CUDA det backward uses cuDSS (_det_backward_cuda_cudss)
        )

        def run_hutch(cg, ep):
            v = v0.clone().requires_grad_(True)
            ld = SparseTensor(v, row, col, (N, N)).logdet(
                method="hutchinson", num_probes=4, lanczos_iter=6
            )
            loss = 0.5 * ld ** 2 + ((v ** 3).sum() if ep else 0.0)
            return (v,), torch.autograd.grad(loss, (v,), create_graph=cg)

        _assert_refuses_all_routes(
            run_hutch,
            r"logdet\(method='hutchinson'\).*differentiated once only",
            ulp_tol=_CUDSS_ULP_TOL,  # HutchLogDetAdjoint.backward calls A_det.solve(z) -> cuDSS on CUDA
        )

        def run_eigsh(cg, ep):
            v = v0.clone().requires_grad_(True)
            ev, _ = SparseTensor(v, row, col, (N, N)).eigsh(k=2, which="LA")
            loss = 0.5 * (ev ** 2).sum() + ((v ** 3).sum() if ep else 0.0)
            return (v,), torch.autograd.grad(loss, (v,), create_graph=cg)

        _assert_refuses_all_routes(
            run_eigsh, r"SparseTensor\.eigsh\(\) / eigs\(\).*differentiated once only",
            check_bitwise=False,  # LOBPCG uses a fresh random initial subspace per call
        )

        A_sp = SparseTensor(v0, row, col, (N, N))

        def run_nl(cg, ep):
            b = b0.clone().requires_grad_(True)
            u = nonlinear_solve(
                lambda u_, rhs_: A_sp @ u_ + 0.1 * u_ ** 3 - rhs_,
                torch.zeros(N, dtype=torch.float64, device=device), b,
                method="newton", tol=1e-12, atol=1e-12,
                linear_solver="pytorch", linear_method="cg",
            )
            loss = 0.5 * (u ** 2).sum() + ((b ** 3).sum() if ep else 0.0)
            return (b,), torch.autograd.grad(loss, (b,), create_graph=cg)

        _assert_refuses_all_routes(run_nl, r"nonlinear_solve.*differentiated once only")

        def run_vi_jfree(cg, ep):
            b = b0.clone().requires_grad_(True)
            lower = torch.full_like(b0, 0.25).requires_grad_(True)
            u = vi_solve(
                lambda u_, rhs_: A_sp @ u_ - rhs_,
                torch.zeros(N, dtype=torch.float64, device=device), b,
                lower=lower, jacobian_fn=None,
                linear_solver="pytorch", linear_method="cg",
            )
            loss = 0.5 * (u ** 2).sum() + ((b ** 3).sum() if ep else 0.0)
            return (b, lower), torch.autograd.grad(loss, (b, lower), create_graph=cg)

        _assert_refuses_all_routes(
            run_vi_jfree, r"vi_solve without jacobian_fn.*differentiated once only"
        )


@needs_cudss
@pytest.mark.parametrize(
    "method,matrix_type,dtype",
    [
        ("lu", None, torch.float64),
        ("cholesky", None, torch.float64),
        ("ldlt", None, torch.float64),
        ("auto", "hpd", torch.complex128),
    ],
    ids=["lu", "cholesky", "ldlt", "generic-hpd"],
)
def test_cudss_refuses_second_derivatives_cuda(method, matrix_type, dtype):
    """Real CUDA cuDSS solves refuse second derivatives across all routes."""
    device = torch.device("cuda")
    row, col = (t.to(device) for t in _pattern())
    base = tuple(t.to(device) for t in _inputs(True, dtype=dtype))

    def run(create_graph, extra_path):
        d, upper, b = (t.clone().requires_grad_(True) for t in base)
        v = _values(True, d, upper)
        x = spsolve(v, row, col, (N, N), b, backend="cudss", method=method,
                    matrix_type=matrix_type)
        loss = 0.5 * _dot(x, x) + ((d ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (d, upper, b), create_graph=create_graph)
        return (d, upper, b), grads

    _assert_refuses_all_routes(
        run, r"backend='cudss'.*differentiated once only", ulp_tol=_CUDSS_ULP_TOL
    )


@needs_cudss
@pytest.mark.parametrize("method", ["cudss_lu", "cudss_cholesky", "cudss_ldlt"])
def test_batch_same_layout_cudss_refuses_second_derivatives_cuda(method):
    device = torch.device("cuda")
    row, col = (t.to(device) for t in _pattern())
    d0, u0, b0 = _inputs(True)
    v0 = _values(True, d0, u0).to(device)
    b0 = b0.to(device)
    vb0 = torch.stack([v0, v0 * 1.15])
    bb0 = torch.stack([b0, b0 * 0.8])

    def run(create_graph, extra_path):
        vb = vb0.clone().requires_grad_(True)
        bb = bb0.clone().requires_grad_(True)
        x = spsolve_batch_same_layout(vb, row, col, (N, N), bb, method=method)
        loss = 0.5 * (x ** 2).sum() + ((vb ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (vb, bb), create_graph=create_graph)
        return (vb, bb), grads

    _assert_refuses_all_routes(
        run,
        r"spsolve_batch_same_layout.*differentiated once only",
        ulp_tol=_CUDSS_ULP_TOL,
    )


@needs_cudss
def test_sparse_factorization_cudss_second_derivatives_cuda():
    """``SparseTensor.factorize(..., backend='cudss').solve(b)`` gives exact
    second derivatives on CUDA."""
    device = torch.device("cuda")
    row, col = (t.to(device) for t in _pattern())
    base = tuple(t.to(device) for t in _inputs(False))
    v0 = _values(False, *base[:-1])
    b0 = base[-1]
    g = torch.Generator().manual_seed(29)
    dv = torch.randn(v0.shape, generator=g, dtype=torch.float64).to(device)
    db = torch.randn(b0.shape, generator=g, dtype=torch.float64).to(device)

    hv_ref, hb_ref = _dense_ref_solve(v0, row, col, (N, N), b0, dv, db)
    v = v0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    x = SparseTensor(v, row, col, (N, N)).factorize("general", backend="cudss").solve(b)
    gv, gb = torch.autograd.grad(0.5 * (x ** 2).sum(), (v, b), create_graph=True)
    hv, hb = torch.autograd.grad((gv * dv).sum() + (gb * db).sum(), (v, b))
    torch.testing.assert_close(hv, hv_ref, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(hb, hb_ref, rtol=1e-9, atol=1e-11)


@needs_amgx
def test_amgx_refuses_second_derivatives_cuda():
    """Real CUDA AmgX solve refuses second derivatives across all routes."""
    device = torch.device("cuda")
    row, col = (t.to(device) for t in _pattern())
    base = tuple(t.to(device) for t in _inputs(True))

    def run(create_graph, extra_path):
        d, upper, b = (t.clone().requires_grad_(True) for t in base)
        v = _values(True, d, upper)
        x = spsolve(v, row, col, (N, N), b, backend="amgx", atol=1e-12, maxiter=500)
        loss = 0.5 * (x ** 2).sum() + ((d ** 3).sum() if extra_path else 0.0)
        grads = torch.autograd.grad(loss, (d, upper, b), create_graph=create_graph)
        return (d, upper, b), grads

    _assert_refuses_all_routes(run, r"backend='amgx'.*differentiated once only")
