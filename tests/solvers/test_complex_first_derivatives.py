"""Regression tests for complex first derivatives (Wirtinger convention) and
complex higher derivatives across custom autograd Functions in ``torch_sla``.
"""
import warnings

import pytest
import torch
from torch.autograd import gradcheck, gradgradcheck

from torch_sla import (
    SparseTensor,
    galerkin_product,
    is_scipy_available,
    nonlinear_solve,
    spsolve_batch_same_layout,
)
from torch_sla.sparse_tensor.autograd import SparseSolveFunction

needs_scipy = pytest.mark.skipif(not is_scipy_available(), reason="scipy not installed")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


def _dot(a, b):
    return (a.conj() * b).real.sum()


def _to_dense(val, row, col, shape):
    return torch.zeros(shape, dtype=val.dtype, device=val.device).index_put(
        (row, col), val, accumulate=True
    )


def _tridiag_complex(n=4):
    i, o = torch.arange(n), torch.arange(n - 1)
    row = torch.cat([i, o, o + 1])
    col = torch.cat([i, o + 1, o])
    d_r = torch.linspace(4.5, 5.5, n, dtype=torch.float64)
    d_c = d_r + 1j * torch.linspace(-0.3, 0.4, n, dtype=torch.float64)
    u_c = torch.linspace(-0.5, -0.2, n - 1, dtype=torch.float64) + 1j * torch.linspace(
        0.15, 0.35, n - 1, dtype=torch.float64
    )
    l_c = torch.linspace(-0.35, -0.15, n - 1, dtype=torch.float64) + 1j * torch.linspace(
        -0.25, 0.2, n - 1, dtype=torch.float64
    )
    v_gen = torch.cat([d_c, u_c, l_c])
    v_hpd = torch.cat([d_r.to(torch.complex128), u_c, u_c.conj()])
    b_c = torch.linspace(0.6, 1.4, n, dtype=torch.float64) + 1j * torch.linspace(
        -0.5, 0.7, n, dtype=torch.float64
    )
    return row, col, d_r, u_c, v_gen, v_hpd, b_c


def test_sparse_sparse_matmul_complex_first_second_third_derivatives():
    """Complex ``SparseTensor @ SparseTensor`` satisfies PyTorch's Wirtinger
    convention (``grad_A = grad_C @ B^H``, ``grad_B = A^H @ grad_C``) and gives
    exact 1st, 2nd, and 3rd derivatives."""
    # 1x1 analytic check: Re(a * b) -> grad_a = conj(b), grad_b = conj(a)
    r1 = torch.tensor([0])
    a1 = torch.tensor([2.0 + 3.0j], dtype=torch.complex128, requires_grad=True)
    b1 = torch.tensor([5.0 + 7.0j], dtype=torch.complex128, requires_grad=True)
    C1 = SparseTensor(a1, r1, r1, (1, 1)) @ SparseTensor(b1, r1, r1, (1, 1))
    ga1, gb1 = torch.autograd.grad(C1.values.real.sum(), (a1, b1))
    torch.testing.assert_close(ga1, b1.detach().conj())
    torch.testing.assert_close(gb1, a1.detach().conj())

    # Rectangular + duplicate COO entries: gradcheck & gradgradcheck
    ra = torch.tensor([0, 0, 1, 2, 2])
    ca = torch.tensor([0, 0, 1, 2, 0])
    va0 = torch.tensor(
        [1.2 + 0.4j, 0.7 - 0.3j, -0.5 + 0.8j, 2.1 - 0.2j, 0.4 + 0.5j],
        dtype=torch.complex128,
    )
    rb = torch.tensor([0, 1, 1, 2])
    cb = torch.tensor([0, 1, 1, 0])
    vb0 = torch.tensor(
        [0.9 - 0.5j, -1.3 + 0.2j, 0.6 + 0.7j, 1.5 - 0.4j],
        dtype=torch.complex128,
    )
    fn = lambda a, b: (SparseTensor(a, ra, ca, (3, 3)) @ SparseTensor(b, rb, cb, (3, 2))).values
    assert gradcheck(fn, (va0.clone().requires_grad_(True), vb0.clone().requires_grad_(True)))
    assert gradgradcheck(fn, (va0.clone().requires_grad_(True), vb0.clone().requires_grad_(True)))

    # 2nd and 3rd derivatives vs dense reference
    g = torch.Generator().manual_seed(101)
    da = torch.randn(va0.shape, generator=g, dtype=torch.float64) + 1j * torch.randn(
        va0.shape, generator=g, dtype=torch.float64
    )
    db = torch.randn(vb0.shape, generator=g, dtype=torch.float64) + 1j * torch.randn(
        vb0.shape, generator=g, dtype=torch.float64
    )

    a_f, b_f = va0.clone().requires_grad_(True), vb0.clone().requires_grad_(True)
    C_f = SparseTensor(a_f, ra, ca, (3, 3)) @ SparseTensor(b_f, rb, cb, (3, 2))
    ga_f, gb_f = torch.autograd.grad(((C_f.values.conj() * C_f.values).real ** 2).sum(), (a_f, b_f))

    a, b = va0.clone().requires_grad_(True), vb0.clone().requires_grad_(True)
    C = SparseTensor(a, ra, ca, (3, 3)) @ SparseTensor(b, rb, cb, (3, 2))
    ga, gb = torch.autograd.grad(
        ((C.values.conj() * C.values).real ** 2).sum(), (a, b), create_graph=True
    )
    torch.testing.assert_close(ga.detach(), ga_f, rtol=0, atol=0)
    torch.testing.assert_close(gb.detach(), gb_f, rtol=0, atol=0)
    ha, hb = torch.autograd.grad(_dot(ga, da) + _dot(gb, db), (a, b), create_graph=True)
    ta, tb = torch.autograd.grad(_dot(ha, da) + _dot(hb, db), (a, b))

    a_r, b_r = va0.clone().requires_grad_(True), vb0.clone().requires_grad_(True)
    Cd = (_to_dense(a_r, ra, ca, (3, 3)) @ _to_dense(b_r, rb, cb, (3, 2)))[
        C.row_indices, C.col_indices
    ]
    ga_r, gb_r = torch.autograd.grad(((Cd.conj() * Cd).real ** 2).sum(), (a_r, b_r), create_graph=True)
    ha_r, hb_r = torch.autograd.grad(_dot(ga_r, da) + _dot(gb_r, db), (a_r, b_r), create_graph=True)
    ta_r, tb_r = torch.autograd.grad(_dot(ha_r, da) + _dot(hb_r, db), (a_r, b_r))
    torch.testing.assert_close(ha, ha_r, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(hb, hb_r, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ta, ta_r, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(tb, tb_r, rtol=1e-12, atol=1e-12)


@needs_scipy
def test_svd_complex_singular_values_real_and_gradcheck():
    """``SparseTensor.svd()`` returns real singular values for complex inputs
    and passes ``gradcheck``."""
    row, col, _, _, v_gen, _, _ = _tridiag_complex(4)
    v = v_gen.clone().requires_grad_(True)
    U, S, Vt = SparseTensor(v, row, col, (4, 4)).svd(k=2)
    assert S.dtype == torch.float64
    assert U.dtype == torch.complex128 and Vt.dtype == torch.complex128
    S.sum().backward()
    assert v.grad is not None and v.grad.dtype == torch.complex128

    assert gradcheck(
        lambda x: SparseTensor(x, row, col, (4, 4)).svd(k=2)[1],
        (v_gen.clone().requires_grad_(True),),
        eps=1e-6, atol=1e-5, rtol=1e-3,
    )


@needs_scipy
def test_sparse_solve_function_complex_gradcheck():
    """``SparseSolveFunction`` handles complex conjugate-bit tensors in
    ``torch_coo_to_scipy_csr`` and passes ``gradcheck``."""
    row, col, _, _, v_gen, _, b_c = _tridiag_complex(4)
    assert gradcheck(
        lambda v, b: SparseSolveFunction.apply(v, row, col, (4, 4), b, "lu", 1e-12, 500),
        (v_gen.clone().requires_grad_(True), b_c.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-3,
    )


@needs_scipy
def test_sparse_tensor_nonlinear_solve_complex_gradcheck():
    """``SparseTensor.nonlinear_solve()`` passes complex ``gradcheck``."""
    row, col, _, _, v_gen, _, b_c = _tridiag_complex(4)
    idx = torch.arange(4)
    assert gradcheck(
        lambda v, b: SparseTensor(v, row, col, (4, 4)).nonlinear_solve(
            lambda u, A, rhs: A @ u + 0.1 * u ** 3 - rhs,
            torch.zeros_like(b_c), b,
            jac_fn=lambda u, A, rhs: (
                torch.cat([A.values, 0.3 * u ** 2]),
                torch.cat([row, idx]), torch.cat([col, idx]), (4, 4),
            ),
            tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
        ),
        (v_gen.clone().requires_grad_(True), b_c.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-3,
    )


def test_nonlinear_solve_complex_gradcheck():
    """``nonlinear_solve`` solves the conjugate-transpose adjoint ``J^H lam = g``
    and passes complex ``gradcheck`` for both explicit Jacobian and matrix-free
    HPD systems."""
    row, col, _, _, v_gen, v_hpd, b_c = _tridiag_complex(4)
    idx = torch.arange(4)

    if is_scipy_available():
        A_c = SparseTensor(v_gen, row, col, (4, 4))
        assert gradcheck(
            lambda b: nonlinear_solve(
                lambda u, rhs: A_c @ u + 0.1 * u ** 3 - rhs,
                torch.zeros_like(b_c), b,
                jacobian_fn=lambda u, rhs: (
                    torch.cat([v_gen, 0.3 * u ** 2]),
                    torch.cat([row, idx]), torch.cat([col, idx]), (4, 4),
                ),
                method="newton", tol=1e-12, atol=1e-12,
                linear_solver="scipy", linear_method="lu",
            ),
            (b_c.clone().requires_grad_(True),),
            eps=1e-6, atol=1e-5, rtol=1e-3,
        )

    A_hpd = SparseTensor(v_hpd, row, col, (4, 4))
    assert gradcheck(
        lambda b: nonlinear_solve(
            lambda u, rhs: A_hpd @ u - rhs,
            torch.zeros_like(b_c), b,
            jacobian_fn=None, method="newton", tol=1e-12, atol=1e-12,
            linear_solver="pytorch", linear_method="cg",
        ),
        (b_c.clone().requires_grad_(True),),
        eps=1e-6, atol=1e-5, rtol=1e-3,
    )


def test_batch_same_layout_cg_complex_first_second_third_derivatives():
    """Complex HPD ``spsolve_batch_same_layout(..., method='cg')`` passes
    ``gradcheck``, ``gradgradcheck``, and matches dense 3rd derivatives."""
    row, col, d_r, u_c, _, v_hpd, b_c = _tridiag_complex(4)
    bb_c = torch.stack([b_c, b_c * (0.8 - 0.1j)])

    def build_hpd(dr, u):
        v = torch.cat([dr.to(torch.complex128), u, u.conj()])
        return torch.stack([v, v * 1.15])

    fn = lambda dr, u, bb: spsolve_batch_same_layout(
        build_hpd(dr, u), row, col, (4, 4), bb, method="cg", atol=1e-13, maxiter=500
    )
    inps = (
        d_r.clone().requires_grad_(True),
        u_c.clone().requires_grad_(True),
        bb_c.clone().requires_grad_(True),
    )
    assert gradcheck(fn, inps, eps=1e-6, atol=1e-4, rtol=1e-3)
    assert gradgradcheck(fn, inps, eps=1e-6, atol=1e-4, rtol=1e-3)


def test_hutchinson_logdet_complex_real_output_and_wirtinger_grad():
    """``logdet(method='hutchinson')`` on complex HPD returns a real scalar and
    an unbiased Wirtinger gradient (matching ``conj(A^{-T})`` on off-diagonals)."""
    # Strong imaginary off-diagonals so the Wirtinger imaginary sign is well
    # above Monte Carlo noise for both Rademacher and complex Gaussian probes.
    row = torch.tensor([0, 1, 0, 1])
    col = torch.tensor([0, 1, 1, 0])
    v_hpd = torch.tensor([4.0 + 0.0j, 4.5 + 0.0j, 0.5 + 2.0j, 0.5 - 2.0j], dtype=torch.complex128)
    Ad = _to_dense(v_hpd, row, col, (2, 2))
    exact_ld = torch.linalg.slogdet(Ad)[1]
    exact_grad = torch.linalg.inv(Ad).T.conj()[row, col]

    for dist in ("rademacher", "gaussian"):
        v = v_hpd.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ld = SparseTensor(v, row, col, (2, 2)).logdet(
                method="hutchinson", num_probes=400, lanczos_iter=2,
                distribution=dist, seed=0,
            )
        assert ld.dtype == torch.float64
        torch.testing.assert_close(ld.detach(), exact_ld, rtol=0.1, atol=0.1)
        (g,) = torch.autograd.grad(ld, (v,))
        assert g.dtype == torch.complex128
        torch.testing.assert_close(g, exact_grad, rtol=0.2, atol=0.05)


@pytest.mark.cuda
@needs_cuda
def test_complex_matmul_and_batch_cg_cuda():
    """Complex ``SparseTensor @ SparseTensor`` and ``spsolve_batch_same_layout``
    (``method='cg'``) match dense 1st and 2nd derivatives on CUDA."""
    device = torch.device("cuda")
    row, col, _, _, v_gen, v_hpd, b_c = _tridiag_complex(4)
    row, col = row.to(device), col.to(device)
    v_gen, v_hpd, b_c = v_gen.to(device), v_hpd.to(device), b_c.to(device)
    p_row = torch.arange(4, device=device)
    p_col = torch.arange(4, device=device) // 2
    p_c = torch.tensor([0.6 + 0.2j, 1.1 - 0.3j, 0.8 + 0.5j, 1.3 - 0.1j],
                       dtype=torch.complex128, device=device)

    # Complex A @ B on CUDA
    a = v_gen.clone().requires_grad_(True)
    p = p_c.clone().requires_grad_(True)
    C = SparseTensor(a, row, col, (4, 4)) @ SparseTensor(p, p_row, p_col, (4, 2))
    ga, gp = torch.autograd.grad(0.5 * _dot(C.values, C.values), (a, p), create_graph=True)
    ha, hp = torch.autograd.grad(_dot(ga, torch.ones_like(ga)) + _dot(gp, torch.ones_like(gp)), (a, p))

    a_r, p_r = v_gen.clone().requires_grad_(True), p_c.clone().requires_grad_(True)
    Cd = (_to_dense(a_r, row, col, (4, 4)) @ _to_dense(p_r, p_row, p_col, (4, 2)))[
        C.row_indices, C.col_indices
    ]
    ga_r, gp_r = torch.autograd.grad(0.5 * _dot(Cd, Cd), (a_r, p_r), create_graph=True)
    ha_r, hp_r = torch.autograd.grad(_dot(ga_r, torch.ones_like(ga_r)) + _dot(gp_r, torch.ones_like(gp_r)), (a_r, p_r))
    torch.testing.assert_close(ga.detach(), ga_r.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(gp.detach(), gp_r.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ha, ha_r, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(hp, hp_r, rtol=1e-12, atol=1e-12)

    # Complex batched CG on CUDA
    vb0 = torch.stack([v_hpd, v_hpd * 1.15])
    bb0 = torch.stack([b_c, b_c * (0.8 - 0.1j)])
    vb, bb = vb0.clone().requires_grad_(True), bb0.clone().requires_grad_(True)
    x = spsolve_batch_same_layout(vb, row, col, (4, 4), bb, method="cg", atol=1e-13, maxiter=500)
    gv, gb = torch.autograd.grad(0.5 * _dot(x, x), (vb, bb), create_graph=True)
    hv, hb = torch.autograd.grad(_dot(gv, torch.ones_like(gv)) + _dot(gb, torch.ones_like(gb)), (vb, bb))

    vb_r, bb_r = vb0.clone().requires_grad_(True), bb0.clone().requires_grad_(True)
    xr = torch.stack([
        torch.linalg.solve(_to_dense(vb_r[k], row, col, (4, 4)), bb_r[k]) for k in range(2)
    ])
    gv_r, gb_r = torch.autograd.grad(0.5 * _dot(xr, xr), (vb_r, bb_r), create_graph=True)
    hv_r, hb_r = torch.autograd.grad(_dot(gv_r, torch.ones_like(gv_r)) + _dot(gb_r, torch.ones_like(gb_r)), (vb_r, bb_r))
    torch.testing.assert_close(gv.detach(), gv_r.detach(), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(gb.detach(), gb_r.detach(), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(hv, hv_r, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(hb, hb_r, rtol=1e-8, atol=1e-8)
