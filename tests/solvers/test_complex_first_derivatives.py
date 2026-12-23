"""Regression tests for complex first derivatives (Wirtinger convention) and
complex higher derivatives across custom autograd Functions in ``torch_sla``.
"""
import warnings

import pytest
import torch
from torch.autograd import gradcheck, gradgradcheck

from torch_sla import (
    SparseTensor,
    amg,
    galerkin_product,
    is_pyamg_available,
    is_scipy_available,
    nonlinear_solve,
    save_mtx,
    solve,
    spsolve,
    spsolve_batch_same_layout,
    vi_solve,
)
from torch_sla.backends.scipy_backend import (
    scipy_eigs,
    scipy_eigsh,
    scipy_norm,
    scipy_solve,
)
from torch_sla.sparse_tensor.autograd import SparseSolveFunction
from torch_sla.sparse_tensor.linalg import _lobpcg_core

needs_scipy = pytest.mark.skipif(not is_scipy_available(), reason="scipy not installed")
needs_pyamg = pytest.mark.skipif(not is_pyamg_available(), reason="pyamg not installed")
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
    ``torch_coo_to_scipy_csr`` and passes ``gradcheck`` for 1-D and 2-D RHS."""
    row, col, _, _, v_gen, _, b_c = _tridiag_complex(4)
    assert gradcheck(
        lambda v, b: SparseSolveFunction.apply(v, row, col, (4, 4), b, "lu", 1e-12, 500),
        (v_gen.clone().requires_grad_(True), b_c.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-3,
    )

    # 2-D multi-RHS [n, K] for both real and complex
    for dt in (torch.float64, torch.complex128):
        g = torch.Generator().manual_seed(7)
        if dt.is_complex:
            v2 = v_gen.clone().requires_grad_(True)
            B2 = (
                torch.randn(4, 3, generator=g, dtype=torch.float64)
                + 1j * torch.randn(4, 3, generator=g, dtype=torch.float64)
            ).requires_grad_(True)
        else:
            v2 = v_gen.real.clone().requires_grad_(True)
            B2 = torch.randn(4, 3, generator=g, dtype=torch.float64, requires_grad=True)
        u = SparseSolveFunction.apply(v2, row, col, (4, 4), B2, "lu", 1e-12, 500)
        assert u.shape == (4, 3)
        gv, gb = torch.autograd.grad((u.conj() * u).real.sum(), (v2, B2))
        assert gv.shape == v2.shape and gb.shape == B2.shape
        assert gradcheck(
            lambda vv, bb: SparseSolveFunction.apply(vv, row, col, (4, 4), bb, "lu", 1e-12, 500),
            (v2.detach().clone().requires_grad_(True), B2.detach().clone().requires_grad_(True)),
            eps=1e-6, atol=1e-5, rtol=1e-3,
        )


@needs_scipy
def test_sparse_tensor_nonlinear_solve_complex_gradcheck():
    """``SparseTensor.nonlinear_solve()`` passes complex forward vs dense Newton
    and complex ``gradcheck`` for both explicit ``jac_fn`` and default
    ``jac_fn=None`` (holomorphic and non-holomorphic residuals)."""
    row, col, _, _, v_gen, _, b_c = _tridiag_complex(4)
    idx = torch.arange(4)
    A_d = _to_dense(v_gen, row, col, (4, 4))

    def res_holo(u, A, rhs):
        return A @ u + 0.1 * u ** 3 - rhs

    def res_nonholo(u, A, rhs):
        return A @ u + 0.1 * (u.conj() * u) * u - rhs

    # Dense Newton reference for holomorphic residual
    u_ref_h = torch.zeros_like(b_c)
    for _ in range(30):
        F = A_d @ u_ref_h + 0.1 * u_ref_h ** 3 - b_c
        if F.norm() < 1e-13:
            break
        u_ref_h = u_ref_h - torch.linalg.solve(A_d + torch.diag(0.3 * u_ref_h ** 2), F)

    # Dense real-space Newton reference for non-holomorphic residual
    u_r = torch.zeros(8, dtype=torch.float64)
    for _ in range(30):
        uc = torch.view_as_complex(u_r.reshape(4, 2))
        Fc = A_d @ uc + 0.1 * (uc.conj() * uc) * uc - b_c
        if Fc.norm() < 1e-13:
            break
        Jr = torch.autograd.functional.jacobian(
            lambda ur: torch.view_as_real(
                A_d @ torch.view_as_complex(ur.reshape(4, 2))
                + 0.1 * (
                    torch.view_as_complex(ur.reshape(4, 2)).conj()
                    * torch.view_as_complex(ur.reshape(4, 2))
                ) * torch.view_as_complex(ur.reshape(4, 2))
                - b_c
            ).reshape(8),
            u_r,
        )
        u_r = u_r - torch.linalg.solve(Jr, torch.view_as_real(Fc).reshape(8))
    u_ref_nh = torch.view_as_complex(u_r.reshape(4, 2))

    # 1. Explicit jac_fn (holomorphic)
    u_exp = SparseTensor(v_gen, row, col, (4, 4)).nonlinear_solve(
        res_holo, torch.zeros_like(b_c), b_c,
        jac_fn=lambda u, A, rhs: (
            torch.cat([A.values, 0.3 * u ** 2]),
            torch.cat([row, idx]), torch.cat([col, idx]), (4, 4),
        ),
        tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
    )
    torch.testing.assert_close(u_exp, u_ref_h, rtol=1e-10, atol=1e-10)
    assert gradcheck(
        lambda v, b: SparseTensor(v, row, col, (4, 4)).nonlinear_solve(
            res_holo, torch.zeros_like(b_c), b,
            jac_fn=lambda u, A, rhs: (
                torch.cat([A.values, 0.3 * u ** 2]),
                torch.cat([row, idx]), torch.cat([col, idx]), (4, 4),
            ),
            tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
        ),
        (v_gen.clone().requires_grad_(True), b_c.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-3,
    )

    # 2. Default jac_fn=None (holomorphic)
    u_auto_h = SparseTensor(v_gen, row, col, (4, 4)).nonlinear_solve(
        res_holo, torch.zeros_like(b_c), b_c,
        jac_fn=None, tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
    )
    torch.testing.assert_close(u_auto_h, u_ref_h, rtol=1e-10, atol=1e-10)
    assert gradcheck(
        lambda v, b: SparseTensor(v, row, col, (4, 4)).nonlinear_solve(
            res_holo, torch.zeros_like(b_c), b,
            jac_fn=None, tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
        ),
        (v_gen.clone().requires_grad_(True), b_c.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-3,
    )

    # 3. Default jac_fn=None (non-holomorphic)
    u_auto_nh = SparseTensor(v_gen, row, col, (4, 4)).nonlinear_solve(
        res_nonholo, torch.zeros_like(b_c), b_c,
        jac_fn=None, tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
    )
    torch.testing.assert_close(u_auto_nh, u_ref_nh, rtol=1e-10, atol=1e-10)
    assert gradcheck(
        lambda v, b: SparseTensor(v, row, col, (4, 4)).nonlinear_solve(
            res_nonholo, torch.zeros_like(b_c), b,
            jac_fn=None, tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
        ),
        (v_gen.clone().requires_grad_(True), b_c.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-3,
    )


@needs_scipy
def test_sparse_tensor_nonlinear_solve_lazy_conj_residual_and_grad_outputs():
    """``SparseTensor.nonlinear_solve(jac_fn=None)`` materialises lazily
    conjugated/negated residuals and ``grad_outputs`` before ``view_as_real``."""
    row, col, _, _, v_gen, _, b_c = _tridiag_complex(4)
    A_d = _to_dense(v_gen, row, col, (4, 4))
    u_ref = torch.linalg.solve(A_d, b_c)

    # 1. Residual returning a lazy .conj() view: (A @ u - b).conj() == 0 <=> A @ u == b
    v = v_gen.clone().requires_grad_(True)
    b = b_c.clone().requires_grad_(True)
    u = SparseTensor(v, row, col, (4, 4)).nonlinear_solve(
        lambda u_, A_, rhs_: (A_ @ u_ - rhs_).conj(),
        torch.zeros_like(b_c), b,
        jac_fn=None, tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
    )
    torch.testing.assert_close(u.detach(), u_ref, rtol=1e-10, atol=1e-10)
    assert gradcheck(
        lambda vv, bb: SparseTensor(vv, row, col, (4, 4)).nonlinear_solve(
            lambda u_, A_, rhs_: (A_ @ u_ - rhs_).conj(),
            torch.zeros_like(b_c), bb,
            jac_fn=None, tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
        ),
        (v_gen.clone().requires_grad_(True), b_c.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-3,
    )

    # 2. Lazily conjugated and lazily negated grad_outputs in backward
    w = torch.tensor([0.3 - 0.7j, -1.1 + 0.4j, 0.8 + 0.2j, -0.5 - 0.9j], dtype=torch.complex128)
    for w_view in (w.conj(), torch._neg_view(w)):
        v1 = v_gen.clone().requires_grad_(True)
        b1 = b_c.clone().requires_grad_(True)
        u1 = SparseTensor(v1, row, col, (4, 4)).nonlinear_solve(
            lambda u_, A_, rhs_: A_ @ u_ - rhs_,
            torch.zeros_like(b_c), b1,
            jac_fn=None, tol=1e-12, atol=1e-12, linear_solver="scipy", linear_method="lu",
        )
        gv1, gb1 = torch.autograd.grad(u1, (v1, b1), grad_outputs=w_view)

        v2 = v_gen.clone().requires_grad_(True)
        b2 = b_c.clone().requires_grad_(True)
        u2 = torch.linalg.solve(_to_dense(v2, row, col, (4, 4)), b2)
        gv2, gb2 = torch.autograd.grad(u2, (v2, b2), grad_outputs=w_view.resolve_conj().resolve_neg())
        torch.testing.assert_close(gv1, gv2, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(gb1, gb2, rtol=1e-9, atol=1e-9)


def test_single_process_complex_solvers_and_preconditioners_sweep():
    """Every single-process PyTorch iterative solver and preconditioner either
    solves complex HPD, Hermitian indefinite, ``[[1j,1],[1,1j]]``, and
    non-normal complex systems accurately or refuses cleanly with TypeError."""
    from torch_sla.backends.pytorch_backend import CachedSparseMatrix, amg_preconditioner

    n = 6
    i, o = torch.arange(n), torch.arange(n - 1)
    r = torch.cat([i, o, o + 1])
    c = torch.cat([i, o + 1, o])
    u = torch.full((n - 1,), -0.4 + 0.7j, dtype=torch.complex128)
    v_hpd = torch.cat([torch.full((n,), 4.0 + 0j, dtype=torch.complex128), u, u.conj()])
    v_hind = torch.cat([
        torch.tensor([3.0, -2.5, 4.0, -3.5, 2.0, -1.5], dtype=torch.complex128), u, u.conj()
    ])
    b6 = torch.tensor(
        [1 + 2j, -0.5 + 1j, 2 - 0.3j, 0.7 + 0.9j, -1.2 - 0.4j, 0.3 + 1.5j],
        dtype=torch.complex128,
    )

    # 2x2 [[1j, 1], [1, 1j]] with both generic RHS and b=[1, 0] (where real
    # Givens hits sqrt(i^2 + 1^2) == 0 exact; unitary Givens succeeds).
    A2 = torch.tensor([[1j, 1.0], [1.0, 1j]], dtype=torch.complex128)
    st2 = SparseTensor.from_dense(A2)
    b2 = torch.tensor([1.0 + 2j, -0.5 + 0.3j], dtype=torch.complex128)
    b2_g = torch.tensor([1.0 + 0j, 0.0 + 0j], dtype=torch.complex128)

    # Non-normal complex 6x6
    A_nn = torch.diag(
        torch.tensor([3 + 1j, 2 - 2j, -4 + 0.5j, 2.5 + 1.5j, -3 - 1j, 4 - 0.8j],
                     dtype=torch.complex128)
    )
    for k, val_off in enumerate([1.2 + 0.8j, -0.9 + 1.1j, 0.7 - 0.6j, 1.1 + 0.5j, -0.8 - 0.9j]):
        A_nn[k, k + 1] = val_off
    A_nn[5, 0] = 0.4 + 0.7j
    st_nn = SparseTensor.from_dense(A_nn)

    # 1. All PyTorch methods across HPD, Hermitian indefinite, 2x2_ij, NonNormal
    for cname, v, row, col, nn, rhs, methods in [
        ("HPD", v_hpd, r, c, n, b6, ("cg", "minres", "gmres", "bicgstab", "lsqr", "lsmr")),
        ("HermIndef", v_hind, r, c, n, b6, ("minres", "gmres", "bicgstab", "lsqr", "lsmr")),
        ("2x2_ij", st2.values, st2.row_indices, st2.col_indices, 2, b2, ("gmres", "bicgstab", "lsqr", "lsmr")),
        ("2x2_ij_b10", st2.values, st2.row_indices, st2.col_indices, 2, b2_g, ("gmres", "bicgstab", "lsqr", "lsmr")),
        ("NonNormal", st_nn.values, st_nn.row_indices, st_nn.col_indices, 6, b6, ("gmres", "bicgstab", "lsqr", "lsmr")),
    ]:
        xref = torch.linalg.solve(_to_dense(v, row, col, (nn, nn)), rhs)
        for m in methods:
            x = spsolve(
                v, row, col, (nn, nn), rhs, backend="pytorch", method=m,
                preconditioner="none", atol=1e-11, rtol=1e-11, maxiter=500,
            )
            torch.testing.assert_close(x, xref, rtol=1e-8, atol=1e-8, msg=f"{cname}/{m}")

    # 2. All single-process preconditioners on HPD (cg, minres, gmres, bicgstab)
    #    and NonNormal (gmres, bicgstab). Note: ic0 requires conjugate L^H!
    xref_hpd = torch.linalg.solve(_to_dense(v_hpd, r, c, (n, n)), b6)
    xref_nn = torch.linalg.solve(A_nn, b6)
    M_call = lambda vec: 0.5 * vec
    M_stub = amg_preconditioner(CachedSparseMatrix(v_hpd, r, c, (n, n)))

    hpd_preconds = ["none", "auto", "jacobi", "ssor", "block_jacobi", "polynomial", "ic0", "asm", M_call, M_stub]
    nn_preconds = ["none", "auto", "jacobi", "ssor", "block_jacobi", "polynomial", "asm", M_call]
    if is_scipy_available():
        hpd_preconds.extend(["ilu", "ilu0"])
        nn_preconds.extend(["ilu", "ilu0"])
    if is_pyamg_available():
        hpd_preconds.append(amg(SparseTensor(v_hpd, r, c, (n, n)), method="smoothed_aggregation"))

    for pre in hpd_preconds:
        for m in ("cg", "minres", "gmres", "bicgstab"):
            if pre is M_stub and m in ("cg", "minres"):
                # 2-level stub is non-symmetric; use with gmres/bicgstab
                continue
            x = spsolve(
                v_hpd, r, c, (n, n), b6, backend="pytorch", method=m,
                preconditioner=pre, atol=1e-10, rtol=1e-10, maxiter=500,
            )
            torch.testing.assert_close(x, xref_hpd, rtol=1e-7, atol=1e-7, msg=f"HPD/{m}/{pre}")

    for pre in nn_preconds:
        for m in ("gmres", "bicgstab"):
            x = spsolve(
                st_nn.values, st_nn.row_indices, st_nn.col_indices, (6, 6), b6,
                backend="pytorch", method=m, preconditioner=pre,
                atol=1e-10, rtol=1e-10, maxiter=500,
            )
            torch.testing.assert_close(x, xref_nn, rtol=1e-7, atol=1e-7, msg=f"NonNormal/{m}/{pre}")

    # 3. SciPy backend methods (lu, cg, bicgstab, gmres, lgmres, minres, qmr),
    #    logdet (lu, cholesky), and batch_different_layout on complex
    if is_scipy_available():
        import scipy as _scipy
        from torch_sla import spsolve_batch_different_layout

        _scipy_ver = tuple(int(p) for p in _scipy.__version__.split(".")[:2] if p.isdigit())
        for m in ("lu", "cg", "bicgstab", "gmres", "lgmres", "qmr"):
            x = spsolve(v_hpd, r, c, (n, n), b6, backend="scipy", method=m, atol=1e-11)
            tol_m = 1e-8 if m != "bicgstab" else 1e-4
            torch.testing.assert_close(x, xref_hpd, rtol=tol_m, atol=tol_m, msg=f"scipy/HPD/{m}")
        if _scipy_ver >= (1, 18):
            x = spsolve(v_hpd, r, c, (n, n), b6, backend="scipy", method="minres", atol=1e-11)
            torch.testing.assert_close(x, xref_hpd, rtol=1e-8, atol=1e-8, msg="scipy/HPD/minres")
        else:
            with pytest.raises(TypeError, match="SciPy >= 1.18"):
                spsolve(v_hpd, r, c, (n, n), b6, backend="scipy", method="minres", atol=1e-11)
        for m in ("lu", "bicgstab", "gmres", "lgmres", "qmr"):
            x = spsolve(st_nn.values, st_nn.row_indices, st_nn.col_indices, (6, 6), b6,
                        backend="scipy", method=m, atol=1e-11)
            tol_m = 1e-8 if m != "bicgstab" else 1e-4
            torch.testing.assert_close(x, xref_nn, rtol=tol_m, atol=tol_m, msg=f"scipy/NonNormal/{m}")

        A_hpd_st = SparseTensor(v_hpd, r, c, (n, n))
        exact_ld = torch.linalg.slogdet(A_hpd_st.to_dense()).logabsdet
        for m in ("lu", "cholesky"):
            ld = A_hpd_st.logdet(method=m)
            assert ld.dtype == torch.float64
            torch.testing.assert_close(ld, exact_ld, rtol=1e-10, atol=1e-10)
        assert A_hpd_st.condition_number().dtype == torch.float64

        for m in ("gmres", "bicgstab"):
            xd = spsolve_batch_different_layout(
                [(st_nn.values, st_nn.row_indices, st_nn.col_indices, (6, 6))],
                [b6], method=m, atol=1e-11,
            )
            tol_m = 1e-8 if m != "bicgstab" else 1e-4
            torch.testing.assert_close(xd[0], xref_nn, rtol=tol_m, atol=tol_m)
        for m in ("cg", "minres"):
            if m == "minres" and _scipy_ver < (1, 18):
                continue
            xd_h = spsolve_batch_different_layout(
                [(v_hpd, r, c, (n, n))], [b6], method=m, atol=1e-11,
            )
            torch.testing.assert_close(xd_h[0], xref_hpd, rtol=1e-8, atol=1e-8)

        # SparseTensor.solve_batch and SparseTensorList.solve
        from torch_sla import SparseTensorList

        xb_st = A_hpd_st.solve_batch(
            v_hpd.unsqueeze(0), b6.unsqueeze(0),
            backend="pytorch", method="cg", atol=1e-11,
        )
        torch.testing.assert_close(xb_st[0], xref_hpd, rtol=1e-8, atol=1e-8)
        stl = SparseTensorList([SparseTensor(v_hpd, r, c, (n, n))])
        x_stl = stl.solve([b6], backend="scipy", method="lu")
        torch.testing.assert_close(x_stl[0], xref_hpd, rtol=1e-8, atol=1e-8)

    # 4. Batched same-layout solvers (cg, minres, gmres, bicgstab, lsqr, lsmr) on complex
    for m in ("cg", "minres", "gmres", "bicgstab", "lsqr", "lsmr"):
        xb = spsolve_batch_same_layout(
            v_hpd.unsqueeze(0), r, c, (n, n), b6.unsqueeze(0), method=m, atol=1e-11,
        )
        tol_m = 1e-7 if m != "bicgstab" else 1e-5
        torch.testing.assert_close(xb[0], xref_hpd, rtol=tol_m, atol=tol_m, msg=f"batch/HPD/{m}")
    for m in ("gmres", "bicgstab", "lsqr", "lsmr"):
        xb_nn = spsolve_batch_same_layout(
            st_nn.values.unsqueeze(0), st_nn.row_indices, st_nn.col_indices, (6, 6),
            b6.unsqueeze(0), method=m, atol=1e-11,
        )
        torch.testing.assert_close(xb_nn[0], xref_nn, rtol=1e-8, atol=1e-8, msg=f"batch/NonNormal/{m}")
        if m in ("gmres", "bicgstab"):
            xb2 = spsolve_batch_same_layout(
                st2.values.unsqueeze(0), st2.row_indices, st2.col_indices, (2, 2),
                b2_g.unsqueeze(0), method=m, atol=1e-11,
            )
            torch.testing.assert_close(xb2[0], torch.linalg.solve(A2, b2_g), rtol=1e-10, atol=1e-10)

    # 5. PyAMG: smoothed_aggregation works on complex; Ruge-Stuben cleanly refuses
    if is_pyamg_available():
        x_sa = spsolve(v_hpd, r, c, (n, n), b6, backend="pyamg", method="smoothed_aggregation", atol=1e-10)
        torch.testing.assert_close(x_sa, xref_hpd, rtol=1e-7, atol=1e-7)
        for bad_m in ("amg", "ruge_stuben"):
            with pytest.raises(TypeError, match="Ruge-Stuben"):
                spsolve(v_hpd, r, c, (n, n), b6, backend="pyamg", method=bad_m)
        A_hpd_st_amg = SparseTensor(v_hpd, r, c, (n, n))
        M_sa = amg(A_hpd_st_amg, method="smoothed_aggregation")
        assert torch.isfinite(M_sa(b6)).all()
        with pytest.raises(TypeError, match="Ruge-Stuben"):
            amg(A_hpd_st_amg, method="ruge_stuben")
        for pre in ("amg", "pyamg"):
            with pytest.raises(TypeError, match="Ruge-Stuben"):
                spsolve(
                    v_hpd, r, c, (n, n), b6, backend="pytorch", method="cg",
                    preconditioner=pre,
                )


def test_pytorch_cg_2d_rhs_complex_all_preconditioners_and_gradcheck():
    """``backend='pytorch', method='cg'`` with a 2-D complex RHS ``[n, K]``
    works for every preconditioner spelling the 1-D case supports, direct
    ``batched_pcg_solve`` works on complex HPD, and ``gradcheck`` passes."""
    from torch_sla import PreconditionerConfig
    from torch_sla.backends.pytorch_backend import (
        CachedSparseMatrix,
        batched_pcg_solve,
    )

    n = 6
    i, o = torch.arange(n), torch.arange(n - 1)
    r = torch.cat([i, o, o + 1])
    c = torch.cat([i, o + 1, o])
    u = torch.full((n - 1,), -0.4 + 0.7j, dtype=torch.complex128)
    v_hpd = torch.cat([torch.full((n,), 4.0 + 0j, dtype=torch.complex128), u, u.conj()])
    A_dense = _to_dense(v_hpd, r, c, (n, n))
    B = torch.tensor(
        [
            [1.0 + 2.0j, -0.3 + 0.8j, 0.5 - 1.1j],
            [-0.5 + 1.0j, 1.4 - 0.6j, -0.9 + 0.2j],
            [2.0 - 0.3j, 0.2 + 1.5j, 1.1 + 0.4j],
            [0.7 + 0.9j, -1.2 - 0.4j, 0.3 - 0.8j],
            [-1.2 - 0.4j, 0.9 + 0.7j, -0.6 + 1.3j],
            [0.3 + 1.5j, -0.5 - 1.0j, 1.7 + 0.1j],
        ],
        dtype=torch.complex128,
    )
    X_ref = torch.linalg.solve(A_dense, B)

    preconds = [
        "none", "auto", "jacobi", "ssor", "block_jacobi",
        "polynomial", "ic0", "asm", lambda vec: 0.5 * vec,
    ]
    if is_scipy_available():
        preconds.extend(["ilu", "ilu0"])
    if is_pyamg_available():
        preconds.append(PreconditionerConfig(kind="amg", amg_coarsening="smoothed_aggregation"))
        preconds.append(amg(SparseTensor(v_hpd, r, c, (n, n)), method="smoothed_aggregation"))

    for pre in preconds:
        X = spsolve(
            v_hpd, r, c, (n, n), B, backend="pytorch", method="cg",
            preconditioner=pre, atol=1e-11, rtol=1e-11, maxiter=500,
        )
        torch.testing.assert_close(X, X_ref, rtol=1e-8, atol=1e-8, msg=f"cg/2d/{pre}")

    # Direct batched_pcg_solve on complex HPD (covers Hermitian dots & real norm comparisons)
    res_b = batched_pcg_solve(
        CachedSparseMatrix(v_hpd, r, c, (n, n)), B, atol=1e-11, rtol=1e-11, maxiter=200,
    )
    assert bool(res_b.converged.all())
    torch.testing.assert_close(res_b.X, X_ref, rtol=1e-8, atol=1e-8)

    # Complex gradcheck for 2-D RHS pytorch CG (on HPD manifold via real params)
    p = torch.tensor([4.0, -0.4, 0.7], dtype=torch.float64, requires_grad=True)
    B_req = B[:, :2].clone().requires_grad_(True)

    def _fn(pp, BB):
        off = torch.complex(pp[1].expand(n - 1), pp[2].expand(n - 1))
        vv = torch.cat([torch.complex(pp[0].expand(n), torch.zeros(n, dtype=torch.float64)), off, off.conj()])
        return spsolve(
            vv, r, c, (n, n), BB, backend="pytorch", method="cg",
            preconditioner="jacobi", atol=1e-12, rtol=1e-12, maxiter=500,
        )

    assert gradcheck(_fn, (p, B_req), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_preconditioner_auto_large_ill_conditioned_complex():
    """``preconditioner='auto'`` on a large (n >= 1000) ill-conditioned complex
    matrix exercises ``estimate_condition_number`` on complex input and uses
    smoothed aggregation instead of refusing with Ruge-Stuben ``TypeError``."""
    from torch_sla.backends.pytorch_backend import (
        CachedSparseMatrix,
        select_preconditioner,
    )

    n = 1050
    idx = torch.arange(n)
    off = torch.arange(n - 1)
    r = torch.cat([idx, off, off + 1])
    c = torch.cat([idx, off + 1, off])
    diag = torch.full((n,), 2.0001 + 0j, dtype=torch.complex128)
    diag[0] = 1e6 + 0j
    u = torch.full((n - 1,), -0.9999 + 0.01j, dtype=torch.complex128)
    v = torch.cat([diag, u, u.conj()])
    b = torch.complex(
        torch.linspace(0.5, 1.5, n, dtype=torch.float64),
        torch.linspace(-1.0, 0.8, n, dtype=torch.float64),
    )

    A_cached = CachedSparseMatrix(v, r, c, (n, n))
    assert select_preconditioner(A_cached, method="cg") == "amg"

    x = spsolve(
        v, r, c, (n, n), b, backend="pytorch", method="cg",
        preconditioner="auto", atol=1e-9, rtol=1e-9, maxiter=1000,
    )
    A_st = SparseTensor(v, r, c, (n, n))
    rel_res = float(((A_st @ x) - b).norm().item() / b.norm().item())
    assert rel_res < 1e-7, f"large ill-conditioned complex auto CG rel_res={rel_res:.3e}"


def test_det_components_complex_disconnected():
    """``DetConfig(method='components')`` computes exact complex determinant on
    disconnected complex matrices via ``torch.sgn`` and passes ``gradcheck``."""
    from torch_sla.det import DetConfig

    B1 = torch.tensor([[2.0 + 1.0j, 0.5 - 0.7j], [-0.3 + 0.9j, 3.0 - 0.5j]], dtype=torch.complex128)
    B2 = torch.tensor([[1.5 - 1.2j, -0.4 + 0.6j], [0.8 + 0.2j, 2.5 + 0.4j]], dtype=torch.complex128)
    A_dense = torch.block_diag(B1, B2)
    st = SparseTensor.from_dense(A_dense)

    with DetConfig(method="components"):
        d = st.det()
    torch.testing.assert_close(d, torch.linalg.det(A_dense), rtol=1e-11, atol=1e-11)

    v = st.values.clone().requires_grad_(True)

    def _det_comp(vv):
        with DetConfig(method="components"):
            return SparseTensor(vv, st.row_indices, st.col_indices, (4, 4)).det()

    assert gradcheck(_det_comp, (v,), eps=1e-6, atol=1e-4, rtol=1e-3)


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

    # Also verify 1st (with create_graph=True), 2nd, and 3rd derivatives against
    # dense torch.linalg.solve so the create_graph=True branch cannot silently
    # diverge from the dense reference.
    dr = d_r.clone().requires_grad_(True)
    uc = u_c.clone().requires_grad_(True)
    bb = bb_c.clone().requires_grad_(True)
    x = fn(dr, uc, bb)
    g1 = torch.autograd.grad(0.5 * _dot(x, x), (dr, uc, bb), create_graph=True)
    h1 = torch.autograd.grad(sum(_dot(g, torch.ones_like(g)) for g in g1), (dr, uc, bb), create_graph=True)
    t1 = torch.autograd.grad(sum(_dot(h, torch.ones_like(h)) for h in h1), (dr, uc, bb))

    dr_r = d_r.clone().requires_grad_(True)
    uc_r = u_c.clone().requires_grad_(True)
    bb_r = bb_c.clone().requires_grad_(True)
    vb_r = build_hpd(dr_r, uc_r)
    xr = torch.stack([torch.linalg.solve(_to_dense(vb_r[k], row, col, (4, 4)), bb_r[k]) for k in range(2)])
    g1_r = torch.autograd.grad(0.5 * _dot(xr, xr), (dr_r, uc_r, bb_r), create_graph=True)
    h1_r = torch.autograd.grad(sum(_dot(g, torch.ones_like(g)) for g in g1_r), (dr_r, uc_r, bb_r), create_graph=True)
    t1_r = torch.autograd.grad(sum(_dot(h, torch.ones_like(h)) for h in h1_r), (dr_r, uc_r, bb_r))
    for a, b_ in zip(g1, g1_r):
        torch.testing.assert_close(a.detach(), b_.detach(), rtol=1e-10, atol=1e-10)
    for a, b_ in zip(h1, h1_r):
        torch.testing.assert_close(a.detach(), b_.detach(), rtol=1e-8, atol=1e-8)
    for a, b_ in zip(t1, t1_r):
        torch.testing.assert_close(a, b_, rtol=1e-6, atol=1e-6)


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

    # Complex eigsh on CUDA (_lobpcg_core path) returns real eigenvalues
    v_ev = v_hpd.clone().requires_grad_(True)
    evals_cu, _ = SparseTensor(v_ev, row, col, (4, 4)).eigsh(k=2, which="LA")
    assert evals_cu.dtype == torch.float64
    ref_ev = torch.linalg.eigvalsh(_to_dense(v_hpd, row, col, (4, 4)))[-2:].flip(0)
    torch.testing.assert_close(evals_cu.detach(), ref_ev, rtol=1e-6, atol=1e-6)
    evals_cu.sum().backward()
    assert v_ev.grad is not None and v_ev.grad.dtype == torch.complex128


def test_eigsh_complex_real_eigenvalues_all_paths():
    """``eigsh`` returns real eigenvalues for complex Hermitian input on every
    code path: CPU small (``n <= 1024``), CPU large (``n > 1024`` via
    ``scipy_eigsh``), and ``_lobpcg_core`` (used on CUDA and distributed)."""
    # 1. CPU small (n <= 1024): parameterize Hermitian manifold (d_r, u_c) so
    # finite differences stay Hermitian.
    row, col, d_r, u_c, _, v_hpd, _ = _tridiag_complex(4)
    A_dense = _to_dense(v_hpd, row, col, (4, 4))
    ref_ev = torch.linalg.eigvalsh(A_dense)[-2:]

    v_sm = v_hpd.clone().requires_grad_(True)
    ev_sm, _ = SparseTensor(v_sm, row, col, (4, 4)).eigsh(k=2, which="LA")
    assert ev_sm.dtype == torch.float64
    torch.testing.assert_close(ev_sm.detach().sort().values, ref_ev, rtol=1e-10, atol=1e-10)
    ev_sm.sum().backward()
    assert v_sm.grad is not None
    assert gradcheck(
        lambda dr, uc: SparseTensor(
            torch.cat([dr.to(torch.complex128), uc, uc.conj()]), row, col, (4, 4)
        ).eigsh(k=2, which="LA")[0],
        (d_r.clone().requires_grad_(True), u_c.clone().requires_grad_(True)),
        eps=1e-6, atol=1e-4, rtol=1e-3,
    )

    # 2. _lobpcg_core (CUDA & distributed eigsh path)
    ev_lob, _ = _lobpcg_core(
        lambda X: A_dense @ X, 4, 2,
        dtype=torch.complex128, device=torch.device("cpu"), largest=True, seed=0,
    )
    assert ev_lob.dtype == torch.float64
    torch.testing.assert_close(ev_lob.sort().values, ref_ev, rtol=1e-7, atol=1e-7)

    # 3. scipy_eigsh directly (complex128 & complex64) and n > 1024 dispatch
    if is_scipy_available():
        for dt, rdt in ((torch.complex128, torch.float64), (torch.complex64, torch.float32)):
            ev_s, vec_s = scipy_eigsh(v_hpd.to(dt), row, col, (4, 4), k=2, which="LA")
            assert ev_s.dtype == rdt and vec_s.dtype == dt
            ev_s_only, none_v = scipy_eigsh(
                v_hpd.to(dt), row, col, (4, 4), k=2, which="LA", return_eigenvectors=False
            )
            assert ev_s_only.dtype == rdt and none_v is None

        # Well-separated top eigenvalues so ARPACK converges quickly across
        # SciPy versions (including SciPy 1.13.1 on Python 3.9) while still
        # exercising the n > 1024 scipy_eigsh dispatch and backward pass.
        n_big = 1025
        i = torch.arange(n_big)
        rb = torch.cat([i, i[:-1], i[1:]])
        cb = torch.cat([i, i[1:], i[:-1]])
        diag_big = torch.full((n_big,), 4.0 + 0j, dtype=torch.complex128)
        diag_big[0] = 10.0 + 0j
        diag_big[1] = 8.0 + 0j
        vb = torch.cat([
            diag_big,
            torch.full((n_big - 1,), -0.5 + 0.3j, dtype=torch.complex128),
            torch.full((n_big - 1,), -0.5 - 0.3j, dtype=torch.complex128),
        ]).requires_grad_(True)
        ev_big, _ = SparseTensor(vb, rb, cb, (n_big, n_big)).eigsh(k=2, which="LA")
        assert ev_big.dtype == torch.float64
        ev_big.sum().backward()
        assert vb.grad is not None and vb.grad.dtype == torch.complex128
        # Top two eigenvalues sit near 10 and 8 (Gershgorin bound within ~1.2),
        # well above the bulk band (<= 4 + 2*|-0.5+0.3j| ~= 5.17).
        assert float(ev_big.detach().max()) > 9.5
        assert float(ev_big.detach().min()) > 7.5


def test_eigs_non_hermitian_complex_and_real():
    """``SparseTensor.eigs()`` and ``scipy_eigs`` return true complex
    eigenvalues for complex non-Hermitian and real non-symmetric matrices,
    never silently taking real parts or symmetrizing."""
    # 1. Complex non-Hermitian diagonal (complex-symmetric, NOT Hermitian!)
    diag_vals = torch.tensor([1 + 2j, 3 - 1j, -2 + 0.5j, 0.5 + 1j], dtype=torch.complex128)
    idx = torch.arange(4)
    A_diag = SparseTensor(diag_vals, idx, idx, (4, 4))
    assert bool(A_diag.is_symmetric().item()) and not bool(A_diag.is_hermitian().item())
    ev_diag, vec_diag = A_diag.eigs(k=2, which="LM")
    assert ev_diag.dtype == torch.complex128 and vec_diag.dtype == torch.complex128
    torch.testing.assert_close(
        ev_diag, torch.tensor([3 - 1j, 1 + 2j], dtype=torch.complex128), rtol=1e-10, atol=1e-10
    )

    # 2. General complex non-Hermitian: forward vs torch.linalg.eig & gradcheck
    row, col, _, _, v_gen, v_hpd, _ = _tridiag_complex(4)
    A_gen = SparseTensor(v_gen, row, col, (4, 4))
    ev_g, _ = A_gen.eigs(k=2, which="LM")
    ref_all = torch.linalg.eig(_to_dense(v_gen, row, col, (4, 4)))[0]
    ref_top = ref_all[torch.argsort(ref_all.abs(), descending=True)[:2]]
    assert ev_g.dtype == torch.complex128
    torch.testing.assert_close(ev_g, ref_top, rtol=1e-10, atol=1e-10)
    assert gradcheck(
        lambda v: SparseTensor(v, row, col, (4, 4)).eigs(k=2, which="LM")[0],
        (v_gen.clone().requires_grad_(True),),
        eps=1e-6, atol=1e-4, rtol=1e-3,
    )

    # 3. Real non-symmetric with complex conjugate eigenvalues (rotation block)
    A_rot = torch.tensor(
        [[0.0, -2.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0],
         [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.5]],
        dtype=torch.float64,
    )
    st_rot = SparseTensor.from_dense(A_rot)
    ev_rot, _ = st_rot.eigs(k=2, which="LM")
    assert ev_rot.dtype == torch.complex128
    torch.testing.assert_close(ev_rot.abs(), torch.tensor([2.0, 2.0], dtype=torch.float64))
    torch.testing.assert_close(ev_rot.imag.abs(), torch.tensor([2.0, 2.0], dtype=torch.float64))

    # 4. Complex Hermitian dispatches to eigsh -> real eigenvalues
    ev_h, _ = SparseTensor(v_hpd, row, col, (4, 4)).eigs(k=2, which="LM")
    assert ev_h.dtype == torch.float64

    # 5. LA/SA rejected on non-Hermitian
    with pytest.raises(ValueError, match="only defined for symmetric/Hermitian"):
        A_gen.eigs(k=2, which="LA")

    # 6. scipy_eigs preserves complex eigenvalues (both complex and real non-sym)
    if is_scipy_available():
        ev_sc, vec_sc = scipy_eigs(diag_vals, idx, idx, (4, 4), k=2, which="LM")
        assert ev_sc.dtype == torch.complex128 and vec_sc.dtype == torch.complex128
        ev_sc_sorted = ev_sc[torch.argsort(ev_sc.abs(), descending=True)]
        torch.testing.assert_close(
            ev_sc_sorted, torch.tensor([3 - 1j, 1 + 2j], dtype=torch.complex128),
            rtol=1e-10, atol=1e-10,
        )
        ev_sc_rot, _ = scipy_eigs(
            st_rot.values, st_rot.row_indices, st_rot.col_indices, (4, 4), k=2, which="LM",
            return_eigenvectors=False,
        )
        assert ev_sc_rot.dtype == torch.complex128
        torch.testing.assert_close(ev_sc_rot.imag.abs(), torch.tensor([2.0, 2.0], dtype=torch.float64))

        # Large n > 1024 non-Hermitian: succeeds without grad, refuses with grad
        n_big = 1025
        ib = torch.arange(n_big)
        vb_nh = torch.arange(1, n_big + 1, dtype=torch.float64) + 1j * torch.linspace(
            -1.0, 2.0, n_big, dtype=torch.float64
        )
        A_big_nh = SparseTensor(vb_nh, ib, ib, (n_big, n_big))
        ev_big, _ = A_big_nh.eigs(k=2, which="LM")
        assert ev_big.dtype == torch.complex128
        assert float(ev_big.imag.abs().max()) > 1.5
        with pytest.raises(NotImplementedError, match="requires_grad=True"):
            SparseTensor(vb_nh.clone().requires_grad_(True), ib, ib, (n_big, n_big)).eigs(k=2, which="LM")


@needs_scipy
def test_scipy_norm_complex_returns_real():
    """``scipy_norm`` returns a real scalar tensor for complex matrices."""
    row, col, _, _, v_gen, _, _ = _tridiag_complex(4)
    for dt, rdt in ((torch.complex128, torch.float64), (torch.complex64, torch.float32)):
        nrm = scipy_norm(v_gen.to(dt), row, col, (4, 4), ord="fro")
        assert nrm.dtype == rdt
        torch.testing.assert_close(nrm, _to_dense(v_gen.to(dt), row, col, (4, 4)).norm())


def test_vi_solve_rejects_complex_unknowns_allows_complex_params():
    """``vi_solve`` refuses complex unknowns/bounds at entry with a clear
    ``TypeError`` while allowing complex parameters in a real VI."""
    with pytest.raises(TypeError, match="real unknowns u0"):
        vi_solve(
            lambda u, p: u - p,
            torch.zeros(3, dtype=torch.complex128),
            torch.ones(3, dtype=torch.complex128),
        )
    with pytest.raises(TypeError, match="real lower bounds"):
        vi_solve(
            lambda u: u,
            torch.zeros(3, dtype=torch.float64),
            lower=torch.zeros(3, dtype=torch.complex128),
        )
    with pytest.raises(TypeError, match="real upper bounds"):
        vi_solve(
            lambda u: u,
            torch.zeros(3, dtype=torch.float64),
            upper=torch.ones(3, dtype=torch.complex128),
        )

    # Real VI with complex parameter p passes gradcheck
    idx = torch.arange(3)
    A_real = SparseTensor(torch.full((3,), 2.0, dtype=torch.float64), idx, idx, (3, 3))
    p = torch.tensor([0.5 + 0.7j, 1.2 - 0.3j, 0.2 + 0.1j], dtype=torch.complex128, requires_grad=True)
    lower = torch.tensor([0.0, 0.4, 0.0], dtype=torch.float64)
    assert gradcheck(
        lambda pp: vi_solve(
            lambda u, q: A_real @ u - (q.conj() * q).real,
            torch.zeros(3, dtype=torch.float64), pp,
            lower=lower, jacobian_fn=lambda u, q: A_real,
            linear_solver="pytorch", linear_method="cg",
        ),
        (p,), eps=1e-6, atol=1e-4, rtol=1e-3,
    )


def test_anderson_complex_and_matrix_free_guard():
    """``_anderson_solve`` uses Hermitian ``dF^H`` on complex residuals (where
    unconjugated ``dF^T`` diverges/stalls), and ``nonlinear_solve`` structurally
    rejects non-CG ``linear_method`` on complex matrix-free calls."""
    # Construct an overdetermined (n=4, k=1) Anderson step where dF is
    # proportional to [1, i, 1, i]: dF^T dF = 0 (unconjugated normal equations
    # degenerate, giving alpha=0 and leaving residual > 0.5 after 3 iters),
    # while Hermitian dF^H dF = ||dF||^2 > 0 converges to machine precision in
    # 2 iterations.
    A = torch.diag(torch.full((4,), 1.8 + 0.0j, dtype=torch.complex128))
    b = torch.tensor([1.0 + 0.0j, 0.0 + 1.0j, 1.0 + 0.0j, 0.0 + 1.0j], dtype=torch.complex128)
    u = nonlinear_solve(
        lambda x, rhs: A @ x - rhs,
        torch.zeros(4, dtype=torch.complex128), b,
        method="anderson", tol=1e-11, atol=1e-11, max_iter=3,
    )
    torch.testing.assert_close(A @ u, b, rtol=1e-10, atol=1e-10)

    # Structurally invalid non-CG linear_method with complex matrix-free path
    with pytest.raises(ValueError, match="linear_method='cg'"):
        nonlinear_solve(
            lambda x, rhs: A @ x - rhs,
            torch.zeros(4, dtype=torch.complex128), b,
            jacobian_fn=None, linear_method="bicgstab",
        )


@pytest.mark.parametrize("view_kind", ["conj", "neg_view", "mH", "mT_conj", "A_H"])
def test_lazy_conj_and_neg_views_across_entry_points(view_kind, tmp_path):
    """Lazily conjugated or negated views (``x.conj()``, ``torch._neg_view(x)``,
    ``x.mH``, ``x.mT.conj()``, ``A.H()``) work across every public solver,
    factorization, determinant, eigen, multigrid, and I/O entry point."""
    row, col, _, _, v_gen, v_hpd, b_c = _tridiag_complex(4)
    B_c = torch.stack([b_c, b_c * (0.7 - 0.2j)], dim=1)  # [4, 2]
    # Construct a 2-D tensor whose .mH / .mT.conj() produces a lazy-conj view
    # of a vector/matrix.
    b_row = b_c.unsqueeze(0)  # [1, 4]
    M_pre = torch.diag(1.0 / v_gen[:4])  # [4, 4]

    def _wrap_vec(x):
        if view_kind == "conj":
            return x.conj()
        if view_kind == "neg_view":
            return torch._neg_view(x)
        if view_kind == "mH":
            return x.unsqueeze(0).mH[:, 0]
        if view_kind == "mT_conj":
            return x.unsqueeze(0).mT.conj()[:, 0]
        return x.conj()

    def _wrap_mat(M):
        if view_kind == "conj":
            return M.conj()
        if view_kind == "neg_view":
            return torch._neg_view(M)
        if view_kind == "mH":
            return M.mH
        if view_kind == "mT_conj":
            return M.mT.conj()
        return M.mH

    if view_kind == "A_H":
        A_base = SparseTensor(v_gen.clone(), row, col, (4, 4))
        A_view = A_base.H()
        A_hpd_view = SparseTensor(v_hpd.clone(), row, col, (4, 4)).H()
        v_view = A_view.values
        r_view, c_view = A_view.row_indices, A_view.col_indices
        v_hpd_view = A_hpd_view.values
        r_hpd, c_hpd = A_hpd_view.row_indices, A_hpd_view.col_indices
    else:
        v_view = _wrap_vec(v_gen)
        r_view, c_view = row, col
        v_hpd_view = _wrap_vec(v_hpd) if view_kind != "neg_view" else v_hpd.conj()
        r_hpd, c_hpd = row, col
        A_view = SparseTensor(v_view, r_view, c_view, (4, 4))
        A_hpd_view = SparseTensor(v_hpd_view, r_hpd, c_hpd, (4, 4))

    b_view = _wrap_vec(b_c)
    u0_view = _wrap_vec(torch.zeros_like(b_c) + (0.1 + 0.2j))
    M_view = _wrap_mat(M_pre)
    A_dense = _to_dense(v_view.resolve_conj().resolve_neg(), r_view, c_view, (4, 4))
    b_phys = b_view.resolve_conj().resolve_neg()
    x_ref = torch.linalg.solve(A_dense, b_phys)

    # 1. PyTorch backend solvers (including ILU preconditioner)
    x_pt = spsolve(v_view, r_view, c_view, (4, 4), b_view, backend="pytorch", method="bicgstab",
                   preconditioner="ilu" if is_scipy_available() else "jacobi", atol=1e-11)
    torch.testing.assert_close(x_pt, x_ref, rtol=1e-8, atol=1e-8)

    # 2. SciPy backend solvers (lu, bicgstab, gmres) + preconditioner M + SparseSolveFunction + solve()
    if is_scipy_available():
        for m in ("lu", "bicgstab", "gmres"):
            x_sp = spsolve(v_view, r_view, c_view, (4, 4), b_view, backend="scipy", method=m, atol=1e-11)
            # SciPy iterative solvers default to rtol=1e-5
            tol_m = 1e-8 if m == "lu" else 1e-4
            torch.testing.assert_close(x_sp, x_ref, rtol=tol_m, atol=tol_m)
        x_m = scipy_solve(v_view, r_view, c_view, (4, 4), b_view, method="gmres", M=M_view, atol=1e-11)
        torch.testing.assert_close(x_m, x_ref, rtol=1e-4, atol=1e-4)
        x_s = solve(A_view, b_view, backend="scipy")
        torch.testing.assert_close(x_s, x_ref, rtol=1e-8, atol=1e-8)
        x_fn = SparseSolveFunction.apply(v_view, r_view, c_view, (4, 4), b_view, "lu", 1e-11, 500)
        torch.testing.assert_close(x_fn, x_ref, rtol=1e-8, atol=1e-8)
        x_lu = A_view.lu().solve(b_view)
        torch.testing.assert_close(x_lu, x_ref, rtol=1e-8, atol=1e-8)

        # 3. SparseFactorization (SciPy)
        fac = A_view.factorize(backend="scipy")
        torch.testing.assert_close(fac.solve(b_view), x_ref, rtol=1e-8, atol=1e-8)
        fac.free()

        # 4. Determinant (forward & backward) and logdet
        v_det = v_gen.clone().requires_grad_(True)
        A_det_v = SparseTensor(v_det, row, col, (4, 4)).H() if view_kind == "A_H" else SparseTensor(
            _wrap_vec(v_det), row, col, (4, 4)
        )
        v_det_ref = v_view.detach().resolve_conj().resolve_neg().clone().requires_grad_(True)
        A_det_ref = SparseTensor(v_det_ref, r_view, c_view, (4, 4))
        d = A_det_v.det()
        d_ref = A_det_ref.det()
        torch.testing.assert_close(d.detach(), d_ref.detach(), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(d.detach().abs(), torch.linalg.det(A_dense).abs(), rtol=1e-9, atol=1e-9)
        (gd,) = torch.autograd.grad(d.real, (v_det,))
        assert gd is not None and torch.isfinite(gd).all()
        ld = A_view.logdet(method="lu")
        assert torch.isfinite(ld)

        # 5. Eigen / SVD / scipy_norm
        U, S, Vt = A_view.svd(k=2)
        assert S.dtype == torch.float64 and torch.isfinite(S).all()
        ev_s, _ = scipy_eigsh(v_hpd_view, r_hpd, c_hpd, (4, 4), k=2, which="LA")
        assert ev_s.dtype == torch.float64
        ev_g, _ = scipy_eigs(v_view, r_view, c_view, (4, 4), k=2, which="LM")
        assert ev_g.dtype == torch.complex128
        nrm = scipy_norm(v_view, r_view, c_view, (4, 4))
        assert nrm.dtype == torch.float64

        # 6. Nonlinear solve with lazy view u0 & matrix
        u_nl = A_view.nonlinear_solve(
            lambda u, A, rhs: A @ u - rhs, u0_view, b_view,
            tol=1e-11, atol=1e-11, linear_solver="scipy", linear_method="lu",
        )
        torch.testing.assert_close(u_nl, x_ref, rtol=1e-8, atol=1e-8)

    # 7. Batched solve, matmul, galerkin_product, eigsh, eigs
    x_bat = spsolve_batch_same_layout(
        v_view.unsqueeze(0), r_view, c_view, (4, 4), b_view.unsqueeze(0),
        method="bicgstab", atol=1e-11,
    )
    torch.testing.assert_close(x_bat[0], x_ref, rtol=1e-5, atol=1e-5)
    C_mm = A_view @ A_view
    torch.testing.assert_close(C_mm.to_dense(), A_dense @ A_dense, rtol=1e-10, atol=1e-10)
    P_view = SparseTensor(v_view, r_view, c_view, (4, 4))
    G_gal = galerkin_product(A_view, P_view)
    torch.testing.assert_close(G_gal.to_dense(), A_dense.mH @ A_dense @ A_dense, rtol=1e-10, atol=1e-10)
    ev_h, _ = A_hpd_view.eigsh(k=2, which="LA")
    assert ev_h.dtype == torch.float64
    ev_nh, _ = A_view.eigs(k=2, which="LM")
    assert ev_nh.dtype == torch.complex128

    # 8. Multigrid / PyAMG preconditioner & solve
    if is_pyamg_available():
        M_amg = amg(A_hpd_view, method="smoothed_aggregation")
        z_amg = M_amg(b_view)
        assert z_amg.shape == b_view.shape and torch.isfinite(z_amg).all()
        x_amg = spsolve(v_hpd_view, r_hpd, c_hpd, (4, 4), b_view, backend="pyamg",
                        method="smoothed_aggregation", atol=1e-10)
        A_hpd_dense = _to_dense(v_hpd_view.resolve_conj().resolve_neg(), r_hpd, c_hpd, (4, 4))
        torch.testing.assert_close(x_amg, torch.linalg.solve(A_hpd_dense, b_phys), rtol=1e-7, atol=1e-7)

    # 9. I/O: Matrix Market (.mtx) supports complex round-trip cleanly
    from torch_sla import load_mtx

    mtx_path = tmp_path / f"mat_{view_kind}.mtx"
    save_mtx(A_view, mtx_path)
    assert mtx_path.exists() and mtx_path.stat().st_size > 0
    A_mtx = load_mtx(mtx_path)
    torch.testing.assert_close(A_mtx.to_dense(), A_dense, rtol=1e-12, atol=1e-12)


def test_safetensors_io_complex_refused_and_real_lazy_views(tmp_path):
    """Safetensors writers (``save_sparse``, ``save_dsparse``,
    ``save_sparse_sharded``) cleanly refuse complex inputs at entry with
    ``TypeError`` and round-trip real tensors including lazy negative views."""
    pytest.importorskip("safetensors", reason="safetensors not installed")
    from torch_sla import (
        DSparseTensor,
        load_dsparse,
        load_sparse,
        save_dsparse,
        save_sparse,
        save_sparse_sharded,
    )
    from torch_sla.partition import Partition

    def _make_single_rank_dsparse(A_st):
        n = int(A_st.shape[0])
        part = Partition(
            partition_id=0,
            local_nodes=torch.arange(n, dtype=torch.int64),
            owned_nodes=torch.arange(n, dtype=torch.int64),
            halo_nodes=torch.empty(0, dtype=torch.int64),
            neighbor_partitions=[],
            send_indices={},
            recv_indices={},
            global_to_local=torch.arange(n, dtype=torch.int64),
            local_to_global=torch.arange(n, dtype=torch.int64),
        )
        return DSparseTensor.from_sparse_local(
            A_st, mesh=None, partition=part, axis=0, global_shape=A_st.sparse_shape
        )

    # 1. Every safetensors writer refuses complex64 & complex128 with TypeError
    for cdt in (torch.complex64, torch.complex128):
        val_c = torch.tensor([2.0 + 1.0j, 3.0 - 0.5j], dtype=cdt)
        A_c = SparseTensor(val_c, torch.tensor([0, 1]), torch.tensor([0, 1]), (2, 2))
        D_c = _make_single_rank_dsparse(A_c)

        with pytest.raises(TypeError, match="save_sparse.*complex"):
            save_sparse(A_c, tmp_path / f"bad_{cdt}.safetensors")
        with pytest.raises(TypeError, match="save_sparse.*complex"):
            A_c.save(tmp_path / f"bad_m_{cdt}.safetensors")
        with pytest.raises(TypeError, match="save_dsparse.*complex"):
            save_dsparse(D_c, tmp_path / f"bad_d_{cdt}")
        with pytest.raises(TypeError, match="save_dsparse.*complex"):
            D_c.save(tmp_path / f"bad_dm_{cdt}")
        with pytest.raises(TypeError, match="save_sparse_sharded.*complex"):
            save_sparse_sharded(A_c, tmp_path / f"bad_s_{cdt}", num_partitions=2)
        with pytest.raises(TypeError, match="save_sparse_sharded.*complex"):
            A_c.save_distributed(tmp_path / f"bad_sm_{cdt}", num_partitions=2)

    # 2. Real tensors including lazy torch._neg_view round-trip cleanly
    val_r = torch.tensor([2.5, -1.25, 3.75], dtype=torch.float64)
    val_neg = torch._neg_view(val_r)
    A_neg = SparseTensor(
        val_neg, torch.tensor([0, 0, 1]), torch.tensor([0, 1, 1]), (2, 2)
    )
    sp_path = tmp_path / "real_neg.safetensors"
    save_sparse(A_neg, sp_path)
    A_loaded = load_sparse(sp_path)
    torch.testing.assert_close(A_loaded.to_dense(), A_neg.to_dense(), rtol=0, atol=0)

    D_neg = _make_single_rank_dsparse(A_neg)
    d_dir = tmp_path / "real_neg_dsparse"
    save_dsparse(D_neg, d_dir, rank=0)
    D_loaded = load_dsparse(d_dir, rank=0, target_world_size=1)
    torch.testing.assert_close(
        D_loaded._local_tensor.to_dense(), A_neg.to_dense(), rtol=0, atol=0
    )

    sh_dir = tmp_path / "real_neg_sharded"
    save_sparse_sharded(A_neg, sh_dir, num_partitions=2)
    D_sh_loaded = load_dsparse(sh_dir, target_world_size=1)
    torch.testing.assert_close(
        D_sh_loaded._local_tensor.to_dense(), A_neg.to_dense(), rtol=0, atol=0
    )


def test_amgx_refuses_complex_all_routes(monkeypatch):
    """Every route reaching AmgX refuses complex64/complex128 at entry with
    ``TypeError`` before calling into ``torch-amgx``."""
    from torch_sla.backends import amgx_backend
    from torch_sla.backends.amgx_backend import (
        AmgXSolver,
        amgx_preconditioner,
        amgx_solve,
    )

    def _forbid_extension(*args, **kwargs):
        raise AssertionError("torch-amgx extension must not be called for complex inputs")

    monkeypatch.setattr(amgx_backend, "_load_torch_amgx", _forbid_extension)
    monkeypatch.setattr(amgx_backend, "is_amgx_available", lambda: True)
    import torch_sla.linear_solve as _ls
    monkeypatch.setattr(_ls, "is_amgx_available", lambda: True)

    row, col, _, _, v_gen, _, b_c = _tridiag_complex(4)
    for cdt in (torch.complex64, torch.complex128):
        vc = v_gen.to(cdt)
        bc = b_c.to(cdt)
        Ac = SparseTensor(vc, row, col, (4, 4))

        with pytest.raises(TypeError, match="amgx.*real"):
            spsolve(vc, row, col, (4, 4), bc, backend="amgx")
        with pytest.raises(TypeError, match="amgx.*real"):
            solve(Ac, bc, backend="amgx")
        with pytest.raises(TypeError, match="amgx.*real"):
            Ac.solve(bc, backend="amgx")
        with pytest.raises(TypeError, match="amgx.*real"):
            Ac.solve_batch(vc.unsqueeze(0), bc.unsqueeze(0), backend="amgx")
        with pytest.raises(TypeError, match="amgx.*real"):
            amgx_solve(vc, row, col, (4, 4), bc)
        with pytest.raises(TypeError, match="amgx.*real"):
            amgx_preconditioner(vc, row, col, (4, 4))
        with pytest.raises(TypeError, match="amgx.*real"):
            AmgXSolver.from_coo(vc, row, col, (4, 4), config_str="config_version=2")

        # Direct AmgXSolver.solve refusal on complex b and complex x0
        fake = object.__new__(AmgXSolver)
        fake._is_setup = True
        fake._solver = _forbid_extension
        with pytest.raises(TypeError, match="amgx.*real"):
            fake.solve(bc)
        with pytest.raises(TypeError, match="amgx.*real"):
            fake.solve(torch.ones(4, dtype=torch.float64), x0=bc)


def test_amg_preconditioner_real_hierarchy_refuses_complex_standin_amgx(monkeypatch):
    """A real ``AMGPreconditioner(backend='amgx')`` refuses complex vectors
    directly and inside complex solves before invoking the AmgX backend;
    real cross-precision casts keep their existing behaviour."""
    import torch_sla.multigrid as multigrid
    from torch_sla import amg

    calls = []

    class _StandinAmgxSolver:
        def solve(self, r):
            calls.append((r.dtype, tuple(r.shape)))
            return 0.25 * r

    def _fake_setup_amgx(val, row, col, shape, backend, options):
        return _StandinAmgxSolver(), {"config": "{}"}

    monkeypatch.setattr(multigrid, "_setup_amgx", _fake_setup_amgx)

    n = 6
    row, col, _, _, _, v_hpd, b_c = _tridiag_complex(n)
    val_r = v_hpd.real.contiguous()
    Ar64 = SparseTensor(val_r.to(torch.float64), row, col, (n, n))
    Ar32 = SparseTensor(val_r.to(torch.float32), row, col, (n, n))
    M64 = amg(Ar64, backend="amgx")
    M32 = amg(Ar32, backend="amgx")

    # Real same-precision and cross-precision casts keep exact behaviour
    br64 = torch.linspace(1.0, 2.0, n, dtype=torch.float64)
    br32 = br64.to(torch.float32)
    z64 = M64(br64)
    assert z64.dtype == torch.float64
    torch.testing.assert_close(z64, 0.25 * br64, rtol=0, atol=0)
    z64_from_32 = M64(br32)
    assert z64_from_32.dtype == torch.float64
    torch.testing.assert_close(z64_from_32, 0.25 * br32.to(torch.float64), rtol=0, atol=0)
    z32_from_64 = M32(br64)
    assert z32_from_64.dtype == torch.float32
    torch.testing.assert_close(z32_from_64, 0.25 * br64.to(torch.float32), rtol=0, atol=0)
    assert len(calls) == 3

    calls.clear()
    for M in (M64, M32):
        for cdt in (torch.complex64, torch.complex128):
            Ac = SparseTensor(v_hpd.to(cdt), row, col, (n, n))
            bc = b_c.to(cdt)
            bc2 = torch.stack([bc, 1j * bc], dim=1)
            for vec in (bc, bc.conj(), bc2, torch.zeros(n, 0, dtype=cdt)):
                with pytest.raises(TypeError, match="imaginary part would be dropped"):
                    M(vec)
            for method in ("cg", "bicgstab", "gmres", "minres"):
                with pytest.raises(TypeError, match="imaginary part would be dropped"):
                    solve(Ac, bc, backend="pytorch", method=method, preconditioner=M)
                with pytest.raises(TypeError, match="imaginary part would be dropped"):
                    solve(Ac, bc2, backend="pytorch", method=method, preconditioner=M)
    assert calls == [], f"stand-in AmgX backend must never be called, got {calls}"


def test_amg_preconditioner_real_hierarchy_refuses_complex_pyamg():
    """A real ``AMGPreconditioner(backend='pyamg')`` refuses complex vectors
    directly and inside complex solves without invoking ``_v_cycle``; real
    cross-precision casts and complex smoothed-aggregation hierarchies remain
    unchanged."""
    pytest.importorskip("pyamg")
    from torch_sla import amg

    n = 8
    row, col, _, _, _, v_hpd, b_c = _tridiag_complex(n)
    val_r = v_hpd.real.contiguous()
    Ar64 = SparseTensor(val_r.to(torch.float64), row, col, (n, n))
    Ar32 = SparseTensor(val_r.to(torch.float32), row, col, (n, n))
    M64 = amg(Ar64, backend="pyamg")
    M32 = amg(Ar32, backend="pyamg")

    # Real cross-precision casts keep exact behaviour (bitwise equal to _v_cycle)
    br64 = torch.linspace(1.0, 2.0, n, dtype=torch.float64)
    br32 = br64.to(torch.float32)
    torch.testing.assert_close(
        M64(br32), M64._impl._v_cycle(br32.to(torch.float64)), rtol=0, atol=0
    )
    torch.testing.assert_close(
        M32(br64), M32._impl._v_cycle(br64.to(torch.float32)), rtol=0, atol=0
    )

    # Spy on _v_cycle: must never be invoked for complex inputs
    invoked = []
    for M in (M64, M32):
        orig = M._impl._v_cycle

        def _spy(r, _orig=orig):
            invoked.append(r.dtype)
            return _orig(r)

        M._impl._v_cycle = _spy
        for cdt in (torch.complex64, torch.complex128):
            Ac = SparseTensor(v_hpd.to(cdt), row, col, (n, n))
            bc = b_c.to(cdt)
            bc2 = torch.stack([bc, 1j * bc], dim=1)
            for vec in (bc, bc.conj(), bc2, torch.zeros(n, 0, dtype=cdt)):
                with pytest.raises(TypeError, match="imaginary part would be dropped"):
                    M(vec)
            for method in ("cg", "bicgstab", "gmres", "minres"):
                with pytest.raises(TypeError, match="imaginary part would be dropped"):
                    solve(Ac, bc, backend="pytorch", method=method, preconditioner=M)
                with pytest.raises(TypeError, match="imaginary part would be dropped"):
                    solve(Ac, bc2, backend="pytorch", method=method, preconditioner=M)
    assert invoked == []

    # Complex hierarchy (smoothed_aggregation) with complex vector is unchanged
    for cdt in (torch.complex64, torch.complex128):
        Ac = SparseTensor(v_hpd.to(cdt), row, col, (n, n))
        bc = b_c.to(cdt)
        Mc = amg(Ac, backend="pyamg", method="smoothed_aggregation")
        zc = Mc(bc)
        assert zc.dtype == cdt and torch.isfinite(zc).all()
        torch.testing.assert_close(
            Mc(bc.conj()), Mc(bc.conj().resolve_conj()), rtol=0, atol=0
        )
        assert Mc(br64).dtype == cdt
        x = solve(Ac, bc, backend="pytorch", method="cg", preconditioner=Mc,
                  atol=1e-6 if cdt == torch.complex64 else 1e-12)
        x_ref = torch.linalg.solve(Ac.to_dense(), bc)
        tol = 1e-4 if cdt == torch.complex64 else 1e-10
        torch.testing.assert_close(x, x_ref, rtol=tol, atol=tol)


@pytest.mark.cuda
def test_amg_preconditioner_real_hierarchy_refuses_complex_cuda():
    """On CUDA, real AMG hierarchies (PyAMG and, when available, AmgX) refuse
    complex vectors directly and inside complex solves with ``TypeError``."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from torch_sla import amg
    from torch_sla.backends.amgx_backend import is_amgx_available
    from torch_sla.backends.pyamg_backend import is_pyamg_available

    backends = []
    if is_pyamg_available():
        backends.append("pyamg")
    if is_amgx_available():
        backends.append("amgx")
    if not backends:
        pytest.skip("neither pyamg nor torch-amgx available")

    n = 8
    row, col, _, _, _, v_hpd, b_c = _tridiag_complex(n)
    row_g, col_g = row.cuda(), col.cuda()
    Ar = SparseTensor(v_hpd.real.contiguous().cuda(), row_g, col_g, (n, n))
    Ac = SparseTensor(v_hpd.cuda(), row_g, col_g, (n, n))
    bc = b_c.cuda()
    br = torch.ones(n, dtype=torch.float64, device="cuda")

    for bk in backends:
        M = amg(Ar, backend=bk)
        try:
            assert M(br).dtype == torch.float64
            assert M(br.float()).dtype == torch.float64
            with pytest.raises(TypeError, match="imaginary part would be dropped"):
                M(bc)
            with pytest.raises(TypeError, match="imaginary part would be dropped"):
                solve(Ac, bc, backend="pytorch", method="cg", preconditioner=M)
        finally:
            M.free()


def test_real_preconditioners_and_cast_sites_refuse_complex(monkeypatch):
    """Every other preconditioner, coarse solver, cached operator, and solver
    entry cast site refuses complex inputs on real operators with ``TypeError``
    instead of silently dropping imaginary parts."""
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from torch_sla.backends import pyamg_backend, pytorch_backend, scipy_backend
    from torch_sla.backends.pardiso_backend import PardisoCholesky
    from torch_sla.backends.pytorch_backend import (
        CachedSparseMatrix,
        MixedPrecisionMatrix,
        _wrap_mixed_precision,
        amg_preconditioner_f32,
        ilu0_preconditioner,
        jacobi_preconditioner,
        pcg_solve_mixed_precision,
        pcg_solve_optimized,
        polynomial_preconditioner_f32,
    )

    n = 6
    row, col, _, _, _, v_hpd, b_c = _tridiag_complex(n)
    val_r = v_hpd.real.contiguous()
    br = torch.linspace(1.0, 2.0, n, dtype=torch.float64)
    bc = b_c.to(torch.complex128)
    A_real = CachedSparseMatrix(val_r, row, col, (n, n))
    A_cplx = CachedSparseMatrix(v_hpd, row, col, (n, n))

    # 1. PyAMGHierarchy.v_cycle / __call__ / pyamg_solve (when pyamg installed)
    if pyamg_backend.is_pyamg_available():
        H = pyamg_backend.pyamg_preconditioner(val_r, row, col, (n, n))
        assert H(br.float()).dtype == torch.float64
        with pytest.raises(TypeError, match="imaginary part would be dropped"):
            H(bc)
        with pytest.raises(TypeError, match="imaginary part would be dropped"):
            H.v_cycle(torch.stack([bc, bc], dim=1))
        with pytest.raises(TypeError, match="imaginary part would be dropped"):
            pyamg_backend.pyamg_solve(val_r, row, col, (n, n), bc, hierarchy=H)

    # 2. _ScaledLU.solve coarse solver
    A_csc = sp.coo_matrix(
        (val_r.numpy(), (row.numpy(), col.numpy())), shape=(n, n)
    ).tocsc()
    scaled_lu = pyamg_backend._ScaledLU(spla.splu(A_csc), np.ones(n, dtype=np.float64))
    assert np.allclose(A_csc @ scaled_lu.solve(br.numpy()), br.numpy())
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        scaled_lu.solve(bc.numpy())

    # 3. ilu0_preconditioner (pure-Python path and spilu fallback)
    M_ilu = ilu0_preconditioner(A_real)
    assert M_ilu(br).dtype == torch.float64
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        M_ilu(bc)

    real_np_full = np.full
    full_calls = [0]

    def _fail_second_full(*args, **kwargs):
        full_calls[0] += 1
        if full_calls[0] == 2:
            raise RuntimeError("force spilu fallback")
        return real_np_full(*args, **kwargs)

    monkeypatch.setattr(np, "full", _fail_second_full)
    M_ilu_fb = ilu0_preconditioner(A_real)
    monkeypatch.setattr(np, "full", real_np_full)
    assert M_ilu_fb(br).dtype == torch.float64
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        M_ilu_fb(bc)

    # 4. Mixed-precision float32/float64 preconditioners and solver
    M_mp = _wrap_mixed_precision(jacobi_preconditioner(
        CachedSparseMatrix(val_r.float(), row, col, (n, n))
    ))
    assert M_mp(br).dtype == torch.float64
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        M_mp(bc)

    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        polynomial_preconditioner_f32(A_cplx)
    M_poly32 = polynomial_preconditioner_f32(A_real)
    assert M_poly32(br).dtype == torch.float64
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        M_poly32(bc)

    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        amg_preconditioner_f32(A_cplx)
    M_amg32 = amg_preconditioner_f32(A_real)
    assert M_amg32(br).dtype == torch.float64
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        M_amg32(bc)

    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        MixedPrecisionMatrix(v_hpd, row, col, (n, n))
    MPM = MixedPrecisionMatrix(val_r, row, col, (n, n))
    assert MPM.matvec(br).dtype == torch.float64
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        MPM.matvec(bc)

    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        pcg_solve_mixed_precision(A_cplx, br)
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        pcg_solve_mixed_precision(A_real, bc)
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        pcg_solve_mixed_precision(A_real, br, x0=bc)
    assert pcg_solve_mixed_precision(A_real, br).converged

    # 5. pcg_solve_optimized direct call with preconditioner returning complex
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        pcg_solve_optimized(A_real, br, preconditioner=lambda r: r.to(torch.complex128))

    # 6. PardisoCholesky.refactor on real factor with complex data
    fake_pd = object.__new__(PardisoCholesky)
    fake_pd.dtype = np.dtype(np.float64)
    with pytest.raises(TypeError, match="complex values need complex factors"):
        fake_pd.refactor(bc.numpy())

    # 7. scipy_solve direct call with real matrix and complex b / M
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        scipy_backend.scipy_solve(val_r, row, col, (n, n), bc)
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        scipy_backend.scipy_solve(
            val_r, row, col, (n, n), br, method="cg",
            M=torch.eye(n, dtype=torch.complex128),
        )

    # 8. spsolve initial guess x0 complex on real system (real precision cast stays ok)
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        spsolve(val_r, row, col, (n, n), br, backend="pytorch", method="cg", x0=bc)
    x_from_f32_x0 = spsolve(
        val_r, row, col, (n, n), br, backend="pytorch", method="cg", x0=br.float()
    )
    assert x_from_f32_x0.dtype == torch.float64

    # 9. distributed make_preconditioner('amgx') apply_amgx refuses complex r
    import sys
    import types
    from torch_sla.distributed.solve import make_preconditioner

    amgx_calls = []

    class _FakeAmgxCfg:
        def __init__(self, **kwargs):
            pass

    class _FakeAmgxSlv:
        def __init__(self, cfg, device=None):
            pass

        def setup_csr(self, crow, ccol, cval, n_rows):
            pass

        def solve(self, r):
            amgx_calls.append(r.dtype)
            return r

    fake_mod = types.ModuleType("torch_amgx")
    fake_mod.Config = _FakeAmgxCfg
    fake_mod.Solver = _FakeAmgxSlv
    monkeypatch.setitem(sys.modules, "torch_amgx", fake_mod)

    dummy_part = types.SimpleNamespace(owned_nodes=torch.arange(n))
    dummy_D = types.SimpleNamespace(
        _spec=types.SimpleNamespace(placement=types.SimpleNamespace(partition=dummy_part)),
        _local_tensor=SparseTensor(val_r, row, col, (n, n)),
    )
    apply_amgx = make_preconditioner(dummy_D, "amgx")
    assert apply_amgx(br).dtype == torch.float64
    assert len(amgx_calls) == 1
    amgx_calls.clear()
    with pytest.raises(TypeError, match="imaginary part would be dropped"):
        apply_amgx(bc)
    assert amgx_calls == []
