"""cuDSS with nvmath-python 1.0, and complex symmetric (non-Hermitian) matrices.

Three defects are pinned here:

* ``nvmath.bindings.cudss.matrix_create_csr`` gained an ``offset_type``
  argument in nvmath-python 1.0; the backend called it with the earlier
  twelve arguments and every cuDSS solve raised ``TypeError``.
* The adjoint of a solve is ``A^H lambda = dL/dx``. For a matrix typed
  ``symmetric`` the backward pass reused ``A``; that is ``A^H`` only for real
  or Hermitian matrices. A complex symmetric matrix (``A == A^T`` but not
  ``A^H``, e.g. a time-harmonic wave operator with absorbing terms) got a
  wrong gradient.
* ``solve`` derived "SPD" from ``A == A^T`` and a Gershgorin test on the real
  part of the diagonal. A complex symmetric, diagonally dominant matrix
  passed both, was factorised with Cholesky as if Hermitian positive
  definite, and returned the solution of another matrix.

The first and the third are checked on the CPU (a stand-in binding; the
method ``solve`` reports); the solves and gradients themselves need CUDA
and cuDSS.
"""
from __future__ import annotations

import pytest
import torch

from torch_sla import SparseTensor
from torch_sla.backends import is_cudss_available, nvmath_backend


# =====================================================================
# matrix_create_csr across nvmath releases (no CUDA needed)
# =====================================================================

class _IndexBase:
    class ZERO:
        value = 0


def _fake_binding(n_args, log):
    """A stand-in for ``nvmath.bindings.cudss`` whose ``matrix_create_csr``
    takes exactly ``n_args`` positional arguments, as the compiled binding
    does, and records them."""

    def matrix_create_csr(*args):
        if len(args) != n_args:
            raise TypeError(
                f"matrix_create_csr() takes exactly {n_args} positional arguments ({len(args)} given)")
        log.append(args)
        return 1234

    class Binding:
        IndexBase = _IndexBase

    Binding.matrix_create_csr = staticmethod(matrix_create_csr)
    return Binding


def _csr_arrays():
    crow = torch.tensor([0, 1, 2], dtype=torch.int32)
    ccol = torch.tensor([0, 1], dtype=torch.int32)
    cval = torch.tensor([2.0, 3.0], dtype=torch.float64)
    return crow, ccol, cval


@pytest.mark.parametrize("n_args", [12, 13])
def test_create_csr_matches_the_binding(monkeypatch, n_args):
    """The helper calls the binding with the number of arguments it takes:
    one integer type before nvmath-python 1.0, ``offset_type`` and
    ``index_type`` from 1.0 on; the other arguments keep their places."""
    monkeypatch.setattr(nvmath_backend, "_csr_takes_offset_type", None)
    log = []
    binding = _fake_binding(n_args, log)
    crow, ccol, cval = _csr_arrays()
    int32, value_type, mtype, mview = nvmath_backend.CUDA_R_32I, nvmath_backend.CUDA_R_64F, 7, 9
    for _ in range(3):                                   # the decision is remembered
        desc = nvmath_backend._create_csr(binding, 2, 2, 2, crow, ccol, cval, value_type, mtype, mview)
        assert desc == 1234
    assert len(log) == 3
    head = (2, 2, 2, crow.data_ptr(), 0, ccol.data_ptr(), cval.data_ptr())
    types = (int32, int32) if n_args == 13 else (int32,)
    for args in log:
        assert args == head + types + (value_type, mtype, mview, 0)
    assert nvmath_backend._csr_takes_offset_type is (n_args == 13)


def test_create_csr_does_not_hide_a_real_type_error(monkeypatch):
    """Once the 13-argument form has worked, a ``TypeError`` from the binding
    is an error of the call, not a signature to fall back from."""
    monkeypatch.setattr(nvmath_backend, "_csr_takes_offset_type", True)

    class Binding:
        IndexBase = _IndexBase

        @staticmethod
        def matrix_create_csr(*args):
            raise TypeError("an integer is required")

    crow, ccol, cval = _csr_arrays()
    with pytest.raises(TypeError, match="an integer is required"):
        nvmath_backend._create_csr(Binding, 2, 2, 2, crow, ccol, cval, nvmath_backend.CUDA_R_64F, 0, 0)


# =====================================================================
# Complex matrices: which method solve() selects (no CUDA needed)
# =====================================================================

def _tridiagonal(kind, theta, device="cpu", n=60):
    """A complex tridiagonal matrix whose entries depend on ``theta``:
    ``symmetric`` (not Hermitian), ``hermitian`` (positive definite) or
    ``general``; strictly diagonally dominant with a positive real diagonal
    in every case."""
    i = torch.arange(n, device=device)
    row = torch.cat([i, i[:-1], i[1:]])
    col = torch.cat([i, i[1:], i[:-1]])
    ramp = torch.linspace(0.5, 1.5, n - 1, dtype=torch.float64, device=device)
    diag = (3.0 + 0.2 * torch.arange(n, device=device, dtype=torch.float64)).to(torch.complex128)
    if kind == "symmetric":
        diag = diag + 0.7j
        upper = (ramp * (1.0 + 0.5j)) * theta
        lower = upper
    elif kind == "hermitian":
        upper = (ramp * (0.6 + 0.4j)) * theta
        lower = upper.conj()
    else:
        diag = diag + 0.3j
        upper = (ramp * (1.0 + 0.5j)) * theta
        lower = (ramp * (-0.4 + 0.9j)) * theta.conj() + 0.1 * theta
    return torch.cat([diag, upper, lower]), row, col, n


def _rhs(n, device="cpu"):
    return torch.linspace(1.0, 2.0, n, dtype=torch.float64, device=device).to(torch.complex128) * (1.0 - 0.3j)


def _dense_solution(val, row, col, n, b):
    dense = torch.zeros(n, n, dtype=val.dtype, device=val.device).index_put_((row, col), val, accumulate=True)
    return torch.linalg.solve(dense, b)


def test_complex_symmetric_is_not_reported_as_spd(capsys):
    """``solve`` must not treat a complex symmetric, diagonally dominant
    matrix as positive definite (Cholesky and CG need a Hermitian matrix)."""
    theta = torch.tensor(0.8 + 0.3j, dtype=torch.complex128)
    val, row, col, n = _tridiagonal("symmetric", theta)
    A = SparseTensor(val, row, col, (n, n))
    assert bool(A.is_symmetric()) and not bool(A.is_hermitian())
    assert bool(A.is_positive_definite())            # the Gershgorin test alone says yes
    b = _rhs(n)
    x = A.solve(b, verbose=True)
    printed = capsys.readouterr().out
    assert "symmetric=True" in printed and "spd=False" in printed, printed
    exact = _dense_solution(val, row, col, n, b)
    assert float((x - exact).abs().max() / exact.abs().max()) < 1e-10
    x = A.solve_batch(val[None], b[None])[0]
    assert float((x - exact).abs().max() / exact.abs().max()) < 1e-10


def test_real_spd_is_still_reported_as_spd(capsys):
    """The real case is unchanged."""
    n = 40
    i = torch.arange(n)
    row = torch.cat([i, i[:-1], i[1:]])
    col = torch.cat([i, i[1:], i[:-1]])
    val = torch.cat([torch.full((n,), 2.5), torch.full((2 * (n - 1),), -1.0)]).to(torch.float64)
    A = SparseTensor(val, row, col, (n, n))
    b = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    x = A.solve(b, verbose=True)
    assert "spd=True" in capsys.readouterr().out
    assert float((A @ x - b).abs().max()) < 1e-10


# =====================================================================
# The solves and their gradients on cuDSS
# =====================================================================

needs_cudss = pytest.mark.skipif(not (torch.cuda.is_available() and is_cudss_available()),
                                 reason="needs CUDA and cuDSS (nvmath-python)")

_METHODS = {"symmetric": [{}, {"method": "ldlt"}, {"method": "lu"}],
            "hermitian": [{}, {"method": "lu"}],
            "general": [{}, {"method": "lu"}]}


@needs_cudss
@pytest.mark.parametrize("kind", ["symmetric", "hermitian", "general"])
def test_complex_solves_on_cudss(kind):
    """The solution against a dense solve, through every cuDSS entry point
    that applies to the matrix, and through the default backend on CUDA."""
    theta = torch.tensor(0.8 + 0.3j, dtype=torch.complex128, device="cuda")
    val, row, col, n = _tridiagonal(kind, theta, "cuda")
    A = SparseTensor(val, row, col, (n, n))
    b = _rhs(n, "cuda")
    exact = _dense_solution(val, row, col, n, b)
    for kwargs in [{}] + [dict(backend="cudss", **extra) for extra in _METHODS[kind]]:
        x = A.solve(b, **kwargs)
        assert x.is_cuda
        assert float((x - exact).abs().max() / exact.abs().max()) < 1e-10, (kind, kwargs)


def _loss(kind, theta, device, **kwargs):
    val, row, col, n = _tridiagonal(kind, theta, device)
    x = SparseTensor(val, row, col, (n, n)).solve(_rhs(n, device), **kwargs)
    w = torch.linspace(-1.0, 1.0, n, dtype=torch.float64, device=device).to(torch.complex128) * (0.5 + 1.0j)
    return (x * w).sum().abs() ** 2


@needs_cudss
@pytest.mark.parametrize("kind", ["symmetric", "hermitian", "general"])
def test_complex_gradients_on_cudss(kind):
    """The gradient of a real loss with respect to a complex parameter of
    the matrix (``d/dRe + i d/dIm``), against central differences and
    against the CPU backend. The ``symmetric`` case is the one the adjoint
    got wrong."""
    base = torch.tensor(0.8 + 0.3j, dtype=torch.complex128)
    h = 1e-6
    theta_cpu = base.clone().requires_grad_(True)
    _loss(kind, theta_cpu, "cpu", backend="scipy").backward()
    reference = complex(theta_cpu.grad)
    for extra in _METHODS[kind]:
        kwargs = dict(backend="cudss", **extra)
        theta = base.clone().cuda().requires_grad_(True)
        _loss(kind, theta, "cuda", **kwargs).backward()
        grad = complex(theta.grad)
        with torch.no_grad():
            t0 = base.cuda()
            d_re = (_loss(kind, t0 + h, "cuda", **kwargs) - _loss(kind, t0 - h, "cuda", **kwargs)) / (2 * h)
            d_im = (_loss(kind, t0 + 1j * h, "cuda", **kwargs)
                    - _loss(kind, t0 - 1j * h, "cuda", **kwargs)) / (2 * h)
        differences = complex(d_re, d_im)
        assert abs(grad - differences) < 1e-5 * abs(differences), (kind, kwargs, grad, differences)
        assert abs(grad - reference) < 1e-8 * abs(reference), (kind, kwargs, grad, reference)


@needs_cudss
def test_complex_symmetric_indefinite_with_several_right_hand_sides():
    """A complex symmetric indefinite system (a shifted operator), the type
    the default method on CUDA sends to LDL^T, with a matrix right-hand side."""
    n = 80
    i = torch.arange(n, device="cuda")
    row = torch.cat([i, i[:-1], i[1:]])
    col = torch.cat([i, i[1:], i[:-1]])
    diag = torch.full((n,), 2.0 - 2.6 + 0.3j, dtype=torch.complex128, device="cuda")     # indefinite real part
    off = torch.full((n - 1,), -1.0 + 0.1j, dtype=torch.complex128, device="cuda")
    val = torch.cat([diag, off, off])
    A = SparseTensor(val, row, col, (n, n))
    assert A.detect_matrix_type() == "symmetric"
    b = torch.randn(n, 3, dtype=torch.complex128, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    x = A.solve(b, backend="cudss")
    dense = torch.zeros(n, n, dtype=torch.complex128, device="cuda").index_put_((row, col), val, accumulate=True)
    exact = torch.linalg.solve(dense, b)
    assert float((x - exact).abs().max() / exact.abs().max()) < 1e-10
