"""Systems AMG: ``torch_sla.amg(A, block_size=..., near_null_space=...)``.

Smoothed aggregation of whole nodes with a near-null space (PyAMG), checked on
three-dimensional systems discretized with trilinear hexahedra, the unknowns of
a node numbered together: linear elasticity (near-null space: the rigid-body
modes) and the vector Laplacian in the form ``(alpha curl u, curl v) + (alpha
div u, div v)`` with a jump in ``alpha``, which couples the components. The
tests check properties of the operator -- symmetry and ``lambda(BA)`` in
``(0, 1]`` on a full basis, interpolation of the near-null space, agreement
of the CPU and CUDA cycles -- and compare systems AMG with scalar AMG by a
wide margin, never against a fixed iteration count.
"""
from __future__ import annotations

import types

import numpy as np
import pytest
import scipy.sparse as sp
import torch

import torch_sla
from torch_sla import amg
from torch_sla.backends import is_pyamg_available
from torch_sla.backends.pytorch_backend import CachedSparseMatrix, pcg_solve_optimized
from torch_sla.multigrid import _resolve_backend

needs_pyamg = pytest.mark.skipif(
    not is_pyamg_available(),
    reason="pyamg is an optional dependency; install with `pip install pyamg`.")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DT = torch.float64


# ---------------------------------------------------------------------- #
# Problems: Q1 hexahedra on n^3 cells of the unit cube, 3 unknowns per node
# ---------------------------------------------------------------------- #
def _element_forms():
    """24 x 24 element matrices on the unit cube (unknown ``3 a + i``): the
    integrals of ``d_i phi_a d_j phi_b`` combined into the forms below."""
    g = np.array([0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0)])
    corners = np.array([(i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1)], float)
    points = np.array([(x, y, z) for z in g for y in g for x in g])
    value = corners[None] * points[:, None] + (1 - corners[None]) * (1 - points[:, None])
    grad = np.empty_like(value)
    for d in range(3):
        e, f = [k for k in range(3) if k != d]
        grad[:, :, d] = (2 * corners[None, :, d] - 1) * value[:, :, e] * value[:, :, f]
    G = np.einsum("qai,qbj->aibj", grad, grad) / len(points)
    lap = np.einsum("ij,ab->aibj", np.eye(3), np.einsum("aibi->ab", G))
    forms = {"sym": lap + G.transpose(0, 3, 2, 1), "div": G,
             "curl": lap - G.transpose(0, 3, 2, 1)}
    return {k: v.reshape(24, 24) for k, v in forms.items()}, corners.astype(int)


def system(n, kind, clamp=True, contrast=1e6):
    """``(A, coords)``: elasticity (E = 1, nu = 0.3, clamped at ``x = 0`` unless
    ``clamp=False``) or the curl-div form with ``alpha = contrast`` on every
    other cell of a 2 x 2 x 2 checkerboard (Dirichlet on the boundary)."""
    forms, corners = _element_forms()
    e = np.arange(n)
    ez, ey, ex = (a.ravel() for a in np.meshgrid(e, e, e, indexing="ij"))
    m = n + 1
    nodes = ((ex[:, None] + corners[:, 0]) + m * ((ey[:, None] + corners[:, 1])
                                                  + m * (ez[:, None] + corners[:, 2])))
    dofs = (3 * nodes[:, :, None] + np.arange(3)).reshape(-1, 24)
    if kind == "elasticity":
        nu = 0.3
        K = forms["sym"] / (2 * (1 + nu)) + forms["div"] * nu / ((1 + nu) * (1 - 2 * nu))
        values = np.broadcast_to(K, (n ** 3, 24, 24)) / n
    else:
        odd = (ex * 2 // n + ey * 2 // n + ez * 2 // n) % 2 == 1
        alpha = np.where(odd, contrast, 1.0)
        values = alpha[:, None, None] * (forms["curl"] + forms["div"])[None] / n
    rows = np.broadcast_to(dofs[:, :, None], values.shape).ravel()
    cols = np.broadcast_to(dofs[:, None, :], values.shape).ravel()
    A = sp.coo_matrix((values.ravel(), (rows, cols)), shape=(3 * m ** 3,) * 2).tocsr()
    g = np.arange(m) / n
    gz, gy, gx = np.meshgrid(g, g, g, indexing="ij")
    xyz = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    if kind != "elasticity":
        free = ((xyz > 0) & (xyz < 1 - 0.5 / n)).all(axis=1)
    else:
        free = xyz[:, 0] > 0 if clamp else np.ones(len(xyz), bool)
    keep = (3 * np.flatnonzero(free)[:, None] + np.arange(3)).ravel()
    return A[keep][:, keep].tocsr(), xyz[free]


def rigid_body_modes(coords):
    x, y, z = (coords - coords.mean(axis=0)).T
    B = np.zeros((3 * len(coords), 6))
    for i in range(3):
        B[i::3, i] = 1.0
    B[0::3, 3], B[1::3, 3] = -y, x
    B[1::3, 4], B[2::3, 4] = -z, y
    B[0::3, 5], B[2::3, 5] = z, -x
    return B


def coo(A, device="cpu"):
    c = A.tocoo()
    row, col = (torch.from_numpy(i.astype(np.int64)).to(device) for i in (c.row, c.col))
    return torch.from_numpy(c.data).to(device), row, col, A.shape


def full_basis(M, n):
    return M(torch.eye(n, dtype=DT)).cpu()


def spectrum(A, B):
    L = torch.linalg.cholesky((B + B.T) / 2)
    return torch.linalg.eigvalsh(L.T @ torch.from_numpy(A.toarray()) @ L)


def pcg_iterations(A, M):
    T = coo(A)
    b = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(0))
    run = pcg_solve_optimized(CachedSparseMatrix(*T), b / b.norm(), atol=0.0, rtol=1e-8,
                              maxiter=2000, preconditioner=M)
    assert run.converged
    return run.num_iters


# ---------------------------------------------------------------------- #
# Arguments (no PyAMG needed)
# ---------------------------------------------------------------------- #
def test_systems_arguments_raise_before_any_setup():
    A, xyz = system(2, "elasticity")
    B = rigid_body_modes(xyz)
    n = A.shape[0]
    with pytest.raises(ValueError, match="does not divide"):
        amg(A, block_size=5)
    for bad in (0, -3, 1.5, True):
        with pytest.raises(ValueError, match="block_size must be a positive integer"):
            amg(A, block_size=bad)
    with pytest.raises(ValueError, match="smoothed aggregation"):
        amg(A, method="ruge_stuben", block_size=3)
    with pytest.raises(ValueError, match="smoothed aggregation"):
        amg(A, method="ruge_stuben", near_null_space=B)
    with pytest.raises(ValueError, match=rf"shape \[{n}, m\]"):
        amg(A, block_size=3, near_null_space=B[:-3])
    with pytest.raises(ValueError, match=rf"shape \[{n}, m\]"):
        amg(A, block_size=3, near_null_space=np.zeros((n, 0)))
    with pytest.raises(ValueError, match="finite"):
        amg(A, block_size=3, near_null_space=np.full((n, 1), np.nan))
    with pytest.raises(TypeError, match="once"):
        amg(A, block_size=3, near_null_space=B, B=B)
    with pytest.raises(TypeError, match="numeric"):
        amg(A, block_size=3, near_null_space=np.full((n, 1), "x"))
    # complex vectors for a real matrix would lose their imaginary part
    for complex_modes in (B * (1 + 1j), torch.from_numpy(B).to(torch.complex128)):
        with pytest.raises(TypeError, match="complex"):
            amg(A, block_size=3, near_null_space=complex_modes)
    # AmgX: no block systems through torch-amgx, said before anything else
    for options in ({"block_size": 3}, {"near_null_space": B}):
        with pytest.raises(NotImplementedError, match="block_dimx = block_dimy = 1"):
            amg(A, backend="amgx", **options)
    with pytest.raises(ValueError, match="block_size must be a positive integer"):
        amg(A, backend="amgx", block_size=0)
    # the defaults of the systems options are taken (the matrix here is not on CUDA)
    for options in ({}, {"block_size": 1}, {"block_size": None}, {"near_null_space": None},
                    {"B": None}):
        with pytest.raises(ValueError, match="CUDA"):
            amg(A, backend="amgx", **options)


def test_auto_takes_pyamg_for_systems(monkeypatch):
    """``backend="auto"`` would take AmgX for a CUDA matrix; with systems
    options it takes PyAMG, which has them."""
    from torch_sla.backends import amgx_backend
    monkeypatch.setattr(amgx_backend, "is_amgx_available", lambda: True)
    cuda_matrix = types.SimpleNamespace(is_cuda=True, dtype=DT)
    assert _resolve_backend("auto", cuda_matrix, {}) == "amgx"
    assert _resolve_backend("auto", cuda_matrix, {"block_size": 1}) == "amgx"
    assert _resolve_backend("auto", cuda_matrix, {"block_size": 3}) == "pyamg"
    assert _resolve_backend("auto", cuda_matrix, {"near_null_space": np.ones(3)}) == "pyamg"
    assert _resolve_backend("auto", cuda_matrix, {"B": np.ones(3)}) == "pyamg"


# ---------------------------------------------------------------------- #
# The hierarchy and the cycle
# ---------------------------------------------------------------------- #
@needs_pyamg
def test_options_and_levels_of_a_system():
    A, xyz = system(4, "elasticity")
    B = rigid_body_modes(xyz)
    M = amg(A, block_size=3, near_null_space=torch.from_numpy(B))
    info = M.info()
    assert M.backend == "pyamg"
    assert info["options"]["method"] == "smoothed_aggregation"
    assert info["options"]["block_size"] == 3 and info["options"]["near_null_space"] == 6
    # aggregates of whole nodes, six coarse unknowns (the modes) per aggregate
    assert len(info["levels"]) >= 2 and all(rows % 6 == 0 for rows in info["levels"][1:])
    # PyAMG's own name B gives the same cycle; without it, the constants of each component
    r = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(1))
    assert torch.equal(M(r), amg(A, method="smoothed_aggregation", block_size=3, B=B)(r))
    C = amg(A, block_size=3)
    assert C.options["near_null_space"] is None
    assert all(rows % 3 == 0 for rows in C.info()["levels"][1:])


@needs_pyamg
def test_interpolation_reproduces_the_rigid_body_modes():
    """Without Dirichlet conditions ``A B = 0`` for the rigid-body modes ``B``,
    and smoothed aggregation interpolates them exactly: ``B`` lies in the range
    of the first interpolation. Scalar aggregation does not capture the
    rotations."""
    A, xyz = system(4, "elasticity", clamp=False)
    B = rigid_body_modes(xyz)
    assert np.abs(A @ B).max() < 1e-12 * np.abs(A).max()

    def distance_to_range(M):
        P = M._impl.levels[0].P.to_dense()
        Q, _ = torch.linalg.qr(P)
        Bt = torch.from_numpy(B)
        return float((Bt - Q @ (Q.T @ Bt)).norm() / Bt.norm())

    assert distance_to_range(amg(A, block_size=3, near_null_space=B)) < 1e-10
    assert distance_to_range(amg(A, method="smoothed_aggregation")) > 1e-2


@needs_pyamg
@pytest.mark.parametrize("kind", ["elasticity", "curl-div"])
def test_systems_cycle_is_spd(kind):
    A, xyz = system(3 if kind == "elasticity" else 4, kind)
    modes = rigid_body_modes(xyz) if kind == "elasticity" else None
    M = amg(A, block_size=3, near_null_space=modes)
    B = full_basis(M, A.shape[0])  # the matrix of the cycle
    assert float((B - B.T).abs().max()) <= 1e-12 * float(B.abs().max())
    lam = spectrum(A, B)
    assert lam.min() > 0 and lam.max() <= 1 + 1e-10
    r = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(2))
    assert torch.equal(M(r), M(r))


@needs_pyamg
def test_lazy_conjugate_values_on_the_block_path():
    """A lazy conjugate view of the values (``val.conj()``, which ``.numpy()``
    refuses) gives the cycle of the resolved values."""
    A, _ = system(2, "elasticity")
    K = sp.tril(A, -1)
    H = (A + 0.1j * (K - K.T)).tocsr()  # Hermitian, the pattern of A
    val, row, col, shape = coo(H)
    lazy = val.conj()
    assert lazy.is_conj()
    r = torch.randn(shape[0], dtype=torch.complex128, generator=torch.Generator().manual_seed(4))
    M = amg((lazy, row, col, shape), block_size=3)
    assert torch.equal(M(r), amg((lazy.resolve_conj(), row, col, shape), block_size=3)(r))


@needs_pyamg
def test_systems_amg_needs_far_fewer_iterations_than_scalar_amg():
    """Elasticity: systems AMG against smoothed aggregation of single unknowns
    and against classical AMG of each component's block (the off-diagonal
    blocks dropped); the curl-div form with a jump of 1e6, whose jumps couple
    the components, against the component-wise AMG."""
    A, xyz = system(8, "elasticity")
    systems = pcg_iterations(A, amg(A, block_size=3, near_null_space=rigid_body_modes(xyz)))
    scalar = pcg_iterations(A, amg(A, method="smoothed_aggregation"))
    parts = [amg(A[c::3, c::3].tocsr()) for c in range(3)]

    def component_wise(r):
        z = torch.empty_like(r)
        for c, Mc in enumerate(parts):
            z[c::3] = Mc(r[c::3])
        return z

    assert systems < 0.5 * scalar and systems < 0.5 * pcg_iterations(A, component_wise)

    A, _ = system(8, "curl-div")
    parts = [amg(A[c::3, c::3].tocsr()) for c in range(3)]
    assert pcg_iterations(A, amg(A, block_size=3)) < 0.8 * pcg_iterations(A, component_wise)


@needs_pyamg
@needs_cuda
def test_systems_cycle_on_cuda_matches_cpu():
    A, xyz = system(3, "elasticity")
    B = rigid_body_modes(xyz)
    M = amg(coo(A, "cuda"), block_size=3, near_null_space=B)
    assert M.device.type == "cuda" and M.backend == "pyamg"
    r = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(3))
    z = M(r.cuda())
    z_cpu = amg(A, block_size=3, near_null_space=B)(r)
    assert float((z.cpu() - z_cpu).abs().max()) <= 1e-12 * float(z_cpu.abs().max())
    assert torch_sla.amg(coo(A, "cuda"), block_size=3).backend == "pyamg"
