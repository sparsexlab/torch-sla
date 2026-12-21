#!/usr/bin/env python
"""Systems AMG: ``torch_sla.amg(A, block_size=3, near_null_space=B)`` against scalar AMG.

Three-dimensional systems of PDEs, discretized with trilinear (Q1) hexahedral
elements on ``n^3`` cells of the unit cube, with the three unknowns of a node
numbered together (``u_x, u_y, u_z`` of node 0, then of node 1, ...):

``elasticity``
    Linear elasticity, ``(2 mu eps(u), eps(v)) + (lambda div u, div v)``, with
    Young's modulus 1 and Poisson's ratio 0.3, clamped on the face ``x = 0``.
    Near-null space: the six rigid-body modes.
``elasticity-jump``
    The same with Young's modulus 1e4 on every other cell of a 4 x 4 x 4
    checkerboard.
``curl-div-jump``
    The vector Laplacian in the form ``(alpha curl u, curl v) + (alpha div u,
    div v)`` with ``alpha`` = 1e6 on every other cell of a 4 x 4 x 4
    checkerboard and 1 elsewhere, Dirichlet conditions on the whole boundary.
    For a constant ``alpha`` it is the vector Laplacian ``(alpha grad u, grad
    v)`` (the components are uncoupled); the jumps of ``alpha`` couple them.
    This is the structure of the vector auxiliary matrices of auxiliary-space
    preconditioners (Hiptmair and Xu, SIAM J. Numer. Anal. 45, 2007).
    Near-null space: the constant vector of each component.
``vector-laplacian-jump``
    ``(alpha grad u, grad v)`` with the same ``alpha``: uncoupled components,
    for which component-wise scalar AMG is already the right method; it
    shows whether systems AMG stays level under refinement.

Preconditioners, all one V-cycle of ``torch_sla.amg`` (PyAMG backend, l1-Jacobi):

``systems``
    smoothed aggregation of nodes with the near-null space,
    ``amg(A, block_size=3, near_null_space=B)``;
``systems, constants``
    the same with PyAMG's default near-null space, the constant vector of
    each component, ``amg(A, block_size=3)`` (for elasticity: no rotations);
``component-wise``
    one classical AMG per component, applied to the diagonal block of that
    component (``amg(A[c::3, c::3])``), the off-diagonal blocks ignored;
``scalar RS``, ``scalar SA``
    classical AMG and smoothed aggregation of the whole matrix as a scalar
    one, ``amg(A)`` and ``amg(A, method="smoothed_aggregation")``;
``amgx (scalar)`` (CUDA, torch-amgx)
    ``amg(A, backend="amgx")``: AmgX has no systems AMG through torch-amgx.

For each problem, refinement level, device and preconditioner the script
reports the setup time, the time of one cycle (median of 10), conjugate
gradients (``pcg_solve_optimized`` to a relative residual of 1e-8, at most
2000 iterations, random right-hand side of norm 1, seed 0): iterations and
time, and the operator complexity of the hierarchy. A setup that fails is
reported as such (PyAMG's classical interpolation can break down on
elasticity, whose matrix is far from an M-matrix).

Run::

    python benchmarks/solvers/benchmark_systems_amg.py --quick
    python benchmarks/solvers/benchmark_systems_amg.py --device cuda --json out.json
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import platform
import statistics
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp
import torch

import torch_sla
from torch_sla.backends.pytorch_backend import CachedSparseMatrix, pcg_solve_optimized

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
warnings.filterwarnings("ignore", message="Sparse invariant checks are implicitly disabled")


# ---------------------------------------------------------------------- #
# Q1 hexahedra, three unknowns per node
# ---------------------------------------------------------------------- #
def _reference_products():
    """``G[a, i, b, j]``: the integral of ``d_i phi_a d_j phi_b`` over the unit
    cube for its 8 trilinear shape functions (2 x 2 x 2 Gauss points: exact)."""
    g = np.array([0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0)])
    corners = np.array([(i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1)], float)
    points = np.array([(x, y, z) for z in g for y in g for x in g])
    value = corners[None] * points[:, None] + (1 - corners[None]) * (1 - points[:, None])
    slope = np.broadcast_to(2 * corners - 1, value.shape)
    grad = np.empty_like(value)                                    # [point, node, direction]
    for d in range(3):
        e, f = [k for k in range(3) if k != d]
        grad[:, :, d] = slope[:, :, d] * value[:, :, e] * value[:, :, f]
    return np.einsum("qai,qbj->aibj", grad, grad) / len(points), corners.astype(int)


def _element_matrices():
    """24 x 24 element matrices on the unit cube, unknown ``3 a + i`` (node
    ``a``, component ``i``): the forms the problems combine."""
    G, corners = _reference_products()
    lap = np.einsum("ij,ab->aibj", np.eye(3), np.einsum("aibi->ab", G))
    forms = {
        "grad": lap,                                      # (grad u, grad v)
        "sym": lap + G.transpose(0, 3, 2, 1),             # (2 eps(u), eps(v))
        "div": G,                                         # (div u, div v)
        "curl": lap - G.transpose(0, 3, 2, 1),            # (curl u, curl v)
    }
    return {k: v.reshape(24, 24) for k, v in forms.items()}, corners


def checkerboard(n, contrast, blocks=4):
    """``contrast`` on every other cell of a ``blocks^3`` checkerboard, 1 elsewhere."""
    c = np.arange(n) * blocks // n
    cx, cy, cz = np.meshgrid(c, c, c, indexing="ij")
    odd = ((cx + cy + cz) % 2 == 1).transpose(2, 1, 0).ravel()    # cell ex + n (ey + n ez)
    return np.where(odd, contrast, 1.0)


def vector_problem(n, kind, contrast=1e6, nu=0.3):
    """``(A, B, coords)``: the matrix (SciPy CSR, unknowns node by node), its
    near-null space ``[3 N, m]`` and the coordinates ``[N, 3]`` of its nodes."""
    forms, corners = _element_matrices()
    h = 1.0 / n
    e = np.arange(n)
    ez, ey, ex = np.meshgrid(e, e, e, indexing="ij")
    ex, ey, ez = ex.ravel(), ey.ravel(), ez.ravel()                # cell ex + n (ey + n ez)
    m = n + 1
    nodes = ((ex[:, None] + corners[None, :, 0])
             + m * ((ey[:, None] + corners[None, :, 1]) + m * (ez[:, None] + corners[None, :, 2])))
    dofs = (3 * nodes[:, :, None] + np.arange(3)).reshape(-1, 24)
    if kind in ("elasticity", "elasticity-jump"):
        E = checkerboard(n, 1e4) if kind == "elasticity-jump" else np.ones(n ** 3)
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        parts = [(mu, forms["sym"]), (lam, forms["div"])]
    elif kind == "curl-div-jump":
        alpha = checkerboard(n, contrast)
        parts = [(alpha, forms["curl"] + forms["div"])]
    elif kind == "vector-laplacian-jump":
        parts = [(checkerboard(n, contrast), forms["grad"])]
    else:
        raise ValueError(kind)
    values = sum(c[:, None, None] * K[None] for c, K in parts) * h
    rows = np.broadcast_to(dofs[:, :, None], values.shape).ravel()
    cols = np.broadcast_to(dofs[:, None, :], values.shape).ravel()
    A = sp.coo_matrix((values.ravel(), (rows, cols)), shape=(3 * m ** 3,) * 2).tocsr()
    g = np.arange(m) * h
    gz, gy, gx = np.meshgrid(g, g, g, indexing="ij")
    xyz = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    if kind.startswith("elasticity"):
        free = xyz[:, 0] > 0                                       # clamped at x = 0
    else:
        free = ((xyz > 0) & (xyz < 1 - h / 2)).all(axis=1)        # Dirichlet everywhere
    keep = (3 * np.flatnonzero(free)[:, None] + np.arange(3)).ravel()
    A = A[keep][:, keep].tocsr()
    A.sum_duplicates()
    coords = xyz[free]
    B = rigid_body_modes(coords) if kind.startswith("elasticity") else None
    return A, B, coords


def rigid_body_modes(coords):
    """The six rigid-body modes ``[3 N, 6]`` of nodes at ``coords`` ``[N, 3]``:
    three translations and three rotations (about the centre of the nodes)."""
    x, y, z = (coords - coords.mean(axis=0)).T
    B = np.zeros((3 * len(coords), 6))
    for i in range(3):
        B[i::3, i] = 1.0
    B[0::3, 3], B[1::3, 3] = -y, x
    B[1::3, 4], B[2::3, 4] = -z, y
    B[0::3, 5], B[2::3, 5] = z, -x
    return B


# ---------------------------------------------------------------------- #
# Preconditioners
# ---------------------------------------------------------------------- #
class ComponentWise:
    """One scalar AMG per component on its diagonal block ``A[c::3, c::3]``."""

    def __init__(self, A, device, **options):
        self.parts = [torch_sla.amg(_torch(A[c::3, c::3].tocsr(), device), backend="pyamg",
                                    **options) for c in range(3)]

    def __call__(self, r):
        z = torch.empty_like(r)
        for c, M in enumerate(self.parts):
            z[c::3] = M(r[c::3])
        return z

    def info(self):
        infos = [M.info() for M in self.parts]
        nnz = sum(sum(i["nnz"]) for i in infos)
        return {"operator_complexity": nnz / sum(i["nnz"][0] for i in infos)}


def _torch(A, device):
    c = A.tocoo()
    return (torch.from_numpy(c.data.astype(np.float64)).to(device),
            torch.from_numpy(c.row.astype(np.int64)).to(device),
            torch.from_numpy(c.col.astype(np.int64)).to(device), c.shape)


def preconditioners(A, B, device):
    """``label -> factory(matrix) -> preconditioner`` for this problem and device."""
    out = {
        "systems": lambda T: torch_sla.amg(T, backend="pyamg", block_size=3,
                                           near_null_space=B),
        "systems, constants": lambda T: torch_sla.amg(T, backend="pyamg", block_size=3),
        "component-wise": lambda T: ComponentWise(A, device),
        "scalar RS": lambda T: torch_sla.amg(T, backend="pyamg"),
        "scalar SA": lambda T: torch_sla.amg(T, backend="pyamg",
                                             method="smoothed_aggregation"),
    }
    if B is None:                              # the default near-null space is the right one
        del out["systems, constants"]
        out["systems"] = lambda T: torch_sla.amg(T, backend="pyamg", block_size=3)
    if device.type == "cuda":
        from torch_sla.backends import is_amgx_available
        if is_amgx_available():
            out["amgx (scalar)"] = lambda T: torch_sla.amg(T, backend="amgx")
    return out


@contextlib.contextmanager
def _native_stdout_silenced():
    """PyAMG's compiled classical interpolation prints a line to the C standard
    output for every zero denominator when it breaks down (hundreds of lines on
    elasticity); keep them out of the table. The C library buffers them, so
    they are flushed before the standard output is restored."""
    if os.name != "posix":
        yield
        return
    libc = ctypes.CDLL(None)
    sys.stdout.flush()
    libc.fflush(None)
    saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        yield
    finally:
        libc.fflush(None)
        os.dup2(saved, 1)
        os.close(saved)
        os.close(null)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run(A, B, device, only=None):
    T = _torch(A, device)
    Acm = CachedSparseMatrix(*T)
    b = torch.randn(A.shape[0], dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    b = (b / b.norm()).to(device)
    rows = []
    for label, make in preconditioners(A, B, device).items():
        if only and label not in only:
            continue
        _sync(device)
        t0 = time.perf_counter()
        try:
            with _native_stdout_silenced():
                M = make(T)
        except (ValueError, RuntimeError, ArithmeticError) as error:
            # e.g. classical interpolation breaking down on elasticity
            rows.append({"preconditioner": label, "failed": f"{type(error).__name__}: {error}"})
            continue
        _sync(device)
        setup = time.perf_counter() - t0
        times = []
        for _ in range(10):
            _sync(device)
            t0 = time.perf_counter()
            M(b)
            _sync(device)
            times.append(time.perf_counter() - t0)
        _sync(device)
        t0 = time.perf_counter()
        res = pcg_solve_optimized(Acm, b, atol=0.0, rtol=1e-8, maxiter=2000, preconditioner=M)
        _sync(device)
        info = M.info() if hasattr(M, "info") else {}
        rows.append({"preconditioner": label, "setup_s": setup,
                     "apply_ms": 1e3 * statistics.median(times),
                     "iterations": int(res.num_iters), "converged": bool(res.converged),
                     "pcg_s": time.perf_counter() - t0,
                     "operator_complexity": info.get("operator_complexity")})
        del M
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small sizes (seconds)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--problems", default=None, help="comma-separated problem names")
    ap.add_argument("--sizes", default=None, help="comma-separated n (cells per direction)")
    ap.add_argument("--only", default=None, help="comma-separated preconditioner labels")
    ap.add_argument("--json", default=None, help="write the results to this file")
    args = ap.parse_args()
    device = torch.device(args.device)
    problems = (args.problems.split(",") if args.problems else
                ["elasticity", "elasticity-jump", "curl-div-jump", "vector-laplacian-jump"])
    sizes = ([int(s) for s in args.sizes.split(",")] if args.sizes else
             [4, 8] if args.quick else [8, 16, 32, 48])
    only = set(args.only.split(",")) if args.only else None
    meta = {"torch": torch.__version__, "torch_sla": torch_sla.__version__,
            "python": platform.python_version(), "machine": platform.machine(),
            "threads": torch.get_num_threads(), "device": str(device)}
    if device.type == "cuda":
        meta["gpu"] = torch.cuda.get_device_name(device)
    print(json.dumps(meta), flush=True)
    results = []
    for kind in problems:
        for n in sizes:
            A, B, _ = vector_problem(n, kind)
            print(f"\n{kind} n={n}: {A.shape[0]} unknowns, {A.nnz} entries", flush=True)
            for row in run(A, B, device, only):
                row.update(problem=kind, n=n, unknowns=A.shape[0])
                results.append(row)
                if "failed" in row:
                    print(f"  {row['preconditioner']:20s} setup failed: {row['failed']}",
                          flush=True)
                    continue
                oc = row["operator_complexity"]
                print(f"  {row['preconditioner']:20s} setup {row['setup_s']:7.2f} s  "
                      f"cycle {row['apply_ms']:8.2f} ms  PCG {row['iterations']:5d}"
                      f"{'' if row['converged'] else ' (not converged)'} {row['pcg_s']:7.2f} s"
                      + (f"  op. complexity {oc:.2f}" if oc else ""), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"meta": meta, "results": results}, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
