#!/usr/bin/env python
"""CG with the PyAMG V-cycle as preconditioner: smoothers and coarse solve.

The existing use, ``solve(A, b, backend="pytorch", method="cg",
preconditioner="amg")``, builds a :class:`PyAMGHierarchy` with its defaults
and runs PCG with one V-cycle per iteration. This script measures, per
problem, the setup time (PyAMG's setup, the transfer of the levels and the
coarsest-level inverse), the PCG iterations to a relative residual of 1e-8
and the PCG time, for

* the smoothers of the cycle (``"l1_jacobi"``, the default, and the point
  Jacobi ``"jacobi"`` with weight 2/3 of torch-sla 0.4.2), and
* when run against torch-sla 0.4.2 (whose hierarchy has no ``smoother``
  argument), its cycle: point Jacobi and a least-squares solve of the
  coarsest level in every cycle. Its PCG runs are repeated, because their
  iteration counts can differ between identical runs.

Problems (no download): 5-point Poisson 2-D, 7-point Poisson 3-D,
anisotropic diffusion 2-D, a diffusion coefficient with jumps of 1e6
(checkerboard of blocks, cell-centred, harmonic face averages) in 2-D and
3-D, and the stiffness matrices of Lagrange Q_p elements with equispaced
nodes (``-Laplace``, Dirichlet) in 2-D and 3-D, whose rows are far from
diagonally dominant.

Run::

    python benchmarks/solvers/benchmark_pyamg_cycle.py            # full sizes
    python benchmarks/solvers/benchmark_pyamg_cycle.py --quick    # small sizes
    python benchmarks/solvers/benchmark_pyamg_cycle.py --json out.json

The PCG is ``pcg_solve_optimized``, the loop behind ``preconditioner="amg"``
(stopping at ``||r|| <= rtol ||b||``, ``rtol = 1e-8``), on a random
right-hand side of norm 1 (seed 0).
"""
from __future__ import annotations

import argparse
import inspect
import json
import platform
import time
import warnings

import numpy as np
import scipy.sparse as sp
import torch

import torch_sla
from torch_sla.backends.pyamg_backend import PyAMGHierarchy
from torch_sla.backends.pytorch_backend import CachedSparseMatrix, pcg_solve_optimized


# ---------------------------------------------------------------------- #
# Problems
# ---------------------------------------------------------------------- #
def _lap1d(n):
    return sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])


def poisson(n, dim):
    """5-point (2-D) or 7-point (3-D) Laplacian on n^dim interior points."""
    T, Id = _lap1d(n), sp.eye(n)
    if dim == 2:
        return (sp.kron(Id, T) + sp.kron(T, Id)).tocsr()
    return (sp.kron(sp.kron(Id, Id), T) + sp.kron(sp.kron(Id, T), Id)
            + sp.kron(sp.kron(T, Id), Id)).tocsr()


def anisotropic(n, eps=1e-2):
    """-eps u_xx - u_yy, 5-point."""
    T, Id = _lap1d(n), sp.eye(n)
    return (sp.kron(Id, eps * T) + sp.kron(T, Id)).tocsr()


def jump(n, dim, contrast=1e6, blocks=4):
    """-div(k grad u), cell-centred, Dirichlet; k = contrast on a checkerboard
    of blocks^dim blocks, 1 elsewhere; harmonic averages on the faces."""
    idx = np.indices((n,) * dim).reshape(dim, -1)
    k = np.where((idx * blocks // n).sum(axis=0) % 2 == 1, contrast, 1.0)
    N = n ** dim
    lin = np.arange(N).reshape((n,) * dim)
    rows, cols, vals = [], [], []
    diag = np.zeros(N)
    for d in range(dim):
        lo = np.take(lin, np.arange(n - 1), axis=d).ravel()
        hi = np.take(lin, np.arange(1, n), axis=d).ravel()
        t = 2.0 * k[lo] * k[hi] / (k[lo] + k[hi])
        rows += [lo, hi]
        cols += [hi, lo]
        vals += [-t, -t]
        np.add.at(diag, lo, t)
        np.add.at(diag, hi, t)
        for face in (0, n - 1):                      # boundary faces: half cell
            b = np.take(lin, [face], axis=d).ravel()
            np.add.at(diag, b, 2.0 * k[b])
    rows.append(np.arange(N))
    cols.append(np.arange(N))
    vals.append(diag)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(N, N))


def lagrange_1d(p):
    """Mass and stiffness matrices of 1-D Lagrange P_p, equispaced nodes on [0, 1]."""
    nodes = np.linspace(0.0, 1.0, p + 1)
    xq, wq = np.polynomial.legendre.leggauss(p + 2)
    xq, wq = 0.5 * (xq + 1.0), 0.5 * wq
    V, dV = np.ones((p + 1, xq.size)), np.zeros((p + 1, xq.size))
    for i in range(p + 1):
        others = [j for j in range(p + 1) if j != i]
        denom = np.prod([nodes[i] - nodes[j] for j in others])
        V[i] = np.prod([xq - nodes[j] for j in others], axis=0) / denom
        dV[i] = sum(np.prod([xq - nodes[j] for j in others if j != m], axis=0)
                    for m in others) / denom
    return (V * wq) @ V.T, (dV * wq) @ dV.T


def lagrange_qp(n, p, dim):
    """Stiffness of -Laplace, Q_p elements with equispaced nodes on an n^dim
    grid of the unit square/cube, Dirichlet (boundary nodes removed)."""
    M1, K1 = lagrange_1d(p)
    M1, K1 = M1 / n, K1 * n
    if dim == 2:
        Ke = np.kron(K1, M1) + np.kron(M1, K1)
    else:
        Ke = (np.kron(np.kron(K1, M1), M1) + np.kron(np.kron(M1, K1), M1)
              + np.kron(np.kron(M1, M1), K1))
    N1 = n * p + 1
    elements = np.indices((n,) * dim).reshape(dim, -1).T * p          # [E, dim] first node
    local = np.indices((p + 1,) * dim).reshape(dim, -1).T            # [L, dim]
    nodes = elements[:, None, :] + local[None, :, :]                 # [E, L, dim]
    g = np.ravel_multi_index(tuple(nodes[..., d] for d in range(dim)), (N1,) * dim)
    L = local.shape[0]
    A = sp.csr_matrix((np.broadcast_to(Ke.ravel(), (g.shape[0], L * L)).ravel(),
                       (np.repeat(g, L, axis=1).ravel(), np.tile(g, (1, L)).ravel())),
                      shape=(N1 ** dim, N1 ** dim))
    coords = np.indices((N1,) * dim).reshape(dim, -1)
    interior = np.flatnonzero(np.all((coords > 0) & (coords < N1 - 1), axis=0))
    return A[interior][:, interior].tocsr()


def problems(quick):
    if quick:
        return [("poisson-2d", "n=128", lambda: poisson(128, 2)),
                ("poisson-3d", "n=24", lambda: poisson(24, 3)),
                ("anisotropic-2d eps=1e-2", "n=128", lambda: anisotropic(128)),
                ("jump-2d 1e6", "n=128", lambda: jump(128, 2)),
                ("jump-3d 1e6", "n=24", lambda: jump(24, 3)),
                ("lagrange-q4-2d", "n=16", lambda: lagrange_qp(16, 4, 2)),
                ("lagrange-q4-3d", "n=4", lambda: lagrange_qp(4, 4, 3))]
    return [("poisson-2d", "n=1000", lambda: poisson(1000, 2)),
            ("poisson-3d", "n=100", lambda: poisson(100, 3)),
            ("anisotropic-2d eps=1e-2", "n=1000", lambda: anisotropic(1000)),
            ("jump-2d 1e6", "n=1000", lambda: jump(1000, 2)),
            ("jump-3d 1e6", "n=100", lambda: jump(100, 3)),
            ("lagrange-q3-3d", "n=16", lambda: lagrange_qp(16, 3, 3)),
            ("lagrange-q4-2d", "n=128", lambda: lagrange_qp(128, 4, 2)),
            ("lagrange-q4-3d", "n=10", lambda: lagrange_qp(10, 4, 3))]


# ---------------------------------------------------------------------- #
# Measurement
# ---------------------------------------------------------------------- #
def _new_hierarchy_api():
    return "smoother" in inspect.signature(PyAMGHierarchy.from_scipy_csr).parameters


def run(A_csr, smoother, repeats, rtol=1e-8, maxiter=2000):
    """Setup time, PCG iterations, PCG time for one configuration.

    ``smoother`` is ``None`` (the hierarchy's defaults), a smoother name or
    ``"name:omega"``."""
    coo = A_csr.tocoo()
    val = torch.from_numpy(coo.data.astype(np.float64))
    row = torch.from_numpy(coo.row.astype(np.int64))
    col = torch.from_numpy(coo.col.astype(np.int64))
    shape = A_csr.shape
    A = CachedSparseMatrix(val, row, col, shape)
    kw = {}
    if smoother is not None:
        name, _, omega = smoother.partition(":")
        kw = {"smoother": name, **({"omega": float(omega)} if omega else {})}
    t0 = time.perf_counter()
    H = PyAMGHierarchy.from_coo(val, row, col, shape, **kw)
    setup = time.perf_counter() - t0
    b = torch.randn(shape[0], dtype=torch.float64,
                    generator=torch.Generator().manual_seed(0))
    b /= b.norm()
    iters, times, conv, err = [], [], [], []
    for _ in range(repeats):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0 = time.perf_counter()
            res = pcg_solve_optimized(A, b, atol=0.0, rtol=rtol, maxiter=maxiter,
                                      preconditioner=H, check_interval=1)
            times.append(time.perf_counter() - t0)
        iters.append(int(res.num_iters))
        rel = float((b - A.matvec(res.x)).norm() / b.norm())
        conv.append(bool(rel <= 10 * rtol))
        err.append(rel)
    return {"levels": [int(L.A.shape[0]) for L in H.levels], "setup_s": setup,
            "iterations": iters, "pcg_s": times, "converged": conv, "rel_residual": err}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small sizes (a few seconds)")
    ap.add_argument("--json", default=None, help="write the results to this file")
    ap.add_argument("--old-repeats", type=int, default=3,
                    help="repeated PCG runs for torch-sla <= 0.4.2's cycle")
    ap.add_argument("--smoothers", default="default,jacobi",
                    help="comma-separated smoothers of the new cycle: 'default' (the "
                         "hierarchy's default), a name, or name:omega (e.g. l1_jacobi:1)")
    ap.add_argument("--repeats", type=int, default=1, help="PCG runs per smoother (new cycle)")
    args = ap.parse_args()

    new_api = _new_hierarchy_api()
    if new_api:
        configs = [(None if s == "default" else s, args.repeats)
                   for s in args.smoothers.split(",")]
    else:
        configs = [(None, args.old_repeats)]
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if "model name" in line)
    except OSError:
        pass
    print(f"torch-sla {torch_sla.__version__} ({torch_sla.__file__}), torch {torch.__version__}, "
          f"{torch.get_num_threads()} threads, {cpu}")
    print(f"cycle: {'new (smoother argument)' if new_api else 'torch-sla <= 0.4.2'}")
    out = {"torch": torch.__version__, "threads": torch.get_num_threads(), "cpu": cpu,
           "new_api": new_api, "results": []}
    header = f"{'problem':26s} {'size':8s} {'n':>9s} {'smoother':16s} {'levels':>6s} " \
             f"{'setup s':>8s} {'iterations':>12s} {'pcg s':>8s} conv"
    print(header)
    for name, size, build in problems(args.quick):
        A = build()
        for smoother, repeats in configs:
            r = run(A, smoother, repeats)
            label = smoother or ("default" if new_api else "old")
            print(f"{name:26s} {size:8s} {A.shape[0]:9d} {label:16s} {len(r['levels']):6d} "
                  f"{r['setup_s']:8.2f} {','.join(map(str, r['iterations'])):>12s} "
                  f"{np.median(r['pcg_s']):8.2f} {all(r['converged'])}", flush=True)
            out["results"].append({"problem": name, "size": size, "n": int(A.shape[0]),
                                   "smoother": label, **r})
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
