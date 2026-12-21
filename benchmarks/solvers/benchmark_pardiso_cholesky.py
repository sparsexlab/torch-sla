"""Benchmark: PARDISO Cholesky (``backend="pardiso"``) against SciPy's SuperLU on the CPU.

The cases ``d:k:m`` are the matrices of tensor-product Lagrange finite
elements of degree ``k`` (``Q_k``) for ``-div grad u + u`` on ``m^d`` square /
cube elements: symmetric positive definite, ``(k m + 1)^d`` rows. With
TensorMesh (and gmsh) installed, the cases ``tm:N1curl:k:h`` and
``tm:RT:k:h`` are the matrices of its Maxwell examples (TensorMesh PR #136):
curl-curl + mass on Nedelec (``N1curl``) or div-div + mass on Raviart-Thomas
(``RT``) elements of degree ``k`` on a tetrahedral mesh of the unit cube of
size ``h``, without the boundary DOFs. For every case and solver it prints,
from a fresh process each:

* ``factorize`` -- ``SparseTensor.factorize(backend=...)`` (analysis +
  numerical factorization), ``solve`` with 1 and with 8 right-hand sides, the
  relative residual ``||b - A x|| / ||b||``, the non-zeros of the factors
  (``L`` and ``U`` for SuperLU, ``L`` for PARDISO's Cholesky) and
  the peak resident memory the factorization and the solves added (Linux:
  ``VmHWM`` after the matrix is built and the high-water mark reset);
* ``grad`` -- ``spsolve`` forward and backward (``loss = <w, x>``) through the
  backend, its peak memory, and the relative difference of ``dL/dvalues`` and
  ``dL/db`` from those of the first solver.

Before the measurement every process factorizes and solves a small matrix of
the same kind with the same solver (``1st call``: its time). The first
factorization in a process loads MKL's kernels and starts its threads.

Solvers: ``superlu`` is ``backend="scipy"`` (SciPy's SuperLU, column
ordering COLAMD: SciPy's default); ``superlu-sym`` is SciPy's SuperLU with
its options for a symmetric matrix (``permc_spec="MMD_AT_PLUS_A"``,
``diag_pivot_thresh=0``, ``SymmetricMode``), called directly, ``factorize``
only: the same LU factorization with a symmetric ordering; ``pardiso`` is
``backend="pardiso"`` on as many threads as MKL takes, ``pardiso1`` on one
thread (``MKL_NUM_THREADS=1``), like SuperLU. Needs SciPy, and Intel oneMKL
for PARDISO (``pip install mkl``)::

    python benchmarks/solvers/benchmark_pardiso_cholesky.py --cases 2:1:316 3:1:46 --solvers superlu pardiso
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import scipy.sparse as sp

MiB = 2 ** 20


# --------------------------------------------------------------------------- #
# Matrices
# --------------------------------------------------------------------------- #
def element_matrices_1d(k, m):
    """Stiffness and mass matrices of degree-``k`` Lagrange elements on ``m`` equal elements of [0, 1]."""
    xq, wq = np.polynomial.legendre.leggauss(k + 2)    # Gauss quadrature on [0, 1]
    xq, wq = (xq + 1) / 2, wq / 2
    C = np.linalg.inv(np.vander(np.linspace(0.0, 1.0, k + 1), k + 1, increasing=True))
    V = np.vander(xq, k + 1, increasing=True)
    dV = np.zeros_like(V)
    dV[:, 1:] = V[:, :-1] * np.arange(1, k + 1)
    phi, dphi = V @ C, dV @ C
    h = 1.0 / m
    stiffness = (dphi.T * wq) @ dphi / h
    mass = (phi.T * wq) @ phi * h
    index = np.arange(m)[:, None] * k + np.arange(k + 1)[None, :]
    rows = np.repeat(index, k + 1, axis=1).ravel()
    cols = np.tile(index, (1, k + 1)).ravel()
    n = k * m + 1
    K = sp.csr_matrix((np.tile(stiffness.ravel(), m), (rows, cols)), shape=(n, n))
    M = sp.csr_matrix((np.tile(mass.ravel(), m), (rows, cols)), shape=(n, n))
    return K, M


def fem_matrix(d, k, m, shift=1.0):
    """``Q_k`` matrix of ``-div grad u + shift u`` on ``m^d`` elements (CSR, symmetric positive definite)."""
    K, M = element_matrices_1d(k, m)

    def kron(factors):
        out = factors[0]
        for f in factors[1:]:
            out = sp.kron(out, f, format="csr")
        return out

    A = shift * kron([M] * d)
    for i in range(d):
        A = A + kron([K if j == i else M for j in range(d)])
    A = A.tocsr()
    A.sum_duplicates()
    A.eliminate_zeros()
    return A


def tensormesh_matrix(family, k, h, cache=None):
    """Curl-curl + mass (``N1curl``) or div-div + mass (``RT``) of TensorMesh on a mesh of the unit cube,
    the boundary DOFs condensed (CSR, symmetric positive definite; needs TensorMesh and gmsh)."""
    import torch
    from tensormesh import Condenser, Mesh
    from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceField

    class CurlCurlMass(SpaceAssembler):
        fields = [SpaceField(trial="u", test="v")]     # noqa: RUF012 (TensorMesh's form)

        def forward(self, curlu, curlv, u, v):
            return (curlu * curlv).sum() + (u * v).sum()

    class DivDivMass(SpaceAssembler):
        fields = [SpaceField(trial="u", test="v")]     # noqa: RUF012

        def forward(self, divu, divv, u, v):
            return divu * divv + (u * v).sum()

    options = {} if cache is None else {"cache_path": os.path.join(cache, f"cube_h{h:g}.msh")}
    mesh = Mesh.gen_cube(chara_length=h, **options).to(dtype=torch.float64)
    space = FunctionSpace(mesh, family, k)
    form = {"N1curl": CurlCurlMass, "RT": DivDivMass}[family]
    nb = space.cell_dofs.shape[1]                      # chunks of cells of about 1 GiB of integrand values
    with torch.no_grad():
        K = form.from_spaces({"u": space})(batch_size=max(256, 2 ** 27 // (64 * nb * nb)))
        A, _ = Condenser(space.boundary_dofs())(K, torch.zeros(space.n_dofs, dtype=torch.float64))
    A = sp.coo_matrix((A.values.cpu().numpy(), (A.row_indices.cpu().numpy(), A.col_indices.cpu().numpy())),
                      shape=tuple(int(s) for s in A.shape)).tocsr()
    A.sum_duplicates()
    return A


def case_matrix(case, cache=None):
    """The matrix of a case ``d:k:m`` or ``tm:family:k:h``, and the ``(d, k)`` of the small one to warm up with."""
    parts = case.split(":")
    if parts[0] == "tm":
        return tensormesh_matrix(parts[1], int(parts[2]), float(parts[3]), cache), (3, 1)
    d, k, m = (int(t) for t in parts)
    return fem_matrix(d, k, m), (d, k)


# --------------------------------------------------------------------------- #
# Memory (Linux)
# --------------------------------------------------------------------------- #
def _status(field):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def reset_peak():
    """Reset the peak resident set size to the current one; the current one (bytes)."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        return None
    return _status("VmRSS")


def peak():
    return _status("VmHWM")


# --------------------------------------------------------------------------- #
# One measurement, in its own process
# --------------------------------------------------------------------------- #
BACKENDS = {"superlu": "scipy", "pardiso": "pardiso", "pardiso1": "pardiso"}
FACTORIZE_ONLY = ("superlu-sym",)


def factorize(solver, val, row, col, n):
    """Factorize with ``solver``: a function that solves with the factors, and one that returns their info."""
    if solver == "superlu-sym":
        import scipy.sparse.linalg as spla
        import torch

        A = sp.csc_matrix((val.numpy(), (row.numpy(), col.numpy())), shape=(n, n))
        lu = spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        return (lambda rhs: torch.from_numpy(lu.solve(rhs.numpy()))), (lambda: {"factor_nnz": lu.L.nnz + lu.U.nnz})
    from torch_sla import SparseTensor

    fac = SparseTensor(val, row, col, (n, n)).factorize(backend=BACKENDS[solver])
    return fac.solve, fac.info


def torch_coo(A):
    import torch

    coo = A.tocoo()
    return (torch.from_numpy(coo.data), torch.from_numpy(coo.row.astype(np.int64)),
            torch.from_numpy(coo.col.astype(np.int64)))


def warm_up(solver, mode, d, k):
    """Factorize and solve a small matrix of the same kind, as the measurement will; the time it takes."""
    import torch

    from torch_sla import spsolve

    A = fem_matrix(d, k, 8)
    n = A.shape[0]
    val, row, col = torch_coo(A)
    b = torch.ones(n, dtype=torch.float64)
    t0 = time.perf_counter()
    if mode == "grad":
        v = val.clone().requires_grad_(True)
        spsolve(v, row, col, (n, n), b, backend=BACKENDS[solver]).sum().backward()
    else:
        solve, _ = factorize(solver, val, row, col, n)
        solve(b)
    return time.perf_counter() - t0


def worker(args):
    import gc

    import torch

    import torch_sla
    from torch_sla import spsolve

    A, (d, k) = case_matrix(args.case, args.mesh_cache)
    val, row, col = torch_coo(A)
    n = A.shape[0]
    g = torch.Generator().manual_seed(0)
    b = torch.rand(n, generator=g, dtype=torch.float64)
    B = torch.rand(n, 8, generator=g, dtype=torch.float64)
    w = torch.rand(n, generator=g, dtype=torch.float64)
    out = {"case": args.case, "solver": args.solver, "mode": args.mode, "rows": n, "nnz": int(A.nnz),
           "torch_sla": torch_sla.__file__, "torch": torch.__version__}
    if args.solver.startswith("pardiso"):
        from torch_sla.backends import pardiso_backend as pd
        out["threads"] = pd.max_threads()
        out["mkl"] = pd.mkl_version()
    else:
        out["threads"] = 1
    out["first_call"] = warm_up(args.solver, args.mode, d, k)
    gc.collect()
    base = reset_peak()

    if args.mode == "factorize":
        t0 = time.perf_counter()
        solve, info = factorize(args.solver, val, row, col, n)
        t1 = time.perf_counter()
        x = solve(b)
        t2 = time.perf_counter()
        solve(B)
        t3 = time.perf_counter()
        info = info()
        out.update(factorize=t1 - t0, solve1=t2 - t1, solve8=t3 - t2,
                   factor_nnz=info.get("factor_nnz"), reported_bytes=info.get("memory_bytes"))
        r = b.numpy() - A @ x.numpy()
        out["residual"] = float(np.linalg.norm(r) / np.linalg.norm(b.numpy()))
    else:
        v = val.clone().requires_grad_(True)
        bb = b.clone().requires_grad_(True)
        t0 = time.perf_counter()
        x = spsolve(v, row, col, (n, n), bb, backend=BACKENDS[args.solver])
        t1 = time.perf_counter()
        (x * w).sum().backward()
        t2 = time.perf_counter()
        out.update(forward=t1 - t0, backward=t2 - t1)
        np.save(os.path.join(args.workdir, f"{args.case}-{args.solver}-dval.npy"), v.grad.numpy())
        np.save(os.path.join(args.workdir, f"{args.case}-{args.solver}-db.npy"), bb.grad.numpy())
    hwm = peak()
    out["peak_bytes"] = (hwm - base) if (hwm is not None and base is not None) else None
    print("RESULT " + json.dumps(out), flush=True)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run(case, solver, mode, workdir, timeout, mesh_cache=None):
    env = dict(os.environ)
    if solver == "pardiso1":
        env["MKL_NUM_THREADS"] = "1"
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--case", case, "--solver", solver,
           "--mode", mode, "--workdir", workdir]
    if mesh_cache:
        cmd += ["--mesh-cache", mesh_cache]
    try:
        p = subprocess.run(cmd, check=False, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"case": case, "solver": solver, "mode": mode, "error": f"timeout ({timeout:.0f} s)"}
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    if p.returncode < 0:    # for instance SIGKILL (9) from the out-of-memory killer
        return {"case": case, "solver": solver, "mode": mode, "error": f"killed by signal {-p.returncode}"}
    tail = (p.stderr.strip().splitlines() or [f"exit status {p.returncode}"])[-1]
    return {"case": case, "solver": solver, "mode": mode, "error": tail[:120]}


def relative_difference(workdir, case, solver, reference, name):
    try:
        a = np.load(os.path.join(workdir, f"{case}-{solver}-{name}.npy"))
        r = np.load(os.path.join(workdir, f"{case}-{reference}-{name}.npy"))
    except OSError:
        return float("nan")
    return float(np.abs(a - r).max() / np.abs(r).max())


def fmt(value, spec):
    if isinstance(value, (int, float)):
        return format(value, spec)
    width = spec.split(".")[0].rstrip("dfe")
    return "-".rjust(int(width) if width.isdigit() else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", nargs="+", default=["2:1:316", "2:2:158", "3:1:46", "3:2:23"],
                        help="d:k:m -- Q_k elements on m^d cells, (k m + 1)^d rows; or tm:N1curl:k:h / "
                             "tm:RT:k:h -- TensorMesh's Maxwell matrices (needs TensorMesh)")
    parser.add_argument("--mesh-cache", default=None, help="directory for the meshes of the tm: cases")
    parser.add_argument("--solvers", nargs="+", default=["superlu", "superlu-sym", "pardiso", "pardiso1"],
                        choices=["superlu", "superlu-sym", "pardiso", "pardiso1"])
    parser.add_argument("--modes", nargs="+", default=["factorize", "grad"], choices=["factorize", "grad"])
    parser.add_argument("--timeout", type=float, default=3600.0, help="seconds per measurement")
    parser.add_argument("--json", help="write all results to this file")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--solver", help=argparse.SUPPRESS)
    parser.add_argument("--mode", help=argparse.SUPPRESS)
    parser.add_argument("--workdir", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args)

    import platform
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        cpu = platform.processor()
    print(f"CPU: {cpu}; {len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()} "
          f"CPUs available; float64")
    results = []
    reference = next((s for s in args.solvers if s not in FACTORIZE_ONLY), None)
    with tempfile.TemporaryDirectory() as workdir:
        for case in args.cases:
            for mode in args.modes:
                for solver in args.solvers:
                    if mode == "grad" and solver in FACTORIZE_ONLY:
                        continue
                    res = run(case, solver, mode, workdir, args.timeout, args.mesh_cache)
                    if mode == "grad" and "error" not in res and solver != reference:
                        res["dval_difference"] = relative_difference(workdir, case, solver, reference, "dval")
                        res["db_difference"] = relative_difference(workdir, case, solver, reference, "db")
                    results.append(res)
                    print(json.dumps(res), flush=True)
    ok = [r for r in results if "error" not in r]
    if ok:
        print(f"torch-sla {ok[0]['torch_sla']}, torch {ok[0]['torch']}; "
              + next((r["mkl"] for r in ok if "mkl" in r), "no MKL"))
    print()
    print(f"{'case':>17} {'rows':>9} {'nnz':>10} {'solver':>11} {'thr':>4} {'1st call':>8} "
          f"{'factorize':>10} {'solve 1':>8} {'solve 8':>8} {'nnz(fact)':>11} {'peak MiB':>9} {'residual':>9}")
    for r in results:
        if r["mode"] != "factorize":
            continue
        if "error" in r:
            print(f"{r['case']:>17} {'':>9} {'':>10} {r['solver']:>11}  {r['error']}")
            continue
        peak_mib = r["peak_bytes"] / MiB if r.get("peak_bytes") is not None else None
        print(f"{r['case']:>17} {r['rows']:>9} {r['nnz']:>10} {r['solver']:>11} {r['threads']:>4} "
              f"{fmt(r.get('first_call'), '8.3f')} "
              f"{fmt(r['factorize'], '10.3f')} {fmt(r['solve1'], '8.4f')} {fmt(r['solve8'], '8.4f')} "
              f"{fmt(r.get('factor_nnz'), '11d')} {fmt(peak_mib, '9.0f')} {fmt(r['residual'], '9.1e')}")
    print()
    print(f"{'case':>17} {'solver':>11} {'forward':>9} {'backward':>9} {'peak MiB':>9} "
          f"{'dL/dval':>9} {'dL/db':>9}   (differences from {reference})")
    for r in results:
        if r["mode"] != "grad":
            continue
        if "error" in r:
            print(f"{r['case']:>17} {r['solver']:>11}  {r['error']}")
            continue
        peak_mib = r["peak_bytes"] / MiB if r.get("peak_bytes") is not None else None
        print(f"{r['case']:>17} {r['solver']:>11} {r['forward']:9.3f} {r['backward']:9.3f} "
              f"{fmt(peak_mib, '9.0f')} {fmt(r.get('dval_difference'), '9.1e')} "
              f"{fmt(r.get('db_difference'), '9.1e')}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
