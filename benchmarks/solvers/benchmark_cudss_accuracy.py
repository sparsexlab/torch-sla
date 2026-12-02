"""Benchmark: cuDSS accuracy controls (``CudssOptions``, ``check_residual``).

Prints, on one GPU:

1. **Iterative refinement on ill-behaved systems.** The relative residual
   ``max ||A x - b||_inf / ||b||_inf`` over a few right-hand sides and the time
   per solve (kept factors: SOLVE phase only) and per refactor + solve, with
   cuDSS's defaults and with ``CudssOptions(ir_n_steps=1)``, next to SciPy's
   SuperLU. The systems:

   * ``saddle``: a symmetric indefinite saddle-point matrix -- the 5-point
     Laplacian of an ``m x m`` grid (diagonal 4) and one multiplier per 2 x 2
     block of grid nodes (a row of ones over its four nodes) with ``-1e-8`` on
     the multipliers' diagonal, so the diagonal spans 4 to 1e-8;
   * ``scaled``: a random complex symmetric matrix (6 entries per row plus a
     ``3 + 0.7j`` shift) scaled symmetrically by ``s_i`` spanning 5 decades
     (``D A D`` with ``D = diag(logspace(0, 5))``) and right-hand sides scaled
     by ``D`` as well, the system of ``sla-factor/measure_modes.py`` q3.

2. **Host threads of the reordering.** ``fac.info()["analysis_seconds"]`` of a
   7-point 3-D Laplacian with the defaults and with
   ``CudssOptions(host_nthreads=16, threading_lib=...)`` (the threading layer
   from ``$CUDSS_THREADING_LIB``, else the one next to the libcudss in use).

3. **The cost of ``check_residual``.** Time per ``A.solve(b, backend="cudss")``
   that reuses its plan (same matrix) and per ``fac.solve(b)``, without and with
   ``check_residual=1e-8``.

Times are medians of repeated calls, each bracketed by ``torch.cuda.synchronize()``::

    python benchmarks/solvers/benchmark_cudss_accuracy.py
"""
import argparse
import glob
import os
import statistics
import time

import numpy as np
import torch

import torch_sla
from torch_sla import CUDSS_CACHE, CudssOptions, SparseTensor

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
except ImportError:  # pragma: no cover
    sp = spla = None


def sync():
    torch.cuda.synchronize()


def timed(fn, repeats=20, budget=10.0):
    times = []
    start = time.perf_counter()
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t0)
        if time.perf_counter() - start > budget:
            break
    return statistics.median(times)


def ms(t):
    return f"{1e3 * t:8.3f}"


def loaded_libcudss():
    """Paths of the libcudss this process has loaded (Linux: /proc/self/maps)."""
    from torch_sla.backends import nvmath_backend
    cudss = nvmath_backend._load_cudss()[0]
    cudss.destroy(cudss.create())                 # libcudss is loaded from here on
    try:
        with open("/proc/self/maps") as maps:
            return sorted({line.split()[-1] for line in maps if "libcudss.so" in line})
    except OSError:
        return []


def threading_library():
    """$CUDSS_THREADING_LIB, else the threading layer next to the libcudss in use."""
    path = os.environ.get("CUDSS_THREADING_LIB")
    if path and os.path.exists(path):
        return path
    for lib in loaded_libcudss():
        hits = sorted(glob.glob(os.path.join(os.path.dirname(lib), "libcudss_mtlayer_gomp.so*")))
        if hits:
            return hits[0]
    return None


# ----------------------------------------------------------------------
# systems
# ----------------------------------------------------------------------

def saddle_point(m, eps=1e-8, device="cuda"):
    idx = torch.arange(m * m).reshape(m, m)
    rows, cols, vals = [idx.flatten()], [idx.flatten()], [torch.full((m * m,), 4.0, dtype=torch.float64)]
    for a, c in ((idx[:-1, :], idx[1:, :]), (idx[:, :-1], idx[:, 1:])):
        a, c = a.flatten(), c.flatten()
        rows += [a, c]
        cols += [c, a]
        vals += [torch.full((a.numel(),), -1.0, dtype=torch.float64)] * 2
    k = m // 2
    blk = torch.arange(k * k)
    bi, bj = blk // k, blk % k
    nodes = torch.stack([idx[2 * bi, 2 * bj], idx[2 * bi + 1, 2 * bj], idx[2 * bi, 2 * bj + 1],
                         idx[2 * bi + 1, 2 * bj + 1]], 1).flatten()
    mult = (m * m + blk)[:, None].expand(-1, 4).flatten()
    rows += [mult, nodes, m * m + blk]
    cols += [nodes, mult, m * m + blk]
    vals += [torch.ones(mult.numel(), dtype=torch.float64)] * 2 + [torch.full((k * k,), -eps, dtype=torch.float64)]
    n = m * m + k * k
    return torch.cat(vals).to(device), torch.cat(rows).to(device), torch.cat(cols).to(device), n


def scaled_complex_symmetric(n, decades=5.0, seed=3, density=6, device="cuda"):
    g = torch.Generator().manual_seed(seed)
    r = torch.randint(0, n, (density * n,), generator=g)
    c = torch.randint(0, n, (density * n,), generator=g)
    v = torch.complex(torch.randn(density * n, generator=g, dtype=torch.float64),
                      torch.randn(density * n, generator=g, dtype=torch.float64))
    rows = torch.cat([r, c, torch.arange(n)])
    cols = torch.cat([c, r, torch.arange(n)])
    vals = torch.cat([v, v, torch.full((n,), 3.0 + 0.7j, dtype=torch.complex128)])
    s = torch.logspace(0, decades, n, dtype=torch.float64)
    vals = vals * (s[rows] * s[cols])
    return vals.to(device), rows.to(device), cols.to(device), n, s.to(device)


def laplacian_3d(m, device="cuda"):
    idx = torch.arange(m ** 3, device=device).reshape(m, m, m)
    rows, cols = [idx.flatten()], [idx.flatten()]
    vals = [torch.full((m ** 3,), 6.1, dtype=torch.float64, device=device)]
    for d in range(3):
        a = idx.narrow(d, 0, m - 1).flatten()
        c = idx.narrow(d, 1, m - 1).flatten()
        rows += [a, c]
        cols += [c, a]
        vals += [torch.full((a.numel(),), -1.0, dtype=torch.float64, device=device)] * 2
    return torch.cat(vals), torch.cat(rows), torch.cat(cols), m ** 3


def residual(val, row, col, n, B, X):
    """max_j ||b_j - A x_j||_inf / ||b_j||_inf (columns of B, X)."""
    AX = torch.zeros_like(X).index_add_(0, row, val[:, None] * X[col])
    return float(((B - AX).abs().amax(0) / B.abs().amax(0)).max())


def rhs(n, dtype, k, device="cuda", seed=0):
    g = torch.Generator().manual_seed(seed)
    B = torch.randn(n, k, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        B = torch.complex(B, torch.randn(n, k, generator=g, dtype=torch.float64))
    return B.to(device)


# ----------------------------------------------------------------------
# 1. refinement
# ----------------------------------------------------------------------

def refinement(name, system, mtype, k=4):
    val, row, col, n = system[:4]
    B = rhs(n, val.dtype, k)
    if len(system) > 4:                          # scaled like the matrix (measure_modes.py q3)
        B = B * system[4][:, None]
    A = SparseTensor(val, row, col, (n, n))
    line = {}
    for label, opts in (("default", None), ("ir_n_steps=1", CudssOptions(ir_n_steps=1))):
        with A.factorize(mtype, options=opts) as fac:
            X = fac.solve(B)
            res = max(residual(val, row, col, n, B, fac.solve(B)) for _ in range(3))
            res = max(res, residual(val, row, col, n, B, X))
            t_solve = timed(lambda: fac.solve(B[:, 0]))
            t_refactor = timed(lambda: (fac.refactor(val), fac.solve(B[:, 0])), repeats=10)
            npiv = fac.info()["npivots"]
        line[label] = (res, t_solve, t_refactor, npiv)
    sres = float("nan")
    if spla is not None:
        Ah = sp.coo_matrix((val.cpu().numpy(), (row.cpu().numpy(), col.cpu().numpy())), shape=(n, n)).tocsc()
        Xs = torch.from_numpy(spla.splu(Ah).solve(B.cpu().numpy())).to("cuda")
        sres = residual(val, row, col, n, B, Xs)
    for label, (res, t_solve, t_refactor, npiv) in line.items():
        print(f"| {name} (n = {n}, {mtype}) | {label:12s} | {res:9.2e} | {ms(t_solve)} | {ms(t_refactor)} | "
              f"{npiv} | {sres:9.2e} |", flush=True)


# ----------------------------------------------------------------------
# 2. host threads
# ----------------------------------------------------------------------

def host_threads(m, lib, repeats=3):
    val, row, col, n = laplacian_3d(m)
    A = SparseTensor(val, row, col, (n, n))
    with A.factorize("spd", options=CudssOptions(host_nthreads=16, threading_lib=lib)):
        pass                                     # warm-up: kernels and the threading layer loaded
    out = {}
    for label, opts in (("1 thread (default)", None),
                        ("host_nthreads=16", CudssOptions(host_nthreads=16, threading_lib=lib))):
        times = []
        for _ in range(repeats):
            with A.factorize("spd", options=opts) as fac:
                times.append(fac.info()["analysis_seconds"])
                x = fac.solve(torch.ones(n, dtype=torch.float64, device="cuda"))
        out[label] = (statistics.median(times), min(times))
        b = torch.ones(n, dtype=torch.float64, device="cuda")
        assert residual(val, row, col, n, b[:, None], x[:, None]) < 1e-10
    t1, t16 = out["1 thread (default)"][0], out["host_nthreads=16"][0]
    print(f"| 3-D Laplacian, n = {n} | {ms(t1)} | {ms(t16)} | {t1 / t16:5.2f} |", flush=True)


# ----------------------------------------------------------------------
# 3. the cost of the check
# ----------------------------------------------------------------------

def check_cost(m):
    val, row, col, n = laplacian_3d(m)
    A = SparseTensor(val, row, col, (n, n))
    b = torch.ones(n, dtype=torch.float64, device="cuda")
    CUDSS_CACHE.clear()
    A.solve(b, backend="cudss", method="cholesky")                     # plan in the cache
    t0 = timed(lambda: A.solve(b, backend="cudss", method="cholesky"))
    t1 = timed(lambda: A.solve(b, backend="cudss", method="cholesky", check_residual=1e-8))
    with A.factorize("spd") as fac:
        f0 = timed(lambda: fac.solve(b))
        f1 = timed(lambda: fac.solve(b, check_residual=1e-8))
    print(f"| 3-D Laplacian, n = {n} | {ms(t0)} | {ms(t1)} | {ms(t1 - t0)} | {ms(f0)} | {ms(f1)} | "
          f"{ms(f1 - f0)} |", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--saddle", type=int, nargs="+", default=[30, 100], help="grid sizes m of the saddle point")
    ap.add_argument("--scaled", type=int, nargs="+", default=[4000], help="sizes of the scaled system")
    ap.add_argument("--threads", type=int, nargs="+", default=[46, 80], help="3-D Laplacian grid sizes m")
    ap.add_argument("--check", type=int, nargs="+", default=[22, 46], help="3-D Laplacian grid sizes m")
    args = ap.parse_args()
    if not (torch.cuda.is_available() and torch_sla.is_cudss_available()):
        raise SystemExit("needs CUDA and cuDSS (nvmath-python)")
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name()}", flush=True)
    torch.zeros(1, device="cuda")

    print("\n1. Refinement: residual max_j ||A x_j - b_j||_inf / ||b_j||_inf (4 right-hand sides), ms per solve "
          "(kept factors, one rhs) and per refactor + solve, NPIVOTS, SciPy SuperLU's residual")
    print("| system | options | residual | solve ms | refactor + solve ms | npivots | SciPy residual |")
    print("|---|---|---|---|---|---|---|")
    for m in args.saddle:
        system = saddle_point(m)
        refinement("saddle", system, "symmetric")
        refinement("saddle", system, "general")
    for n in args.scaled:
        system = scaled_complex_symmetric(n)
        refinement("scaled", system, "symmetric")
        refinement("scaled", system, "general")

    print("\n2. Analysis (reordering + symbolic factorization) in ms, median of 3, spd")
    lib = threading_library()
    if lib is None:
        print("cuDSS's threading layer (libcudss_mtlayer_gomp) not found: skipped")
    else:
        print(f"libcudss: {', '.join(loaded_libcudss())}")
        print(f"threading layer: {lib}")
        print("| system | 1 thread | 16 threads | speed-up |")
        print("|---|---|---|---|")
        for m in args.threads:
            host_threads(m, lib)

    print("\n3. check_residual=1e-8: ms per solve without / with the check")
    print("| system | A.solve (cached plan) | with check | cost | fac.solve | with check | cost |")
    print("|---|---|---|---|---|---|---|")
    for m in args.check:
        check_cost(m)


if __name__ == "__main__":
    main()
