"""Benchmark: reuse of cuDSS analyses and factors (``CUDSS_CACHE``, ``SparseFactorization``).

For a 7-point 3-D Laplacian (+0.1 I) at the requested sizes, factorised as
``spd`` (Cholesky) and as ``general`` (LU), prints

* the time of ``A.solve(b, backend="cudss")`` with the plan cache disabled
  (torch-sla 0.4.1: analysis + factorization + solve at every call), with the
  cache for the same matrix (solve only) and with the cache for new values of
  the same pattern (numeric factorization + solve);
* forward + backward of a solve with and without the cache;
* ``SparseFactorization``: the first ``factorize()``, ``solve`` with 1 / 8 / 64
  right-hand sides, ``refactor()``;
* device memory: ``fac.info()``, ``CUDSS_CACHE.stats()`` and
  ``torch.cuda.mem_get_info`` before, after ``factorize()`` and after ``free()``.

Times are medians of repeated calls, each bracketed by ``torch.cuda.synchronize()``.
Needs CUDA and nvmath-python with cuDSS; uses torch and torch_sla only::

    python benchmarks/solvers/benchmark_cudss_factor_reuse.py --sizes 1e4 1e5 1e6 --types spd general
"""
import argparse
import math
import statistics
import time

import torch

import torch_sla
from torch_sla import CUDSS_CACHE, SparseTensor

GiB = 2 ** 30


def laplacian_3d(m, device):
    """7-point Laplacian + 0.1 I on an m^3 grid (COO, float64, SPD)."""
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


def sync():
    torch.cuda.synchronize()


def timed(fn, repeats, budget):
    """Median seconds of ``fn()`` over up to ``repeats`` calls (fewer once ``budget`` s are spent)."""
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
    return statistics.median(times), len(times)


def used_gib():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / GiB


def residual(A, x, b):
    return float((A @ x - b).abs().max() / b.abs().max())


def ms(t):
    return f"{1e3 * t:9.2f}"


def run_case(m, kind, args, rows_out):
    device = torch.device("cuda")
    val, row, col, n = laplacian_3d(m, device)
    method = "cholesky" if kind == "spd" else "lu"
    A = SparseTensor(val, row, col, (n, n))
    g = torch.Generator(device=device).manual_seed(0)
    b = torch.randn(n, dtype=torch.float64, device=device, generator=g)
    w = torch.randn(n, dtype=torch.float64, device=device, generator=g)
    news = [val * (1.0 + 1e-3 * (k + 1)) for k in range(args.repeats + 1)]
    reps, budget = args.repeats, args.budget
    print(f"\n=== 7-point Laplacian, m = {m}: n = {n:,}, nnz = {val.numel():,}; type {kind} "
          f"(A.solve(..., backend='cudss', method='{method}'))", flush=True)

    def solve(values=val):
        return SparseTensor(values, row, col, (n, n)).solve(b, backend="cudss", method=method)

    def fwd_bwd():
        v = val.detach().clone().requires_grad_(True)
        x = SparseTensor(v, row, col, (n, n)).solve(b, backend="cudss", method=method)
        (x * w).sum().backward()

    out = {"n": n, "type": kind}

    # -- the cache disabled: torch-sla 0.4.1 behaviour ----------------------
    CUDSS_CACHE.enabled = False
    CUDSS_CACHE.reset_stats()
    x = solve()
    out["res_off"] = residual(A, x, b)
    out["off"], k_off = timed(solve, reps, budget)
    out["fb_off"], _ = timed(fwd_bwd, reps, budget)
    print(f"  A.solve, cache disabled (0.4.1)        {ms(out['off'])} ms   ({k_off} calls, "
          f"residual {out['res_off']:.1e})", flush=True)
    print(f"  forward + backward, cache disabled     {ms(out['fb_off'])} ms", flush=True)

    # -- the cache enabled -------------------------------------------------------
    CUDSS_CACHE.enabled = True
    CUDSS_CACHE.clear()
    CUDSS_CACHE.reset_stats()
    t0 = time.perf_counter()
    x = solve()                                   # builds the plan
    sync()
    out["first"] = time.perf_counter() - t0
    out["res_on"] = residual(A, x, b)
    out["same"], k_same = timed(solve, reps, budget)
    it = iter(news)
    out["new"], k_new = timed(lambda: solve(next(it)), reps, budget)
    fwd_bwd()                                     # plans of the backward pass (A^H for LU)
    out["fb_on"], _ = timed(fwd_bwd, reps, budget)
    s = CUDSS_CACHE.stats()
    out["cache_gib"] = sum(s["bytes"].values()) / GiB
    print(f"  A.solve, cache, first call (plan)      {ms(out['first'])} ms", flush=True)
    print(f"  A.solve, cache, same matrix            {ms(out['same'])} ms   ({k_same} calls, "
          f"residual {out['res_on']:.1e})", flush=True)
    print(f"  A.solve, cache, new values             {ms(out['new'])} ms   ({k_new} calls)", flush=True)
    print(f"  forward + backward, cache              {ms(out['fb_on'])} ms", flush=True)
    print(f"  CUDSS_CACHE.stats(): plans {s['plans']}, bytes "
          f"{ {k: f'{v / GiB:.3f} GiB' for k, v in s['bytes'].items()} }, analyses {s['analyses']}, "
          f"factorizations {s['factorizations']}, solves {s['solves']}, value_hits {s['value_hits']}, "
          f"evictions {s['evictions']}, temporary {s['temporary']}", flush=True)

    # -- SparseFactorization -------------------------------------------------------
    CUDSS_CACHE.clear()
    sync()
    torch.cuda.empty_cache()
    before = used_gib()
    sync()
    t0 = time.perf_counter()
    fac = A.factorize(matrix_type=kind)
    sync()
    out["factorize"] = time.perf_counter() - t0
    after = used_gib()
    info = fac.info()
    B8 = torch.randn(n, 8, dtype=torch.float64, device=device, generator=g)
    B64 = torch.randn(n, 64, dtype=torch.float64, device=device, generator=g)
    out["res_fac"] = residual(A, fac.solve(b), b)
    out["fs1"], _ = timed(lambda: fac.solve(b), reps, budget)
    out["fs8"], _ = timed(lambda: fac.solve(B8), reps, budget)
    out["fs64"], _ = timed(lambda: fac.solve(B64), reps, budget)
    it = iter(news)
    out["refactor"], _ = timed(lambda: fac.refactor(next(it)), reps, budget)
    fac.free()
    sync()
    torch.cuda.empty_cache()
    freed = used_gib()
    out["fac_gib"] = info["device_memory_bytes"] / GiB
    print(f"  factorize() (first)                    {ms(out['factorize'])} ms   (analysis "
          f"{ms(info['analysis_seconds'] or math.nan).strip()} ms, factorization "
          f"{ms(info['factorization_seconds'] or math.nan).strip()} ms)", flush=True)
    print(f"  fac.solve, 1 / 8 / 64 rhs              {ms(out['fs1'])} / {ms(out['fs8']).strip()} / "
          f"{ms(out['fs64']).strip()} ms   (residual {out['res_fac']:.1e})", flush=True)
    print(f"  fac.refactor()                         {ms(out['refactor'])} ms", flush=True)
    print(f"  fac.info(): device_memory_bytes {out['fac_gib']:.3f} GiB, factor_nnz {info['factor_nnz']}, "
          f"npivots {info['npivots']}", flush=True)
    print(f"  mem_get_info used: before {before:.3f} GiB, after factorize {after:.3f} GiB "
          f"(+{after - before:.3f}), after free {freed:.3f} GiB", flush=True)
    rows_out.append(out)
    del news


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sizes", nargs="+", default=["1e4", "1e5"],
                        help="numbers of unknowns (rounded to a cube), e.g. 1e4 1e5 1e6")
    parser.add_argument("--types", nargs="+", default=["spd", "general"], choices=["spd", "general"])
    parser.add_argument("--repeats", type=int, default=5, help="calls per measurement (median)")
    parser.add_argument("--budget", type=float, default=30.0,
                        help="seconds after which a measurement stops repeating")
    parser.add_argument("--max-bytes-fraction", type=float, default=0.5,
                        help="CUDSS_CACHE byte budget as a fraction of the device memory (default 0.5, "
                             "so that the plans of A and A^H of a 1e6 LU both fit)")
    args = parser.parse_args()
    if not (torch.cuda.is_available() and torch_sla.is_cudss_available()):
        raise SystemExit("needs CUDA and nvmath-python with cuDSS")

    total = torch.cuda.get_device_properties(0).total_memory
    CUDSS_CACHE.set_limits(max_plans=8, max_bytes=int(args.max_bytes_fraction * total))
    print(f"torch {torch.__version__}, torch_sla {torch_sla.__version__}, {torch.cuda.get_device_name(0)} "
          f"({total / GiB:.0f} GiB); CUDSS_CACHE budget {args.max_bytes_fraction:.0%} of the device")
    # warm-up: library load, first handle
    v, r, c, n = laplacian_3d(6, "cuda")
    SparseTensor(v, r, c, (n, n)).solve(torch.ones(n, dtype=torch.float64, device="cuda"), backend="cudss")
    CUDSS_CACHE.clear()

    rows_out = []
    for size in args.sizes:
        m = max(2, round(float(size) ** (1.0 / 3.0)))
        for kind in args.types:
            run_case(m, kind, args, rows_out)
            CUDSS_CACHE.clear()
            torch.cuda.empty_cache()

    print("\nSummary (ms, medians; GiB of device memory)\n")
    print("| n | type | solve, cache off (0.4.1) | solve, same matrix | solve, new values | "
          "fwd+bwd off | fwd+bwd on | factorize() | fac.solve 1 / 8 / 64 | refactor() | factors GiB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for o in rows_out:
        print(f"| {o['n']:,} | {o['type']} | {1e3 * o['off']:.1f} | {1e3 * o['same']:.2f} | "
              f"{1e3 * o['new']:.1f} | {1e3 * o['fb_off']:.1f} | {1e3 * o['fb_on']:.1f} | "
              f"{1e3 * o['factorize']:.1f} | {1e3 * o['fs1']:.2f} / {1e3 * o['fs8']:.2f} / "
              f"{1e3 * o['fs64']:.2f} | {1e3 * o['refactor']:.1f} | {o['fac_gib']:.3f} |")


if __name__ == "__main__":
    main()
