#!/usr/bin/env python
"""``torch_sla.amg``: setup, one V-cycle, PCG with it, and its memory.

For every problem and backend this script measures the setup time of
``M = torch_sla.amg(A, backend=...)``, the time of one application ``M(r)``
(median of 20), and conjugate gradients (``pcg_solve_optimized`` to a relative
residual of 1e-8, at most 1000 iterations, random right-hand side of norm 1,
seed 0) with ``M`` as the preconditioner: iterations, time and whether it
converged; every PCG run is repeated three times.

Backends: ``pyamg`` on the CPU and, when CUDA is available, ``pyamg`` with the
levels on the GPU and ``amgx`` (needs torch-amgx). For comparison, the AmgX
preset that torch-sla 0.4.2's ``amgx_preconditioner`` used by default
(``method="amg", tol=1e-3, maxiter=1``: an absolute stopping tolerance and
AmgX's default smoother) runs as ``amgx-preset-0.4.2``.

``--memory`` (CUDA; instead of the timings, in a fresh process) measures what
a setup holds and what ``free()`` returns, for the Poisson matrix: the device
memory in use (``torch.cuda.mem_get_info``) and the memory allocated and
reserved by PyTorch's caching allocator, before a setup, after it and one
cycle, after ``free()`` and after ``torch.cuda.empty_cache()``; for AmgX
(the first AmgX setup of the process), then PyAMG, then AmgX again.

Problems (no download): the 7-point Poisson matrix in 3-D and the stiffness
matrix of Lagrange Q4 elements in 3-D (see ``benchmark_pyamg_cycle.py``).

Run::

    python benchmarks/solvers/benchmark_amg_preconditioner.py --quick
    python benchmarks/solvers/benchmark_amg_preconditioner.py --json out.json
    python benchmarks/solvers/benchmark_amg_preconditioner.py --memory
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import sys
import time
import warnings

import numpy as np
import torch

import torch_sla
from torch_sla.backends.pytorch_backend import CachedSparseMatrix, pcg_solve_optimized

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_pyamg_cycle import lagrange_qp, poisson  # noqa: E402


def problems(quick):
    if quick:
        return {"poisson-3d": poisson(20, 3), "q4-3d": lagrange_qp(3, 4, 3)}
    return {"poisson-3d": poisson(100, 3), "q4-3d": lagrange_qp(8, 4, 3)}


def coo(A, device):
    c = A.tocoo()
    return (torch.from_numpy(c.data.astype(np.float64)).to(device),
            torch.from_numpy(c.row.astype(np.int64)).to(device),
            torch.from_numpy(c.col.astype(np.int64)).to(device), A.shape)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build(kind, matrix):
    if kind == "amgx-preset-0.4.2":
        from torch_sla.backends.amgx_backend import amgx_preconditioner
        torch_sla.SOLVER_CACHE.clear()
        return amgx_preconditioner(*matrix, method="amg", tol=1e-3, maxiter=1)
    return torch_sla.amg(matrix, backend=kind.split("-")[0])


def run(kind, A, device, repeats=3, rtol=1e-8, maxiter=1000):
    matrix = coo(A, device)
    Acm = CachedSparseMatrix(*matrix)
    gen = torch.Generator(device=device).manual_seed(0)
    b = torch.randn(A.shape[0], dtype=torch.float64, device=device, generator=gen)
    b /= b.norm()
    sync(device)
    t0 = time.perf_counter()
    M = build(kind, matrix)
    sync(device)
    setup = time.perf_counter() - t0
    times = []
    for _ in range(23):
        sync(device)
        t0 = time.perf_counter()
        M(b)
        sync(device)
        times.append(time.perf_counter() - t0)
    apply = statistics.median(times[3:])
    pcg = []
    for _ in range(repeats):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sync(device)
            t0 = time.perf_counter()
            res = pcg_solve_optimized(Acm, b, atol=0.0, rtol=rtol, maxiter=maxiter,
                                      preconditioner=M, check_interval=1)
            sync(device)
        pcg.append({"iterations": int(res.num_iters), "converged": bool(res.converged),
                    "seconds": time.perf_counter() - t0})
    out = {"problem_n": A.shape[0], "nnz": int(A.nnz), "backend": kind, "device": str(device),
           "setup_seconds": setup, "apply_ms": 1e3 * apply, "pcg": pcg}
    if hasattr(M, "info"):
        info = M.info()
        out["levels"] = info.get("levels")
    del M
    return out


def memory(A, device):
    """MiB in use on the device, allocated and reserved by PyTorch, around
    setups and ``free()``: AmgX first (its first setup in the process), then
    PyAMG, then AmgX again."""
    def snapshot(label):
        gc.collect()
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        row = {"step": label, "device_in_use": (total - free) / 2**20,
               "torch_allocated": torch.cuda.memory_allocated(device) / 2**20,
               "torch_reserved": torch.cuda.memory_reserved(device) / 2**20}
        print(f"  {label:32s} device in use {row['device_in_use']:7.0f}  torch allocated "
              f"{row['torch_allocated']:7.0f}  reserved {row['torch_reserved']:7.0f}", flush=True)
        return row

    matrix = coo(A, device)
    r = torch.ones(A.shape[0], dtype=torch.float64, device=device)
    kinds = (["amgx"] if torch_sla.is_amgx_available() else []) + ["pyamg"]
    kinds += ["amgx"] if "amgx" in kinds else []
    steps = []
    for kind in kinds:
        print(f"memory (MiB), backend={kind}", flush=True)
        torch.cuda.empty_cache()
        steps.append({"backend": kind, **snapshot("before")})
        M = torch_sla.amg(matrix, backend=kind)
        M(r)
        steps.append({"backend": kind, **snapshot("after setup and one cycle")})
        M.free()
        del M
        steps.append({"backend": kind, **snapshot("after free()")})
        torch.cuda.empty_cache()
        steps.append({"backend": kind, **snapshot("after torch.cuda.empty_cache()")})
    return steps


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small sizes (a few seconds)")
    ap.add_argument("--json", default=None, help="write the results to this file")
    ap.add_argument("--memory", action="store_true", help="measure the memory (CUDA)")
    ap.add_argument("--backends", default=None,
                    help="comma-separated subset of pyamg-cpu, pyamg-cuda, amgx, "
                         "amgx-preset-0.4.2")
    args = ap.parse_args()

    cuda = torch.cuda.is_available()
    kinds = ["pyamg-cpu"]
    if cuda:
        kinds.append("pyamg-cuda")
        if torch_sla.is_amgx_available():
            kinds += ["amgx", "amgx-preset-0.4.2"]
    if args.backends:
        kinds = [k for k in args.backends.split(",") if k in kinds]

    meta = {"torch": torch.__version__, "torch_sla": torch_sla.__version__,
            "python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
            "threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name() if cuda else None}
    print(json.dumps(meta))
    if args.memory:
        if not cuda:
            raise SystemExit("--memory needs CUDA")
        mem = memory(problems(args.quick)["poisson-3d"], torch.device("cuda"))
        if args.json:
            with open(args.json, "w") as f:
                json.dump({"meta": meta, "memory": mem}, f, indent=1)
        return
    results = []
    for name, A in problems(args.quick).items():
        for kind in kinds:
            device = torch.device("cpu" if kind == "pyamg-cpu" else "cuda")
            r = run(kind, A, device)
            r["problem"] = name
            results.append(r)
            its = [(p["iterations"], p["converged"]) for p in r["pcg"]]
            secs = min(p["seconds"] for p in r["pcg"])
            print(f"{name:11s} n={r['problem_n']:8d} {kind:18s} setup {r['setup_seconds']:7.3f} s"
                  f"  apply {r['apply_ms']:8.3f} ms  PCG {its}  {secs:7.3f} s", flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"meta": meta, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
