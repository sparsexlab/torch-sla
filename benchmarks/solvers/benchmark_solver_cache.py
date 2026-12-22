#!/usr/bin/env python3
"""Benchmark per-solve lookup cost of ``torch_sla.solver_cache``.

Measures, for ``float64`` and ``float32`` COO matrices from ``1e3`` up to
``1e6`` non-zeros on CPU or CUDA:

* **same-obj**: repeated cache hit with the exact same ``(val, row, col)``
  tensors (confirmed via exact ``torch.equal`` on all three tensors).
* **8-in-bucket**: cache hit rotating across 8 distinct cached matrices
  sharing the exact same ``(shape, dtype, device, nnz)`` bucket (weakref
  ordering compares the matching entry first).
* **cloned-obj**: cache hit when distinct tensor objects with identical
  values and indices are passed.
* **miss-8-bucket**: cache miss against an 8-entry bucket of distinct
  matrices sharing the same ``(shape, dtype, device, nnz)`` (new ``val``
  tensor differing at index 0, including snapshot cloning & eviction).
* **pyamg-solve** (optional, when PyAMG is installed): end-to-end
  cache-hit ``torch_sla.solve(..., backend="pyamg")`` latency on 3-D
  Poisson matrices.

Usage::

    python benchmarks/solvers/benchmark_solver_cache.py --device cpu
    python benchmarks/solvers/benchmark_solver_cache.py --device cuda
"""
from __future__ import annotations

import argparse
import platform
import time

import numpy as np
import scipy.sparse as sp
import torch

import torch_sla
from torch_sla import SOLVER_CACHE, SparseTensor, solve
from torch_sla.backends import is_pyamg_available
from torch_sla.solver_cache import SolverCache, make_key


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _poisson_3d(m: int):
    t = sp.diags([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1])
    eye = sp.identity(m)
    A = (
        sp.kron(sp.kron(t, eye), eye)
        + sp.kron(sp.kron(eye, t), eye)
        + sp.kron(sp.kron(eye, eye), t)
    ).tocsr()
    A.sum_duplicates()
    A.sort_indices()
    return A.tocoo()


def bench_lookup(device: torch.device, sizes: list[int]) -> None:
    hw = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else (platform.processor() or platform.machine())
    )
    print(
        f"SolverCache lookup benchmark "
        f"(device={device}, hw={hw}, torch={torch.__version__}, "
        f"torch_sla={torch_sla.__file__})"
    )
    print(
        f"{'dtype':8s} {'nnz':>10s} {'same-obj (us)':>14s} "
        f"{'8-in-bkt (us)':>14s} {'cloned (us)':>13s} {'miss-8 (us)':>13s}"
    )

    for dtype in (torch.float64, torch.float32):
        for nnz in sizes:
            n = max(16, nnz // 5)
            gen = torch.Generator().manual_seed(0)
            val = torch.randn(nnz, dtype=dtype, generator=gen).to(device)
            row = torch.randint(0, n, (nnz,), dtype=torch.int64, generator=gen).to(device)
            col = torch.randint(0, n, (nnz,), dtype=torch.int64, generator=gen).to(device)
            shape = (n, n)
            dev_idx = val.device.index

            cache = SolverCache(max_size=8)
            cache.get_or_build(
                ("pyamg-hierarchy", make_key(val, row, col, shape), dev_idx, "ruge_stuben", ()),
                lambda: 1,
            )

            iters = 1000 if nnz <= 10_000 else (300 if nnz <= 100_000 else 60)
            for _ in range(10):
                cache.get_or_build(
                    ("pyamg-hierarchy", make_key(val, row, col, shape), dev_idx, "ruge_stuben", ()),
                    lambda: 1,
                )
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                cache.get_or_build(
                    ("pyamg-hierarchy", make_key(val, row, col, shape), dev_idx, "ruge_stuben", ()),
                    lambda: 1,
                )
            _sync(device)
            t_same = (time.perf_counter() - t0) * 1e6 / iters

            cache8 = SolverCache(max_size=8)
            vals8 = []
            for k in range(8):
                vk = val.clone()
                vk[0] = float(k + 10)
                vals8.append(vk)
                cache8.get_or_build(
                    ("pyamg-hierarchy", make_key(vk, row, col, shape), dev_idx, "ruge_stuben", ()),
                    lambda k=k: k,
                )
            _sync(device)
            t0 = time.perf_counter()
            for i in range(iters):
                vk = vals8[i & 7]
                cache8.get_or_build(
                    ("pyamg-hierarchy", make_key(vk, row, col, shape), dev_idx, "ruge_stuben", ()),
                    lambda: -1,
                )
            _sync(device)
            t_bucket = (time.perf_counter() - t0) * 1e6 / iters

            val_c, row_c, col_c = val.clone(), row.clone(), col.clone()
            iters_c = max(25, iters // 2)
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(iters_c):
                cache.get_or_build(
                    ("pyamg-hierarchy", make_key(val_c, row_c, col_c, shape), dev_idx, "ruge_stuben", ()),
                    lambda: 1,
                )
                cache.get_or_build(
                    ("pyamg-hierarchy", make_key(val, row, col, shape), dev_idx, "ruge_stuben", ()),
                    lambda: 1,
                )
            _sync(device)
            t_clone = (time.perf_counter() - t0) * 1e6 / (2 * iters_c)

            # Miss against a full 8-entry bucket (new values each step, fixed pattern).
            iters_m = 200 if nnz <= 10_000 else (60 if nnz <= 100_000 else 20)
            miss_vals = []
            for k in range(iters_m):
                vm = val.clone()
                vm[0] = float(1000 + k)
                miss_vals.append(vm)
            _sync(device)
            t0 = time.perf_counter()
            for vm in miss_vals:
                cache8.get_or_build(
                    ("pyamg-hierarchy", make_key(vm, row, col, shape), dev_idx, "ruge_stuben", ()),
                    lambda: 0,
                )
            _sync(device)
            t_miss = (time.perf_counter() - t0) * 1e6 / iters_m

            print(
                f"{str(dtype).split('.')[1]:8s} {nnz:10d} "
                f"{t_same:14.2f} {t_bucket:14.2f} {t_clone:13.2f} {t_miss:13.2f}"
            )


def bench_pyamg_solve(device: torch.device, grids: list[int]) -> None:
    if not is_pyamg_available():
        print("\nPyAMG not installed; skipping end-to-end pyamg solve benchmark.")
        return
    print("\nEnd-to-end PyAMG cache-hit solve (3-D Poisson, tol=1e-8 / 1e-5):")
    print(f"{'grid':8s} {'n':>8s} {'nnz':>10s} {'dtype':8s} {'solve (ms)':>12s} {'iters':>6s}")
    for m in grids:
        A_coo = _poisson_3d(m)
        n = A_coo.shape[0]
        nnz = A_coo.nnz
        for dtype in (torch.float64, torch.float32):
            val = torch.tensor(A_coo.data, dtype=dtype, device=device)
            row = torch.tensor(A_coo.row, dtype=torch.int64, device=device)
            col = torch.tensor(A_coo.col, dtype=torch.int64, device=device)
            A = SparseTensor(val, row, col, (n, n))
            b = torch.ones(n, dtype=dtype, device=device)
            tol = 1e-8 if dtype == torch.float64 else 1e-5

            SOLVER_CACHE.clear()
            # Warmup (builds hierarchy)
            _, info = solve(A, b, backend="pyamg", atol=tol, maxiter=50, return_info=True)
            _sync(device)
            reps = 10
            t0 = time.perf_counter()
            for _ in range(reps):
                solve(A, b, backend="pyamg", atol=tol, maxiter=50)
            _sync(device)
            ms = (time.perf_counter() - t0) * 1e3 / reps
            print(
                f"{m}x{m}x{m:<3d} {n:8d} {nnz:10d} "
                f"{str(dtype).split('.')[1]:8s} {ms:12.3f} {info.iter_count:6d}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[1_000, 10_000, 100_000, 1_000_000],
    )
    parser.add_argument("--grids", type=int, nargs="+", default=[16, 24])
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    bench_lookup(device, args.sizes)
    bench_pyamg_solve(device, args.grids)


if __name__ == "__main__":
    main()
