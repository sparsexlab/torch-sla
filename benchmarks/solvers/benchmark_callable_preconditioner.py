"""PCG of the PyTorch backend with a named and with a callable preconditioner.

Times, on a 3-D Poisson matrix (7-point stencil, N^3 unknowns), the PCG loop
(``pcg_solve_fused``) and ``torch_sla.solve`` forward and forward + backward,
with the built-in ``"jacobi"`` and with the same Jacobi map given as a callable
``r -> r / diag(A)``. The two must take the same iterations; the time per
iteration shows what the loop costs (one transfer to the host per iteration,
the checks for a breakdown) and what a callable adds. The PyAMG rows time the
backend's V-cycle iteration (its hierarchy is set up in the warm-up run and
reused) with the same tolerance, relative for PyAMG. Run it against an older
checkout to compare the loop: the parts that need a callable are skipped there.

    python benchmarks/solvers/benchmark_callable_preconditioner.py --device cuda --sizes 64 100
    python benchmarks/solvers/benchmark_callable_preconditioner.py --device cpu --sizes 32 64
"""

import argparse
import platform
import statistics
import time

import numpy as np
import scipy.sparse as sp
import torch

import torch_sla
from torch_sla import SparseTensor, solve
from torch_sla.backends import is_pyamg_available
from torch_sla.backends.pytorch_backend import pcg_solve_fused


def poisson_3d(m):
    t = sp.diags([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1])
    eye = sp.identity(m)
    A = (sp.kron(sp.kron(t, eye), eye) + sp.kron(sp.kron(eye, t), eye)
         + sp.kron(sp.kron(eye, eye), t)).tocsr()
    A.sum_duplicates()
    A.sort_indices()
    return A.tocoo()


def timed(fn, device, repeat):
    times, out = [], None
    for _ in range(repeat + 1):                  # the first run warms up
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return statistics.median(times[1:]), out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)

    hardware = (torch.cuda.get_device_name(device) if device.type == "cuda"
                else platform.processor() or platform.machine())
    print(f"torch-sla {torch_sla.__version__} ({torch_sla.__file__}), torch {torch.__version__}, "
          f"{hardware}, {args.dtype}, rtol={args.rtol:g}, median of {args.repeat}")
    print(f"{'unknowns':>10} {'nnz':>10}  {'variant':<28} {'iters':>6} {'time [s]':>10} "
          f"{'per iter [ms]':>14} {'fwd+bwd [s]':>12}")

    for m in args.sizes:
        A = poisson_3d(m)
        n = A.shape[0]
        val = torch.tensor(A.data, dtype=dtype, device=device)
        row = torch.tensor(A.row, dtype=torch.int64, device=device)
        col = torch.tensor(A.col, dtype=torch.int64, device=device)
        b = torch.tensor(np.random.default_rng(0).standard_normal(n), dtype=dtype, device=device)
        w = torch.tensor(np.random.default_rng(1).standard_normal(n), dtype=dtype, device=device)
        dinv = 1.0 / torch.tensor(A.diagonal(), dtype=dtype, device=device)

        def jacobi(r):
            return r * dinv

        # the PCG loop itself
        t, res = timed(lambda: pcg_solve_fused(val, row, col, (n, n), b, atol=0.0, rtol=args.rtol,
                                               maxiter=10_000, preconditioner="jacobi"),
                       device, args.repeat)
        print(f"{n:>10} {A.nnz:>10}  {'pcg_solve_fused, jacobi':<28} {res.num_iters:>6} "
              f"{t:>10.4f} {1e3 * t / max(res.num_iters, 1):>14.4f} {'':>12}")

        variants = [("solve, 'jacobi'", dict(backend="pytorch", method="cg",
                                             preconditioner="jacobi", atol=0.0, rtol=args.rtol)),
                    ("solve, callable r / diag(A)", dict(backend="pytorch", method="cg",
                                                         preconditioner=jacobi, atol=0.0,
                                                         rtol=args.rtol))]
        if is_pyamg_available():
            variants.append(("solve, PyAMG ruge_stuben", dict(backend="pyamg", atol=args.rtol)))
        for name, kwargs in variants:
            def forward():
                return solve(SparseTensor(val, row, col, (n, n)), b, return_info=True, **kwargs)

            def forward_backward():
                v = val.clone().requires_grad_(True)
                x = solve(SparseTensor(v, row, col, (n, n)), b, **kwargs)
                (w * x).sum().backward()
                return v.grad

            try:
                t, (_, info) = timed(forward, device, args.repeat)
                t_fb, _ = timed(forward_backward, device, args.repeat)
            except (TypeError, ValueError) as error:     # an older torch-sla
                print(f"{n:>10} {A.nnz:>10}  {name:<28} n/a ({type(error).__name__})")
                continue
            iters = info.iter_count
            per_iter = f"{1e3 * t / iters:>14.4f}" if iters else f"{'n/a':>14}"
            print(f"{n:>10} {A.nnz:>10}  {name:<28} {iters or 'n/a':>6} {t:>10.4f} {per_iter} "
                  f"{t_fb:>12.4f}")


if __name__ == "__main__":
    main()
