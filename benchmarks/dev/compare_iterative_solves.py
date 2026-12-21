"""Compare the iterative solves of two torch-sla checkouts, bitwise.

Runs a fixed set of solves with named preconditioners -- every method of the
PyTorch backend with each preconditioner, real / complex Hermitian / float32,
one and three right-hand sides, a few that do not converge, mixed precision,
``torch_sla.solve`` and PyAMG -- forward and backward, and saves ``x`` and the
gradients with respect to ``b`` and the matrix values. ``compare`` then says
which results differ between two runs (``torch.equal``), and which calls raise
in one checkout and not in the other.

    python benchmarks/dev/compare_iterative_solves.py run  <checkout-a> a.pt
    python benchmarks/dev/compare_iterative_solves.py run  <checkout-b> b.pt
    python benchmarks/dev/compare_iterative_solves.py compare a.pt b.pt

Run both on the same machine; PyAMG's smoothed aggregation differs between two
runs of the same checkout at the 1e-12 level (its setup is not deterministic).
"""

import sys
import warnings


def problems():
    import numpy as np
    import scipy.sparse as sp

    def diffusion(m=16, seed=0, contrast=100.0, phase=False):
        """-div(k grad u) on an m x m grid, Dirichlet boundary, k log-uniform in
        [1, contrast]; ``phase=True``: a magnetic Laplacian (Hermitian)."""
        rng = np.random.default_rng(seed)
        k = np.exp(rng.uniform(0.0, np.log(contrast), size=(m, m)))
        eye = sp.identity(m)
        d1 = sp.diags([np.ones(m), -np.ones(m)], [0, -1], shape=(m + 1, m))
        kx = np.pad(k, ((0, 0), (1, 1)), mode="edge")
        ky = np.pad(k, ((1, 1), (0, 0)), mode="edge")
        wx = (2 * kx[:, :-1] * kx[:, 1:] / (kx[:, :-1] + kx[:, 1:])).ravel()
        wy = (2 * ky[:-1, :] * ky[1:, :] / (ky[:-1, :] + ky[1:, :])).ravel()
        gx, gy = sp.kron(eye, d1).tocoo(), sp.kron(d1, eye).tocoo()
        if phase:
            def twist(g):
                g = g.astype(np.complex128)
                angle = rng.uniform(0, 2 * np.pi, size=g.shape[0])
                g.data = np.where(g.data < 0, g.data * np.exp(1j * angle[g.row]), g.data)
                return g
            gx, gy = twist(gx), twist(gy)
        gx, gy = gx.tocsr(), gy.tocsr()
        A = (gx.conj().T @ sp.diags(wx) @ gx + gy.conj().T @ sp.diags(wy) @ gy).tocsr()
        A.sum_duplicates()
        A.sort_indices()
        return A

    upwind = sp.kron(sp.identity(16), sp.diags([np.ones(16), -np.ones(15)], [0, -1]))
    convection = (diffusion() + 20.0 * upwind).tocsr()
    convection.sum_duplicates()
    convection.sort_indices()
    return diffusion(), diffusion(phase=True), convection


def run(checkout, out_path):
    sys.path.insert(0, checkout)
    import numpy as np
    import torch
    import torch_sla
    from torch_sla import SparseTensor, solve, spsolve
    warnings.simplefilter("ignore")
    print("torch_sla from", torch_sla.__file__, file=sys.stderr)

    def coo(A, dtype):
        A = A.tocoo()
        return (torch.tensor(A.data, dtype=dtype), torch.tensor(A.row, dtype=torch.int64),
                torch.tensor(A.col, dtype=torch.int64), A.shape)

    def rhs(n, seed, k=None, complex_=False, dtype=torch.float64):
        rng = np.random.default_rng(seed)
        size = (n,) if k is None else (n, k)
        b = rng.standard_normal(size)
        if complex_:
            b = b + 1j * rng.standard_normal(size)
        return torch.tensor(b, dtype=dtype)

    results = {}

    def case(name, A, dtype, method, pc, k=None, complex_=False, backend="pytorch",
             mixed=False, api="spsolve", **kwargs):
        try:
            val, row, col, shape = coo(A, dtype)
            val.requires_grad_(True)
            b = rhs(shape[0], 1, k, complex_, dtype).requires_grad_(True)
            w = rhs(shape[0], 2, k, complex_, dtype)
            if api == "spsolve":
                x = spsolve(val, row, col, shape, b, backend=backend, method=method,
                            preconditioner=pc, mixed_precision=mixed, **kwargs)
            else:
                x = solve(SparseTensor(val, row, col, shape), b, backend=backend, method=method,
                          preconditioner=pc, mixed_precision=mixed, **kwargs)
            ((w.conj() * x).real.sum() + 0.25 * (x.abs() ** 2).sum()).backward()
            results[name] = {"x": x.detach().clone(), "grad_values": val.grad.clone(),
                             "grad_b": b.grad.clone()}
        except Exception as error:                  # recorded, compared as text
            results[name] = f"{type(error).__name__}: {str(error)[:120]}"

    S, H, N = problems()
    preconditioners = ["jacobi", "none", "ssor", "ic0", "block_jacobi", "polynomial", "amg"]
    for method in ["cg", "bicgstab", "gmres", "minres"]:
        for pc in preconditioners:
            for k in (None, 3):
                case(f"real-{method}-{pc}-k{k}", S, torch.float64, method, pc, k)
                case(f"complex-{method}-{pc}-k{k}", H, torch.complex128, method, pc, k,
                     complex_=True)
            case(f"float32-{method}-{pc}", S, torch.float32, method, pc)
    for method in ["bicgstab", "gmres"]:
        for pc in ["jacobi", "none", "ssor", "ilu0"]:
            case(f"nonsymmetric-{method}-{pc}", N, torch.float64, method, pc)
    for method in ["lsqr", "lsmr"]:
        for k in (None, 3):
            case(f"real-{method}-k{k}", S, torch.float64, method, "none", k)
    case("float32-cg-mixed", S, torch.float32, "cg", "jacobi", mixed=True)
    case("float64-cg-mixed", S, torch.float64, "cg", "jacobi", mixed=True)
    for pc in ["jacobi", "ssor", None]:
        case(f"solve-cg-{pc}", S, torch.float64, "cg", pc, api="solve")
        case(f"solve-cg-{pc}-atol", S, torch.float64, "cg", pc, api="solve", atol=1e-6)
    case("solve-auto", S, torch.float64, "auto", None, backend="auto", api="solve")
    case("solve-scipy-cg", S, torch.float64, "cg", "jacobi", backend="scipy", api="solve")
    for method in ["cg", "bicgstab", "gmres", "minres"]:
        case(f"real-{method}-jacobi-maxiter5", S, torch.float64, method, "jacobi", maxiter=5)
    try:
        import pyamg  # noqa: F401
        for method in ["ruge_stuben", "smoothed_aggregation"]:
            case(f"pyamg-{method}", S, torch.float64, method, None, backend="pyamg")
        case("pyamg-k3", S, torch.float64, "ruge_stuben", None, k=3, backend="pyamg")
    except ImportError:
        pass
    torch.save(results, out_path)
    print(len(results), "solves", file=sys.stderr)


def compare(path_a, path_b):
    import torch
    a, b = torch.load(path_a), torch.load(path_b)
    same = different = 0
    for name in a:
        ra, rb = a[name], b.get(name)
        if isinstance(ra, str) or isinstance(rb, str):
            if ra == rb:
                same += 1                       # raises the same in both
            else:
                different += 1
                print(f"{name}:\n  a: {ra if isinstance(ra, str) else 'ok'}\n"
                      f"  b: {rb if isinstance(rb, str) else 'ok'}")
            continue
        equal = {key: torch.equal(ra[key], rb[key]) for key in ra}
        if all(equal.values()):
            same += 1
        else:
            different += 1
            rel = {key: float((ra[key] - rb[key]).abs().max() / ra[key].abs().max())
                   for key in ra if not equal[key]}
            print(f"{name}: max relative difference {rel}")
    print(f"identical: {same}, different: {different}")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("run", "compare"):
        sys.exit(__doc__)
    (run if sys.argv[1] == "run" else compare)(sys.argv[2], sys.argv[3])
