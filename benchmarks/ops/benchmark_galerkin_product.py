"""Peak memory and time of the Galerkin product ``P^T A P``:
``torch_sla.galerkin_product(A, P)`` against the plain product
``P.T() @ (A @ P)`` of :class:`torch_sla.SparseTensor`.

The matrices are finite-element matrices that need no finite-element package:
``A`` is the ``Q_k`` matrix of ``-div grad u + u`` on ``m^3`` hexahedra of the
unit cube (Kronecker products of the 1-D element matrices; no boundary
condition), and ``P`` the interpolation

* ``h:K:M`` -- of ``Q_K`` on ``(M/2)^3`` hexahedra (geometric multigrid),
* ``p:K:M`` -- of ``Q_1`` on the same ``M^3`` hexahedra (p-multigrid),

and, with TensorMesh installed, ``tm:NAME:K:H`` -- the pair of an
auxiliary-space (AMS) preconditioner, as in TensorMesh PR #136: ``A`` the
``N1curl`` matrix of degree ``K`` of ``(curl u, curl v) + (u, v)`` on the
DOFs off the boundary of a tetrahedral mesh of the unit cube (mesh size
``H``), ``P`` its nodal interpolation (``NAME = Pi``) or its discrete gradient
(``NAME = G``), from Lagrange elements of degree ``K``.

For every case and method: the time (median of ``--repeat`` runs after one
untimed run), the peak device memory above the operands
(``torch.cuda.max_memory_allocated``; not measured on the CPU), the entries of
the result, its largest difference from the plain product (or, with
``--check``, from SciPy's product on the host) relative to its largest entry,
and its asymmetry ``max|C - C^T| / max|C|``. The method ``blocks`` is
``galerkin_product`` with ``max_products=--max-products`` (blocks of rows on
the CPU as well). ``--backward`` times the
gradient with respect to the values of ``A`` and ``P`` as well (the loss
``sum(C.values^2) / 2``). A method that runs out of memory is reported as
such.

    python benchmarks/ops/benchmark_galerkin_product.py --device cuda \\
        --cases h:1:64 h:2:32 h:1:128 h:2:64 p:2:64
"""
import argparse
import gc
import os
import statistics
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch_sla

# --------------------------------------------------------------------------
# Finite-element matrices by Kronecker products
# --------------------------------------------------------------------------

def _basis(k, t):
    """The degree-``k`` Lagrange basis on equispaced nodes of [0, 1] at the points ``t``: (len(t), k + 1)."""
    nodes = np.linspace(0.0, 1.0, k + 1)
    values = np.ones((len(t), k + 1))
    for a in range(k + 1):
        for b in range(k + 1):
            if b != a:
                values[:, a] *= (t - nodes[b]) / (nodes[a] - nodes[b])
    return values


def _element_matrices_1d(k, m):
    """Stiffness and mass matrices of degree-``k`` Lagrange elements on ``m`` equal elements of [0, 1]."""
    xq, wq = np.polynomial.legendre.leggauss(k + 2)    # Gauss quadrature on [0, 1]
    xq, wq = (xq + 1) / 2, wq / 2
    # the basis as polynomials: phi_a(x) = sum_j C[j, a] x^j
    C = np.linalg.inv(np.vander(np.linspace(0.0, 1.0, k + 1), k + 1, increasing=True))
    V = np.vander(xq, k + 1, increasing=True)
    dV = np.zeros_like(V)
    dV[:, 1:] = V[:, :-1] * np.arange(1, k + 1)         # d/dx x^j = j x^(j - 1)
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


def _canonical(M):
    M = M.tocsr()
    M.sum_duplicates()
    M.eliminate_zeros()
    return M


def q_matrix(k, m, shift=1.0):
    """``Q_k`` matrix of ``-div grad u + shift u`` on ``m^3`` hexahedra: symmetric positive definite."""
    K, M = _element_matrices_1d(k, m)
    def kron(a, b, c):
        return sp.kron(sp.kron(a, b, format="csr"), c, format="csr")

    return _canonical(kron(K, M, M) + kron(M, K, M) + kron(M, M, K) + shift * kron(M, M, M))


def q_interpolation(k_from, m_from, k_to, m_to):
    """Interpolation of ``Q_{k_from}`` on ``m_from^3`` hexahedra at the nodes of ``Q_{k_to}`` on ``m_to^3``."""
    x = np.arange(k_to * m_to + 1) / (k_to * m_to)
    element = np.minimum((x * m_from).astype(np.int64), m_from - 1)
    values = _basis(k_from, x * m_from - element)
    cols = element[:, None] * k_from + np.arange(k_from + 1)[None, :]
    rows = np.repeat(np.arange(len(x))[:, None], k_from + 1, axis=1)
    keep = np.abs(values) > 1e-14
    P1 = sp.csr_matrix((values[keep], (rows[keep], cols[keep])), shape=(len(x), k_from * m_from + 1))
    return _canonical(sp.kron(sp.kron(P1, P1, format="csr"), P1, format="csr"))


def fem_case(kind, k, m):
    A = q_matrix(k, m)
    if kind == "h":
        if m % 2:
            raise ValueError(f"h:{k}:{m}: M must be even")
        P = q_interpolation(k, m // 2, k, m)
    else:
        P = q_interpolation(1, m, k, m)
    return A, P


def tensormesh_case(name, k, h, cache=None):
    """The pair of TensorMesh's AMS preconditioner (needs TensorMesh, and gmsh for the mesh)."""
    from tensormesh import Condenser, Mesh
    from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceField
    from tensormesh.space.derham import discrete_gradient, nodal_interpolation

    class CurlCurlMass(SpaceAssembler):
        fields = [SpaceField(trial="u", test="v")]     # noqa: RUF012 (TensorMesh's form)

        def forward(self, curlu, curlv, u, v):
            return (curlu * curlv).sum() + (u * v).sum()

    options = {} if cache is None else {"cache_path": os.path.join(cache, f"cube_h{h:g}.msh")}
    mesh = Mesh.gen_cube(chara_length=h, **options).to(dtype=torch.float64)
    space = FunctionSpace(mesh, "N1curl", k)
    with torch.no_grad():
        K = CurlCurlMass.from_spaces({"u": space})()
        A, _ = Condenser(space.boundary_dofs())(K, torch.zeros(space.n_dofs, dtype=torch.float64))
        nodal = FunctionSpace(mesh, "Lagrange", k)
        make = {"G": discrete_gradient, "Pi": nodal_interpolation}[name]
        P = make(nodal, space, essential=True, dtype=torch.float64, device=torch.device("cpu"))

    def scipy_of(M):
        values = M.values.detach().cpu().numpy()
        return _canonical(sp.coo_matrix((values, (M.row_indices.cpu().numpy(), M.col_indices.cpu().numpy())),
                                        shape=tuple(int(s) for s in M.shape)))
    return scipy_of(A), scipy_of(P)


def to_sla(M, device, dtype):
    M = M.tocoo()
    return torch_sla.SparseTensor(torch.as_tensor(M.data, dtype=dtype, device=device),
                                  torch.as_tensor(M.row, dtype=torch.long, device=device),
                                  torch.as_tensor(M.col, dtype=torch.long, device=device), M.shape)


def to_scipy(C):
    return _canonical(sp.coo_matrix((C.values.detach().cpu().numpy(),
                                     (C.row_indices.cpu().numpy(), C.col_indices.cpu().numpy())),
                                    shape=tuple(int(s) for s in C.shape)))


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------

def products(A, P):
    """Intermediate products of ``P^T A``, ``sum_k nnz(P[k, :]) nnz(A[k, :])``."""
    return int(np.dot(np.diff(P.tocsr().indptr).astype(np.int64), np.diff(A.tocsr().indptr).astype(np.int64)))


def out_of_memory(error):
    text = str(error).lower()
    return isinstance(error, MemoryError) or "out of memory" in text or "insufficient" in text


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(method, A, P, device, repeat, backward):
    """(median time, peak bytes or None, result) or (error text, None, None)."""
    def call():
        if backward:
            A.values.requires_grad_(True)
            P.values.requires_grad_(True)
            A.values.grad = P.values.grad = None
        C = method(A, P)
        if backward:
            (C.values.square().sum() / 2).backward()
        return C

    times, peak = [], 0
    C = None
    for run in range(repeat + 1):
        C = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
        sync(device)
        start = time.perf_counter()
        try:
            C = call()
            sync(device)
        except (RuntimeError, MemoryError) as error:
            if not out_of_memory(error):
                raise
            message = str(error).split("\n")[0]
            del error
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return f"out of memory ({message[:60]})", None, None
        if run:
            times.append(time.perf_counter() - start)
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device) - base)
    if backward:
        A.values.requires_grad_(False)
        P.values.requires_grad_(False)
        C = torch_sla.SparseTensor(C.values.detach(), C.row_indices, C.col_indices, tuple(C.shape))
    return statistics.median(times), (peak if device.type == "cuda" else None), C


def relative_difference(C, reference):
    scale = abs(reference).max()
    return abs(C - reference).max() / scale if scale else abs(C - reference).max()


def plain(A, P):
    return P.T() @ (A @ P)


def galerkin(A, P):
    return torch_sla.galerkin_product(A, P)


def tensormesh_blocked(A, P):
    """TensorMesh's own blocked product (``tensormesh.space.auxiliary._galerkin``, TensorMesh PR #136)."""
    from tensormesh.space.auxiliary import _galerkin
    from tensormesh.sparse import SparseMatrix

    def as_tm(M):
        return SparseMatrix(M.values, M.row_indices, M.col_indices, shape=tuple(M.shape))

    return _galerkin(as_tm(P), as_tm(A))


METHODS = {"plain": plain, "galerkin": galerkin, "tensormesh": tensormesh_blocked}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    parser.add_argument("--cases", nargs="+", default=["h:1:32", "h:2:16", "p:2:16"],
                        help="h:K:M, p:K:M or tm:NAME:K:H (NAME = G or Pi)")
    parser.add_argument("--methods", nargs="+", default=["plain", "galerkin"], choices=sorted(METHODS) + ["blocks"],
                        help="blocks: galerkin_product with --max-products")
    parser.add_argument("--max-products", type=int, default=1 << 24, help="for the method 'blocks'")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--backward", action="store_true", help="time the backward pass as well")
    parser.add_argument("--check", action="store_true", help="compare with SciPy's product on the host")
    parser.add_argument("--mesh-cache", default=None, help="directory for the meshes of the tm: cases")
    args = parser.parse_args()
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    METHODS["blocks"] = lambda A, P: torch_sla.galerkin_product(A, P, max_products=args.max_products)

    name = torch.cuda.get_device_name(device) if device.type == "cuda" else os.uname().machine
    print(f"torch-sla {torch_sla.__version__} ({os.path.dirname(torch_sla.__file__)}), torch {torch.__version__}, "
          f"{name}, {args.dtype}, median of {args.repeat}" + (", forward and backward" if args.backward else ""))
    if device.type == "cuda":
        print(f"device memory {torch.cuda.get_device_properties(device).total_memory / 2**30:.1f} GiB")
    header = (f"{'case':>12} {'rows':>9} {'nnz(A)':>11} {'cols(P)':>9} {'nnz(P)':>10} {'products':>12} "
              f"{'method':>10} {'time [s]':>9} {'peak [GiB]':>10} {'nnz(C)':>10} {'difference':>10} "
              f"{'asymmetry':>9}")
    print(header)
    for case in args.cases:
        parts = case.split(":")
        if parts[0] == "tm":
            A_sp, P_sp = tensormesh_case(parts[1], int(parts[2]), float(parts[3]), args.mesh_cache)
        else:
            A_sp, P_sp = fem_case(parts[0], int(parts[1]), int(parts[2]))
        reference = None
        if args.check:
            reference = _canonical(P_sp.T.tocsr() @ (A_sp @ P_sp))
        A, P = to_sla(A_sp, device, dtype), to_sla(P_sp, device, dtype)
        line = (f"{case:>12} {A_sp.shape[0]:>9} {A_sp.nnz:>11} {P_sp.shape[1]:>9} {P_sp.nnz:>10} "
                f"{products(A_sp, P_sp):>12}")
        results = {}
        for method in args.methods:
            seconds, peak, C = measure(METHODS[method], A, P, device, args.repeat, args.backward)
            if C is None:
                print(f"{line} {method:>10} {seconds}", flush=True)
                line = " " * len(line)
                continue
            C_sp = to_scipy(C)
            del C
            results[method] = C_sp
            against = reference if reference is not None else results.get("plain")
            difference = "" if against is None or (method == "plain" and reference is None) else \
                f"{relative_difference(C_sp, against):.1e}"
            asymmetry = relative_difference(C_sp, C_sp.T.tocsr())
            memory = "" if peak is None else f"{peak / 2**30:.2f}"
            print(f"{line} {method:>10} {seconds:>9.4f} {memory:>10} {C_sp.nnz:>10} {difference:>10} "
                  f"{asymmetry:>9.1e}", flush=True)
            line = " " * len(line)
        del A, P, results, reference
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
