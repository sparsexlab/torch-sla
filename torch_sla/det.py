"""Sparse-native determinant / log-determinant for :class:`SparseTensor`
and :class:`DSparseTensor`.

Routing
-------
``DetConfig(method="auto")`` picks a path based on matrix type + device:

* SPD                        -> Cholesky (when ``scikit-sparse`` is available)
* General + CPU              -> Sparse LU via SuperLU
* General + CUDA             -> Copy to CPU + SuperLU (fast; CUDA dense det is
                                ~3x slower for sparse matrices)
* ``log|det|`` for huge SPD  -> Stochastic Lanczos + Chebyshev expansion of
                                ``log(A)`` (Hutchinson trace estimator). Pure
                                matvec; distributed-friendly.

Stack-based scope mirrors :class:`SolverConfig` -- use it as a context
manager / decorator to apply defaults to every ``det()`` call inside.

Example
-------
    >>> with DetConfig(method="hutchinson", num_probes=50):
    ...     ldet = A.logdet()
"""
from __future__ import annotations

import dataclasses
import functools
import math
import threading
import warnings
from dataclasses import dataclass
from typing import Callable, Optional

import torch


# ====================================================================== #
# Stack of scoped DetConfig defaults                                     #
# ====================================================================== #
class _DetDefaultsStack(threading.local):
    def __init__(self):
        self.stack: list = []


_STACK = _DetDefaultsStack()


def _active_det_defaults() -> dict:
    merged: dict = {}
    for layer in _STACK.stack:
        merged.update(layer)
    return merged


@dataclass
class DetConfig:
    """Scoped defaults for ``SparseTensor.det`` / ``SparseTensor.logdet``.

    Fields left ``None`` are inactive. Precedence is the same as
    :class:`SolverConfig`: explicit kwarg > innermost scope > outer
    scopes > hard-coded default.
    """

    method: Optional[str] = None       # 'auto' / 'lu' / 'cholesky' / 'hutchinson' / 'spectral' / 'components'
    backend: Optional[str] = None      # 'auto' / 'scipy' / 'cholmod'
    num_probes: Optional[int] = None   # Hutchinson: # of stochastic probes
    lanczos_iter: Optional[int] = None # Hutchinson: Lanczos depth per probe
    distribution: Optional[str] = None # Hutchinson: 'rademacher' / 'gaussian'
    cpu_fallback: Optional[bool] = None  # CUDA -> CPU transfer for LU/Cholesky
    detect_components: Optional[bool] = None  # split disconnected first

    def _kwargs(self) -> dict:
        out: dict = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if v is not None:
                out[f.name] = v
        return out

    def __enter__(self) -> "DetConfig":
        _STACK.stack.append(self._kwargs())
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        _STACK.stack.pop()

    def __call__(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapped(*args, **kw):
            with self:
                return fn(*args, **kw)
        return wrapped


# ====================================================================== #
# Active defaults helper                                                 #
# ====================================================================== #
_HARDCODED = dict(
    method="auto",
    backend="auto",
    num_probes=20,
    lanczos_iter=30,
    distribution="rademacher",
    cpu_fallback=True,
    detect_components=True,
)


def _resolve(**explicit) -> dict:
    """Merge explicit kwargs over scope stack over hardcoded defaults."""
    merged = dict(_HARDCODED)
    merged.update(_active_det_defaults())
    for k, v in explicit.items():
        if v is not None:
            merged[k] = v
    return merged


# ====================================================================== #
# Components decomposition: det(A) = prod(det(A[c, c]))                  #
# ====================================================================== #
def _det_via_components(self, **opts) -> torch.Tensor:
    """If A is graph-disconnected, det factors as the product of per-component
    dets. Returns ``None`` if A is connected (caller should fall back)."""
    labels, n_comp = self.connected_components()
    if n_comp <= 1:
        return None
    M, N = self.sparse_shape
    if M != N:
        return None
    device, dtype = self.device, self.values.dtype
    log_abs = torch.zeros((), dtype=dtype, device=device)
    sign = torch.ones((), dtype=dtype, device=device)
    for c in range(n_comp):
        mask = labels == c
        idx = mask.nonzero().squeeze(-1).cpu()
        # Build local SparseTensor for this component.
        keep = mask[self.row_indices.cpu()] & mask[self.col_indices.cpu()]
        if int(keep.sum()) == 0:
            return torch.zeros((), dtype=dtype, device=device)
        sub_val = self.values[keep]
        global_to_local = torch.full((M,), -1, dtype=torch.int64)
        global_to_local[idx] = torch.arange(len(idx), dtype=torch.int64)
        sub_row = global_to_local[self.row_indices[keep].cpu()]
        sub_col = global_to_local[self.col_indices[keep].cpu()]
        from .sparse_tensor import SparseTensor
        sub = SparseTensor(sub_val, sub_row.to(device), sub_col.to(device),
                            shape=(len(idx), len(idx)))
        # No more component split inside (idempotent guard).
        sub_opts = dict(opts)
        sub_opts["detect_components"] = False
        d = _det_dispatch(sub, **sub_opts)
        log_abs = log_abs + d.abs().log()
        sign = sign * d.sign()
    return sign * log_abs.exp()


# ====================================================================== #
# Hutchinson stochastic log-det via Lanczos                              #
# ====================================================================== #
def _logdet_hutchinson(matvec: Callable, n: int, *,
                       num_probes: int = 20,
                       lanczos_iter: int = 30,
                       distribution: str = "rademacher",
                       dtype: torch.dtype = torch.float64,
                       device: torch.device = torch.device("cpu"),
                       generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Stochastic Lanczos log-det estimate for SPD A. Pure matvec.

    For probe z, computes Lanczos tridiagonalization
    ``T_m = V^T A V`` with ``v_1 = z / ||z||``. Then
    ``z^T log(A) z ≈ ||z||² · sum_j Q[0, j]² · log(λ_j)`` where
    ``λ_j, Q`` are the eigendecomposition of ``T_m``. Average over
    ``num_probes`` probes.

    Parameters
    ----------
    matvec     : callable ``x -> A @ x`` (any backing; works for DSparseTensor).
    n          : matrix size.
    num_probes : number of stochastic probes (higher = lower variance).
    lanczos_iter : Lanczos depth per probe.
    distribution : 'rademacher' (±1) or 'gaussian' (N(0,1)).

    Returns
    -------
    log_det : 0-d Tensor on the input device.
    """
    if generator is None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(0)

    estimates = torch.zeros(num_probes, dtype=dtype, device=device)
    for p in range(num_probes):
        if distribution == "rademacher":
            z_cpu = torch.randint(0, 2, (n,), dtype=torch.long,
                                   generator=generator) * 2 - 1
            z = z_cpu.to(device=device, dtype=dtype)
        elif distribution == "gaussian":
            z = torch.randn(n, dtype=dtype, generator=generator).to(device)
        else:
            raise ValueError(f"unknown distribution {distribution!r}")
        z_norm_sq = (z * z).sum()
        # Lanczos
        v_prev = torch.zeros_like(z)
        v_curr = z / z_norm_sq.sqrt()
        alphas = torch.zeros(lanczos_iter, dtype=dtype, device=device)
        betas = torch.zeros(lanczos_iter - 1, dtype=dtype, device=device)
        for j in range(lanczos_iter):
            w = matvec(v_curr)
            alpha = (v_curr * w).sum()
            alphas[j] = alpha
            w = w - alpha * v_curr
            if j > 0:
                w = w - betas[j - 1] * v_prev
            if j < lanczos_iter - 1:
                beta = w.norm()
                betas[j] = beta
                if float(beta) < 1e-12:
                    # Breakdown: truncate
                    alphas = alphas[: j + 1]
                    betas = betas[: j]
                    break
                v_prev = v_curr
                v_curr = w / beta
        # Eigendecomp of the (m x m) tridiagonal T
        T = torch.diag(alphas)
        if betas.numel() > 0:
            T = T + torch.diag(betas, 1) + torch.diag(betas, -1)
        eigvals, eigvecs = torch.linalg.eigh(T)
        # Numerical guard: skip near-zero eigenvalues
        eigvals = eigvals.clamp(min=torch.finfo(dtype).eps)
        weights = eigvecs[0] ** 2
        estimates[p] = z_norm_sq * (weights * eigvals.log()).sum()
    return estimates.mean()


# ====================================================================== #
# Differentiable Hutchinson log-det                                       #
# ====================================================================== #
class HutchLogDetAdjoint(torch.autograd.Function):
    """Differentiable Hutchinson log-det estimator.

    Forward runs detached -- the Lanczos / matvec stack does not enter
    the autograd graph (so even for ``lanczos_iter * num_probes ~ 800``
    we emit a single Function node, not 800 of them).

    Backward uses ``∂ log|det A| / ∂ A_ij = (A^{-1})^T_{ij}`` together with
    the Hutchinson identity ``(A^{-T})_{ij} = E_z[z_i * (A^{-T} z)_j]``::

        grad_val[k] ≈ (1/M) Σ_m z_m[row[k]] * (A^{-T} z_m)[col[k]]

    Each probe requires one solve ``A^T x = z`` (or ``A x = z`` for
    symmetric A); pure matvec stack, no dense ``(N, N)`` intermediate.

    The caller supplies three closures so the same Function works for
    :class:`~torch_sla.SparseTensor` (single-process) and
    :class:`~torch_sla.distributed.DSparseTensor` (each rank only sees
    its local slice of the gradient).

    Parameters (forward inputs)
    ----------
    val : (nnz,) Tensor, requires_grad
        Values that get the gradient. For DSparseTensor this is the
        rank-local values.
    matvec_fn : callable ``x -> A @ x``
        Used by the forward Lanczos. Closes over A's structure.
    solve_fn : callable ``z -> A^{-T} z``
        Used by backward, once per probe. For SPD A this is just the
        regular ``solve(z)``.
    gather_fn : callable ``(z, x_solved) -> Tensor of shape (nnz,)``
        Returns ``z[row_k] * x_solved[col_k]`` evaluated at the
        positions ``val`` lives at. For DSparseTensor the closure maps
        local CSR indices through ``partition.local_to_global`` first.
    num_probes, lanczos_iter, distribution, seed : Hutchinson knobs.
    n_global : int -- size of the *full* matrix (so the probe vector
        is correctly sized even when ``val`` is local).
    dtype, device : forwarded to probe vector construction.
    """

    @staticmethod
    def forward(ctx, val, matvec_fn, solve_fn, gather_fn,
                num_probes, lanczos_iter, distribution, seed,
                n_global, dtype, device):
        with torch.no_grad():
            log_det = _logdet_hutchinson(
                matvec_fn, n_global,
                num_probes=num_probes,
                lanczos_iter=lanczos_iter,
                distribution=distribution,
                dtype=dtype, device=device,
                generator=_make_gen(seed),
            )
        ctx.save_for_backward(val)
        ctx.solve_fn = solve_fn
        ctx.gather_fn = gather_fn
        ctx.num_probes = num_probes
        ctx.distribution = distribution
        ctx.seed = seed
        ctx.n_global = n_global
        ctx.dtype = dtype
        ctx.device = device
        return log_det.detach()

    @staticmethod
    def backward(ctx, grad_output):
        (val,) = ctx.saved_tensors
        N = ctx.n_global
        dtype = ctx.dtype
        device = ctx.device

        # Decorrelate backward probes from forward (same M for variance,
        # different seed so the gradient estimate is independent of the
        # forward estimate's noise).
        gen = _make_gen((ctx.seed if ctx.seed is not None else 0) + 991)

        grad_val = torch.zeros_like(val)
        for _ in range(ctx.num_probes):
            if ctx.distribution == "rademacher":
                z_cpu = torch.randint(0, 2, (N,), dtype=torch.long,
                                       generator=gen) * 2 - 1
                z = z_cpu.to(device=device, dtype=dtype)
            else:
                z = torch.randn(N, dtype=dtype, generator=gen).to(device)
            x = ctx.solve_fn(z)            # A^{-T} z
            grad_val = grad_val + ctx.gather_fn(z, x)

        grad_val = grad_val * (grad_output / ctx.num_probes)
        return (grad_val,) + (None,) * 10


def _make_gen(seed):
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) if seed is not None else 0)
    return g


# ====================================================================== #
# Main dispatcher                                                        #
# ====================================================================== #
def _det_dispatch(self, **explicit) -> torch.Tensor:
    """Forward path for ``SparseTensor.det()``. No gradients here -- those
    are handled by ``DetAdjoint``. This function is the routing brain."""
    opts = _resolve(**explicit)
    M, N = self.sparse_shape
    if M != N:
        raise ValueError(f"det requires a square matrix, got {(M, N)}")

    method = opts["method"]

    # auto: detect_components first (fast), then pick LU/Cholesky by SPD.
    if method == "auto":
        if opts["detect_components"]:
            try:
                result = _det_via_components(self, **opts)
                if result is not None:
                    return result
            except Exception:
                pass  # fall through to LU
        try:
            is_pd = bool(self.is_positive_definite().item())
        except Exception:
            is_pd = False
        method = "cholesky" if is_pd else "lu"

    if method == "components":
        result = _det_via_components(self, **{**opts, "detect_components": True})
        if result is None:
            method = "lu"  # connected, fall back
        else:
            return result

    if method == "lu":
        return _det_lu(self, opts)
    if method == "cholesky":
        return _det_cholesky(self, opts)
    if method == "spectral":
        # det = prod(eigenvalues). Only viable on small matrices.
        evals, _ = self.eigsh(k=min(M, 64))
        return evals.prod()
    if method == "hutchinson":
        raise ValueError(
            "Hutchinson is a log-det estimator; call .logdet(method='hutchinson')")
    raise ValueError(f"unknown det method {method!r}")


def _det_lu(self, opts: dict) -> torch.Tensor:
    """Sparse LU (SuperLU on CPU). CUDA inputs go to CPU when
    ``cpu_fallback=True``, which is faster than torch dense det
    (~3x in our benchmarks)."""
    from .backends.scipy_backend import scipy_det
    if self.is_cuda and opts.get("cpu_fallback", True):
        val = self.values.detach().cpu()
        row = self.row_indices.cpu()
        col = self.col_indices.cpu()
        det_val = scipy_det(val, row, col, tuple(self.sparse_shape))
        return det_val.to(self.device)
    if self.is_cuda:
        # User explicitly opted out of CPU fallback; use dense.
        indices = torch.stack([self.row_indices, self.col_indices])
        coo = torch.sparse_coo_tensor(indices, self.values.detach(),
                                       tuple(self.sparse_shape))
        return torch.linalg.det(coo.to_dense())
    return scipy_det(self.values.detach(), self.row_indices,
                     self.col_indices, tuple(self.sparse_shape))


def _det_cholesky(self, opts: dict) -> torch.Tensor:
    """Sparse Cholesky via ``scikit-sparse`` (CHOLMOD).
    Falls back to LU if scikit-sparse isn't available or A isn't SPD."""
    try:
        from sksparse.cholmod import cholesky as cholmod_cholesky
    except ImportError:
        warnings.warn(
            "scikit-sparse not available; falling back to LU for det. "
            "Install with: pip install scikit-sparse",
            RuntimeWarning, stacklevel=3,
        )
        return _det_lu(self, opts)
    from .backends.scipy_backend import torch_coo_to_scipy_csr
    val = self.values.detach()
    row = self.row_indices
    col = self.col_indices
    is_cuda = self.is_cuda
    if is_cuda:
        val = val.cpu()
        row = row.cpu()
        col = col.cpu()
    A = torch_coo_to_scipy_csr(val, row, col,
                                tuple(self.sparse_shape)).tocsc()
    try:
        factor = cholmod_cholesky(A)
    except Exception:
        warnings.warn("CHOLMOD failed (matrix not SPD?); falling back to LU",
                      RuntimeWarning, stacklevel=3)
        return _det_lu(self, opts)
    log_det = float(factor.logdet())
    det_val = torch.tensor(math.exp(log_det), dtype=self.values.dtype)
    return det_val.to(self.device) if is_cuda else det_val


# ====================================================================== #
# logdet entry point                                                     #
# ====================================================================== #
def _real_dtype(dtype: torch.dtype) -> torch.dtype:
    """Matching real floating dtype for a real or complex tensor dtype."""
    if dtype == torch.complex64:
        return torch.float32
    if dtype == torch.complex128:
        return torch.float64
    return dtype


def _logdet_lu_forward(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: tuple[int, int],
    device: torch.device,
    is_cuda: bool,
    cpu_fallback: bool,
) -> torch.Tensor:
    """Compute ``log|det(A)|`` directly in log-space (no overflow)."""
    rdtype = _real_dtype(val.dtype)
    if shape[0] == 0:
        return torch.zeros((), dtype=rdtype, device=device)

    if is_cuda and not cpu_fallback:
        indices = torch.stack([row, col])
        coo = torch.sparse_coo_tensor(indices, val.detach(), shape)
        _, logabsdet = torch.linalg.slogdet(coo.to_dense())
        return logabsdet.to(dtype=rdtype, device=device)

    import numpy as np
    import scipy.sparse.linalg as spla
    from .backends.scipy_backend import torch_coo_to_scipy_csr

    v_cpu = val.detach().cpu() if is_cuda else val.detach()
    r_cpu = row.cpu() if is_cuda else row
    c_cpu = col.cpu() if is_cuda else col
    A_csc = torch_coo_to_scipy_csr(v_cpu, r_cpu, c_cpu, shape).tocsc()
    try:
        lu = spla.splu(A_csc)
    except RuntimeError as exc:
        if "singular" in str(exc).lower():
            return torch.tensor(float("-inf"), dtype=rdtype, device=device)
        raise
    diag_abs = np.abs(lu.U.diagonal())
    if np.any(diag_abs == 0):
        return torch.tensor(float("-inf"), dtype=rdtype, device=device)
    log_det = float(np.sum(np.log(diag_abs)))
    return torch.tensor(log_det, dtype=rdtype, device=device)


def _logdet_cholesky_forward(
    val: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    shape: tuple[int, int],
    device: torch.device,
    is_cuda: bool,
    cpu_fallback: bool,
) -> torch.Tensor:
    """Compute ``log|det(A)|`` via CHOLMOD (always real dtype); fall back to LU."""
    rdtype = _real_dtype(val.dtype)
    if shape[0] == 0:
        return torch.zeros((), dtype=rdtype, device=device)
    try:
        from sksparse.cholmod import cholesky as cholmod_cholesky
    except ImportError:
        return _logdet_lu_forward(val, row, col, shape, device, is_cuda, cpu_fallback)
    from .backends.scipy_backend import torch_coo_to_scipy_csr

    v_cpu = val.detach().cpu() if is_cuda else val.detach()
    r_cpu = row.cpu() if is_cuda else row
    c_cpu = col.cpu() if is_cuda else col
    A_csc = torch_coo_to_scipy_csr(v_cpu, r_cpu, c_cpu, shape).tocsc()
    try:
        log_det = float(cholmod_cholesky(A_csc).logdet())
    except Exception:
        warnings.warn(
            "CHOLMOD failed (matrix not SPD/HPD?); falling back to LU",
            RuntimeWarning,
            stacklevel=4,
        )
        return _logdet_lu_forward(val, row, col, shape, device, is_cuda, cpu_fallback)
    return torch.tensor(log_det, dtype=rdtype, device=device)


class _LogDetDirectAdjoint(torch.autograd.Function):
    """Differentiable direct ``log|det(A)|`` (LU or Cholesky).

    Forward runs in log-space (no determinant overflow) and always returns a
    real scalar tensor (``float32`` for ``complex64``, ``float64`` for
    ``complex128``).

    Backward uses ``d log|det(A)| / d A_ij = (A^{-1})_ji^*`` (PyTorch Wirtinger
    convention for complex, plain transpose ``(A^{-1})_ji`` for real), solved
    through the same chunked sparse adjoint path as :class:`DetAdjoint`.
    """

    @staticmethod
    def forward(ctx, val, row, col, shape, device, is_cuda, method, cpu_fallback):
        if method == "cholesky":
            log_det = _logdet_cholesky_forward(
                val, row, col, shape, device, is_cuda, cpu_fallback
            )
        else:
            log_det = _logdet_lu_forward(
                val, row, col, shape, device, is_cuda, cpu_fallback
            )
        ctx.save_for_backward(val, row, col, log_det)
        ctx.shape = shape
        ctx.device = device
        ctx.is_cuda = is_cuda
        return log_det

    @staticmethod
    def backward(ctx, grad_output):
        val, row, col, log_det = ctx.saved_tensors
        shape = ctx.shape
        device = ctx.device
        is_cuda = ctx.is_cuda

        if shape[0] == 0 or not torch.isfinite(log_det):
            return torch.zeros_like(val), None, None, None, None, None, None, None

        if is_cuda:
            from .sparse_tensor.autograd import _det_backward_cuda_cudss

            one = torch.ones((), dtype=val.dtype, device=device)
            try:
                grad_val = _det_backward_cuda_cudss(
                    val, row, col, shape, one, grad_output
                )
                return grad_val, None, None, None, None, None, None, None
            except Exception:
                warnings.warn(
                    "LogDetDirectAdjoint CUDA backward: cuDSS path unavailable, "
                    "falling back to dense torch.linalg.inv. Install "
                    "nvmath-python (with cuDSS) to avoid the (n,n) alloc.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                indices = torch.stack([row, col], dim=0).to(device)
                sparse_coo = torch.sparse_coo_tensor(
                    indices, val, shape, device=device
                )
                A_inv = torch.linalg.inv(sparse_coo.to_dense())
                grad_val = (
                    A_inv[col.to(torch.int64), row.to(torch.int64)].conj()
                    * grad_output
                )
                return grad_val, None, None, None, None, None, None, None

        import numpy as np
        import scipy.sparse.linalg as spla
        from .backends.scipy_backend import torch_coo_to_scipy_csr

        A_T_csc = torch_coo_to_scipy_csr(val, row, col, shape).T.tocsc()
        unique_cols, col_inv = torch.unique(col, return_inverse=True)
        unique_cols_np = unique_cols.cpu().numpy()
        n_uc = int(unique_cols_np.shape[0])
        N = int(shape[0])
        np_dtype = val.detach().cpu().numpy().dtype

        CHUNK_BYTES = 64 * 1024 * 1024
        bytes_per_col = N * 8 * 2
        chunk_cols = max(1, min(n_uc, CHUNK_BYTES // max(1, bytes_per_col)))

        lu = spla.splu(A_T_csc)
        row_np = row.cpu().numpy().astype(np.int64)
        col_inv_np = col_inv.cpu().numpy().astype(np.int64)

        order = np.argsort(col_inv_np, kind="stable")
        col_inv_sorted = col_inv_np[order]
        row_sorted = row_np[order]
        gathered_np = np.empty(row_np.shape[0], dtype=np_dtype)

        nnz_starts = np.searchsorted(col_inv_sorted, np.arange(n_uc))
        nnz_starts = np.concatenate([nnz_starts, [row_np.shape[0]]])

        E_buf = np.zeros((N, chunk_cols), dtype=np_dtype)
        for c0 in range(0, n_uc, chunk_cols):
            c1 = min(c0 + chunk_cols, n_uc)
            width = c1 - c0
            E = E_buf[:, :width]
            E.fill(0.0)
            E[unique_cols_np[c0:c1], np.arange(width)] = 1.0
            Y = lu.solve(E)
            nnz_lo = nnz_starts[c0]
            nnz_hi = nnz_starts[c1]
            sub_inv = col_inv_sorted[nnz_lo:nnz_hi] - c0
            sub_row = row_sorted[nnz_lo:nnz_hi]
            gathered_np[order[nnz_lo:nnz_hi]] = Y[sub_row, sub_inv]

        gathered = torch.from_numpy(gathered_np).to(dtype=val.dtype, device=device)
        grad_val = gathered.conj() * grad_output
        return grad_val, None, None, None, None, None, None, None


def logdet(self, **explicit) -> torch.Tensor:
    """Return ``log|det(A)|`` (always a real scalar tensor, matching
    ``torch.linalg.slogdet(A).logabsdet``). Defaults to Hutchinson when
    matrix is SPD + large, and differentiable sparse LU / Cholesky otherwise."""
    opts = _resolve(**explicit)
    M, N = self.sparse_shape
    if M != N:
        raise ValueError(f"logdet requires square matrix, got {(M, N)}")

    method = opts["method"]
    if method == "auto":
        # Hutchinson only makes sense when SPD; otherwise LU then log|det|.
        try:
            is_pd = bool(self.is_positive_definite().item())
        except Exception:
            is_pd = False
        method = "hutchinson" if (is_pd and M >= 256) else "cholesky" if is_pd else "lu"

    if method == "hutchinson":
        from .sparse_tensor import SparseTensor as _ST
        # Build a detached SparseTensor view for matvec / solve closures;
        # we save the original values (with requires_grad) on the Function.
        A_det = _ST(self.values.detach(), self.row_indices,
                    self.col_indices, (M, N))
        row_i64 = self.row_indices.to(torch.int64)
        col_i64 = self.col_indices.to(torch.int64)

        def matvec_fn(x):
            return A_det @ x

        def solve_fn(z):
            # For SPD A, A^T = A so the same solve() works. For general A
            # this would need an A^T solve; Hutchinson logdet is biased
            # anyway when A is non-SPD, so we accept this and document it.
            return A_det.solve(z)

        def gather_fn(z, x_solved):
            return z[row_i64] * x_solved[col_i64]

        return HutchLogDetAdjoint.apply(
            self.values, matvec_fn, solve_fn, gather_fn,
            opts["num_probes"], opts["lanczos_iter"], opts["distribution"],
            opts.get("seed", 0), M, self.values.dtype, self.device,
        )
    if method in ("cholesky", "lu"):
        return _LogDetDirectAdjoint.apply(
            self.values,
            self.row_indices,
            self.col_indices,
            (M, N),
            self.device,
            self.is_cuda,
            method,
            bool(opts.get("cpu_fallback", True)),
        )
    raise ValueError(f"unknown logdet method {method!r}")
