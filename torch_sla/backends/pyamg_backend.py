"""PyAMG-hybrid backend: CPU-side AMG setup + torch.sparse V-cycle.

PyAMG (https://github.com/pyamg/pyamg) is a pure-Python algebraic
multigrid library with mature classical Ruge-Stuben and smoothed
aggregation coarsening. It runs only on CPU, but its hierarchies (the
``A`` / ``R`` / ``P`` operators at every level) are simple sparse
matrices that we can lift into :class:`torch.sparse_coo_tensor` and move
to any device. The V-cycle itself is then six SpMV ops per level plus
some smoother iterations, which is happy to run on GPU.

This gives us **cross-platform AMG**:

* macOS: hierarchy + V-cycle both on CPU (PyAMG-only path; no CUDA).
* Linux/Windows CUDA: hierarchy on CPU (PyAMG), V-cycle on GPU via
  ``torch.sparse``. Setup overhead amortises across repeated solves
  whenever the sparsity pattern is unchanged.
* Apple Silicon GPU (MPS): once ``torch.sparse`` lands MPS kernels, the
  V-cycle path follows automatically without any change here.

Two entry points are exposed:

* :func:`pyamg_solve` -- standalone iterative AMG solver. One V-cycle
  per outer iteration until convergence.
* :func:`pyamg_preconditioner` -- factory returning a callable usable
  inside any iterative solver (CG, BiCGStab, ...) as ``M^{-1} r``.

A :class:`PyAMGHierarchy` is also exported for power users who want to
hold the hierarchy explicitly (e.g. for solver caching).

The V-cycle is a fixed linear map: the coarsest level is inverted once at
setup, and two applications of the cycle to the same vector give the same
result -- bitwise on the CPU; on CUDA up to the round-off of cuSPARSE's
sparse products, which are not bitwise reproducible. With the default
l1-Jacobi smoother it is symmetric positive definite for every symmetric
positive definite matrix, so it is a valid preconditioner for conjugate
gradients (see :class:`PyAMGHierarchy`).
"""
from __future__ import annotations

import contextlib
import math
import numbers
import threading
import warnings
from dataclasses import dataclass, field
from typing import Any, List, Literal, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

# Lazy: pyamg import deferred so the module import doesn't break on
# environments without pyamg installed; users get a clear error only on
# first use.
_pyamg = None


def _load_pyamg():
    """Lazy import of pyamg with a clear error when it's missing."""
    global _pyamg
    if _pyamg is None:
        try:
            import pyamg  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "torch_sla.backends.pyamg_backend requires the optional "
                "dependency pyamg. Install it with `pip install pyamg`."
            ) from exc
        _pyamg = pyamg
    return _pyamg


def is_pyamg_available() -> bool:
    """Return ``True`` iff ``pyamg`` can be imported."""
    try:
        _load_pyamg()
        return True
    except ImportError:
        return False


#: Smoothers of the V-cycle and their default weights ``omega``. The
#: l1-Jacobi weight 4/3 lies inside the interval ``(0, 2)`` in which the
#: smoother converges for every symmetric positive definite matrix, and makes
#: it coincide with point Jacobi at weight 2/3 on the interior rows of the
#: usual Laplacian stencils (see :class:`PyAMGHierarchy`).
SMOOTHERS = {"l1_jacobi": 4.0 / 3.0, "jacobi": 2.0 / 3.0}

#: Coarsest levels with up to this many rows are inverted once as dense
#: matrices (128 MiB in float64 at the limit); larger ones are factored by
#: SciPy's SuperLU, which applies them on the CPU.
DENSE_COARSE_MAX = 4096


# ====================================================================== #
# Hierarchy representation
# ====================================================================== #
@dataclass
class _Level:
    """One level of the AMG hierarchy as torch.sparse operators."""
    A: Tensor                  # n x n CSR
    D_inv: Tensor              # n, -- inverse diagonal of the smoother:
                               # 1 / rowsum|A| (l1_jacobi) or 1 / diag(A) (jacobi)
    R: Optional[Tensor] = None # n_coarse x n  (None on the coarsest level)
    P: Optional[Tensor] = None # n x n_coarse  (None on the coarsest level)
    # Coarsest level: its (pseudo-)inverse, computed once at setup and
    # applied as a matrix product ...
    A_dense_inv: Optional[Tensor] = None
    # ... or, above DENSE_COARSE_MAX rows, its SciPy SuperLU factorization
    # (a _ScaledLU).
    coarse_lu: Optional[Any] = None


#: Serializes the seeded PyAMG setups (see :func:`_seeded_numpy`).
_SEED_LOCK = threading.RLock()


@contextlib.contextmanager
def _seeded_numpy(seed: Optional[int] = 0):
    """Seed NumPy's global random state for PyAMG's setup, and restore it after.

    PyAMG draws from that state: the initial vectors of the spectral radius
    estimates of smoothed aggregation and the weights of the PMIS and CLJP
    splittings. Seeded, the same matrix and options give the same hierarchy
    (PyAMG's documentation recommends seeding for reproducible setups);
    restored, the caller's random sequence is as if no setup had run. The
    state is one per process: a lock serializes the seeded setups of all
    threads, so that they neither draw from one another's sequence nor
    restore one another's state. Threads that draw from NumPy's legacy
    global state (``np.random.rand`` and the like) outside a setup
    meanwhile still interleave with it. ``seed=None`` leaves the state
    alone: the setup draws from the caller's sequence.
    """
    if seed is None:
        yield
        return
    with _SEED_LOCK:
        state = np.random.get_state()
        np.random.seed(seed)
        try:
            yield
        finally:
            np.random.set_state(state)


def _check_seed(seed) -> None:
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, numbers.Integral)
                             or not 0 <= seed < 2 ** 32):
        raise ValueError(f"seed must be None or an integer in [0, 2**32), got {seed!r}")


def _scipy_csr_to_torch_sparse(A_csr, *, dtype: torch.dtype,
                               device: torch.device) -> Tensor:
    """Convert a scipy CSR matrix to a :class:`torch.sparse_csr_tensor` on
    the requested device. Used per hierarchy level."""
    if A_csr.format == "bsr":
        # The levels of a system (smoothed aggregation of blocks): BSR stores
        # every entry of a dense block, the zeros too, which need no products.
        A_csr = A_csr.tocsr()
        A_csr.eliminate_zeros()
    A_coo = A_csr.tocoo()
    indices = torch.from_numpy(np.stack([A_coo.row, A_coo.col]).astype(np.int64))
    values = torch.from_numpy(np.ascontiguousarray(A_coo.data)).to(dtype)
    sp = torch.sparse_coo_tensor(indices, values, A_coo.shape,
                                 device=device).coalesce()
    return sp.to_sparse_csr()


def _scipy_diag(A_csr) -> np.ndarray:
    """Pull the diagonal of a scipy sparse matrix (1-D numpy array)."""
    return np.asarray(A_csr.diagonal())


def _check_smoother(smoother: str, omega: Optional[float]) -> None:
    if smoother not in SMOOTHERS:
        raise ValueError(f"smoother must be one of {tuple(SMOOTHERS)}, got {smoother!r}")
    if omega is not None and (isinstance(omega, bool) or not isinstance(omega, numbers.Real)
                              or not (math.isfinite(omega) and omega > 0)):
        raise ValueError(f"omega must be a positive number, got {omega!r}")


def _check_sweeps(num_pre_smooth: int, num_post_smooth: int) -> None:
    for name, value in (("num_pre_smooth", num_pre_smooth),
                        ("num_post_smooth", num_post_smooth)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _smoother_diagonal(A_csr, smoother: str) -> np.ndarray:
    """The diagonal ``d`` of the smoother ``x <- x + omega d^{-1} (b - A x)``.

    ``"l1_jacobi"``: the row sums of ``|A|``; ``"jacobi"``: the diagonal of
    ``A``, complex for a complex matrix. Zero entries (an empty row) are
    replaced by 1 so that ``1 / d`` stays finite; such a row acts as the
    identity in the smoother.
    """
    if smoother == "l1_jacobi":
        d = np.asarray(abs(A_csr).sum(axis=1), dtype=np.float64).ravel()
    else:
        d = _scipy_diag(A_csr)
        d = d.astype(np.complex128 if np.iscomplexobj(d) else np.float64)
    return np.where(np.abs(d) > 1e-30, d, 1.0)


# ---------------------------------------------------------------------- #
# The coarsest level
# ---------------------------------------------------------------------- #
def _scaling(diagonal: np.ndarray, rowmax: np.ndarray) -> np.ndarray:
    """``s = d^{-1/2}`` of the symmetric diagonal scaling ``S = diag(s) A diag(s)``
    of the coarsest matrix: ``d_i = |a_ii|``, or the largest ``|a_ij|`` of a
    row whose diagonal entry is zero, or 1 for a zero row. ``S`` has a unit
    diagonal, and what is singular in it does not depend on the scaling of
    the unknowns; for a positive definite matrix this scaling is within a
    factor ``n`` of the best diagonal one for the condition number (van der
    Sluis, *Condition numbers and equilibration of matrices*, Numer. Math. 14,
    1969)."""
    d = np.abs(np.asarray(diagonal)).astype(np.float64)
    d = np.where(d > 0, d, np.asarray(rowmax, dtype=np.float64))
    return 1.0 / np.sqrt(np.where(d > 0, d, 1.0))


def _abs_matrix(M):
    """``|M|``, in CSR for a SciPy sparse matrix (PyAMG's smoothed aggregation
    gives BSR, slow to take apart)."""
    return abs(M.tocsr()) if hasattr(M, "tocsr") else np.abs(np.asarray(M))


class _RoundoffFloor:
    """What of the scaled coarsest matrix ``S = diag(s) A_c diag(s)`` cannot be
    told from zero.

    ``A_c = R_c A_0 P_c`` comes from the Galerkin products of the levels
    ``finer`` (``A_0`` the finest matrix; ``R_c``, ``P_c`` the products of
    their restrictions and interpolations). Its entries are sums of terms
    whose moduli add up to the entries of ``M = |R_c| |A_0| |P_c|``, so
    rounding perturbs ``S`` by ``E`` with ``|E|`` at most a multiple of
    ``eps diag(s) M diag(s)``. Without a Galerkin product ``M = |A_c|``.
    Where large entries of a finer level cancel in the products -- a
    coefficient of 10^6 on a region aggregated into one coarse unknown --
    ``M``, and the round-off of ``A_c`` with it, grows by the size of the
    cancelled entries. ``eps`` is that of the precision of the products
    (single precision for PyAMG's Ruge-Stuben coarsening of a single
    precision matrix).

    * :attr:`bound` is ``n eps mu``, ``mu`` the largest row or column sum of
      ``diag(s) M diag(s)``, a bound of ``||E||_2``: a matrix whose singular
      values all exceed it is nonsingular to working accuracy. Without a
      Galerkin product it is ``n eps`` relative to a bound of the norm of
      ``S``, the usual threshold.
    * :meth:`of` is the round-off of one eigenvalue or singular value
      ``u^H S v`` (``u``, ``v`` its unit singular vectors), ``n eps (s|u|)^T M
      (s|v|)``, at least ``n eps``: a value at most this is round-off. It is
      far below :attr:`bound` for a vector away from the entries that cancel,
      such as the modes of a region of large coefficients, whose genuine
      eigenvalues are small after the scaling; and close to it for a vector
      over all of them, such as the null vector of pure Neumann conditions.

    Both take a few products of ``|R_l|``, ``|A_0|``, ``|P_l|`` with vectors.
    """

    def __init__(self, A_c, s: np.ndarray, finer=()):
        n = A_c.shape[0]
        restrictions = [lvl.R if getattr(lvl, "R", None) is not None else lvl.P.conj().T
                        for lvl in finer]
        interpolations = [lvl.P for lvl in finer]
        A0 = finer[0].A if len(finer) else A_c
        eps = max(float(np.finfo(np.result_type(M.dtype, np.float32)).eps)
                  for M in [A_c, *restrictions, *interpolations])
        self._absR = [_abs_matrix(R) for R in restrictions]
        self._absP = [_abs_matrix(P) for P in interpolations]
        self._absA = _abs_matrix(A0)
        self._s = np.asarray(s, dtype=np.float64)
        self._scale = n * eps
        rows = np.max(self._s * self._coarse(self._absA @ self._fine(self._s)))
        cols = np.max(self._s * self._coarse(self._absA.T @ self._fine(self._s, transpose=True),
                                             transpose=True))
        self.bound = self._scale * float(max(rows, cols))

    def _fine(self, x: np.ndarray, transpose: bool = False) -> np.ndarray:
        """``|P_c| x``, or ``|R_c|^T x`` with ``transpose``: from the coarsest
        level to the finest."""
        for M in reversed(self._absR if transpose else self._absP):
            x = (M.T if transpose else M) @ x
        return np.asarray(x)

    def _coarse(self, y: np.ndarray, transpose: bool = False) -> np.ndarray:
        """``|R_c| y``, or ``|P_c|^T y`` with ``transpose``: from the finest
        level to the coarsest."""
        for M in (self._absP if transpose else self._absR):
            y = (M.T if transpose else M) @ y
        return np.asarray(y)

    def of(self, U: np.ndarray, V: Optional[np.ndarray] = None) -> np.ndarray:
        """``n eps max((s|u_k|)^T M (s|v_k|), 1)`` for the columns ``u_k``,
        ``v_k`` of ``U``, ``V`` (``V = U`` by default)."""
        x = self._fine(self._s[:, None] * np.abs(U if V is None else V))
        y = self._fine(self._s[:, None] * np.abs(U), transpose=True)
        q = np.einsum("ij,ij->j", y, np.asarray(self._absA @ x))
        return self._scale * np.maximum(q, 1.0)


def _coarse_inverse(dense: Tensor, floor: Optional[_RoundoffFloor] = None) -> Tensor:
    """The (pseudo-)inverse of the coarsest matrix, in the precision of ``dense``.

    The matrix is scaled by its diagonal, ``S = diag(s) A diag(s)``
    (:func:`_scaling`), so that, say, ``diag(10^15, 1, ..., 1)`` is not taken
    for singular. ``floor`` (:class:`_RoundoffFloor`, by default that of
    ``dense`` without Galerkin products) says what of ``S`` is round-off: an
    eigenvalue (a singular value, for a non-Hermitian ``S``) at most the
    round-off of its own eigenvector, :meth:`_RoundoffFloor.of`.

    A Hermitian ``S`` whose eigenvalues all exceed :attr:`_RoundoffFloor.bound`
    (certified by the Frobenius norm of the inverse) is inverted from its
    Cholesky factor. Otherwise its eigendecomposition gives the
    pseudo-inverse that drops the round-off eigenvalues, whatever their sign:
    the null space of a positive semidefinite matrix (pure Neumann
    conditions) comes out of the Galerkin products as eigenvalues of either
    sign at the round-off, and the inverse of a negative one would make the
    cycle indefinite. A negative eigenvalue beyond the round-off means an
    indefinite matrix, which is inverted, the exact coarse solve of an
    indefinite problem, with a warning that the cycle is not positive
    definite. Any other matrix is inverted by LU or, if ``S`` may have a
    singular value at the round-off, by the pseudo-inverse from its singular
    value decomposition that drops those. The result is
    ``diag(s) S^+ diag(s)``, symmetrised for a Hermitian matrix.
    """
    n = dense.shape[0]
    if n == 0:
        return dense.clone()
    scale = float(dense.abs().max())
    if not math.isfinite(scale):
        raise ValueError("the coarsest matrix of the AMG hierarchy is not finite")
    if scale == 0.0:
        return torch.zeros_like(dense)
    eps = torch.finfo(dense.real.dtype).eps
    from .._materialize import to_numpy
    absA = dense.abs()
    s_np = _scaling(to_numpy(torch.diagonal(absA)), to_numpy(absA.amax(dim=1)))
    s = torch.from_numpy(s_np).to(dtype=absA.dtype, device=dense.device)
    S = s[:, None] * dense * s[None, :]
    if floor is None:
        floor = _RoundoffFloor(to_numpy(dense), s_np)
    tol = floor.bound

    def unscaled(inverse: Tensor) -> Tensor:
        return s[:, None] * inverse * s[None, :]

    def floors(candidates: Tensor, U: Tensor, V: Optional[Tensor] = None) -> Tensor:
        """The round-off of the candidates (zero for the others)."""
        f = torch.zeros(candidates.shape, dtype=absA.dtype, device=dense.device)
        if bool(candidates.any()):
            of = floor.of(to_numpy(U[:, candidates]),
                          None if V is None else to_numpy(V[:, candidates]))
            f[candidates] = torch.from_numpy(of).to(dtype=f.dtype, device=f.device)
        return f

    if float((S - S.mH).abs().max()) <= max(math.sqrt(eps) * float(S.abs().max()), tol):
        S = (S + S.mH) / 2
        factor, info = torch.linalg.cholesky_ex(S)
        inverse = torch.cholesky_inverse(factor) if int(info) == 0 else None
        if inverse is None or not float(torch.linalg.matrix_norm(inverse)) * tol < 1:
            w, V = torch.linalg.eigh(S)
            f = floors(w.abs() <= tol, V)
            keep = w.abs() > f
            negative = keep & (w < 0)
            if bool(negative.any()):
                k = int(torch.argmin(torch.where(negative, w, torch.zeros_like(w))))
                warnings.warn(
                    "the coarsest matrix of the AMG hierarchy is indefinite (eigenvalue "
                    f"{float(w[k]):.2e} after scaling by its diagonal, beyond its round-off "
                    f"{float(f[k]) if float(f[k]) > 0 else tol:.1e}). It is inverted, so the "
                    "V-cycle is not positive definite: a preconditioner for GMRES or "
                    "BiCGStab, not for conjugate gradients."
                )
            inverse = (V[:, keep] / w[keep]) @ V[:, keep].mH
        inverse = unscaled(inverse)
        return (inverse + inverse.mH) / 2
    inverse, info = torch.linalg.inv_ex(S)
    if (int(info) != 0 or not bool(torch.isfinite(inverse).all())
            or not float(torch.linalg.matrix_norm(inverse)) * tol < 1):
        U, sigma, Vh = torch.linalg.svd(S)
        keep = sigma > floors(sigma <= tol, U, Vh.mH)
        inverse = (Vh[keep].mH / sigma[keep]) @ U[:, keep].mH
    return unscaled(inverse)


class _ScaledLU:
    """The SuperLU factorization ``lu`` of ``S = diag(s) A diag(s)``;
    :meth:`solve` applies ``A^{-1} = diag(s) S^{-1} diag(s)``."""

    def __init__(self, lu, s: np.ndarray):
        self.lu, self.s = lu, s

    @property
    def dtype(self):
        return self.lu.U.dtype

    def solve(self, b: np.ndarray) -> np.ndarray:
        if np.iscomplexobj(b) and not np.issubdtype(self.dtype, np.complexfloating):
            raise TypeError(
                f"_ScaledLU coarse solver (dtype={self.dtype}) cannot be applied to a "
                f"complex input (dtype={np.asarray(b).dtype}): the imaginary part "
                "would be dropped."
            )
        s = self.s if b.ndim == 1 else self.s[:, None]
        return s * self.lu.solve(np.ascontiguousarray(s * b, dtype=self.dtype))


def _lu_singular(lu, tol: float) -> bool:
    """Whether ``S``, factored by SuperLU, has a singular value at most ``tol``.

    Three steps of the power method on ``(S^H S)^{-1}`` from a fixed start
    (NumPy's global random state is not touched): every ``||S^{-1} x||``,
    ``||S^{-H} y||`` with a unit vector is a lower bound of
    ``||S^{-1}||_2 = 1 / sigma_min``, and a singular value at the round-off
    takes it past ``1 / tol`` within a step or two.
    """
    x = np.random.default_rng(0).standard_normal(lu.shape[0]).astype(lu.U.dtype)
    x /= np.linalg.norm(x)
    for _ in range(3):
        for trans in ("N", "H"):
            x = lu.solve(x, trans=trans)
            norm = float(np.linalg.norm(x))
            if not math.isfinite(norm) or norm * tol >= 1:
                return True
            x /= norm
    return False


def _coarse_operator(A_csr, *, dtype: torch.dtype, device: torch.device, finer=()
                     ) -> Tuple[Optional[Tensor], Optional[Any]]:
    """``(A_dense_inv, coarse_lu)`` of the coarsest level, built once at setup.

    ``finer`` are the levels whose Galerkin products formed ``A_csr``; they set
    its round-off (:class:`_RoundoffFloor`). Up to :data:`DENSE_COARSE_MAX`
    rows the (pseudo-)inverse is computed in double precision on the CPU
    (:func:`_coarse_inverse`) and moved to ``device``. Above, SciPy's SuperLU
    factors the scaled matrix ``S`` of :func:`_coarse_inverse`; if ``S`` may
    have a singular value at the round-off (one at most
    :attr:`_RoundoffFloor.bound`), the dense path decides after all, with a
    warning on its memory.
    """
    work = np.complex128 if np.iscomplexobj(A_csr.data) else np.float64
    n = A_csr.shape[0]
    if n == 0:
        return torch.zeros((0, 0), dtype=dtype, device=device), None
    if not np.isfinite(A_csr.data).all():
        raise ValueError("the coarsest matrix of the AMG hierarchy is not finite")
    s = _scaling(A_csr.diagonal(), abs(A_csr.tocsr()).max(axis=1).toarray().ravel())
    floor = _RoundoffFloor(A_csr, s, finer)
    if n > DENSE_COARSE_MAX:
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu
        try:
            lu = splu(sp.csc_matrix(sp.diags(s) @ A_csr @ sp.diags(s), dtype=work))
            if not _lu_singular(lu, floor.bound):
                return None, _ScaledLU(lu, s)
        except RuntimeError:            # SuperLU: "Factor is exactly singular"
            pass
        warnings.warn(
            f"the coarsest AMG level ({n} rows) is singular or nearly so; its dense "
            "(pseudo-)inverse is used instead of a sparse factorization. Pass a "
            "larger max_levels or a smaller max_coarse for a smaller coarsest "
            "level."
        )
    dense = torch.from_numpy(np.asarray(A_csr.toarray(), dtype=work))
    return _coarse_inverse(dense, floor).to(dtype=dtype, device=device), None


def _spmv(A: Tensor, x: Tensor) -> Tensor:
    """``A @ x`` for a sparse ``A`` and a vector ``[n]`` or a block ``[n, k]``."""
    if x.dim() == 1:
        return torch.sparse.mm(A, x.unsqueeze(1)).squeeze(1)
    return torch.sparse.mm(A, x)


@dataclass
class PyAMGHierarchy:
    """Captured PyAMG multigrid hierarchy in torch.sparse form.

    The hierarchy is built once on CPU by PyAMG and then materialised as
    a list of :class:`_Level` objects whose ``A`` / ``R`` / ``P``
    operators are :class:`torch.sparse_csr_tensor` instances on
    :attr:`device`. The coarsest level is inverted once at setup, so the
    coarse solve of every cycle is a matrix product.

    Build via :meth:`from_scipy_csr` or :meth:`from_coo`.

    **The V-cycle.** On every level but the coarsest, ``num_pre_smooth``
    smoothing sweeps ``x <- x + omega * D^{-1} (b - A x)`` (from ``x = 0``),
    the coarse-grid correction ``x <- x + P V(R (b - A x))``, and
    ``num_post_smooth`` sweeps; on the coarsest level the product with the
    inverse computed at setup. The smoother is chosen by :attr:`smoother`:

    * ``"l1_jacobi"`` (default): ``D = diag(sum_j |a_ij|)``, the row sums of
      ``|A_l|``, and ``omega = 4/3``. The spectrum of ``D^{-1} A_l`` lies in
      ``(0, 1]`` for every symmetric positive definite ``A_l``, so every sweep
      with ``0 < omega < 2`` reduces the error in the energy norm without an
      eigenvalue estimate (the l1 smoothers of Baker, Falgout, Kolev and Yang,
      *Multigrid smoothers for ultraparallel computing*, SIAM J. Sci. Comput.
      33, 2011; the ``JACOBI_L1`` smoother of AmgX and relaxation type 18 of
      hypre's BoomerAMG). On a row whose off-diagonal entries are
      non-positive and sum to ``-a_ii`` (an interior row of the usual
      Laplacian stencils) ``D`` is ``2 a_ii``, and the sweep with the default
      weight is the point Jacobi sweep with weight 2/3, the classical
      smoothing weight (Briggs, Henson and McCormick, *A Multigrid Tutorial*,
      2nd ed., SIAM, 2000).
    * ``"jacobi"``: point Jacobi, ``D = diag(A_l)``, ``omega = 2/3`` (the
      smoother of torch-sla 0.4.2 and earlier). It reduces the error only
      while ``omega * lambda_max(D^{-1} A_l) < 2`` on every level. Matrices
      whose rows are far from diagonally dominant (high-order finite
      elements, for instance) violate that: the cycle then diverges as a
      solver and can be indefinite as a preconditioner.

    The cycle is a fixed linear map ``B``. For a symmetric (Hermitian)
    matrix it is symmetric to round-off -- the restriction is ``R = P^T``
    (``P^H``) as PyAMG builds it for symmetric problems, the Jacobi-type
    smoothers are symmetric, and the default ``num_pre_smooth ==
    num_post_smooth`` makes the sweeps after the coarse-grid correction the
    adjoint of those before -- and with smoothers that reduce the error in
    the energy norm it is positive definite (Xu and Zikatanov, *Algebraic
    multigrid methods*, Acta Numerica 26, 2017): with ``"l1_jacobi"`` for
    every symmetric positive definite matrix. Unequal sweep counts give a
    non-symmetric cycle, which conjugate gradients cannot use.

    **The coarsest level** is inverted exactly. When it is singular -- the
    Galerkin products keep the null space of a positive semidefinite matrix,
    such as the constants under pure Neumann conditions -- its pseudo-inverse
    drops the eigenvalues at the round-off, of either sign, which keeps the
    cycle positive definite. Each eigenvalue of the matrix scaled by its
    diagonal is compared with the round-off of its own eigenvector through
    the Galerkin products, which accounts for the cancellation of large
    entries (coefficient jumps) where it happens and keeps small genuine
    eigenvalues. An indefinite coarsest matrix (an indefinite problem) is
    inverted with a warning: the cycle is then not positive definite (see
    :func:`_coarse_inverse`).

    **Complex matrices.** Smoothed aggregation and both smoothers take
    complex matrices; PyAMG's Ruge-Stuben coarsening is real only, and
    ``method="ruge_stuben"`` raises a ``TypeError`` for a complex matrix. The
    cycle of a Hermitian positive definite matrix with ``"l1_jacobi"`` is
    Hermitian positive definite, like that of a real symmetric one. A complex
    matrix that is not Hermitian (shifted Helmholtz, say) gets a cycle without
    that guarantee -- ``"jacobi"`` divides by its complex diagonal -- for
    GMRES or BiCGStab rather than conjugate gradients. The levels of a
    complex matrix are complex (complex128 unless ``dtype`` says otherwise);
    a real ``dtype`` for a complex matrix raises a ``TypeError``.

    ``__call__`` / :meth:`v_cycle` take a vector ``[n]`` or a block of
    vectors ``[n, k]`` (one cycle per column).
    """
    levels: List[_Level] = field(default_factory=list)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    dtype: torch.dtype = torch.float64
    method: str = "ruge_stuben"
    num_pre_smooth: int = 1
    num_post_smooth: int = 1
    cycle: Literal["V"] = "V"
    smoother: Literal["l1_jacobi", "jacobi"] = "l1_jacobi"
    #: Smoother weight; ``None`` means the default of :attr:`smoother`
    #: (4/3 for ``"l1_jacobi"``, 2/3 for ``"jacobi"``).
    omega: Optional[float] = None

    def __post_init__(self):
        _check_smoother(self.smoother, self.omega)
        _check_sweeps(self.num_pre_smooth, self.num_post_smooth)

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_scipy_csr(cls, A_csr, *,
                       method: Literal["ruge_stuben",
                                       "smoothed_aggregation"] = "ruge_stuben",
                       device: Optional[torch.device] = None,
                       dtype: Optional[torch.dtype] = None,
                       num_pre_smooth: int = 1,
                       num_post_smooth: int = 1,
                       max_levels: int = 10,
                       max_coarse: int = 64,
                       strength: Any = 0.25,
                       smoother: Literal["l1_jacobi", "jacobi"] = "l1_jacobi",
                       omega: Optional[float] = None,
                       seed: Optional[int] = 0,
                       **kwargs) -> "PyAMGHierarchy":
        """Build a hierarchy from a scipy CSR matrix.

        Parameters
        ----------
        A_csr : scipy.sparse.csr_matrix
            The square matrix to precondition, real or complex (see
            :class:`PyAMGHierarchy` for complex matrices).
        method : ``"ruge_stuben"`` | ``"smoothed_aggregation"``
            Coarsening algorithm. Ruge-Stuben takes real matrices only.
        device, dtype : optional
            Device and dtype of the resulting :class:`torch.sparse`
            operators. Default: the CPU, and float64 for a real matrix,
            complex128 for a complex one. A real dtype for a complex matrix
            raises ``TypeError`` (the imaginary part would be dropped).
        num_pre_smooth, num_post_smooth : int
            Smoothing sweeps (non-negative) before and after the coarse-grid
            correction on every level. Keep them equal for a symmetric cycle.
        max_levels, max_coarse :
            Forwarded to PyAMG (level cap, coarse-grid size cap).
        strength : float or PyAMG strength option
            The threshold of the classical (Ruge-Stuben) or symmetric
            (smoothed aggregation) strength of connection; anything but a
            number (e.g. ``("evolution", {...})``) goes to PyAMG as is.
        smoother : ``"l1_jacobi"`` | ``"jacobi"``
            The smoother of the V-cycle (see :class:`PyAMGHierarchy`).
            Default ``"l1_jacobi"``, convergent for every symmetric positive
            definite matrix; ``"jacobi"`` is the point Jacobi smoother of
            torch-sla 0.4.2 and earlier.
        omega : float, optional
            Smoother weight. Default: 4/3 for ``"l1_jacobi"`` (any value in
            ``(0, 2)`` keeps it convergent), 2/3 for ``"jacobi"``.
        seed : int or None
            The seed of NumPy's global random state during PyAMG's setup,
            which is restored after (:func:`_seeded_numpy`). Default 0: the
            same matrix and options give the same hierarchy, also if the
            caller seeded NumPy otherwise. ``None`` draws from the caller's
            random sequence instead, as torch-sla 0.4.2 did.
        **kwargs
            Forwarded to PyAMG's ``ruge_stuben_solver`` or
            ``smoothed_aggregation_solver`` (e.g. ``CF``, ``B``). PyAMG's
            own smoother options (``presmoother``, ``postsmoother``) and
            coarse solver configure PyAMG's cycle, which is not used here.
        """
        _check_smoother(smoother, omega)
        _check_sweeps(num_pre_smooth, num_post_smooth)
        _check_seed(seed)
        if method not in ("ruge_stuben", "smoothed_aggregation"):
            raise ValueError(f"Unknown method {method!r}")
        complex_matrix = np.iscomplexobj(A_csr.data)
        if method == "ruge_stuben" and complex_matrix:
            raise TypeError("PyAMG's Ruge-Stuben coarsening takes real matrices only; "
                            "use method='smoothed_aggregation' for a complex matrix")
        if dtype is None:
            dtype = torch.complex128 if complex_matrix else torch.float64
        elif complex_matrix and not dtype.is_complex:
            raise TypeError(f"the matrix is complex but dtype is {dtype}: its imaginary part "
                            "would be dropped; pass a complex dtype")
        if isinstance(strength, numbers.Real) and not isinstance(strength, bool):
            kind = "classical" if method == "ruge_stuben" else "symmetric"
            strength = (kind, {"theta": float(strength)})
        pyamg = _load_pyamg()
        solver = (pyamg.ruge_stuben_solver if method == "ruge_stuben"
                  else pyamg.smoothed_aggregation_solver)
        with _seeded_numpy(seed):
            ml = solver(A_csr, max_levels=max_levels, max_coarse=max_coarse,
                        strength=strength, **kwargs)
        return cls._from_levels(ml.levels, method=method, device=device, dtype=dtype,
                                num_pre_smooth=num_pre_smooth,
                                num_post_smooth=num_post_smooth,
                                smoother=smoother, omega=omega)

    @classmethod
    def _from_levels(cls, scipy_levels, *, method: str = "ruge_stuben",
                     device: Optional[torch.device] = None,
                     dtype: Optional[torch.dtype] = None,
                     num_pre_smooth: int = 1, num_post_smooth: int = 1,
                     smoother: str = "l1_jacobi",
                     omega: Optional[float] = None) -> "PyAMGHierarchy":
        """The hierarchy of a sequence of levels with SciPy sparse ``A`` and,
        on every level but the coarsest, ``R`` and ``P`` (PyAMG's
        ``MultilevelSolver.levels``)."""
        _check_smoother(smoother, omega)
        _check_sweeps(num_pre_smooth, num_post_smooth)
        device = torch.device(device) if device is not None else torch.device("cpu")
        dtype = dtype if dtype is not None else torch.float64

        levels: List[_Level] = []
        for i, lvl in enumerate(scipy_levels):
            A_t = _scipy_csr_to_torch_sparse(lvl.A, dtype=dtype, device=device)
            D_inv = torch.from_numpy(1.0 / _smoother_diagonal(lvl.A, smoother)).to(
                dtype=dtype, device=device)

            R = (_scipy_csr_to_torch_sparse(lvl.R, dtype=dtype, device=device)
                 if (hasattr(lvl, "R") and lvl.R is not None) else None)
            P = (_scipy_csr_to_torch_sparse(lvl.P, dtype=dtype, device=device)
                 if (hasattr(lvl, "P") and lvl.P is not None) else None)

            # Coarsest level: inverted (or factored) once here, so that the
            # coarse solve of every cycle is the same fixed linear map.
            A_dense_inv, coarse_lu = None, None
            if i == len(scipy_levels) - 1:
                A_dense_inv, coarse_lu = _coarse_operator(
                    lvl.A, dtype=dtype, device=device, finer=scipy_levels[:-1])

            levels.append(_Level(A=A_t, D_inv=D_inv, R=R, P=P,
                                 A_dense_inv=A_dense_inv, coarse_lu=coarse_lu))

        return cls(levels=levels, device=device, dtype=dtype, method=method,
                   num_pre_smooth=num_pre_smooth,
                   num_post_smooth=num_post_smooth,
                   smoother=smoother, omega=omega)

    @classmethod
    def from_coo(cls, val: Tensor, row: Tensor, col: Tensor,
                 shape: Tuple[int, int], **kwargs) -> "PyAMGHierarchy":
        """Build a hierarchy from a torch COO triple. Convenience wrapper
        that bounces through scipy CSR for PyAMG's setup phase."""
        import scipy.sparse as sp
        from .._materialize import to_numpy
        kwargs.setdefault("device", val.device)
        kwargs.setdefault("dtype", val.dtype)
        A_csr = sp.coo_matrix(
            (to_numpy(val),
             (to_numpy(row), to_numpy(col))),
            shape=shape,
        ).tocsr()
        return cls.from_scipy_csr(A_csr, **kwargs)

    # ------------------------------------------------------------------ #
    # V-cycle
    # ------------------------------------------------------------------ #
    @property
    def weight(self) -> float:
        """The smoother weight in use (:attr:`omega` or its default)."""
        return float(self.omega) if self.omega is not None else SMOOTHERS[self.smoother]

    def _smoother(self, A: Tensor, D_inv: Tensor, x: Optional[Tensor],
                  b: Tensor, num_iters: int) -> Tensor:
        """``num_iters`` sweeps of ``x <- x + omega * D_inv * (b - A x)``.

        ``x=None`` starts from zero (the first sweep is ``omega * D_inv * b``,
        without a matrix-vector product)."""
        omega = self.weight
        if b.dim() == 2:
            D_inv = D_inv.unsqueeze(1)
        for _ in range(num_iters):
            if x is None:
                x = omega * D_inv * b
            else:
                x = x + omega * D_inv * (b - _spmv(A, x))
        return torch.zeros_like(b) if x is None else x

    def _coarse_solve(self, L: _Level, b: Tensor) -> Tensor:
        if L.A_dense_inv is not None:
            return L.A_dense_inv @ b
        if L.coarse_lu is not None:
            from .._materialize import to_numpy
            z = L.coarse_lu.solve(to_numpy(b))
            return torch.from_numpy(z).to(device=b.device, dtype=b.dtype)
        raise RuntimeError("the coarsest level of the hierarchy has no coarse solver")

    def _v_cycle(self, b: Tensor, level: int = 0) -> Tensor:
        L = self.levels[level]
        if level == len(self.levels) - 1:
            return self._coarse_solve(L, b)

        x = self._smoother(L.A, L.D_inv, None, b, self.num_pre_smooth)

        # Restrict the residual to the next coarser level.
        rc = _spmv(L.R, b - _spmv(L.A, x))

        ec = self._v_cycle(rc, level + 1)

        # Prolong correction and update.
        x = x + _spmv(L.P, ec)
        x = self._smoother(L.A, L.D_inv, x, b, self.num_post_smooth)
        return x

    def v_cycle(self, b: Tensor) -> Tensor:
        """Execute one V-cycle on ``b``, a vector ``[n]`` or a block ``[n, k]``."""
        n = self.levels[0].A.shape[0] if self.levels else 0
        if b.dim() not in (1, 2) or b.shape[0] != n:
            raise ValueError(
                f"PyAMGHierarchy.v_cycle expects a vector [{n}] or a block "
                f"[{n}, k], got shape {tuple(b.shape)}"
            )
        if b.is_complex() and not self.dtype.is_complex:
            raise TypeError(
                f"PyAMGHierarchy (dtype={self.dtype}) cannot be applied to a "
                f"complex input (dtype={b.dtype}): the imaginary part would be "
                "dropped; build a complex hierarchy with "
                "method='smoothed_aggregation', or apply to the real and "
                "imaginary parts separately."
            )
        return self._v_cycle(b.to(device=self.device, dtype=self.dtype))

    # Make instances usable as a preconditioner callable.
    def __call__(self, r: Tensor) -> Tensor:
        return self.v_cycle(r)


# ====================================================================== #
# Standalone AMG solver
# ====================================================================== #
def _build_or_lookup_hierarchy(
    val: Tensor, row: Tensor, col: Tensor, shape: Tuple[int, int],
    *, method: str, kwargs: dict,
) -> "PyAMGHierarchy":
    """Build a new hierarchy, consulting :data:`SOLVER_CACHE` first.

    The cache is an implementation detail -- there is no opt-out flag on
    the user-facing API. Callers who genuinely need to force a rebuild
    (testing, benchmarking, deliberate invalidation) reach for one of:

    * :meth:`SOLVER_CACHE.clear` -- drop all cached entries
    * pass an explicit ``hierarchy=...`` kwarg to bypass setup entirely
    """
    from ..solver_cache import SOLVER_CACHE, make_key
    # The levels live on the device of ``val``: include ``val.device.index``
    # explicitly as well (matches test stubs that replace ``make_key``).
    key = ("pyamg-hierarchy", make_key(val, row, col, shape), val.device.index,
           method, tuple(sorted(kwargs.items())))
    return SOLVER_CACHE.get_or_build(
        key, lambda: PyAMGHierarchy.from_coo(val, row, col, shape,
                                             method=method, **kwargs)
    )


def pyamg_solve(val: Tensor, row: Tensor, col: Tensor,
                shape: Tuple[int, int], b: Tensor,
                *,
                tol: float = 1e-8,
                maxiter: int = 100,
                method: Literal["ruge_stuben",
                                "smoothed_aggregation"] = "ruge_stuben",
                hierarchy: Optional[PyAMGHierarchy] = None,
                return_info: bool = False,
                **kwargs):
    """Solve ``A x = b`` using AMG as a standalone iterative solver.

    One V-cycle per outer iteration; converges in <10 iterations for
    most well-conditioned PDE problems. The multigrid hierarchy is
    transparently reused across calls via
    :data:`~torch_sla.solver_cache.SOLVER_CACHE`; users don't toggle the
    cache, they just call this function repeatedly with the same matrix
    and pay setup cost only on the first call.

    Parameters
    ----------
    val, row, col, shape : torch.Tensor + tuple
        COO representation of the matrix.
    b : torch.Tensor
        Right-hand side, 1-D.
    tol : float
        Stop when ``||r||_2 / ||b||_2 < tol``.
    maxiter : int
        Cap on outer V-cycle iterations.
    method : ``"ruge_stuben"`` | ``"smoothed_aggregation"``
        PyAMG coarsening method.
    hierarchy : :class:`PyAMGHierarchy`, optional
        Reuse a caller-managed hierarchy explicitly, skipping the cache
        lookup entirely. The caller is responsible for ensuring the
        sparsity pattern matches.
    return_info : bool
        If ``True``, return ``(x, info_dict)`` instead of just ``x``.
    """
    if hierarchy is None:
        hierarchy = _build_or_lookup_hierarchy(
            val, row, col, shape, method=method, kwargs=kwargs,
        )
    if b.is_complex() and not hierarchy.dtype.is_complex:
        raise TypeError(
            f"pyamg_solve with a real hierarchy (dtype={hierarchy.dtype}) "
            f"cannot solve for a complex right-hand side (dtype={b.dtype}): "
            "the imaginary part would be dropped; build a complex hierarchy "
            "with method='smoothed_aggregation', or solve the real and "
            "imaginary parts separately."
        )

    # Build a torch sparse handle for the finest-level A used in residual
    # evaluations + matvec. (Same as ``hierarchy.levels[0].A``.)
    A0 = hierarchy.levels[0].A
    x = torch.zeros_like(b)
    b_norm = float(b.norm().item()) or 1.0

    converged = False
    final_residual = float("nan")
    iter_count = 0
    for it in range(maxiter):
        r = b - torch.sparse.mm(A0, x.unsqueeze(1)).squeeze(1)
        rn = float(r.norm().item())
        if rn / b_norm < tol:
            converged = True
            final_residual = rn
            iter_count = it
            break
        e = hierarchy.v_cycle(r)
        x = x + e
        final_residual = rn
        iter_count = it + 1
    else:
        # Last residual evaluation -- did we converge on the final step?
        r = b - torch.sparse.mm(A0, x.unsqueeze(1)).squeeze(1)
        final_residual = float(r.norm().item())
        converged = (final_residual / b_norm < tol)

    if return_info:
        info = {
            "iter_count": iter_count,
            "residual": final_residual,
            "converged": converged,
            "method": f"amg-{method}",
            "backend": "pyamg",
        }
        return x, info
    return x


def pyamg_preconditioner(val: Tensor, row: Tensor, col: Tensor,
                         shape: Tuple[int, int],
                         *,
                         method: str = "ruge_stuben",
                         **kwargs) -> PyAMGHierarchy:
    """Build an AMG hierarchy and return it as a callable suitable for
    use as ``M^{-1}`` inside any iterative solver (CG, BiCGStab, ...).

    Forwarding keyword arguments to :meth:`PyAMGHierarchy.from_coo`.
    Returns the hierarchy object itself, which is callable.
    Repeated calls with the same matrix transparently reuse the cached
    hierarchy from :data:`~torch_sla.solver_cache.SOLVER_CACHE`.
    """
    return _build_or_lookup_hierarchy(
        val, row, col, shape, method=method, kwargs=kwargs,
    )
