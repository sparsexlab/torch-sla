"""Public top-level solve API.

Wraps :func:`torch_sla.spsolve` (the low-level COO-triple dispatcher) with
three Pythonic improvements requested when comparing torch-sla's surface
to the JAX-AMG paper (Liu, Fan, Wang -- arXiv:2606.09001):

1. **kwargs + dataclass, not a config dict.** The :func:`solve` entry
   point is a normal Python function: most settings are kwargs, only the
   nested preconditioner options collapse into the
   :class:`PreconditionerConfig` dataclass. Tab-completion + static
   typing both work; no untyped string keys.

2. **``return_info=True`` for ``(x, info)`` two-tuple return.** Diagnostic
   information -- iteration count, residual, convergence flag, method
   actually used -- comes back in a :class:`SolveInfo` dataclass.  Default
   stays single-return so existing code is unaffected.

3. **Multiple input formats.** ``A`` can be a :class:`SparseTensor`, an
   ``(val, row, col, shape)`` tuple, a ``scipy.sparse`` matrix, a dense
   ``torch.Tensor``, or a matrix-free callable ``x -> A @ x`` (the last
   one materialised once via probing -- see :func:`_coerce_to_coo`).

Capability matrix per backend is in :doc:`backends`.
"""
from __future__ import annotations

import dataclasses
import functools
import math
import numbers
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Tuple, Union

import torch
from torch import Tensor


__all__ = [
    "solve",
    "SolveInfo",
    "PreconditionerConfig",
    "SolverConfig",
    "MatrixLike",
]


# ====================================================================== #
# Sentinel used to distinguish "user didn't pass" from "user passed
# the documented default value" -- needed so that a wrapping
# ``SolverConfig`` scope can inject defaults only when the call site is
# silent on a kwarg.
# ====================================================================== #
_UNSET = object()


# ====================================================================== #
# Public dataclasses
# ====================================================================== #
PrecondKind = Literal["none", "jacobi", "ssor", "ic0", "ilu0",
                      "block_jacobi", "amg"]


@dataclass(frozen=True)
class PreconditionerConfig:
    """Configuration for a preconditioner used by an iterative solver.

    Pass either a bare string (``"jacobi"``) to :func:`solve` or build a
    full :class:`PreconditionerConfig` when you need non-default options::

        from torch_sla import solve, PreconditionerConfig

        x = solve(A, b, preconditioner="jacobi")                 # default
        x = solve(A, b, preconditioner=PreconditionerConfig(     # tuned
            kind="ssor", omega=1.2))

    Attributes
    ----------
    kind : str
        One of ``"none"`` (= no preconditioning), ``"jacobi"``,
        ``"ssor"``, ``"ic0"``, ``"ilu0"``, ``"block_jacobi"``, ``"amg"``.
    omega : float
        SOR / SSOR relaxation factor, in ``(0, 2)``. Default ``1.0``.
    block_size : int
        Block size for ``block_jacobi``. Default ``32``.
    amg_strength : float, optional
        AMG strength-of-connection threshold, a non-negative number (the
        ``strength`` of :func:`torch_sla.amg`). Default ``None``: the default of
        the coarsening, 0.25 for ``"classical"`` and 0 for
        ``"smoothed_aggregation"``, as in :func:`torch_sla.amg`.
    amg_smoother : str, optional
        Smoother of the AMG V-cycle: ``"l1_jacobi"`` (what ``None``, the
        default, stands for) or ``"jacobi"`` (the ``smoother`` of
        :func:`torch_sla.amg`). ``"gauss_seidel"`` is deprecated: it was
        never implemented (the cycle runs with ``torch.sparse`` products), is
        ignored with a ``FutureWarning`` and will be rejected in a future
        release.
    amg_coarsening : str
        ``"classical"`` (Ruge-Stuben, default) or ``"smoothed_aggregation"``
        (the ``method`` of :func:`torch_sla.amg`).

    With ``kind="amg"`` the AMG fields set the hierarchy that
    :func:`solve` (PyTorch backend) builds, :meth:`amg_options`; the other
    kinds use their defaults.
    """
    kind: PrecondKind = "jacobi"
    omega: float = 1.0
    block_size: int = 32
    amg_strength: Optional[float] = None
    amg_smoother: Optional[Literal["l1_jacobi", "jacobi", "gauss_seidel"]] = None
    amg_coarsening: Literal["classical", "smoothed_aggregation"] = "classical"

    @classmethod
    def from_string(cls, kind: str) -> "PreconditionerConfig":
        """Build a default-only config from the ``kind`` string shortcut."""
        return cls(kind=kind)  # type: ignore[arg-type]

    def amg_options(self) -> dict:
        """The options of :func:`torch_sla.amg` (PyAMG backend) that the AMG
        fields stand for: ``method`` and, when given, ``strength`` and
        ``smoother``.

        Raises
        ------
        ValueError
            An unknown ``amg_coarsening`` or ``amg_smoother``; an
            ``amg_strength`` that is not a non-negative number. Raised here, so
            also when PyAMG is not installed and :func:`solve` falls back to
            its two-level AMG.
        """
        methods = {"classical": "ruge_stuben", "smoothed_aggregation": "smoothed_aggregation"}
        if self.amg_coarsening not in methods:
            raise ValueError(f"amg_coarsening must be one of {tuple(methods)}, "
                             f"got {self.amg_coarsening!r}")
        options = {"method": methods[self.amg_coarsening]}
        strength = self.amg_strength
        if strength is not None:
            if isinstance(strength, bool) or not isinstance(strength, numbers.Real) \
                    or not 0 <= strength < math.inf:
                raise ValueError(f"amg_strength must be None or a non-negative number, "
                                 f"got {strength!r}")
            options["strength"] = strength
        if self.amg_smoother == "gauss_seidel":
            import warnings
            warnings.warn("PreconditionerConfig(amg_smoother='gauss_seidel') was never "
                          "implemented and is ignored: the AMG V-cycle smooths with l1-Jacobi. "
                          "Pass amg_smoother='l1_jacobi' or 'jacobi'; 'gauss_seidel' will be "
                          "rejected in a future release.", FutureWarning, stacklevel=2)
        elif self.amg_smoother is not None:
            if self.amg_smoother not in ("l1_jacobi", "jacobi"):
                raise ValueError(f"amg_smoother must be 'l1_jacobi' or 'jacobi', "
                                 f"got {self.amg_smoother!r}")
            options["smoother"] = self.amg_smoother
        return options


@dataclass
class SolveInfo:
    """Diagnostic information returned alongside ``x`` when
    ``return_info=True``.

    Attributes
    ----------
    iter_count : int
        Iteration count of the iterative methods, from their loop (``0`` for
        direct solvers and AmgX): the steps of the PyTorch backend's CG,
        BiCGStab, MINRES (inner steps of GMRES, steps of LSQR / LSMR), the
        PyAMG cycles and the iterations of SciPy's Krylov methods (inner
        iterations of GMRES); for ``[n, K]`` right-hand sides the largest over
        the columns (the PyTorch backend's batched CG, used for a named
        preconditioner, checks every 50 iterations: a multiple of 50).
    residual : float
        Final ``||r||_2 = ||b - A x||_2`` (the true residual, computed after
        the solve; for ``[n, K]`` that of all columns together), or ``nan`` if
        it could not be computed.
    converged : bool
        Whether the solver reported convergence within the requested
        tolerance / maxiter. The iterative methods of the PyTorch backend
        (except LSQR / LSMR), PyAMG and SciPy report it from their loop (every
        column for ``[n, K]``; SciPy's stop at its default relative tolerance,
        ``1e-5``, or ``atol``); otherwise
        ``residual < max(atol, rtol * ||b||_2)``.
    breakdown : str or None
        Why the PyTorch backend's iteration stopped early without converging
        (a residual that is not finite, a step that would divide by zero,
        ``r^H z <= 0`` or ``p^H A p <= 0`` with a callable preconditioner, ...),
        ``None`` otherwise.
    residual_norms : list of float or None
        ``||r_0||_2, ..., ||r_k||_2`` (``k = iter_count``), the recursively
        updated residuals of the PyTorch backend's CG with one right-hand side;
        ``None`` for other solves.
    adjoint_iter_count, adjoint_converged, adjoint_breakdown : int, bool, str or None
        The same for the adjoint solve of the backward pass (the iterative
        methods of the PyTorch backend, PyAMG and SciPy; the breakdown for the
        PyTorch backend): ``None`` until a backward pass through ``x`` has run, then
        filled in by it (the last backward pass wins). An adjoint solve that
        does not converge also warns.
    method : str
        Method actually used (after ``method='auto'`` resolution: on cuDSS,
        ``"ldlh"`` / ``"cholesky"`` for a complex matrix typed ``"hermitian"``
        / ``"hpd"``; ``"lu"`` after a fallback).
    backend : str
        Backend actually dispatched to (after ``backend='auto'``; ``"scipy"``
        after a fallback).
    fallback : bool
        Whether a failed cuDSS solve was redone by SciPy
        (``on_failure="fallback"``).
    relative_residual : float
        ``max_j ||b_j - A x_j||_inf / ||b_j||_inf`` of the residual check
        (``check_residual``), ``nan`` when no check ran.
    npivots : int or None
        cuDSS's count of perturbed pivots of the factorization used, when known.
    """
    iter_count: int = 0
    residual: float = float("nan")
    converged: bool = True
    method: str = ""
    backend: str = ""
    fallback: bool = False
    relative_residual: float = float("nan")
    npivots: Optional[int] = None
    breakdown: Optional[str] = None
    residual_norms: Optional[list] = None
    adjoint_iter_count: Optional[int] = None
    adjoint_converged: Optional[bool] = None
    adjoint_breakdown: Optional[str] = None


#: The entries of the report of a solve that its backward pass writes after
#: :func:`solve` has returned; :class:`_Report` mirrors them onto the SolveInfo.
_ADJOINT_FIELDS = ("adjoint_iter_count", "adjoint_converged", "adjoint_breakdown")


class _Report(dict):
    """The ``info`` dict :func:`solve` hands to :func:`~torch_sla.spsolve`.

    The adjoint entries arrive with the backward pass, after ``solve`` returned
    its :class:`SolveInfo`; this dict copies them onto it.
    """

    def __init__(self):
        super().__init__()
        self.target = None

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if self.target is not None and key in _ADJOINT_FIELDS:
            setattr(self.target, key, value)

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value


# ====================================================================== #
# Thread-local stack of scoped solve() defaults (powering SolverConfig)
# ====================================================================== #
class _DefaultsStack(threading.local):
    """Per-thread stack of merged kwargs dicts from active SolverConfig
    scopes. Innermost wins via dict-merge semantics; explicit kwargs
    passed to :func:`solve` always beat the stack."""

    def __init__(self):
        self.stack: list = []


_STACK = _DefaultsStack()


def _active_defaults() -> dict:
    """Return the merged kwargs from every active :class:`SolverConfig`
    scope on the current thread. Innermost scope wins."""
    merged: dict = {}
    for layer in _STACK.stack:
        merged.update(layer)
    return merged


@dataclass(frozen=True)
class SolverConfig:
    """Bundle of default :func:`solve` kwargs, usable as a context
    manager or decorator to apply those defaults to every ``solve``
    call inside its scope.

    Any field left as ``None`` means "don't touch the default" -- an
    inactive entry in the merged kwargs dict. Explicit kwargs passed
    to ``solve(...)`` always override the scope.

    Examples
    --------
    Context-manager form, in a single optimisation loop where every
    solve uses the same backend / preconditioner / tolerances::

        from torch_sla import solve, SolverConfig

        with SolverConfig(backend="pyamg", atol=1e-8, maxiter=50):
            for theta in parameters:
                x = solve(A(theta), b)        # picks up defaults
                ...

    Decorator form, attaching defaults to a function::

        @SolverConfig(backend="pytorch", method="cg", preconditioner="amg")
        def pde_step(A, b):
            return solve(A, b)                # cg + amg by default

    Precedence (highest to lowest) when a value comes from multiple
    sources:

    1. **Explicit kwarg passed to** :func:`solve` -- always wins.
    2. **Innermost active scope** -- most recently entered context or
       decorator scope on the current thread.
    3. **Outer scopes** in stack order (LIFO).
    4. **Hard-coded default** documented on :func:`solve`.

    The decorator form is implemented as ``with self:`` around the
    function body, so a decorator and a ``with`` block follow the same
    LIFO rule -- whichever was entered last wins. Concretely::

        @SolverConfig(method="cg", atol=1e-8)     # outer (entered on call)
        def my_pipeline():
            with SolverConfig(atol=1e-12):        # inner (entered inside body)
                solve(A, b)                        # method=cg, atol=1e-12
                solve(A, b, atol=1e-6)             # method=cg, atol=1e-6 (kwarg wins)
            solve(A, b)                            # method=cg, atol=1e-8 (back to decorator)

        my_pipeline()                              # after return: no active scope

    The accuracy controls of :func:`solve` scope the same way:
    ``cudss_options`` (a :class:`~torch_sla.CudssOptions`),
    ``check_residual`` and ``on_failure`` (``None`` = not set here)::

        with SolverConfig(backend="cudss", cudss_options=CudssOptions(ir_n_steps=1),
                          check_residual=1e-10, on_failure="fallback"):
            x = solve(A, b)        # refined cuDSS solve, checked, SciPy if it fails
    """

    method: Optional[str] = None
    backend: Optional[str] = None
    preconditioner: Union[str, "PreconditionerConfig", Callable, None, type(_UNSET)] = _UNSET
    atol: Optional[float] = None
    rtol: Optional[float] = None
    maxiter: Optional[int] = None
    restart: Optional[int] = None     # GMRES / FGMRES restart length
    x0: Optional[Tensor] = None
    matrix_type: Optional[str] = None
    mixed_precision: Optional[bool] = None
    return_info: Optional[bool] = None
    verbose: Optional[bool] = None
    # Accuracy controls (``None``: not set by this scope).
    cudss_options: Optional["CudssOptions"] = None     # noqa: F821 (str ref)
    check_residual: Optional[float] = None
    on_failure: Optional[str] = None
    adjoint_rtol: Optional[float] = None
    # Private state powering the chainable preset builders attached by
    # ``torch_sla.presets`` (``SolverConfig.spd().gpu().direct()`` etc).
    # ``compare=False`` keeps them out of __eq__ and ``repr=False`` keeps
    # them out of repr so the public surface looks unchanged.
    _kind: Optional[str] = dataclasses.field(
        default=None, compare=False, repr=False)
    _device: Optional[str] = dataclasses.field(
        default=None, compare=False, repr=False)
    _direct: Optional[bool] = dataclasses.field(
        default=None, compare=False, repr=False)

    def __post_init__(self):
        # The accuracy controls are checked here already (and again by solve()).
        from .accuracy import check_arguments
        from .backends.cudss_options import check_options
        check_options(self.cudss_options)
        check_arguments(self.check_residual,
                        "raise" if self.on_failure is None else self.on_failure)

    def _kwargs(self) -> dict:
        """Return only the fields the user actually set."""
        out: dict = {}
        for f in dataclasses.fields(self):
            # Private chain-state fields don't participate in the scope
            # stack; they're builder bookkeeping, not solve() kwargs.
            if f.name.startswith("_"):
                continue
            v = getattr(self, f.name)
            # preconditioner uses _UNSET (None is a legitimate user choice meaning
            # "no preconditioning"); the others use None as the inactive marker.
            if f.name == "preconditioner":
                if v is not _UNSET:
                    out["preconditioner"] = v
            elif v is not None:
                out[f.name] = v
        return out

    def __enter__(self) -> "SolverConfig":
        _STACK.stack.append(self._kwargs())
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        _STACK.stack.pop()

    def __call__(self, fn: Callable) -> Callable:
        """Decorator form: ``@SolverConfig(...) def f(): ...``."""
        @functools.wraps(fn)
        def wrapped(*args, **kw):
            with self:
                return fn(*args, **kw)
        return wrapped


# Type alias for everything :func:`solve` accepts as the matrix argument.
MatrixLike = Union[
    "SparseTensor",                                  # noqa: F821 (str ref)
    Tuple[Tensor, Tensor, Tensor, Tuple[int, int]],  # (val, row, col, shape)
    Any,                                             # scipy.sparse / dense / Callable
]


# ====================================================================== #
# Input-format coercion
# ====================================================================== #
def _coerce_to_coo(A: MatrixLike, *,
                   shape: Optional[Tuple[int, int]] = None,
                   device: Optional[torch.device] = None,
                   dtype: Optional[torch.dtype] = None,
                   ) -> Tuple[Tensor, Tensor, Tensor, Tuple[int, int]]:
    """Normalise the matrix argument to a ``(val, row, col, shape)`` tuple.

    Accepted forms
    --------------
    * :class:`SparseTensor` -- read its ``values`` / ``row_indices`` /
      ``col_indices`` / ``sparse_shape`` directly.
    * 4-tuple ``(val, row, col, shape)`` -- returned essentially as-is
      (only dtype/device coercion if requested).
    * ``scipy.sparse`` matrix -- ``.tocoo()`` then convert to torch.
    * Dense :class:`torch.Tensor` -- ``A != 0`` mask + ``nonzero()``.
    * Callable ``x -> A @ x`` -- requires ``shape`` argument; materialised
      column-by-column via probing (only viable for small matrices, this
      is the path matrix-free operators take when they hit the COO API).
    """
    # Local import: SparseTensor lives in a heavier module we don't want
    # to import unconditionally from this small surface file.
    from .sparse_tensor import SparseTensor

    if isinstance(A, SparseTensor):
        return (A.values, A.row_indices, A.col_indices, tuple(A.sparse_shape))

    if isinstance(A, tuple) and len(A) == 4:
        val, row, col, sh = A
        if device is not None:
            val = val.to(device); row = row.to(device); col = col.to(device)
        if dtype is not None:
            val = val.to(dtype)
        return val, row, col, tuple(sh)

    # scipy.sparse path -- detect duck-typed; avoids a hard scipy import.
    if hasattr(A, "tocoo") and hasattr(A, "shape"):
        coo = A.tocoo()
        val = torch.from_numpy(coo.data)
        row = torch.from_numpy(coo.row).to(torch.long)
        col = torch.from_numpy(coo.col).to(torch.long)
        if device is not None:
            val = val.to(device); row = row.to(device); col = col.to(device)
        if dtype is not None:
            val = val.to(dtype)
        return val, row, col, (int(A.shape[0]), int(A.shape[1]))

    if isinstance(A, Tensor) and A.dim() == 2:
        mask = A != 0
        idx = mask.nonzero(as_tuple=False)
        row, col = idx[:, 0].contiguous(), idx[:, 1].contiguous()
        val = A[row, col]
        return val, row, col, (int(A.shape[0]), int(A.shape[1]))

    if callable(A):
        if shape is None:
            raise ValueError(
                "Matrix-free callable requires the ``shape`` keyword "
                "argument so it can be probed column-by-column."
            )
        m, n = shape
        if device is None or dtype is None:
            raise ValueError(
                "Matrix-free callable requires both ``device`` and "
                "``dtype`` to materialise its columns."
            )
        cols = []
        for j in range(n):
            e = torch.zeros(n, device=device, dtype=dtype)
            e[j] = 1
            cols.append(A(e))
        dense = torch.stack(cols, dim=1)
        return _coerce_to_coo(dense, shape=shape)

    raise TypeError(
        f"Unsupported matrix argument {type(A).__name__}; expected "
        f"SparseTensor, 4-tuple, scipy.sparse, 2-D torch.Tensor, or callable."
    )


# ====================================================================== #
# Public solve()
# ====================================================================== #
BackendName = Literal["auto", "scipy", "pytorch", "cudss"]
MethodName = Literal["auto", "lu", "cholesky", "ldlt", "umfpack",
                     "cg", "cgs", "bicgstab", "gmres"]


def solve(
    A: MatrixLike,
    b: Tensor,
    *,
    shape: Optional[Tuple[int, int]] = None,
    method: Any = _UNSET,
    backend: Any = _UNSET,
    preconditioner: Any = _UNSET,
    atol: Any = _UNSET,
    rtol: Any = _UNSET,
    maxiter: Any = _UNSET,
    x0: Any = _UNSET,
    matrix_type: Any = _UNSET,
    mixed_precision: Any = _UNSET,
    return_info: Any = _UNSET,
    verbose: Any = _UNSET,
    restart: Any = _UNSET,
    cudss_options: Any = _UNSET,
    check_residual: Any = _UNSET,
    on_failure: Any = _UNSET,
    adjoint_rtol: Any = _UNSET,
) -> Union[Tensor, Tuple[Tensor, SolveInfo]]:
    """Solve ``A x = b`` with autograd support; the user-facing entry point.

    Parameters
    ----------
    A : SparseTensor, (val, row, col, shape) tuple, scipy.sparse, dense
        ``torch.Tensor``, or callable ``x -> A @ x``
        Matrix in any of the supported formats. Matrix-free callables
        require the ``shape`` keyword.
    b : torch.Tensor
        Right-hand side, shape ``[n]`` or ``[n, k]`` for multiple RHS.
    method : str, default ``"auto"``
        Solver method. ``"auto"`` picks based on backend + matrix
        properties. Direct: ``"lu" / "cholesky" / "ldlt" / "umfpack"``.
        Iterative: ``"cg" / "cgs" / "bicgstab" / "gmres"``.
    backend : str, default ``"auto"``
        Backend to dispatch to. ``"auto"`` picks based on device and
        availability.
    preconditioner : str | PreconditionerConfig | callable | None, default ``None``
        Preconditioner for iterative solvers. Pass a string for the
        default config of a kind (``"jacobi"``); pass a
        :class:`PreconditionerConfig` for non-default options. ``None``
        means no preconditioning. A callable ``r -> z`` is a linear map
        ``z = M r`` on vectors of ``b``'s dtype and device (shape ``[n]``;
        the columns of a ``[n, K]`` right-hand side are solved one after
        another), for the PyTorch backend's ``"cg"`` and ``"minres"``
        (``M`` symmetric -- Hermitian -- positive definite; the symmetry is
        not checked, and a map that is not symmetric can keep them from
        converging) and ``"bicgstab"`` and ``"gmres"`` (any nonsingular
        ``M``, applied as a right preconditioner); ``backend="auto"`` then
        means ``"pytorch"`` and ``method="auto"`` BiCGStab, so pass
        ``method="cg"`` for a symmetric positive definite matrix. The map is
        applied without a graph: it is not differentiated through, and the
        gradients with respect to ``b`` and the matrix values come from the
        adjoint method as for any other solve. The backward pass applies the
        same map to ``A^H lambda = dL/dx`` (exact for CG and MINRES; for
        BiCGStab and GMRES the map is not conjugate-transposed, which can
        slow the adjoint solve down or make it stall: it has the same
        solution only if it converges, as ``SolveInfo.adjoint_converged``
        tells, and one that does not converge warns). CG stops, with a
        warning and ``SolveInfo.breakdown``, when ``r^H z <= 0`` or
        ``p^H A p <= 0`` shows that the map or ``A`` is not positive
        definite, MINRES when ``r^H z = 0`` for ``r != 0``.
    atol, rtol : float
        Absolute / relative tolerances for iterative methods (default
        ``atol = 1e-10``). The PyTorch backend stops at
        ``||r||_2 < max(atol, rtol * ||b||_2)`` with ``rtol = 1e-10`` unless
        given; its adjoint solve of the backward pass uses them for
        ``dL/dx`` scaled to norm 1, so it stops at ``max(atol, rtol)``
        relative to ``||dL/dx||``. The other single-process backends do not
        use ``rtol`` (``converged`` of a direct solve is
        ``residual < max(atol, rtol * ||b||_2)`` with ``rtol = 1e-6`` unless
        given); a distributed solve uses ``rtol = 1e-6`` unless given.
    adjoint_rtol : float, optional
        Relative tolerance of the PyTorch backend's adjoint solve instead of
        ``max(atol, rtol)``: it stops at ``||r||_2 < adjoint_rtol *
        ||dL/dx||_2``, whatever ``atol`` (whose units are those of ``b``).
        For example ``adjoint_rtol=rtol`` gives the gradients the relative
        accuracy of a forward solve that stops on ``rtol``, also when an
        ``atol > rtol`` serves the forward solve. Other backends ignore it.
    maxiter : int
        Max iterations for iterative methods.
    x0 : torch.Tensor, optional
        Initial guess for the PyTorch backend's iterative methods (shape of
        ``b``); other backends ignore it.
    matrix_type : str, optional
        Hint for cuDSS / direct solvers: ``"general"``, ``"symmetric"``,
        ``"spd"``, ``"hermitian"``, ``"hpd"``, or ``"auto"`` to detect.
        Default: not given (treated as ``"general"``).
    mixed_precision : bool
        Run iterative solver in lower precision then refine.
    return_info : bool, default ``False``
        If ``True``, return ``(x, SolveInfo)`` instead of just ``x``.
    verbose : bool
        Print backend / method dispatch diagnostics.
    cudss_options : CudssOptions, optional
        Named cuDSS settings (iterative refinement, pivoting, reordering, host
        threads); other backends ignore them.
    check_residual : float, optional
        Check ``max_j ||b_j - A x_j||_inf / ||b_j||_inf <= check_residual``
        after the solve (default ``None``: no check; an explicit ``None``
        overrides an enclosing :class:`SolverConfig`). Not supported for a
        distributed :class:`~torch_sla.DSparseTensor` (``NotImplementedError``).
    on_failure : str, default ``"raise"``
        ``"raise"``, ``"warn"`` or ``"fallback"`` (cuDSS: solve again with
        SciPy's SuperLU), see :func:`torch_sla.spsolve`.

    Returns
    -------
    torch.Tensor or (torch.Tensor, SolveInfo)
        Solution, plus diagnostic info if ``return_info=True`` (the backend and
        method that produced it, the iteration count and convergence of an
        iterative solve and, once a backward pass has run, of its adjoint
        solve, ``fallback``, ``relative_residual``, ``npivots``).

    Notes
    -----
    The gradients of ``backend="pytorch"`` (every method, with or without a
    preconditioner), ``backend="pyamg"`` and ``backend="pardiso"`` can be
    differentiated again (``create_graph=True``, Hessian-vector products):
    their backward pass solves the adjoint system with a differentiable solve.
    :meth:`SparseTensor.factorize` + ``.solve()`` also supports second
    derivatives on all of its backends (``scipy``, ``cudss``, ``pardiso``).
    The ``scipy``, ``cudss``, ``amgx`` and ``strumpack`` backends of ``solve``
    solve the adjoint system outside the autograd graph, so differentiating
    their gradients a second time raises ``RuntimeError``.

    Examples
    --------
    >>> from torch_sla import solve, PreconditionerConfig, SparseTensor
    >>> A = SparseTensor(val, row, col, (n, n))
    >>> x = solve(A, b)                                       # one-liner
    >>> x = solve(A, b, method="cg", preconditioner="jacobi") # iterative
    >>> x, info = solve(A, b, return_info=True)               # diagnostics
    >>> info.iter_count, info.residual, info.converged
    >>> M = lambda r: r / d                                   # any SPD map r -> z
    >>> x, info = solve(A, b, method="cg", preconditioner=M, rtol=1e-8, return_info=True)
    >>> x.sum().backward()                                    # adjoint CG, same M
    >>> info.adjoint_iter_count, info.adjoint_converged
    """
    # Resolve unset kwargs from the active SolverConfig scope, then fall
    # back to hard-coded defaults. Explicit user kwargs always win.
    _defaults = _active_defaults()
    def _pick(name, hardcoded):
        v = locals_dict[name]
        if v is not _UNSET:
            return v
        return _defaults.get(name, hardcoded)
    locals_dict = {
        "method": method, "backend": backend, "preconditioner": preconditioner,
        "atol": atol, "rtol": rtol, "maxiter": maxiter, "x0": x0,
        "matrix_type": matrix_type, "mixed_precision": mixed_precision,
        "return_info": return_info, "verbose": verbose,
        "restart": restart,
        "cudss_options": cudss_options, "check_residual": check_residual,
        "on_failure": on_failure, "adjoint_rtol": adjoint_rtol,
    }
    cudss_options  = _pick("cudss_options", None)
    check_residual = _pick("check_residual", None)
    on_failure     = _pick("on_failure", "raise")
    method         = _pick("method", "auto")
    backend        = _pick("backend", "auto")
    preconditioner = _pick("preconditioner", None)
    atol           = _pick("atol", 1e-10)
    rtol           = _pick("rtol", None)      # None: the backend's default (PyTorch: 1e-10)
    maxiter        = _pick("maxiter", 10_000)
    x0             = _pick("x0", None)
    matrix_type    = _pick("matrix_type", None)
    mixed_precision = _pick("mixed_precision", False)
    return_info    = _pick("return_info", False)
    verbose        = _pick("verbose", False)
    restart        = _pick("restart", 30)
    adjoint_rtol   = _pick("adjoint_rtol", None)

    # The accuracy controls are checked before any coercion or dispatch.
    from .accuracy import check_arguments
    from .backends.cudss_options import check_options
    check_options(cudss_options)
    check_residual, on_failure = check_arguments(check_residual, on_failure)

    # Distributed dispatch: when ``A`` is a :class:`DSparseTensor` with a
    # real ``DSparseSpec`` (built via ``from_local`` / ``partition`` on a
    # multi-rank job), route to its in-class Shard(0) Krylov path. The
    # method / preconditioner / atol / rtol / maxiter resolved above are
    # forwarded so :class:`SolverConfig` scope keeps working uniformly.
    try:
        from .distributed import DSparseTensor as _DSparseTensor
        _has_dsparse = True
    except ImportError:
        _has_dsparse = False
    if _has_dsparse and isinstance(A, _DSparseTensor) and A.spec is not None:
        if check_residual is not None:
            raise NotImplementedError(
                "check_residual is not supported for a distributed DSparseTensor yet; "
                "check the result yourself or pass check_residual=None")
        shard_method = "cg" if method == "auto" else method
        x_dt = A.solve_distributed_shard(
            b,
            method=shard_method,
            preconditioner=preconditioner,
            atol=atol, rtol=1e-6 if rtol is None else rtol, maxiter=maxiter,
            restart=restart,
            verbose=verbose,
        )
        if not return_info:
            return x_dt
        info = SolveInfo(
            iter_count=0,
            residual=float("nan"),
            converged=True,
            method=shard_method,
            backend="dsparse-shard",
        )
        return x_dt, info

    val, row, col, sh = _coerce_to_coo(
        A, shape=shape, device=b.device, dtype=b.dtype
    )

    pc = preconditioner
    if pc is None:
        pc_arg = "none"
    elif isinstance(pc, str):
        pc_arg = pc
    elif isinstance(pc, PreconditionerConfig):
        # The AMG fields reach the AMG preconditioner of the PyTorch backend
        # (PreconditionerConfig.amg_options); the other fields are not used
        # yet, the other kinds run with their defaults.
        pc_arg = pc if pc.kind == "amg" else pc.kind
    elif callable(pc):
        pc_arg = pc                     # a map r -> z (PyTorch backend, see spsolve)
    else:
        raise TypeError(
            f"preconditioner must be str | PreconditionerConfig | callable | None, "
            f"got {type(pc).__name__}"
        )

    # Delegate to the existing dispatcher (which handles all backends + autograd).
    from .linear_solve import spsolve
    report = _Report() if return_info else None    # NPIVOTS is read only when it is reported
    x = spsolve(
        val, row, col, sh, b,
        backend=backend, method=method,
        atol=atol, maxiter=maxiter,
        matrix_type=matrix_type,
        preconditioner=pc_arg,
        mixed_precision=mixed_precision,
        verbose=verbose,
        cudss_options=cudss_options,
        check_residual=check_residual,
        on_failure=on_failure,
        info=report,
        rtol=rtol,
        x0=x0,
        adjoint_rtol=adjoint_rtol,
    )

    if not return_info:
        return x

    residual = float("nan")
    try:
        from .sparse_tensor import SparseTensor as _ST
        with torch.no_grad():
            r = b - (_ST(val, row, col, sh) @ x)
            residual = float(r.norm().item())
    except Exception:
        pass
    if "converged" in report:           # an iterative backend's loop said
        converged = bool(report["converged"])
    else:
        tolerance = max(atol, (1e-6 if rtol is None else rtol) * float(b.norm().item()))
        converged = residual == residual and residual < tolerance
    info = SolveInfo(
        iter_count=int(report.get("iter_count", 0)),
        residual=residual,
        converged=converged,
        method=report.get("method", method),
        backend=report.get("backend", backend),
        fallback=bool(report.get("fallback", False)),
        relative_residual=report.get("relative_residual", float("nan")),
        npivots=report.get("npivots"),
        breakdown=report.get("breakdown"),
        residual_norms=report.get("residual_norms"),
    )
    for key in _ADJOINT_FIELDS:         # a backward pass may already have run (not usually)
        setattr(info, key, report.get(key))
    report.target = info                # later backward passes fill in the adjoint fields
    return x, info
