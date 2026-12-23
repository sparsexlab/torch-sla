"""Algebraic multigrid as a preconditioner object: :func:`torch_sla.amg`.

``M = torch_sla.amg(A)`` sets up an algebraic multigrid (AMG) hierarchy of the
sparse matrix ``A`` once and returns an :class:`AMGPreconditioner`; ``z = M(r)``
applies one V-cycle to a vector or a block of vectors, on the device and in the
dtype of ``A``. With the default options of both backends the cycle is a fixed
linear map, symmetric positive definite for every symmetric positive definite
``A``: a preconditioner for conjugate gradients that can be applied any number
of times, by any Krylov solver, and released when it is no longer needed.

Two backends set up the hierarchy:

* ``"pyamg"``: PyAMG (Bell, Olson and Schroder, *PyAMG: Algebraic multigrid
  solvers in Python*, JOSS 7(72), 4142, 2022) builds the levels on the CPU --
  classical Ruge-Stueben coarsening or smoothed aggregation -- and torch-sla's
  V-cycle (:class:`~torch_sla.backends.pyamg_backend.PyAMGHierarchy`) runs with
  ``torch.sparse`` on the device of ``A``.
* ``"amgx"``: NVIDIA AmgX (Naumov et al., *AmgX: A library for GPU accelerated
  algebraic multigrid and preconditioned iterative methods*, SIAM J. Sci.
  Comput. 37(5), S602-S626, 2015) sets up and runs the cycle on the GPU,
  through the optional package ``torch-amgx``.

Systems of PDEs (linear elasticity, vector Laplacians, ...) take
``block_size`` -- the unknowns of a node numbered together, node by node --
and a ``near_null_space``, e.g. the rigid-body modes of elasticity: PyAMG's
smoothed aggregation (Vanek, Mandel and Brezina, *Algebraic multigrid by
smoothed aggregation for second and fourth order elliptic problems*,
Computing 56, 1996) then aggregates whole nodes and interpolates the
near-null space exactly.
"""
from __future__ import annotations

import json
import numbers
import time
import types
from collections.abc import Mapping
from typing import Any, Dict, Tuple

import torch
from torch import Tensor

__all__ = ["amg", "AMGPreconditioner", "AMGX_CONFIG"]


#: The AmgX configuration of ``amg(A, backend="amgx")``: the ``"solver"`` block
#: of an AmgX configuration (``config_version`` 2). One V-cycle of classical AMG
#: with PMIS coarsening (De Sterck, Yang and Heys, SIAM J. Matrix Anal. Appl.
#: 27(4), 2006), distance-two interpolation (De Sterck, Falgout, Nolting and
#: Yang, Numer. Linear Algebra Appl. 15, 2008), one l1-Jacobi sweep before and
#: one after the coarse-grid correction and a dense LU factorization of the
#: coarsest level: a symmetric positive definite cycle for every symmetric
#: positive definite matrix. ``max_iters`` 1 with ``tolerance`` 0 makes every
#: application exactly one cycle from a zero initial guess, a fixed linear map
#: (a residual-based stopping test would make it depend on the right-hand side).
#: The residual is monitored although it never stops the cycle: torch-amgx
#: reads the residual history after each solve, and without one AmgX reports an
#: error, prints its stack trace and spends more time than the monitoring does.
#: Read-only; pass changes as ``amg(A, backend="amgx", config={...})``.
AMGX_CONFIG = types.MappingProxyType({
    "scope": "main", "solver": "AMG", "algorithm": "CLASSICAL", "selector": "PMIS",
    "interpolator": "D2", "cycle": "V", "presweeps": 1, "postsweeps": 1,
    "smoother": types.MappingProxyType({"scope": "smoother", "solver": "JACOBI_L1"}),
    "max_levels": 50, "min_coarse_rows": 32, "coarse_solver": "DENSE_LU_SOLVER",
    "max_iters": 1, "tolerance": 0.0, "convergence": "ABSOLUTE", "norm": "L2",
    "monitor_residual": 1, "store_res_history": 1, "print_solve_stats": 0,
})

_BACKENDS = ("auto", "pyamg", "amgx")
_PYAMG_METHODS = ("ruge_stuben", "smoothed_aggregation")
# PyAMG options that configure PyAMG's own cycle, which is not used here.
_PYAMG_CYCLE_OPTIONS = ("presmoother", "postsmoother", "coarse_solver", "keep")
# torch-amgx uploads every matrix and vector with AmgX's block size 1.
_AMGX_NO_BLOCKS = (
    "the amgx backend has no block systems: torch-amgx uploads every matrix and vector "
    "with AmgX block size 1 (block_dimx = block_dimy = 1 in AMGX_matrix_upload_all, "
    "block_dim = 1 in AMGX_vector_upload), and AmgX takes no near-null space; use "
    "backend='pyamg' (smoothed aggregation with block_size and near_null_space)")
_AMGX_DTYPES = (torch.float32, torch.float64)
_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)


def amg(A, *, backend: str = "auto", **options) -> "AMGPreconditioner":
    r"""Set up algebraic multigrid for ``A``; return the preconditioner ``r -> z``.

    The hierarchy is built once, here. The returned
    :class:`AMGPreconditioner` applies one V-cycle per call, on the device and
    in the dtype of ``A``, to a vector ``[n]`` or a block of vectors ``[n, k]``;
    pass it to any Krylov solver as the preconditioner, apply it as often as
    needed, and release it with :meth:`AMGPreconditioner.free` (or a ``with``
    block, or by dropping the last reference).

    .. code-block:: python

        M = torch_sla.amg(A)                    # set up once
        z = M(r)                                # one V-cycle, z ~ A^{-1} r
        M = torch_sla.amg(A, backend="pyamg", method="smoothed_aggregation", sweeps=2)
        M = torch_sla.amg(A_cuda, backend="amgx", config={"presweeps": 2, "postsweeps": 2})
        with torch_sla.amg(A) as M:             # freed when the block is left
            ...
        # 3-D linear elasticity, unknowns (u_x, u_y, u_z) node by node, and
        # its six rigid-body modes B [n, 6]: smoothed aggregation of whole nodes
        M = torch_sla.amg(K, block_size=3, near_null_space=B)

    Parameters
    ----------
    A : SparseTensor, tuple, scipy.sparse matrix or torch.Tensor
        A square, non-batched matrix: a :class:`~torch_sla.SparseTensor`, a
        ``(val, row, col, shape)`` tuple, a SciPy sparse matrix, or a torch
        sparse (COO, CSR) or dense tensor, of dtype float32, float64,
        complex64 or complex128. The cycle is symmetric positive definite
        when ``A`` is. Complex matrices take ``method="smoothed_aggregation"``
        (see :class:`~torch_sla.backends.pyamg_backend.PyAMGHierarchy`).
    backend : {"auto", "pyamg", "amgx"}
        ``"auto"`` (default): ``"amgx"`` when ``A`` is on a CUDA device, of
        dtype float32 or float64, and torch-amgx is installed, unless
        ``block_size`` or ``near_null_space`` is given; ``"pyamg"``
        otherwise.
    **options
        For ``backend="pyamg"``:

        method : {"ruge_stuben", "smoothed_aggregation"}
            PyAMG's coarsening. Default ``"ruge_stuben"`` (classical AMG),
            ``"smoothed_aggregation"`` when ``block_size`` or
            ``near_null_space`` is given.
        strength : float or PyAMG strength option
            Threshold of the classical (Ruge-Stueben) or symmetric (smoothed
            aggregation) strength of connection; default PyAMG's, 0.25 for
            ``"ruge_stuben"`` and 0 for ``"smoothed_aggregation"``. Anything
            else (a tuple such as ``("evolution", {...})``) goes to PyAMG as
            is.
        max_levels, max_coarse : int
            At most ``max_levels`` levels (default 10), coarsened until at
            most ``max_coarse`` rows are left (default 64).
        smoother : {"l1_jacobi", "jacobi"}
            ``"l1_jacobi"`` (default) is convergent for every symmetric
            positive definite matrix without an eigenvalue estimate;
            ``"jacobi"`` is point Jacobi, the smoother of torch-sla 0.4.2 and
            earlier (see :class:`~torch_sla.backends.pyamg_backend.PyAMGHierarchy`).
        omega : float
            The smoother's weight. Default 4/3 for ``"l1_jacobi"`` (any value
            in ``(0, 2)`` keeps it convergent), 2/3 for ``"jacobi"``.
        sweeps : int
            Smoothing sweeps before and after the coarse-grid correction on
            every level, default 1 (equal numbers keep the cycle symmetric).
        block_size : int
            For a system of PDEs with ``block_size`` unknowns per node,
            numbered node by node (``u_x, u_y, u_z`` of node 0, then of node
            1, ...): smoothed aggregation coarsens the nodes, not the single
            unknowns (PyAMG's BSR form). ``n`` must be a multiple of it.
            Default 1. A matrix numbered component by component is taken
            too, but gives a poor hierarchy: permute it first.
        near_null_space : tensor or array of shape [n, m], optional
            The vectors that ``A`` (nearly) annihilates away from Dirichlet
            boundaries, which the coarse levels must represent: for linear
            elasticity the rigid-body modes (``m = 6`` in 3-D, 3 in 2-D).
            Smoothed aggregation interpolates them exactly on every
            aggregate. Default: the constant vector of every unknown of a
            node (``m = block_size``). PyAMG calls it ``B``. Complex vectors
            need a complex matrix.
        seed : int or None
            The seed of NumPy's global random state during PyAMG's setup,
            which is restored after. Smoothed aggregation (its spectral
            radius estimates) and the PMIS and CLJP splittings draw from that
            state; with the default 0 the same matrix and options give the
            same hierarchy, whatever the caller's random state. ``None``
            draws from the caller's random sequence instead.

        Other options go to PyAMG's ``ruge_stuben_solver`` or
        ``smoothed_aggregation_solver`` (``CF``, ``interpolation``, ``B``,
        ``aggregate``, ...). PyAMG's ``presmoother``, ``postsmoother``,
        ``coarse_solver`` and ``keep`` configure PyAMG's own cycle, which is
        not used: they raise ``ValueError``.

        For ``backend="amgx"``:

        config : dict or str, optional
            A dict without ``"config_version"`` updates the entries of the
            solver block :data:`~torch_sla.multigrid.AMGX_CONFIG`, e.g.
            ``{"presweeps": 2, "postsweeps": 2}`` or ``{"selector": "HMIS"}``
            (a ``"smoother"`` entry replaces the smoother block). A dict with
            ``"config_version"``, or a string (JSON, or AmgX's
            ``"config_version=2, ..."`` form), is a complete AmgX configuration
            and is used as it is. Keep the cycle symmetric -- a symmetric
            smoother, as many sweeps before as after, one iteration -- for
            conjugate gradients.

        AmgX has no systems options here: ``block_size`` > 1 and
        ``near_null_space`` raise ``NotImplementedError`` (torch-amgx
        uploads every matrix with AmgX block size 1).

    Returns
    -------
    AMGPreconditioner

    Raises
    ------
    ValueError
        ``A`` not square, empty or batched; an unknown ``backend``,
        ``method`` or ``smoother``; a weight that is not positive, a number
        of sweeps that is not a positive integer, a ``seed`` that is not
        ``None`` or an integer in ``[0, 2**32)``; ``block_size`` or
        ``near_null_space`` with ``method="ruge_stuben"``, a ``block_size``
        that does not divide ``n``, a ``near_null_space`` that is not a
        finite ``[n, m]`` array; ``backend="amgx"`` for a matrix that is not
        on a CUDA device; a configuration string without ``config_version``.
    TypeError
        An option that the chosen backend does not take; ``A`` or a
        ``config`` of an unsupported type; a dtype other than float32,
        float64, complex64 and complex128, or for ``backend="amgx"`` other
        than float32 and float64; a complex matrix with
        ``method="ruge_stuben"``; a complex ``near_null_space`` for a real
        matrix.
    NotImplementedError
        ``block_size`` > 1 or ``near_null_space`` with ``backend="amgx"``.
    ImportError
        The chosen backend's package (PyAMG, torch-amgx) is not installed.

    Notes
    -----
    The setup copies the matrix (PyAMG: to the CPU for the coarsening, then
    the levels to the device of ``A``; AmgX: into AmgX), so later changes of
    the values of ``A`` do not reach the preconditioner: set up a new one. The
    object is not kept in :data:`~torch_sla.SOLVER_CACHE`.

    A V-cycle is applied without autograd: the result does not require grad
    (a preconditioner changes the iterates, not the solution a Krylov solver
    converges to).
    """
    return AMGPreconditioner(A, backend=backend, **options)


class AMGPreconditioner:
    r"""One V-cycle of algebraic multigrid, set up once: ``z = M(r)``.

    Created by :func:`torch_sla.amg` (``AMGPreconditioner(A, backend=...,
    **options)`` takes the same arguments). Every call applies the same fixed
    linear map ``B`` -- one V-cycle from a zero initial guess -- to ``r``, a
    vector ``[n]`` or a block ``[n, k]`` (one cycle per column), moved to the
    device and dtype of ``A`` first; the result is on that device, in that
    dtype, and does not require grad.

    With the default options ``B`` is symmetric positive definite for every
    symmetric positive definite ``A``: the cycle restricts with the transpose
    of the interpolation, smooths with l1-Jacobi -- convergent for every such
    matrix (Baker, Falgout, Kolev and Yang, SIAM J. Sci. Comput. 33, 2011) --
    as often after the coarse-grid correction as before, and solves the
    coarsest level exactly (Xu and Zikatanov, *Algebraic multigrid methods*,
    Acta Numerica 26, 2017). On the CPU two applications to the same vector
    give the same bits with the PyAMG backend; on CUDA they agree to round-off
    (cuSPARSE's sparse products are not bitwise reproducible).

    Attributes
    ----------
    backend : str
        ``"pyamg"`` or ``"amgx"``.
    shape : tuple of int
        ``(n, n)``.
    dtype : torch.dtype
        The dtype of ``A`` and of every result.
    device : torch.device
        The device of ``A``, where the cycle runs.
    options : Mapping
        The options of the setup, defaults included (PyAMG: ``method``,
        ``strength``, ``max_levels``, ``max_coarse``, ``smoother``, ``omega``
        (the weight in use), ``sweeps``, ``seed``, ``block_size``,
        ``near_null_space`` (the number of its vectors, ``None`` for PyAMG's
        default) and any PyAMG option given; AmgX: ``config``, the
        configuration string).
    setup_time : float
        Seconds the setup took.
    freed : bool
        The hierarchy was released; calling the object raises.

    Notes
    -----
    **Lifetime.** :meth:`free` releases the hierarchy now (idempotent);
    leaving a ``with`` block calls it; otherwise it is released with the
    object. With the PyAMG backend the levels are ``torch`` tensors on the
    device of ``A``, and all their memory returns to PyTorch's caching
    allocator (``torch.cuda.empty_cache()`` hands it back to the device).
    With AmgX, ``free()`` destroys the AmgX solver and matrix, but AmgX
    keeps most of their device memory in its own pool, which later AmgX
    setups in the process reuse; it is returned to the device only when AmgX
    is finalized at exit. The setup's assembly of the matrix in CSR form
    goes through PyTorch and leaves blocks in its cache
    (``benchmarks/solvers/benchmark_amg_preconditioner.py --memory``
    measures all of this).

    **Copies.** The object owns a set-up hierarchy -- sparse tensors on its
    device, or an AmgX solver -- and cannot be pickled, copied or
    deep-copied: those raise ``TypeError``. Pass the object itself around,
    or set up another one, ``torch_sla.amg(A, backend=M.backend,
    **M.options)``.
    """

    def __init__(self, A, *, backend: str = "auto", **options):
        if backend not in _BACKENDS:
            raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")
        val, row, col, shape = _coo(A)
        self.shape: Tuple[int, int] = shape
        self.dtype: torch.dtype = val.dtype
        self.device: torch.device = val.device
        self.backend: str = (_resolve_backend(backend, val, options) if backend == "auto"
                             else backend)
        self._impl: Any = None
        self._summary: Dict[str, Any] = {}

        start = time.perf_counter()
        if self.backend == "pyamg":
            self._impl, resolved = _setup_pyamg(val, row, col, shape, backend, options)
            self._summary = _pyamg_summary(self._impl)
        else:
            self._impl, resolved = _setup_amgx(val, row, col, shape, backend, options)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.setup_time: float = time.perf_counter() - start
        self.options = types.MappingProxyType(resolved)

    # ------------------------------------------------------------------ #
    # The cycle
    # ------------------------------------------------------------------ #
    def __call__(self, r: Tensor) -> Tensor:
        """One V-cycle applied to ``r`` (``[n]`` or ``[n, k]``): ``B r``."""
        impl = self._impl
        if impl is None:
            raise RuntimeError("this AMGPreconditioner was freed")
        if not isinstance(r, Tensor):
            raise TypeError(f"expected a torch.Tensor, got {type(r).__name__}")
        n = self.shape[0]
        if r.dim() not in (1, 2) or r.shape[0] != n:
            raise ValueError(f"expected a vector [{n}] or a block [{n}, k], "
                             f"got shape {tuple(r.shape)}")
        if r.is_complex() and not self.dtype.is_complex:
            raise TypeError(
                f"AMGPreconditioner (backend={self.backend!r}, dtype={self.dtype}) "
                f"cannot be applied to a complex input (dtype={r.dtype}): "
                "the imaginary part would be dropped; build a complex hierarchy "
                "with backend='pyamg' and method='smoothed_aggregation', or "
                "apply to the real and imaginary parts separately."
            )
        with torch.no_grad():
            r = r.to(device=self.device, dtype=self.dtype)
            if r.numel() == 0:
                return torch.zeros_like(r)
            if self.backend == "pyamg":
                return impl._v_cycle(r)
            if r.dim() == 1:
                return impl.solve(r.contiguous())
            return torch.stack([impl.solve(r[:, j].contiguous()) for j in range(r.shape[1])],
                               dim=1)

    # ------------------------------------------------------------------ #
    # Lifetime and diagnostics
    # ------------------------------------------------------------------ #
    @property
    def freed(self) -> bool:
        return self._impl is None

    def free(self) -> None:
        """Release the hierarchy now (idempotent); calling the object raises after."""
        self._impl = None

    def __enter__(self) -> "AMGPreconditioner":
        return self

    def __exit__(self, *exc) -> None:
        self.free()

    def __reduce_ex__(self, protocol):
        raise TypeError("an AMGPreconditioner owns a set-up hierarchy and cannot be pickled "
                        "or copied; set up another one with "
                        "torch_sla.amg(A, backend=M.backend, **M.options)")

    def info(self) -> Dict[str, Any]:
        """Facts of the setup, available after :meth:`free` too.

        ``backend``, ``shape``, ``dtype``, ``device``, ``setup_time``,
        ``freed`` and ``options``; with the PyAMG backend also ``levels`` (the
        number of rows of every level, finest first), ``nnz`` (the stored
        entries of every level), ``operator_complexity`` (the sum of ``nnz``
        over that of the finest level), ``grid_complexity`` (the same for the
        rows) and ``coarse_solver`` (``"dense inverse"`` or
        ``"sparse LU"``).
        """
        out: Dict[str, Any] = {
            "backend": self.backend, "shape": self.shape, "dtype": self.dtype,
            "device": self.device, "setup_time": self.setup_time, "freed": self.freed,
            "options": dict(self.options),
        }
        out.update(self._summary)
        return out

    def __repr__(self) -> str:
        parts = [f"backend={self.backend!r}", f"shape={self.shape}", f"dtype={self.dtype}",
                 f"device={self.device}"]
        if "levels" in self._summary:
            parts.append(f"levels={self._summary['levels']}")
        if self.freed:
            parts.append("freed")
        return f"AMGPreconditioner({', '.join(parts)})"


# ====================================================================== #
# Setup helpers
# ====================================================================== #
def _coo(A) -> Tuple[Tensor, Tensor, Tensor, Tuple[int, int]]:
    """``(val, row, col, shape)`` of a matrix argument, ``val`` detached."""
    if isinstance(A, Tensor) and A.layout != torch.strided:
        C = A.detach().to_sparse_coo().coalesce()
        if C.sparse_dim() != 2 or C.dense_dim() != 0:
            raise ValueError(f"expected a sparse matrix, got a sparse tensor of shape "
                             f"{tuple(A.shape)}")
        val, (row, col), shape = C.values(), C.indices(), tuple(C.shape)
    else:
        if callable(A) and not isinstance(A, Tensor) and not hasattr(A, "row_indices") \
                and not hasattr(A, "tocoo"):
            raise TypeError("algebraic multigrid needs the entries of the matrix, "
                            "not a matrix-free operator")
        from .solve import _coerce_to_coo
        if isinstance(A, Tensor) and A.dim() != 2:
            raise ValueError(f"expected a matrix, got a tensor of shape {tuple(A.shape)}")
        val, row, col, shape = _coerce_to_coo(A)
    if val.dim() != 1:
        raise ValueError("a batched matrix is not supported: set up one preconditioner "
                         "per matrix")
    shape = (int(shape[0]), int(shape[1]))
    if shape[0] != shape[1]:
        raise ValueError(f"algebraic multigrid needs a square matrix, got shape {shape}")
    if shape[0] == 0:
        raise ValueError("algebraic multigrid needs a non-empty matrix")
    if val.dtype not in _DTYPES:
        raise TypeError(f"algebraic multigrid takes float32, float64, complex64 and "
                        f"complex128 matrices, got {val.dtype}")
    return val.detach(), row.to(val.device), col.to(val.device), shape


def _systems(options) -> bool:
    """Whether the options ask for systems AMG (which only PyAMG provides)."""
    return (options.get("block_size", 1) not in (None, 1)
            or options.get("near_null_space") is not None or options.get("B") is not None)


def _resolve_backend(backend: str, val: Tensor, options=None) -> str:
    if options and _systems(options):
        return "pyamg"
    if val.is_cuda and val.dtype in _AMGX_DTYPES:
        from .backends.amgx_backend import is_amgx_available
        if is_amgx_available():
            return "amgx"
    return "pyamg"


def _unexpected(backend: str, chosen: str, names, takes: str) -> TypeError:
    names = ", ".join(sorted(names))
    hint = (f" (backend='auto' chose {chosen!r}; pass backend= explicitly with "
            f"backend-specific options)" if backend == "auto" else "")
    return TypeError(f"the {chosen} backend does not take {names}; it takes {takes}{hint}")


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _setup_pyamg(val, row, col, shape, backend, options):
    from .backends.pyamg_backend import SMOOTHERS, PyAMGHierarchy, _check_seed, _check_smoother
    options = dict(options)
    if "config" in options:
        raise _unexpected(backend, "pyamg", ["config"],
                          "method, strength, max_levels, max_coarse, smoother, omega, "
                          "sweeps, seed, block_size, near_null_space and PyAMG's options")
    own = [name for name in _PYAMG_CYCLE_OPTIONS if name in options]
    if own:
        raise ValueError(f"PyAMG's options {', '.join(own)} configure PyAMG's own cycle, which "
                         "is not used; the V-cycle's options are smoother, omega and sweeps")
    if "B" in options:  # PyAMG's name of the near-null space
        if options.get("near_null_space") is not None:
            raise TypeError("pass the near-null space once: near_null_space or PyAMG's B")
        options["near_null_space"] = options.pop("B")
    systems = _systems(options)
    method = options.pop("method", "smoothed_aggregation" if systems else "ruge_stuben")
    if method not in _PYAMG_METHODS:
        raise ValueError(f"method must be one of {_PYAMG_METHODS}, got {method!r}")
    block_size = options.pop("block_size", 1)
    block_size = 1 if block_size is None else _positive_int("block_size", block_size)
    near_null_space = options.pop("near_null_space", None)
    if systems and method != "smoothed_aggregation":
        raise ValueError("block_size and near_null_space are options of smoothed aggregation "
                         "(method='smoothed_aggregation'); PyAMG's classical AMG has no "
                         "systems version")
    if shape[0] % block_size:
        raise ValueError(f"block_size {block_size} does not divide the size {shape[0]} of "
                         f"the matrix")
    if near_null_space is not None:
        options["B"] = _near_null_space(near_null_space, shape[0], complex_matrix=val.is_complex())
    strength = options.pop("strength", None)
    if strength is None:
        strength = 0.25 if method == "ruge_stuben" else 0.0
    if isinstance(strength, numbers.Real) and not isinstance(strength, bool) \
            and not (0 <= strength < float("inf")):
        raise ValueError(f"strength must be a non-negative number or a PyAMG strength "
                         f"option, got {strength!r}")
    max_levels = _positive_int("max_levels", options.pop("max_levels", 10))
    max_coarse = _positive_int("max_coarse", options.pop("max_coarse", 64))
    smoother = options.pop("smoother", "l1_jacobi")
    omega = options.pop("omega", None)
    sweeps = _positive_int("sweeps", options.pop("sweeps", 1))
    seed = options.pop("seed", 0)
    _check_smoother(smoother, omega)
    _check_seed(seed)
    setup = dict(device=val.device, dtype=val.dtype, method=method, strength=strength,
                 max_levels=max_levels, max_coarse=max_coarse, smoother=smoother, omega=omega,
                 num_pre_smooth=sweeps, num_post_smooth=sweeps, seed=seed, **options)
    if block_size == 1:
        hierarchy = PyAMGHierarchy.from_coo(val, row, col, shape, **setup)
    else:
        import scipy.sparse as sp
        from ._materialize import to_numpy
        # resolve a lazy conjugate or negative view, which .numpy() refuses
        A = sp.coo_matrix((to_numpy(val),
                           (to_numpy(row), to_numpy(col))), shape=shape).tocsr()
        # PyAMG's form of a system: dense block_size x block_size blocks, one per
        # pair of coupled nodes; smoothed aggregation then aggregates nodes.
        hierarchy = PyAMGHierarchy.from_scipy_csr(
            A.tobsr(blocksize=(block_size, block_size)), **setup)
    if near_null_space is not None:
        options["near_null_space"] = int(options.pop("B").shape[1])
    resolved = dict(method=method, strength=strength, max_levels=max_levels,
                    max_coarse=max_coarse, smoother=smoother,
                    omega=float(omega) if omega is not None else SMOOTHERS[smoother],
                    sweeps=sweeps, seed=seed, block_size=block_size, **options)
    resolved.setdefault("near_null_space", None)
    return hierarchy, resolved


def _near_null_space(B, n: int, *, complex_matrix: bool):
    """``B`` as a C-contiguous NumPy array ``[n, m]`` of float64 (complex128 for
    complex vectors) for PyAMG, on the CPU."""
    import numpy as np
    if isinstance(B, Tensor):
        from ._materialize import to_numpy
        B = to_numpy(B)
    B = np.asarray(B)
    if not np.issubdtype(B.dtype, np.number):
        raise TypeError(f"near_null_space must be numeric, got {B.dtype}")
    if np.iscomplexobj(B) and not complex_matrix:
        # PyAMG would cast the vectors to the real dtype of the matrix
        raise TypeError(f"near_null_space is complex ({B.dtype}) but the matrix is real: "
                        "the imaginary part would be dropped; pass real vectors")
    B = np.ascontiguousarray(B, dtype=np.complex128 if np.iscomplexobj(B) else np.float64)
    if B.ndim == 1:
        B = B[:, None]
    if B.ndim != 2 or B.shape[0] != n or B.shape[1] == 0:
        raise ValueError(f"near_null_space must have shape [{n}, m] with m >= 1, "
                         f"got {tuple(B.shape)}")
    if not np.isfinite(B).all():
        raise ValueError("near_null_space must be finite")
    return B


def _pyamg_summary(hierarchy) -> Dict[str, Any]:
    levels = [int(L.A.shape[0]) for L in hierarchy.levels]
    nnz = [int(L.A.values().numel()) for L in hierarchy.levels]
    coarsest = hierarchy.levels[-1]
    return {
        "levels": levels,
        "nnz": nnz,
        "operator_complexity": sum(nnz) / nnz[0] if nnz[0] else float("nan"),
        "grid_complexity": sum(levels) / levels[0],
        "coarse_solver": "dense inverse" if coarsest.A_dense_inv is not None else "sparse LU",
    }


def _plain(config):
    """A configuration as plain, independent dicts (for JSON, and for updates
    that must not reach the original)."""
    if isinstance(config, Mapping):
        return {key: _plain(value) for key, value in config.items()}
    return config


def _amgx_config_string(config=None) -> str:
    """The AmgX configuration string of ``amg(A, backend="amgx", config=config)``."""
    if config is None:
        return json.dumps({"config_version": 2, "solver": _plain(AMGX_CONFIG)})
    if isinstance(config, str):
        if "config_version" not in config:
            raise ValueError("an AmgX configuration string must set config_version (use 2)")
        return config
    if isinstance(config, Mapping):
        plain = _plain(config)
        if "config_version" in plain:
            return json.dumps(plain)
        return json.dumps({"config_version": 2, "solver": {**_plain(AMGX_CONFIG), **plain}})
    raise TypeError(f"config must be None, a dict or an AmgX configuration string, "
                    f"got {type(config).__name__}")


def _setup_amgx(val, row, col, shape, backend, options):
    options = dict(options)
    if options.get("block_size") is not None:
        _positive_int("block_size", options["block_size"])
    if _systems(options):
        raise NotImplementedError(_AMGX_NO_BLOCKS)
    # what is left of the systems options are their defaults
    for name in ("block_size", "near_null_space", "B"):
        options.pop(name, None)
    config = options.pop("config", None)
    if options:
        raise _unexpected(backend, "amgx", options, "config")
    if not val.is_cuda:
        raise ValueError(f"the amgx backend needs a matrix on a CUDA device, got {val.device}; "
                         "use backend='pyamg'")
    if val.dtype not in _AMGX_DTYPES:
        raise TypeError(f"the amgx backend supports float32 and float64, got {val.dtype}")
    text = _amgx_config_string(config)
    from .backends.amgx_backend import AmgXSolver, _load_torch_amgx, is_amgx_available
    _load_torch_amgx()  # ImportError with the installation hint when torch-amgx is missing
    if not is_amgx_available():
        raise ImportError("torch-amgx is installed but cannot run here (no CUDA, or its "
                          "native extension did not load)")
    solver = AmgXSolver.from_coo(val, row, col, shape, config_str=text)
    return solver, {"config": text}
