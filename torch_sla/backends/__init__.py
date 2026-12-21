"""
Backend management for torch-sla

This module provides a unified interface for different sparse linear algebra backends:

Backends:
- 'scipy': SciPy backend (CPU only) - Uses LU for direct solvers
- 'pytorch': PyTorch-native (CPU & CUDA) - Iterative solvers with Jacobi preconditioning
- 'strumpack': STRUMPACK direct solver (CPU / CUDA / ROCm) via torch-strumpack
- 'cudss': NVIDIA cuDSS via nvmath-python (CUDA only) - Direct solvers (LU, Cholesky, LDLT)
- 'pardiso': Intel oneMKL PARDISO (CPU only, optional) - Cholesky of SPD / HPD matrices

Methods (solver algorithms):
- 'lu': LU factorization (scipy, cudss)
- 'umfpack': UMFPACK direct solver (scipy only, requires scikit-umfpack)
- 'cholesky': Cholesky decomposition (direct, SPD matrices, cudss, pardiso)
- 'ldlt': LDLT decomposition (direct, symmetric matrices, cudss)
- 'cg': Conjugate Gradient (iterative, for SPD matrices)
- 'bicgstab': BiCGStab (iterative, general matrices)
- 'gmres': GMRES (iterative, general matrices)

Recommended Backends (based on benchmarks):
==========================================

float64 (double precision):
---------------------------
- CPU, DOF < 100K: scipy+lu (best balance of speed and accuracy)
- CPU, DOF >= 100K: scipy+lu (still fast, machine precision ~1e-15)
- CUDA, DOF < 100K: cudss+cholesky (for SPD) or cudss+lu (general)
- CUDA, DOF >= 100K: cudss+cholesky (direct, ~1e-14 precision)
- CUDA, DOF > 2M: pytorch+cg (iterative, ~1e-6 precision, memory efficient)

float32 (single precision):
---------------------------
- CPU: scipy+lu (precision ~1e-6)
- CUDA: cudss+cholesky/ldlt (precision ~1e-6)
- Note: Iterative methods may not converge well with float32

Usage:
    # Auto-select backend based on device and problem size
    x = spsolve(A, b)  # Uses scipy for CPU, cudss for CUDA (small), pytorch for CUDA (large)

    # Specify backend and method
    x = spsolve(A, b, backend='scipy', method='lu')
    x = spsolve(A, b, backend='cudss', method='cholesky')
    x = spsolve(A, b, backend='pytorch', method='cg')  # GPU iterative
"""

from typing import Optional, List, Dict, Literal
import torch

# Type aliases
BackendType = Literal['scipy', 'pytorch', 'cudss', 'pyamg',
                      'amgx', 'strumpack', 'pardiso', 'auto']
MethodType = Literal[
    'auto',
    # Direct methods
    'lu', 'umfpack', 'cholesky', 'ldlt',
    # Iterative methods
    'cg', 'cgs', 'bicgstab', 'gmres', 'lgmres', 'minres', 'qmr', 'lsqr', 'lsmr',
    # AMG variants (pyamg / amgx / petsc)
    'amg', 'ruge_stuben', 'smoothed_aggregation', 'sa',
]

# Backend -> supported methods mapping
BACKEND_METHODS: Dict[str, List[str]] = {
    'scipy': ['lu', 'umfpack', 'cg', 'bicgstab', 'gmres', 'lgmres', 'minres', 'qmr'],
    'pytorch': ['cg', 'bicgstab', 'gmres', 'minres', 'lsqr', 'lsmr'],  # PyTorch-native iterative with Jacobi preconditioning
    'cudss': ['lu', 'cholesky', 'ldlt'],
    'pyamg': ['amg', 'ruge_stuben', 'smoothed_aggregation', 'sa'],
    'amgx': ['amg', 'cg', 'pcg', 'bicgstab', 'pbicgstab', 'gmres', 'fgmres'],
    'strumpack': ['lu'],  # multifrontal sparse direct (CPU / CUDA / ROCm)
    'pardiso': ['cholesky'],  # Intel oneMKL PARDISO, SPD / HPD only (CPU; optional)
}

# Default methods for each backend (based on benchmarks)
DEFAULT_METHODS: Dict[str, str] = {
    'scipy': 'lu',            # Best for CPU: fast + machine precision (SuperLU)
    'pytorch': 'cg',         # Use CG for SPD (most common), with Jacobi preconditioning
    'cudss': 'cholesky',     # Best for CUDA: fastest + high precision
    'pyamg': 'ruge_stuben',   # Classical AMG; works for most PDE / SPD problems
    'amgx':  'pbicgstab',     # AmgX's most robust default; AMG-preconditioned
    'strumpack': 'lu',        # multifrontal direct
    'pardiso': 'cholesky',    # supernodal Cholesky (never chosen automatically)
}

# Threshold for switching from direct to iterative on CUDA (DOF)
# Based on benchmark: direct solvers (cudss) work well up to ~2M DOF
CUDA_ITERATIVE_THRESHOLD = 2_000_000

# Backend availability flags
_scipy_available: Optional[bool] = None
_cudss_available: Optional[bool] = None


def _check_cuda() -> bool:
    """Check if CUDA is available"""
    return torch.cuda.is_available()


def is_scipy_available() -> bool:
    """Check if SciPy backend is available"""
    global _scipy_available
    if _scipy_available is None:
        try:
            import scipy.sparse.linalg
            _scipy_available = True
        except ImportError:
            _scipy_available = False
    return _scipy_available


def is_pytorch_available() -> bool:
    """Check if PyTorch-native backend is available (always True)"""
    return True


def is_cudss_available() -> bool:
    """Check if cuDSS backend is available (via nvmath-python)"""
    global _cudss_available
    if _cudss_available is None:
        if not _check_cuda():
            _cudss_available = False
        else:
            try:
                import nvmath.bindings.cudss  # noqa: F401
                _cudss_available = True
            except ImportError:
                _cudss_available = False
    return _cudss_available


_torch_spsolve_available = None
def is_torch_spsolve_available() -> bool:
    """Check if :func:`torch.sparse.spsolve` is dispatchable on the
    default device. On PyTorch 2.12 the underlying ``aten::_spsolve``
    op is only registered for MPS; CPU/CUDA raise ``NotImplementedError``
    so this returns False on those devices.

    When upstream PyTorch lands CPU/CUDA kernels for ``_spsolve``,
    this will start returning True with no code change here.
    """
    global _torch_spsolve_available
    if _torch_spsolve_available is None:
        try:
            from .torch_spsolve_backend import is_torch_spsolve_supported
            # Probe on the default device (CPU is safest -- works as
            # a "does the dispatch table have an entry" check).
            _torch_spsolve_available = is_torch_spsolve_supported(
                torch.device("cpu"))
        except Exception:
            _torch_spsolve_available = False
    return _torch_spsolve_available


_pyamg_available = None
def is_pyamg_available() -> bool:
    """Check if the PyAMG backend is available (CPU AMG; cross-platform)."""
    global _pyamg_available
    if _pyamg_available is None:
        try:
            import pyamg  # noqa: F401
            _pyamg_available = True
        except ImportError:
            _pyamg_available = False
    return _pyamg_available


_amgx_available = None
def is_amgx_available() -> bool:
    """Check if the AmgX backend is available (Linux + Windows + NVIDIA CUDA).

    The ``torch-amgx`` PyPI package (https://pypi.org/p/torch-amgx) bundles
    the AmgX shared library inside its wheels for Linux + Windows. Install
    via::

        pip install torch-amgx                # or: pip install torch-sla[amgx]

    macOS is not supported (NVIDIA does not ship CUDA on macOS).
    """
    global _amgx_available
    if _amgx_available is None:
        if not _check_cuda():
            _amgx_available = False
        else:
            try:
                import torch_amgx  # noqa: F401
                _amgx_available = torch_amgx.is_available()
            except ImportError:
                _amgx_available = False
    return _amgx_available


_strumpack_available = None
def is_strumpack_available() -> bool:
    """Check if the STRUMPACK backend is available (CPU / CUDA / ROCm).

    Requires the optional ``torch-strumpack`` package, whose compiled
    STRUMPACK extension must load on this machine. Install a platform wheel::

        pip install torch-strumpack        # cpu / cuda / rocm

    This is torch-sla's portable (incl. **AMD ROCm**) sparse-direct path.
    """
    global _strumpack_available
    if _strumpack_available is None:
        try:
            from .strumpack_backend import is_strumpack_available as _probe
            _strumpack_available = bool(_probe())
        except Exception:
            _strumpack_available = False
    return _strumpack_available


def is_pardiso_available() -> bool:
    """Check if the PARDISO backend is available (CPU sparse Cholesky).

    Requires Intel oneMKL's runtime library ``mkl_rt``, e.g. from the ``mkl``
    package (wheels for Linux x86_64 and Windows)::

        pip install torch-sla[pardiso]        # or: pip install mkl

    The backend is never selected automatically: ask for it with
    ``backend="pardiso"`` for a symmetric / Hermitian positive definite matrix.
    """
    try:
        from .pardiso_backend import is_pardiso_available as _probe
        return bool(_probe())
    except Exception:
        return False


# Per-backend status descriptors used by get_available_backends() and
# show_backends(). The order here defines the canonical display order and is
# the single source of truth for which backends exist -- keep it in sync with
# BACKEND_METHODS above. Each entry pairs a device tag + install hint with the
# runtime availability probe for that backend.
_BACKEND_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    'scipy':     {'device': 'CPU',            'install': 'pip install scipy'},
    'pytorch':   {'device': 'CPU/CUDA',       'install': 'bundled with torch (always available)'},
    'cudss':     {'device': 'CUDA',           'install': 'pip install torch-sla[cudss]'},
    'pyamg':     {'device': 'CPU',            'install': 'pip install torch-sla[pyamg]'},
    'amgx':      {'device': 'CUDA',           'install': 'pip install torch-sla[amgx]'},
    'strumpack': {'device': 'CPU/CUDA/ROCm',  'install': 'pip install torch-strumpack'},
    'pardiso':   {'device': 'CPU',            'install': 'pip install torch-sla[pardiso]'},
}


def _backend_availability() -> "List[tuple]":
    """Return ``[(name, is_available), ...]`` for every known backend, in the
    canonical order of :data:`_BACKEND_DESCRIPTIONS`."""
    probes = {
        'scipy':     is_scipy_available,
        'pytorch':   is_pytorch_available,
        'cudss':     is_cudss_available,
        'pyamg':     is_pyamg_available,
        'amgx':      is_amgx_available,
        'strumpack': is_strumpack_available,
        'pardiso':   is_pardiso_available,
    }
    return [(name, probes[name]()) for name in _BACKEND_DESCRIPTIONS]


def get_available_backends() -> List[str]:
    """Get list of available backends on the current machine."""
    return [name for name, ok in _backend_availability() if ok]


def show_backends() -> None:
    """Print a formatted status report of all backends.

    Shows which backends are available on the current machine and gives
    installation hints for the ones that are not. Useful right after
    ``pip install torch-sla`` to verify the runtime environment.

    Example
    -------
    >>> import torch_sla
    >>> torch_sla.show_backends()
    torch-sla backend status (CUDA: available)
      scipy      [CPU]           available
      pytorch    [CPU/CUDA]      available
      cudss      [CUDA]          available
      pyamg      [CPU]           available
      amgx       [CUDA]          not available — pip install torch-sla[amgx]
      strumpack  [CPU/CUDA/ROCm] not available — pip install torch-strumpack
      pardiso    [CPU]           not available — pip install torch-sla[pardiso]
    """
    checks = _backend_availability()
    cuda_status = 'available' if _check_cuda() else 'not available'
    print(f"torch-sla backend status (CUDA: {cuda_status})")
    # Width the columns to the longest name / device tag so the report stays
    # aligned as backends are added.
    name_w = max(len(name) for name, _ in checks)
    dev_w = max(len(info['device']) for info in _BACKEND_DESCRIPTIONS.values()) + 2
    for name, ok in checks:
        info = _BACKEND_DESCRIPTIONS[name]
        device = f"[{info['device']}]"
        if ok:
            status = "available"
        else:
            status = f"not available — {info['install']}"
        print(f"  {name:<{name_w}}  {device:<{dev_w}} {status}")


def get_backend_methods(backend: str) -> List[str]:
    """Get list of methods supported by a backend"""
    return BACKEND_METHODS.get(backend, [])


def get_default_method(backend: str) -> str:
    """Get default method for a backend"""
    return DEFAULT_METHODS.get(backend, 'auto')


def select_backend(
    device: torch.device,
    n: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
    prefer_direct: bool = True
) -> str:
    """
    Auto-select the best backend based on device, problem size, and dtype.

    Recommendations based on benchmark results:
    - CPU: scipy+lu (all sizes, fast + machine precision)
    - CUDA (DOF < 2M): cudss+cholesky (fast + high precision)
    - CUDA (DOF >= 2M): pytorch+cg (memory efficient, ~1e-6 precision)

    Parameters
    ----------
    device : torch.device
        Target device (cpu or cuda)
    n : int, optional
        Problem size (DOF). If > CUDA_ITERATIVE_THRESHOLD, prefer iterative.
    dtype : torch.dtype, optional
        Data type.
    prefer_direct : bool
        If True, prefer direct solvers over iterative (when applicable)

    Returns
    -------
    str
        Backend name ('scipy', 'pytorch', or 'cudss')
    """
    if device.type == 'cpu':
        # CPU: scipy is best (SuperLU: fast + machine precision)
        if is_scipy_available():
            return 'scipy'
        return 'pytorch'  # Fallback to PyTorch-native

    elif device.type == 'cuda':
        # Large problem: use iterative (PyTorch-native on GPU with Jacobi preconditioning)
        if n is not None and n > CUDA_ITERATIVE_THRESHOLD:
            return 'pytorch'

        # Small/medium problem: prefer direct solvers
        if prefer_direct:
            # cuDSS is best for CUDA (supports both float32 and float64)
            if is_cudss_available():
                return 'cudss'

        # Fallback to iterative
        return 'pytorch'

    else:
        raise ValueError(f"Unsupported device type: {device.type}")


def select_method(
    backend: str,
    is_symmetric: bool = False,
    is_spd: bool = False,
    prefer_direct: bool = True
) -> str:
    """
    Auto-select the best method for a given backend and matrix properties.

    Recommendations based on benchmark results:
    - scipy: lu (direct, best precision) or cg (iterative, for SPD)
    - cudss: cholesky (SPD, fastest) > ldlt (symmetric) > lu (general)
    - pytorch: cg (SPD) or bicgstab (general), both with Jacobi preconditioning

    Parameters
    ----------
    backend : str
        Backend name
    is_symmetric : bool
        Whether the matrix is symmetric
    is_spd : bool
        Whether the matrix is symmetric positive definite
    prefer_direct : bool
        If True, prefer direct solvers

    Returns
    -------
    str
        Method name
    """
    methods = BACKEND_METHODS.get(backend, [])

    if backend == 'scipy':
        if prefer_direct:
            return 'lu'  # Best: fast + machine precision (SuperLU)
        elif is_spd:
            return 'cg'
        else:
            return 'bicgstab'

    elif backend == 'pytorch':
        # Iterative with Jacobi preconditioning
        return 'cg' if is_spd else 'bicgstab'

    elif backend == 'cudss':
        # Recommendation: cholesky > ldlt > lu (based on benchmarks)
        if is_spd and 'cholesky' in methods:
            return 'cholesky'  # Fastest for SPD
        elif is_symmetric and 'ldlt' in methods:
            return 'ldlt'
        return 'lu'

    return DEFAULT_METHODS.get(backend, methods[0] if methods else 'auto')


def get_cudss_module():
    """Get cuDSS backend module (via nvmath-python)"""
    from .nvmath_backend import _NvmathCudssModule
    return _NvmathCudssModule()
