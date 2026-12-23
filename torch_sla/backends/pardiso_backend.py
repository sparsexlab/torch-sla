"""Sparse Cholesky factorisation on the CPU with Intel oneMKL PARDISO.

The optional ``pardiso`` backend factorises a real symmetric positive definite
(SPD) or complex Hermitian positive definite (HPD) matrix as ``A = L L^H`` with
the supernodal Cholesky factorisation of oneMKL PARDISO [1]_, after a
fill-reducing nested-dissection ordering (METIS [2]_), and keeps the factors
for any number of solves. Nothing is compiled for it: this module calls MKL's
documented ``pardiso_64`` C interface in MKL's single dynamic library
``mkl_rt`` through :mod:`ctypes`.

The library comes from the ``mkl`` package (``pip install mkl``; wheels for
Linux x86_64 and Windows, under the Intel Simplified Software License) or from
another MKL installation (conda, oneAPI) on the library search path. Where it
is missing -- for instance on macOS on Apple silicon, for which Intel ships no
MKL -- :func:`is_pardiso_available` is ``False`` and the backend cannot be
selected; nothing else in torch-sla depends on it.

If several MKLs are installed, the first found is used of: an ``mkl_rt`` the
process has loaded already (Linux, macOS), the ``mkl`` package's, the Python
installation's, and the one on the dynamic loader's search path. Windows is
not tested.

Threads: PARDISO runs on the OpenMP threads of the threading layer ``mkl_rt``
picks when it is loaded. In a process with PyTorch on Linux, whose wheels load
GNU OpenMP, that is MKL's GNU layer (also with ``MKL_THREADING_LAYER=INTEL``),
so MKL and PyTorch share one OpenMP runtime and PARDISO's thread count is
PyTorch's -- ``torch.set_num_threads`` sets both -- unless ``MKL_NUM_THREADS``
or ``MKL_DOMAIN_NUM_THREADS="MKL_DOMAIN_PARDISO=<n>"`` is set before the first
call; without GNU OpenMP in the process it is Intel OpenMP (measured with MKL
2026.3 and PyTorch 2.10). Each factorization keeps the thread count it was
made with (:class:`PardisoCholesky`).

References
----------
.. [1] O. Schenk and K. Gärtner, "Solving unsymmetric sparse systems of linear
   equations with PARDISO", Future Generation Computer Systems 20(3),
   475-487, 2004.
.. [2] G. Karypis and V. Kumar, "A fast and high quality multilevel scheme for
   partitioning irregular graphs", SIAM Journal on Scientific Computing
   20(1), 359-392, 1998.
"""

import ctypes
import ctypes.util
import fnmatch
import glob
import os
import sys
import threading
import weakref

import numpy as np

__all__ = ["PardisoCholesky", "PardisoError", "is_pardiso_available", "upper_triangle"]

# Matrix types of PARDISO (``mtype``).
_MTYPE_SPD = 2          # real symmetric positive definite
_MTYPE_HPD = 4          # complex Hermitian positive definite

# Phases.
_ANALYSIS = 11          # fill-reducing ordering and symbolic factorisation
_FACTORIZATION = 22     # numerical factorisation
_SOLVE = 33             # forward and backward substitution
_RELEASE = -1           # release all memory of the handle

_PHASE_NAMES = {_ANALYSIS: "analysis", _FACTORIZATION: "factorization", _SOLVE: "solve",
                _RELEASE: "release"}

_MKL_DOMAIN_PARDISO = 4

# Error codes of PARDISO (``error``), from the oneMKL reference.
_ERRORS = {
    -1: "input inconsistent",
    -2: "not enough memory",
    -3: "reordering problem",
    -4: "zero pivot, numerical factorization or iterative refinement problem",
    -5: "unclassified (internal) error",
    -6: "reordering failed",
    -7: "diagonal matrix is singular",
    -8: "32-bit integer overflow problem",
    -9: "not enough memory for the out-of-core mode",
    -10: "error opening the out-of-core files",
    -11: "read/write error with the out-of-core files",
    -12: "pardiso_64 called from a 32-bit library",
    -13: "interrupted by the mkl_progress function",
    -15: "internal error",
}
_OUT_OF_MEMORY = (-2, -9)

# The MKL single dynamic library: file name patterns (the version suffix
# changes with MKL releases: .so.1 ... .so.3 so far), names for the loader's
# own search, newest first, and the directories of an installation prefix.
if sys.platform == "win32":
    _PATTERN = "mkl_rt*.dll"
    _NAMES = ("mkl_rt.3.dll", "mkl_rt.2.dll", "mkl_rt.dll", "mkl_rt.1.dll")
    _DIRS = (os.path.join("Library", "bin"), "DLLs", "bin")
elif sys.platform == "darwin":
    _PATTERN = "libmkl_rt*.dylib"
    _NAMES = ("libmkl_rt.3.dylib", "libmkl_rt.2.dylib", "libmkl_rt.dylib", "libmkl_rt.1.dylib")
    _DIRS = ("lib",)
else:
    _PATTERN = "libmkl_rt.so*"
    _NAMES = ("libmkl_rt.so.3", "libmkl_rt.so.2", "libmkl_rt.so", "libmkl_rt.so.1")
    _DIRS = ("lib",)


class PardisoError(RuntimeError):
    """oneMKL PARDISO reported an error, or the matrix cannot be factorised
    with Cholesky (a diagonal entry that is not positive).

    For a symmetric / Hermitian positive definite factorisation, error ``-4``
    in the numerical factorisation means a non-positive pivot: the matrix is
    not positive definite (or numerically singular). An out-of-memory error of
    PARDISO is raised as :class:`MemoryError` instead.

    Attributes
    ----------
    error : int
        PARDISO's error code (``-4`` also for a non-positive diagonal entry
        found before PARDISO is called).
    phase : str
        ``"analysis"``, ``"factorization"`` or ``"solve"``.
    """

    def __init__(self, message, error, phase):
        super().__init__(message)
        self.error = error
        self.phase = phase


# --------------------------------------------------------------------------- #
# Loading the library
# --------------------------------------------------------------------------- #
_LOAD_LOCK = threading.Lock()
_lib = None             # the loaded mkl_rt, once found
_load_error = None      # why it could not be loaded
_dll_directories = []   # Windows: the os.add_dll_directory() handle of mkl_rt's directory
_threads_local = None   # MKL_Set_Num_Threads_Local of the loaded library


def _resident():
    """The names in ``_NAMES`` of an ``mkl_rt`` this process has loaded already
    (for instance by a NumPy or SciPy built with MKL): ``dlopen`` with
    ``RTLD_NOLOAD`` finds it without loading anything. Linux and macOS; empty
    elsewhere."""
    if sys.platform == "win32" or not hasattr(os, "RTLD_NOLOAD"):
        return []
    found = []
    for name in _NAMES:
        try:
            ctypes.CDLL(name, mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
        except OSError:
            continue
        found.append(name)
    return found


def _candidates():
    """Paths and names to try for ``mkl_rt``, in this order."""
    seen = []

    def add(path):
        if path and path not in seen:
            seen.append(path)

    # 0. An mkl_rt the process has loaded already: opening it by name returns
    #    that copy, so that one process does not run two MKLs.
    for name in _resident():
        add(name)
    # 1. The files of an installed ``mkl`` distribution (pip), wherever its
    #    data files went (a virtual environment, --user, --prefix).
    try:
        from importlib import metadata
        files = [f for f in metadata.files("mkl") or () if fnmatch.fnmatch(f.name, _PATTERN)]
        for f in sorted(files, key=lambda f: f.name, reverse=True):
            add(os.path.abspath(str(f.locate())))
    except Exception:                   # not installed, or installed without a file list
        pass
    # 2. The library directories of this interpreter (conda, virtual environments).
    roots = [sys.prefix, sys.base_prefix, getattr(sys, "exec_prefix", sys.prefix)]
    try:
        import site
        roots.append(site.getuserbase())
    except Exception:
        pass
    for root in roots:
        for sub in _DIRS:
            for path in sorted(glob.glob(os.path.join(root, sub, _PATTERN)), reverse=True):
                add(path)
    # 3. The dynamic loader's search path (LD_LIBRARY_PATH, ldconfig, PATH).
    for name in _NAMES:
        add(name)
    found = ctypes.util.find_library("mkl_rt")
    add(found)
    return seen


def _open(path):
    """``(ctypes.CDLL(path), handle)``. On Windows the library's directory is
    added to the DLL search path first -- mkl_rt loads its computational and
    threading layers from there, also later, at its first calls -- and
    ``handle`` (from :func:`os.add_dll_directory`, else ``None``) must be kept
    while the library is used, or closed if it is not used."""
    if sys.platform == "win32" and os.path.isabs(path) and hasattr(os, "add_dll_directory"):
        handle = os.add_dll_directory(os.path.dirname(path))
        try:
            return ctypes.CDLL(path), handle
        except BaseException:
            handle.close()
            raise
    return ctypes.CDLL(path), None


def _load():
    """The ``mkl_rt`` library with ``pardiso_64``, or ``None`` (reason in ``_load_error``)."""
    global _lib, _load_error, _threads_local
    if _lib is not None or _load_error is not None:
        return _lib
    with _LOAD_LOCK:
        if _lib is not None or _load_error is not None:
            return _lib
        problems = []                   # libraries found that could not be used
        for path in _candidates():
            try:
                lib, directory = _open(path)
            except OSError as exc:
                if os.path.isabs(path):
                    problems.append(f"{path}: {exc}")
                continue
            if not hasattr(lib, "pardiso_64"):
                if directory is not None:
                    directory.close()
                problems.append(f"{path}: no pardiso_64")
                continue
            fn = lib.pardiso_64
            fn.restype = None
            fn.argtypes = [ctypes.c_void_p] * 16
            local = getattr(lib, "MKL_Set_Num_Threads_Local", None)
            if local is not None:
                local.restype = ctypes.c_int
                local.argtypes = [ctypes.c_int]
            if directory is not None:
                _dll_directories.append(directory)      # for the life of the process
            _threads_local = local
            _lib = lib
            return _lib
        _load_error = ("Intel oneMKL's runtime library (mkl_rt) was not found"
                       + (" (" + "; ".join(problems) + ")" if problems else ""))
        return None


def is_pardiso_available() -> bool:
    """Whether MKL's ``mkl_rt`` with PARDISO can be loaded (no call is made)."""
    return _load() is not None


def _require():
    lib = _load()
    if lib is None:
        raise RuntimeError(
            "The PARDISO backend is not available: " + str(_load_error) + ". Install "
            "Intel oneMKL with: pip install mkl  (Linux x86_64 and Windows wheels), or put the "
            "directory of an MKL installation's mkl_rt library on the library search path")
    return lib


def mkl_version():
    """MKL's version string, e.g. ``"Intel(R) oneAPI Math Kernel Library Version 2025.2 ..."``."""
    lib = _require()
    fn = getattr(lib, "MKL_Get_Version_String", None) or lib.mkl_get_version_string
    buf = ctypes.create_string_buffer(256)
    fn.restype = None
    fn(buf, ctypes.c_int(len(buf)))
    return buf.value.decode(errors="replace").strip()


def max_threads():
    """The number of threads PARDISO runs on (MKL's PARDISO domain)."""
    lib = _require()
    fn = getattr(lib, "MKL_Domain_Get_Max_Threads", None) or lib.mkl_domain_get_max_threads
    fn.restype = ctypes.c_int
    return int(fn(ctypes.c_int(_MKL_DOMAIN_PARDISO)))


# --------------------------------------------------------------------------- #
# The matrix PARDISO factorises
# --------------------------------------------------------------------------- #
def upper_triangle(values, row, col, n):
    """The upper triangle of a symmetric / Hermitian matrix, for :class:`PardisoCholesky`.

    Parameters
    ----------
    values, row, col : numpy.ndarray
        COO entries of the full ``n x n`` matrix (duplicates are summed).
    n : int
        Order of the matrix.

    Returns
    -------
    A : scipy.sparse.csr_matrix
        The full matrix, duplicates summed.
    upper : tuple of numpy.ndarray
        ``(indptr, indices, data)``: zero-based CSR of the upper triangle with
        the diagonal, sorted column indices, ``int64`` indices.

    Raises
    ------
    ValueError
        Values that are not finite, or a matrix that is not Hermitian (real:
        symmetric) to round-off. PARDISO reads only one triangle, so the solve
        of such a matrix would be that of another matrix. Accepted are the
        matrices with

        ``|a_ij - conj(a_ji)| <= sqrt(eps) * sqrt(|a_ii| |a_jj|)``

        for every stored entry (``eps`` of the values' precision:
        ``sqrt(eps)`` is 1.5e-8 in double and 3.5e-4 in single precision).
        The test is entry-wise in the units of the diagonal -- the units in
        which the backward error of a Cholesky factorization is bounded,
        ``|dA_ij| <= gamma_{n+1} sqrt(a_ii a_jj)`` [3]_ -- so it does not
        change under a symmetric diagonal scaling: a penalty of ``1e10`` on
        some rows does not loosen it on the others. In these units the
        round-off asymmetry of finite-element matrices and of Galerkin products
        ``P^T A P`` was at most ``1 eps`` in either precision, and ``2.5e4
        eps`` (5.6e-12) for a product in which large terms cancel (TensorMesh's
        ``G^T A G``, the discrete gradient against curl-curl plus mass), while
        a boundary condition imposed on rows only gives ``O(1)``.
    PardisoError
        A diagonal entry that is missing or not positive (real part): the
        matrix is not positive definite.

    References
    ----------
    .. [3] J. W. Demmel, "On floating point errors in Cholesky", LAPACK Working
       Note 14, 1989; N. J. Higham, "Accuracy and Stability of Numerical
       Algorithms", 2nd ed., SIAM, 2002, section 10.1.
    """
    import scipy.sparse as sp
    values = np.asarray(values)
    A = sp.csr_matrix((values, (np.asarray(row), np.asarray(col))), shape=(n, n))
    A.sum_duplicates()
    if not np.isfinite(A.data).all():
        raise ValueError("the matrix has values that are not finite")
    AH = A.conj().transpose().tocsr()
    AH.sum_duplicates()
    if np.array_equal(A.indptr, AH.indptr) and np.array_equal(A.indices, AH.indices):
        indptr, indices, defect = A.indptr, A.indices, np.abs(A.data - AH.data)
    else:                               # A - A^H on the union of the patterns
        D = (A - AH).tocsr()
        indptr, indices, defect = D.indptr, D.indices, np.abs(D.data)
    del AH
    # |a_ij - conj(a_ji)| <= sqrt(eps) sqrt(|a_ii| |a_jj|), entry by entry
    tol = float(np.sqrt(np.finfo(A.dtype).eps))
    root = np.sqrt(np.abs(A.diagonal()))
    bound = np.repeat(root, np.diff(indptr))
    bound *= root[indices]
    bad = np.flatnonzero(defect > tol * bound)
    if bad.size:
        with np.errstate(divide="ignore", invalid="ignore"):
            k = bad[int(np.argmax(defect[bad] / bound[bad]))]
        i, j = int(np.searchsorted(indptr, k, side="right")) - 1, int(indices[k])
        kind = "Hermitian" if np.iscomplexobj(A.data) else "symmetric"
        raise ValueError(
            f"backend='pardiso' factorises {kind} positive definite matrices and reads one "
            f"triangle only, but this matrix is not {kind}: |a_ij - conj(a_ji)| = "
            f"{defect[k]:.3g} at (i, j) = ({i}, {j}), against sqrt(|a_ii a_jj|) = {bound[k]:.3g} "
            f"({bad.size} entr{'y' if bad.size == 1 else 'ies'} above {tol:.2g} sqrt(|a_ii a_jj|),"
            f" the square root of the precision's eps). Use another backend, or symmetrise "
            f"it, (A + A^H) / 2, if the difference is round-off")
    diag = A.diagonal()
    bad = np.flatnonzero(~(diag.real > 0))
    if bad.size:
        i = int(bad[0])
        raise PardisoError(
            f"the matrix is not positive definite: {bad.size} diagonal entr"
            f"{'y is' if bad.size == 1 else 'ies are'} not positive (first: a[{i}, {i}] = "
            f"{diag[i]}); a Cholesky factorization needs a positive diagonal",
            -4, "factorization")
    U = sp.triu(A, format="csr")
    U.sum_duplicates()
    return A, (U.indptr.astype(np.int64), U.indices.astype(np.int64), np.ascontiguousarray(U.data))


# --------------------------------------------------------------------------- #
# The factors
# --------------------------------------------------------------------------- #
def _iparm(single):
    """PARDISO's control parameters for a symmetric / Hermitian positive
    definite matrix (zero-based C indices of the oneMKL reference)."""
    p = np.zeros(64, dtype=np.int64)
    p[0] = 1            # use the values below, not the defaults
    p[1] = 2            # fill-reducing ordering: nested dissection (METIS)
    p[9] = 8            # pivot perturbation 1e-8 (symmetric types; unused by Cholesky)
    p[17] = -1          # report the number of non-zeros in the factor
    p[20] = 1           # Bunch-Kaufman pivoting (symmetric indefinite types; unused here)
    p[27] = 1 if single else 0   # single / double precision
    p[34] = 1           # zero-based indices
    return p


def _call(fn, pt, iparm, mtype, phase, n, a, ia, ja, perm, nrhs, b, x, threads):
    """One call of ``pardiso_64`` on ``threads`` OpenMP threads (MKL's setting for
    the calling thread, restored afterwards); returns PARDISO's error code."""
    # maxfct, mnum, mtype, phase, n, nrhs, msglvl, error
    s = np.array([1, 1, mtype, phase, n, nrhs, 0, 0], dtype=np.int64)
    p = s.ctypes.data
    local = _threads_local if threads > 0 else None
    previous = local(threads) if local is not None else 0
    try:
        fn(pt.ctypes.data, p, p + 8, p + 16, p + 24, p + 32,
           a.ctypes.data, ia.ctypes.data, ja.ctypes.data, perm.ctypes.data, p + 40,
           iparm.ctypes.data, p + 48, b.ctypes.data, x.ctypes.data, p + 56)
    finally:
        if local is not None:
            local(previous)             # 0: back to the global settings
    return int(s[7])


def _release(fn, pt, iparm, mtype, n, ia, ja, perm, dummy, threads):
    """Release PARDISO's memory of the handle ``pt`` (idempotent)."""
    if pt.any():
        _call(fn, pt, iparm, mtype, _RELEASE, n, dummy, ia, ja, perm, 1, dummy, dummy, threads)
        pt[:] = 0


def _raise(error, phase, mtype):
    name = _PHASE_NAMES.get(phase, str(phase))
    meaning = _ERRORS.get(error, "unknown error")
    message = f"PARDISO {name} failed with error {error} ({meaning})"
    if error in _OUT_OF_MEMORY:
        raise MemoryError(message)
    if error == -4 and phase == _FACTORIZATION and mtype in (_MTYPE_SPD, _MTYPE_HPD):
        message += ": the matrix is not positive definite (a non-positive pivot)"
    raise PardisoError(message, error, name)


class PardisoCholesky:
    """Cholesky factors ``A = L L^H`` of one matrix, held by PARDISO.

    Construction runs the analysis and the numerical factorisation.

    Parameters
    ----------
    indptr, indices, data : numpy.ndarray
        The upper triangle of the matrix with its diagonal, as returned by
        :func:`upper_triangle`. ``data`` is float32, float64 (real SPD,
        ``mtype = 2``), complex64 or complex128 (HPD, ``mtype = 4``); the
        single precision types are factorised in single precision.
    n : int
        Order of the matrix.

    Attributes
    ----------
    threads : int
        The number of OpenMP threads of every phase of this factorization.

    Notes
    -----
    Every phase of a factorization -- the analysis, the numerical
    factorization, :meth:`refactor`, :meth:`solve` and the release -- runs on
    the number of threads PARDISO had at the construction (:attr:`threads`,
    from :func:`max_threads`; MKL's setting for the calling thread, restored
    after each call), whatever happens to the threading settings later. A
    numerical factorization on fewer threads than its analysis had crashed
    MKL 2026.3 with a segmentation fault, hung, or reported a positive
    definite matrix as not positive definite (from 16 threads to 15 already,
    and from 2 to 1).

    Raises
    ------
    PardisoError
        PARDISO failed, e.g. error ``-4`` in the factorization for a matrix
        that is not positive definite. The handle's memory is released.
    MemoryError
        PARDISO ran out of memory.
    RuntimeError
        The library is not available.
    """

    def __init__(self, indptr, indices, data, n):
        lib = _require()
        self._fn = lib.pardiso_64
        data = np.ascontiguousarray(data)
        if data.dtype not in (np.float32, np.float64, np.complex64, np.complex128):
            raise TypeError(f"PARDISO factorises float32/64 and complex64/128 values, got {data.dtype}")
        self.dtype = data.dtype
        self.n = int(n)
        self.mtype = _MTYPE_HPD if data.dtype.kind == "c" else _MTYPE_SPD
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int64)
        self.indices = np.ascontiguousarray(indices, dtype=np.int64)
        if self.indptr.shape != (self.n + 1,) or self.indices.shape != data.shape:
            raise ValueError("indptr, indices and data do not describe an n x n CSR matrix")
        self._a = data
        self._pt = np.zeros(64, dtype=np.int64)          # PARDISO's opaque handle
        self._iparm = _iparm(data.dtype in (np.float32, np.complex64))
        self._perm = np.zeros(1, dtype=np.int64)
        self._dummy = np.zeros(1, dtype=data.dtype)
        self._lock = threading.Lock()
        self._freed = False
        self.threads = max_threads()     # for every phase of this factorization
        self._release = weakref.finalize(
            self, _release, self._fn, self._pt, self._iparm, self.mtype, self.n,
            self.indptr, self.indices, self._perm, self._dummy, self.threads)
        self._release.atexit = False     # the process's memory goes back at exit anyway
        with self._lock:
            try:
                self._run(_ANALYSIS)
                self._run(_FACTORIZATION)
            except BaseException:
                self._free_locked()
                raise

    # ------------------------------------------------------------------ #
    def _run(self, phase, b=None, x=None, nrhs=1):
        b = self._dummy if b is None else b
        x = self._dummy if x is None else x
        error = _call(self._fn, self._pt, self._iparm, self.mtype, phase, self.n, self._a,
                      self.indptr, self.indices, self._perm, nrhs, b, x, self.threads)
        if error:
            _raise(error, phase, self.mtype)

    def _check(self):
        if self._freed:
            raise RuntimeError("the PARDISO factors were released")

    def _free_locked(self):
        self._freed = True
        self._release()

    # ------------------------------------------------------------------ #
    @property
    def freed(self):
        return self._freed

    @property
    def factor_nnz(self):
        """Non-zeros in the factor ``L`` (PARDISO's ``iparm[17]``)."""
        return int(self._iparm[17])

    @property
    def memory_bytes(self):
        """PARDISO's peak memory for the analysis, factorization and solves
        (``max(iparm[14], iparm[15] + iparm[16])`` kilobytes), in bytes."""
        p = self._iparm
        return 1024 * int(max(p[14], p[15] + p[16]))

    def refactor(self, data):
        """Numerical factorisation of new values of the same pattern (the
        analysis is reused). On failure the factors are released."""
        if np.iscomplexobj(data) and self.dtype.kind != "c":
            raise TypeError("complex values need complex factors")
        a = np.ascontiguousarray(data, dtype=self.dtype)
        if a.shape != self._a.shape:
            raise ValueError(f"refactor() needs {self._a.shape[0]} values, got {a.shape}")
        with self._lock:
            self._check()
            self._a = a
            try:
                self._run(_FACTORIZATION)
            except BaseException:
                self._free_locked()
                raise

    def solve(self, B):
        """``X = A^{-1} B`` for ``B`` of shape ``[K, n]`` (the right-hand sides as
        rows); returns a new ``[K, n]`` array of the factors' dtype. The matrix
        is Hermitian, so this is also the solve with ``A^H``."""
        if np.iscomplexobj(B) and self.dtype.kind != "c":
            raise TypeError("complex right-hand sides need complex factors")
        b = np.array(B, dtype=self.dtype, order="C", copy=True)
        if b.ndim != 2 or b.shape[1] != self.n:
            raise ValueError(f"B must have shape [K, {self.n}], got {b.shape}")
        x = np.empty_like(b)
        if b.shape[0] == 0:
            return x
        with self._lock:
            self._check()
            self._run(_SOLVE, b, x, nrhs=b.shape[0])
        return x

    def free(self):
        """Release PARDISO's memory now (idempotent)."""
        with self._lock:
            self._free_locked()
