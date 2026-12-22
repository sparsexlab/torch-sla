"""cuDSS factorisation reuse: ``CudssEngine``, ``CUDSS_CACHE`` and the rewired cuDSS paths.

Two halves:

* **On the CPU (CI)** the real binding is replaced by a functional stand-in
  (:class:`FakeCudss`). It implements the members of ``nvmath.bindings.cudss``
  the engine uses, reads the CSR arrays and the dense right-hand sides through
  the addresses it is given (ctypes), factorises with SciPy at FACTORIZATION
  (re-reading the value buffer, mirroring the lower triangle for the symmetric
  and Hermitian types, conjugated for the Hermitian ones), writes the solution
  through the address of ``x`` and logs every call. With it the engine, the
  cache and every rewired caller run on host tensors
  (``nvmath_backend._ALLOW_HOST_TENSORS``).
* **On CUDA with cuDSS** the same paths run against the real library.
"""
from __future__ import annotations

import ctypes
import enum
import gc
import itertools
import threading
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

import torch_sla
from torch_sla import CUDSS_CACHE, CudssError, CudssFactorizationError, SparseTensor
from torch_sla.backends import cudss_cache, is_cudss_available, nvmath_backend
from torch_sla.backends.nvmath_backend import CudssEngine, nvmath_factor_solve_many, nvmath_solve


# =====================================================================
# The stand-in binding
# =====================================================================

_NP_OF_VALUE_TYPE = {0: np.float32, 1: np.float64, 4: np.complex64, 5: np.complex128}


def _read(ptr, count, dtype):
    """``count`` values of ``dtype`` at address ``ptr`` (copied)."""
    dtype = np.dtype(dtype)
    raw = (ctypes.c_char * (count * dtype.itemsize)).from_address(ptr)
    return np.frombuffer(raw, dtype=dtype, count=count).copy()


def _write(ptr, array):
    array = np.ascontiguousarray(array)
    ctypes.memmove(ptr, array.ctypes.data, array.nbytes)


class FakeCudss:
    """A stand-in for ``nvmath.bindings.cudss`` that computes on the host."""

    class Phase(enum.IntEnum):
        REORDERING = 1
        SYMBOLIC_FACTORIZATION = 2
        ANALYSIS = 3
        FACTORIZATION = 4
        REFACTORIZATION = 8
        SOLVE = 1008

    class Layout(enum.IntEnum):
        COL_MAJOR = 0
        ROW_MAJOR = 1

    class IndexBase(enum.IntEnum):
        ZERO = 0
        ONE = 1

    class MatrixType(enum.IntEnum):
        GENERAL = 0
        SYMMETRIC = 1
        HERMITIAN = 2
        SPD = 3
        HPD = 4

    class MatrixViewType(enum.IntEnum):
        FULL = 0
        LOWER = 1
        UPPER = 2

    class DataParam(enum.IntEnum):
        INFO = 0
        LU_NNZ = 1
        NPIVOTS = 2
        MEMORY_ESTIMATES = 15

    class ConfigParam(enum.IntEnum):
        REORDERING_ALG = 0
        IR_N_STEPS = 5
        PIVOT_EPSILON = 7

    def __init__(self, estimate=4096):
        self.log = []
        self.live = {}                  # id -> kind of every object not destroyed yet
        self.objects = {}
        self._ids = itertools.count(1)
        self.estimate = estimate        # MEMORY_ESTIMATES entry 0: int, callable(n, nnz) or None
        self.raise_on = {}              # call name -> list of exceptions raised by the next calls
        self.forced_info = None         # INFO after FACTORIZATION; None: computed
        self.before = {}                # phase name -> callable run (once) before that phase
        self.lu_nnz_override = None     # value data_get reports for LU_NNZ; None: computed

    # -- helpers for the tests ---------------------------------------
    def mtype_map(self):
        lower, full = int(self.MatrixViewType.LOWER), int(self.MatrixViewType.FULL)
        M = self.MatrixType
        return {"general": (int(M.GENERAL), full), "symmetric": (int(M.SYMMETRIC), lower),
                "spd": (int(M.SPD), lower), "hermitian": (int(M.HERMITIAN), lower),
                "hpd": (int(M.HPD), lower)}

    def count(self, name, phase=None):
        if name == "execute":
            return sum(1 for e in self.log if e[0] == "execute" and (phase is None or e[1] == phase))
        return sum(1 for e in self.log if e[0] == name)

    def created(self, kind):
        return sum(1 for e in self.log if e[0] == "new" and e[1] == kind)

    def _new(self, kind, **state):
        ident = next(self._ids)
        self.live[ident] = kind
        self.objects[ident] = dict(kind=kind, **state)
        self.log.append(("new", kind, ident))
        return ident

    def _gone(self, ident, kind):
        assert self.live.get(ident) == kind, f"destroying {kind} {ident}, which is {self.live.get(ident)}"
        del self.live[ident]

    def _maybe_raise(self, name):
        pending = self.raise_on.get(name)
        if pending:
            raise pending.pop(0)

    # -- the binding ---------------------------------------------------
    def create(self):
        self._maybe_raise("create")
        h = self._new("handle")
        self.log.append(("create", h))
        return h

    def destroy(self, h):
        self._gone(h, "handle")
        self.log.append(("destroy", h))

    def set_stream(self, h, stream):
        self.log.append(("set_stream", h))

    def config_create(self):
        c = self._new("config", values={})
        self.log.append(("config_create", c))
        return c

    def config_destroy(self, c):
        self._gone(c, "config")
        self.log.append(("config_destroy", c))

    def data_create(self, h):
        assert self.live.get(h) == "handle"
        d = self._new("data", handle=h, pattern=None, lu=None, info=0, lu_nnz=0, n=None, nnz=None)
        self.log.append(("data_create", d))
        return d

    def data_destroy(self, h, d):
        assert self.live.get(h) == "handle", "data_destroy after destroy(handle)"
        self._gone(d, "data")
        self.log.append(("data_destroy", d))

    def get_config_param_dtype(self, param):
        return np.dtype(np.float64) if int(param) == int(self.ConfigParam.PIVOT_EPSILON) else np.dtype(np.int32)

    def config_set(self, config, param, ptr, nbytes):
        dtype = self.get_config_param_dtype(param)
        assert nbytes == dtype.itemsize, (nbytes, dtype)
        value = _read(ptr, 1, dtype)[0].item()
        self.objects[config]["values"][int(param)] = value
        self.log.append(("config_set", config, int(param), value))

    def matrix_create_csr(self, *args):
        if len(args) != 13:
            raise TypeError(f"matrix_create_csr() takes exactly 13 positional arguments ({len(args)} given)")
        m, n, nnz, crow, row_end, ccol, cval, offset_type, index_type, value_type, mtype, mview, base = args
        assert (m, row_end, int(offset_type), int(index_type), int(base)) == (n, 0, 10, 10, 0)
        ident = self._new("matrix", fmt="csr", n=int(n), nnz=int(nnz), crow=crow, ccol=ccol, cval=cval,
                          value_type=int(value_type), mtype=int(mtype), mview=int(mview))
        self.log.append(("matrix_create_csr", ident))
        return ident

    def matrix_create_dn(self, rows, cols, ld, ptr, value_type, layout):
        assert int(layout) == int(self.Layout.COL_MAJOR) and ld == rows
        self._maybe_raise("matrix_create_dn")
        ident = self._new("matrix", fmt="dn", rows=int(rows), cols=int(cols), ptr=ptr,
                          value_type=int(value_type))
        self.log.append(("matrix_create_dn", ident, int(rows), int(cols)))
        return ident

    def matrix_destroy(self, ident):
        self._gone(ident, "matrix")
        self.log.append(("matrix_destroy", ident))

    def execute(self, h, phase, config, data, A, x, b):
        name = self.Phase(int(phase)).name
        self.log.append(("execute", name, h, data))
        hook = self.before.pop(name, None)
        if hook is not None:
            hook()
        self._maybe_raise(name)
        for ident, kind in ((h, "handle"), (config, "config"), (data, "data"), (A, "matrix"),
                            (x, "matrix"), (b, "matrix")):
            assert self.live.get(ident) == kind, f"execute with a dead {kind}"
        st, mat = self.objects[data], self.objects[A]
        n, nnz = mat["n"], mat["nnz"]
        if name == "ANALYSIS":
            crow = _read(mat["crow"], n + 1, np.int32)
            ccol = _read(mat["ccol"], nnz, np.int32)
            assert crow[0] == 0 and crow[-1] == nnz and np.all(np.diff(crow) >= 0)
            assert np.all((ccol >= 0) & (ccol < n))
            st.update(pattern=(crow, ccol), lu=None, n=n, nnz=nnz)
        elif name == "FACTORIZATION":
            if st["pattern"] is None:
                raise RuntimeError("cuDSSError: INVALID_VALUE (FACTORIZATION before ANALYSIS)")
            crow, ccol = st["pattern"]
            vals = _read(mat["cval"], nnz, _NP_OF_VALUE_TYPE[mat["value_type"]])
            dense = self._effective(sp.csr_matrix((vals, ccol, crow), shape=(n, n)), mat)
            info = 0
            if self.forced_info is not None:
                info = self.forced_info
            elif mat["mtype"] in (int(self.MatrixType.SPD), int(self.MatrixType.HPD)):
                diag = dense.diagonal()
                if np.iscomplexobj(diag) and np.any(diag.imag != 0):
                    info = 2                # not Hermitian (cuDSS reports INFO = 2 here)
                else:
                    try:
                        np.linalg.cholesky(dense.toarray())
                    except np.linalg.LinAlgError:
                        info = 1
            st["lu"] = None
            if info == 0:
                try:
                    st["lu"] = spla.splu(dense.tocsc())
                    st["lu_nnz"] = int(st["lu"].L.nnz + st["lu"].U.nnz)
                except RuntimeError:
                    info = 2
            st["info"] = info
        elif name == "SOLVE":
            if st["lu"] is None:
                raise RuntimeError("cuDSSError: INVALID_VALUE (SOLVE without factors)")
            bd, xd = self.objects[b], self.objects[x]
            assert bd["rows"] == n and xd["rows"] == n and bd["cols"] == xd["cols"]
            dtype = _NP_OF_VALUE_TYPE[bd["value_type"]]
            K = bd["cols"]
            B = _read(bd["ptr"], n * K, dtype).reshape(K, n).T          # column-major [n, K]
            X = np.asarray(st["lu"].solve(np.asfortranarray(B))).reshape(n, K)
            _write(xd["ptr"], X.T.astype(dtype))
        else:  # pragma: no cover
            raise AssertionError(f"phase {name} is not used by the engine")

    def _effective(self, M, mat):
        """The matrix cuDSS factorises: the lower triangle mirrored for the LOWER view
        (conjugated for HERMITIAN / HPD; SPD reaches the binding with real values
        only, since the engine turns a complex SPD into HPD -- C21)."""
        if mat["mview"] != int(self.MatrixViewType.LOWER):
            return M.tocsr()
        lower, strict = sp.tril(M, k=0), sp.tril(M, k=-1)
        hermitian = mat["mtype"] in (int(self.MatrixType.HERMITIAN), int(self.MatrixType.HPD),
                                     int(self.MatrixType.SPD))
        return (lower + (strict.conj().T if hermitian else strict.T)).tocsr()

    def data_get(self, h, d, param, ptr, nbytes, written_ptr):
        assert written_ptr, "size_written must address a valid uint64"
        name = self.DataParam(int(param)).name
        self.log.append(("data_get", name))
        self._maybe_raise("data_get_" + name)
        st = self.objects[d]
        if name == "INFO":
            out = np.array([st["info"]], dtype=np.int32)
        elif name == "LU_NNZ":
            out = np.array([st["lu_nnz"] if self.lu_nnz_override is None else self.lu_nnz_override],
                           dtype=np.int64)
        elif name == "NPIVOTS":
            out = np.array([0], dtype=np.int32)
        else:
            out = np.zeros(16, dtype=np.uint64)
            est = self.estimate(st["n"], st["nnz"]) if callable(self.estimate) else self.estimate
            if est is None:
                raise RuntimeError("cuDSSError: NOT_SUPPORTED")
            out[0] = est
        assert nbytes >= out.nbytes, (name, nbytes, out.nbytes)
        _write(ptr, out)
        _write(written_ptr, np.array([out.nbytes], dtype=np.uint64))


@pytest.fixture
def fake(monkeypatch):
    """Install a fresh stand-in, allow host tensors, and give every test an empty cache."""
    binding = FakeCudss()
    monkeypatch.setattr(nvmath_backend, "_cudss", (binding, binding.mtype_map()))
    monkeypatch.setattr(nvmath_backend, "_csr_takes_offset_type", None)
    monkeypatch.setattr(nvmath_backend, "_ALLOW_HOST_TENSORS", True)
    saved = (CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans, CUDSS_CACHE.max_bytes)
    CUDSS_CACHE.clear()
    CUDSS_CACHE.enabled = True
    CUDSS_CACHE.set_limits(max_plans=8)
    CUDSS_CACHE.max_bytes = None
    CUDSS_CACHE.reset_stats()
    yield binding
    CUDSS_CACHE.clear()
    CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans = saved[0], saved[1]
    CUDSS_CACHE.max_bytes = saved[2]


# =====================================================================
# Test matrices: class-preserving maps theta -> A(theta)
# =====================================================================

KINDS = ["general", "symmetric", "spd", "hermitian", "hpd"]


def _kind_for(matrix_type, dtype):
    """The class of test matrix a matrix type is meant for. A complex "spd" is
    factorised as "hpd" (C21: cuDSS 0.8 given SPD with complex values solved
    another matrix without an error, job 4090682), so it gets an HPD matrix."""
    return "hpd" if (matrix_type == "spd" and dtype.is_complex) else matrix_type


def _pattern(n, seed=0, density=0.3, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(n, n, generator=g) < density
    mask = mask | mask.t() | torch.eye(n, dtype=torch.bool)
    idx = mask.nonzero()
    return idx[:, 0].to(device), idx[:, 1].to(device)


def _params(n, dtype, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(100 + seed)
    p = torch.rand(n, n, generator=g, dtype=torch.float64) - 0.5
    if dtype.is_complex:
        p = torch.complex(p, torch.rand(n, n, generator=g, dtype=torch.float64) - 0.5)
    return p.to(dtype=dtype, device=device)


def _dense_of(kind, P):
    """A dense matrix of the kind (diagonally dominant where definiteness is needed)."""
    n = P.shape[0]
    eye = torch.eye(n, dtype=P.dtype, device=P.device)
    if kind == "general":
        A = P + 3.0 * eye
    elif kind == "symmetric":
        A = P + P.transpose(0, 1) + (0.3 if not P.is_complex() else 0.3 + 0.5j) * eye
    elif kind == "hermitian":
        A = P + P.conj().transpose(0, 1) + 0.3 * eye
    else:  # spd / hpd
        A = P + P.conj().transpose(0, 1) + float(n) * eye
    return A


def _matrix(kind, n=10, dtype=torch.float64, seed=0, device="cpu", P=None):
    row, col = _pattern(n, seed, device=device)
    if P is None:
        P = _params(n, dtype, seed, device)
    A = _dense_of(kind, P)
    return A[row, col], row, col, n


def _dense(val, row, col, n):
    return torch.zeros(n, n, dtype=val.dtype, device=val.device).index_put_((row, col), val, accumulate=True)


def _rhs(n, dtype, K=None, seed=1, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    shape = (n,) if K is None else (n, K)
    b = torch.rand(*shape, generator=g, dtype=torch.float64) + 0.5
    if dtype.is_complex:
        b = torch.complex(b, torch.rand(*shape, generator=g, dtype=torch.float64))
    return b.to(dtype=dtype, device=device)


def _close(x, ref, tol=1e-10):
    x, ref = x.detach(), ref.detach()
    err = float((x - ref).abs().max() / ref.abs().max())
    assert err < tol, err


# =====================================================================
# Analysis and factorisation counts
# =====================================================================

def test_analysis_once_per_pattern_factorization_once_per_values(fake):
    val, row, col, n = _matrix("general")
    b = _rhs(n, val.dtype)
    for _ in range(3):
        x = nvmath_solve(val, row, col, (n, n), b, "general")
        _close(x, torch.linalg.solve(_dense(val, row, col, n), b))
    assert fake.count("execute", "ANALYSIS") == 1
    assert fake.count("execute", "FACTORIZATION") == 1
    assert fake.count("execute", "SOLVE") == 3

    # new values of the pattern: numeric phase only
    val2 = val * 1.5
    x = nvmath_solve(val2, row, col, (n, n), b, "general")
    _close(x, torch.linalg.solve(_dense(val2, row, col, n), b))
    assert fake.count("execute", "ANALYSIS") == 1
    assert fake.count("execute", "FACTORIZATION") == 2

    # equal values in another tensor: nothing
    nvmath_solve(val2.clone(), row.clone(), col.clone(), (n, n), b, "general")
    assert fake.count("execute", "FACTORIZATION") == 2

    # a COO array with duplicates (a pattern of its own: another nnz) ...
    zeros = torch.zeros_like(val2)
    dup_row, dup_col = torch.cat([row, row]), torch.cat([col, col])
    x = nvmath_solve(torch.cat([val2, zeros]), dup_row, dup_col, (n, n), b, "general")
    _close(x, torch.linalg.solve(_dense(val2, row, col, n), b))
    assert fake.count("execute", "ANALYSIS") == 2 and fake.count("execute", "FACTORIZATION") == 3
    # ... whose entries sum to the same CSR values when split differently
    nvmath_solve(torch.cat([zeros, val2]), dup_row, dup_col, (n, n), b, "general")
    assert fake.count("execute", "ANALYSIS") == 2 and fake.count("execute", "FACTORIZATION") == 3

    s = CUDSS_CACHE.stats()
    assert s["analyses"] == 2 and s["factorizations"] == 3 and s["solves"] == 7
    assert s["value_hits"] == 4 and s["pattern_misses"] == 2 and s["pattern_hits"] == 5
    assert s["plans"] == 2 == len(CUDSS_CACHE)
    assert set(s["bytes"]) == {"cpu"} and s["bytes"]["cpu"] > 0 and s["bytes"]["cuda:0"] == 0


def test_pattern_lookup_rules(fake):
    val, row, col, n = _matrix("general", n=9)
    b = _rhs(n, val.dtype)
    nvmath_solve(val, row, col, (n, n), b)                      # miss
    nvmath_solve(val, row, col, (n, n), b)                      # identity hit
    nvmath_solve(val, row.clone(), col.clone(), (n, n), b)      # equal copies: content hit
    assert CUDSS_CACHE.stats()["pattern_hits"] == 2
    assert fake.count("execute", "ANALYSIS") == 1

    # a different pattern with the same n and nnz: diagonal + (0, 1) against diagonal + (1, 0)
    diag = torch.arange(n)
    rows_a, cols_a = torch.cat([diag, torch.tensor([0])]), torch.cat([diag, torch.tensor([1])])
    rows_b, cols_b = torch.cat([diag, torch.tensor([1])]), torch.cat([diag, torch.tensor([0])])
    v = torch.cat([torch.full((n,), 2.0, dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)])
    analyses = fake.count("execute", "ANALYSIS")
    xa = nvmath_solve(v, rows_a, cols_a, (n, n), b)
    xb = nvmath_solve(v, rows_b, cols_b, (n, n), b)
    _close(xa, torch.linalg.solve(_dense(v, rows_a, cols_a, n), b))
    _close(xb, torch.linalg.solve(_dense(v, rows_b, cols_b, n), b))
    assert fake.count("execute", "ANALYSIS") == analyses + 2

    # the same matrix in another COO order is another pattern (exact comparison of the arrays)
    perm = torch.randperm(row.numel(), generator=torch.Generator().manual_seed(3))
    analyses = fake.count("execute", "ANALYSIS")
    _close(nvmath_solve(val[perm], row[perm], col[perm], (n, n), b),
           torch.linalg.solve(_dense(val, row, col, n), b))
    assert fake.count("execute", "ANALYSIS") == analyses + 1

    # index tensors modified in place (the version moves, the content differs)
    row3, col3 = row.clone(), col.clone()
    analyses = fake.count("execute", "ANALYSIS")
    nvmath_solve(val, row3, col3, (n, n), b)                    # content hit on the first plan
    assert fake.count("execute", "ANALYSIS") == analyses
    swap, back = torch.tensor([0, 1]), torch.tensor([1, 0])
    row3[swap], col3[swap] = row[back], col[back]
    val3 = val.clone()
    val3[swap] = val[back]
    _close(nvmath_solve(val3, row3, col3, (n, n), b), torch.linalg.solve(_dense(val, row, col, n), b))
    assert fake.count("execute", "ANALYSIS") == analyses + 1

    # int32 indices of the same pattern: another key
    analyses = fake.count("execute", "ANALYSIS")
    x = nvmath_solve(val, row.int(), col.int(), (n, n), b)
    _close(x, torch.linalg.solve(_dense(val, row, col, n), b))
    assert fake.count("execute", "ANALYSIS") == analyses + 1


@pytest.mark.parametrize("edit_kind", ["dot_data", "dot_data_reassign", "numpy"])
def test_pattern_lookup_detects_non_versioned_index_edits(fake, edit_kind):
    """Writes to row/col through ``.data`` or a shared NumPy buffer do not move
    ``_version``; ``CUDSS_CACHE`` must still verify index contents with
    ``torch.equal`` and rebuild the plan."""
    val, row0, col0, n = _matrix("general", n=9)
    b = _rhs(n, val.dtype)
    row = row0.clone()
    if edit_kind == "numpy":
        col_np = col0.numpy().copy()
        col = torch.from_numpy(col_np)
    else:
        col = col0.clone()
        col_np = None

    x1 = nvmath_solve(val, row, col, (n, n), b)
    _close(x1, torch.linalg.solve(_dense(val, row, col, n), b))
    analyses = fake.count("execute", "ANALYSIS")

    # Swap two entries' column indices (keeps all indices in range, changes pattern).
    swap_idx = int((row != col).nonzero()[0])
    new_c = (int(col[swap_idx].item()) + 1) % n
    if new_c == int(row[swap_idx].item()):
        new_c = (new_c + 1) % n
    if edit_kind == "dot_data":
        col.data[swap_idx] = new_c
    elif edit_kind == "dot_data_reassign":
        c_new = col.detach().clone()
        c_new[swap_idx] = new_c
        col.data = c_new
    else:
        col_np[swap_idx] = new_c

    x2 = nvmath_solve(val, row, col, (n, n), b)
    _close(x2, torch.linalg.solve(_dense(val, row, col, n), b))
    assert fake.count("execute", "ANALYSIS") == analyses + 1


def test_cudss_cache_mid_build_numpy_index_edit_is_not_cached(fake, monkeypatch):
    """If an index tensor changes through a shared NumPy buffer while a new
    plan is being analysed/factorised, the plan is not inserted into the cache."""
    val, row0, col0, n = _matrix("general", n=9)
    b = _rhs(n, val.dtype)
    row = row0.clone()
    col_np = col0.numpy().copy()
    col = torch.from_numpy(col_np)

    orig_factorize = CUDSS_CACHE._factorize
    mutated = False

    def mutating_factorize(engine):
        nonlocal mutated
        orig_factorize(engine)
        if not mutated:
            mutated = True
            k = int((row != col).nonzero()[0])
            col_np[k] = (int(col_np[k]) + 1) % n

    monkeypatch.setattr(CUDSS_CACHE, "_factorize", mutating_factorize)
    nvmath_solve(val, row, col, (n, n), b)
    assert len(CUDSS_CACHE) == 0
    assert CUDSS_CACHE.stats()["temporary"] >= 1


def test_forward_and_adjoint_general_plans_share_a_key_and_are_told_apart(fake):
    """A and A^H of a general matrix have equal keys (C4); identity comes first."""
    val, row, col, n = _matrix("general", n=8)
    b = _rhs(n, val.dtype)
    dense = _dense(val, row, col, n)
    for _ in range(2):
        x = nvmath_solve(val, row, col, (n, n), b)
        y = nvmath_solve(val, row, col, (n, n), b, adjoint=True)
        _close(x, torch.linalg.solve(dense, b))
        _close(y, torch.linalg.solve(dense.conj().t(), b))
    assert fake.count("execute", "ANALYSIS") == 2 and CUDSS_CACHE.stats()["plans"] == 2
    assert fake.count("execute", "FACTORIZATION") == 2


# =====================================================================
# Adjoint solves per matrix type
# =====================================================================

@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("kind", KINDS)
def test_adjoint_solves_per_type(fake, kind, dtype):
    # real "hermitian" / "hpd" are normalised to "symmetric" / "spd", complex "spd" to "hpd"
    val, row, col, n = _matrix(_kind_for(kind, dtype), n=11, dtype=dtype)
    dense = _dense(val, row, col, n)
    B = _rhs(n, dtype, K=3)
    x = nvmath_solve(val, row, col, (n, n), B, kind)
    _close(x, torch.linalg.solve(dense, B))
    analyses = fake.count("execute", "ANALYSIS")
    y = nvmath_solve(val, row, col, (n, n), B, kind, adjoint=True)
    _close(y, torch.linalg.solve(dense.conj().t(), B))
    expected_new = 1 if kind == "general" else 0       # only general needs the plan of A^H
    assert fake.count("execute", "ANALYSIS") == analyses + expected_new
    if kind != "general":
        assert fake.count("execute", "FACTORIZATION") == 1


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_engine_twin_for_general_adjoint(fake, dtype):
    val, row, col, n = _matrix("general", n=10, dtype=dtype)
    B = _rhs(n, dtype, K=2).t().contiguous()            # [K, n]
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
    eng.factorize()
    assert not eng.info()["has_twin"]
    Y = eng.solve(B, adjoint=True)
    dense = _dense(val, row, col, n)
    _close(Y.t(), torch.linalg.solve(dense.conj().t(), B.t()))
    info = eng.info()
    assert info["has_twin"] and info["device_memory_bytes"] > 0
    assert fake.count("execute", "ANALYSIS") == 2 and fake.count("execute", "FACTORIZATION") == 2
    eng.solve(B, adjoint=True)                          # twin reused
    assert fake.count("execute", "FACTORIZATION") == 2
    # new values: the twin is refactorised lazily, at the next adjoint solve
    val2 = val * (1.0 + 0.1 * torch.arange(val.numel(), dtype=torch.float64))
    assert eng.set_values(val2)
    eng.factorize()
    assert fake.count("execute", "FACTORIZATION") == 3
    Y2 = eng.solve(B, adjoint=True)
    assert fake.count("execute", "FACTORIZATION") == 4 and fake.count("execute", "ANALYSIS") == 2
    _close(Y2.t(), torch.linalg.solve(_dense(val2, row, col, n).conj().t(), B.t()))
    eng.free()
    assert not fake.live


def test_twin_failure_is_dropped_and_owner_stays_usable(fake):
    val, row, col, n = _matrix("general", n=8)
    B = _rhs(n, val.dtype, K=1).t().contiguous()
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
    eng.factorize()
    fake.raise_on["ANALYSIS"] = [RuntimeError("cuDSSError: INTERNAL_ERROR")]
    with pytest.raises(CudssError):
        eng.solve(B, adjoint=True)
    assert eng._twin is None and not eng.freed
    _close(eng.solve(B).t(), torch.linalg.solve(_dense(val, row, col, n), B.t()))
    # a twin whose SOLVE fails is dropped too
    eng.solve(B, adjoint=True)
    fake.raise_on["SOLVE"] = [RuntimeError("cuDSSError: EXECUTION_FAILED")]
    with pytest.raises(CudssError):
        eng.solve(B, adjoint=True)
    assert eng._twin is None and not eng.freed
    eng.solve(B, adjoint=True)
    eng.free()
    assert not fake.live


# =====================================================================
# Patterns, values and right-hand sides
# =====================================================================

def test_csr_pattern_with_trailing_empty_rows_and_duplicates(fake):
    n = 6
    row = torch.tensor([0, 2, 1, 0, 2, 1, 2])
    col = torch.tensor([0, 1, 1, 0, 2, 3, 1])
    val = torch.arange(1.0, 8.0, dtype=torch.float64)
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
    assert eng.crow.dtype == torch.int32 and eng.ccol.dtype == torch.int32
    assert eng.crow.tolist() == [0, 1, 3, 5, 5, 5, 5]               # rows 3..5 are empty
    assert eng.ccol.tolist() == [0, 1, 3, 1, 2]
    assert eng.cval.tolist() == [1.0 + 4.0, 3.0, 6.0, 2.0 + 7.0, 5.0]  # duplicates summed
    assert eng.nnz == 7 and eng.nnz_csr == 5
    eng.free()


def test_duplicates_are_summed_in_the_solve(fake):
    val, row, col, n = _matrix("general", n=9)
    third = val / 3
    v = torch.cat([third, third, third])
    r, c = torch.cat([row, row, row]), torch.cat([col, col, col])
    b = _rhs(n, val.dtype)
    _close(nvmath_solve(v, r, c, (n, n), b), torch.linalg.solve(_dense(val, row, col, n), b))


@pytest.mark.parametrize("bad", ["negative", "too_large_row", "too_large_col"])
def test_out_of_range_indices_raise(fake, bad):
    val, row, col, n = _matrix("general", n=5)
    row, col = row.clone(), col.clone()
    if bad == "negative":
        row[0] = -1
    elif bad == "too_large_row":
        row[0] = n
    else:
        col[-1] = n + 3
    with pytest.raises(ValueError, match="out of range"):
        CudssEngine.from_coo(val, row, col, (n, n), "general")
    with pytest.raises(ValueError):
        nvmath_solve(val, row, col, (n, n), _rhs(n, val.dtype))
    assert not fake.live


def test_validation_of_from_coo(fake):
    val, row, col, n = _matrix("general", n=5)
    with pytest.raises(ValueError):
        CudssEngine.from_coo(val, row, col, (n, n + 1), "general")
    with pytest.raises(ValueError):
        CudssEngine.from_coo(val[:-1], row, col, (n, n), "general")
    with pytest.raises(TypeError):
        CudssEngine.from_coo(val.to(torch.float16), row, col, (n, n), "general")
    with pytest.raises(TypeError):
        CudssEngine.from_coo(val, row.double(), col, (n, n), "general")
    with pytest.raises(ValueError):
        CudssEngine.from_coo(val[:0], row[:0], col[:0], (n, n), "general")
    with pytest.raises(ValueError):
        CudssEngine.from_coo(val, row, col, (n, n), "cholesky")
    with pytest.raises(ValueError):
        CudssEngine.from_coo(val, row, col, (n, n), "general", config={"NO_SUCH_PARAMETER": 1})
    assert not fake.live


def test_host_tensors_are_refused_without_the_flag(fake, monkeypatch):
    monkeypatch.setattr(nvmath_backend, "_ALLOW_HOST_TENSORS", False)
    val, row, col, n = _matrix("general", n=5)
    with pytest.raises(ValueError, match="cuDSS requires CUDA tensors"):
        CudssEngine.from_coo(val, row, col, (n, n), "general")
    with pytest.raises(ValueError, match="cuDSS requires CUDA tensors"):
        nvmath_solve(val, row, col, (n, n), _rhs(n, val.dtype))
    assert fake.count("create") == 0


def test_host_tensors_are_refused_without_any_binding():
    """No stand-in, no flag: a host tensor never reaches nvmath (CPU-only CI has none)."""
    assert nvmath_backend._ALLOW_HOST_TENSORS is False
    val, row, col, n = _matrix("general", n=4)
    with pytest.raises(ValueError, match="cuDSS requires CUDA tensors"):
        nvmath_solve(val, row, col, (n, n), _rhs(n, val.dtype))
    with pytest.raises(ValueError, match="cuDSS requires CUDA tensors"):
        CudssEngine.from_coo(val, row, col, (n, n), "general")
    with pytest.raises(ValueError, match="cuDSS requires CUDA tensors"):
        with CUDSS_CACHE.lease(val, row, col, (n, n), "general"):
            pass


def test_lazy_conjugate_bit_on_rhs_and_values(fake):
    val, row, col, n = _matrix("general", n=10, dtype=torch.complex128)
    b = _rhs(n, val.dtype)
    dense = _dense(val, row, col, n)
    assert b.conj().is_conj()
    _close(nvmath_solve(val, row, col, (n, n), b.conj()), torch.linalg.solve(dense, b.conj_physical()))
    B = _rhs(n, val.dtype, K=2)
    _close(nvmath_solve(val, row, col, (n, n), B.conj()), torch.linalg.solve(dense, B.conj_physical()))
    _close(nvmath_solve(val.conj(), row, col, (n, n), b), torch.linalg.solve(dense.conj(), b))
    # the lazy negative bit (the imaginary part of a conjugate view carries it)
    nb = (-b).conj().imag
    if nb.is_neg():
        real_val, rrow, rcol, rn = _matrix("general", n=n)
        _close(nvmath_solve(real_val, rrow, rcol, (rn, rn), nb),
               torch.linalg.solve(_dense(real_val, rrow, rcol, rn), nb.resolve_neg()))


def test_config_pairs_reach_config_set(fake):
    val, row, col, n = _matrix("general", n=6)
    b = _rhs(n, val.dtype)
    nvmath_solve(val, row, col, (n, n), b, config={"IR_N_STEPS": 2, "pivot_epsilon": 1e-9})
    sets = [e for e in fake.log if e[0] == "config_set"]
    assert sorted((p, v) for _, _, p, v in sets) == sorted(
        [(int(FakeCudss.ConfigParam.IR_N_STEPS), 2), (int(FakeCudss.ConfigParam.PIVOT_EPSILON), 1e-9)])
    # the configuration is part of the key
    nvmath_solve(val, row, col, (n, n), b, config=(("IR_N_STEPS", 2), ("PIVOT_EPSILON", 1e-9)))
    assert fake.count("execute", "ANALYSIS") == 1
    nvmath_solve(val, row, col, (n, n), b)
    assert fake.count("execute", "ANALYSIS") == 2


# =====================================================================
# Failures and the destroy sequence
# =====================================================================

def _indefinite(n=8, device="cpu"):
    """A symmetric, nonsingular, indefinite matrix: an SPD one with its diagonal negated."""
    val, row, col, n = _matrix("spd", n=n, device=device)
    val = val.clone()
    val[row == col] *= -1.0
    return val, row, col, n


def test_info_nonzero_raises_and_destroys(fake):
    val, row, col, n = _indefinite()
    b = _rhs(n, val.dtype)
    with pytest.raises(CudssFactorizationError, match="positive definite") as err:
        nvmath_solve(val, row, col, (n, n), b, "spd")
    assert err.value.info == 1 and err.value.matrix_type == "spd"
    assert isinstance(err.value, CudssError) and isinstance(err.value, RuntimeError)
    assert not fake.live and len(CUDSS_CACHE) == 0
    # the same matrix as symmetric works
    _close(nvmath_solve(val, row, col, (n, n), b, "symmetric"),
           torch.linalg.solve(_dense(val, row, col, n), b))


def test_info_nonzero_on_a_cached_plan_removes_it(fake):
    val, row, col, n = _matrix("spd", n=8)
    b = _rhs(n, val.dtype)
    nvmath_solve(val, row, col, (n, n), b, "spd")
    assert len(CUDSS_CACHE) == 1
    bad = val.clone()
    bad[row == col] *= -1.0
    with pytest.raises(CudssFactorizationError):
        nvmath_solve(bad, row, col, (n, n), b, "spd")
    assert len(CUDSS_CACHE) == 0 and not fake.live
    _close(nvmath_solve(val, row, col, (n, n), b, "spd"), torch.linalg.solve(_dense(val, row, col, n), b))


@pytest.mark.parametrize("phase", ["ANALYSIS", "FACTORIZATION", "SOLVE"])
def test_execute_exception_raises_cudss_error_and_destroys(fake, phase):
    val, row, col, n = _matrix("general", n=7)
    b = _rhs(n, val.dtype)
    fake.raise_on[phase] = [RuntimeError("cuDSSError: INTERNAL_ERROR (5)")]
    with pytest.raises(CudssError, match=phase) as err:
        nvmath_solve(val, row, col, (n, n), b)
    assert err.value.phase == phase
    assert isinstance(err.value.__cause__, RuntimeError)
    assert not fake.live and len(CUDSS_CACHE) == 0
    _close(nvmath_solve(val, row, col, (n, n), b), torch.linalg.solve(_dense(val, row, col, n), b))


def test_out_of_memory_is_not_wrapped(fake):
    val, row, col, n = _matrix("general", n=7)
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
    fake.raise_on["FACTORIZATION"] = [RuntimeError("cuDSSError: ALLOC_FAILED (2)")]
    with pytest.raises(RuntimeError, match="ALLOC_FAILED") as err:
        eng.factorize()
    assert not isinstance(err.value, CudssError)
    assert eng.freed and not fake.live


def test_out_of_memory_in_the_solve_phase_frees_and_is_not_retried(fake):
    val, row, col, n = _matrix("general", n=7)
    b = _rhs(n, val.dtype)
    nvmath_solve(val, row, col, (n, n), b)
    solves = fake.count("execute", "SOLVE")
    fake.raise_on["SOLVE"] = [RuntimeError("cuDSSError: ALLOC_FAILED (2)")]
    with pytest.raises(RuntimeError, match="ALLOC_FAILED") as err:
        nvmath_solve(val, row, col, (n, n), b)
    assert not isinstance(err.value, CudssError)
    assert fake.count("execute", "SOLVE") == solves + 1                 # no retry
    assert len(CUDSS_CACHE) == 0 and not fake.live and CUDSS_CACHE.stats()["oom_clears"] == 0
    # a failure while the dense descriptors of a solve are created frees the engine too
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
    eng.factorize()
    fake.raise_on["matrix_create_dn"] = [RuntimeError("cuDSSError: INVALID_VALUE")]
    with pytest.raises(CudssError, match="solve") as err:
        eng.solve(b[None])
    assert err.value.phase == "SOLVE" and eng.freed and not fake.live


def test_failed_setup_destroys_what_was_created(fake):
    val, row, col, n = _matrix("general", n=5)
    fake.raise_on["matrix_create_dn"] = [RuntimeError("cuDSSError: INVALID_VALUE")]
    with pytest.raises(CudssError):
        CudssEngine.from_coo(val, row, col, (n, n), "general")
    assert not fake.live


def test_every_create_has_its_destroy(fake):
    def assert_balanced():
        gc.collect()
        assert not fake.live, fake.live

    val, row, col, n = _matrix("general", n=6)
    b = _rhs(n, val.dtype)
    # free()
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
    eng.factorize()
    eng.solve(b[None])
    eng.free()
    eng.free()                                          # idempotent
    assert_balanced()
    order = [e[0] for e in fake.log if e[0] in ("matrix_destroy", "data_destroy", "config_destroy",
                                                "destroy")]
    assert order[-4:] == ["data_destroy", "config_destroy", "matrix_destroy", "destroy"]
    # clear()
    nvmath_solve(val, row, col, (n, n), b)
    assert fake.live
    CUDSS_CACHE.clear()
    assert_balanced()
    # eviction
    CUDSS_CACHE.set_limits(max_plans=1)
    nvmath_solve(val, row, col, (n, n), b)
    v2, r2, c2, _ = _matrix("general", n=6, seed=5)
    nvmath_solve(v2, r2, c2, (n, n), b)
    assert CUDSS_CACHE.stats()["evictions"] == 1 and len(CUDSS_CACHE) == 1
    CUDSS_CACHE.clear()
    assert_balanced()
    # a temporary engine
    CUDSS_CACHE.set_limits(max_plans=0)
    nvmath_solve(val, row, col, (n, n), b)
    assert CUDSS_CACHE.stats()["temporary"] == 1
    assert_balanced()
    # a failed factorisation
    CUDSS_CACHE.set_limits(max_plans=8)
    fake.forced_info = 3
    with pytest.raises(CudssFactorizationError):
        nvmath_solve(val, row, col, (n, n), b)
    assert_balanced()
    # the finaliser of an engine nobody freed
    fake.forced_info = None
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
    eng.factorize()
    del eng
    assert_balanced()


# =====================================================================
# Limits
# =====================================================================

def test_lru_and_max_plans(fake):
    systems = [_matrix("general", n=6, seed=s) for s in range(4)]
    b = _rhs(6, torch.float64)
    CUDSS_CACHE.set_limits(max_plans=2)
    for val, row, col, n in systems[:2]:
        nvmath_solve(val, row, col, (n, n), b)
    val0, row0, col0, _ = systems[0]
    nvmath_solve(val0, row0, col0, (6, 6), b)            # 0 is now most recently used
    val2, row2, col2, _ = systems[2]
    nvmath_solve(val2, row2, col2, (6, 6), b)            # evicts 1
    analyses = fake.count("execute", "ANALYSIS")
    nvmath_solve(val0, row0, col0, (6, 6), b)
    assert fake.count("execute", "ANALYSIS") == analyses             # 0 kept
    val1, row1, col1, _ = systems[1]
    nvmath_solve(val1, row1, col1, (6, 6), b)
    assert fake.count("execute", "ANALYSIS") == analyses + 1         # 1 was evicted
    assert len(CUDSS_CACHE) == 2


def test_byte_budget_per_device_and_set_limits(fake):
    GB = 10 ** 9
    fake.estimate = GB                       # stand-in estimate; the buffers add a few kB
    systems = [_matrix("general", n=6, seed=s) for s in range(3)]
    b = _rhs(6, torch.float64)
    for val, row, col, n in systems:
        nvmath_solve(val, row, col, (n, n), b)
    s = CUDSS_CACHE.stats()
    assert s["plans"] == 3 and 3 * GB < s["bytes"]["cpu"] < 3 * GB + 10 ** 6
    CUDSS_CACHE.set_limits(max_bytes=2 * GB + 10 ** 6)       # evicts at once, LRU first
    s = CUDSS_CACHE.stats()
    assert s["plans"] == 2 and s["evictions"] == 1 and s["bytes"]["cpu"] <= 2 * GB + 10 ** 6
    val0, row0, col0, _ = systems[0]
    analyses = fake.count("execute", "ANALYSIS")
    nvmath_solve(val0, row0, col0, (6, 6), b)
    assert fake.count("execute", "ANALYSIS") == analyses + 1           # system 0 was the LRU
    # an oversized plan is temporary
    CUDSS_CACHE.set_limits(max_bytes=GB - 1)
    assert len(CUDSS_CACHE) == 0 and not fake.live
    x = nvmath_solve(val0, row0, col0, (6, 6), b)
    _close(x, torch.linalg.solve(_dense(val0, row0, col0, 6), b))
    assert len(CUDSS_CACHE) == 0 and CUDSS_CACHE.stats()["temporary"] == 1 and not fake.live
    # validation
    for bad in (-1, 1.5, "8", True):
        with pytest.raises(ValueError):
            CUDSS_CACHE.set_limits(max_plans=bad)
        with pytest.raises(ValueError):
            CUDSS_CACHE.set_limits(max_bytes=bad)
    CUDSS_CACHE.set_limits()                                 # None leaves both unchanged
    assert CUDSS_CACHE.stats()["max_bytes"] == GB - 1 and CUDSS_CACHE.stats()["max_plans"] == 8
    with pytest.raises(ValueError):
        CUDSS_CACHE.set_limits(max_plans="auto")
    CUDSS_CACHE.set_limits(max_bytes="auto")                 # the automatic budget again
    assert CUDSS_CACHE.stats()["max_bytes"] is None and CUDSS_CACHE.max_bytes is None
    nvmath_solve(val0, row0, col0, (6, 6), b)                # unlimited on the host: kept
    assert len(CUDSS_CACHE) == 1


def test_unknown_memory_estimate_falls_back_to_factor_size(fake):
    val, row, col, n = _matrix("general", n=6)
    for estimate in (None, 2 ** 63):
        fake.estimate = estimate
        eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
        eng.factorize()
        info = eng.info()
        own = eng._own_bytes()
        assert info["factor_nnz"] > 0
        assert info["device_memory_bytes"] == info["factor_nnz"] * 8 + own
        eng.free()


def test_out_of_memory_retry(fake):
    systems = [_matrix("general", n=6, seed=s) for s in range(3)]
    b = _rhs(6, torch.float64)
    for val, row, col, n in systems[:2]:
        nvmath_solve(val, row, col, (n, n), b)
    fake.raise_on["FACTORIZATION"] = [RuntimeError("cuDSSError: ALLOC_FAILED (2)")]
    val, row, col, n = systems[2]
    x = nvmath_solve(val, row, col, (n, n), b)
    _close(x, torch.linalg.solve(_dense(val, row, col, n), b))
    s = CUDSS_CACHE.stats()
    assert s["oom_clears"] == 1 and s["plans"] == 1            # the idle plans were freed
    # a second failure propagates
    fake.raise_on["ANALYSIS"] = [RuntimeError("out of memory"), RuntimeError("cuDSSError: ALLOC_FAILED")]
    v3, r3, c3, _ = _matrix("general", n=6, seed=9)
    with pytest.raises(RuntimeError, match="ALLOC_FAILED"):
        nvmath_solve(v3, r3, c3, (6, 6), b)
    assert CUDSS_CACHE.stats()["oom_clears"] == 2


def test_disabled_cache_keeps_nothing(fake, monkeypatch):
    val, row, col, n = _matrix("general", n=7)
    b = _rhs(n, val.dtype)
    nvmath_solve(val, row, col, (n, n), b)
    CUDSS_CACHE.enabled = False                               # also clears
    assert len(CUDSS_CACHE) == 0 and not fake.live
    before = {p: fake.count("execute", p) for p in ("ANALYSIS", "FACTORIZATION", "SOLVE")}
    for _ in range(3):
        _close(nvmath_solve(val, row, col, (n, n), b), torch.linalg.solve(_dense(val, row, col, n), b))
    for p in before:
        assert fake.count("execute", p) == before[p] + 3
    assert len(CUDSS_CACHE) == 0 and not fake.live and CUDSS_CACHE.stats()["temporary"] == 3
    # the environment variable
    for value, enabled in (("0", False), ("FALSE", False), ("off", False), ("1", True), ("no", True)):
        monkeypatch.setenv("TORCH_SLA_CUDSS_CACHE", value)
        assert cudss_cache.CudssCache().enabled is enabled
    monkeypatch.delenv("TORCH_SLA_CUDSS_CACHE")
    assert cudss_cache.CudssCache().enabled is True


# =====================================================================
# Leases: re-entrancy, threads, the lock
# =====================================================================

def test_reentrant_lease_from_a_factor_solve_many_callback(fake):
    val, row, col, n = _matrix("general", n=8)
    dense = _dense(val, row, col, n)
    E = torch.eye(n, dtype=val.dtype)
    inner = []

    def build_rhs(i):
        # a solve of the same pattern from inside the lease
        inner.append(nvmath_solve(val * 2.0, row, col, (n, n), E[:, i]))
        return E[:, 2 * i:2 * i + 2], (2 * i, 2 * i + 2)

    out = torch.empty(n, n, dtype=val.dtype)

    def gather(X, meta):
        out[:, meta[0]:meta[1]] = X

    nvmath_factor_solve_many(val, row, col, (n, n), build_rhs, n // 2, gather)
    _close(out, torch.linalg.inv(dense))
    for i, x in enumerate(inner):
        _close(x, torch.linalg.solve(2.0 * dense, E[:, i]))
    assert CUDSS_CACHE.stats()["temporary"] == n // 2 and len(CUDSS_CACHE) == 1
    assert sum(1 for kind in fake.live.values() if kind == "handle") == 1   # only the cached plan
    calls = len(fake.log)
    nvmath_factor_solve_many(val, row, col, (n, n), build_rhs, 0, gather)   # nothing happens
    assert len(fake.log) == calls and len(inner) == n // 2


def test_lock_is_not_held_while_a_lease_body_runs(fake):
    val, row, col, n = _matrix("general", n=6)
    got = []

    def try_lock():
        ok = nvmath_backend._LOCK.acquire(timeout=5)
        got.append(ok)
        if ok:
            nvmath_backend._LOCK.release()

    with CUDSS_CACHE.lease(val, row, col, (n, n), "general") as engine:
        t = threading.Thread(target=try_lock)
        t.start()
        t.join()
        assert engine.generation == 1
    assert got == [True]


def test_two_threads_one_pattern_different_values(fake):
    val, row, col, n = _matrix("general", n=10)
    b = _rhs(n, val.dtype)
    errors = []

    def worker(scale):
        try:
            v = val * scale
            ref = torch.linalg.solve(_dense(v, row, col, n), b)
            for _ in range(25):
                _close(nvmath_solve(v, row, col, (n, n), b), ref)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(s,)) for s in (1.0, 3.0)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    CUDSS_CACHE.clear()
    gc.collect()
    assert not fake.live


# =====================================================================
# Inference mode
# =====================================================================

def test_engine_and_cache_with_inference_tensors(fake):
    val, row, col, n = _matrix("general", n=7)
    b = _rhs(n, val.dtype)
    with torch.inference_mode():
        vi, ri, ci = val.clone(), row.clone(), col.clone()
        eng = CudssEngine.from_coo(vi, ri, ci, (n, n), "general")
        eng.factorize()
        x = nvmath_solve(vi, ri, ci, (n, n), b)
        x2 = nvmath_solve(vi, ri, ci, (n, n), b)                 # hit by content
    assert not eng.cval.is_inference() and not eng.crow.is_inference()
    assert eng.set_values(val * 2.0)                            # updated outside the block
    eng.factorize()
    _close(eng.solve(b[None])[0], torch.linalg.solve(_dense(val * 2.0, row, col, n), b))
    _close(x, torch.linalg.solve(_dense(val, row, col, n), b))
    torch.testing.assert_close(x2, x)
    assert fake.count("execute", "ANALYSIS") == 2                # the engine + one cached plan
    x3 = nvmath_solve(val, row, col, (n, n), b)                 # normal tensors, same pattern
    assert fake.count("execute", "ANALYSIS") == 2
    torch.testing.assert_close(x3, x)
    eng.free()


# =====================================================================
# Engine state rules
# =====================================================================

def test_engine_state_rules(fake):
    val, row, col, n = _matrix("general", n=6)
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
    B = _rhs(n, val.dtype)[None]
    assert eng.generation == 0 and eng.dirty and not eng.freed
    assert fake.count("execute") == 0                       # from_coo runs no phase
    with pytest.raises(RuntimeError, match="factoris"):
        eng.solve(B)
    eng.factorize()
    assert eng.generation == 1 and not eng.dirty
    assert eng.set_values(val.clone()) is False
    assert eng.set_values(val * 2) is True and eng.dirty
    with pytest.raises(RuntimeError, match="factorize"):
        eng.solve(B)
    eng.factorize()
    assert eng.generation == 2
    for bad in (B.t(), B.float(), B[:, :-1]):
        with pytest.raises(ValueError):
            eng.solve(bad)
    with pytest.raises(ValueError):
        eng.set_values(val[:-1])
    with pytest.raises(ValueError):
        eng.set_values(val.float())
    assert eng.solve(B[:0]).shape == (0, n)
    solves = fake.count("execute", "SOLVE")
    eng.solve(B[:0])
    assert fake.count("execute", "SOLVE") == solves
    info = eng.info()
    assert set(info) == {"matrix_type", "n", "nnz", "factor_nnz", "npivots", "device_memory_bytes",
                         "generation", "analysis_seconds", "factorization_seconds", "has_twin"}
    assert info["generation"] == 2 and isinstance(info["device_memory_bytes"], int)
    assert info["npivots"] == 0 and info["factor_nnz"] > 0 and info["analysis_seconds"] >= 0
    eng.free()
    with pytest.raises(RuntimeError, match="freed"):
        eng.solve(B)
    with pytest.raises(RuntimeError):
        eng.factorize()


def test_matrix_type_normalisation(fake):
    val, row, col, n = _matrix("spd", n=6)
    assert CudssEngine.from_coo(val, row, col, (n, n), "hermitian").matrix_type == "symmetric"
    assert CudssEngine.from_coo(val, row, col, (n, n), "HPD").matrix_type == "spd"
    cval = val.to(torch.complex128)
    assert CudssEngine.from_coo(cval, row, col, (n, n), "spd").matrix_type == "hpd"     # C21
    assert CudssEngine.from_coo(cval, row, col, (n, n), "hermitian").matrix_type == "hermitian"
    gc.collect()


def test_complex_spd_is_factorised_as_hpd(fake):
    """C21: complex values with "spd" reach cuDSS as MatrixType HPD (LOWER view); a
    complex symmetric matrix typed "spd" then raises; factorize() still rejects "spd"."""
    val, row, col, n = _matrix("hpd", n=6, dtype=torch.complex128)
    b = _rhs(n, val.dtype)
    x = nvmath_solve(val, row, col, (n, n), b, "spd")
    _close(x, torch.linalg.solve(_dense(val, row, col, n), b))
    csr = [fake.objects[e[1]] for e in fake.log if e[0] == "matrix_create_csr"][-1]
    assert csr["mtype"] == int(FakeCudss.MatrixType.HPD)
    assert csr["mview"] == int(FakeCudss.MatrixViewType.LOWER)
    sval, srow, scol, _ = _matrix("symmetric", n=6, dtype=torch.complex128)
    with pytest.raises(CudssFactorizationError) as err:
        nvmath_solve(sval, srow, scol, (n, n), b, "spd")
    assert err.value.matrix_type == "hpd"
    with pytest.raises(ValueError, match="hpd"):
        SparseTensor(val, row, col, (n, n)).factorize("spd")


# =====================================================================
# The rewired autograd functions on the stand-in
# =====================================================================

def _loss(x, dtype):
    w = torch.linspace(-1.0, 2.0, x.shape[0], dtype=torch.float64, device=x.device).to(dtype)
    if x.dim() == 2:
        w = w[:, None]
    s = (x * w).sum()
    return s.abs() ** 2 if dtype.is_complex else s ** 2


def _check_grads(solve_fn, kind, dtype, n=9, K=None, device="cpu"):
    """Gradients of a real loss w.r.t. the matrix parameters and b, against a dense reference."""
    P = _params(n, dtype, device=device).requires_grad_(True)
    b = _rhs(n, dtype, K=K, device=device).requires_grad_(True)
    val, row, col, _ = _matrix(kind, n=n, dtype=dtype, P=P, device=device)
    gP, gb = torch.autograd.grad(_loss(solve_fn(val, row, col, (n, n), b), dtype), [P, b])
    val_r, _, _, _ = _matrix(kind, n=n, dtype=dtype, P=P)
    x_ref = torch.linalg.solve(_dense(val_r, row, col, n), b)
    rP, rb = torch.autograd.grad(_loss(x_ref, dtype), [P, b])
    _close(gP, rP, 1e-9)
    _close(gb, rb, 1e-9)


_FN = {
    "lu": (torch_sla.linear_solve.SparseLinearSolveCuDSSLU, "general"),
    "cholesky": (torch_sla.linear_solve.SparseLinearSolveCuDSSCholesky, "spd"),
    "ldlt": (torch_sla.linear_solve.SparseLinearSolveCuDSSLDLT, "symmetric"),
}


@pytest.mark.parametrize("K", [None, 2])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("method", ["lu", "cholesky", "ldlt"])
def test_cudss_autograd_functions_on_the_stand_in(fake, method, dtype, K):
    fn, kind = _FN[method]
    kind = _kind_for(kind, dtype)         # complex Cholesky: an HPD matrix
    _check_grads(lambda v, r, c, s, b: fn.apply(v, r, c, s, b), kind, dtype, K=K)
    analyses = fake.count("execute", "ANALYSIS")
    _check_grads(lambda v, r, c, s, b: fn.apply(v, r, c, s, b), kind, dtype, K=K)
    assert fake.count("execute", "ANALYSIS") == analyses       # second round: plans reused


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("matrix_type", ["auto", "general", "symmetric", "spd", "hermitian", "hpd"])
def test_generic_cudss_function_per_matrix_type(fake, matrix_type, dtype):
    kind = _kind_for({"auto": "general"}.get(matrix_type, matrix_type), dtype)
    if kind in ("hermitian", "hpd") and not dtype.is_complex:
        kind = "symmetric" if kind == "hermitian" else "spd"
    fn = torch_sla.linear_solve.SparseLinearSolveCuDSS
    _check_grads(lambda v, r, c, s, b: fn.apply(v, r, c, s, b, matrix_type), kind, dtype)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("method", ["cudss_lu", "cudss_cholesky", "cudss_ldlt"])
def test_batch_same_layout_cudss_branches(fake, method, dtype):
    kind = _kind_for({"cudss_lu": "general", "cudss_cholesky": "spd", "cudss_ldlt": "symmetric"}[method],
                     dtype)
    n, batch = 8, 3
    Ps = [_params(n, dtype, seed=s).requires_grad_(True) for s in range(batch)]
    row, col = _pattern(n)
    vals = torch.stack([_dense_of(kind, P)[row, col] for P in Ps])
    B = torch.stack([_rhs(n, dtype, seed=s) for s in range(batch)]).requires_grad_(True)
    X = torch_sla.batch_solve.BatchSparseLinearSolveSameLayout.apply(vals, row, col, (n, n), B, method,
                                                                    1e-10, 100)
    grads = torch.autograd.grad(_loss(X.reshape(-1), dtype), Ps + [B])
    vals_ref = torch.stack([_dense_of(kind, P)[row, col] for P in Ps])     # a graph of its own
    refs = torch.stack([torch.linalg.solve(_dense(vals_ref[i], row, col, n), B[i])
                        for i in range(batch)])
    _close(X, refs)
    ref_grads = torch.autograd.grad(_loss(refs.reshape(-1), dtype), Ps + [B])
    for g, r in zip(grads, ref_grads):
        _close(g, r, 1e-9)
    # one analysis for the batch (and one for A^H with LU)
    assert fake.count("execute", "ANALYSIS") == (2 if kind == "general" else 1)


def test_batch_same_layout_cudss_needs_cuda(fake, monkeypatch):
    # The gate applies while the stand-in's flag is off (PR 2, P4: with the flag
    # on, the cudss_* methods reach the stand-in on host tensors).
    monkeypatch.setattr(nvmath_backend, "_ALLOW_HOST_TENSORS", False)
    val, row, col, n = _matrix("general", n=5)
    with pytest.raises(ValueError, match="CUDA"):
        torch_sla.spsolve_batch_same_layout(val[None], row, col, (n, n), _rhs(n, val.dtype)[None],
                                            method="cudss_lu")


def test_det_adjoint_backward_through_factor_solve_many(fake):
    from torch_sla.sparse_tensor.autograd import DetAdjoint
    val, row, col, n = _matrix("general", n=7)
    val = val.clone().requires_grad_(True)
    d = DetAdjoint.apply(val, row, col, (n, n), torch.device("cpu"), True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)          # the dense fallback warns
        (g,) = torch.autograd.grad(d, val)
    v2 = val.detach().clone().requires_grad_(True)
    d_ref = torch.linalg.det(_dense(v2, row, col, n))
    (g_ref,) = torch.autograd.grad(d_ref, v2)
    _close(d.detach(), d_ref.detach())
    _close(g, g_ref, 1e-9)
    assert fake.count("execute", "ANALYSIS") == 1 and fake.count("execute", "SOLVE") >= 1


# =====================================================================
# SparseFactorization on the cuDSS engine (stand-in)
# =====================================================================

def _cudss_factorization(A, matrix_type):
    fac = torch_sla.SparseFactorization.__new__(torch_sla.SparseFactorization)
    fac._setup(A, matrix_type, "cudss", device_checks=False)
    return fac


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("kind", ["general", "symmetric", "hpd"])
def test_sparse_factorization_cudss_core_on_the_stand_in(fake, kind, dtype):
    if kind == "hpd" and not dtype.is_complex:
        kind = "spd"
    n = 9
    P = _params(n, dtype).requires_grad_(True)
    val, row, col, _ = _matrix(kind, n=n, dtype=dtype, P=P)
    fac = _cudss_factorization(SparseTensor(val, row, col, (n, n)), kind)
    assert fac.backend == "cudss" and fac.generation == 1
    b = _rhs(n, dtype, K=2).requires_grad_(True)
    dense = _dense(val.detach(), row, col, n)
    for adjoint in (False, True):
        x = fac.solve(b, adjoint=adjoint)
        op = dense.conj().t() if adjoint else dense
        _close(x.detach(), torch.linalg.solve(op, b.detach()))
        gP, gb = torch.autograd.grad(_loss(x, dtype), [P, b], retain_graph=True)
        val_r, _, _, _ = _matrix(kind, n=n, dtype=dtype, P=P)
        d = _dense(val_r, row, col, n)
        x_ref = torch.linalg.solve(d.conj().t() if adjoint else d, b)
        rP, rb = torch.autograd.grad(_loss(x_ref, dtype), [P, b])
        _close(gP, rP, 1e-9)
        _close(gb, rb, 1e-9)
    assert fac.info()["has_twin"] is (kind == "general")
    # refactor: always the numeric phase, generation +1, stale graphs
    x = fac.solve(b)
    factorizations = fake.count("execute", "FACTORIZATION")
    fac.refactor(val.detach().clone())
    assert fac.generation == 2 and fake.count("execute", "FACTORIZATION") == factorizations + 1
    with pytest.raises(RuntimeError, match="refactored"):
        _loss(x, dtype).backward()
    fac.free()
    assert fac.freed
    gc.collect()
    assert not fake.live
    # the private engines of a SparseFactorization never touch the cache's counters
    s = CUDSS_CACHE.stats()
    assert (s["analyses"], s["factorizations"], s["solves"], s["plans"]) == (0, 0, 0, 0)


def test_a_differentiated_solve_keeps_its_factorization_alive(fake):
    n = 7
    P = _params(n, torch.float64).requires_grad_(True)
    val, row, col, _ = _matrix("general", n=n, P=P)
    b = _rhs(n, torch.float64)
    x = _cudss_factorization(SparseTensor(val, row, col, (n, n)), "general").solve(b)
    gc.collect()                                   # the object is gone, its factors are not
    (g,) = torch.autograd.grad(_loss(x, torch.float64), P)
    val_r, _, _, _ = _matrix("general", n=n, P=P)
    (r,) = torch.autograd.grad(_loss(torch.linalg.solve(_dense(val_r, row, col, n), b), torch.float64), P)
    _close(g, r, 1e-9)
    del x
    gc.collect()
    assert not fake.live


def test_sparse_factorization_oom_retry_builds_a_new_engine(fake):
    val, row, col, n = _matrix("general", n=8)
    fac = _cudss_factorization(SparseTensor(val, row, col, (n, n)), "general")
    old = fac._core.engine
    fake.raise_on["FACTORIZATION"] = [RuntimeError("cuDSSError: ALLOC_FAILED (2)")]
    fac.refactor(val * 2.0)
    assert fac.generation == 2 and fac._core.engine is not old and old.freed
    assert CUDSS_CACHE.stats()["oom_clears"] == 1
    b = _rhs(n, val.dtype)
    _close(fac.solve(b), torch.linalg.solve(_dense(val * 2.0, row, col, n), b))
    # a failing factorisation frees the object
    fake.forced_info = 4
    with pytest.raises(CudssFactorizationError):
        fac.refactor(val)
    assert fac.freed
    with pytest.raises(RuntimeError):
        fac.solve(b)
    gc.collect()
    assert not fake.live
    # out of memory twice: the rebuild fails as well and the object is freed
    fake.forced_info = None
    fac = _cudss_factorization(SparseTensor(val, row, col, (n, n)), "general")
    fake.raise_on["FACTORIZATION"] = [RuntimeError("cuDSSError: ALLOC_FAILED (2)"),
                                      RuntimeError("cuDSSError: ALLOC_FAILED (2)")]
    with pytest.raises(RuntimeError, match="ALLOC_FAILED"):
        fac.refactor(val * 3.0)
    assert fac.freed and fac._core.row is None
    gc.collect()
    assert not fake.live


def test_a_failed_solve_releases_the_factorization(fake):
    n = 7
    P = _params(n, torch.float64).requires_grad_(True)
    val, row, col, _ = _matrix("general", n=n, P=P)
    fac = _cudss_factorization(SparseTensor(val, row, col, (n, n)), "general")
    assert fac._values is val
    fake.raise_on["SOLVE"] = [RuntimeError("cuDSSError: EXECUTION_FAILED (7)")]
    with pytest.raises(CudssError):
        fac.solve(_rhs(n, torch.float64))
    assert fac.freed and fac._values is None and fac._core.row is None
    gc.collect()
    assert not fake.live


# =====================================================================
# Exports
# =====================================================================

def test_exports():
    assert torch_sla.CUDSS_CACHE is cudss_cache.CUDSS_CACHE
    assert issubclass(torch_sla.CudssFactorizationError, torch_sla.CudssError)
    assert issubclass(torch_sla.CudssError, RuntimeError)
    for name in ("SparseFactorization", "CUDSS_CACHE", "CudssError", "CudssFactorizationError"):
        assert name in torch_sla.__all__


# =====================================================================
# Validation, counting, eviction and release order
# =====================================================================

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_inplace_write_inside_inference_mode_moves_the_version(device):
    """A PyTorch fact the identity shortcut relies on (measured in job 4091185): an
    in-place write to an ordinary tensor inside ``torch.inference_mode()`` moves its
    version counter, so the cache sees it like any other in-place write."""
    t = torch.arange(6, device=device)
    ops = (lambda u: u.__setitem__(0, 3), lambda u: u.add_(1),
           lambda u: u.copy_(u.flip(0).clone()),
           lambda u: u.index_put_((torch.tensor([1], device=device),), torch.tensor([7], device=device)))
    for op in ops:
        v0 = t._version
        with torch.inference_mode():
            op(t)
        assert t._version != v0 and not t.is_inference()


def test_index_tensors_written_inside_inference_mode_are_not_mistaken(fake):
    """The plan of the old pattern is not handed out after the index tensors were
    permuted in place inside an inference block, neither inside nor after it."""
    val, row, col, n = _matrix("general", n=8)
    b = _rhs(n, val.dtype)
    ref = torch.linalg.solve(_dense(val, row, col, n), b)
    nvmath_solve(val, row, col, (n, n), b)
    analyses = fake.count("execute", "ANALYSIS")
    perm = torch.randperm(val.numel(), generator=torch.Generator().manual_seed(5))
    with torch.inference_mode():
        row.copy_(row[perm].clone())
        col.copy_(col[perm].clone())
        x_in = nvmath_solve(val[perm], row, col, (n, n), b)
    x_out = nvmath_solve(val[perm], row, col, (n, n), b)
    _close(x_in, ref)
    _close(x_out, ref)
    assert fake.count("execute", "ANALYSIS") == analyses + 1


def test_index_validation_checks_all_bounds_dtypes_and_shapes(fake):
    val, row, col, n = _matrix("general", n=5)
    bad_col = col.clone()
    bad_col[0] = -1
    with pytest.raises(ValueError, match="out of range"):
        CudssEngine.from_coo(val, row, bad_col, (n, n), "general")
    for name in ("uint16", "uint32", "uint64"):
        dt = getattr(torch, name, None)
        try:
            unsigned = row.to(dt) if dt is not None else None
        except (RuntimeError, TypeError):
            unsigned = None                     # this torch cannot make such a tensor
        if unsigned is None:
            continue
        with pytest.raises(TypeError):
            CudssEngine.from_coo(val, unsigned, col, (n, n), "general")
    for shape in ((5.0, 5.0), (True, True), ("5", "5")):
        with pytest.raises(ValueError):
            CudssEngine.from_coo(val, row, col, shape, "general")
    assert fake.count("create") == 0


def test_config_values_are_checked_and_mapping_order_ignores_case(fake):
    val, row, col, n = _matrix("general", n=5)
    for config in ({"IR_N_STEPS": True}, {"IR_N_STEPS": 1.5}, {"IR_N_STEPS": 2 ** 40},
                   {"PIVOT_EPSILON": "small"}, {"PIVOT_EPSILON": True}):
        with pytest.raises(ValueError):
            CudssEngine.from_coo(val, row, col, (n, n), "general", config=config)
    assert fake.count("create") == 0
    b = _rhs(n, val.dtype)
    nvmath_solve(val, row, col, (n, n), b, config={"ir_n_steps": 1, "PIVOT_EPSILON": 1e-9})
    nvmath_solve(val, row, col, (n, n), b, config={"IR_N_STEPS": 1, "pivot_epsilon": 1e-9})
    assert fake.count("execute", "ANALYSIS") == 1


def test_eviction_prefers_unleased_plans(fake):
    systems = [_matrix("general", n=6, seed=s) for s in range(3)]
    b = _rhs(6, torch.float64)
    CUDSS_CACHE.set_limits(max_plans=2)
    v0, r0, c0, _ = systems[0]
    with CUDSS_CACHE.lease(v0, r0, c0, (6, 6), "general") as e0:       # the oldest plan, leased
        for v, r, c, _ in systems[1:]:
            nvmath_solve(v, r, c, (6, 6), b)
        assert not e0.freed and len(CUDSS_CACHE) == 2
    analyses = fake.count("execute", "ANALYSIS")
    nvmath_solve(v0, r0, c0, (6, 6), b)
    assert fake.count("execute", "ANALYSIS") == analyses             # the leased plan was kept
    v1, r1, c1, _ = systems[1]
    nvmath_solve(v1, r1, c1, (6, 6), b)
    assert fake.count("execute", "ANALYSIS") == analyses + 1         # the unleased one went


def test_refused_calls_cost_no_analysis_and_count_no_miss(fake):
    val, row, col, n = _matrix("general", n=6)
    s0 = CUDSS_CACHE.stats()
    with pytest.raises(ValueError):
        nvmath_solve(val, row, col, (n, n), _rhs(n, torch.complex128))        # b of another dtype
    bad = row.clone()
    bad[0] = n
    with pytest.raises(ValueError):
        nvmath_solve(val, bad, col, (n, n), _rhs(n, val.dtype))               # from_coo refuses
    with pytest.raises(ValueError):
        nvmath_solve(val, bad, col, (n, n), _rhs(n, val.dtype), "auto")       # before the detection
    assert fake.count("execute") == 0 and fake.count("create") == 0
    s1 = CUDSS_CACHE.stats()
    assert s1["pattern_misses"] == s0["pattern_misses"] and s1["plans"] == 0
    # n_chunks <= 0 returns before anything else
    assert nvmath_factor_solve_many(None, None, None, None, None, 0, None) is None
    # an out-of-memory retry counts the lease once
    fake.raise_on["FACTORIZATION"] = [RuntimeError("cuDSSError: ALLOC_FAILED (2)")]
    nvmath_solve(val, row, col, (n, n), _rhs(n, val.dtype))
    s2 = CUDSS_CACHE.stats()
    assert s2["pattern_misses"] - s1["pattern_misses"] == 1 and s2["oom_clears"] - s1["oom_clears"] == 1


def test_twin_solves_are_counted_and_charged(fake):
    fake.estimate = 10_000
    val, row, col, n = _matrix("general", n=7)
    B = _rhs(n, val.dtype)[None]
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
    eng.factorize()
    eng.solve(B, adjoint=True)
    assert eng.n_solves == 1
    eng.free()
    with CUDSS_CACHE.lease(val, row, col, (n, n), "general") as engine:
        before = CUDSS_CACHE.stats()
        engine.solve(B, adjoint=True)
    after = CUDSS_CACHE.stats()
    assert after["solves"] == before["solves"] + 1
    assert after["bytes"]["cpu"] > before["bytes"]["cpu"] + 10_000     # the twin's estimate counted


def test_an_oversized_plan_copies_no_index_tensor(fake, monkeypatch):
    made = []
    entry_class = cudss_cache._Entry

    def counting_entry(*args, **kwargs):
        made.append(1)
        return entry_class(*args, **kwargs)

    monkeypatch.setattr(cudss_cache, "_Entry", counting_entry)
    CUDSS_CACHE.set_limits(max_bytes=1)
    val, row, col, n = _matrix("general", n=6)
    nvmath_solve(val, row, col, (n, n), _rhs(n, val.dtype))
    assert made == [] and CUDSS_CACHE.stats()["temporary"] == 1


def test_index_tensors_changed_while_a_plan_is_built_make_it_temporary(fake):
    val, row, col, n = _matrix("general", n=6)
    b = _rhs(n, val.dtype)
    fake.before["ANALYSIS"] = lambda: row.add_(0)       # an in-place write while it is built
    _close(nvmath_solve(val, row, col, (n, n), b), torch.linalg.solve(_dense(val, row, col, n), b))
    s = CUDSS_CACHE.stats()
    assert s["temporary"] == 1 and s["plans"] == 0 and not fake.live


def test_negative_lu_nnz_means_unknown(fake):
    fake.lu_nnz_override = -1
    fake.estimate = None
    val, row, col, n = _matrix("general", n=6)
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
    eng.factorize()
    info = eng.info()
    assert info["factor_nnz"] is None and info["device_memory_bytes"] == eng._own_bytes()
    eng.free()


def test_a_failed_solve_destroys_its_descriptors_before_the_engine(fake):
    val, row, col, n = _matrix("general", n=6)
    eng = CudssEngine.from_coo(val, row, col, (n, n), "general")
    eng.factorize()
    mark = len(fake.log)
    fake.raise_on["SOLVE"] = [RuntimeError("cuDSSError: EXECUTION_FAILED (7)")]
    with pytest.raises(CudssError):
        eng.solve(_rhs(n, val.dtype)[None])
    log = fake.log[mark:]
    created = {e[1] for e in log if e[0] == "matrix_create_dn"}
    destroyed = [e[1] for e in log if e[0] == "matrix_destroy"]
    assert set(destroyed[:2]) == created and len(created) == 2
    names = [e[0] for e in log]
    assert names.index("data_destroy") > max(i for i, e in enumerate(log)
                                              if e[0] == "matrix_destroy" and e[1] in created)
    assert eng.freed and not fake.live


# =====================================================================
# On CUDA with the real cuDSS
# =====================================================================

needs_cudss = pytest.mark.skipif(not (torch.cuda.is_available() and is_cudss_available()),
                                 reason="needs CUDA and cuDSS (nvmath-python)")


@pytest.fixture
def real_cache():
    saved = (CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans, CUDSS_CACHE.max_bytes)
    CUDSS_CACHE.clear()
    CUDSS_CACHE.enabled = True
    CUDSS_CACHE.set_limits(max_plans=8)
    CUDSS_CACHE.max_bytes = None
    CUDSS_CACHE.reset_stats()
    yield CUDSS_CACHE
    CUDSS_CACHE.clear()
    CUDSS_CACHE.enabled, CUDSS_CACHE.max_plans = saved[0], saved[1]
    CUDSS_CACHE.max_bytes = saved[2]


def _laplacian(m, device="cuda", dtype=torch.float64):
    """7-point 3-D Laplacian + 0.1 I on an m^3 grid (SPD)."""
    idx = torch.arange(m ** 3, device=device).reshape(m, m, m)
    rows, cols = [idx.flatten()], [idx.flatten()]
    vals = [torch.full((m ** 3,), 6.1, dtype=torch.float64, device=device)]
    for d in range(3):
        a, c = idx.narrow(d, 0, m - 1).flatten(), idx.narrow(d, 1, m - 1).flatten()
        rows += [a, c]
        cols += [c, a]
        vals += [torch.full((a.numel(),), -1.0, dtype=torch.float64, device=device)] * 2
    return torch.cat(vals).to(dtype), torch.cat(rows), torch.cat(cols), m ** 3


@needs_cudss
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("kind", KINDS)
def test_cuda_engine_solves_and_adjoints(real_cache, kind, dtype):
    if kind in ("hermitian", "hpd") and not dtype.is_complex:
        pytest.skip("normalised to symmetric / spd on real data (covered by the hermitian-types test)")
    val, row, col, n = _matrix(_kind_for(kind, dtype), n=40, dtype=dtype, device="cuda")
    dense = _dense(val, row, col, n)
    B = _rhs(n, dtype, K=3, device="cuda")
    # forward error in single precision: LDL^H in complex64 reached 1.1e-4 here
    tol = 1e-3 if dtype in (torch.float32, torch.complex64) else 1e-10
    _close(nvmath_solve(val, row, col, (n, n), B, kind), torch.linalg.solve(dense, B), tol)
    _close(nvmath_solve(val, row, col, (n, n), B, kind, adjoint=True),
           torch.linalg.solve(dense.conj().t(), B), tol)
    eng = CudssEngine.from_coo(val, row, col, (n, n), kind)
    eng.factorize()
    _close(eng.solve(B.t(), adjoint=True).t(), torch.linalg.solve(dense.conj().t(), B), tol)
    eng.free()


@needs_cudss
def test_cuda_counters_across_repeated_solves_and_solve_batch(real_cache):
    val, row, col, n = _laplacian(12)
    A = SparseTensor(val, row, col, (n, n))
    b = torch.ones(n, dtype=torch.float64, device="cuda")
    for _ in range(3):
        A.solve(b, backend="cudss", method="cholesky")
    s = real_cache.stats()
    assert s["analyses"] == 1 and s["factorizations"] == 1 and s["solves"] == 3 and s["value_hits"] == 2
    vals = torch.stack([val * (1 + 0.1 * i) for i in range(4)])
    X = A.solve_batch(vals, b.expand(4, n).contiguous(), backend="cudss", method="cholesky")
    s = real_cache.stats()
    assert s["analyses"] == 1 and s["factorizations"] == 1 + 3      # vals[0] equals the cached values
    for i in range(4):
        r = SparseTensor(vals[i], row, col, (n, n)) @ X[i] - b
        assert float(r.abs().max()) < 1e-10
    assert set(s["bytes"]) == {str(val.device)}


@needs_cudss
def test_cuda_backward_after_the_forward_plan_was_evicted(real_cache):
    val, row, col, n = _laplacian(8)
    v = val.clone().requires_grad_(True)
    b = torch.ones(n, dtype=torch.float64, device="cuda", requires_grad=True)
    x = SparseTensor(v, row, col, (n, n)).solve(b, backend="cudss", method="lu")
    real_cache.clear()
    x.pow(2).sum().backward()
    v2 = val.clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    torch.linalg.solve(_dense(v2, row, col, n), b2).pow(2).sum().backward()
    _close(v.grad, v2.grad, 1e-9)
    _close(b.grad, b2.grad, 1e-9)


@needs_cudss
def test_cuda_memory_returns_after_free_and_clear(real_cache):
    val, row, col, n = _laplacian(30)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free0, _ = torch.cuda.mem_get_info()
    fac = SparseTensor(val, row, col, (n, n)).factorize("spd")
    held = fac.info()["device_memory_bytes"]
    assert held > 0
    fac.free()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free1, _ = torch.cuda.mem_get_info()
    assert free0 - free1 < 0.1 * held + 2 ** 20, (free0, free1, held)
    nvmath_solve(val, row, col, (n, n), torch.ones(n, dtype=torch.float64, device="cuda"), "spd")
    assert real_cache.stats()["bytes"][str(val.device)] > 0
    real_cache.clear()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free2, _ = torch.cuda.mem_get_info()
    assert free0 - free2 < 0.1 * held + 2 ** 20, (free0, free2, held)


@needs_cudss
@pytest.mark.parametrize("matrix_type", ["hermitian", "hpd"])
def test_cuda_hermitian_types_on_real_matrices(real_cache, matrix_type):
    val, row, col, n = _laplacian(8)
    b = torch.linspace(0.0, 1.0, n, dtype=torch.float64, device="cuda")
    x = nvmath_solve(val, row, col, (n, n), b, matrix_type)
    _close(x, torch.linalg.solve(_dense(val, row, col, n), b))
    fac = SparseTensor(val, row, col, (n, n)).factorize(matrix_type)
    _close(fac.solve(b), x, 1e-10)
    fac.free()


@needs_cudss
def test_cuda_solve_with_lazily_conjugated_rhs(real_cache):
    val, row, col, n = _matrix("general", n=50, dtype=torch.complex128, device="cuda")
    A = SparseTensor(val, row, col, (n, n))
    b = _rhs(n, torch.complex128, device="cuda")
    ref = torch.linalg.solve(_dense(val, row, col, n), b.conj_physical())
    for method in ("lu", None):
        kwargs = {"backend": "cudss"} if method is None else {"backend": "cudss", "method": method}
        _close(A.solve(b.conj(), **kwargs), ref)


@needs_cudss
@pytest.mark.parametrize("K", [None, 3])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("method", ["lu", "cholesky", "ldlt"])
def test_cuda_cudss_autograd_functions(real_cache, method, dtype, K):
    fn, kind = _FN[method]
    kind = _kind_for(kind, dtype)         # complex Cholesky: an HPD matrix (C21)
    _check_grads(lambda v, r, c, s, b: fn.apply(v, r, c, s, b), kind, dtype, n=30, K=K, device="cuda")
    analyses = real_cache.stats()["analyses"]
    _check_grads(lambda v, r, c, s, b: fn.apply(v, r, c, s, b), kind, dtype, n=30, K=K, device="cuda")
    assert real_cache.stats()["analyses"] == analyses


@needs_cudss
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("matrix_type", ["auto", "general", "symmetric", "spd", "hermitian", "hpd"])
def test_cuda_generic_cudss_function_per_matrix_type(real_cache, matrix_type, dtype):
    kind = _kind_for({"auto": "general"}.get(matrix_type, matrix_type), dtype)
    if kind in ("hermitian", "hpd") and not dtype.is_complex:
        kind = "symmetric" if kind == "hermitian" else "spd"
    fn = torch_sla.linear_solve.SparseLinearSolveCuDSS
    _check_grads(lambda v, r, c, s, b: fn.apply(v, r, c, s, b, matrix_type), kind, dtype, n=30,
                 device="cuda")


@needs_cudss
def test_cuda_cholesky_of_an_indefinite_matrix_raises(real_cache):
    val, row, col, n = _indefinite(n=40, device="cuda")
    with pytest.raises(CudssFactorizationError):
        nvmath_solve(val, row, col, (n, n), torch.ones(n, dtype=torch.float64, device="cuda"), "spd")
    assert len(real_cache) == 0


@needs_cudss
def test_cuda_det_backward_uses_the_cache(real_cache):
    val, row, col, n = _matrix("general", n=30, device="cuda")
    v = val.clone().requires_grad_(True)
    d = SparseTensor(v, row, col, (n, n)).det()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)          # the dense fallback warns
        d.backward()
    v2 = val.clone().requires_grad_(True)
    torch.linalg.det(_dense(v2, row, col, n)).backward()
    _close(v.grad, v2.grad, 1e-8)


@needs_cudss
def test_cuda_complex_spd_means_hpd(real_cache):
    """C21: complex values typed spd are factorised as Hermitian positive definite.
    cuDSS 0.8 given the type SPD with complex values solved another matrix without an
    error (job 4090682); torch-sla 0.4.1 passed method="cholesky" on unchanged."""
    val, row, col, n = _matrix("hpd", n=40, dtype=torch.complex128, device="cuda")
    b = _rhs(n, torch.complex128, device="cuda")
    ref = torch.linalg.solve(_dense(val, row, col, n), b)
    A = SparseTensor(val, row, col, (n, n))
    _close(A.solve(b, backend="cudss", method="cholesky"), ref)
    _close(nvmath_solve(val, row, col, (n, n), b, "spd"), ref)
    _close(torch_sla.linear_solve.SparseLinearSolveCuDSS.apply(val, row, col, (n, n), b, "spd"), ref)
    X = torch_sla.spsolve_batch_same_layout(val[None], row, col, (n, n), b[None], method="cudss_cholesky")
    _close(X[0], ref)
    sval, srow, scol, _ = _matrix("symmetric", n=40, dtype=torch.complex128, device="cuda")
    with pytest.raises(CudssFactorizationError):
        nvmath_solve(sval, srow, scol, (n, n), b, "spd")


@needs_cudss
def test_cuda_index_tensors_written_inside_inference_mode_are_not_mistaken(real_cache):
    val, row, col, n = _matrix("general", n=30, device="cuda")
    b = _rhs(n, val.dtype, device="cuda")
    ref = torch.linalg.solve(_dense(val, row, col, n), b)
    nvmath_solve(val, row, col, (n, n), b)
    analyses = real_cache.stats()["analyses"]
    perm = torch.randperm(val.numel(), generator=torch.Generator().manual_seed(5)).cuda()
    with torch.inference_mode():
        row.copy_(row[perm].clone())
        col.copy_(col[perm].clone())
        x_in = nvmath_solve(val[perm], row, col, (n, n), b)
    x_out = nvmath_solve(val[perm], row, col, (n, n), b)
    _close(x_in, ref)
    _close(x_out, ref)
    assert real_cache.stats()["analyses"] == analyses + 1


@needs_cudss
def test_cuda_dot_data_index_edit_is_detected(real_cache):
    """On CUDA, editing index tensors via ``.data`` without moving ``_version``
    must miss the cached plan and solve the updated matrix accurately."""
    val, row0, col0, n = _matrix("general", n=20, device="cuda")
    row = row0.clone()
    col = col0.clone()
    b = _rhs(n, val.dtype, device="cuda")

    x1 = nvmath_solve(val, row, col, (n, n), b)
    _close(x1, torch.linalg.solve(_dense(val, row, col, n), b))
    analyses = real_cache.stats()["analyses"]

    k = int((row != col).nonzero()[0].item())
    new_c = (int(col[k].item()) + 1) % n
    if new_c == int(row[k].item()):
        new_c = (new_c + 1) % n
    col.data[k] = new_c

    x2 = nvmath_solve(val, row, col, (n, n), b)
    _close(x2, torch.linalg.solve(_dense(val, row, col, n), b))
    assert real_cache.stats()["analyses"] == analyses + 1
