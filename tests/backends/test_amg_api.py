"""``torch_sla.amg``: algebraic multigrid set up once, applied as an object.

The object applies one fixed V-cycle on the device and in the dtype of the
matrix; ``solve(..., preconditioner="amg")`` and the AMG fields of
``PreconditionerConfig`` go through it. The checks are properties of the
operator (symmetry, the spectrum of ``B A``, repeatability) and of the API,
never an iteration count of a particular platform. Argument checking runs
without PyAMG; the hierarchies need PyAMG, the AmgX backend torch-amgx and
CUDA: those tests skip cleanly when they are missing.
"""
from __future__ import annotations

import copy
import gc
import importlib.util
import json
import os
import pickle
import sys
import threading
import time
import warnings
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

import torch_sla
from torch_sla import AMGPreconditioner, PreconditionerConfig, SparseTensor, amg, solve
from torch_sla.backends import amgx_backend, is_amgx_available, is_pyamg_available
from torch_sla.backends.pyamg_backend import PyAMGHierarchy
from torch_sla.backends.pytorch_backend import CachedSparseMatrix, pcg_solve_optimized
from torch_sla.multigrid import AMGX_CONFIG, _amgx_config_string

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from test_pyamg_cycle import coo, jump, lagrange, poisson  # noqa: E402

needs_pyamg = pytest.mark.skipif(
    not is_pyamg_available(),
    reason="pyamg is an optional dependency; install with `pip install pyamg`.")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
needs_amgx = pytest.mark.skipif(not is_amgx_available(),
                                reason="torch-amgx is an optional dependency; needs CUDA")

DT = torch.float64


def cuda_randn(n, seed):
    return torch.randn(n, dtype=DT, device="cuda",
                       generator=torch.Generator(device="cuda").manual_seed(seed))


def full_basis(M, n, device="cpu"):
    """The matrix of the linear map ``M`` (column j = M(e_j)), in float64 on the CPU."""
    return M(torch.eye(n, dtype=DT, device=device)).cpu()


def spectrum(A, B):
    """Eigenvalues of ``B A`` (``B`` SPD): those of ``L^T A L`` with ``B = L L^T``."""
    L = torch.linalg.cholesky((B + B.T) / 2)
    return torch.linalg.eigvalsh(L.T @ torch.from_numpy(A.toarray()) @ L)


# ---------------------------------------------------------------------- #
# Arguments (no PyAMG needed)
# ---------------------------------------------------------------------- #
def test_invalid_arguments_raise_before_any_setup():
    A = poisson(4)
    val, row, col, shape = coo(A)
    with pytest.raises(ValueError, match="backend"):
        amg(A, backend="hypre")
    with pytest.raises(ValueError, match="square"):
        amg(sp.random(4, 5, density=0.5, format="csr"))
    with pytest.raises(ValueError, match="batched"):
        amg(SparseTensor(torch.stack([val, val]), row, col, (2,) + shape))
    for dtype in (torch.int64, torch.float16, torch.bfloat16):
        with pytest.raises(TypeError, match="float32, float64, complex64 and complex128"):
            amg((torch.ones(3, dtype=dtype), torch.arange(3), torch.arange(3), (3, 3)))
    with pytest.raises(TypeError, match="matrix-free"):
        amg(lambda x: x)
    with pytest.raises(TypeError, match="does not take config"):
        amg(A, backend="pyamg", config={})
    with pytest.raises(ValueError, match="PyAMG's own cycle"):
        amg(A, backend="pyamg", presmoother="gauss_seidel")
    with pytest.raises(ValueError, match="method"):
        amg(A, backend="pyamg", method="classical")
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="sweeps"):
            amg(A, backend="pyamg", sweeps=bad)
    with pytest.raises(ValueError, match="smoother"):
        amg(A, backend="pyamg", smoother="gauss_seidel")
    with pytest.raises(ValueError, match="omega"):
        amg(A, backend="pyamg", omega=0.0)
    with pytest.raises(ValueError, match="strength"):
        amg(A, backend="pyamg", strength=-0.1)
    for bad in (-1, 2 ** 32, 1.5, True, "0"):
        with pytest.raises(ValueError, match="seed"):
            amg(A, backend="pyamg", seed=bad)
    with pytest.raises(ValueError, match="CUDA"):
        amg(A, backend="amgx")
    with pytest.raises(TypeError, match="does not take sweeps"):
        amg(A, backend="amgx", sweeps=2)


def test_amgx_configuration():
    default = json.loads(_amgx_config_string())
    assert default["config_version"] == 2
    assert default["solver"]["smoother"] == {"scope": "smoother", "solver": "JACOBI_L1"}
    # one cycle, never fewer: no residual-based stopping
    assert (default["solver"]["max_iters"], default["solver"]["tolerance"]) == (1, 0.0)
    assert (default["solver"]["presweeps"], default["solver"]["postsweeps"]) == (1, 1)

    updated = json.loads(_amgx_config_string({"presweeps": 2, "postsweeps": 2}))
    assert updated["solver"] == {**default["solver"], "presweeps": 2, "postsweeps": 2}
    assert AMGX_CONFIG["presweeps"] == 1
    with pytest.raises(TypeError):
        AMGX_CONFIG["presweeps"] = 2  # read-only

    complete = {"config_version": 2, "solver": {"solver": "PCG", "max_iters": 10}}
    assert json.loads(_amgx_config_string(complete)) == complete
    text = "config_version=2, solver=AMG, max_iters=1"
    assert _amgx_config_string(text) == text
    with pytest.raises(ValueError, match="config_version"):
        _amgx_config_string("solver=AMG")
    with pytest.raises(TypeError, match="config"):
        _amgx_config_string(3)


def test_private_amgx_preconditioner_defaults_to_the_fixed_cycle(monkeypatch):
    """Called with its defaults, the private factory builds the fixed cycle
    of ``amg(A, backend="amgx")`` (torch-amgx's preset stopped at an absolute
    residual of 1e-3); a configuration string passes through unchanged."""
    seen = []
    monkeypatch.setattr(amgx_backend, "_build_or_lookup_solver",
                        lambda *args, config_str: seen.append(config_str))
    val, row, col, shape = coo(poisson(4))
    amgx_backend.amgx_preconditioner(val, row, col, shape)
    assert seen == [_amgx_config_string()]
    if importlib.util.find_spec("torch_amgx") is not None:   # the presets need torch-amgx
        text = json.dumps({"config_version": 2, "solver": {"solver": "AMG", "max_iters": 2}})
        amgx_backend.amgx_preconditioner(val, row, col, shape, method=text)
        amgx_backend.amgx_preconditioner(val, row, col, shape, tol=1e-3, maxiter=1)
        assert seen[1] == text and "tolerance=0.001" in seen[2]


def test_preconditioner_config_amg_options():
    # no strength by default: amg() takes the default of the method
    assert PreconditionerConfig(kind="amg").amg_options() == {"method": "ruge_stuben"}
    assert PreconditionerConfig(amg_coarsening="smoothed_aggregation").amg_options() == {
        "method": "smoothed_aggregation"}
    cfg = PreconditionerConfig(kind="amg", amg_strength=0.5, amg_smoother="jacobi",
                               amg_coarsening="smoothed_aggregation")
    assert cfg.amg_options() == {"method": "smoothed_aggregation", "strength": 0.5,
                                 "smoother": "jacobi"}
    assert PreconditionerConfig(amg_strength=0).amg_options()["strength"] == 0
    for bad in (-0.5, float("nan"), float("inf"), True, "0.25"):
        with pytest.raises(ValueError, match="amg_strength"):
            PreconditionerConfig(kind="amg", amg_strength=bad).amg_options()
    with pytest.warns(FutureWarning, match="gauss_seidel"):
        assert "smoother" not in PreconditionerConfig(amg_smoother="gauss_seidel").amg_options()
    with pytest.raises(ValueError, match="amg_smoother"):
        PreconditionerConfig(amg_smoother="sor").amg_options()
    with pytest.raises(ValueError, match="amg_coarsening"):
        PreconditionerConfig(amg_coarsening="aggregation").amg_options()


def test_auto_backend_is_pyamg_on_the_cpu(monkeypatch):
    monkeypatch.setattr(amgx_backend, "is_amgx_available", lambda: True)
    from torch_sla.multigrid import _resolve_backend
    assert _resolve_backend("auto", torch.ones(2, dtype=DT)) == "pyamg"


# ---------------------------------------------------------------------- #
# The PyAMG backend
# ---------------------------------------------------------------------- #
@needs_pyamg
def test_amg_applies_the_cycle_of_the_hierarchy():
    """``amg(A)`` is the PyAMG hierarchy's cycle with its defaults: same bits."""
    A = jump(16)
    r = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(0))
    M = amg(A)
    assert isinstance(M, AMGPreconditioner) and M.backend == "pyamg"
    assert torch.equal(M(r), PyAMGHierarchy.from_coo(*coo(A))(r))


@needs_pyamg
def test_matrix_formats_give_the_same_preconditioner():
    A = poisson(12)
    val, row, col, shape = coo(A)
    r = torch.randn(shape[0], dtype=DT, generator=torch.Generator().manual_seed(1))
    reference = amg(A)(r)
    torch_coo = torch.sparse_coo_tensor(torch.stack([row, col]), val, shape)
    for matrix in (SparseTensor(val, row, col, shape), (val, row, col, shape), A.tocoo(),
                   torch_coo, torch_coo.to_sparse_csr(), torch_coo.to_dense()):
        assert torch.allclose(amg(matrix)(r), reference, rtol=0, atol=1e-14), type(matrix)


@needs_pyamg
@pytest.mark.parametrize("name", ["jump", "q6-2d"])
def test_cycle_is_spd_and_repeatable(name):
    """A symmetric positive definite cycle, also where point Jacobi made it
    indefinite (high order), and two applications give the same bits."""
    A = jump(12) if name == "jump" else lagrange(3, 6, 2)
    M = amg(A)
    B = full_basis(M, A.shape[0])
    assert (B - B.T).abs().max() <= 1e-12 * B.abs().max()
    lam = spectrum(A, B)
    assert lam.min() > 0 and lam.max() <= 1 + 1e-8
    r = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(2))
    assert torch.equal(M(r), M(r))


@needs_pyamg
def test_blocks_dtypes_and_no_graph():
    A = poisson(10)
    n = A.shape[0]
    M = amg(A)
    r = torch.randn(n, 3, dtype=DT, generator=torch.Generator().manual_seed(3))
    Z = M(r)
    for j in range(3):
        assert torch.allclose(Z[:, j], M(r[:, j]), rtol=0, atol=1e-14)
    assert M(torch.zeros(n, 0, dtype=DT)).shape == (n, 0)
    # the input is moved to the dtype of A; no autograd graph
    x = r[:, 0].float().requires_grad_()
    z = M(x)
    assert z.dtype == DT and not z.requires_grad
    # a float32 matrix gives a float32 cycle
    val, row, col, shape = coo(A)
    M32 = amg((val.float(), row, col, shape))
    assert M32.dtype == torch.float32 and M32(r[:, 0]).dtype == torch.float32
    with pytest.raises(ValueError, match=r"\[100\]"):
        M(torch.ones(n + 1, dtype=DT))
    with pytest.raises(TypeError):
        M(np.ones(n))


@needs_pyamg
def test_options_reach_pyamg_and_are_reported():
    A = poisson(16)
    M = amg(A, backend="pyamg", method="smoothed_aggregation", strength=0.0, max_coarse=10,
            smoother="jacobi", sweeps=2)
    info = M.info()
    assert info["options"] == {"method": "smoothed_aggregation", "strength": 0.0,
                               "max_levels": 10, "max_coarse": 10, "smoother": "jacobi",
                               "omega": 2.0 / 3.0, "sweeps": 2, "seed": 0, "block_size": 1,
                               "near_null_space": None}
    assert info["levels"][0] == 256 and info["levels"][-1] <= 10 and len(info["levels"]) >= 3
    assert info["levels"] == [int(L.A.shape[0]) for L in M._impl.levels]
    assert info["operator_complexity"] == sum(info["nnz"]) / info["nnz"][0] > 1
    assert info["grid_complexity"] == sum(info["levels"]) / 256
    assert info["coarse_solver"] == "dense inverse"
    assert M._impl.num_pre_smooth == M._impl.num_post_smooth == 2
    assert M._impl.method == "smoothed_aggregation" and M._impl.smoother == "jacobi"
    assert info["setup_time"] >= 0 and "levels=" in repr(M)
    # PyAMG's default thresholds; a PyAMG strength option and PyAMG's own options pass through
    assert amg(A).options["strength"] == 0.25
    assert amg(A, method="smoothed_aggregation").options["strength"] == 0.0
    S = amg(A, strength=("classical", {"theta": 0.5}), CF=("RS", {"second_pass": True}))
    assert S.options["strength"] == ("classical", {"theta": 0.5})
    assert S.options["CF"] == ("RS", {"second_pass": True})


@needs_pyamg
def test_setups_are_reproducible():
    """PyAMG's smoothed aggregation draws random vectors (its spectral radius
    estimates): two setups give the same cycle, and the caller's NumPy random
    sequence is not disturbed."""
    A = lagrange(3, 4, 2)
    r = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(9))
    np.random.seed(1)
    expected = np.random.rand(3)
    np.random.seed(1)
    cycles = [amg(A, method="smoothed_aggregation")(r) for _ in range(2)]
    assert np.array_equal(np.random.rand(3), expected)
    assert torch.equal(cycles[0], cycles[1])
    assert torch.equal(amg(A, CF="PMIS")(r), amg(A, CF="PMIS")(r))


def _same_state(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


@needs_pyamg
def test_seed_option():
    """``seed`` is the seed of NumPy's global random state during the setup;
    ``None`` draws from the caller's random sequence."""
    A = lagrange(3, 4, 2)
    r = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(9))
    sa = dict(method="smoothed_aggregation")
    assert amg(A, **sa).options["seed"] == 0 and amg(A, seed=None).options["seed"] is None
    for seed in (0, 7):
        np.random.seed(seed)
        before = np.random.get_state()
        caller = amg(A, seed=None, **sa)(r)
        assert not _same_state(np.random.get_state(), before)  # the setup drew from it
        np.random.seed(123)
        assert torch.equal(amg(A, seed=seed, **sa)(r), caller)


@needs_pyamg
def test_seeded_setups_are_thread_safe(monkeypatch):
    """Setups in several threads at once give the hierarchy of a setup alone,
    and leave the caller's NumPy random state as it was. A delay inside
    PyAMG's setup makes the threads overlap."""
    import pyamg
    A = lagrange(3, 4, 2)
    r = torch.randn(A.shape[0], dtype=DT, generator=torch.Generator().manual_seed(9))
    sa = dict(method="smoothed_aggregation")
    np.random.seed(5)
    before = np.random.get_state()
    expected = amg(A, **sa)(r)
    setup = pyamg.smoothed_aggregation_solver

    def slow_setup(*args, **kwargs):
        time.sleep(0.005)
        return setup(*args, **kwargs)

    monkeypatch.setattr(pyamg, "smoothed_aggregation_solver", slow_setup)
    cycles, errors = [], []

    def work():
        try:
            for _ in range(5):
                cycles.append(amg(A, **sa)(r))
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(cycles) == 20
    assert all(torch.equal(z, expected) for z in cycles)
    assert _same_state(np.random.get_state(), before)


@needs_pyamg
def test_free_releases_the_hierarchy():
    A = poisson(8)
    r = torch.ones(64, dtype=DT)
    M = amg(A)
    hierarchy = weakref.ref(M._impl)
    M.free()
    gc.collect()
    assert M.freed and hierarchy() is None
    M.free()  # idempotent
    with pytest.raises(RuntimeError, match="freed"):
        M(r)
    assert M.info()["freed"] and M.info()["levels"][0] == 64
    assert "freed" in repr(M)
    with amg(A) as M2:
        z = M2(r)
    assert M2.freed and torch.isfinite(z).all()
    # dropping the last reference releases it too
    M3 = amg(A)
    hierarchy = weakref.ref(M3._impl)
    del M3
    gc.collect()
    assert hierarchy() is None


@needs_pyamg
def test_amg_is_not_kept_in_the_solver_cache():
    before = len(torch_sla.SOLVER_CACHE)
    amg(poisson(8))
    assert len(torch_sla.SOLVER_CACHE) == before


@needs_pyamg
def test_the_object_cannot_be_pickled_or_copied():
    M = amg(poisson(4))
    for dump in (pickle.dumps, copy.copy, copy.deepcopy):
        with pytest.raises(TypeError, match="cannot be pickled or copied"):
            dump(M)
    assert torch.isfinite(M(torch.ones(16, dtype=DT))).all()


def test_device_bound_setups_are_cached_per_device(monkeypatch):
    """The cached PyAMG hierarchies and AmgX solvers live on the device of the
    matrix: the same matrix on another GPU gets its own setup."""
    from torch_sla import solver_cache
    from torch_sla.backends import pyamg_backend
    monkeypatch.setattr(solver_cache, "SOLVER_CACHE", solver_cache.SolverCache())
    monkeypatch.setattr(solver_cache, "make_key", lambda *args: "the same matrix")
    monkeypatch.setattr(pyamg_backend.PyAMGHierarchy, "from_coo",
                        staticmethod(lambda *args, **kwargs: object()))
    monkeypatch.setattr(amgx_backend.AmgXSolver, "from_coo",
                        staticmethod(lambda *args, **kwargs: object()))
    lookups = (
        lambda val: pyamg_backend._build_or_lookup_hierarchy(
            val, None, None, (4, 4), method="ruge_stuben", kwargs={}),
        lambda val: amgx_backend._build_or_lookup_solver(val, None, None, (4, 4),
                                                         config_str="{}"),
    )
    on = [SimpleNamespace(device=torch.device("cuda", i)) for i in (0, 1, 0)]
    for lookup in lookups:
        first, second, again = (lookup(val) for val in on)
        assert second is not first and again is first


@needs_pyamg
def test_preconditioned_cg_with_the_object_repeats_exactly():
    A = lagrange(3, 6, 2)
    val, row, col, shape = coo(A)
    Acm = CachedSparseMatrix(val, row, col, shape)
    b = torch.randn(shape[0], dtype=DT, generator=torch.Generator().manual_seed(4))
    M = amg(A)
    runs = [pcg_solve_optimized(Acm, b, atol=0.0, rtol=1e-8, maxiter=2000, preconditioner=M,
                                check_interval=1) for _ in range(2)]
    assert all(run.converged for run in runs)
    assert runs[0].num_iters == runs[1].num_iters
    assert torch.equal(runs[0].x, runs[1].x)


# ---------------------------------------------------------------------- #
# solve(..., preconditioner="amg") and PreconditionerConfig
# ---------------------------------------------------------------------- #
@pytest.fixture
def setups(monkeypatch):
    """The options of every AMGPreconditioner set up while the test runs."""
    seen = []
    original = AMGPreconditioner.__init__

    def spy(self, A, *, backend="auto", **options):
        seen.append(dict(options, backend=backend))
        original(self, A, backend=backend, **options)

    monkeypatch.setattr(AMGPreconditioner, "__init__", spy)
    return seen


def _system(n=12, matrix=jump):
    A = matrix(n)
    val, row, col, shape = coo(A)
    b = torch.randn(shape[0], dtype=DT, generator=torch.Generator().manual_seed(5))
    return SparseTensor(val, row, col, shape), b


@needs_pyamg
def test_solve_with_amg_uses_the_object(setups):
    S, b = _system()
    x = solve(S, b, backend="pytorch", method="cg", preconditioner="amg")
    assert setups == [{"backend": "pyamg"}]
    assert ((S @ x - b).norm() / b.norm()).item() < 1e-8


@needs_pyamg
def test_preconditioner_config_reaches_the_hierarchy(setups):
    S, b = _system()
    cfg = PreconditionerConfig(kind="amg", amg_coarsening="smoothed_aggregation",
                               amg_strength=0.1, amg_smoother="jacobi")
    x = solve(S, b, backend="pytorch", method="cg", preconditioner=cfg)
    assert setups == [{"backend": "pyamg", "method": "smoothed_aggregation", "strength": 0.1,
                       "smoother": "jacobi"}]
    assert ((S @ x - b).norm() / b.norm()).item() < 1e-8
    # the default configuration is the "amg" string
    setups.clear()
    solve(S, b, backend="pytorch", method="cg", preconditioner=PreconditionerConfig(kind="amg"))
    assert setups == [{"backend": "pyamg", "method": "ruge_stuben"}]
    # without amg_strength, the threshold is the default of the coarsening, as in amg()
    for coarsening, method in (("classical", "ruge_stuben"),
                               ("smoothed_aggregation", "smoothed_aggregation")):
        options = PreconditionerConfig(kind="amg", amg_coarsening=coarsening).amg_options()
        assert amg(S, **options).options == amg(S, method=method).options


@needs_pyamg
def test_gauss_seidel_is_deprecated_and_ignored(setups):
    S, b = _system()
    with pytest.warns(FutureWarning, match="gauss_seidel"):
        x = solve(S, b, backend="pytorch", method="cg",
                  preconditioner=PreconditionerConfig(kind="amg", amg_smoother="gauss_seidel"))
    assert "smoother" not in setups[0]
    assert ((S @ x - b).norm() / b.norm()).item() < 1e-8


def test_amg_config_without_pyamg_warns_and_falls_back(monkeypatch):
    """Without PyAMG ``"amg"`` keeps its two-level fallback; AMG options that
    the fallback cannot honour are reported."""
    from torch_sla.backends import pyamg_backend
    monkeypatch.setattr(pyamg_backend, "is_pyamg_available", lambda: False)
    S, b = _system(8, poisson)
    for preconditioner, expected in (("amg", 0), (PreconditionerConfig(kind="amg"), 0),
                                     (PreconditionerConfig(kind="amg", amg_strength=0.5), 1)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x = solve(S, b, backend="pytorch", method="cg", preconditioner=preconditioner)
        assert sum("ignores the AMG options" in str(w.message) for w in caught) == expected
        assert ((S @ x - b).norm() / b.norm()).item() < 1e-8
    # invalid options raise without PyAMG too
    with pytest.raises(ValueError, match="amg_strength"):
        solve(S, b, backend="pytorch", method="cg",
              preconditioner=PreconditionerConfig(kind="amg", amg_strength=-0.5))


def test_other_kinds_of_preconditioner_config_still_work():
    S, b = _system(8)
    x = solve(S, b, backend="pytorch", method="cg",
              preconditioner=PreconditionerConfig(kind="jacobi", amg_smoother="gauss_seidel"))
    assert ((S @ x - b).norm() / b.norm()).item() < 1e-6


# ---------------------------------------------------------------------- #
# CUDA
# ---------------------------------------------------------------------- #
@needs_pyamg
@needs_cuda
def test_pyamg_cycle_on_cuda_and_its_memory():
    A = jump(32)
    matrix = tuple(t.cuda() if torch.is_tensor(t) else t for t in coo(A))
    r = cuda_randn(A.shape[0], 6)
    M = amg(matrix, backend="pyamg")
    z = M(r)
    assert M.device.type == "cuda" and z.device.type == "cuda"
    scale = z.abs().max().item()
    assert (M(r) - z).abs().max() <= 1e-14 * scale       # cuSPARSE: round-off only
    assert (z.cpu() - amg(A)(r.cpu())).abs().max() <= 1e-12 * scale
    # the first products allocate cuBLAS / cuSPARSE workspaces, which stay: measure after them
    M.free()
    del z
    gc.collect()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    M = amg(matrix, backend="pyamg")
    M(r)
    held = torch.cuda.memory_allocated() - before
    assert held > 0
    M.free()
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - before <= 0.01 * held


@needs_amgx
def test_amgx_cycle_is_a_fixed_spd_map():
    A = lagrange(3, 4, 2)
    val, row, col, shape = (t.cuda() if torch.is_tensor(t) else t for t in coo(A))
    M = amg((val, row, col, shape))
    assert M.backend == "amgx"
    assert json.loads(M.options["config"]) == json.loads(_amgx_config_string())
    B = full_basis(M, shape[0], device="cuda")
    assert (B - B.T).abs().max() <= 1e-10 * B.abs().max()
    lam = spectrum(A, B)
    assert lam.min() > 0 and lam.max() <= 1 + 1e-8
    r = cuda_randn(shape[0], 7)
    scale = M(r).abs().max().item()
    assert (M(r) - M(r)).abs().max() <= 1e-14 * scale
    # linear: a residual far below any tolerance is not mapped to zero
    assert torch.allclose(M(1e-9 * r), 1e-9 * M(r), rtol=1e-12, atol=0)
    Z = M(torch.stack([r, -2 * r], dim=1))
    assert torch.allclose(Z[:, 1], -2 * Z[:, 0], rtol=1e-12, atol=0)
    M.free()
    with pytest.raises(RuntimeError, match="freed"):
        M(r)


@needs_amgx
def test_amgx_config_and_the_private_factory():
    A = poisson(32)
    val, row, col, shape = (t.cuda() if torch.is_tensor(t) else t for t in coo(A))
    Acm = CachedSparseMatrix(val, row, col, shape)
    b = cuda_randn(shape[0], 8)
    M = amg((val, row, col, shape), backend="amgx", config={"presweeps": 2, "postsweeps": 2})
    assert json.loads(M.options["config"])["solver"]["presweeps"] == 2
    P = amgx_backend.amgx_preconditioner(val, row, col, shape)
    assert P._solver.device == val.device
    for pre in (M, P):
        run = pcg_solve_optimized(Acm, b, atol=0.0, rtol=1e-8, maxiter=500, preconditioner=pre)
        assert run.converged
