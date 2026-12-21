"""Shared pytest fixtures backed by ``torch_sla.datasets``.

Fixtures are deliberately split by source / kind so individual tests can
opt into the appropriate tier instead of every test paying for every
matrix:

==============================  ==================================  =======
Fixture                         Yields                              Network
==============================  ==================================  =======
``benchmark_suitesparse``       every SuiteSparse benchmark         yes
``benchmark_dimacs``            every DIMACS10 graph Laplacian      yes
``benchmark_synthetic``         every Synthetic PDE stencil         no
``benchmark_real``              every real-dtype benchmark          partial
``benchmark_complex``           every complex-dtype benchmark       partial
``benchmark_small_real``        a single tiny synthetic (n^2=256)   no
==============================  ==================================  =======

When a matrix cannot be downloaded (no internet, mirror down, ...) the
test is skipped via :func:`pytest.skip` rather than failing -- so the
library is air-gapped-CI friendly.

Tests that genuinely want exhaustive coverage can iterate
``torch_sla.datasets.iter_benchmarks()`` directly.

Tests that run on a CUDA device when there is one carry the ``cuda`` marker
(``pytest -m cuda``); the hook at the end of this file adds it.
"""
from __future__ import annotations

import pytest
import torch

from torch_sla.benchmark import Benchmark
from torch_sla.datasets import (
    Benchmarks,
    DatasetUnavailable,
    Synthetic,
)


def _safe_get(source: str, key: str) -> Benchmark:
    try:
        return Benchmarks[source][key]
    except DatasetUnavailable as e:
        pytest.skip(f"{source}:{key}: {e}")


# ---------------------------------------------------------------------- #
# By source
# ---------------------------------------------------------------------- #
@pytest.fixture(params=list(Benchmarks["suitesparse"].keys()))
def benchmark_suitesparse(request) -> Benchmark:
    """Each catalogued SuiteSparse matrix, one per test invocation.

    Needs network on first call; subsequent runs hit the cache.
    """
    return _safe_get("suitesparse", request.param)


@pytest.fixture(params=list(Benchmarks["dimacs10"].keys()))
def benchmark_dimacs(request) -> Benchmark:
    """Each catalogued DIMACS10 graph Laplacian.

    Downloaded from the SuiteSparse mirror (group ``DIMACS10``) and
    converted to ``L + eps*I`` so the solve target is SPD.
    """
    return _safe_get("dimacs10", request.param)


@pytest.fixture(params=list(Benchmarks["synthetic"].keys()))
def benchmark_synthetic(request) -> Benchmark:
    """Each Synthetic PDE stencil. No network required."""
    return _safe_get("synthetic", request.param)


# ---------------------------------------------------------------------- #
# By dtype (mix all sources)
# ---------------------------------------------------------------------- #
# Each ``BenchmarkCollection`` exposes ``dtype_for(key)``, so dtype-based
# fixtures don't have to instantiate the matrices (which would trigger
# network downloads during pytest collection) or hardcode any naming
# heuristic.
_ALL_KEYS = [(src, key) for src, coll in Benchmarks.items() for key in coll]
_REAL_KEYS = [(s, k) for s, k in _ALL_KEYS
              if not Benchmarks[s].dtype_for(k).is_complex]
_COMPLEX_KEYS = [(s, k) for s, k in _ALL_KEYS
                 if Benchmarks[s].dtype_for(k).is_complex]


@pytest.fixture(params=_REAL_KEYS, ids=[f"{s}:{k}" for s, k in _REAL_KEYS])
def benchmark_real(request) -> Benchmark:
    """Every real-dtype benchmark across all three sources."""
    source, key = request.param
    return _safe_get(source, key)


@pytest.fixture(params=_COMPLEX_KEYS, ids=[f"{s}:{k}" for s, k in _COMPLEX_KEYS])
def benchmark_complex(request) -> Benchmark:
    """Every complex-dtype benchmark across all three sources."""
    source, key = request.param
    return _safe_get(source, key)


# ---------------------------------------------------------------------- #
# Fast smoke
# ---------------------------------------------------------------------- #
@pytest.fixture
def benchmark_small_real() -> Benchmark:
    """A single 16x16 = 256-DOF synthetic Poisson 2D -- for very fast
    correctness smoke checks (gradcheck, residual sweep, ...)."""
    return Synthetic["poisson_2d_16"]


@pytest.fixture
def benchmark_hermitian_complex() -> Benchmark:
    """Hermitian complex matrix; skip when the external dataset is unavailable."""
    return _safe_get("suitesparse", "complex_hpd")


@pytest.fixture
def benchmark_small_complex() -> Benchmark:
    """The smallest catalogued complex matrix (Bai/qc324, n=324) -- for
    complex-dtype fast tests like ``autograd.gradcheck`` whose runtime is
    ``O(nnz)`` per finite-difference probe."""
    return _safe_get("suitesparse", "complex_sym")


# ---------------------------------------------------------------------- #
# The ``cuda`` marker
# ---------------------------------------------------------------------- #
def _is_cuda_device(value) -> bool:
    if isinstance(value, torch.device):
        return value.type == "cuda"
    return isinstance(value, str) and value.split(":", 1)[0] == "cuda"


def pytest_collection_modifyitems(items):
    """Give every test that runs on a CUDA device the ``cuda`` marker, so that
    ``pytest -m cuda`` runs them alone (``.github/workflows/gpu-sim.yml`` does,
    on a simulated GPU).

    A test is marked when one of its ``skipif`` reasons names CUDA (the inline
    guards, ``needs_cuda``, ``needs_cudss``) or when one of its parameters is
    a CUDA device (``DEVICES = ["cpu"] + (["cuda"] if ... else [])``). A test
    that uses CUDA only inside its body (``if torch.cuda.is_available(): ...``)
    carries ``@pytest.mark.cuda`` itself.
    """
    for item in items:
        if item.get_closest_marker("cuda") is not None:
            continue
        guarded = any("cuda" in str(mark.kwargs.get("reason", "")).lower()
                      for mark in item.iter_markers(name="skipif"))
        callspec = getattr(item, "callspec", None)
        on_cuda = callspec is not None and any(
            _is_cuda_device(value) for value in callspec.params.values())
        if guarded or on_cuda:
            item.add_marker(pytest.mark.cuda)
