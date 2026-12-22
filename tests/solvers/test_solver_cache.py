"""Tests for the LRU solver cache and exact matrix matching.

Covers:
* Exact matching of sparsity pattern, values, dtypes, shapes, and devices
  (no partial-sample collisions).
* Collision regressions against PyAMG (real swapped interior diagonals,
  complex differing only in imaginary diagonal, off-diagonal change far
  from sampled positions, in-place value and index edits, sparsity swap,
  batched right-hand sides, first and second derivatives).
* Cache-hit reuse (same tensor objects via O(1) identity fast path and
  equal cloned tensors via exact comparison).
* Edge cases: ``requires_grad`` (no autograd graph retention),
  ``torch.inference_mode`` tensors, lazy ``torch.conj`` views, strided
  views / base mutation, empty sparse matrices, LRU eviction, thread
  safety, AmgX cache lookup, and CUDA matrices.
"""
from __future__ import annotations

import gc
import threading
import warnings
import weakref

import numpy as np
import pytest
import torch

from torch_sla import SOLVER_CACHE, SparseTensor, solve
from torch_sla.backends import is_pyamg_available
from torch_sla.datasets import Synthetic
from torch_sla.solver_cache import SolverCache, make_key


needs_pyamg = pytest.mark.skipif(
    not is_pyamg_available(),
    reason="pyamg is an optional dependency; install with `pip install pyamg`.",
)

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)


def _tridiagonal(diag: torch.Tensor, upper, lower):
    """Build a COO tridiagonal matrix laid out as [diagonal, upper, lower]."""
    n = diag.numel()
    i = torch.arange(n, device=diag.device)
    upper_t = torch.full((n - 1,), upper, dtype=diag.dtype, device=diag.device)
    lower_t = torch.full((n - 1,), lower, dtype=diag.dtype, device=diag.device)
    val = torch.cat([diag, upper_t, lower_t])
    row = torch.cat([i, i[:-1], i[1:]])
    col = torch.cat([i, i[1:], i[:-1]])
    return val, row, col, (n, n)


def _dense(val, row, col, shape):
    return torch.sparse_coo_tensor(torch.stack([row, col]), val, shape).to_dense()


def _rel_err(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x - ref).norm() / ref.norm())


def _swapped_diag_pair(n: int = 40, dtype=torch.float64, device="cpu"):
    """Real SPD/nonsymmetric pair differing only by swapping interior
    diagonals at indices 1 and 2 (same shape, pattern, nnz, boundary values,
    and sum of |val|)."""
    d1 = (4.0 + 0.125 * torch.arange(n, dtype=dtype, device=device))
    d2 = d1.clone()
    d2[1], d2[2] = d1[2].item(), d1[1].item()
    return _tridiagonal(d1, -1.0, -1.5), _tridiagonal(d2, -1.0, -1.5)


def _complex_imag_diag_pair(n: int = 40, dtype=torch.complex128, device="cpu"):
    """Complex pair differing only in the imaginary part of the diagonal."""
    real_d = 4.0 + 0.1 * torch.arange(n, dtype=torch.float64 if dtype == torch.complex128 else torch.float32, device=device)
    d1 = real_d.to(dtype)
    d2 = (real_d + 2.0j).to(dtype)
    return _tridiagonal(d1, -1.0 + 0.3j, -1.0 - 0.1j), _tridiagonal(d2, -1.0 + 0.3j, -1.0 - 0.1j)


def _offdiag_pair(n: int = 40, dtype=torch.float64, device="cpu"):
    """Real pair differing at one interior off-diagonal entry (index n + 5,
    far from 0, nnz//3, 2*nnz//3, -1) with sign flipped so |val|.sum() is
    identical."""
    d = torch.full((n,), 4.0, dtype=dtype, device=device)
    v1, r, c, shape = _tridiagonal(d, -1.0, -1.0)
    v2 = v1.clone()
    v2[n + 5] = -v1[n + 5]
    return (v1, r, c, shape), (v2, r, c, shape)


# =====================================================================
# Direct unit tests of SolverCache / make_key (no PyAMG required -> runs
# in every CI Python job)
# =====================================================================
class TestSolverCacheUnit:
    """Direct unit tests of exact matching, fast path, edge cases, eviction,
    and thread safety."""

    def test_colliding_value_pairs_miss_and_stay_distinct(self):
        """All historical partial-sample collision patterns must produce
        distinct cache entries."""
        cache = SolverCache(max_size=16)
        pairs = [
            _swapped_diag_pair(),
            _complex_imag_diag_pair(),
            _offdiag_pair(),
        ]
        for A1, A2 in pairs:
            o1 = cache.get_or_build(make_key(*A1), lambda: object())
            o2 = cache.get_or_build(make_key(*A2), lambda: object())
            assert o1 is not o2
            # Re-querying each returns its own cached object.
            assert cache.get_or_build(make_key(*A1), lambda: object()) is o1
            assert cache.get_or_build(make_key(*A2), lambda: object()) is o2

    def test_sparsity_pattern_swap_misses(self):
        """Two matrices with identical values, nnz, and sampled index
        positions but swapped interior column indices must miss."""
        cache = SolverCache(max_size=8)
        n = 40
        v, r, c1, shape = _tridiagonal(torch.full((n,), 4.0, dtype=torch.float64), -1.0, -1.0)
        c2 = c1.clone()
        c2[n + 5], c2[n + 6] = c1[n + 6].item(), c1[n + 5].item()

        o1 = cache.get_or_build(make_key(v, r, c1, shape), lambda: object())
        o2 = cache.get_or_build(make_key(v, r, c2, shape), lambda: object())
        assert o1 is not o2
        assert cache.stats()["misses"] == 2

    def test_in_place_value_and_index_edits_miss(self):
        """In-place writes to val, row, or col (even preserving |val|.sum())
        must miss and never return the stale entry."""
        cache = SolverCache(max_size=8)
        n = 40
        v, r, c, shape = _tridiagonal(torch.full((n,), 4.0, dtype=torch.float64), -1.0, -1.0)

        o1 = cache.get_or_build(make_key(v, r, c, shape), lambda: object())
        # Same unmodified objects hit.
        assert cache.get_or_build(make_key(v, r, c, shape), lambda: object()) is o1

        # In-place sign flip preserving |val|.sum().
        v[n + 5] = -v[n + 5]
        o2 = cache.get_or_build(make_key(v, r, c, shape), lambda: object())
        assert o2 is not o1

        # In-place restoration hits o1 again via exact content match.
        v[n + 5] = -v[n + 5]
        assert cache.get_or_build(make_key(v, r, c, shape), lambda: object()) is o1

        # In-place index edit misses.
        c[n + 5], c[n + 6] = c[n + 6].item(), c[n + 5].item()
        o3 = cache.get_or_build(make_key(v, r, c, shape), lambda: object())
        assert o3 is not o1 and o3 is not o2

    def test_equal_clone_hits_and_remembers_identity(self):
        """A distinct tensor with identical content hits via exact comparison
        and does not rebuild."""
        cache = SolverCache(max_size=8)
        v, r, c, shape = _tridiagonal(torch.full((20,), 4.0, dtype=torch.float64), -1.0, -1.0)
        builds = 0

        def build():
            nonlocal builds
            builds += 1
            return object()

        o1 = cache.get_or_build(make_key(v, r, c, shape), build)
        o2 = cache.get_or_build(make_key(v.clone(), r.clone(), c.clone(), shape), build)
        assert o1 is o2
        assert builds == 1
        assert cache.stats()["hits"] == 1
        assert cache.stats()["misses"] == 1

    def test_dtype_difference_misses_even_with_equal_values(self):
        """float32 vs float64 values and int32 vs int64 indices with equal
        numerical entries must not share a cache entry or bucket."""
        cache = SolverCache(max_size=8)
        v64, r64, c64, shape = _tridiagonal(torch.full((16,), 4.0, dtype=torch.float64), -1.0, -1.0)
        v32 = v64.to(torch.float32)
        r32 = r64.to(torch.int32)
        c32 = c64.to(torch.int32)

        o64 = cache.get_or_build(make_key(v64, r64, c64, shape), lambda: object())
        o32 = cache.get_or_build(make_key(v32, r64, c64, shape), lambda: object())
        o_r32 = cache.get_or_build(make_key(v64, r32, c64, shape), lambda: object())
        o_c32 = cache.get_or_build(make_key(v64, r64, c32, shape), lambda: object())
        assert len({o64, o32, o_r32, o_c32}) == 4
        assert len(cache._buckets) == 4
        assert cache.stats()["misses"] == 4

    def test_device_difference_isolated_in_bucket_key(self):
        """Dropping any of val.device / row.device / col.device from the bucket
        key must fail: each device combination lands in its own bucket."""
        from torch_sla.solver_cache import _extract_key

        cache = SolverCache(max_size=8)
        v, r, c, shape = _tridiagonal(torch.full((16,), 4.0, dtype=torch.float64), -1.0, -1.0)
        k_cpu = make_key(v, r, c, shape)
        cache.get_or_build(k_cpu, lambda: object())

        v_meta = torch.empty_like(v, device="meta")
        r_meta = torch.empty_like(r, device="meta")
        c_meta = torch.empty_like(c, device="meta")
        keys = [
            k_cpu,
            make_key(v_meta, r_meta, c_meta, shape),
            make_key(v_meta, r, c, shape),
            make_key(v, r_meta, c, shape),
            make_key(v, r, c_meta, shape),
        ]
        bucket_keys = [_extract_key(k)[0] for k in keys]
        assert len(set(bucket_keys)) == 5
        for k_other in keys[1:]:
            assert k_other not in cache

    @pytest.mark.parametrize("inf_pos", ["val", "row", "col"])
    def test_mixed_normal_and_inference_aba_edit_during_build_is_not_cached(self, inf_pos):
        """When one tensor is an inference tensor and another is an ordinary
        tensor, an ABA edit on the ordinary tensor during build() must still be
        caught by that tensor's individual _version check."""
        cache = SolverCache(max_size=8)
        v = torch.tensor([4.0, -1.0, -1.0, 4.0], dtype=torch.float64)
        r = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
        c = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
        with torch.inference_mode():
            if inf_pos == "val":
                v = v.clone()
            elif inf_pos == "row":
                r = r.clone()
            else:
                c = c.clone()

        def build():
            if inf_pos != "val":
                old = v[0].item()
                v[0] = 99.0
                v[0] = old
            else:
                old = r[0].item()
                r[0] = 1
                r[0] = old
            return "ABA_MIXED"

        got = cache.get_or_build(make_key(v, r, c, (2, 2)), build)
        assert got == "ABA_MIXED"
        assert len(cache) == 0

    def test_concurrent_same_matrix_miss_deduplicates_to_single_entry(self):
        """Two threads missing on the exact same matrix concurrently (synced
        inside build() with a barrier) must end with one cache entry and both
        callers receiving the identical object."""
        cache = SolverCache(max_size=8)
        v, r, c, shape = _tridiagonal(torch.full((16,), 4.0, dtype=torch.float64), -1.0, -1.0)
        barrier = threading.Barrier(2)
        results = [None, None]
        errors = []

        def worker(idx):
            try:
                def build():
                    barrier.wait(timeout=5.0)
                    return object()

                results[idx] = cache.get_or_build(make_key(v, r, c, shape), build)
            except BaseException as exc:
                errors.append(exc)

        t0 = threading.Thread(target=worker, args=(0,))
        t1 = threading.Thread(target=worker, args=(1,))
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        assert errors == []
        assert results[0] is not None
        assert results[0] is results[1]
        assert len(cache) == 1
        assert cache.stats()["misses"] == 2

    def test_clear_during_build_does_not_insert_stale_entry(self):
        """A build() that was already in flight when clear() ran must not
        re-populate the cleared cache once it finishes."""
        cache = SolverCache(max_size=8)
        v, r, c, shape = _tridiagonal(torch.full((12,), 4.0, dtype=torch.float64), -1.0, -1.0)
        entered = threading.Event()
        proceed = threading.Event()
        out = []

        def build():
            entered.set()
            proceed.wait()
            return "BUILT_BEFORE_CLEAR"

        t = threading.Thread(
            target=lambda: out.append(cache.get_or_build(make_key(v, r, c, shape), build))
        )
        t.start()
        assert entered.wait(timeout=5.0)
        cache.clear()
        proceed.set()
        t.join(timeout=5.0)

        assert out == ["BUILT_BEFORE_CLEAR"]
        assert len(cache) == 0
        assert make_key(v, r, c, shape) not in cache

    def test_in_place_numpy_edit_during_build_is_not_cached(self):
        """If caller values change through a shared NumPy buffer while build()
        is running (without bumping _version), the result is not cached."""
        cache = SolverCache(max_size=8)
        v0, r, c, shape = _tridiagonal(torch.full((12,), 4.0, dtype=torch.float64), -1.0, -1.0)
        arr = v0.numpy().copy()
        v = torch.from_numpy(arr)

        def build():
            arr[0] = 99.0  # mutates v's buffer without moving _version
            return "STALE_BUILD"

        got = cache.get_or_build(make_key(v, r, c, shape), build)
        assert got == "STALE_BUILD"
        assert len(cache) == 0

    def test_uncontended_miss_skips_second_bucket_scan(self, monkeypatch):
        """On an uncontended miss in an 8-entry bucket, get_or_build must not
        re-scan the bucket after build()."""
        cache = SolverCache(max_size=8)
        v0, r, c, shape = _tridiagonal(torch.full((16,), 4.0, dtype=torch.float64), -1.0, -1.0)
        for k in range(8):
            vk = v0.clone()
            vk[0] = 4.0 + k
            cache.get_or_build(make_key(vk, r, c, shape), lambda k=k: k)

        rescan_calls = 0
        orig = cache._find_entry_by_snapshots

        def spy(*args, **kwargs):
            nonlocal rescan_calls
            rescan_calls += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(cache, "_find_entry_by_snapshots", spy)
        v_new = v0.clone()
        v_new[0] = 42.0
        assert cache.get_or_build(make_key(v_new, r, c, shape), lambda: 42) == 42
        assert rescan_calls == 0

    def test_conj_view_is_distinct_from_original(self):
        """A lazy torch.conj(val) view must not collide with val."""
        cache = SolverCache(max_size=8)
        (v, r, c, shape), _ = _complex_imag_diag_pair(n=20)
        v_conj = torch.conj(v)
        assert v_conj.is_conj()

        o1 = cache.get_or_build(make_key(v, r, c, shape), lambda: object())
        o2 = cache.get_or_build(make_key(v_conj, r, c, shape), lambda: object())
        assert o1 is not o2
        # Materialised conjugate hits the same entry as the lazy conj view.
        assert cache.get_or_build(make_key(torch.conj_physical(v), r, c, shape), lambda: object()) is o2

    def test_strided_view_in_place_base_mutation_misses(self):
        """Mutating the base tensor behind a non-contiguous view increments
        the view's _version and must miss."""
        cache = SolverCache(max_size=8)
        n = 16
        v_src, r, c, shape = _tridiagonal(torch.full((n,), 4.0, dtype=torch.float64), -1.0, -1.0)
        buf = torch.stack([v_src, v_src * 2.0], dim=1)
        v_view = buf[:, 0]
        assert not v_view.is_contiguous()

        o1 = cache.get_or_build(make_key(v_view, r, c, shape), lambda: object())
        assert cache.get_or_build(make_key(v_view, r, c, shape), lambda: object()) is o1

        buf[5, 0] = 99.0
        o2 = cache.get_or_build(make_key(v_view, r, c, shape), lambda: object())
        assert o2 is not o1

    def test_inference_mode_tensors_work_and_detect_mutation(self):
        """Inference tensors have no _version counter; they must still hit on
        equal content and miss after an in-place edit inside inference_mode."""
        cache = SolverCache(max_size=8)
        with torch.inference_mode():
            v, r, c, shape = _tridiagonal(torch.full((20,), 4.0, dtype=torch.float64), -1.0, -1.0)
            assert v.is_inference()
            o1 = cache.get_or_build(make_key(v, r, c, shape), lambda: object())
            assert cache.get_or_build(make_key(v, r, c, shape), lambda: object()) is o1
            v[3] = 9.0
            o2 = cache.get_or_build(make_key(v, r, c, shape), lambda: object())
            assert o2 is not o1

    def test_requires_grad_does_not_retain_autograd_graph(self):
        """Caching a matrix whose values require grad must not pin the caller's
        tensor or its autograd graph in memory."""
        cache = SolverCache(max_size=8)
        v0, r, c, shape = _tridiagonal(torch.full((16,), 4.0, dtype=torch.float64), -1.0, -1.0)

        def insert():
            leaf = v0.clone().requires_grad_(True)
            val = leaf * 2.0
            cache.get_or_build(make_key(val, r, c, shape), lambda: object())
            return weakref.ref(leaf), weakref.ref(val)

        leaf_ref, val_ref = insert()
        gc.collect()
        assert leaf_ref() is None
        assert val_ref() is None
        # Exact content still hits with a new tensor.
        assert make_key(v0 * 2.0, r, c, shape) in cache

    def test_empty_matrix_key(self):
        """Empty sparse matrices (nnz == 0) are handled cleanly."""
        cache = SolverCache(max_size=8)
        v = torch.empty(0, dtype=torch.float64)
        idx = torch.empty(0, dtype=torch.int64)
        o1 = cache.get_or_build(make_key(v, idx, idx, (4, 4)), lambda: object())
        o2 = cache.get_or_build(make_key(v.clone(), idx.clone(), idx.clone(), (4, 4)), lambda: object())
        assert o1 is o2

    def test_lru_eviction_and_set_max_size_release_entries(self):
        """LRU eviction and set_max_size drop both cached values and snapshots."""
        cache = SolverCache(max_size=2)
        n = 16
        v0, r, c, shape = _tridiagonal(torch.full((n,), 4.0, dtype=torch.float64), -1.0, -1.0)

        class _Token:
            pass

        v1, v2, v3 = v0.clone(), v0 * 2.0, v0 * 3.0
        t1 = cache.get_or_build(make_key(v1, r, c, shape), _Token)
        t2 = cache.get_or_build(make_key(v2, r, c, shape), _Token)
        # Touch v1 so v2 becomes the least recently used.
        assert cache.get_or_build(make_key(v1, r, c, shape), _Token) is t1

        ref2 = weakref.ref(t2)
        del t2
        t3 = cache.get_or_build(make_key(v3, r, c, shape), _Token)
        gc.collect()
        assert ref2() is None
        assert len(cache) == 2
        assert make_key(v1, r, c, shape) in cache
        assert make_key(v3, r, c, shape) in cache
        assert make_key(v2, r, c, shape) not in cache

        # set_max_size(1) evicts v1 (now LRU).
        ref1 = weakref.ref(t1)
        del t1
        cache.set_max_size(1)
        gc.collect()
        assert ref1() is None
        assert len(cache) == 1
        assert make_key(v3, r, c, shape) in cache
        del t3

    def test_thread_safety_under_concurrent_access(self):
        """Concurrent lookups and builds across distinct and identical matrices
        never corrupt state or return the wrong entry."""
        cache = SolverCache(max_size=16)
        n = 32
        base_v, r, c, shape = _tridiagonal(torch.full((n,), 4.0, dtype=torch.float64), -1.0, -1.0)
        matrices = []
        for k in range(6):
            vk = base_v.clone()
            vk[1] = 4.0 + k
            vk[2] = 10.0 - k  # preserves sum of |val| across all 6 matrices
            matrices.append((k, vk, r, c, shape))

        errors = []
        barrier = threading.Barrier(6)

        def worker(tid):
            try:
                barrier.wait()
                for step in range(40):
                    k, vk, rr, cc, sh = matrices[(tid + step) % len(matrices)]
                    got = cache.get_or_build(make_key(vk, rr, cc, sh), lambda k=k: k)
                    assert got == k, f"expected {k}, got {got}"
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        assert len(cache) <= 16

    def test_amgx_lookup_uses_exact_key(self, monkeypatch):
        """``amgx_backend._build_or_lookup_solver`` must miss on colliding
        matrices and hit on identical ones (tested with a stubbed AmgXSolver
        so it runs without torch-amgx or a GPU)."""
        from torch_sla import solver_cache
        from torch_sla.backends import amgx_backend

        local_cache = SolverCache(max_size=8)
        monkeypatch.setattr(solver_cache, "SOLVER_CACHE", local_cache)
        monkeypatch.setattr(
            amgx_backend.AmgXSolver,
            "from_coo",
            staticmethod(lambda val, row, col, shape, config_str: ("solver", val.clone())),
        )
        A1, A2 = _swapped_diag_pair()
        s1 = amgx_backend._build_or_lookup_solver(*A1, config_str="cfg")
        s1_again = amgx_backend._build_or_lookup_solver(*A1, config_str="cfg")
        s2 = amgx_backend._build_or_lookup_solver(*A2, config_str="cfg")
        assert s1 is s1_again
        assert s2 is not s1
        assert torch.equal(s1[1], A1[0])
        assert torch.equal(s2[1], A2[0])

        # In-place edit on A1[0] also forces a rebuild.
        v_mut = A1[0].clone()
        s_before = amgx_backend._build_or_lookup_solver(v_mut, A1[1], A1[2], A1[3], config_str="cfg")
        assert s_before is s1
        v_mut[1], v_mut[2] = v_mut[2].item(), v_mut[1].item()
        s_after = amgx_backend._build_or_lookup_solver(v_mut, A1[1], A1[2], A1[3], config_str="cfg")
        assert s_after is s2


# =====================================================================
# End-to-end PyAMG cache behaviour & collision regression tests
# =====================================================================
@needs_pyamg
def test_solve_reuses_setup_across_rhs_on_same_matrix(benchmark_small_real):
    """Solving the same A with several different right-hand sides
    only builds the AMG hierarchy once. The user notices the speedup
    without ever touching the cache surface."""
    SOLVER_CACHE.clear()
    before = SOLVER_CACHE.stats()
    bench = benchmark_small_real
    A = SparseTensor(bench.val, bench.row, bench.col, bench.shape)

    for case in bench:
        solve(A, case["b"], backend="pyamg", atol=1e-8, maxiter=30)

    after = SOLVER_CACHE.stats()
    misses = after["misses"] - before["misses"]
    hits = after["hits"] - before["hits"]
    assert misses == 1, f"expected 1 build, got {misses}"
    assert hits == len(bench) - 1, (
        f"expected {len(bench) - 1} hits, got {hits}"
    )


@needs_pyamg
def test_solve_misses_on_distinct_catalogue_matrices(benchmark_small_real):
    """Two structurally different catalogued matrices both miss on
    their first solve and the cache holds both entries afterwards."""
    SOLVER_CACHE.clear()
    a = benchmark_small_real
    Aa = SparseTensor(a.val, a.row, a.col, a.shape)
    b = Synthetic["poisson_2d_64"]
    Ab = SparseTensor(b.val, b.row, b.col, b.shape)

    solve(Aa, a[0]["b"], backend="pyamg", maxiter=30)
    solve(Ab, b[0]["b"], backend="pyamg", maxiter=30)

    stats = SOLVER_CACHE.stats()
    assert stats["misses"] >= 2
    assert stats["size"] >= 2


@needs_pyamg
def test_cache_clear_forces_rebuild_on_next_solve(benchmark_small_real):
    """``SOLVER_CACHE.clear()`` is the public escape hatch for the rare
    case where users need to force a rebuild (testing, benchmarking,
    deliberate invalidation). Verifies the miss counter strictly
    increases after a clear."""
    bench = benchmark_small_real
    A = SparseTensor(bench.val, bench.row, bench.col, bench.shape)

    SOLVER_CACHE.clear()
    baseline = SOLVER_CACHE.stats()["misses"]
    solve(A, bench[0]["b"], backend="pyamg", maxiter=30)
    assert SOLVER_CACHE.stats()["misses"] - baseline == 1

    SOLVER_CACHE.clear()
    solve(A, bench[0]["b"], backend="pyamg", maxiter=30)
    assert SOLVER_CACHE.stats()["misses"] - baseline == 2, (
        "after clear the second solve must miss again"
    )


@needs_pyamg
def test_pyamg_preconditioner_factory_reuses_cache(benchmark_small_real):
    """The standalone ``pyamg_preconditioner`` factory returns the
    cached hierarchy when called twice on the same matrix -- the
    factory and the solver share one cache."""
    from torch_sla.backends.pyamg_backend import pyamg_preconditioner

    SOLVER_CACHE.clear()
    b = benchmark_small_real
    H1 = pyamg_preconditioner(b.val, b.row, b.col, b.shape)
    H2 = pyamg_preconditioner(b.val, b.row, b.col, b.shape)
    assert H1 is H2, (
        "second factory call should return the cached hierarchy"
    )


@needs_pyamg
def test_pyamg_regression_swapped_interior_diagonal():
    """Swapping two interior diagonal entries (same shape, pattern, nnz,
    sampled entries, and |val|.sum()) must rebuild and return the exact
    solution of A2 with no warnings."""
    A1, A2 = _swapped_diag_pair()
    b = torch.ones(40, dtype=torch.float64)
    SOLVER_CACHE.clear()

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        x1, info1 = solve(SparseTensor(*A1), b, backend="pyamg", atol=1e-10, maxiter=100,
                          return_info=True)
        x2, info2 = solve(SparseTensor(*A2), b, backend="pyamg", atol=1e-10, maxiter=100,
                          return_info=True)

    ref1 = torch.linalg.solve(_dense(*A1), b)
    ref2 = torch.linalg.solve(_dense(*A2), b)
    assert info1.converged and info2.converged
    assert _rel_err(x1, ref1) < 1e-10
    assert _rel_err(x2, ref2) < 1e-10
    assert not any("converge" in str(w.message) for w in rec)


@needs_pyamg
def test_pyamg_regression_complex_imaginary_diagonal():
    """Two complex matrices differing only in Im(diag) must not collide."""
    A1, A2 = _complex_imag_diag_pair()
    b = torch.ones(40, dtype=torch.complex128)
    SOLVER_CACHE.clear()

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        x1, info1 = solve(SparseTensor(*A1), b, backend="pyamg",
                          method="smoothed_aggregation", atol=1e-10, maxiter=100,
                          return_info=True)
        x2, info2 = solve(SparseTensor(*A2), b, backend="pyamg",
                          method="smoothed_aggregation", atol=1e-10, maxiter=100,
                          return_info=True)

    ref1 = torch.linalg.solve(_dense(*A1), b)
    ref2 = torch.linalg.solve(_dense(*A2), b)
    assert info1.converged and info2.converged
    assert _rel_err(x1, ref1) < 1e-10
    assert _rel_err(x2, ref2) < 1e-10
    assert not any("converge" in str(w.message) for w in rec)


@needs_pyamg
def test_pyamg_regression_off_diagonal_far_from_samples():
    """A single off-diagonal entry changed far from sampled positions (with
    identical |val|.sum()) must rebuild and return the exact solution."""
    A1, A2 = _offdiag_pair()
    b = torch.ones(40, dtype=torch.float64)
    SOLVER_CACHE.clear()

    x1, info1 = solve(SparseTensor(*A1), b, backend="pyamg", atol=1e-10, maxiter=100,
                      return_info=True)
    x2, info2 = solve(SparseTensor(*A2), b, backend="pyamg", atol=1e-10, maxiter=100,
                      return_info=True)

    ref1 = torch.linalg.solve(_dense(*A1), b)
    ref2 = torch.linalg.solve(_dense(*A2), b)
    assert info1.converged and info2.converged
    assert _rel_err(x1, ref1) < 1e-10
    assert _rel_err(x2, ref2) < 1e-10


@needs_pyamg
def test_pyamg_regression_in_place_value_edit():
    """Editing A.values in place between two solves (even preserving
    |val|.sum()) must rebuild and solve the updated matrix."""
    (v, r, c, shape), _ = _offdiag_pair()
    v = v.clone()
    b = torch.ones(40, dtype=torch.float64)
    A = SparseTensor(v, r, c, shape)
    SOLVER_CACHE.clear()

    x1, info1 = solve(A, b, backend="pyamg", atol=1e-10, maxiter=100, return_info=True)
    ref1 = torch.linalg.solve(_dense(v, r, c, shape), b)
    assert info1.converged and _rel_err(x1, ref1) < 1e-10

    # Edit values in place (flips sign of an interior off-diagonal entry).
    v[45] = -v[45]
    x2, info2 = solve(A, b, backend="pyamg", atol=1e-10, maxiter=100, return_info=True)
    ref2 = torch.linalg.solve(_dense(v, r, c, shape), b)
    assert info2.converged and _rel_err(x2, ref2) < 1e-10


@needs_pyamg
def test_pyamg_batched_rhs_after_value_change():
    """Batched [n, K] right-hand sides solve accurately after a colliding
    matrix change, and reuse the hierarchy across columns."""
    A1, A2 = _swapped_diag_pair()
    gen = torch.Generator().manual_seed(7)
    B = torch.randn(40, 3, dtype=torch.float64, generator=gen)
    SOLVER_CACHE.clear()

    before = SOLVER_CACHE.stats()
    X1, info1 = solve(SparseTensor(*A1), B, backend="pyamg", atol=1e-10, maxiter=100,
                      return_info=True)
    mid = SOLVER_CACHE.stats()
    # 1 miss for column 0, 2 hits for columns 1 and 2.
    assert mid["misses"] - before["misses"] == 1
    assert mid["hits"] - before["hits"] == 2

    X2, info2 = solve(SparseTensor(*A2), B, backend="pyamg", atol=1e-10, maxiter=100,
                      return_info=True)
    after = SOLVER_CACHE.stats()
    assert after["misses"] - mid["misses"] == 1
    assert after["hits"] - mid["hits"] == 2

    assert info1.converged and info2.converged
    assert _rel_err(X1, torch.linalg.solve(_dense(*A1), B)) < 1e-10
    assert _rel_err(X2, torch.linalg.solve(_dense(*A2), B)) < 1e-10


@needs_pyamg
@pytest.mark.parametrize("complex_", [False, True], ids=["real-swapped", "complex-imag"])
def test_pyamg_first_and_second_derivatives_after_value_change(complex_):
    """After solving A1, solving a colliding A2 gives accurate first and second
    derivatives (comparing against dense torch.linalg.solve autograd)."""
    if complex_:
        A1, A2 = _complex_imag_diag_pair(n=24)
        method = "smoothed_aggregation"
    else:
        A1, A2 = _swapped_diag_pair(n=24)
        method = "ruge_stuben"
    n = A1[3][0]
    dtype = A1[0].dtype
    gen = torch.Generator().manual_seed(11)
    if complex_:
        b_data = torch.randn(n, generator=gen, dtype=torch.float64) + 1j * torch.randn(n, generator=gen, dtype=torch.float64)
        w = torch.randn(n, generator=gen, dtype=torch.float64) + 1j * torch.randn(n, generator=gen, dtype=torch.float64)
        v_dir = torch.randn(A2[0].numel(), generator=gen, dtype=torch.float64) + 1j * torch.randn(A2[0].numel(), generator=gen, dtype=torch.float64)
    else:
        b_data = torch.randn(n, generator=gen, dtype=dtype)
        w = torch.randn(n, generator=gen, dtype=dtype)
        v_dir = torch.randn(A2[0].numel(), generator=gen, dtype=dtype)

    SOLVER_CACHE.clear()
    # Warm the cache with A1 (forward + backward) so A2 would collide on a
    # partial-sample cache in both forward and adjoint solves.
    v1 = A1[0].clone().requires_grad_(True)
    x1 = solve(SparseTensor(v1, A1[1], A1[2], A1[3]), b_data, backend="pyamg",
               method=method, atol=1e-12, maxiter=200)
    (w.conj() * x1).real.sum().backward()

    # Now compute first and second derivatives on A2 via PyAMG.
    v2 = A2[0].clone().requires_grad_(True)
    b2 = b_data.clone().requires_grad_(True)
    x2, info2 = solve(SparseTensor(v2, A2[1], A2[2], A2[3]), b2, backend="pyamg",
                      method=method, atol=1e-12, maxiter=200, return_info=True)
    loss2 = (w.conj() * x2).real.sum() + 0.5 * (x2.abs() ** 2).sum()
    g_v2, g_b2 = torch.autograd.grad(loss2, (v2, b2), create_graph=True)
    hvp_v2, hvp_b2 = torch.autograd.grad((g_v2 * v_dir.conj()).real.sum(), (v2, b2))

    # Reference via dense torch.linalg.solve.
    v2_ref = A2[0].clone().requires_grad_(True)
    b2_ref = b_data.clone().requires_grad_(True)
    M2_ref = torch.zeros(A2[3], dtype=dtype)
    M2_ref.index_put_((A2[1], A2[2]), v2_ref, accumulate=True)
    x2_ref = torch.linalg.solve(M2_ref, b2_ref)
    loss_ref = (w.conj() * x2_ref).real.sum() + 0.5 * (x2_ref.abs() ** 2).sum()
    g_v2_ref, g_b2_ref = torch.autograd.grad(loss_ref, (v2_ref, b2_ref), create_graph=True)
    hvp_v2_ref, hvp_b2_ref = torch.autograd.grad((g_v2_ref * v_dir.conj()).real.sum(), (v2_ref, b2_ref))

    assert info2.converged
    assert _rel_err(x2.detach(), x2_ref.detach()) < 1e-10
    assert _rel_err(g_v2.detach(), g_v2_ref.detach()) < 1e-9
    assert _rel_err(g_b2.detach(), g_b2_ref.detach()) < 1e-9
    assert _rel_err(hvp_v2.detach(), hvp_v2_ref.detach()) < 1e-8
    assert _rel_err(hvp_b2.detach(), hvp_b2_ref.detach()) < 1e-8


@needs_pyamg
def test_pyamg_float32_converges_cleanly():
    """In float32, a converged PyAMG solve reports converged=True without
    false negatives from COO vs CSR residual round-off."""
    A1, A2 = _swapped_diag_pair(n=40, dtype=torch.float32)
    b = torch.ones(40, dtype=torch.float32)
    SOLVER_CACHE.clear()

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        x1, info1 = solve(SparseTensor(*A1), b, backend="pyamg", atol=1e-6, maxiter=100,
                          return_info=True)
        x2, info2 = solve(SparseTensor(*A2), b, backend="pyamg", atol=1e-6, maxiter=100,
                          return_info=True)

    assert info1.converged and info2.converged
    assert _rel_err(x1, torch.linalg.solve(_dense(*A1), b)) < 1e-5
    assert _rel_err(x2, torch.linalg.solve(_dense(*A2), b)) < 1e-5
    assert not any("converge" in str(w.message) for w in rec)


@needs_pyamg
@pytest.mark.parametrize("requires_grad", [False, True], ids=["no-grad", "requires-grad"])
@pytest.mark.parametrize("wrap", ["from_numpy", "as_tensor"])
def test_pyamg_regression_shared_numpy_buffer_edit(wrap, requires_grad):
    """Editing a NumPy array wrapped via torch.from_numpy / torch.as_tensor
    does not increment _version; the cache must still compare contents and
    solve the updated system."""
    n = 30
    v0, r, c, shape = _tridiagonal(torch.full((n,), 4.0, dtype=torch.float64), -1.0, -1.0)
    arr = v0.numpy().copy()
    v = torch.from_numpy(arr) if wrap == "from_numpy" else torch.as_tensor(arr)
    if requires_grad:
        v.requires_grad_(True)
    b = torch.ones(n, dtype=torch.float64)
    A = SparseTensor(v, r, c, shape)
    SOLVER_CACHE.clear()

    x1, info1 = solve(A, b, backend="pyamg", atol=1e-10, maxiter=100, return_info=True)
    assert info1.converged
    assert _rel_err(x1.detach(), torch.linalg.solve(_dense(v.detach(), r, c, shape), b)) < 1e-10

    arr[0] = 20.0
    arr[7] = 12.0
    x2, info2 = solve(A, b, backend="pyamg", atol=1e-10, maxiter=100, return_info=True)
    ref2 = torch.linalg.solve(_dense(v.detach(), r, c, shape), b)
    assert info2.converged
    assert _rel_err(x2.detach(), ref2) < 1e-10


@needs_pyamg
def test_pyamg_regression_numpy_view_edit():
    """Editing values through ``val.numpy()[i] = ...`` does not increment
    _version; the second solve must rebuild and match the direct solution."""
    n = 30
    v, r, c, shape = _tridiagonal(torch.full((n,), 4.0, dtype=torch.float64), -1.0, -1.0)
    b = torch.ones(n, dtype=torch.float64)
    A = SparseTensor(v, r, c, shape)
    SOLVER_CACHE.clear()

    x1, info1 = solve(A, b, backend="pyamg", atol=1e-10, maxiter=100, return_info=True)
    assert info1.converged
    assert _rel_err(x1, torch.linalg.solve(_dense(v, r, c, shape), b)) < 1e-10

    v.numpy()[0] = 20.0
    v.numpy()[9] = 15.0
    x2, info2 = solve(A, b, backend="pyamg", atol=1e-10, maxiter=100, return_info=True)
    assert info2.converged
    assert _rel_err(x2, torch.linalg.solve(_dense(v, r, c, shape), b)) < 1e-10


@needs_pyamg
@pytest.mark.parametrize("requires_grad", [False, True], ids=["no-grad", "requires-grad"])
@pytest.mark.parametrize("op", ["setitem", "mul_", "copy_"])
def test_pyamg_regression_dot_data_in_place_edit(op, requires_grad):
    """Writing through ``val.data[...]`` / ``val.data.mul_`` / ``val.data.copy_``
    bypasses _version; the cache must still detect the changed values."""
    n = 30
    v, r, c, shape = _tridiagonal(torch.full((n,), 4.0, dtype=torch.float64), -1.0, -1.0)
    if requires_grad:
        v.requires_grad_(True)
    b = torch.ones(n, dtype=torch.float64)
    A = SparseTensor(v, r, c, shape)
    SOLVER_CACHE.clear()

    x1, info1 = solve(A, b, backend="pyamg", atol=1e-10, maxiter=100, return_info=True)
    assert info1.converged
    assert _rel_err(x1.detach(), torch.linalg.solve(_dense(v.detach(), r, c, shape), b)) < 1e-10

    if op == "setitem":
        v.data[0] = 20.0
        v.data[5] = 11.0
    elif op == "mul_":
        v.data.mul_(2.5)
    else:
        v.data.copy_(v.detach() * 3.0)

    x2, info2 = solve(A, b, backend="pyamg", atol=1e-10, maxiter=100, return_info=True)
    ref2 = torch.linalg.solve(_dense(v.detach(), r, c, shape), b)
    assert info2.converged
    assert _rel_err(x2.detach(), ref2) < 1e-10


@needs_pyamg
def test_pyamg_regression_row_dot_data_edit():
    """Editing index entries through ``row.data[i] = ...`` bypasses _version;
    the cache must still detect the changed sparsity pattern."""
    n = 30
    v, r, c, shape = _tridiagonal(torch.full((n,), 6.0, dtype=torch.float64), -1.0, -1.0)
    b = torch.ones(n, dtype=torch.float64)
    A = SparseTensor(v, r, c, shape)
    SOLVER_CACHE.clear()

    x1, info1 = solve(A, b, backend="pyamg", atol=1e-10, maxiter=100, return_info=True)
    assert info1.converged
    assert _rel_err(x1, torch.linalg.solve(_dense(v, r, c, shape), b)) < 1e-10

    # Move one off-diagonal entry to a different row via .data.
    r.data[n + 4] = 0
    x2, info2 = solve(A, b, backend="pyamg", atol=1e-10, maxiter=100, return_info=True)
    ref2 = torch.linalg.solve(_dense(v, r, c, shape), b)
    assert info2.converged
    assert _rel_err(x2, ref2) < 1e-10


@needs_pyamg
@pytest.mark.parametrize("requires_grad", [False, True], ids=["no-grad", "requires-grad"])
@pytest.mark.parametrize("kind", ["new-tensor", "conj-view"])
def test_pyamg_regression_dot_data_reassignment(kind, requires_grad):
    """Reassigning ``val.data = new_tensor`` or ``val.data = torch.conj(...)``
    keeps the same live Tensor object and _version; the cache must rebuild."""
    n = 30
    if kind == "conj-view":
        (v, r, c, shape), _ = _complex_imag_diag_pair(n=n)
        v = v.clone()
        # Give diagonal a nonzero imaginary part so conj(v) != v.
        v[:n] = v[:n] + 2.0j
        b = torch.ones(n, dtype=torch.complex128)
        method = "smoothed_aggregation"
    else:
        v, r, c, shape = _tridiagonal(torch.full((n,), 4.0, dtype=torch.float64), -1.0, -1.0)
        b = torch.ones(n, dtype=torch.float64)
        method = "ruge_stuben"
    if requires_grad:
        v.requires_grad_(True)
    A = SparseTensor(v, r, c, shape)
    SOLVER_CACHE.clear()

    x1, info1 = solve(A, b, backend="pyamg", method=method, atol=1e-10, maxiter=100,
                      return_info=True)
    assert info1.converged
    assert _rel_err(x1.detach(), torch.linalg.solve(_dense(v.detach(), r, c, shape), b)) < 1e-10

    if kind == "conj-view":
        v.data = torch.conj(v.detach())
    else:
        v.data = v.detach().clone() * 3.0

    x2, info2 = solve(A, b, backend="pyamg", method=method, atol=1e-10, maxiter=100,
                      return_info=True)
    ref2 = torch.linalg.solve(_dense(v.detach().resolve_conj(), r, c, shape), b)
    assert info2.converged
    assert _rel_err(x2.detach(), ref2) < 1e-10


@needs_pyamg
@needs_cuda
@pytest.mark.cuda
def test_pyamg_cuda_cache_exact_and_device_isolated():
    """On CUDA, colliding matrices and in-place edits rebuild accurately,
    and CPU vs CUDA copies of the same matrix never share a cache entry."""
    A1_cpu, A2_cpu = _swapped_diag_pair(n=32, dtype=torch.float64, device="cpu")
    A1_gpu = tuple(t.cuda() if isinstance(t, torch.Tensor) else t for t in A1_cpu)
    A2_gpu = tuple(t.cuda() if isinstance(t, torch.Tensor) else t for t in A2_cpu)
    b_cpu = torch.ones(32, dtype=torch.float64)
    b_gpu = b_cpu.cuda()

    SOLVER_CACHE.clear()
    x_cpu, info_cpu = solve(SparseTensor(*A1_cpu), b_cpu, backend="pyamg", atol=1e-10,
                            maxiter=100, return_info=True)
    x1_gpu, info1 = solve(SparseTensor(*A1_gpu), b_gpu, backend="pyamg", atol=1e-10,
                          maxiter=100, return_info=True)
    x2_gpu, info2 = solve(SparseTensor(*A2_gpu), b_gpu, backend="pyamg", atol=1e-10,
                          maxiter=100, return_info=True)
    assert x_cpu.device.type == "cpu"
    assert x1_gpu.is_cuda and x2_gpu.is_cuda
    assert info_cpu.converged and info1.converged and info2.converged
    assert _rel_err(x1_gpu.cpu(), torch.linalg.solve(_dense(*A1_cpu), b_cpu)) < 1e-10
    assert _rel_err(x2_gpu.cpu(), torch.linalg.solve(_dense(*A2_cpu), b_cpu)) < 1e-10

    # In-place mutation on CUDA tensor must also miss and solve accurately.
    v_gpu = A1_gpu[0].clone()
    A_mut = SparseTensor(v_gpu, A1_gpu[1], A1_gpu[2], A1_gpu[3])
    solve(A_mut, b_gpu, backend="pyamg", atol=1e-10, maxiter=100)
    v_gpu[1], v_gpu[2] = v_gpu[2].item(), v_gpu[1].item()
    xm_gpu, infom = solve(A_mut, b_gpu, backend="pyamg", atol=1e-10, maxiter=100,
                          return_info=True)
    assert infom.converged
    assert _rel_err(xm_gpu.cpu(), torch.linalg.solve(_dense(*A2_cpu), b_cpu)) < 1e-10
