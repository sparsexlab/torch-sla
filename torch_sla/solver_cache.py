"""LRU cache for expensive solver setup state.

Many sparse solvers do a lot of work that depends *only* on the matrix
sparsity pattern + numerical values, and that work is identical across
repeated solves with the same ``A``:

* PyAMG multigrid hierarchy (Ruge-Stuben coarsening, R/P operators)
* AmgX solver handles

The natural pattern is: build once per distinct matrix, reuse for every
subsequent solve. JAX-AMG (Liu, Fan, Wang -- arXiv:2606.09001) makes
exactly this point in its "solver caching" section.

This module provides a small, thread-safe, backend-agnostic LRU cache
keyed by an exact :class:`SparsityKey` representation of the matrix.
Backends opt in explicitly via :meth:`SolverCache.get_or_build`; user
code controls the cache through the module-level singleton
:data:`SOLVER_CACHE`.

Exact matching
--------------
A cached entry is reused only when the matrix shape, entry count, value
and index dtypes, devices, sparsity pattern, and **all** numerical values
match the matrix it was built from -- never from a partial sample,
probabilistic hash, or version-counter shortcut:

* **Hash bucketing**: immutable metadata ``(shape, dtypes, devices, nnz,
  tensor shapes)`` selects the candidate bucket in O(1) without reading
  tensor memory.
* **Exact confirmation on every hit**: every lookup compares ``val``,
  ``row``, and ``col`` element-wise with ``torch.equal`` against private
  detached, resolved, contiguous snapshots stored in the cache entry
  (checking values first so fixed-pattern value updates reject without
  reading indices). Weak references to the most recently matched tensor
  objects are used only to pick which candidate in a bucket to compare
  first, never to accept a hit without comparing contents -- so edits
  through shared NumPy buffers (``torch.from_numpy``, ``torch.as_tensor``,
  ``.numpy()``), ``.data`` writes or reassignments, and ordinary in-place
  PyTorch operations are all detected reliably.
* **Build snapshot integrity**: clones are taken *before* ``build()``
  runs, and after ``build()`` finishes the cache confirms (via ``_version``
  when available and exact ``torch.equal`` against the pre-build clones)
  that the caller's tensors did not change while ``build()`` ran; if they
  did, or if :meth:`SolverCache.clear` ran concurrently, the result is
  returned without being inserted into the cache.

Memory and eviction
-------------------
Each cached matrix entry holds detached, resolved, contiguous copies of
``(val, row, col)`` (about ``(val.element_size() + row.element_size() +
col.element_size()) * nnz`` bytes, e.g. 24 bytes/nnz for float64 with
int64 indices) and never retains caller tensors or autograd graphs.
Eviction is LRU with a bounded ``max_size`` (default 8); evicting or
clearing drops both the solver state and the matrix copies.
"""
from __future__ import annotations

import contextlib
import itertools
import threading
import weakref
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor


@contextlib.contextmanager
def _plain_tensors():
    """Create ordinary detached tensors even when called inside
    ``torch.inference_mode()`` or with grad enabled."""
    with torch.inference_mode(False), torch.no_grad():
        yield


def _tensor_version(t: Tensor) -> Optional[int]:
    """Return ``t._version`` for ordinary tensors, or ``None`` for inference
    tensors / wrappers without a version counter."""
    if not isinstance(t, Tensor) or t.is_inference():
        return None
    try:
        return t._version
    except RuntimeError:
        return None


def _weakref_or_none(t: Tensor) -> Optional[weakref.ref]:
    try:
        return weakref.ref(t)
    except TypeError:
        return None


def _clone_plain(t: Tensor) -> Tensor:
    """Private detached, resolved, minimal contiguous copy of ``t``."""
    with _plain_tensors():
        return t.detach().resolve_conj().resolve_neg().clone(
            memory_format=torch.contiguous_format
        )


# ====================================================================== #
# Matrix key & detached snapshot for exact matching
# ====================================================================== #
class SparsityKey:
    """Exact matrix identity probe for the solver cache.

    Captures shape, dtypes, devices, nnz, and tensor shapes in O(1) for
    hash bucketing, and carries temporary references to ``(val, row, col)``
    for the cache lookup. The cache never stores caller tensors directly;
    on insertion it snapshots detached contiguous copies and weak
    references.
    """

    __slots__ = (
        "shape",
        "dtype",
        "device",
        "device_type",
        "nnz",
        "_val",
        "_row",
        "_col",
        "_meta",
    )

    def __init__(self, val: Tensor, row: Tensor, col: Tensor,
                 shape: Tuple[int, int]):
        self.shape = tuple(shape)
        self.dtype = val.dtype
        self.device = val.device
        self.device_type = val.device.type
        self.nnz = int(row.numel())
        self._val = val
        self._row = row
        self._col = col
        self._meta = (
            self.shape,
            val.dtype,
            row.dtype,
            col.dtype,
            val.device,
            row.device,
            col.device,
            self.nnz,
            tuple(val.shape),
            tuple(row.shape),
            tuple(col.shape),
        )

    def __hash__(self) -> int:
        return hash(self._meta)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, SparsityKey):
            return NotImplemented
        if self._meta != other._meta:
            return False
        with torch.no_grad():
            return (
                torch.equal(self._val, other._val)
                and torch.equal(self._row, other._row)
                and torch.equal(self._col, other._col)
            )

    def __repr__(self) -> str:
        return (
            f"SparsityKey(shape={self.shape}, dtype={self.dtype}, "
            f"device={self.device}, nnz={self.nnz})"
        )


def make_key(val: Tensor, row: Tensor, col: Tensor,
             shape: Tuple[int, int]) -> SparsityKey:
    """Build an exact :class:`SparsityKey` probe for a COO triple."""
    return SparsityKey(val, row, col, shape)


class _MatrixSnapshot:
    """Detached copy of ``(val, row, col)`` for exact ``torch.equal`` matching,
    plus weak references used solely to prioritise candidate ordering within a
    bucket (never to accept a hit without comparing contents)."""

    __slots__ = (
        "val_clone",
        "row_clone",
        "col_clone",
        "val_ref",
        "row_ref",
        "col_ref",
    )

    def __init__(self, val: Tensor, row: Tensor, col: Tensor):
        self.val_clone = _clone_plain(val)
        self.row_clone = _clone_plain(row)
        self.col_clone = _clone_plain(col)
        self.val_ref: Optional[weakref.ref] = None
        self.row_ref: Optional[weakref.ref] = None
        self.col_ref: Optional[weakref.ref] = None
        self.remember(val, row, col)

    def remember(self, val: Tensor, row: Tensor, col: Tensor) -> None:
        """Record weak references to prioritise this entry on future lookups
        with the same tensor objects."""
        self.val_ref = _weakref_or_none(val)
        self.row_ref = _weakref_or_none(row)
        self.col_ref = _weakref_or_none(col)

    def matches_objects(self, val: Tensor, row: Tensor, col: Tensor) -> bool:
        """Whether ``(val, row, col)`` are the exact tensor objects this
        snapshot last matched. Used only for candidate ordering, never to
        accept a cache hit."""
        vr, rr, cr = self.val_ref, self.row_ref, self.col_ref
        return (
            vr is not None and vr() is val
            and rr is not None and rr() is row
            and cr is not None and cr() is col
        )

    def same_content(self, val: Tensor, row: Tensor, col: Tensor) -> bool:
        """Exact element-wise comparison of values and both index tensors.
        Checks values first so fixed-pattern value updates reject without
        reading the index arrays."""
        if (
            val.dtype != self.val_clone.dtype
            or row.dtype != self.row_clone.dtype
            or col.dtype != self.col_clone.dtype
            or val.device != self.val_clone.device
            or row.device != self.row_clone.device
            or col.device != self.col_clone.device
        ):
            return False
        with torch.no_grad():
            return (
                torch.equal(val, self.val_clone)
                and torch.equal(row, self.row_clone)
                and torch.equal(col, self.col_clone)
            )

    def equals_snapshot(self, other: "_MatrixSnapshot") -> bool:
        with torch.no_grad():
            return (
                torch.equal(self.val_clone, other.val_clone)
                and torch.equal(self.row_clone, other.row_clone)
                and torch.equal(self.col_clone, other.col_clone)
            )


class _CacheEntry:
    __slots__ = ("id", "bucket_key", "snapshots", "value")

    def __init__(
        self,
        entry_id: int,
        bucket_key: Any,
        snapshots: Tuple[_MatrixSnapshot, ...],
        value: Any,
    ):
        self.id = entry_id
        self.bucket_key = bucket_key
        self.snapshots = snapshots
        self.value = value


def _extract_key(
    key: Any,
) -> Tuple[Any, Tuple[Tuple[Tensor, Tensor, Tensor], ...]]:
    """Split a cache key into a hashable ``bucket_key`` and any
    ``(val, row, col)`` tensor probes embedded via :class:`SparsityKey`."""
    if isinstance(key, SparsityKey):
        return key._meta, ((key._val, key._row, key._col),)
    if isinstance(key, tuple):
        probes: List[Tuple[Tensor, Tensor, Tensor]] = []
        parts: List[Any] = []
        for item in key:
            if isinstance(item, SparsityKey):
                parts.append(item._meta)
                probes.append((item._val, item._row, item._col))
            else:
                parts.append(item)
        if probes:
            return tuple(parts), tuple(probes)
    return key, ()


# ====================================================================== #
# Thread-safe LRU cache
# ====================================================================== #
class SolverCache:
    """Bounded, thread-safe LRU cache for solver setup state.

    Backends call :meth:`get_or_build` with a key (typically a tuple of
    ``(backend_label, SparsityKey, frozen_config)``) and a thunk that
    constructs the expensive state on a cache miss.

    Every matrix cache hit is confirmed by exact ``torch.equal`` comparison
    of the values and both index tensors against private detached snapshots.
    The lock is not held while ``build()`` executes.

    Eviction policy: least-recently-used; LRU order tracked via
    ``OrderedDict`` re-insertion on touch.
    """

    def __init__(self, max_size: int = 8):
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        self._lock = threading.RLock()
        self._entries: OrderedDict[int, _CacheEntry] = OrderedDict()
        self._buckets: Dict[Any, List[int]] = {}
        self._ids = itertools.count()
        self._clear_epoch = 0
        self._insert_epoch = 0
        self._max_size = max_size
        self._hits = 0
        self._misses = 0

    # ------------------------------------------------------------------ #
    # Internal lookup & eviction (caller holds self._lock)
    # ------------------------------------------------------------------ #
    def _find_entry(
        self,
        bucket_key: Any,
        probes: Tuple[Tuple[Tensor, Tensor, Tensor], ...],
        *,
        remember: bool = True,
    ) -> Optional[_CacheEntry]:
        bucket = self._buckets.get(bucket_key)
        if not bucket:
            return None
        if not probes:
            for eid in reversed(bucket):
                entry = self._entries[eid]
                if not entry.snapshots:
                    return entry
            return None

        n_probes = len(probes)
        checked: set[int] = set()

        # Check entries whose weakrefs match the caller's tensor objects first
        # (still confirmed by exact torch.equal -- identity is never used to
        # accept a hit).
        for eid in reversed(bucket):
            entry = self._entries[eid]
            if len(entry.snapshots) == n_probes and all(
                snap.matches_objects(val, row, col)
                for snap, (val, row, col) in zip(entry.snapshots, probes)
            ):
                checked.add(eid)
                if all(
                    snap.same_content(val, row, col)
                    for snap, (val, row, col) in zip(entry.snapshots, probes)
                ):
                    return entry

        # Check remaining entries in the bucket (MRU first) by exact content.
        for eid in reversed(bucket):
            if eid in checked:
                continue
            entry = self._entries[eid]
            if len(entry.snapshots) == n_probes and all(
                snap.same_content(val, row, col)
                for snap, (val, row, col) in zip(entry.snapshots, probes)
            ):
                if remember:
                    for snap, (val, row, col) in zip(entry.snapshots, probes):
                        snap.remember(val, row, col)
                return entry

        return None

    def _find_entry_by_snapshots(
        self,
        bucket_key: Any,
        snapshots: Tuple[_MatrixSnapshot, ...],
    ) -> Optional[_CacheEntry]:
        bucket = self._buckets.get(bucket_key)
        if not bucket:
            return None
        n_snaps = len(snapshots)
        for eid in reversed(bucket):
            entry = self._entries[eid]
            if len(entry.snapshots) == n_snaps and all(
                es.equals_snapshot(ns)
                for es, ns in zip(entry.snapshots, snapshots)
            ):
                return entry
        return None

    def _touch(self, entry: _CacheEntry) -> None:
        self._entries.move_to_end(entry.id)
        bucket = self._buckets.get(entry.bucket_key)
        if bucket is not None and bucket[-1] != entry.id:
            bucket.remove(entry.id)
            bucket.append(entry.id)

    def _evict(self) -> None:
        while len(self._entries) > self._max_size:
            evicted_id, evicted = self._entries.popitem(last=False)
            bucket = self._buckets.get(evicted.bucket_key)
            if bucket is not None:
                bucket.remove(evicted_id)
                if not bucket:
                    del self._buckets[evicted.bucket_key]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def get_or_build(self, key: Any, build: Callable[[], Any]) -> Any:
        """Return the cached value for ``key``, or build + insert it.

        On a hit the entry is moved to the LRU front. On a miss the
        ``build`` thunk runs once (without holding the cache lock) and its
        return value is inserted; oldest entries are evicted until
        ``len(self) <= max_size``.
        """
        bucket_key, probes = _extract_key(key)
        with self._lock:
            entry = self._find_entry(bucket_key, probes)
            if entry is not None:
                self._hits += 1
                self._touch(entry)
                return entry.value
            self._misses += 1
            clear_epoch = self._clear_epoch
            insert_epoch = self._insert_epoch

        # Snapshot detached copies BEFORE build() so the stored clones match
        # the matrix build() reads. Record _version counters too so ABA edits
        # during build() are refused.
        pre_versions: List[Tuple[Optional[int], Optional[int], Optional[int]]] = [
            (_tensor_version(val), _tensor_version(row), _tensor_version(col))
            for val, row, col in probes
        ]
        pre_snapshots: List[_MatrixSnapshot] = [
            _MatrixSnapshot(val, row, col)
            for val, row, col in probes
        ]

        value = build()

        # Confirm after build() that caller tensors still equal the pre-build
        # snapshots (checking each non-inference tensor's _version on its own
        # as well as exact torch.equal).
        cacheable = True
        for (val, row, col), vers, snap in zip(probes, pre_versions, pre_snapshots):
            if any(
                v0 is not None and _tensor_version(t) != v0
                for t, v0 in zip((val, row, col), vers)
            ):
                cacheable = False
                break
            if not snap.same_content(val, row, col):
                cacheable = False
                break

        if not cacheable:
            return value

        snapshots = tuple(pre_snapshots)
        with self._lock:
            # If clear() ran while build() was in flight, do not insert stale state.
            if self._clear_epoch != clear_epoch:
                return value
            # Re-scan the bucket for concurrent duplicates only when another
            # thread inserted an entry while build() was running.
            if self._insert_epoch != insert_epoch:
                if probes:
                    existing = self._find_entry_by_snapshots(bucket_key, snapshots)
                else:
                    existing = self._find_entry(bucket_key, (), remember=False)
                if existing is not None:
                    self._touch(existing)
                    return existing.value

            entry_id = next(self._ids)
            entry = _CacheEntry(entry_id, bucket_key, snapshots, value)
            self._entries[entry_id] = entry
            self._buckets.setdefault(bucket_key, []).append(entry_id)
            self._insert_epoch += 1
            self._evict()
            return value

    def clear(self) -> None:
        """Drop all entries. Cumulative hit/miss counters are preserved."""
        with self._lock:
            self._clear_epoch += 1
            self._entries.clear()
            self._buckets.clear()

    def stats(self) -> Dict[str, int]:
        """Return a snapshot of cache stats: ``{'hits', 'misses', 'size', 'max_size'}``."""
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "size": len(self._entries),
                "max_size": self._max_size,
            }

    def set_max_size(self, max_size: int) -> None:
        """Resize the cache. Excess entries are evicted (LRU first)."""
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        with self._lock:
            self._max_size = max_size
            self._evict()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: Any) -> bool:
        bucket_key, probes = _extract_key(key)
        with self._lock:
            return self._find_entry(bucket_key, probes, remember=False) is not None

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"SolverCache(hits={s['hits']}, misses={s['misses']}, "
            f"size={s['size']}/{s['max_size']})"
        )


# ====================================================================== #
# Module-level singleton
# ====================================================================== #
SOLVER_CACHE = SolverCache(max_size=8)
"""The cache instance reused by every backend.

The cache is transparent infrastructure: users never construct one
themselves and the surrounding ``SolverCache`` class / ``SparsityKey``
class / ``make_key`` helper are package-internal. The singleton exposes
a small surface for diagnostics and tuning:

* ``SOLVER_CACHE.clear()`` -- drop all entries
* ``SOLVER_CACHE.set_max_size(N)`` -- resize (evicts overflow)
* ``SOLVER_CACHE.stats()`` -- ``{hits, misses, size, max_size}``
"""


# Only the singleton is part of the user-facing surface. The
# ``SolverCache`` class, ``SparsityKey``, and ``make_key`` are
# intra-package implementation details -- backends import them via
# explicit relative imports.
__all__ = ["SOLVER_CACHE"]
