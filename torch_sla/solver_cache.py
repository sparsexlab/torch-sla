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

Exact matching and fast path
----------------------------
A cached entry is reused only when the matrix shape, entry count, value
and index dtypes, devices, sparsity pattern, and **all** numerical values
match the matrix it was built from -- never from a partial sample or
probabilistic hash:

* **O(1) identity fast path**: each cached entry keeps weak references
  and ``_version`` counters for the ``(val, row, col)`` tensors it last
  matched. When the caller passes the exact same live tensor objects and
  none of their ``_version`` counters moved (any PyTorch in-place write
  to a tensor or any view sharing its storage increments ``_version``),
  the lookup hits immediately without reading tensor memory or
  synchronizing CUDA devices.
* **Exact content fallback**: when new tensor objects are passed (e.g.
  cloned tensors, conjugate/negated views, or inference tensors which
  have no ``_version`` counter), or after an in-place edit bumps
  ``_version``, the cache compares all entries with ``torch.equal``
  against detached, contiguous private copies stored in the entry.
* **Caveat shared with PyTorch autograd**: mutations that deliberately
  bypass PyTorch's version counter (writing through deprecated ``.data``,
  a NumPy buffer sharing the memory, or raw ``data_ptr()``) are not
  visible to the version counter; call :meth:`SOLVER_CACHE.clear` after
  such writes.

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
    """Detached copy of ``(val, row, col)`` plus weakrefs and ``_version``
    counters for O(1) identity hits on unchanged caller tensors."""

    __slots__ = (
        "val_clone",
        "row_clone",
        "col_clone",
        "val_ref",
        "row_ref",
        "col_ref",
        "val_version",
        "row_version",
        "col_version",
    )

    def __init__(self, val: Tensor, row: Tensor, col: Tensor):
        self.val_clone = _clone_plain(val)
        self.row_clone = _clone_plain(row)
        self.col_clone = _clone_plain(col)
        self.val_ref: Optional[weakref.ref] = None
        self.row_ref: Optional[weakref.ref] = None
        self.col_ref: Optional[weakref.ref] = None
        self.val_version: Optional[int] = None
        self.row_version: Optional[int] = None
        self.col_version: Optional[int] = None
        self.remember(val, row, col)

    def remember(self, val: Tensor, row: Tensor, col: Tensor) -> None:
        """Record weak references and ``_version`` counters for the O(1) fast
        path (skipped for inference tensors or wrappers without ``_version``)."""
        vv = _tensor_version(val)
        if vv is not None:
            ref = _weakref_or_none(val)
            self.val_ref = ref
            self.val_version = vv if ref is not None else None
        else:
            self.val_ref = None
            self.val_version = None

        rv = _tensor_version(row)
        if rv is not None:
            ref = _weakref_or_none(row)
            self.row_ref = ref
            self.row_version = rv if ref is not None else None
        else:
            self.row_ref = None
            self.row_version = None

        cv = _tensor_version(col)
        if cv is not None:
            ref = _weakref_or_none(col)
            self.col_ref = ref
            self.col_version = cv if ref is not None else None
        else:
            self.col_ref = None
            self.col_version = None

    def _same_val(self, val: Tensor) -> bool:
        ref = self.val_ref
        return (
            ref is not None
            and ref() is val
            and val._version == self.val_version
        )

    def _same_row(self, row: Tensor) -> bool:
        ref = self.row_ref
        return (
            ref is not None
            and ref() is row
            and row._version == self.row_version
        )

    def _same_col(self, col: Tensor) -> bool:
        ref = self.col_ref
        return (
            ref is not None
            and ref() is col
            and col._version == self.col_version
        )

    def same_objects(self, val: Tensor, row: Tensor, col: Tensor) -> bool:
        """O(1) identity + version-counter match (no tensor reads, no sync)."""
        return (
            self._same_val(val)
            and self._same_row(row)
            and self._same_col(col)
        )

    def same_content(self, val: Tensor, row: Tensor, col: Tensor) -> bool:
        """Exact element-wise comparison, skipping tensors already verified by
        identity. Checks values first so fixed-pattern value updates reject
        without reading the index arrays."""
        with torch.no_grad():
            if not self._same_val(val) and not torch.equal(val, self.val_clone):
                return False
            if not self._same_row(row) and not torch.equal(row, self.row_clone):
                return False
            if not self._same_col(col) and not torch.equal(col, self.col_clone):
                return False
        return True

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

    Repeated calls with the same unmodified tensor objects hit in O(1)
    without reading tensor memory; equal copies hit via exact
    ``torch.equal`` comparison against private detached snapshots.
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
        # Pass 1 (O(1)): identity + _version check over all candidates, MRU first.
        for eid in reversed(bucket):
            entry = self._entries[eid]
            if len(entry.snapshots) == n_probes and all(
                snap.same_objects(val, row, col)
                for snap, (val, row, col) in zip(entry.snapshots, probes)
            ):
                return entry

        # Pass 2 (exact): element-wise comparison against detached clones, MRU first.
        for eid in reversed(bucket):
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

        # Record versions before build(); snapshot inference tensors (which
        # have no version counter) up front so mutations inside build()
        # cannot desynchronise the snapshot.
        pre_versions: List[Tuple[Optional[int], Optional[int], Optional[int]]] = []
        pre_snapshots: List[Optional[_MatrixSnapshot]] = []
        for val, row, col in probes:
            vers = (_tensor_version(val), _tensor_version(row), _tensor_version(col))
            pre_versions.append(vers)
            if None in vers:
                pre_snapshots.append(_MatrixSnapshot(val, row, col))
            else:
                pre_snapshots.append(None)

        value = build()

        snapshots_list: List[_MatrixSnapshot] = []
        cacheable = True
        for (val, row, col), vers, snap in zip(probes, pre_versions, pre_snapshots):
            if snap is not None:
                snapshots_list.append(snap)
            else:
                if (_tensor_version(val), _tensor_version(row), _tensor_version(col)) != vers:
                    cacheable = False
                    break
                new_snap = _MatrixSnapshot(val, row, col)
                # Guard against a concurrent in-place edit during cloning.
                if (_tensor_version(val), _tensor_version(row), _tensor_version(col)) != vers:
                    cacheable = False
                    break
                snapshots_list.append(new_snap)

        if not cacheable:
            return value

        snapshots = tuple(snapshots_list)
        with self._lock:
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
            self._evict()
            return value

    def clear(self) -> None:
        """Drop all entries. Cumulative hit/miss counters are preserved."""
        with self._lock:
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
