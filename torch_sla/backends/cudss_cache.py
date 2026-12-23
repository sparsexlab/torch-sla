"""cuDSS plans kept per sparsity pattern: :data:`CUDSS_CACHE`.

A cuDSS solve has three phases. The *analysis* (reordering + symbolic
factorization) depends on the sparsity pattern only and is by far the most
expensive one; the *numeric factorization* depends on the values; the *solve*
on the right-hand side. :func:`torch_sla.backends.nvmath_backend.nvmath_solve`
-- and through it ``SparseTensor.solve(..., backend="cudss")``, ``spsolve``,
``solve_batch``, the cuDSS backward passes and the CUDA determinant gradient --
takes its solver from this cache, which keeps the live cuDSS state (analysis
and factors together) of recently used patterns:

* the same matrix again: only the SOLVE phase runs;
* new values of a known pattern: numeric factorization + SOLVE;
* a new pattern: analysis + factorization + SOLVE, as in torch-sla 0.4.1.

The memory kept is cuDSS's permanent device memory of each plan (the factors:
0.03 GiB at 10 k unknowns, 0.36 GiB at 100 k, 8 GiB at 1 M for a 3-D Laplacian)
plus copies of the index tensors. It is bounded by :meth:`CudssCache.set_limits`
(8 plans, 25 % of each GPU's memory by default) and released by
:meth:`CudssCache.clear`; ``CUDSS_CACHE.enabled = False`` or the environment
variable ``TORCH_SLA_CUDSS_CACHE=0`` restores the 0.4.1 behaviour (nothing kept).
"""

import atexit
import contextlib
import itertools
import math
import numbers
import os
import weakref
from collections import OrderedDict

import torch

from . import nvmath_backend as _nvb
from .nvmath_backend import _LOCK, CudssEngine

__all__ = ["CUDSS_CACHE", "CudssCache"]

_COUNTERS = ("pattern_hits", "pattern_misses", "value_hits", "analyses", "factorizations",
             "solves", "evictions", "temporary", "oom_clears", "fallbacks")


class _DeviceBytes(dict):
    """``{str(device): bytes}``; a device without plans reads as 0."""

    def __missing__(self, key):
        return 0


def _check_limit(name, value):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
        raise ValueError(f"{name} must be an int >= 0, got {value!r}")
    return int(value)


def _clone_index(t):
    """Private detached, resolved, contiguous copy of an index tensor."""
    with _nvb._plain_tensors():
        return t.detach().resolve_conj().resolve_neg().clone(
            memory_format=torch.contiguous_format
        )


def _same_tensor(a, b):
    if a.dtype != b.dtype or a.device != b.device or a.shape != b.shape:
        return False
    with torch.no_grad():
        return bool(torch.equal(a, b))


def _tensor_version(t):
    """``t._version`` for ordinary tensors, or None for inference tensors."""
    if not isinstance(t, torch.Tensor) or _nvb._is_inference(t):
        return None
    try:
        return t._version
    except RuntimeError:
        return None


def _weakref_or_none(t):
    try:
        return weakref.ref(t)
    except TypeError:
        return None


class _Entry:
    """One cached plan: the engine and the pattern it stands for."""

    __slots__ = ("id", "key", "engine", "device", "row_clone", "col_clone", "row_ref", "col_ref",
                 "nbytes", "leased", "removed", "twin_counted")

    def __init__(self, ident, key, engine, row, col, row_clone=None, col_clone=None):
        self.id = ident
        self.key = key
        self.engine = engine
        self.device = engine.device
        self.row_clone = _clone_index(row) if row_clone is None else row_clone
        if col_clone is not None:
            self.col_clone = col_clone
        elif col is row:
            self.col_clone = self.row_clone
        else:
            self.col_clone = _clone_index(col)
        self.row_ref = self.col_ref = None
        self.remember(row, col)
        self.nbytes = 0
        self.leased = False
        self.removed = False
        self.twin_counted = False

    def remember(self, row, col):
        """Record weak references to ``row`` / ``col`` solely to prioritise
        candidate ordering on lookup (never to accept a hit without
        ``same_content``)."""
        self.row_ref = _weakref_or_none(row)
        self.col_ref = _weakref_or_none(col)

    def matches_objects(self, row, col):
        rr, cr = self.row_ref, self.col_ref
        return rr is not None and cr is not None and rr() is row and cr() is col

    def same_content(self, row, col):
        return (_same_tensor(row, self.row_clone)
                and (col is row and self.col_clone is self.row_clone
                     or _same_tensor(col, self.col_clone)))

    def clone_bytes(self):
        n = self.row_clone.numel() * self.row_clone.element_size()
        if self.col_clone is not self.row_clone:
            n += self.col_clone.numel() * self.col_clone.element_size()
        return n


def _index_bytes(row, col):
    n = row.numel() * row.element_size()
    if col is not row:
        n += col.numel() * col.element_size()
    return n


def _config_key(frozen):
    """The configuration's part of a plan's key: every value with its type, so that
    ``1``, ``1.0`` and ``True`` (equal in Python) never share a plan and a value
    the binding refuses cannot ride on the plan of an accepted equal one."""
    return tuple((name, type(value), value) for name, value in frozen)


class CudssCache:
    """Live cuDSS solvers (analysis + factors) kept per sparsity pattern.

    Use the module-level singleton :data:`torch_sla.CUDSS_CACHE`; this class is
    not meant to be instantiated by users.

    A pattern is identified by the content of ``(row, col, shape)``, compared
    exactly against private copies of the index tensors via ``torch.equal`` on
    every lookup -- never by a hash, a sample, or an unverified identity /
    version-counter shortcut. Weak references to the last matched ``row`` /
    ``col`` objects are used only to pick which candidate to compare first, so
    in-place edits, ``.data`` writes, shared NumPy / external buffer edits, and
    inference-mode tensors are all detected reliably.

    The key of a plan also contains the device, ``n``, the number of COO
    entries, the value and index dtypes, the matrix type and the cuDSS
    configuration; the value of ``matrix_type`` matters, so a matrix solved as
    ``spd`` and as ``general`` has two plans.

    **Limits.** At most ``max_plans`` plans (default 8) in total and at most
    ``max_bytes`` bytes per device (default automatic, ``stats()["max_bytes"]``
    is then ``None``: 25 % of a CUDA device's memory, unlimited elsewhere;
    ``set_limits(max_bytes="auto")`` restores it after an explicit budget). A
    plan's bytes are cuDSS's permanent device-memory estimate plus
    the engine's buffers and the index copies. A plan larger than the budget
    of its device, or any plan when ``max_plans == 0``, is used for its solve
    and freed (as torch-sla 0.4.1 did); otherwise the least recently used plans
    are freed until the limits hold. When cuDSS or PyTorch runs out of memory
    while a plan is built or factorised, the cache frees every plan not in use,
    empties PyTorch's CUDA cache and tries once more.

    **A differentiable solve of a general matrix keeps two plans**: ``A`` for
    the forward pass and ``A^H`` for the backward pass (cuDSS cannot solve with
    the transpose of its factors). It needs ``max_plans >= 2`` and a byte budget
    of twice one plan; otherwise the two evict each other and every forward and
    backward pass pays a full analysis (``stats()["evictions"]`` grows).
    Symmetric and Hermitian types use one plan for both passes.

    **Duplicates.** With duplicate COO entries the stored values are sums
    formed by ``index_add_``, whose rounding may differ from call to call on
    CUDA: an unchanged matrix can then be refactorised once more (same result).
    Under ``torch.use_deterministic_algorithms(True)`` PyTorch sums
    deterministically (measured with PyTorch 2.12).

    **Turning it off.** ``CUDSS_CACHE.enabled = False`` (which also frees every
    plan) or ``TORCH_SLA_CUDSS_CACHE=0`` / ``false`` / ``off`` in the
    environment before ``torch_sla`` is imported: every solve then runs analysis,
    factorization and solve and keeps nothing.

    Plans live in the process that made them; ``clear()`` runs at exit.
    """

    def __init__(self, max_plans=8, max_bytes=None):
        env = os.environ.get("TORCH_SLA_CUDSS_CACHE")
        self._enabled = not (env is not None and env.lower() in ("0", "false", "off"))
        self._max_plans = _check_limit("max_plans", max_plans)
        self._max_bytes = None if max_bytes is None else _check_limit("max_bytes", max_bytes)
        self._entries = OrderedDict()           # id -> _Entry, least recently used first
        self._ids = itertools.count()
        self._counters = dict.fromkeys(_COUNTERS, 0)
        self._device_totals = {}

    # ------------------------------------------------------------------ #
    # public surface
    # ------------------------------------------------------------------ #
    @property
    def enabled(self):
        """Whether plans are kept. Setting ``False`` also frees every plan."""
        return self._enabled

    @enabled.setter
    def enabled(self, value):
        value = bool(value)
        with _LOCK:
            self._enabled = value
            if not value:
                self.clear()

    @property
    def max_plans(self):
        """Maximum number of plans kept (all devices together)."""
        return self._max_plans

    @max_plans.setter
    def max_plans(self, value):
        self.set_limits(max_plans=value)

    @property
    def max_bytes(self):
        """Byte budget per device, or ``None`` while it is automatic (25 % of a
        CUDA device's memory, unlimited on any other device). Assigning ``None``
        or ``"auto"`` restores the automatic budget."""
        return self._max_bytes

    @max_bytes.setter
    def max_bytes(self, value):
        self.set_limits(max_bytes="auto" if value is None else value)

    def set_limits(self, max_plans=None, max_bytes=None):
        """Change the limits and free plans at once until they hold.

        Parameters
        ----------
        max_plans : int, optional
            Maximum number of plans (``>= 0``; 0 keeps nothing). ``None`` leaves
            the limit unchanged.
        max_bytes : int or ``"auto"``, optional
            Byte budget per device (``>= 0``), or ``"auto"`` for the automatic
            budget (25 % of a CUDA device's memory, unlimited elsewhere; the
            initial setting). ``None`` leaves it unchanged.

        Raises
        ------
        ValueError
            A limit that is not an integer ``>= 0`` (or ``"auto"`` for ``max_bytes``).
        """
        new_plans = None if max_plans is None else _check_limit("max_plans", max_plans)
        auto_bytes = isinstance(max_bytes, str) and max_bytes.lower() == "auto"
        new_bytes = None if (max_bytes is None or auto_bytes) else _check_limit("max_bytes", max_bytes)
        with _LOCK:
            if new_plans is not None:
                self._max_plans = new_plans
            if auto_bytes:
                self._max_bytes = None
            elif new_bytes is not None:
                self._max_bytes = new_bytes
            self._evict()

    def clear(self):
        """Free every plan now (a plan in use is freed when its solve ends).
        The counters are kept."""
        with _LOCK:
            for entry in list(self._entries.values()):
                self._entries.pop(entry.id, None)
                entry.removed = True
                if not entry.leased:
                    entry.engine.free()

    def stats(self):
        """Counters and current state.

        Returns
        -------
        dict
            ``plans`` (number kept), ``bytes`` (``{str(device): bytes}``),
            ``max_plans``, ``max_bytes``, ``enabled``; ``pattern_hits`` and
            ``pattern_misses`` (lookups), ``value_hits`` (solves without a
            numeric factorization), ``analyses``, ``factorizations``, ``solves``,
            ``evictions`` (plans freed for the limits), ``temporary`` (solvers
            built for one call and not kept), ``oom_clears``, ``fallbacks``
            (cuDSS solves of :func:`torch_sla.spsolve` and the functions built on
            it that were redone by SciPy, ``on_failure="fallback"``; the
            fallbacks of a :class:`~torch_sla.SparseFactorization` count in its
            own :meth:`~torch_sla.SparseFactorization.info`).
        """
        with _LOCK:
            nbytes = _DeviceBytes()
            for entry in self._entries.values():
                key = str(entry.device)
                nbytes[key] = nbytes.get(key, 0) + entry.nbytes
            out = {
                "plans": len(self._entries),
                "bytes": nbytes,
                "max_plans": self._max_plans,
                "max_bytes": self._max_bytes,
                "enabled": self._enabled,
            }
            out.update(self._counters)
            return out

    def reset_stats(self):
        """Set the counters of :meth:`stats` to zero (the plans are kept; the
        gauges ``plans``, ``bytes``, the limits and ``enabled`` are unchanged)."""
        with _LOCK:
            self._counters = dict.fromkeys(_COUNTERS, 0)

    def _count_fallback(self):
        """One cuDSS solve of ``spsolve`` was redone by SciPy (internal)."""
        with _LOCK:
            self._counters["fallbacks"] += 1

    def __len__(self):
        with _LOCK:
            return len(self._entries)

    def __repr__(self):
        s = self.stats()
        return (f"CudssCache(enabled={s['enabled']}, plans={s['plans']}/{s['max_plans']}, "
                f"bytes={dict(s['bytes'])}, pattern_hits={s['pattern_hits']}, "
                f"pattern_misses={s['pattern_misses']}, value_hits={s['value_hits']})")

    # ------------------------------------------------------------------ #
    # leases
    # ------------------------------------------------------------------ #
    @contextlib.contextmanager
    def lease(self, val, row, col, shape, matrix_type, config=None):
        """Lend a factorised engine for the matrix ``(val, row, col, shape)`` (internal).

        Same matrix as last time: no cuDSS work. Same pattern, new values: the
        numeric factorization. New pattern: analysis + factorization. While
        leased, the plan is not handed out, changed or freed by anybody else; a
        second request for it (another thread, a re-entrant call) gets a
        temporary engine. The lock is not held while the body runs. ``config``
        is ``None``, a :class:`~torch_sla.CudssOptions` or a raw configuration
        (see :meth:`CudssEngine.from_coo`); equal configurations share plans.
        """
        n = _nvb._square_size(shape)
        auto = isinstance(matrix_type, str) and matrix_type.lower() == "auto"
        # The index bounds are checked here only before a detection; on a miss
        # CudssEngine.from_coo checks them (a cache hit pays no synchronisation).
        _nvb._check_coo(val, row, col, n, bounds=auto)
        if auto:
            matrix_type = _nvb.detect_matrix_type(val, row, col, (n, n))
        mtype = _nvb._normalise_matrix_type(matrix_type, val.dtype)
        frozen = _nvb._freeze_config(config)

        entry = engine = None
        temporary = True
        solves_before = 0
        try:
            entry, engine, temporary = self._acquire(val, row, col, n, mtype, frozen)
            solves_before = engine.n_solves
            yield engine
        finally:
            if engine is not None:
                with _LOCK:
                    self._counters["solves"] += max(0, engine.n_solves - solves_before)
                    self._release(entry, engine, temporary)

    def _acquire(self, val, row, col, n, mtype, frozen):
        counted = []           # the lease's lookup outcome is counted once, also over a retry
        try:
            return self._acquire_once(val, row, col, n, mtype, frozen, counted)
        except Exception as exc:  # noqa: BLE001
            if not _nvb._is_oom(exc):
                raise
        self._oom_clear(val.device)
        return self._acquire_once(val, row, col, n, mtype, frozen, counted)

    def _acquire_once(self, val, row, col, n, mtype, frozen, counted):
        binding = _nvb._load_cudss()[0]
        key = (binding, val.device, n, row.numel(), val.dtype, row.dtype, col.dtype, mtype,
               _config_key(frozen))
        entry = None
        with _LOCK:
            enabled = self._enabled
            if enabled:
                entry = self._lookup(key, row, col)
                if entry is not None:
                    entry.leased = True
                    self._entries.move_to_end(entry.id)
                    if not counted:
                        self._counters["pattern_hits"] += 1
                        counted.append("hit")

        if entry is not None:
            engine = entry.engine
            try:
                changed = engine.set_values(val)
                if changed or engine.generation == 0:
                    self._factorize(engine)
                else:
                    with _LOCK:
                        self._counters["value_hits"] += 1
            except BaseException:
                with _LOCK:
                    entry.leased = False
                    self._drop(entry)
                raise
            return entry, engine, False

        # Snapshot versions and detached index clones BEFORE the engine reads
        # them: if row/col change (including via .data or a shared buffer)
        # while the plan is built, the plan is not cached.
        pre_versions = (_tensor_version(row), _tensor_version(col))
        row_clone = col_clone = None
        if enabled and self._max_plans > 0 and _index_bytes(row, col) <= self._budget(val.device):
            row_clone = _clone_index(row)
            col_clone = row_clone if col is row else _clone_index(col)
        engine = CudssEngine.from_coo(val, row, col, (n, n), mtype, config=frozen)
        if enabled and not counted:
            with _LOCK:
                self._counters["pattern_misses"] += 1
            counted.append("miss")
        entry = None
        try:
            self._factorize(engine)
            with _LOCK:
                keep = enabled and self._enabled and self._max_plans > 0 and row_clone is not None
                if keep:
                    nbytes = engine.info()["device_memory_bytes"] + _index_bytes(row_clone, col_clone)
                    unchanged = (
                        not any(
                            v0 is not None and _tensor_version(t) != v0
                            for t, v0 in zip((row, col), pre_versions)
                        )
                        and _same_tensor(row, row_clone)
                        and (col is row or _same_tensor(col, col_clone))
                    )
                    keep = (nbytes <= self._budget(engine.device)
                            and unchanged
                            and not self._has_equal(key, row_clone, col_clone))
                if not keep:
                    self._counters["temporary"] += 1
                    return None, engine, True
                entry = _Entry(next(self._ids), key, engine, row, col,
                               row_clone=row_clone, col_clone=col_clone)
                entry.nbytes = nbytes
                entry.leased = True
                self._entries[entry.id] = entry
                self._evict(protect=entry)
                return entry, engine, False
        except BaseException:
            # A new engine is owned by nobody until the lease body starts.
            with _LOCK:
                if entry is not None:
                    self._entries.pop(entry.id, None)
                    entry.removed = True
                engine.free()
            raise

    def _factorize(self, engine):
        analyses, factorizations = engine.n_analyses, engine.n_factorizations
        try:
            engine.factorize()
        finally:
            with _LOCK:
                self._counters["analyses"] += engine.n_analyses - analyses
                self._counters["factorizations"] += engine.n_factorizations - factorizations

    def _release(self, entry, engine, temporary):
        """End of a lease (lock held): unmark; free what is not kept; count the
        memory of a twin (``A^H`` factors) the engine gained during the lease."""
        if temporary or entry is None:
            engine.free()
            return
        entry.leased = False
        if entry.removed:
            engine.free()
        elif engine.freed:
            self._entries.pop(entry.id, None)
            entry.removed = True
        elif getattr(engine, "_twin", None) is not None and not entry.twin_counted:
            entry.twin_counted = True
            entry.nbytes = engine.info()["device_memory_bytes"] + entry.clone_bytes()
            self._evict()

    # ------------------------------------------------------------------ #
    # internals (lock held)
    # ------------------------------------------------------------------ #
    def _lookup(self, key, row, col):
        """Most recently used unleased entry for this key and pattern: check
        object-matched candidates first, always confirming exact content."""
        candidates = [e for e in reversed(self._entries.values())
                      if not e.leased and not e.removed and e.key == key]
        if not candidates:
            return None
        checked = set()
        for entry in candidates:
            if entry.matches_objects(row, col):
                checked.add(entry.id)
                if entry.same_content(row, col):
                    return entry
        for entry in candidates:
            if entry.id in checked:
                continue
            if entry.same_content(row, col):
                entry.remember(row, col)
                return entry
        return None

    def _has_equal(self, key, row, col):
        """Whether a plan of this pattern exists (leased or not)."""
        candidates = [e for e in self._entries.values() if not e.removed and e.key == key]
        return any(e.same_content(row, col) for e in candidates)

    def _drop(self, entry):
        self._entries.pop(entry.id, None)
        entry.removed = True
        entry.engine.free()

    def _budget(self, device):
        if self._max_bytes is not None:
            return self._max_bytes
        if device.type == "cuda":
            index = device.index if device.index is not None else torch.cuda.current_device()
            total = self._device_totals.get(index)
            if total is None:
                total = torch.cuda.get_device_properties(index).total_memory
                self._device_totals[index] = total
            return total // 4
        return math.inf

    def _device_bytes(self, device):
        return sum(e.nbytes for e in self._entries.values() if e.device == device)

    def _evict_one(self, entry):
        self._entries.pop(entry.id, None)
        entry.removed = True
        self._counters["evictions"] += 1
        if not entry.leased:
            entry.engine.free()

    def _victim(self, protect, device=None):
        """The least recently used unleased entry (on ``device``), else the least
        recently used leased one; never ``protect``. A leased victim is only
        detached (its memory returns when its lease ends), so unleased ones go first."""
        leased = None
        for e in self._entries.values():
            if e is protect or (device is not None and e.device != device):
                continue
            if not e.leased:
                return e
            if leased is None:
                leased = e
        return leased

    def _evict(self, protect=None):
        """Free least recently used plans until the byte budget of every device
        and ``max_plans`` hold (``protect`` is never chosen)."""
        for device in {e.device for e in self._entries.values()}:
            budget = self._budget(device)
            while self._device_bytes(device) > budget:
                victim = self._victim(protect, device)
                if victim is None:
                    break
                self._evict_one(victim)
        while len(self._entries) > self._max_plans:
            victim = self._victim(protect)
            if victim is None:
                break
            self._evict_one(victim)

    def _oom_clear(self, device=None):
        """Memory pressure: free every plan not in use, empty PyTorch's CUDA cache."""
        with _LOCK:
            for entry in list(self._entries.values()):
                if not entry.leased:
                    self._entries.pop(entry.id, None)
                    entry.removed = True
                    entry.engine.free()
            self._counters["oom_clears"] += 1
        if device is not None and torch.device(device).type == "cuda":
            torch.cuda.empty_cache()


CUDSS_CACHE = CudssCache()
"""The cuDSS plan cache used by every cuDSS solve; see :class:`CudssCache`.

* ``CUDSS_CACHE.enabled = False`` -- keep nothing (also frees every plan)
* ``CUDSS_CACHE.set_limits(max_plans=..., max_bytes=...)`` -- bounds
* ``CUDSS_CACHE.clear()`` -- free every plan now
* ``CUDSS_CACHE.stats()`` -- counters and current memory
"""

atexit.register(CUDSS_CACHE.clear)
