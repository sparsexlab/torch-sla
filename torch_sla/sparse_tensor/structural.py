"""Structural property queries for SparseTensor."""
from __future__ import annotations
import collections
import itertools
import threading
import warnings
import weakref
from typing import Optional, Tuple, Union
import torch

from .core import SparseTensor  # noqa: E402  # cross-module use


# ---------------------------------------------------------------------------
# Pairing of the entries of a pattern with those of its transpose
# ---------------------------------------------------------------------------

_MISS = object()


class _PairingEntry:
    __slots__ = ("serial", "row_ref", "col_ref", "versions", "orders", "nbytes")


class _PairingCache:
    """The pairing of a sparsity pattern's entries with its transpose's, kept
    for recent patterns.

    The symmetry test behind :meth:`SparseTensor.is_symmetric` and
    :meth:`SparseTensor.is_hermitian` sorts the keys ``row * N + col`` and
    ``col * N + row`` (two ``argsort`` over the non-zeros) and compares the
    sorted keys before it looks at a single value. That part depends on the
    pattern only, and on a GPU it costs about as much as a sparse factorise +
    solve of a 10 k-unknown system. It is kept here, so that a fresh
    ``SparseTensor`` built on the same ``row`` / ``col`` tensors (an assembly
    loop, a time loop, a batch of values) only gathers and compares values.

    - An entry is found **by identity only**: the very ``row`` and ``col``
      objects it was computed from (held through weak references), unchanged
      since (their ``_version`` counters), and the same ``N``. Contents are
      never compared: equal copies of the indices miss, and a miss costs what
      the test costs without the cache.
    - A change that does not move ``_version`` -- a write through ``.data``,
      through a NumPy array sharing the memory, or through a raw pointer -- is
      **not detected**, and the stale pairing is used.
      ``is_symmetric(force_recompute=True)`` (or ``is_hermitian``) recomputes
      it and replaces the entry; :meth:`clear` drops everything.
    - Index tensors created under :func:`torch.inference_mode` have no version
      counter and are never cached.
    - At most ``max_entries`` entries (8) and ``max_bytes`` bytes of order
      tensors in total (256 MiB, on the device of the indices); the least
      recently used goes first, and a pairing larger than ``max_bytes`` is not
      kept. An entry is removed as soon as its ``row`` or ``col`` tensor is
      freed (weak-reference callbacks), so that its order tensors do not stay
      on the device.
    - Thread safe: one :class:`threading.RLock` (re-entrant, because a
      weak-reference callback can run in a thread that holds it).
    """

    def __init__(self, max_entries: int = 8, max_bytes: int = 256 * 2**20):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.hits = 0
        self.misses = 0
        self._lock = threading.RLock()
        self._entries = collections.OrderedDict()   # key -> entry, least recently used first
        self._nbytes = 0
        self._serials = itertools.count()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def nbytes(self) -> int:
        """Bytes of the order tensors held."""
        with self._lock:
            return self._nbytes

    def clear(self) -> None:
        """Drop every entry and reset the counters."""
        with self._lock:
            self._entries.clear()
            self._nbytes = 0
            self.hits = 0
            self.misses = 0

    @staticmethod
    def versions(row, col):
        """The ``_version`` counters of ``row`` and ``col``, or ``None`` when
        they cannot be cached (inference tensors have no version counter)."""
        if not (isinstance(row, torch.Tensor) and isinstance(col, torch.Tensor)):
            return None
        if row.is_inference() or col.is_inference():
            return None
        try:
            return (row._version, col._version)
        except RuntimeError:            # tensor wrappers without a version counter
            return None

    def get(self, row, col, n: int, versions):
        """The pairing stored for these objects, or ``_MISS``."""
        key = (id(row), id(col), n)
        with self._lock:
            entry = self._entries.get(key)
            if (entry is not None and entry.row_ref() is row and entry.col_ref() is col
                    and entry.versions == versions):
                self._entries.move_to_end(key)
                self.hits += 1
                return entry.orders
            if entry is not None:       # changed in place, or a dead object's id reused
                self._discard(key, entry.serial)
            self.misses += 1
            return _MISS

    def put(self, row, col, n: int, versions, orders) -> None:
        """Store ``orders`` (a pair of tensors, or ``None`` for a pattern that
        is not structurally symmetric) for these objects."""
        nbytes = 0 if orders is None else sum(t.numel() * t.element_size() for t in orders)
        key = (id(row), id(col), n)
        with self._lock:
            max_entries, max_bytes = self.max_entries, self.max_bytes
            old = self._entries.get(key)
            if old is not None:
                self._discard(key, old.serial)
            if max_entries < 1 or nbytes > max_bytes:
                return
            serial = next(self._serials)

            def expire(_ref, key=key, serial=serial, cache=self):
                try:
                    cache._discard(key, serial)
                except Exception:       # interpreter shutdown
                    pass

            entry = _PairingEntry()
            entry.serial = serial
            try:
                entry.row_ref = weakref.ref(row, expire)
                entry.col_ref = weakref.ref(col, expire)
            except TypeError:
                return
            entry.versions = versions
            entry.orders = orders
            entry.nbytes = nbytes
            self._entries[key] = entry
            self._nbytes += nbytes
            while self._entries and (len(self._entries) > max_entries
                                     or self._nbytes > max_bytes):
                _, evicted = self._entries.popitem(last=False)
                self._nbytes -= evicted.nbytes

    def _discard(self, key, serial) -> None:
        # Removes the entry only if it is still the one ``serial`` names: the
        # key (built from ids) can have been reused, and a weak-reference
        # callback can run in the middle of an operation of this thread.
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.serial == serial:
                if self._entries.pop(key, None) is entry:
                    self._nbytes -= entry.nbytes


_PAIRING_CACHE = _PairingCache()


def _pattern_pairing(row: torch.Tensor, col: torch.Tensor, N: int,
                     refresh: bool = False):
    """Pair each entry of the pattern ``(row, col)`` with the entry at its
    transposed position.

    Returns ``(forward_order, transpose_order)``, with entry
    ``forward_order[k]`` at position ``(i, j)`` and entry
    ``transpose_order[k]`` at ``(j, i)``, or ``None`` if the pattern is not
    structurally symmetric. Kept in ``_PAIRING_CACHE``; ``refresh=True``
    recomputes and replaces the entry.
    """
    versions = _PAIRING_CACHE.versions(row, col)
    if versions is not None and not refresh:
        orders = _PAIRING_CACHE.get(row, col, N, versions)
        if orders is not _MISS:
            return orders
    # Ordinary tensors, also inside an inference block: a pairing cached there
    # serves later calls outside it, whose values may require grad (indexing
    # them saves the order for backward, which an inference tensor cannot be).
    with torch.inference_mode(False), torch.no_grad():
        # int64 keys: with int32 indices ``row * N + col`` overflows from
        # N = 46 341 on, and from N = 65 537 on two positions can share a key.
        row64 = row.long()
        col64 = col.long()
        forward_hash = row64 * N + col64
        transpose_hash = col64 * N + row64
        forward_order = forward_hash.argsort()
        transpose_order = transpose_hash.argsort()
        if torch.equal(forward_hash[forward_order], transpose_hash[transpose_order]):
            orders = (forward_order, transpose_order)
        else:
            orders = None
    if versions is not None:
        _PAIRING_CACHE.put(row, col, N, versions, orders)
    return orders


def _check_pair_match(
    self,
    conjugate: bool,
    atol: float,
    rtol: float,
    refresh_pairing: bool = False,
) -> torch.Tensor:
    """Check ``A == A^T`` (``conjugate=False``) or ``A == A^H``
    (``conjugate=True``) via hash-paired index matching + value
    comparison. Shared kernel for :meth:`is_symmetric` and
    :meth:`is_hermitian`. The index pairing depends on the pattern only and
    is cached (``_PAIRING_CACHE``); ``refresh_pairing=True`` recomputes it.
    """
    if not self.is_square:
        result = torch.tensor(False, device=self.device)
        if self.is_batched:
            result = result.expand(self.batch_shape).clone()
        return result

    _, N = self.sparse_shape
    orders = _pattern_pairing(self.row_indices, self.col_indices, N,
                              refresh=refresh_pairing)
    if orders is None:
        result = torch.tensor(False, device=self.device)
        if self.is_batched:
            result = result.expand(self.batch_shape).clone()
        return result
    forward_order, transpose_order = orders

    if self.is_batched:
        B = self.batch_size
        vals_flat = self.values.reshape(B, self.nnz)
        vals_forward = vals_flat[:, forward_order]
        vals_transpose = vals_flat[:, transpose_order]
        if conjugate:
            vals_transpose = vals_transpose.conj()
        diff = (vals_forward - vals_transpose).abs()
        threshold = atol + rtol * vals_forward.abs()
        return (diff <= threshold).all(dim=-1).reshape(self.batch_shape)

    vals_forward = self.values[forward_order]
    vals_transpose = self.values[transpose_order]
    if conjugate:
        vals_transpose = vals_transpose.conj()
    diff = (vals_forward - vals_transpose).abs()
    threshold = atol + rtol * vals_forward.abs()
    return torch.tensor((diff <= threshold).all().item(),
                        device=self.device)

def is_symmetric(
    self,
    atol: float = 1e-8,
    rtol: float = 1e-5,
    force_recompute: bool = False
) -> torch.Tensor:
    """
    Check if the matrix is symmetric (``A == A^T``).

    For batched tensors, checks each matrix independently and returns
    a boolean tensor with shape matching the batch dimensions.

    Parameters
    ----------
    atol : float, optional
        Absolute tolerance for comparison. Default: 1e-8.
    rtol : float, optional
        Relative tolerance for comparison. Default: 1e-5.
    force_recompute : bool, optional
        If True, recompute even if cached, including the pairing of the
        entries with their transposes that is kept for the index tensors of
        recent patterns. Default: False.

    Returns
    -------
    torch.Tensor
        Boolean tensor with shape ``[]`` (non-batched) or
        ``[*batch_shape]`` (batched).

    Notes
    -----
    The test pairs every entry with the entry at its transposed position
    (two sorts over the non-zeros), then compares the values. The pairing
    depends on the pattern only and is kept for the ``row_indices`` /
    ``col_indices`` objects of up to 8 recent patterns, so that another
    ``SparseTensor`` built on the *same* index tensors only compares its
    values. The pairing is found by object identity and the tensors'
    version counters (in-place changes are seen); a change of the index
    tensors through ``.data`` or a NumPy view is not seen, and
    ``force_recompute=True`` recomputes the pairing then.
    """
    if self._is_symmetric_cache is not None and not force_recompute:
        return self._is_symmetric_cache
    result = self._check_pair_match(conjugate=False, atol=atol, rtol=rtol,
                                    refresh_pairing=force_recompute)
    self._is_symmetric_cache = result
    return result

def is_hermitian(
    self,
    atol: float = 1e-8,
    rtol: float = 1e-5,
    force_recompute: bool = False
) -> torch.Tensor:
    """
    Check if the matrix is Hermitian (``A == A^H``).

    For real-valued matrices this is equivalent to
    :meth:`is_symmetric`. For complex matrices it additionally
    requires off-diagonal entries to be conjugate transposes and
    diagonal entries to be real.

    Parameters
    ----------
    atol, rtol : float
        Absolute / relative tolerance, defaults ``1e-8`` / ``1e-5``.
    force_recompute : bool
        If ``True``, bypass the cached result and recompute the pairing of
        the entries with their transposes (see :meth:`is_symmetric`).

    Returns
    -------
    torch.Tensor
        Boolean tensor with shape ``[]`` (non-batched) or
        ``[*batch_shape]`` (batched).
    """
    if self._is_hermitian_cache is not None and not force_recompute:
        return self._is_hermitian_cache
    result = self._check_pair_match(conjugate=True, atol=atol, rtol=rtol,
                                    refresh_pairing=force_recompute)
    self._is_hermitian_cache = result
    return result

def is_positive_definite(
    self, 
    method: Literal["gershgorin", "cholesky", "eigenvalue"] = "gershgorin",
    force_recompute: bool = False
) -> torch.Tensor:
    """
    Check if the matrix is positive definite.
    
    For batched tensors, checks each matrix independently and returns
    a boolean tensor with shape matching the batch dimensions.
    
    Parameters
    ----------
    method : {"gershgorin", "cholesky", "eigenvalue"}, optional
        Method for checking:
        - "gershgorin": Fast check using Gershgorin circles (sufficient but not necessary)
        - "cholesky": Try Cholesky decomposition (necessary and sufficient, slower)
        - "eigenvalue": Check smallest eigenvalues (necessary and sufficient, slowest)
        Default: "gershgorin".
    force_recompute : bool, optional
        If True, recompute even if cached. Default: False.
    
    Returns
    -------
    torch.Tensor
        Boolean tensor with shape:
        - [] (scalar) for non-batched tensors
        - [*batch_shape] for batched tensors
    
    Examples
    --------
    >>> A = SparseTensor(val, row, col, (3, 3))
    >>> A.is_positive_definite()  # tensor(True) or tensor(False)
    >>> A.is_positive_definite(method="cholesky")  # More accurate check
    
    >>> A_batch = SparseTensor(val_batch, row, col, (4, 3, 3))
    >>> A_batch.is_positive_definite()  # tensor([True, True, True, True])
    """
    if self._is_positive_definite_cache is not None and not force_recompute:
        return self._is_positive_definite_cache
    
    if not self.is_square:
        result = torch.tensor(False, device=self.device)
        if self.is_batched:
            result = result.expand(self.batch_shape).clone()
        self._is_positive_definite_cache = result
        return result
    
    row = self.row_indices
    col = self.col_indices
    M, N = self.sparse_shape
    
    if method == "gershgorin":
        result = self._check_pd_gershgorin()
    elif method == "cholesky":
        result = self._check_pd_cholesky()
    else:  # eigenvalue
        result = self._check_pd_eigenvalue()
    
    self._is_positive_definite_cache = result
    return result

def _check_pd_gershgorin(self) -> torch.Tensor:
    """Check positive definiteness using Gershgorin circles."""
    row = self.row_indices
    col = self.col_indices
    M, N = self.sparse_shape
    is_diag = (row == col)
    
    if self.is_batched:
        B = self.batch_size
        vals_flat = self.values.reshape(B, self.nnz)
        
        # Gershgorin works on real magnitudes; for complex (Hermitian)
        # matrices the diagonal is real, so use real parts / |a_ij|.
        real_dtype = self.values.abs().dtype

        # Diagonal elements (real part)
        diag_rows = row[is_diag]
        diag_vals = vals_flat[:, is_diag].real  # [B, num_diag]

        diag = torch.zeros(B, M, dtype=real_dtype, device=self.device)
        diag.scatter_(1, diag_rows.unsqueeze(0).expand(B, -1), diag_vals)

        # Off-diagonal sum
        is_offdiag = ~is_diag
        offdiag_rows = row[is_offdiag]
        offdiag_vals = vals_flat[:, is_offdiag].abs()  # [B, num_offdiag]

        offdiag_sum = torch.zeros(B, M, dtype=real_dtype, device=self.device)
        offdiag_sum.scatter_add_(1, offdiag_rows.unsqueeze(0).expand(B, -1), offdiag_vals)
        
        # Check: diag > offdiag_sum AND diag > 0
        is_pd = ((diag > offdiag_sum) & (diag > 0)).all(dim=-1)
        return is_pd.reshape(self.batch_shape)
    else:
        real_dtype = self.values.abs().dtype

        diag_rows = row[is_diag]
        diag_vals = self.values[is_diag].real

        diag = torch.zeros(M, dtype=real_dtype, device=self.device)
        diag.scatter_(0, diag_rows, diag_vals)

        is_offdiag = ~is_diag
        offdiag_rows = row[is_offdiag]
        offdiag_vals = self.values[is_offdiag].abs()

        offdiag_sum = torch.zeros(M, dtype=real_dtype, device=self.device)
        offdiag_sum.scatter_add_(0, offdiag_rows, offdiag_vals)
        
        is_pd = ((diag > offdiag_sum) & (diag > 0)).all()
        return torch.tensor(is_pd.item(), device=self.device)

def _check_pd_cholesky(self) -> torch.Tensor:
    """Check positive definiteness using Cholesky decomposition."""
    if self.is_batched:
        results = []
        for idx in self._batch_indices():
            try:
                A_dense = self.to_dense(idx)
                torch.linalg.cholesky(A_dense)
                results.append(True)
            except RuntimeError:
                results.append(False)
        return torch.tensor(results, device=self.device).reshape(self.batch_shape)
    else:
        try:
            A_dense = self.to_dense()
            torch.linalg.cholesky(A_dense)
            return torch.tensor(True, device=self.device)
        except RuntimeError:
            return torch.tensor(False, device=self.device)

def _check_pd_eigenvalue(self) -> torch.Tensor:
    """Check positive definiteness using eigenvalue computation."""
    if self.is_batched:
        results = []
        for idx in self._batch_indices():
            try:
                A_dense = self.to_dense(idx)
                eigenvalues = torch.linalg.eigvalsh(A_dense)
                results.append((eigenvalues > 0).all().item())
            except Exception:
                results.append(False)
        return torch.tensor(results, device=self.device).reshape(self.batch_shape)
    else:
        try:
            A_dense = self.to_dense()
            eigenvalues = torch.linalg.eigvalsh(A_dense)
            return torch.tensor((eigenvalues > 0).all().item(), device=self.device)
        except Exception:
            return torch.tensor(False, device=self.device)

def _batch_indices(self):
    """Generate all batch index tuples."""
    import itertools
    ranges = [range(s) for s in self.batch_shape]
    return itertools.product(*ranges)

