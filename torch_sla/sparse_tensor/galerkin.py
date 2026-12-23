"""The Galerkin product ``R A P`` of sparse matrices, in blocks of rows.

``galerkin_product(A, P)`` is ``P^H A P`` (``P^T A P`` for a real ``P``), the
coarse matrix of a multigrid method or of an auxiliary-space preconditioner,
and ``galerkin_product(A, P, R)`` is ``R A P``.

The product of two sparse matrices on a GPU (cuSPARSE's SpGEMM, which
``torch.sparse.mm`` calls) holds all the intermediate products
``X[i, k] Y[k, j]`` at once -- about 32 bytes each in double precision --
many more than the entries of the result when the rows of ``A`` are long
(high-degree finite elements). ``R A P`` is therefore taken in blocks of rows
of ``R``: ``(R[I, :] A) P`` for a block ``I`` of at most ``2**26``
intermediate products, fewer if half the free memory holds fewer (counted
exactly from the row lengths before each product), and a block that runs out
of memory all the same is split in two and taken again. The operands are
sorted once (coalesced) and every block is a slice of them, so no product
sorts an operand again.
"""
from __future__ import annotations

import torch

from .core import SparseTensor
from ..linear_solve import _first_derivative_only

__all__ = ["galerkin_product"]

#: Device memory per intermediate product of torch's sparse-sparse product on
#: a GPU (cuSPARSE's SpGEMM), in units of the size of a value plus 24 bytes:
#: measured 32 bytes per product in double precision (PyTorch 2.10, CUDA 12.8).
_INDEX_BYTES_PER_PRODUCT = 24
#: Share of the free device memory that the products of one block may take.
_MEMORY_SHARE = 0.5
#: Intermediate products per block at most, by default (about 2 GiB in double
#: precision). On an RTX 4090 (PyTorch 2.10, CUDA 12.8) blocks of 2**26 to
#: 2**27 products were the fastest; blocks of 2**28 took two to three times as
#: long per product, and blocks of 2**22 twice as long or more.
_BLOCK_PRODUCTS = 2 ** 26


def galerkin_product(
    A: SparseTensor,
    P: SparseTensor,
    R: SparseTensor | None = None,
    *,
    max_products: int | None = None,
) -> SparseTensor:
    r"""The Galerkin product :math:`R A P`, with :math:`R = P^H` by default.

    ``galerkin_product(A, P)`` is :math:`P^H A P` (:math:`P^T A P` for a real
    ``P``): the coarse matrix of a multigrid method, or the auxiliary matrix
    of an auxiliary-space preconditioner, for an ``A`` of shape ``(n, n)``
    and a ``P`` of shape ``(n, k)``. With ``R`` (shape ``(q, m)``, ``A`` of
    shape ``(m, n)``) it is :math:`R A P`, for instance ``R = P.T()`` for
    :math:`P^T A P` with a complex ``P``, or a restriction other than
    :math:`P^H` (Petrov--Galerkin).

    It is the product ``R @ (A @ P)`` of :class:`SparseTensor` up to
    round-off and to the order of the entries, with bounded memory: the rows
    of ``R`` are taken in blocks with a bounded number of intermediate
    products ``R[i, k] A[k, l]`` and ``(R A)[i, l] P[l, j]`` (see
    ``max_products``: on a GPU, the sparse-sparse product of torch --
    cuSPARSE's SpGEMM -- holds them all at once, about 32 bytes each in
    double precision), and a block
    that runs out of memory all the same (``torch.cuda.OutOfMemoryError``,
    or cuSPARSE's ``INSUFFICIENT_RESOURCES``) is split in two and taken
    again. The operands are sorted (coalesced) once; every block is a slice
    of them.

    Parameters
    ----------
    A : SparseTensor
        Shape ``(m, n)`` (``(n, n)`` without ``R``). Duplicate entries are
        summed.
    P : SparseTensor
        Shape ``(n, k)``.
    R : SparseTensor, optional
        Shape ``(q, m)``. Default: :math:`P^H`.
    max_products : int, optional
        Intermediate products per block, at most. Default: on a CUDA (or
        ROCm) device, ``2**26`` (about 2 GiB in double precision), or as many
        as half the free memory holds if that is fewer, measured before every
        block (the result of the blocks before takes memory as well); on
        other devices (whose product of torch does not hold the intermediate
        products), the whole product at once.

    Returns
    -------
    SparseTensor
        Shape ``(q, k)`` (``(k, k)`` without ``R``): coalesced, its entries
        sorted by row and then column, no duplicates. Entries that cancel to
        zero stay.

    Notes
    -----
    *Symmetry.* For a symmetric (Hermitian) ``A`` and ``R = P^H``, the
    result is symmetric (Hermitian) up to round-off: it is not symmetrised.
    Its entries ``(i, j)`` and ``(j, i)`` are sums of the same products in
    different orders.

    *Gradients.* Differentiable once with respect to the values of ``A``, ``P``
    and ``R``: differentiating the gradients a second time (``create_graph=True``)
    raises ``RuntimeError`` through both ``.backward()`` and
    ``torch.autograd.grad``.
    The backward pass samples the products :math:`R^H G P^H` (for ``A``),
    :math:`A^H R^H G` (for ``P``) and :math:`G P^H A^H` (for ``R``) at the
    entries of the operand, in blocks of rows in the same way, ``G`` the
    gradient with respect to the result; with ``R = P^H`` the gradient with
    respect to ``P`` is :math:`A^H P G + A P G^H`.

    *Not supported:* batched or block :class:`SparseTensor`.

    Examples
    --------
    >>> import torch, torch_sla
    >>> A = torch_sla.SparseTensor.tridiagonal(6, 2.0, -1.0)
    >>> # piecewise-constant aggregation of pairs of unknowns
    >>> P = torch_sla.SparseTensor(torch.ones(6, dtype=torch.float64),
    ...                            torch.arange(6), torch.arange(6) // 2, (6, 3))
    >>> torch_sla.galerkin_product(A, P).to_dense()
    tensor([[ 2., -1.,  0.],
            [-1.,  2., -1.],
            [ 0., -1.,  2.]], dtype=torch.float64)
    """
    for name, M in (("A", A), ("P", P), ("R", R)):
        if M is None:
            continue
        if not isinstance(M, SparseTensor):
            raise TypeError(f"galerkin_product: {name} must be a SparseTensor, got {type(M).__name__}")
        if M.is_batched or M.is_block:
            raise ValueError(f"galerkin_product: {name} is a batched or block SparseTensor "
                             f"(shape {tuple(M.shape)}), which is not supported")
    m, n = A.sparse_shape
    n_p, k = P.sparse_shape
    if n != n_p:
        raise ValueError(f"galerkin_product: A has {n} columns but P has {n_p} rows")
    if R is None:
        if m != n:
            raise ValueError(f"galerkin_product: A must be square without R, got the shape {(m, n)}")
        q = k
    else:
        q, m_r = R.sparse_shape
        if m_r != m:
            raise ValueError(f"galerkin_product: R has {m_r} columns but A has {m} rows")
    if max_products is not None and (isinstance(max_products, bool) or not isinstance(max_products, int)
                                     or max_products < 1):
        raise ValueError(f"galerkin_product: max_products must be None or an int >= 1, got {max_products!r}")
    devices = {M.device for M in (A, P, R) if M is not None}
    if len(devices) > 1:
        raise ValueError(f"galerkin_product: the matrices are on different devices: {sorted(map(str, devices))}")

    dtype = torch.result_type(A.values, P.values)
    if R is not None:
        dtype = torch.promote_types(dtype, R.values.dtype)
    values, row, col = _GalerkinProduct.apply(
        A.values.to(dtype), P.values.to(dtype), None if R is None else R.values.to(dtype),
        (A.row_indices, A.col_indices, (m, n)), (P.row_indices, P.col_indices, (n, k)),
        None if R is None else (R.row_indices, R.col_indices, (q, m)), max_products)
    return SparseTensor(values, row, col, (q, k))


class _GalerkinProduct(torch.autograd.Function):
    """``R A P`` (``R = P^H`` if ``r_val`` is None); values in, ``(values, row, col)`` out."""

    @staticmethod
    def forward(ctx, a_val, p_val, r_val, a_pattern, p_pattern, r_pattern, max_products):
        with torch.no_grad():
            A = _Sorted.of(a_pattern[0], a_pattern[1], a_val, a_pattern[2])
            P = _Sorted.of(p_pattern[0], p_pattern[1], p_val, p_pattern[2])
            if r_val is None:
                R = P.adjoint()
            else:
                R = _Sorted.of(r_pattern[0], r_pattern[1], r_val, r_pattern[2])
            row, col, val = _triple(R, A, P, max_products)
        # the given values, saved for the check that they are not changed in place before backward
        ctx.save_for_backward(*(v for v in (a_val, p_val, r_val) if v is not None))
        ctx.A, ctx.P, ctx.R, ctx.r_is_p = A, P, R, r_val is None
        ctx.result = (row, col, (R.shape[0], P.shape[1]))
        ctx.max_products = max_products
        ctx.mark_non_differentiable(row, col)
        return val, row, col

    @staticmethod
    def backward(ctx, g_val, _g_row, _g_col):
        saved = ctx.saved_tensors                       # raises if a given value was changed in place
        a_val, p_val = saved[0], saved[1]
        r_val = None if ctx.r_is_p else saved[2]
        A, P, R = ctx.A, ctx.P, ctx.R
        row, col, shape = ctx.result
        budget = ctx.max_products
        grad_a = grad_p = grad_r = None
        with torch.no_grad():
            G = _Sorted(row, col, g_val.to(A.val.dtype), shape)
            if ctx.needs_input_grad[0]:
                # dL/dA = R^H G P^H at the entries of A
                grad_a = A.scatter_back(_triple(R.adjoint(), G, P.adjoint(), budget, sample=A))
            if ctx.needs_input_grad[1]:
                # dL/dP = A^H R^H G (+ A P G^H through R = P^H) at the entries of P
                g = _triple(A.adjoint(), P if ctx.r_is_p else R.adjoint(), G, budget, sample=P)
                if ctx.r_is_p:
                    g = g + _triple(A, P, G.adjoint(), budget, sample=P)
                grad_p = P.scatter_back(g)
            if ctx.needs_input_grad[2]:
                # dL/dR = G P^H A^H at the entries of R
                grad_r = R.scatter_back(_triple(G, P.adjoint(), A.adjoint(), budget, sample=R))
        if torch.is_grad_enabled():
            what = "galerkin_product"
            reason = (
                "its backward pass computes the sampled products outside the autograd graph, "
                "so a second derivative (create_graph=True) is not supported."
            )
            grad_a = _first_derivative_only(what, grad_a, g_val, p_val, r_val, reason=reason)
            deps_p = (g_val, a_val, p_val) if ctx.r_is_p else (g_val, a_val, r_val)
            grad_p = _first_derivative_only(what, grad_p, *deps_p, reason=reason)
            grad_r = _first_derivative_only(what, grad_r, g_val, a_val, p_val, reason=reason)
        return grad_a, grad_p, grad_r, None, None, None, None


class _Sorted:
    """A matrix as COO sorted by row and then column, without duplicates, with
    row pointers (so that a block of rows is a slice), and how its entries
    map to those of the matrix it was made of (for the gradients)."""

    __slots__ = ("_crow", "col", "inverse", "n_given", "row", "shape", "val")

    def __init__(self, row, col, val, shape, inverse=None, n_given=None):
        self.row, self.col, self.val = row, col, val
        self.shape = (int(shape[0]), int(shape[1]))
        self._crow = None
        self.inverse = inverse          # entry of the given matrix -> entry here, or None (the same)
        self.n_given = n_given

    @property
    def crow(self):
        """Row pointers, made on first use (a product at once needs none)."""
        if self._crow is None:
            counts = torch.bincount(self.row, minlength=self.shape[0]) if self.row.numel() else \
                torch.zeros(self.shape[0], dtype=torch.long, device=self.row.device)
            self._crow = torch.zeros(self.shape[0] + 1, dtype=torch.long, device=self.row.device)
            torch.cumsum(counts, 0, out=self._crow[1:])
        return self._crow

    @classmethod
    def of(cls, row, col, val, shape):
        """Sort (row, col, val), summing duplicates -- unless already sorted."""
        row, col = row.long(), col.long()
        key = row * shape[1] + col
        if key.numel() < 2 or bool((key[1:] > key[:-1]).all()):
            return cls(row, col, val, shape)
        unique, inverse = torch.unique(key, sorted=True, return_inverse=True)
        summed = torch.zeros(unique.numel(), dtype=val.dtype, device=val.device).index_add_(0, inverse, val)
        return cls(unique // shape[1], unique % shape[1], summed, shape, inverse, key.numel())

    def adjoint(self) -> _Sorted:
        """The conjugate transpose, sorted."""
        from .._materialize import materialize_tensor
        val = materialize_tensor(self.val.conj() if self.val.is_complex() else self.val)
        key = self.col * self.shape[0] + self.row
        order = torch.argsort(key)
        return _Sorted(self.col[order], self.row[order], val[order], (self.shape[1], self.shape[0]))

    def scatter_back(self, values):
        """Values at the entries here -> values at the entries of the given matrix."""
        return values if self.inverse is None else values[self.inverse]

    def coo(self, start=0, stop=None):
        """Rows ``start:stop`` as a coalesced ``torch.sparse_coo_tensor``."""
        stop = self.shape[0] if stop is None else stop
        if start == 0 and stop == self.shape[0]:
            lo, hi = 0, self.row.numel()
        else:
            lo, hi = (int(v) for v in self.crow[[start, stop]].tolist())
        rows = self.row[lo:hi] - start if start else self.row[lo:hi]
        return _coalesced(torch.stack([rows, self.col[lo:hi]]), self.val[lo:hi],
                          (stop - start, self.shape[1]))


def _coalesced(indices, values, shape):
    """A COO tensor of indices known to be sorted and unique, flagged so."""
    try:
        return torch.sparse_coo_tensor(indices, values, shape, is_coalesced=True)
    except TypeError:                                   # torch < 2.1
        return torch.sparse_coo_tensor(indices, values, shape)._coalesced_(True)


def _out_of_memory(error: BaseException) -> bool:
    """Whether ``error`` is a lack of memory (of PyTorch's allocators) or of cuSPARSE's resources."""
    if isinstance(error, MemoryError):
        return True
    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom is not None and isinstance(error, oom):
        return True
    text = str(error).lower()
    return any(part in text for part in ("out of memory", "insufficient_resources", "insufficient resources",
                                         "not enough memory"))


def _free_memory(device: torch.device) -> int | None:
    """Free device memory in bytes, counting what PyTorch's allocator holds unused; None off CUDA / ROCm."""
    if device.type != "cuda":
        return None
    try:
        free, _ = torch.cuda.mem_get_info(device)
    except (AttributeError, RuntimeError):              # torch < 1.11
        free = torch.cuda.get_device_properties(device).total_memory - torch.cuda.memory_reserved(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def _triple(X: _Sorted, Y: _Sorted, Z: _Sorted, max_products: int | None,
            sample: _Sorted | None = None):
    """``X Y Z`` in blocks of rows of ``X``: ``(row, col, val)`` sorted -- or,
    with ``sample``, the values of ``X Y Z`` at the entries of ``sample`` (0
    where the product has none). Without a limit on the products (on the CPU,
    without ``max_products``) the product is taken at once, in blocks only
    after it ran out of memory."""
    device, dtype = X.val.device, X.val.dtype
    n_rows, n_cols = X.shape[0], Z.shape[1]
    per_product = _INDEX_BYTES_PER_PRODUCT + torch.empty((), dtype=dtype).element_size()
    out: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    sampled = None if sample is None else torch.zeros(sample.val.numel(), dtype=dtype, device=device)
    if min(X.val.numel(), Y.val.numel(), Z.val.numel()) == 0:
        if sample is not None:
            return sampled
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty.clone(), torch.zeros(0, dtype=dtype, device=device)

    Y_coo, Z_coo = Y.coo(), Z.coo()
    first_products: list[torch.Tensor] = []

    def running_first():
        """Running sum of the products of ``X Y`` per row of ``X`` (on the host), made on first use."""
        if not first_products:
            products = torch.zeros(n_rows, dtype=torch.long, device=device).index_add_(
                0, X.row, (Y.crow[1:] - Y.crow[:-1])[X.col])
            running = torch.zeros(n_rows + 1, dtype=torch.long)
            torch.cumsum(products.cpu(), 0, out=running[1:])
            first_products.append(running)
        return first_products[0]

    def limit():
        """Products per block: ``max_products``, or ``_BLOCK_PRODUCTS`` and at most what the free
        memory holds; None: no limit."""
        if max_products is not None:
            return max_products
        free = _free_memory(device)
        return None if free is None else max(1, min(_BLOCK_PRODUCTS, int(_MEMORY_SHARE * free / per_product)))

    max_rows = [None]                                   # rows per block, once a block ran out of memory

    def stop_of(running, start, end):
        """End of the block of rows from ``start`` (before ``end``) with at most ``limit()`` products
        (``running()``: their running sum) and ``max_rows`` rows, at least one row."""
        stop, most = end, limit()
        if most is not None:
            cumulative = running()
            stop = int(torch.searchsorted(cumulative, int(cumulative[start]) + most, right=True)) - 1
            stop = min(max(stop, start + 1), end)
        return stop if max_rows[0] is None else min(stop, start + max_rows[0])

    def block(start, stop, emit):
        """``(X[start:stop] Y) Z``, in sub-blocks of rows of ``X[start:stop] Y`` whose products with
        ``Z`` (counted exactly) are within the limit: ``emit(indices, values, first row, rows)`` each."""
        W = torch.sparse.mm(X.coo(start, stop), Y_coo)
        if not W.is_coalesced():
            W = W.coalesce()
        rows = stop - start
        if limit() is None:                             # (W Z) at once
            V = torch.sparse.mm(W, Z_coo)
            del W
            if not V.is_coalesced():
                V = V.coalesce()
            emit(V._indices(), V._values(), start, rows)
            return
        w_idx, w_val = W._indices(), W._values()
        del W
        second = torch.zeros(rows, dtype=torch.long, device=device).index_add_(
            0, w_idx[0], (Z.crow[1:] - Z.crow[:-1])[w_idx[1]])
        sub = torch.zeros(rows + 1, dtype=torch.long)
        torch.cumsum(second.cpu(), 0, out=sub[1:])
        w_crow = torch.zeros(rows + 1, dtype=torch.long)
        torch.cumsum(torch.bincount(w_idx[0], minlength=rows).cpu(), 0, out=w_crow[1:])
        s = 0
        while s < rows:
            e = stop_of(lambda: sub, s, rows)
            lo, hi = int(w_crow[s]), int(w_crow[e])
            piece = _coalesced(torch.stack([w_idx[0, lo:hi] - s, w_idx[1, lo:hi]]), w_val[lo:hi],
                               (e - s, Y.shape[1]))
            V = torch.sparse.mm(piece, Z_coo)
            del piece
            if not V.is_coalesced():
                V = V.coalesce()
            emit(V._indices(), V._values(), start + s, e - s)
            del V
            s = e

    def gather(indices, values, first, count):
        """The values at the entries of ``sample`` in these rows, looked up among the (sorted)
        entries of the product (written, not added: a block taken again writes the same)."""
        if first == 0 and count == n_rows:
            lo, hi = 0, sample.row.numel()
        else:
            lo, hi = (int(v) for v in sample.crow[[first, first + count]].tolist())
        if hi == lo or values.numel() == 0:
            return
        keys = indices[0] * n_cols + indices[1]
        wanted = (sample.row[lo:hi] - first) * n_cols + sample.col[lo:hi]
        at = torch.searchsorted(keys, wanted).clamp_(max=keys.numel() - 1)
        sampled[lo:hi] = torch.where(keys[at] == wanted, values[at], torch.zeros((), dtype=dtype, device=device))

    retried, start = False, 0
    while start < n_rows:
        stop = stop_of(running_first, start, n_rows)
        pieces = []
        emit = gather if sample is not None else \
            (lambda indices, values, first, count, pieces=pieces:
             pieces.append((indices[0] + first if first else indices[0], indices[1], values)))
        try:
            block(start, stop, emit)
        except (RuntimeError, MemoryError) as error:    # torch.cuda.OutOfMemoryError is a RuntimeError
            if not _out_of_memory(error) or (stop - start == 1 and retried):
                raise
            pieces = None                               # taken again once the traceback (and its tensors) is gone
        if pieces is None:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if stop - start == 1:
                retried = True                          # a single row: once more, with the cache emptied
            else:
                max_rows[0] = (stop - start) // 2       # half the rows from here on
            continue
        retried = False
        out.extend(pieces)
        del pieces
        start = stop

    if sample is not None:
        return sampled
    if not out:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty.clone(), torch.zeros(0, dtype=dtype, device=device)
    if len(out) == 1:
        return out[0]
    return tuple(torch.cat(part) for part in zip(*out))
