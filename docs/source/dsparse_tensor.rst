DSparseTensor
=============

:class:`~torch_sla.DSparseTensor` is the distributed counterpart of
:class:`~torch_sla.SparseTensor`. It partitions the rows of a sparse matrix
across the ranks of a ``DeviceMesh`` using domain decomposition: each rank owns
a contiguous block of rows and a halo of ghost columns referenced by its rows
but owned elsewhere. Vectors stay rank-local; the only communication is a
halo exchange before each matrix--vector product and an all-reduce for the
inner products inside Krylov iterations. The wrapper mirrors
``torch.distributed.tensor.DTensor`` and reuses the single-process operations
rank-locally, so the operation vocabulary matches :doc:`sparse_tensor`.

Partitioning
------------

A distributed tensor is built from a global :class:`~torch_sla.SparseTensor`
and a mesh. Three entry points cover the common layouts:

.. code-block:: python

   from torch.distributed.device_mesh import init_device_mesh
   from torch_sla import SparseTensor, DSparseTensor

   mesh = init_device_mesh("cpu", (world_size,))
   A = SparseTensor(val, row, col, (n, n))

   # Row-partition a single matrix across the mesh (RowPartitioned placement)
   D = DSparseTensor.partition(A, mesh, partition_method="metis")

   # Partition a batch of same-pattern matrices, one shard per rank (BatchShard)
   D = DSparseTensor.partition_batch(A_batched, mesh)

   # Re-wrap shards that were already produced per-rank (no re-partitioning)
   D = DSparseTensor.from_global_distributed(local_shard, spec, mesh)

``partition_method`` selects how rows are assigned: ``"simple"`` (contiguous
blocks), ``"metis"`` (graph partition, minimizes halo), or ``"coordinates"``
(geometric, needs ``coords``). The owned/halo bookkeeping is computed once and
cached on the placement.

Scatter / gather move a global vector in and out of the sharded layout:

.. code-block:: python

   d = D.scatter(global_vec)     # global torch.Tensor -> owned-shard DTensor[Shard(0)]
   y = (D @ d).full_tensor()     # gather a sharded result back to global
   r = (d - D @ d).full_tensor() # elementwise ops preserve owned-node order

The owned-shard ``DTensor`` returned by ``scatter``, ``D @ x``, ``solve``, and
``nonlinear_solve`` carries the partition's global ``owned_nodes`` map, a
deterministic cross-rank partition fingerprint, and the true global ``.shape``
on every rank. The distributed examples and full distributed test suite require
PyTorch ``>=2.2`` (``torch.distributed.device_mesh``); ``_OwnedShardDTensor``
itself was also verified on PyTorch ``2.1.2`` (using
``torch.distributed._tensor.device_mesh``), as well as ``2.2.2``, ``2.4.1``,
``2.8.0``, ``2.10.0``, and ``2.16.0`` (CI covers the ``>=2.5`` construction
branch; ``2.2``--``2.4`` and ``2.1`` were verified locally). Elementwise
arithmetic (binary ops with vectors from the same partition or scalars, unary
ops, and in-place variants) preserves the owned-node layout so
``.full_tensor()`` reconstructs the vector in global node order for both uneven
shard sizes and non-monotone partitions (``rcb`` / ``hilbert`` / ``metis``).

* **Global scalar reductions:** ``sum``, ``nansum``, ``mean``, ``norm`` /
  ``linalg.norm`` / ``linalg.vector_norm``, ``dot`` / ``inner`` / ``@``,
  ``vdot``, ``min`` / ``amin``, ``max`` / ``amax``, ``prod``, ``any``, ``all``,
  and ``count_nonzero`` return a 0-D ``DTensor[Replicate()]`` holding the
  exact global scalar (so ``.to_local()`` returns the global value rather than
  a rank-local partial value, unlike ``0.5.2``). ``equal`` and ``allclose``
  return a global Python ``bool``.
* **Autograd (first-order, collective):** first-order gradients are preserved
  through allowlisted elementwise ops, 0-D ``DTensor[Replicate()]`` /
  ``DTensor[Partial]`` scalar-with-vector ops, scalar reductions,
  ``.full_tensor()``, ``D @ x``, and ``requires_grad_()``. ``backward()`` must
  be called collectively on all ranks (calling it on a subset of ranks hangs on
  backward collectives); double backward (``create_graph=True``) raises
  ``RuntimeError``; and in-place ops when any operand has
  ``requires_grad=True`` raise ``RuntimeError`` under autograd rather than
  silently losing gradients.
* **Plain 0-D differentiable scalars rejected on distributed meshes:** on a
  distributed mesh (``world_size > 1``) with autograd enabled, combining an
  owned-shard ``DTensor`` with a plain 0-D ``torch.Tensor`` that has
  ``requires_grad=True`` raises ``RuntimeError`` in forward because a plain
  tensor carries no placement (replicated vs. rank-local). On ``0.5.2`` with
  even ``simple`` shards a plain 0-D leaf scalar did work and returned a
  per-rank partial gradient, so this is a behaviour change: keep reduction
  results as ``DTensor``\ s (``x / x.norm()``, not
  ``x / x.norm().full_tensor()``), wrap a replicated differentiable scalar
  explicitly with ``DTensor.from_local(s, mesh, [Replicate()])``, or work on
  ``.to_local()`` for rank-local values. Python scalars, plain 0-D tensors
  with ``requires_grad=False``, ``torch.no_grad()``, and single-process
  (``world_size == 1`` / ``mesh=None``) meshes remain supported.
* **Complex parts:** ``.real`` / ``torch.real`` and ``.imag`` / ``torch.imag``
  return contiguous copies on complex vectors.
* **Strict fail-closed behaviour:** operations outside the allowlist raise
  ``NotImplementedError``, ``ValueError``, or ``RuntimeError`` even on even
  ``simple`` shards (including ``reshape`` / ``view`` / ``unsqueeze``,
  indexing/slicing, ``cat`` / ``stack``, ``keepdim=True``,
  ``min``/``max(dim=...)``, ``argmax`` / ``argmin``, ``flip`` / ``roll`` /
  ``cumsum`` / ``sort`` / ``topk`` / ``outer``, ``out=``, ``detach_()``,
  ``bool()``, cross-device ``.to()`` / ``.cuda()`` / ``.cpu()``, and mixing
  vectors from different partitions). Call ``.full_tensor()`` or
  ``.to_local()`` first for general tensor or FSDP/TP operations.

Distributed solves and the sugar API
-------------------------------------

The ``*_shard`` methods are the primitives: they operate entirely in
Shard(0) space (each vector sized to the rank's owned rows) and drive the
Krylov iteration with halo-exchange SpMV plus all-reduce dot products. On top
of them sits a thin sugar layer whose names and signatures match
:class:`~torch_sla.SparseTensor`, so single-process code ports with minimal
change:

.. list-table::
   :widths: 30 35 35
   :header-rows: 1

   * - Sugar method
     - Delegates to
     - Mirror of
   * - :meth:`~torch_sla.DSparseTensor.solve`
     - ``solve_distributed_shard``
     - :meth:`SparseTensor.solve <torch_sla.SparseTensor.solve>`
   * - :meth:`~torch_sla.DSparseTensor.solve_batch`
     - ``solve_batch_shard``
     - :meth:`SparseTensor.solve_batch <torch_sla.SparseTensor.solve_batch>`
   * - :meth:`~torch_sla.DSparseTensor.nonlinear_solve`
     - ``nonlinear_solve_distributed_shard``
     - :meth:`SparseTensor.nonlinear_solve <torch_sla.SparseTensor.nonlinear_solve>`
   * - :meth:`~torch_sla.DSparseTensor.connected_components`
     - ``connected_components_shard``
     - :meth:`SparseTensor.connected_components <torch_sla.SparseTensor.connected_components>`
   * - :meth:`~torch_sla.DSparseTensor.lsqr` / :meth:`~torch_sla.DSparseTensor.lsmr`
     - ``lsqr_shard`` / ``lsmr_shard``
     - ``spsolve(method='lsqr'/'lsmr')``

Every distributed result is *rank-invariant*: the same global solution,
eigenvalue or component labelling regardless of world size or partition method.

.. note::

   **Complex inputs on** ``DSparseTensor``: ``D @ x``, ``D.solve`` with
   ``cg`` / ``pcg``, ``bicgstab``, ``gmres``, ``fgmres``, ``lsqr``, ``lsmr``
   (using ``none``, ``block_jacobi``, ``polynomial``, ``neumann``, or callable
   preconditioners), ``D.nonlinear_solve`` (including ``adjoint_dLdu``),
   ``D.logdet``, ``D.eigsh``, and gather fallbacks support complex tensors.
   ``method="minres"`` and the real-only preconditioners ``jacobi``,
   ``jacobi_l1``, ``ssor``, ``amg``, ``pyamg``, ``amgx``, and ``torch_amgx``
   refuse complex inputs at entry with a ``TypeError`` naming supported
   alternatives. Safetensors persistence (``DSparseTensor.save`` /
   ``save_dsparse`` / ``save_sparse_sharded``) likewise refuses complex
   tensors with ``TypeError``; save real and imaginary parts separately or use
   ``save_mtx``.

.. code-block:: python

   b = D.scatter(global_b)
   x = D.solve(b)                       # distributed CG, DTensor in / DTensor out
   x_global = x.full_tensor()           # gather to a single rank

.. seealso::

   * :doc:`distributed_scaling` -- how to benchmark weak / strong /
     throughput scaling of the distributed solve with ``torchrun``, what
     the metrics mean, and how to extend it. Script:
     ``benchmarks/distributed/scaling/distributed_solve_scaling.py``.
   * **Runnable examples** (``examples/distributed/``) -- device-aware
     scripts (auto-selecting NCCL+CUDA on GPUs or Gloo on CPU) for
     ``matvec``, ``solve``, ``eigsh``, ``persistence``,
     ``connected_components``, and ``nonlinear_solve``, launched via
     ``examples/distributed/launch.sh``.

Halo-exchange SpMV
------------------

The matrix--vector product ``D @ x`` (and the matvec inside every solve) is the
one place ranks communicate during a kernel. Before multiplying, each rank
fills its halo entries with the owned values from neighboring ranks via a
point-to-point halo exchange, then runs a purely local SpMV over its owned
rows. This keeps memory and compute per rank proportional to its share of the
matrix; see :ref:`op-distributed-matvec`.

The diagram below shows two ranks. Each owns a contiguous block of rows
(solid nodes). A row owned by rank 0 may reference a column owned by rank 1
(and vice versa); those off-rank entries are the *halo* / *ghost* slots
(dashed). The dashed cross-rank arrows are the halo exchange: each rank sends
its owned boundary values to fill the neighbor's ghost slots, after which both
ranks run a fully local SpMV.

.. figure:: ../images/halo_exchange.svg
   :alt: Halo exchange between two ranks: each sends its boundary row to the neighbour's ghost slot, then runs a local SpMV.
   :align: center
   :width: 92%

   Halo exchange. Each rank owns a contiguous block of rows. A **dashed** arrow
   sends a boundary row to the neighbour's **ghost** slot; the **dotted** arrow
   then feeds the filled ghost into that rank's local SpMV. Only the thin
   boundary (the halo) is communicated --- never the interior.

Operation catalog
-----------------

The distributed operations cross-reference their single-process equivalents on
:class:`~torch_sla.SparseTensor`. Operations not listed (``det``, ``logdet``,
``svd``, ``condition_number``) gather to one rank before computing and exist
for convenience rather than scale.

.. list-table::
   :widths: 26 26 48
   :header-rows: 1

   * - Operation
     - API
     - Single-process equivalent
   * - :ref:`partition <op-partition>`
     - :meth:`~torch_sla.DSparseTensor.partition`
     - construction from a global :class:`~torch_sla.SparseTensor`
   * - :ref:`solve <op-distributed-solve>`
     - :meth:`~torch_sla.DSparseTensor.solve`
     - :ref:`SparseTensor.solve <op-solve>`
   * - :ref:`solve_batch <op-solve-batch>`
     - :meth:`~torch_sla.DSparseTensor.solve_batch`
     - :ref:`SparseTensor.solve_batch <op-solve-batch>`
   * - :ref:`nonlinear_solve <op-nonlinear-solve>`
     - :meth:`~torch_sla.DSparseTensor.nonlinear_solve`
     - :ref:`SparseTensor.nonlinear_solve <op-nonlinear-solve>`
   * - :ref:`matvec / @ <op-distributed-matvec>`
     - :meth:`~torch_sla.DSparseTensor.__matmul__`
     - :ref:`SparseTensor.matvec <op-matvec>`
   * - :ref:`eigsh <op-distributed-eigsh>`
     - :meth:`~torch_sla.DSparseTensor.eigsh`
     - :ref:`SparseTensor.eigsh <op-eigsh>`
   * - :ref:`connected_components <op-distributed-cc>`
     - :meth:`~torch_sla.DSparseTensor.connected_components`
     - :ref:`SparseTensor.connected_components <op-connected-components>`
   * - :ref:`lsqr / lsmr <op-distributed-solve>`
     - :meth:`~torch_sla.DSparseTensor.lsqr`
     - ``spsolve(method='lsqr'/'lsmr')``

Save / load of a sharded tensor (one file per partition) is handled by
:meth:`~torch_sla.DSparseTensor.save` / :meth:`~torch_sla.DSparseTensor.load`
and the functional :func:`~torch_sla.save_distributed` /
:func:`~torch_sla.load_partition`.

Per-instance caches and in-place edits
--------------------------------------

To keep distributed Krylov iterations free of host synchronisations and
duplicate CSR conversions, a :class:`~torch_sla.DSparseTensor` caches its
local CSR / transposed-CSR matvec representations, per-rank preconditioner
factors (block-Jacobi / SSOR owned blocks, PyAMG hierarchies, AmgX solvers),
and collective global views (``full_tensor``, ``global_nnz``) on the instance.

Treat ``DSparseTensor`` as immutable across solves, or if you edit
``D._local_tensor`` or ``D.values`` (which aliases ``D._local_tensor.values``)
in place, call :func:`~torch_sla.distributed.invalidate_precond_cache`
**collectively on all ranks** before the next matvec, solve, or structural
query:

.. code-block:: python

   from torch_sla.distributed import invalidate_precond_cache

   D.values.mul_(2.0)            # aliases D._local_tensor.values
   invalidate_precond_cache(D)   # clears CSR, preconditioner, and global-view caches

In-place sparsity-pattern edits are valid only within the existing partition
and halo topology, because ``D._spec.placement.partition`` is not rebuilt. All
ranks must call ``invalidate_precond_cache(D)`` together so collective caches
(such as ``full_tensor`` and ``global_nnz``) remain in sync across the mesh.
