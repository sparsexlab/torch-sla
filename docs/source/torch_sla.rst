API Reference
=============

This section provides the complete API documentation for torch-sla.

----

Core Classes
------------

SparseTensor
~~~~~~~~~~~~

The main class for working with sparse matrices. Supports batched operations, automatic differentiation, and multiple backends.

.. autoclass:: torch_sla.SparseTensor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __matmul__

SparseTensorList
~~~~~~~~~~~~~~~~

Container for multiple sparse matrices with different sparsity patterns. Useful for batched operations on heterogeneous graphs.

.. autoclass:: torch_sla.SparseTensorList
   :members:
   :undoc-members:
   :show-inheritance:

LUFactorization
~~~~~~~~~~~~~~~

LU factorization for efficient repeated solves with the same matrix.

.. autoclass:: torch_sla.LUFactorization
   :members:
   :undoc-members:
   :show-inheritance:

SparseFactorization
~~~~~~~~~~~~~~~~~~~

Kept factors -- cuDSS's on a CUDA matrix, SciPy's SuperLU or Intel oneMKL
PARDISO's Cholesky on a CPU matrix -- for repeated, adjoint and differentiable
solves, created by
:meth:`SparseTensor.factorize <torch_sla.SparseTensor.factorize>`.

.. autoclass:: torch_sla.SparseFactorization
   :members: solve, refactor, free, info, generation, freed
   :show-inheritance:

AMGPreconditioner
~~~~~~~~~~~~~~~~~

Algebraic multigrid set up once by :func:`torch_sla.amg`; every call applies
one fixed V-cycle on the device and in the dtype of the matrix.

.. autoclass:: torch_sla.AMGPreconditioner
   :members: free, info, freed
   :show-inheritance:

----

Distributed Classes
-------------------

DSparseTensor
~~~~~~~~~~~~~

Distributed sparse tensor with domain decomposition support. Uses halo exchange for communication between partitions.

.. autoclass:: torch_sla.DSparseTensor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __matmul__

Partition
~~~~~~~~~

Dataclass representing a single partition/subdomain for distributed computing.

.. autoclass:: torch_sla.Partition
   :members:
   :undoc-members:

----

Sparse Products
---------------

galerkin_product
~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.galerkin_product

----

Linear Solve Functions
----------------------

spsolve
~~~~~~~

.. autofunction:: torch_sla.spsolve

spsolve_coo
~~~~~~~~~~~

.. autofunction:: torch_sla.spsolve_coo

spsolve_csr
~~~~~~~~~~~

.. autofunction:: torch_sla.spsolve_csr

amg
~~~

.. autofunction:: torch_sla.amg

.. autodata:: torch_sla.multigrid.AMGX_CONFIG
   :annotation:

----

Batch Solve Functions
---------------------

spsolve_batch_same_layout
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.spsolve_batch_same_layout

spsolve_batch_different_layout
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.spsolve_batch_different_layout

ParallelBatchSolver
~~~~~~~~~~~~~~~~~~~

.. autoclass:: torch_sla.ParallelBatchSolver
   :members:
   :undoc-members:
   :show-inheritance:

----

Nonlinear Solve
---------------

nonlinear_solve
~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.nonlinear_solve

adjoint_solve
~~~~~~~~~~~~~

.. autofunction:: torch_sla.adjoint_solve

NonlinearSolveAdjoint
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: torch_sla.NonlinearSolveAdjoint
   :members:
   :undoc-members:
   :show-inheritance:

vi_solve
~~~~~~~~

.. autofunction:: torch_sla.vi_solve

VISolveAdjoint
~~~~~~~~~~~~~~

.. autoclass:: torch_sla.VISolveAdjoint
   :members:
   :undoc-members:
   :show-inheritance:

----

Persistence (I/O)
-----------------

safetensors Format
~~~~~~~~~~~~~~~~~~

save_sparse
^^^^^^^^^^^

.. autofunction:: torch_sla.save_sparse

load_sparse
^^^^^^^^^^^

.. autofunction:: torch_sla.load_sparse

load_metadata
^^^^^^^^^^^^^

.. autofunction:: torch_sla.load_metadata

save_sparse_sharded
^^^^^^^^^^^^^^^^^^^

.. autofunction:: torch_sla.save_sparse_sharded

load_sparse_shard
^^^^^^^^^^^^^^^^^

.. autofunction:: torch_sla.load_sparse_shard

save_dsparse
^^^^^^^^^^^^

.. autofunction:: torch_sla.save_dsparse

load_dsparse
^^^^^^^^^^^^

.. autofunction:: torch_sla.load_dsparse

Matrix Market Format
~~~~~~~~~~~~~~~~~~~~

save_mtx
^^^^^^^^

.. autofunction:: torch_sla.save_mtx

load_mtx
^^^^^^^^

.. autofunction:: torch_sla.load_mtx

load_mtx_info
^^^^^^^^^^^^^

.. autofunction:: torch_sla.load_mtx_info

----

Partitioning Functions
----------------------

partition_graph_metis
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.partition_graph_metis

partition_coordinates
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.partition_coordinates

partition_simple
~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.partition_simple

----

Backend Utilities
-----------------

get_available_backends
~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.get_available_backends

show_backends
~~~~~~~~~~~~~

.. autofunction:: torch_sla.show_backends

get_backend_methods
~~~~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.get_backend_methods

get_default_method
~~~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.get_default_method

select_backend
~~~~~~~~~~~~~~

.. autofunction:: torch_sla.select_backend

select_method
~~~~~~~~~~~~~

.. autofunction:: torch_sla.select_method

Backend Availability Checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.is_scipy_available

.. autofunction:: torch_sla.is_pytorch_available

.. autofunction:: torch_sla.is_cudss_available

.. autofunction:: torch_sla.is_pyamg_available

.. autofunction:: torch_sla.is_amgx_available

.. autofunction:: torch_sla.is_strumpack_available

.. autofunction:: torch_sla.is_pardiso_available

.. autoexception:: torch_sla.PardisoError

cuDSS plan cache
~~~~~~~~~~~~~~~~

Every cuDSS solve takes its analysis and factors from this cache; see
:ref:`cudss-plan-cache` for what it keeps, its limits, its memory and how to
turn it off.

.. autodata:: torch_sla.CUDSS_CACHE
   :no-value:

.. autoclass:: torch_sla.backends.cudss_cache.CudssCache
   :members: enabled, max_plans, max_bytes, set_limits, clear, stats, reset_stats

.. autoexception:: torch_sla.CudssError

.. autoexception:: torch_sla.CudssFactorizationError

cuDSS options and residual checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Named cuDSS settings, and what a failed ``check_residual`` raises or warns; see
:ref:`cudss-accuracy`.

.. autoclass:: torch_sla.CudssOptions
   :members: to_config

.. autoexception:: torch_sla.SolveAccuracyError

.. autoexception:: torch_sla.SolveAccuracyWarning

.. autoexception:: torch_sla.SolverFallbackWarning

----

Utility Functions
-----------------

auto_select_method
~~~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.auto_select_method

estimate_direct_solver_memory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.estimate_direct_solver_memory

get_available_gpu_memory
~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: torch_sla.get_available_gpu_memory

----

Constants
---------

BACKEND_METHODS
~~~~~~~~~~~~~~~

Dictionary mapping backend names to available solver methods.

.. code-block:: python

   BACKEND_METHODS = {
       'scipy': ['lu', 'umfpack', 'cg', 'bicgstab', 'gmres', 'lgmres', 'minres', 'qmr'],
       'pytorch': ['cg', 'bicgstab', 'gmres', 'minres', 'lsqr', 'lsmr'],  # device-agnostic (CPU/CUDA/ROCm)
       'cudss': ['lu', 'cholesky', 'ldlt'],                               # NVIDIA CUDA only
       'pyamg': ['amg', 'ruge_stuben', 'smoothed_aggregation', 'sa'],
       'amgx': ['amg', 'cg', 'pcg', 'bicgstab', 'pbicgstab', 'gmres', 'fgmres'],
       'strumpack': ['lu'],                                               # multifrontal direct (CPU/CUDA/ROCm)
       'pardiso': ['cholesky'],                                           # Intel oneMKL PARDISO (CPU, SPD/HPD)
   }

DEFAULT_METHODS
~~~~~~~~~~~~~~~

Dictionary mapping backend names to their default solver methods.

.. code-block:: python

   DEFAULT_METHODS = {
       'scipy': 'lu',
       'pytorch': 'cg',
       'cudss': 'cholesky',
       'pyamg': 'ruge_stuben',
       'amgx': 'pbicgstab',
       'strumpack': 'lu',
       'pardiso': 'cholesky',
   }

Type Aliases
~~~~~~~~~~~~

- ``BackendType``: Literal type for backend names: ``'scipy'``, ``'pytorch'``, ``'cudss'``, ``'pyamg'``, ``'amgx'``, ``'strumpack'``, ``'pardiso'``, ``'auto'``
- ``MethodType``: Literal type for solver methods: ``'lu'``, ``'umfpack'``, ``'cg'``, ``'cgs'``, ``'bicgstab'``, ``'gmres'``, ``'minres'``, ``'cholesky'``, ``'ldlt'``, ``'lsqr'``, ``'lsmr'``
