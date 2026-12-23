Backends and Capability Matrix
==============================

torch-sla dispatches each :func:`~torch_sla.solve` call to one of several
backends. Pick a backend explicitly via ``backend="..."`` or let
``backend="auto"`` choose based on device, dtype, problem size, and
which optional dependencies are installed.

The current backend lineup and what each supports:

.. list-table:: **Capability matrix**
   :widths: 11 8 8 8 10 12 10 10 10 10
   :header-rows: 1
   :class: capability-table

   * - Backend
     - CPU
     - CUDA
     - ROCm
     - Direct
     - Iterative
     - Complex
     - Batched
     - Distributed
     - Autograd
   * - ``scipy``
     - ✔
     - --
     - --
     - LU / UMFPACK
     - CG, BiCGStab, GMRES
     - ✔
     - via batch helpers
     - --
     - ✔
   * - ``pytorch``
     - ✔
     - ✔
     - ✔
     - --
     - CG, BiCGStab, GMRES, MINRES, LSQR, LSMR (+ PCG / PBiCGStab)
     - ✔
     - ✔
     - via ``DSparseTensor``
     - ✔
   * - ``strumpack``
     - ✔
     - ✔
     - ✔
     - LU (multifrontal)
     - --
     - --
     - --
     - --
     - ✔
   * - ``cudss``
     - --
     - ✔
     - --
     - LU / Cholesky / LDL\ :sup:`T` / LDL\ :sup:`H`
     - --
     - ✔
     - --
     - --
     - ✔
   * - ``pyamg``
     - ✔
     - ✔ (V-cycle only)
     - ✔ (V-cycle only)
     - --
     - Ruge-Stuben AMG, Smoothed Aggregation
     - --
     - --
     - --
     - ✔
   * - ``amgx``
     - --
     - ✔
     - --
     - --
     - AMG, PCG, PBiCGStab, FGMRES (NVIDIA AmgX)
     - --
     - --
     - --
     - ✔
   * - ``pardiso``
     - ✔
     - --
     - --
     - Cholesky (supernodal; SPD / HPD only)
     - --
     - ✔ (HPD)
     - --
     - --
     - ✔

.. note::

   **Complex-matrix caveats:**

   - ``backend="scipy", method="minres"`` requires SciPy ``>= 1.18`` for
     complex inputs and raises ``TypeError`` on older SciPy releases; use
     ``backend="pytorch", method="minres"`` or ``method="gmres"`` / ``"lu"``
     instead.
   - ``backend="pyamg"`` and ``preconditioner="amg"`` / ``"pyamg"`` support
     complex matrices through ``method="smoothed_aggregation"``; PyAMG's
     Ruge-Stuben coarsening is real-only and raises ``TypeError`` on complex
     inputs. ``preconditioner="auto"`` automatically selects smoothed
     aggregation when choosing AMG for a large ill-conditioned complex matrix.
   - ``backend="amgx"`` (``amgx_solve``, ``amgx_preconditioner``,
     ``amg(..., backend="amgx")``) only supports real ``float32`` / ``float64``
     inputs and refuses complex inputs at entry with ``TypeError``; use
     ``backend="cudss"`` or ``backend="pytorch"`` for complex CUDA matrices.
     Applying a real :class:`~torch_sla.AMGPreconditioner` (from any
     :func:`~torch_sla.amg` backend) or real ``PyAMGHierarchy`` to a complex
     vector — directly or via ``preconditioner=M`` in a complex solve — also
     raises ``TypeError`` before any backend is invoked.
   - ``safetensors`` writers (``save_sparse``, ``save_dsparse``,
     ``save_sparse_sharded``) only support real/integer tensors and refuse
     complex inputs at entry with ``TypeError``; save real and imaginary parts
     separately or use Matrix Market format (``save_mtx`` / ``load_mtx``).

.. note::

   **All seven backends are verified correct.** Each is checked against a
   reference solution with the relative residual ‖Ax − b‖ / ‖b‖ at or near
   machine precision. The two direct GPU paths land well inside that
   envelope — measured ``strumpack`` ≈ ``3e-13`` and ``amgx`` ≈ ``5.6e-13``
   on the verification matrices.

.. note::

   ``cudss`` and ``pyamg`` are PyPI-installable, but the two **native
   compiled** backends — ``strumpack`` (``torch-strumpack``) and ``amgx``
   (``torch-amgx``) — ship as **prebuilt wheels on GitHub Releases** (not
   PyPI), and each wheel is ABI-tied to a specific CUDA *and* PyTorch
   version. See :ref:`prebuilt-native-wheels` in the installation guide for
   the wheel-selection rules and a concrete ``pip install --no-deps`` example.

----

The STRUMPACK backend
---------------------

``backend="strumpack"`` is a **portable multifrontal sparse direct
solver**. Unlike cuDSS (which is NVIDIA CUDA only), STRUMPACK runs on
**CPU, CUDA, and AMD ROCm** from the same API, supports real matrices
(``torch-strumpack`` instantiates real double precision only; complex inputs
raise ``TypeError``), and offers a multifrontal LU factorization. It is fully differentiable: gradients flow through the
adjoint (A\ :sup:`T`) solve, so it drops into autograd pipelines like the
other backends.

In practice STRUMPACK is the answer for a GPU **direct** solve on
hardware where cuDSS cannot go — most importantly AMD ROCm GPUs, where
cuDSS is unavailable. It requires the optional ``torch-strumpack``
package, published as **prebuilt wheels on GitHub Releases** (not PyPI;
see :ref:`prebuilt-native-wheels`) for Linux cpu / cuda / rocm and macOS
arm64. **Windows (CPU) is supported** — STRUMPACK builds on Windows with
``clang-cl`` (C/C++) + ``flang`` (Fortran) from conda-forge, linked against
MSVC-built PyTorch (a clean-env solve gives relative residual ~1.7e-16); a
prebuilt Windows wheel via CI is being added::

    # Grab the matching wheel from
    #   https://github.com/sparsexlab/torch-strumpack/releases
    pip install --no-deps <release-url>/torch_strumpack-...-linux_x86_64.whl

----

.. _pardiso-backend:

The PARDISO backend
-------------------

``backend="pardiso"`` factorises a **symmetric (real) or Hermitian (complex)
positive definite** CPU matrix as ``A = L L^H`` with the supernodal Cholesky
factorization of Intel oneMKL PARDISO, after a nested-dissection ordering
(METIS), and solves with the factors. It is optional and never chosen by
``backend="auto"``:

* **Install**: ``pip install torch-sla[pardiso]`` (or ``pip install mkl``).
  torch-sla calls MKL's ``pardiso_64`` C interface through ``ctypes``;
  nothing is compiled, so it works with any Python and PyTorch for which
  Intel publishes ``mkl`` wheels (Linux x86_64 and Windows; none for macOS on
  Apple silicon), or with an MKL from conda / oneAPI on the library search
  path. It is tested on Linux x86_64 only: **Windows is not tested**. Without
  it ``torch_sla.is_pardiso_available()`` is ``False`` and asking for the
  backend raises ``RuntimeError`` saying what to install.
* **Which MKL**: the first ``mkl_rt`` found, in this order: one the process
  has loaded already (Linux and macOS, by its file name -- for instance
  through a NumPy or SciPy built with MKL -- so that one process does not run
  two MKLs); the files of the installed ``mkl`` package; the library
  directories of the Python installation (``lib``; on Windows
  ``Library\bin``, ``DLLs``, ``bin``); the dynamic loader's search path
  (``LD_LIBRARY_PATH``, ``PATH``). On Windows the library's directory stays on
  the DLL search path while it is used, since MKL loads its other libraries
  from there.
* **Use**: ``A.solve(b, backend="pardiso")``, ``spsolve(..., backend="pardiso")``,
  or ``A.factorize(backend="pardiso")`` to keep the factors for many solves.
  ``matrix_type`` may be ``"auto"``, ``"spd"`` or ``"hpd"``; the other types
  raise ``ValueError``.
* **Checks**: PARDISO reads one triangle (what it factorises is the upper
  one), so the matrix is first checked to be symmetric / Hermitian up to
  round-off, entry by entry in the units of the diagonal:
  ``|a_ij - conj(a_ji)| <= sqrt(eps) sqrt(|a_ii a_jj|)``, with ``sqrt(eps)``
  1.5e-8 in double and 3.5e-4 in single precision; else ``ValueError`` -- a
  Dirichlet row imposed on the row only, for instance, is caught. Scaling rows
  and columns by a diagonal matrix does not change the test, so a large
  penalty on some rows does not loosen it on the others. In these units the
  round-off asymmetry was at most ``1 eps`` for finite-element matrices and
  Galerkin products ``P^T A P``, and ``2.5e4 eps`` (5.6e-12) for TensorMesh's
  ``G^T A G``, in which the curl-curl part cancels. ``check_residual``
  measures the residual against the matrix as given. A matrix that is not
  positive definite fails the
  factorization (a non-positive pivot): :class:`~torch_sla.PardisoError` with
  ``error == -4``, or, with ``on_failure="fallback"``, a
  :class:`~torch_sla.SolverFallbackWarning` and a solve by SuperLU.
* **Reuse and gradients**: one factorization serves every right-hand side,
  the adjoint solve (``A^H = A``) and the backward pass;
  :meth:`~torch_sla.SparseFactorization.refactor` reruns the numerical
  factorization only. The gradient with respect to the values is taken with
  respect to every stored entry, as for cuDSS's symmetric types: exact for
  perturbations that keep the matrix symmetric / Hermitian.
* **Precision**: float64 / complex128; float32 / complex64 are factorised in
  single precision.
* **Threads**: PARDISO runs on the OpenMP threads of the threading layer that
  ``mkl_rt`` picks when it is loaded. In a process with PyTorch on Linux,
  whose wheels load GNU OpenMP (``libgomp``), that is MKL's GNU layer, also
  with ``MKL_THREADING_LAYER=INTEL``: MKL and PyTorch share one OpenMP
  runtime, and PARDISO's thread count is PyTorch's -- ``torch.set_num_threads``
  sets both -- unless ``MKL_NUM_THREADS`` (or
  ``MKL_DOMAIN_NUM_THREADS="MKL_DOMAIN_PARDISO=<n>"``) is set before the first
  call. Without GNU OpenMP in the process it is Intel OpenMP. (Measured with
  MKL 2026.3 and PyTorch 2.10 on Linux.) A factorization keeps the thread
  count it was made with for its refactorizations, solves and release: a
  numerical factorization on fewer threads than its analysis crashed,
  hung or reported a positive definite matrix as not positive definite.
* **Licences**: the binding is torch-sla's own code (Apache-2.0). MKL is not
  shipped with torch-sla; ``pip install mkl`` installs Intel's packages:
  ``mkl``, ``tbb`` and ``tcmlib`` under the Intel Simplified Software License,
  ``intel-openmp`` and ``intel-cmplr-lib-ur`` under the Intel End User License
  Agreement for Developer Tools, and ``umf`` under Apache-2.0 with LLVM
  exceptions. None of them puts terms on code that calls the library.

**Measured** with ``benchmarks/solvers/benchmark_pardiso_cholesky.py`` on an
AMD EPYC 9654 (16 cores), float64, PyTorch 2.10, MKL 2026.3. The matrices are
those of ``Q_k`` finite elements for ``-div grad u + u`` on square / cube
grids. The table gives the time of the factorization (with the analysis) and
the peak memory it adds, against SciPy's SuperLU (``backend="scipy"``):

.. list-table::
   :header-rows: 1

   * - Matrix
     - Rows
     - SuperLU
     - PARDISO, 16 threads
     - PARDISO, 1 thread
   * - 2-D, Q1
     - 100 489
     - 0.55 s, 410 MiB
     - 0.21 s, 211 MiB
     - 0.28 s, 151 MiB
   * - 2-D, Q2
     - 100 489
     - 1.07 s, 582 MiB
     - 0.33 s, 225 MiB
     - 0.38 s, 204 MiB
   * - 3-D, Q1
     - 103 823
     - 152 s, 9.0 GiB
     - 0.94 s, 698 MiB
     - 3.2 s, 606 MiB
   * - 3-D, Q2
     - 103 823
     - 220 s, 9.9 GiB
     - 1.5 s, 897 MiB
     - 4.1 s, 831 MiB
   * - 3-D, Q1
     - 262 144
     - 1 429 s, 38.0 GiB
     - 3.0 s, 2.1 GiB
     - 17.4 s, 1.9 GiB
   * - 2-D, Q1
     - 1 000 000
     - 13.7 s, 4.8 GiB
     - 2.9 s, 2.0 GiB
     - 3.9 s, 1.5 GiB
   * - 2-D, Q2
     - 1 002 001
     - 38.3 s, 7.2 GiB
     - 4.0 s, 2.4 GiB
     - 5.0 s, 1.9 GiB
   * - 3-D, Q1
     - 1 000 000
     - ``MemoryError`` after 24 min
     - 30 s, 11.7 GiB
     - 247 s, 11.1 GiB

At 1 000 000 rows in 3-D, SuperLU stopped with ``MemoryError`` after 24
minutes with 31 GiB in use, of the 128 GiB available (SciPy's SuperLU counts
the entries of its factors in 32-bit integers). On the curl-curl and div-div
matrices (plus mass) of TensorMesh's Nédélec and Raviart-Thomas elements, of
216 372 to 319 560 rows, PARDISO factorizes in 2.2 to 4.7 s with 1.0 to
1.9 GiB, where SuperLU takes 963 s and 28 GiB (Nédélec, degree 2), 402 s and
15 GiB (Raviart-Thomas, degree 2), and did not finish in 30 minutes
(Nédélec, degree 1).

In the backward pass of ``spsolve`` PARDISO solves with the factors it already
has (0.004 to 0.4 s), where SuperLU factorizes again, for as long as the
forward pass. The gradients agree with SuperLU's to the conditioning of the
matrix (2e-13 to 6e-10 relative). SuperLU with a symmetric ordering
(``permc_spec="MMD_AT_PLUS_A"``) factorizes 1.8 to 8 times faster than with
its default, but still 1.5 to 3.5 times slower than PARDISO in 2-D, 19 to 71
times slower in 3-D and 25 to 240 times slower on the TensorMesh matrices. The
first factorization in a process also loads MKL's
kernels: up to 2.5 s from a network file system.

References: O. Schenk and K. Gärtner, *Solving unsymmetric sparse systems of
linear equations with PARDISO*, Future Generation Computer Systems 20(3),
475-487, 2004; G. Karypis and V. Kumar, *A fast and high quality multilevel
scheme for partitioning irregular graphs*, SIAM Journal on Scientific
Computing 20(1), 359-392, 1998.

----

Platform availability
---------------------

Direct-solver backends bind to vendor libraries; the table below records
which OS each one builds on today.

.. list-table::
   :widths: 18 14 14 14 40
   :header-rows: 1

   * - Backend
     - Linux
     - Windows
     - macOS
     - Notes
   * - ``scipy``
     - ✔
     - ✔
     - ✔
     - Pure SciPy; UMFPACK optional via ``scikit-umfpack``.
   * - ``pytorch``
     - ✔
     - ✔
     - ✔
     - PyTorch-native; CUDA / ROCm path active when ``torch.cuda.is_available()``
       (ROCm torch builds report as ``cuda``).
   * - ``strumpack``
     - ✔
     - ✔ (CPU)
     - ✔ (arm64)
     - Multifrontal sparse direct solver (multifrontal LU,
       real + complex). CPU / CUDA / ROCm on Linux + macOS arm64 via
       ``torch-strumpack`` (GitHub-Release wheels,
       :ref:`prebuilt-native-wheels`). **Windows (CPU) supported** — builds
       with ``clang-cl`` + ``flang``; prebuilt Windows wheel via CI pending.
   * - ``cudss``
     - ✔
     - ✔
     - --
     - Requires ``nvmath-python[cu12]`` + NVIDIA CUDA. macOS is not
       supported by Nvidia.
   * - ``pyamg``
     - ✔
     - ✔
     - ✔
     - Setup runs on CPU via the optional ``pyamg`` dependency
       (``pip install pyamg``); the V-cycle dispatches through
       ``torch.sparse`` so the cycle itself runs on whatever device
       the matrix lives on. **Cross-platform AMG**: macOS gets CPU AMG,
       CUDA boxes get GPU V-cycles. The cycle (l1-Jacobi smoothing, the
       coarsest level inverted once at setup) is a fixed symmetric positive
       definite preconditioner for every symmetric positive definite matrix.
   * - ``pardiso``
     - ✔ (x86_64)
     - ✔
     - --
     - Intel oneMKL PARDISO through ``ctypes``; needs ``mkl``
       (``pip install torch-sla[pardiso]``). Tested on Linux x86_64; Windows
       has ``mkl`` wheels but is not tested. Intel ships no MKL for Apple
       silicon.

----

When ``backend="auto"`` picks what
----------------------------------

* **NVIDIA CUDA tensors**: try ``cudss`` (best direct solver) ->
  ``pytorch`` (iterative fallback).
* **AMD ROCm tensors**: cuDSS is **NVIDIA-only** and never runs here, so
  the auto path uses ``pytorch`` (iterative) and, when a direct solve is
  needed, ``strumpack`` (portable multifrontal direct solver on ROCm).
* **CPU tensors, small / medium**: prefer ``scipy`` LU.
* **CPU tensors, large or repeated**: ``pytorch`` CG / BiCGStab keeps the
  memory footprint flat.
* ``pardiso`` is never picked automatically: ask for it for a symmetric /
  Hermitian positive definite CPU matrix.

Override via ``backend="..."`` whenever you need exact control (e.g.
``backend="cudss"`` to force a direct GPU solve on NVIDIA, or
``backend="strumpack"`` for a direct GPU solve on AMD ROCm where cuDSS is
unavailable).

----

.. _cudss-plan-cache:

cuDSS: reusing analyses and factors
-----------------------------------

A cuDSS solve has three phases: the **analysis** (fill-reducing reordering and
symbolic factorization), which depends on the sparsity pattern only and is 85
to 95 % of the cost of a first solve; the **numeric factorization**, which
depends on the values; and the **solve**, which depends on the right-hand side.
Every cuDSS solve -- ``solve`` / ``solve_batch`` / ``spsolve`` with
``backend="cudss"``, the cuDSS backward passes, the determinant gradient on
CUDA -- takes its solver from :data:`torch_sla.CUDSS_CACHE`, which keeps the
live cuDSS state (analysis and factors together) of recently used patterns:

* the same matrix again runs the solve phase only;
* new values of a known pattern run the numeric factorization and the solve;
* a new pattern runs all three, as before.

A pattern is recognised exactly: every lookup compares ``row`` and ``col``
element-wise against private index copies via ``torch.equal`` (never accepting
on object identity or ``_version`` alone, so in-place edits, ``.data`` writes,
and external buffer edits are all detected); the value dtype, the index dtypes,
the matrix type and the device belong to the key.

**Backward passes reuse the forward factors**: Cholesky, LDLᴴ and real LDLᵀ
solve the adjoint system with them, complex symmetric LDLᵀ through a conjugated
right-hand side. A general matrix (LU) needs factors of ``A^H``, which cuDSS
cannot derive from those of ``A``: they are a second plan. **A differentiable
solve of a general matrix therefore keeps two plans**, and needs
``max_plans >= 2`` and a byte budget of twice one plan; otherwise ``A`` and
``A^H`` evict each other and every forward and backward pass pays a full
analysis (``CUDSS_CACHE.stats()["evictions"]`` shows it). Symmetric and
Hermitian types keep one.

**Memory.** A plan holds cuDSS's factors on the GPU: about 0.03 GiB for a 3-D
Laplacian at 10 k unknowns, 0.36 GiB at 100 k and 7.9 GiB at 1 M (Cholesky;
LU needs about 1.5 times as much). The limits are global and per device:

.. code-block:: python

   from torch_sla import CUDSS_CACHE

   CUDSS_CACHE.stats()          # plans, bytes per device, hits, analyses, evictions, ...
   CUDSS_CACHE.set_limits(max_plans=8, max_bytes=8 * 2**30)   # default: 8 plans, 25 % of each GPU
   CUDSS_CACHE.set_limits(max_bytes="auto")                    # back to 25 % of each GPU
   CUDSS_CACHE.clear()          # free every plan now
   CUDSS_CACHE.enabled = False  # keep nothing (also frees every plan)

Least recently used plans are freed first; a plan larger than its device's
budget is used for its solve and freed. If cuDSS or PyTorch runs out of memory
while a plan is built, the cache frees every plan not in use, empties
PyTorch's CUDA cache and tries once more.

**Turning it off.** ``CUDSS_CACHE.enabled = False``, or
``TORCH_SLA_CUDSS_CACHE=0`` (``false``, ``off``) in the environment before
``torch_sla`` is imported, restores the behaviour of 0.4.1: every solve
analyses, factorises and solves, and nothing stays on the GPU.

**Failures.** A factorization cuDSS reports as failed (``INFO != 0``, e.g. a
Cholesky factorization of a matrix that is not positive definite) raises
:class:`~torch_sla.CudssFactorizationError`; a cuDSS phase that raises gives
:class:`~torch_sla.CudssError`. The solver involved is released in both cases.

With duplicate COO entries the stored values are sums formed by
``index_add_``, whose rounding may differ between calls on CUDA: an unchanged
matrix may then be factorised once more (same result). Under
``torch.use_deterministic_algorithms(True)`` PyTorch sums deterministically
(measured with PyTorch 2.12).

To hold factors yourself -- for many right-hand sides, adjoint solves, new
values of one pattern, gradients -- use :meth:`SparseTensor.factorize
<torch_sla.SparseTensor.factorize>`, which returns a
:class:`~torch_sla.SparseFactorization` whose factors are private (not counted
against the cache) and released by ``free()`` or a ``with`` block.

----

.. _cudss-accuracy:

cuDSS: options, residual checks and the fallback
------------------------------------------------

**Named options.** :class:`~torch_sla.CudssOptions` names the cuDSS settings
worth changing -- iterative refinement, pivoting, matching, reordering and the
host threads of the reordering. ``solve``, ``solve_batch``, ``spsolve``, the
``spsolve_batch_*`` functions, :func:`torch_sla.solve` and
:class:`~torch_sla.SolverConfig` take it as ``cudss_options=``,
:meth:`~torch_sla.SparseTensor.factorize` as ``options=``. The options apply to
the forward and the adjoint solve and are part of the key of a plan in
:data:`~torch_sla.CUDSS_CACHE` (equal options share a plan, different ones do
not). Other backends ignore them.

.. code-block:: python

   from torch_sla import CudssOptions

   opts = CudssOptions(ir_n_steps=1)                  # one refinement step per solve
   x = A.solve(b, backend="cudss", cudss_options=opts)
   with A.factorize(options=opts) as fac:
       x = fac.solve(b)

   # a faster first solve of a new pattern: 16 host threads for the reordering
   opts = CudssOptions(host_nthreads=16, threading_lib="/path/to/libcudss_mtlayer_gomp.so.1")

.. list-table::
   :header-rows: 1
   :widths: 26 26 48

   * - Field
     - cuDSS parameter
     - Values
   * - ``ir_n_steps``
     - ``IR_N_STEPS``
     - refinement steps per solve, ``>= 0`` (cuDSS's default: 0)
   * - ``pivot_type``
     - ``PIVOT_TYPE``
     - ``"auto"``, ``"none"``, ``"col"``, ``"row"``, ``"diagonal"``,
       ``"local_block"``, ``"bunch_kaufman"``
   * - ``pivot_threshold``, ``pivot_epsilon``
     - ``PIVOT_THRESHOLD``, ``PIVOT_EPSILON``
     - finite numbers
   * - ``pivot_epsilon_alg``
     - ``PIVOT_EPSILON_ALG``
     - ``"default"``, ``"scaled"``, ``"static"``
   * - ``matching``
     - ``MATCHING_ALG``
     - ``"auto"``, ``"none"``, ``"max_diag_count"``, ``"max_diag_product"``,
       ``"max_diag_sum"``, ``"max_min_diag"``, ``"max_min_diag_alt"``
   * - ``reordering``
     - ``REORDERING_ALG``
     - ``"default"``, ``"nd"``, ``"amd"``, ``"colamd"``, ``"btf_colamd"``, ``"none"``
   * - ``host_nthreads``
     - ``HOST_NTHREADS``
     - ``>= 1``; needs the threading layer (``threading_lib`` or the
       environment variable ``CUDSS_THREADING_LIB``)
   * - ``extra``
     - any ``ConfigParam``
     - raw ``{name: number}`` settings, passed through at your own risk (not the
       parameters the fields above set)

**When to use** ``ir_n_steps=1``. cuDSS's factors are occasionally much less
accurate than usual. On 1344 complex symmetric Maxwell systems (13 853
unknowns, LDLᵀ) the relative residual ``||A x - b||_inf / ||b||_inf`` had a
median of 2.7e-13 but reached 5.9e-10, for matrices no worse conditioned than
the typical ones, and it varied between solves with the same factors; no
pivoting, matching or threshold setting removed it. One step of cuDSS's
iterative refinement brought the worst of them to 4e-14 for about 8 % more
time per factorize + solve (LU the same; more steps did not improve further).
On a symmetric indefinite saddle-point system (a 2-D Laplacian with
multipliers on a ``-1e-8`` diagonal, 1 125 and 12 500 unknowns) it took the
residual from 3e-8 to 5e-8 down to 3e-16 to 5e-16 (SciPy's SuperLU: 1e-15). A
solve with kept factors pays relatively more: 1.5 to 1.9 times the time of a
plain solve there (refinement adds a sparse product and a second triangular
solve), against 9 to 16 % more for a refactor + solve.
Turn it on when you need residuals near machine precision -- generating
training data, differentiating through many solves -- or whenever a residual
check (below) fails. What cuDSS refuses -- ``"bunch_kaufman"`` and the global
``"col"`` / ``"row"`` pivoting for the symmetric types (cuDSS 0.8) -- raises
:class:`~torch_sla.CudssError`. ``DETERMINISTIC_MODE`` is not offered: it
aborted the process on cuDSS 0.8.

**Host threads.** cuDSS reorders on the host, and the reordering is most of the
first solve of a new pattern. With cuDSS's threading layer
(``libcudss_mtlayer_gomp.so``, shipped next to ``libcudss``) and
``host_nthreads=16`` it ran 2.4 to 5.4 times faster on 10 k to 1 M unknowns.
Give the library as ``threading_lib`` or in ``CUDSS_THREADING_LIB``; without
either, ``host_nthreads`` raises ``ValueError`` when a cuDSS solve uses the
options.

**Residual checks.** ``check_residual=tol`` (on ``solve``, ``solve_batch``,
``spsolve``, :func:`torch_sla.solve`, :class:`~torch_sla.SolverConfig` and
``SparseFactorization.solve``) checks, after the solve, for every right-hand
side ``j``

.. math::

   \rho_j = \frac{\lVert b_j - A x_j \rVert_\infty}{\lVert b_j \rVert_\infty} \le \mathrm{tol}

(``A^H`` for an adjoint solve of a factorization; non-finite data gives NaN,
which fails; ``b_j = 0`` gives 0 or infinity). It costs one sparse product,
records no graph and works with every backend. The product sums with
``index_add_``, which adds atomically on CUDA, so the reported residual may
differ in its last bits between calls; under
``torch.use_deterministic_algorithms(True)`` PyTorch uses its deterministic
implementation instead (measured with PyTorch 2.12: the check runs, it is not
refused). ``on_failure`` says what a failed check does:

.. list-table::
   :header-rows: 1
   :widths: 20 42 38

   * - ``on_failure``
     - failed check
     - :class:`~torch_sla.CudssError`
   * - ``"raise"`` (default)
     - :class:`~torch_sla.SolveAccuracyError` (``relative_residual``,
       ``tolerance``, ``backend``)
     - propagates
   * - ``"warn"``
     - :class:`~torch_sla.SolveAccuracyWarning`; the result is returned
     - propagates
   * - ``"fallback"``
     - solved again by SciPy's SuperLU
     - solved again by SciPy's SuperLU (also without ``check_residual``)

**The fallback** is cuDSS's only (other backends treat ``"fallback"`` as
``"raise"``): the system is solved again by SciPy's sparse LU on the CPU and the
result moved back to the device; once SciPy has solved, a
:class:`~torch_sla.SolverFallbackWarning` says why (the residual and the
tolerance, or the cuDSS error) and ``CUDSS_CACHE.stats()["fallbacks"]`` counts
it. An exactly singular matrix makes SciPy raise its own error, without a
warning or a count. The fallback's result is checked too
(:class:`~torch_sla.SolveAccuracyError` with ``backend="scipy"`` if it fails),
and its backward pass runs on SciPy as well. An out-of-memory condition is not a
cuDSS error and always propagates. ``spsolve(..., info={})`` and
``torch_sla.solve(..., return_info=True)`` report the backend and method that
produced the result, ``fallback``, ``relative_residual`` and ``npivots`` (read
from cuDSS only when asked for).

In a batch (a batched ``SparseTensor``, ``solve_batch``) each system is checked
on its own: ``"raise"`` stops at the first failing system, ``"warn"`` warns for
each failing system, ``"fallback"`` solves only the failing ones again.

:meth:`SparseFactorization.solve <torch_sla.SparseFactorization.solve>` checks
against the object's own copy of the matrix. With ``"fallback"`` a failed check
is solved again with SuperLU factors of that copy, built at the first fallback
and kept until ``refactor()`` / ``free()``; later solves still try cuDSS first,
and ``info()`` reports ``relative_residual`` and ``fallbacks``. A cuDSS error
during ``fac.solve`` frees the factors and propagates whatever ``on_failure``
says (the object keeps no copy of the values to rebuild from).

.. code-block:: python

   x = A.solve(b, backend="cudss", check_residual=1e-10, on_failure="fallback")

   with SolverConfig(backend="cudss", cudss_options=CudssOptions(ir_n_steps=1),
                     check_residual=1e-10, on_failure="warn"):
       x, info = torch_sla.solve(A, b, return_info=True)
   info.relative_residual, info.fallback, info.npivots

----

.. _direct-vs-iterative:

Direct vs iterative: accuracy and complexity
---------------------------------------------

The accuracy tables quote ``~1e-14`` for the direct backends and ``~1e-6``
for the iterative ones. The gap is structural, not a bug:

* **Direct** solvers factor the matrix (``LU`` / ``Cholesky`` / ``LDL``) and
  back-substitute. The result is *exact up to floating-point round-off* --
  for a well-conditioned ``float64`` system the relative residual sits near
  machine epsilon (``~1e-14`` to ``~1e-16``). There is no convergence knob; you
  pay the factorization cost once and get a fully accurate answer.
* **Iterative** solvers (CG, BiCGStab, GMRES, ...) refine a guess until the
  residual drops below a *tolerance* you set (``atol`` / ``rtol``, default
  ``1e-10`` on the PyTorch backend; ``rtol=1e-6`` for distributed
  :func:`torch_sla.solve`, ``1e-5`` for most SciPy Krylov methods; the
  benchmark tables above ran with ``1e-6``). They stop at the tolerance, so the
  answer is only as accurate as you ask for. Tighten ``atol`` / ``rtol`` toward
  ``1e-12`` and the residual follows -- at the cost of more iterations. The
  ill-conditioning of ``A`` (its condition number) sets how many iterations each
  digit costs.

So the ``~1e-6`` shown in the benchmark tables is a *configured stopping point*,
not a precision ceiling. The trade-off is what makes the iterative path scale:
it never forms the dense fill-in that a factorization does.

.. list-table:: Direct vs iterative cost (``n`` unknowns, ``nnz`` non-zeros, ``m`` iterations)
   :widths: 18 27 27 28
   :header-rows: 1

   * - Solver
     - Time
     - Space
     - Accuracy
   * - Direct (LU / Cholesky)
     - :math:`O(n^{1.5})` (2-D) to :math:`O(n^{2})` (3-D)
     - :math:`O(n\log n)` to :math:`O(n^{4/3})` fill-in
     - Exact to round-off (``~1e-14``)
   * - Iterative (CG / GMRES)
     - :math:`O(m\cdot nnz)`
     - :math:`O(n + nnz)`
     - Tolerance-limited (``atol`` / ``rtol``, PyTorch default ``1e-10``)

For a sparse PDE matrix ``nnz = O(n)``, so an iterative sweep costs
:math:`O(m\,n)` time in :math:`O(n)` memory, while the direct factorization's
fill-in is what exhausts memory past a few million unknowns (see the
:doc:`benchmarks`). Pick direct when you need the last digits or have many
right-hand sides to reuse a factorization on; pick iterative when the matrix
is large and an iterative tolerance (e.g. ``1e-6`` to ``1e-10``) is enough.

Backend comparison (measured)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The two figures below put every available solve backend on the **same** 2D
Poisson sweep so they are directly comparable -- one for speed, one for
accuracy. They are produced by ``benchmarks/scaling/ops/solve_backends.py``;
backends absent on the measuring device are skipped (not faked). The device the
numbers were measured on is printed in the caption strip under each figure.

These were measured on the **CPU** host (AMD Ryzen 7 255), where the full
backend lineup is available -- ``scipy/lu`` and ``strumpack`` (direct),
``pytorch/cg`` (iterative), and ``pyamg`` (multigrid). The GPU-only direct
backend ``cudss`` is exercised separately (see the STRUMPACK / capability
sections above); run ``solve_backends.py --device cuda`` on an NVIDIA box to
overlay it on the same axes.

.. figure:: ../../assets/benchmarks/solve_backends_scaling.png
   :alt: linear solve time vs DOF across backends
   :width: 85%
   :align: center

   **Speed.** Time vs DOF for each backend on one shared sweep (CPU host). The
   direct backends (``scipy/lu``, ``strumpack``) carry the factorization cost;
   the iterative ``pytorch/cg`` and the ``pyamg`` multigrid scale closer to
   linear. Slopes are fit per backend and shown in the legend. On an NVIDIA
   device ``cudss`` overlays as a third direct backend.

.. figure:: ../../assets/benchmarks/solve_precision.png
   :alt: linear solve relative residual vs DOF across backends
   :width: 85%
   :align: center

   **Accuracy.** The relative residual :math:`\|Ax-b\| / \|b\|` for the *same*
   solves. This is the structural gap above made visible: the direct backends
   sit near machine precision (``~1e-13`` to ``~1e-14``), while the iterative ones
   plateau at their stopping tolerance -- the speed advantage of iterative
   solvers is bought with these digits of accuracy.

----

Putting it together
-------------------

The capability matrix maps directly to the :func:`~torch_sla.solve`
parameters: any combination where the cell is ✔ is supported::

    import torch
    from torch_sla import solve, PreconditionerConfig

    A_csr = ...                          # any accepted matrix format
    b = torch.randn(n)

    # Direct GPU solve, automatic Cholesky/LDL^H selection
    x = solve(A_csr, b, backend="cudss", matrix_type="auto")

    # CPU iterative CG with a tuned SSOR preconditioner
    x = solve(A_csr, b,
              backend="pytorch", method="cg",
              preconditioner=PreconditionerConfig(kind="ssor", omega=1.2),
              atol=1e-10, maxiter=5_000)

    # CPU iterative CG with a real multi-level AMG preconditioner
    # (uses PyAMG when installed, falls back to the lightweight
    # 2-level stub otherwise). Reduces the iteration count by 10-100x
    # on ill-conditioned PDE problems.
    x = solve(A_csr, b,
              backend="pytorch", method="cg",
              preconditioner="amg",  # or PreconditionerConfig(kind="amg", ...)
              atol=1e-10, maxiter=200)

    # Diagnostic return -- iteration count + residual
    x, info = solve(A_csr, b, return_info=True)
    print(info.iter_count, info.residual, info.converged)

.. _callable-preconditioner:

Your own preconditioner
~~~~~~~~~~~~~~~~~~~~~~~

Any linear map ``r -> z`` can precondition the PyTorch backend's Krylov
methods: pass the callable as ``preconditioner`` -- an AMG cycle, an
auxiliary-space preconditioner, sweeps of your own smoother, ... The map is
applied without a graph, so it is not differentiated through; the gradients
with respect to ``b`` and the values of ``A`` come from the adjoint solve as
for any other solve, and that solve uses the same map::

    d = ...                                  # what the map needs, built once
    def M(r):                                # [n] -> [n], dtype and device of b
        return r / d

    x, info = solve(A, b, method="cg", preconditioner=M,
                    rtol=1e-8, atol=0.0, return_info=True)
    info.iter_count, info.converged, info.breakdown
    loss(x).backward()                       # adjoint CG with the same M
    info.adjoint_iter_count, info.adjoint_converged

- ``"cg"`` and ``"minres"`` need a symmetric (Hermitian) positive definite
  map (its symmetry is not checked: a map that is not symmetric can keep them
  from converging); ``"bicgstab"`` and ``"gmres"`` take any nonsingular map,
  applied as a right preconditioner (the residual they monitor is that of
  ``A x = b``).
  ``backend="auto"`` means the PyTorch backend, ``method="auto"`` BiCGStab;
  another backend or method, or ``mixed_precision=True``, raises
  ``ValueError``.
- The map gets one ``[n]`` vector at a time (the columns of a ``[n, K]``
  right-hand side are solved one after another) and must return a tensor of
  its shape, dtype and device. Do not modify ``A`` (its values or indices) in
  place while a solve is running: the PyTorch backend shares storage with
  sorted COO inputs.
- The backward pass solves ``A^H lambda = dL/dx`` with the same method,
  tolerances and map, its right-hand side scaled to norm 1 (so the gradients
  do not depend on the scale of the loss): it stops at ``max(atol, rtol)``
  relative to ``||dL/dx||``, or at ``adjoint_rtol`` when that is given (for a
  forward solve that stops on an ``atol`` larger than ``rtol``,
  ``adjoint_rtol=rtol`` keeps the gradients as accurate as ``x``). For CG and
  MINRES that is the preconditioned adjoint system exactly (the map is
  self-adjoint). BiCGStab and GMRES apply the map as it is, not its adjoint:
  the adjoint solve has the same solution if it converges, but it can take
  more iterations or stall. For example ``M = A^{-1}`` with
  ``A = diag(e^{i theta})``, ``theta`` in ``[0, pi)``, takes one iteration
  forward, while ``A^H M = diag(e^{-2 i theta})`` has its eigenvalues all
  around the origin: with 200 unknowns the adjoint GMRES does not converge in
  5000 iterations. Check ``info.adjoint_converged`` (an adjoint solve that does
  not converge warns).
- The iteration stops at ``||r||_2 < max(atol, rtol ||b||_2)`` (except MINRES,
  which stops on its own backward-error test relative to ``||A|| ||x||``). CG
  with a callable also stops at the first sign that the map or ``A`` is not
  positive definite (``r^H z <= 0``, ``p^H A p <= 0``), MINRES when
  ``r^H z = 0`` for ``r != 0``, and every method stops when a step would
  produce a NaN or an infinity: the last iterate is returned,
  ``info.breakdown`` says why and a warning is issued. A solve that does not
  converge in ``maxiter`` warns as well, forward or adjoint
  (``info.adjoint_converged``).

``SolveInfo.iter_count`` and ``converged`` come from the loop of the iterative
methods (PyTorch backend, PyAMG, SciPy's Krylov methods) -- ``converged`` is
the loop's verdict while ``SolveInfo.residual`` is the true residual
``||b - A x||_2`` of the returned solution -- and the
``adjoint_*`` fields come from the adjoint solve once a backward pass has run.
CG with one right-hand side also keeps the residual norms of its iterations in
``info.residual_norms``.

Second derivatives (``create_graph=True``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every differentiable operation in ``torch_sla`` either computes exact second
derivatives (Hessian-vector products, ``gradgradcheck``) or raises
``RuntimeError`` through every differentiation route (``.backward()``,
``torch.autograd.grad``, ``allow_unused=True``, and losses that reach the same
inputs by another path). First derivatives with ``create_graph=True`` still
succeed on every path.

.. list-table:: Second-derivative support by backend and operation
   :header-rows: 1
   :widths: 34 22 44

   * - Backend / operation
     - Second derivatives
     - Mechanism / notes
   * - ``solve`` / ``spsolve``, ``backend="pytorch"``
     - Supported
     - Differentiates the adjoint solve via ``SparseLinearSolvePyTorch`` (all methods, with or without a preconditioner).
   * - ``solve`` / ``spsolve``, ``backend="pyamg"``
     - Supported
     - Differentiates the adjoint solve via ``SparseLinearSolvePyAMG`` (Ruge-Stuben and smoothed aggregation).
   * - ``solve`` / ``spsolve``, ``backend="pardiso"``
     - Supported
     - Routes through :class:`~torch_sla.SparseFactorization` (reuses the Cholesky factors for the adjoint solve).
   * - :meth:`SparseTensor.factorize` + ``.solve()`` (``scipy``, ``cudss``, ``pardiso``)
     - Supported
     - Differentiates the adjoint solve through the kept factors (``_FactorizationSolve``).
   * - ``solve`` / ``spsolve``, ``backend="scipy"``
     - Raises ``RuntimeError``
     - Adjoint solve runs outside the autograd graph; use ``A.factorize(backend="scipy").solve(b)`` or ``backend="pytorch"`` / ``"pyamg"`` / ``"pardiso"``.
   * - ``solve`` / ``spsolve``, ``backend="cudss"``
     - Raises ``RuntimeError``
     - Adjoint solve runs outside the autograd graph; use ``A.factorize(backend="cudss").solve(b)`` or ``backend="pytorch"`` / ``"pyamg"``.
   * - ``solve`` / ``spsolve``, ``backend="amgx"``
     - Raises ``RuntimeError``
     - Adjoint solve runs outside the autograd graph.
   * - ``solve`` / ``spsolve``, ``backend="strumpack"``
     - Raises ``RuntimeError``
     - Adjoint solve runs outside the autograd graph.
   * - :func:`~torch_sla.spsolve_batch_same_layout` (``cg``, ``bicgstab``, ``gmres``, ``minres``, ``lsqr``, ``lsmr``, real & complex)
     - Supported
     - Differentiates the batched adjoint solve via ``BatchSparseLinearSolveSameLayout`` (exact to arbitrary order).
   * - :func:`~torch_sla.spsolve_batch_same_layout` (``cudss_*``, ``strumpack``)
     - Raises ``RuntimeError``
     - Adjoint solve runs outside the autograd graph; use a supported PyTorch iterative method or :meth:`SparseTensor.solve_batch` with ``backend="pytorch"`` / ``"pyamg"`` / ``"pardiso"``.
   * - ``SparseTensor @ SparseTensor`` (real & complex)
     - Supported
     - Recursive sparse-sparse backward (exact to arbitrary order, ``O(nnz)`` memory).
   * - :func:`~torch_sla.galerkin_product`
     - Raises ``RuntimeError``
     - Sparse-sparse backward runs outside the autograd graph.
   * - :func:`~torch_sla.vi_solve` (explicit differentiable ``jacobian_fn`` and built-in ``linear_solver``)
     - Supported
     - Differentiates the active-set implicit-function adjoint through the Jacobian and linear solve (under strict complementarity); a ``jacobian_fn`` that detaches ``u`` or ``params`` gives wrong higher derivatives for a nonlinear problem. Third and higher derivatives require a twice-differentiable ``linear_solver`` (``pytorch`` / ``pyamg`` / ``pardiso``).
   * - :func:`~torch_sla.vi_solve` (``jacobian_fn=None`` or callable ``linear_solver``)
     - Raises ``RuntimeError``
     - Matrix-free Krylov / custom callable adjoint runs outside the autograd graph.
   * - :func:`~torch_sla.nonlinear_solve`, ``SparseTensor.nonlinear_solve()``
     - Raises ``RuntimeError``
     - Implicit-function adjoint runs outside the autograd graph.
   * - ``SparseTensor.det()``, ``logdet(method="hutchinson")``, ``eigsh()``, ``svd()``
     - Raises ``RuntimeError``
     - First-order adjoint only (``A^{-T}`` / eigenvectors / singular vectors are not differentiated; ``1x1`` ``eigsh()`` has a structurally constant eigenvector and stays exact to arbitrary order).
   * - ``SparseTensor.eigs()`` (non-Hermitian, ``n <= 1024``)
     - Supported
     - Uses native ``torch.linalg.eig`` autograd (symmetric/Hermitian inputs dispatch to ``eigsh()`` above; non-Hermitian ``n > 1024`` with ``requires_grad=True`` raises ``NotImplementedError``).
   * - ``SparseTensor @ dense``, ``dense @ SparseTensor``, element-wise ops and reductions
     - Supported
     - Native PyTorch autograd.

----

.. _amg-preconditioner:

Algebraic multigrid as a preconditioner object
----------------------------------------------

:func:`torch_sla.amg` sets up an algebraic multigrid hierarchy once and
returns an :class:`~torch_sla.AMGPreconditioner`; every call ``z = M(r)``
applies one V-cycle, on the device and in the dtype of the matrix, to a
vector ``[n]`` or a block ``[n, k]``::

    import torch_sla

    M = torch_sla.amg(A)        # backend="auto": AmgX for a CUDA matrix when
                                # torch-amgx is installed, PyAMG otherwise
    z = M(r)                    # one V-cycle, z ~ A^{-1} r
    M.info()["levels"]          # rows per level (PyAMG backend)
    M.free()                    # or: with torch_sla.amg(A) as M: ...

    # PyAMG: coarsening, strength, smoother, sweeps and PyAMG's own options
    M = torch_sla.amg(A, backend="pyamg", method="smoothed_aggregation", sweeps=2)
    # AmgX: entries of the solver block, or a complete AmgX configuration
    M = torch_sla.amg(A_cuda, backend="amgx", config={"presweeps": 2, "postsweeps": 2})

With the defaults of both backends the cycle is a fixed linear map,
symmetric positive definite for every symmetric positive definite matrix:
l1-Jacobi smoothing as often after the coarse-grid correction as before,
the transpose of the interpolation as restriction and an exact solve of
the coarsest level; for AmgX the configuration
:data:`~torch_sla.multigrid.AMGX_CONFIG`, one cycle of classical AMG (PMIS
coarsening, distance-two interpolation) without residual-based stopping. So
it is a preconditioner for conjugate gradients, and one object serves any
number of solves with the same matrix.
``solve(..., backend="pytorch", preconditioner="amg")`` builds the same
object (PyAMG backend), and the AMG fields of
:class:`~torch_sla.PreconditionerConfig` (``amg_coarsening``,
``amg_strength``, ``amg_smoother``) set its options. Pass
``backend="pytorch"``: the other backends take no preconditioner, and
``backend="auto"`` picks SciPy for a CPU matrix.

The object owns its hierarchy; it is not kept in
:data:`~torch_sla.SOLVER_CACHE`. ``free()``, leaving a ``with`` block or
dropping the last reference releases it. With PyAMG the levels are
``torch`` tensors on the device of the matrix, and their memory returns to
PyTorch's allocator. AmgX keeps most of the device memory of a destroyed
solver in its own pool, which later AmgX setups of the process reuse, until
the process exits. The object cannot be pickled or copied: set up another
one where it is needed.

The standalone ``backend="pyamg"`` / ``backend="amgx"`` solves and the
internal ``pyamg_preconditioner`` / ``amgx_preconditioner`` factories instead
reuse setups through :data:`~torch_sla.SOLVER_CACHE` (a thread-safe LRU cache,
default 8 entries). An entry is reused only when the shape, dtypes, devices,
sparsity pattern, and **all** matrix values match exactly: every lookup
confirms ``val``, ``row``, and ``col`` element-wise with ``torch.equal``
against private detached copies (never retaining autograd graphs; weak
references only choose which candidate in a bucket to compare first), so
ordinary in-place edits, ``.data`` writes or reassignments, and edits through
shared NumPy buffers (``from_numpy``, ``as_tensor``, ``.numpy()``) are all
detected automatically. Use ``SOLVER_CACHE.clear()``,
``SOLVER_CACHE.set_max_size(N)``, and ``SOLVER_CACHE.stats()`` to clear,
resize, or inspect the cache.

PyAMG's setup seeds NumPy's global random state (``seed=0``) and restores
it after, so the same matrix and options give the same hierarchy whatever
the caller's random state; ``seed=None`` draws from the caller's random
sequence instead. AmgX sets up on the GPU of the matrix, one GPU per
process: AmgX 2.5 fails to set up a solver on a second GPU of the same
process, with an illegal memory access from which the process does not
recover. Run one process per GPU.

Systems of PDEs
~~~~~~~~~~~~~~~

For a system with several unknowns per node (linear elasticity, a vector
Laplacian), numbered node by node, ``block_size`` makes smoothed
aggregation aggregate whole nodes, and ``near_null_space`` gives the
vectors that the coarse levels must represent (Vaněk, Mandel and Brezina,
Computing 56, 1996). For elasticity these are the six rigid-body modes,
which scalar AMG does not capture::

    # rigid-body modes of the nodes at coords [N, 3], unknowns u_x, u_y, u_z per node
    x, y, z = (coords - coords.mean(0)).T
    B = torch.zeros(3 * len(coords), 6, dtype=torch.float64)
    B[0::3, 0] = B[1::3, 1] = B[2::3, 2] = 1      # translations
    B[0::3, 3], B[1::3, 3] = -y, x                 # rotations
    B[1::3, 4], B[2::3, 4] = -z, y
    B[0::3, 5], B[2::3, 5] = z, -x
    M = torch_sla.amg(K, block_size=3, near_null_space=B)

Without ``near_null_space`` it is the constant vector of each component.
These options select smoothed aggregation and the PyAMG backend, also for a
CUDA matrix with ``backend="auto"``, and the cycle keeps the properties
above. The ``amgx`` backend raises :class:`NotImplementedError` for them:
torch-amgx uploads every matrix and vector with AmgX block size 1, and
AmgX takes no near-null space. ``benchmarks/solvers/benchmark_systems_amg.py``
compares systems AMG with scalar and component-wise AMG on 3-D elasticity
and on vector Laplacians with coefficient jumps.

.. warning::

   ``block_size`` takes the unknowns numbered node by node (``u_x, u_y,
   u_z`` of node 0, then of node 1, ...). A matrix numbered component by
   component (all ``u_x``, then all ``u_y``, ...) is accepted, but its
   blocks then hold one component of neighbouring nodes and the hierarchy
   is poor (3-D elasticity, ``n = 8`` and 16: 32 and 50 CG iterations,
   against 24 and 26 numbered node by node): permute such a matrix to the
   node-by-node numbering first. On a vector Laplacian in the coupled form
   ``(alpha curl u, curl v) + (alpha div u, div v)`` with a large jump in
   ``alpha`` the iterations still grow with refinement (21 to 126 from
   ``n = 8`` to 48, component-wise AMG 32 to 212): in the high-``alpha``
   cells every harmonic gradient field has small energy, more fields than a
   near-null space of a few vectors represents.

----

Backend status and roadmap
--------------------------

The table below tracks AMG and candidate future backends:

.. list-table::
   :widths: 18 18 28 36
   :header-rows: 1

   * - Backend
     - Status
     - Capability
     - Notes
   * - ``pyamg``
     - **available**
     - CPU AMG setup + cross-device V-cycle
     - Shipping. See above. Standalone solver +
       :func:`torch_sla.amg` for preconditioner re-use
       (:ref:`amg-preconditioner`).
   * - ``amgx``
     - **available**
     - CUDA AMG + Krylov (Nvidia AmgX)
     - Linux + Windows only. NVIDIA GPU required (incl. Blackwell
       ``sm_120`` on cu12.8). Install the prebuilt wheel from
       `torch-amgx Releases <https://github.com/sparsexlab/torch-amgx/releases>`_
       (not PyPI; see :ref:`prebuilt-native-wheels`).
   * - ``petsc``
     - investigating
     - CPU/GPU direct + iterative, distributed (PETSc/hypre BoomerAMG)
     - Linux + macOS easy; Windows via WSL.
