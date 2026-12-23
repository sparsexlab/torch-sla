Performance Tips
================

Practical guidance for picking a backend, method, and precision once you are
past the :doc:`quick start <introduction>`. The reasoning behind the
direct-vs-iterative trade-off is in :doc:`backends`; the measured numbers are
in :doc:`benchmarks`.

Choosing a backend and method
-----------------------------

``backend="auto"`` already picks a sane default per device; reach for the table
when you want the *fastest* option for a known regime.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Hardware / regime
     - Backend + method
     - Why
   * - CPU, general
     - ``scipy+lu``
     - default; machine precision (~\ :math:`10^{-14}`)
   * - CPU, large / 3-D SPD or HPD
     - ``pardiso``
     - supernodal Cholesky (optional ``mkl``, never picked by ``auto``; see
       :ref:`pardiso-backend`)
   * - NVIDIA, < ~2M DOF
     - ``cudss+cholesky``
     - fastest direct solver
   * - Very large (> 2M DOF), single GPU
     - ``pytorch+cg``
     - :math:`O(n)` memory; reached 169M DOF (:doc:`benchmarks`)
   * - AMD ROCm direct
     - ``strumpack``
     - multifrontal LU where cuDSS is absent
   * - Portable GPU direct (CPU/CUDA/ROCm)
     - ``strumpack``
     - one code path on every device
   * - Multi-GPU / multi-node
     - :class:`~torch_sla.DSparseTensor`
     - row-sharded with halo exchange
   * - SPD matrix (NVIDIA CUDA)
     - ``cudss+cholesky`` (via ``A.solve`` / ``A.factorize`` with
       ``matrix_type="auto"`` or ``"spd"``, or ``method="cholesky"``)
     - ~2x faster than ``lu``; passing ``matrix_type="spd"`` skips detection
       (SciPy always runs ``lu``; on CPU use ``backend="pardiso"`` for
       Cholesky)

.. tip::

   Use **float64** for the iterative solvers --- float32 can stall on
   ill-conditioned PDE matrices.

Choosing a preconditioner
-------------------------

A preconditioner :math:`M \approx A` shrinks the iteration count by clustering
the spectrum of :math:`M^{-1}A`. Pass a bare string, a
:class:`~torch_sla.PreconditionerConfig`, a reusable :func:`torch_sla.amg`
object, or a custom callable ``r -> z`` (:ref:`callable-preconditioner`) to
``preconditioner=`` on :func:`torch_sla.solve` (default ``None``) or
:func:`torch_sla.spsolve` (default ``"jacobi"``):

.. list-table::
   :header-rows: 1
   :widths: 32 24 44

   * - Problem type
     - ``preconditioner``
     - Effect
   * - Elliptic PDE (Poisson, diffusion)
     - ``"amg"``
     - 10--100x fewer iterations on ill-conditioned systems (uses PyAMG when
       installed; see :ref:`amg-preconditioner` for reusable setups)
   * - SPD, moderately conditioned
     - ``"ic0"``
     - incomplete Cholesky; symmetry-preserving, cheap
   * - General ill-conditioned
     - ``"ilu0"`` / ``"ssor"``
     - broad spectral clustering
   * - Mild / unsure
     - ``"jacobi"``
     - diagonal scaling, essentially free (default in :func:`~torch_sla.spsolve`)
   * - Well-conditioned
     - ``"none"`` / ``None``
     - skip the setup cost entirely (default in :func:`~torch_sla.solve`)

Reusing work across solves
--------------------------

- For **repeated solves with the same matrix**, factor once with
  ``A.factorize()`` and reuse the :class:`~torch_sla.SparseFactorization` for
  each right-hand side: it works the same on CPU (SuperLU) and CUDA (cuDSS),
  solves with ``A^H`` too, is differentiable, and ``refactor`` takes new values
  of the same pattern. ``A.lu()`` gives a non-differentiable
  :class:`~torch_sla.LUFactorization` on the CPU (and a ``SparseFactorization``
  on CUDA).
- On CUDA, plain ``A.solve(b, backend="cudss")`` calls already reuse cuDSS's
  analysis and factors through :data:`~torch_sla.CUDSS_CACHE` (see
  :ref:`cudss-plan-cache`): keep the ``row`` / ``col`` tensors of a pattern
  instead of rebuilding them, and give a differentiable LU solve room for two
  plans (``A`` and ``A^H``).
- The **first** cuDSS solve of a new pattern is mostly the reordering, which
  runs on the host: ``CudssOptions(host_nthreads=16, threading_lib=...)`` (the
  threading layer ``libcudss_mtlayer_gomp.so`` next to ``libcudss``) made it
  2.4 to 5.4 times faster (see :ref:`cudss-accuracy`).
- To apply one set of defaults across many solves, wrap them in a
  :class:`~torch_sla.SolverConfig` scope (see *Configuring solves* in
  :doc:`introduction`) rather than repeating kwargs.
- An iterative solve refines toward a tolerance, so a good ``x0`` (e.g. the
  previous step's solution in a time loop) cuts the iteration count.

Accuracy vs. speed
------------------

The PyTorch backend's iterative solvers (CG, BiCGStab, and GMRES; GMRES uses
``<=``) stop as soon as the residual meets

.. math::

   \lVert b - A x_k \rVert_2 \;<\; \max\!\bigl(\mathrm{atol},\;\mathrm{rtol}\,\lVert b \rVert_2\bigr) .

MINRES uses its own backward-error criterion relative to
:math:`\lVert A \rVert \lVert x \rVert`, and LSQR / LSMR use Paige--Saunders
least-squares stopping criteria. The defaults on the PyTorch backend are
``atol=1e-10`` and ``rtol=1e-10``. In :func:`~torch_sla.spsolve_batch_same_layout`
(and :class:`~torch_sla.ParallelBatchSolver`), the default relative tolerance
remains ``rtol=1e-6`` (with ``atol=1e-10``; ``cg`` and ``gmres`` use ``<=``),
so passing a tight ``atol`` alone has no effect whenever
``1e-6 * ||b||_2 > atol`` -- pass ``rtol=1e-10`` (to match single-solve
``spsolve``) or ``rtol=0.0`` (to stop on ``atol`` alone). For distributed solves,
:func:`torch_sla.solve` defaults to ``rtol=1e-6`` (with ``atol=1e-10``),
whereas :meth:`D.solve() <torch_sla.DSparseTensor.solve>` defaults to
``rtol=0.0`` and stops on ``atol=1e-10`` alone unless ``rtol`` is given.
SciPy's Krylov methods (``cg``, ``bicgstab``, ``gmres``, ``lgmres``, ``qmr``)
use SciPy's default relative tolerance (``1e-5``) or ``atol``; SciPy
``minres`` passes ``atol`` (default ``1e-10``) as its relative tolerance
``rtol``. The tolerance is a *stopping point, not a ceiling* --- tighten
``atol`` and ``rtol`` toward ``1e-12`` for more digits, at the cost of
iterations. Direct solvers ignore tolerance and return machine precision
(~\ :math:`10^{-14}`); see :ref:`Direct vs iterative <direct-vs-iterative>`.

- A **direct** solve is not always accurate to machine precision: cuDSS's
  factors of a few ill-behaved systems give relative residuals of 1e-10 or
  worse, and the same factors give a slightly different residual at every
  solve. One step of iterative refinement,
  ``cudss_options=CudssOptions(ir_n_steps=1)``, removed that on every system
  measured (down to about 1e-14) for about 8 % more time per factorize +
  solve; use it when you need machine-precision residuals (see
  :ref:`cudss-accuracy`).
- To be told -- or protected -- when a solve is inaccurate, pass
  ``check_residual=tol``: a failed check raises
  :class:`~torch_sla.SolveAccuracyError`, warns (``on_failure="warn"``) or, on
  cuDSS, solves the system again with SciPy's SuperLU
  (``on_failure="fallback"``). The check costs one sparse product per solve.

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 32 34 34

   * - Symptom
     - Likely cause
     - Fix
   * - Iterative solve stalls / will not converge
     - float32 on an ill-conditioned PDE
     - switch to ``float64``
   * - Iterative solution has too few correct digits
     - ``atol`` / ``rtol`` too loose
     - tighten ``atol`` / ``rtol`` toward ``1e-12``
   * - Convergence is slow (many iterations)
     - no preconditioner
     - add ``preconditioner="amg"`` (PDE) or ``"ilu0"``
   * - Direct solve runs out of memory
     - :math:`O(n^{1.5})` LU fill-in
     - use ``pytorch+cg`` (iterative, :math:`O(n)` memory)
   * - cuDSS residual worse than expected
     - ill-behaved factorization without refinement
     - pass ``cudss_options=CudssOptions(ir_n_steps=1)`` and/or
       ``check_residual=tol, on_failure="fallback"``
   * - ``cudss`` unavailable on AMD
     - cuDSS is NVIDIA-only
     - use ``strumpack`` for a GPU-direct solve on ROCm
