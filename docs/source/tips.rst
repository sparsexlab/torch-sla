Performance Tips
================

Practical guidance for picking a backend, method, and precision once you are
past the :doc:`quick start <introduction>`. The reasoning behind the
direct-vs-iterative trade-off is in :doc:`backends`; the measured numbers are
in :doc:`benchmarks`.

Choosing a backend and method
-----------------------------

- **float64 converges more reliably** with the iterative solvers; float32 can
  stall on ill-conditioned PDE matrices.
- For **SPD matrices**, ``cholesky`` is roughly twice as fast as ``lu`` -- let
  ``matrix_type="auto"`` detect symmetry / positive-definiteness and pick it.
- On **CPU**, ``scipy+lu`` is the default and gives machine precision.
- On **NVIDIA** for problems under ~2M DOF, ``cudss+cholesky`` is the fastest
  direct solver.
- For **larger problems**, ``pytorch+cg`` is the memory-efficient choice and
  the one that reached 169M DOF on a single GPU.
- Beyond a single GPU, :class:`~torch_sla.DSparseTensor` partitions the matrix
  across devices.
- For a **portable GPU direct solve** -- including AMD ROCm, where cuDSS is not
  available -- use ``strumpack`` (multifrontal LU on CPU/CUDA/ROCm).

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
  :class:`~torch_sla.SolverConfig` scope (see the *Configuring solves*
  section of :doc:`introduction`) rather than repeating kwargs.
- An iterative solve refines toward a tolerance, so a good ``x0`` (e.g. the
  previous step's solution in a time loop) cuts the iteration count.

Accuracy vs. speed
------------------

- The iterative default ``atol ~ 1e-6`` is a stopping point, not a ceiling --
  tighten ``atol`` toward ``1e-12`` when you need more digits, at the cost of
  iterations. See :ref:`Direct vs iterative <direct-vs-iterative>`.
- A good preconditioner (``"amg"`` for PDE problems) can cut the iteration
  count 10-100x on ill-conditioned systems.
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
