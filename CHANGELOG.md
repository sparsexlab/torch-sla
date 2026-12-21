# Changelog

All notable changes to this project are documented in this file. Format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **Bisection line search for the Newton solvers**, the method of PETSc's
  `SNESLINESEARCHBISECTION`: `line_search="bisection"` in `vi_solve`,
  `nonlinear_solve`, `SparseTensor.nonlinear_solve` and the distributed
  `DSparseTensor.nonlinear_solve`. For a residual that is the gradient of an
  energy it bisects on the directional derivative `F(u + lambda d) . d` for
  `lambda` in `[0, 1]` and takes the full step if the derivative does not change
  sign, so it does not need the residual norm to decrease (non-convex energies
  such as phase-field fracture). In `vi_solve` the derivative is taken over the
  inactive set of the projected trial point, as PETSc's
  `SNESVIComputeInactiveSetFtY`. `line_search_kwargs` sets `rtol` (default
  `1e-8`), `atol` (`1e-6`) and `max_iter` (`20`). `line_search=True` and
  `"backtracking"` are the existing Armijo backtracking; the defaults are
  unchanged. A non-finite directional derivative stops the iteration (a
  `RuntimeError` in `vi_solve`, a warning and the last iterate elsewhere).
- `vi_solve`'s info dict has `line_search_max_iter_hits`, the number of Newton
  iterations whose bisection ran out of `max_iter`.
- **A preconditioner given as a callable** `r -> z` in `solve` and `spsolve`
  (an AMG cycle, an auxiliary-space preconditioner, ...) for the PyTorch
  backend's `"cg"` and `"minres"` (a symmetric / Hermitian positive definite
  map; the symmetry is not checked) and `"bicgstab"` and `"gmres"` (any
  nonsingular map, applied as a right preconditioner); `backend="auto"` then
  means the PyTorch backend. The map is applied to one `[n]` vector at a time
  without a graph (it is not differentiated through), and the adjoint solve of
  the backward pass uses the same map (BiCGStab and GMRES apply it as it is,
  not its adjoint: the same gradients if the adjoint solve converges, which can
  take longer or stall, see `SolveInfo.adjoint_converged`). Another backend or
  method raises `ValueError`.
- **Iteration counts from the loop**: `SolveInfo.iter_count` (always `0`
  before) and `converged` are those of the loops of the PyTorch backend's
  methods, of PyAMG and of SciPy's Krylov methods. PyAMG's `converged`, forward
  and adjoint, also needs the solution to meet the tolerance with the given
  matrix (`||b - A x|| < atol ||b||` for every right-hand side; one more sparse
  product per solve), and warns when it does not although the cycles stopped
  as converged: the cycles measure the residual with the matrix of the cached
  multigrid hierarchy, which can belong to another matrix with the same
  sampled values. New `SolveInfo` fields:
  `breakdown` (why an iteration stopped early) and `adjoint_iter_count`,
  `adjoint_converged`, `adjoint_breakdown`, filled in by the backward pass. The
  `info` dict of `spsolve` gets the same keys.
- `spsolve` takes `rtol` and `x0` (the PyTorch backend's iterative methods).
- `adjoint_rtol` in `solve`, `spsolve` and `SolverConfig`: the relative
  tolerance of the PyTorch backend's adjoint solve, instead of
  `max(atol, rtol)` relative to `||dL/dx||` (the default, unchanged). The
  absolute `atol` of the forward solve has the units of `b`; with
  `||b|| = 1e8`, `atol = 1e-4` and `rtol = 1e-12` the default stopped the
  adjoint CG after 19 iterations and the gradients were 8e-5 off, with
  `adjoint_rtol=1e-12` after 39 and 3e-13.
- `SolveInfo.residual_norms`: the residual norms of the iterations of the
  PyTorch backend's CG (one right-hand side).

### Changed

- `line_search` of the Newton solvers is validated: anything but a `bool`,
  `"backtracking"` or `"bisection"` raises `ValueError` (integers such as `1`
  used to be taken as truthy).
- `solve(..., rtol=...)` and `SolverConfig(rtol=...)` are used by the PyTorch
  backend (they were replaced by `1e-10`, which stays the default), and
  `solve(..., x0=...)` by its iterative methods (it was ignored; it must have
  the shape of `b`).
- The PyTorch backend's iterations stop instead of returning NaN: PCG stops
  before a step that would divide by zero or by a non-finite number (`p^H A p`,
  `r^H z`) or once the residual is not finite, BiCGStab, GMRES (at the first
  vector `A M v` that is not finite) and MINRES likewise, with the last
  iterate, a warning and `SolveInfo.breakdown`. A callable preconditioner of CG
  must keep `r^H z > 0` and `p^H A p > 0` (a map or a matrix that is not
  positive definite stops it). MINRES stops when `r^H z = 0` for `r != 0` (it
  reported convergence, at `x = 0` when it was the first residual) and warns
  when it stops on its estimate of `cond(A)` (it stopped without a warning).
  `b = 0` gives `x = 0` without iterating, whatever `x0` (PCG returned NaN for
  `atol=0`; BiCGStab warned twice). BiCGStab returns an initial iterate whose
  residual is below the tolerance as it is (it took a step, or reported a
  breakdown for a zero residual), and PCG counts an exact solve on its last
  step as converged when `atol = rtol = 0`.
- `solve` and `spsolve` raise `ValueError` for a batched `SparseTensor` (more
  than one matrix), pointing to `SparseTensor.solve`; it was an
  `AssertionError` on the dimension of the values.
- `SolveInfo.converged` of SciPy's Krylov methods is their own verdict (they
  stop at SciPy's default relative tolerance, `1e-5`); it compared the final
  residual with `1e-6 * ||b||` and could report a converged solve as not
  converged.
- An adjoint solve that does not converge warns as such ("the adjoint solve of
  the backward pass ... did not converge"), on the PyTorch backend, PyAMG
  (which did not warn at all) and SciPy's Krylov methods; PyAMG warns as well
  when its forward solve does not converge.

### Fixed

- **Second derivatives** (the gradients differentiated again,
  `create_graph=True`). The backward pass of the PyTorch backend and of PyAMG
  solves the adjoint system with its own differentiable solve, so the second
  derivatives come from the adjoint method as well and are right for every
  method and preconditioner. The PyTorch backend's were taken through the
  iterations: right for BiCGStab and MINRES, an internal `RuntimeError` for CG
  (and for GMRES with respect to the matrix values); PyAMG's left out the terms
  through the matrix values (30-60 % off). At a stationary point of the loss
  (`dL/dx = 0`, as at the minimum of a least-squares loss) they were zero and
  the third derivatives NaN, and so were those through a zero column of an
  `[n, K]` right-hand side: the unit-norm scaling of the adjoint's right-hand
  side (0.3.3) was differentiated with it. The scale is now a constant; first
  derivatives are unchanged. The SciPy backend, whose adjoint
  solve runs outside the graph, raises `RuntimeError` instead of second
  derivatives without the terms through that solve (50-100 % off). The other
  backends (cuDSS, AmgX, STRUMPACK) do not support second derivatives yet.
- `spsolve(..., backend="pyamg")` with a `[n, K]` right-hand side (it raised).
- The PyTorch backend no longer warns that float64 is recommended for a
  complex128 matrix.
- The documented preconditioned solve in the operations guide
  (`SparseTensor.solve` has no `preconditioner`; `torch_sla.solve` does).

## [0.4.2] - 2026-12-02

cuDSS solves stop redoing work they have already done. The symbolic analysis is
85 to 95 % of a cuDSS solve of 0.4.1; a repeated solve now costs only the
triangular solves, and new values of a known pattern only the numeric
factorization. Measured on a GH200 for a 3-D Laplacian with 1 M unknowns
(Cholesky, `benchmarks/solvers/benchmark_cudss_factor_reuse.py`):
`A.solve(b, backend="cudss")` took 7.07 s in 0.4.1 at every call; now the same
matrix again takes 12 ms, new values of its pattern 0.45 s, and a forward +
backward pass 21 ms instead of 14.1 s (100 k unknowns: 525 ms against 2.9 ms,
27 ms and 5.3 ms).

### Added

- **`SparseTensor.factorize()` returns a `SparseFactorization`**: factors kept
  by the caller, cuDSS's on the GPU for a CUDA matrix and SciPy's SuperLU for a
  CPU matrix, with the same interface on both. `fac.solve(b)` takes `[N]`,
  `[N, K]` or (`batched=True`) `[..., N]` right-hand sides, real or complex
  whatever the matrix; `adjoint=True` solves with `A^H`; `fac.refactor(values)`
  factorises new values of the same pattern without a new analysis. `solve` is
  differentiable with respect to `b` and to the matrix values at no extra solve
  (one solve with `A^{-H}` and the same factors gives both), second derivatives
  included. Release the factors with `fac.free()` or `with A.factorize() as fac:`.
  `A.lu()` on CUDA now returns `A.factorize(matrix_type="general")` instead of
  raising `NotImplementedError`; on the CPU it still returns a `LUFactorization`.
- **`torch_sla.CUDSS_CACHE`**: the cuDSS plans (analysis + factors) of recently
  used sparsity patterns, behind every cuDSS solve, with `stats()`, `clear()`,
  `set_limits(max_plans=..., max_bytes=...)` (`max_bytes="auto"` for 25 % of
  each GPU, the default) and `enabled`. Patterns are compared exactly (the same
  index tensors, or equal copies), never by a hash.
- **`torch_sla.CudssError` and `torch_sla.CudssFactorizationError`** for a
  cuDSS phase that fails and for a factorization cuDSS reports as failed.
- **`torch_sla.CudssOptions`**: named cuDSS settings -- `ir_n_steps` (iterative
  refinement), `pivot_type`, `pivot_threshold`, `pivot_epsilon`,
  `pivot_epsilon_alg`, `matching`, `reordering`, `host_nthreads` with
  `threading_lib` (cuDSS's threading layer, default `$CUDSS_THREADING_LIB`) and
  raw `extra` settings -- validated without the binding and hashable. `solve`,
  `solve_batch`, `spsolve`, the `spsolve_batch_*` functions, `torch_sla.solve`
  and `SolverConfig` take them as `cudss_options=`, `factorize` as `options=`;
  they apply to the forward and the adjoint solve and are part of the cache key.
  One refinement step (`CudssOptions(ir_n_steps=1)`) brought the worst relative
  residuals of 1344 complex symmetric Maxwell systems from about 1e-10 to 4e-14
  for 8 % more time per factorize + solve, and those of a symmetric indefinite
  saddle-point system from 5e-8 to 5e-16 (a solve with kept factors then takes
  1.5 to 1.9 times as long; `benchmarks/solvers/benchmark_cudss_accuracy.py`);
  16 host threads made the reordering 2.4 to 5.4 times faster.
- **An opt-in residual check**: `check_residual=tol` on `solve`, `solve_batch`,
  `spsolve`, `torch_sla.solve`, `SolverConfig` and `SparseFactorization.solve`
  checks `||b_j - A x_j||_inf / ||b_j||_inf <= tol` for every right-hand side
  after the solve (one sparse product, no graph, every backend), and
  `on_failure` says what a failed check does: `"raise"` (default,
  `SolveAccuracyError`), `"warn"` (`SolveAccuracyWarning`) or `"fallback"`.
- **An explicit fallback from cuDSS to SciPy**: with `on_failure="fallback"` a
  cuDSS solve that fails its check, or raises a `CudssError`, is solved again by
  SciPy's SuperLU on the CPU, with a `SolverFallbackWarning`, a count in
  `CUDSS_CACHE.stats()["fallbacks"]` (`SparseFactorization.info()["fallbacks"]`
  for a factorization), a check of its own and gradients from SciPy.
  `spsolve(..., info={})` and `torch_sla.solve(..., return_info=True)` (`SolveInfo`)
  report the backend and method that produced the result, `fallback`,
  `relative_residual` and cuDSS's `npivots`. With none of these set, a cuDSS
  solve makes exactly the binding calls it made before.
- **`matrix_type` on `SparseTensor.solve` and `solve_batch`.** The caller can
  say what the matrix is (`"general"`, `"symmetric"`, `"spd"`, `"hermitian"`,
  `"hpd"`); the matrix is then not inspected, and the type is trusted as a
  named method is. It steers the automatic choice of the method: `"spd"` gives
  Cholesky on cuDSS and CG on the PyTorch backend, `"symmetric"` gives LDL^T on
  cuDSS. For complex values, `"hermitian"` and `"hpd"` make cuDSS factorise
  with its Hermitian types (LDL^H, Cholesky) when the method is chosen
  automatically; LDL^H was out of reach of `solve` before (a complex
  `method="cholesky"` is the Hermitian Cholesky since the fix below). On any
  other backend, or with a named method, they mean `"general"`. `"spd"` with
  complex values raises `ValueError` (the type is `"hpd"`), and so does a name
  not in the list; `"auto"` is the same as leaving it out. `solve_batch`
  decides from the dtype of its `values`. `verbose=True` prints the type given.

### Changed

- **cuDSS solves reuse the analysis and the factors.** `solve`, `solve_batch`,
  `spsolve`, `spsolve_batch_same_layout`, the cuDSS backward passes and the CUDA
  determinant gradient take their cuDSS state from `CUDSS_CACHE`: the same
  matrix again runs only the solve phase, new values of the pattern the numeric
  factorization and the solve, and a same-layout batch analyses its pattern once.
- **The backward pass reuses the factors of the forward pass.** For Cholesky,
  LDLᴴ and real LDLᵀ the adjoint system is solved with the forward factors, for
  complex symmetric matrices with the same factors on a conjugated right-hand
  side. A general (LU) matrix needs factors of `A^H`, which cuDSS cannot derive
  from those of `A`: they are a second plan in the cache, analysed once per pattern.
- **Memory.** The cache keeps cuDSS's factors on the GPU between solves: at most
  8 plans and 25 % of each GPU's memory by default, least recently used plans
  first out; a plan larger than the budget is used once and freed. A 3-D
  Laplacian needs 0.03 GiB at 10 k unknowns, 0.36 GiB at 100 k and 7.9 GiB at
  1 M (Cholesky; 12.3 GiB for LU). A differentiable LU solve keeps two plans
  (`A` and `A^H`). `torch_sla.CUDSS_CACHE.enabled = False`, or
  `TORCH_SLA_CUDSS_CACHE=0` in the environment, keeps nothing (the behaviour of
  0.4.1); `CUDSS_CACHE.clear()` frees the memory at once.
- **A factorization cuDSS reports as failed now raises**
  `CudssFactorizationError` instead of returning NaN. A Cholesky factorization
  (`method="cholesky"`, matrix type `spd` / `hpd`) of a matrix that is not
  positive definite ends with cuDSS's `INFO = 1`, which nobody read, and the
  solution was NaN. A cuDSS phase that raises is reported as `CudssError` naming
  the phase; an out-of-memory error keeps its type (the cache first frees its
  idle plans and retries once).
- `spsolve_batch_same_layout(..., method="cudss_*")` checks for CUDA tensors and
  for cuDSS like `spsolve(..., backend="cudss")` does.
- `torch_sla.solve(..., return_info=True)` reports in `SolveInfo.backend` and
  `SolveInfo.method` the backend and method that produced the result (after
  `"auto"` was resolved, and `"scipy"` / `"lu"` after a fallback), as its
  docstring said, instead of the requested ones.
- **Symmetry and definiteness are inspected only when the result is used.**
  `SparseTensor.solve` and `solve_batch` ran `is_symmetric()` and
  `is_positive_definite()` on every call, although only the automatic choice of
  the method (and the `verbose` line) reads them. On a GH200 the two checks
  cost 0.85 ms per call on a fresh `SparseTensor` at 10 648 unknowns and
  0.97 ms at 97 336 (7-point Laplacian, median of repeated calls; a first call
  after allocation took 1.6 to 1.9 ms, and up to 6.8 ms with 11 M non-zeros),
  a third of the numeric factorisation + solve of the 10 k system once cuDSS's
  symbolic analysis is reused. They now run only when the method is chosen
  automatically (`method="auto"`, or a bare backend name such as
  `method="cudss"`) or for `verbose=True`, and never when `matrix_type` is
  given. A named method (`"lu"`, `"cg"`, `"cudss_lu"`, ...) skips them, and
  `is_positive_definite()` runs only for a symmetric matrix with real values,
  the only case where its answer can change the method. Solutions and
  gradients are unchanged.
- **The symmetry test keeps the pairing of a pattern.** Pairing every entry with
  its transposed entry (two sorts over the non-zeros) depends on the pattern
  only; it is now kept for the `row` / `col` tensors of up to 8 recent patterns
  (at most 256 MiB of sort orders, freed with the index tensors), so that a
  fresh `SparseTensor` built on the same index tensors only compares its values:
  `is_symmetric()` takes 0.19 ms instead of 0.47 ms at 10 648 unknowns and
  0.20 ms instead of 0.59 ms at 97 336 (a call that misses the cache costs
  0.04 to 0.05 ms more than before).
  Entries are found by object identity and version counter: in-place changes
  are seen, a change through `.data` is not (`is_symmetric(force_recompute=True)`
  recomputes). Answers are unchanged.
- **`spsolve` honours `matrix_type="hermitian"` / `"hpd"` for complex values on
  cuDSS** when the method is chosen automatically: it factorises with that type
  instead of the LU that `is_symmetric` / `is_spd` led to while the type was
  ignored. This reaches `torch_sla.solve(..., matrix_type=...)` and
  `SolverConfig(matrix_type=...)` too. `spsolve`'s and `torch_sla.solve`'s
  `matrix_type` now default to `None` (not given; `"general"` as before), and
  the verbose line prints a type only when one was given. The verbose line,
  `info["method"]` and `SolveInfo.method` name the factorisation of such a
  solve: `"ldlh"` or `"cholesky"`.

### Fixed

- **Complex values with `method="cholesky"` were solved wrongly without an
  error.** torch-sla 0.4.1 passed `method="cholesky"`, `cudss_cholesky` and
  `matrix_type="spd"` on to cuDSS as the type SPD also for complex values, and
  cuDSS 0.8 then solves another matrix: on a complex Hermitian positive definite
  matrix the relative error was 0.06 to 0.15, against 1.5e-15 for the same
  matrix as HPD (measured on a GH200). A complex Cholesky factorization now
  means the Hermitian one (`hpd`, `A = L L^H`); a complex matrix that is not
  Hermitian positive definite raises `CudssFactorizationError`.
  `SparseTensor.factorize(matrix_type="spd")` still refuses complex values (use
  `"hpd"`).
- **A right-hand side with the lazy conjugate bit was solved unconjugated by
  cuDSS.** `contiguous()` keeps the bit, and the data pointer addresses the
  unconjugated values: `A.solve(b.conj(), backend="cudss", method="lu")` with a
  complex `[n]` right-hand side returned a solution with relative error 1.15
  against `A^{-1} conj(b)` (4e-16 with `b.conj_physical()`); matrix right-hand
  sides and the SciPy backend were right. Values and right-hand sides are now
  made physical before cuDSS reads them.
- **Wrong gradients of `spsolve_batch_same_layout(..., method="cudss_ldlt")` for
  complex symmetric matrices.** The backward pass reused `A` as its adjoint, the
  defect 0.4.1 fixed for `spsolve`; it now solves with `A^H`.
- **Indices out of range reached cuDSS unchecked.** `torch.sparse_coo_tensor`
  does not check them by default, and the CSR arrays built from them were
  inconsistent (on CUDA a row index `n` put every entry into row 0, a row index
  `-1` produced the column index `-1`). A COO entry outside `[0, n)` now raises
  `ValueError` before cuDSS is called.
- **Symmetry test with int32 indices from 46 341 unknowns on.** The keys
  `row * N + col` were computed in the dtype of the indices. With int32
  indices they overflowed from `N = 46 341` on, and from `N = 65 537` on two
  positions could share a key, so that entries were paired with the wrong
  partners and a symmetric matrix could be reported unsymmetric. The keys are
  now int64.
- **`solve_batch` with two or more batch dimensions.** For `values` of shape
  `[B1, B2, nnz]` it raised `IndexError` whatever the method: the detection,
  which ran at every call, read `values[0]`, itself a batch of matrices. The
  detection now reads the first matrix of the batch (and a named method skips
  it).

## [0.4.1] - 2026-11-30

Patch release. Every entry is a fix, and three of them silently produced wrong
numbers rather than failing: gradients of `eigsh` and of cuDSS solves with
complex matrices, and solves of complex symmetric matrices on CUDA.

### Fixed

- **Wrong `eigsh` gradients for complex Hermitian matrices.** The eigenvalues
  were right, but the gradient with respect to the matrix values was the
  complex conjugate of the one PyTorch's convention asks for, so derivatives
  with respect to imaginary off-diagonal couplings had the wrong sign. The
  backward pass now returns `v[row] * conj(v[col])`. Real symmetric matrices
  are unaffected, and eigenvector differentiation is unchanged
  ([#68](https://github.com/sparsexlab/torch-sla/issues/68)).
- **cuDSS did not run with nvmath-python 1.0.** `nvmath.bindings.cudss.matrix_create_csr`
  gained an `offset_type` argument; the backend passed the earlier twelve
  arguments and every solve on CUDA, the default one included, raised
  `TypeError: matrix_create_csr() takes exactly 13 positional arguments (12 given)`.
  The backend now calls the binding in the form it accepts (both the earlier
  and the new one).
- **Wrong gradients through cuDSS for complex symmetric matrices.** The adjoint
  system is `A^H`; for matrices typed `symmetric` (and for `method="ldlt"`) the
  backward pass reused `A`, which is `A^H` only for real or Hermitian matrices.
  A complex symmetric matrix that is not Hermitian (a time-harmonic wave
  operator with absorbing terms, for instance) got a gradient that did not
  match finite differences or the SciPy backend. The adjoint now uses the
  conjugated values. Real matrices are unaffected.
- **Complex symmetric matrices were solved as if positive definite.** `solve`
  and `solve_batch` derived "SPD" from `A == A^T` and a Gershgorin test on the
  real part of the diagonal. A complex symmetric, diagonally dominant matrix
  passed both, was sent to Cholesky on cuDSS, which factorises it as a
  Hermitian matrix, and the solution of another system came back without an
  error. Complex matrices no longer take the SPD shortcut: symmetric ones use
  `LDL^T`, the others `LU`. (A complex-typed matrix with real entries that is
  positive definite now also uses `LDL^T`; the result is the same.)

## [0.4.0] - 2026-10-19

Minor release: one new solver, no changes to existing behaviour.

### Added

- **`vi_solve`: bound-constrained nonlinear solve (variational inequality).**
  It finds `lower <= u <= upper` where every component either solves
  `F_i(u) = 0` or rests on a bound that `F` pushes against. For `F = ∇E` these
  are the KKT conditions of minimizing `E` under the bounds: obstacle and contact
  problems, damage and phase-field fracture with irreversibility.
  - The method is reduced-space active-set Newton, as in PETSc's
    `SNESVINEWTONRSLS`. Components with `lower == upper` stay fixed, which
    imposes Dirichlet values.
  - The Jacobian comes from `jacobian_fn` as a `SparseTensor`, a COO tuple or a
    torch sparse COO tensor. Without it the solve is matrix-free: autograd JVPs
    with GMRES or CG.
  - The reduced system keeps one sparsity pattern, so direct solvers can reuse
    their analysis. `linear_solver` also accepts a callable.
  - Gradients with respect to the parameters and both bounds come from implicit
    differentiation (`VISolveAdjoint`).

## [0.3.3] - 2026-09-16

Patch release. Every entry is a fix, and three of them silently produced wrong
numbers rather than failing -- see the adjoint and cuDSS items in particular.

### Fixed

- **Three AmgX tests had never run, and two of them were wrong.** They
  require CUDA plus `torch-amgx`, and CI is CPU-only, so nothing had ever
  executed them. Once AmgX was installed:

  - `test_amgx_solve_through_solve_api` and
    `test_solve_api_threads_preconditioner_through` called `solve()` with
    `spsolve()`'s signature — five positional arguments where `solve(A, b, *,
    ...)` takes two, and `tol=` where the parameter is `atol`. Both now pass
    the matrix as a `(val, row, col, shape)` tuple.
  - `test_amgx_solve_with_alternative_preconditioner[chebyshev]` stalled at
    rel-err 1.1e-01. Not a solver bug: `"chebyshev"` maps to AmgX's
    `CHEBYSHEV_POLY`, a multigrid *smoother* that estimates only an upper
    bound on the spectrum (a Gershgorin row sum) and applies a fixed damping
    schedule, so the operator is not SPD and PCG's recurrence does not hold —
    PCG exhausted all 2000 iterations without converging. The same
    preconditioner converges in **4** FGMRES iterations (8.8e-10) or 97
    PBiCGStab ones (1.8e-07). The test now parametrizes
    `(preconditioner, method)` pairs and drives Chebyshev with FGMRES, and
    `amgx_solve`'s docstring documents that Chebyshev must not be paired with
    `cg`/`pcg` — it does not error, it silently returns a stalled answer.

- **The `DSparseTensor` persistence tests failed instead of skipping when
  `safetensors` was missing.** `torch_sla/io.py` guards the optional import
  (`SAFETENSORS_AVAILABLE`) and only raises at call time, but
  `tests/distributed/test_dsparse_io_multiprocess.py` and
  `test_dsparse_io_single_process.py` had no `pytest.importorskip`, so a
  machine without `safetensors` saw 9 hard failures (the multiprocess ones
  surfacing indirectly as `Expected 2 results, got 0` when the child died).
  Both files now skip with a reason, matching the air-gapped-CI convention the
  rest of the suite follows.

- **Adjoint solves silently returned zero (or partially converged)
  gradients as an optimisation converged.** The backward pass solves
  `Aᴴ λ = ∂L/∂x`, which is linear in its right-hand side, but every
  iterative backend stops on `max(atol, rtol·‖b‖)` (AmgX: an absolute
  `tolerance` with `convergence=ABSOLUTE`). That absolute floor does not
  scale, and the adjoint's right-hand side *is* the gradient: as training
  converges `‖∂L/∂x‖` shrinks past the floor, the solver's first residual
  check passes before it does any work, and it returns its zero initial
  guess. The gradient became identically zero -- finite, correctly shaped
  and wrong -- exactly when the optimisation was going well, and was
  already wrong by ~6e-4 relative a decade above the cliff. Measured on
  2-D Poisson against an exact adjoint, scaling `∂L/∂x` by `c`:

  | backend+method | c=1e+00 | c=1e-04 | c=1e-08 | c=1e-12 |
  |---|---|---|---|---|
  | `scipy+lu`, `cudss`, `pyamg` | ~1e-15 | ~1e-15 | ~1e-15 | ~1e-15 |
  | `scipy+cg` | 1.2e-05 | 1.2e-05 | **6.1e-04** | **1.0e+00** |
  | `pytorch+cg` (CPU and CUDA) | 5.8e-11 | 2.4e-08 | **6.1e-04** | **1.0e+00** |
  | `amgx+pcg` | 1.9e-12 | 4.4e-08 | **1.2e-03** | **1.0e+00** |

  Direct backends and PyAMG's fixed-cycle AMG were unaffected; everything
  that iterates to a tolerance was not. The floor is the right convention
  for the *forward* solve, where `b` is data and `atol` is the accuracy the
  caller asked for -- it is wrong for the adjoint, whose right-hand side has
  no meaningful absolute scale. Every adjoint now solves on a unit-norm
  right-hand side and undoes the scaling (`linear_solve._adjoint_solve`),
  which is exact and restores the scale invariance the adjoint method
  requires. Applied to all nine `autograd.Function`s in `linear_solve.py`,
  to `batch_solve.py` (both the batched-CG fast path and the per-system
  loop), to the nonlinear implicit-differentiation adjoints in
  `sparse_tensor/autograd.py` and `nonlinear_solve.py`. Guarded by
  `tests/solvers/test_adjoint_scale_invariance.py`, which asserts
  `grad(c·g) == c·grad(g)` across every available backend.

- **`show_backends()` / `get_available_backends()` now report every
  backend.** They previously probed only `scipy`, `pytorch`, `cudss`,
  `strumpack` and silently omitted `pyamg` and `amgx`, so an installed
  PyAMG never showed up. Both functions now derive from a single source
  of truth covering all six registered backends. Added a
  `tests/backends/test_backend_registry.py` guard so any future backend
  added to `BACKEND_METHODS` but forgotten in the discovery helpers fails
  CI.
- **cuDSS complex gradients were wrong.** The cuDSS adjoint (LU / Cholesky
  / LDLT and the batched path) omitted the conjugation that every other
  backend applies, so gradients for `complex128` matrices were fully wrong
  (relative error ≈ 1.0). Now solves `Aᴴ` and multiplies by `conj(u)` like
  scipy/pytorch/strumpack; real dtypes are unaffected (`.conj()` is a
  no-op). Verified against the scipy reference to machine precision.
- **`SolverConfig.spd().cpu().direct()` (and `auto()` for SPD-on-CPU) no
  longer crashes.** It resolved to `scipy + cholesky`, but SciPy has no
  Cholesky method, so the recommended auto path raised `ValueError` for the
  most common (SPD) case. It now resolves to `scipy + lu` (SuperLU).
- **`scipy` `minres` crashed on SciPy ≥ 1.14** (`TypeError: unexpected
  keyword 'tol'`). Switched to the `rtol` kwarg.
- **`mean()` over a single sparse axis** divided every slice by the *total*
  nnz instead of that slice's own nnz count, yielding meaningless values.
  It now divides per row/column by that slice's nnz (empty slices → 0).
- **`sum()` / `mean()` with `keepdim=True` over a sparse axis** dropped the
  reduced axis instead of keeping it as size 1; the reduced sparse axis is
  now re-inserted.
- **`SparseTensor.detach()` / `clone()` / `contiguous()` / `requires_grad`
  / `grad`** and the element-wise math ops (`sin`, `cos`, `tanh`,
  `sigmoid`, `relu`, `clamp`, `sign`, `floor`, `ceil`, `round`,
  `reciprocal`, `pow`, `log2`, `log10`, `logical_*`, `isnan/isinf/isfinite`)
  were defined in `ops.py` but never bound to the class, so they raised
  `AttributeError`. They are now wired through.
- **`SparseSolveFunction`** raised `NameError` because `scipy_solve` was
  referenced but never imported.
- **Version string mismatch**: `torch_sla.__version__` reported `0.3.1`
  while the package metadata was `0.3.2`; synced to `0.3.2`.
- Added the missing **`[pyamg]`** install extra (the docs already referenced
  `pip install torch-sla[pyamg]`) and corrected the **`[all]`** extra to the
  PyPI-installable backend set (`cudss` + `pyamg`), excluding the native
  `amgx` / `strumpack` release wheels as documented.

### Known issues (reported, not yet fixed)

- Matrix-free `nonlinear_solve` (no explicit `jacobian_fn`) ignores
  `linear_method` and its JVP uses a VJP (`Jᵀv`), so gradients are wrong for
  non-symmetric Jacobians. Needs a forward-mode JVP + method-aware
  (BiCGSTAB/GMRES) Krylov solver.
- Distributed polynomial/Neumann preconditioner estimates `τ` from the
  owned-by-owned block only (drops halo columns) and densifies it.
- `eigsh` `which="LM"/"SM"` is treated as largest/smallest *algebraic*
  rather than *magnitude* for indefinite matrices.

## [0.3.2] - 2026-06-26

No section was written at the time; reconstructed from
[#59](https://github.com/sparsexlab/torch-sla/pull/59) and the commit range.
The release cut PyPI so it would carry the accumulated `dev` work plus the
documentation overhaul, and so Read the Docs' `stable` built from a commit
containing `.readthedocs.yaml`.

### Added

- **STRUMPACK backend** -- portable multifrontal sparse direct solve on
  CPU / CUDA / **ROCm**, real and complex, with an `Aᴴ` adjoint. This is the
  GPU direct path on AMD, where cuDSS (NVIDIA-only) is unavailable.
- **GMRES and MINRES** in the pytorch-native backend (restarted
  right-preconditioned GMRES; Paige-Saunders MINRES with scipy-style stopping).
- **LSQR and LSMR** least-squares solvers, device-agnostic.
- **Differentiable nonlinear solve** -- Newton with implicit-function-theorem
  gradients, validated against the analytical 1-D Bratu solution and
  `scipy.optimize.root`.
- **ILU(0) and additive-Schwarz preconditioners** in the pytorch backend.
- **Genuinely batched CG** for matrices sharing a sparsity pattern.
- **`torch_sla.datasets`** -- one package for public and built-in problems.
- Distributed sugar on `DSparseTensor`: `solve` / `nonlinear_solve` /
  `connected_components` / `lsqr` / `lsmr`.

### Changed

- **Removed the `eigen` and `cupy` backends**; their capabilities are covered
  by `scipy` + `pytorch` + `cudss`.
- `connected_components` reimplemented as FastSV -- O(log N) rounds, no
  diameter upturn, stays on device.
- Vectorised stencil assembly in `datasets` (no per-node Python loops).
- Operation-centric documentation restructure, full Chinese translation, Read
  the Docs config, and per-op scaling benchmarks across CPU / CUDA / ROCm.

## [0.3.1] - 2026-06-17

Patch release — `eigsh` correctness + perf fixes on top of v0.3.0.

### Fixed

- **eigsh convergence criterion** now measures the true Ritz residual
  `‖A x_i - λ_i x_i‖ < tol·|λ_i|` instead of the eigvals-diff heuristic
  `|λᵢⁿ⁺¹ - λᵢⁿ| < tol·|λᵢ|`. On clustered or near-degenerate spectra
  the old test fired early; eigenpairs returned with Ritz residual
  `1e-5..1e-3` for `tol=1e-8`. Found via @TrinitroCat's draft in #32 (#45).

### Changed

- **eigsh reorthogonalisation** switched from a Python-loop CGS2 to a
  single `torch.linalg.qr` call (LAPACK `GEQRF` on CPU, cuSOLVER on
  CUDA). Same orthonormality (~1e-16 machine ε), 3-10× faster on CPU
  at typical block sizes, and end-to-end **2-3.5× faster than
  `torch.lobpcg`** on CUDA at correct precision. PR #43's "batched
  CGS2 is GPU-friendlier" hypothesis was right in theory but the
  Python loop wasn't batched (#45).
- **`load_dsparse`** gained a `target_world_size` kwarg. When set to
  `1` (or when no live process group is detected) the loader reads
  every shard on disk and stitches them into one `mesh=None` trivial
  `DSparseTensor` — useful for single-node debugging / inspection of
  a sharded archive. `stored_N != target_N != 1` raises a clear
  `NotImplementedError` with a workaround hint (in-place repartition
  deferred to 0.4) (#45).

### Notes

- `eigsh` now emits a `RuntimeWarning` on MPS device — PyTorch's MPS
  backend forces float32 (caps Ritz residual at `~1e-4..1e-3` on
  PDE-like operators) and is missing native `linalg.eigh` /
  efficient tall-skinny `linalg.qr` kernels. The code falls back to
  CPU round-trips for both, but most of the LOBPCG work then runs
  on CPU anyway. Filed upstream:
  [pytorch/pytorch#187567](https://github.com/pytorch/pytorch/issues/187567).
- Bench / fix-verification scripts moved out of `examples/` (which is
  user-facing) into `tests/lobpcg/` (internal); user-facing LOBPCG
  perf demo now lives at `examples/lobpcg/convergence_benchmark.py`.

## [0.3.0] - 2026-06-17

First minor release after the v0.2.1 baseline. This is a **breaking
release** -- expect import-path and API changes if you were pinned to
0.2.x.

### Added

- **Unified `solve()` API** (`torch_sla.solve`). Single entry point with a
  `SolverConfig` dataclass; scoped defaults via context manager / decorator;
  `SolverConfig.for_spd_gpu()`, `for_matrix(A)`, and other presets.
- **AmgX backend** for GPU AMG + Krylov via the new
  [`torch-amgx`](https://github.com/sparsexlab/torch-amgx) bridge. Inner
  preconditioner kwarg is plumbed end-to-end.
- **PyAMG-hybrid backend** (CPU setup + `torch.sparse` V-cycle) -- runs
  cross-platform, GPU when available.
- **`torch.sparse.spsolve` wrapper backend** (experimental).
- **LRU solver cache** (`SOLVER_CACHE`) -- keys by sparsity layout, reuses
  PyAMG / AmgX hierarchies across solves with matching structure.
- **Distributed (`DSparseTensor`) DTensor-mirror surface**:
  `from_local` / `to_local` / `full_tensor` / `matmul` → `Shard(0)`; new
  placement vocabulary (`DSparseSpec`, `VertexShard`,
  `VertexShardReplicated`, `BatchShard`, `Replicated`, `SparseShard`).
- **Distributed Krylov + preconditioner shard-space stack**:
  block-Jacobi, AMG (PyAMG + torch-amgx) on shards, gather-owned-to-global,
  vectorised scatter.
- **Single-process load of a sharded archive**:
  ``load_dsparse(dir, target_world_size=1)`` (and
  ``DSparseTensor.load(..., target_world_size=1)``) stitches every
  shard back into one ``mesh=None`` trivial DSparseTensor, no
  process group required. Useful for offline inspection. True
  ``stored != target != 1`` repartition raises ``NotImplementedError``
  with a workaround hint (deferred to ``redistribute()`` in 0.4).
- **Differentiable Hutchinson logdet** (single + distributed); SVD adjoint
  via Townsend's formula.
- **CUDA backward for `det()`** via cuDSS chunked solve (drops the dense
  `O(n^2)` inverse).
- **`sampled_addmm` fast path** for `SparseSparseMatmul` backward (no
  `to_dense`).
- **LOBPCG rewrite** (#43, in response to @TrinitroCat's review in
  #32): proper 3-block `[X | R | P]` subspace, pre-allocated buffers
  (no `torch.cat` per iter), CGS2 reorthogonalisation in place of
  full QR. Shared `_lobpcg_core` between single-device and
  distributed `eigsh`. ~8.5× fewer matvecs on clustered spectra
  (see `examples/lobpcg_convergence_benchmark.py`). Convergence
  criterion and reorthogonalisation further refined in PR #45 —
  switched to LAPACK QR for the inner reorth (~2× faster than
  `torch.lobpcg` on CUDA at correct precision); MPS is now flagged
  not-recommended due to upstream gaps.
- **Complex dtype support** + Wirtinger adjoint; Hermitian / HPD matrix
  types auto-detected.
- **Benchmark API** + SuiteSparse / Synthetic PDE / DIMACS10 datasets.

### Changed

- **Package layout**: `torch_sla/sparse_tensor.py` (4.8k-line monolith)
  split into a `torch_sla.sparse_tensor` package (`core`, `autograd`,
  `linalg`, `convert`, `matmul`, `ops`, `reductions`, `structural`,
  `graph`, `list`, `viz`, `utils`). Public `from torch_sla import
  SparseTensor` is unchanged; deep imports moved.
- **`torch_sla.distributed.distributed.py`** split into `partition.py` +
  `distributed_solve.py`.
- **AmgX backend** switched from `pyamgx` (Python) to in-house
  `torch-amgx` (C++/pybind11) for first-class CUDA wheel support.
- **CG backward** check converges every iteration (no 0/0 NaN near early
  convergence).

### Removed (breaking)

- **`DSparseMatrix`** is gone -- use `DSparseTensor` everywhere. The two
  collapsed: `DSparseTensor` now is the only public distributed sparse
  type.
- Distributed I/O helpers: `load_sparse_as_partition`, `save_distributed`,
  `load_partition`, `load_distributed_as_sparse` removed in favour of the
  symmetric `save_dsparse` / `load_dsparse` + `save_sparse_sharded` /
  `load_sparse_shard` pair.

### Fixed

- Block-Jacobi distributed preconditioner: real per-rank LU instead of the
  earlier placeholder; smart fallback when no CUDA backend is available.
- `DSparseTensor.partition` broadcasts `partition_ids` from rank 0 so all
  ranks agree byte-for-byte (NCCL backend safe).
- Eigsh: regression where shrinking the internal block size below
  `min(2k, k+2)` made clustered-spectrum extremes converge to the wrong
  pair on small problems.
- CUDA `svd_lowrank` path: raise `NotImplementedError` instead of the
  silent scipy round-trip (defer Lanczos bidiagonalisation to a future PR).
- Many import / packaging fixes after the package split (`scipy_lu`,
  `LUFactorization`, `SparseTensorList`).

### Migration

```python
# Before (0.2.x)
from torch_sla.distributed import DSparseMatrix
A_d = DSparseMatrix(...)

# After (0.3.x)
from torch_sla.distributed import DSparseTensor
A_d = DSparseTensor.from_local(...)
```

```python
# Before
from torch_sla.io import load_partition, save_distributed

# After
from torch_sla.io import load_dsparse, save_dsparse
```

The old single-file `from torch_sla.sparse_tensor import X` style still
works -- the package `__init__` re-exports the public surface.

## [0.2.1] - 2026-05-20

Last 0.2.x release. See git history for details.
