# Changelog

All notable changes to this project are documented in this file. Format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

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
