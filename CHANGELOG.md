# Changelog

All notable changes to this project are documented in this file. Format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **Runnable distributed examples for `connected_components` and `nonlinear_solve`:**
  added `examples/distributed/distributed_connected_components.py` (using 5
  disjoint path blocks of unequal sizes `(19, 23, 25, 26, 27)`, `n = 120`, so
  components cross rank boundaries for every world size from `2` to `119`,
  asserting positive halo endpoints for `world_size > 1`) and
  `examples/distributed/distributed_nonlinear_solve.py`, wired into
  `examples/distributed/launch.sh`, documented in
  `examples/distributed/README.md` (table and API-at-a-glance snippet) and
  `docs/source/{,zh/}dsparse_tensor.rst`, and added
  `examples/distributed/distributed_save/` to `.gitignore`.

### Changed

- **Device-aware distributed examples and optional multi-node launch template:**
  updated `examples/distributed/distributed_{matvec,solve,eigsh,persistence}.py`
  to auto-select NCCL + CUDA (pinning one GPU per `LOCAL_RANK` before
  `init_process_group`, failing early if `LOCAL_WORLD_SIZE` exceeds visible GPUs,
  and passing `device=device` to `DSparseTensor.load`) while falling back to
  Gloo + CPU and preserving single-node loopback teardown. Updated
  `distributed_persistence.py` with an `OUT_DIR` override that creates the
  directory with `exist_ok=True` and removes only pre-existing `metadata.json`
  and `partition_*.safetensors` files (preserving unrelated files), asserts
  bit-for-bit equality of reloaded shard tensors, and checks matvec agreement
  within `1e-12` (accommodating ~`1e-15` CUDA SpMV reduction variance); updated
  `distributed_solve.py` to compute the relative residual directly via
  `(b_dt - D @ x_dt).full_tensor()`; added
  optional `RDZV_ENDPOINT` / `NNODES` / `RDZV_ID` multi-node template
  environment variables to `examples/distributed/launch.sh` (requiring `NNODES`
  when `RDZV_ENDPOINT` is set, assigning per-example rendezvous IDs, and scoping
  loopback `GLOO_SOCKET_IFNAME` to single-node runs); fixed `which="SM"` in
  `examples/distributed/README.md` (table and API-at-a-glance snippet); and
  aligned the distributed launch command in the top-level `README.md`.

- **Owned-shard `DTensor` semantics (behaviour changes vs. `0.5.2`):**
  - **Strict op allowlist:** operations on owned-shard `DTensor` vectors that
    are not on the supported elementwise / scalar-reduction allowlist now raise
    `NotImplementedError` (or `ValueError` / `RuntimeError`) even on even
    `simple` shards where plain `DTensor` happened to accept them in `0.5.2`.
    This includes `reshape` / `view` / `unsqueeze`, indexing and slicing,
    `cat` / `stack`, `keepdim=True` reductions, `min`/`max(dim=...)`,
    `argmax` / `argmin`, `flip` / `roll` / `cumsum` / `sort` / `topk` /
    `outer`, `out=` arguments, `detach_()`, `bool()`, and cross-device moves
    (`.to(other_device)` / `.cuda()` / `.cpu()`). Call `.full_tensor()` or
    `.to_local()` first when you need general tensor layout or FSDP/TP ops.
  - **Replicated scalar reductions:** scalar reductions (`sum`, `nansum`,
    `mean`, `norm`, `linalg.norm`, `linalg.vector_norm`, `dot`, `inner`, `@`,
    `vdot`, `min`, `max`, `amin`, `amax`, `prod`, `any`, `all`,
    `count_nonzero`) now return a 0-D `DTensor[Replicate()]` holding the exact
    global value instead of a per-rank `Partial(...)` scalar, so `.to_local()`
    on e.g. `b_dt.sum()` now returns the global scalar rather than a rank-local
    partial sum.
  - **Autograd (first-order, collective):** first-order gradients are preserved
    through allowlisted elementwise operations, replicated/partial 0-D
    `DTensor` scalar-with-vector operations, scalar reductions,
    `.full_tensor()`, `D @ x`, and `requires_grad_()`. `backward()` must be
    called collectively on all ranks (calling it on a subset of ranks hangs on
    backward collectives), double backward (`create_graph=True`) raises
    `RuntimeError`, and in-place operations on owned-shard vectors when any
    operand has `requires_grad=True` raise `RuntimeError` under autograd
    instead of silently losing gradients.
  - **Plain 0-D `torch.Tensor` scalars with `requires_grad=True` rejected on
    distributed meshes:** with autograd enabled on a distributed mesh
    (`world_size > 1`), combining an owned-shard `DTensor` with a plain 0-D
    `torch.Tensor` that has `requires_grad=True` now raises `RuntimeError` in
    the forward pass because a plain tensor carries no placement (replicated
    vs. rank-local). On `0.5.2` with even `simple` shards, a plain 0-D leaf
    scalar did work and returned a per-rank partial gradient
    (`DTensor[Partial(sum)]`), so this is a behaviour change. Use one of three
    alternatives: (1) keep reduction outputs as `DTensor`s (`x / x.norm()`,
    not `x / x.norm().full_tensor()`), (2) wrap a replicated differentiable
    scalar explicitly as `DTensor.from_local(s, mesh, [Replicate()])`, or (3)
    work on `.to_local()` for rank-local values. Python scalars, plain 0-D
    tensors with `requires_grad=False`, `torch.no_grad()`, and single-process
    (`world_size == 1` / `mesh=None`) meshes continue to accept plain 0-D
    tensors.
  - **Complex `.real` / `.imag`:** return contiguous owned-shard copies on
    complex vectors (rather than views).
  - **PyTorch DTensor version compatibility:** `_OwnedShardDTensor` itself is
    verified on PyTorch `2.1.2` (when constructed with
    `torch.distributed._tensor.device_mesh`), `2.2.2`, `2.4.1`, `2.8.0`,
    `2.10.0`, and `2.16.0` (including the `_Partial` fallback and PyTorch `2.1`
    `DTensor.__new__` / replicated-scalar `.full_tensor()` shims) without
    changing the declared `torch>=1.10.0` minimum requirement. The distributed
    examples and the rest of `tests/distributed/` require PyTorch `>=2.2`
    (where `torch.distributed.device_mesh` was introduced; same as `main`).
    GitHub Actions CI exercises the PyTorch `>=2.5` construction branch; the
    `2.2–2.4` and `2.1` branches were verified locally. PyTorch `2.0` and
    `<2.0` DTensor paths are untested.

### Fixed

- **Owned-shard `DTensor` arithmetic, `.shape`, and `.full_tensor()` on uneven
  shards and non-monotone partitions (affects `0.5.2` and earlier):**
  In `0.5.2` and earlier releases, `_OwnedShardDTensor` omitted the global
  `shape` when wrapping local owned slices via `DTensor.from_local` (producing
  wrong, rank-inconsistent `.shape` values whenever `n % world_size != 0`) and
  did not intercept `DTensor` operations, so any `DTensor` arithmetic (such as
  `b_dt - D @ x_dt`, `b_dt + y_dt`, `2.0 * b_dt`, or `-x_dt`) stripped the
  subclass to a plain `DTensor`. Calling `.full_tensor()` on that result either
  aborted the process on uneven shards (`SIGABRT` in Gloo `op.nread ==
  op.preamble.nbytes` or a collective size mismatch in NCCL) or silently
  returned a rank-order permuted vector on non-monotone partitions (`rcb`,
  `hilbert`, `metis`) even with equal shard sizes. `_OwnedShardDTensor` now
  passes the true global `shape=(n_global,)` / `stride=(1,)` on every rank,
  enforces a single allowlist in `__torch_function__` with a fail-closed
  `__torch_dispatch__` guard (covering both positional and keyword argument
  forms), validates partition compatibility via a deterministic cross-rank
  partition fingerprint (no conditional collectives), computes exact
  full-vector scalar reductions with NaN/inf propagation, empty-shard/empty-vector
  handling, and `int16` wire widening, preserves autograd across elementwise
  ops, reductions, `.full_tensor()`, and `D @ x`, supports synchronous
  `redistribute(placements=[Replicate()])`, and raises explicit errors for
  layout-breaking operations, `out=` arguments, cross-device moves, or
  mismatched partitions.

## [0.5.2] - 2026-12-28

Patch release optimizing the PyTorch iterative backend: avoids rebuilding a
coalesced CSR copy on every solve for already-sorted, duplicate-free COO
inputs in `CachedSparseMatrix`, and eliminates the wasted extra preconditioner
call in preconditioned CG (`pcg_solve_optimized`). Solutions, residual
histories, breakdown reports, and first/second derivatives remain bitwise
identical to 0.5.1 outside the observable changes listed under *Upgrading from
0.5.1* below; no public function signatures or defaults changed.

### Upgrading from 0.5.1

Most callers see lower memory use and faster solves on sorted COO inputs with
bitwise identical numerical outputs. The observable differences are:

- **CG preconditioner call count (`pcg_solve_optimized`, used by
  `backend="pytorch", method="cg"`).** On converged solves,
  `maxiter`-exhausted solves, and post-step non-finite-residual breakdowns
  after `k >= 1` iterations, `pcg_solve_optimized` now calls the
  preconditioner `k` times instead of `k + 1` (and `0` times instead of `1` on
  pre-loop zero-iteration exits: `x0` already meets the stopping tolerance,
  `maxiter <= 0`, or non-finite initial residual `r_0`; `b == 0` already made
  `0` calls in 0.5.1). On `r^H z` and `p^H A p` breakdowns after `k`
  completed iterations (`0 <= k < maxiter`), it calls the preconditioner
  `k + 1` times: unchanged on `definite=True` `r^H z` breakdowns (which
  0.5.1 already detected right after that preconditioner call), and down from
  `k + 2` on `p^H A p` breakdowns (`definite=True` or `False`) and on
  `definite=False` `r^H z` breakdowns. Across all normal return paths, 0.5.2
  makes one fewer call than 0.5.1 except on `b == 0` and `definite=True`
  `r^H z` breakdowns (both unchanged). These differences are visible to
  callable preconditioners that count invocations, maintain state, modify the
  residual in place, or fail only on the final converged residual `r_k` (which
  raised on the extra `(k + 1)`-th call in 0.5.1 and succeeds in 0.5.2).
- **Shared storage on sorted, duplicate-free COO inputs.** When `(row, col)`
  has 1-D `int32` or `int64` indices on `val.device`, is in bounds, and is
  strictly sorted in row-major order with no duplicate entries (outside
  grad-tracked direct `CachedSparseMatrix` calls), `CachedSparseMatrix` builds
  its CSR tensor directly and shares storage independently per tensor: `val`
  is shared when contiguous (except lazy `conj`/`neg` views, which PyTorch
  materializes), and `col` is shared when non-empty contiguous `int64`.
  Callers — including callable preconditioners — must not modify `A` (its
  values or indices) in place while a solve is running; in 0.5.1, `coo.coalesce()` copied `val` and `col`, so an in-place edit inside a
  callable preconditioner did not affect `A @ p` during the same solve.
  Unsorted, duplicate, out-of-bounds, non-`int32`/`int64`, or grad-tracked
  direct inputs still fall back to PyTorch's
  `sparse_coo_tensor(...).to_sparse_csr()` path and do not share storage.
- **Zero-iteration solves with a broken preconditioner.** On a real system
  with a preconditioner that returns a complex tensor, 0.5.1 called
  `preconditioner(r_0)` before checking convergence, `maxiter <= 0`, or
  finiteness of `r_0`, raising `TypeError` on direct `pcg_solve_optimized`
  calls (and `ValueError` through `solve()` / `spsolve()`'s callable wrapper).
  In 0.5.2, when `x0` already meets the stopping tolerance, `maxiter <= 0`, or
  `r_0` is non-finite, the preconditioner is not called and the solve returns
  immediately without raising (matching `b == 0`, `pbicgstab_solve`, and
  `pgmres_solve`); any other invalid preconditioner return or runtime
  exception on `r_0` is likewise skipped on a zero-iteration exit. Any solve
  taking at least one iteration with a preconditioner that fails
  unconditionally still raises the same exception.
- **Convergence check at the `maxiter`-th iteration rounding boundary
  (`pcg_solve_optimized`).** At `i == maxiter - 1`, 0.5.2 now tests
  `residual_sq < tol_sq` inside the loop instead of 0.5.1's post-loop
  `math.sqrt(residual_sq) < tol_sq ** 0.5`. When `residual_sq` sits just below
  `tol_sq` so that both square roots round to the same floating-point value,
  0.5.1 returned `converged=False` with a non-convergence `UserWarning`,
  whereas 0.5.2 returns `converged=True` without a warning (consistent with
  earlier iterations).
- **Fewer PyTorch sparse warnings on the direct CSR path.** Because sorted,
  duplicate-free COO inputs no longer call `torch.sparse_coo_tensor(...)`,
  PyTorch's `Sparse invariant checks are implicitly disabled` `UserWarning` is
  no longer emitted on the direct path (PyTorch's CSR beta `UserWarning` is
  still emitted; unsorted/fallback inputs emit both as in 0.5.1).
- **Small fixed check overhead on unsorted COO inputs on CUDA.** Before
  falling back to `sparse_coo_tensor(...).to_sparse_csr()`,
  `_is_sorted_unique_coo` checks the first 1,024 entries (`nnz > 1024`) to
  fail fast on unsorted or transposed inputs. Measured on an NVIDIA GeForce
  RTX 3090 (CUDA 12.8, PyTorch `2.10.0+cu128`, 3-D 7-point Laplacian,
  `float64`, `backend="pytorch"`, `method="cg"`, `maxiter=15`, `rtol=1e-12`,
  `atol=0.0`, 11 timed repetitions vs 22 combined 0.5.1 repetitions), this
  adds about `0.19 ms` on unsorted inputs at `55^3` (`1,146,475` non-zeros):
  `4.382 -> 4.569 ms` (`+0.187 ms`, `+4.27%`) without preconditioner and
  `4.784 -> 4.973 ms` (`+0.190 ms`, `+3.97%`) with Jacobi (`55^3` `backward()`
  with Jacobi: `7.014 -> 7.188 ms`, `+0.174 ms`, inside the 0.5.1 run-to-run
  range). At `105^3` (`8,037,225` non-zeros), the difference is within
  run-to-run noise (`19.061 -> 19.062 ms`, `+0.001 ms` without preconditioner;
  `20.246 -> 20.318 ms`, `+0.072 ms` with Jacobi; `20.569 -> 20.566 ms`,
  `-0.002 ms` on `backward()`).

### Changed

- **Direct CSR construction in `CachedSparseMatrix` for sorted, duplicate-free
  COO inputs (`torch_sla/backends/pytorch_backend.py`).** When `(row, col)`
  has 1-D `int32` or `int64` indices on `val.device`, is in bounds, and is
  strictly sorted in row-major order with unique entries (verified via a
  1,024-entry order prefix prefilter when `nnz > 1024`, followed by chunked
  1,048,576-entry bounds and order checks), `_coo_to_csr` builds the CSR
  matrix directly with `torch.searchsorted` (or `torch.zeros` when
  `nnz == 0`), avoiding the per-solve `torch.stack` + `sparse_coo_tensor` +
  `coalesce` copy while keeping CSR indices and values bitwise identical.
  Unsorted, duplicate, out-of-bounds, non-`int32`/`int64`, or grad-tracked
  direct calls fall back directly to PyTorch's
  `sparse_coo_tensor(...).to_sparse_csr()` with no extra copy.
- **No wasted final preconditioner call in `pcg_solve_optimized`
  (`torch_sla/backends/pytorch_backend.py`).** Reordered the CG loop so
  `maxiter <= 0` and `||r_0||^2` are checked before the first
  `preconditioner(r)` evaluation and `preconditioner(r)` runs only when
  starting an iteration — one fewer call than 0.5.1 on every normal return
  path except `b == 0` (`0` calls in both) and `definite=True` `r^H z`
  breakdowns (`k + 1` calls in both): `k` calls on `k`-iteration converged,
  `maxiter`-exhausted, or post-step non-finite-residual exits; `0` calls on
  pre-loop zero-iteration exits; and `k + 1` calls on `r^H z` or `p^H A p`
  breakdowns after `k` completed iterations — preserving the single host
  synchronization per iteration (`k + 2` total host syncs on non-zero,
  non-breakdown `k`-iteration solves without residual stagnation; `1` sync
  when `b == 0`) and bitwise identical solutions, residual histories, and
  breakdown reports outside the edge cases in *Upgrading from 0.5.1*.
- **Measured effect (one GPU model, one problem family; do not generalise
  beyond this setup).** Measured on an NVIDIA GeForce RTX 3090 (24 GiB, driver
  `580.196.11`, CUDA 12.8, PyTorch `2.10.0+cu128`) comparing `3097a57` against
  `v0.5.1` (`1f1e920`) on a 3-D 7-point Laplacian (`float64`,
  `backend="pytorch"`, `method="cg"`, `maxiter=15`, `rtol=1e-12`, `atol=0.0`,
  sorted COO input, isolated subprocesses, 1 warm-up + 11 timed repetitions
  vs 22 combined 0.5.1 repetitions); memory figures report peak GPU allocation
  increase above pre-solve baseline (`max_memory_allocated` minus baseline):
  - `55^3` (`166,375` unknowns, `1,146,475` non-zeros), no preconditioner:
    peak GPU memory above baseline `70.99 -> 9.55 MiB` (`-86.6%`,
    `64.9 -> 8.7 B/nnz`), median wall time `4.385 -> 3.337 ms` (`-23.90%`).
  - `55^3` (`1,146,475` non-zeros), Jacobi preconditioner: peak GPU memory
    above baseline `70.99 -> 13.35 MiB` (`-81.2%`, `64.9 -> 12.2 B/nnz`),
    median wall time `4.859 -> 3.729 ms` (`-23.26%`).
  - `105^3` (`1,157,625` unknowns, `8,037,225` non-zeros), no preconditioner:
    peak GPU memory above baseline `492.60 -> 62.31 MiB` (`-87.4%`,
    `64.3 -> 8.1 B/nnz`), median wall time `19.236 -> 9.672 ms` (`-49.72%`).
  - `105^3` (`8,037,225` non-zeros), Jacobi preconditioner: peak GPU memory
    above baseline `492.60 -> 88.80 MiB` (`-82.0%`, `64.3 -> 11.6 B/nnz`),
    median wall time `20.087 -> 10.889 ms` (`-45.79%`).
  - Unsorted COO inputs take the fallback CSR path; `backward()` passes the
    transposed pattern `(col, row)` and applies the same sorted-and-unique
    check as the forward solve (taking the direct path when `(col, row)` is
    row-major sorted and duplicate-free, and the fallback path otherwise). In
    the measured 3-D 7-point Laplacian benchmarks above, the unsorted forward
    inputs and `backward()` (whose transposed pattern in the order passed is
    not row-major sorted) took the fallback path and kept the same peak GPU
    memory above baseline (`70.99 MiB` at `55^3`, `492.60 MiB` forward and
    `510.26 MiB` backward at `105^3`; `55^3` `backward()` measured
    `73.53 -> 74.12 MiB`, `+0.59 MiB` outside `CachedSparseMatrix.__init__`,
    consistent with persistent CUDA/cuSPARSE SpMV workspace caching).
- **Documentation.** Documented the no-in-place-mutation-during-solve
  requirement for callable preconditioners in `spsolve`
  (`torch_sla/linear_solve.py`) and in the backend guides
  (`docs/source/backends.rst`, `docs/source/zh/backends.rst`).

## [0.5.1] - 2026-12-23

Patch release fixing wrong numerical results in sparse determinants (`det()`),
distributed BiCGStab, non-symmetric/non-Hermitian eigenvalues (`eigs()` /
`scipy_eigs`), complex forward/backward paths, safetensors serialization of
lazy negative views, and stale solver/structural caches. It also makes
second-derivative behaviour (`create_graph=True`) consistent across every
autograd path, updates eigenvalue/singular-value/norm/logdet return dtypes
(complex `svd`, `eigsh`, `scipy_norm`, and Cholesky `logdet` to real;
`scipy_eigs` and non-symmetric `eigs()` to complex), forwards `rtol` in batched
solves, refuses unsupported complex inputs cleanly with `TypeError` (including
STRUMPACK and AmgX), and fixes multi-process distributed test harness and
documentation issues.

### Upgrading from 0.5.0

This patch release fixes wrong numerical results in previously released
versions and changes return dtypes or error behaviour on affected inputs,
ordered most serious first:

- **Wrong sign in `SparseTensor.det()` / `scipy_det` and its gradients
  (affected v0.2.0 through v0.5.0).** `scipy_det` computed the permutation
  parity from SuperLU's row permutation (`lu.perm_r`) alone and omitted the
  column permutation (`lu.perm_c`) from SuperLU's factorization
  `P_r A P_c = L U`. Every call routed through `scipy_det` returned `-det(A)`
  -- and gradients backpropagated through `det()` via `DetAdjoint` carried the
  same wrong sign `-det(A) * A^{-T}` -- whenever `sign(lu.perm_c) == -1` (~50%
  of sparse matrices of size `n >= 4` and ~26–39% at `n = 3`, across SPD,
  symmetric indefinite, non-symmetric, and complex matrices in `float32`,
  `float64`, `complex64`, and `complex128`).
  - *Affected released versions:* **v0.2.0, v0.2.1, v0.3.1, v0.3.2, v0.3.3,
    v0.4.0, v0.4.1, v0.4.2, and v0.5.0**.
  - *Affected public calls:* `SparseTensor.det()` (single, batched, and
    disconnected-component paths on CPU, and on CUDA under the default
    `DetConfig(cpu_fallback=True)`, whenever Cholesky via `scikit-sparse` is
    not used), `SparseTensorList.det()`, `DSparseTensor.det()`, and direct
    `scipy_det()` calls, together with their gradients through `DetAdjoint`
    (CPU SuperLU, CUDA cuDSS, and CUDA dense-inverse fallback).
  - *Unaffected:* `logdet()` (takes `abs(det)` or uses Cholesky/Hutchinson),
    block-sparse `SparseTensor.det()`, CUDA `SparseTensor.det()` with
    `DetConfig(cpu_fallback=False)`, and SPD `det()` when `scikit-sparse`
    CHOLMOD succeeds.
  - *Fix:* `scipy_det` now multiplies by both `_permutation_sign(lu.perm_r)`
    and `_permutation_sign(lu.perm_c)`, keeping every magnitude and every
    previously right-signed result bitwise identical.
- **Distributed BiCGStab (`bicgstab_shard`) buffer aliasing (affected v0.3.1
  through v0.5.0).** `shard_matvec` returns a slice view into the cached output
  buffer `D._y_full_cache`. `bicgstab_shard` held `v = D._shard_matvec(p_hat)`
  across `M_apply(s)` (which calls `D._shard_matvec` for `"polynomial"` /
  `"neumann"` preconditioners) and `t = D._shard_matvec(s_hat)`, overwriting
  `v` in place with `t` before the next iteration's
  `p = r + beta * (p - omega * v)` update.
  - *Affected released versions and inputs:* **v0.3.1 through v0.5.0**, every
    caller of distributed BiCGStab (`DSparseTensor.solve(...,
    method="bicgstab")`, `solve_distributed_shard`, or `torch_sla.solve(D, b,
    method="bicgstab")`) on real matrices (non-symmetric systems being the
    usual case, as well as real SPD matrices; complex distributed BiCGStab is
    covered by the same fix alongside the complex fixes below), causing 1.5x to
    46x extra iterations or silent non-convergence within `maxiter=1000`
    (returning an inaccurate solution, e.g. 1.45% relative error on 1-D
    convection-diffusion and 2.05% on a 1-D SPD Laplacian).
  - *Fix:* `bicgstab_shard` now copies into its preallocated `v` buffer via
    `v.copy_(D._shard_matvec(p_hat))`, restoring convergence matching
    single-process BiCGStab without changing `shard_matvec` or any other
    solver.
- **Return-dtype and correctness changes in `scipy_eigs` and
  `SparseTensor.eigs()` on real and complex matrices (since v0.1.0).**
  - *`scipy_eigs` on real inputs (including real symmetric matrices that
    returned real floats in 0.5.0):* `scipy_eigs` previously took `.real` on
    SciPy's output and returned `float32` / `float64`; it now always returns
    `complex64` / `complex128` for both eigenvalues and eigenvectors, even for
    real matrices. For real symmetric matrices the eigenvalues' real parts are
    the same (imaginary parts are zero) and only the dtype changed; take
    `.real` on the returned tensors, or call `scipy_eigsh` /
    `SparseTensor.eigsh()` for symmetric input, to obtain real `float32` /
    `float64` values matching 0.5.0.
  - *`SparseTensor.eigs()` on real non-symmetric and complex non-Hermitian
    matrices:* in 0.5.0, non-symmetric and non-Hermitian matrices were routed
    through Hermitian `EigshAdjoint` (`torch.linalg.eigh` on the lower
    triangle), returning real floats that were wrong (e.g. `[-1.0, 1.0, 2.0,
    3.0]` for a 4x4 real non-symmetric matrix whose true eigenvalues are
    `3, 2, +1j, -1j`, and silently dropping imaginary parts on complex
    matrices). `SparseTensor.eigs()` now dispatches via `is_hermitian()` and
    returns true complex eigenvalues and eigenvectors (`complex64` /
    `complex128`, even when all eigenvalues of a real non-symmetric matrix are
    real) via `torch.linalg.eig` (differentiable, including
    `create_graph=True`, for `n <= 1024`) or `scipy_eigs` (CPU `n > 1024`, no
    grad). It now raises `ValueError` for `which="LA"` / `"SA"` on
    non-symmetric / non-Hermitian input and for `which="LI"` / `"SI"` on
    symmetric / Hermitian input, and raises `NotImplementedError` for
    non-symmetric / non-Hermitian `n > 1024` on CUDA or with
    `requires_grad=True` (previously returned real floats in 0.5.0).
  - *`SparseTensor.eigs()` on real symmetric and complex Hermitian matrices:*
    dispatches to `eigsh()` and keeps the real dtype (`float32` / `float64`).
    For real symmetric matrices, `which` in `{"LM", "SM", "LA", "SA"}` (and
    `"SR"` for `n <= 1024` or on CUDA) is unchanged. **`which="LR"` (affected
    v0.1.0 through v0.5.0):** previously returned the smallest eigenvalues
    instead of the largest for both real symmetric (`float32` / `float64`) and
    complex Hermitian (`complex64` / `complex128`) matrices on CPU `n <= 1024`
    and on CUDA (because `EigshAdjoint` treated any `which` outside
    `("LM", "LA")` as smallest), and raised `KeyError: 'LR'` on CPU `n > 1024`
    from **v0.3.1** through **v0.5.0** (as did `which="SR"` on CPU `n > 1024`).
    `SparseTensor.eigs()` now maps `"LR"` to `"LA"` and `"SR"` to `"SA"` before
    calling `eigsh()`, returning the largest eigenvalues for `"LR"` (and
    smallest for `"SR"`, including CPU `n > 1024`) while keeping the real dtype
    (`float32` / `float64`).
- **Complex inputs: wrong forward values, wrong Wirtinger first derivatives,
  return-dtype changes, and explicit `TypeError` refusals.** (Real inputs
  affected by this release are called out individually in this section:
  `det()`, distributed BiCGStab, `scipy_eigs`, non-symmetric
  `SparseTensor.eigs()`, symmetric `SparseTensor.eigs(..., which="LR")` (and
  `"SR"` at `n > 1024`), 2-D right-hand sides in `SparseSolveFunction`, and
  lazily negated views.)
  - *Wrong forward values and first derivatives fixed (affected released
    versions noted per path, through v0.5.0):*
    - `spsolve_batch_same_layout(..., method="cg")` (`batched_cg_same_pattern`,
      since **v0.3.2**): unconjugated inner products returned wrong or
      divergent forward solutions on complex HPD inputs (e.g. `[0, 0]` for
      `A = 2I, b = [1, 1j]`) and wrong gradients; now uses Hermitian inner
      products, conjugates `val_batch` / `u_batch` in `backward`, and supports
      exact arbitrary-order complex derivatives.
    - `logdet(method="hutchinson")` (`_logdet_hutchinson` /
      `HutchLogDetAdjoint`, single-process and distributed, since **v0.3.1**):
      returned wrong complex forward values on complex HPD (e.g. `-0.636+0j`
      Rademacher / `-0.271-0.257j` Gaussian where exact is `+2.621`),
      zero-mean noise gradients for Gaussian probes, conjugated off-diagonal
      gradients for Rademacher probes, and crashed in distributed backward
      (`cg_shard` `float(complex)` / unconjugated `_shard_dot`); now uses
      Hermitian Lanczos returning real `float64`/`float32` scalars, conjugates
      `x_solved` in `gather_fn`, and uses Hermitian inner products and real
      norms in distributed `cg_shard`, `bicgstab_shard`, `_shard_dot`, and
      `_shard_norm`.
    - Distributed complex Krylov and nonlinear solvers
      (`torch_sla.distributed`, `gmres_shard`/`bicgstab_shard` since
      **v0.3.1**; `gmres_shard_op`/`newton_shard`/`lsqr_shard`/`lsmr_shard`
      since **v0.3.2**): `gmres`/`fgmres`/`gmres_shard_op` now use unitary
      complex Givens rotations (fixing 70.7% error on `[[1j, 1], [1, 1j]]`
      blocks); `shard_rmatvec` and `newton_adjoint_shard` now apply the
      conjugate transpose `A^H` and `d.conj()` (fixing 4.8%–41% errors in
      distributed `lsqr`, `lsmr`, and `nonlinear_solve(adjoint_dLdu=...)`);
      and `cg_shard` / `bicgstab_shard` check convergence every iteration on
      complex inputs.
    - Single-process `ic0` preconditioner, `preconditioner="auto"`, and 2-D
      complex RHS `cg` (`pytorch_backend.py`, since **v0.1.0**): `ic0` now
      forms `L L^H` instead of unconjugated `L L^T` (fixing 87%–97% errors in
      complex `cg` and `minres`); `estimate_condition_number` takes `.real` on
      complex Rayleigh quotients; `preconditioner="auto"` selects
      `smoothed_aggregation` instead of real-only Ruge-Stüben for large
      ill-conditioned complex matrices; and `backend="pytorch", method="cg"`
      with 2-D complex RHS (`batched_pcg_solve`) now works across all supported
      complex 1-D preconditioners with Hermitian inner products instead of
      crashing with `"gt_cpu" not implemented for 'ComplexDouble'`.
    - `nonlinear_solve` (`NonlinearSolveAdjoint`, since **v0.1.0**):
      matrix-free (`jacobian_fn=None`) forward no longer crashes on complex
      inputs (`NotImplementedError: "lt_cpu"`), explicit `jacobian_fn` solves
      `J^H` instead of `J^T` (~22% gradient error), `_anderson_solve` uses
      Hermitian `dF.mH`, and complex matrix-free calls reject non-CG
      `linear_method` with `ValueError`.
    - `SparseTensor.nonlinear_solve()` (`NonlinearSolveFunction`, since
      **v0.3.2**): no longer crashes on lazy conjugate bits in complex
      backward, and default `jac_fn=None` now assembles the exact `2n x 2n`
      real Jacobian (exact for both holomorphic and non-holomorphic residuals)
      instead of using the conjugated Jacobian from
      `torch.autograd.functional.jacobian`.
    - `SparseTensor @ SparseTensor` (`SparseSparseMatmulFunction`, since
      **v0.1.0**): conjugates `val_b` and `val_a` in `backward`
      (`grad_C @ B^H`, `A^H @ grad_C`) and supports exact arbitrary-order
      complex derivatives.
    - `SparseSolveFunction`: fixes the lazy conjugate-bit crash in complex
      backward (present in **v0.3.1–v0.5.0**; lacked conjugation in
      **v0.1.0–v0.2.1**) and fixes 2-D multi-RHS (`[n, K]`) backward gradient
      shape for both real and complex inputs (since **v0.1.0**).
    - `DetConfig(method="components")` on disconnected complex matrices
      (`torch_sla/det.py`, since **v0.3.1**): uses `torch.sgn` instead of
      real-only `torch.sign`.
    - Lazily conjugated or negated views (`x.conj()`, `x.mH`, `x.mT.conj()`,
      `torch._neg_view(x)`, `A.H()`): every external boundary (`.numpy()`,
      `safetensors`, C/CUDA extensions, `torch.view_as_real`) now routes
      through `torch_sla._materialize`, fixing crashes across SciPy solves,
      `DetAdjoint.backward`, PyTorch ILU, PyAMG coarse LU,
      `LUFactorization.solve`, `save_mtx`/`save_sparse`, and distributed AMG.
  - *Return-dtype changes (complex inputs now returning real `float32`/`float64`;
    see also `scipy_eigs` and non-symmetric `SparseTensor.eigs()` above, which
    now return `complex64`/`complex128` for real inputs as well):*
    - `SparseTensor.svd()` (`scipy_svds` since **v0.1.0** / `SvdAdjoint` since
      **v0.3.1**): returns real singular values `S` (matching
      `torch.linalg.svd`), fixing `S.sum().backward()` and complex `gradcheck`
      (callers using strict-dtype ops like `U @ torch.diag(S) @ Vt` should
      cast `S.to(U.dtype)` or use `(U * S) @ Vt`).
    - `SparseTensor.eigsh()` on CPU `n > 1024` (`scipy_eigsh` since **v0.1.0**
      / `EigshAdjoint` since **v0.3.1**) and on CUDA / `DSparseTensor.eigsh`
      (`_lobpcg_core` since **v0.3.1**): returns real eigenvalues (matching
      `torch.linalg.eigh` and CPU `n <= 1024`), fixing `.sum().backward()`.
    - `scipy_norm` (since **v0.1.0**): returns a real scalar.
    - `SparseTensor.logdet(method="cholesky")`, and `method="auto"` when it
      selects Cholesky (complex HPD with `n < 256` when `scikit-sparse` is
      installed, since **v0.3.1**): returns a real scalar (`float32` for
      `complex64`, `float64` for `complex128`, matching `method="lu"`,
      `method="hutchinson"`, and `torch.linalg.slogdet`). Direct `logdet`
      (`method="lu"` and `method="cholesky"`) remains detached (no autograd
      gradient), now stated explicitly in docstrings and EN/zh docs.
  - *Complex support overview (what works vs what is refused at entry with
    `TypeError`):*
    - **Supported (right results, and Wirtinger gradients where the operation
      is differentiable):** single-process `pytorch` (`cg` 1-D and 2-D RHS,
      `minres`, `gmres`, `bicgstab`, `lsqr`, `lsmr`, with `none`, `auto`,
      `jacobi`, `ssor`, `block_jacobi`, `polynomial`, `ic0`, `ilu`/`ilu0`,
      `asm`, `smoothed_aggregation` AMG via
      `PreconditionerConfig(kind="amg", amg_coarsening="smoothed_aggregation")`
      or `torch_sla.amg(A, method="smoothed_aggregation")`, or a callable;
      bare `preconditioner="amg"` / `"pyamg"` defaults to real-only
      Ruge-Stüben and is refused with `TypeError`), `scipy` (`lu`, `cg`,
      `bicgstab`, `gmres`, `lgmres`, `qmr`, and `minres` on SciPy `>= 1.18`),
      `pyamg` (`smoothed_aggregation`), `cudss`, `pardiso`,
      `SparseFactorization.solve`, `SparseTensor.lu().solve`,
      `SparseSolveFunction`, `spsolve_batch_same_layout` (`cg`, `bicgstab`,
      `gmres`, `minres`, `lsqr`, `lsmr`), `spsolve_batch_different_layout`,
      `SparseTensor @ SparseTensor`, `galerkin_product`, `det`, `logdet`,
      `eigsh`, `eigs`, `svd`, `scipy_norm`, `nonlinear_solve`,
      `SparseTensor.nonlinear_solve`, `save_mtx`/`load_mtx`, and distributed
      `DSparseTensor` (`cg`/`pcg`, `bicgstab`, `gmres`, `fgmres`, `lsqr`,
      `lsmr` with `none`, `block_jacobi`, `polynomial`, `neumann`, or callable
      preconditioner; `nonlinear_solve`, `logdet`, `eigsh`, `solve_batch`
      `cg`).
    - **Refused at entry with `TypeError`:**
      - `backend="strumpack"` / `method="strumpack"` and direct
        `strumpack_backend` helpers (`torch-strumpack` compiles real `double`
        only — `StrumpackSparseSolver<double, int>` — and previously cast
        inputs to `float64`, silently discarding imaginary parts). In addition,
        `BatchSparseLinearSolveSameLayout.backward` for STRUMPACK now
        transposes in COO `(col, row)` and factors `A^T` once instead of
        factoring `A` and lazily re-factoring `A^T` inside `solve_transpose`.
      - `backend="amgx"` (`spsolve`, `solve`, `SparseTensor.solve_batch`,
        `amgx_solve`, `amgx_preconditioner`, `AmgXSolver`).
      - Bare `preconditioner="amg"` / `"pyamg"` on complex inputs (defaults to
        real-only Ruge-Stüben; request `smoothed_aggregation` instead).
      - Real preconditioners, coarse solvers, and cast sites given complex
        inputs (`AMGPreconditioner.__call__` on a real hierarchy across all
        `torch_sla.amg` backends, `PyAMGHierarchy.v_cycle` / `pyamg_solve` /
        `_ScaledLU.solve` on a real hierarchy, real `ilu0_preconditioner`,
        float32 / mixed-precision preconditioners & `MixedPrecisionMatrix` /
        `pcg_solve_mixed_precision`, `pcg_solve_optimized` when a
        preconditioner returns a complex tensor for a real residual —
        `pcg_solve_optimized` itself supports complex systems,
        `PardisoCholesky.refactor` on a real factor, `scipy_solve` with complex
        `b` or `M` on a real matrix, `spsolve` with complex `x0` on a real
        matrix, and distributed `amgx` apply).
      - `scipy` backend `method="minres"` on SciPy `< 1.18`.
      - `DSparseTensor.solve` with `method="minres"` or real-only distributed
        preconditioners (`jacobi`, `jacobi_l1`, `ssor`, `amg`, `pyamg`, `amgx`,
        `torch_amgx`).
      - `vi_solve` (since **v0.4.0**) with complex unknowns `u0` or complex
        bounds (complex `*params` in a real VI continue to work).
      - `safetensors` writers (`save_sparse`, `save_dsparse`,
        `save_sparse_sharded`) — see below.
- **Saving to `safetensors` (`save_sparse`, `save_dsparse`,
  `save_sparse_sharded`, since v0.1.0).** Previously, saving a real tensor
  whose `values` was a lazily negated view (`torch._neg_view(val)`) wrote the
  un-negated underlying storage bytes (because `.contiguous()` does not resolve
  PyTorch's negation bit and `safetensors` reads raw storage); `values` is now
  materialised before saving so lazy negative views round-trip accurately.
  Saving complex tensors to `safetensors` is now refused at entry with
  `TypeError` (previously crashed with `KeyError` inside `safetensors`),
  recommending saving real/imaginary parts separately or using `save_mtx` /
  `torch.save`.
- **Consistent second-derivative behaviour (`create_graph=True`) across every
  autograd path.** Every custom `torch.autograd.Function` in `torch_sla` now
  either computes exact second derivatives or raises a clear `RuntimeError` via
  `_first_derivative_only` through every differentiation route (`.backward()`,
  `torch.autograd.grad`, `allow_unused=True`, and losses that also reach the
  same inputs by another path), instead of silently returning wrong numbers,
  zeros, `None`, or internal PyTorch errors in v0.5.0 and earlier. First
  derivatives (with `create_graph=False` and `create_graph=True`) still succeed
  on every path; `nonlinear_solve._solve_adjoint_system` now detaches its norm
  scale outside the autograd graph.
  - *Now second-differentiable:*
    - `SparseTensor @ SparseTensor` (real and complex, exact to arbitrary order
      in `O(nnz)` memory, fixing the `aten::_coalesced_` error on quadratic and
      nonlinear losses while keeping linear losses exact).
    - `vi_solve` with an explicit differentiable `jacobian_fn` (or constant
      Jacobian for a linear VI) and a built-in `linear_solver` backend (exact
      for parameters, matrix values, lower/upper bounds, and fixed components
      on both linear and nonlinear VIs; previously only linear-VI bound
      derivatives worked while parameter and coupled derivatives were missing
      or wrong; third and higher derivatives require a twice-differentiable
      `linear_solver` — `pytorch`, `pyamg`, or `pardiso`). **Documented
      limitation:** a user-supplied `jacobian_fn` that detaches `u` or `params`
      produces wrong higher derivatives for a nonlinear problem (`vi_solve`
      cannot distinguish a detached nonlinear Jacobian from a constant
      linear-VI Jacobian).
    - `spsolve_batch_same_layout` with PyTorch iterative methods (`cg`,
      `bicgstab`, `gmres`, `minres`, `lsqr`, `lsmr`, real and complex),
      differentiating the batched adjoint solve to arbitrary order.
    - `SparseTensor.eigs()` for non-Hermitian matrices with `n <= 1024` (uses
      native `torch.linalg.eig` autograd).
    - `backend="pytorch"`, `backend="pyamg"`, `backend="pardiso"`, and
      `SparseTensor.factorize().solve()` across `scipy` / `cudss` / `pardiso`.
  - *Now raises `RuntimeError` on `create_graph=True`:* `spsolve` / `solve`
    with `backend="cudss"`, `"amgx"`, or `"strumpack"` (in addition to
    `"scipy"`); `SparseSolveFunction`; `spsolve_batch_same_layout` with
    `cudss_*` or `strumpack`; `galerkin_product` (replaces
    `@once_differentiable`, which left `torch.autograd.grad` gaps);
    `SparseTensor.det()`; `logdet(method="hutchinson")`; `SparseTensor.eigsh()`
    and symmetric/Hermitian `SparseTensor.eigs()` for `n > 1` (`1x1` stays
    exact); `SparseTensor.svd()`; `nonlinear_solve`;
    `SparseTensor.nonlinear_solve()`; and `vi_solve` without `jacobian_fn` or
    with a callable `linear_solver`.
- **Exact cache verification and invalidation across `SparseTensor`,
  `SparseFactorization`, `CUDSS_CACHE`, `SOLVER_CACHE`, and `DSparseTensor`.**
  - *What was wrong:* `SparseTensor.is_symmetric` (since **v0.1.0**),
    `is_hermitian` (since **v0.3.1**), and `is_positive_definite` (since
    **v0.1.0**) returned stale per-instance cached verdicts after in-place
    value edits (`A.values[i] = ...`, `.data`, or shared NumPy buffers) or
    across differing tolerance / method arguments (for example, mutating an SPD
    `SparseTensor` in place caused a subsequent default `A.solve(b)` to reuse
    the stale SPD verdict and pick CG or Cholesky). Pattern caches
    (`structural._PAIRING_CACHE`, `SparseFactorization._same_pattern`, and
    `CUDSS_CACHE`, since **v0.4.2**) accepted lookups on object identity /
    `_version` alone, missing index edits through `.data` and shared NumPy
    buffers. `SolverCache.get_or_build` had an ABA-edit gap when normal and
    inference tensors were mixed in one key. `invalidate_precond_cache(D)`
    (since **v0.3.1**) cleared only preconditioner caches, leaving local CSR
    matvec caches, scratch/halo buffers, and collective global-view caches
    stale after in-place edits to `D._local_tensor.values`.
  - *What changed:* per-instance caches on `is_symmetric`, `is_hermitian`, and
    the default O(nnz) `"gershgorin"` mode of `is_positive_definite` were
    dropped (zero extra memory on `SparseTensor`, zero clone overhead on fresh
    `SparseTensor` solves); the O(N^3) dense `"cholesky"` and `"eigenvalue"`
    modes of `is_positive_definite` remain cached per method with exact
    `torch.equal` verification against detached contiguous clones (`24 B/nnz`
    for `float64` + `int64`, allocated only when those dense modes are called).
    Pattern caches confirm `(row, col)` element-wise via `torch.equal`
    (`SparseFactorization` and `CUDSS_CACHE` reuse their existing index copies
    with zero extra memory; `_PAIRING_CACHE` keeps index clones under an
    updated `512 MiB` default byte budget and frees them with the index tensors
    via weakref). `SolverCache.get_or_build` checks each non-inference tensor's
    `_version` individually after `build()`.
    `torch_sla.distributed.invalidate_precond_cache(D)` (now also re-exported
    from `torch_sla.distributed`) clears every per-instance cache on
    `DSparseTensor` (`_local_csr_cache`, `_local_csrT_cache`, scratch/halo
    buffers, `_owned_block_cache`, `_amg_hierarchy_cache`, `_amgx_solver_cache`,
    `_full_tensor_cache`, `_global_nnz_cache`, and any cached dense
    positive-definiteness verdict on `D._local_tensor`).
  - *Extra cost per solve:* repeated default `A.solve(b)` calls on the same
    `SparseTensor` without `matrix_type=` or a named `method=` now re-run the
    O(nnz) value and Gershgorin checks. Measured on an NVIDIA GeForce RTX 3090
    (CUDA 12.8, PyTorch 2.10.0, `nvmath-python` 1.0.1 / cuDSS 0.8.0.10, 3-D
    7-point Laplacian, `float64`, 1.03M nonzeros), this adds `+0.99 ms` on
    repeated `A.solve(b, backend="cudss")` (`2.95 -> 3.94 ms`) and `+0.86 ms`
    on repeated `A.solve(b, backend="pytorch", atol=1e-6)` (`24.31 ->
    25.17 ms`); passing `matrix_type="spd"` reduces this to `+0.10 ms` on
    cuDSS (exact index verification) and `0.00 ms` on PyTorch CG. Passing
    `matrix_type=` or a named `method=` skips inspection with zero overhead on
    CPU as well.
- **`spsolve_batch_same_layout` and `ParallelBatchSolver.solve` now accept and
  forward `rtol` to PyTorch iterative solvers (including batched CG, across
  forward, backward, and higher-order derivatives).** The default remains
  `rtol=1e-6` (with `atol=1e-10`), so callers who omit `rtol` keep the same
  stopping tolerance as in 0.5.0 (unchanged real forward and first-derivative
  results; complex batched CG and higher derivatives reflect the fixes above);
  callers who need a tighter stop can now pass `rtol=1e-10` (matching
  single-solve `spsolve`) or `rtol=0.0` (to stop on `atol` alone), as
  documented in docstrings and EN/zh performance tips.

### Changed

- Restructured the performance tips guide (EN and zh) into lookup tables
  (backend selection, preconditioners, troubleshooting) with the v0.5.0
  iterative stopping criterion, while keeping the `factorize`, `CUDSS_CACHE`,
  `CudssOptions`, and `check_residual` guidance.
- Disambiguated the large-scale (H200 / EPYC) and per-op (Ryzen 7 255 /
  RTX 4070 Ti SUPER / Radeon 780M) benchmark environments and embedded the
  linear-solve backend comparison figure in `benchmarks.rst` (EN and zh).
- Compressed the benchmark PNG figures (~58% smaller, 4.15 MB to 1.74 MB) and
  added `benchmarks/optimize_figures.sh`.

### Fixed

- **Multi-process distributed tests: macOS Gloo rendezvous hang, concurrent
  port clashes, orphaned children, and intermittent Linux `SIGABRT` (-6) on
  exit.** Single-machine Gloo tests previously relied on hardcoded
  `MASTER_PORT` values (with duplicates across files), left
  `GLOO_SOCKET_IFNAME` unset (allowing Gloo to bind the first address returned
  by `getaddrinfo(socket.gethostname())`, which can be a non-loopback
  interface where the macOS Application Firewall stalls incoming traffic after
  TCP connect for unsigned or ad-hoc-signed Python builds such as `uv`-managed
  Python), omitted `SIGKILL` escalation on timeout (leaving orphaned ranks that
  blocked `pytest` in `Py_FinalizeEx`), and let test child processes run
  `Py_FinalizeEx` while PyTorch's `ProcessGroupGloo` background `runLoop`
  threads were still alive past `dist.destroy_process_group()` due to retained
  `DTensor` references (`pytorch/pytorch#179238`, fix pending in
  `pytorch/pytorch#205282`), causing intermittent `SIGABRT` (`-6`,
  `terminate called without an active exception`) on Linux with PyTorch
  2.10–2.16 and Python < 3.14. All 20 multi-process distributed test modules
  now share `tests/_mp_helpers.py`: loopback `GLOO_SOCKET_IFNAME` (`lo0`/`lo`),
  per-run isolated `FileStore` directories, a shared hard deadline with
  fast-fail and guaranteed `terminate()`/`kill()` cleanup, and orderly
  `dist.barrier()` + `dist.destroy_process_group()` + `gc.collect()` followed
  by IPC queue / stdio flush and `os._exit()` in spawned test children so
  `Py_FinalizeEx` never races surviving Gloo threads. Updated
  `examples/distributed/launch.sh` and the distributed scaling guides (EN/ZH)
  to use explicit loopback `--master_addr=127.0.0.1 --master_port=...` with
  loopback `GLOO_SOCKET_IFNAME` (replacing `torchrun --standalone`, which
  already hung on macOS when `socket.getfqdn()` did not resolve) and to
  document the upstream Linux Gloo teardown caveat honestly.
- Updated legacy `DSparseTensor(val, row, col, ..., num_partitions=...)` and
  `solve_all` / `scatter_local` / `gather_global` / `halo_exchange_local`
  examples in `introduction.rst` and `examples.rst` (EN and zh) to the
  shipped `DSparseTensor.partition` / `scatter` / `solve` / `full_tensor` API.
- Pre-rendered the distributed halo-exchange diagram in `dsparse_tensor.rst`
  (EN and zh) to a static SVG (`docs/images/halo_exchange.svg`) so it renders
  without a build-time Graphviz `dot` dependency.
- Fixed short RST heading underlines in `backends.rst` (EN and zh), broken
  RST inline markup across the Chinese documentation, the missing second
  author in the `introduction.rst` BibTeX entries, the stray `x = ` in the
  `zh/index.rst` contact email, overstated multi-GPU scale claims in
  `zh/index.rst`, and redundant figure caption text in `operations.rst`.

### Known issues

- **Distributed Krylov and Newton solvers do not warn on non-convergence, and
  `solve(D, b, return_info=True)` always reports `converged=True`.** None of
  the distributed Shard(0) Krylov solvers (`cg_shard`, `bicgstab_shard`,
  `gmres_shard`, and `minres_shard` since **v0.3.1**; `gmres_shard_op`,
  `lsqr_shard`, and `lsmr_shard` since **v0.3.2**) emit a warning when they
  stop at `maxiter` without reaching tolerance, `newton_shard` (since
  **v0.3.2**) likewise stops at `max_iter` without warning, and
  `torch_sla.solve(D, b, return_info=True)` on a distributed `DSparseTensor`
  (since **v0.3.1**) returns `SolveInfo(iter_count=0, residual=float("nan"),
  converged=True, ...)` regardless of whether the solver converged. Check the
  residual `D @ x - b` (or nonlinear residual) directly when convergence
  matters.
- **STRUMPACK and Cholesky `logdet` changes were tested against stand-ins, not
  against the optional compiled packages.** The STRUMPACK complex `TypeError`
  guard and single-factorization batched backward were verified against
  `torch-strumpack`'s source (`sparsexlab/torch-strumpack@4ab4cde`) and a
  module-boundary stand-in in the test suite, not against a compiled
  `torch-strumpack` wheel. Likewise, the complex `logdet(method="cholesky")`
  real-dtype fix was verified against a stand-in for `scikit-sparse`
  (`sksparse.cholmod`), not against the real `scikit-sparse` package.
- **Distributed solvers were not run on a real multi-GPU machine for this
  release.** Multi-process distributed tests ran on CPU (Gloo); real multi-GPU
  (NCCL) execution was not exercised for v0.5.1.

## [0.5.0] - 2026-12-22

Minor release adding reusable algebraic multigrid preconditioners
(`torch_sla.amg` / `AMGPreconditioner`, including systems AMG with
`block_size` and `near_null_space`), memory-bounded Galerkin triple products
(`torch_sla.galerkin_product`), the optional Intel oneMKL PARDISO Cholesky
backend (`backend="pardiso"`), callable preconditioners for the PyTorch
backend's Krylov solvers, real iteration counts in `SolveInfo`, and a
bisection line search for the Newton solvers. It also makes the PyAMG V-cycle
a fixed symmetric positive definite linear operator, fixes second derivatives
for PyTorch and PyAMG solves, and replaces lossy fingerprinting in
`SOLVER_CACHE` with exact matrix matching.

### Upgrading from 0.4.2

The changes below affect defaults, numerical results, diagnostics, or error
behaviour for existing callers:

- **The PyAMG V-cycle is now a fixed symmetric positive definite linear map
  with l1-Jacobi smoothing and deterministic setup** (`backend="pyamg"`,
  `preconditioner="amg"`, `PyAMGHierarchy`, `pyamg_preconditioner`).
  Numerical results and iteration counts change relative to 0.4.2:
  - The smoother default is l1-Jacobi (`diag(sum_j |a_ij|)`, Baker, Falgout,
    Kolev and Yang, SIAM J. Sci. Comput. 33, 2011) with weight `4/3` instead
    of point Jacobi with weight `2/3`. The spectrum of `D^{-1} A_l` lies in
    `(0, 1]` for every symmetric positive definite matrix, so the smoother
    converges and the cycle is positive definite without an eigenvalue
    estimate -- fixing stalls on high-order stiffness matrices where point
    Jacobi diverged (eigenvalues of `B A` down to -4.3 for Q4 in 3-D and -19
    for Q6 in 2-D; Q4 in 3-D at 59 k unknowns failed to converge in 2000
    iterations, now 216). On the interior rows of standard Laplacian stencils
    the two sweeps are identical, so CG with `preconditioner="amg"` takes the
    same iterations on Poisson 2-D and 3-D, anisotropic diffusion, and
    coefficient jumps of 1e6 in 2-D and 3-D (1 M unknowns each: 8, 11, 22, 16
    and 33) in 20 to 25 % less time (one product with the level matrix less
    per level and cycle, no least-squares solve; AMD EPYC 7H12, 16 threads,
    `benchmarks/solvers/benchmark_pyamg_cycle.py`); on high-order matrices
    where point Jacobi happens to converge, l1-Jacobi can take more
    iterations (Q4 in 2-D, 261 k unknowns: 1470 against 1228).
  - The coarsest level is inverted once at setup (from its Cholesky factor, a
    scaled eigendecomposition pseudo-inverse for singular coarsest matrices
    such as pure Neumann conditions, or SciPy's SuperLU above 4096 rows)
    instead of calling `torch.linalg.lstsq` on every cycle (which varied
    between calls with Intel MKL), making the cycle a fixed linear map
    (bitwise repeatable on the CPU; on CUDA up to the round-off of the sparse
    products).
  - PyAMG setup now seeds NumPy's legacy global RNG (`seed=0`, serialized
    under a lock so concurrent seeded setups produce identical hierarchies and
    restore the caller's random sequence afterwards; threads drawing from
    NumPy's legacy global state outside a setup still interleave with it).
    Previously two setups of the same matrix gave different hierarchies
    (smoothed aggregation cycles differing by about 5e-4 relative).
  - *Previous behaviour*: pass `smoother="jacobi"` (default weight `2/3`, or
    `omega=...`) and `seed=None` to `PyAMGHierarchy.from_scipy_csr` /
    `from_coo`, `pyamg_solve`, `pyamg_preconditioner`, or
    `torch_sla.amg(..., backend="pyamg")` to match 0.4.2 to machine precision
    (`~1e-15` relative on nonsingular SPD matrices, not bitwise, because the
    per-cycle `torch.linalg.lstsq` coarse solve is not restored and cannot be
    restored on singular coarsest matrices). In `solve`,
    `PreconditionerConfig(kind="amg", amg_smoother="jacobi")` restores the
    smoother only (it has no `seed` option and uses `seed=0`).
- **`amgx_backend.amgx_preconditioner` with its defaults now applies the
  fixed V-cycle of `amg(A, backend="amgx")`** (`torch_sla.multigrid.AMGX_CONFIG`:
  classical AMG with l1-Jacobi smoothing and no residual-based stopping).
  Previously it used torch-amgx's preset, which stopped once the absolute
  residual fell below `tol=1e-3` (returning zero for smaller right-hand
  sides) with AmgX's default smoother: not a linear map, and indefinite on
  high-order matrices (eigenvalues of `B A` down to -3.7 for Q4 elements in
  3-D, 1331 unknowns); CG to a relative residual of 1e-8 did not converge in
  1000 iterations on Poisson 3-D (10^6 unknowns) and Q4 elements in 3-D
  (29 791 and 1331 unknowns), and now takes 13, 34 and 28 iterations (RTX
  4090, float64).
  *Previous behaviour*: pass explicit `tol=1e-3` or `maxiter=1`, or a
  non-default `method` or `preconditioner`, or a literal AmgX configuration
  string as `method` (these follow torch-amgx's preset as in 0.4.2).
- **`PreconditionerConfig` AMG fields are now honoured, and its defaults
  changed.** With `kind="amg"`, `amg_coarsening` (`"classical"`,
  `"smoothed_aggregation"`), `amg_strength`, and `amg_smoother`
  (`"l1_jacobi"`, `"jacobi"`) now set the hierarchy of the PyTorch backend's
  AMG preconditioner (`PreconditionerConfig.amg_options()`; they were
  silently ignored in 0.4.2). `amg_smoother` now defaults to `None`
  (l1-Jacobi) instead of `"gauss_seidel"`, which was never implemented and is
  now deprecated (ignored with a `FutureWarning`; will be rejected in a
  future release). `amg_strength` now defaults to `None` (the default
  strength of the coarsening, as in `torch_sla.amg`: 0.25 for classical, 0
  for smoothed aggregation) instead of `0.25`. The default coarsening and
  strength (classical, 0.25) are unchanged. `amg_options()` now raises
  `ValueError` for an unknown `amg_coarsening` or `amg_smoother` string or an
  `amg_strength` that is not a non-negative number (all silently ignored in
  0.4.2), also when PyAMG is missing and `solve` falls back to its two-level
  AMG.
  *Previous behaviour*: pass
  `PreconditionerConfig(kind="amg", amg_smoother="jacobi", amg_strength=0.25)`
  to match 0.4.2 CG+AMG to `~1e-15` relative on nonsingular SPD matrices
  (not bitwise, because `seed=0` and the fixed coarse inverse remain active;
  ignoring non-default AMG fields as 0.4.2 did cannot be restored).
- **Complex matrices with PyAMG Ruge-Stuben now raise `TypeError` up front.**
  PyAMG's Ruge-Stuben coarsening is real only (in 0.4.2 it raised inside
  PyAMG's C++ code when coarsening, or silently dropped imaginary parts on
  small matrices). `PyAMGHierarchy.from_scipy_csr` also builds the levels of
  a complex matrix in `complex128` by default (they were `float64`, without
  the imaginary part) and refuses a real `dtype` with `TypeError`.
  *Previous behaviour*: cannot be restored; use
  `method="smoothed_aggregation"` (with a complex dtype, the default) for
  complex matrices.
- **`SolveInfo.iter_count` is now real and `SolveInfo.converged` is the
  solver loop's verdict**, while `SolveInfo.residual` remains the true
  residual `||b - A x||_2` computed after the solve. For the PyTorch
  backend's iterative methods, PyAMG, and SciPy's Krylov methods,
  `iter_count` now reports the loop's iteration count (it was always `0` in
  0.4.2); `converged` likewise comes from the loop itself, except for
  PyTorch's `lsqr` and `lsmr` (which still use the post-hoc residual check).
  For SciPy's Krylov methods `converged` is SciPy's `info == 0` (`cg`,
  `bicgstab`, `gmres`, `lgmres`, and `qmr` stop at SciPy's default relative
  tolerance `1e-5`, while `minres` receives `rtol=atol`, default `1e-10`),
  instead of comparing `residual < max(atol, rtol * ||b||)` with `solve`'s
  `rtol` (default `1e-6`), which could mark a converged SciPy solve as not
  converged.
  *Previous behaviour*: evaluate
  `info.residual == info.residual and info.residual < max(atol, rtol * b.norm().item())`
  (using `rtol = 1e-6` when omitted) to reproduce the exact 0.4.2 boolean
  check (when the solution `x` is unchanged, `info.residual` is bitwise
  identical).
- **`solve(..., rtol=..., x0=...)` and `SolverConfig(rtol=...)` now take
  effect on the PyTorch backend.** Previously `rtol` was replaced by `1e-10`
  (which stays the default) and `x0` was ignored; `x0` must now have the
  shape of `b`.
  *Previous behaviour*: omit `rtol` and `x0` (or pass `rtol=1e-10`,
  `x0=None`) in `solve` and `SolverConfig`; for well-conditioned solves this
  matches 0.4.2 bitwise.
- **Second derivatives (`create_graph=True`) through SciPy solves now raise
  `RuntimeError`** instead of silently returning second derivatives without
  the terms through the adjoint solve (50–100 % off). The backward pass of
  the PyTorch backend and of PyAMG now solves the adjoint system with its own
  differentiable solve, so second derivatives come from the adjoint method
  for every method and preconditioner (in 0.4.2 the PyTorch backend
  differentiated through the solver iterations -- raising an internal
  `RuntimeError` for CG and for GMRES with respect to the matrix values, and
  producing inaccurate second derivatives for MINRES on ill-conditioned
  matrices -- while PyAMG's left out the terms through the matrix values,
  30–60 % off). At
  a stationary point of the loss (`dL/dx = 0`, as at the minimum of a
  least-squares loss) and for zero columns of an `[n, K]` right-hand side,
  second derivatives were zero and third derivatives NaN because the
  unit-norm scaling of the adjoint's right-hand side (0.3.3) was
  differentiated with it; the scale is now a constant and first derivatives
  are unchanged. The other backends (cuDSS, AmgX, STRUMPACK) do not support
  second derivatives yet.
  *Previous behaviour*: the 0.4.2 SciPy second-derivative numbers cannot be
  restored; switch to `backend="pytorch"`, `backend="pyamg"`, or
  `SparseTensor.factorize()` when second derivatives are needed.
- **`SOLVER_CACHE` (PyAMG and AmgX setup cache) now compares every value and
  index exactly** and keeps hierarchies and solvers per CUDA device.
  `solver_cache.make_key` previously fingerprinted matrices from 5 sampled
  indices, 4 sampled real values, and `|val.real|.sum()`, so two matrices
  sharing the same sparsity pattern and sampled entries (swapped interior
  diagonals, complex matrices differing only in imaginary parts, sign-flipped
  off-diagonal entries, or in-place edits preserving the sum of magnitudes)
  or the same matrix on a second GPU collided and silently reused a stale
  hierarchy/solver and matrix. `SOLVER_CACHE` is now thread-safe (`RLock`)
  and reuses an entry only when shape, entry count, value/index dtypes,
  devices, sparsity pattern, and **all** values match exactly: every cache
  hit confirms `val`, `row`, and `col` element-wise via `torch.equal` against
  private detached contiguous copies taken before `build()` (never retaining
  autograd graphs, evicted with the existing LRU `max_size=8`), detecting
  ordinary in-place edits, `.data` writes/reassignments, and shared NumPy
  buffer edits alike (weak references only prioritise candidate order within
  a bucket). On CPU at `1e6` non-zeros (Apple Silicon, PyTorch 2.16), a
  same-object cache hit takes `541 us` vs `588 us` in 0.4.2 in `float64` and
  `520 us` vs `295 us` in `float32`, while on CUDA it replaces 15 host reads
  with at most 3. (AmgX 2.5 itself works on one GPU per process; see the
  documentation.)
  *Previous behaviour*: cannot be restored; there is no opt-in to the old
  lossy fingerprinting and no flag to disable `SOLVER_CACHE` (its public
  surface is `clear()`, `stats()`, `set_max_size()` with `max_size >= 1`,
  `len()`, and `in`; call `SOLVER_CACHE.clear()` to drop cached entries, or
  use `torch_sla.amg` / `pyamg_solve(..., hierarchy=...)` to manage a
  hierarchy outside the cache).
- **Stricter input validation:**
  - `line_search` in `vi_solve`, `nonlinear_solve`,
    `SparseTensor.nonlinear_solve`, and `DSparseTensor.nonlinear_solve` now
    rejects anything other than `bool`, `None`, `"backtracking"`, or
    `"bisection"` with `ValueError` (integers such as `1` were previously
    taken as truthy).
  - `solve` and `spsolve` now raise `ValueError` (pointing to
    `SparseTensor.solve`) instead of `AssertionError` for a batched
    `SparseTensor`.
  - *Previous behaviour*: pass `bool`, `None`, or `"backtracking"` for
    `line_search` (bitwise identical to 0.4.2; integer flags such as `1`
    cannot be restored), and call `SparseTensor.solve` for batched tensors
    (bitwise identical; `AssertionError` cannot be restored).

Further behaviour fixes -- PyTorch breakdown and `b = 0` handling (no longer
returning NaN), non-convergence warnings for PyAMG forward solves and PyTorch
/ PyAMG / SciPy-Krylov adjoint solves, and `ValueError` for negative
`PyAMGHierarchy` smoothing sweep counts -- are listed under `Changed` and
`Fixed` below.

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
- **`torch_sla.galerkin_product(A, P, R=None, *, max_products=None)`**: the
  Galerkin product `P^H A P` (`P^T A P` for a real `P`), or `R A P`, of
  `SparseTensor`s with bounded memory -- the coarse matrix of a multigrid
  method or the matrix of an auxiliary-space preconditioner (the use case of
  TensorMesh PR #136). On a GPU, torch's sparse-sparse product (cuSPARSE's
  SpGEMM) holds all its intermediate products at once, about 32 bytes each in
  double precision; `galerkin_product` takes the rows of `P^H` in blocks of at
  most `2**26` intermediate products (about 2 GiB), fewer if half the free
  memory holds fewer, counted from the row lengths, and splits a block that
  runs out of memory all the same (CUDA out of memory, or cuSPARSE's
  `INSUFFICIENT_RESOURCES`) in two. On the CPU the
  product is taken at once. The entries are those of `P.H() @ (A @ P)` up to
  round-off, sorted and without duplicates; the result is not symmetrised.
  Differentiable with respect to the values of `A`, `P` and `R`.
- **PARDISO backend: sparse Cholesky on the CPU** (`backend="pardiso"`, optional).
  `A.solve(b, backend="pardiso")`, `spsolve(..., backend="pardiso")` and
  `A.factorize(backend="pardiso")` factorise a symmetric / Hermitian positive
  definite matrix with the supernodal Cholesky of Intel oneMKL PARDISO (nested
  dissection ordering) and reuse the factors for every right-hand side, the
  adjoint solve and the backward pass; `refactor()` reruns the numerical
  factorization only. Real and complex, double and single precision. MKL's
  `pardiso_64` is called through `ctypes` (nothing compiled); it needs Intel's
  `mkl` package (`pip install torch-sla[pardiso]`; Linux x86_64 and Windows
  wheels, Windows untested) and is never chosen by `backend="auto"`. The
  matrix is checked to be symmetric / Hermitian entry by entry in the units of
  the diagonal, `|a_ij - conj(a_ji)| <= sqrt(eps) sqrt(|a_ii a_jj|)`
  (`ValueError`); one that is not positive definite raises the new
  `torch_sla.PardisoError`, or falls back to SuperLU with
  `on_failure="fallback"`. PARDISO runs on MKL's OpenMP threads -- with
  PyTorch on Linux the GNU OpenMP runtime PyTorch uses, so
  `torch.set_num_threads` also sets PARDISO's thread count -- and each
  factorization keeps the thread count of its analysis (a numerical
  factorization on fewer threads crashed MKL 2026.3).
  `torch_sla.is_pardiso_available()`;
  `benchmarks/solvers/benchmark_pardiso_cholesky.py` compares it with SuperLU
  (16 cores, a 3-D Q1 finite-element matrix of 103 823 rows: 0.94 s and
  0.7 GiB against 152 s and 9.0 GiB).
- **`torch_sla.amg(A, backend="auto" | "pyamg" | "amgx", **options)`**: algebraic
  multigrid set up once and returned as a preconditioner object,
  `AMGPreconditioner`, whose call `z = M(r)` applies one fixed V-cycle to a
  vector or a block of vectors on the device and in the dtype of `A`. With the
  defaults of both backends the cycle is symmetric positive definite for every
  symmetric positive definite matrix, a preconditioner for conjugate gradients
  that serves any number of solves. `backend="auto"` takes AmgX for a CUDA
  matrix when torch-amgx is installed, PyAMG otherwise. PyAMG options: `method`
  (`"ruge_stuben"`, `"smoothed_aggregation"`), `strength` (a threshold or a
  PyAMG strength option), `max_levels`, `max_coarse`, `smoother`, `omega`,
  `sweeps`, `seed` and PyAMG's own setup options (`CF`, `B`,
  ...). AmgX: `config`, a
  dict of entries that update the default solver block
  `torch_sla.multigrid.AMGX_CONFIG` (one cycle of classical AMG with PMIS
  coarsening, distance-two interpolation and l1-Jacobi smoothing, no
  residual-based stopping) or a complete AmgX configuration. `free()`, a `with`
  block or the last reference releases the hierarchy (the object is not kept in
  `SOLVER_CACHE`); `info()` reports the levels, their entries, the operator and
  grid complexities and the setup time. Matrices of dtype float32, float64,
  complex64 and complex128 (others raise `TypeError` before the setup); the
  object cannot be pickled or copied (`TypeError`: set up another one).
  `solve(..., backend="pytorch", preconditioner="amg")` builds the same
  object. Motivated by the
  auxiliary-space preconditioners (AMS, ADS) of TensorMesh, which apply such
  cycles to their auxiliary matrices.
- **Systems AMG: `torch_sla.amg(A, block_size=b, near_null_space=B)`** for a
  system of PDEs with `b` unknowns per node, numbered node by node (linear
  elasticity, vector Laplacians): smoothed aggregation of whole nodes (PyAMG,
  with the matrix in block sparse row form) whose interpolation reproduces the
  `[n, m]` near-null space `B` exactly (Vaněk, Mandel and Brezina, Computing
  56, 1996), by default the constant vector of each component; `B=`, PyAMG's
  name, is an alias. The options select smoothed aggregation and the PyAMG
  backend, with `backend="auto"` also for a CUDA matrix, and the cycle stays
  symmetric positive definite. On 3-D linear elasticity (trilinear hexahedra,
  1944 to 345 744 unknowns) CG with it takes 24 to 29 iterations with the
  rigid-body modes, against 72 to 424 with classical AMG of each component and
  81 to 447 with scalar smoothed aggregation
  (`benchmarks/solvers/benchmark_systems_amg.py`, which also has vector
  Laplacians with coefficient jumps). `backend="amgx"` raises
  `NotImplementedError` for these options: torch-amgx uploads every matrix and
  vector with AmgX block size 1 (`block_dimx = block_dimy = 1` in
  `AMGX_matrix_upload_all`, `block_dim = 1` in `AMGX_vector_upload`), and
  AmgX takes no near-null space; it takes their defaults (`block_size=1`,
  `near_null_space=None`, `B=None`). A complex near-null space for a real
  matrix raises `TypeError` (its imaginary part would be dropped). A matrix
  numbered component by component is accepted but gives a poor hierarchy
  (3-D elasticity: 32 and 50 iterations against 24 and 26 at 1944 and
  13 872 unknowns); the documentation says to permute it first.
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
- **New `SolveInfo` diagnostic fields** (also populated in the `info` dict of
  `spsolve`): `breakdown` (why a PyTorch-backend iteration stopped early),
  `residual_norms` (the iteration residual norms of PyTorch-backend CG for a
  single right-hand side), and `adjoint_iter_count`, `adjoint_converged`,
  `adjoint_breakdown` (filled in by the backward pass).
- `spsolve` takes `rtol` and `x0` (for the PyTorch backend's iterative
  methods).
- `adjoint_rtol` in `solve`, `spsolve` and `SolverConfig`: the relative
  tolerance of the PyTorch backend's adjoint solve, instead of
  `max(atol, rtol)` relative to `||dL/dx||` (the default, unchanged). The
  absolute `atol` of the forward solve has the units of `b`; with
  `||b|| = 1e8`, `atol = 1e-4` and `rtol = 1e-12` the default stopped the
  adjoint CG after 19 iterations and the gradients were 8e-5 off, with
  `adjoint_rtol=1e-12` after 39 and 3e-13.
- **Simulated-GPU CUDA test suite**: `pytest -m cuda` marker (registered in
  `pyproject.toml` and applied automatically in `tests/conftest.py`) and a
  GitHub Actions workflow (`.github/workflows/gpu-sim.yml`) that runs the
  CUDA tests on a simulated NVIDIA H100 via PantheonSim.

### Changed

- `SparseTensor @ SparseTensor` no longer sorts (coalesces) an operand whose
  entries are sorted by row and column already, without duplicates -- the
  result of a product, or a matrix that comes from CSR -- which one pass over
  its indices tells. The results and gradients are bitwise the same.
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
- An adjoint solve that does not converge warns as such ("the adjoint solve of
  the backward pass ... did not converge"), on the PyTorch backend, PyAMG
  (which did not warn at all) and SciPy's Krylov methods; PyAMG warns as well
  when its forward solve does not converge.

### Fixed

- **A singular coarsest level no longer makes the PyAMG V-cycle indefinite.**
  Under pure Neumann conditions with a coefficient jump the Galerkin products
  cancel large entries, and the zero eigenvalue of the coarsest matrix comes
  out at their round-off, of either sign (a coefficient of 1e6 on a
  checkerboard, 144 unknowns: -3.5e-10, against entries of order 10). The
  least-squares solve of 0.4.2 kept it: the cycle was indefinite (an
  eigenvalue of -3e10), and PCG stalled at a relative residual of 1e-6 to
  3e-6. The coarsest matrix is now scaled by its
  diagonal, and an eigenvalue of either sign is dropped when it is below the
  round-off of its own Galerkin product, which accounts for the cancellation:
  `n eps (s|v|)^T |R| |A| |P| (s|v|)` for its eigenvector `v` and the scaling
  `s`, over the levels (a few products with vectors). The cycle is positive
  definite and PCG converges (11 iterations to 1e-8, 13 to 1e-10). Judged by
  its own eigenvector, a small genuine eigenvalue is kept, such as those of a
  region of large coefficients (1e-8 after the scaling, at a contrast of
  1e8, against a round-off of 1e-12). Above 4096 rows SuperLU factors the
  scaled matrix, and only a scaled singular value at the round-off sends it
  to the dense path: a nonsingular matrix with a large diagonal contrast is
  no longer taken for singular (the inverse zeroed its small rows, and
  SuperLU was replaced by a dense pseudo-inverse). An indefinite coarsest
  matrix, that of an indefinite problem for GMRES or BiCGStab, is inverted
  as before, now with a warning that the cycle is not positive definite.
- `PyAMGHierarchy` with `smoother="jacobi"` divides by the complex diagonal of
  a complex matrix (its imaginary part was dropped). A negative
  `num_pre_smooth` or `num_post_smooth` raises `ValueError` (it ran no sweep),
  and `PyAMGHierarchy.from_coo` takes a lazy conjugate view such as
  `val.conj()`, which `.numpy()` refused.
- The PyAMG V-cycle takes a block of vectors `[n, k]`, so the CG of `solve`
  with several right-hand sides and `preconditioner="amg"` works (it raised
  `ValueError`).
- `pyamg_hierarchy_preconditioner` passes its keyword arguments on to the
  hierarchy instead of dropping them.
- AmgX solvers are set up on the device of the matrix; torch-sla's AmgX backend
  bound them to `cuda:0` whatever the device.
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
