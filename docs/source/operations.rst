Operations
==========

This is the per-operation reference. Operations are grouped by category;
each entry gives the signature, a one-line summary, a runnable example, an
input/output visualization, which class(es) it is available on, the API link,
and -- where measured -- a scaling plot. The two classes that carry these
operations are :class:`~torch_sla.SparseTensor` (single process, see
:doc:`sparse_tensor`) and :class:`~torch_sla.DSparseTensor` (distributed, see
:doc:`dsparse_tensor`).

Throughout, ``A`` is a sparse matrix built from a 2D Poisson stencil; its
sparsity pattern looks like:

.. figure:: ../../assets/examples/spy_poisson_50x50.png
   :width: 50%
   :align: center

   ``A.spy()`` for a 50×50 grid (2,500 DOF) -- the banded 5-point stencil.

Scaling plots come from the per-op harness in ``benchmarks/scaling/ops/`` (run
all of them with ``run_all.py``). Each plot is stamped with the exact device it
was measured on -- **CPU = AMD Ryzen 7 255 w/ Radeon 780M, CUDA = NVIDIA RTX
4070 Ti SUPER**, both ``float64``, eager (no ``torch.compile``) -- in a caption
under the figure, so there is never any ambiguity about *where* a number came
from. For every **differentiable** operation (solve, eigsh, svd, det, logdet,
norm, condition_number, matvec, nonlinear_solve) the plot shows **two curves**:
the forward pass and the backward (gradient) pass, timed separately with CUDA
synchronization. The backward curve makes the cost of the adjoint / autograd
graph visible relative to forward -- for the implicit solves it tracks forward
(the O(1)-node adjoint), while ``det`` shows the expected dense-adjoint blow-up.
The raw ``(dof, forward, backward)`` rows behind each plot are saved next to the
PNG as ``<op>_scaling.json`` with the device label. See :doc:`benchmarks` for the
full methodology and the large-scale single-/multi-GPU numbers, and
:doc:`backends` for the multi-backend solve comparison and accuracy plots.

The per-op figures inlined under each operation below are the **CPU** runs. The
same harness run on the **CUDA** device (``run_all.py --device cuda``, RTX 4070
Ti SUPER) produces the matching GPU forward+backward curves below; each carries
its own ``CUDA: NVIDIA GeForce RTX 4070 Ti SUPER`` caption.

.. list-table:: CUDA (RTX 4070 Ti SUPER, float64, eager) -- forward + backward
   :widths: 50 50
   :class: borderless

   * - .. image:: ../../assets/benchmarks/cuda/cg_scaling.png
          :width: 100%
     - .. image:: ../../assets/benchmarks/cuda/logdet_scaling.png
          :width: 100%
   * - .. image:: ../../assets/benchmarks/cuda/spmv_scaling.png
          :width: 100%
     - .. image:: ../../assets/benchmarks/cuda/matmat_scaling.png
          :width: 100%
   * - .. image:: ../../assets/benchmarks/cuda/norm_scaling.png
          :width: 100%
     - .. image:: ../../assets/benchmarks/cuda/transpose_scaling.png
          :width: 100%

On this shared Windows GPU box the direct/eigen ops (``cudss``, ``lu``, ``det``,
``eigsh``) and the large nonlinear solve were not captured in the same pass --
the GPU context became unstable after a large-DOF out-of-memory and would not
recover without a reboot; rather than fabricate numbers those CUDA points are
omitted (the CPU plots cover them, and the GPU solve direct path is exercised in
:doc:`backends`). The differentiable CUDA ops above (``cg``, ``logdet``,
``spmv``, ``norm``) all show the forward and backward curves.

----

Linear solves
-------------

.. _op-solve:

solve
~~~~~

``A.solve(b, *, backend='auto', method='auto', **kwargs) -> x``

Solve :math:`Ax = b` for ``x``, auto-selecting a direct (LU/Cholesky) or
iterative (CG/BiCGStab/GMRES) backend from the device and matrix type.

**Example**

.. code-block:: python

   import torch
   import torch_sla
   from torch_sla import SparseTensor

   dense = torch.tensor([[ 4.0, -1.0,  0.0],
                         [-1.0,  4.0, -1.0],
                         [ 0.0, -1.0,  4.0]], dtype=torch.float64)
   A = SparseTensor.from_dense(dense)
   b = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)

   x = A.solve(b)                      # auto: scipy+lu on CPU, cudss on GPU
   x = torch_sla.solve(A, b, backend='pytorch', method='cg',
                       preconditioner='jacobi')    # or a callable r -> z
   x = A.solve(b, matrix_type='spd')   # A is known to be SPD: nothing is inspected

``method='auto'`` inspects the matrix (:ref:`symmetry and positive definiteness
<op-predicates>`) to choose the method. Where you know what the matrix is, say so
with ``matrix_type`` (``'general'``, ``'symmetric'``, ``'spd'``, ``'hermitian'`` or
``'hpd'``): nothing is inspected then, and a named method skips the inspection as
well. On a GPU the inspection costs up to a few milliseconds per call.

Gradients flow through the solve via the adjoint method (O(1) graph nodes),
either by setting ``requires_grad`` on the values or via the functional
:func:`~torch_sla.spsolve`.

**Input / output visualization**

``A.spy()`` shows the operator; the solve maps the right-hand side ``b`` to the
solution ``x = A⁻¹b``. For an SPD system the CG residual decays as below.

.. figure:: ../../assets/examples/cg_convergence.png
   :width: 60%
   :align: center

   CG convergence for 2D Poisson systems of increasing size.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.DSparseTensor` (see :ref:`op-distributed-solve`).

**API** :meth:`~torch_sla.SparseTensor.solve`, functional
:func:`~torch_sla.spsolve`.

**Scaling**

.. figure:: ../../assets/benchmarks/cg_scaling.png
   :alt: CG solve scaling, forward and backward
   :width: 80%
   :align: center

   Forward solve and backward (adjoint gradient) pass vs DOF on CPU. The
   backward curve tracks the forward one (the adjoint adds O(1) graph nodes,
   independent of the CG iteration count). Device label is in the caption under
   the figure; per-backend timing and accuracy are in :doc:`backends`.

----

.. _op-solve-batch:

solve_batch
~~~~~~~~~~~

``A.solve_batch(val_batch, b_batch, **kwargs) -> x_batch``

Solve many systems that share one sparsity pattern but differ in values and/or
right-hand sides, reusing a single symbolic factorization.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, shape)

   val_batch = torch.stack([val * (1.0 + 0.01 * t) for t in range(100)])  # [100, nnz]
   b_batch   = torch.randn(100, n, dtype=torch.float64)                   # [100, n]

   x_batch = A.solve_batch(val_batch, b_batch)                            # [100, n]

A leading batch dimension on the tensor itself (shape ``[B, n, n]``) works the
same way through ``A.solve(b)``.

**Input / output visualization** Each batch element shares the ``A.spy()``
pattern above; only the non-zero values change between elements.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.DSparseTensor` (``BatchShard`` layout).

**API** :meth:`~torch_sla.SparseTensor.solve_batch`.

**Scaling**

.. image:: ../../assets/benchmarks/solve_batch_scaling.png
   :alt: solve_batch scaling
   :width: 80%
   :align: center

----

.. _op-lu:

lu
~~

``A.lu(**kwargs) -> LUFactorization``

Compute and cache an LU factorization so repeated solves with the same matrix
skip refactorization -- forward/back substitution only.

On the CPU this is SciPy's SuperLU wrapped in a
:class:`~torch_sla.LUFactorization`, whose ``solve`` is not differentiable. On
CUDA ``A.lu()`` returns ``A.factorize(matrix_type="general")``, a
:class:`~torch_sla.SparseFactorization` with cuDSS factors. Code that must
behave the same on both devices, or needs gradients, calls :ref:`factorize
<op-factorize>` directly.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A  = SparseTensor(val, row, col, shape)
   lu = A.lu()                          # factorize once: O(nnz^1.5)

   for t in range(100):                 # each solve is cheap: O(nnz)
       x_t = lu.solve(compute_rhs(t))

**Input / output visualization** ``A.spy()`` shows the operator; the factors
``L`` and ``U`` retain its band plus fill-in.

**Available on** :class:`~torch_sla.SparseTensor`.

**API** :meth:`~torch_sla.SparseTensor.lu`, :class:`~torch_sla.LUFactorization`.

**Scaling**

.. image:: ../../assets/benchmarks/lu_scaling.png
   :alt: LU solve scaling
   :width: 80%
   :align: center

----

.. _op-factorize:

factorize
~~~~~~~~~

``A.factorize(matrix_type="auto", backend="auto") -> SparseFactorization``

Factorise once and keep the factors: cuDSS's on the GPU for a CUDA matrix,
SciPy's SuperLU for a CPU matrix, behind one interface. ``solve`` takes ``[N]``,
``[N, K]`` or (``batched=True``) ``[..., N]`` right-hand sides, real or complex
whatever the matrix, solves with ``A^H`` on ``adjoint=True`` and is
**differentiable** with respect to ``b`` and the matrix values (one solve with
the same factors gives both gradients). ``refactor`` takes new values of the
same pattern and runs the numeric factorization only.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, shape)        # CPU or CUDA
   with A.factorize() as fac:                    # analysis + factorization, once
       x = fac.solve(b)                          # [N] or [N, K]
       X = fac.solve(B, batched=True)            # [..., N]
       y = fac.solve(g, adjoint=True)            # A^H y = g
       fac.refactor(new_val)                     # same pattern, new values
       x2 = fac.solve(b)
       loss(x2).backward()                       # before the block is left

The factors are a snapshot: a backward pass through a solve whose factorization
was refactored or freed since raises ``RuntimeError``. ``matrix_type`` selects
LU, LDLᵀ, Cholesky or LDLᴴ on cuDSS (``"auto"`` detects it); SciPy always uses LU.

**Available on** :class:`~torch_sla.SparseTensor` (square, non-batched,
non-block; float32 / float64 / complex64 / complex128).

**API** :meth:`~torch_sla.SparseTensor.factorize`, :class:`~torch_sla.SparseFactorization`;
the implicit reuse behind ``solve`` is described in :ref:`cudss-plan-cache`.

----

Nonlinear
---------

.. _op-nonlinear-solve:

nonlinear_solve
~~~~~~~~~~~~~~~

``A.nonlinear_solve(residual_fn, u0, *params, method='newton', **kwargs) -> u``

Solve :math:`F(u, \theta) = 0` by Newton / Picard / Anderson iteration, with
adjoint gradients w.r.t. the parameters (O(1) graph nodes, independent of the
iteration count).

**Example**

.. code-block:: python

   import torch
   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n, n))

   def residual(u, A, f):               # F(u) = A u + u^2 - f
       return A @ u + u**2 - f

   f  = torch.randn(n, requires_grad=True)
   u0 = torch.zeros(n)

   u = A.nonlinear_solve(residual, u0, f, method='newton')
   u.sum().backward()                   # f.grad via the adjoint method

**Line search** ``line_search=True`` (the default, also ``"backtracking"``)
halves the Newton step until :math:`\|F\|` decreases. ``line_search="bisection"``
is the method of PETSc's ``SNESLINESEARCHBISECTION``: for a residual that is a
gradient, :math:`F = \nabla E`, it bisects on the directional derivative
:math:`F(u + \lambda\,du)\cdot du` for :math:`\lambda \in [0, 1]`, a
stationary point of :math:`E` along the Newton direction, and takes the full
step if the derivative does not change sign. It does not need :math:`\|F\|`
to decrease, which keeps Newton's method going on non-convex energies.
``line_search_kwargs={"rtol": 1e-8, "atol": 1e-6, "max_iter": 20}`` sets its
tolerances (relative to the derivative at :math:`\lambda = 0`, and to
:math:`\|du\|`) and the limit on the bisections; when the limit is reached
the last midpoint is taken and Newton goes on. If the derivative is NaN or
infinite at a trial step the iteration stops: with a warning, returning the
iterate before that step, or with a ``RuntimeError`` in
:func:`~torch_sla.vi_solve`.

**Input / output visualization** ``A.spy()`` shows the Jacobian's sparsity
pattern, which Newton reuses each iteration.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.DSparseTensor` (Shard(0) Newton, ``jac_diag_fn`` required).

**API** :meth:`~torch_sla.SparseTensor.nonlinear_solve`, functional
:func:`~torch_sla.nonlinear_solve`.

**Scaling**

.. figure:: ../../assets/benchmarks/nonlinear_solve_scaling.png
   :alt: nonlinear_solve scaling, forward and backward
   :width: 80%
   :align: center

   Forward Newton solve and backward (implicit-function adjoint) pass vs DOF on
   CPU. The adjoint differentiates the converged solution without unrolling the
   Newton iterations. Device label is in the caption under the figure.

----

.. _op-vi-solve:

vi_solve
~~~~~~~~

``vi_solve(residual_fn, u0, *params, lower=None, upper=None, jacobian_fn=None, **kwargs) -> u``

Solve :math:`F(u, \theta) = 0` subject to bounds :math:`l \le u \le r`: a
component may rest on a bound only where :math:`F` pushes it outwards
(:math:`F_i \ge 0` at :math:`l_i`, :math:`F_i \le 0` at :math:`r_i`). For
:math:`F = \nabla E` these are the KKT conditions of minimizing :math:`E`
under the bounds: obstacle and contact problems, damage and phase-field models
with irreversibility, bound-constrained optimization. Components with
:math:`l_i = r_i` are fixed, which imposes Dirichlet values. Gradients w.r.t.
the parameters and the bounds come from the adjoint method.

**Example** -- a membrane over an obstacle, :math:`-u'' = f`, :math:`u \ge \psi`:

.. code-block:: python

   import torch
   from torch_sla import SparseTensor, vi_solve

   A = SparseTensor(val, row, col, (n, n))      # 1D Laplacian / h^2
   f = torch.full((n,), -10.0, dtype=torch.float64, requires_grad=True)

   u, info = vi_solve(lambda u, f: A @ u - f, torch.zeros_like(f), f,
                      lower=-0.2, jacobian_fn=lambda u, f: A, return_info=True)
   info["active"]          # nodes resting on the obstacle
   u.sum().backward()      # f.grad vanishes on the contact set

**Algorithm** Reduced-space active-set Newton, the method of PETSc's
``SNESVINEWTONRSLS``: each iteration fixes the components that sit on a bound
with :math:`F` pointing outwards, takes a Newton step on the others and
projects onto the bounds. The fixed rows and columns of the Jacobian are
replaced by the identity instead of being removed, so every linear solve sees
the same sparsity pattern. Each iteration moves the active set by about one
layer where it is wrong, so start incremental problems from the previous
solution. Without ``jacobian_fn``, Jacobian-vector products from autograd
drive GMRES or CG.

**Line search** Full projected steps by default. ``line_search=True`` is a
projected backtracking on the residual norm over the inactive set;
``line_search="bisection"`` is the bisection of PETSc's
``SNESLINESEARCHBISECTION`` on the directional derivative
:math:`F(u_\lambda)\cdot d` along the projected path :math:`u_\lambda =
\mathrm{clip}(u + \lambda d)`, for :math:`F = \nabla E` (see
:ref:`nonlinear_solve <op-nonlinear-solve>`; options in
``line_search_kwargs``). The derivative is summed over the inactive set of
the trial point :math:`u_\lambda`, as in ``SNESVIComputeInactiveSetFtY``: a
component that the step has put on a bound, with :math:`F` pushing outwards,
is at rest and does not count. This is the line search to use for damage and
phase-field fracture, where the energy is not convex and the residual norm
need not decrease along a Newton step.

**Available on** functional :func:`~torch_sla.vi_solve`, with the Jacobian
given as a :class:`~torch_sla.SparseTensor`, a ``(val, row, col, shape)``
tuple, a torch sparse COO tensor, or not at all (matrix-free).

**API** :func:`~torch_sla.vi_solve`.

----

Eigen / spectral
----------------

.. _op-eigsh:

eigsh / eigs
~~~~~~~~~~~~

``A.eigsh(k=6, which='LM', return_eigenvectors=True) -> (w, V)``

Top-k eigenpairs of a symmetric/Hermitian matrix via LOBPCG/ARPACK
(:meth:`~torch_sla.SparseTensor.eigsh`); :meth:`~torch_sla.SparseTensor.eigs`
is the general (non-symmetric) counterpart. Eigenvalues are differentiable.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n, n))

   w, V = A.eigsh(k=6, which='LM')      # 6 largest, symmetric
   w, V = A.eigsh(k=6, which='SM')      # 6 smallest
   w, V = A.eigs(k=6)                   # general matrix

   w = w.requires_grad_(); w.sum().backward()   # gradients flow to the values

**Input / output visualization**

.. figure:: ../../assets/examples/eigenvalue_spectrum.png
   :width: 60%
   :align: center

   Eigenvalue spectrum of a 1D Laplacian (n=50); the 6 smallest computed by
   ``eigsh(which='SM')`` are highlighted.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.DSparseTensor` (see :ref:`op-distributed-eigsh`).

**API** :meth:`~torch_sla.SparseTensor.eigsh`,
:meth:`~torch_sla.SparseTensor.eigs`.

**Scaling**

.. figure:: ../../assets/benchmarks/eigsh_scaling.png
   :alt: eigsh scaling, forward and backward
   :width: 80%
   :align: center

   Forward eigensolve and backward (eigenvalue adjoint) pass vs DOF on CPU.
   Device label is in the caption under the figure.

----

.. _op-svd:

svd
~~~

``A.svd(k=6) -> (U, S, Vt)``

Truncated rank-k singular value decomposition, :math:`A \approx U_k \Sigma_k
V_k^T` -- the best rank-k approximation in Frobenius norm. Differentiable.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (m, n))

   U, S, Vt = A.svd(k=10)
   A_approx = U @ torch.diag(S) @ Vt
   error = (A.to_dense() - A_approx).norm() / A.norm('fro')

**Input / output visualization**

.. figure:: ../../assets/examples/svd_lowrank.png
   :width: 70%
   :align: center

   Left: singular-value spectrum (rapid decay past the true rank). Right:
   approximation error vs retained rank.

**Available on** :class:`~torch_sla.SparseTensor`.

**API** :meth:`~torch_sla.SparseTensor.svd`.

**Scaling**

.. figure:: ../../assets/benchmarks/svd_scaling.png
   :alt: svd scaling, forward and backward
   :width: 80%
   :align: center

   Forward truncated SVD and backward (singular-value adjoint) pass vs DOF on
   CPU (the sparse SVD path is CPU-only). Device label is in the caption under
   the figure.

----

Matrix--vector
--------------

.. _op-matvec:

matvec / ``@`` (SpMV)
~~~~~~~~~~~~~~~~~~~~~

``A @ x -> y``  (sparse matrix--vector or matrix--matrix product)

Sparse matrix--vector product :math:`y = Ax`. ``x`` may be a vector,
a stack of vectors, or another :class:`~torch_sla.SparseTensor` (sparse
matrix--matrix). The backbone of every iterative solver.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n, n))
   x = torch.randn(n, dtype=torch.float64)

   y = A @ x                            # SpMV
   Y = A @ torch.randn(n, 8)            # SpMM (8 right-hand sides)

**Input / output visualization** ``A.spy()`` shows which entries of ``x``
contribute to each output: row ``i`` of ``y`` sums ``A[i, j] * x[j]`` over the
non-zeros in that row.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.DSparseTensor` (halo-exchange SpMV, see
:ref:`op-distributed-matvec`).

**API** :meth:`~torch_sla.SparseTensor.__matmul__`.

**Scaling**

.. figure:: ../../assets/benchmarks/spmv_scaling.png
   :alt: SpMV scaling, forward and backward
   :width: 80%
   :align: center

   Forward sparse matvec and backward (gradient w.r.t. the matrix values) pass
   vs DOF on CPU. Device label is in the caption under the figure.

----

.. _op-galerkin-product:

galerkin_product (``P^T A P``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``torch_sla.galerkin_product(A, P, R=None, *, max_products=None) -> SparseTensor``

The Galerkin product :math:`P^H A P` (:math:`P^T A P` for a real ``P``), or
:math:`R A P` for a given ``R``: the coarse matrix of a multigrid method, or
the matrix of an auxiliary-space preconditioner. It has the entries of
``P.H() @ (A @ P)`` up to round-off, sorted by row and column, with bounded
memory.

**Example**

.. code-block:: python

   import torch
   import torch_sla

   A = torch_sla.SparseTensor.tridiagonal(6, 2.0, -1.0)
   # piecewise-constant aggregation of pairs of unknowns
   P = torch_sla.SparseTensor(torch.ones(6, dtype=torch.float64),
                              torch.arange(6), torch.arange(6) // 2, (6, 3))
   Ac = torch_sla.galerkin_product(A, P)   # [[2, -1, 0], [-1, 2, -1], [0, -1, 2]]

**Memory.** On a GPU, the product of two sparse matrices (cuSPARSE's SpGEMM,
which ``torch.sparse.mm`` and ``@`` call) holds all the intermediate products
``X[i, k] Y[k, j]`` at once, about 32 bytes each in double precision. With the
long rows of high-degree finite elements they outnumber the entries of the
result many times. ``galerkin_product`` takes the rows of ``P^H`` in blocks
of at most ``2**26`` intermediate products (about 2 GiB in double precision),
fewer if half the free memory holds fewer, counted from the row lengths. A
block that runs out of memory all the same
(``torch.cuda.OutOfMemoryError``, or cuSPARSE's ``INSUFFICIENT_RESOURCES``)
is split in two and taken again. ``max_products`` sets the number of
intermediate products per block instead. On the CPU, whose product does not
hold them, the product is taken at once. The operands are sorted once, and
every block is a slice of them.

**Symmetry.** For a symmetric (Hermitian) ``A`` and ``R = P^H`` the result is
symmetric up to round-off; it is not symmetrised.

**Gradients** with respect to the values of ``A``, ``P`` and ``R`` (first
derivatives), in blocks of rows in the same way.

**Available on** :class:`~torch_sla.SparseTensor` (not batched or block).

**API** :func:`torch_sla.galerkin_product`; benchmark
``benchmarks/ops/benchmark_galerkin_product.py``.

----

Scalar / structural
-------------------

.. _op-det:

det
~~~

``A.det() -> torch.Tensor``

Determinant via sparse LU (Jacobi's-formula gradient through the adjoint
method). For CUDA tensors prefer ``A.cpu().det()`` -- the GPU path densifies.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   dense = torch.tensor([[2.0, 1.0],
                         [1.0, 3.0]], dtype=torch.float64, requires_grad=True)
   A = SparseTensor.from_dense(dense)
   d = A.det()                          # 5.0
   d.backward()                         # dense.grad = [[3, -1], [-1, 2]]

**Input / output visualization** ``A.spy()`` shows the operator; the
determinant is a scalar summary of it.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.DSparseTensor` (gathers to one rank).

**API** :meth:`~torch_sla.SparseTensor.det`.

**Scaling**

.. figure:: ../../assets/benchmarks/det_scaling.png
   :alt: det scaling, forward and backward
   :width: 80%
   :align: center

   Forward determinant and backward (gradient) pass vs DOF on CPU. Unlike the
   solves, the determinant adjoint needs the full inverse, so the backward curve
   scales markedly worse than forward -- the plot makes that cost explicit.
   Device label is in the caption under the figure.

----

.. _op-logdet:

logdet
~~~~~~

``A.logdet() -> torch.Tensor``

Log-determinant -- numerically stable where ``det`` would overflow/underflow.
Differentiable.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A  = SparseTensor(val, row, col, (n, n))
   ld = A.logdet()                      # log|det(A)|

**Input / output visualization** Same operator as ``det``; see ``A.spy()``.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.DSparseTensor` (gathers to one rank).

**API** :meth:`~torch_sla.SparseTensor.logdet`.

**Scaling**

.. figure:: ../../assets/benchmarks/logdet_scaling.png
   :alt: logdet scaling, forward and backward
   :width: 80%
   :align: center

   Forward log-determinant (Hutchinson estimator) and backward (gradient) pass
   vs DOF on CPU. Device label is in the caption under the figure.

----

.. _op-norm:

norm
~~~~

``A.norm(ord='fro') -> torch.Tensor``

Matrix norm: Frobenius (default), 1-norm, or 2-norm. Differentiable.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n, n))
   nf = A.norm('fro')
   n1 = A.norm(1)

**Input / output visualization** ``A.spy()`` shows the entries the Frobenius
norm aggregates: :math:`\|A\|_F = \sqrt{\sum_{ij} a_{ij}^2}`.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.DSparseTensor`.

**API** :meth:`~torch_sla.SparseTensor.norm`.

**Scaling**

.. figure:: ../../assets/benchmarks/norm_scaling.png
   :alt: norm scaling, forward and backward
   :width: 80%
   :align: center

   Forward Frobenius norm and backward (gradient) pass vs DOF on CPU. Device
   label is in the caption under the figure.

----

.. _op-condition-number:

condition_number
~~~~~~~~~~~~~~~~

``A.condition_number(ord=2) -> torch.Tensor``

Condition number :math:`\kappa = \sigma_{\max}/\sigma_{\min}`; predicts how
hard the system is to solve and how fast CG converges.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n, n))
   kappa = A.condition_number()

**Input / output visualization** ``A.spy()`` shows the operator; a wider band /
stronger anisotropy generally raises :math:`\kappa`.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.DSparseTensor` (gathers to one rank).

**API** :meth:`~torch_sla.SparseTensor.condition_number`.

**Scaling**

.. figure:: ../../assets/benchmarks/condition_number_scaling.png
   :alt: condition_number scaling, forward and backward
   :width: 80%
   :align: center

   Forward spectral condition number and backward (gradient) pass vs DOF on CPU
   (sparse SVD path, CPU-only). Device label is in the caption under the figure.

----

.. _op-predicates:

is_symmetric / is_positive_definite
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``A.is_symmetric() -> bool``  ·  ``A.is_positive_definite() -> bool``

Structural predicates used to pick a solver: a symmetric positive-definite
matrix admits Cholesky and CG; otherwise LU/BiCGStab.
:meth:`~torch_sla.SparseTensor.is_hermitian` covers the complex case.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor.from_dense(dense)
   A.is_symmetric()            # tensor(True)
   A.is_positive_definite()    # tensor(True)

**Input / output visualization** ``A.spy()`` -- symmetry shows as a pattern
mirrored across the diagonal.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.DSparseTensor`.

**API** :meth:`~torch_sla.SparseTensor.is_symmetric`,
:meth:`~torch_sla.SparseTensor.is_positive_definite`,
:meth:`~torch_sla.SparseTensor.is_hermitian`.

**Scaling** Scaling plot coming soon (these are O(nnz) checks).

----

Graph
-----

.. _op-connected-components:

connected_components
~~~~~~~~~~~~~~~~~~~~

``A.connected_components() -> (labels, n_components)``

Label the connected components of the matrix interpreted as a graph adjacency
(FastSV: O(log N) parallel rounds, device-agnostic).

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n, n))
   labels, n_components = A.connected_components()

**Input / output visualization** ``A.spy()`` reveals block structure: a
block-diagonal pattern means multiple components; a single dense band means
one.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.DSparseTensor` (see :ref:`op-distributed-cc`).

**API** :meth:`~torch_sla.SparseTensor.connected_components`.

**Scaling**

.. image:: ../../assets/benchmarks/connected_components_scaling.png
   :alt: connected_components scaling
   :width: 80%
   :align: center

----

Visualization
-------------

.. _op-spy:

spy
~~~

``A.spy(title=None, **kwargs) -> matplotlib.axes.Axes``

Plot the sparsity pattern -- one pixel per non-zero, intensity proportional to
``|a_{ij}|`` -- as a matplotlib figure. The input/output visualization used
throughout this page.

**Example**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n*n, n*n))
   A.spy(title="2D Poisson (5-point stencil)")

**Input / output visualization** This *is* the visualization primitive:

.. list-table::
   :widths: 50 50

   * - .. figure:: ../../assets/examples/spy_poisson_10x10.png
          :width: 100%

          2D Poisson (10×10), 100 DOF.

     - .. figure:: ../../assets/examples/spy_tridiag_30x30.png
          :width: 100%

          Tridiagonal (30×30), 1D Poisson.

**Available on** :class:`~torch_sla.SparseTensor`,
:class:`~torch_sla.SparseTensorList`.

**API** :meth:`~torch_sla.SparseTensor.spy`.

**Scaling** Not applicable (plotting utility).

----

Distributed
-----------

The operations below run on :class:`~torch_sla.DSparseTensor`; each mirrors a
single-process operation above and returns a rank-invariant result. See
:doc:`dsparse_tensor` for the partitioning and halo-exchange model.

.. _op-partition:

partition
~~~~~~~~~

``DSparseTensor.partition(A, mesh, *, partition_method='simple', coords=None) -> D``

Row-partition a global :class:`~torch_sla.SparseTensor` across a
``DeviceMesh``, computing the owned/halo layout once. The constructor for every
distributed operation.

**Example**

.. code-block:: python

   from torch.distributed.device_mesh import init_device_mesh
   from torch_sla import SparseTensor, DSparseTensor

   mesh = init_device_mesh("cuda", (world_size,))
   A = SparseTensor(val, row, col, (n, n))
   D = DSparseTensor.partition(A, mesh, partition_method="metis")

**Input / output visualization** A METIS partition groups rows so the
cross-partition halo (off-block non-zeros) is minimized; ``A.spy()`` on each
rank's owned rows shows a near-block-diagonal slice plus a thin halo.

**Available on** :class:`~torch_sla.DSparseTensor` (classmethod). See also
:meth:`~torch_sla.DSparseTensor.partition_batch`,
:meth:`~torch_sla.DSparseTensor.from_global_distributed`.

**API** :meth:`~torch_sla.DSparseTensor.partition`, functional
:func:`~torch_sla.partition_graph_metis`.

**Scaling** See the distributed scaling plots below.

----

.. _op-distributed-matvec:

distributed matvec (halo-exchange SpMV)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``D @ x -> y``

Distributed SpMV: each rank exchanges halo values with neighbors, then runs a
local SpMV over its owned rows. The only intra-kernel communication in the
distributed solvers.

**Example**

.. code-block:: python

   d = D.scatter(global_x)              # DTensor[Shard(0)]
   y = (D @ d).full_tensor()            # gather result to global

**Available on** :class:`~torch_sla.DSparseTensor`. Mirrors
:ref:`SparseTensor matvec <op-matvec>`.

**API** :meth:`~torch_sla.DSparseTensor.__matmul__`.

**Scaling**

.. image:: ../../assets/benchmarks/dist_throughput.png
   :alt: distributed throughput
   :width: 80%
   :align: center

----

.. _op-distributed-solve:

distributed solve
~~~~~~~~~~~~~~~~~

``D.solve(b, **kwargs) -> x``

Distributed Krylov solve of :math:`Ax = b` in Shard(0) space: halo-exchange
SpMV plus all-reduce dot products, every vector kept rank-local. Sugar over
``solve_distributed_shard``; mirrors :ref:`SparseTensor.solve <op-solve>`.

**Example**

.. code-block:: python

   b = D.scatter(global_b)
   x = D.solve(b)                       # distributed CG
   x_global = x.full_tensor()

**Available on** :class:`~torch_sla.DSparseTensor`. Least-squares variants:
:meth:`~torch_sla.DSparseTensor.lsqr`, :meth:`~torch_sla.DSparseTensor.lsmr`.
If ``D._local_tensor`` is modified in place, call
:func:`~torch_sla.distributed.invalidate_precond_cache` collectively on all
ranks so cached local CSR matrices, preconditioners, and global views are
rebuilt.

**API** :meth:`~torch_sla.DSparseTensor.solve`.

**Scaling**

.. list-table::
   :widths: 50 50

   * - .. image:: ../../assets/benchmarks/dist_strong_scaling.png
          :width: 100%

     - .. image:: ../../assets/benchmarks/dist_weak_scaling.png
          :width: 100%

Strong scaling (speedup vs ranks) and weak scaling (time vs ranks, ideal flat).
See :doc:`benchmarks` for the multi-GPU run to 400M DOF.

----

.. _op-distributed-cc:

distributed connected_components
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``D.connected_components() -> (labels, n_components)``

Distributed FastSV: identical component labelling to the single-process
version, computed across ranks with halo exchange.

**Example**

.. code-block:: python

   labels, n_components = D.connected_components()   # rank's owned-slice + global count

**Available on** :class:`~torch_sla.DSparseTensor`. Mirrors
:ref:`SparseTensor.connected_components <op-connected-components>`.

**API** :meth:`~torch_sla.DSparseTensor.connected_components`.

**Scaling** Shares the single-process
:ref:`connected_components scaling <op-connected-components>`; distributed
strong/weak scaling under the :ref:`distributed solve <op-distributed-solve>`
plots.

----

.. _op-distributed-eigsh:

distributed eigsh
~~~~~~~~~~~~~~~~~

``D.eigsh(k=6, which='LM', maxiter=200) -> (w, V)``

Distributed LOBPCG for the top-k symmetric eigenpairs, with the same
rank-invariant spectrum as the single-process solver.

**Example**

.. code-block:: python

   w, V = D.eigsh(k=6, which='LM')      # same eigenvalues at every world size

**Available on** :class:`~torch_sla.DSparseTensor`. Mirrors
:ref:`SparseTensor.eigsh <op-eigsh>`.

**API** :meth:`~torch_sla.DSparseTensor.eigsh`.

**Scaling** Shares the single-process :ref:`eigsh scaling <op-eigsh>`;
distributed strong/weak scaling under
:ref:`distributed solve <op-distributed-solve>`.
