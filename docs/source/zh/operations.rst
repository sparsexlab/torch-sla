运算 (Operations)
=================

这是逐运算参考手册。运算按类别分组;每一条给出函数签名、一句话摘要、可运行
的示例、输入/输出可视化、它在哪些类上可用、API 链接,以及(在有测量数据时)
一张扩展性图。承载这些运算的两个类是 :class:`~torch_sla.SparseTensor`
(单进程,见 :doc:`sparse_tensor`)和 :class:`~torch_sla.DSparseTensor`
(分布式,见 :doc:`dsparse_tensor`)。

下文中, ``A`` 是由二维 Poisson 模板构建的稀疏矩阵;它的稀疏模式如下:

.. figure:: ../../../assets/examples/spy_poisson_50x50.png
   :width: 50%
   :align: center

   50×50 网格(2,500 DOF)的 ``A.spy()`` —— 带状的五点模板。

扩展性图来自 ``benchmarks/scaling/ops/`` 中的逐运算测量脚本(用
``run_all.py`` 一次性全部运行)。每张图都在图下方的说明里标注了它测量所在的
确切设备 —— **CPU = AMD Ryzen 7 255 w/ Radeon 780M,CUDA = NVIDIA RTX
4070 Ti SUPER**,均为 ``float64``、eager(无 ``torch.compile``)—— 所以某个
数字\ *来自哪里*\ 从不含糊。对每个\ **可微**\ 运算(solve、eigsh、svd、det、logdet、
norm、condition_number、matvec、nonlinear_solve),图中都画出\ **两条曲线**:
前向传播和反向(梯度)传播,分别在 CUDA 同步下计时。反向曲线让伴随 /
autograd 图相对于前向的开销变得可见 —— 对隐式求解,它与前向同步(O(1) 节点
的伴随),而 ``det`` 则表现出预期中的稠密伴随膨胀。每张图背后的原始
``(dof, forward, backward)`` 行以 ``<op>_scaling.json`` 的形式连同设备标签
保存在 PNG 旁边。完整方法学以及大规模单卡/多卡数据见 :doc:`benchmarks`,
多后端求解对比和精度图见 :doc:`backends`。

下文每个运算下方内嵌的逐运算图是 **CPU** 运行结果。同一套脚本在 **CUDA**
设备上运行(``run_all.py --device cuda``,RTX 4070 Ti SUPER)产生下面对应的
GPU 前向+反向曲线;每张都带有各自的 ``CUDA: NVIDIA GeForce RTX 4070 Ti
SUPER`` 说明。

.. list-table:: CUDA(RTX 4070 Ti SUPER,float64,eager)—— 前向 + 反向
   :widths: 50 50
   :class: borderless

   * - .. image:: ../../../assets/benchmarks/cuda/cg_scaling.png
          :width: 100%
     - .. image:: ../../../assets/benchmarks/cuda/logdet_scaling.png
          :width: 100%
   * - .. image:: ../../../assets/benchmarks/cuda/spmv_scaling.png
          :width: 100%
     - .. image:: ../../../assets/benchmarks/cuda/matmat_scaling.png
          :width: 100%
   * - .. image:: ../../../assets/benchmarks/cuda/norm_scaling.png
          :width: 100%
     - .. image:: ../../../assets/benchmarks/cuda/transpose_scaling.png
          :width: 100%

在这台共享的 Windows GPU 机器上,直接法/特征值运算(``cudss``、``lu``、
``det``、``eigsh``)以及大规模非线性求解未能在同一轮中采集 —— GPU 上下文在
一次大 DOF 显存溢出后变得不稳定,不重启就无法恢复;与其编造数字,不如省略
这些 CUDA 数据点(CPU 图已覆盖它们,GPU 直接求解路径在 :doc:`backends` 中有
演示)。上面这些可微的 CUDA 运算(``cg``、``logdet``、``spmv``、``norm``)都
画出了前向和反向曲线。

----

线性求解
--------

.. _op-solve:

solve
~~~~~

``A.solve(b, *, backend='auto', method='auto', **kwargs) -> x``

求解 :math:`Ax = b` 得到 ``x``,根据设备和矩阵类型自动选择直接法
(LU/Cholesky)或迭代法(CG/BiCGStab/GMRES)后端。

**示例**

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
   x = A.solve(b, matrix_type='spd')   # 已知 A 是 SPD:不做任何检查

``method='auto'`` 会检查矩阵(:ref:`对称性与正定性 <op-predicates>`)来选择方法。已知矩阵是
什么类型时,用 ``matrix_type``\ (``'general'``、``'symmetric'``、``'spd'``、
``'hermitian'`` 或 ``'hpd'``)说明即可:这时不做任何检查;指定具体方法同样会跳过检查。在
GPU 上,这项检查每次调用最多要花几毫秒。

梯度通过伴随法(adjoint method)流经求解过程(O(1) 个计算图节点),既可以通过
在 values 上设置 ``requires_grad``,也可以通过函数式接口
:func:`~torch_sla.spsolve` 实现。

**输入 / 输出可视化**

``A.spy()`` 展示了算子;求解把右端项 ``b`` 映射到解 ``x = A⁻¹b``。对于一个
SPD 系统,CG 残差按下图衰减。

.. figure:: ../../../assets/examples/cg_convergence.png
   :width: 60%
   :align: center

   规模递增的二维 Poisson 系统的 CG 收敛过程。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.DSparseTensor`\ (见 :ref:`op-distributed-solve`)。

**API** :meth:`~torch_sla.SparseTensor.solve`,函数式
:func:`~torch_sla.spsolve`。

**扩展性**

.. image:: ../../../assets/benchmarks/cg_scaling.png
   :alt: CG solve scaling
   :width: 80%
   :align: center

----

.. _op-solve-batch:

solve_batch
~~~~~~~~~~~

``A.solve_batch(val_batch, b_batch, **kwargs) -> x_batch``

求解一批共享同一稀疏模式、但取值和/或右端项不同的系统,复用同一次符号分解。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, shape)

   val_batch = torch.stack([val * (1.0 + 0.01 * t) for t in range(100)])  # [100, nnz]
   b_batch   = torch.randn(100, n, dtype=torch.float64)                   # [100, n]

   x_batch = A.solve_batch(val_batch, b_batch)                            # [100, n]

在张量本身带一个前导 batch 维度(形状 ``[B, n, n]``)时,通过 ``A.solve(b)``
也能以同样的方式工作。

**输入 / 输出可视化** 每个 batch 元素共享上面的 ``A.spy()`` 模式;元素之间只有
非零值不同。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.DSparseTensor`\ (``BatchShard`` 布局)。

**API** :meth:`~torch_sla.SparseTensor.solve_batch`。

**扩展性**

.. image:: ../../../assets/benchmarks/solve_batch_scaling.png
   :alt: solve_batch scaling
   :width: 80%
   :align: center

----

.. _op-lu:

lu
~~

``A.lu(**kwargs) -> LUFactorization``

计算并缓存一个 LU 分解,使得对同一矩阵的重复求解可以跳过重新分解 ——
只做前代/回代。

在 CPU 上它是 SciPy 的 SuperLU,包装为 :class:`~torch_sla.LUFactorization`,
其 ``solve`` 不可微。在 CUDA 上 ``A.lu()`` 返回 ``A.factorize(matrix_type="general")``,
即持有 cuDSS 因子的 :class:`~torch_sla.SparseFactorization`。需要在两种设备上行为一致、
或需要梯度的代码,请直接调用 :ref:`factorize <op-factorize>`。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   A  = SparseTensor(val, row, col, shape)
   lu = A.lu()                          # factorize once: O(nnz^1.5)

   for t in range(100):                 # each solve is cheap: O(nnz)
       x_t = lu.solve(compute_rhs(t))

**输入 / 输出可视化** ``A.spy()`` 展示了算子;因子 ``L`` 和 ``U`` 保留它的
带状结构外加填充(fill-in)。

**可用于** :class:`~torch_sla.SparseTensor`。

**API** :meth:`~torch_sla.SparseTensor.lu`、:class:`~torch_sla.LUFactorization`。

**扩展性**

.. image:: ../../../assets/benchmarks/lu_scaling.png
   :alt: LU solve scaling
   :width: 80%
   :align: center

----

.. _op-factorize:

factorize
~~~~~~~~~

``A.factorize(matrix_type="auto", backend="auto") -> SparseFactorization``

分解一次并保留因子:CUDA 矩阵用 cuDSS(因子留在 GPU 上),CPU 矩阵用 SciPy 的
SuperLU,接口相同。``solve`` 接受 ``[N]``、``[N, K]`` 或(``batched=True``)
``[..., N]`` 的右端项,实数或复数均可; ``adjoint=True`` 求解 ``A^H``;对 ``b`` 和矩阵
数值\ **可微**\ (用同一组因子做一次求解即得到两个梯度)。``refactor`` 接受同一稀疏模式的
新数值,只做数值分解。

**示例**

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

因子是一份快照:若某次求解之后分解被 ``refactor`` 或释放,对该求解做反向传播会抛出
``RuntimeError``。``matrix_type`` 在 cuDSS 上选择 LU、LDLᵀ、Cholesky 或 LDLᴴ
(``"auto"`` 自动检测);SciPy 总是用 LU。

**可用于** :class:`~torch_sla.SparseTensor`\ (方阵、非批量、非块;float32 / float64 /
complex64 / complex128)。

**API** :meth:`~torch_sla.SparseTensor.factorize`、:class:`~torch_sla.SparseFactorization`;
``solve`` 背后的隐式复用见 :ref:`cudss-plan-cache`。

----

非线性
------

.. _op-nonlinear-solve:

nonlinear_solve
~~~~~~~~~~~~~~~

``A.nonlinear_solve(residual_fn, u0, *params, method='newton', **kwargs) -> u``

通过 Newton / Picard / Anderson 迭代求解 :math:`F(u, \theta) = 0`,并提供
对参数的伴随梯度(O(1) 个计算图节点,与迭代次数无关)。

**示例**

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

**线搜索** ``line_search=True``\ (默认,也可写作 ``"backtracking"``)把 Newton 步
减半直到 :math:`\|F\|` 下降。``line_search="bisection"`` 是 PETSc
``SNESLINESEARCHBISECTION`` 的方法:当残差是梯度 :math:`F = \nabla E` 时,在
:math:`\lambda \in [0, 1]` 上对方向导数 :math:`F(u + \lambda\,du)\cdot du`
做二分,即寻找 :math:`E` 沿 Newton 方向的驻点;若导数不变号则取整步。它不要求
:math:`\|F\|` 下降,因此在非凸能量上 Newton 法仍能推进。
``line_search_kwargs={"rtol": 1e-8, "atol": 1e-6, "max_iter": 20}`` 设置容差
(分别相对于 :math:`\lambda = 0` 处的导数和 :math:`\|du\|`)和二分次数的上限;达到
上限时取最后一个中点,Newton 迭代继续。若方向导数在某个试探步处为 NaN 或无穷,
迭代停止:给出警告并返回这一步之前的迭代点,在 :func:`~torch_sla.vi_solve` 中则
抛出 ``RuntimeError``。

**输入 / 输出可视化** ``A.spy()`` 展示了 Jacobian 的稀疏模式,Newton 每次
迭代都会复用它。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.DSparseTensor`\ (Shard(0) Newton,需要 ``jac_diag_fn``)。

**API** :meth:`~torch_sla.SparseTensor.nonlinear_solve`,函数式
:func:`~torch_sla.nonlinear_solve`。

**扩展性**

.. image:: ../../../assets/benchmarks/nonlinear_solve_scaling.png
   :alt: nonlinear_solve scaling
   :width: 80%
   :align: center

----

.. _op-vi-solve:

vi_solve
~~~~~~~~

``vi_solve(residual_fn, u0, *params, lower=None, upper=None, jacobian_fn=None, **kwargs) -> u``

在上下界 :math:`l \le u \le r` 约束下求解 :math:`F(u, \theta) = 0`:分量只有在
:math:`F` 把它往界外推时才能停在界上(在 :math:`l_i` 处 :math:`F_i \ge 0`,在
:math:`r_i` 处 :math:`F_i \le 0`)。当 :math:`F = \nabla E` 时,这就是带上下界
最小化 :math:`E` 的 KKT 条件:障碍与接触问题、带不可逆性的损伤和相场模型、
有界优化。:math:`l_i = r_i` 的分量被固定,可以用来施加 Dirichlet 值。对参数和
上下界的梯度由伴随法给出。

**示例** -- 障碍上的薄膜,:math:`-u'' = f`,:math:`u \ge \psi`:

.. code-block:: python

   import torch
   from torch_sla import SparseTensor, vi_solve

   A = SparseTensor(val, row, col, (n, n))      # 一维 Laplace / h^2
   f = torch.full((n,), -10.0, dtype=torch.float64, requires_grad=True)

   u, info = vi_solve(lambda u, f: A @ u - f, torch.zeros_like(f), f,
                      lower=-0.2, jacobian_fn=lambda u, f: A, return_info=True)
   info["active"]          # 贴在障碍上的节点数
   u.sum().backward()      # 在接触区上 f.grad 为零

**算法** 约化空间 active-set Newton,即 PETSc ``SNESVINEWTONRSLS`` 的方法:每次
迭代固定那些停在界上、且 :math:`F` 指向界外的分量,对其余分量做一步 Newton,
再投影回上下界。被固定分量在 Jacobian 中的行和列换成单位阵而不是删掉,因此
每次线性求解看到的稀疏模式都相同。每次迭代只把 active 集在错误的地方推进大约
一层,所以增量问题应该从上一步的解出发。不给 ``jacobian_fn`` 时,用 autograd
的 Jacobian-向量积驱动 GMRES 或 CG。

**线搜索** 默认走完整的投影 Newton 步。``line_search=True`` 是在 inactive 集残差
范数上的投影回溯; ``line_search="bisection"`` 是 PETSc ``SNESLINESEARCHBISECTION``
的二分法:对 :math:`F = \nabla E`,沿投影路径 :math:`u_\lambda =
\mathrm{clip}(u + \lambda d)` 在 :math:`\lambda \in [0, 1]` 上对方向导数
:math:`F(u_\lambda)\cdot d` 做二分,若导数不变号则取整步(选项见
``line_search_kwargs``:``rtol``、``atol``、``max_iter``)。方向导数只在试探点
:math:`u_\lambda` 的 inactive 集上求和,与 ``SNESVIComputeInactiveSetFtY`` 一致:
被这一步推到界上、且 :math:`F` 指向界外的分量处于静止,不计入。损伤和相场断裂
的能量非凸,残差范数沿 Newton 步不一定下降,应使用这种线搜索。

**可用于** 函数式 :func:`~torch_sla.vi_solve`;Jacobian 可以是
:class:`~torch_sla.SparseTensor`、``(val, row, col, shape)`` 元组、torch 稀疏
COO 张量,也可以不给(无矩阵)。

**API** :func:`~torch_sla.vi_solve`。

----

特征值 / 谱
-----------

.. _op-eigsh:

eigsh / eigs
~~~~~~~~~~~~

``A.eigsh(k=6, which='LM', return_eigenvectors=True) -> (w, V)``

通过 LOBPCG/ARPACK 求对称/Hermitian 矩阵的前 k 个特征对
(:meth:`~torch_sla.SparseTensor.eigsh`);:meth:`~torch_sla.SparseTensor.eigs`
是其一般(非对称)版本。特征值是可微的。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n, n))

   w, V = A.eigsh(k=6, which='LM')      # 6 largest, symmetric
   w, V = A.eigsh(k=6, which='SM')      # 6 smallest
   w, V = A.eigs(k=6)                   # general matrix

   w = w.requires_grad_(); w.sum().backward()   # gradients flow to the values

**输入 / 输出可视化**

.. figure:: ../../../assets/examples/eigenvalue_spectrum.png
   :width: 60%
   :align: center

   一维 Laplacian(n=50)的特征值谱;由 ``eigsh(which='SM')`` 计算出的
   6 个最小特征值被高亮标出。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.DSparseTensor`\ (见 :ref:`op-distributed-eigsh`)。

**API** :meth:`~torch_sla.SparseTensor.eigsh`、
:meth:`~torch_sla.SparseTensor.eigs`。

**扩展性**

.. image:: ../../../assets/benchmarks/eigsh_scaling.png
   :alt: eigsh scaling
   :width: 80%
   :align: center

----

.. _op-svd:

svd
~~~

``A.svd(k=6) -> (U, S, Vt)``

截断的秩-k 奇异值分解,:math:`A \approx U_k \Sigma_k V_k^T` —— 在 Frobenius
范数意义下的最优秩-k 近似。可微。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (m, n))

   U, S, Vt = A.svd(k=10)
   A_approx = U @ torch.diag(S) @ Vt
   error = (A.to_dense() - A_approx).norm() / A.norm('fro')

**输入 / 输出可视化**

.. figure:: ../../../assets/examples/svd_lowrank.png
   :width: 70%
   :align: center

   左:奇异值谱(越过真实秩后快速衰减)。右:近似误差随保留秩的变化。

**可用于** :class:`~torch_sla.SparseTensor`。

**API** :meth:`~torch_sla.SparseTensor.svd`。

**扩展性**

.. image:: ../../../assets/benchmarks/svd_scaling.png
   :alt: svd scaling
   :width: 80%
   :align: center

----

矩阵—向量
---------

.. _op-matvec:

matvec / ``@`` (SpMV)
~~~~~~~~~~~~~~~~~~~~~

``A @ x -> y``  (稀疏矩阵—向量或矩阵—矩阵乘积)

稀疏矩阵—向量乘积 :math:`y = Ax`。``x`` 可以是一个向量、一摞向量,或另一个
:class:`~torch_sla.SparseTensor`\ (稀疏矩阵—矩阵乘)。它是每个迭代求解器的
骨干。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n, n))
   x = torch.randn(n, dtype=torch.float64)

   y = A @ x                            # SpMV
   Y = A @ torch.randn(n, 8)            # SpMM (8 right-hand sides)

**输入 / 输出可视化** ``A.spy()`` 展示了 ``x`` 的哪些元素对每个输出有贡献:
``y`` 的第 ``i`` 行对该行的非零元求和 ``A[i, j] * x[j]``。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.DSparseTensor`\ (halo 交换 SpMV,见
:ref:`op-distributed-matvec`)。

**API** :meth:`~torch_sla.SparseTensor.__matmul__`。

**扩展性**

.. image:: ../../../assets/benchmarks/spmv_scaling.png
   :alt: SpMV scaling
   :width: 80%
   :align: center

----

.. _op-galerkin-product:

galerkin_product (``P^T A P``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``torch_sla.galerkin_product(A, P, R=None, *, max_products=None) -> SparseTensor``

Galerkin 乘积 :math:`P^H A P`\ (实数 ``P`` 即 :math:`P^T A P`),或给定 ``R``
时的 :math:`R A P`:多重网格的粗网格矩阵,或辅助空间预条件子的矩阵。结果的元素与
``P.H() @ (A @ P)`` 相同(至舍入误差),按行、列排序,且内存有界。

**示例**

.. code-block:: python

   import torch
   import torch_sla

   A = torch_sla.SparseTensor.tridiagonal(6, 2.0, -1.0)
   # 相邻两个未知量聚合为一个(分片常数)
   P = torch_sla.SparseTensor(torch.ones(6, dtype=torch.float64),
                              torch.arange(6), torch.arange(6) // 2, (6, 3))
   Ac = torch_sla.galerkin_product(A, P)   # [[2, -1, 0], [-1, 2, -1], [0, -1, 2]]

**内存。** 在 GPU 上,两个稀疏矩阵的乘积(``torch.sparse.mm`` 与 ``@`` 调用的
cuSPARSE SpGEMM)同时保存所有中间乘积 ``X[i, k] Y[k, j]``,双精度下每个约
32 字节。高阶有限元的行很长,中间乘积的个数可以是结果元素个数的许多倍。
``galerkin_product`` 把 ``P^H`` 的行分块,每块的中间乘积(由行长度精确计数)
至多 ``2**26`` 个(双精度下约 2 GiB),且不超过空闲显存的一半;若某块仍然内存不足(``torch.cuda.OutOfMemoryError``
或 cuSPARSE 的 ``INSUFFICIENT_RESOURCES``),则将其一分为二重新计算。
``max_products`` 可直接指定每块的中间乘积个数。CPU 上的乘积不保存中间乘积,
因此一次算完。操作数只排序一次,每块都是它们的切片。

**对称性。** 对称(Hermitian)的 ``A`` 且 ``R = P^H`` 时,结果在舍入误差内
对称;不做对称化。

**梯度** 对 ``A``、``P``、``R`` 的值可微(一阶导数),同样按行分块计算。

**可用于** :class:`~torch_sla.SparseTensor`\ (不支持批量或块矩阵)。

**API** :func:`torch_sla.galerkin_product`;基准测试
``benchmarks/ops/benchmark_galerkin_product.py``。

----

标量 / 结构性
-------------

.. _op-det:

det
~~~

``A.det() -> torch.Tensor``

通过稀疏 LU 计算行列式(梯度由 Jacobi 公式经伴随法给出)。对 CUDA 张量优先
用 ``A.cpu().det()`` —— GPU 路径会稠密化。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   dense = torch.tensor([[2.0, 1.0],
                         [1.0, 3.0]], dtype=torch.float64, requires_grad=True)
   A = SparseTensor.from_dense(dense)
   d = A.det()                          # 5.0
   d.backward()                         # dense.grad = [[3, -1], [-1, 2]]

**输入 / 输出可视化** ``A.spy()`` 展示了算子;行列式是它的一个标量概括。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.DSparseTensor`\ (汇聚到单个 rank)。

**API** :meth:`~torch_sla.SparseTensor.det`。

**扩展性**

.. image:: ../../../assets/benchmarks/det_scaling.png
   :alt: det scaling
   :width: 80%
   :align: center

----

.. _op-logdet:

logdet
~~~~~~

``A.logdet() -> torch.Tensor``

对数行列式 —— 在 ``det`` 会溢出/下溢的场合数值更稳定。``method="hutchinson"``
支持自动微分;直接法（``method="lu"`` 与 ``method="cholesky"``）返回脱离计算图的
标量（无梯度）。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   A  = SparseTensor(val, row, col, (n, n))
   ld = A.logdet()                      # log|det(A)|

**输入 / 输出可视化** 与 ``det`` 算子相同;见 ``A.spy()``。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.DSparseTensor`\ (汇聚到单个 rank)。

**API** :meth:`~torch_sla.SparseTensor.logdet`。

**扩展性**

.. image:: ../../../assets/benchmarks/logdet_scaling.png
   :alt: logdet scaling
   :width: 80%
   :align: center

----

.. _op-norm:

norm
~~~~

``A.norm(ord='fro') -> torch.Tensor``

矩阵范数:Frobenius(默认)、1-范数或 2-范数。可微。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n, n))
   nf = A.norm('fro')
   n1 = A.norm(1)

**输入 / 输出可视化** ``A.spy()`` 展示了 Frobenius 范数所聚合的元素:
:math:`\|A\|_F = \sqrt{\sum_{ij} a_{ij}^2}`。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.DSparseTensor`。

**API** :meth:`~torch_sla.SparseTensor.norm`。

**扩展性**

.. image:: ../../../assets/benchmarks/norm_scaling.png
   :alt: norm scaling
   :width: 80%
   :align: center

----

.. _op-condition-number:

condition_number
~~~~~~~~~~~~~~~~

``A.condition_number(ord=2) -> torch.Tensor``

条件数 :math:`\kappa = \sigma_{\max}/\sigma_{\min}`;它预示系统有多难求解,
以及 CG 收敛有多快。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n, n))
   kappa = A.condition_number()

**输入 / 输出可视化** ``A.spy()`` 展示了算子;更宽的带 / 更强的各向异性
通常会抬高 :math:`\kappa`。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.DSparseTensor`\ (汇聚到单个 rank)。

**API** :meth:`~torch_sla.SparseTensor.condition_number`。

**扩展性**

.. image:: ../../../assets/benchmarks/condition_number_scaling.png
   :alt: condition_number scaling
   :width: 80%
   :align: center

----

.. _op-predicates:

判定谓词 is_symmetric / is_positive_definite
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``A.is_symmetric() -> bool``  ·  ``A.is_positive_definite() -> bool``

用于挑选求解器的结构性判定:对称正定矩阵可用 Cholesky 和 CG;否则用
LU/BiCGStab。:meth:`~torch_sla.SparseTensor.is_hermitian` 覆盖复数情形。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor.from_dense(dense)
   A.is_symmetric()            # tensor(True)
   A.is_positive_definite()    # tensor(True)

**输入 / 输出可视化** ``A.spy()`` —— 对称性表现为关于对角线镜像的模式。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.DSparseTensor`。

**API** :meth:`~torch_sla.SparseTensor.is_symmetric`、
:meth:`~torch_sla.SparseTensor.is_positive_definite`、
:meth:`~torch_sla.SparseTensor.is_hermitian`。

**扩展性** O(nnz) 的检查。

----

图
--

.. _op-connected-components:

connected_components
~~~~~~~~~~~~~~~~~~~~

``A.connected_components() -> (labels, n_components)``

把矩阵视作图邻接关系,标注其连通分量(FastSV:O(log N) 个并行轮次,
与设备无关)。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n, n))
   labels, n_components = A.connected_components()

**输入 / 输出可视化** ``A.spy()`` 揭示块结构:块对角模式意味着多个分量;
单一稠密带意味着只有一个。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.DSparseTensor`\ (见 :ref:`op-distributed-cc`)。

**API** :meth:`~torch_sla.SparseTensor.connected_components`。

**扩展性**

.. image:: ../../../assets/benchmarks/connected_components_scaling.png
   :alt: connected_components scaling
   :width: 80%
   :align: center

----

可视化
------

.. _op-spy:

spy
~~~

``A.spy(title=None, **kwargs) -> matplotlib.axes.Axes``

绘制稀疏模式 —— 每个非零元一个像素,亮度正比于 ``|a_{ij}|`` —— 作为一张
matplotlib 图。本页全程使用的输入/输出可视化就是它。

**示例**

.. code-block:: python

   from torch_sla import SparseTensor

   A = SparseTensor(val, row, col, (n*n, n*n))
   A.spy(title="2D Poisson (5-point stencil)")

**输入 / 输出可视化** 这\ *就是*\ 那个可视化原语:

.. list-table::
   :widths: 50 50

   * - .. figure:: ../../../assets/examples/spy_poisson_10x10.png
          :width: 100%

          二维 Poisson(10×10),100 DOF。

     - .. figure:: ../../../assets/examples/spy_tridiag_30x30.png
          :width: 100%

          三对角(30×30),一维 Poisson。

**可用于** :class:`~torch_sla.SparseTensor`、
:class:`~torch_sla.SparseTensorList`。

**API** :meth:`~torch_sla.SparseTensor.spy`。

**扩展性** 不适用(绘图工具)。

----

分布式
------

下面这些运算在 :class:`~torch_sla.DSparseTensor` 上运行;每个都对应上文的
某个单进程运算,并返回与 rank 无关的结果。分区与 halo 交换模型见
:doc:`dsparse_tensor`。

.. _op-partition:

partition
~~~~~~~~~

``DSparseTensor.partition(A, mesh, *, partition_method='simple', coords=None) -> D``

把一个全局 :class:`~torch_sla.SparseTensor` 按行分区到一个 ``DeviceMesh``
上,只计算一次 owned/halo 布局。它是每个分布式运算的构造器。

**示例**

.. code-block:: python

   from torch.distributed.device_mesh import init_device_mesh
   from torch_sla import SparseTensor, DSparseTensor

   mesh = init_device_mesh("cuda", (world_size,))
   A = SparseTensor(val, row, col, (n, n))
   D = DSparseTensor.partition(A, mesh, partition_method="metis")

**输入 / 输出可视化** METIS 分区把行分组,使跨分区的 halo(块外非零元)
最小化;对每个 rank 所拥有的行做 ``A.spy()``,会看到一块近似块对角的切片
外加一条细窄的 halo。

**可用于** :class:`~torch_sla.DSparseTensor`\ (类方法)。另见
:meth:`~torch_sla.DSparseTensor.partition_batch`、
:meth:`~torch_sla.DSparseTensor.from_global_distributed`。

**API** :meth:`~torch_sla.DSparseTensor.partition`,函数式
:func:`~torch_sla.partition_graph_metis`。

**扩展性** 见下方的分布式扩展性图。

----

.. _op-distributed-matvec:

distributed matvec (halo 交换 SpMV)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``D @ x -> y``

分布式 SpMV:每个 rank 与邻居交换 halo 值,然后在它所拥有的行上做一次本地
SpMV。这是分布式求解器中唯一的 kernel 内通信。

**示例**

.. code-block:: python

   d = D.scatter(global_x)              # DTensor[Shard(0)]
   y = (D @ d).full_tensor()            # gather result to global

**可用于** :class:`~torch_sla.DSparseTensor`。对应
:ref:`SparseTensor matvec <op-matvec>`。

**API** :meth:`~torch_sla.DSparseTensor.__matmul__`。

**扩展性**

.. image:: ../../../assets/benchmarks/dist_throughput.png
   :alt: distributed throughput
   :width: 80%
   :align: center

----

.. _op-distributed-solve:

distributed solve
~~~~~~~~~~~~~~~~~

``D.solve(b, **kwargs) -> x``

在 Shard(0) 空间中对 :math:`Ax = b` 做分布式 Krylov 求解:halo 交换 SpMV
加上 all-reduce 点积,每个向量都保持在 rank 本地。它是 ``solve_distributed_shard``
之上的语法糖;对应 :ref:`SparseTensor.solve <op-solve>`。

**示例**

.. code-block:: python

   b = D.scatter(global_b)
   x = D.solve(b)                       # distributed CG
   x_global = x.full_tensor()

**可用于** :class:`~torch_sla.DSparseTensor`。最小二乘变体:
:meth:`~torch_sla.DSparseTensor.lsqr`、:meth:`~torch_sla.DSparseTensor.lsmr`。
若原地修改了 ``D._local_tensor``,需在所有 rank 上集体调用
:func:`~torch_sla.distributed.invalidate_precond_cache`,以清空本地 CSR、
预处理子及全局视图缓存。

**API** :meth:`~torch_sla.DSparseTensor.solve`。

**扩展性**

.. list-table::
   :widths: 50 50

   * - .. image:: ../../../assets/benchmarks/dist_strong_scaling.png
          :width: 100%

     - .. image:: ../../../assets/benchmarks/dist_weak_scaling.png
          :width: 100%

强扩展(加速比对 rank)和弱扩展(时间对 rank,理想为平坦)。多 GPU 跑到
400M DOF 的运行见 :doc:`benchmarks`。

----

.. _op-distributed-cc:

分布式 connected_components
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``D.connected_components() -> (labels, n_components)``

分布式 FastSV:与单进程版本得到完全相同的分量标注,跨 rank 通过 halo 交换
计算。

**示例**

.. code-block:: python

   labels, n_components = D.connected_components()   # rank's owned-slice + global count

**可用于** :class:`~torch_sla.DSparseTensor`。对应
:ref:`SparseTensor.connected_components <op-connected-components>`。

**API** :meth:`~torch_sla.DSparseTensor.connected_components`。

**扩展性** 与单进程
:ref:`connected_components 扩展性 <op-connected-components>` 共用;分布式
强/弱扩展见 :ref:`distributed solve <op-distributed-solve>` 下的图。

----

.. _op-distributed-eigsh:

distributed eigsh
~~~~~~~~~~~~~~~~~

``D.eigsh(k=6, which='LM', maxiter=200) -> (w, V)``

分布式 LOBPCG,求前 k 个对称特征对,谱与单进程求解器一样与 rank 无关。

**示例**

.. code-block:: python

   w, V = D.eigsh(k=6, which='LM')      # same eigenvalues at every world size

**可用于** :class:`~torch_sla.DSparseTensor`。对应
:ref:`SparseTensor.eigsh <op-eigsh>`。

**API** :meth:`~torch_sla.DSparseTensor.eigsh`。

**扩展性** 与单进程 :ref:`eigsh 扩展性 <op-eigsh>` 共用;分布式强/弱扩展见
:ref:`distributed solve <op-distributed-solve>`。
