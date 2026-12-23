使用技巧 (Tips)
===============

过了 :doc:`快速开始 <introduction>` 之后,关于如何选择后端、方法和精度的
实用指引。直接法 vs 迭代法取舍背后的推理在 :doc:`backends`;实测数据在
:doc:`benchmarks`。

选择后端和方法
--------------

``backend="auto"`` 已经会按设备挑选合理的默认值;当你针对已知场景想选\ *最快*\ 的
路径时,可以参考下表:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - 硬件 / 场景
     - 后端 + 方法
     - 原因
   * - CPU,通用
     - ``scipy+lu``
     - 默认;机器精度（约 :math:`10^{-14}`）
   * - CPU,大规模 / 三维 SPD 或 HPD
     - ``pardiso``
     - 超节点 Cholesky（可选 ``mkl``,从不被 ``auto`` 选择;见
       :ref:`pardiso-backend-zh`）
   * - NVIDIA,< ~200 万 DOF
     - ``cudss+cholesky``
     - 最快的直接求解器
   * - 超大规模（> 200 万 DOF）,单 GPU
     - ``pytorch+cg``
     - :math:`O(n)` 内存;单卡实测达到 169M DOF（:doc:`benchmarks`）
   * - AMD ROCm 直接求解
     - ``strumpack``
     - 在没有 cuDSS 时提供多波前 LU
   * - 可移植 GPU 直接求解（CPU/CUDA/ROCm）
     - ``strumpack``
     - 所有设备共用同一代码路径
   * - 多 GPU / 多节点
     - :class:`~torch_sla.DSparseTensor`
     - 按行分片并自动做 halo 交换
   * - SPD 矩阵（NVIDIA CUDA）
     - ``cudss+cholesky``\ （通过 ``A.solve`` / ``A.factorize`` 配
       ``matrix_type="auto"`` 或 ``"spd"``,或显式指定 ``method="cholesky"``）
     - 约比 ``lu`` 快一倍;传入 ``matrix_type="spd"`` 可跳过属性检测（SciPy
       始终走 ``lu``;CPU 上做 Cholesky 请用 ``backend="pardiso"``）

.. tip::

   用迭代法求解器时请优先使用 **float64** —— float32 在病态 PDE 矩阵上可能
   卡住。

选择预处理器
------------

预处理器 :math:`M \approx A` 通过聚集 :math:`M^{-1}A` 的谱来减少迭代次数。可以
向 :func:`torch_sla.solve`\ （默认 ``None``）或 :func:`torch_sla.spsolve`\ （默认
``"jacobi"``）的 ``preconditioner=`` 参数传入字符串、
:class:`~torch_sla.PreconditionerConfig`、可复用的 :func:`torch_sla.amg` 对象,
或自定义可调用映射 ``r -> z``\ （:ref:`callable-preconditioner-zh`）:

.. list-table::
   :header-rows: 1
   :widths: 32 24 44

   * - 问题类型
     - ``preconditioner``
     - 效果
   * - 椭圆型 PDE（Poisson、扩散）
     - ``"amg"``
     - 在病态系统上把迭代次数减少 10--100 倍（已安装 PyAMG 时使用 PyAMG;
       可复用层次见 :ref:`amg-preconditioner-zh`）
   * - SPD、中等条件数
     - ``"ic0"``
     - 不完全 Cholesky;保持对称且开销低
   * - 一般病态矩阵
     - ``"ilu0"`` / ``"ssor"``
     - 适用面广的谱聚集
   * - 良态 / 不确定
     - ``"jacobi"``
     - 对角缩放,几乎无开销（:func:`~torch_sla.spsolve` 默认值）
   * - 非常良态
     - ``"none"`` / ``None``
     - 完全跳过预处理构建开销（:func:`~torch_sla.solve` 默认值）

跨求解复用计算
--------------

- 对\ **用同一矩阵的重复求解**,用 ``A.factorize()`` 分解一次,并对每个右端项复用
  那个 :class:`~torch_sla.SparseFactorization`:它在 CPU（SuperLU）和 CUDA（cuDSS）
  上行为相同,也能求解 ``A^H``,可微, ``refactor`` 接受同一模式的新数值。``A.lu()``
  在 CPU 上给出不可微的 :class:`~torch_sla.LUFactorization`\ （在 CUDA 上给出
  ``SparseFactorization``）。
- 在 CUDA 上,普通的 ``A.solve(b, backend="cudss")`` 已经通过
  :data:`~torch_sla.CUDSS_CACHE` 复用 cuDSS 的分析与因子（见 :ref:`cudss-plan-cache`）:
  同一模式请保留同一对 ``row`` / ``col`` 张量而不要每次重建;可微的 LU 求解需要容纳
  两个计划（``A`` 和 ``A^H``）。
- 新模式的 **首次** cuDSS 求解主要花在主机上的重排序:
  ``CudssOptions(host_nthreads=16, threading_lib=...)``\ （线程层
  ``libcudss_mtlayer_gomp.so`` 与 ``libcudss`` 一同发布）使它快了 2.4 到 5.4 倍
  （见 :ref:`cudss-accuracy`）。
- 要在许多次求解上套用同一组默认设置,把它们包进一个
  :class:`~torch_sla.SolverConfig` 作用域（见 :doc:`introduction` 的
  :ref:`配置求解 <zh-configuring-solves>` 一节）,而不是反复传同样的 kwargs。
- 迭代求解是朝着一个容差精化的,所以一个好的 ``x0``\ （例如时间循环中上一步
  的解）能减少迭代次数。

精度 vs 速度
------------

PyTorch 后端的迭代求解器（CG、BiCGStab 与 GMRES;其中 GMRES 使用 ``<=``）在
残差满足下式时立即停止:

.. math::

   \lVert b - A x_k \rVert_2 \;<\; \max\!\bigl(\mathrm{atol},\;\mathrm{rtol}\,\lVert b \rVert_2\bigr) .

MINRES 按自身相对 :math:`\lVert A \rVert \lVert x \rVert` 的后向误差准则停止,
LSQR / LSMR 则使用 Paige--Saunders 最小二乘停止准则。PyTorch 后端的默认值是
``atol=1e-10`` 与 ``rtol=1e-10``。在 :func:`~torch_sla.spsolve_batch_same_layout`
（以及 :class:`~torch_sla.ParallelBatchSolver`）中,默认相对容差仍为 ``rtol=1e-6``\
（``atol=1e-10``;其中 ``cg`` 与 ``gmres`` 使用 ``<=``）,因此只要
``1e-6 * ||b||_2 > atol``,单独传入更紧的 ``atol`` 不会生效 —— 传入
``rtol=1e-10``\ （与单系统 ``spsolve`` 一致）或 ``rtol=0.0``\ （仅按 ``atol``
停止）即可收紧。分布式求解中, :func:`torch_sla.solve` 默认
``rtol=1e-6``\ （``atol=1e-10``）,而 :meth:`D.solve() <torch_sla.DSparseTensor.solve>`
默认 ``rtol=0.0``\ （未传入 ``rtol`` 时仅按 ``atol=1e-10`` 停止）。SciPy 的
Krylov 方法（``cg``、``bicgstab``、``gmres``、``lgmres``、``qmr``）使用 SciPy
默认相对容差 ``1e-5`` 或 ``atol``;SciPy 的 ``minres`` 则把 ``atol``\ （默认
``1e-10``）作为其相对容差 ``rtol`` 传入。容差是一个\ *停止点,而非精度上限* ——
需要更多位数时把 ``atol`` 与 ``rtol`` 收紧到 ``1e-12``,代价是更多迭代。直接
求解器忽略容差并返回机器精度（约 :math:`10^{-14}`）;见
:ref:`直接法 vs 迭代法 <direct-vs-iterative>`。

- **直接法** 也不总能达到机器精度:cuDSS 对少数病态系统的因子给出 1e-10 甚至更差的
  相对残差,而且同一组因子每次求解的残差略有不同。一步迭代精化,
  ``cudss_options=CudssOptions(ir_n_steps=1)``,在所有测过的系统上消除了这一问题
  （降到约 1e-14）,每次分解 + 求解多花约 8% 时间;需要机器精度的残差时使用它
  （见 :ref:`cudss-accuracy`）。
- 要在求解不准确时得到提醒或保护,传入 ``check_residual=tol``:检查失败时抛出
  :class:`~torch_sla.SolveAccuracyError`、发出警告（``on_failure="warn"``）,或在
  cuDSS 上用 SciPy 的 SuperLU 重新求解（``on_failure="fallback"``）。检查的代价是每次
  求解一次稀疏乘积。

故障排查
--------

.. list-table::
   :header-rows: 1
   :widths: 32 34 34

   * - 现象
     - 常见原因
     - 解决方式
   * - 迭代求解停滞 / 不收敛
     - 在病态 PDE 上使用 float32
     - 切换到 ``float64``
   * - 迭代解的有效数字不够
     - ``atol`` / ``rtol`` 过松
     - 将 ``atol`` / ``rtol`` 收紧至 ``1e-12``
   * - 收敛缓慢（迭代次数过多）
     - 未加预处理器
     - 添加 ``preconditioner="amg"``\ （PDE）或 ``"ilu0"``
   * - 直接求解内存溢出
     - :math:`O(n^{1.5})` LU 填充
     - 改用 ``pytorch+cg``\ （迭代法,:math:`O(n)` 内存）
   * - cuDSS 残差高于预期
     - 病态分解未启用迭代精化
     - 传入 ``cudss_options=CudssOptions(ir_n_steps=1)`` 和/或
       ``check_residual=tol, on_failure="fallback"``
   * - AMD GPU 上 ``cudss`` 不可用
     - cuDSS 仅支持 NVIDIA
     - 在 ROCm 上改用 ``strumpack`` 做 GPU 直接求解
