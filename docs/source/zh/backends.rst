后端与能力矩阵 (Backends and Capability Matrix)
===============================================

torch-sla 会把每次 :func:`~torch_sla.solve` 调用分派到若干后端之一。你可以
通过 ``backend="..."`` 显式指定后端,也可以让 ``backend="auto"`` 根据设备、
dtype、问题规模以及已安装的可选依赖来选择。

当前的后端阵容及各自支持的能力:

.. list-table:: **能力矩阵**
   :widths: 11 8 8 8 10 12 10 10 10 10
   :header-rows: 1
   :class: capability-table

   * - 后端
     - CPU
     - CUDA
     - ROCm
     - 直接法
     - 迭代法
     - 复数
     - 批量
     - 分布式
     - Autograd
   * - ``scipy``
     - ✔
     - --
     - --
     - LU / UMFPACK
     - CG, BiCGStab, GMRES
     - ✔
     - 经由批量辅助函数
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
     - 经由 ``DSparseTensor``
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
     - ✔ (仅 V-cycle)
     - ✔ (仅 V-cycle)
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
     - Cholesky(超节点;仅 SPD / HPD)
     - --
     - ✔ (HPD)
     - --
     - --
     - ✔

.. note::

   **复数矩阵注意事项：**

   - ``backend="scipy", method="minres"`` 处理复数输入需要 SciPy ``>= 1.18``，
     旧版 SciPy 会抛出 ``TypeError``；请改用 ``backend="pytorch", method="minres"``
     或 ``method="gmres"`` / ``"lu"``。
   - ``backend="pyamg"`` 与 ``preconditioner="amg"`` / ``"pyamg"`` 通过
     ``method="smoothed_aggregation"`` 支持复数矩阵；PyAMG 的 Ruge-Stuben
     粗化仅支持实数，遇到复数输入会抛出 ``TypeError``。当
     ``preconditioner="auto"`` 为大规模病态复数矩阵选择 AMG 时，会自动启用
     smoothed aggregation。
   - ``backend="amgx"`` （ ``amgx_solve`` 、 ``amgx_preconditioner`` 、
     ``amg(..., backend="amgx")`` ）仅支持实数 ``float32`` / ``float64`` 输入，
     遇到复数输入会在入口处抛出 ``TypeError`` ；复数 CUDA 矩阵请改用
     ``backend="cudss"`` 或 ``backend="pytorch"`` 。将任意后端构造的实数
     :class:`~torch_sla.AMGPreconditioner` 或实数 ``PyAMGHierarchy`` 应用于
     复数向量（无论直接调用还是作为 ``preconditioner=M`` 传入复数求解），
     同样会在调用后端前抛出 ``TypeError`` 。
   - ``safetensors`` 写入函数（ ``save_sparse`` 、 ``save_dsparse`` 、
     ``save_sparse_sharded`` ）仅支持实数/整数张量，遇到复数输入会在入口处抛出
     ``TypeError`` ；请分别保存实部与虚部，或改用 Matrix Market 格式
     （ ``save_mtx`` / ``load_mtx`` ）。

.. note::

   **全部七个后端均经过正确性验证。** 每个后端都对照参考解做了校验,相对残差
   ‖Ax − b‖ / ‖b‖ 达到或接近机器精度。两条 GPU 直接法路径稳稳落在该范围内 ——
   在验证矩阵上实测 ``strumpack`` ≈ ``3e-13``、``amgx`` ≈ ``5.6e-13``。

.. note::

   ``cudss`` 和 ``pyamg`` 可从 PyPI 安装,但两个\ **原生编译**\ 后端 ——
   ``strumpack``\ (``torch-strumpack``)和 ``amgx``\ (``torch-amgx``)—— 是以
   **GitHub Releases 上的预编译 wheel** 形式发布的(不在 PyPI),而且每个
   wheel 的 ABI 都绑定到特定的 CUDA *和* PyTorch 版本。wheel 选择规则及一个
   具体的 ``pip install --no-deps`` 示例见安装指南中的
   :ref:`prebuilt-native-wheels`。

----

STRUMPACK 后端
--------------

``backend="strumpack"`` 是一个\ **可移植的多波前稀疏直接求解器**。与 cuDSS
(仅支持 NVIDIA CUDA)不同,STRUMPACK 用同一套 API 就能在 **CPU、CUDA 和
AMD ROCm** 上运行,支持实数矩阵(``torch-strumpack`` 仅编译了实双精度版本,
复数输入会抛出 ``TypeError``),并提供多波前 LU 分解。它是完全可微的:
梯度通过伴随(A\ :sup:`T`)求解流动,因此能像其他后端一样接入 autograd 流程。

实践中,在 cuDSS 无法触及的硬件上要做 GPU **直接**\ 求解时,STRUMPACK 就是
答案 —— 其中最重要的是 AMD ROCm GPU,那里没有 cuDSS。它需要可选的
``torch-strumpack`` 包,该包以 **GitHub Releases 上的预编译 wheel** 形式发布
(不在 PyPI;见 :ref:`prebuilt-native-wheels`),覆盖 Linux cpu / cuda / rocm
以及 macOS arm64。**Windows(CPU)也受支持** —— STRUMPACK 可在 Windows 上用
conda-forge 的 ``clang-cl``\ (C/C++)+ ``flang``\ (Fortran)构建,并链接到
MSVC 编译的 PyTorch(纯净环境下求解的相对残差约 1.7e-16);经 CI 构建的
预编译 Windows wheel 正在添加中::

    # 从下面这里获取匹配的 wheel
    #   https://github.com/sparsexlab/torch-strumpack/releases
    pip install --no-deps <release-url>/torch_strumpack-...-linux_x86_64.whl

----

.. _pardiso-backend-zh:

PARDISO 后端
------------

``backend="pardiso"`` 用 Intel oneMKL PARDISO 的超节点 Cholesky 分解,在嵌套剖分
排序(METIS)之后把 CPU 上的\ **对称(实数)或 Hermite(复数)正定**\ 矩阵分解为
``A = L L^H``,再用分解因子求解。它是可选后端, ``backend="auto"`` 从不选择它:

* **安装**:``pip install torch-sla[pardiso]``\ (或 ``pip install mkl``)。
  torch-sla 通过 ``ctypes`` 调用 MKL 的 ``pardiso_64`` C 接口,无需编译,因此
  在 Intel 发布 ``mkl`` wheel 的任何 Python 与 PyTorch 版本上都能用(Linux
  x86_64 与 Windows;Apple Silicon 的 macOS 没有),也可以使用库搜索路径上
  conda / oneAPI 提供的 MKL。只在 Linux x86_64 上测试过:**Windows 未经测试**。
  没有 MKL 时 ``torch_sla.is_pardiso_available()`` 为 ``False``,请求该后端会
  抛出 ``RuntimeError`` 并说明需要安装什么。
* **使用哪个 MKL**:按以下顺序找到的第一个 ``mkl_rt``:进程已经加载的那个
  (Linux 与 macOS,按文件名查找——例如通过用 MKL 构建的 NumPy 或 SciPy
  加载——这样一个进程里不会运行两份 MKL);已安装的 ``mkl`` 包的文件;Python
  安装的库目录(``lib``;Windows 上为 ``Library\bin``、``DLLs``、``bin``);
  动态链接器的搜索路径(``LD_LIBRARY_PATH``、``PATH``)。在 Windows 上,库所在
  目录在使用期间一直留在 DLL 搜索路径中,因为 MKL 从那里加载它的其他库。
* **用法**:``A.solve(b, backend="pardiso")``、``spsolve(..., backend="pardiso")``,
  或用 ``A.factorize(backend="pardiso")`` 保留分解因子供多次求解。
  ``matrix_type`` 可为 ``"auto"``、``"spd"`` 或 ``"hpd"``;其他类型抛出
  ``ValueError``。
* **检查**:PARDISO 只读取一个三角(分解的是上三角),因此先逐个元素、以对角元
  为单位检查矩阵在舍入误差范围内是否对称 / Hermite:
  ``|a_ij - conj(a_ji)| <= sqrt(eps) sqrt(|a_ii a_jj|)``, ``sqrt(eps)`` 在双精度
  下为 1.5e-8,单精度下为 3.5e-4;否则 ``ValueError`` —— 例如只在行上施加的
  Dirichlet 条件会被发现。用对角矩阵缩放行和列不改变检查结果,因此某些行上的
  大罚参数不会放宽其他行的检查。以这个单位计,有限元矩阵与 Galerkin 乘积
  ``P^T A P`` 的舍入不对称至多为 ``1 eps``,TensorMesh 的 ``G^T A G``\ (其中
  curl-curl 部分相互抵消)为 ``2.5e4 eps``\ (5.6e-12)。``check_residual`` 针对
  给定的矩阵本身计算残差。非正定矩阵会在分解时失败
  (出现非正主元):抛出 ``error == -4`` 的 :class:`~torch_sla.PardisoError`;
  若 ``on_failure="fallback"``,则给出 :class:`~torch_sla.SolverFallbackWarning`
  并改用 SuperLU 求解。
* **复用与梯度**:一次分解服务于所有右端项、伴随求解(``A^H = A``)以及反向
  传播;:meth:`~torch_sla.SparseFactorization.refactor` 只重做数值分解。对矩阵
  值的梯度与 cuDSS 对称类型的约定相同,针对每个存储的元素:对保持矩阵对称 /
  Hermite 的扰动是精确的。
* **精度**:float64 / complex128;float32 / complex64 以单精度分解。
* **线程**:PARDISO 运行在 ``mkl_rt`` 加载时选定的线程层的 OpenMP 线程上。在
  Linux 上含 PyTorch 的进程中,PyTorch 的 wheel 会加载 GNU OpenMP(``libgomp``),
  此时选定的是 MKL 的 GNU 线程层(即使设置了 ``MKL_THREADING_LAYER=INTEL``):
  MKL 与 PyTorch 共用同一个 OpenMP 运行时,PARDISO 的线程数就是 PyTorch 的
  线程数——``torch.set_num_threads`` 会同时改变两者——除非在首次调用前设置了
  ``MKL_NUM_THREADS``\ (或 ``MKL_DOMAIN_NUM_THREADS="MKL_DOMAIN_PARDISO=<n>"``)。
  进程中没有 GNU OpenMP 时则是 Intel OpenMP。(在 Linux 上用 MKL 2026.3 与
  PyTorch 2.10 实测。)每个分解在之后的重新分解、求解与释放中都沿用创建时的
  线程数:线程数少于分析阶段时,数值分解曾经崩溃、挂起,或把正定矩阵报告为
  非正定。
* **许可证**:绑定是 torch-sla 自己的代码(Apache-2.0)。torch-sla 不附带 MKL;
  ``pip install mkl`` 安装 Intel 的软件包:``mkl``、``tbb`` 与 ``tcmlib`` 采用
  Intel Simplified Software License, ``intel-openmp`` 与 ``intel-cmplr-lib-ur``
  采用 Intel End User License Agreement for Developer Tools, ``umf`` 采用带 LLVM
  例外的 Apache-2.0。它们都不对调用该库的代码施加任何条款。

**实测**\ (``benchmarks/solvers/benchmark_pardiso_cholesky.py``;AMD EPYC
9654,16 核,float64,PyTorch 2.10,MKL 2026.3):方形 / 立方体网格上
``-div grad u + u`` 的 ``Q_k`` 有限元矩阵。下表为分解(含分析)时间与其增加的
峰值内存,对比 SciPy 的 SuperLU(``backend="scipy"``):

.. list-table::
   :header-rows: 1

   * - 矩阵
     - 行数
     - SuperLU
     - PARDISO,16 线程
     - PARDISO,1 线程
   * - 2-D,Q1
     - 100 489
     - 0.55 s,410 MiB
     - 0.21 s,211 MiB
     - 0.28 s,151 MiB
   * - 2-D,Q2
     - 100 489
     - 1.07 s,582 MiB
     - 0.33 s,225 MiB
     - 0.38 s,204 MiB
   * - 3-D,Q1
     - 103 823
     - 152 s,9.0 GiB
     - 0.94 s,698 MiB
     - 3.2 s,606 MiB
   * - 3-D,Q2
     - 103 823
     - 220 s,9.9 GiB
     - 1.5 s,897 MiB
     - 4.1 s,831 MiB
   * - 3-D,Q1
     - 262 144
     - 1 429 s,38.0 GiB
     - 3.0 s,2.1 GiB
     - 17.4 s,1.9 GiB
   * - 2-D,Q1
     - 1 000 000
     - 13.7 s,4.8 GiB
     - 2.9 s,2.0 GiB
     - 3.9 s,1.5 GiB
   * - 2-D,Q2
     - 1 002 001
     - 38.3 s,7.2 GiB
     - 4.0 s,2.4 GiB
     - 5.0 s,1.9 GiB
   * - 3-D,Q1
     - 1 000 000
     - 24 min 后 ``MemoryError``
     - 30 s,11.7 GiB
     - 247 s,11.1 GiB

在 1 000 000 行的 3-D 矩阵上,SuperLU 运行 24 分钟后以 ``MemoryError`` 终止,
此时只用了可用 128 GiB 中的 31 GiB(SciPy 的 SuperLU 用 32 位整数计数其因子的
非零元)。在 TensorMesh 的 Nédélec 与 Raviart-Thomas 单元的 curl-curl 与
div-div(加质量项)矩阵上(216 372 到 319 560 行),PARDISO 的分解耗时
2.2–4.7 s、内存 1.0–1.9 GiB;SuperLU 则需要 963 s 和 28 GiB(Nédélec,2 次)、
402 s 和 15 GiB(Raviart-Thomas,2 次),而 Nédélec 1 次单元的矩阵 30 分钟内未
完成。

``spsolve`` 的反向传播中,PARDISO 直接用已有的因子求解(0.004–0.4 s),而
SuperLU 需要重新分解,耗时与前向相同。梯度与 SuperLU 的结果在矩阵条件数允许
的范围内一致(相对误差 2e-13 到 6e-10)。采用对称排序
(``permc_spec="MMD_AT_PLUS_A"``)的 SuperLU 比默认排序快 1.8–8 倍,但在 2-D
中仍比 PARDISO 慢 1.5–3.5 倍,在 3-D 中慢 19–71 倍,在 TensorMesh 的矩阵上慢
25–240 倍。进程中的第一次分解还要
加载 MKL 的计算内核:从网络文件系统加载时最多约 2.5 s。

参考文献:O. Schenk and K. Gärtner, *Solving unsymmetric sparse systems of
linear equations with PARDISO*, Future Generation Computer Systems 20(3),
475-487, 2004;G. Karypis and V. Kumar, *A fast and high quality multilevel
scheme for partitioning irregular graphs*, SIAM Journal on Scientific
Computing 20(1), 359-392, 1998。

----

平台可用性
----------

直接法后端会绑定到各厂商的库;下表记录了每个后端如今能在哪些操作系统上构建。

.. list-table::
   :widths: 18 14 14 14 40
   :header-rows: 1

   * - 后端
     - Linux
     - Windows
     - macOS
     - 备注
   * - ``scipy``
     - ✔
     - ✔
     - ✔
     - 纯 SciPy;UMFPACK 可经 ``scikit-umfpack`` 选装。
   * - ``pytorch``
     - ✔
     - ✔
     - ✔
     - PyTorch 原生;当 ``torch.cuda.is_available()`` 时 CUDA / ROCm 路径
       生效(ROCm 版的 torch 会自报为 ``cuda``)。
   * - ``strumpack``
     - ✔
     - ✔ (CPU)
     - ✔ (arm64)
     - 多波前稀疏直接求解器(多波前 LU,实数 + 复数)。Linux 上的
       CPU / CUDA / ROCm 以及 macOS arm64 经由 ``torch-strumpack``
       (GitHub-Release wheel,:ref:`prebuilt-native-wheels`)。
       **Windows(CPU)受支持** —— 用 ``clang-cl`` + ``flang`` 构建;
       经 CI 的预编译 Windows wheel 待发布。
   * - ``cudss``
     - ✔
     - ✔
     - --
     - 需要 ``nvmath-python[cu12]`` + NVIDIA CUDA。NVIDIA 不支持 macOS。
   * - ``pyamg``
     - ✔
     - ✔
     - ✔
     - setup 阶段经可选依赖 ``pyamg``\ (``pip install pyamg``)在 CPU 上
       运行;V-cycle 通过 ``torch.sparse`` 分派,因此 cycle 本身会在矩阵
       所在的任意设备上运行。**跨平台 AMG**:macOS 得到 CPU AMG,
       CUDA 机器得到 GPU V-cycle。该 cycle(l1-Jacobi 光滑,最粗层在 setup
       时一次求逆)对任意对称正定矩阵都是固定的对称正定预处理器。
   * - ``pardiso``
     - ✔ (x86_64)
     - ✔
     - --
     - 经 ``ctypes`` 调用 Intel oneMKL PARDISO;需要 ``mkl``
       (``pip install torch-sla[pardiso]``)。已在 Linux x86_64 上测试;
       Windows 有 ``mkl`` wheel 但未测试。Intel 不为 Apple Silicon 提供 MKL。

----

``backend="auto"`` 在何时选谁
--------------------------------

* **NVIDIA CUDA 张量**:先试 ``cudss``\ (最好的直接求解器)->
  ``pytorch``\ (迭代法兜底)。
* **AMD ROCm 张量**:cuDSS **仅限 NVIDIA**,在这里永不运行,因此 auto 路径
  使用 ``pytorch``\ (迭代法),需要直接求解时则用 ``strumpack``
  (ROCm 上可移植的多波前直接求解器)。
* **CPU 张量,小 / 中规模**:优先 ``scipy`` LU。
* **CPU 张量,大规模或重复求解**:``pytorch`` CG / BiCGStab 能让内存占用
  保持平稳。
* ``pardiso`` 从不被自动选择:对 CPU 上的对称 / Hermite 正定矩阵请显式指定。

当你需要精确控制时,随时用 ``backend="..."`` 覆盖(例如用 ``backend="cudss"``
强制在 NVIDIA 上做直接 GPU 求解,或在没有 cuDSS 的 AMD ROCm 上用
``backend="strumpack"`` 做直接 GPU 求解)。

----

.. _cudss-plan-cache:

cuDSS:复用分析与分解因子
------------------------

cuDSS 求解分三个阶段:**分析**\ (降低填充的重排序与符号分解,只取决于稀疏模式,
占首次求解耗时的 85% 到 95%)、**数值分解**\ (取决于数值)和\ **求解**\ (取决于右端项)。
所有 cuDSS 求解 —— ``backend="cudss"`` 的 ``solve`` / ``solve_batch`` / ``spsolve``、
cuDSS 的反向传播、CUDA 上行列式的梯度 —— 都从 :data:`torch_sla.CUDSS_CACHE` 取求解器,
它按稀疏模式保留最近用过的 cuDSS 状态(分析与因子一起):

* 同一矩阵再次求解:只做求解阶段;
* 已知模式的新数值:数值分解 + 求解;
* 新模式:三个阶段全部执行,与以前相同。

模式按精确比较识别:每次查找都通过 ``torch.equal`` 将 ``row`` / ``col`` 与
缓存中保存的私有索引副本逐元素比对(不凭对象身份或 ``_version`` 跳过比对,因此
常规原地修改、``.data`` 写入以及外部共享缓冲区修改都会被检测到);数值 dtype、
索引 dtype、矩阵类型和设备都是键的一部分。

**反向传播复用前向的因子**:Cholesky、LDLᴴ 和实数 LDLᵀ 直接用它们求解伴随系统,
复对称 LDLᵀ 通过共轭右端项复用。一般矩阵(LU)需要 ``A^H`` 的因子,cuDSS 无法从
``A`` 的因子得到,因此是第二个计划:**可微的一般矩阵求解保留两个计划**,需要
``max_plans >= 2`` 以及两倍于单个计划的字节预算,否则 ``A`` 与 ``A^H`` 互相驱逐,
每次前向和反向都要重做完整分析(``CUDSS_CACHE.stats()["evictions"]`` 可以看到)。
对称和 Hermite 类型只保留一个。

**内存。** 一个计划在 GPU 上保存 cuDSS 的因子:3-D Laplace 算子在 1 万未知数时约
0.03 GiB,10 万时 0.36 GiB,100 万时 7.9 GiB(Cholesky;LU 约为其 1.5 倍)。
默认最多 8 个计划、每块 GPU 显存的 25%,最久未用的先被释放;超出预算的计划只用于本次
求解随即释放;显存不足时缓存会释放所有空闲计划、清空 PyTorch 的 CUDA 缓存并重试一次。

.. code-block:: python

   from torch_sla import CUDSS_CACHE

   CUDSS_CACHE.stats()          # plans, bytes per device, hits, analyses, evictions, ...
   CUDSS_CACHE.set_limits(max_plans=8, max_bytes=8 * 2**30)
   CUDSS_CACHE.set_limits(max_bytes="auto")   # back to 25 % of each GPU
   CUDSS_CACHE.clear()          # free every plan now
   CUDSS_CACHE.enabled = False  # keep nothing (also frees every plan)

**关闭。** ``CUDSS_CACHE.enabled = False``,或在导入 ``torch_sla`` 之前设置环境变量
``TORCH_SLA_CUDSS_CACHE=0``\ (或 ``false``、``off``),即恢复 0.4.1 的行为:每次求解
都重新分析、分解、求解,不在 GPU 上保留任何东西。

**失败。** cuDSS 报告失败的分解(``INFO != 0``,例如对非正定矩阵做 Cholesky)抛出
:class:`~torch_sla.CudssFactorizationError`;某个 cuDSS 阶段抛出异常时给出
:class:`~torch_sla.CudssError`。两种情况下相关的求解器都会被释放。COO 中有重复项时,
存储的数值由 ``index_add_`` 求和,其舍入在 CUDA 上可能逐次不同:未改变的矩阵可能被再
分解一次(结果相同)。在 ``torch.use_deterministic_algorithms(True)`` 下 PyTorch 会按确定的
顺序求和(在 PyTorch 2.12 上测得)。

需要自己持有因子时 —— 多个右端项、伴随求解、同一模式的新数值、梯度 —— 使用
:meth:`SparseTensor.factorize <torch_sla.SparseTensor.factorize>`,它返回
:class:`~torch_sla.SparseFactorization`,其因子是私有的(不计入缓存预算),由
``free()`` 或 ``with`` 块释放。

----

.. _cudss-accuracy:

cuDSS:选项、残差检查与回退
--------------------------

**具名选项。** :class:`~torch_sla.CudssOptions` 给出值得调整的 cuDSS 设置 —— 迭代精化、
选主元、匹配、重排序以及重排序所用的主机线程数。``solve``、``solve_batch``、``spsolve``、
``spsolve_batch_*`` 系列函数、:func:`torch_sla.solve` 和 :class:`~torch_sla.SolverConfig`
通过 ``cudss_options=`` 接受它, :meth:`~torch_sla.SparseTensor.factorize` 通过
``options=`` 接受它。选项同时作用于前向和伴随求解,并且是 :data:`~torch_sla.CUDSS_CACHE`
中计划键的一部分(相同的选项共享计划,不同的选项不共享)。其他后端忽略它。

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

   * - 字段
     - cuDSS 参数
     - 取值
   * - ``ir_n_steps``
     - ``IR_N_STEPS``
     - 每次求解的精化步数, ``>= 0`` (cuDSS 默认 0)
   * - ``pivot_type``
     - ``PIVOT_TYPE``
     - ``"auto"``、``"none"``、``"col"``、``"row"``、``"diagonal"``、
       ``"local_block"``、``"bunch_kaufman"``
   * - ``pivot_threshold``、``pivot_epsilon``
     - ``PIVOT_THRESHOLD``、``PIVOT_EPSILON``
     - 有限数值
   * - ``pivot_epsilon_alg``
     - ``PIVOT_EPSILON_ALG``
     - ``"default"``、``"scaled"``、``"static"``
   * - ``matching``
     - ``MATCHING_ALG``
     - ``"auto"``、``"none"``、``"max_diag_count"``、``"max_diag_product"``、
       ``"max_diag_sum"``、``"max_min_diag"``、``"max_min_diag_alt"``
   * - ``reordering``
     - ``REORDERING_ALG``
     - ``"default"``、``"nd"``、``"amd"``、``"colamd"``、``"btf_colamd"``、``"none"``
   * - ``host_nthreads``
     - ``HOST_NTHREADS``
     - ``>= 1``;需要线程层(``threading_lib`` 或环境变量 ``CUDSS_THREADING_LIB``)
   * - ``extra``
     - 任意 ``ConfigParam``
     - 原样传入的 ``{name: number}`` 设置,风险自负(不能设置上面字段所对应的参数)

**何时使用** ``ir_n_steps=1``。cuDSS 的因子偶尔会比平常差得多。在 1344 个复对称 Maxwell
系统(13 853 个未知数,LDLᵀ)上,相对残差 ``||A x - b||_inf / ||b||_inf`` 的中位数是
2.7e-13,最大却到 5.9e-10,而这些矩阵的条件数并不比典型矩阵差,且用同一组因子多次求解时
残差会变化;任何选主元、匹配或阈值设置都消除不了它。cuDSS 的一步迭代精化把其中最差的降到
4e-14,每次分解 + 求解多花约 8% 时间(LU 相同;更多步数没有进一步改善)。在一个对称不定的
鞍点系统(带 ``-1e-8`` 对角乘子的二维 Laplace 算子,1 125 和 12 500 个未知数)上,它把残差
从 3e-8 到 5e-8 降到 3e-16 到 5e-16(SciPy 的 SuperLU:1e-15)。保留因子的求解相对代价更高:
那里是普通求解的 1.5 到 1.9 倍(精化多做一次稀疏乘积和一次三角求解),而重新分解 + 求解只多
9% 到 16%。需要接近机器精度的
残差时(生成训练数据、对大量求解求导)或残差检查(见下)失败时请打开它。cuDSS 拒绝的设置 ——
对称类型的 ``"bunch_kaufman"`` 以及全局 ``"col"`` / ``"row"`` 选主元(cuDSS 0.8)——
抛出 :class:`~torch_sla.CudssError`。不提供 ``DETERMINISTIC_MODE``:它在 cuDSS 0.8 上
使进程中止。

**主机线程。** cuDSS 在主机上做重排序,而重排序占新模式首次求解的大部分时间。使用 cuDSS 的
线程层(``libcudss_mtlayer_gomp.so``,与 ``libcudss`` 一同发布)和 ``host_nthreads=16``
时,它在 1 万到 100 万未知数上快了 2.4 到 5.4 倍。库路径通过 ``threading_lib`` 或
``CUDSS_THREADING_LIB`` 给出;两者都没有时,cuDSS 求解使用这些选项时 ``host_nthreads``
抛出 ``ValueError``。

**残差检查。** ``check_residual=tol`` (``solve``、``solve_batch``、``spsolve``、
:func:`torch_sla.solve`、:class:`~torch_sla.SolverConfig` 和 ``SparseFactorization.solve``
均支持)在求解之后对每个右端项 ``j`` 检查

.. math::

   \rho_j = \frac{\lVert b_j - A x_j \rVert_\infty}{\lVert b_j \rVert_\infty} \le \mathrm{tol}

(分解的伴随求解用 ``A^H``;非有限数据给出 NaN,判为失败; ``b_j = 0`` 给出 0 或无穷大)。
它只花一次稀疏乘积,不记录计算图,对所有后端都可用。该乘积用 ``index_add_`` 求和,
其 CUDA 实现使用原子加法,所以报告的残差最后几位可能逐次不同;在
``torch.use_deterministic_algorithms(True)`` 下 PyTorch 改用其确定性实现(PyTorch 2.12
实测:检查照常运行,不会被拒绝)。``on_failure`` 决定检查失败时的行为:

.. list-table::
   :header-rows: 1
   :widths: 20 42 38

   * - ``on_failure``
     - 检查失败
     - :class:`~torch_sla.CudssError`
   * - ``"raise"`` (默认)
     - :class:`~torch_sla.SolveAccuracyError` (``relative_residual``、
       ``tolerance``、``backend``)
     - 向上传播
   * - ``"warn"``
     - :class:`~torch_sla.SolveAccuracyWarning`;返回结果
     - 向上传播
   * - ``"fallback"``
     - 用 SciPy 的 SuperLU 重新求解
     - 用 SciPy 的 SuperLU 重新求解(没有 ``check_residual`` 时也是)

**回退** 只针对 cuDSS(其他后端把 ``"fallback"`` 当作 ``"raise"``):系统在 CPU 上由
SciPy 的稀疏 LU 重新求解,结果移回原设备;SciPy 求解完成后, :class:`~torch_sla.SolverFallbackWarning`
说明原因(残差和容差,或 cuDSS 的错误), ``CUDSS_CACHE.stats()["fallbacks"]`` 计数。
精确奇异的矩阵使 SciPy 抛出它自己的错误,不发警告也不计数。
回退的结果同样被检查(失败则抛出 ``backend="scipy"`` 的
:class:`~torch_sla.SolveAccuracyError`),其反向传播也在 SciPy 上进行。显存不足不是 cuDSS
错误,总是向上传播。``spsolve(..., info={})`` 和 ``torch_sla.solve(..., return_info=True)``
报告产生结果的后端和方法、``fallback``、``relative_residual`` 和 ``npivots`` (只在请求时
从 cuDSS 读取)。

批量中(批量 ``SparseTensor``、``solve_batch``)每个系统单独检查:``"raise"`` 在第一个
失败的系统处停止, ``"warn"`` 对每个失败的系统发出警告, ``"fallback"`` 只重新求解失败的系统。

:meth:`SparseFactorization.solve <torch_sla.SparseFactorization.solve>` 用对象自己保存的
矩阵副本做检查。使用 ``"fallback"`` 时,检查失败的求解改用该副本的 SuperLU 因子重新求解,
这些因子在第一次回退时建立并保留到 ``refactor()`` / ``free()``;之后的求解仍然先用 cuDSS,
``info()`` 报告 ``relative_residual`` 和 ``fallbacks``。``fac.solve`` 中的 cuDSS 错误
无论 ``on_failure`` 为何都会释放因子并向上传播(对象没有保留可用于重建的数值副本)。

.. code-block:: python

   x = A.solve(b, backend="cudss", check_residual=1e-10, on_failure="fallback")

   with SolverConfig(backend="cudss", cudss_options=CudssOptions(ir_n_steps=1),
                     check_residual=1e-10, on_failure="warn"):
       x, info = torch_sla.solve(A, b, return_info=True)
   info.relative_residual, info.fallback, info.npivots

----

.. _direct-vs-iterative:

直接法 vs 迭代法:精度与复杂度
------------------------------

精度表中,直接法后端标注 ``~1e-14``,迭代法标注 ``~1e-6``。这道差距是结构性
的,而不是 bug:

* **直接法**\ 求解器对矩阵做分解(``LU`` / ``Cholesky`` / ``LDL``)再回代。结果
  *在浮点舍入意义下是精确的* —— 对一个良态的 ``float64`` 系统,相对残差落在
  机器 epsilon 附近(``~1e-14`` 到 ``~1e-16``)。没有收敛旋钮;你一次性付出分解
  代价,换来一个完全精确的答案。
* **迭代法**\ 求解器(CG、BiCGStab、GMRES 等)不断精化一个猜测,直到残差
  降到你设定的\ *容差*\ 以下(``atol`` / ``rtol``,PyTorch 后端默认 ``1e-10``;
  分布式 :func:`torch_sla.solve` 默认 ``rtol=1e-6``,大多数 SciPy Krylov 方法
  默认 ``1e-5``;基准测试表以 ``1e-6`` 运行)。它们在容差处停止,所以答案只精确到
  你要求的程度。把 ``atol`` / ``rtol`` 收紧到 ``1e-12``,残差就跟着下去 —— 代价
  是更多迭代。``A`` 的病态程度(其条件数)决定了每一位精度要花多少次迭代。

所以基准测试表中的 ``~1e-6`` 是个\ *设定的停止点*,而不是精度上限。正是这种取舍
让迭代路径具备可扩展性:它从不形成分解所产生的稠密填充。

.. list-table:: 直接法 vs 迭代法的代价(``n`` 个未知数, ``nnz`` 个非零元, ``m`` 次迭代)
   :widths: 18 27 27 28
   :header-rows: 1

   * - 求解器
     - 时间
     - 空间
     - 精度
   * - 直接法 (LU / Cholesky)
     - :math:`O(n^{1.5})`\ (二维)到 :math:`O(n^{2})`\ (三维)
     - :math:`O(n\log n)` 到 :math:`O(n^{4/3})` 的填充
     - 精确到舍入(``~1e-14``)
   * - 迭代法 (CG / GMRES)
     - :math:`O(m\cdot nnz)`
     - :math:`O(n + nnz)`
     - 受容差限制(``atol`` / ``rtol``,PyTorch 默认 ``1e-10``)

对一个稀疏 PDE 矩阵, ``nnz = O(n)``,所以一次迭代扫描在 :math:`O(n)` 内存下
花费 :math:`O(m\,n)` 时间,而直接法分解的填充才是超过几百万未知数后耗尽内存
的元凶(见 :doc:`benchmarks`)。当你需要最后几位精度、或有很多右端项可复用
同一次分解时,选直接法;当矩阵很大且迭代容差(如 ``1e-6`` 到 ``1e-10``)已经
够用时,选迭代法。

----

把它们组合起来
--------------

能力矩阵直接映射到 :func:`~torch_sla.solve` 的参数:任何单元格为 ✔ 的组合都
受支持::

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

.. _callable-preconditioner-zh:

自定义预处理器
~~~~~~~~~~~~~~

任何线性映射 ``r -> z`` 都可以作为 PyTorch 后端 Krylov 方法的预处理器:把这个
callable 作为 ``preconditioner`` 传入即可,例如一个 AMG 循环、一个辅助空间预处理
器、或你自己的光滑器的若干次扫描。该映射在无计算图的情况下应用,因此不会对它求
导;关于 ``b`` 和 ``A`` 的值的梯度与其他求解一样来自伴随求解,而伴随求解使用同一
个映射::

    d = ...                                  # what the map needs, built once
    def M(r):                                # [n] -> [n], dtype and device of b
        return r / d

    x, info = solve(A, b, method="cg", preconditioner=M,
                    rtol=1e-8, atol=0.0, return_info=True)
    info.iter_count, info.converged, info.breakdown
    loss(x).backward()                       # adjoint CG with the same M
    info.adjoint_iter_count, info.adjoint_converged

- ``"cg"`` 和 ``"minres"`` 需要对称(Hermitian)正定的映射(不检查对称性:不对称
  的映射可能使它们无法收敛); ``"bicgstab"`` 和 ``"gmres"`` 接受任何非奇异映射,
  作为右预处理应用(它们监控的是 ``A x = b`` 的残差)。 ``backend="auto"`` 即
  PyTorch 后端, ``method="auto"`` 即 BiCGStab;其他后端或方法,或
  ``mixed_precision=True``,会抛出 ``ValueError``。
- 映射每次接收一个 ``[n]`` 向量( ``[n, K]`` 右端项的各列依次求解),并且必须返回
  形状、dtype 和设备都相同的张量。求解进行期间不要原地修改 ``A`` (其值或索引):
  对已排序的 COO 输入,PyTorch 后端直接共享其底层存储。
- 反向传播用同样的方法、容差和映射求解 ``A^H lambda = dL/dx``,其右端项被归一化
  为单位范数(因此梯度与损失的尺度无关):它在相对 ``||dL/dx||`` 达到
  ``max(atol, rtol)`` 时停止,给定 ``adjoint_rtol`` 时则在 ``adjoint_rtol`` 处停止
  (当正向求解由大于 ``rtol`` 的 ``atol`` 决定停止时, ``adjoint_rtol=rtol`` 使梯度与
  ``x`` 同样精确)。对 CG 和 MINRES,这正是预处理后的伴随系统(映射是自伴的)。
  BiCGStab 和 GMRES 原样应用映射而不是它的伴随:伴随求解收敛时解不变,但它可能
  需要更多迭代,甚至停滞。例如 ``A = diag(e^{i theta})`` ( ``theta`` 取自
  ``[0, pi)`` )配 ``M = A^{-1}`` 时,正向求解一次迭代即收敛,而
  ``A^H M = diag(e^{-2 i theta})`` 的特征值环绕原点:200 个未知数时伴随 GMRES 在
  5000 次迭代内不收敛。请检查 ``info.adjoint_converged`` (未收敛的伴随求解会发出
  警告)。
- 迭代在 ``||r||_2 < max(atol, rtol ||b||_2)`` 时停止(MINRES 除外,它按自身相对
  ``||A|| ||x||`` 的后向误差准则停止)。使用 callable 的 CG 在
  第一次发现映射或 ``A`` 不正定( ``r^H z <= 0`` 、 ``p^H A p <= 0`` )时也会停止,
  MINRES 在 ``r != 0`` 而 ``r^H z = 0`` 时停止,并且每种方法在某一步会产生 NaN 或
  无穷大时都会停止:返回最后一个迭代值, ``info.breakdown`` 说明原因并发出警告。在
  ``maxiter`` 内未收敛的求解(无论正向还是伴随, ``info.adjoint_converged`` )同样
  会发出警告。

``SolveInfo.iter_count`` 和 ``converged`` 来自迭代方法的循环(PyTorch 后端、
PyAMG、SciPy 的 Krylov 方法)—— ``converged`` 是循环自身的判定,而
``SolveInfo.residual`` 是所返回解的真实残差 ``||b - A x||_2``;反向传播运行之后,
``adjoint_*`` 字段来自伴随求解。
单个右端项的 CG 还在 ``info.residual_norms`` 中保存各次迭代的残差范数。

二阶导数（ ``create_graph=True`` ）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``torch_sla`` 中每个可微操作要么计算精确的二阶导数（Hessian 向量积、
``gradgradcheck`` ），要么在所有求导路径（ ``.backward()`` 、
``torch.autograd.grad`` 、 ``allow_unused=True`` ，以及损失经由另一条路径同样到达
同一输入）上统一抛出 ``RuntimeError`` 。带 ``create_graph=True`` 的一阶导数在所有
路径上均正常返回。

.. list-table:: 各后端与操作的二阶导数支持情况
   :header-rows: 1
   :widths: 34 22 44

   * - 后端 / 操作
     - 二阶导数
     - 实现方式 / 说明
   * - ``solve`` / ``spsolve`` ， ``backend="pytorch"``
     - 支持
     - 通过 ``SparseLinearSolvePyTorch`` 对伴随求解求导（所有方法，有无预处理器均可）。
   * - ``solve`` / ``spsolve`` ， ``backend="pyamg"``
     - 支持
     - 通过 ``SparseLinearSolvePyAMG`` 对伴随求解求导（Ruge-Stuben 与 smoothed aggregation）。
   * - ``solve`` / ``spsolve`` ， ``backend="pardiso"``
     - 支持
     - 经由 :class:`~torch_sla.SparseFactorization` 复用 Cholesky 因子对伴随求解求导。
   * - :meth:`SparseTensor.factorize` + ``.solve()`` （ ``scipy`` 、 ``cudss`` 、 ``pardiso`` ）
     - 支持
     - 通过保留的分解因子（ ``_FactorizationSolve`` ）对伴随求解求导。
   * - ``solve`` / ``spsolve`` ， ``backend="scipy"``
     - 抛出 ``RuntimeError``
     - 伴随求解在计算图之外运行；需要二阶导数请改用 ``A.factorize(backend="scipy").solve(b)`` 或 ``backend="pytorch"`` / ``"pyamg"`` / ``"pardiso"`` 。
   * - ``solve`` / ``spsolve`` ， ``backend="cudss"``
     - 抛出 ``RuntimeError``
     - 伴随求解在计算图之外运行；需要二阶导数请改用 ``A.factorize(backend="cudss").solve(b)`` 或 ``backend="pytorch"`` / ``"pyamg"`` 。
   * - ``solve`` / ``spsolve`` ， ``backend="amgx"``
     - 抛出 ``RuntimeError``
     - 伴随求解在计算图之外运行。
   * - ``solve`` / ``spsolve`` ， ``backend="strumpack"``
     - 抛出 ``RuntimeError``
     - 伴随求解在计算图之外运行。
   * - :func:`~torch_sla.spsolve_batch_same_layout` （ ``cg`` 、 ``bicgstab`` 、 ``gmres`` 、 ``minres`` 、 ``lsqr`` 、 ``lsmr`` ，实数与复数）
     - 支持
     - 通过 ``BatchSparseLinearSolveSameLayout`` 对批量伴随求解求导（任意阶精确）。
   * - :func:`~torch_sla.spsolve_batch_same_layout` （ ``cudss_*`` 、 ``strumpack`` ）
     - 抛出 ``RuntimeError``
     - 伴随求解在计算图之外运行；请改用受支持的 PyTorch 迭代方法，或使用 ``backend="pytorch"`` / ``"pyamg"`` / ``"pardiso"`` 的 :meth:`SparseTensor.solve_batch` 。
   * - ``SparseTensor @ SparseTensor`` （实数与复数）
     - 支持
     - 递归稀疏-稀疏反向传播（任意阶精确， ``O(nnz)`` 内存）。
   * - :func:`~torch_sla.galerkin_product`
     - 抛出 ``RuntimeError``
     - 稀疏-稀疏反向传播在计算图之外运行。
   * - :func:`~torch_sla.vi_solve` （显式可微 ``jacobian_fn`` 与内置 ``linear_solver`` ）
     - 支持
     - 在严格互补条件下对有效集隐函数伴随系统（含雅可比与线性求解）求导；对非线性问题若 ``jacobian_fn`` 切断了 ``u`` 或 ``params`` 的梯度，高阶导数将不准确。三阶及以上导数需要二阶可微的 ``linear_solver`` （ ``pytorch`` / ``pyamg`` / ``pardiso`` ）。
   * - :func:`~torch_sla.vi_solve` （ ``jacobian_fn=None`` 或可调用 ``linear_solver`` ）
     - 抛出 ``RuntimeError``
     - 无矩阵 Krylov 或自定义可调用求解器的伴随在计算图之外运行。
   * - :func:`~torch_sla.nonlinear_solve` 、 ``SparseTensor.nonlinear_solve()``
     - 抛出 ``RuntimeError``
     - 隐函数伴随求解在计算图之外运行。
   * - ``SparseTensor.det()`` 、 ``logdet(method="hutchinson")`` 、 ``eigsh()`` 、 ``svd()``
     - 抛出 ``RuntimeError``
     - 仅支持一阶伴随导数（不对 ``A^{-T}`` / 特征向量 / 奇异向量求导； ``1x1`` ``eigsh()`` 具有结构上常数的特征向量，任意阶保持精确）。
   * - ``SparseTensor.eigs()`` （非 Hermite， ``n <= 1024`` ）
     - 支持
     - 使用原生 ``torch.linalg.eig`` 自动求导（对称 / Hermite 输入分派到上述 ``eigsh()`` ；非 Hermite 且 ``n > 1024`` 开启 ``requires_grad=True`` 时抛出 ``NotImplementedError`` ）。
   * - ``SparseTensor @ dense`` 、 ``dense @ SparseTensor`` 、逐元素运算与归约
     - 支持
     - 原生 PyTorch 自动求导。

----

.. _amg-preconditioner-zh:

作为预处理器对象的代数多重网格
------------------------------

:func:`torch_sla.amg` 一次性建立代数多重网格层次,返回
:class:`~torch_sla.AMGPreconditioner`;每次调用 ``z = M(r)`` 都在矩阵所在
的设备上、以矩阵的 dtype 对向量 ``[n]`` 或向量块 ``[n, k]`` 施加一个
V-cycle::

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

两个后端在默认选项下的 cycle 都是固定的线性映射,对任意对称正定矩阵都对称
正定:粗网格校正前后各做同样次数的 l1-Jacobi 光滑,限制算子取插值算子的
转置,最粗层精确求解;AmgX 使用配置 :data:`~torch_sla.multigrid.AMGX_CONFIG`,
即一次经典 AMG cycle(PMIS 粗化、距离二插值),不按残差提前停止。因此它
可作为共轭梯度法的预处理器,同一个对象可用于同一矩阵的任意多次求解。
``solve(..., backend="pytorch", preconditioner="amg")`` 构建的就是这个对象
(PyAMG 后端),:class:`~torch_sla.PreconditionerConfig` 的 AMG 字段
(``amg_coarsening``、``amg_strength``、``amg_smoother``)设定它的选项。
请指定 ``backend="pytorch"``:其他后端不使用预处理器,而 ``backend="auto"``
对 CPU 上的矩阵会选择 SciPy。

该对象拥有自己的层次,不放入 :data:`~torch_sla.SOLVER_CACHE`。调用
``free()``、离开 ``with`` 块或丢弃最后一个引用都会释放它。PyAMG 后端的各层
是矩阵所在设备上的 ``torch`` 张量,其内存归还给 PyTorch 的分配器。AmgX 会把
已销毁求解器的大部分显存留在自己的内存池中,供本进程中之后的 AmgX setup
复用,直到进程退出。该对象不能被 pickle 或复制:需要时请另行建立。

独立的 ``backend="pyamg"`` / ``backend="amgx"`` 求解以及内部工厂函数
``pyamg_preconditioner`` / ``amgx_preconditioner`` 则通过
:data:`~torch_sla.SOLVER_CACHE` (线程安全的 LRU 缓存,默认最多 8 项)复用
setup。仅当形状、dtype、设备、稀疏模式以及\ **全部**\ 矩阵数值完全一致时才会命中
复用:每次查找都会把 ``val``、``row`` 和 ``col`` 与缓存内保存的私有独立副本逐
元素执行 ``torch.equal`` 精确比对(不持有 autograd 计算图;弱引用仅用于决定先
比对桶中的哪一项,不跳过内容比对),因此常规原地修改、``.data`` 写入或重赋值,
以及通过共享内存的 NumPy 缓冲区(``from_numpy``、``as_tensor``、``.numpy()``)
进行的修改都会被自动检测。可用 ``SOLVER_CACHE.clear()``、
``SOLVER_CACHE.set_max_size(N)`` 和 ``SOLVER_CACHE.stats()`` 清空、调整上限
或查看统计。

PyAMG 的 setup 以 ``seed=0`` 设定 NumPy 的全局随机状态,结束后恢复,因此同一
矩阵和选项总是得到同一层次,与调用者的随机状态无关; ``seed=None`` 则使用调用
者的随机序列。AmgX 在矩阵所在的 GPU 上 setup,每个进程只用一块 GPU:AmgX 2.5
在同一进程的第二块 GPU 上建立求解器时会因非法内存访问而失败,进程无法从中恢复。
每块 GPU 请用一个进程。

偏微分方程组
~~~~~~~~~~~~

对于每个节点有多个未知量、按节点编号的方程组(线弹性、向量 Laplace 方程),
``block_size`` 让光滑聚集以整个节点为单位聚集, ``near_null_space`` 给出粗层
必须表示的向量(Vaněk、Mandel 和 Brezina,Computing 56, 1996)。对线弹性,
这是六个刚体模态,标量 AMG 捕捉不到它们::

    # rigid-body modes of the nodes at coords [N, 3], unknowns u_x, u_y, u_z per node
    x, y, z = (coords - coords.mean(0)).T
    B = torch.zeros(3 * len(coords), 6, dtype=torch.float64)
    B[0::3, 0] = B[1::3, 1] = B[2::3, 2] = 1      # translations
    B[0::3, 3], B[1::3, 3] = -y, x                 # rotations
    B[1::3, 4], B[2::3, 4] = -z, y
    B[0::3, 5], B[2::3, 5] = z, -x
    M = torch_sla.amg(K, block_size=3, near_null_space=B)

不给 ``near_null_space`` 时,近零空间是每个分量的常向量。这两个选项选择光滑
聚集和 PyAMG 后端,对 CUDA 矩阵在 ``backend="auto"`` 下也是如此,cycle 保持
上述性质。``amgx`` 后端对它们抛出 :class:`NotImplementedError`:torch-amgx
以 AmgX 块大小 1 上传所有矩阵和向量,且 AmgX 不接受近零空间。
``benchmarks/solvers/benchmark_systems_amg.py`` 在三维线弹性和系数间断的向量
Laplace 方程上比较方程组 AMG 与标量 AMG、逐分量 AMG。

.. warning::

   ``block_size`` 要求未知量按节点编号(先是节点 0 的 ``u_x, u_y, u_z``,再是
   节点 1 的,……)。按分量编号的矩阵(先是所有 ``u_x``,再是所有 ``u_y``,……)
   也会被接受,但这时每个块装的是相邻节点的同一分量,层次很差(三维线弹性,
   ``n = 8`` 和 16:CG 迭代 32 和 50 次,按节点编号为 24 和 26 次):请先把这样
   的矩阵置换为按节点编号。在耦合形式 ``(alpha curl u, curl v) + (alpha div u,
   div v)`` 且 ``alpha`` 有大间断的向量 Laplace 方程上,迭代次数仍随网格加密而
   增长(``n`` 从 8 到 48:21 到 126 次,逐分量 AMG 为 32 到 212 次):在高
   ``alpha`` 单元中,每个调和梯度场的能量都很小,这样的场多于几个向量构成的近零
   空间所能表示的。

----

后端状态与路线图
----------------

下表记录 AMG 与候选的未来后端:

.. list-table::
   :widths: 18 18 28 36
   :header-rows: 1

   * - 后端
     - 状态
     - 能力
     - 备注
   * - ``pyamg``
     - **已可用**
     - CPU AMG setup + 跨设备 V-cycle
     - 已发布。见上文。独立求解器 +
       :func:`torch_sla.amg` 用于复用预处理器
       (:ref:`amg-preconditioner-zh`)。
   * - ``amgx``
     - **已可用**
     - CUDA AMG + Krylov(Nvidia AmgX)
     - 仅 Linux + Windows。需要 NVIDIA GPU(含 cu12.8 上的 Blackwell
       ``sm_120``)。从
       `torch-amgx Releases <https://github.com/sparsexlab/torch-amgx/releases>`_
       安装预编译 wheel(不在 PyPI;见 :ref:`prebuilt-native-wheels`)。
   * - ``petsc``
     - 调研中
     - CPU/GPU 直接法 + 迭代法,分布式(PETSc/hypre BoomerAMG)
     - Linux + macOS 容易;Windows 经 WSL。
