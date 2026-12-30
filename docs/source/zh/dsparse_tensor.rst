DSparseTensor
=============

:class:`~torch_sla.DSparseTensor` 是 :class:`~torch_sla.SparseTensor` 的分布式
对应物。它用域分解把一个稀疏矩阵的行分到一个 ``DeviceMesh`` 的各个 rank 上:
每个 rank 拥有一个连续的行块,以及一圈 halo 即“幽灵列”(被本 rank 的行引用、
但实际归属于别处)。向量保持在 rank 本地;唯一的通信是每次矩阵—向量乘积前的
一次 halo 交换,以及 Krylov 迭代内部用于内积的一次 all-reduce。这个包装类
镜像 ``torch.distributed.tensor.DTensor``,并在 rank 本地复用单进程运算,因此
运算词汇表与 :doc:`sparse_tensor` 一致。

分区
----

一个分布式张量由一个全局 :class:`~torch_sla.SparseTensor` 和一个 mesh 构建。
三个入口覆盖了常见布局:

.. code-block:: python

   from torch.distributed.device_mesh import init_device_mesh
   from torch_sla import SparseTensor, DSparseTensor

   mesh = init_device_mesh("cpu", (world_size,))
   A = SparseTensor(val, row, col, (n, n))

   # Row-partition a single matrix across the mesh (RowPartitioned placement)
   D = DSparseTensor.partition(A, mesh, partition_method="metis")

   # Partition a batch of same-pattern matrices, one shard per rank (BatchShard)
   D = DSparseTensor.partition_batch(A_batched, mesh)

   # Re-wrap shards that were already produced per-rank (no re-partitioning)
   D = DSparseTensor.from_global_distributed(local_shard, spec, mesh)

``partition_method`` 选择如何分配行:``"simple"``\ (连续块)、``"metis"``
(图分区,最小化 halo)或 ``"coordinates"``\ (基于几何,需要 ``coords``)。
owned/halo 的簿记只计算一次并缓存在 placement 上。

Scatter / gather 在全局向量与分片布局之间来回搬运:

.. code-block:: python

   d = D.scatter(global_vec)     # global torch.Tensor -> owned-shard DTensor[Shard(0)]
   y = (D @ d).full_tensor()     # gather a sharded result back to global
   r = (d - D @ d).full_tensor() # elementwise ops preserve owned-node order

``scatter``、``D @ x``、``solve`` 和 ``nonlinear_solve`` 返回的 owned-shard
``DTensor`` 在每个 rank 上都携带分区的全局 ``owned_nodes`` 映射、跨 rank
确定性分区指纹以及真实的全局 ``.shape``。分布式示例与完整分布式测试套件需要
PyTorch ``>=2.2``\ （引入 ``torch.distributed.device_mesh``）；
``_OwnedShardDTensor`` 本身也在 PyTorch ``2.1.2``\ （使用
``torch.distributed._tensor.device_mesh``）、``2.2.2``、``2.4.1``、
``2.8.0``、``2.10.0`` 与 ``2.16.0`` 上验证过（CI 覆盖 ``>=2.5`` 分支，
``2.2``–``2.4`` 与 ``2.1`` 分支为本地验证）。逐元素运算（同一分区向量之间或与
标量的二元运算、一元运算及原地运算）都会保留 owned-node 布局，因此即使在不均匀
分片或非单调分区（``rcb`` / ``hilbert`` / ``metis``）下，``.full_tensor()``
也能按全局节点顺序还原向量。

* **全局标量归约：** ``sum``、``nansum``、``mean``、``norm`` /
  ``linalg.norm`` / ``linalg.vector_norm``、``dot`` / ``inner`` / ``@``、
  ``vdot``、``min`` / ``amin``、``max`` / ``amax``、``prod``、``any``、
  ``all`` 与 ``count_nonzero`` 返回携带精确全局值的 0 维
  ``DTensor[Replicate()]``\ （因此 ``.to_local()`` 返回全局标量，而非像
  ``0.5.2`` 那样返回各 rank 的局部部分和）。``equal`` 与 ``allclose`` 返回
  全局 Python ``bool``。
* **自动求导（仅一阶、需全 rank 集体调用）：** 允许列表内的逐元素运算、0 维
  ``DTensor[Replicate()]`` / ``DTensor[Partial]`` 标量与分片向量运算、标量归约、
  ``.full_tensor()``、``D @ x`` 及 ``requires_grad_()`` 均保留一阶梯度。
  ``backward()`` 必须在所有 rank 上集体调用（仅在部分 rank 上调用会在反向集合
  通信处挂起）；二阶求导（``create_graph=True``）会抛出 ``RuntimeError``；
  开启 autograd 且任一操作数 ``requires_grad=True`` 时，原地运算会明确抛出
  ``RuntimeError`` 而不会静默丢失梯度。
* **分布式 mesh 上拒绝需要梯度的普通 0 维张量：** 在分布式 mesh
  （``world_size > 1``）且开启 autograd 时，将 owned-shard ``DTensor`` 与
  ``requires_grad=True`` 的普通 0 维 ``torch.Tensor`` 混用会在前向抛出
  ``RuntimeError``，因为普通张量不携带 placement 信息（无法区分全局复制还是
  rank 本地）。在 ``0.5.2`` 的均匀 ``simple`` 分片上，普通 0 维叶子标量曾可运行并
  返回各 rank 局部梯度，因此属于行为变更：请保持归约结果为 ``DTensor``\
  （例如使用 ``x / x.norm()`` 而非 ``x / x.norm().full_tensor()``），或使用
  ``DTensor.from_local(s, mesh, [Replicate()])`` 显式包装全局复制的可微标量，
  或对 rank 本地标量在 ``.to_local()`` 上运算。Python 标量、
  ``requires_grad=False`` 的普通 0 维张量、``torch.no_grad()`` 以及单进程
  （``world_size == 1`` / ``mesh=None``）mesh 仍正常支持。
* **复数实部与虚部：** 复数张量上的 ``.real`` / ``torch.real`` 与 ``.imag`` /
  ``torch.imag`` 返回连续拷贝而非视图。
* **严格失败关闭（fail-closed）：** 不在允许列表内的操作即使在均匀
  ``simple`` 分片上也会抛出 ``NotImplementedError``、``ValueError`` 或
  ``RuntimeError``\ （包括 ``reshape`` / ``view`` / ``unsqueeze``、索引与切片、
  ``cat`` / ``stack``、``keepdim=True``、``min``/``max(dim=...)``、
  ``argmax`` / ``argmin``、``flip`` / ``roll`` / ``cumsum`` / ``sort`` /
  ``topk`` / ``outer``、``out=``、``detach_()``、``bool()``、跨设备
  ``.to()`` / ``.cuda()`` / ``.cpu()`` 以及混用不同分区的向量）。若需执行通用
  张量或 FSDP/TP 操作，请先调用 ``.full_tensor()`` 或 ``.to_local()``。

分布式求解与语法糖 API
----------------------

``*_shard`` 方法是底层原语:它们完全在 Shard(0) 空间中运作(每个向量按 rank
所拥有的行定大小),用 halo 交换 SpMV 加上 all-reduce 点积驱动 Krylov 迭代。
在它们之上是一层薄薄的语法糖,其名字和签名都与
:class:`~torch_sla.SparseTensor` 一致,因此单进程代码只需极少改动就能移植:

.. list-table::
   :widths: 30 35 35
   :header-rows: 1

   * - 语法糖方法
     - 委托给
     - 对应于
   * - :meth:`~torch_sla.DSparseTensor.solve`
     - ``solve_distributed_shard``
     - :meth:`SparseTensor.solve <torch_sla.SparseTensor.solve>`
   * - :meth:`~torch_sla.DSparseTensor.solve_batch`
     - ``solve_batch_shard``
     - :meth:`SparseTensor.solve_batch <torch_sla.SparseTensor.solve_batch>`
   * - :meth:`~torch_sla.DSparseTensor.nonlinear_solve`
     - ``nonlinear_solve_distributed_shard``
     - :meth:`SparseTensor.nonlinear_solve <torch_sla.SparseTensor.nonlinear_solve>`
   * - :meth:`~torch_sla.DSparseTensor.connected_components`
     - ``connected_components_shard``
     - :meth:`SparseTensor.connected_components <torch_sla.SparseTensor.connected_components>`
   * - :meth:`~torch_sla.DSparseTensor.lsqr` / :meth:`~torch_sla.DSparseTensor.lsmr`
     - ``lsqr_shard`` / ``lsmr_shard``
     - ``spsolve(method='lsqr'/'lsmr')``

每个分布式结果都是\ *与 rank 无关*\ 的:无论 world size 或分区方法如何,都得到
相同的全局解、特征值或分量标注。

.. note::

   ``DSparseTensor`` **的复数输入支持**：``D @ x``、``D.solve`` 的
   ``cg`` / ``pcg``、``bicgstab``、``gmres``、``fgmres``、``lsqr``、``lsmr``
   （配合 ``none``、``block_jacobi``、``polynomial``、``neumann`` 或可调用
   预条件子）、``D.nonlinear_solve`` （含 ``adjoint_dLdu``）、``D.logdet``、
   ``D.eigsh`` 以及汇聚回退方法均支持复数张量。``method="minres"`` 以及仅支持
   实数的预条件子 ``jacobi``、``jacobi_l1``、``ssor``、``amg``、``pyamg``、
   ``amgx``、``torch_amgx`` 在入口处对复数输入抛出 ``TypeError`` 并提示可用替代方案。
   基于 ``safetensors`` 的持久化方法（ ``DSparseTensor.save`` /
   ``save_dsparse`` / ``save_sparse_sharded`` ）同样对复数张量抛出
   ``TypeError``；请分别保存实部与虚部或改用 ``save_mtx``。

.. code-block:: python

   b = D.scatter(global_b)
   x = D.solve(b)                       # distributed CG, DTensor in / DTensor out
   x_global = x.full_tensor()           # gather to a single rank

.. seealso::

   * :doc:`distributed_scaling` —— 如何用 ``torchrun`` 对分布式求解做弱 / 强 /
     吞吐量扩展性基准、各指标的含义,以及如何扩展它。脚本:
     ``benchmarks/distributed/scaling/distributed_solve_scaling.py``。
   * **可运行示例**\ （``examples/distributed/``）—— 设备感知脚本（在 GPU 上自动选择
     NCCL + CUDA，在 CPU 上回退至 Gloo），覆盖 ``matvec``、``solve``、``eigsh``、
     ``persistence``、``connected_components`` 与 ``nonlinear_solve``，可通过
     ``examples/distributed/launch.sh`` 启动。

Halo 交换 SpMV
--------------

矩阵—向量乘积 ``D @ x``\ (以及每次求解内部的 matvec)是 kernel 执行期间各
rank 唯一进行通信的地方。相乘之前,每个 rank 通过一次点对点 halo 交换,用
邻居 rank 所拥有的值填满自己的 halo 项,然后在自己拥有的行上跑一次纯本地
SpMV。这使每个 rank 的内存和计算都正比于它在矩阵中所占的份额;见
:ref:`op-distributed-matvec`。

下图展示两个 rank。每个 rank 拥有一个连续行块(实心节点)。rank 0 拥有的某行
可能引用 rank 1 拥有的某列(反之亦然);那些跨 rank 的项就是 *halo* / *幽灵*
槽位(虚线)。虚线的跨 rank 箭头就是 halo 交换:每个 rank 把自己拥有的边界值
发出去,填满邻居的幽灵槽,之后两个 rank 都跑一次完全本地的 SpMV。

.. figure:: ../../images/halo_exchange.svg
   :alt: 两个 rank 之间的 halo 交换：各自把边界行发给邻居的 ghost 槽，再跑本地 SpMV。
   :align: center
   :width: 92%

   Halo 交换。每个 rank 拥有一块连续的行；\ **虚线**\ 箭头把边界行发到邻居的
   **ghost** 槽，\ **点线**\ 箭头再把填好的 ghost 喂给该 rank 的本地 SpMV。
   只通信细薄的边界（halo），从不通信内部。

运算目录
--------

这些分布式运算会交叉引用它们在 :class:`~torch_sla.SparseTensor` 上的单进程
等价物。未列出的运算(``det``、``logdet``、``svd``、``condition_number``)会
在计算前汇聚到单个 rank,存在的目的是图方便,而非为了扩展性。

.. list-table::
   :widths: 26 26 48
   :header-rows: 1

   * - 运算
     - API
     - 单进程等价物
   * - :ref:`partition <op-partition>`
     - :meth:`~torch_sla.DSparseTensor.partition`
     - 从全局 :class:`~torch_sla.SparseTensor` 构造
   * - :ref:`solve <op-distributed-solve>`
     - :meth:`~torch_sla.DSparseTensor.solve`
     - :ref:`SparseTensor.solve <op-solve>`
   * - :ref:`solve_batch <op-solve-batch>`
     - :meth:`~torch_sla.DSparseTensor.solve_batch`
     - :ref:`SparseTensor.solve_batch <op-solve-batch>`
   * - :ref:`nonlinear_solve <op-nonlinear-solve>`
     - :meth:`~torch_sla.DSparseTensor.nonlinear_solve`
     - :ref:`SparseTensor.nonlinear_solve <op-nonlinear-solve>`
   * - :ref:`matvec / @ <op-distributed-matvec>`
     - :meth:`~torch_sla.DSparseTensor.__matmul__`
     - :ref:`SparseTensor.matvec <op-matvec>`
   * - :ref:`eigsh <op-distributed-eigsh>`
     - :meth:`~torch_sla.DSparseTensor.eigsh`
     - :ref:`SparseTensor.eigsh <op-eigsh>`
   * - :ref:`connected_components <op-distributed-cc>`
     - :meth:`~torch_sla.DSparseTensor.connected_components`
     - :ref:`SparseTensor.connected_components <op-connected-components>`
   * - :ref:`lsqr / lsmr <op-distributed-solve>`
     - :meth:`~torch_sla.DSparseTensor.lsqr`
     - ``spsolve(method='lsqr'/'lsmr')``

分片张量的保存 / 加载(每个分区一个文件)由
:meth:`~torch_sla.DSparseTensor.save` / :meth:`~torch_sla.DSparseTensor.load`
以及函数式的 :func:`~torch_sla.save_distributed` /
:func:`~torch_sla.load_partition` 处理。

实例级缓存与原地修改
--------------------

为了避免分布式 Krylov 迭代中出现主机同步或重复的 CSR 转换,
:class:`~torch_sla.DSparseTensor` 会在实例上缓存本地 CSR / 转置 CSR 的 matvec
表示、各 rank 预处理子因子(block-Jacobi / SSOR 的本区块、PyAMG 层级结构、
AmgX 求解器)以及集合全局视图(``full_tensor``、``global_nnz``)。

在多次求解之间应将 ``DSparseTensor`` 视为不可变对象;如果确需原地修改
``D._local_tensor`` 或 ``D.values``\ (``D.values`` 与
``D._local_tensor.values`` 共享底层张量),必须在下一次矩阵—向量乘、求解或
结构性查询之前,在\ **所有 rank 上集体调用**
:func:`~torch_sla.distributed.invalidate_precond_cache`:

.. code-block:: python

   from torch_sla.distributed import invalidate_precond_cache

   D.values.mul_(2.0)            # 与 D._local_tensor.values 别名同一张量
   invalidate_precond_cache(D)   # 清空 CSR、预处理子及全局视图缓存

由于 ``D._spec.placement.partition`` 不会被重建,原地修改稀疏模式仅在保持原有
分区与 halo 拓扑不变的前提下有效。所有 rank 必须一同调用
``invalidate_precond_cache(D)``,以确保跨 mesh 的集合缓存(如 ``full_tensor``
和 ``global_nnz``)保持一致。
