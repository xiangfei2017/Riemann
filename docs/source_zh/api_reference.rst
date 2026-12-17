API 参考
========

本节提供了 adnn 库中所有函数、类和模块的全面参考。

张量操作
--------

张量创建函数
~~~~~~~~~~~~

.. function:: adnn.tensor(data, dtype=None, requires_grad=False)

   从数据创建张量。

   :param data: 初始化张量的数据
   :type data: array_like
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 包含给定数据的张量
   :rtype: adnn.TN

.. function:: adnn.zeros(*shape, dtype=None, requires_grad=False)

   创建一个填充零的张量。

   :param shape: 张量的形状
   :type shape: int 或整数元组
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 填充零的张量
   :rtype: adnn.TN

.. function:: adnn.ones(*shape, dtype=None, requires_grad=False)

   创建一个填充一的张量。

   :param shape: 张量的形状
   :type shape: int 或整数元组
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 填充一的张量
   :rtype: adnn.TN

.. function:: adnn.empty(*shape, dtype=None, requires_grad=False)

   创建一个未初始化的张量。

   :param shape: 张量的形状
   :type shape: int 或整数元组
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 未初始化的张量
   :rtype: adnn.TN

.. function:: adnn.full(*shape, fill_value, dtype=None, requires_grad=False)

   创建一个填充特定值的张量。

   :param shape: 张量的形状
   :type shape: int 或整数元组
   :param fill_value: 填充张量的值
   :type fill_value: 标量
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 填充指定值的张量
   :rtype: adnn.TN

.. function:: adnn.eye(n, m=None, dtype=None, requires_grad=False)

   创建一个对角线为一，其余为零的二维张量。

   :param n: 行数
   :type n: int
   :param m: 列数（默认为 n）
   :type m: int, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 对角线为一的二维张量
   :rtype: adnn.TN

.. function:: adnn.zeros_like(tsr, dtype=None, requires_grad=False)

   创建一个与输入张量形状相同的零张量。

   :param tsr: 参考张量
   :type tsr: adnn.TN
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 与输入张量形状相同的零张量
   :rtype: adnn.TN

.. function:: adnn.ones_like(tsr, dtype=None, requires_grad=False)

   创建一个与输入张量形状相同的一张量。

   :param tsr: 参考张量
   :type tsr: adnn.TN
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 与输入张量形状相同的一张量
   :rtype: adnn.TN

.. function:: adnn.empty_like(tsr, dtype=None, requires_grad=False)

   创建一个与输入张量形状相同的未初始化张量。

   :param tsr: 参考张量
   :type tsr: adnn.TN
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 与输入张量形状相同的未初始化张量
   :rtype: adnn.TN

.. function:: adnn.full_like(tsr, fill_value, dtype=None, requires_grad=False)

   创建一个与输入张量形状相同的填充特定值的张量。

   :param tsr: 参考张量
   :type tsr: adnn.TN
   :param fill_value: 填充张量的值
   :type fill_value: 标量
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 与输入张量形状相同的填充指定值的张量
   :rtype: adnn.TN

随机数生成
~~~~~~~~~~

.. function:: adnn.rand(*size, requires_grad=False, dtype=None)

   创建一个填充来自 [0, 1) 均匀分布的随机数的张量。

   :param size: 张量的形状
   :type size: int 或整数元组
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :return: 填充随机值的张量
   :rtype: adnn.TN

.. function:: adnn.randn(*size, requires_grad=False, dtype=None)

   创建一个填充来自标准正态分布的随机数的张量。

   :param size: 张量的形状
   :type size: int 或整数元组
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :return: 填充随机值的张量
   :rtype: adnn.TN

.. function:: adnn.randint(low, high, size, requires_grad=False, dtype=int64)

   创建一个填充从 low（包含）到 high（不包含）的随机整数的张量。

   :param low: 要抽取的最小整数
   :type low: int
   :param high: 要抽取的最大整数加一
   :type high: int
   :param size: 张量的形状
   :type size: int 或整数元组
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :return: 填充随机整数的张量
   :rtype: adnn.TN

.. function:: adnn.randperm(n, *, dtype=int64, device=None, requires_grad=False)

   创建一个包含 0 到 n-1 随机顺序数字的张量。

   :param n: 上限（不包含）
   :type n: int
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :return: 包含随机排列整数的张量
   :rtype: adnn.TN

.. function:: adnn.normal(mean, std, size, dtype=None)

   创建一个填充来自正态分布的随机数的张量。

   :param mean: 正态分布的均值
   :type mean: float
   :param std: 正态分布的标准差
   :type std: float
   :param size: 张量的形状
   :type size: int 或整数元组
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :return: 填充随机值的张量
   :rtype: adnn.TN

.. function:: adnn.multinomial(input, num_samples, replacement=False, *, generator=None, out=None)

   按照输入张量给出的多项分布权重进行抽样，返回类别的索引。

   :param input: 1-D 或 2-D 的权重张量
   :type input: adnn.TN
   :param num_samples: 抽样次数
   :type num_samples: int
   :param replacement: 是否为有放回抽样
   :type replacement: bool, optional
   :param generator: 随机数生成器，为与 PyTorch 签名兼容而保留，当前忽略
   :type generator: optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: int64 类型的类别索引张量
   :rtype: adnn.TN

随机种子控制
~~~~~~~~~~~~

.. function:: adnn.manual_seed(seed)

   设置随机数生成器的种子，用于确保随机操作的可重复性。

   :param seed: 随机种子值
   :type seed: int
   :return: 随机数生成器对象
   :rtype: torch.Generator

序列和范围函数
~~~~~~~~~~~~~~

.. function:: adnn.arange(start, end=None, step=1.0, dtype=None, requires_grad=False)

   创建一个从 start 到 end 以 step 为步长的 1-D 张量。

   :param start: 起始值
   :type start: float
   :param end: 结束值（不包含）
   :type end: float, optional
   :param step: 值之间的间距
   :type step: float, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 包含等间距值的 1-D 张量
   :rtype: adnn.TN

.. function:: adnn.linspace(start, end, steps=100, endpoint=True, dtype=None, requires_grad=False)

   创建一个在给定区间内包含等间距值的 1-D 张量。

   :param start: 起始值
   :type start: float
   :param end: 结束值
   :type end: float
   :param steps: 要生成的样本数
   :type steps: int, optional
   :param endpoint: 是否包含结束值
   :type endpoint: bool, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 包含等间距值的 1-D 张量
   :rtype: adnn.TN

张量属性
~~~~~~~~

.. method:: adnn.TN.dtype

   返回张量的数据类型。

   :return: 张量的数据类型
   :rtype: numpy.dtype

.. method:: adnn.TN.real

   返回复数张量的实部。

   :return: 包含实部的张量
   :rtype: adnn.TN

.. method:: adnn.TN.imag

   返回复数张量的虚部。

   :return: 包含虚部的张量
   :rtype: adnn.TN

.. method:: adnn.TN.shape

   返回张量的形状。

   :return: 张量各维度大小的元组
   :rtype: tuple

.. method:: adnn.TN.ndim

   返回张量的维度数。

   :return: 张量的维度数
   :rtype: int

.. method:: adnn.TN.device

   返回张量所在的设备。

   :return: 张量所在的设备对象
   :rtype: Device

.. method:: adnn.TN.is_cuda

   检查张量是否在CUDA设备上。

   :return: 如果张量在CUDA设备上返回True，否则返回False
   :rtype: bool

.. method:: adnn.TN.is_cpu

   检查张量是否在CPU设备上。

   :return: 如果张量在CPU设备上返回True，否则返回False
   :rtype: bool

.. method:: adnn.TN.is_leaf

   检查张量是否为叶子节点。

   :return: 如果张量为叶子节点返回True，否则返回False
   :rtype: bool

.. method:: adnn.TN.is_floating_point()

   检查张量是否为浮点类型。

   :return: 如果张量是浮点类型返回True，否则返回False
   :rtype: bool

.. method:: adnn.TN.is_complex()

   检查张量是否为复数类型。

   :return: 如果张量是复数类型返回True，否则返回False
   :rtype: bool

.. method:: adnn.TN.isreal()

   判断张量元素是否为实数。

   :return: 布尔张量，True表示对应元素为实数
   :rtype: adnn.TN

.. method:: adnn.TN.isinf()

   判断张量元素是否为无穷大。

   :return: 布尔张量，True表示对应元素为无穷大
   :rtype: adnn.TN

.. method:: adnn.TN.isnan()

   判断张量元素是否为NaN（非数值）。

   :return: 布尔张量，True表示对应元素为NaN
   :rtype: adnn.TN

.. method:: adnn.TN.conj()

   返回张量的复数共轭。

   :return: 包含共轭元素的张量
   :rtype: adnn.TN

.. method:: adnn.TN.size(dim=None)

   返回张量的大小。

   :param dim: 要查询的维度索引，如果为None返回整个形状
   :type dim: int, optional
   :return: 如果dim为None返回形状元组，否则返回指定维度的大小
   :rtype: tuple or int

.. method:: adnn.TN.numel()

   返回张量中元素的总数。

   :return: 张量中元素的数量
   :rtype: int

.. method:: adnn.TN.is_contiguous()

   检查张量的内存布局是否是连续的。

   :return: 如果张量是连续的返回True，否则返回False
   :rtype: bool

张量形状操作
~~~~~~~~~~~~

.. function:: adnn.reshape(input, shape)

   返回一个具有相同数据但不同形状的张量。

   :param input: 输入张量
   :type input: adnn.TN
   :param shape: 新形状
   :type shape: 整数元组
   :return: 具有新形状的张量
   :rtype: adnn.TN

.. function:: adnn.squeeze(input, dim=None)

   从张量的形状中移除大小为 1 的维度。

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 要压缩的维度
   :type dim: int, optional
   :return: 压缩维度后的张量
   :rtype: adnn.TN

.. function:: adnn.unsqueeze(input, dim)

   在指定位置插入大小为 1 的维度。

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 要扩展的维度
   :type dim: int
   :return: 扩展维度后的张量
   :rtype: adnn.TN

.. function:: adnn.transpose(input, dim0, dim1)

   交换张量的两个维度。

   :param input: 输入张量
   :type input: adnn.TN
   :param dim0: 要交换的第一个维度
   :type dim0: int
   :param dim1: 要交换的第二个维度
   :type dim1: int
   :return: 交换维度后的张量
   :rtype: adnn.TN

.. attribute:: adnn.TN.mT

   矩阵转置，即张量最后两个维度间的转置。

   对于行向量 (1, n)，转置为列向量 (n, 1)；对于列向量 (n, 1)，转置为行向量 (1, n)。

   :return: 转置后的张量
   :rtype: adnn.TN

.. function:: adnn.is_contiguous(input)

   检查张量的内存是否连续。

   :param input: 输入张量
   :type input: adnn.TN
   :return: 内存是否连续
   :rtype: bool

.. function:: adnn.contiguous(input)

   返回一个内存连续的张量。

   :param input: 输入张量
   :type input: adnn.TN
   :return: 内存连续的张量
   :rtype: adnn.TN

.. function:: adnn.gather(input, dim, index, *, sparse_grad=False, out=None)

   沿指定维度收集张量中的元素。

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 收集的维度
   :type dim: int
   :param index: 索引张量
   :type index: adnn.TN
   :param sparse_grad: 是否对 input 产生稀疏梯度；adnn 暂不支持，传 True 会抛出 NotImplementedError。
   :type sparse_grad: bool, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: 收集后的张量
   :rtype: adnn.TN

.. function:: adnn.scatter(input, dim, index, src=None, *, value=None)

   沿指定维度将源张量中的元素覆盖写入输入副本；也可使用 ``input.scatter(dim, index, src, value=value)``。

   :param input: 目标张量
   :type input: adnn.TN
   :param dim: 分散的维度
   :type dim: int
   :param index: 索引张量
   :type index: adnn.TN
   :param src: 源张量，与 value 互斥
   :type src: adnn.TN, optional
   :param value: 标量填充值，与 src 互斥
   :return: 写入后的新张量
   :rtype: adnn.TN

.. function:: adnn.scatter_add(input, dim, index, src)

   沿指定维度将 ``src`` 累加到输入副本，重复索引对应的来源值全部累加；也可使用同名 ``TN`` 方法。

   :param input: 输入张量
   :param dim: 累加的维度
   :param index: 索引张量
   :param src: 来源张量
   :return: 累加后的新张量
   :rtype: adnn.TN

.. function:: adnn.scatter_reduce(input, dim, index, src, reduce, *, include_self=True)

   沿指定维度对来源值执行非原地归约写入，支持重复索引；也可使用同名 ``TN`` 方法。

   :param input: 输入张量
   :param dim: 归约维度
   :param index: 与输入维数相同的索引张量
   :param src: 来源张量，各维大小不得小于 index
   :param reduce: ``sum``、``prod``、``mean``、``amax`` 或 ``amin``
   :param include_self: 是否将命中位置的原输入值纳入一次归约；为 False 时未命中位置仍保持原值
   :return: 与输入同形状的新张量，支持反向自动微分和 JVP
   :rtype: adnn.TN

.. function:: adnn.index_put(input, indices, values, accumulate=False)

   按索引元组非原地写入 ``values``；``accumulate=False`` 时覆盖，为 True 时累加重复索引。也可使用 ``input.index_put(...)``，原地版本为 ``index_put_``。

   :param indices: 整数索引张量或其元组
   :param values: 写入值，须可广播到选中区域，dtype 与输入一致
   :param accumulate: 是否累加而非覆盖
   :return: 写入后的新张量，支持输入和 values 的梯度及 JVP
   :rtype: adnn.TN

.. function:: adnn.index_copy(input, dim, index, source, *, out=None)

   沿 ``dim`` 将一维索引选中的位置覆盖为 ``source``；也可使用同名 ``TN`` 方法（方法不提供 out）。

   :param dim: 写入维度
   :param index: 一维整数索引张量
   :param source: 与选中区域形状一致的来源张量
   :param out: 可选输出张量；使用时不支持自动微分
   :return: 覆盖写入后的新张量
   :rtype: adnn.TN

.. function:: adnn.index_add(input, dim, index, source, *, alpha=1, out=None)

   沿 ``dim`` 将 ``alpha * source`` 累加到一维索引选中的位置，重复索引累加；也可使用同名 ``TN`` 方法（方法不提供 out）。

   :param dim: 写入维度
   :param index: 一维整数索引张量
   :param source: 来源张量
   :param alpha: 来源乘数
   :param out: 可选输出张量；使用时不支持自动微分
   :return: 累加后的新张量
   :rtype: adnn.TN

.. function:: adnn.index_fill(input, dim, index, value)

   沿 ``dim`` 将一维索引选中的位置填充为标量或 0 维张量 ``value``；也可使用同名 ``TN`` 方法。

   :param dim: 写入维度
   :param index: 一维整数索引张量
   :param value: 标量或 0 维张量，dtype 与输入一致
   :return: 填充后的新张量，支持梯度及 JVP
   :rtype: adnn.TN

.. function:: adnn.index_reduce(input, dim, index, source, reduce, *, include_self=True, out=None)

   沿 ``dim`` 对一维索引执行非原地归约，仅支持浮点输入；也可使用同名 ``TN`` 方法（方法不提供 out）。

   :param dim: 归约维度
   :param index: 一维整数索引张量
   :param source: 来源张量，其形状须与索引规则一致
   :param reduce: ``prod``、``mean``、``amax`` 或 ``amin``
   :param include_self: 是否将命中位置的原输入值纳入一次归约
   :param out: 可选输出张量；使用时不支持自动微分
   :return: 与输入同形状的新张量，支持反向自动微分和 JVP
   :rtype: adnn.TN

.. function:: adnn.put(input, index, source, accumulate=False)

   将输入按行主序展平后按 ``index`` 写入 ``source``，再恢复原形状；支持覆盖或重复索引累加，也可使用同名 ``TN`` 方法。

   :param index: 展平后的整数下标
   :param source: 来源张量，须可广播到 index 的形状
   :param accumulate: 是否累加而非覆盖
   :return: 与输入同形状的新张量
   :rtype: adnn.TN

.. function:: adnn.select_scatter(input, src, dim, index)

   将 ``src`` 非原地写入 ``input.select(dim, index)`` 对应的位置；也可使用同名 ``TN`` 方法。

   :param src: 与目标切片形状一致的来源张量
   :param dim: 选择维度
   :param index: 整数位置，支持负索引
   :return: 与输入同形状的新张量
   :rtype: adnn.TN

.. function:: adnn.slice_scatter(input, src, dim=0, start=None, end=None, step=1)

   将 ``src`` 非原地写入指定维度上的切片区域；也可使用同名 ``TN`` 方法。

   :param src: 与目标切片形状一致的来源张量
   :param dim: 切片维度
   :param start: 切片起点，默认为 None
   :param end: 切片终点，默认为 None
   :param step: 切片步长，默认为 1
   :return: 与输入同形状的新张量
   :rtype: adnn.TN

.. function:: adnn.masked_scatter(input, mask, source)

   按布尔掩码非原地写入来源元素。``input`` 与 ``mask`` 可双向广播，结果采用广播后的形状；``source`` 按行主序消费，允许存在多余元素。也可使用同名 ``TN`` 方法。

   :param mask: 可广播的布尔掩码
   :param source: 来源张量，元素数不得少于掩码中 True 的数量
   :return: 写入后的新张量，支持输入和 source 的梯度及 JVP
   :rtype: adnn.TN

.. function:: adnn.floordivat(input, index, val)

   按 NumPy 风格索引非原地执行向下整除归约；同名 ``TN`` 方法及原地版本 ``floordivat_`` 亦可用。该运算不可微。

   :param index: 整数、切片、整数数组、布尔掩码或其元组
   :param val: 右值，须可广播到选中区域
   :return: 运算后的新张量
   :rtype: adnn.TN

.. function:: adnn.modat(input, index, val)

   按 NumPy 风格索引非原地执行取余归约；同名 ``TN`` 方法及原地版本 ``modat_`` 亦可用。

   :param index: 整数、切片、整数数组、布尔掩码或其元组
   :param val: 右值，须可广播到选中区域
   :return: 运算后的新张量，支持梯度及 JVP
   :rtype: adnn.TN

.. function:: adnn.maxat(input, index, val)

   按 NumPy 风格索引执行非原地最大值归约；同一目标被重复索引时，原值与所有来源值共同归约。也可使用同名 ``TN`` 方法。

   :param index: 整数、切片、整数数组、布尔掩码或其元组
   :param val: 参与最大值归约的右值
   :return: 归约后的新张量，支持梯度及 JVP；不支持复数
   :rtype: adnn.TN

.. function:: adnn.minat(input, index, val)

   按 NumPy 风格索引执行非原地最小值归约；同一目标被重复索引时，原值与所有来源值共同归约。也可使用同名 ``TN`` 方法。

   :param index: 整数、切片、整数数组、布尔掩码或其元组
   :param val: 参与最小值归约的右值
   :return: 归约后的新张量，支持梯度及 JVP；不支持复数
   :rtype: adnn.TN

.. function:: adnn.broadcast_to(input, size)

   将张量广播到新形状。

   :param input: 输入张量
   :type input: adnn.TN
   :param size: 目标形状
   :type size: 整数元组
   :return: 广播后的张量
   :rtype: adnn.TN

.. function:: adnn.flip(input, dims)

   沿指定维度反转元素的顺序。

   :param input: 输入张量
   :type input: adnn.TN
   :param dims: 要翻转的维度
   :type dims: int 的列表或元组
   :return: 翻转后的张量
   :rtype: adnn.TN

.. function:: adnn.split(ts, split_indices, dim=0)

   将张量拆分为多个子张量。

   :param ts: 输入张量
   :type ts: adnn.TN
   :param split_indices: 拆分的索引
   :type split_indices: int 或整数列表
   :param dim: 沿其拆分的维度
   :type dim: int, optional
   :return: 张量列表
   :rtype: adnn.TN 的列表

.. function:: adnn.stack(tensors, dim=0)

   沿新维度堆叠张量。

   :param tensors: 要堆叠的张量序列
   :type tensors: adnn.TN 的序列
   :param dim: 要插入的维度
   :type dim: int, optional
   :return: 堆叠后的张量
   :rtype: adnn.TN

.. function:: adnn.cat(tensors, dim=0)

   沿现有维度连接张量。

   :param tensors: 要连接的张量序列
   :type tensors: adnn.TN 的序列
   :param dim: 沿其连接的维度
   :type dim: int, optional
   :return: 连接后的张量
   :rtype: adnn.TN

.. function:: adnn.concatenate(tensors, dim=0)

   沿现有维度连接张量。

   :param tensors: 要连接的张量序列
   :type tensors: adnn.TN 的序列
   :param dim: 沿其连接的维度
   :type dim: int, optional
   :return: 连接后的张量
   :rtype: adnn.TN

.. function:: adnn.vstack(tensors)

   垂直堆叠张量（按行）。

   :param tensors: 要堆叠的张量序列
   :type tensors: adnn.TN 的序列
   :return: 垂直堆叠的张量
   :rtype: adnn.TN

.. function:: adnn.hstack(tensors)

   水平堆叠张量（按列）。

   :param tensors: 要堆叠的张量序列
   :type tensors: adnn.TN 的序列
   :return: 水平堆叠的张量
   :rtype: adnn.TN

.. function:: adnn.dstack(tensors)

   深度堆叠张量（沿第2维）。

   1D张量会先reshape为(1, N, 1)，2D张量会reshape为(M, N, 1)，然后沿第2维堆叠。

   :param tensors: 要堆叠的张量序列
   :type tensors: adnn.TN 的序列
   :return: 深度堆叠的张量
   :rtype: adnn.TN

.. function:: adnn.tensor_split(input, indices_or_sections, dim=0)

   将张量沿指定维度分割为多个子张量。

   当 ``indices_or_sections`` 为整数时，表示将张量分割成N段；
   当 ``indices_or_sections`` 为列表时，表示在指定的索引位置进行分割。

   :param input: 输入张量
   :type input: adnn.TN
   :param indices_or_sections: 分割参数（段数或索引列表）
   :type indices_or_sections: int 或 list[int]
   :param dim: 沿其分割的维度，默认为0
   :type dim: int, optional
   :return: 分割后的张量元组
   :rtype: tuple[adnn.TN, ...]

.. function:: adnn.vsplit(input, indices_or_sections)

   垂直分割张量（沿第0维）。

   将张量沿第0维（垂直方向）分割为多个子张量。

   :param input: 输入张量
   :type input: adnn.TN
   :param indices_or_sections: 分割参数（段数或索引列表）
   :type indices_or_sections: int 或 list[int]
   :return: 分割后的张量元组
   :rtype: tuple[adnn.TN, ...]

.. function:: adnn.hsplit(input, indices_or_sections)

   水平分割张量（沿第1维）。

   将张量沿第1维（水平方向）分割为多个子张量。

   :param input: 输入张量
   :type input: adnn.TN
   :param indices_or_sections: 分割参数（段数或索引列表）
   :type indices_or_sections: int 或 list[int]
   :return: 分割后的张量元组
   :rtype: tuple[adnn.TN, ...]

.. function:: adnn.dsplit(input, indices_or_sections)

   深度分割张量（沿第2维）。

   将3D+张量沿第2维（深度方向）分割为多个子张量。

   :param input: 输入张量（至少3维）
   :type input: adnn.TN
   :param indices_or_sections: 分割参数（段数或索引列表）
   :type indices_or_sections: int 或 list[int]
   :return: 分割后的张量元组
   :rtype: tuple[adnn.TN, ...]

张量运算符
~~~~~~~~~~

adnn框架支持丰富的张量运算符，包括算术运算符、比较运算符、位运算符和原地运算符。这些运算符可以直接作用于张量对象，支持自动求导，并遵循Python的运算符优先级规则。

算术运算符
``````````

.. method:: __add__(other)

   张量加法运算符，等价于 `+`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 加法结果张量
   :rtype: adnn.TN

.. method:: __radd__(other)

   反向张量加法运算符，当左操作数不是张量时使用。

   :param other: 非张量左操作数
   :type other: int 或 float 或 complex
   :return: 加法结果张量
   :rtype: adnn.TN

.. method:: __sub__(other)

   张量减法运算符，等价于 `-`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 减法结果张量
   :rtype: adnn.TN

.. method:: __rsub__(other)

   反向张量减法运算符，当左操作数不是张量时使用。

   :param other: 非张量左操作数
   :type other: int 或 float 或 complex
   :return: 减法结果张量
   :rtype: adnn.TN

.. method:: __mul__(other)

   张量乘法运算符，等价于 `*`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 乘法结果张量
   :rtype: adnn.TN

.. method:: __rmul__(other)

   反向张量乘法运算符，当左操作数不是张量时使用。

   :param other: 非张量左操作数
   :type other: int 或 float 或 complex
   :return: 乘法结果张量
   :rtype: adnn.TN

.. method:: __matmul__(other)

   张量矩阵乘法运算符，等价于 `@`。

   :param other: 另一个张量
   :type other: adnn.TN
   :return: 矩阵乘法结果张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果任一操作数是标量

.. method:: __rmatmul__(other)

   反向张量矩阵乘法运算符，当左操作数不是张量时使用。

   :param other: 非张量左操作数
   :type other: int 或 float 或 complex
   :return: 矩阵乘法结果张量
   :rtype: adnn.TN

.. method:: __truediv__(other)

   张量除法运算符，等价于 `/`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 除法结果张量
   :rtype: adnn.TN

.. method:: __rtruediv__(other)

   反向张量除法运算符，当左操作数不是张量时使用。

   :param other: 非张量左操作数
   :type other: int 或 float 或 complex
   :return: 除法结果张量
   :rtype: adnn.TN

.. method:: __pow__(other)

   张量幂运算符，等价于 `**`。

   :param other: 指数张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 幂运算结果张量
   :rtype: adnn.TN

.. method:: __rpow__(other)

   反向张量幂运算符，当左操作数不是张量时使用。

   :param other: 非张量左操作数
   :type other: int 或 float 或 complex
   :return: 幂运算结果张量
   :rtype: adnn.TN

.. method:: __pos__()

   张量正号运算符，等价于 `+`。

   :return: 原张量
   :rtype: adnn.TN

.. method:: __neg__()

   张量负号运算符，等价于 `-`。

   :return: 取负结果张量
   :rtype: adnn.TN

比较运算符
``````````

.. method:: __lt__(other)

   张量小于运算符，等价于 `<`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN
   :raises TypeError: 如果other是None

.. method:: __le__(other)

   张量小于等于运算符，等价于 `<=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN
   :raises TypeError: 如果other是None

.. method:: __gt__(other)

   张量大于运算符，等价于 `>`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN
   :raises TypeError: 如果other是None

.. method:: __ge__(other)

   张量大于等于运算符，等价于 `>=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN
   :raises TypeError: 如果other是None

.. method:: __eq__(other)

   张量等于运算符，等价于 `==`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN

.. method:: __ne__(other)

   张量不等于运算符，等价于 `!=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN

位运算符
````````

.. method:: __and__(other)

   张量按位与运算符，等价于 `&`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位与结果张量
   :rtype: adnn.TN

.. method:: __or__(other)

   张量按位或运算符，等价于 `|`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位或结果张量
   :rtype: adnn.TN

.. method:: __xor__(other)

   张量按位异或运算符，等价于 `^`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位异或结果张量
   :rtype: adnn.TN

.. method:: __invert__()

   张量按位取反运算符，等价于 `~`。

   :return: 按位取反结果张量
   :rtype: adnn.TN

.. method:: __lshift__(other)

   张量左移位运算符，等价于 `<<`。

   :param other: 移位位数
   :type other: adnn.TN 或 int
   :return: 左移位结果张量
   :rtype: adnn.TN

.. method:: __rshift__(other)

   张量右移位运算符，等价于 `>>`。

   :param other: 移位位数
   :type other: adnn.TN 或 int
   :return: 右移位结果张量
   :rtype: adnn.TN

.. method:: __rand__(other)

   反射张量按位与运算符，等价于 `other & tensor`，左操作数为标量时调用。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位与结果张量
   :rtype: adnn.TN

.. method:: __ror__(other)

   反射张量按位或运算符，等价于 `other | tensor`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位或结果张量
   :rtype: adnn.TN

.. method:: __rxor__(other)

   反射张量按位异或运算符，等价于 `other ^ tensor`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位异或结果张量
   :rtype: adnn.TN

.. method:: __rlshift__(other)

   反射张量左移位运算符，等价于 `other << tensor`。

   :param other: 移位位数
   :type other: adnn.TN 或 int
   :return: 左移位结果张量
   :rtype: adnn.TN

.. method:: __rrshift__(other)

   反射张量右移位运算符，等价于 `other >> tensor`。

   :param other: 移位位数
   :type other: adnn.TN 或 int
   :return: 右移位结果张量
   :rtype: adnn.TN

原地运算符
``````````

.. method:: __iadd__(other)

   张量原地加法运算符，等价于 `+=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 原地修改后的张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果张量是需要梯度的叶子节点

.. method:: __isub__(other)

   张量原地减法运算符，等价于 `-=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 原地修改后的张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果张量是需要梯度的叶子节点

.. method:: __imul__(other)

   张量原地乘法运算符，等价于 `*=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 原地修改后的张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果张量是需要梯度的叶子节点

.. method:: __itruediv__(other)

   张量原地除法运算符，等价于 `/=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 原地修改后的张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果张量是需要梯度的叶子节点

.. method:: __ipow__(other)

   张量原地幂运算符，等价于 `**=`。

   :param other: 指数张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 原地修改后的张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果张量是需要梯度的叶子节点

数学运算
~~~~~~~~

.. function:: adnn.add(input, other, *, alpha=1)

   逐元素加法，等价于 ``input + alpha * other``；运算符 ``input + other`` 内部调用该函数。

   :param input: 左操作数（张量、数组、序列或标量）
   :param other: 右操作数（张量、数组、序列或标量）
   :param alpha: 右操作数的乘数，关键字参数，默认 1
   :return: 逐元素相加的结果
   :rtype: adnn.TN

.. function:: adnn.sub(input, other, *, alpha=1)

   逐元素减法，等价于 ``input - alpha * other``；运算符 ``input - other`` 内部调用该函数。

   :param input: 被减数（张量、数组、序列或标量）
   :param other: 减数（张量、数组、序列或标量）
   :param alpha: 减数的乘数，关键字参数，默认 1
   :return: 逐元素相减的结果
   :rtype: adnn.TN

.. function:: adnn.mul(input, other)

   逐元素乘法，等价于 ``input * other``。

   :param input: 左操作数（张量、数组、序列或标量）
   :param other: 右操作数（张量、数组、序列或标量）
   :return: 逐元素相乘的结果
   :rtype: adnn.TN

.. function:: adnn.div(input, other)

   逐元素真除法，等价于 ``input / other``。

   :param input: 被除数（张量、数组、序列或标量）
   :param other: 除数（张量、数组、序列或标量）
   :return: 逐元素相除的结果
   :rtype: adnn.TN

.. function:: adnn.floor_divide(input, other)

   逐元素向下取整除法，等价于 ``input // other``。与 PyTorch 一致，该运算不提供反向梯度。

   :param input: 被除数（张量、数组、序列或标量）
   :param other: 除数（张量、数组、序列或标量）
   :return: 逐元素向下取整除法的结果
   :rtype: adnn.TN

.. function:: adnn.remainder(input, other)

   逐元素取余，等价于 ``input % other``，余数符号与除数一致。

   :param input: 被除数（张量、数组、序列或标量）
   :param other: 除数（张量、数组、序列或标量）
   :return: 逐元素取余的结果
   :rtype: adnn.TN

.. function:: adnn.matmul(input, other)

   两个张量的矩阵乘法。

   :param input: 第一个张量
   :type input: adnn.TN
   :param other: 第二个张量
   :type other: adnn.TN
   :return: 张量的矩阵乘积
   :rtype: adnn.TN

.. function:: adnn.dot(x, y)

   计算两个张量的点积。

   :param x: 第一个张量
   :type x: adnn.TN
   :param y: 第二个张量
   :type y: adnn.TN
   :return: 点积结果
   :rtype: adnn.TN

.. function:: adnn.outer(x, y)

   计算两个张量的外积。

   :param x: 第一个张量
   :type x: adnn.TN
   :param y: 第二个张量
   :type y: adnn.TN
   :return: 外积结果
   :rtype: adnn.TN

.. function:: adnn.cross(input, other, dim=-1)

   计算两个张量的矢量积（叉积）。

   :param input: 第一个张量
   :type input: adnn.TN
   :param other: 第二个张量
   :type other: adnn.TN
   :param dim: 进行叉积计算的维度，默认为最后一个维度
   :type dim: int, optional
   :return: 矢量积结果
   :rtype: adnn.TN

.. function:: adnn.einsum(equation, *operands)

   使用爱因斯坦求和约定计算张量运算。

   :param equation: 爱因斯坦求和方程字符串，如 "ij,jk->ik"
   :type equation: str
   :param operands: 输入张量序列
   :type operands: adnn.TN
   :return: 计算结果张量
   :rtype: adnn.TN
   :raises ValueError: 如果方程格式无效或张量维度不匹配

.. function:: adnn.trace(input)

   返回输入2-D矩阵对角线元素的和。

   :param input: 输入的2-D张量
   :type input: adnn.TN
   :return: 对角线元素之和的标量张量
   :rtype: adnn.TN
   :raises ValueError: 如果输入不是2-D张量

.. function:: adnn.kron(input, other, *, out=None)

   计算 input 和 other 的克罗内克积。

   :param input: 第一个输入张量
   :type input: adnn.TN
   :param other: 第二个输入张量
   :type other: adnn.TN
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: 克罗内克积结果张量
   :rtype: adnn.TN
   :raises ValueError: 如果两个张量的维度不同

.. function:: adnn.sum(x, dim=None, keepdim=False)

   计算跨维度元素的总和。

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 要求和的维度
   :type dim: int 或整数元组, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :return: 元素的总和
   :rtype: adnn.TN

.. function:: adnn.logsumexp(x, dim=None, keepdim=False)

   计算 ``log(sum(exp(x)))``，使用最大值平移保证数值稳定，支持实数与复数输入。

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 需要归约的维度；``None`` 表示对所有元素归约
   :type dim: int 或整数元组，可选
   :param keepdim: 是否保留被归约的维度
   :type keepdim: bool，可选
   :return: 每个归约位置的 log-sum-exp
   :rtype: adnn.TN

.. function:: adnn.prod(x, dim=None, keepdim=False)

   计算跨维度元素的乘积。

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 要相乘的维度
   :type dim: int 或整数元组, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :return: 元素的乘积
   :rtype: adnn.TN

.. function:: adnn.mean(x, dim=None, keepdim=False)

   计算跨维度元素的平均值。

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 要平均的维度
   :type dim: int 或整数元组, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :return: 元素的平均值
   :rtype: adnn.TN

.. function:: adnn.var(x, dim=None, unbiased=True, keepdim=False)

   计算跨维度元素的方差。

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 要计算方差的维度
   :type dim: int 或整数元组, optional
   :param unbiased: 是否使用无偏估计
   :type unbiased: bool, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :return: 元素的方差
   :rtype: adnn.TN

.. function:: adnn.std(x, dim=None, unbiased=True, keepdim=False)

   计算跨维度元素的标准差。

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 要计算标准差的维度
   :type dim: int 或整数元组, optional
   :param unbiased: 是否使用无偏估计
   :type unbiased: bool, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :return: 元素的标准差
   :rtype: adnn.TN

.. function:: adnn.norm(x, p="fro", dim=None, keepdim=False)

   计算张量的范数。

   :param x: 输入张量
   :type x: adnn.TN
   :param p: 范数阶数
   :type p: int, float, str, optional
   :param dim: 要计算范数的维度
   :type dim: int 或整数元组, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :return: 张量的范数
   :rtype: adnn.TN

.. function:: adnn.max(x, dim=None, keepdim=False, *, out=None)

   计算跨维度元素的最大值。

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 要查找最大值的维度
   :type dim: int, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。dim 为 None 时传单个张量；指定 dim 时需传 (values, indices) 二元组。
   :type out: adnn.TN or tuple of adnn.TN, optional
   :return: 最大值
   :rtype: adnn.TN

.. function:: adnn.min(x, dim=None, keepdim=False, *, out=None)

   计算跨维度元素的最小值。

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 要查找最小值的维度
   :type dim: int, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。dim 为 None 时传单个张量；指定 dim 时需传 (values, indices) 二元组。
   :type out: adnn.TN or tuple of adnn.TN, optional
   :return: 最小值
   :rtype: adnn.TN

.. function:: adnn.argmax(x, dim=None, keepdim=False, *, out=None)

   计算跨维度元素的最大值索引。

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 要查找最大值索引的维度
   :type dim: int, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :param out: 输出张量
   :type out: adnn.TN, optional
   :return: 最大值索引
   :rtype: adnn.TN

.. function:: adnn.argmin(x, dim=None, keepdim=False, *, out=None)

   计算跨维度元素的最小值索引。

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 要查找最小值索引的维度
   :type dim: int, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :param out: 输出张量
   :type out: adnn.TN, optional
   :return: 最小值索引
   :rtype: adnn.TN

.. function:: adnn.neg(input)

   逐元素取负，等价于 ``-input``。

   布尔张量不支持取负（抛 ``NotImplementedError``）；无符号整型按位宽回绕并保持 dtype。

   :param input: 输入张量
   :type input: adnn.TN
   :return: 逐元素取负的结果
   :rtype: adnn.TN

.. function:: adnn.neg_(input)

   就地取负（等价于 ``torch.neg_``）：直接修改输入张量并返回它本身。

   :param input: 输入张量
   :type input: adnn.TN
   :return: 修改后的输入张量（与输入是同一对象）
   :rtype: adnn.TN
   :raises RuntimeError: 输入是需要梯度的叶子节点
   :raises NotImplementedError: 输入是布尔张量

.. function:: adnn.positive(input)

   逐元素取正，返回输入张量本身，等价于 ``+input``。

   :param input: 输入张量
   :type input: adnn.TN
   :return: 输入张量
   :rtype: adnn.TN

.. function:: adnn.abs_(input)

   就地取绝对值（等价于 ``torch.abs_``）：直接修改输入张量并返回它本身。

   :param input: 输入张量
   :type input: adnn.TN
   :return: 修改后的输入张量（与输入是同一对象）
   :rtype: adnn.TN
   :raises RuntimeError: 输入是需要梯度的叶子节点，或复数张量
   :raises NotImplementedError: 输入是布尔张量

.. function:: adnn.abs(x)

   计算每个元素的绝对值。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的绝对值
   :rtype: adnn.TN

.. function:: adnn.sqrt(x)

   计算每个元素的平方根。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的平方根
   :rtype: adnn.TN

.. function:: adnn.pow(input, exponent)

   将每个元素提升到幂。

   :param input: 输入张量
   :type input: adnn.TN
   :param exponent: 指数值
   :type exponent: adnn.TN 或标量
   :return: 输入张量的幂
   :rtype: adnn.TN

.. function:: adnn.log(x)

   计算每个元素的自然对数。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的自然对数
   :rtype: adnn.TN

.. function:: adnn.log1p(x)

   计算每个元素加一的自然对数。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素加一的自然对数
   :rtype: adnn.TN

.. function:: adnn.log2(x)

   计算每个元素的以2为底的对数。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的以2为底的对数
   :rtype: adnn.TN

.. function:: adnn.log10(x)

   计算每个元素的以10为底的对数。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的以10为底的对数
   :rtype: adnn.TN

.. function:: adnn.exp(x)

   计算每个元素的指数。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的指数
   :rtype: adnn.TN

.. function:: adnn.exp2(x)

   计算每个元素的2的幂。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的2的幂
   :rtype: adnn.TN

.. function:: adnn.square(x)

   计算每个元素的平方。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的平方
   :rtype: adnn.TN

.. function:: adnn.sin(x)

   计算每个元素的正弦。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的正弦
   :rtype: adnn.TN

.. function:: adnn.cos(x)

   计算每个元素的余弦。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的余弦
   :rtype: adnn.TN

.. function:: adnn.tan(x)

   计算每个元素的正切。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的正切
   :rtype: adnn.TN

.. function:: adnn.cot(x)

   计算每个元素的余切。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的余切
   :rtype: adnn.TN

.. function:: adnn.sec(x)

   计算每个元素的正割。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的正割
   :rtype: adnn.TN

.. function:: adnn.csc(x)

   计算每个元素的余割。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的余割
   :rtype: adnn.TN

.. function:: adnn.asin(x)

   计算每个元素的反正弦。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的反正弦
   :rtype: adnn.TN

.. function:: adnn.acos(x)

   计算每个元素的反余弦。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的反余弦
   :rtype: adnn.TN

.. function:: adnn.atan(x)

   计算每个元素的反正切。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的反正切
   :rtype: adnn.TN

.. function:: adnn.asinh(x)

   计算每个元素的反双曲正弦（``arcsinh`` 的别名）。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的反双曲正弦
   :rtype: adnn.TN

.. function:: adnn.acosh(x)

   计算每个元素的反双曲余弦（``arccosh`` 的别名）。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的反双曲余弦
   :rtype: adnn.TN

.. function:: adnn.atanh(x)

   计算每个元素的反双曲正切（``arctanh`` 的别名）。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的反双曲正切
   :rtype: adnn.TN

.. function:: adnn.atan2(input, other)

   计算 ``input / other`` 的逐元素反正切，利用两个参数的符号确定正确象限。
   不支持复数输入。

   :param input: y 坐标张量
   :type input: adnn.TN
   :param other: x 坐标张量或标量
   :type other: adnn.TN 或 float
   :return: 弧度制角度，取值范围 (-π, π]
   :rtype: adnn.TN

.. function:: adnn.arctan2(input, other)

   ``atan2`` 的别名。

.. function:: adnn.sinh(x)

   计算每个元素的双曲正弦。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的双曲正弦
   :rtype: adnn.TN

.. function:: adnn.cosh(x)

   计算每个元素的双曲余弦。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的双曲余弦
   :rtype: adnn.TN

.. function:: adnn.tanh(x)

   计算每个元素的双曲正切。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的双曲正切
   :rtype: adnn.TN

.. function:: adnn.coth(x)

   计算每个元素的双曲余切。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的双曲余切
   :rtype: adnn.TN

.. function:: adnn.sech(x)

   计算每个元素的双曲正割。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的双曲正割
   :rtype: adnn.TN

.. function:: adnn.csch(x)

   计算每个元素的双曲余割。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的双曲余割
   :rtype: adnn.TN

.. function:: adnn.arcsinh(x)

   计算每个元素的反双曲正弦。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的反双曲正弦
   :rtype: adnn.TN

.. function:: adnn.arccosh(x)

   计算每个元素的反双曲余弦。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的反双曲余弦
   :rtype: adnn.TN

.. function:: adnn.arctanh(x)

   计算每个元素的反双曲正切。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的反双曲正切
   :rtype: adnn.TN

.. function:: adnn.ceil(x)

   向上取整，返回不小于每个元素的最小整数。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 向上取整后的张量
   :rtype: adnn.TN

.. function:: adnn.floor(x)

   向下取整，返回不大于每个元素的最大整数。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 向下取整后的张量
   :rtype: adnn.TN

.. function:: adnn.round(x)

   四舍五入到最近的整数。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 四舍五入后的张量
   :rtype: adnn.TN

.. function:: adnn.trunc(x)

   截断小数部分，返回整数部分。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 截断后的张量
   :rtype: adnn.TN

.. function:: adnn.sign(x)

   计算每个元素的符号。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 每个元素的符号
   :rtype: adnn.TN

.. function:: adnn.where(cond, x=None, y=None)

   根据条件从 x 或 y 中选择元素。

   :param cond: 条件张量
   :type cond: adnn.TN
   :param x: 当条件为 True 时选择的张量
   :type x: adnn.TN, optional
   :param y: 当条件为 False 时选择的张量
   :type y: adnn.TN, optional
   :return: 从 x 或 y 中选取元素组成的张量
   :rtype: adnn.TN

.. function:: adnn.clamp(x, min=None, max=None, out=None)

   将所有元素限制在指定范围内。

   :param x: 输入张量
   :type x: adnn.TN
   :param min: 最小值
   :type min: float, optional
   :param max: 最大值
   :type max: float, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: 元素被限制在指定范围内的张量
   :rtype: adnn.TN

.. function:: adnn.masked_fill(input, mask, value)

   根据掩码填充值并返回新张量，不修改输入；也可使用 ``input.masked_fill(mask, value)``。

   :param input: 输入张量
   :type input: adnn.TN
   :param mask: 布尔掩码张量，形状须可广播到输入张量
   :type mask: adnn.TN
   :param value: 填充的值，支持标量或 0 维张量
   :type value: scalar or 0-d adnn.TN
   :return: 填充后的张量
   :rtype: adnn.TN

.. function:: adnn.maximum(input, other)

   计算两个张量的元素级最大值。

   :param input: 第一个输入张量
   :type input: adnn.TN
   :param other: 第二个输入张量
   :type other: adnn.TN
   :return: 元素级最大值组成的张量
   :rtype: adnn.TN

.. function:: adnn.minimum(input, other)

   计算两个张量的元素级最小值。

   :param input: 第一个输入张量
   :type input: adnn.TN
   :param other: 第二个输入张量
   :type other: adnn.TN
   :return: 元素级最小值组成的张量
   :rtype: adnn.TN

.. function:: adnn.diagonal(input, offset=0, dim1=-2, dim2=-1)

   返回张量的对角线。

   :param input: 输入张量
   :type input: adnn.TN
   :param offset: 对角线的偏移量
   :type offset: int, optional
   :param dim1: 对角线的第一个维度
   :type dim1: int, optional
   :param dim2: 对角线的第二个维度
   :type dim2: int, optional
   :return: 张量的对角线
   :rtype: adnn.TN

.. function:: adnn.diag(input, offset=0)

   返回二维张量的对角线或构造对角矩阵。

   :param input: 输入张量
   :type input: adnn.TN
   :param offset: 对角线的偏移量
   :type offset: int, optional
   :return: 张量的对角线或对角矩阵
   :rtype: adnn.TN

.. function:: adnn.fill_diagonal(input, value, offset=0, dim1=-2, dim2=-1)

   用指定值填充张量的对角线。

   :param input: 输入张量
   :type input: adnn.TN
   :param value: 填充对角线的值
   :type value: 标量
   :param offset: 对角线的偏移量
   :type offset: int, optional
   :param dim1: 对角线的第一个维度
   :type dim1: int, optional
   :param dim2: 对角线的第二个维度
   :type dim2: int, optional
   :return: 对角线被填充的张量
   :rtype: adnn.TN

.. function:: adnn.batch_diag(v)

   返回张量的批处理对角线。

   :param v: 输入张量
   :type v: adnn.TN
   :return: 张量的批处理对角线
   :rtype: adnn.TN

.. function:: adnn.nonzero(input, *, as_tuple=False)

   返回非零元素的索引。

   :param input: 输入张量
   :type input: adnn.TN
   :param as_tuple: 是否以张量元组的形式返回
   :type as_tuple: bool, optional
   :return: 非零元素的索引
   :rtype: adnn.TN 或 adnn.TN 的元组

.. function:: adnn.tril(input_tensor, diagonal=0)

   返回矩阵的下三角部分。

   :param input_tensor: 输入张量
   :type input_tensor: adnn.TN
   :param diagonal: 对角线偏移量
   :type diagonal: int, optional
   :return: 矩阵的下三角部分
   :rtype: adnn.TN

.. function:: adnn.triu(input_tensor, diagonal=0)

   返回矩阵的上三角部分。

   :param input_tensor: 输入张量
   :type input_tensor: adnn.TN
   :param diagonal: 对角线偏移量
   :type diagonal: int, optional
   :return: 矩阵的上三角部分
   :rtype: adnn.TN

.. function:: adnn.cumsum(input, dim, *, dtype=None, out=None)

   计算张量沿指定维度的累积和。

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 计算累积和的维度
   :type dim: int
   :param dtype: 输出张量的数据类型
   :type dtype: adnn.dtype, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: 累积和结果
   :rtype: adnn.TN

.. function:: adnn.unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None)

   返回张量中的唯一元素。

   :param input: 输入张量
   :type input: adnn.TN
   :param sorted: 是否对唯一值进行排序
   :type sorted: bool, optional
   :param return_inverse: 是否返回逆索引
   :type return_inverse: bool, optional
   :param return_counts: 是否返回每个唯一值的计数
   :type return_counts: bool, optional
   :param dim: 沿哪个维度查找唯一值，默认为None（展平后查找）
   :type dim: int, optional
   :return: 唯一值，如果指定return_inverse或return_counts则返回元组
   :rtype: adnn.TN or tuple

.. function:: adnn.broadcast_tensors(*tensors)

   广播多个张量到相同的形状。

   :param tensors: 要广播的张量序列
   :type tensors: adnn.TN
   :return: 广播后的张量列表
   :rtype: list of adnn.TN

.. function:: adnn.repeat(input, repeats, dim=None)

   沿指定维度重复张量元素。

   :param input: 输入张量
   :type input: adnn.TN
   :param repeats: 每个元素的重复次数
   :type repeats: int
   :param dim: 要重复的维度，默认为None（展平后重复）
   :type dim: int, optional
   :return: 重复后的张量
   :rtype: adnn.TN

比较运算
~~~~~~~~

.. function:: adnn.equal(a, b)

   计算元素级的相等性。

   :param a: 第一个张量
   :type a: adnn.TN
   :param b: 第二个张量
   :type b: adnn.TN
   :return: 指示相等性的布尔张量
   :rtype: bool

.. function:: adnn.not_equal(a, b)

   计算元素级的不等性。

   :param a: 第一个张量
   :type a: adnn.TN
   :param b: 第二个张量
   :type b: adnn.TN
   :return: 指示不等性的布尔张量
   :rtype: bool

.. function:: adnn.lt(input, other)
              adnn.le(input, other)
              adnn.gt(input, other)
              adnn.ge(input, other)
              adnn.eq(input, other)
              adnn.ne(input, other)

   逐元素比较，分别等价于 ``<``、``<=``、``>``、``>=``、``==``、``!=``，返回布尔张量。

   :param input: 左操作数（张量、数组、序列或标量）
   :param other: 右操作数（张量、数组、序列或标量）
   :return: 比较结果的布尔张量
   :rtype: adnn.TN

.. function:: adnn.bitwise_and(input, other)
              adnn.bitwise_or(input, other)
              adnn.bitwise_xor(input, other)

   逐元素按位与/或/异或，分别等价于 ``&``、``|``、``^``。

   :param input: 左操作数（张量、数组、序列或标量）
   :param other: 右操作数（张量、数组、序列或标量）
   :return: 按位运算的结果
   :rtype: adnn.TN

.. function:: adnn.bitwise_not(input)

   逐元素按位取反，等价于 ``~input``。

   :param input: 输入张量
   :type input: adnn.TN
   :return: 按位取反的结果
   :rtype: adnn.TN

.. function:: adnn.bitwise_left_shift(input, other)
              adnn.bitwise_right_shift(input, other)

   逐元素左移/右移，分别等价于 ``<<``、``>>``。

   :param input: 左操作数（张量、数组、序列或标量）
   :param other: 位移位数（张量、数组、序列或标量）
   :return: 位移运算的结果
   :rtype: adnn.TN

.. function:: adnn.allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False)

   如果两个张量在容差范围内元素级相等，则返回 True。

   :param a: 第一个张量
   :type a: adnn.TN
   :param b: 第二个张量
   :type b: adnn.TN
   :param rtol: 相对容差
   :type rtol: float, optional
   :param atol: 绝对容差
   :type atol: float, optional
   :param equal_nan: 是否将 NaN 值视为相等
   :type equal_nan: bool, optional
   :return: 张量是否接近
   :rtype: bool

.. function:: adnn.isinf(x)

   元素级测试是否为无穷大。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 指示无穷大的布尔张量
   :rtype: adnn.TN

.. function:: adnn.isnan(x)

   元素级测试是否为 NaN。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 指示 NaN 的布尔张量
   :rtype: adnn.TN

.. function:: adnn.isreal(x)

   元素级测试是否为实数。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 指示实数的布尔张量
   :rtype: adnn.TN

.. function:: adnn.logical_and(input, other)

   逐元素计算逻辑与，非零值视为 True。

   :param input: 输入张量
   :type input: adnn.TN
   :param other: 参与计算的张量或标量值，形状可与 input 广播
   :type other: adnn.TN 或 Number
   :return: 布尔类型张量，两个输入均非零的位置为 True
   :rtype: adnn.TN

.. function:: adnn.logical_or(input, other)

   逐元素计算逻辑或，非零值视为 True。

   :param input: 输入张量
   :type input: adnn.TN
   :param other: 参与计算的张量或标量值，形状可与 input 广播
   :type other: adnn.TN 或 Number
   :return: 布尔类型张量，至少一个输入非零的位置为 True
   :rtype: adnn.TN

.. function:: adnn.logical_xor(input, other)

   逐元素计算逻辑异或，非零值视为 True。

   :param input: 输入张量
   :type input: adnn.TN
   :param other: 参与计算的张量或标量值，形状可与 input 广播
   :type other: adnn.TN 或 Number
   :return: 布尔类型张量，恰好一个输入非零的位置为 True
   :rtype: adnn.TN

.. function:: adnn.logical_not(input)

   逐元素计算逻辑非，非零值视为 True。

   :param input: 输入张量
   :type input: adnn.TN
   :return: 布尔类型张量，输入为零的位置为 True
   :rtype: adnn.TN

排序运算
~~~~~~~~

.. function:: adnn.sort(input, dim=-1, descending=False, stable=False, *, out=None)

   沿给定维度对张量元素进行排序。

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 排序的维度
   :type dim: int, optional
   :param descending: 是否按降序排序
   :type descending: bool, optional
   :param stable: 是否使用稳定排序
   :type stable: bool, optional
   :param out: 可选的输出张量元组，元素个数与返回值一致（顺序为 (values, indices)）；每个元素必须是 ``adnn.TN`` 且形状、dtype、device 与对应结果一致；传入时结果写入这些张量并原样返回该元组。任一输入或 out 元素需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: tuple of adnn.TN, optional
   :return: 排序后的张量和索引
   :rtype: adnn.TN, adnn.TN

.. function:: adnn.argsort(input, dim=-1, descending=False, stable=False, *, out=None)

   沿给定维度返回将张量排序的索引。

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 排序的维度
   :type dim: int, optional
   :param descending: 是否按降序排序
   :type descending: bool, optional
   :param stable: 是否使用稳定排序
   :type stable: bool, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: 排序索引
   :rtype: adnn.TN

.. function:: adnn.topk(input, k, dim=-1, largest=True, sorted=True, *, out=None)

   沿指定维度返回输入张量中 k 个最大（或最小）元素的值和索引。

   :param input: 输入张量，至少为 1 维
   :type input: adnn.TN
   :param k: 返回元素的个数
   :type k: int
   :param dim: 查找的维度，默认为最后一维
   :type dim: int, optional
   :param largest: 为 True 时返回最大的 k 个元素，为 False 时返回最小的 k 个元素
   :type largest: bool, optional
   :param sorted: 是否保证返回元素按值有序
   :type sorted: bool, optional
   :param out: 可选的输出张量元组，元素个数与返回值一致（顺序为 (values, indices)）；每个元素必须是 ``adnn.TN`` 且形状、dtype、device 与对应结果一致；传入时结果写入这些张量并原样返回该元组。任一输入或 out 元素需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: tuple of adnn.TN, optional
   :return: (values, indices) 元组
   :rtype: tuple

原地操作
~~~~~~~~

.. method:: adnn.TN.setat_(index, val)

   原地设置张量指定位置的值。

   :param index: 索引，指定要设置值的位置
   :type index: int, slice, tuple, or array
   :param val: 要设置的值
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.addat_(index, val)

   原地将值加到张量指定位置。

   :param index: 索引，指定要操作的位置
   :type index: int, slice, tuple, or array
   :param val: 要添加的值
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.subat_(index, val)

   原地从张量指定位置减去值。

   :param index: 索引，指定要操作的位置
   :type index: int, slice, tuple, or array
   :param val: 要减去的值
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.mulat_(index, val)

   原地将张量指定位置的值乘以给定值。

   :param index: 索引，指定要操作的位置
   :type index: int, slice, tuple, or array
   :param val: 要乘的值
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.divat_(index, val)

   原地将张量指定位置的值除以给定值。

   :param index: 索引，指定要操作的位置
   :type index: int, slice, tuple, or array
   :param val: 除数
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.powat_(index, val)

   原地对张量指定位置的值进行幂运算。

   :param index: 索引，指定要操作的位置
   :type index: int, slice, tuple, or array
   :param val: 指数
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.scatter_(dim, index, src=None, *, value=None)
   :no-index:

   原地将值按照索引填充到张量中。

   :param dim: 沿着哪个维度进行索引
   :type dim: int
   :param index: 索引张量
   :type index: adnn.TN
   :param src: 源张量，提供要填充的值
   :type src: adnn.TN, optional
   :param value: 标量值，提供要填充的值
   :type value: int, float, complex, optional
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.scatter_add_(dim, index, src)
   :no-index:

   原地将值按照索引累加到张量中。

   :param dim: 沿着哪个维度进行索引
   :type dim: int
   :param index: 索引张量
   :type index: adnn.TN
   :param src: 源张量，提供要累加的值
   :type src: adnn.TN
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.requires_grad_(requires_grad=True)

   原地设置张量是否需要计算梯度。

   :param requires_grad: 是否需要计算梯度
   :type requires_grad: bool, optional
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.add_(other)

   原地加法操作。

   :param other: 要加到当前张量上的值
   :type other: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.sub_(other)

   原地减法操作。

   :param other: 要从当前张量中减去的值
   :type other: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.mul_(other)

   原地乘法操作。

   :param other: 要与当前张量相乘的值
   :type other: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.div_(other)

   原地除法操作。

   :param other: 除数
   :type other: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.pow_(other)

   原地幂运算操作。

   :param other: 指数
   :type other: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.detach_()

   原地断开张量与计算图的连接。

   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.copy_(src)

   原地复制源张量到当前张量。

   :param src: 源张量
   :type src: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.zero_()

   原地将张量所有元素设置为0。

   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.fill_(value)

   原地将张量所有元素填充为指定值。

   :param value: 填充值
   :type value: adnn.TN, numpy.ndarray, list, or scalar
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.clamp_(min=None, max=None)

   原地将张量元素限制在指定范围内。

   :param min: 最小值
   :type min: float, optional
   :param max: 最大值
   :type max: float, optional
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.masked_fill_(input, mask, value)

   原地版本的 masked_fill 函数，根据掩码填充值到张量中；也可使用 ``input.masked_fill_(mask, value)``。

   :param input: 输入张量
   :type input: adnn.TN
   :param mask: 布尔掩码张量，形状须可广播到输入张量
   :type mask: adnn.TN
   :param value: 填充的值，支持标量或 0 维张量
   :type value: scalar or 0-d adnn.TN
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.set_(input, source=None, storage_offset=0, size=None, stride=None)

   原地改写底层存储、形状与步长，也可使用 ``input.set_(source, ...)``。
   调用后 ``input`` 与 ``source`` 共享同一块存储，任一侧的修改都会同步可见；
   ``source`` 为 None 时清空为长度 0 的张量。与 PyTorch 一致：需要梯度的叶子
   张量禁止调用，计算图中的节点在反向传播时报错，前向 AD 不支持。

   :param input: 输入张量
   :type input: adnn.TN
   :param source: 提供存储的源张量；None 表示清空为长度 0 的张量
   :type source: adnn.TN, optional
   :param storage_offset: 相对源张量存储起点的元素偏移
   :type storage_offset: int, optional
   :param size: 新形状，默认取源张量的形状
   :type size: tuple of int, optional
   :param stride: 新步长（以元素个数为单位），默认取 size 对应的 C 连续步长
   :type stride: tuple of int, optional
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.fill_diagonal_(input, value, offset=0, dim1=-2, dim2=-1)

   fill_diagonal 的原地版本。

   :param input: 输入张量
   :type input: adnn.TN
   :param value: 填充对角线的值
   :type value: 标量
   :param offset: 对角线的偏移量
   :type offset: int, optional
   :param dim1: 对角线的第一个维度
   :type dim1: int, optional
   :param dim2: 对角线的第二个维度
   :type dim2: int, optional
   :return: 对角线被填充的输入张量
   :rtype: adnn.TN

收集与散射函数
~~~~~~~~~~~~~~

.. method:: adnn.TN.gather(dim, index)

   根据指定的维度和索引收集元素。

   :param dim: 收集维度
   :type dim: int
   :param index: 索引张量
   :type index: adnn.TN
   :return: 收集后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.scatter(dim, index, src=None, *, value=None)

   将值按照索引填充到新张量中。

   :param dim: 沿着哪个维度进行索引
   :type dim: int
   :param index: 索引张量
   :type index: adnn.TN
   :param src: 源张量，提供要填充的值
   :type src: adnn.TN, optional
   :param value: 标量值，提供要填充的值
   :type value: int, float, complex, optional
   :return: 填充后的新张量
   :rtype: adnn.TN

.. method:: adnn.TN.scatter_(dim, index, src=None, *, value=None)

   原地将值按照索引填充到张量中。

   :param dim: 沿着哪个维度进行索引
   :type dim: int
   :param index: 索引张量
   :type index: adnn.TN
   :param src: 源张量，提供要填充的值
   :type src: adnn.TN, optional
   :param value: 标量值，提供要填充的值
   :type value: int, float, complex, optional
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.scatter_add(dim, index, src)

   将值按照索引累加到新张量中。

   :param dim: 沿着哪个维度进行索引
   :type dim: int
   :param index: 索引张量
   :type index: adnn.TN
   :param src: 源张量，提供要累加的值
   :type src: adnn.TN
   :return: 累加后的新张量
   :rtype: adnn.TN

.. method:: adnn.TN.scatter_add_(dim, index, src)

   原地将值按照索引累加到张量中。

   :param dim: 沿着哪个维度进行索引
   :type dim: int
   :param index: 索引张量
   :type index: adnn.TN
   :param src: 源张量，提供要累加的值
   :type src: adnn.TN
   :return: 原地修改后的张量
   :rtype: adnn.TN

数据转换
~~~~~~~~
.. function:: adnn.from_numpy(arr, requires_grad=False)

   将 NumPy 数组转换为 adnn 张量。

   :param arr: 输入 NumPy 数组
   :type arr: numpy.ndarray
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: adnn 张量
   :rtype: adnn.TN

.. function:: adnn.item(tensor)

   将单个元素的张量转换为 Python 标量。

   :param tensor: 输入张量
   :type tensor: adnn.TN
   :return: Python 标量
   :rtype: int, float, etc.

.. method:: adnn.TN.tolist()

   将张量转换为 Python 列表。

   :return: Python 列表或标量
   :rtype: list, int, float, complex

.. method:: adnn.TN.numpy()

   将张量转换为 NumPy 数组。

   :return: NumPy 数组
   :rtype: numpy.ndarray

.. method:: adnn.TN.to(*args, **kwargs)

   将张量转换为指定的数据类型和/或设备。

   位置参数支持 device 与 dtype 两种顺序（如 ``x.to('cuda:0', adnn.float64)``
   或 ``x.to(adnn.float64, 'cuda:0')``），也可传入另一个张量 ``x.to(other)``。

   :param other: 另一个张量，使用其 dtype 和 device 作为目标
   :type other: adnn.TN, optional
   :param dtype: 目标数据类型
   :type dtype: dtype, optional
   :param device: 目标设备
   :type device: str, Device, optional
   :param non_blocking: CPU→GPU 传输是否异步；False（默认）时返回前等待拷贝完成。GPU→CPU 始终同步
   :type non_blocking: bool, optional
   :param copy: 即使 dtype 与 device 均未变化也强制返回副本
   :type copy: bool, optional
   :return: 转换后的张量；若目标 dtype 和 device 均未变化且 copy=False，返回张量自身
   :rtype: adnn.TN

.. method:: adnn.TN.type(dtype=None)

   返回或转换张量的数据类型。

   :param dtype: 数据类型，如果为None则返回当前数据类型
   :type dtype: dtype, optional
   :return: 如果dtype为None返回当前数据类型，否则返回转换后的数据类型
   :rtype: dtype or adnn.TN

.. method:: adnn.TN.type_as(other)

   将张量转换为与另一个张量相同的数据类型。

   :param other: 目标数据类型的参考张量
   :type other: adnn.TN
   :return: 转换后的数据类型
   :rtype: adnn.TN

.. method:: adnn.TN.bool()

   将张量转换为布尔类型。

   :return: 布尔类型的张量
   :rtype: adnn.TN

.. method:: adnn.TN.float()

   将张量转换为单精度浮点类型(float32)。

   :return: float32类型的张量
   :rtype: adnn.TN

.. method:: adnn.TN.double()

   将张量转换为双精度浮点类型(float64)。

   :return: float64类型的张量
   :rtype: adnn.TN

副本函数
~~~~~~~~

.. function:: adnn.clone(tensor)

   返回张量的副本。

   :param tensor: 输入张量
   :type tensor: adnn.TN
   :return: 张量副本
   :rtype: adnn.TN

.. method:: adnn.TN.copy()

   返回张量的副本，不共享内存，也不依赖原张量。

   :return: 张量副本
   :rtype: adnn.TN

.. function:: adnn.detach(tensor)

   从计算图中分离张量，停止梯度跟踪。

   :param tensor: 输入张量
   :type tensor: adnn.TN
   :return: 分离后的张量
   :rtype: adnn.TN

数据类型
--------

.. module:: adnn.dtype

预定义数据类型
~~~~~~~~~~~~~~

.. data:: float16

   16位浮点数据类型

.. data:: float32

   32位浮点数据类型

.. data:: float64

   64位浮点数据类型

.. data:: complex64

   64位复数数据类型

.. data:: complex128

   128位复数数据类型

.. data:: half

   float16的别名

.. data:: float_

   float32的别名

.. data:: double

   float64的别名

.. data:: complex_

   complex64的别名

.. data:: int8

   8位有符号整数数据类型

.. data:: int16

   16位有符号整数数据类型

.. data:: int32

   32位有符号整数数据类型

.. data:: int64

   64位有符号整数数据类型

.. data:: uint8

   8位无符号整数数据类型

.. data:: uint16

   16位无符号整数数据类型

.. data:: uint32

   32位无符号整数数据类型

.. data:: uint64

   64位无符号整数数据类型

.. data:: short

   int16的别名

.. data:: int_

   int32的别名

.. data:: long

   int64的别名

.. data:: bool_

   布尔数据类型

默认数据类型函数
~~~~~~~~~~~~~~~~

.. function:: adnn.set_default_dtype(dtype)

   设置默认的浮点数据类型

   :param dtype: 要设置为默认的浮点数据类型
   :type dtype: numpy.dtype

.. function:: adnn.get_default_dtype()

   获取当前默认的浮点数据类型

   :return: 当前默认的浮点数据类型
   :rtype: numpy.dtype

.. function:: adnn.get_default_complex()

   根据默认的浮点类型推导默认的复数数据类型

   :return: 默认的复数数据类型
   :rtype: numpy.dtype

数据类型检查函数
~~~~~~~~~~~~~~~~

.. function:: adnn.is_numeric_array(numpy_arr)

   检查NumPy数组是否具有数值数据类型

   :param numpy_arr: 要检查的NumPy数组
   :type numpy_arr: numpy.ndarray
   :return: 数组是否具有数值数据类型
   :rtype: bool

.. function:: adnn.is_number(v)

   检查值是否为数值类型

   :param v: 要检查的值
   :type v: Any
   :return: 值是否为数值类型
   :rtype: bool

.. function:: adnn.is_float_or_complex(dtype)

   检查数据类型是否为浮点或复数类型

   :param dtype: 要检查的数据类型
   :type dtype: numpy.dtype
   :return: 数据类型是否为浮点或复数类型
   :rtype: bool

.. function:: adnn.is_scalar(value)

   检查值是否为标量（包括adnn张量标量）

   :param value: 要检查的值
   :type value: Any
   :return: 值是否为标量
   :rtype: bool

数据类型推断
~~~~~~~~~~~~

.. function:: adnn.infer_data_type(v)

   从Python值、NumPy数组或值集合中推断适当的数据类型

   :param v: 要推断数据类型的值或值集合
   :type v: Any
   :return: 推断的数据类型
   :rtype: numpy.dtype

梯度模式控制
------------

.. module:: adnn.core.ad_context

.. function:: adnn.is_grad_enabled()

   获取当前线程的梯度计算状态

   :return: 当前梯度计算模式（True表示启用，False表示禁用）
   :rtype: bool

.. function:: adnn.no_grad(func=None)

   上下文管理器，用于暂时禁用梯度计算

   也可以作为函数装饰器使用，禁用被装饰函数内所有计算的梯度追踪。

   :param func: 可选，如果提供，则将no_grad作为装饰器应用于该函数
   :type func: callable, optional
   :return: 如果未提供func，则返回上下文管理器实例；如果提供了func，则返回装饰后的函数

   示例：
   
   .. code-block:: python
      
      # 作为上下文管理器使用
      with adnn.no_grad():
          # 这段代码中的计算不会追踪梯度
          output = model(input_data)
      
      # 作为装饰器使用
      @adnn.no_grad
      def inference(x):
          # 函数内的计算不会追踪梯度
          return model(x)

.. function:: adnn.enable_grad(func=None)

   上下文管理器，用于暂时启用梯度计算

   也可以作为函数装饰器使用，确保被装饰函数内的计算追踪梯度。

   :param func: 可选，如果提供，则将enable_grad作为装饰器应用于该函数
   :type func: callable, optional
   :return: 如果未提供func，则返回上下文管理器实例；如果提供了func，则返回装饰后的函数

   示例：
   
   .. code-block:: python
      
      # 作为上下文管理器使用
      with adnn.enable_grad():
          # 这段代码中的计算会追踪梯度
          output = model(input_data)
          loss = loss_fn(output, target)
          loss.backward()
      
      # 作为装饰器使用
      @adnn.enable_grad
      def train_step(x, y):
          # 函数内的计算会追踪梯度
          pred = model(x)
          loss = loss_fn(pred, y)
          loss.backward()
          return loss

.. function:: adnn.set_grad_enabled(mode=True, func=None)

   上下文管理器，用于设置梯度计算模式

   类似于PyTorch的set_grad_enabled()，可以显式地启用或禁用梯度计算。
   支持作为上下文管理器或装饰器使用，提供最灵活的梯度控制方式。

   :param mode: 如果为True，则启用梯度计算；如果为False，则禁用梯度计算
   :type mode: bool
   :param func: 可选，当作为装饰器使用时传入的函数
   :type func: callable, optional
   :return: 如果func为None，返回上下文管理器实例；如果提供了func参数，返回包装后的函数

   示例：
   
   .. code-block:: python
      
      # 作为上下文管理器使用
      with adnn.set_grad_enabled(False):
          # 这段代码中的计算不会追踪梯度
          output = model(input_data)
      
      with adnn.set_grad_enabled(True):
          # 这段代码中的计算会追踪梯度
          output = model(input_data)
          loss = loss_fn(output, target)
          loss.backward()
      
      # 作为装饰器使用
      @adnn.set_grad_enabled(False)
      def inference(x):
          return model(x)
      
      @adnn.set_grad_enabled(True)
      def train(x, y):
          pred = model(x)
          loss = loss_fn(pred, y)
          loss.backward()
          return loss

序列化
------

.. module:: adnn.serialization

.. function:: adnn.save(obj, f, pickle_module=None, pickle_protocol=2, _use_new_zipfile_serialization=True, _disable_byteorder_record=False)

   将对象保存到磁盘文件。

   此函数使用pickle序列化将adnn张量、参数、模块或任何Python对象保存到磁盘文件。
   参数名与 ``torch.save`` 逐一对齐。注意：adnn 把张量数据内联在 ``data.pkl`` 里，而
   PyTorch 写入独立的 ``data/<key>`` 存储记录，因此两个框架都能读取对方的文件，但
   得到的是各自框架的张量类型。

   :param obj: 要保存的对象。可以是张量、参数、模块或任何可pickle的对象
   :type obj: Any
   :param f: 要写入的文件路径或类文件对象
   :type f: str, os.PathLike, 或类文件对象
   :param pickle_module: 用于pickle的模块（默认：pickle）
   :type pickle_module: Any, optional
   :param pickle_protocol: Pickle协议版本（默认：2）
   :type pickle_protocol: int, optional
   :param _use_new_zipfile_serialization: 是否使用基于zip的序列化（默认：True）
   :type _use_new_zipfile_serialization: bool, optional
   :param _disable_byteorder_record: 是否跳过写入字节序记录（内部使用）
   :type _disable_byteorder_record: bool, optional

   示例：
       >>> import adnn
       >>> # 保存张量
       >>> tensor = adnn.randn(3, 4)
       >>> adnn.save(tensor, 'tensor.pt')
       >>> 
       >>> # 保存模块
       >>> model = adnn.nn.Linear(10, 5)
       >>> adnn.save(model.state_dict(), 'model_weights.pt')
       >>> 
       >>> # 保存多个对象
       >>> adnn.save({
       ...     'model': model.state_dict(),
       ...     'optimizer_state': optimizer.state_dict(),
       ...     'epoch': 10
       ... }, 'checkpoint.pt')

.. function:: adnn.load(f, map_location=None, pickle_module=None, \*, weights_only=None, mmap=None, \**pickle_load_args)

   从磁盘文件加载对象。

   此函数使用pickle反序列化从磁盘文件加载adnn张量、参数、模块或任何Python对象。
   参数名与 ``torch.load`` 逐一对齐，同时支持 zip 与 legacy（非 zip）检查点。

   :param f: 要读取的文件路径或类文件对象
   :type f: str, os.PathLike, 或类文件对象
   :param map_location: 用于重新映射存储位置的函数或字典
   :type map_location: Any, optional
   :param pickle_module: 用于unpickle的模块（默认：pickle）
   :type pickle_module: Any, optional
   :param weights_only: 仅为对齐 ``torch.load`` 的接口而保留；adnn 没有受限反序列化器，传 True 会报错
   :type weights_only: bool, optional
   :param mmap: 仅为对齐 ``torch.load`` 的接口而保留；传 True 会报错
   :type mmap: bool, optional
   :param \**pickle_load_args: 传递给pickle.load的额外参数
   :return: 加载的对象

   示例：
       >>> import adnn
       >>> # 加载张量
       >>> tensor = adnn.load('tensor.pt')
       >>> 
       >>> # 加载模型权重
       >>> state_dict = adnn.load('model_weights.pt')
       >>> model.load_state_dict(state_dict)
       >>> 
       >>> # 加载检查点
       >>> checkpoint = adnn.load('checkpoint.pt')
       >>> model.load_state_dict(checkpoint['model'])
       >>> optimizer.load_state_dict(checkpoint['optimizer_state'])
       >>> epoch = checkpoint['epoch']

CUDA支持
--------

.. module:: adnn.cuda

.. class:: adnn.cuda.Device(device='cpu')

   表示一个设备（CPU或CUDA GPU）。

   :param device: 设备类型或索引。可以是：
       - 字符串：'cpu'、'cuda'或'cuda:0'、'cuda:1'
       - 整数：CUDA设备索引
   :type device: str 或 int

   示例：
       >>> import adnn
       >>> # 创建CPU设备
       >>> cpu_device = adnn.Device('cpu')
       >>> # 创建CUDA设备
       >>> cuda_device = adnn.Device('cuda')
       >>> # 创建特定的CUDA设备
       >>> cuda_device_1 = adnn.Device('cuda:1')
       >>> # 通过type和index参数创建CUDA设备
       >>> cuda_device_2 = adnn.Device('cuda', 2)

   .. method:: __enter__()

      进入设备上下文。在上下文内，该设备成为
      :func:`adnn.get_default_device` 的返回值，未显式指定
      ``device`` 参数的张量创建函数将使用该设备（与 ``torch.device``
      上下文语义对齐）。若为CUDA设备，同时切换CuPy的当前设备。

   .. method:: __exit__(exc_type, exc_val, exc_tb)

      退出设备上下文，将默认设备与CUDA当前设备恢复为进入前的状态。

   .. method:: __eq__(other)

      与另一个设备比较。

   .. method:: __str__()

      返回设备的字符串表示。

   .. method:: __repr__()

      返回设备的官方字符串表示。

.. function:: adnn.cuda.is_available()

   检查CUDA是否可用。

   :return: 如果CUDA可用返回True，否则返回False
   :rtype: bool

.. function:: adnn.cuda.device_count()

   返回可用的CUDA设备数量。

   :return: 可用的CUDA设备数量
   :rtype: int

.. function:: adnn.cuda.current_device()

   返回当前CUDA设备的索引。

   :return: 当前CUDA设备的索引
   :rtype: int

.. function:: adnn.cuda.get_device_name(device_idx)

   返回给定索引的CUDA设备名称。

   :param device_idx: CUDA设备的索引
   :type device_idx: int
   :return: CUDA设备的名称
   :rtype: str

.. function:: adnn.cuda.set_device(device_idx)

   设置当前CUDA设备。

   :param device_idx: 要设置为当前的CUDA设备索引
   :type device_idx: int

.. function:: adnn.cuda.empty_cache()

   清空CUDA缓存。

.. function:: adnn.cuda.synchronize(device=None)

   等待当前CUDA设备上的所有操作完成。

   :param device: 要同步的设备，默认为当前设备
   :type device: str, int, or Device, optional

.. function:: adnn.memory_allocated(device_idx=None)

   返回给定CUDA设备上分配的内存量。

   :param device_idx: CUDA设备的索引。如果为None，使用当前设备
   :type device_idx: int, optional
   :return: 分配的内存量（字节）
   :rtype: int

.. function:: adnn.get_default_device()

   获取张量创建的默认设备。

   优先级：``with Device(...)`` 上下文内的设备覆盖优先于
   :func:`adnn.set_default_device` 设置的全局默认设备，
   全局默认设备又优先于CPU（与PyTorch一致）。

   :return: 当前的默认设备
   :rtype: Device

.. function:: adnn.set_default_device(device)

   设置张量创建的全局默认设备。``with Device(...)`` 上下文内的
   设备覆盖优先于该全局默认设备。

   :param device: 要设置为默认的设备。可以是：
       - 字符串：'cpu'、'cuda'或'cuda:0'、'cuda:1'
       - 整数：CUDA设备索引
       - Device对象
   :type device: str, int, 或 Device

   示例：
       >>> import adnn
       >>> adnn.get_default_device()
       device(type='cpu', index=None)
       >>> adnn.set_default_device('cuda')
       >>> adnn.get_default_device()
       device(type='cuda', index=0)
       >>> adnn.set_default_device('cuda:1')
       >>> adnn.get_default_device()
       device(type='cuda', index=1)

自动求导
--------

.. module:: adnn.autograd

梯度计算
~~~~~~~~

.. function:: adnn.autograd.backward(tensors, grad_tensors=None, retain_graph=None, create_graph=False, inputs=None)

   从单个或多个根执行反向模式自动求导（反向传播），并将梯度累积到相关张量的 ``.grad``。
   这里“根”指前向计算产生的输出张量，也是反向传播的起点。

   **与 torch.autograd.backward 的差异**：接口一致，但移除了已废弃的
   ``grad_variables``；``retain_graph`` 仅为兼容保留，adnn 不依赖该参数，
   可重复反向传播；梯度累积到 ``.grad`` 的语义与 torch 一致。

   :param tensors: 求导的起点，单个张量或张量序列
   :type tensors: adnn.TN or list/tuple of adnn.TN
   :param grad_tensors: 各根对应的初始余切（即初始梯度、上游梯度）。显式余切必须与对应根同形状、同设备；可为单个张量、与 tensors 等长的序列或 None，序列元素可为 TN 或 None。整体或元素为 None 时该位置隐式使用 1.0，仅对应根为实标量时允许；非标量根必须显式提供余切
   :type grad_tensors: adnn.TN or list/tuple of (adnn.TN or None) or None, optional
   :param retain_graph: 仅为 PyTorch 兼容保留，adnn 反向传播不依赖此参数
   :type retain_graph: bool, optional
   :param create_graph: 是否在梯度计算过程中创建计算图，设置为 True 以进行高阶导数计算
   :type create_graph: bool, optional
   :param inputs: 提供时只向这些张量累积 ``.grad``，其余叶子节点不接收梯度
   :type inputs: adnn.TN or list/tuple of adnn.TN, optional
   :return: None
   :rtype: None

.. function:: adnn.autograd.grad(outputs, inputs, grad_outputs=None, retain_graph=False, create_graph=False, allow_unused=False)

   计算并返回输出相对于输入的梯度。
   这里“根”指前向计算产生的输出张量，也是反向传播的起点。

   这是adnn框架中的核心梯度计算函数。与backward()方法类似，
   但它直接返回计算出的梯度张量，而不是将它们存储在输入张量的.grad属性中。
   这使其更适合于高级梯度计算场景，如计算雅可比矩阵、
   海森矩阵等。

   **与 torch.autograd.grad 的差异**：``retain_graph`` 仅为兼容保留；未实现
   torch 的 ``materialize_grads``、``is_grads_batched`` 等可选参数；返回元组、
   不写 ``.grad``、``allow_unused`` 的语义与 torch 一致。多根、重复根和根之间
   依赖的处理也与 torch 一致；当 ``grad_outputs=None`` 或序列中某个元素为
   ``None`` 时，该位置隐式使用 1.0，因此对应根必须是实标量（非标量根需显式提供余切）。

   :param outputs: 一个或多个要计算梯度的输出张量（单个张量或张量序列）
   :type outputs: adnn.TN or list/tuple of adnn.TN
   :param inputs: 要计算梯度的输入张量或输入张量列表/元组
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param grad_outputs: 各根对应的初始余切（即初始梯度、上游梯度）。显式余切可为任意形状，但必须与对应根同形状、同设备；可为单个张量（仅单输出）或与 outputs 等长的序列，序列元素可为 TN 或 None。整体或元素为 None 时该位置隐式使用 1.0，仅对应根为实标量时允许；非标量根必须显式提供余切
   :type grad_outputs: adnn.TN or list/tuple of (adnn.TN or None) or None, optional
   :param retain_graph: 此参数用于PyTorch兼容性，adnn反向传播不依赖于此参数
   :type retain_graph: bool, optional
   :param create_graph: 是否在梯度计算过程中创建计算图
   :type create_graph: bool, optional
   :param allow_unused: 是否允许未使用的输入
   :type allow_unused: bool, optional
   :return: 对应于输入的梯度张量元组
   :rtype: tuple of adnn.TN

.. function:: adnn.autograd.higher_order_grad(outputs, inputs, n, create_graph=False)

   计算标量张量输出相对于inputs中每个张量的n阶导数。

   此函数通过递归调用grad()来计算高阶导数。对于每个输入张量，
   它计算n阶导数并返回与输入列表对应的导数元组。

   :param outputs: 要计算高阶导数的标量张量输出
   :type outputs: adnn.TN
   :param inputs: 要计算高阶导数的输入张量或输入张量列表/元组
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param n: 导数的阶数，必须是非负整数
   :type n: int
   :param create_graph: 是否在梯度计算过程中创建计算图
   :type create_graph: bool, optional
   :return: 对应于输入的n阶导数张量元组
   :rtype: tuple of adnn.TN

.. function:: adnn.autograd.gradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True, check_sparse_nnz=False, fast_mode=False)

   通过比较数值梯度和解析梯度来验证给定函数的梯度计算是否正确。

   此函数通过向输入参数添加小扰动来计算数值梯度（使用有限差分），
   并将其与使用自动求导计算的解析梯度进行比较。

   :param func: 要验证梯度的函数
   :type func: callable
   :param inputs: 测试用的输入张量元组
   :type inputs: tuple of adnn.TN
   :param eps: 数值梯度计算的小扰动
   :type eps: float, optional
   :param atol: 绝对误差容差
   :type atol: float, optional
   :param rtol: 相对误差容差
   :type rtol: float, optional
   :param raise_exception: 如果梯度检查失败是否抛出异常
   :type raise_exception: bool, optional
   :param check_sparse_nnz: 是否检查稀疏张量非零元素（当前版本不支持）
   :type check_sparse_nnz: bool, optional
   :param fast_mode: 是否使用快速模式（仅检查第一个元素）
   :type fast_mode: bool, optional
   :return: 如果梯度检查通过则为True，否则为False
   :rtype: bool

.. function:: adnn.register_grad_rule(grad_func)

   创建一个梯度跟踪装饰器，用于为函数添加自动求导支持。

   ``register_grad_rule`` 是 **adnn 特有** 接口，PyTorch 中没有同名装饰器。

   这个装饰器工厂接收一个梯度函数，返回一个修饰器，该修饰器可以将普通的张量运算函数
   转换为支持自动求导的函数。它会自动创建反向传播函数，并管理梯度计算图的构建。

   :param grad_func: 梯度计算函数，签名为 ``grad_func(result, *args, **kwargs)``：
                    第一个参数 result 为前向函数的输出张量，其后参数与前向函数一致；
                    返回一个元组，包含每个输入张量对应的梯度（已包含链式法则的上游梯度，
                    可通过 result._grad_value 获取）。元组内元素按 grad_func 的参数签名顺序排列，
                    非 TN 参数不占用位置，对于不需要梯度的张量，对应的梯度值应为 None；
                    调用时关键字参数的顺序不影响梯度对应关系
   :type grad_func: callable
   :return: 一个修饰器函数，用于包装前向计算函数，使其支持自动求导
   :rtype: callable

   更多场景示例（命名参数、默认参数、\*args/\*\*kwargs、矩阵乘等）参见
   :doc:`autograd_basics`。

   示例：
   
   .. code-block:: python
      
      # 定义单输入导数函数（d/dx log(x) = 1/x）
      def _log_derivative(result, x):
          return (result._grad_value * (1. / x.conj()),)
      
      # 使用register_grad_rule修饰器创建支持自动求导的对数函数
      @register_grad_rule(_log_derivative)
      def mylog(x):
          return tensor(np.log(x.detach().array()))
      
      # 使用带自动求导的对数函数
      x = tensor(2., requires_grad=True)
      y = mylog(x)
      y.backward()
      print(f'x.grad = {x.grad}')  # 输出: x.grad = 0.5
      
      # 定义多输入导数函数（d/dx (x + y) = 1, d/dy (x + y) = 1）
      def _add_derivative(result, x, y):
          return (result._grad_value, result._grad_value)
      
      # 使用register_grad_rule修饰器创建支持自动求导的加法函数
      @register_grad_rule(_add_derivative)
      def myadd(x, y):
          return tensor(x.detach().array() + y.detach().array())
      
      # 使用带自动求导的加法函数
      x = tensor(2., requires_grad=True)
      y = tensor(3., requires_grad=True)
      z = myadd(x, y)
      z.backward()
      print(f'x.grad = {x.grad}')  # 输出: x.grad = 1.0
      print(f'y.grad = {y.grad}')  # 输出: y.grad = 1.0

.. function:: adnn.register_jvp_rule(jvp_func)

   创建一个前向规则装饰器，为函数登记直接前向（JVP）规则。

   ``register_jvp_rule`` 是 **adnn 特有** 接口，PyTorch 中没有同名装饰器
   （PyTorch 的前向模式规则需通过 ``autograd.Function.jvp`` 实现）。

   :param jvp_func: 前向规则函数，调用形状与原函数一致、首参为输出：
                    ``jvp_func(result, *args, **kwargs)``。每个 **TN 实参** 以
                    ``TangentPair(primal, tangent)``（``tuple`` 子类，可直接解包）传入，
                    ``tangent`` 为 ``None`` 表示该方向为零；非 TN 实参（包括
                    ``dim=(0, 1)`` 这类元组参数）原样传入。变参规则可用
                    ``isinstance(arg, TangentPair)`` 区分配对实参与普通元组实参。
                    函数返回与 ``result`` 同形的输出 tangent，若输出不依赖任何
                    可微输入则返回 ``None``
   :type jvp_func: callable
   :return: 一个修饰器函数，用于为前向计算函数登记 JVP 规则
   :rtype: callable

   该装饰器与 ``register_grad_rule`` 完全独立：可单独使用，也可任意顺序同时装饰同一函数。
   规则不接触内部 ``JVPFrame``，位置形参、关键字形参、``*args``/``**kwargs`` 及默认值
   都按原函数签名自动配对，因此规则只需按原函数签名解包即可。自定义算子若未登记前向规则，
   ``func.jvp`` 执行到该节点时会直接报错，需要补充 jvp 规则。
   更多示例参见 :doc:`autograd_basics`。

   示例：

   .. code-block:: python

      def _square_jvp(result, x):
          x, x_t = x                  # TN 实参 = (primal, tangent)
          if x_t is not None:         # None 表示该方向为零
              return 2.0 * x * x_t

      @register_jvp_rule(_square_jvp)
      def mysquare(x):
          return tensor(x.detach().array() ** 2)

      x = tensor([1., 2.], requires_grad=True)
      out, tan = func.jvp(mysquare, x, tensor([0.5, -0.5]))
      print(tan)  # [1., -4.]

.. class:: adnn.autograd.Function

   adnn框架中用于自定义梯度实现的基类，设计了与PyTorch的torch.autograd.Function类似的接口。

   要使用此类，继承它并实现 ``forward`` 与 ``backward`` 静态方法；
   如需前向模式自动微分，可选实现 ``jvp`` 静态方法：

   - forward: 执行前向计算，返回输出张量
   - backward: 接收输出梯度，返回输入梯度
   - jvp（可选）: 接收逐输入 tangent（非张量位置为 None），返回输出 tangent；
     ``jvp`` 中 ``ctx.saved_tensors`` 只包含 ``save_for_forward`` 保存的张量
   - setup_context（可选）: 新式写法，``forward(*inputs)`` + ``setup_context(ctx, inputs, output)``
   - ``ctx.needs_input_grad``: 逐输入布尔元组，非张量位置与 no_grad 下为 False

   若未实现 ``jvp``，``func.jvp`` 执行到该节点时会直接报错；当前 ``apply`` 仅支持单输出。

   示例：
   
   .. code-block:: python
      
      class MyFunction(Function):
          @staticmethod
          def forward(ctx, input1, input2):
              ctx.save_for_backward(input1, input2)
              output = input1 * input2
              return output
          
          @staticmethod
          def backward(ctx, grad_output):
              input1, input2 = ctx.saved_tensors
              grad_input1 = grad_output * input2
              grad_input2 = grad_output * input1
              return grad_input1, grad_input2

函数式自动求导函数（adnn.func）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

本模块的公开接口与 ``torch.func`` 同名函数严格对齐（参数名称、默认值、位置/关键字
参数种类一致），不再提供额外的开关：与 ``torch.func`` 同名的导函数结果默认保留计算图，
可直接嵌套求导，入选参数不必自带 ``requires_grad``，未连通的输入/输出按零块处理。

.. function:: adnn.func.grad(func, argnums=0, has_aux=False)

   返回 ``func`` 的导函数，``func`` 输出必须是标量张量。

   :param func: 可微函数，输出为 0 维张量
   :param argnums: 求导参数位置，int 或 tuple[int, ...]，默认 0
   :param has_aux: 为 True 时 ``func`` 返回 ``(value, aux)``，导函数返回 ``(梯度, aux)``
   :return: 导函数（接受与 ``func`` 相同的参数）

   与 ``torch.func.grad`` 一致：入选参数不必自带 ``requires_grad``，内部使用可微副本；
   输出与某个入选参数不连通、或输出本身不可微时，该位置返回同形状零张量。

.. function:: adnn.func.grad_and_value(func, argnums=0, has_aux=False)

   返回 ``func`` 的导函数，同时返回前向输出值。

   :return: 导函数，返回 ``(梯度, value)``；``has_aux=True`` 时返回
            ``(梯度, value, aux)``

   与 ``func.grad`` 相同，不连通或不可微的位置按零张量返回。

.. function:: adnn.func.jvp(func, primals, tangents, *, strict=False, has_aux=False)

   计算雅可比矩阵与给定向量的乘积（前向模式自动微分）。

   计算过程由算子节点的直接前向规则驱动：PRIMAL 阶段建立计算图并登记规则，
   TANGENT 阶段按拓扑序遍历一次，用规则计算每个节点的 tangent；缺少规则的节点
   （内置算子均已覆盖）会直接报错。原地算子按时间顺序作为步骤施加到 tangent 上。

   :param func: 可微函数，输入为一个或多个张量，输出可为单个张量或张量元组
   :param primals: 求值点，tuple（单输入也须包成 1-tuple）
   :param tangents: 与 primals 逐项对应且形状相同的切向量 tuple
   :param strict: 关键字参数。输出与输入无关时 True 抛错、False 按 0 处理，默认 False
   :param has_aux: 关键字参数。为 True 时 ``func`` 返回 ``(output, aux)``
   :return: ``(output, jvp_result)``；``has_aux=True`` 时追加 aux
   :rtype: tuple

.. function:: adnn.func.vjp(func, *primals, has_aux=False)

   计算向量与雅可比矩阵的乘积（反向模式自动微分），前向只求值一次。

   :param primals: 求值点输入，按 ``func`` 的位置参数顺序给出
   :param has_aux: 为 True 时 ``func`` 返回 ``(output, aux)``
   :return: ``(输出值, vjp_fn)`` 或 ``(输出值, vjp_fn, aux)``。``vjp_fn`` 的调用方式为
            ``vjp_fn(cotangents, retain_graph=True, create_graph=None)``，恒返回 tuple
            （单 primal 也返回 1-tuple）；``create_graph=None`` 时取当前梯度模式。
            ``retain_graph`` 仅为接口对齐而接受（本实现的图不主动释放）。

.. function:: adnn.func.linearize(func, *primals)

   在 ``primals`` 处线性化纯函数 ``func``：前向只求值一次并记录 primal 图，返回
   ``(primal_out, linear_fn)``；``linear_fn(*tangents)`` 复用同一张图计算 J(x)·v。
   ``linear_fn`` 对 tangent 是线性映射，对 tangents 再求二阶导返回零张量（与
   ``torch.func`` 一致）；但当 ``primals`` 本身 ``requires_grad=True`` 时，其输出仍
   与 primals 相连（可得到 H(x)·v），这一点与 ``torch.func.linearize`` 不同。

   :param func: 待线性化的纯函数（无随机性/副作用），前向只执行一次
   :param primals: 求值点输入，至少一个；``torch.func`` 允许零输入，此处抛 ``RuntimeError``
   :return: 返回 ``(primal_out, linear_fn)``；tangent 元素可为 ``None``（零方向，
            为 adnn 扩展，``torch.func`` 不支持）

.. function:: adnn.func.jacrev(func, argnums=0, *, has_aux=False, chunk_size=None)

   通过反向模式计算 Jacobian 矩阵，实现为 vmap(vjp)，前向只执行一次。

   :param argnums: 求导参数位置，int 或 tuple[int, ...]，默认 0；多位置时返回元组
   :param has_aux: 关键字参数。为 True 时返回 ``(jacobian, aux)``
   :param chunk_size: 关键字参数。每次处理的输出基向量个数，None 表示一次处理全部

.. function:: adnn.func.jacfwd(func, argnums=0, has_aux=False, *, randomness='error')

   返回计算 Jacobian 矩阵的函数（前向模式），基于 ``adnn.func.jvp``：primal 图只
   记录一次，每个输入基向量复用该图重新传播 one-hot tangent。

   :param argnums: 输入位置，int、tuple[int, ...] 或 None（None 表示全部参数），默认 0
   :param has_aux: 为 True 时返回 ``(jacobian, aux)``
   :param randomness: 关键字参数，取值 ``'error'`` / ``'different'`` / ``'same'``，
                      非法值在调用导函数时抛 ``RuntimeError``（与 ``torch.func`` 一致）；
                      当前不做随机性重参数化。与 ``torch.func`` 一致，不支持 ``chunk_size``

.. function:: adnn.func.hessian(func, argnums=0)

   计算标量值函数的 Hessian 矩阵，实现为 jacrev(grad(func))（反向叠反向）。

   :param func: 标量值函数，输出必须是 0 维张量
   :param argnums: 求导参数位置，int 或 tuple[int, ...]，默认 0；多位置时返回各位置
                   的对角 Hessian 块组成的元组

.. function:: adnn.func.vmap(func, in_dims=0, out_dims=0, randomness='error', *, chunk_size=None)

   向量化映射：沿指定批次维度循环调用 ``func`` 并堆叠结果（接口与 ``torch.func.vmap``
   对齐）。

   :param in_dims: 输入批次维度，int 或与输入个数等长的 tuple（元素可为 None，表示
                   该输入不批处理）；顶层 None 非法（与 ``torch.func`` 一致）
   :param out_dims: 输出批次维度，语义同 ``in_dims``；给 tuple 时长度必须与输出个数
                   一致，元素不能为 None
   :param randomness: 取值 ``'error'`` / ``'different'`` / ``'same'``；非法值在创建
                      包裹函数时抛 ``RuntimeError``（与 ``torch.func`` 一致）
   :param chunk_size: 关键字参数。每批参与执行与堆叠的样本数，None 表示一次处理全部；
                      分块可限制中间样本的峰值内存。非法值抛 ``ValueError``

   批量维长度为 0 时抛 ``ValueError``（loop 式实现无法在不执行 ``func`` 的情况下
   推断输出形状）；``out_dims`` 越界时抛 ``ValueError``。

.. function:: adnn.func.functional_call(module, parameter_and_buffer_dicts, args=None, kwargs=None, *, tie_weights=True, strict=False)

   以自定义参数与缓冲区调用 ``module.forward``：按名称临时替换后调用，并在
   ``finally`` 中无条件恢复，不修改 module 自身状态。

   :param module: 带有 ``forward`` 的对象（通常是 ``adnn.nn.Module``）
   :param parameter_and_buffer_dicts: ``{名称: 张量}``，或由若干键互不重叠的字典组成的
                                      序列；名称遵循 state_dict 约定（如 ``l1.weight``）。
                                      为 ``None`` 时使用模块自身状态；为兼容旧用法，也接受
                                      按 ``named_parameters()`` 顺序排列的张量（或张量序列）
   :param args: ``forward`` 的位置参数；None 表示无参数。非 tuple 入参（单个张量、
                list 等）整体作为一个位置参数传入，与 ``torch.func`` 一致
   :param kwargs: ``forward`` 的关键字参数
   :param tie_weights: 关键字参数。为 True 时保留原有的权重绑定语义（绑定组任一名
                       已提供即视为满足 strict）；同一绑定组给出不同对象时抛
                       ``ValueError``，且该检查先于 missing/unexpected 检查
   :param strict: 关键字参数。为 True 时名称必须与模块参数/缓冲区完全一致，
                  缺失或多出都抛 ``RuntimeError``
   :return: ``module.forward(*args, **kwargs)`` 的返回值

.. function:: adnn.func.stack_module_state(models)

   把多个同构 Module 的参数与缓冲区沿新维度 0 堆叠，返回 ``(params, buffers)``
   两个 ``{名称: 堆叠张量}`` 字典，可直接配合 ``functional_call`` + ``vmap``
   做模型集成（ensemble）。与 ``torch`` 一致，绑定（同一对象）的多个名字只保留
   首次出现的名字，其余别名可由 ``functional_call`` 的 ``tie_weights`` 补齐。

   :param models: Module 序列或 ModuleList，至少一个；须同类、同 training/eval 模式、
                  参数/缓冲区名称一致，且同名张量的 ``requires_grad`` 一致，
                  否则抛 ``RuntimeError``

.. note::

   ``adnn.func.jvp(func, primals, tangents)`` 与
   ``adnn.autograd.functional.jvp(func, inputs, v)`` 是两套并列接口：前者为
   torch.func 风格的柯里化原语（支持多输入多输出、直接规则），后者为
   autograd.functional 风格的单次调用接口。两者结果一致，按使用习惯选择即可。

求导功能函数
~~~~~~~~~~~~

.. function:: adnn.autograd.functional.jacobian(func, inputs, create_graph=False, strict=True)

   计算函数的雅可比矩阵。

   该函数计算给定函数在输入点处的雅可比矩阵，支持单个或多个输入、
   单个或多个输出的情况，并与PyTorch的jacobian函数行为保持兼容。

   :param func: 要计算雅可比矩阵的函数
   :type func: callable
   :param inputs: 函数的输入张量或张量列表/元组
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param create_graph: 是否在梯度计算过程中创建计算图
   :type create_graph: bool, optional
   :param strict: 是否严格遵循PyTorch的行为规范
   :type strict: bool, optional
   :return: 对应于输入/输出类型的雅可比矩阵表示
   :rtype: adnn.TN or list/tuple of adnn.TN

.. function:: adnn.autograd.functional.hessian(func, inputs, create_graph=False, strict=True)

   计算函数的 Hessian 矩阵。

   该函数计算给定函数在输入点处的 Hessian 矩阵，即梯度的雅可比矩阵。
   它支持单个或多个输入的情况，并与PyTorch的hessian函数行为保持兼容。

   :param func: 要计算 Hessian 矩阵的标量值函数
   :type func: callable
   :param inputs: 函数的输入张量或张量列表/元组
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param create_graph: 是否在梯度计算过程中创建计算图
   :type create_graph: bool, optional
   :param strict: 如果为True，当检测到输出与输入无关时会引发错误
   :type strict: bool, optional
   :return: 对应于输入类型的 Hessian 矩阵表示
   :rtype: adnn.TN or list/tuple of adnn.TN

.. function:: adnn.autograd.functional.jvp(func, inputs, v=None, create_graph=False, strict=False)

   计算 Jacobian 向量乘积（Jacobian-Vector Product）。

   :param func: 要计算 JVP 的函数
   :type func: callable
   :param inputs: 函数的输入张量或张量列表/元组
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param v: 与 Jacobian 矩阵相乘的向量
   :type v: adnn.TN or list/tuple of adnn.TN, optional
   :param create_graph: 是否在梯度计算过程中创建计算图，用于高阶导数计算
   :type create_graph: bool, optional
   :param strict: 是否对未使用的输入引发错误
   :type strict: bool, optional
   :return: 函数输出和 JVP 值
   :rtype: tuple of (adnn.TN, adnn.TN or list/tuple of adnn.TN)

.. function:: adnn.autograd.functional.vjp(func, inputs, v=None, create_graph=False, strict=False)

   计算向量 Jacobian 乘积（Vector-Jacobian Product）。

   :param func: 要计算 VJP 的函数
   :type func: callable
   :param inputs: 函数的输入张量或张量列表/元组
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param v: 与 Jacobian 矩阵相乘的向量
   :type v: adnn.TN or list/tuple of adnn.TN, optional
   :param create_graph: 是否在梯度计算过程中创建计算图，用于高阶导数计算
   :type create_graph: bool, optional
   :param strict: 是否对未使用的输入引发错误
   :type strict: bool, optional
   :return: 函数输出和 VJP 值
   :rtype: tuple of (adnn.TN, adnn.TN or list/tuple of adnn.TN)

.. function:: adnn.autograd.functional.hvp(func, inputs, v, create_graph=False, strict=False)

   计算 Hessian 向量乘积（Hessian-Vector Product）。

   :param func: 要计算 HVP 的标量值函数
   :type func: callable
   :param inputs: 函数的输入张量或张量列表/元组
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param v: 与 Hessian 矩阵相乘的向量
   :type v: adnn.TN or list/tuple of adnn.TN
   :param create_graph: 是否在梯度计算过程中创建计算图，用于高阶导数计算
   :type create_graph: bool, optional
   :param strict: 是否对未使用的输入引发错误
   :type strict: bool, optional
   :return: 函数输出和 HVP 值
   :rtype: tuple of (adnn.TN, adnn.TN or list/tuple of adnn.TN)

.. function:: adnn.autograd.functional.vhp(func, inputs, v, create_graph=False, strict=False)

   计算向量 Hessian 乘积（Vector-Hessian Product）。

   :param func: 要计算 VHP 的标量值函数
   :type func: callable
   :param inputs: 函数的输入张量或张量列表/元组
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param v: 与 Hessian 矩阵相乘的向量
   :type v: adnn.TN or list/tuple of adnn.TN
   :param create_graph: 是否在梯度计算过程中创建计算图，用于高阶导数计算
   :type create_graph: bool, optional
   :param strict: 是否对未使用的输入引发错误
   :type strict: bool, optional
   :return: 函数输出和 VHP 值
   :rtype: tuple of (adnn.TN, adnn.TN or list/tuple of adnn.TN)

.. function:: adnn.autograd.functional.derivative(func, create_graph=False)

   计算函数的导数函数。

   该函数返回一个新函数，该新函数在调用时会计算原始函数func在输入点处的导数。
   支持func的输入为单个或多个张量，返回为单个或多个张量或标量。
   内部基于jacobian函数实现导数计算。

   :param func: 要求导的函数
   :type func: callable
   :param create_graph: 是否在梯度计算中创建计算图，默认为False
   :type create_graph: bool, optional
   :return: 导函数，该函数接受与原函数相同的输入
   :rtype: callable

上下文管理器
------------

.. function:: adnn.no_grad()

   上下文管理器，用于禁用梯度计算。在这个上下文中的操作不会被记录在计算图中。

.. function:: adnn.enable_grad()

   上下文管理器，用于启用梯度计算。

.. function:: adnn.set_grad_enabled(mode)

   上下文管理器，根据 mode 参数启用或禁用梯度计算。

   :param mode: 启用梯度计算为 True，禁用为 False
   :type mode: bool

线性代数模块
------------

``adnn.linalg`` 模块提供了各种线性代数运算，包括矩阵乘法、分解、求解等。

矩阵运算
~~~~~~~~

.. function:: adnn.linalg.matmul(a, b, *, out=None)

   计算两个张量的矩阵乘积。

   :param a: 第一个输入张量
   :type a: adnn.TN
   :param b: 第二个输入张量
   :type b: adnn.TN
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: 矩阵乘积结果
   :rtype: adnn.TN

.. function:: adnn.linalg.cross(a, b, dim=-1, out=None)

   计算两个张量的叉积（向量积）。

   :param a: 第一个输入张量
   :type a: adnn.TN
   :param b: 第二个输入张量
   :type b: adnn.TN
   :param dim: 计算叉积的维度，默认为-1
   :type dim: int, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: 叉积结果
   :rtype: adnn.TN

范数计算
~~~~~~~~

.. function:: adnn.linalg.norm(A, ord=None, dim=None, keepdim=False, out=None, dtype=None)

   计算张量或矩阵的范数。

   :param A: 输入张量
   :type A: adnn.TN
   :param ord: 范数的阶，默认为Frobenius范数
   :type ord: int or float or str, optional
   :param dim: 计算范数的维度，默认为None（计算所有元素的范数）
   :type dim: int or tuple, optional
   :param keepdim: 是否保留输出的维度
   :type keepdim: bool, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。输入需要梯度时仍可使用（与 torch 一致），此时 out 通过原地拷贝接入计算图（CopyBackwards）；out 自身 requires_grad=True 时会报错。
   :type out: adnn.TN, optional
   :param dtype: 输出张量的数据类型
   :type dtype: adnn.dtype, optional
   :return: 范数值
   :rtype: adnn.TN

.. function:: adnn.linalg.vector_norm(x, p=None, dim=None, keepdim=False, out=None, dtype=None)

   计算向量范数。

   :param x: 输入张量
   :type x: adnn.TN
   :param p: 范数的阶，None 表示 2-范数（默认），支持 0、1、2、-1、-2、inf、-inf；不支持 'fro' 与 'nuc'（抛出 ValueError）
   :type p: int or float or str, optional
   :param dim: 计算范数的维度
   :type dim: int or tuple, optional
   :param keepdim: 是否保留输出的维度
   :type keepdim: bool, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。输入需要梯度时仍可使用（与 torch 一致），此时 out 通过原地拷贝接入计算图（CopyBackwards）；out 自身 requires_grad=True 时会报错。
   :type out: adnn.TN, optional
   :param dtype: 输出张量的数据类型
   :type dtype: adnn.dtype, optional
   :return: 范数值
   :rtype: adnn.TN

.. function:: adnn.linalg.matrix_norm(A, p=None, dim=None, keepdim=False, out=None, dtype=None)

   计算矩阵范数。

   :param A: 输入张量
   :type A: adnn.TN
   :param p: 范数的阶，None 表示 Frobenius 范数（默认），支持 1、2、-1、-2、inf、-inf、'fro'、'nuc'；不支持 0（抛出 ValueError）
   :type p: str or int or float, optional
   :param dim: 计算范数的维度，必须是长度为 2 的元组或 None（传入 int 会抛出 ValueError）
   :type dim: tuple, optional
   :param keepdim: 是否保留输出的维度
   :type keepdim: bool, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。输入需要梯度时仍可使用（与 torch 一致），此时 out 通过原地拷贝接入计算图（CopyBackwards）；out 自身 requires_grad=True 时会报错。
   :type out: adnn.TN, optional
   :param dtype: 输出张量的数据类型
   :type dtype: adnn.dtype, optional
   :return: 矩阵范数值
   :rtype: adnn.TN

.. function:: adnn.linalg.cond(A, p=None, *, out=None)

   计算矩阵的条件数。

   :param A: 输入矩阵
   :type A: adnn.TN
   :param p: 范数类型，默认为None（2-范数条件数）
   :type p: int or float or str, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。输入需要梯度时仍可使用（与 torch 一致），此时 out 通过原地拷贝接入计算图（CopyBackwards）；out 自身 requires_grad=True 时会报错。
   :type out: adnn.TN, optional
   :return: 条件数
   :rtype: adnn.TN

.. function:: adnn.linalg.svdvals(A)

   计算矩阵的奇异值。

   :param A: 输入矩阵
   :type A: adnn.TN
   :return: 奇异值
   :rtype: adnn.TN

矩阵分解
~~~~~~~~

.. function:: adnn.linalg.det(A)

   计算矩阵的行列式。

   :param A: 输入矩阵
   :type A: adnn.TN
   :return: 行列式值
   :rtype: adnn.TN

.. function:: adnn.linalg.inv(A)

   计算方阵的逆矩阵。

   :param A: 输入方阵
   :type A: adnn.TN
   :return: 逆矩阵
   :rtype: adnn.TN

.. function:: adnn.linalg.skew(A)

   计算矩阵的斜对称部分。

   :param A: 输入矩阵
   :type A: adnn.TN
   :return: 斜对称矩阵
   :rtype: adnn.TN

.. function:: adnn.linalg.svd(A, full_matrices=True, out=None)

   计算矩阵的奇异值分解（SVD）。

   :param A: 输入矩阵
   :type A: adnn.TN
   :param full_matrices: 是否返回完整的U和Vh矩阵
   :type full_matrices: bool, optional
   :param out: 可选的输出张量元组，元素个数与返回值一致（顺序为 (U, S, Vh)）；每个元素必须是 ``adnn.TN`` 且形状、dtype、device 与对应结果一致；传入时结果写入这些张量并原样返回该元组。任一输入或 out 元素需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: tuple of adnn.TN, optional
   :return: (U, S, Vh)元组
   :rtype: tuple

.. function:: adnn.linalg.pinv(A, atol=None, rtol=None, hermitian=False, out=None)

   计算矩阵的Moore-Penrose伪逆。

   :param A: 输入矩阵，形状为 (\*, m, n)，\* 表示任意数量批处理维度
   :type A: adnn.TN
   :param atol: 绝对阈值，用于判定奇异值是否为零；为 None 时取 ``最大奇异值 × rtol``
   :type atol: float, optional
   :param rtol: 相对阈值，用于判定奇异值是否为零；为 None 时取 ``min(m, n) × eps``
   :type rtol: float, optional
   :param hermitian: 是否假设输入为厄米特矩阵或实对称矩阵，默认为 False；为与 torch 签名兼容而保留，当前实现不做特殊处理
   :type hermitian: bool, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: 伪逆矩阵，形状为 (\*, n, m)
   :rtype: adnn.TN

特征值分解
~~~~~~~~~~~~

.. function:: adnn.linalg.eig(A, out=None)

   计算方阵的特征值和特征向量。

   :param A: 输入方阵
   :type A: adnn.TN
   :param out: 可选的输出张量元组，元素个数与返回值一致（顺序为 (eigenvalues, eigenvectors)）；每个元素必须是 ``adnn.TN`` 且形状、dtype、device 与对应结果一致；传入时结果写入这些张量并原样返回该元组。任一输入或 out 元素需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: tuple of adnn.TN, optional
   :return: (特征值, 特征向量)元组
   :rtype: tuple

.. function:: adnn.linalg.eigh(A, UPLO='L', out=None)

   计算厄米特矩阵（或实对称矩阵）的特征值和特征向量。

   :param A: 输入厄米特矩阵
   :type A: adnn.TN
   :param UPLO: 指定使用上三角('U')还是下三角('L')部分
   :type UPLO: str, optional
   :param out: 可选的输出张量元组，元素个数与返回值一致（顺序为 (eigenvalues, eigenvectors)）；每个元素必须是 ``adnn.TN`` 且形状、dtype、device 与对应结果一致；传入时结果写入这些张量并原样返回该元组。任一输入或 out 元素需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: tuple of adnn.TN, optional
   :return: (特征值, 特征向量)元组
   :rtype: tuple

线性方程组求解
~~~~~~~~~~~~~~~~

.. function:: adnn.linalg.lstsq(A, B, *, rcond=None, out=None)

   计算最小二乘解。

   :param A: 系数矩阵，形状为 (\*, m, n)
   :type A: adnn.TN
   :param B: 观测值向量或矩阵，形状为 (\*, m) 或 (\*, m, k)
   :type B: adnn.TN
   :param rcond: 相对条件数阈值，用于奇异值截断（仅关键字参数）；为 None 时取 ``max(m, n) × eps``
   :type rcond: float, optional
   :param out: 可选的输出张量元组，元素个数与返回值一致（顺序为 (solution, residuals, rank, singular_values)）；每个元素必须是 ``adnn.TN`` 且形状、dtype、device 与对应结果一致；传入时结果写入这些张量并原样返回该元组。任一输入或 out 元素需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: tuple of adnn.TN, optional
   :return: (最小二乘解, 残差平方和, 秩, 奇异值) 元组
   :rtype: tuple

.. function:: adnn.linalg.lu(A, pivot=True, out=None)

   计算矩阵的LU分解。

   :param A: 输入矩阵
   :type A: adnn.TN
   :param pivot: 是否进行主元选取
   :type pivot: bool, optional
   :param out: 可选的输出张量元组，元素个数与返回值一致（顺序为 (P, L, U)）；每个元素必须是 ``adnn.TN`` 且形状、dtype、device 与对应结果一致；传入时结果写入这些张量并原样返回该元组。任一输入或 out 元素需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: tuple of adnn.TN, optional
   :return: (P, L, U)元组
   :rtype: tuple

.. function:: adnn.linalg.solve(A, b, out=None)

   求解线性方程组 Ax = b。

   :param A: 系数矩阵
   :type A: adnn.TN
   :param b: 右侧向量或矩阵
   :type b: adnn.TN
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: 解向量或矩阵
   :rtype: adnn.TN

.. function:: adnn.linalg.qr(A, mode='reduced', out=None)

   计算矩阵的QR分解。

   :param A: 输入矩阵
   :type A: adnn.TN
   :param mode: 分解模式，'reduced'或'complete'
   :type mode: str, optional
   :param out: 可选的输出张量元组，元素个数与返回值一致（顺序为 (Q, R)）；每个元素必须是 ``adnn.TN`` 且形状、dtype、device 与对应结果一致；传入时结果写入这些张量并原样返回该元组。任一输入或 out 元素需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: tuple of adnn.TN, optional
   :return: (Q, R)元组
   :rtype: tuple

.. function:: adnn.linalg.cholesky(A, upper=False, out=None)

   计算正定矩阵的Cholesky分解。

   :param A: 输入正定矩阵
   :type A: adnn.TN
   :param upper: 是否返回上三角矩阵，默认为False（下三角）
   :type upper: bool, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: Cholesky因子
   :rtype: adnn.TN

神经网络模块
------------

基础类
~~~~~~

.. class:: adnn.nn.Module()

   神经网络模块的基础类。

   .. method:: __init__()

      初始化模块。

   .. method:: forward(*args, **kwargs)

      定义前向传播。

      :param args: 输入参数
      :param kwargs: 关键字参数
      :return: 前向传播的输出

   .. method:: parameters()

      获取所有可训练参数。

      :return: 参数列表
      :rtype: list of adnn.TN

.. class:: adnn.nn.Parameter(data=None, requires_grad=True)

   可训练参数类，用于存储模型参数。

   :param data: 参数数据
   :type data: array_like, optional
   :param requires_grad: 是否跟踪梯度
   :type requires_grad: bool, optional

容器模块
~~~~~~~~

.. class:: adnn.nn.Sequential(*modules)

   按顺序应用多个模块的容器。

   :param modules: 模块列表
   :type modules: list of adnn.Module

.. class:: adnn.nn.ModuleList(modules=None)

   用于存储模块列表的容器类。

   该容器允许以列表形式存储多个模块，并提供便捷的访问和迭代方法。所有子模块都会被正确注册，以便在参数列表中出现。

   :param modules: 用于初始化的模块列表
   :type modules: list of adnn.Module, 可选

.. class:: adnn.nn.ModuleDict(modules=None)

   用于存储模块字典的容器类。

   该容器允许使用字符串键存储模块，并提供类似字典的访问方法。所有子模块都会被正确注册。

   :param modules: 用于初始化的模块字典
   :type modules: dict of {str: adnn.Module}, 可选

.. class:: adnn.nn.ParameterList(parameters=None)

   用于存储参数列表的容器类。

   该容器允许以列表形式存储多个参数。所有参数都会被正确注册。

   :param parameters: 用于初始化的参数列表
   :type parameters: list of adnn.Parameter, 可选

.. class:: adnn.nn.ParameterDict(parameters=None)

   用于存储参数字典的容器类。

   该容器允许使用字符串键存储参数，并提供类似字典的访问方法。所有参数都会被正确注册。

   :param parameters: 用于初始化的参数字典
   :type parameters: dict of {str: adnn.Parameter}, 可选

线性层
~~~~~~

.. class:: adnn.nn.Linear(in_features, out_features, bias=True)

   全连接线性层。

   :param in_features: 输入特征数量
   :type in_features: int
   :param out_features: 输出特征数量
   :type out_features: int
   :param bias: 是否包含偏置项
   :type bias: bool, optional

卷积层
~~~~~~

.. class:: adnn.nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros')

   一维卷积层。

   对一维输入应用卷积运算，提取特征并生成新的特征图。

   :param in_channels: 输入的通道数
   :type in_channels: int
   :param out_channels: 输出的通道数
   :type out_channels: int
   :param kernel_size: 卷积核大小
   :type kernel_size: int 或 tuple
   :param stride: 步长
   :type stride: int 或 tuple, 可选
   :param padding: 输入四周的零填充
   :type padding: int 或 tuple, 可选
   :param dilation: 核元素之间的间隔
   :type dilation: int 或 tuple, 可选
   :param groups: 输入通道与输出通道之间的分组
   :type groups: int, 可选
   :param bias: 是否使用偏置项
   :type bias: bool, 可选
   :param padding_mode: 填充模式
   :type padding_mode: str, 可选

.. class:: adnn.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros')

   二维卷积层。

   对二维输入应用卷积运算，提取图像特征并生成新的特征图。

   :param in_channels: 输入的通道数
   :type in_channels: int
   :param out_channels: 输出的通道数
   :type out_channels: int
   :param kernel_size: 卷积核大小
   :type kernel_size: int 或 tuple
   :param stride: 步长
   :type stride: int 或 tuple, 可选
   :param padding: 输入四周的零填充
   :type padding: int 或 tuple, 可选
   :param dilation: 核元素之间的间隔
   :type dilation: int 或 tuple, 可选
   :param groups: 输入通道与输出通道之间的分组
   :type groups: int, 可选
   :param bias: 是否使用偏置项
   :type bias: bool, 可选
   :param padding_mode: 填充模式
   :type padding_mode: str, 可选

.. class:: adnn.nn.Conv3d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros')

   三维卷积层。

   对三维输入应用卷积运算，常用于视频、体积数据等的特征提取。

   :param in_channels: 输入的通道数
   :type in_channels: int
   :param out_channels: 输出的通道数
   :type out_channels: int
   :param kernel_size: 卷积核大小
   :type kernel_size: int 或 tuple
   :param stride: 步长
   :type stride: int 或 tuple, 可选
   :param padding: 输入四周的零填充
   :type padding: int 或 tuple, 可选
   :param dilation: 核元素之间的间隔
   :type dilation: int 或 tuple, 可选
   :param padding_mode: 填充模式
   :type padding_mode: str, 可选

池化层
~~~~~~

.. class:: adnn.nn.MaxPool1d(kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False)

   一维最大池化层。

   对一维输入应用最大池化，用于提取序列数据的关键特征并减少数据维度。

   :param kernel_size: 池化窗口大小
   :type kernel_size: int 或 tuple
   :param stride: 池化窗口移动步长
   :type stride: int 或 tuple, 可选
   :param padding: 输入四周的零填充
   :type padding: int 或 tuple, 可选
   :param dilation: 池化窗口元素之间的间隔
   :type dilation: int 或 tuple, 可选
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, 可选
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, 可选

.. class:: adnn.nn.MaxPool2d(kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False)

   二维最大池化层。

   对二维输入应用最大池化，常用于图像数据的特征提取和维度减少。

   :param kernel_size: 池化窗口大小
   :type kernel_size: int 或 tuple
   :param stride: 池化窗口移动步长
   :type stride: int 或 tuple, 可选
   :param padding: 输入四周的零填充
   :type padding: int 或 tuple, 可选
   :param dilation: 池化窗口元素之间的间隔
   :type dilation: int 或 tuple, 可选
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, 可选
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, 可选

.. class:: adnn.nn.MaxPool3d(kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False)

   三维最大池化层。

   对三维输入应用最大池化，常用于视频、体积数据等的特征提取。

   :param kernel_size: 池化窗口大小
   :type kernel_size: int 或 tuple
   :param stride: 池化窗口移动步长
   :type stride: int 或 tuple, 可选
   :param padding: 输入四周的零填充
   :type padding: int 或 tuple, 可选
   :param dilation: 池化窗口元素之间的间隔
   :type dilation: int 或 tuple, 可选
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, 可选
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, 可选

.. class:: adnn.nn.AvgPool1d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

   一维平均池化层。

   对一维输入应用平均池化，用于平滑序列数据特征并减少数据维度。

   :param kernel_size: 池化窗口大小
   :type kernel_size: int 或 tuple
   :param stride: 池化窗口移动步长
   :type stride: int 或 tuple, 可选
   :param padding: 输入四周的零填充
   :type padding: int 或 tuple, 可选
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, 可选
   :param count_include_pad: 计算平均值时是否包含零填充
   :type count_include_pad: bool, 可选
   :param divisor_override: 如果指定，将使用该值作为分母
   :type divisor_override: int, 可选

.. class:: adnn.nn.AvgPool2d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

   二维平均池化层。

   对二维输入应用平均池化，常用于图像数据的特征平滑和维度减少。

   :param kernel_size: 池化窗口大小
   :type kernel_size: int 或 tuple
   :param stride: 池化窗口移动步长
   :type stride: int 或 tuple, 可选
   :param padding: 输入四周的零填充
   :type padding: int 或 tuple, 可选
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, 可选
   :param count_include_pad: 计算平均值时是否包含零填充
   :type count_include_pad: bool, 可选
   :param divisor_override: 如果指定，将使用该值作为分母
   :type divisor_override: int, 可选

.. class:: adnn.nn.AvgPool3d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

   三维平均池化层。

   对三维输入应用平均池化，常用于视频、体积数据等的特征平滑和维度减少。

   :param kernel_size: 池化窗口大小
   :type kernel_size: int 或 tuple
   :param stride: 池化窗口移动步长
   :type stride: int 或 tuple, 可选
   :param padding: 输入四周的零填充
   :type padding: int 或 tuple, 可选
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, 可选
   :param count_include_pad: 计算平均值时是否包含零填充
   :type count_include_pad: bool, 可选
   :param divisor_override: 如果指定，将使用该值作为分母
   :type divisor_override: int, 可选

自适应池化层
~~~~~~~~~~~~

.. class:: adnn.nn.AdaptiveAvgPool1d(output_size)

   一维自适应平均池化层。

   根据指定的输出尺寸自动计算池化核大小和步长，确保输出尺寸始终为指定值。

   :param output_size: 输出序列长度，可以是整数或 None（表示保持原尺寸）
   :type output_size: int 或 tuple

.. class:: adnn.nn.AdaptiveAvgPool2d(output_size)

   二维自适应平均池化层。

   根据指定的输出尺寸自动计算池化核大小和步长，常用于将任意尺寸的特征图转换为固定尺寸。

   :param output_size: 输出尺寸，可以是整数或二元组 (H, W)，或 None（表示保持原尺寸）
   :type output_size: int 或 tuple

.. class:: adnn.nn.AdaptiveAvgPool3d(output_size)

   三维自适应平均池化层。

   根据指定的输出尺寸自动计算池化核大小和步长，常用于体积数据的特征提取。

   :param output_size: 输出尺寸，可以是整数或三元组 (D, H, W)，或 None（表示保持原尺寸）
   :type output_size: int 或 tuple

.. class:: adnn.nn.AdaptiveMaxPool1d(output_size, return_indices=False)

   一维自适应最大池化层。

   根据指定的输出尺寸自动计算池化核大小和步长，确保输出尺寸始终为指定值。

   :param output_size: 输出序列长度，可以是整数或 None（表示保持原尺寸）
   :type output_size: int 或 tuple
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, 可选

.. class:: adnn.nn.AdaptiveMaxPool2d(output_size, return_indices=False)

   二维自适应最大池化层。

   根据指定的输出尺寸自动计算池化核大小和步长，常用于将任意尺寸的特征图转换为固定尺寸。

   :param output_size: 输出尺寸，可以是整数或二元组 (H, W)，或 None（表示保持原尺寸）
   :type output_size: int 或 tuple
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, 可选

.. class:: adnn.nn.AdaptiveMaxPool3d(output_size, return_indices=False)

   三维自适应最大池化层。

   根据指定的输出尺寸自动计算池化核大小和步长，常用于体积数据的特征提取。

   :param output_size: 输出尺寸，可以是整数或三元组 (D, H, W)，或 None（表示保持原尺寸）
   :type output_size: int 或 tuple
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, 可选

归一化层
~~~~~~~~

.. class:: adnn.nn.BatchNorm1d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)

   一维批量归一化层。

   对二维或三维输入张量的通道维度进行归一化，使其具有零均值和单位方差，提升训练收敛性和模型泛化能力。

   :param num_features: 特征数量（通道维度）
   :type num_features: int
   :param eps: 避免除零的微小值
   :type eps: float, 可选
   :param momentum: 运行统计的动量
   :type momentum: float, 可选
   :param affine: 是否包含可学习的仿射参数
   :type affine: bool, 可选
   :param track_running_stats: 是否跟踪运行均值和方差
   :type track_running_stats: bool, 可选

.. class:: adnn.nn.BatchNorm2d(num_features, eps=1e-05, momentum=0.1)

   二维批量归一化层。

   :param num_features: 特征数量
   :type num_features: int
   :param eps: 避免除零的微小值
   :type eps: float, optional
   :param momentum: 运行统计的动量
   :type momentum: float, optional

.. class:: adnn.nn.BatchNorm3d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)

   三维批量归一化层。

   对五维输入张量 (N, C, D, H, W) 的通道维度进行归一化，使其具有零均值和单位方差，提升训练收敛性和模型泛化能力。

   :param num_features: 特征数量（通道维度）
   :type num_features: int
   :param eps: 避免除零的微小值
   :type eps: float, 可选
   :param momentum: 运行统计的动量
   :type momentum: float, 可选
   :param affine: 是否包含可学习的仿射参数
   :type affine: bool, 可选
   :param track_running_stats: 是否跟踪运行均值和方差
   :type track_running_stats: bool, 可选

.. class:: adnn.nn.LayerNorm(normalized_shape, eps=1e-05, affine=True, device=None, dtype=None)

   层归一化层，对指定维度进行归一化处理。

   与 torch.nn.LayerNorm 兼容，对输入张量的指定维度进行归一化，使其具有零均值和单位方差。

   :param normalized_shape: 整数或元组，指定需要归一化的维度
   :type normalized_shape: int 或 tuple
   :param eps: 为避免除零而添加到方差的小值
   :type eps: float, optional
   :param affine: 是否包含可学习的仿射参数（gamma 和 beta）
   :type affine: bool, optional
   :param device: 参数和缓冲区的设备
   :type device: optional
   :param dtype: 参数和缓冲区的数据类型
   :type dtype: optional

.. class:: adnn.nn.Flatten(start_dim=1, end_dim=-1)

   展平张量维度的层，移除从 start_dim 到 end_dim 的所有维度。

   通常用于卷积层之后、全连接层之前，将多维度的卷积结果展平为一维向量。

   :param start_dim: 开始展平的维度
   :type start_dim: int, 可选
   :param end_dim: 结束展平的维度
   :type end_dim: int, 可选

激活函数模块
~~~~~~~~~~~~

.. class:: adnn.nn.ReLU(inplace=False)

   ReLU 激活函数

   应用整流线性单元函数逐元素处理输入，ReLU(x) = max(0, x)

   :param inplace: 是否就地操作
   :type inplace: bool, 可选

.. class:: adnn.nn.LeakyReLU(negative_slope=0.01, inplace=False)

   Leaky ReLU 激活函数

   应用带泄漏的整流线性单元函数逐元素处理输入，LeakyReLU(x) = max(x, negative_slope * x)

   :param negative_slope: 负数区域的斜率
   :type negative_slope: float, 可选
   :param inplace: 是否就地操作
   :type inplace: bool, 可选

.. class:: adnn.nn.RReLU(lower=0.125, upper=0.3333333333333333, inplace=False)

   随机化 Leaky ReLU 激活函数

   应用随机化带泄漏的整流线性单元函数逐元素处理输入

   :param lower: 均匀分布的下限
   :type lower: float, 可选
   :param upper: 均匀分布的上限
   :type upper: float, 可选
   :param inplace: 是否就地操作
   :type inplace: bool, 可选

.. class:: adnn.nn.PReLU(num_parameters=1, init=0.25)

   参数化 ReLU 激活函数

   应用参数化的整流线性单元函数逐元素处理输入，a 是可学习的参数

   :param num_parameters: 可学习参数的数量
   :type num_parameters: int, 可选
   :param init: 参数的初始值
   :type init: float, 可选

.. class:: adnn.nn.Sigmoid()

   Sigmoid 激活函数

   应用 Sigmoid 函数逐元素处理输入，将值映射到 [0, 1] 区间

.. class:: adnn.nn.Tanh()

   Tanh 激活函数

   应用双曲正切函数逐元素处理输入，将值映射到 [-1, 1] 区间

.. class:: adnn.nn.Softmax(dim=None)

   Softmax 激活函数

   在指定维度上应用 Softmax 函数

   :param dim: 应用 softmax 的维度
   :type dim: int, 可选

.. class:: adnn.nn.LogSoftmax(dim=None)

   Log-Softmax 激活函数

   在指定维度上应用 Log-Softmax 函数

   :param dim: 应用 log-softmax 的维度
   :type dim: int, 可选

.. class:: adnn.nn.GELU()

   高斯误差线性单元激活函数

   应用高斯误差线性单元函数逐元素处理输入，GELU(x) = x * Φ(x)，其中 Φ 是标准正态分布的累积分布函数

.. class:: adnn.nn.Softplus(beta=1, threshold=20)

   Softplus 激活函数

   应用 Softplus 激活函数逐元素处理输入，Softplus(x) = (1 / beta) * log(1 + exp(beta * x))

   :param beta: 线性部分的斜率
   :type beta: float, 可选
   :param threshold: 数值稳定性的阈值
   :type threshold: float, 可选

Dropout 层
~~~~~~~~~~

.. class:: adnn.nn.Dropout(p=0.5)

   Dropout 层，用于防止过拟合。

   :param p: 丢弃概率
   :type p: float, optional

.. class:: adnn.nn.Dropout2d(p=0.5, inplace=False)

   2D dropout层，用于防止过拟合。

   在训练期间，以概率p随机将输入张量的整个通道置为0，并对剩余通道乘以1/(1-p)进行缩放。
   在评估期间，不执行任何操作。

   :param p: 丢弃概率
   :type p: float, optional
   :param inplace: 是否原地操作
   :type inplace: bool, optional

.. class:: adnn.nn.Dropout3d(p=0.5, inplace=False)

   3D dropout层，用于防止过拟合。

   在训练期间，以概率p随机将输入张量的整个通道置为0，并对剩余通道乘以1/(1-p)进行缩放。
   在评估期间，不执行任何操作。

   :param p: 丢弃概率
   :type p: float, optional
   :param inplace: 是否原地操作
   :type inplace: bool, optional

嵌入层
~~~~~~

.. class:: adnn.nn.Embedding(num_embeddings, embedding_dim, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False, dtype=None, device=None)

   嵌入层，将整数索引转换为密集向量。

   嵌入层是神经网络中处理分类特征和序列数据的基础组件。

   :param num_embeddings: 嵌入向量的数量，即词典大小
   :type num_embeddings: int
   :param embedding_dim: 每个嵌入向量的维度
   :type embedding_dim: int
   :param padding_idx: 如果指定，该索引的嵌入向量不参与梯度计算，且在训练过程中保持不变
   :type padding_idx: int, 可选
   :param max_norm: 如果指定，所有嵌入向量的范数超过max_norm时，将被重归一化到max_norm
   :type max_norm: float, 可选
   :param norm_type: 计算范数时使用的p值，默认为2（L2范数）
   :type norm_type: float, 可选
   :param scale_grad_by_freq: 如果为True，梯度将按mini-batch中每个词的频率进行缩放
   :type scale_grad_by_freq: bool, 可选
   :param sparse: 如果为True，权重的梯度将是稀疏张量
   :type sparse: bool, 可选
   :param dtype: 嵌入权重的数据类型
   :type dtype: np.dtype, 可选
   :param device: 嵌入权重的设备
   :type device: str|int|Device, 可选

损失函数模块
~~~~~~~~~~~~

.. class:: adnn.nn.L1Loss(size_average=None, reduce=None, reduction='mean')

   平均绝对误差损失，计算输入与目标值之间的绝对值误差。

   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.MSELoss(size_average=None, reduce=None, reduction='mean')

   均方误差损失，计算输入与目标值之间的平方误差。

   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.NLLLoss(weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean')

   负对数似然损失，用于分类任务中的概率预测。

   :param weight: 每个类别的手动缩放权重
   :type weight: adnn.TN, optional
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param ignore_index: 指定要忽略的目标值
   :type ignore_index: int, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.CrossEntropyLoss(weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean')

   交叉熵损失，结合了 LogSoftmax 和 NLLLoss 于一个类中，常用于多分类任务。

   :param weight: 每个类别的手动缩放权重
   :type weight: adnn.TN, optional
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param ignore_index: 指定要忽略的目标值
   :type ignore_index: int, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.BCELoss(weight=None, reduction='mean')

   二元交叉熵损失，在概率输入上计算目标与输出之间的二元分类误差。
   log 结果下界截断到 -100（与 PyTorch 一致），截断区间的梯度为 0。

   :param weight: 每个批次元素的手动缩放权重
   :type weight: adnn.TN, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.BCEWithLogitsLoss(weight=None, size_average=None, reduce=None, reduction='mean')

   带logits的二元交叉熵损失，直接对输入logits计算二元交叉熵。

   :param weight: 每个批次元素的手动缩放权重
   :type weight: adnn.TN, optional
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.HuberLoss(delta=1.0, size_average=None, reduce=None, reduction='mean')

   Huber损失函数，当误差小于delta时使用平方误差，否则使用线性误差。

   :param delta: 损失函数从二次变为线性的阈值
   :type delta: float, optional
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.SmoothL1Loss(beta=1.0, size_average=None, reduce=None, reduction='mean')

   平滑L1损失，结合了L1损失和L2损失的优点，在小误差时使用二次损失，大误差时使用线性损失。

   :param beta: 控制从二次损失到线性损失的转换阈值
   :type beta: float, optional
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.KLDivLoss(reduction='mean', log_target=False)

   KL 散度损失（逐点形式）。
   ``reduction='batchmean'`` 按 batch 大小归一化，才对应数学意义上的 KL 散度。

   :param reduction: 指定输出的聚合方式（'none' | 'mean' | 'sum' | 'batchmean'）
   :type reduction: str, optional
   :param log_target: target 是否已处于对数空间
   :type log_target: bool, optional

.. class:: adnn.nn.PoissonNLLLoss(log_input=True, full=False, eps=1e-08, reduction='mean')

   泊松负对数似然损失，用于计数类回归任务。

   :param log_input: 输入是否处于对数空间
   :type log_input: bool, optional
   :param full: 是否累加 Stirling 近似项（完整 KL 形式）
   :type full: bool, optional
   :param eps: ``log_input=False`` 时为避免 log(0) 加入的数值保护项
   :type eps: float, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.GaussianNLLLoss(*, full=False, eps=1e-06, reduction='mean')

   高斯负对数似然损失，调用方式为 ``forward(input, target, var)``。

   :param full: 是否包含常数项 0.5 * log(2 * pi)
   :type full: bool, optional
   :param eps: 方差的下界
   :type eps: float, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

Transformer模块
~~~~~~~~~~~~~~~

.. class:: adnn.nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False, device=None, dtype=None)

   多头注意力机制，允许模型同时关注来自不同表示子空间的信息。

   :param embed_dim: 输入和输出向量的维度，必须能被num_heads整除
   :type embed_dim: int
   :param num_heads: 注意力头的数量
   :type num_heads: int
   :param dropout: 注意力权重的dropout概率
   :type dropout: float, 可选
   :param bias: 是否在投影层添加偏置
   :type bias: bool, 可选
   :param add_bias_kv: 是否在key和value序列末尾添加可学习的偏置
   :type add_bias_kv: bool, 可选
   :param add_zero_attn: 是否在注意力权重中添加一列零
   :type add_zero_attn: bool, 可选
   :param kdim: key向量的维度，默认为embed_dim
   :type kdim: int, 可选
   :param vdim: value向量的维度，默认为embed_dim
   :type vdim: int, 可选
   :param batch_first: 输入输出形状是否为(batch, seq, feature)而非(seq, batch, feature)
   :type batch_first: bool, 可选
   :param device: 张量设备
   :type device: 可选
   :param dtype: 张量数据类型
   :type dtype: 可选

.. class:: adnn.nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation='relu', layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)

   Transformer编码器的单层，由自注意力机制和前馈网络组成。

   :param d_model: 输入和输出特征的维度
   :type d_model: int
   :param nhead: 注意力头的数量
   :type nhead: int
   :param dim_feedforward: 前馈网络隐藏层的维度
   :type dim_feedforward: int, 可选
   :param dropout: dropout概率
   :type dropout: float, 可选
   :param activation: 激活函数类型，'relu'或'gelu'
   :type activation: str, 可选
   :param layer_norm_eps: 层归一化的epsilon值
   :type layer_norm_eps: float, 可选
   :param batch_first: 输入输出形状是否为(batch, seq, feature)
   :type batch_first: bool, 可选
   :param norm_first: 是否使用Pre-LN模式
   :type norm_first: bool, 可选
   :param bias: 是否在线性层添加偏置
   :type bias: bool, 可选
   :param device: 张量设备
   :type device: 可选
   :param dtype: 张量数据类型
   :type dtype: 可选

.. class:: adnn.nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation='relu', layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)

   Transformer解码器的单层，由自注意力、交叉注意力和前馈网络组成。

   :param d_model: 输入和输出特征的维度
   :type d_model: int
   :param nhead: 注意力头的数量
   :type nhead: int
   :param dim_feedforward: 前馈网络隐藏层的维度
   :type dim_feedforward: int, 可选
   :param dropout: dropout概率
   :type dropout: float, 可选
   :param activation: 激活函数类型，'relu'或'gelu'
   :type activation: str, 可选
   :param layer_norm_eps: 层归一化的epsilon值
   :type layer_norm_eps: float, 可选
   :param batch_first: 输入输出形状是否为(batch, seq, feature)
   :type batch_first: bool, 可选
   :param norm_first: 是否使用Pre-LN模式
   :type norm_first: bool, 可选
   :param bias: 是否在线性层添加偏置
   :type bias: bool, 可选
   :param device: 张量设备
   :type device: 可选
   :param dtype: 张量数据类型
   :type dtype: 可选

.. class:: adnn.nn.TransformerEncoder(encoder_layer, num_layers, norm=None, enable_nested_tensor=True, mask_check=True)

   由N个堆叠的TransformerEncoderLayer组成的Transformer编码器。

   :param encoder_layer: 单个编码器层实例，将被克隆
   :type encoder_layer: TransformerEncoderLayer
   :param num_layers: 编码器层的数量
   :type num_layers: int
   :param norm: 最后的层归一化，可选
   :type norm: Module, 可选
   :param enable_nested_tensor: 是否启用嵌套张量优化（仅接口兼容）
   :type enable_nested_tensor: bool, 可选
   :param mask_check: 是否进行掩码检查（仅接口兼容）
   :type mask_check: bool, 可选

.. class:: adnn.nn.TransformerDecoder(decoder_layer, num_layers, norm=None)

   由N个堆叠的TransformerDecoderLayer组成的Transformer解码器。

   :param decoder_layer: 单个解码器层实例，将被克隆
   :type decoder_layer: TransformerDecoderLayer
   :param num_layers: 解码器层的数量
   :type num_layers: int
   :param norm: 最后的层归一化，可选
   :type norm: Module, 可选

.. class:: adnn.nn.Transformer(d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048, dropout=0.1, activation='relu', custom_encoder=None, custom_decoder=None, layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)

   包含编码器和解码器的完整Transformer架构。

   :param d_model: 编码器/解码器输入的维度
   :type d_model: int, 可选
   :param nhead: 注意力头的数量
   :type nhead: int, 可选
   :param num_encoder_layers: 编码器层的数量
   :type num_encoder_layers: int, 可选
   :param num_decoder_layers: 解码器层的数量
   :type num_decoder_layers: int, 可选
   :param dim_feedforward: 前馈网络的维度
   :type dim_feedforward: int, 可选
   :param dropout: dropout值
   :type dropout: float, 可选
   :param activation: 激活函数，'relu'或'gelu'
   :type activation: str, 可选
   :param custom_encoder: 自定义编码器模块
   :type custom_encoder: Module, 可选
   :param custom_decoder: 自定义解码器模块
   :type custom_decoder: Module, 可选
   :param layer_norm_eps: 层归一化的epsilon值
   :type layer_norm_eps: float, 可选
   :param batch_first: 输入输出形状是否为(batch, seq, feature)
   :type batch_first: bool, 可选
   :param norm_first: 是否在注意力和前馈操作之前执行LayerNorm
   :type norm_first: bool, 可选
   :param bias: 线性层和LayerNorm层是否学习加性偏置
   :type bias: bool, 可选
   :param device: 张量设备
   :type device: 可选
   :param dtype: 张量数据类型
   :type dtype: 可选

函数式接口
~~~~~~~~~~

``adnn.nn.functional`` 模块提供了各种神经网络操作的函数式实现。

线性函数
````````

.. function:: adnn.nn.functional.linear(input, weight, bias=None)

   应用线性变换：y = xA^T + b

   :param input: 输入张量，形状为 (\*, in_features)
   :type input: adnn.TN
   :param weight: 权重张量，形状为 (out_features, in_features)
   :type weight: adnn.TN
   :param bias: 偏置张量，形状为 (out_features,). 默认值: None
   :type bias: adnn.TN, optional
   :return: 输出张量，形状为 (\*, out_features)
   :rtype: adnn.TN

激活函数
````````

.. function:: adnn.nn.functional.sigmoid(input)

   应用逐元素的 sigmoid 函数：sigmoid(x) = 1 / (1 + exp(-x))

   :param input: 输入张量
   :type input: adnn.TN
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.silu(input)

   应用 Sigmoid Linear Unit (SiLU) 激活函数：silu(x) = x * sigmoid(x)

   :param input: 输入张量
   :type input: adnn.TN
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.tanh(input)

   应用双曲正切激活函数：tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))

   :param input: 输入张量
   :type input: adnn.TN

Dropout函数
````````````

.. function:: adnn.nn.functional.dropout(input, p=0.5, training=True, inplace=False)

   在训练期间，以概率p随机将输入张量的元素置为0，并对剩余元素乘以1/(1-p)进行缩放。
   在评估期间，不执行任何操作。

   :param input: 输入张量
   :type input: adnn.TN
   :param p: 丢弃概率
   :type p: float, optional
   :param training: 是否在训练模式
   :type training: bool, optional
   :param inplace: 是否原地操作
   :type inplace: bool, optional
   :return: 应用dropout后的张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.dropout2d(input, p=0.5, training=True, inplace=False)

   在训练期间，以概率p随机将输入张量的整个通道置为0，并对剩余通道乘以1/(1-p)进行缩放。
   在评估期间，不执行任何操作。

   :param input: 输入张量，形状为 (N, C, H, W)
   :type input: adnn.TN
   :param p: 丢弃概率
   :type p: float, optional
   :param training: 是否在训练模式
   :type training: bool, optional
   :param inplace: 是否原地操作
   :type inplace: bool, optional
   :return: 应用dropout后的张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.dropout3d(input, p=0.5, training=True, inplace=False)

   在训练期间，以概率p随机将输入张量的整个通道置为0，并对剩余通道乘以1/(1-p)进行缩放。
   在评估期间，不执行任何操作。

   :param input: 输入张量，形状为 (N, C, D, H, W)
   :type input: adnn.TN
   :param p: 丢弃概率
   :type p: float, optional
   :param training: 是否在训练模式
   :type training: bool, optional
   :param inplace: 是否原地操作
   :type inplace: bool, optional
   :return: 应用dropout后的张量
   :rtype: adnn.TN

归一化函数
``````````

.. function:: adnn.nn.functional.batch_norm(input, running_mean=None, running_var=None, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5)

   对输入张量应用批量归一化。

   :param input: 输入张量，形状为 (N, C), (N, C, L), (N, C, H, W) 或 (N, C, D, H, W)
   :type input: adnn.TN
   :param running_mean: 运行时均值，形状为 (C,)
   :type running_mean: adnn.TN, optional
   :param running_var: 运行时方差，形状为 (C,)
   :type running_var: adnn.TN, optional
   :param weight: 可学习的缩放参数γ，形状为 (C,)
   :type weight: adnn.TN, optional
   :param bias: 可学习的偏移参数β，形状为 (C,)
   :type bias: adnn.TN, optional
   :param training: 是否为训练模式
   :type training: bool, optional
   :param momentum: 运行时统计量的动量
   :type momentum: float, optional
   :param eps: 数值稳定性的小常数
   :type eps: float, optional
   :return: 归一化后的张量，形状与输入相同
   :rtype: adnn.TN

.. function:: adnn.nn.functional.layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-05)

   对输入张量的指定维度应用层归一化。

   :param input: 输入张量
   :type input: adnn.TN
   :param normalized_shape: 整数或元组，指定要归一化的维度
   :type normalized_shape: int 或 tuple
   :param weight: 可选的权重张量（γ），用于仿射变换
   :type weight: adnn.TN, optional
   :param bias: 可选的偏置张量（β），用于仿射变换
   :type bias: adnn.TN, optional
   :param eps: 为避免除零而添加到方差的小值
   :type eps: float, optional
   :return: 归一化后的张量，形状与输入相同
   :rtype: adnn.TN

嵌入函数
````````

.. function:: adnn.nn.functional.embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)

   从嵌入矩阵中查找输入索引的嵌入向量。

   :param input: 包含索引的张量，形状为任意维度
   :type input: adnn.TN
   :param weight: 嵌入矩阵，形状为 (num_embeddings, embedding_dim)
   :type weight: adnn.TN
   :param padding_idx: 如果指定，该索引的嵌入向量不参与梯度计算，且在训练过程中保持不变
   :type padding_idx: int, optional
   :param max_norm: 如果指定，所有嵌入向量的范数超过max_norm时，将被重归一化到max_norm
   :type max_norm: float, optional
   :param norm_type: 计算范数时使用的p值，默认为2（L2范数）
   :type norm_type: float, optional
   :param scale_grad_by_freq: 如果为True，梯度将按mini-batch中每个词的频率进行缩放
   :type scale_grad_by_freq: bool, optional
   :param sparse: 如果为True，权重的梯度将是稀疏张量
   :type sparse: bool, optional
   :return: 输出张量，形状为 (``*``, embedding_dim)，其中``*``是输入的形状
   :rtype: adnn.TN

.. function:: adnn.nn.functional.softmax(input, dim)

   沿指定维度应用 softmax 函数

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 计算 softmax 的维度
   :type dim: int
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.log_softmax(input, dim=-1)

   应用对数 softmax 函数以获得数值稳定性

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 计算 log_softmax 的维度
   :type dim: int, optional
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.relu(input)

   应用整流线性单元激活函数：relu(x) = max(0, x)

   :param input: 输入张量
   :type input: adnn.TN
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.leaky_relu(input, alpha=0.01)

   应用带泄漏的整流线性单元激活函数

   :param input: 输入张量
   :type input: adnn.TN
   :param alpha: 负区域的斜率
   :type alpha: float, optional
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.prelu(input, alpha)

   应用参数化整流线性单元激活函数

   :param input: 输入张量
   :type input: adnn.TN
   :param alpha: 可学习的参数张量
   :type alpha: adnn.TN
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.rrelu(input, lower=1.0/8.0, upper=1.0/3.0, training=True)

   应用随机化整流线性单元激活函数

   :param input: 输入张量
   :type input: adnn.TN
   :param lower: 均匀分布的下限
   :type lower: float, optional
   :param upper: 均匀分布的上限
   :type upper: float, optional
   :param training: 是否使用随机化的 alpha（训练）或固定的 alpha（评估）
   :type training: bool, optional
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.gelu(input)

   应用高斯误差线性单元激活函数

   :param input: 输入张量
   :type input: adnn.TN
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.softplus(input, beta=1.0, threshold=20.0)

   应用 Softplus 激活函数：softplus(x) = (1 / beta) * log(1 + exp(beta * x))

   :param input: 输入张量
   :type input: adnn.TN
   :param beta: 线性部分的斜率
   :type beta: float, optional
   :param threshold: 数值稳定性的阈值
   :type threshold: float, optional
   :return: 输出张量
   :rtype: adnn.TN

损失函数
````````

.. function:: adnn.nn.functional.mse_loss(input, target, size_average=None, reduce=None, reduction='mean')

   计算均方误差损失

   :param input: 输入张量
   :type input: adnn.TN
   :param target: 目标张量
   :type target: adnn.TN
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional
   :return: 损失值
   :rtype: adnn.TN

.. function:: adnn.nn.functional.l1_loss(input, target, size_average=None, reduce=None, reduction='mean')

   计算 L1（绝对误差）损失

   :param input: 输入张量
   :type input: adnn.TN
   :param target: 目标张量
   :type target: adnn.TN
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional
   :return: 损失值
   :rtype: adnn.TN

.. function:: adnn.nn.functional.smooth_l1_loss(input, target, size_average=None, reduce=None, reduction='mean', beta=1.0)

   计算平滑 L1 损失

   :param input: 输入张量
   :type input: adnn.TN
   :param target: 目标张量
   :type target: adnn.TN
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional
   :param beta: 损失函数从二次变为线性的阈值
   :type beta: float, optional
   :return: 损失值
   :rtype: adnn.TN

.. function:: adnn.nn.functional.cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0)

   计算交叉熵损失

   :param input: 输入张量
   :type input: adnn.TN
   :param target: 目标张量
   :type target: adnn.TN
   :param weight: 每个类别的手动缩放权重
   :type weight: adnn.TN, optional
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param ignore_index: 指定要忽略的目标值
   :type ignore_index: int, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional
   :param label_smoothing: 标签平滑的量
   :type label_smoothing: float, optional
   :return: 损失值
   :rtype: adnn.TN

.. function:: adnn.nn.functional.binary_cross_entropy_with_logits(input, target, weight=None, size_average=None, reduce=None, reduction='mean', pos_weight=None)

   计算带 logits 的二元交叉熵损失

   :param input: 输入张量
   :type input: adnn.TN
   :param target: 目标张量
   :type target: adnn.TN
   :param weight: 每个批次元素的手动缩放权重
   :type weight: adnn.TN, optional
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional
   :param pos_weight: 正类的权重
   :type pos_weight: adnn.TN, optional
   :return: 损失值
   :rtype: adnn.TN

.. function:: adnn.nn.functional.huber_loss(input, target, delta=1.0, size_average=None, reduce=None, reduction='mean')

   计算 Huber 损失

   :param input: 输入张量
   :type input: adnn.TN
   :param target: 目标张量
   :type target: adnn.TN
   :param delta: 损失函数从二次变为线性的阈值
   :type delta: float, optional
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional
   :return: 损失值
   :rtype: adnn.TN

.. function:: adnn.nn.functional.nll_loss(input, target, weight=None, ignore_index=-100, reduction='mean')

   计算负对数似然损失

   :param input: 输入张量
   :type input: adnn.TN
   :param target: 目标张量
   :type target: adnn.TN
   :param weight: 每个类别的手动缩放权重
   :type weight: adnn.TN, optional
   :param ignore_index: 指定要忽略的目标值
   :type ignore_index: int, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional
   :return: 损失值
   :rtype: adnn.TN

.. function:: adnn.nn.functional.binary_cross_entropy(input, target, weight=None, size_average=None, reduce=None, reduction='mean')

   计算概率输入的二元交叉熵损失

   :param input: 概率输入，元素在 [0, 1]
   :type input: adnn.TN
   :param target: 目标值，元素在 [0, 1]
   :type target: adnn.TN
   :param weight: 每个元素的手动缩放权重
   :type weight: adnn.TN, optional
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional
   :return: 损失值
   :rtype: adnn.TN

.. function:: adnn.nn.functional.kl_div(input, target, size_average=None, reduce=None, reduction='mean', log_target=False)

   计算KL散度损失（逐点形式）

   :param input: 输入张量（``log_target=False`` 时为对数概率）
   :type input: adnn.TN
   :param target: 目标张量，与 input 同形状
   :type target: adnn.TN
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式（'none' | 'mean' | 'sum' | 'batchmean'）
   :type reduction: str, optional
   :param log_target: target 是否已处于对数空间
   :type log_target: bool, optional
   :return: 损失值
   :rtype: adnn.TN

.. function:: adnn.nn.functional.poisson_nll_loss(input, target, log_input=True, full=False, size_average=None, eps=1e-08, reduce=None, reduction='mean')

   计算泊松负对数似然损失

   :param input: 期望计数（``log_input=True`` 时为对数空间）
   :type input: adnn.TN
   :param target: 目标计数
   :type target: adnn.TN
   :param log_input: 输入是否处于对数空间
   :type log_input: bool, optional
   :param full: 是否累加 Stirling 近似项
   :type full: bool, optional
   :param size_average: 已弃用
   :type size_average: bool, optional
   :param eps: ``log_input=False`` 时加入的数值保护项
   :type eps: float, optional
   :param reduce: 已弃用
   :type reduce: bool, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional
   :return: 损失值
   :rtype: adnn.TN

.. function:: adnn.nn.functional.gaussian_nll_loss(input, target, var, full=False, eps=1e-06, reduction='mean')

   计算高斯负对数似然损失

   :param input: 预测的均值
   :type input: adnn.TN
   :param target: 目标值
   :type target: adnn.TN
   :param var: 预测的方差，可广播到 input；负值会抛出 ValueError
   :type var: adnn.TN
   :param full: 是否包含常数项 0.5 * log(2 * pi)
   :type full: bool, optional
   :param eps: 方差的下界
   :type eps: float, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional
   :return: 损失值
   :rtype: adnn.TN

卷积函数
````````

.. function:: adnn.nn.functional.conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)

   对输入信号应用 1D 卷积

   :param input: 输入张量，形状为 (N, C_in, L_in)
   :type input: adnn.TN
   :param weight: 权重张量，形状为 (C_out, C_in/groups, K)
   :type weight: adnn.TN
   :param bias: 偏置张量，形状为 (C_out). 默认值: None
   :type bias: adnn.TN, optional
   :param stride: 卷积步长
   :type stride: int or tuple, optional
   :param padding: 添加到输入两侧的零填充
   :type padding: int or tuple, optional
   :param dilation: 内核元素之间的间距
   :type dilation: int or tuple, optional
   :param groups: 从输入通道到输出通道的阻塞连接数
   :type groups: int, optional
   :return: 输出张量，形状为 (N, C_out, L_out)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)

   对输入图像应用 2D 卷积

   :param input: 输入张量，形状为 (N, C_in, H_in, W_in)
   :type input: adnn.TN
   :param weight: 权重张量，形状为 (C_out, C_in/groups, K_h, K_w)
   :type weight: adnn.TN
   :param bias: 偏置张量，形状为 (C_out). 默认值: None
   :type bias: adnn.TN, optional
   :param stride: 卷积步长
   :type stride: int or tuple, optional
   :param padding: 添加到输入两侧的零填充
   :type padding: int or tuple, optional
   :param dilation: 内核元素之间的间距
   :type dilation: int or tuple, optional
   :param groups: 从输入通道到输出通道的阻塞连接数
   :type groups: int, optional
   :return: 输出张量，形状为 (N, C_out, H_out, W_out)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)

   对输入体积应用 3D 卷积

   :param input: 输入张量，形状为 (N, C_in, D_in, H_in, W_in)
   :type input: adnn.TN
   :param weight: 权重张量，形状为 (C_out, C_in/groups, K_d, K_h, K_w)
   :type weight: adnn.TN
   :param bias: 偏置张量，形状为 (C_out). 默认值: None
   :type bias: adnn.TN, optional
   :param stride: 卷积步长
   :type stride: int or tuple, optional
   :param padding: 添加到输入所有侧面的零填充
   :type padding: int or tuple, optional
   :param dilation: 内核元素之间的间距
   :type dilation: int or tuple, optional
   :param groups: 从输入通道到输出通道的阻塞连接数
   :type groups: int, optional
   :return: 输出张量，形状为 (N, C_out, D_out, H_out, W_out)
   :rtype: adnn.TN

池化函数
````````

.. function:: adnn.nn.functional.max_pool1d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)

   对输入信号应用 1D 最大池化

   :param input: 输入张量，形状为 (N, C, L_in)
   :type input: adnn.TN
   :param kernel_size: 池化窗口大小
   :type kernel_size: int or tuple
   :param stride: 池化窗口移动步长。默认值: kernel_size
   :type stride: int or tuple, optional
   :param padding: 添加到输入两侧的零填充
   :type padding: int or tuple, optional
   :param dilation: 池化窗口元素之间的间距
   :type dilation: int or tuple, optional
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, optional
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, optional
   :return: 输出张量，形状为 (N, C, L_out)，如果 return_indices 为 True，则返回元组 (TN, TN)
   :rtype: adnn.TN or tuple

.. function:: adnn.nn.functional.max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)

   对输入图像应用 2D 最大池化

   :param input: 输入张量，形状为 (N, C, H_in, W_in)
   :type input: adnn.TN
   :param kernel_size: 池化窗口大小
   :type kernel_size: int or tuple
   :param stride: 池化窗口移动步长。默认值: kernel_size
   :type stride: int or tuple, optional
   :param padding: 添加到输入两侧的零填充
   :type padding: int or tuple, optional
   :param dilation: 池化窗口元素之间的间距
   :type dilation: int or tuple, optional
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, optional
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, optional
   :return: 输出张量，形状为 (N, C, H_out, W_out)，如果 return_indices 为 True，则返回元组 (TN, TN)
   :rtype: adnn.TN or tuple

.. function:: adnn.nn.functional.max_pool3d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)

   对输入体积数据应用 3D 最大池化

   :param input: 输入张量，形状为 (N, C, D_in, H_in, W_in)
   :type input: adnn.TN
   :param kernel_size: 池化窗口大小
   :type kernel_size: int or tuple
   :param stride: 池化窗口移动步长。默认值: kernel_size
   :type stride: int or tuple, optional
   :param padding: 添加到输入所有侧面的零填充
   :type padding: int or tuple, optional
   :param dilation: 池化窗口元素之间的间距
   :type dilation: int or tuple, optional
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, optional
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, optional
   :return: 输出张量，形状为 (N, C, D_out, H_out, W_out)，如果 return_indices 为 True，则返回元组 (TN, TN)
   :rtype: adnn.TN or tuple

.. function:: adnn.nn.functional.avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

   对输入信号应用 1D 平均池化

   :param input: 输入张量，形状为 (N, C, L_in)
   :type input: adnn.TN
   :param kernel_size: 池化窗口大小
   :type kernel_size: int or tuple
   :param stride: 池化窗口移动步长。默认值: kernel_size
   :type stride: int or tuple, optional
   :param padding: 添加到输入两侧的零填充
   :type padding: int or tuple, optional
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, optional
   :param count_include_pad: 计算平均值时是否包含零填充
   :type count_include_pad: bool, optional
   :param divisor_override: 如果指定，将使用该值作为分母
   :type divisor_override: int, optional
   :return: 输出张量，形状为 (N, C, L_out)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

   对输入图像应用 2D 平均池化

   :param input: 输入张量，形状为 (N, C, H_in, W_in)
   :type input: adnn.TN
   :param kernel_size: 池化窗口大小
   :type kernel_size: int or tuple
   :param stride: 池化窗口移动步长。默认值: kernel_size
   :type stride: int or tuple, optional
   :param padding: 添加到输入两侧的零填充
   :type padding: int or tuple, optional
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, optional
   :param count_include_pad: 计算平均值时是否包含零填充
   :type count_include_pad: bool, optional
   :param divisor_override: 如果指定，将使用该值作为分母
   :type divisor_override: int, optional
   :return: 输出张量，形状为 (N, C, H_out, W_out)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.avg_pool3d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

   对输入体积数据应用 3D 平均池化

   :param input: 输入张量，形状为 (N, C, D_in, H_in, W_in)
   :type input: adnn.TN
   :param kernel_size: 池化窗口大小
   :type kernel_size: int or tuple
   :param stride: 池化窗口移动步长。默认值: kernel_size
   :type stride: int or tuple, optional
   :param padding: 添加到输入所有侧面的零填充
   :type padding: int or tuple, optional
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, optional
   :param count_include_pad: 计算平均值时是否包含零填充
   :type count_include_pad: bool, optional
   :param divisor_override: 如果指定，将使用该值作为分母
   :type divisor_override: int, optional
   :return: 输出张量，形状为 (N, C, D_out, H_out, W_out)
   :rtype: adnn.TN

工具函数
````````

.. function:: adnn.nn.functional.one_hot(target, num_classes)

   将类别索引转换为 one-hot 编码张量

   :param target: 目标张量，形状为 (N, \*)
   :type target: adnn.TN
   :param num_classes: 类别数量
   :type num_classes: int
   :return: One-hot 编码张量，形状为 (N, \*, num_classes)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.unfold(input, kernel_size, dilation=1, padding=0, stride=1)

   从批处理输入张量中提取滑动局部块

   :param input: 输入张量，形状为 (N, C, H, W)
   :type input: adnn.TN
   :param kernel_size: 滑动块大小
   :type kernel_size: int or tuple
   :param dilation: 内核元素之间的间距
   :type dilation: int or tuple, optional
   :param padding: 添加到输入两侧的零填充
   :type padding: int or tuple, optional
   :param stride: 滑动块的步长
   :type stride: int or tuple, optional
   :return: 展开后的张量，形状为 (N, C * kernel_size[0] * kernel_size[1], L)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1)

   将展开的张量折叠回原始形状

   :param input: 输入张量，形状为 (N, C * kernel_size[0] * kernel_size[1], L)
   :type input: adnn.TN
   :param output_size: 输出张量大小 (H, W)
   :type output_size: int or tuple
   :param kernel_size: 滑动块大小
   :type kernel_size: int or tuple
   :param dilation: 内核元素之间的间距
   :type dilation: int or tuple, optional
   :param padding: 添加到输入两侧的零填充
   :type padding: int or tuple, optional
   :param stride: 滑动块的步长
   :type stride: int or tuple, optional
   :return: 折叠后的张量，形状为 (N, C, H, W)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.unfold2d(input, kernel_size, dilation=1, padding=0, stride=1)

   从2D输入张量中提取滑动局部块（unfold的2D专用版本）

   :param input: 输入张量，形状为 (N, C, H, W)
   :type input: adnn.TN
   :param kernel_size: 滑动块大小
   :type kernel_size: int or tuple
   :param dilation: 内核元素之间的间距
   :type dilation: int or tuple, optional
   :param padding: 添加到输入两侧的零填充
   :type padding: int or tuple, optional
   :param stride: 滑动块的步长
   :type stride: int or tuple, optional
   :return: 展开后的张量，形状为 (N, C * kernel_size[0] * kernel_size[1], L)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.unfold3d(input, kernel_size, dilation=1, padding=0, stride=1)

   从3D输入张量中提取滑动局部块（unfold的3D专用版本）

   :param input: 输入张量，形状为 (N, C, D, H, W)
   :type input: adnn.TN
   :param kernel_size: 滑动块大小
   :type kernel_size: int or tuple
   :param dilation: 内核元素之间的间距
   :type dilation: int or tuple, optional
   :param padding: 添加到输入所有侧面的零填充
   :type padding: int or tuple, optional
   :param stride: 滑动块的步长
   :type stride: int or tuple, optional
   :return: 展开后的张量，形状为 (N, C * kernel_size[0] * kernel_size[1] * kernel_size[2], L)
   :rtype: adnn.TN

数据集
------

数据集类
~~~~~~~~

.. class:: adnn.utils.Dataset

   抽象数据集基类，定义了所有数据集必须实现的标准接口。

   .. method:: __len__()

      返回数据集中的样本数量。

   .. method:: __getitem__(index)

      根据给定索引获取数据集中的单个样本。

.. class:: adnn.utils.TensorDataset(*tensors)

   简单的张量数据集实现，将多个张量的第一个维度作为数据集维度。

   :param \*tensors: 可变数量的张量，所有张量的第一个维度大小必须相同
   :type \*tensors: adnn.TN

   .. method:: __len__()

      返回数据集的大小，即张量的第一个维度大小。

   .. method:: __getitem__(index)

      获取指定索引处的样本数据。

数据加载器
~~~~~~~~~~

.. class:: adnn.utils.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=None, drop_last=False)

   高效的数据加载器，支持批次处理、数据洗牌和多进程加载。

   :param dataset: 要加载数据的数据集
   :type dataset: adnn.utils.Dataset
   :param batch_size: 每个批次的大小，默认为1
   :type batch_size: int, optional
   :param shuffle: 是否在每个 epoch 开始时洗牌数据，默认为False
   :type shuffle: bool, optional
   :param num_workers: 数据加载的工作进程数，0表示主进程加载，默认为0
   :type num_workers: int, optional
   :param collate_fn: 批次处理函数，用于将样本组合成批次，默认使用default_collate
   :type collate_fn: callable, optional
   :param drop_last: 如果数据集大小不能被批次大小整除，是否丢弃最后一个不完整的批次，默认为False
   :type drop_last: bool, optional

   .. method:: __len__()

      返回数据加载器的批次数目。

   .. method:: __iter__()

      返回数据加载器的迭代器。

数据集工具函数
~~~~~~~~~~~~~~

.. function:: adnn.utils.default_collate(batch)

   默认的批次处理函数，将一批样本数据转换为适合模型输入的张量格式。

   :param batch: 一个批次的样本列表，每个样本可以是各种数据类型。
   :type batch: list
   :return: 根据输入类型组合成的批次数据。

.. function:: adnn.utils.clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False)

   按范数裁剪梯度。

   :param parameters: 需要裁剪梯度的参数集合
   :type parameters: Iterable[adnn.TN]
   :param max_norm: 梯度的最大范数
   :type max_norm: float or int
   :param norm_type: 范数类型，默认为2（L2范数）
   :type norm_type: float or int, optional
   :param error_if_nonfinite: 如果梯度包含非有限值（如NaN或inf），是否抛出错误，默认为False
   :type error_if_nonfinite: bool, optional
   :return: 裁剪前的梯度范数
   :rtype: float

.. function:: adnn.utils.clip_grad_value_(parameters, clip_value, error_if_nonfinite=False)

   按值裁剪梯度。

   :param parameters: 需要裁剪梯度的参数集合
   :type parameters: Iterable[adnn.TN]
   :param clip_value: 梯度裁剪的阈值
   :type clip_value: float or int
   :param error_if_nonfinite: 如果梯度包含非有限值（如NaN或inf），是否抛出错误，默认为False
   :type error_if_nonfinite: bool, optional

视觉
----

.. module:: adnn.vision

数据集
~~~~~~

.. class:: adnn.vision.datasets.MNIST(root, train=True, transform=None, target_transform=None)

   MNIST数据集类，用于加载和处理MNIST手写数字数据集。

   :param root: 数据集的根目录
   :type root: str
   :param train: 是否加载训练集，默认为True
   :type train: bool
   :param transform: 应用于图像的变换函数
   :type transform: callable, optional
   :param target_transform: 应用于目标的变换函数
   :type target_transform: callable, optional

   .. method:: __len__()

      返回数据集中的样本数量。

   .. method:: __getitem__(index)

      根据给定索引获取数据集中的单个样本。

.. class:: adnn.vision.datasets.EasyMNIST(root, train=True, onehot_label=True, download=False)

   继承自MNIST的子类，在初始化时对图像数据应用归一化、标准化、展开转换，对标签作onehot编码或转换为标量张量。

   :param root: 数据集的根目录
   :type root: str
   :param train: 是否加载训练集，默认为True
   :type train: bool
   :param onehot_label: 是否使用one-hot编码的标签，默认为True
   :type onehot_label: bool
   :param download: 如果数据集不存在是否下载，默认为False
   :type download: bool, optional

   .. method:: __len__()

      返回数据集的大小。

   .. method:: __getitem__(index)

      获取指定索引处的样本数据。

.. class:: adnn.vision.datasets.FashionMNIST(root, train=True, transform=None, target_transform=None, download=False)

   Fashion-MNIST数据集类，用于加载和处理Fashion-MNIST时尚产品数据集。

   :param root: 数据集的根目录
   :type root: str
   :param train: 是否加载训练集，默认为True
   :type train: bool
   :param transform: 应用于图像的变换函数
   :type transform: callable, optional
   :param target_transform: 应用于目标的变换函数
   :type target_transform: callable, optional
   :param download: 如果数据集不存在是否下载，默认为False
   :type download: bool, optional

   .. attribute:: classes

      类别名称列表：['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

   .. method:: __len__()

      返回数据集中的样本数量。

   .. method:: __getitem__(index)

      根据给定索引获取数据集中的单个样本。

.. class:: adnn.vision.datasets.CIFAR10(root, train=True, transform=None, target_transform=None, download=False)

   CIFAR-10数据集类，用于加载和处理CIFAR-10图像数据集。

   :param root: 数据集的根目录
   :type root: str
   :param train: 是否加载训练集，默认为True
   :type train: bool
   :param transform: 应用于图像的变换函数
   :type transform: callable, optional
   :param target_transform: 应用于目标的变换函数
   :type target_transform: callable, optional
   :param download: 如果数据集不存在是否下载，默认为False
   :type download: bool, optional

   .. method:: __len__()

      返回数据集的大小。

   .. method:: __getitem__(index)

      获取指定索引处的样本数据。

.. class:: adnn.vision.datasets.Flowers102(root, split='train', transform=None, target_transform=None, download=False)

   Oxford 102 Flower数据集类，用于加载和处理花卉分类数据集。

   :param root: 数据集的根目录
   :type root: str
   :param split: 数据集划分（'train'、'val' 或 'test'），默认为'train'
   :type split: str, optional
   :param transform: 应用于图像的变换函数
   :type transform: callable, optional
   :param target_transform: 应用于目标的变换函数
   :type target_transform: callable, optional
   :param download: 如果数据集不存在是否下载，默认为False
   :type download: bool, optional

   .. method:: __len__()

      返回数据集的大小。

   .. method:: __getitem__(index)

      获取指定索引处的样本数据。

.. class:: adnn.vision.datasets.OxfordIIITPet(root, split='trainval', target_types='category', transform=None, target_transform=None, download=False)

   Oxford-IIIT Pet数据集类，用于加载和处理宠物分类数据集。

   :param root: 数据集的根目录
   :type root: str
   :param split: 数据集划分（'trainval' 或 'test'），默认为'trainval'
   :type split: str, optional
   :param target_types: 目标类型（'category'、'binary-category' 或 'segmentation'），默认为'category'
   :type target_types: str 或 list, optional
   :param transform: 应用于图像的变换函数
   :type transform: callable, optional
   :param target_transform: 应用于目标的变换函数
   :type target_transform: callable, optional
   :param download: 如果数据集不存在是否下载，默认为False
   :type download: bool, optional

   .. method:: __len__()

      返回数据集的大小。

   .. method:: __getitem__(index)

      获取指定索引处的样本数据。

.. class:: adnn.vision.datasets.LFWPeople(root, split='10fold', image_set='funneled', transform=None, target_transform=None, download=False)

   LFW People数据集类，用于加载和处理人脸识别数据集。

   :param root: 数据集的根目录
   :type root: str
   :param split: 数据集划分（'10fold'、'train' 或 'test'），默认为'10fold'
   :type split: str, optional
   :param image_set: 图像对齐类型（'original'、'funneled' 或 'deepfunneled'），默认为'funneled'
   :type image_set: str, optional
   :param transform: 应用于图像的变换函数
   :type transform: callable, optional
   :param target_transform: 应用于目标的变换函数
   :type target_transform: callable, optional
   :param download: 如果数据集不存在是否下载，默认为False
   :type download: bool, optional

   .. attribute:: classes

      人物名称列表。

   .. method:: __len__()

      返回数据集的大小。

   .. method:: __getitem__(index)

      获取指定索引处的样本数据。

.. class:: adnn.vision.datasets.SVHN(root, split='train', transform=None, target_transform=None, download=False)

   SVHN（街景门牌号码）数据集类，用于加载和处理数字识别数据集。

   :param root: 数据集的根目录
   :type root: str
   :param split: 数据集划分（'train'、'test' 或 'extra'），默认为'train'
   :type split: str, optional
   :param transform: 应用于图像的变换函数
   :type transform: callable, optional
   :param target_transform: 应用于目标的变换函数
   :type target_transform: callable, optional
   :param download: 如果数据集不存在是否下载，默认为False
   :type download: bool, optional

   .. method:: __len__()

      返回数据集的大小。

   .. method:: __getitem__(index)

      获取指定索引处的样本数据。

.. class:: adnn.vision.datasets.DatasetFolder(root, loader, extensions=None, transform=None, target_transform=None, is_valid_file=None, allow_empty=False)

   通用文件夹数据集类，用于从文件夹加载自定义数据集。

   :param root: 数据集的根目录路径
   :type root: str
   :param loader: 图像加载函数
   :type loader: callable
   :param extensions: 允许的文件扩展名元组
   :type extensions: tuple, optional
   :param transform: 应用于图像的变换函数
   :type transform: callable, optional
   :param target_transform: 应用于目标的变换函数
   :type target_transform: callable, optional
   :param is_valid_file: 验证文件是否有效的函数
   :type is_valid_file: callable, optional
   :param allow_empty: 是否允许空文件夹，默认为False
   :type allow_empty: bool

   .. attribute:: classes

      类别名称列表。

   .. attribute:: class_to_idx

      类别名称到索引的映射字典。

   .. method:: __len__()

      返回数据集中的样本数量。

   .. method:: __getitem__(index)

      根据给定索引获取数据集中的单个样本。

.. class:: adnn.vision.datasets.ImageFolder(root, transform=None, target_transform=None, loader=None, is_valid_file=None)

   图像文件夹数据集类，继承自 DatasetFolder，用于从文件夹加载图像数据集。

   :param root: 数据集的根目录路径
   :type root: str
   :param transform: 应用于图像的变换函数
   :type transform: callable, optional
   :param target_transform: 应用于目标的变换函数
   :type target_transform: callable, optional
   :param loader: 图像加载函数，默认为 PIL Image 加载
   :type loader: callable, optional
   :param is_valid_file: 验证文件是否有效的函数
   :type is_valid_file: callable, optional

   .. attribute:: classes

      类别名称列表。

   .. attribute:: class_to_idx

      类别名称到索引的映射字典。

   .. method:: __len__()

      返回数据集中的样本数量。

   .. method:: __getitem__(index)

      根据给定索引获取数据集中的单个样本。

图像变换
~~~~~~~~

.. module:: adnn.vision.transforms

.. class:: adnn.vision.transforms.Transform

   所有变换类的基类。

   .. method:: __call__(img)

      执行变换。

.. class:: adnn.vision.transforms.Compose(transforms)

   将多个变换组合成一个变换。

   :param transforms: 要组合的变换列表
   :type transforms: list of Transform objects

.. class:: adnn.vision.transforms.ToTensor

   将PIL图像或NumPy数组转换为TN张量。

.. class:: adnn.vision.transforms.ToPILImage

   将TN张量或NumPy数组转换为PIL图像。

.. class:: adnn.vision.transforms.Normalize(mean, std, inplace=False)

   使用均值和标准差标准化张量。

   :param mean: 每个通道的均值
   :type mean: sequence
   :param std: 每个通道的标准差
   :type std: sequence
   :param inplace: 是否原地操作，默认为False
   :type inplace: bool, optional

.. class:: adnn.vision.transforms.Resize(size, interpolation=BILINEAR)

   调整PIL图像大小。

   :param size: 目标大小。如果是int，则较小边会被调整为该大小，保持宽高比。如果是(h, w)，则直接调整为该大小。
   :type size: int or tuple
   :param interpolation: 插值方法，默认为BILINEAR
   :type interpolation: int, optional

.. class:: adnn.vision.transforms.CenterCrop(size)

   中心裁剪。

   :param size: 裁剪大小。如果是int，则裁剪为正方形(size, size)。如果是(h, w)，则裁剪为该大小。
   :type size: int or tuple

.. class:: adnn.vision.transforms.RandomHorizontalFlip(p=0.5)

   随机水平翻转。

   :param p: 翻转概率，默认为0.5
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomVerticalFlip(p=0.5)

   随机垂直翻转。

   :param p: 翻转概率，默认为0.5
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomRotation(degrees, resample=NEAREST, expand=False, center=None)

   随机旋转。

   :param degrees: 旋转角度范围。如果是int，则在(-degrees, degrees)范围内选择。如果是(min, max)，则在(min, max)范围内选择。
   :type degrees: int or tuple
   :param resample: 重采样方法，默认为NEAREST
   :type resample: int, optional
   :param expand: 是否扩展图像以适应旋转，默认为False
   :type expand: bool, optional
   :param center: 旋转中心，默认为图像中心
   :type center: tuple, optional

.. class:: adnn.vision.transforms.ColorJitter(brightness=0, contrast=0, saturation=0, hue=0)

   随机颜色变换。

   :param brightness: 亮度调整因子
   :type brightness: float or tuple
   :param contrast: 对比度调整因子
   :type contrast: float or tuple
   :param saturation: 饱和度调整因子
   :type saturation: float or tuple
   :param hue: 色调调整因子
   :type hue: float or tuple

.. class:: adnn.vision.transforms.Grayscale(num_output_channels=1)

   将图像转换为灰度。

   :param num_output_channels: 输出通道数，1或3，默认为1
   :type num_output_channels: int

.. class:: adnn.vision.transforms.RandomGrayscale(p=0.1)

   随机转换为灰度。

   :param p: 转换为灰度的概率，默认为0.1
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomCrop(size, padding=None)

   在随机位置裁剪图像。

   :param size: 裁剪大小。如果是int，则裁剪为正方形(size, size)。如果是(h, w)，则裁剪为该大小。
   :type size: int or tuple
   :param padding: 填充大小，默认为None
   :type padding: int or tuple, optional

.. class:: adnn.vision.transforms.RandomResizedCrop(size, scale=(0.08, 1.0), ratio=(3/4, 4/3), interpolation=BILINEAR)

   随机裁剪并调整大小。

   :param size: 目标大小。如果是int，则调整为正方形(size, size)。如果是(h, w)，则调整为该大小。
   :type size: int or tuple
   :param scale: 裁剪面积相对于原图的比例范围，默认为(0.08, 1.0)
   :type scale: tuple, optional
   :param ratio: 裁剪的宽高比范围，默认为(3/4, 4/3)
   :type ratio: tuple, optional
   :param interpolation: 插值方法，默认为BILINEAR
   :type interpolation: int, optional

.. class:: adnn.vision.transforms.FiveCrop(size)

   五裁剪。

   :param size: 裁剪大小。如果是int，则裁剪为正方形(size, size)。如果是(h, w)，则裁剪为该大小。
   :type size: int or tuple

.. class:: adnn.vision.transforms.TenCrop(size, vertical_flip=False)

   十裁剪。

   :param size: 裁剪大小。如果是int，则裁剪为正方形(size, size)。如果是(h, w)，则裁剪为该大小。
   :type size: int or tuple
   :param vertical_flip: 是否包括垂直翻转版本，默认为False
   :type vertical_flip: bool, optional

.. class:: adnn.vision.transforms.Pad(padding, fill=0, padding_mode='constant')

   填充。

   :param padding: 填充大小。如果是int，则在所有方向填充相同大小。如果是(pad_l, pad_r, pad_t, pad_b)，则分别指定左右上下的填充大小。如果是(pad_h, pad_w)，则分别指定高度和宽度方向的填充大小。
   :type padding: int or tuple
   :param fill: 填充值，默认为0
   :type fill: int or tuple
   :param padding_mode: 填充模式，默认为'constant'
   :type padding_mode: str, optional

.. class:: adnn.vision.transforms.Lambda(lambd)

   使用用户定义的lambda函数作为变换。

   :param lambd: Lambda函数
   :type lambd: function

.. class:: adnn.vision.transforms.PILToTensor

   将PIL Image转换为张量（不缩放）。

.. class:: adnn.vision.transforms.ConvertImageDtype(dtype)

   转换图像数据类型。

   :param dtype: 目标数据类型
   :type dtype: torch.dtype

.. class:: adnn.vision.transforms.GaussianBlur(kernel_size, sigma=(0.1, 2.0))

   对图像应用高斯模糊。

   :param kernel_size: 高斯核的大小
   :type kernel_size: int or tuple
   :param sigma: 高斯核的标准差范围
   :type sigma: tuple, optional

.. class:: adnn.vision.transforms.RandomAffine(degrees, translate=None, scale=None, shear=None, resample=NEAREST, fillcolor=0)

   随机仿射变换。

   :param degrees: 旋转角度范围
   :type degrees: float or tuple
   :param translate: 平移范围
   :type translate: tuple, optional
   :param scale: 缩放范围
   :type scale: tuple, optional
   :param shear: 剪切角度范围
   :type shear: float or tuple, optional
   :param resample: 重采样模式
   :type resample: int, optional
   :param fillcolor: 填充颜色
   :type fillcolor: int, optional

.. class:: adnn.vision.transforms.RandomPerspective(distortion_scale=0.5, p=0.5, interpolation=BILINEAR, fill=0)

   随机透视变换。

   :param distortion_scale: 失真程度
   :type distortion_scale: float
   :param p: 应用变换的概率
   :type p: float
   :param interpolation: 插值模式
   :type interpolation: int
   :param fill: 填充值
   :type fill: int or tuple

.. class:: adnn.vision.transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0, inplace=False)

   随机擦除，用于数据增强。

   :param p: 应用擦除的概率
   :type p: float
   :param scale: 擦除区域面积范围
   :type scale: tuple
   :param ratio: 擦除区域长宽比范围
   :type ratio: tuple
   :param value: 擦除填充值
   :type value: int or float or tuple
   :param inplace: 是否原地操作
   :type inplace: bool

.. class:: adnn.vision.transforms.AutoAugment(policy=AutoAugmentPolicy.IMAGENET)

   自动数据增强，基于学习策略。

   :param policy: 增强策略
   :type policy: AutoAugmentPolicy

.. class:: adnn.vision.transforms.RandAugment(num_ops=2, magnitude=9, num_magnitude_bins=31, interpolation=BILINEAR, fill=None)

   随机数据增强。

   :param num_ops: 操作数量
   :type num_ops: int
   :param magnitude: 增强幅度
   :type magnitude: int
   :param num_magnitude_bins: 幅度分箱数
   :type num_magnitude_bins: int
   :param interpolation: 插值模式
   :type interpolation: int
   :param fill: 填充值
   :type fill: int or tuple or None

.. class:: adnn.vision.transforms.TrivialAugmentWide(num_magnitude_bins=31, interpolation=BILINEAR, fill=None)

   宽范围简单增强。

   :param num_magnitude_bins: 幅度分箱数
   :type num_magnitude_bins: int
   :param interpolation: 插值模式
   :type interpolation: int
   :param fill: 填充值
   :type fill: int or tuple or None

.. class:: adnn.vision.transforms.SanitizeBoundingBox(labels_format='xyxy', min_size=1)

   边界框清理。

   :param labels_format: 边界框格式
   :type labels_format: str
   :param min_size: 最小尺寸
   :type min_size: int

.. class:: adnn.vision.transforms.Invert

   颜色反转。

.. class:: adnn.vision.transforms.Posterize(bits)

   减少颜色位数。

   :param bits: 保留的位数
   :type bits: int

.. class:: adnn.vision.transforms.Solarize(threshold)

   反转高于阈值的像素。

   :param threshold: 阈值
   :type threshold: int

.. class:: adnn.vision.transforms.Equalize

   直方图均衡化。

.. class:: adnn.vision.transforms.AutoContrast

   自动对比度调整。

.. class:: adnn.vision.transforms.Sharpness(sharpness_factor)

   锐度调整。

   :param sharpness_factor: 锐度因子
   :type sharpness_factor: float

.. class:: adnn.vision.transforms.Brightness(brightness_factor)

   亮度调整。

   :param brightness_factor: 亮度因子
   :type brightness_factor: float

.. class:: adnn.vision.transforms.Contrast(contrast_factor)

   对比度调整。

   :param contrast_factor: 对比度因子
   :type contrast_factor: float

.. class:: adnn.vision.transforms.Saturation(saturation_factor)

   饱和度调整。

   :param saturation_factor: 饱和度因子
   :type saturation_factor: float

.. class:: adnn.vision.transforms.Hue(hue_factor)

   色调调整。

   :param hue_factor: 色调因子
   :type hue_factor: float

优化
----

优化器
~~~~~~

.. class:: adnn.optim.Optimizer(params, defaults)

   所有优化器的基类。

   :param params: 待优化参数的迭代器或定义参数组的字典列表
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param defaults: 优化器的默认超参数
   :type defaults: Dict[str, Any]

   .. method:: step(closure=None)

      执行单个优化步骤

      :param closure: 重新评估模型并返回损失的闭包
      :type closure: callable, optional
      :return: 如果提供了closure，则返回损失值，否则返回None
      :rtype: float or None

   .. method:: zero_grad(set_to_none=False)

      将所有参数的梯度设置为零

      :param set_to_none: 是否将梯度设置为None而不是零
      :type set_to_none: bool, optional

   .. method:: add_param_group(param_group)

      向优化器添加参数组

      :param param_group: 要添加的参数组
      :type param_group: Dict[str, Any]

   .. method:: state_dict()

      返回优化器的状态字典

      :return: 优化器状态
      :rtype: Dict[str, Any]

   .. method:: load_state_dict(state_dict)

      加载优化器状态

      :param state_dict: 要加载的状态字典
      :type state_dict: Dict[str, Any]

.. class:: adnn.optim.GD(params, lr=0.01, weight_decay=0.0)

   梯度下降（Gradient Descent）优化器

   :param params: 待优化参数的迭代器或定义参数组的字典列表
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: 学习率
   :type lr: float, optional
   :param weight_decay: 权重衰减（L2正则化）系数
   :type weight_decay: float, optional

   .. method:: step()

      执行单个优化步骤

.. class:: adnn.optim.SGD(params, lr=0.01, momentum=0.0, weight_decay=0.0, dampening=0.0, nesterov=False)

   随机梯度下降（Stochastic Gradient Descent）优化器

   :param params: 待优化参数的迭代器或定义参数组的字典列表
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: 学习率
   :type lr: float, optional
   :param momentum: 动量因子
   :type momentum: float, optional
   :param weight_decay: 权重衰减（L2正则化）系数
   :type weight_decay: float, optional
   :param dampening: 动量抑制系数
   :type dampening: float, optional
   :param nesterov: 是否启用Nesterov动量
   :type nesterov: bool, optional

   .. method:: step(closure=None)

      执行单个优化步骤

      :param closure: 重新评估模型并返回损失的闭包
      :type closure: callable, optional
      :return: 如果提供了closure，则返回损失值，否则返回None
      :rtype: float or None

.. class:: adnn.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False)

   Adam（Adaptive Moment Estimation）优化器

   :param params: 待优化参数的迭代器或定义参数组的字典列表
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: 学习率
   :type lr: float, optional
   :param betas: 用于计算梯度及其平方的运行平均值的系数
   :type betas: Tuple[float, float], optional
   :param eps: 添加到分母以提高数值稳定性的项
   :type eps: float, optional
   :param weight_decay: 权重衰减（L2正则化）系数
   :type weight_decay: float, optional
   :param amsgrad: 是否使用AMSGrad变体
   :type amsgrad: bool, optional

   .. method:: step()

      执行单个优化步骤

.. class:: adnn.optim.Adagrad(params, lr=0.01, lr_decay=0.0, weight_decay=0.0, initial_accumulator_value=0.0, eps=1e-10)

   Adagrad（Adaptive Gradient Algorithm）优化器

   :param params: 待优化参数的迭代器或定义参数组的字典列表
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: 学习率
   :type lr: float, optional
   :param lr_decay: 学习率衰减
   :type lr_decay: float, optional
   :param weight_decay: 权重衰减（L2正则化）系数
   :type weight_decay: float, optional
   :param initial_accumulator_value: 累加器的初始值
   :type initial_accumulator_value: float, optional
   :param eps: 添加到分母以提高数值稳定性的项
   :type eps: float, optional

   .. method:: step()

      执行单个优化步骤

.. class:: adnn.optim.LBFGS(params, lr=1.0, max_iter=20, max_eval=None, tolerance_grad=1e-05, tolerance_change=1e-09, history_size=100, line_search_fn=None)

   L-BFGS（Limited-memory Broyden-Fletcher-Goldfarb-Shanno）优化器

   :param params: 待优化参数的迭代器或定义参数组的字典列表
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: 学习率
   :type lr: float, optional
   :param max_iter: 每个优化步骤的最大迭代次数
   :type max_iter: int, optional
   :param max_eval: 每个优化步骤的最大函数评估次数
   :type max_eval: int, optional
   :param tolerance_grad: 梯度收敛阈值
   :type tolerance_grad: float, optional
   :param tolerance_change: 参数变化收敛阈值
   :type tolerance_change: float, optional
   :param history_size: 历史缓冲区大小
   :type history_size: int, optional
   :param line_search_fn: 线搜索函数
   :type line_search_fn: callable, optional

   .. method:: step(closure)

      执行单个优化步骤

      :param closure: 重新评估模型并返回损失的闭包
      :type closure: callable
      :return: 损失值
      :rtype: float

.. class:: adnn.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False)

   AdamW（Adam with Weight Decay）优化器

   Adam的改进版本，将权重衰减作为独立的正则化项处理，而非Adam中的梯度修改。
   这使得权重衰减能够更有效地作为L2正则化，避免了Adam中原有的权重衰减副作用。

   :param params: 待优化参数的迭代器或定义参数组的字典列表
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: 学习率
   :type lr: float, optional
   :param betas: 用于计算梯度及其平方的运行平均值的系数
   :type betas: Tuple[float, float], optional
   :param eps: 添加到分母以提高数值稳定性的项
   :type eps: float, optional
   :param weight_decay: 权重衰减（L2正则化）系数
   :type weight_decay: float, optional
   :param amsgrad: 是否使用AMSGrad变体
   :type amsgrad: bool, optional

   .. method:: step()

      执行单个优化步骤

.. class:: adnn.optim.RMSprop(params, lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0, momentum=0, centered=False)

   RMSprop（Root Mean Square Propagation）优化器

   自适应学习率优化器，特别适用于递归神经网络（RNN）。
   它通过维护梯度平方的移动平均值来调整每个参数的学习率。

   :param params: 待优化参数的迭代器或定义参数组的字典列表
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: 学习率
   :type lr: float, optional
   :param alpha: 平滑常数，用于计算梯度平方的指数移动平均值
   :type alpha: float, optional
   :param eps: 添加到分母以提高数值稳定性的项
   :type eps: float, optional
   :param weight_decay: 权重衰减（L2正则化）系数
   :type weight_decay: float, optional
   :param momentum: 动量因子
   :type momentum: float, optional
   :param centered: 是否使用中心化的RMSprop（使用梯度的移动平均值）
   :type centered: bool, optional

   .. method:: step()

      执行单个优化步骤

学习率调度器
~~~~~~~~~~~~

.. class:: adnn.optim.lr_scheduler.LRScheduler(optimizer, last_epoch=-1, verbose=False)

   所有学习率调度器的基类

   :param optimizer: 要调整学习率的优化器
   :type optimizer: adnn.optim.Optimizer
   :param last_epoch: 最后一个epoch的索引
   :type last_epoch: int, optional
   :param verbose: 是否打印学习率更新
   :type verbose: bool, optional

   .. method:: step(epoch=None)

      执行单个调度步骤

      :param epoch: 当前epoch索引
      :type epoch: int, optional

   .. method:: get_lr()

      返回当前epoch的学习率

      :return: 每个参数组的学习率
      :rtype: List[float]

   .. method:: get_last_lr()

      返回最后计算的学习率

      :return: 每个参数组的学习率
      :rtype: List[float]

   .. method:: state_dict()

      返回调度器的状态字典

      :return: 调度器状态
      :rtype: Dict[str, Any]

   .. method:: load_state_dict(state_dict)

      加载调度器状态

      :param state_dict: 要加载的状态字典
      :type state_dict: Dict[str, Any]

.. class:: adnn.optim.lr_scheduler.StepLR(optimizer, step_size, gamma=0.1, last_epoch=-1, verbose=False)

   每隔step_size个epoch将学习率衰减一个因子

   :param optimizer: 要调整学习率的优化器
   :type optimizer: adnn.optim.Optimizer
   :param step_size: 学习率衰减的周期
   :type step_size: int
   :param gamma: 学习率衰减的乘法因子
   :type gamma: float, optional
   :param last_epoch: 最后一个epoch的索引
   :type last_epoch: int, optional
   :param verbose: 是否打印学习率更新
   :type verbose: bool, optional

.. class:: adnn.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1, last_epoch=-1, verbose=False)

   在指定的milestones处将学习率衰减一个因子

   :param optimizer: 要调整学习率的优化器
   :type optimizer: adnn.optim.Optimizer
   :param milestones: epoch索引列表
   :type milestones: List[int]
   :param gamma: 学习率衰减的乘法因子
   :type gamma: float, optional
   :param last_epoch: 最后一个epoch的索引
   :type last_epoch: int, optional
   :param verbose: 是否打印学习率更新
   :type verbose: bool, optional

.. class:: adnn.optim.lr_scheduler.ExponentialLR(optimizer, gamma, last_epoch=-1, verbose=False)

   指数衰减学习率

   :param optimizer: 要调整学习率的优化器
   :type optimizer: adnn.optim.Optimizer
   :param gamma: 学习率衰减的乘法因子
   :type gamma: float
   :param last_epoch: 最后一个epoch的索引
   :type last_epoch: int, optional
   :param verbose: 是否打印学习率更新
   :type verbose: bool, optional

.. class:: adnn.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max, eta_min=0, last_epoch=-1, verbose=False)

   使用余弦函数退火学习率

   :param optimizer: 要调整学习率的优化器
   :type optimizer: adnn.optim.Optimizer
   :param T_max: 最大迭代次数
   :type T_max: int
   :param eta_min: 最小学习率
   :type eta_min: float, optional
   :param last_epoch: 最后一个epoch的索引
   :type last_epoch: int, optional
   :param verbose: 是否打印学习率更新
   :type verbose: bool, optional

.. class:: adnn.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=False, threshold=1e-4, threshold_mode='rel', cooldown=0, min_lr=0, eps=1e-8)

   当指标停止改善时减少学习率

   :param optimizer: 要调整学习率的优化器
   :type optimizer: adnn.optim.Optimizer
   :param mode: 'min'或'max'之一
   :type mode: str, optional
   :param factor: 学习率衰减的乘法因子
   :type factor: float, optional
   :param patience: 学习率将在多少个没有改善的epoch后减少
   :type patience: int, optional
   :param verbose: 是否打印学习率更新
   :type verbose: bool, optional
   :param threshold: 测量新最优值的阈值
   :type threshold: float, optional
   :param threshold_mode: 'rel'或'abs'之一
   :type threshold_mode: str, optional
   :param cooldown: 学习率减少后恢复正常操作前要等待的epoch数
   :type cooldown: int, optional
   :param min_lr: 最小学习率
   :type min_lr: float or List[float], optional
   :param eps: 应用于lr的最小衰减
   :type eps: float, optional

   .. method:: step(metrics, epoch=None)

      执行单个调度步骤

      :param metrics: 要检查的指标值
      :type metrics: float
      :param epoch: 当前epoch索引
      :type epoch: int, optional

