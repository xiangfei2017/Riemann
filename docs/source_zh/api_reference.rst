API 参考
========

本节提供了 adnn 库中所有函数、类和模块的全面参考。

张量操作
--------

张量创建函数
~~~~~~~~~~~~

.. function:: adnn.tensor(data, dtype=None, device=None, requires_grad=False)

   从数据创建张量。

   :param data: 初始化张量的数据
   :type data: array_like
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 包含给定数据的张量
   :rtype: adnn.TN

.. function:: adnn.as_tensor(data, dtype=None, device=None, requires_grad=False)

   将输入数据转换为张量，并在设备和 dtype 匹配时尽可能共享底层内存；与 ``tensor`` 的总是复制语义不同。

   若 ``data`` 已是 TN 且 dtype、device 均匹配，则直接返回原对象，且不修改其 ``requires_grad`` 属性。

   :param data: 标量、嵌套序列、NumPy/CuPy 数组、TN 或支持数组/DLPack 协议的对象
   :param dtype: 目标数据类型；None 时保留数组输入的 dtype 或按框架规则推断
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；None 时沿用输入设备，纯 Python 数据使用当前默认设备
   :type device: str, int, Device, optional
   :param requires_grad: 新建张量是否跟踪梯度
   :type requires_grad: bool, optional
   :return: 转换后的张量，可能与输入共享内存
   :rtype: adnn.TN

.. function:: adnn.from_dlpack(ext_tensor, *, device=None, copy=None)

   通过 DLPack 协议从外部张量或数组创建张量，默认零拷贝并共享底层存储。

   :param ext_tensor: 实现 ``__dlpack__`` 和 ``__dlpack_device__`` 协议的对象
   :param device: 目标设备，仅关键字参数；None 表示沿用来源设备，设备不同时需要复制
   :type device: str, int, Device, optional
   :param copy: 仅关键字参数；None 表示仅在跨设备时复制，True 表示总是复制，False 禁止复制
   :type copy: bool, optional
   :return: 新张量，默认 ``requires_grad=False``；未复制时与来源共享存储
   :rtype: adnn.TN
   :raises RuntimeError: ``copy=False`` 但必须复制，或来源设备不可用

.. function:: adnn.zeros(*shape, dtype=None, device=None, requires_grad=False)

   创建一个填充零的张量。

   :param shape: 张量的形状
   :type shape: int 或整数元组
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 填充零的张量
   :rtype: adnn.TN

.. function:: adnn.ones(*shape, dtype=None, device=None, requires_grad=False)

   创建一个填充一的张量。

   :param shape: 张量的形状
   :type shape: int 或整数元组
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 填充一的张量
   :rtype: adnn.TN

.. function:: adnn.empty(*shape, dtype=None, device=None, requires_grad=False)

   创建一个未初始化的张量。

   :param shape: 张量的形状
   :type shape: int 或整数元组
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 未初始化的张量
   :rtype: adnn.TN

.. function:: adnn.full(*shape, fill_value, dtype=None, device=None, requires_grad=False)

   创建一个填充特定值的张量。

   :param shape: 张量的形状
   :type shape: int 或整数元组
   :param fill_value: 填充张量的值
   :type fill_value: 标量
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 填充指定值的张量
   :rtype: adnn.TN

.. function:: adnn.eye(n, m=None, dtype=None, device=None, requires_grad=False)

   创建一个对角线为一，其余为零的二维张量。

   :param n: 行数
   :type n: int
   :param m: 列数（默认为 n）
   :type m: int, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 对角线为一的二维张量
   :rtype: adnn.TN

.. function:: adnn.zeros_like(tsr, dtype=None, device=None, requires_grad=False)

   创建一个与输入张量形状相同的零张量。

   :param tsr: 参考张量
   :type tsr: adnn.TN
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 与输入张量形状相同的零张量
   :rtype: adnn.TN

.. function:: adnn.ones_like(tsr, dtype=None, device=None, requires_grad=False)

   创建一个与输入张量形状相同的一张量。

   :param tsr: 参考张量
   :type tsr: adnn.TN
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 与输入张量形状相同的一张量
   :rtype: adnn.TN

.. function:: adnn.empty_like(tsr, dtype=None, device=None, requires_grad=False)

   创建一个与输入张量形状相同的未初始化张量。

   :param tsr: 参考张量
   :type tsr: adnn.TN
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 与输入张量形状相同的未初始化张量
   :rtype: adnn.TN

.. function:: adnn.full_like(tsr, fill_value, dtype=None, device=None, requires_grad=False)

   创建一个与输入张量形状相同的填充特定值的张量。

   :param tsr: 参考张量
   :type tsr: adnn.TN
   :param fill_value: 填充张量的值
   :type fill_value: 标量
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 与输入张量形状相同的填充指定值的张量
   :rtype: adnn.TN

随机数生成
~~~~~~~~~~

.. function:: adnn.rand(*size, requires_grad=False, dtype=None, device=None)

   创建一个填充来自 [0, 1) 均匀分布的随机数的张量。

   :param size: 张量的形状
   :type size: int 或整数元组
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备
   :type device: str, int, Device, optional
   :return: 填充随机值的张量
   :rtype: adnn.TN

.. function:: adnn.randn(*size, requires_grad=False, dtype=None, device=None)

   创建一个填充来自标准正态分布的随机数的张量。

   :param size: 张量的形状
   :type size: int 或整数元组
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备
   :type device: str, int, Device, optional
   :return: 填充随机值的张量
   :rtype: adnn.TN

.. function:: adnn.randint(low, high=None, size=None, dtype=int64, device=None, requires_grad=False)

   创建一个填充从 low（包含）到 high（不包含）的随机整数的张量。

   :param low: 要抽取的最小整数
   :type low: int
   :param high: 要抽取的最大整数加一；为 None 时从 0 到 low（不包含）抽样
   :type high: int, optional
   :param size: 张量的形状；为 None 时返回 0 维张量
   :type size: int 或整数元组, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 填充随机整数的张量
   :rtype: adnn.TN

.. function:: adnn.randperm(n, *, dtype=int64, device=None, requires_grad=False)

   创建一个包含 0 到 n-1 随机顺序数字的张量。

   :param n: 上限（不包含）
   :type n: int
   :param dtype: 张量的期望数据类型，仅关键字参数
   :type dtype: numpy.dtype, optional
   :param device: 目标设备，仅关键字参数；为 None 时使用当前默认设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作，仅关键字参数
   :type requires_grad: bool, optional
   :return: 包含随机排列整数的张量
   :rtype: adnn.TN

.. function:: adnn.normal(mean, std, size, dtype=None, device=None, requires_grad=False)

   创建一个填充来自正态分布的随机数的张量。

   :param mean: 正态分布的均值
   :type mean: float
   :param std: 正态分布的标准差
   :type std: float
   :param size: 张量的形状
   :type size: int 或整数元组
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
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

.. function:: adnn.arange(start, end=None, step=1.0, dtype=None, device=None, requires_grad=False)

   创建一个从 start 到 end 以 step 为步长的 1-D 张量。

   :param start: 起始值
   :type start: float
   :param end: 结束值（不包含）
   :type end: float, optional
   :param step: 值之间的间距
   :type step: float, optional
   :param dtype: 张量的期望数据类型
   :type dtype: numpy.dtype, optional
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 包含等间距值的 1-D 张量
   :rtype: adnn.TN

.. function:: adnn.linspace(start, end, steps=100, endpoint=True, dtype=None, device=None, requires_grad=False)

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
   :param device: 目标设备；为 None 时使用当前默认设备或沿用输入设备
   :type device: str, int, Device, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional
   :return: 包含等间距值的 1-D 张量
   :rtype: adnn.TN

.. class:: adnn.TN(data=None, requires_grad=False)

   adnn 的张量类型，存储多维数据并可参与自动微分。

   :param data: 初始化张量的数据；为 None 时创建空数据张量
   :type data: array_like, optional
   :param requires_grad: 是否跟踪此张量上的操作
   :type requires_grad: bool, optional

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

.. method:: adnn.TN.reshape(*new_shape)

   返回一个具有相同数据但不同形状的张量；支持一个 -1 维度自动推断。

   :param new_shape: 新形状，可传入多个整数或单个形状元组
   :type new_shape: int 或整数元组
   :return: 具有新形状的张量
   :rtype: adnn.TN

.. method:: adnn.TN.squeeze(dim=None)

   从张量的形状中移除大小为 1 的维度；未移除任何维度时返回张量自身。

   :param dim: 要压缩的维度；None 表示移除所有大小为 1 的维度，也可传入维度元组
   :type dim: int, tuple, optional
   :return: 压缩维度后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.unsqueeze(dim=None)

   在指定位置插入大小为 1 的维度，也可通过维度元组同时插入多个维度。

   :param dim: 要扩展的维度或维度元组；None 或空元组表示不扩展并返回张量自身
   :type dim: int, tuple, optional
   :return: 扩展维度后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.transpose(dim1, dim2)

   交换张量的两个维度。

   :param dim1: 要交换的第一个维度
   :type dim1: int
   :param dim2: 要交换的第二个维度
   :type dim2: int
   :return: 交换维度后的张量
   :rtype: adnn.TN

.. attribute:: adnn.TN.mT

   矩阵转置，即张量最后两个维度间的转置。

   对于行向量 (1, n)，转置为列向量 (n, 1)；对于列向量 (n, 1)，转置为行向量 (1, n)。

   :return: 转置后的张量
   :rtype: adnn.TN

.. method:: adnn.TN.contiguous()

   返回内存连续的张量；若张量已连续，则返回张量自身。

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

   :param input: 输入张量
   :type input: adnn.TN
   :param indices: 整数索引张量或其元组
   :param values: 写入值，须可广播到选中区域，dtype 与输入一致
   :param accumulate: 是否累加而非覆盖
   :return: 写入后的新张量，支持输入和 values 的梯度及 JVP
   :rtype: adnn.TN

.. function:: adnn.index_copy(input, dim, index, source, *, out=None)

   沿 ``dim`` 将一维索引选中的位置覆盖为 ``source``；也可使用同名 ``TN`` 方法（方法不提供 out）。

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 写入维度
   :param index: 一维整数索引张量
   :param source: 与选中区域形状一致的来源张量
   :param out: 可选输出张量；使用时不支持自动微分
   :return: 覆盖写入后的新张量
   :rtype: adnn.TN

.. function:: adnn.index_add(input, dim, index, source, *, alpha=1, out=None)

   沿 ``dim`` 将 ``alpha * source`` 累加到一维索引选中的位置，重复索引累加；也可使用同名 ``TN`` 方法（方法不提供 out）。

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 写入维度
   :param index: 一维整数索引张量
   :param source: 来源张量
   :param alpha: 来源乘数
   :param out: 可选输出张量；使用时不支持自动微分
   :return: 累加后的新张量
   :rtype: adnn.TN

.. function:: adnn.index_fill(input, dim, index, value)

   沿 ``dim`` 将一维索引选中的位置填充为标量或 0 维张量 ``value``；也可使用同名 ``TN`` 方法。

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 写入维度
   :param index: 一维整数索引张量
   :param value: 标量或 0 维张量，dtype 与输入一致
   :return: 填充后的新张量，支持梯度及 JVP
   :rtype: adnn.TN

.. function:: adnn.index_reduce(input, dim, index, source, reduce, *, include_self=True, out=None)

   沿 ``dim`` 对一维索引执行非原地归约，仅支持浮点输入；也可使用同名 ``TN`` 方法（方法不提供 out）。

   :param input: 输入张量
   :type input: adnn.TN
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

   :param input: 输入张量
   :type input: adnn.TN
   :param index: 展平后的整数下标
   :param source: 来源张量，须可广播到 index 的形状
   :param accumulate: 是否累加而非覆盖
   :return: 与输入同形状的新张量
   :rtype: adnn.TN

.. function:: adnn.select_scatter(input, src, dim, index)

   将 ``src`` 非原地写入 ``input.select(dim, index)`` 对应的位置；也可使用同名 ``TN`` 方法。

   :param input: 输入张量
   :type input: adnn.TN
   :param src: 与目标切片形状一致的来源张量
   :param dim: 选择维度
   :param index: 整数位置，支持负索引
   :return: 与输入同形状的新张量
   :rtype: adnn.TN

.. function:: adnn.slice_scatter(input, src, dim=0, start=None, end=None, step=1, *, out=None)

   将 ``src`` 非原地写入指定维度上的切片区域；也可使用同名 ``TN`` 方法。

   :param input: 输入张量
   :type input: adnn.TN
   :param src: 与目标切片形状一致的来源张量
   :param dim: 切片维度
   :param start: 切片起点，默认为 None
   :param end: 切片终点，默认为 None
   :param step: 切片步长，默认为 1
   :param out: 可选输出张量，仅关键字参数；使用时不支持自动微分
   :type out: adnn.TN, optional
   :return: 与输入同形状的新张量
   :rtype: adnn.TN

.. function:: adnn.masked_scatter(input, mask, source)

   按布尔掩码非原地写入来源元素。``input`` 与 ``mask`` 可双向广播，结果采用广播后的形状；``source`` 按行主序消费，允许存在多余元素。也可使用同名 ``TN`` 方法。

   :param input: 输入张量
   :type input: adnn.TN
   :param mask: 可广播的布尔掩码
   :param source: 来源张量，元素数不得少于掩码中 True 的数量
   :return: 写入后的新张量，支持输入和 source 的梯度及 JVP
   :rtype: adnn.TN

.. function:: adnn.setat(input, index, val)

   非原地执行 ``input[index] = val``，返回写入后的新张量。

   :param input: 输入张量
   :type input: adnn.TN
   :param index: NumPy 风格索引或其元组
   :param val: 写入值，须可广播到选中区域
   :return: 写入后的新张量
   :rtype: adnn.TN

.. function:: adnn.addat(input, index, val)

   非原地执行 ``input[index] += val``，重复索引的值累加。

   :param input: 输入张量
   :type input: adnn.TN
   :param index: NumPy 风格索引或其元组
   :param val: 要加到选中区域的值
   :return: 运算后的新张量
   :rtype: adnn.TN

.. function:: adnn.subat(input, index, val)

   非原地执行 ``input[index] -= val``。

   :param input: 输入张量
   :type input: adnn.TN
   :param index: NumPy 风格索引或其元组
   :param val: 要从选中区域减去的值
   :return: 运算后的新张量
   :rtype: adnn.TN

.. function:: adnn.mulat(input, index, val)

   非原地执行 ``input[index] *= val``。

   :param input: 输入张量
   :type input: adnn.TN
   :param index: NumPy 风格索引或其元组
   :param val: 选中区域的乘数
   :return: 运算后的新张量
   :rtype: adnn.TN

.. function:: adnn.divat(input, index, val)

   非原地执行 ``input[index] /= val``。

   :param input: 输入张量
   :type input: adnn.TN
   :param index: NumPy 风格索引或其元组
   :param val: 选中区域的除数
   :return: 运算后的新张量
   :rtype: adnn.TN

.. function:: adnn.powat(input, index, val)

   非原地执行 ``input[index] **= val``。

   :param input: 输入张量
   :type input: adnn.TN
   :param index: NumPy 风格索引或其元组
   :param val: 选中区域的指数
   :return: 运算后的新张量
   :rtype: adnn.TN

.. function:: adnn.floordivat(input, index, val)

   按 NumPy 风格索引非原地执行向下整除归约；同名 ``TN`` 方法及原地版本 ``floordivat_`` 亦可用。该运算不可微。

   :param input: 输入张量
   :type input: adnn.TN
   :param index: 整数、切片、整数数组、布尔掩码或其元组
   :param val: 右值，须可广播到选中区域
   :return: 运算后的新张量
   :rtype: adnn.TN

.. function:: adnn.modat(input, index, val)

   按 NumPy 风格索引非原地执行取余归约；同名 ``TN`` 方法及原地版本 ``modat_`` 亦可用。

   :param input: 输入张量
   :type input: adnn.TN
   :param index: 整数、切片、整数数组、布尔掩码或其元组
   :param val: 右值，须可广播到选中区域
   :return: 运算后的新张量，支持梯度及 JVP
   :rtype: adnn.TN

.. function:: adnn.maxat(input, index, val)

   按 NumPy 风格索引执行非原地最大值归约；同一目标被重复索引时，原值与所有来源值共同归约。也可使用同名 ``TN`` 方法。

   :param input: 输入张量
   :type input: adnn.TN
   :param index: 整数、切片、整数数组、布尔掩码或其元组
   :param val: 参与最大值归约的右值
   :return: 归约后的新张量，支持梯度及 JVP；不支持复数
   :rtype: adnn.TN

.. function:: adnn.minat(input, index, val)

   按 NumPy 风格索引执行非原地最小值归约；同一目标被重复索引时，原值与所有来源值共同归约。也可使用同名 ``TN`` 方法。

   :param input: 输入张量
   :type input: adnn.TN
   :param index: 整数、切片、整数数组、布尔掩码或其元组
   :param val: 参与最小值归约的右值
   :return: 归约后的新张量，支持梯度及 JVP；不支持复数
   :rtype: adnn.TN

.. function:: adnn.index_select(input, dim, index, *, out=None)

   沿指定维度按一维整数索引选择元素。

   :param input: 输入张量
   :type input: adnn.TN
   :param dim: 选择维度，支持负数
   :type dim: int
   :param index: 一维整数索引张量
   :type index: adnn.TN
   :param out: 可选输出张量，仅关键字参数；使用时不支持自动微分
   :type out: adnn.TN, optional
   :return: 选择后的张量，其 ``dim`` 维长度等于索引长度
   :rtype: adnn.TN

.. function:: adnn.masked_select(input, mask, *, out=None)

   按可广播到输入形状的布尔掩码选择元素。

   :param input: 输入张量
   :type input: adnn.TN
   :param mask: 布尔掩码张量
   :type mask: adnn.TN
   :param out: 可选输出张量，仅关键字参数；使用时不支持自动微分
   :type out: adnn.TN, optional
   :return: 按行主序排列的选中元素组成的一维张量
   :rtype: adnn.TN

.. function:: adnn.take(input, index)

   将输入按行主序视为一维数据，并按索引取值。

   :param input: 输入张量
   :type input: adnn.TN
   :param index: 任意形状的整数索引张量
   :type index: adnn.TN
   :return: 形状与 ``index`` 相同的张量
   :rtype: adnn.TN

.. function:: adnn.unfold(tensor_obj, dimension, size, step=None)

   将指定维度展开为连续窗口切片，并在末尾追加窗口大小维度。

   :param tensor_obj: 输入张量
   :type tensor_obj: adnn.TN
   :param dimension: 要展开的维度
   :type dimension: int
   :param size: 窗口大小
   :type size: int
   :param step: 窗口步长；None 表示使用 ``size``
   :type step: int, optional
   :return: 展开后的张量
   :rtype: adnn.TN

.. function:: adnn.fold(tensor_obj, dimension, size, step=None, output_size=None)

   将 ``unfold`` 产生的窗口维度折叠回指定维度，重叠位置累加。

   :param tensor_obj: 窗口展开后的输入张量
   :type tensor_obj: adnn.TN
   :param dimension: 要折叠的维度
   :type dimension: int
   :param size: 原窗口大小
   :type size: int
   :param step: 原窗口步长；None 表示使用 ``size``
   :type step: int, optional
   :param output_size: 折叠后的目标维度大小；None 时按窗口数量、步长和窗口大小计算
   :type output_size: int, optional
   :return: 折叠后的张量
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

.. function:: adnn.split(input, split_size_or_sections, dim=0)

   将张量按每段大小或拆分位置拆分为多个子张量。

   :param input: 输入张量
   :type input: adnn.TN
   :param split_size_or_sections: 每段大小，或各段大小/拆分位置的整数列表
   :type split_size_or_sections: int 或整数列表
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

.. method:: adnn.TN.__add__(right_obj)

   张量加法运算符，等价于 `+`。

   :param right_obj: 另一个张量或标量值
   :type right_obj: adnn.TN 或 int 或 float 或 complex
   :return: 加法结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__radd__(left_obj)

   反向张量加法运算符，当左操作数不是张量时使用。

   :param left_obj: 非张量左操作数
   :type left_obj: int 或 float 或 complex
   :return: 加法结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__sub__(right_obj)

   张量减法运算符，等价于 `-`。

   :param right_obj: 另一个张量或标量值
   :type right_obj: adnn.TN 或 int 或 float 或 complex
   :return: 减法结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__rsub__(left_obj)

   反向张量减法运算符，当左操作数不是张量时使用。

   :param left_obj: 非张量左操作数
   :type left_obj: int 或 float 或 complex
   :return: 减法结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__mul__(right_obj)

   张量乘法运算符，等价于 `*`。

   :param right_obj: 另一个张量或标量值
   :type right_obj: adnn.TN 或 int 或 float 或 complex
   :return: 乘法结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__rmul__(left_obj)

   反向张量乘法运算符，当左操作数不是张量时使用。

   :param left_obj: 非张量左操作数
   :type left_obj: int 或 float 或 complex
   :return: 乘法结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__matmul__(right_obj)

   张量矩阵乘法运算符，等价于 `@`。

   :param right_obj: 另一个张量
   :type right_obj: adnn.TN
   :return: 矩阵乘法结果张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果任一操作数是标量

.. method:: adnn.TN.__rmatmul__(left_obj)

   反向张量矩阵乘法运算符，当左操作数不是张量时使用。

   :param left_obj: 非张量左操作数
   :type left_obj: int 或 float 或 complex
   :return: 矩阵乘法结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__truediv__(right_obj)

   张量除法运算符，等价于 `/`。

   :param right_obj: 另一个张量或标量值
   :type right_obj: adnn.TN 或 int 或 float 或 complex
   :return: 除法结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__rtruediv__(left_obj)

   反向张量除法运算符，当左操作数不是张量时使用。

   :param left_obj: 非张量左操作数
   :type left_obj: int 或 float 或 complex
   :return: 除法结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__pow__(right_obj)

   张量幂运算符，等价于 `**`。

   :param right_obj: 指数张量或标量值
   :type right_obj: adnn.TN 或 int 或 float 或 complex
   :return: 幂运算结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__rpow__(left_obj)

   反向张量幂运算符，当左操作数不是张量时使用。

   :param left_obj: 非张量左操作数
   :type left_obj: int 或 float 或 complex
   :return: 幂运算结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__pos__()

   张量正号运算符，等价于 `+`。

   :return: 原张量
   :rtype: adnn.TN

.. method:: adnn.TN.__neg__()

   张量负号运算符，等价于 `-`。

   :return: 取负结果张量
   :rtype: adnn.TN

比较运算符
``````````

.. method:: adnn.TN.__lt__(other)

   张量小于运算符，等价于 `<`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN
   :raises TypeError: 如果other是None

.. method:: adnn.TN.__le__(other)

   张量小于等于运算符，等价于 `<=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN
   :raises TypeError: 如果other是None

.. method:: adnn.TN.__gt__(other)

   张量大于运算符，等价于 `>`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN
   :raises TypeError: 如果other是None

.. method:: adnn.TN.__ge__(other)

   张量大于等于运算符，等价于 `>=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN
   :raises TypeError: 如果other是None

.. method:: adnn.TN.__eq__(other)

   张量等于运算符，等价于 `==`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__ne__(other)

   张量不等于运算符，等价于 `!=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 布尔结果张量
   :rtype: adnn.TN

位运算符
````````

.. method:: adnn.TN.__and__(other)

   张量按位与运算符，等价于 `&`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位与结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__or__(other)

   张量按位或运算符，等价于 `|`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位或结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__xor__(other)

   张量按位异或运算符，等价于 `^`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位异或结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__invert__()

   张量按位取反运算符，等价于 `~`。

   :return: 按位取反结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__lshift__(other)

   张量左移位运算符，等价于 `<<`。

   :param other: 移位位数
   :type other: adnn.TN 或 int
   :return: 左移位结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__rshift__(other)

   张量右移位运算符，等价于 `>>`。

   :param other: 移位位数
   :type other: adnn.TN 或 int
   :return: 右移位结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__rand__(other)

   反射张量按位与运算符，等价于 `other & tensor`，左操作数为标量时调用。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位与结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__ror__(other)

   反射张量按位或运算符，等价于 `other | tensor`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位或结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__rxor__(other)

   反射张量按位异或运算符，等价于 `other ^ tensor`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int
   :return: 按位异或结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__rlshift__(other)

   反射张量左移位运算符，等价于 `other << tensor`。

   :param other: 移位位数
   :type other: adnn.TN 或 int
   :return: 左移位结果张量
   :rtype: adnn.TN

.. method:: adnn.TN.__rrshift__(other)

   反射张量右移位运算符，等价于 `other >> tensor`。

   :param other: 移位位数
   :type other: adnn.TN 或 int
   :return: 右移位结果张量
   :rtype: adnn.TN

原地运算符
``````````

.. method:: adnn.TN.__iadd__(other)

   张量原地加法运算符，等价于 `+=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 原地修改后的张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果张量是需要梯度的叶子节点

.. method:: adnn.TN.__isub__(other)

   张量原地减法运算符，等价于 `-=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 原地修改后的张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果张量是需要梯度的叶子节点

.. method:: adnn.TN.__imul__(other)

   张量原地乘法运算符，等价于 `*=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 原地修改后的张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果张量是需要梯度的叶子节点

.. method:: adnn.TN.__itruediv__(other)

   张量原地除法运算符，等价于 `/=`。

   :param other: 另一个张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 原地修改后的张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果张量是需要梯度的叶子节点

.. method:: adnn.TN.__ipow__(other)

   张量原地幂运算符，等价于 `**=`。

   :param other: 指数张量或标量值
   :type other: adnn.TN 或 int 或 float 或 complex
   :return: 原地修改后的张量
   :rtype: adnn.TN
   :raises RuntimeError: 如果张量是需要梯度的叶子节点

数学运算
~~~~~~~~

.. function:: adnn.add(x, y, *, alpha=1)

   逐元素加法，等价于 ``x + alpha * y``；运算符 ``x + y`` 内部调用该函数。

   :param x: 左操作数（张量、数组、序列或标量）
   :param y: 右操作数（张量、数组、序列或标量）
   :param alpha: 右操作数的乘数，关键字参数，默认 1
   :return: 逐元素相加的结果
   :rtype: adnn.TN

.. function:: adnn.sub(x, y, *, alpha=1)

   逐元素减法，等价于 ``x - alpha * y``；运算符 ``x - y`` 内部调用该函数。

   :param x: 被减数（张量、数组、序列或标量）
   :param y: 减数（张量、数组、序列或标量）
   :param alpha: 减数的乘数，关键字参数，默认 1
   :return: 逐元素相减的结果
   :rtype: adnn.TN

.. function:: adnn.mul(x, y)

   逐元素乘法，等价于 ``x * y``。

   :param x: 左操作数（张量、数组、序列或标量）
   :param y: 右操作数（张量、数组、序列或标量）
   :return: 逐元素相乘的结果
   :rtype: adnn.TN

.. function:: adnn.div(x, y)

   逐元素真除法，等价于 ``x / y``。

   :param x: 被除数（张量、数组、序列或标量）
   :param y: 除数（张量、数组、序列或标量）
   :return: 逐元素相除的结果
   :rtype: adnn.TN

.. function:: adnn.floor_divide(x, y)

   逐元素向下取整除法，等价于 ``x // y``。与 PyTorch 一致，该运算不提供反向梯度。

   :param x: 被除数（张量、数组、序列或标量）
   :param y: 除数（张量、数组、序列或标量）
   :return: 逐元素向下取整除法的结果
   :rtype: adnn.TN

.. function:: adnn.remainder(x, y)

   逐元素取余，等价于 ``x % y``，余数符号与除数一致。

   :param x: 被除数（张量、数组、序列或标量）
   :param y: 除数（张量、数组、序列或标量）
   :return: 逐元素取余的结果
   :rtype: adnn.TN

.. function:: adnn.matmul(x, y)

   两个张量的矩阵乘法。

   :param x: 第一个张量
   :type x: adnn.TN
   :param y: 第二个张量
   :type y: adnn.TN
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

.. function:: adnn.batch_outer(x, y)

   计算批量向量的外积，输入最后一维为向量，批次维度必须一致。

   :param x: 形状为 (..., M) 的输入张量
   :type x: adnn.TN
   :param y: 形状为 (..., N) 的输入张量
   :type y: adnn.TN
   :return: 形状为 (..., M, N) 的批量外积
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

.. method:: adnn.TN.argmax(dim=None, keepdim=False)

   计算跨维度元素的最大值索引。

   :param dim: 要查找最大值索引的维度；None 表示在展平后的张量中查找
   :type dim: int, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :return: 最大值索引
   :rtype: adnn.TN

.. method:: adnn.TN.argmin(dim=None, keepdim=False)

   计算跨维度元素的最小值索引。

   :param dim: 要查找最小值索引的维度；None 表示在展平后的张量中查找
   :type dim: int, optional
   :param keepdim: 是否保持缩减的维度
   :type keepdim: bool, optional
   :return: 最小值索引
   :rtype: adnn.TN

.. function:: adnn.neg(x)

   逐元素取负，等价于 ``-x``。

   布尔张量不支持取负（抛 ``NotImplementedError``）；无符号整型按位宽回绕并保持 dtype。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 逐元素取负的结果
   :rtype: adnn.TN

.. function:: adnn.neg_(x)

   就地取负（等价于 ``torch.neg_``）：直接修改输入张量并返回它本身。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 修改后的输入张量（与输入是同一对象）
   :rtype: adnn.TN
   :raises RuntimeError: 输入是需要梯度的叶子节点
   :raises NotImplementedError: 输入是布尔张量

.. function:: adnn.positive(x)

   逐元素取正，返回输入张量本身，等价于 ``+x``。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 输入张量
   :rtype: adnn.TN

.. function:: adnn.abs_(x)

   就地取绝对值（等价于 ``torch.abs_``）：直接修改输入张量并返回它本身。

   :param x: 输入张量
   :type x: adnn.TN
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

.. function:: adnn.conj(x)

   计算输入的逐元素复数共轭；实数的共轭为其自身。

   :param x: TN、NumPy/CuPy 数组或 Python 数值
   :return: 与输入类型对应的共轭结果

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

.. function:: adnn.arcsin(x)

   计算每个元素的反正弦，等价于 ``asin(x)``。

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

.. function:: adnn.arccos(x)

   计算每个元素的反余弦，等价于 ``acos(x)``。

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

.. function:: adnn.arctan(x)

   计算每个元素的反正切，等价于 ``atan(x)``。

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

   :param input: y 坐标张量
   :type input: adnn.TN
   :param other: x 坐标张量或标量
   :type other: adnn.TN 或 float
   :return: 弧度制角度，取值范围 (-π, π]
   :rtype: adnn.TN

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

.. function:: adnn.diagonal(input, offset=0, dim1=0, dim2=1)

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
   :return: 广播后的张量元组
   :rtype: tuple of adnn.TN

.. function:: adnn.repeat(input, repeats)

   按各维度指定的次数重复整个张量。

   :param input: 输入张量
   :type input: adnn.TN
   :param repeats: 各维度的重复次数，可传入整数序列
   :type repeats: int 或整数序列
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

.. function:: adnn.lt(x, y)

   逐元素小于比较，等价于 ``x < y``。

   :param x: 左操作数
   :param y: 右操作数
   :return: 布尔张量
   :rtype: adnn.TN

.. function:: adnn.le(x, y)

   逐元素小于等于比较，等价于 ``x <= y``。

   :param x: 左操作数
   :param y: 右操作数
   :return: 布尔张量
   :rtype: adnn.TN

.. function:: adnn.gt(x, y)

   逐元素大于比较，等价于 ``x > y``。

   :param x: 左操作数
   :param y: 右操作数
   :return: 布尔张量
   :rtype: adnn.TN

.. function:: adnn.ge(x, y)

   逐元素大于等于比较，等价于 ``x >= y``。

   :param x: 左操作数
   :param y: 右操作数
   :return: 布尔张量
   :rtype: adnn.TN

.. function:: adnn.eq(x, y)

   逐元素相等比较，等价于 ``x == y``。

   :param x: 左操作数
   :param y: 右操作数
   :return: 布尔张量
   :rtype: adnn.TN

.. function:: adnn.ne(x, y)

   逐元素不等比较，等价于 ``x != y``。

   :param x: 左操作数
   :param y: 右操作数
   :return: 布尔张量
   :rtype: adnn.TN

.. function:: adnn.bitwise_and(x, y)

   逐元素按位与，等价于 ``x & y``。

   :param x: 左操作数
   :param y: 右操作数
   :return: 按位与结果
   :rtype: adnn.TN

.. function:: adnn.bitwise_or(x, y)

   逐元素按位或，等价于 ``x | y``。

   :param x: 左操作数
   :param y: 右操作数
   :return: 按位或结果
   :rtype: adnn.TN

.. function:: adnn.bitwise_xor(x, y)

   逐元素按位异或，等价于 ``x ^ y``。

   :param x: 左操作数
   :param y: 右操作数
   :return: 按位异或结果
   :rtype: adnn.TN

.. function:: adnn.bitwise_not(x)

   逐元素按位取反，等价于 ``~x``。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 按位取反的结果
   :rtype: adnn.TN

.. function:: adnn.bitwise_left_shift(x, y)

   逐元素左移，等价于 ``x << y``。

   :param x: 左操作数
   :param y: 位移位数
   :return: 左移结果
   :rtype: adnn.TN

.. function:: adnn.bitwise_right_shift(x, y)

   逐元素右移，等价于 ``x >> y``。

   :param x: 左操作数
   :param y: 位移位数
   :return: 右移结果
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

.. function:: adnn.logical_not(x)

   逐元素计算逻辑非，非零值视为 True。

   :param x: 输入张量
   :type x: adnn.TN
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

.. function:: adnn.clamp_(input, min=None, max=None)

   原地将输入张量的元素限制在指定范围内，并返回输入张量自身。

   :param input: 要原地修改的张量
   :type input: adnn.TN
   :param min: 最小值，标量或张量；None 表示不限制最小值
   :param max: 最大值，标量或张量；None 表示不限制最大值
   :return: 原地修改后的输入张量
   :rtype: adnn.TN
   :raises RuntimeError: 输入是需要梯度的叶子节点

.. function:: adnn.setat_(input, index, val)

   原地执行 ``input[index] = val``，返回输入张量。

   :param input: 要修改的张量
   :param index: NumPy 风格索引或其元组
   :param val: 写入值，须可广播到选中区域
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.addat_(input, index, val)

   原地执行 ``input[index] += val``，重复索引的值累加。

   :param input: 要修改的张量
   :param index: NumPy 风格索引或其元组
   :param val: 要加到选中区域的值
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.subat_(input, index, val)

   原地执行 ``input[index] -= val``。

   :param input: 要修改的张量
   :param index: NumPy 风格索引或其元组
   :param val: 要减去的值
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.mulat_(input, index, val)

   原地执行 ``input[index] *= val``。

   :param input: 要修改的张量
   :param index: NumPy 风格索引或其元组
   :param val: 选中区域的乘数
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.divat_(input, index, val)

   原地执行 ``input[index] /= val``。

   :param input: 要修改的张量
   :param index: NumPy 风格索引或其元组
   :param val: 选中区域的除数
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.powat_(input, index, val)

   原地执行 ``input[index] **= val``。

   :param input: 要修改的张量
   :param index: NumPy 风格索引或其元组
   :param val: 选中区域的指数
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.floordivat_(input, index, val)

   原地执行 ``input[index] //= val``；该运算不可微。

   :param input: 要修改的张量
   :param index: NumPy 风格索引或其元组
   :param val: 选中区域的除数
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.modat_(input, index, val)

   原地执行 ``input[index] %= val``。

   :param input: 要修改的张量
   :param index: NumPy 风格索引或其元组
   :param val: 选中区域的除数
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.index_put_(input, indices, values, accumulate=False)

   按索引元组原地写入 ``values``；``accumulate=False`` 时覆盖，为 True 时累加重复索引。

   :param input: 要修改的张量
   :type input: adnn.TN
   :param indices: 整数索引张量、布尔掩码张量或其元组
   :param values: 写入值，须可广播到选中区域
   :param accumulate: 是否累加而非覆盖
   :type accumulate: bool, optional
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.scatter_(input, dim, index, src=None, *, value=None)

   沿指定维度将来源张量或标量值原地写入输入张量。

   :param input: 要修改的张量
   :type input: adnn.TN
   :param dim: 写入维度
   :type dim: int
   :param index: 索引张量
   :type index: adnn.TN
   :param src: 来源张量，与 ``value`` 互斥
   :type src: adnn.TN, optional
   :param value: 标量写入值，仅关键字参数，与 ``src`` 互斥
   :return: 原地修改后的张量
   :rtype: adnn.TN

.. function:: adnn.scatter_add_(input, dim, index, src)

   沿指定维度将 ``src`` 原地累加到输入张量，重复索引全部累加。

   :param input: 要修改的张量
   :type input: adnn.TN
   :param dim: 写入维度
   :type dim: int
   :param index: 索引张量
   :type index: adnn.TN
   :param src: 来源张量
   :type src: adnn.TN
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
.. function:: adnn.from_numpy(arr)

   将 NumPy 数组转换为共享底层内存的 adnn 张量。

   :param arr: 输入 NumPy 数组
   :type arr: numpy.ndarray
   :return: adnn 张量
   :rtype: adnn.TN

.. method:: adnn.TN.item()

   将仅含一个元素的张量转换为 Python 标量。

   :return: Python 标量
   :rtype: int, float, complex
   :raises RuntimeError: 张量包含多个元素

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

   :param args: 位置参数；支持目标 device、dtype，或另一个以其 dtype 和 device 为目标的张量
   :param kwargs: 关键字参数；支持 dtype、device、non_blocking 和 copy。non_blocking 控制 CPU→GPU 是否异步，copy=True 强制返回副本
   :return: 转换后的张量；若目标 dtype 和 device 均未变化且 copy=False，返回张量自身
   :rtype: adnn.TN

.. method:: adnn.TN.type(dtype=None, non_blocking=False)

   返回或转换张量的数据类型。

   :param dtype: 数据类型，如果为None则返回当前数据类型
   :type dtype: dtype, optional
   :param non_blocking: 转换为其他设备时是否允许异步复制
   :type non_blocking: bool, optional
   :return: 如果dtype为None返回当前数据类型，否则返回转换后的张量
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

.. method:: adnn.TN.clone()

   返回具有独立内存的张量副本，并保留对原张量的自动微分依赖。

   :return: 张量副本
   :rtype: adnn.TN

.. method:: adnn.TN.copy()

   返回张量的副本，不共享内存，也不依赖原张量。

   :return: 张量副本
   :rtype: adnn.TN

.. method:: adnn.TN.detach()

   返回与原张量共享数据但断开计算图的新张量。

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

.. function:: adnn.is_float(dtype)

   检查数据类型是否为浮点类型。

   :param dtype: 要检查的数据类型
   :type dtype: numpy.dtype
   :return: 是否为浮点类型
   :rtype: bool

.. function:: adnn.is_complex(dtype)

   检查数据类型是否为复数类型。

   :param dtype: 要检查的数据类型
   :type dtype: numpy.dtype
   :return: 是否为复数类型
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

.. class:: adnn.cuda.Device(type, index=None)

   表示一个设备（CPU或CUDA GPU）。

   :param type: 设备类型、设备字符串或 CUDA 设备索引；支持 'cpu'、'cuda'、'cuda:0' 等形式
   :type type: str 或 int 或 Device
   :param index: 可选的 CUDA 设备索引；设备类型为 'cuda' 且未提供时使用当前 CUDA 设备
   :type index: int, optional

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

      :param exc_type: 异常类型
      :param exc_val: 异常值
      :param exc_tb: 异常回溯对象

   .. method:: __eq__(other)

      与另一个设备比较。

      :param other: 要比较的对象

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

.. function:: adnn.cuda.memory_allocated(device_idx=None)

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

.. function:: adnn.autograd.grad(outputs, inputs, retain_graph=False, grad_outputs=None, create_graph=False, allow_unused=False)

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
   :param retain_graph: 此参数用于PyTorch兼容性，adnn反向传播不依赖于此参数
   :type retain_graph: bool, optional
   :param grad_outputs: 各根对应的初始余切（即初始梯度、上游梯度）。显式余切必须与对应根同形状、同设备；可为单个张量（仅单输出）或与 outputs 等长的序列，序列元素可为 TN 或 None。整体或元素为 None 时该位置隐式使用 1.0，仅对应根为实标量时允许；非标量根必须显式提供余切
   :type grad_outputs: adnn.TN or list/tuple of (adnn.TN or None) or None, optional
   :param create_graph: 是否在梯度计算过程中创建计算图
   :type create_graph: bool, optional
   :param allow_unused: 是否允许未使用的输入
   :type allow_unused: bool, optional
   :return: 对应于输入的梯度张量元组
   :rtype: tuple of adnn.TN

.. function:: adnn.autograd.diff(tensor, *args, create_graph=False)

   计算标量张量对指定变量的高阶偏导数或混合偏导数，也是 ``TN.d`` 的底层实现。

   变量可以为任意形状，同一变量可重复出现以累加求导阶数。结果形状为各变量形状按求导顺序扁平拼接。

   :param tensor: 待求导的标量张量，必须 ``requires_grad=True``
   :type tensor: adnn.TN
   :param args: 导数规格；每项为变量 TN（一阶）或二元组 (TN, k)（k 阶，k >= 1），两种形式可混用
   :param create_graph: 是否追踪结果的计算图，以支持继续高阶微分；仅关键字参数
   :type create_graph: bool, optional
   :return: 高阶偏导数或混合偏导数张量
   :rtype: adnn.TN
   :raises ValueError: ``tensor`` 非标量或未启用梯度，或 ``args`` 含非法项

.. function:: adnn.autograd.gradcheck(func, inputs, *, eps=1e-06, atol=1e-05, rtol=0.001, raise_exception=True, nondet_tol=0.0, check_undefined_grad=True, check_grad_dtypes=False, check_batched_grad=False, check_batched_forward_grad=False, check_forward_ad=False, check_backward_ad=True, fast_mode=False, masked=None)

   通过逐元素比较中心差分数值 Jacobian 与自动求导的解析 Jacobian，验证函数梯度。

   ``inputs`` 必须为启用梯度的 float64 实值张量或其序列；多输出会逐输出元素检查。

   :param func: 要验证的函数，返回单个张量或多输出元组/列表
   :type func: callable
   :param inputs: 输入张量或其序列，必须 ``requires_grad=True`` 且为 float64
   :type inputs: adnn.TN 或 adnn.TN 的序列
   :param eps: 中心差分扰动步长，仅关键字参数
   :type eps: float, optional
   :param atol: 绝对误差容限，仅关键字参数
   :type atol: float, optional
   :param rtol: 相对误差容限，仅关键字参数
   :type rtol: float, optional
   :param raise_exception: 检查失败时是否抛出 RuntimeError
   :type raise_exception: bool, optional
   :param nondet_tol: 非确定性容限；绝对误差小于该值时视为通过
   :type nondet_tol: float, optional
   :param check_undefined_grad: 解析梯度为 None 时是否按零梯度参与比较
   :type check_undefined_grad: bool, optional
   :param check_grad_dtypes: 是否额外校验解析梯度的 dtype 与输入一致
   :type check_grad_dtypes: bool, optional
   :param check_batched_grad: 批量梯度检查；当前置 True 会抛出 NotImplementedError
   :type check_batched_grad: bool, optional
   :param check_batched_forward_grad: 批量前向梯度检查；当前置 True 会抛出 NotImplementedError
   :type check_batched_forward_grad: bool, optional
   :param check_forward_ad: 前向模式检查；当前置 True 会抛出 NotImplementedError
   :type check_forward_ad: bool, optional
   :param check_backward_ad: 是否执行反向模式检查；当前仅支持 True
   :type check_backward_ad: bool, optional
   :param fast_mode: 是否用随机方向投影比较 ``v^T(Ju)`` 与 ``(v^T J)u``，以减少数值前向次数
   :type fast_mode: bool, optional
   :param masked: 稀疏张量掩码检查；当前非 None 会抛出 NotImplementedError
   :return: 检查通过返回 True；失败且 ``raise_exception=False`` 时返回 False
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

   :param func: 可微函数，输出为 0 维张量；``has_aux=True`` 时返回 ``(value, aux)``
   :param argnums: 求导参数位置，int 或 tuple[int, ...]，默认 0
   :param has_aux: 是否同时返回辅助输出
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

   :param func: 可微函数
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

   :param func: 待计算 Jacobian 的函数
   :param argnums: 求导参数位置，int 或 tuple[int, ...]，默认 0；多位置时返回元组
   :param has_aux: 关键字参数。为 True 时返回 ``(jacobian, aux)``
   :param chunk_size: 关键字参数。每次处理的输出基向量个数，None 表示一次处理全部

.. function:: adnn.func.jacfwd(func, argnums=0, has_aux=False, *, randomness='error')

   返回计算 Jacobian 矩阵的函数（前向模式），基于 ``adnn.func.jvp``：primal 图只
   记录一次，每个输入基向量复用该图重新传播 one-hot tangent。

   :param func: 待计算 Jacobian 的函数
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

   :param func: 待向量化映射的函数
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

.. function:: adnn.no_grad(func=None)

   上下文管理器，用于禁用梯度计算。在这个上下文中的操作不会被记录在计算图中，也可作为装饰器使用。

   :param func: 作为装饰器时传入的可调用对象
   :type func: callable, optional

.. function:: adnn.enable_grad(func=None)

   上下文管理器，用于启用梯度计算，也可作为装饰器使用。

   :param func: 作为装饰器时传入的可调用对象
   :type func: callable, optional

.. function:: adnn.set_grad_enabled(mode=True, func=None)

   上下文管理器，根据 mode 参数启用或禁用梯度计算，也可作为装饰器使用。

   :param mode: 启用梯度计算为 True，禁用为 False
   :type mode: bool, optional
   :param func: 作为装饰器时传入的可调用对象
   :type func: callable, optional

线性代数模块
------------

``adnn.linalg`` 模块提供了各种线性代数运算，包括矩阵乘法、分解、求解等。

矩阵运算
~~~~~~~~

.. function:: adnn.linalg.matmul(A, B, *, out=None)

   计算两个张量的矩阵乘积。

   :param A: 第一个输入张量
   :type A: adnn.TN
   :param B: 第二个输入张量
   :type B: adnn.TN
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: 矩阵乘积结果
   :rtype: adnn.TN

.. function:: adnn.linalg.cross(input, other, *, dim=-1, out=None)

   计算两个张量的叉积（向量积）。

   :param input: 第一个输入张量
   :type input: adnn.TN
   :param other: 第二个输入张量
   :type other: adnn.TN
   :param dim: 计算叉积的维度，仅关键字参数，默认为-1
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

.. function:: adnn.linalg.svd(A, full_matrices=True, driver=None, out=None)

   计算矩阵的奇异值分解（SVD）。

   :param A: 输入矩阵
   :type A: adnn.TN
   :param full_matrices: 是否返回完整的U和Vh矩阵
   :type full_matrices: bool, optional
   :param driver: CUDA 后端驱动选择；当前仅为兼容保留并忽略
   :type driver: str, optional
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

.. function:: adnn.linalg.eig(A, *, out=None)

   计算方阵的特征值和特征向量。

   :param A: 输入方阵
   :type A: adnn.TN
   :param out: 可选的输出张量元组，元素个数与返回值一致（顺序为 (eigenvalues, eigenvectors)）；每个元素必须是 ``adnn.TN`` 且形状、dtype、device 与对应结果一致；传入时结果写入这些张量并原样返回该元组。任一输入或 out 元素需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: tuple of adnn.TN, optional
   :return: (特征值, 特征向量)元组
   :rtype: tuple

.. function:: adnn.linalg.eigh(A, *, UPLO='L', out=None)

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

.. function:: adnn.linalg.lu(A, *, pivot=True, out=None)

   计算矩阵的LU分解。

   :param A: 输入矩阵
   :type A: adnn.TN
   :param pivot: 是否进行主元选取
   :type pivot: bool, optional
   :param out: 可选的输出张量元组，元素个数与返回值一致（顺序为 (P, L, U)）；每个元素必须是 ``adnn.TN`` 且形状、dtype、device 与对应结果一致；传入时结果写入这些张量并原样返回该元组。任一输入或 out 元素需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: tuple of adnn.TN, optional
   :return: (P, L, U)元组
   :rtype: tuple

.. function:: adnn.linalg.solve(A, B, *, left=True, out=None)

   求解线性方程组 ``A·X = B``（``left=True``）或 ``X·A = B``（``left=False``），支持批量广播。

   :param A: 系数矩阵，形状为 ``(*, n, n)``
   :type A: adnn.TN
   :param B: 右侧向量或矩阵，dtype 与 A 一致
   :type B: adnn.TN
   :param left: 是否求解左乘方程，仅关键字参数
   :type left: bool, optional
   :param out: 可选的输出张量。必须是 ``adnn.TN``，且形状、dtype、device 与计算结果一致；传入时计算结果写入该张量并返回该张量本身。任一输入或 out 自身需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: adnn.TN, optional
   :return: 解向量或矩阵
   :rtype: adnn.TN

.. function:: adnn.linalg.solve_triangular(A, B, *, upper=False, unit_diagonal=False)

   求解批量三角线性方程组 ``A·X = B``，结果与 B 同形，支持自动微分。

   :param A: 形状为 (..., n, n) 的三角系数矩阵
   :type A: adnn.TN
   :param B: 形状为 (..., n, p) 的右端项矩阵
   :type B: adnn.TN
   :param upper: A 是否按上三角矩阵处理；False 表示下三角，仅关键字参数
   :type upper: bool, optional
   :param unit_diagonal: 是否忽略 A 的对角线并按 1 处理，仅关键字参数
   :type unit_diagonal: bool, optional
   :return: 方程组的解 X
   :rtype: adnn.TN

.. function:: adnn.linalg.qr(A, mode='reduced', *, out=None)

   计算矩阵的QR分解。

   :param A: 输入矩阵
   :type A: adnn.TN
   :param mode: 分解模式，'reduced'或'complete'
   :type mode: str, optional
   :param out: 可选的输出张量元组，元素个数与返回值一致（顺序为 (Q, R)）；每个元素必须是 ``adnn.TN`` 且形状、dtype、device 与对应结果一致；传入时结果写入这些张量并原样返回该元组。任一输入或 out 元素需要梯度时不支持该参数（抛出 RuntimeError）。
   :type out: tuple of adnn.TN, optional
   :return: (Q, R)元组
   :rtype: tuple

.. function:: adnn.linalg.cholesky(input, upper=False, *, out=None)

   计算正定矩阵的Cholesky分解。

   :param input: 输入实对称或 Hermitian 正定矩阵
   :type input: adnn.TN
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

   .. method:: parameters(recurse=True)

      获取所有可训练参数。

      :param recurse: 是否递归包含子模块的参数
      :type recurse: bool, optional
      :return: 参数迭代器
      :rtype: iterator of adnn.nn.Parameter

   .. method:: register_buffer(name, a_tensor, persistent=True)

      向模块注册缓冲区。

      :param name: 缓冲区名称
      :type name: str
      :param a_tensor: 要注册的 ``adnn.TN`` 或 ``None``
      :param persistent: 是否将缓冲区包含在 ``state_dict()`` 中。为 ``False`` 时仍可正常访问和加载属性，但保存时省略该键；加载时该键不是必需项，显式提供会被报告为多余键
      :type persistent: bool, optional

   .. method:: get_extra_state()

      返回要包含在 ``state_dict()`` 中的额外状态，默认不保存任何状态。

      子类可覆盖此方法以保存任意可序列化对象，并应同时覆盖 ``set_extra_state()``。
      覆盖后，即使返回 ``None``，也会以 ``<prefix>_extra_state`` 为键保存。

      :return: 额外状态
      :rtype: Any

   .. method:: set_extra_state(state)

      设置从 ``state_dict`` 加载的额外状态，默认实现忽略该状态。

      子类覆盖此方法后，对应的 ``_extra_state`` 键会成为加载时的必需键。

      :param state: 要恢复的额外状态
      :type state: Any

   .. method:: state_dict(destination=None, prefix='', keep_vars=False)

      返回包含参数、持久化缓冲区及额外状态的有序状态字典，并递归处理子模块。

      :param destination: 可选目标字典；为 ``None`` 时创建新的 ``OrderedDict``
      :param prefix: 添加到状态键前面的前缀
      :type prefix: str
      :param keep_vars: 为 ``True`` 时保留原参数和缓冲区对象；默认为 ``False``，返回脱离计算图但仍共享底层存储的 ``TN``
      :type keep_vars: bool
      :return: 状态字典
      :rtype: collections.OrderedDict

   .. method:: load_state_dict(state_dict, strict=True, assign=False)

      将状态字典加载到当前模块及其子模块。

      :param state_dict: 状态 Mapping；值支持 ``TN``、NumPy 数组和 CuPy 数组
      :param strict: 是否严格要求状态键完全匹配。为 ``False`` 时返回缺失键和多余键，但类型、形状、复制及 extra-state setter 错误仍会抛出
      :type strict: bool
      :param assign: 为 ``True`` 时替换参数和缓冲区对象，采用输入的 dtype/device，并保留目标参数的 ``requires_grad``；默认为 ``False``，原地复制并保留目标对象属性
      :type assign: bool
      :return: 包含 ``missing_keys`` 和 ``unexpected_keys`` 的 NamedTuple；两者均为空时显示 ``<All keys matched successfully>``
      :raises TypeError: ``state_dict`` 不是 Mapping
      :raises RuntimeError: 严格模式下存在缺失或多余键，或加载过程中发生类型、形状及复制错误

   .. method:: register_state_dict_pre_hook(hook)

      注册保存当前模块状态前执行的前置钩子。

      钩子签名为 ``hook(module, prefix, keep_vars) -> None``。

      :param hook: 要注册的钩子
      :return: 可用于移除钩子的句柄
      :rtype: RemovableHandle

   .. method:: register_state_dict_post_hook(hook)

      注册当前模块及其子模块保存完成后执行的后置钩子。

      钩子签名为 ``hook(module, state_dict, prefix, local_metadata) -> None``，
      可原地修改状态字典；返回非 ``None`` 会抛出 ``RuntimeError``。

      :param hook: 要注册的钩子
      :return: 可用于移除钩子的句柄
      :rtype: RemovableHandle

   .. method:: register_load_state_dict_pre_hook(hook)

      注册加载当前模块状态前执行的前置钩子。

      钩子签名为 ``hook(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs) -> None``。
      钩子修改的是加载过程的浅拷贝，不会直接改变调用者的 Mapping。

      :param hook: 要注册的钩子
      :return: 可用于移除钩子的句柄
      :rtype: RemovableHandle

   .. method:: register_load_state_dict_post_hook(hook)

      注册当前模块及其子模块加载完成后执行的后置钩子。

      钩子签名为 ``hook(module, incompatible_keys) -> None``，可原地修改
      ``missing_keys`` 和 ``unexpected_keys``，从而影响最终严格检查；
      返回非 ``None`` 会抛出 ``AssertionError``。

      :param hook: 要注册的钩子
      :return: 可用于移除钩子的句柄
      :rtype: RemovableHandle

.. class:: adnn.nn.Parameter(data=None, requires_grad=True)

   可训练参数类，用于存储模型参数。

   :param data: 参数张量，或为 ``None`` 以创建空参数
   :type data: adnn.TN, optional
   :param requires_grad: 是否跟踪梯度
   :type requires_grad: bool, optional

.. class:: adnn.nn.RemovableHandle(hook_dict)

   模块钩子注册返回的可移除句柄。

   :param hook_dict: 存储钩子的字典
   :type hook_dict: dict

   .. method:: remove()

      从对应字典中移除该钩子；句柄不存在时不执行操作。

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

.. class:: adnn.nn.Linear(in_features, out_features, bias=True, device=None, dtype=None)

   全连接线性层。默认使用 ``kaiming_uniform_(weight, a=sqrt(5))`` 初始化权重；
   若启用偏置，则在 ``[-1 / sqrt(in_features), 1 / sqrt(in_features)]`` 上按均匀分布初始化。

   :param in_features: 输入特征数量
   :type in_features: int
   :param out_features: 输出特征数量
   :type out_features: int
   :param bias: 是否包含偏置项
   :type bias: bool, optional
   :param device: 参数所在的设备
   :type device: str, int, Device, optional
   :param dtype: 参数的数据类型
   :type dtype: numpy.dtype, optional

.. class:: adnn.nn.KANLinear(in_features, out_features, grid_size=5, spline_order=3, scale_noise=0.1, scale_base=1.0, scale_spline=1.0, enable_standalone_scale_spline=True, base_activation=SiLU, grid_eps=0.02, grid_range=[-1, 1])

   Kolmogorov-Arnold 网络的基本线性层，以可学习 B 样条路径和基函数路径计算输出。

   :param in_features: 输入特征维度
   :param out_features: 输出特征维度
   :param grid_size: 网格大小，控制 B 样条分段数
   :param spline_order: B 样条阶数
   :param scale_noise: 初始化时的噪声缩放系数
   :param scale_base: 基函数权重缩放系数
   :param scale_spline: 样条权重缩放系数
   :param enable_standalone_scale_spline: 是否启用独立的样条缩放
   :param base_activation: 基函数激活类，默认为 SiLU
   :param grid_eps: 网格更新插值系数
   :param grid_range: 网格取值范围

.. class:: adnn.nn.KAN(layers_hidden, grid_size=5, spline_order=3, scale_noise=0.1, scale_base=1.0, scale_spline=1.0, base_activation=SiLU, grid_eps=0.02, grid_range=[-1, 1])

   由多个 KANLinear 层堆叠而成的多层 Kolmogorov-Arnold 网络。

   :param layers_hidden: 各层维度列表，例如 ``[28*28, 64, 10]``
   :param grid_size: 网格大小
   :param spline_order: B 样条阶数
   :param scale_noise: 初始化时的噪声缩放系数
   :param scale_base: 基函数权重缩放系数
   :param scale_spline: 样条权重缩放系数
   :param base_activation: 基函数激活类，默认为 SiLU
   :param grid_eps: 网格更新插值系数
   :param grid_range: 网格取值范围

卷积层
~~~~~~

所有卷积层均接受无 batch 输入 ``(C_in, *)`` 和有 batch 输入 ``(N, C_in, *)``，输出形式与输入对应。数值 ``padding`` 按零填充处理；``'same'`` 仅允许步长为 1 并保持空间尺寸，``'valid'`` 表示不填充。非零 ``padding_mode`` 会先按指定规则显式填充，再执行零填充卷积。

.. class:: adnn.nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)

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
   :param padding: 数值零填充，或字符串 ``'same'``、``'valid'``
   :type padding: int, tuple 或 str, 可选
   :param dilation: 核元素之间的间隔
   :type dilation: int 或 tuple, 可选
   :param groups: 输入通道与输出通道之间的分组；输入、输出通道数均须能被其整除
   :type groups: int, 可选
   :param bias: 是否使用偏置项
   :type bias: bool, 可选
   :param padding_mode: ``zeros``、``reflect``、``replicate`` 或 ``circular``
   :type padding_mode: str, 可选
   :param device: 参数所在的设备
   :type device: str, int, Device, optional
   :param dtype: 参数的数据类型
   :type dtype: numpy.dtype, optional

.. class:: adnn.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)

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
   :param padding: 数值零填充，或字符串 ``'same'``、``'valid'``
   :type padding: int, tuple 或 str, 可选
   :param dilation: 核元素之间的间隔
   :type dilation: int 或 tuple, 可选
   :param groups: 输入通道与输出通道之间的分组；输入、输出通道数均须能被其整除
   :type groups: int, 可选
   :param bias: 是否使用偏置项
   :type bias: bool, 可选
   :param padding_mode: ``zeros``、``reflect``、``replicate`` 或 ``circular``
   :type padding_mode: str, 可选
   :param device: 参数所在的设备
   :type device: str, int, Device, optional
   :param dtype: 参数的数据类型
   :type dtype: numpy.dtype, optional

.. class:: adnn.nn.Conv3d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)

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
   :param padding: 数值零填充，或字符串 ``'same'``、``'valid'``
   :type padding: int, tuple 或 str, 可选
   :param dilation: 核元素之间的间隔
   :type dilation: int 或 tuple, 可选
   :param groups: 输入通道与输出通道之间的分组；输入、输出通道数均须能被其整除
   :type groups: int, 可选
   :param bias: 是否使用偏置项
   :type bias: bool, 可选
   :param padding_mode: ``zeros``、``reflect``、``replicate`` 或 ``circular``
   :type padding_mode: str, 可选
   :param device: 参数所在的设备
   :type device: str, int, Device, optional
   :param dtype: 参数的数据类型
   :type dtype: numpy.dtype, optional

池化层
~~~~~~

普通池化层均支持无 batch 输入，形状规则与卷积层一致。最大池化使用负无穷填充，返回的索引在每个 ``(N, C)`` 样本的空间维上展平。``ceil_mode`` 会忽略从右侧填充区域开始的窗口。平均池化的 ``count_include_pad`` 只控制显式零填充是否计入分母；为凑齐 ``ceil_mode`` 末尾窗口而添加的隐式填充始终不计入分母。

.. class:: adnn.nn.MaxPool1d(kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False)

   一维最大池化层。

   对一维输入应用最大池化，用于提取序列数据的关键特征并减少数据维度。

   :param kernel_size: 池化窗口大小
   :type kernel_size: int 或 tuple
   :param stride: 池化窗口移动步长
   :type stride: int 或 tuple, 可选
   :param padding: 输入两侧的负无穷填充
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
   :param padding: 输入两侧的负无穷填充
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
   :param padding: 输入两侧的负无穷填充
   :type padding: int 或 tuple, 可选
   :param dilation: 池化窗口元素之间的间隔
   :type dilation: int 或 tuple, 可选
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, 可选
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, 可选

.. class:: adnn.nn.AvgPool1d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True)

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
   :param count_include_pad: 计算平均值时是否包含显式零填充
   :type count_include_pad: bool, 可选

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
   :param count_include_pad: 计算平均值时是否包含显式零填充
   :type count_include_pad: bool, 可选
   :param divisor_override: 指定非零值作为平均分母
   :type divisor_override: int 或 float, 可选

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
   :param count_include_pad: 计算平均值时是否包含显式零填充
   :type count_include_pad: bool, 可选
   :param divisor_override: 指定非零值作为平均分母
   :type divisor_override: int 或 float, 可选

自适应池化层
~~~~~~~~~~~~

所有自适应池化层均支持无 batch 输入。每个空间维的第 ``i`` 个输出区间为 ``[floor(i*L_in/L_out), ceil((i+1)*L_in/L_out))``。``output_size`` 支持整数或列表、元组；二维和三维的各维可为 ``None``，表示继承输入尺寸，一维不支持 ``None``。零长度输出可参与前向计算，但其反向传播会抛出错误。自适应最大池化的索引同样在各样本的空间维上展平。

.. class:: adnn.nn.AdaptiveAvgPool1d(output_size)

   一维自适应平均池化层。

   按目标输出长度划分窗口并对每个通道独立池化。

   :param output_size: 目标输出长度，支持整数或单元素列表、元组，不支持 None
   :type output_size: int, list 或 tuple

.. class:: adnn.nn.AdaptiveAvgPool2d(output_size)

   二维自适应平均池化层。

   按目标空间尺寸划分窗口并将特征图转换为指定尺寸。

   :param output_size: 目标尺寸，支持整数或 (H, W) 列表、元组；各维可为 None 以继承输入尺寸
   :type output_size: int, list 或 tuple

.. class:: adnn.nn.AdaptiveAvgPool3d(output_size)

   三维自适应平均池化层。

   按目标空间尺寸划分窗口并对体积数据逐通道池化。

   :param output_size: 目标尺寸，支持整数或 (D, H, W) 列表、元组；各维可为 None 以继承输入尺寸
   :type output_size: int, list 或 tuple

.. class:: adnn.nn.AdaptiveMaxPool1d(output_size, return_indices=False)

   一维自适应最大池化层。

   按目标输出长度划分窗口并对每个通道独立池化。

   :param output_size: 目标输出长度，支持整数或单元素列表、元组，不支持 None
   :type output_size: int, list 或 tuple
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, 可选

.. class:: adnn.nn.AdaptiveMaxPool2d(output_size, return_indices=False)

   二维自适应最大池化层。

   按目标空间尺寸划分窗口并将特征图转换为指定尺寸。

   :param output_size: 目标尺寸，支持整数或 (H, W) 列表、元组；各维可为 None 以继承输入尺寸
   :type output_size: int, list 或 tuple
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, 可选

.. class:: adnn.nn.AdaptiveMaxPool3d(output_size, return_indices=False)

   三维自适应最大池化层。

   按目标空间尺寸划分窗口并对体积数据逐通道池化。

   :param output_size: 目标尺寸，支持整数或 (D, H, W) 列表、元组；各维可为 None 以继承输入尺寸
   :type output_size: int, list 或 tuple
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, 可选

归一化层
~~~~~~~~

.. class:: adnn.nn.BatchNorm1d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None)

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
   :param device: 参数和缓冲区的设备
   :type device: str, int, Device, optional
   :param dtype: 参数和缓冲区的数据类型
   :type dtype: numpy.dtype, optional

.. class:: adnn.nn.BatchNorm2d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None)

   二维批量归一化层。

   :param num_features: 特征数量
   :type num_features: int
   :param eps: 避免除零的微小值
   :type eps: float, optional
   :param momentum: 运行统计的动量
   :type momentum: float, optional
   :param affine: 是否包含可学习的仿射参数
   :type affine: bool, optional
   :param track_running_stats: 是否跟踪运行均值和方差
   :type track_running_stats: bool, optional
   :param device: 参数和缓冲区的设备
   :type device: str, int, Device, optional
   :param dtype: 参数和缓冲区的数据类型
   :type dtype: numpy.dtype, optional

.. class:: adnn.nn.BatchNorm3d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None)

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
   :param device: 参数和缓冲区的设备
   :type device: str, int, Device, optional
   :param dtype: 参数和缓冲区的数据类型
   :type dtype: numpy.dtype, optional

.. class:: adnn.nn.LayerNorm(normalized_shape, eps=1e-05, affine=True, bias=True, device=None, dtype=None)

   层归一化层，对指定维度进行归一化处理。

   与 torch.nn.LayerNorm 兼容，对输入张量的指定维度进行归一化，使其具有零均值和单位方差。

   :param normalized_shape: 整数或元组，指定需要归一化的维度
   :type normalized_shape: int 或 tuple
   :param eps: 为避免除零而添加到方差的小值
   :type eps: float, optional
   :param affine: 是否包含可学习的仿射权重 weight；默认 True
   :type affine: bool, optional
   :param bias: 在 affine=True 时是否包含可学习偏置 bias；默认 True，bias=False 时该参数注册为 None
   :type bias: bool, optional
   :param device: 参数和缓冲区的设备
   :type device: optional
   :param dtype: 参数和缓冲区的数据类型
   :type dtype: optional

.. class:: adnn.nn.RMSNorm(normalized_shape, eps=None, elementwise_affine=True, device=None, dtype=None)

   对末尾若干维度执行均方根归一化，不减去均值；可选应用可学习权重，无偏置项。

   :param normalized_shape: 要归一化的末尾维度，整数或整数元组
   :param eps: 加到均方值上以避免除零的小值；None 时使用输入实部 dtype 的机器精度
   :type eps: float 或 None, optional
   :param elementwise_affine: 是否学习逐元素仿射权重
   :type elementwise_affine: bool, optional
   :param device: 参数所在的设备
   :type device: str, int, Device, optional
   :param dtype: 参数的数据类型
   :type dtype: numpy.dtype, optional

.. class:: adnn.nn.Flatten(start_dim=1, end_dim=-1)

   展平张量维度的层，移除从 start_dim 到 end_dim 的所有维度。

   通常用于卷积层之后、全连接层之前，将多维度的卷积结果展平为一维向量。

   :param start_dim: 开始展平的维度
   :type start_dim: int, 可选
   :param end_dim: 结束展平的维度
   :type end_dim: int, 可选

激活函数模块
~~~~~~~~~~~~

.. class:: adnn.nn.ReLU()

   ReLU 激活函数

   应用整流线性单元函数逐元素处理输入，ReLU(x) = max(0, x)

.. class:: adnn.nn.LeakyReLU(alpha=0.01)

   Leaky ReLU 激活函数

   应用带泄漏的整流线性单元函数逐元素处理输入，LeakyReLU(x) = max(x, alpha * x)

   :param alpha: 负数区域的斜率
   :type alpha: float, 可选

.. class:: adnn.nn.RReLU(lower=0.125, upper=0.3333333333333333)

   随机化 Leaky ReLU 激活函数

   应用随机化带泄漏的整流线性单元函数逐元素处理输入

   :param lower: 均匀分布的下限
   :type lower: float, 可选
   :param upper: 均匀分布的上限
   :type upper: float, 可选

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

.. class:: adnn.nn.CELU(alpha=1.0, inplace=False)

   连续可微指数线性单元，负值区域计算 ``alpha * (exp(x / alpha) - 1)``。

   :param alpha: CELU 公式中的缩放系数
   :type alpha: float, optional
   :param inplace: 是否原地执行
   :type inplace: bool, optional

.. class:: adnn.nn.ELU(alpha=1.0, inplace=False)

   指数线性单元，负值区域计算 ``alpha * (exp(x) - 1)``。

   :param alpha: 负值区域的饱和程度系数
   :type alpha: float, optional
   :param inplace: 是否原地执行
   :type inplace: bool, optional

.. class:: adnn.nn.SELU(inplace=False)

   自归一化指数线性单元，使用固定的 alpha 和 scale 保持输出均值与方差稳定。

   :param inplace: 是否原地执行
   :type inplace: bool, optional

.. class:: adnn.nn.SiLU()

   Sigmoid 线性单元（Swish），逐元素计算 ``x * sigmoid(x)``。

.. class:: adnn.nn.SwiGLU(in_features, hidden_features=None, bias=True)

   门控前馈模块，将线性投影分为 gate 和 up 两部分，计算 ``silu(gate) * up``。

   :param in_features: 输入特征维度
   :type in_features: int
   :param hidden_features: 输出特征维度；None 表示使用 ``in_features``
   :type hidden_features: int, optional
   :param bias: 线性投影是否使用偏置
   :type bias: bool, optional

.. class:: adnn.nn.Softmax(dim=-1)

   Softmax 激活函数

   在指定维度上应用 Softmax 函数

   :param dim: 应用 softmax 的维度
   :type dim: int, 可选

.. class:: adnn.nn.LogSoftmax(dim=-1)

   Log-Softmax 激活函数

   在指定维度上应用 Log-Softmax 函数

   :param dim: 应用 log-softmax 的维度
   :type dim: int, 可选

.. class:: adnn.nn.GELU(approximate='none')

   高斯误差线性单元激活函数。``approximate='none'`` 使用精确公式
   ``GELU(x) = x * Φ(x)``；``approximate='tanh'`` 使用 tanh 近似式。

   :param approximate: 计算方式，仅支持 'none' 或 'tanh'，默认 'none'
   :type approximate: str, optional

.. class:: adnn.nn.Softplus(beta=1, threshold=20)

   Softplus 激活函数

   应用 Softplus 激活函数逐元素处理输入，Softplus(x) = (1 / beta) * log(1 + exp(beta * x))

   :param beta: 线性部分的斜率
   :type beta: float, 可选
   :param threshold: 数值稳定性的阈值
   :type threshold: float, 可选

Dropout 层
~~~~~~~~~~

.. class:: adnn.nn.Dropout(p=0.5, inplace=False)

   Dropout 层，用于防止过拟合。

   :param p: 丢弃概率，取值范围为 [0, 1]；p=1 时输出和输入梯度均为零
   :type p: float, optional
   :param inplace: 是否原地操作
   :type inplace: bool, optional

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

.. class:: adnn.nn.Embedding(num_embeddings, embedding_dim, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False, device=None, dtype=None)

   嵌入层，将 int32 或 int64 整数索引转换为密集向量。

   嵌入层是神经网络中处理分类特征和序列数据的基础组件。输入索引越界时抛出 IndexError。

   :param num_embeddings: 嵌入向量的数量，即词典大小
   :type num_embeddings: int
   :param embedding_dim: 每个嵌入向量的维度
   :type embedding_dim: int
   :param padding_idx: 如果指定，该索引的嵌入向量不参与梯度计算，且在训练过程中保持不变
   :type padding_idx: int, 可选
   :param max_norm: 如果指定，每次前向仅将本次输入中出现的超限嵌入行原地重归一化到该范数
   :type max_norm: float, 可选
   :param norm_type: 计算范数时使用的p值，默认为2（L2范数）
   :type norm_type: float, 可选
   :param scale_grad_by_freq: 如果为True，梯度将按mini-batch中每个词的频率进行缩放
   :type scale_grad_by_freq: bool, 可选
   :param sparse: 暂不支持稀疏梯度；sparse=True 时明确抛出 NotImplementedError
   :type sparse: bool, 可选
   :param device: 嵌入权重的设备
   :type device: str|int|Device, 可选
   :param dtype: 嵌入权重的数据类型
   :type dtype: np.dtype, 可选

损失函数模块
~~~~~~~~~~~~

.. class:: adnn.nn.L1Loss(reduction='mean')

   平均绝对误差损失，计算输入与目标值之间的绝对值误差。

   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.MSELoss(reduction='mean')

   均方误差损失，计算输入与目标值之间的平方误差。

   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.NLLLoss(weight=None, ignore_index=-100, reduction='mean')

   负对数似然损失，用于分类任务中的概率预测。

   :param weight: 每个类别的手动缩放权重
   :type weight: adnn.TN, optional
   :param ignore_index: 指定要忽略的目标值
   :type ignore_index: int, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.CrossEntropyLoss(weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0)

   交叉熵损失，结合了 LogSoftmax 和 NLLLoss 于一个类中，常用于多分类任务。

   :param weight: 每个类别的手动缩放权重
   :type weight: adnn.TN, optional
   :param ignore_index: 指定要忽略的目标值
   :type ignore_index: int, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional
   :param label_smoothing: 标签平滑系数，取值范围为 [0.0, 1.0]
   :type label_smoothing: float, optional

.. class:: adnn.nn.BCELoss(weight=None, reduction='mean')

   二元交叉熵损失，在概率输入上计算目标与输出之间的二元分类误差。
   log 结果下界截断到 -100（与 PyTorch 一致），截断区间的梯度为 0。

   :param weight: 每个批次元素的手动缩放权重
   :type weight: adnn.TN, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.BCEWithLogitsLoss(weight=None, pos_weight=None, reduction='mean')

   带logits的二元交叉熵损失，直接对输入logits计算二元交叉熵。

   :param weight: 每个批次元素的手动缩放权重
   :type weight: adnn.TN, optional
   :param pos_weight: 正类别的权重
   :type pos_weight: adnn.TN, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.HuberLoss(delta=1.0, reduction='mean')

   Huber损失函数，当误差小于delta时使用平方误差，否则使用线性误差。

   :param delta: 损失函数从二次变为线性的阈值
   :type delta: float, optional
   :param reduction: 指定输出的聚合方式
   :type reduction: str, optional

.. class:: adnn.nn.SmoothL1Loss(beta=1.0, reduction='mean')

   平滑L1损失，结合了L1损失和L2损失的优点，在小误差时使用二次损失，大误差时使用线性损失。

   :param beta: 控制从二次损失到线性损失的转换阈值
   :type beta: float, optional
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

   多头注意力机制，允许模型同时关注来自不同表示子空间的信息。支持无 batch 的 2D 输入和有 batch 的 3D 输入；
   无 batch 时 batch_first 不影响布局。Q/K/V 与输出投影权重使用 Xavier 均匀分布初始化，投影偏置初始化为零。

   前向的 attn_mask 仅支持 2D ``(tgt_len, src_len)`` 或 3D ``(batch_size * num_heads, tgt_len, src_len)``，
   支持布尔和浮点类型；布尔值 True 表示屏蔽，浮点掩码加到注意力分数上。key_padding_mask 同样支持布尔和浮点类型。
   is_causal=True 时必须同时显式提供 attn_mask；need_weights=False 时权重返回 None。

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

.. class:: adnn.nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation=relu, layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)

   Transformer编码器的单层，由自注意力机制和前馈网络组成。

   :param d_model: 输入和输出特征的维度
   :type d_model: int
   :param nhead: 注意力头的数量
   :type nhead: int
   :param dim_feedforward: 前馈网络隐藏层的维度
   :type dim_feedforward: int, 可选
   :param dropout: dropout概率
   :type dropout: float, 可选
   :param activation: 字符串 'relu'、'gelu'，或自定义一元可调用对象；默认为 functional.relu
   :type activation: str 或 callable, 可选
   :param layer_norm_eps: 层归一化的epsilon值
   :type layer_norm_eps: float, 可选
   :param batch_first: 输入输出形状是否为(batch, seq, feature)
   :type batch_first: bool, 可选
   :param norm_first: 是否使用Pre-LN模式
   :type norm_first: bool, 可选
   :param bias: Linear、MultiheadAttention 和 LayerNorm 是否学习加性偏置
   :type bias: bool, 可选
   :param device: 张量设备
   :type device: 可选
   :param dtype: 张量数据类型
   :type dtype: 可选

.. class:: adnn.nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation=relu, layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)

   Transformer解码器的单层，由自注意力、交叉注意力和前馈网络组成。

   :param d_model: 输入和输出特征的维度
   :type d_model: int
   :param nhead: 注意力头的数量
   :type nhead: int
   :param dim_feedforward: 前馈网络隐藏层的维度
   :type dim_feedforward: int, 可选
   :param dropout: dropout概率
   :type dropout: float, 可选
   :param activation: 字符串 'relu'、'gelu'，或自定义一元可调用对象；默认为 functional.relu
   :type activation: str 或 callable, 可选
   :param layer_norm_eps: 层归一化的epsilon值
   :type layer_norm_eps: float, 可选
   :param batch_first: 输入输出形状是否为(batch, seq, feature)
   :type batch_first: bool, 可选
   :param norm_first: 是否使用Pre-LN模式
   :type norm_first: bool, 可选
   :param bias: Linear、MultiheadAttention 和 LayerNorm 是否学习加性偏置
   :type bias: bool, 可选
   :param device: 张量设备
   :type device: 可选
   :param dtype: 张量数据类型
   :type dtype: 可选

.. class:: adnn.nn.TransformerEncoder(encoder_layer, num_layers, norm=None, enable_nested_tensor=True, mask_check=True)

   由N个堆叠的TransformerEncoderLayer组成的Transformer编码器。前向的 is_causal=None 会自动检测与序列长度
   完全匹配的方形因果掩码，显式布尔提示优先；src_mask 仅支持 2D/3D，不支持 4D。
   adnn 不执行嵌套张量转换，use_nested_tensor 始终为 False。

   :param encoder_layer: 单个编码器层实例，将被克隆
   :type encoder_layer: TransformerEncoderLayer
   :param num_layers: 编码器层的数量
   :type num_layers: int
   :param norm: 最后的层归一化，可选
   :type norm: Module, 可选
   :param enable_nested_tensor: 仅保存用户请求值；不启用实际嵌套张量计算
   :type enable_nested_tensor: bool, 可选
   :param mask_check: 是否进行掩码检查（仅接口兼容）
   :type mask_check: bool, 可选

.. class:: adnn.nn.TransformerDecoder(decoder_layer, num_layers, norm=None)

   由N个堆叠的TransformerDecoderLayer组成的Transformer解码器。tgt_is_causal=None 时自动检测精确因果掩码；
   memory_is_causal 默认 False，并作为因果提示传递给每层交叉注意力。

   :param decoder_layer: 单个解码器层实例，将被克隆
   :type decoder_layer: TransformerDecoderLayer
   :param num_layers: 解码器层的数量
   :type num_layers: int
   :param norm: 最后的层归一化，可选
   :type norm: Module, 可选

.. class:: adnn.nn.Transformer(d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048, dropout=0.1, activation=relu, custom_encoder=None, custom_decoder=None, layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)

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
   :param activation: 字符串 'relu'、'gelu'，或自定义一元可调用对象；默认为 functional.relu
   :type activation: str 或 callable, 可选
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

   前向时，带 batch 的 src 和 tgt 必须具有相同批大小，二者最后一维必须等于 d_model。
   构造结束后，所有二维及更高维参数统一执行 Xavier 均匀分布重置，包括自定义编码器和解码器中的参数。
   静态方法 ``Transformer.generate_square_subsequent_mask(sz, device=None, dtype=None)`` 生成上三角为
   -inf、其余位置为 0 的因果掩码；布尔 dtype 时对应生成 True/False 掩码。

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

.. function:: adnn.nn.functional.sigmoid(x)

   应用逐元素的 sigmoid 函数：sigmoid(x) = 1 / (1 + exp(-x))

   :param x: 输入张量
   :type x: adnn.TN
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
   :param p: 丢弃概率，取值范围为 [0, 1]；p=1 时输出和输入梯度均为零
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

.. function:: adnn.nn.functional.batch_norm(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5)

   对至少二维的浮点输入 ``(N, C, *)`` 应用批量归一化，沿 batch 和全部空间维度计算每个通道的统计量。
   running_mean 和 running_var 必须同时为 None 或同时提供；评估模式必须提供二者。训练时使用有偏批方差归一化，
   并使用无偏方差更新运行统计量；空批次直接返回空输出且不更新运行统计量。
   weight 和 bias 可独立缺省，但所有非 None 参数必须与输入具有相同 dtype。

   :param input: 浮点输入张量，形状为 ``(N, C, *)``，至少包含 batch 和 channel 两个维度
   :type input: adnn.TN
   :param running_mean: 运行时均值，形状为 (C,)；训练时可与 running_var 同时为 None
   :type running_mean: adnn.TN 或 None
   :param running_var: 运行时方差，形状为 (C,)；训练时可与 running_mean 同时为 None
   :type running_var: adnn.TN 或 None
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

   对浮点输入张量的末尾若干维度应用层归一化。normalized_shape 必须是非空 list 或 tuple，
   并与输入末尾维度完全匹配；weight 和 bias 可独立缺省，非 None 时必须与输入 dtype 相同。

   :param input: 浮点输入张量
   :type input: adnn.TN
   :param normalized_shape: 非空整数列表或元组，指定要归一化的末尾维度
   :type normalized_shape: list 或 tuple
   :param weight: 可选的权重张量（γ），用于仿射变换
   :type weight: adnn.TN, optional
   :param bias: 可选的偏置张量（β），用于仿射变换
   :type bias: adnn.TN, optional
   :param eps: 为避免除零而添加到方差的小值
   :type eps: float, optional
   :return: 归一化后的张量，形状与输入相同
   :rtype: adnn.TN

.. function:: adnn.nn.functional.rms_norm(input, normalized_shape, weight=None, eps=None)

   对末尾若干维度按 ``mean(input ** 2)`` 的均方根归一化，不减去均值，可选应用仿射权重且无偏置。
   支持浮点和复数输入；复数同样计算 ``input ** 2``，而非模长平方。weight 在计算前转换为输入 dtype。

   :param input: 浮点或复数输入张量
   :type input: adnn.TN
   :param normalized_shape: 要归一化的末尾维度，必须为非空整数 list 或 tuple
   :type normalized_shape: list 或 tuple
   :param weight: 可选的逐元素仿射权重
   :type weight: adnn.TN, optional
   :param eps: 加到均方值上的小值；None 时使用输入实部 dtype 的机器精度
   :type eps: float 或 None, optional
   :return: 与输入同形状的归一化张量
   :rtype: adnn.TN

嵌入函数
````````

.. function:: adnn.nn.functional.embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)

   从嵌入矩阵中查找输入索引的嵌入向量。输入仅接受 int32/int64，索引越界时抛出 IndexError。

   :param input: 包含 int32 或 int64 索引的张量，形状为任意维度
   :type input: adnn.TN
   :param weight: 嵌入矩阵，形状为 (num_embeddings, embedding_dim)
   :type weight: adnn.TN
   :param padding_idx: 如果指定，该索引的嵌入向量不参与梯度计算，且在训练过程中保持不变
   :type padding_idx: int, optional
   :param max_norm: 如果指定，每次前向仅将本次输入中出现的超限嵌入行原地重归一化到该范数
   :type max_norm: float, optional
   :param norm_type: 计算范数时使用的p值，默认为2（L2范数）
   :type norm_type: float, optional
   :param scale_grad_by_freq: 如果为True，梯度将按mini-batch中每个词的频率进行缩放
   :type scale_grad_by_freq: bool, optional
   :param sparse: 暂不支持稀疏梯度；sparse=True 时明确抛出 NotImplementedError
   :type sparse: bool, optional
   :return: 输出张量，形状为 (``*``, embedding_dim)，其中``*``是输入的形状
   :rtype: adnn.TN

.. function:: adnn.nn.functional.softmax(x, dim)

   沿指定维度应用 softmax 函数

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 计算 softmax 的维度
   :type dim: int
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.log_softmax(x, dim=-1)

   应用对数 softmax 函数以获得数值稳定性

   :param x: 输入张量
   :type x: adnn.TN
   :param dim: 计算 log_softmax 的维度
   :type dim: int, optional
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.relu(x)

   应用整流线性单元激活函数：relu(x) = max(0, x)

   :param x: 输入张量
   :type x: adnn.TN
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.leaky_relu(x, alpha=0.01)

   应用带泄漏的整流线性单元激活函数

   :param x: 输入张量
   :type x: adnn.TN
   :param alpha: 负区域的斜率
   :type alpha: float, optional
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.prelu(x, alpha)

   应用参数化整流线性单元激活函数

   :param x: 输入张量
   :type x: adnn.TN
   :param alpha: 可学习的参数张量
   :type alpha: adnn.TN
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.rrelu(x, lower=0.125, upper=0.3333333333333333, training=True)

   应用随机化整流线性单元激活函数

   :param x: 输入张量
   :type x: adnn.TN
   :param lower: 均匀分布的下限
   :type lower: float, optional
   :param upper: 均匀分布的上限
   :type upper: float, optional
   :param training: 是否使用随机化的 alpha（训练）或固定的 alpha（评估）
   :type training: bool, optional
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.celu(x, alpha=1.0)

   逐元素应用 CELU：``max(0, x) + min(0, alpha * (exp(x / alpha) - 1))``。

   :param x: 输入张量
   :type x: adnn.TN
   :param alpha: CELU 公式中的缩放系数
   :type alpha: float, optional
   :return: 激活后的张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.elu(x, alpha=1.0)

   逐元素应用 ELU：正值保持原值，非正值计算 ``alpha * (exp(x) - 1)``。

   :param x: 输入张量
   :type x: adnn.TN
   :param alpha: 负值区域的饱和程度系数
   :type alpha: float, optional
   :return: 激活后的张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.selu(x)

   逐元素应用带固定 alpha 和 scale 的 SELU 激活函数。

   :param x: 输入张量
   :type x: adnn.TN
   :return: 激活后的张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.gelu(x, approximate='none')

   应用高斯误差线性单元激活函数。``approximate='none'`` 使用精确公式 ``x * Φ(x)``，
   与 PyTorch 默认行为一致；``approximate='tanh'`` 使用 tanh 近似式。
   精确模式拒绝复数输入，tanh 模式支持复数解析延拓；其他 approximate 值抛出 RuntimeError。

   :param x: 输入张量
   :type x: adnn.TN
   :param approximate: 计算方式，仅支持 'none' 或 'tanh'，默认 'none'
   :type approximate: str, optional
   :return: 输出张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.softplus(x, beta=1.0, threshold=20.0)

   应用 Softplus 激活函数：softplus(x) = (1 / beta) * log(1 + exp(beta * x))

   :param x: 输入张量
   :type x: adnn.TN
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

填充与卷积函数
``````````````

.. function:: adnn.nn.functional.pad(input, pad, mode='constant', value=None)

   从最后一个维度向前，按 ``(左侧, 右侧)`` 对填充或裁剪输入。

   :param input: 输入张量
   :type input: adnn.TN
   :param pad: 偶数长度的填充宽度序列；仅 ``constant`` 模式允许负值裁剪
   :type pad: list or tuple of int
   :param mode: ``constant``、``reflect``、``replicate`` 或 ``circular``
   :type mode: str, optional
   :param value: ``constant`` 模式的填充值，默认为 0；其他模式必须为 None
   :type value: int or float, optional
   :return: 填充或裁剪后的张量
   :rtype: adnn.TN

   ``reflect`` 的每侧宽度必须小于对应输入尺寸，``circular`` 的每侧宽度不能超过对应输入尺寸；这两种模式及 ``replicate`` 均不允许负宽度。

以下卷积函数的输入和输出形状以有 batch 形式列出；省略 ``N`` 即为对应的无 batch 形式。数值 ``padding`` 表示零填充；``'same'`` 仅允许步长为 1 并保持空间尺寸，``'valid'`` 表示不填充。输入、输出通道数均须能被 ``groups`` 整除。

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
   :param padding: 数值零填充，或字符串 ``'same'``、``'valid'``
   :type padding: int, tuple or str, optional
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
   :param padding: 数值零填充，或字符串 ``'same'``、``'valid'``
   :type padding: int, tuple or str, optional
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
   :param padding: 数值零填充，或字符串 ``'same'``、``'valid'``
   :type padding: int, tuple or str, optional
   :param dilation: 内核元素之间的间距
   :type dilation: int or tuple, optional
   :param groups: 从输入通道到输出通道的阻塞连接数
   :type groups: int, optional
   :return: 输出张量，形状为 (N, C_out, D_out, H_out, W_out)
   :rtype: adnn.TN

池化函数
````````

以下函数均支持无 batch 输入；输入和输出形状以有 batch 形式列出，省略 ``N`` 即为对应的无 batch 形式。最大池化使用负无穷填充，索引在每个样本的空间维上展平。平均池化仅为二维和三维接口提供非零 ``divisor_override``；显式与隐式填充的分母规则与对应模块一致。自适应池化使用区间 ``[floor(i*L_in/L_out), ceil((i+1)*L_in/L_out))``，支持零长度前向输出，但其反向传播会抛出错误。

.. function:: adnn.nn.functional.max_pool1d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)

   对输入信号应用 1D 最大池化

   :param input: 输入张量，形状为 (N, C, L_in)
   :type input: adnn.TN
   :param kernel_size: 池化窗口大小
   :type kernel_size: int or tuple
   :param stride: 池化窗口移动步长。默认值: kernel_size
   :type stride: int or tuple, optional
   :param padding: 添加到输入两侧的负无穷填充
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
   :param padding: 添加到输入两侧的负无穷填充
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
   :param padding: 添加到输入各侧的负无穷填充
   :type padding: int or tuple, optional
   :param dilation: 池化窗口元素之间的间距
   :type dilation: int or tuple, optional
   :param ceil_mode: 是否使用向上取整来计算输出形状
   :type ceil_mode: bool, optional
   :param return_indices: 是否返回最大值的索引
   :type return_indices: bool, optional
   :return: 输出张量，形状为 (N, C, D_out, H_out, W_out)，如果 return_indices 为 True，则返回元组 (TN, TN)
   :rtype: adnn.TN or tuple

.. function:: adnn.nn.functional.avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True)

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
   :param count_include_pad: 计算平均值时是否包含显式零填充
   :type count_include_pad: bool, optional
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
   :param count_include_pad: 计算平均值时是否包含显式零填充
   :type count_include_pad: bool, optional
   :param divisor_override: 指定非零值作为平均分母
   :type divisor_override: int or float, optional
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
   :param count_include_pad: 计算平均值时是否包含显式零填充
   :type count_include_pad: bool, optional
   :param divisor_override: 指定非零值作为平均分母
   :type divisor_override: int or float, optional
   :return: 输出张量，形状为 (N, C, D_out, H_out, W_out)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.adaptive_avg_pool1d(input, output_size)

   对形状为 (N, C, L_in) 的输入应用一维自适应平均池化。

   :param input: 输入张量
   :type input: adnn.TN
   :param output_size: 目标输出长度，支持整数或单元素列表、元组，不支持 None
   :type output_size: int, list or tuple
   :return: 形状为 (N, C, output_size) 的张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.adaptive_avg_pool2d(input, output_size)

   对形状为 (N, C, H_in, W_in) 的输入应用二维自适应平均池化。

   :param input: 输入张量
   :type input: adnn.TN
   :param output_size: 目标尺寸，支持整数或 (H_out, W_out) 列表、元组；各维可为 None
   :type output_size: int, list or tuple
   :return: 形状为 (N, C, H_out, W_out) 的张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.adaptive_avg_pool3d(input, output_size)

   对形状为 (N, C, D_in, H_in, W_in) 的输入应用三维自适应平均池化。

   :param input: 输入张量
   :type input: adnn.TN
   :param output_size: 目标尺寸，支持整数或 (D_out, H_out, W_out) 列表、元组；各维可为 None
   :type output_size: int, list or tuple
   :return: 形状为 (N, C, D_out, H_out, W_out) 的张量
   :rtype: adnn.TN

.. function:: adnn.nn.functional.adaptive_max_pool1d(input, output_size, return_indices=False)

   对形状为 (N, C, L_in) 的输入应用一维自适应最大池化。

   :param input: 输入张量
   :type input: adnn.TN
   :param output_size: 目标输出长度，支持整数或单元素列表、元组，不支持 None
   :type output_size: int, list or tuple
   :param return_indices: 是否同时返回最大值索引
   :type return_indices: bool, optional
   :return: 池化张量；``return_indices=True`` 时返回 ``(output, indices)``
   :rtype: adnn.TN or tuple

.. function:: adnn.nn.functional.adaptive_max_pool2d(input, output_size, return_indices=False)

   对形状为 (N, C, H_in, W_in) 的输入应用二维自适应最大池化。

   :param input: 输入张量
   :type input: adnn.TN
   :param output_size: 目标尺寸，支持整数或 (H_out, W_out) 列表、元组；各维可为 None
   :type output_size: int, list or tuple
   :param return_indices: 是否同时返回最大值在输入空间中的扁平索引
   :type return_indices: bool, optional
   :return: 池化张量；``return_indices=True`` 时返回 ``(output, indices)``
   :rtype: adnn.TN or tuple

.. function:: adnn.nn.functional.adaptive_max_pool3d(input, output_size, return_indices=False)

   对形状为 (N, C, D_in, H_in, W_in) 的输入应用三维自适应最大池化。

   :param input: 输入张量
   :type input: adnn.TN
   :param output_size: 目标尺寸，支持整数或 (D_out, H_out, W_out) 列表、元组；各维可为 None
   :type output_size: int, list or tuple
   :param return_indices: 是否同时返回最大值在输入空间中的扁平索引
   :type return_indices: bool, optional
   :return: 池化张量；``return_indices=True`` 时返回 ``(output, indices)``
   :rtype: adnn.TN or tuple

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

.. function:: adnn.nn.functional.unfold2d(input, kernel_size, dilation=1, padding=0, padvalue=0.0, stride=None, ceil_mode=False, check_pad=True)

   从2D输入张量中提取滑动局部块（unfold的2D专用版本）

   :param input: 输入张量，形状为 (N, C, H, W)
   :type input: adnn.TN
   :param kernel_size: 滑动块大小
   :type kernel_size: int or tuple
   :param dilation: 内核元素之间的间距
   :type dilation: int or tuple, optional
   :param padding: 添加到输入两侧的零填充
   :type padding: int or tuple, optional
   :param padvalue: 填充值
   :type padvalue: float, optional
   :param stride: 滑动块的步长；None 表示使用 kernel_size
   :type stride: int or tuple, optional
   :param ceil_mode: 是否使用向上取整计算输出尺寸
   :type ceil_mode: bool, optional
   :param check_pad: 是否检查 padding 是否超过有效卷积核大小的一半
   :type check_pad: bool, optional
   :return: ``(输出张量, H_out, W_out)``；输出形状为 (N, C, kernel_size[0], kernel_size[1], H_out, W_out)
   :rtype: tuple

.. function:: adnn.nn.functional.unfold3d(input, kernel_size, dilation=1, padding=0, padvalue=0.0, stride=None, ceil_mode=False, check_pad=True)

   从3D输入张量中提取滑动局部块（unfold的3D专用版本）

   :param input: 输入张量，形状为 (N, C, D, H, W)
   :type input: adnn.TN
   :param kernel_size: 滑动块大小
   :type kernel_size: int or tuple
   :param dilation: 内核元素之间的间距
   :type dilation: int or tuple, optional
   :param padding: 添加到输入所有侧面的零填充
   :type padding: int or tuple, optional
   :param padvalue: 填充值
   :type padvalue: float, optional
   :param stride: 滑动块的步长；None 表示使用 kernel_size
   :type stride: int or tuple, optional
   :param ceil_mode: 是否使用向上取整计算输出尺寸
   :type ceil_mode: bool, optional
   :param check_pad: 是否检查 padding 是否超过有效卷积核大小的一半
   :type check_pad: bool, optional
   :return: ``(输出张量, D_out, H_out, W_out)``；输出形状为 (N, C, kd, kh, kw, D_out, H_out, W_out)
   :rtype: tuple

参数初始化
~~~~~~~~~~

.. module:: adnn.nn.init

以下函数均原地初始化并返回输入张量。

.. function:: adnn.nn.init.calculate_gain(nonlinearity, param=None)

   返回给定非线性函数的推荐增益值；Leaky ReLU 使用 ``param`` 作为负斜率。

   :param nonlinearity: 非线性函数名称，如 'linear'、'sigmoid'、'tanh'、'relu'、'leaky_relu'、'selu'
   :type nonlinearity: str
   :param param: 非线性函数的可选参数
   :type param: int or float, optional
   :return: 推荐增益值
   :rtype: float

.. function:: adnn.nn.init.constant_(tensor, val)

   用常数填充张量。

   :param tensor: 要初始化的张量
   :type tensor: adnn.TN
   :param val: 填充值
   :type val: float
   :return: 填充后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.dirac_(tensor, groups=1)

   用 Dirac delta 函数填充 3、4 或 5 维卷积核，尽可能保留各组输入通道的恒等映射。

   :param tensor: 要初始化的 3、4 或 5 维张量
   :type tensor: adnn.TN
   :param groups: 卷积分组数
   :type groups: int, optional
   :return: 初始化后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.eye_(tensor)

   用单位矩阵填充二维张量。

   :param tensor: 要初始化的二维张量
   :type tensor: adnn.TN
   :return: 初始化后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.kaiming_normal_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu')

   使用 Kaiming 正态分布填充张量，标准差为 ``gain / sqrt(fan_mode)``。

   :param tensor: 要初始化的张量
   :type tensor: adnn.TN
   :param a: Leaky ReLU 的负斜率
   :type a: float, optional
   :param mode: 'fan_in' 或 'fan_out'，分别保持前向或反向传播的方差
   :type mode: str, optional
   :param nonlinearity: 用于计算增益的非线性函数名称
   :type nonlinearity: str, optional
   :return: 初始化后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.kaiming_uniform_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu')

   使用 Kaiming 均匀分布填充张量，分布边界为 ``gain * sqrt(3 / fan_mode)``。

   :param tensor: 要初始化的张量
   :type tensor: adnn.TN
   :param a: Leaky ReLU 的负斜率
   :type a: float, optional
   :param mode: 'fan_in' 或 'fan_out'，分别保持前向或反向传播的方差
   :type mode: str, optional
   :param nonlinearity: 用于计算增益的非线性函数名称
   :type nonlinearity: str, optional
   :return: 初始化后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.normal_(tensor, mean=0.0, std=1.0)

   从正态分布 ``N(mean, std**2)`` 采样并填充张量。

   :param tensor: 要初始化的张量
   :type tensor: adnn.TN
   :param mean: 正态分布均值
   :type mean: float, optional
   :param std: 正态分布标准差
   :type std: float, optional
   :return: 初始化后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.ones_(tensor)

   用 1 填充张量。

   :param tensor: 要初始化的张量
   :type tensor: adnn.TN
   :return: 填充后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.orthogonal_(tensor, gain=1.0)

   用（半）正交矩阵填充至少二维的张量；更高维张量的尾部维度会展平。

   :param tensor: 要初始化的张量，维数至少为 2
   :type tensor: adnn.TN
   :param gain: 缩放因子
   :type gain: float, optional
   :return: 初始化后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.sparse_(tensor, sparsity, std=0.01)

   将二维张量初始化为稀疏矩阵，每列按比例置零，非零元素来自正态分布。

   :param tensor: 要初始化的二维张量
   :type tensor: adnn.TN
   :param sparsity: 每列中置零元素的比例
   :type sparsity: float
   :param std: 非零元素所用正态分布的标准差
   :type std: float, optional
   :return: 初始化后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0)

   从截断正态分布采样并填充张量，超出 [a, b] 的值会重新采样。

   :param tensor: 要初始化的张量
   :type tensor: adnn.TN
   :param mean: 原正态分布均值
   :type mean: float, optional
   :param std: 原正态分布标准差
   :type std: float, optional
   :param a: 最小截断值
   :type a: float, optional
   :param b: 最大截断值
   :type b: float, optional
   :return: 初始化后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.uniform_(tensor, a=0.0, b=1.0)

   从均匀分布 ``U(a, b)`` 采样并填充张量。

   :param tensor: 要初始化的张量
   :type tensor: adnn.TN
   :param a: 分布下界
   :type a: float, optional
   :param b: 分布上界
   :type b: float, optional
   :return: 初始化后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.xavier_normal_(tensor, gain=1.0)

   使用 Xavier 正态分布填充张量，标准差为 ``gain * sqrt(2 / (fan_in + fan_out))``。

   :param tensor: 要初始化的张量
   :type tensor: adnn.TN
   :param gain: 缩放因子
   :type gain: float, optional
   :return: 初始化后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.xavier_uniform_(tensor, gain=1.0)

   使用 Xavier 均匀分布填充张量，边界为 ``gain * sqrt(6 / (fan_in + fan_out))``。

   :param tensor: 要初始化的张量
   :type tensor: adnn.TN
   :param gain: 缩放因子
   :type gain: float, optional
   :return: 初始化后的输入张量
   :rtype: adnn.TN

.. function:: adnn.nn.init.zeros_(tensor)

   用 0 填充张量。

   :param tensor: 要初始化的张量
   :type tensor: adnn.TN
   :return: 填充后的输入张量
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

      :param index: 样本索引

.. class:: adnn.utils.TensorDataset(*tensors)

   简单的张量数据集实现，将多个张量的第一个维度作为数据集维度。

   :param \*tensors: 可变数量的张量，所有张量的第一个维度大小必须相同
   :type \*tensors: adnn.TN

   .. method:: __len__()

      返回数据集的大小，即张量的第一个维度大小。

   .. method:: __getitem__(idx)

      获取指定索引处的样本数据。

      :param idx: 样本索引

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

.. function:: adnn.utils.get_project_root()

   获取当前 adnn 源码项目的根目录。

   :return: 项目根目录的绝对路径
   :rtype: str

.. function:: adnn.utils.get_data_root()

   获取项目根目录下的 ``data`` 目录路径。

   :return: 数据根目录路径
   :rtype: str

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

.. class:: adnn.vision.datasets.MNIST(root, train=True, transform=None, target_transform=None, download=False)

   MNIST数据集类，用于加载和处理MNIST手写数字数据集。

   :param root: 数据集的根目录
   :type root: str
   :param train: 是否加载训练集，默认为True
   :type train: bool
   :param transform: 应用于图像的变换函数
   :type transform: callable, optional
   :param target_transform: 应用于目标的变换函数
   :type target_transform: callable, optional
   :param download: 如果数据集不存在是否下载，默认为 False
   :type download: bool, optional

   .. method:: __len__()

      返回数据集中的样本数量。

   .. method:: __getitem__(index)

      根据给定索引获取数据集中的单个样本。

      :param index: 样本索引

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

      :param index: 样本索引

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

      :param index: 样本索引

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

      :param index: 样本索引

.. class:: adnn.vision.datasets.CIFAR100(root, train=True, transform=None, target_transform=None, download=False, coarse=False)

   CIFAR-100 图像数据集，包含 100 个细分类别和 20 个超类。

   :param root: 数据集的根目录
   :type root: str
   :param train: 是否加载训练集；False 表示加载测试集
   :type train: bool, optional
   :param transform: 应用于 PIL 图像的变换函数
   :type transform: callable, optional
   :param target_transform: 应用于目标的变换函数
   :type target_transform: callable, optional
   :param download: 数据集不存在时是否下载
   :type download: bool, optional
   :param coarse: 是否使用 20 个超类标签；False 表示使用 100 个细分类别标签
   :type coarse: bool, optional

   .. method:: __len__()

      返回数据集中的样本数量。

   .. method:: __getitem__(index)

      获取指定索引处的图像和标签。

      :param index: 样本索引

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

   .. method:: __getitem__(idx)

      获取指定索引处的样本数据。

      :param idx: 样本索引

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

   .. method:: __getitem__(idx)

      获取指定索引处的样本数据。

      :param idx: 样本索引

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

   .. method:: __getitem__(idx)

      获取指定索引处的样本数据。

      :param idx: 样本索引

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

      :param index: 样本索引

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

      :param index: 样本索引

.. class:: adnn.vision.datasets.ImageFolder(root, transform=None, target_transform=None, loader=default_loader, is_valid_file=None, allow_empty=False)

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
   :param allow_empty: 是否允许类别文件夹为空
   :type allow_empty: bool, optional

   .. attribute:: classes

      类别名称列表。

   .. attribute:: class_to_idx

      类别名称到索引的映射字典。

   .. method:: __len__()

      返回数据集中的样本数量。

   .. method:: __getitem__(index)

      根据给定索引获取数据集中的单个样本。

      :param index: 样本索引

数据集辅助函数
~~~~~~~~~~~~~~

.. function:: adnn.vision.datasets.check_md5(filepath, expected_md5)

   检查文件的 MD5 校验值是否匹配。

   :param filepath: 文件路径
   :type filepath: str
   :param expected_md5: 期望的 MD5 值
   :type expected_md5: str
   :return: 校验值是否匹配
   :rtype: bool

.. function:: adnn.vision.datasets.default_loader(path)

   使用 PIL 打开图像文件。

   :param path: 图像文件路径
   :type path: str
   :return: 打开的图像
   :rtype: PIL.Image.Image

.. function:: adnn.vision.datasets.download_file(url, filepath, expected_md5=None)

   从 URL 下载文件，可选择进行 MD5 校验；文件已存在且校验通过时不重复下载。

   :param url: 下载 URL
   :type url: str
   :param filepath: 保存路径
   :type filepath: str
   :param expected_md5: 可选的期望 MD5 值
   :type expected_md5: str, optional
   :return: 下载成功或已有文件校验通过时返回 True
   :rtype: bool
   :raises RuntimeError: 下载失败

.. function:: adnn.vision.datasets.extract_archive(filepath, extract_dir, archive_type='auto')

   将压缩文件解压到指定目录。

   :param filepath: 压缩文件路径
   :type filepath: str
   :param extract_dir: 解压目标目录
   :type extract_dir: str
   :param archive_type: 'auto'、'gzip' 或 'tar'；'auto' 表示自动检测
   :type archive_type: str, optional
   :raises ValueError: 压缩类型不受支持
   :raises RuntimeError: 解压失败

图像变换
~~~~~~~~

.. module:: adnn.vision.transforms

.. class:: adnn.vision.transforms.InterpolationMode(*values)

   图像变换使用的插值模式枚举，与 torchvision 的同名枚举兼容。

   成员包括 ``NEAREST``、``NEAREST_EXACT``、``BILINEAR``、``BICUBIC``、``BOX``、``HAMMING`` 和 ``LANCZOS``。

   :param values: 枚举基类的构造参数；通常直接访问枚举成员，无需自行实例化

.. class:: adnn.vision.transforms.Transform

   所有变换类的基类。

   .. method:: __call__(img)

      执行变换。

      :param img: 输入图像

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

.. class:: adnn.vision.transforms.Resize(size, interpolation=Image.Resampling.BILINEAR)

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

.. class:: adnn.vision.transforms.RandomRotation(degrees, resample=Image.Resampling.NEAREST, expand=False, center=None)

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

.. class:: adnn.vision.transforms.RandomResizedCrop(size, scale=(0.08, 1.0), ratio=(0.75, 1.3333333333333333), interpolation=Image.Resampling.BILINEAR)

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

.. class:: adnn.vision.transforms.GaussianBlur(kernel_size, sigma=None)

   对图像应用高斯模糊。

   :param kernel_size: 高斯核的大小
   :type kernel_size: int or tuple
   :param sigma: 高斯核的标准差范围；None 表示使用 (0.1, 2.0)
   :type sigma: tuple, optional

.. class:: adnn.vision.transforms.RandomAffine(degrees, translate=None, scale=None, shear=None, interpolation=InterpolationMode.NEAREST, fill=0, center=None)

   随机仿射变换。

   :param degrees: 旋转角度范围
   :type degrees: float or tuple
   :param translate: 平移范围
   :type translate: tuple, optional
   :param scale: 缩放范围
   :type scale: tuple, optional
   :param shear: 剪切角度范围
   :type shear: float or tuple, optional
   :param interpolation: 插值模式
   :type interpolation: InterpolationMode, optional
   :param fill: 填充颜色
   :type fill: int or tuple, optional
   :param center: 旋转中心；None 表示图像中心
   :type center: tuple, optional

.. class:: adnn.vision.transforms.RandomPerspective(distortion_scale=0.5, p=0.5, interpolation=InterpolationMode.BILINEAR, fill=0)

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

.. class:: adnn.vision.transforms.AutoAugment(policy='imagenet', interpolation=InterpolationMode.NEAREST, fill=None)

   自动数据增强，基于学习策略。

   :param policy: 增强策略名称或 AutoAugmentPolicy
   :type policy: str or AutoAugmentPolicy, optional
   :param interpolation: 插值模式
   :type interpolation: InterpolationMode, optional
   :param fill: 填充值
   :type fill: int or tuple, optional

.. class:: adnn.vision.transforms.RandAugment(num_ops=2, magnitude=9, num_magnitude_bins=31, interpolation=InterpolationMode.NEAREST, fill=None)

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

.. class:: adnn.vision.transforms.TrivialAugmentWide(num_magnitude_bins=31, interpolation=InterpolationMode.NEAREST, fill=None)

   宽范围简单增强。

   :param num_magnitude_bins: 幅度分箱数
   :type num_magnitude_bins: int
   :param interpolation: 插值模式
   :type interpolation: int
   :param fill: 填充值
   :type fill: int or tuple or None

.. class:: adnn.vision.transforms.SanitizeBoundingBox(min_size=1.0, labels_getter=None)

   移除尺寸小于 ``min_size`` 的边界框及其关联标签。

   :param min_size: 保留边界框所需的最小宽度和高度
   :type min_size: float, optional
   :param labels_getter: 从变换输入中获取标签的可调用对象；None 表示使用默认标签获取方式
   :type labels_getter: callable, optional

.. class:: adnn.vision.transforms.Invert

   颜色反转。

.. class:: adnn.vision.transforms.Posterize(bits)

   减少颜色位数。

   :param bits: 保留的位数
   :type bits: int

.. class:: adnn.vision.transforms.Solarize(threshold=128)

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

.. class:: adnn.vision.transforms.RandomApply(transforms, p=0.5)

   以给定概率随机应用一组变换。

   :param transforms: 变换列表
   :type transforms: sequence of Transform objects
   :param p: 应用概率
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomChoice(transforms, p=None)

   从变换列表中随机选择一个应用。

   :param transforms: 变换列表
   :type transforms: sequence of Transform objects
   :param p: 可选采样权重序列
   :type p: sequence of float, optional

.. class:: adnn.vision.transforms.RandomOrder(transforms)

   以随机顺序应用变换列表。

   :param transforms: 变换列表
   :type transforms: sequence of Transform objects

.. class:: adnn.vision.transforms.RandomInvert(p=0.5)

   以给定概率随机反转图像颜色。

   :param p: 应用概率
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomPosterize(bits, p=0.5)

   以给定概率随机减少颜色通道位数。

   :param bits: 保留的位数
   :type bits: int
   :param p: 应用概率
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomSolarize(threshold, p=0.5)

   以给定概率随机反转高于阈值的像素。

   :param threshold: 阈值
   :type threshold: int
   :param p: 应用概率
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomAutocontrast(p=0.5)

   以给定概率随机自动调整对比度。

   :param p: 应用概率
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomEqualize(p=0.5)

   以给定概率随机均衡化直方图。

   :param p: 应用概率
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomAdjustSharpness(sharpness_factor, p=0.5)

   以给定概率随机调整锐度。

   :param sharpness_factor: 锐度因子
   :type sharpness_factor: float
   :param p: 应用概率
   :type p: float, optional

.. class:: adnn.vision.transforms.LinearTransformation(transformation_matrix, mean_vector)

   使用方阵与均值向量对 TN 张量图像执行线性变换。

   :param transformation_matrix: 形状为 [D, D] 的变换矩阵
   :type transformation_matrix: TN or numpy.ndarray
   :param mean_vector: 长度为 D 的均值向量
   :type mean_vector: TN or numpy.ndarray

.. class:: adnn.vision.transforms.ElasticTransform(alpha=50.0, sigma=5.0, interpolation=InterpolationMode.BILINEAR, fill=0)

   使用随机位移场执行弹性变换。

   :param alpha: 位移强度
   :type alpha: float or sequence of float
   :param sigma: 位移平滑度
   :type sigma: float or sequence of float
   :param interpolation: 插值模式
   :type interpolation: InterpolationMode or int
   :param fill: 边界填充值
   :type fill: int or float or sequence

.. class:: adnn.vision.transforms.AugMix(severity=3, mixture_width=3, chain_depth=-1, alpha=1.0, all_ops=True, interpolation=InterpolationMode.BILINEAR, fill=None)

   AugMix 数据增强策略。

   :param severity: 增强强度，范围 [1, 10]
   :type severity: int
   :param mixture_width: 增强链数量
   :type mixture_width: int
   :param chain_depth: 每条链深度，负值表示随机采样
   :type chain_depth: int
   :param alpha: Dirichlet 分布参数
   :type alpha: float
   :param all_ops: 是否包含亮度、对比度、色彩、锐度操作
   :type all_ops: bool
   :param interpolation: 插值模式
   :type interpolation: InterpolationMode or int
   :param fill: 边界填充值
   :type fill: list of float, optional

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

.. class:: adnn.optim.Adadelta(params, lr=1.0, rho=0.9, eps=1e-06, weight_decay=0.0)

   Adadelta 优化器，使用梯度平方与更新量平方的指数移动平均自适应缩放步长。

   :param params: 待优化参数的迭代器或参数组字典列表
   :param lr: 学习率缩放系数
   :type lr: float, optional
   :param rho: 指数移动平均的衰减系数
   :type rho: float, optional
   :param eps: 添加到分母以提高数值稳定性的项
   :type eps: float, optional
   :param weight_decay: 权重衰减系数
   :type weight_decay: float, optional

   .. method:: step()

      执行单个优化步骤。

.. class:: adnn.optim.Adamax(params, lr=0.002, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0)

   Adamax 优化器，即 Adam 的无穷范数变体。

   :param params: 待优化参数的迭代器或参数组字典列表
   :param lr: 学习率
   :type lr: float, optional
   :param betas: 一阶矩估计与无穷范数指数的衰减系数
   :type betas: Tuple[float, float], optional
   :param eps: 数值稳定项
   :type eps: float, optional
   :param weight_decay: 权重衰减系数
   :type weight_decay: float, optional

   .. method:: step()

      执行单个优化步骤。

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

   .. method:: step(closure=None)

      执行单个优化步骤

      :param closure: 重新评估模型并返回损失的闭包
      :type closure: callable, optional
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

