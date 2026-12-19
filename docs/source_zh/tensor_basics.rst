张量基础
========

什么是张量
----------

张量是 adnn 中的核心数据结构，本质上是一个0维或多维的数组，用于量化描述客观事物，如文本、图像、视频、语音等等。

在 adnn 中，张量具有以下特点：

- **多维数组结构**：支持0维（标量）、1维（向量）、2维（矩阵）以及更高维度的数组表示
- **数学运算支持**：支持加减乘除、内积等基本数学运算，以及各种常见数学函数
- **形状变换能力**：支持张量形状重塑、维度扩缩、索引和切片等操作
- **自动梯度跟踪**：内置双模式自动求导机制，支持反向模式（反向传播梯度）与前向模式（方向导数，JVP），二者均支持高阶求导
- **设备兼容性**：支持在CPU和GPU等不同设备上运行

张量是构建神经网络和梯度下降类算法的基础。您熟悉的数学中的0维标量、1维向量、2维矩阵都是张量的特殊形式。

需要注意的是，adnn 中的张量与张量代数或张量分析里说的张量不完全等价，主要是运算规则上有些差异。这里提到的张量主要服务于神经网络相关的计算，其本质是多维数组、支持多种运算符和函数、支持自动梯度跟踪。

创建张量
--------

从数据创建
~~~~~~~~~~

adnn 提供了 ``tensor``、``as_tensor``、``from_numpy`` 三个函数，用于从 Python 数组型数据（如列表、元组）或标量、NumPy/CuPy 数组或标量创建张量：

.. code-block:: python

    import adnn
    import numpy as np
    
    # 从 Python 列表创建
    x = adnn.tensor([1, 2, 3])
    print(x)  # tensor([1, 2, 3])
    
    # 从 NumPy 数组创建
    np_array = np.array([1, 2, 3])
    x = adnn.tensor(np_array)
    print(x)  # tensor([1, 2, 3])

三个函数的关键区别在于**内存共享行为**和**支持的输入类型**：

.. list-table:: tensor、as_tensor、from_numpy 函数对比
    :widths: 20 27 27 26
    :header-rows: 1

    * - 对比项
      - ``tensor``
      - ``as_tensor``
      - ``from_numpy``
    * - 支持的输入类型
      - Python 列表、元组、标量，NumPy/CuPy 数组或标量
      - Python 列表、元组、标量，NumPy/CuPy 数组或标量，以及已有张量
      - 仅 NumPy/CuPy 数组
    * - 与输入数据的内存共享
      - 不共享（始终复制数据）
      - 尽可能共享（dtype、device 一致时共享）
      - 一定共享
    * - dtype 参数
      - 支持
      - 支持
      - 不支持（保留原数组类型）
    * - device 参数
      - 支持
      - 支持
      - 不支持（设备由原数组决定）
    * - requires_grad 参数
      - 支持
      - 支持
      - 不支持（始终为 False）

**tensor：始终复制数据**

``tensor`` 创建的张量与输入数据不共享内存，修改张量不会影响原始数据，是最安全的创建方式：

.. code-block:: python

    arr = np.array([1.0, 2.0, 3.0])
    x = adnn.tensor(arr)
    x[0] = 0
    print(arr)  # [1. 2. 3.]，原数组不受影响

**as_tensor：尽可能共享内存**

当输入数据的 dtype、device 与目标一致时，``as_tensor`` 创建的张量与输入共享内存；仅在需要转换数据类型或设备时才复制数据。此外，``as_tensor`` 还支持直接从已有张量创建新张量：

.. code-block:: python

    # dtype、device 一致时共享内存
    arr = np.array([1.0, 2.0, 3.0])
    x = adnn.as_tensor(arr)
    x[0] = 0
    print(arr)  # [0. 2. 3.]，原数组被修改

    # 从已有张量创建（共享底层数据）
    t = adnn.tensor([1.0, 2.0, 3.0])
    y = adnn.as_tensor(t)

**from_numpy：始终共享内存**

``from_numpy`` 仅接受 NumPy/CuPy 数组，创建的张量始终与原数组共享内存，适用于需要张量与数组联动的场景（传入 CuPy 数组会自动创建 CUDA 张量）：

.. code-block:: python

    arr = np.array([1.0, 2.0, 3.0])
    x = adnn.from_numpy(arr)
    x[0] = 0
    print(arr)  # [0. 2. 3.]，原数组被修改

.. note::

    共享内存意味着修改张量会同时修改原始数组（反之亦然）。如果不希望原始数据被意外修改，请使用 ``tensor`` 函数。

指定数据类型
~~~~~~~~~~~~

创建张量时可以指定数据类型：

.. code-block:: python

    # Float32 张量（默认）
    x = adnn.tensor([1, 2, 3], dtype=adnn.float32)
    
    # Float64 张量
    x = adnn.tensor([1, 2, 3], dtype=adnn.float64)
    
    # 复数张量
    x = adnn.tensor([1+2j, 3+4j], dtype=adnn.complex64)

指定设备
~~~~~~~~

创建张量时可以指定设备：

.. code-block:: python

    # CPU 张量（默认）
    x = adnn.tensor([1, 2, 3], device='cpu')
    
    # CUDA 张量
    x = adnn.tensor([1, 2, 3], device='cuda')
    
    # 指定 CUDA 设备索引
    x = adnn.tensor([1, 2, 3], device='cuda:0')

启用梯度跟踪
~~~~~~~~~~~~

创建张量时可以指定是否需要梯度跟踪：

.. code-block:: python

    # 不需要梯度（默认）
    x = adnn.tensor([1, 2, 3], requires_grad=False)
    
    # 需要梯度（仅对浮点类型有效）
    x = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)

tensor函数参数详解
~~~~~~~~~~~~~~~~~~

**tensor函数签名**:

.. code-block:: python

    def tensor(data, dtype=None, device=None, requires_grad=False) -> TN

**参数说明**:

- **data**: 可以是任意可转换为numpy数组的数据，包括列表、元组、标量、numpy数组等
- **dtype**: 可选，指定张量的数据类型。如果为None，则根据data的类型自动推断
- **device**: 可选，指定张量所在的设备，可以是'cpu'、'cuda'、'cuda:0'、整数索引或Device对象。如果为None，则从数据来源解析设备：张量（TN）或cupy数组沿用其所在设备，其他数据（numpy数组、列表、标量）使用默认设备
- **requires_grad**: 可选，布尔值，指定是否需要计算该张量的梯度，默认为False

**参数为None时的处理逻辑**:

**dtype为None时**:

- 如果data是numpy数组或cupy数组，保留原始数据类型
- 如果data是Python标量：

  - bool → bool
  - int → int64
  - float → 默认浮点类型（默认为float32）
  - complex → 默认复数类型（默认为complex64）
- 如果data是Python列表或元组，根据元素类型推断数据类型（选择能够容纳所有元素的最小类型）

**device为None时**:

- 如果data是张量（TN）或cupy数组，沿用其所在设备（与PyTorch对齐）
- 否则（numpy数组、列表、标量等），使用默认设备
- 默认设备的解析优先级：``with Device(...)`` 上下文内的设备覆盖 > ``set_default_device`` 设置的全局默认设备 > CPU

**使用示例**:

.. code-block:: python

    # 基本用法
    x = adnn.tensor([1, 2, 3])
    
    # 完整参数示例
    x = adnn.tensor(
        data=[1.0, 2.0, 3.0],
        dtype=adnn.float32,
        device='cuda',
        requires_grad=True
    )

**默认数据类型和默认设备的查询与设置**:

**默认数据类型**:

.. code-block:: python

    # 获取当前默认浮点类型
    default_dtype = adnn.get_default_dtype()
    print(default_dtype)  # 默认为 float32
    
    # 设置默认浮点类型
    adnn.set_default_dtype(adnn.float64)
    print(adnn.get_default_dtype())  # 现在为 float64

**默认设备**:

.. code-block:: python

    # 获取当前默认设备
    default_device = adnn.get_default_device()
    print(default_device)  # cpu
    
    # 设置默认设备
    adnn.set_default_device('cuda')
    print(adnn.get_default_device())  # cuda:0
    
    # 设置指定CUDA设备为默认设备（有第二块 GPU 时可用 'cuda:1'）
    adnn.set_default_device('cuda:0')
    print(adnn.get_default_device())  # cuda:0

**示例：使用默认设置创建张量**:

.. code-block:: python

    # 设置默认设备为CUDA
    adnn.set_default_device('cuda')
    
    # 设置默认数据类型为float64
    adnn.set_default_dtype(adnn.float64)
    
    # 创建张量时不指定device和dtype
    # 会使用默认设置
    x = adnn.tensor([1.0, 2.0, 3.0])
    print(x.device)  # cuda:0
    print(x.dtype)   # float64

数据类型和设备初始化
~~~~~~~~~~~~~~~~~~~~

**dtype对象初始化**:

adnn支持多种方式初始化数据类型：

.. code-block:: python

    # 使用adnn内置dtype
    dtype = adnn.float32
    dtype = adnn.float64
    dtype = adnn.int32
    dtype = adnn.int64
    dtype = adnn.complex64
    dtype = adnn.complex128
    
    # 使用NumPy dtype
    import numpy as np
    dtype = np.float32
    dtype = np.dtype('float64')
    
    # 使用字符串
    dtype = 'float32'
    dtype = 'float64'

**Device对象初始化**:

adnn的Device对象可以通过以下方式初始化：

.. code-block:: python

    # 使用字符串
    device = adnn.device('cpu')
    device = adnn.device('cuda')
    device = adnn.device('cuda:0')
    
    # 使用整数索引（仅CUDA）
    device = adnn.Device('cuda', 0)  # 等价于 'cuda:0'
    
    # 通过Device构造函数
    from adnn import Device
    device = Device('cpu')
    device = Device('cuda:0')

**Device对象属性**:

.. code-block:: python

    device = adnn.device('cuda:0')
    print(device.type)  # 'cuda'
    print(device.index)  # 0
    
    device = adnn.device('cpu')
    print(device.type)  # 'cpu'
    print(device.index)  # None

Device上下文管理
~~~~~~~~~~~~~~~~

adnn支持使用上下文管理器来临时切换默认设备。在with块内，上下文设备成为 ``get_default_device()`` 的返回值，并优先于 ``set_default_device()`` 设置的全局默认设备。块内由无设备语义的数据（列表、标量、numpy数组等）创建的张量会使用上下文设备：

.. code-block:: python

    import adnn
    
    # 在CPU上创建张量
    x = adnn.tensor([1, 2, 3])
    print(x.device)  # cpu
    
    # 临时切换到CUDA设备
    with adnn.device('cuda'):
        # 在CUDA上创建张量
        y = adnn.tensor([4, 5, 6])
        print(y.device)  # cuda:0
        
        # 不指定device参数时，默认使用上下文设备
        z = adnn.tensor([7, 8, 9])
        print(z.device)  # cuda:0
    
    # 退出上下文后，恢复默认设备
    w = adnn.tensor([10, 11, 12])
    print(w.device)  # cpu

**上下文管理的注意事项**:

- 上下文覆盖优先于 ``set_default_device()`` 设置的全局默认设备
- 上下文只影响无设备语义的数据来源（列表、标量、numpy数组等）以及zeros、ones等无参考张量的创建函数；``tensor()`` 和 ``as_tensor()`` 传入张量或cupy数组时始终沿用其所在设备，不受上下文影响
- 若为CUDA设备，进入上下文时还会同时切换CuPy的当前设备，块内的CuPy原生代码也在同一设备上执行

**上下文管理的优势**:

- 避免在每次创建张量时重复指定device参数
- 确保代码块内的所有张量都在同一设备上
- 自动恢复之前的设备状态，避免设备状态混乱

**使用场景**:

.. code-block:: python

    # 示例：在CUDA上执行计算密集型操作
    with adnn.device('cuda'):
        # 创建输入张量
        input_data = adnn.tensor([[1.0, 2.0], [3.0, 4.0]])
        
        # 执行计算
        result = adnn.matmul(input_data, input_data)
        
        # 计算结果会自动在CUDA上
        print(result.device)  # cuda:0

特殊张量
~~~~~~~~

adnn 提供了丰富的特殊张量创建函数，下表列出了所有支持的函数及其功能：

.. list-table:: 特殊张量创建函数
    :widths: 20 60 20
    :header-rows: 1

    * - 函数名
      - 功能描述
      - 示例
    * - ``zeros``
      - 创建指定形状的全零张量
      - ``zeros(3, 4)``
    * - ``zeros_like``
      - 创建与给定张量形状相同的全零张量
      - ``zeros_like(x)``
    * - ``ones``
      - 创建指定形状的全一张量
      - ``ones(2, 3)``
    * - ``ones_like``
      - 创建与给定张量形状相同的全一张量
      - ``ones_like(x)``
    * - ``empty``
      - 创建指定形状的未初始化张量
      - ``empty(2, 3)``
    * - ``empty_like``
      - 创建与给定张量形状相同的未初始化张量
      - ``empty_like(x)``
    * - ``full``
      - 创建指定形状并填充指定值的张量
      - ``full(2, 3, fill_value=5)``
    * - ``full_like``
      - 创建与给定张量形状相同并填充指定值的张量
      - ``full_like(x, 5)``
    * - ``eye``
      - 创建单位矩阵
      - ``eye(3)``
    * - ``rand``
      - 创建均匀分布 [0, 1) 的随机张量
      - ``rand(2, 3)``
    * - ``randn``
      - 创建标准正态分布的随机张量
      - ``randn(2, 3)``
    * - ``randint``
      - 创建指定范围内的整数随机张量
      - ``randint(0, 10, (2, 3))``
    * - ``normal``
      - 创建指定均值和标准差的正态分布随机张量
      - ``normal(0, 1, (2, 3))``
    * - ``randperm``
      - 创建从 0 到 n-1 的随机排列张量
      - ``randperm(5)``
    * - ``arange``
      - 创建按步长递增的一维张量
      - ``arange(0, 10, 2)``
    * - ``linspace``
      - 创建指定范围内的等间隔一维张量
      - ``linspace(0, 1, 5)``
    * - ``from_numpy``
      - 从 NumPy 或 CuPy 数组创建张量
      - ``from_numpy(np_array)``

**使用示例**:

.. code-block:: python

    # 零张量
    x = adnn.zeros(3, 4)

    # 全一张量
    x = adnn.ones(2, 3)

    # 单位矩阵
    x = adnn.eye(3)

    # 随机张量
    x = adnn.randn(2, 3)  # 正态分布
    x = adnn.rand(2, 3)   # 均匀分布 [0, 1)

    # 填充张量
    x = adnn.full(2, 3, fill_value=5)  # 创建值为 5 的 2x3 张量

    # 序列张量
    x = adnn.arange(0, 10, 2)  # 0, 2, 4, 6, 8
    x = adnn.linspace(0, 1, 5)  # 0, 0.25, 0.5, 0.75, 1.0

    # 从 NumPy 数组创建
    import numpy as np
    np_array = np.array([1, 2, 3])
    x = adnn.from_numpy(np_array)

特殊张量的默认参数行为
~~~~~~~~~~~~~~~~~~~~~~~~

当创建特殊张量时，如果不指定 `dtype` 和 `device` 参数，会根据函数类型使用不同的默认行为：

无参考张量的创建函数（如 zeros, ones, rand 等）：

- 当不指定 `dtype` 和 `device` 参数时，函数行为与 `tensor()` 函数的行为一致
- 默认数据类型为 `float32`
- 默认设备跟随 ``get_default_device()``：``with Device(...)`` 上下文内的设备覆盖优先，其次是 ``set_default_device`` 设置的全局默认设备，最后为CPU

有参考张量的 like 类函数（如 zeros_like, ones_like 等）：

- 当不指定 `dtype` 和 `device` 参数时，使用参考张量的 `dtype` 和 `device` 来创建张量
- 这确保了新创建的张量与参考张量具有相同的数据类型和设备

**默认数据类型 (dtype)**:

.. code-block:: python

    # 默认创建 float32 张量
    x = adnn.zeros(3, 4)
    print(x.dtype)  # float32
    
    # 显式指定数据类型
    x = adnn.zeros(3, 4, dtype=adnn.float64)
    print(x.dtype)  # float64

**默认设备 (device)**:

- 当不指定 `device` 参数时，使用默认设备（``with Device(...)`` 上下文内的设备覆盖优先于全局默认设备）
- 这与 `tensor()` 函数对无设备语义数据的默认行为一致

.. code-block:: python

    # 默认使用默认设备（上下文覆盖 > 全局默认设备）
    x = adnn.zeros(3, 4)
    print(x.device)  # 默认为 cpu
    
    # 在 CUDA 上下文内创建
    with adnn.device('cuda'):
        x = adnn.zeros(3, 4)
        print(x.device)  # cuda:0
    
    # 显式指定设备
    x = adnn.zeros(3, 4, device='cuda')
    print(x.device)  # cuda:0

**完整参数示例**:

.. code-block:: python

    # 指定所有参数
    x = adnn.zeros(
        3, 4,            # 形状
        dtype=adnn.float32,  # 数据类型
        device='cuda',    # 设备
        requires_grad=True  # 梯度跟踪
    )
    
    # 随机张量示例
    x = adnn.randn(
        2, 3,            # 形状
        dtype=adnn.float64,  # 数据类型
        device='cpu',     # 设备
        requires_grad=False  # 梯度跟踪
    )

张量属性与状态
--------------

张量具有多种属性和状态检测函数，用于获取张量的基本信息和检测其状态。

**张量属性**

.. list-table:: 张量属性
  :widths: 15 45 40
  :header-rows: 1

  * - 属性名
    - 功能描述
    - 示例
  * - ``dtype``
    - 张量的数据类型
    - ``x.dtype`` → ``float32``
  * - ``device``
    - 张量所在的设备
    - ``x.device`` → ``cpu`` 或 ``cuda:0``
  * - ``ndim``
    - 张量的维度数量
    - ``x.ndim`` → ``2``
  * - ``shape``
    - 张量的形状
    - ``x.shape`` → ``(2, 3)``
  * - ``is_leaf``
    - 张量是否为计算图中的叶子节点
    - ``x.is_leaf`` → ``True``
  * - ``requires_grad``
    - 张量是否需要梯度跟踪
    - ``x.requires_grad`` → ``True``
  * - ``is_cuda``
    - 张量是否位于 CUDA 设备上
    - ``x.is_cuda`` → ``False``
  * - ``is_cpu``
    - 张量是否位于 CPU 设备上
    - ``x.is_cpu`` → ``True``
  * - ``real``
    - 复数张量的实部；实数张量返回自身
    - ``z.real`` → 张量
  * - ``imag``
    - 复数张量的虚部；非复数张量抛出 RuntimeError
    - ``z.imag`` → 张量
  * - ``data``
    - 与底层数据共享内存、但已脱离计算图的新张量
    - ``x.data`` → 共享内存的张量

**状态检测与查询函数**

.. list-table:: 状态检测与查询函数
  :widths: 15 45 40
  :header-rows: 1

  * - 函数名
    - 功能描述
    - 示例
  * - ``is_floating_point``
    - 检测张量是否为浮点类型
    - ``x.is_floating_point()`` → ``True``
  * - ``is_complex``
    - 检测张量是否为复数类型
    - ``x.is_complex()`` → ``False``
  * - ``isreal``
    - 检测张量是否为实数类型
    - ``x.isreal()`` → ``True``
  * - ``isinf``
    - 检测张量元素是否为无穷大
    - ``x.isinf()`` → 布尔张量
  * - ``isnan``
    - 检测张量元素是否为 NaN
    - ``x.isnan()`` → 布尔张量
  * - ``is_contiguous``
    - 检测张量是否为连续存储
    - ``x.is_contiguous()`` → ``True``
  * - ``type``
    - 获取或设置张量的数据类型
    - ``x.type()`` → ``float32`` 或 ``x.type(adnn.float64)``
  * - ``size``
    - 获取张量整体或指定维度的大小
    - ``x.size(0)`` → ``2``
  * - ``numel``
    - 张量的元素总数
    - ``x.numel()`` → ``6``

**属性与状态检测示例**

.. code-block:: python

    import adnn

    # 创建一个张量
    x = adnn.tensor([[1, 2, 3], [4, 5, 6]], dtype=adnn.float32, requires_grad=True)
    print("原始张量:", x)

    # 1. 基本属性
    print("\n1. 基本属性:")
    print("数据类型:", x.dtype)
    print("设备:", x.device)
    print("维度数量:", x.ndim)
    print("形状:", x.shape)
    print("第0维大小:", x.size(0))
    print("元素总数:", x.numel())
    print("是否为叶子节点:", x.is_leaf)
    print("是否需要梯度跟踪:", x.requires_grad)

    # 2. 状态检测
    print("\n2. 状态检测:")
    print("是否为浮点类型:", x.is_floating_point())
    print("是否为复数类型:", x.is_complex())
    print("是否为实数类型:", x.isreal())
    print("是否在 CUDA 设备上:", x.is_cuda)
    print("是否在 CPU 设备上:", x.is_cpu)
    print("是否为连续存储:", x.is_contiguous())

    # 3. 特殊值检测
    print("\n3. 特殊值检测:")
    y = adnn.tensor([1.0, float('inf'), float('nan')])
    print("张量:", y)
    print("是否为无穷大:", y.isinf())
    print("是否为 NaN:", y.isnan())

    # 4. 类型操作
    print("\n4. 类型操作:")
    print("当前类型:", x.type())
    x_double = x.type(adnn.float64)
    print("转换为 float64 后的类型:", x_double.type())

张量与NumPy/CuPy/PyTorch张量互转换
----------------------------------

adnn 的跨框架互转能力全部建立在 Python 生态的数组交换协议之上，而不是为每个框架单独实现转换函数。理解这些协议，就能准确判断“何时零拷贝共享内存、何时发生复制”。

**互转背后的接口协议**

.. list-table:: adnn 张量实现的数组交换协议
  :widths: 24 28 48
  :header-rows: 1

  * - 协议
    - 触发方式
    - 作用与特性
  * - ``__array__``
    - ``np.asarray(x)``、``np.array(x)``
    - NumPy 数组协议，把对象表示为 ``ndarray``。CPU 张量返回底层数组视图（可零拷贝）；CUDA 张量经 ``cp.asnumpy`` 拉回主机内存，必然是副本。
  * - ``__cuda_array_interface__``
    - ``cp.asarray(x)``、``cp.array(x)``、Numba 等 GPU 库
    - CUDA 数组接口（CAI），以字典描述显存指针、形状、步长与 dtype，让 CuPy 零拷贝接管 adnn 的显存。CPU 张量不提供该属性。
  * - ``__dlpack__``
    - ``torch.from_dlpack(x)``、``cp.from_dlpack(x)``、``np.from_dlpack(x)``
    - DLPack 跨框架标准，用 capsule 传递“设备 + 指针 + 形状 + 步长 + dtype”，同时支持 CPU 与 GPU，是 torch、JAX、CuPy、NumPy 之间零拷贝互通的通用通道。
  * - ``__dlpack_device__``
    - ``__dlpack__`` 的配套查询
    - 返回 ``(device_type, device_id)``，例如 CPU 为 ``(1, 0)``、第一块 GPU 为 ``(2, 0)``。消费方据此判断数据位置并选择承接后端。
  * - ``__buffer__``
    - ``memoryview(x)``、``bytes(x)``、``np.frombuffer(...)``
    - Python 原生缓冲区协议（PEP 688），暴露元素类型、形状、步长与可写标志。缓冲区只能指向主机内存，因此 CUDA 张量返回 CPU 副本。该协议自 Python 3.12 起才支持在纯 Python 对象上实现；3.11 及更早版本无法用 ``memoryview``/``bytes``/``np.frombuffer``，可改用 ``.array()`` 或 ``np.asarray()``。

.. note::
   adnn 内部只有 NumPy（CPU）与 CuPy（GPU）两种存储后端：``__array__`` 负责 CPU 方向，
   ``__cuda_array_interface__`` 负责 GPU 方向，``__dlpack__``/``__dlpack_device__``/``__buffer__``
   提供跨框架的通用通道。此外 ``TN.array()`` 直接返回设备原生数组（CPU 为 ``np.ndarray``、
   CUDA 为 ``cp.ndarray``，零拷贝）；``TN.numpy()`` 与 PyTorch 语义一致：CPU 张量返回底层数组，
   CUDA 张量抛 ``TypeError``，需要先 ``.cpu()``。

**场景一：NumPy 数组 → adnn 张量**

.. code-block:: python

    import numpy as np
    import adnn

    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    # tensor：始终复制
    t1 = adnn.tensor(arr, device='cpu')
    print(np.shares_memory(t1.array(), arr))          # False

    # as_tensor：dtype 与设备一致时共享内存
    t2 = adnn.as_tensor(arr, device='cpu')
    print(np.shares_memory(t2.array(), arr))          # True
    t2.array()[0] = 42.0
    print(arr[0])                                     # 42.0，写入双向可见

    # as_tensor：dtype 不一致时复制
    t3 = adnn.as_tensor(arr, dtype=adnn.float64)
    print(np.shares_memory(t3.array(), arr))          # False

    # from_dlpack：零拷贝（NumPy 2.x 同样实现了 DLPack 协议）
    t4 = adnn.from_dlpack(arr)
    print(np.shares_memory(t4.array(), arr))          # True

**场景二：CuPy 数组 → adnn 张量**

.. code-block:: python

    import cupy as cp
    import adnn

    garr = cp.array([1.0, 2.0, 3.0], dtype=cp.float32)

    # tensor：复制，设备与 dtype 沿用源数组
    t = adnn.tensor(garr)
    print(t.device, t.dtype)                          # cuda:0 float32
    print(t.array().data.ptr == garr.data.ptr)        # False

    # as_tensor：同设备同 dtype，共享显存
    s = adnn.as_tensor(garr)
    print(s.array().data.ptr == garr.data.ptr)        # True

    # from_dlpack：零拷贝
    d = adnn.from_dlpack(garr)
    print(d.array().data.ptr == garr.data.ptr)        # True

    # as_tensor：dtype 不一致，复制
    c = adnn.as_tensor(garr, dtype=adnn.float64)
    print(c.array().data.ptr == garr.data.ptr)        # False

.. note::
   GPU 数据不能用 ``is`` 判断是否共享内存。协议往返中可能返回新的包装对象，但底层显存相同，
   必须比较 ``data.ptr`` (CuPy) 或 ``data_ptr()`` (PyTorch)。

**场景三：PyTorch CPU 张量 → adnn 张量**

.. code-block:: python

    import numpy as np
    import adnn
    import torch

    src = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)

    # tensor：复制
    t = adnn.tensor(src, device='cpu')
    print(np.shares_memory(t.array(), src.numpy()))   # False

    # as_tensor：同 dtype，共享内存
    s = adnn.as_tensor(src, device='cpu')
    print(np.shares_memory(s.array(), src.numpy()))   # True
    s.array()[0] = 42.0
    print(float(src[0]))                              # 42.0

    # from_dlpack：零拷贝，dtype 完全沿用源张量
    d = adnn.from_dlpack(src)
    print(d.dtype, np.shares_memory(d.array(), src.numpy()))   # float32 True

**场景四：PyTorch CUDA 张量 → adnn 张量**

.. code-block:: python

    import adnn
    import torch

    src_gpu = torch.tensor([1.0, 2.0], dtype=torch.float32, device='cuda:0')

    # tensor：复制，但设备沿用源张量
    t = adnn.tensor(src_gpu)
    print(t.device)                                   # cuda:0
    print(t.array().data.ptr == src_gpu.data_ptr())   # False

    # as_tensor：共享显存
    s = adnn.as_tensor(src_gpu)
    print(s.array().data.ptr == src_gpu.data_ptr())   # True

    # from_dlpack：零拷贝
    d = adnn.from_dlpack(src_gpu)
    print(d.device, d.dtype)                          # cuda:0 float32
    print(d.array().data.ptr == src_gpu.data_ptr())   # True

.. note::
   ``adnn.from_dlpack`` 收到 CUDA 数据但本机没有 CuPy 或没有可见 CUDA 设备时，会抛出
   ``RuntimeError`` 并指明源数据所在的设备编号。

**场景五：adnn 张量 → NumPy 数组**

.. code-block:: python

    import numpy as np
    import adnn

    t = adnn.tensor([1.0, 2.0], dtype=adnn.float32)       # CPU 张量

    # np.array：复制
    a1 = np.array(t)
    print(np.shares_memory(a1, t.array()))            # False

    # np.asarray：零拷贝视图
    a2 = np.asarray(t)
    print(np.shares_memory(a2, t.array()))            # True
    a2[0] = 42.0
    print(t.array()[0])                               # 42.0，写入双向可见

    # np.asarray 指定不同 dtype：复制
    a3 = np.asarray(t, dtype=np.float64)
    print(np.shares_memory(a3, t.array()))            # False

    # CUDA 张量：__array__ 显式拉回主机内存，得到独立副本
    g = adnn.tensor([1.0, 2.0], dtype=adnn.float32, device='cuda')
    a4 = np.asarray(g)
    print(a4.dtype, a4)                               # float32 [1. 2.]

**场景六：adnn 张量 → CuPy 数组**

.. code-block:: python

    import cupy as cp
    import adnn

    g = adnn.tensor([1.0, 2.0], dtype=adnn.float32, device='cuda')

    # cp.array：复制
    c1 = cp.array(g)
    print(c1.data.ptr == g.array().data.ptr)          # False

    # cp.asarray：零拷贝
    c2 = cp.asarray(g)
    print(c2.data.ptr == g.array().data.ptr)          # True
    c2[0] = 42.0
    print(float(g.array()[0]))                        # 42.0，写入双向可见

    # cp.asarray 指定不同 dtype：复制
    c3 = cp.asarray(g, dtype=cp.float64)
    print(c3.data.ptr == g.array().data.ptr)          # False

    # cp.from_dlpack：零拷贝
    c4 = cp.from_dlpack(g)
    print(c4.data.ptr == g.array().data.ptr)          # True

**场景七：adnn 张量 → PyTorch 张量**

.. code-block:: python

    import numpy as np
    import adnn
    import torch

    # CPU 张量
    t = adnn.tensor([1.0, 2.0], dtype=adnn.float32)

    p1 = torch.tensor(t)                              # 复制
    print(np.shares_memory(p1.numpy(), t.array()))    # False

    p2 = torch.as_tensor(t)                           # 同 dtype，共享内存
    print(np.shares_memory(p2.numpy(), t.array()))    # True

    p3 = torch.from_dlpack(t)                         # 零拷贝
    print(np.shares_memory(p3.numpy(), t.array()))    # True

    # CUDA 张量
    g = adnn.tensor([1.0, 2.0], dtype=adnn.float32, device='cuda')

    p4 = torch.as_tensor(g)                           # 共享显存
    print(p4.data_ptr() == g.array().data.ptr)        # True

    p5 = torch.from_dlpack(g)                         # 零拷贝
    print(p5.device, p5.dtype)                        # cuda:0 torch.float32

.. note::
   ``torch.as_tensor`` 与 ``torch.from_dlpack`` 得到的结果与 adnn 张量共享内存，因此在
   PyTorch 侧就地修改（如 ``p2[0] = 42``）会直接改变 adnn 张量的数据。

**场景八：Buffer 协议（memoryview / bytes / np.frombuffer，Python 3.12+）**

.. note::
   PEP 688 仅在 Python 3.12 及以上版本允许纯 Python 对象实现缓冲区协议；更低版本可用
   ``np.asarray(t)``、``t.array()`` 等零拷贝入口替代。

.. code-block:: python

    import numpy as np
    import adnn

    t = adnn.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=adnn.float32)

    mv = memoryview(t)
    print(mv.format, mv.itemsize, mv.ndim, mv.shape, mv.readonly)
    # 'f' 4 2 (2, 2) False

    # CPU 张量的缓冲区直接指向张量内存，写入立刻生效
    mv[0, 0] = 42.0
    print(t.array()[0, 0])                            # 42.0

    # bytes：按 C 顺序导出原始字节
    print(len(bytes(t)), bytes(t) == t.array().tobytes())   # 16 True

    # np.frombuffer：在缓冲区上零拷贝地建立 NumPy 视图
    view = np.frombuffer(memoryview(t), dtype=np.float32)
    print(np.shares_memory(view, t.array()))          # True
    view[1] = 7.0
    print(t.array()[0, 1])                            # 7.0

    # 标量张量：0 维缓冲区
    s = adnn.tensor(3.5)
    print(memoryview(s).ndim, memoryview(s).shape)    # 0 ()

    # CUDA 张量：缓冲区只能位于主机内存，得到的是 CPU 副本
    g = adnn.tensor([1.0, 2.0], dtype=adnn.float32, device='cuda')
    gmv = memoryview(g)
    print(gmv.shape)                                  # (2,)
    gmv[0] = 9.0
    print(float(g.array()[0]))                        # 1.0，写入不回传到显存

**零拷贝判定速查**

.. list-table:: 外部数据 → adnn 张量
  :widths: 22 22 22 34
  :header-rows: 1

  * - 转换方式
    - dtype/设备一致
    - dtype 不一致
    - 说明
  * - ``adnn.tensor``
    - 复制
    - 复制（并转换 dtype）
    - 始终复制，设备与 dtype 沿用源数据
  * - ``adnn.as_tensor``
    - 共享内存
    - 复制
    - 共享的前提是 dtype 与设备都相同
  * - ``adnn.from_dlpack``
    - 共享内存
    - ``device`` 指定目标设备，``copy`` 控制是否复制
    - 默认零拷贝（dtype/设备由源数据决定）；指定不同设备或 copy=True 时复制

.. list-table:: adnn 张量 → 外部数据
  :widths: 20 26 26 28
  :header-rows: 1

  * - 目标
    - 方式
    - CPU 张量
    - CUDA 张量
  * - NumPy
    - ``np.asarray``
    - 共享内存
    - 副本（自动拉回主机）
  * - NumPy
    - ``np.array``
    - 复制
    - 副本
  * - CuPy
    - ``cp.asarray``
    - 副本（搬到显存）
    - 共享显存
  * - CuPy
    - ``cp.array``
    - 复制
    - 复制
  * - PyTorch
    - ``torch.as_tensor``
    - 共享内存
    - 共享显存
  * - PyTorch
    - ``torch.from_dlpack``
    - 共享内存
    - 共享显存
  * - PyTorch
    - ``torch.tensor``
    - 复制
    - 复制
  * - Buffer
    - ``memoryview`` / ``bytes``
    - 共享内存（可写）
    - 主机副本（写入不回传）

张量运算
--------

基本算术运算
~~~~~~~~~~~~

张量支持标准算术运算，每种运算符都有对应的函数形式：

.. list-table:: 基本算术运算
  :widths: 20 25 55
  :header-rows: 1

  * - 运算符
    - 函数
    - 描述
  * - ``x + y``
    - ``adnn.add(x, y)``
    - 逐元素加法
  * - ``x - y``
    - ``adnn.sub(x, y)``
    - 逐元素减法
  * - ``x * y``
    - ``adnn.mul(x, y)``
    - 逐元素乘法
  * - ``x / y``
    - ``adnn.div(x, y)``
    - 逐元素除法（真除法）
  * - ``x ** y``
    - ``adnn.pow(x, y)``
    - 逐元素幂运算
  * - ``x // y``
    - ``adnn.floor_divide(x, y)``
    - 逐元素向下取整除法（无反向梯度，与 PyTorch 一致）
  * - ``x % y``
    - ``adnn.remainder(x, y)``
    - 逐元素取余（余数符号与除数一致）
  * - ``x @ y``
    - ``adnn.matmul(x, y)``
    - 矩阵乘法

运算符只是上述模块级函数的薄封装；``adnn.add`` / ``adnn.sub`` 还支持关键字参数 ``alpha``，
计算 ``x + alpha * y`` / ``x - alpha * y``（``alpha`` 为关键字参数，位置传参会抛 ``TypeError``，
与 PyTorch 一致）。

.. code-block:: python

    x = adnn.tensor([1, 2, 3])
    y = adnn.tensor([4, 5, 6])
    
    # 加法
    z = x + y
    
    # 减法
    z = x - y
    
    # 乘法（逐元素）
    z = x * y
    
    # 除法
    z = x / y
    
    # 向下取整除法与取余
    z = x // y
    z = x % y
    
    # 带 alpha 的加法，等价于 x + 2 * y
    z = adnn.add(x, y, alpha=2)
    
    # 矩阵乘法
    a = adnn.tensor([[1, 2], [3, 4]])
    b = adnn.tensor([[5, 6], [7, 8]])
    c = a @ b  # 矩阵乘法

张量乘积运算
~~~~~~~~~~~~

adnn 支持多种张量乘积运算，每种运算有不同的数学含义和应用场景：

**1. 内积（Dot Product）**

两个向量的内积是一个标量，计算公式为：

.. math::

    \mathbf{a} \cdot \mathbf{b} = \sum_{i} a_i b_i

.. code-block:: python

    import adnn
    
    a = adnn.tensor([1, 2, 3])
    b = adnn.tensor([4, 5, 6])
    
    # 使用 dot 函数
    result = adnn.dot(a, b)  # tensor(32.)
    
    # 或使用 einsum
    result = adnn.einsum('i,i->', a, b)  # tensor(32.)

**2. 外积（Outer Product）**

两个向量的外积是一个矩阵：

.. math::

    (\mathbf{a} \otimes \mathbf{b})_{ij} = a_i b_j

.. code-block:: python

    a = adnn.tensor([1, 2, 3])
    b = adnn.tensor([4, 5])
    
    # 使用 outer 函数
    result = adnn.outer(a, b)  # shape: (3, 2)
    
    # 或使用 einsum
    result = adnn.einsum('i,j->ij', a, b)  # shape: (3, 2)

**3. Hadamard 积（逐元素乘法）**

两个相同形状张量的逐元素乘积：

.. math::

    (\mathbf{A} \circ \mathbf{B})_{ij} = A_{ij} B_{ij}

.. code-block:: python

    A = adnn.tensor([[1, 2], [3, 4]])
    B = adnn.tensor([[5, 6], [7, 8]])
    
    # 使用 * 运算符
    C = A * B  # tensor([[5, 12], [21, 32]])
    
    # 或使用 einsum
    C = adnn.einsum('ij,ij->ij', A, B)  # tensor([[5, 12], [21, 32]])

**4. Kronecker 积**

两个张量的 Kronecker 积是一个块矩阵：

.. math::

    \mathbf{A} \otimes \mathbf{B} = \begin{bmatrix} a_{11}\mathbf{B} & a_{12}\mathbf{B} & \cdots \\ a_{21}\mathbf{B} & a_{22}\mathbf{B} & \cdots \\ \vdots & \vdots & \ddots \end{bmatrix}

.. code-block:: python

    A = adnn.tensor([[1, 2], [3, 4]])
    B = adnn.tensor([[0, 5], [6, 7]])
    
    # 使用 kron 函数
    C = adnn.kron(A, B)
    # tensor([[ 0,  5,  0, 10],
    #         [ 6,  7, 12, 14],
    #         [ 0, 15,  0, 20],
    #         [18, 21, 24, 28]])

**5. 矩阵乘法**

标准矩阵乘法：

.. math::

    (\mathbf{A} \mathbf{B})_{ik} = \sum_{j} A_{ij} B_{jk}

.. code-block:: python

    A = adnn.tensor([[1, 2], [3, 4]])
    B = adnn.tensor([[5, 6], [7, 8]])
    
    # 使用 @ 运算符
    C = A @ B  # tensor([[19, 22], [43, 50]])
    
    # 或使用 matmul 函数
    C = adnn.matmul(A, B)
    
    # 或使用 einsum
    C = adnn.einsum('ij,jk->ik', A, B)

**6. 矢量积（Cross Product）**

两个三维向量的矢量积（叉积）是一个垂直于这两个向量的向量：

.. math::

    \mathbf{a} \times \mathbf{b} = \begin{bmatrix} a_2 b_3 - a_3 b_2 \\ a_3 b_1 - a_1 b_3 \\ a_1 b_2 - a_2 b_1 \end{bmatrix}

.. code-block:: python

    a = adnn.tensor([1., 2., 3.])
    b = adnn.tensor([4., 5., 6.])
    
    # 使用 cross 函数
    result = adnn.linalg.cross(a, b)  # tensor([-3., 6., -3.])
    
    # 批量矢量积
    a_batch = adnn.tensor([[1., 2., 3.], [4., 5., 6.]])
    b_batch = adnn.tensor([[4., 5., 6.], [1., 2., 3.]])
    result = adnn.linalg.cross(a_batch, b_batch)  # shape: (2, 3)

**乘积运算对比表**

.. list-table:: 张量乘积运算对比
    :widths: 20 25 30 25
    :header-rows: 1

    * - 运算类型
      - 输入形状
      - 输出形状
      - 函数/运算符
    * - 内积
      - (n,), (n,)
      - ()
      - ``dot``, ``einsum('i,i->')``
    * - 外积
      - (m,), (n,)
      - (m, n)
      - ``outer``, ``einsum('i,j->ij')``
    * - Hadamard 积
      - (m, n), (m, n)
      - (m, n)
      - ``*``, ``einsum('ij,ij->ij')``
    * - Kronecker 积
      - (m, n), (p, q)
      - (m*p, n*q)
      - ``kron``
    * - 矩阵乘法
      - (m, n), (n, p)
      - (m, p)
      - ``@``, ``matmul``, ``einsum('ij,jk->ik')``
    * - 矢量积
      - (3,), (3,) 或 (..., 3), (..., 3)
      - (3,) 或 (..., 3)
      - ``cross``

数学函数
~~~~~~~~

adnn 提供了广泛的数学函数，以下是常用的数学函数列表：

**基本数学函数**

.. list-table:: 基本数学函数
  :widths: 15 45 40
  :header-rows: 1

  * - 函数名
    - 功能描述
    - 示例
  * - ``abs``
    - 计算绝对值
    - ``adnn.abs(x)``
  * - ``sqrt``
    - 计算平方根
    - ``adnn.sqrt(x)``
  * - ``square``
    - 计算平方
    - ``adnn.square(x)``
  * - ``pow``
    - 计算幂
    - ``adnn.pow(x, y)``
  * - ``exp``
    - 计算指数函数
    - ``adnn.exp(x)``
  * - ``exp2``
    - 计算 2 的幂
    - ``adnn.exp2(x)``
  * - ``log``
    - 计算自然对数
    - ``adnn.log(x)``
  * - ``log10``
    - 计算以 10 为底的对数
    - ``adnn.log10(x)``
  * - ``log2``
    - 计算以 2 为底的对数
    - ``adnn.log2(x)``
  * - ``sign``
    - 计算符号函数
    - ``adnn.sign(x)``
  * - ``ceil``
    - 向上取整
    - ``adnn.ceil(x)``
  * - ``floor``
    - 向下取整
    - ``adnn.floor(x)``
  * - ``round``
    - 四舍五入
    - ``adnn.round(x)``
  * - ``trunc``
    - 截断小数部分
    - ``adnn.trunc(x)``

**三角函数**

.. list-table:: 三角函数
  :widths: 15 45 40
  :header-rows: 1

  * - 函数名
    - 功能描述
    - 示例
  * - ``sin``
    - 计算正弦值
    - ``adnn.sin(x)``
  * - ``cos``
    - 计算余弦值
    - ``adnn.cos(x)``
  * - ``tan``
    - 计算正切值
    - ``adnn.tan(x)``
  * - ``arcsin``
    - 计算反正弦值
    - ``adnn.arcsin(x)``
  * - ``arccos``
    - 计算反余弦值
    - ``adnn.arccos(x)``
  * - ``arctan``
    - 计算反正切值
    - ``adnn.arctan(x)``
  * - ``arctan2``
    - 计算两个张量的反正切值
    - ``adnn.arctan2(y, x)``

.. note::

   ``asin`` / ``acos`` / ``atan`` 是 ``arcsin`` / ``arccos`` / ``arctan`` 的
   torch 兼容别名；``atan2`` 是 ``arctan2`` 的别名。

**双曲函数**

.. list-table:: 双曲函数
  :widths: 15 45 40
  :header-rows: 1

  * - 函数名
    - 功能描述
    - 示例
  * - ``sinh``
    - 计算双曲正弦值
    - ``adnn.sinh(x)``
  * - ``cosh``
    - 计算双曲余弦值
    - ``adnn.cosh(x)``
  * - ``tanh``
    - 计算双曲正切值
    - ``adnn.tanh(x)``
  * - ``arcsinh``
    - 计算反双曲正弦值
    - ``adnn.arcsinh(x)``
  * - ``arccosh``
    - 计算反双曲余弦值
    - ``adnn.arccosh(x)``
  * - ``arctanh``
    - 计算反双曲正切值
    - ``adnn.arctanh(x)``

.. note::

   ``asinh`` / ``acosh`` / ``atanh`` 是 ``arcsinh`` / ``arccosh`` / ``arctanh``
   的 torch 兼容别名。

**数学函数示例**

.. code-block:: python

    import adnn

    # 创建示例张量
    x = adnn.tensor([-2.5, 0.0, 1.5, 3.0])
    print("原始张量:", x)

    # 基本数学函数
    print("\n1. 基本数学函数:")
    print("绝对值:", adnn.abs(x))
    print("平方根:", adnn.sqrt(adnn.abs(x)))
    print("平方:", adnn.square(x))
    print("指数:", adnn.exp(x))
    print("自然对数:", adnn.log(adnn.abs(x) + 1e-10))

    # 取整函数
    print("\n2. 取整函数:")
    print("向上取整:", adnn.ceil(x))
    print("向下取整:", adnn.floor(x))
    print("四舍五入:", adnn.round(x))
    print("截断:", adnn.trunc(x))

    # 三角函数
    print("\n3. 三角函数:")
    angles = adnn.tensor([0, adnn.pi/4, adnn.pi/2, adnn.pi])
    print("角度:", angles)
    print("正弦:", adnn.sin(angles))
    print("余弦:", adnn.cos(angles))
    print("正切:", adnn.tan(angles))

    # 双曲函数
    print("\n4. 双曲函数:")
    print("双曲正弦:", adnn.sinh(x))
    print("双曲余弦:", adnn.cosh(x))
    print("双曲正切:", adnn.tanh(x))

统计函数
~~~~~~~~~

adnn 提供了多种张量统计函数，用于张量分析。以下是常用的统计函数列表：

**常用统计函数**

.. list-table:: 统计函数
  :widths: 15 45 40
  :header-rows: 1

  * - 函数名
    - 功能描述
    - 示例
  * - ``sum``
    - 计算张量元素的和
    - ``adnn.sum(x)``
  * - ``logsumexp``
    - 计算张量元素的 log-sum-exp（数值稳定，支持复数）
    - ``adnn.logsumexp(x, dim=-1)``
  * - ``sumall``
    - 计算多个张量的和（adnn 特有）
    - ``adnn.sumall(x, y, z)``
  * - ``isum``
    - 智能求和，根据参数自动选择合适的求和方式（adnn 特有）
    - ``adnn.isum(x, y, z)``
  * - ``mean``
    - 计算张量元素的平均值
    - ``adnn.mean(x)``
  * - ``var``
    - 计算张量元素的方差
    - ``adnn.var(x)``
  * - ``std``
    - 计算张量元素的标准差
    - ``adnn.std(x)``
  * - ``norm``
    - 计算张量的范数
    - ``adnn.norm(x)``
  * - ``max``
    - 计算张量元素的最大值
    - ``adnn.max(x)``
  * - ``min``
    - 计算张量元素的最小值
    - ``adnn.min(x)``
  * - ``maximum``
    - 计算两个张量的元素级最大值
    - ``adnn.maximum(x, y)``
  * - ``minimum``
    - 计算两个张量的元素级最小值
    - ``adnn.minimum(x, y)``
  * - ``where``
    - 根据条件选择元素
    - ``adnn.where(condition, x, y)``
  * - ``clamp``
    - 将张量值限制在一个范围内
    - ``adnn.clamp(x, min, max)``
  * - ``sort``
    - 对张量元素进行排序
    - ``adnn.sort(x)``
  * - ``argsort``
    - 返回对张量排序的索引
    - ``adnn.argsort(x)``
  * - ``argmax``
    - 返回最大值的索引
    - ``x.argmax()``
  * - ``argmin``
    - 返回最小值的索引
    - ``x.argmin()``
  * - ``prod``
    - 计算张量元素的乘积
    - ``adnn.prod(x)``
  * - ``dot``
    - 计算两个张量的点积
    - ``adnn.dot(x, y)``

**统计函数示例**

.. code-block:: python

    import adnn

    # 创建示例张量
    x = adnn.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    y = adnn.tensor([[2.0, 1.0, 4.0], [3.0, 6.0, 5.0], [8.0, 7.0, 10.0]])
    z = adnn.tensor([[1.0, 3.0, 2.0], [4.0, 2.0, 1.0], [3.0, 4.0, 5.0]])
    print("原始张量 x:", x)
    print("原始张量 y:", y)
    print("原始张量 z:", z)

    # 1. sum 函数
    print("\n1. sum 函数:")
    print("所有元素的和:", adnn.sum(x))
    print("沿轴 0 的和:", adnn.sum(x, dim=0))
    print("沿轴 1 的和:", adnn.sum(x, dim=1))

    # 2. sumall 函数
    print("\n2. sumall 函数:")
    print("多个张量的和:", adnn.sumall(x, y, z))

    # 3. mean 函数
    print("\n3. mean 函数:")
    print("所有元素的平均值:", adnn.mean(x))
    print("沿轴 0 的平均值:", adnn.mean(x, dim=0))

    # 4. max 和 min 函数
    print("\n4. max 和 min 函数:")
    print("最大值:", adnn.max(x))
    print("最小值:", adnn.min(x))
    print("沿轴 0 的最大值:", adnn.max(x, dim=0))
    print("沿轴 1 的最小值:", adnn.min(x, dim=1))

    # 5. where 函数
    print("\n5. where 函数:")
    condition = x > 5
    result = adnn.where(condition, x, y)
    print("条件 (x > 5):", condition)
    print("where 结果:", result)

**sum 函数**

**功能描述：** 计算张量元素的和。常用于损失计算、特征聚合、统计汇总等场景。

**参数：**

.. list-table::
  :widths: 15 20 65
  :header-rows: 1

  * - 参数名
    - 类型
    - 描述
  * - ``x``
    - TN
    - 输入张量
  * - ``dim``
    - int, tuple, None
    - 求和维度。None 表示对所有元素求和（默认），int 表示沿指定轴求和，tuple 表示沿多个轴求和
  * - ``keepdim``
    - bool
    - 是否保持原张量的维度数，默认为 False

**返回值：** 求和结果张量

**示例代码：**

.. code-block:: python

    import adnn

    x = adnn.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    print("所有元素的和:", adnn.sum(x))
    # tensor(21.)

    print("沿轴 0 的和:", adnn.sum(x, dim=0))
    # tensor([5., 7., 9.])

    print("沿轴 1 的和:", adnn.sum(x, dim=1, keepdim=True))
    # tensor([[ 6.],
    #         [15.]])

**mean 函数**

**功能描述：** 计算张量元素的平均值。常用于数据归一化、特征统计、损失计算等场景。

**参数：**

.. list-table::
  :widths: 15 20 65
  :header-rows: 1

  * - 参数名
    - 类型
    - 描述
  * - ``x``
    - TN
    - 输入张量
  * - ``dim``
    - int, tuple, None
    - 求平均的维度。None 表示对所有元素求平均（默认）
  * - ``keepdim``
    - bool
    - 是否保持原张量的维度数，默认为 False

**返回值：** 平均值张量

**示例代码：**

.. code-block:: python

    import adnn

    x = adnn.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    print("所有元素的平均值:", adnn.mean(x))
    # tensor(3.5)

    print("沿轴 0 的平均值:", adnn.mean(x, dim=0))
    # tensor([2.5, 3.5, 4.5])

**var 函数**

**功能描述：** 计算张量元素的方差。常用于数据分布分析、标准化处理等场景。

**参数：**

.. list-table::
  :widths: 15 20 65
  :header-rows: 1

  * - 参数名
    - 类型
    - 描述
  * - ``x``
    - TN
    - 输入张量
  * - ``dim``
    - int, tuple, None
    - 计算方差的维度。None 表示对所有元素计算方差（默认）
  * - ``unbiased``
    - bool
    - 是否使用无偏估计（贝塞尔校正），默认为 True
  * - ``keepdim``
    - bool
    - 是否保持原张量的维度数，默认为 False

**返回值：** 方差张量

**示例代码：**

.. code-block:: python

    import adnn

    x = adnn.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    print("所有元素的方差:", adnn.var(x))
    # tensor(3.5)

    print("沿轴 0 的方差:", adnn.var(x, dim=0))
    # tensor([4.5, 4.5, 4.5])

**max/min 函数**

**功能描述：** 计算张量元素的最大值或最小值。常用于极值检测、特征选择、数据范围分析等场景。

**参数：**

.. list-table::
  :widths: 15 20 65
  :header-rows: 1

  * - 参数名
    - 类型
    - 描述
  * - ``x``
    - TN
    - 输入张量
  * - ``dim``
    - int, tuple, None
    - 求极值的维度。None 表示返回全局极值（默认），指定维度时返回该维度上的极值及索引
  * - ``keepdim``
    - bool
    - 是否保持原张量的维度数，默认为 False

**返回值：** dim 为 None 时返回标量张量；指定 dim 时返回 namedtuple ，包含 ``values`` （极值张量）和 ``indices`` （索引张量）两个字段

**示例代码：**

.. code-block:: python

    import adnn

    x = adnn.tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    print("最大值:", adnn.max(x))
    # tensor(6.)

    print("最小值:", adnn.min(x))
    # tensor(1.)

    result = adnn.max(x, dim=0)
    print("沿轴 0 的最大值:", result.values)
    # tensor([4., 5., 6.])
    print("沿轴 0 的索引:", result.indices)
    # tensor([1, 0, 1])

    result = adnn.min(x, dim=1)
    print("沿轴 1 的最小值:", result.values)
    # tensor([1., 2.])
    print("沿轴 1 的索引:", result.indices)
    # tensor([0, 1])

**argmax/argmin 函数**

**功能描述：** 返回张量中最大值或最小值的索引。常用于分类预测、极值定位等场景。argmax/argmin 是张量的方法。

**参数：**

.. list-table::
  :widths: 15 20 65
  :header-rows: 1

  * - 参数名
    - 类型
    - 描述
  * - ``dim``
    - int, None
    - 查找极值索引的维度。None 表示返回全局展平索引（默认）
  * - ``keepdim``
    - bool
    - 是否保持原张量的维度数，默认为 False

**返回值：** 索引张量（int64 类型）

**示例代码：**

.. code-block:: python

    import adnn

    x = adnn.tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    print("全局最大值索引:", x.argmax())
    # tensor(5)

    print("沿轴 0 的最大值索引:", x.argmax(dim=0))
    # tensor([1, 0, 1])

    print("沿轴 1 的最小值索引:", x.argmin(dim=1))
    # tensor([0, 1])

**where 函数**

**功能描述：** 根据条件选择元素或返回满足条件的元素索引。常用于条件筛选、掩码操作、分段函数实现等场景。

**参数：**

.. list-table::
  :widths: 15 30 55
  :header-rows: 1

  * - 参数名
    - 类型
    - 描述
  * - ``cond``
    - TN
    - 条件张量（布尔类型）
  * - ``x``
    - TN, int, float, None
    - 条件为 True 时选取的值，默认为 None
  * - ``y``
    - TN, int, float, None
    - 条件为 False 时选取的值，默认为 None

**返回值：** 当 x 和 y 均为 None 时，返回满足条件的元素索引元组（tuple of TN）；否则返回根据条件选择后的张量（TN）

**示例代码：**

.. code-block:: python

    import adnn

    # 创建示例张量
    x = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    y = adnn.tensor([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
    print("原始张量 x:")
    print(x)
    print("原始张量 y:")
    print(y)

    # 用法 1: 只提供条件，返回满足条件的元素索引
    print("\n用法 1: 只提供条件")
    condition = x > 5
    indices = adnn.where(condition)
    print("条件 (x > 5):")
    print(condition)
    print("满足条件的元素索引:")
    print("行索引:", indices[0])
    print("列索引:", indices[1])
    print("索引元组:", indices)

    # 用法 2: 提供条件、x 和 y，根据条件选择元素
    print("\n用法 2: 提供条件、x 和 y")
    
    # 基本用法
    result1 = adnn.where(condition, x, y)
    print("基本用法结果 (x > 5 时取 x，否则取 y):")
    print(result1)
    
    # 使用标量作为 x 或 y
    result2 = adnn.where(condition, 100, y)
    print("\n使用标量作为 x 的结果 (x > 5 时取 100，否则取 y):")
    print(result2)
    
    result3 = adnn.where(condition, x, 0)
    print("\n使用标量作为 y 的结果 (x > 5 时取 x，否则取 0):")
    print(result3)

    # 使用不同形状的张量（会自动广播）
    print("\n使用不同形状的张量")
    condition_1d = adnn.tensor([True, False, True])  # 1D 条件
    x_1d = adnn.tensor([100, 200, 300])  # 1D x
    
    result4 = adnn.where(condition_1d, x_1d, y)
    print("1D 条件和 1D x 与 2D y 的结果:")
    print(result4)

    # 带梯度跟踪的 where 函数
    print("\n带梯度跟踪的 where 函数")
    x_grad = adnn.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    y_grad = adnn.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], requires_grad=True)
    condition_grad = x_grad > 3.0
    
    result_grad = adnn.where(condition_grad, x_grad, y_grad)
    print("带梯度的结果:")
    print(result_grad)
    
    # 计算梯度
    sum_result = adnn.sum(result_grad)
    sum_result.backward()
    
    print("\n梯度计算结果:")
    print("x_grad 的梯度:")
    print(x_grad.grad)
    print("y_grad 的梯度:")
    print(y_grad.grad)

**clamp_ 函数**

**功能描述：** 将张量的每个元素原地限制在 [min, max] 范围内（原地操作，直接修改张量数据）。常用于梯度裁剪、数据范围限制等场景。

**参数：**

.. list-table::
  :widths: 15 30 55
  :header-rows: 1

  * - 参数名
    - 类型
    - 描述
  * - ``min``
    - float, TN, None
    - 下限值，可以是标量或张量，None 表示不限制下限，默认为 None
  * - ``max``
    - float, TN, None
    - 上限值，可以是标量或张量，None 表示不限制上限，默认为 None

**返回值：** 返回自身张量（self），元素已被原地裁剪。

**示例代码：**

.. code-block:: python

    import adnn

    x = adnn.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    print("原始张量:", x)
    # tensor([1., 2., 3., 4., 5.])

    x.clamp_(min=2.0, max=4.0)
    print("原地裁剪后:", x)
    # tensor([2., 2., 3., 4., 4.])

**clamp 函数**

**功能描述：** 将张量的每个元素限制在 [min, max] 范围内，返回新张量（非原地操作，不修改原张量）。常用于梯度裁剪、数据范围限制等场景。

**参数：**

.. list-table::
  :widths: 15 30 55
  :header-rows: 1

  * - 参数名
    - 类型
    - 描述
  * - ``x``
    - TN
    - 输入张量
  * - ``min``
    - float, TN, None
    - 下限值，可以是标量或张量，None 表示不限制下限，默认为 None
  * - ``max``
    - float, TN, None
    - 上限值，可以是标量或张量，None 表示不限制上限，默认为 None

**返回值：** 返回新张量，元素被裁剪到 [min, max] 范围内。不修改原张量。

**示例代码：**

.. code-block:: python

    import adnn

    x = adnn.tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    print("原始张量:", x)
    # tensor([[1., 5., 3.],
    #         [4., 2., 6.]])

    result = adnn.clamp(x, min=2.0, max=5.0)
    print("裁剪结果:", result)
    # tensor([[2., 5., 3.],
    #         [4., 2., 5.]])

    print("原张量不变:", x)
    # tensor([[1., 5., 3.],
    #         [4., 2., 6.]])

**sumall 函数的效率优势**

``sumall`` 是 **adnn 特有** 的多张量求和接口。它比使用张量加法运算更高效，特别是在梯度跟踪方面，因为：

1. **减小计算图**：使用 `sumall` 时，计算图减小到只有一层，无论有多少个张量相加。
2. **可扩展的效率**：使用张量加法运算符 (`+`) 时，计算图会随着张量的增加而线性变大，导致图复杂度增加。
3. **更快的梯度跟踪**：`sumall` 的简单图结构在反向传播时会产生更快的梯度计算，尤其是在对多个张量求和时。

**梯度跟踪效率示例**

.. code-block:: python

    import adnn

    # 创建带梯度跟踪的张量
    x = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = adnn.tensor([4.0, 5.0, 6.0], requires_grad=True)
    z = adnn.tensor([7.0, 8.0, 9.0], requires_grad=True)
    w = adnn.tensor([10.0, 11.0, 12.0], requires_grad=True)

    # 使用 sumall（更高效）
    print("\n使用 sumall:")
    result_sumall = adnn.sumall(x, y, z, w).sum()
    result_sumall.backward()
    print("x.grad:", x.grad)
    print("y.grad:", y.grad)
    print("z.grad:", z.grad)
    print("w.grad:", w.grad)

    # 重置梯度
    x.grad = None
    y.grad = None
    z.grad = None
    w.grad = None

    # 使用加法运算符（效率较低）
    print("\n使用加法运算符:")
    result_addition = (x + y + z + w).sum()
    result_addition.backward()
    print("x.grad:", x.grad)
    print("y.grad:", y.grad)
    print("z.grad:", z.grad)
    print("w.grad:", w.grad)

**其他统计函数示例**

.. code-block:: python

    import adnn

    # 创建示例张量
    x = adnn.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    y = adnn.tensor([[2.0, 1.0, 4.0], [3.0, 6.0, 5.0], [8.0, 7.0, 10.0]])
    print("原始张量 x:", x)
    print("原始张量 y:", y)

    # 1. clamp 函数
    print("\n1. clamp 函数:")
    clamped = adnn.clamp(x, min=3.0, max=7.0)
    print("限制在 3 和 7 之间:", clamped)

    # 2. argmax 函数
    print("\n2. argmax 函数:")
    print("最大值的索引:", x.argmax())
    print("沿轴 0 的最大值索引:", x.argmax(dim=0))

    # 3. maximum 函数
    print("\n3. maximum 函数:")
    max_result = adnn.maximum(x, y)
    print("x 和 y 的元素级最大值:", max_result)

    # 4. sort 和 argsort 函数
    print("\n4. sort 和 argsort 函数:")
    sorted_x, indices = adnn.sort(x, dim=1)
    print("沿轴 1 排序:", sorted_x)
    print("排序索引:", indices)
    
    argsorted = adnn.argsort(x, dim=1)
    print("沿轴 1 的排序索引:", argsorted)

**带梯度跟踪的统计函数示例**

.. code-block:: python

    import adnn

    # 创建带梯度跟踪的张量
    x = adnn.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    print("带梯度的原始张量:", x)

    # 1. sum 带梯度跟踪
    print("\n1. sum 带梯度跟踪:")
    sum_result = adnn.sum(x)
    print("sum 结果:", sum_result)
    sum_result.backward()
    print("sum 的梯度:", x.grad)

    # 重置梯度
    x.grad = None

    # 2. mean 带梯度跟踪
    print("\n2. mean 带梯度跟踪:")
    mean_result = adnn.mean(x)
    print("mean 结果:", mean_result)
    mean_result.backward()
    print("mean 的梯度:", x.grad)

    # 重置梯度
    x.grad = None

    # 3. max 带梯度跟踪
    print("\n3. max 带梯度跟踪:")
    max_result = adnn.max(x)
    print("max 结果:", max_result)
    max_result.backward()
    print("max 的梯度:", x.grad)

张量比较运算符
~~~~~~~~~~~~~~~~

adnn 支持多种张量比较运算符，用于比较张量元素。

.. list-table:: 张量比较运算符
  :widths: 15 35 25 25
  :header-rows: 1

  * - 运算符
    - 功能描述
    - 示例
    - 结果类型
  * - ``==``
    - 等于
    - ``x == y``
    - 布尔张量
  * - ``!=``
    - 不等于
    - ``x != y``
    - 布尔张量
  * - ``<``
    - 小于
    - ``x < y``
    - 布尔张量
  * - ``<=``
    - 小于等于
    - ``x <= y``
    - 布尔张量
  * - ``>``
    - 大于
    - ``x > y``
    - 布尔张量
  * - ``>=``
    - 大于等于
    - ``x >= y``
    - 布尔张量

**比较运算符示例**

.. code-block:: python

    import adnn

    # 创建示例张量
    x = adnn.tensor([1, 2, 3, 4])
    y = adnn.tensor([2, 2, 2, 2])
    print("x:", x)
    print("y:", y)

    # 比较运算
    print("\n比较运算结果:")
    print("x == y:", x == y)
    print("x != y:", x != y)
    print("x < y:", x < y)
    print("x <= y:", x <= y)
    print("x > y:", x > y)
    print("x >= y:", x >= y)

张量位操作运算符
~~~~~~~~~~~~~~~~

adnn 支持多种张量位操作运算符，用于对整数张量进行位操作。
对布尔张量，位操作在 True/False 域上进行，效果等价于对应的逻辑运算。
左操作数为标量时，反射运算符（如 ``5 & x``、``True | x``）同样可用，与 PyTorch 行为一致。

.. list-table:: 张量位操作运算符
  :widths: 15 35 25 25
  :header-rows: 1

  * - 运算符
    - 功能描述
    - 示例
    - 结果类型
  * - ``&``
    - 按位与
    - ``x & y``
    - 整数张量
  * - ``|``
    - 按位或
    - ``x | y``
    - 整数张量
  * - ``^``
    - 按位异或
    - ``x ^ y``
    - 整数张量
  * - ``~``
    - 按位取反
    - ``~x``
    - 整数张量
  * - ``<<``
    - 左移
    - ``x << y``
    - 整数张量
  * - ``>>``
    - 右移
    - ``x >> y``
    - 整数张量

**位操作运算符示例**

.. code-block:: python

    import adnn

    # 创建整数张量
    x = adnn.tensor([1, 3, 5, 7], dtype=adnn.int32)
    y = adnn.tensor([1, 2, 3, 4], dtype=adnn.int32)
    print("x:", x)
    print("y:", y)

    # 位操作
    print("\n位操作结果:")
    print("x & y:", x & y)
    print("x | y:", x | y)
    print("x ^ y:", x ^ y)
    print("~x:", ~x)
    print("x << 1:", x << 1)
    print("x >> 1:", x >> 1)

张量逻辑运算函数
~~~~~~~~~~~~~~~~

逻辑运算函数将元素按布尔值处理（非零为 True），无论输入是什么 dtype 都返回布尔张量。
它们与位运算符的区别在于：``&`` 作用于整数的二进制位，而 ``logical_and`` 把每个元素整体当作真值处理。

.. list-table:: 张量逻辑运算函数
  :widths: 25 45 30
  :header-rows: 1

  * - 函数
    - 功能描述
    - 示例
  * - ``logical_and``
    - 逻辑与
    - ``adnn.logical_and(x, y)``
  * - ``logical_or``
    - 逻辑或
    - ``adnn.logical_or(x, y)``
  * - ``logical_xor``
    - 逻辑异或
    - ``adnn.logical_xor(x, y)``
  * - ``logical_not``
    - 逻辑非
    - ``adnn.logical_not(x)``

**逻辑运算函数示例**

.. code-block:: python

    import adnn

    # 整数张量：非零视为 True
    x = adnn.tensor([1, 0, 3, 0])
    y = adnn.tensor([2, 0, 0, 4])

    # 逻辑运算返回布尔张量
    print(adnn.logical_and(x, y))     # tensor([ True, False, False, False])
    print(adnn.logical_or(x, y))      # tensor([ True, False,  True,  True])
    print(adnn.logical_xor(x, y))     # tensor([False, False,  True,  True])
    print(adnn.logical_not(x))        # tensor([False,  True, False,  True])

    # other 可为标量，与张量一样支持广播
    print(adnn.logical_and(x, 2))     # tensor([ True, False,  True, False])

张量检查和比较函数
~~~~~~~~~~~~~~~~~~

adnn 提供了多种张量检查和比较函数，用于检查张量的属性或比较多个张量。

.. list-table:: 张量检查和比较函数
  :widths: 15 45 40
  :header-rows: 1

  * - 函数名
    - 功能描述
    - 示例
  * - ``all``
    - 检查张量所有元素是否为真
    - ``x.all()``
  * - ``any``
    - 检查张量是否有任何元素为真
    - ``x.any()``
  * - ``allclose``
    - 检查两个张量是否在容差范围内相等
    - ``adnn.allclose(x, y, rtol=1e-05, atol=1e-08)``
  * - ``equal``
    - 检查两个张量是否元素级相等
    - ``adnn.equal(x, y)``
  * - ``not_equal``
    - 检查两个张量是否元素级不相等
    - ``adnn.not_equal(x, y)``
  * - ``nonzero``
    - 返回非零元素的索引
    - ``adnn.nonzero(x)``
  * - ``unique``
    - 返回张量中的唯一元素
    - ``adnn.unique(x)``

**检查和比较函数示例**

.. code-block:: python

    import adnn

    # 创建示例张量
    x = adnn.tensor([True, True, True])
    y = adnn.tensor([True, False, True])
    z = adnn.tensor([1.0, 2.0, 3.0])
    w = adnn.tensor([1.0, 2.0000001, 3.0])

    print("x:", x)
    print("y:", y)
    print("z:", z)
    print("w:", w)

    # 检查函数
    print("\n1. 检查函数:")
    print("all(x):", x.all())
    print("any(y):", y.any())

    # 比较函数
    print("\n2. 比较函数:")
    print("equal(z, w):", adnn.equal(z, w))
    print("not_equal(z, w):", adnn.not_equal(z, w))
    print("allclose(z, w):", adnn.allclose(z, w))
    print("allclose(z, w, rtol=1e-03):", adnn.allclose(z, w, rtol=1e-03))

形状和维度操作函数
~~~~~~~~~~~~~~~~~~

以下表格列出了 adnn 支持的所有与形状、维度操作有关的函数：

.. list-table:: 形状和维度操作函数
  :widths: 15 55 30
  :header-rows: 1

  * - 函数名
    - 功能描述
    - 示例
  * - ``reshape``
    - 改变张量的形状，不改变数据，支持-1自动推理
    - ``x.reshape(3, 2)`` 或 ``x.reshape(-1, 2)``
  * - ``view``
    - 返回共享存储的新张量对象，即使形状不变也不返回原对象；步长不兼容时抛出异常而不是复制数据，此时可显式改用reshape
    - ``x.view(3, 2)``
  * - ``flatten``
    - 将张量的指定维度范围展平为一维
    - ``x.flatten(start_dim=0, end_dim=-1)``
  * - ``squeeze``
    - 移除大小为1的维度
    - ``x.squeeze()`` 或 ``x.squeeze(0)``
  * - ``unsqueeze``
    - 在指定位置添加大小为1的维度
    - ``x.unsqueeze(0)``
  * - ``expand``
    - 扩展张量到指定形状，只能扩展大小为1的维度
    - ``x.expand(3, 4)`` 或 ``x.expand(-1, 4)``
  * - ``expand_as``
    - 扩展张量到与另一个张量相同的形状
    - ``x.expand_as(y)``
  * - ``repeat``
    - 沿指定维度重复张量的元素
    - ``x.repeat(2, 3)``
  * - ``transpose``
    - 交换张量的两个指定维度
    - ``x.transpose(0, 1)``
  * - ``permute``
    - 按照指定的维度顺序重新排列张量的维度
    - ``x.permute(2, 0, 1)``
  * - ``flip``
    - 沿指定维度翻转张量
    - ``x.flip([0, 1])``
  * - ``T``
    - 张量转置属性，对于高维张量反转整个维度顺序
    - ``x.T``
  * - ``mT``
    - 矩阵转置属性，只交换最后两个维度
    - ``x.mT``
  * - ``H``
    - 张量共轭转置属性
    - ``x.H``
  * - ``mH``
    - 矩阵共轭转置属性，最后两个维度的共轭转置
    - ``x.mH``
  * - ``cat`` / ``concatenate``
    - 沿指定维度连接张量序列
    - ``adnn.cat([x, y], dim=0)``
  * - ``stack``
    - 沿新维度堆叠张量序列
    - ``adnn.stack([x, y], dim=0)``
  * - ``vstack``
    - 垂直堆叠张量，一维张量作为行堆叠，多维张量沿第0轴连接
    - ``adnn.vstack([x, y])``
  * - ``hstack``
    - 水平堆叠张量，一维张量水平连接，多维张量沿第1轴连接
    - ``adnn.hstack([x, y])``
  * - ``split``
    - 沿指定维度将张量分割成多个块（按块大小分割）
    - ``adnn.split(x, 2, dim=0)`` 或 ``adnn.split(x, [2, 3], dim=0)``
  * - ``tensor_split``
    - 沿指定维度将张量分割成多个块（按段数或索引分割）
    - ``adnn.tensor_split(x, 3, dim=0)`` 或 ``adnn.tensor_split(x, [2, 4], dim=0)``
  * - ``vsplit``
    - 垂直分割张量（沿第0维），将张量分割为多个子张量
    - ``adnn.vsplit(x, 3)`` 或 ``adnn.vsplit(x, [2, 4])``
  * - ``hsplit``
    - 水平分割张量（沿第1维），将张量分割为多个子张量
    - ``adnn.hsplit(x, 2)`` 或 ``adnn.hsplit(x, [1, 3])``
  * - ``dsplit``
    - 深度分割张量（沿第2维），将3D+张量分割为多个子张量
    - ``adnn.dsplit(x, 3)`` 或 ``adnn.dsplit(x, [2, 4])``
  * - ``dstack``
    - 深度堆叠张量，沿第2维堆叠（1D/2D张量会先reshape）
    - ``adnn.dstack([x, y])``

张量类型转换
------------

adnn 提供了多种函数用于张量类型转换，包括数据类型转换和设备切换。

**数据类型转换函数**

.. list-table:: 数据类型转换函数
  :widths: 15 45 40
  :header-rows: 1

  * - 函数名
    - 功能描述
    - 示例
  * - ``type``
    - 将张量转换为指定数据类型
    - ``x.type(adnn.float64)``
  * - ``type_as``
    - 将张量转换为与另一个张量相同的数据类型
    - ``x.type_as(y)``
  * - ``to``
    - 通用转换函数，可转换数据类型和设备
    - ``x.to(adnn.float32)`` 或 ``x.to('cuda')``
  * - ``bool``
    - 将张量转换为布尔类型
    - ``x.bool()``
  * - ``float``
    - 将张量转换为 float32 类型
    - ``x.float()``
  * - ``double``
    - 将张量转换为 float64 类型
    - ``x.double()``
  * - ``real``
    - 返回复数张量的实部
    - ``x.real()``
  * - ``imag``
    - 返回复数张量的虚部
    - ``x.imag()``
  * - ``conj``
    - 返回复数张量的共轭
    - ``x.conj()``

**设备切换函数**

.. list-table:: 设备切换函数
  :widths: 15 45 40
  :header-rows: 1

  * - 函数名
    - 功能描述
    - 示例
  * - ``cuda``
    - 将张量移至 CUDA 设备
    - ``x.cuda()`` 或 ``x.cuda(0)``
  * - ``cpu``
    - 将张量移至 CPU 设备
    - ``x.cpu()``
  * - ``to``
    - 通用设备切换函数
    - ``x.to('cuda')`` 或 ``x.to('cpu')``

**to() 函数详细参数说明**

.. list-table:: to() 函数参数
  :widths: 15 30 40 15
  :header-rows: 1
  :align: center

  * - 参数名
    - 类型
    - 描述
    - 默认值
  * - ``other``
    - TN
    - 另一个张量，使用其device和dtype作为目标进行迁移
    - None
  * - ``device``
    - str 或 Device
    - 目标设备，可以是字符串（如'cpu'、'cuda'）或Device对象
    - None
  * - ``dtype``
    - dtype
    - 目标数据类型，可以是Python类型、NumPy dtype、字符串或adnn dtype
    - None
  * - ``non_blocking``
    - bool
    - CPU→GPU 传输是否异步。True 时拷贝在 CUDA 流上异步完成并尽快返回；False（默认）时返回前等待拷贝完成。GPU→CPU 始终同步
    - False
  * - ``copy``
    - bool
    - 如果为True，则总是返回副本，即使设备和数据类型相同
    - False

**to() 函数使用示例**

.. code-block:: python

    import adnn

    # 转换数据类型
    x = adnn.tensor([1.0, 2.0, 3.0], dtype=adnn.float32)
    y = x.to(adnn.float64)
    print(f"转换后数据类型: {y.dtype}")

    # 转换设备
    x = adnn.tensor([1.0, 2.0, 3.0], device='cpu')
    y = x.to('cuda')
    print(f"转换后设备: {y.device}")

    # 同时转换数据类型和设备
    x = adnn.tensor([1.0, 2.0, 3.0], dtype=adnn.float32, device='cpu')
    y = x.to(adnn.float64, device='cuda')
    print(f"转换后数据类型: {y.dtype}, 设备: {y.device}")

    # 使用关键字参数
    x = adnn.tensor([1.0, 2.0, 3.0])
    y = x.to(dtype=adnn.float64, device='cuda')

    # 从另一个张量复制dtype和device
    x = adnn.tensor([1.0, 2.0, 3.0], dtype=adnn.float64, device='cuda')
    y = adnn.tensor([4.0, 5.0, 6.0])
    z = y.to(x)
    print(f"从x复制后: dtype={z.dtype}, device={z.device}")

    # 强制复制
    y = x.to(copy=True)

    # 位置参数：device 与 dtype 的先后顺序均可
    base = adnn.tensor([1.0, 2.0, 3.0], dtype=adnn.float32, device='cpu')
    y1 = base.to('cuda:0', adnn.float64)
    y2 = base.to(adnn.float64, 'cuda:0')

    # device 也可传整数索引或 Device 对象
    y3 = base.to(0)
    y4 = base.to(adnn.cuda.Device('cuda:0'))

    # 目标 dtype 与 device 均未变化且 copy=False 时，返回张量自身
    assert base.to('cpu', adnn.float32) is base

**non_blocking 参数使用示例**

.. code-block:: python

    import adnn

    # 创建CPU上的张量
    x = adnn.tensor([1.0, 2.0, 3.0], device='cpu')

    # 异步传输到GPU：non_blocking=True 时拷贝在 CUDA 流上排队后尽快返回
    # 注意：普通 NumPy 源不是固定（pinned）内存，驱动仍需同步暂存一段数据，
    # 因此并非完全零阻塞；只有 pinned 源才能获得真正的异步 H2D 拷贝
    y = x.to('cuda', non_blocking=True)

    # 传输期间主机可以继续做其它计算
    cpu_result = x * 2

    # 后续同流 GPU 操作与拷贝天然有序，可直接使用 y
    gpu_result = y * 2

    # 主机直接读取（numpy()/asnumpy）或跨流使用前需要同步设备
    adnn.cuda.synchronize()

    # non_blocking=False（默认）返回时拷贝已完成，无需额外同步
    z = x.to('cuda', non_blocking=False)
    cpu_copy = z.to('cpu')

**类型转换示例**

.. code-block:: python

    import adnn

    # 创建一个整型张量
    x = adnn.tensor([1, 2, 3], dtype=adnn.int32)
    print("原始张量:", x)
    print("原始数据类型:", x.dtype)
    print("原始设备:", x.device)

    # 1. 数据类型转换
    print("\n1. 数据类型转换:")
    x_float = x.float()
    print("转换为 float32:", x_float)
    print("数据类型:", x_float.dtype)

    x_double = x.double()
    print("\n转换为 float64:", x_double)
    print("数据类型:", x_double.dtype)

    x_bool = x.bool()
    print("\n转换为 bool:", x_bool)
    print("数据类型:", x_bool.dtype)

    # 2. 使用 to 函数转换
    print("\n2. 使用 to 函数转换:")
    x_to_float = x.to(adnn.float32)
    print("使用 to 转换为 float32:", x_to_float.dtype)

    # 3. 复数相关转换
    print("\n3. 复数相关转换:")
    z = adnn.tensor([1+2j, 3+4j], dtype=adnn.complex64)
    print("复数张量:", z)
    print("实部:", z.real)
    print("虚部:", z.imag)
    print("共轭:", z.conj())

    # 4. 设备切换（如果有 CUDA 可用）
    print("\n4. 设备切换:")
    if adnn.cuda.is_available():
        x_cuda = x.cuda()
        print("移至 CUDA 设备:", x_cuda.device)
        
        x_back_to_cpu = x_cuda.cpu()
        print("移回 CPU 设备:", x_back_to_cpu.device)
    else:
        print("CUDA 不可用，跳过设备切换示例")

**类型转换的注意事项**

1. **数据类型转换**：

   - 从高精度类型转换为低精度类型可能会导致精度损失
   - 从整数类型转换为浮点数类型是安全的
   - 从浮点数类型转换为整数类型会截断小数部分

2. **设备切换**：

   - 设备切换会创建新的张量副本，消耗内存和时间
   - 确保在进行设备切换时，目标设备可用
   - 不同设备上的张量不能直接进行运算，需要先统一设备

3. **复数转换**：

   - ``real()`` 和 ``imag()`` 函数返回复数张量的实部和虚部，结果为浮点类型
   - ``conj()`` 函数返回复数张量的共轭，结果仍为复数类型

梯度跟踪
--------

启用梯度跟踪
~~~~~~~~~~~~

要启用自动求导，请在创建张量时设置 ``requires_grad=True``：

.. code-block:: python

    x = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x * 2
    z = y.sum()
    
    # 计算梯度
    z.backward()
    print(x.grad)  # tensor([2., 2., 2.])

禁用梯度跟踪
~~~~~~~~~~~~

当不需要梯度时，可以禁用梯度跟踪以提高性能：

.. code-block:: python

    x = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
    
    # 方法 1：使用 no_grad 上下文
    with adnn.no_grad():
        y = x * 2  # 此操作不进行梯度跟踪
    
    # 方法 2：使用 requires_grad_
    x.requires_grad_(False)
    y = x * 2  # 不进行梯度跟踪

梯度上下文管理
~~~~~~~~~~~~~~~~

adnn 提供了多种梯度上下文管理工具，用于在特定代码块中控制梯度跟踪的行为。这些工具可以通过 `with` 语句或装饰器的方式使用。

**使用 with 语句控制梯度上下文**

.. code-block:: python

    import adnn

    # 创建需要梯度跟踪的张量
    x = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)

    # 1. 使用 no_grad() 禁用梯度跟踪
    print("\n1. 使用 no_grad() 禁用梯度跟踪:")
    with adnn.no_grad():
        y = x * 2
        print("y.requires_grad:", y.requires_grad)  # False

    # 2. 使用 enable_grad() 启用梯度跟踪
    print("\n2. 使用 enable_grad() 启用梯度跟踪:")
    with adnn.no_grad():
        # 在此上下文中，梯度跟踪默认是禁用的
        z = x + 1
        print("z.requires_grad:", z.requires_grad)  # False
        
        # 但可以在内部启用梯度跟踪
        with adnn.enable_grad():
            w = x * 3
            print("w.requires_grad:", w.requires_grad)  # True

    # 3. 使用 set_grad_enabled() 手动设置梯度跟踪状态
    print("\n3. 使用 set_grad_enabled() 手动设置梯度跟踪状态:")
    with adnn.set_grad_enabled(True):
        a = x * 4
        print("a.requires_grad:", a.requires_grad)  # True
    
    with adnn.set_grad_enabled(False):
        b = x * 5
        print("b.requires_grad:", b.requires_grad)  # False

**使用装饰器控制梯度上下文**

除了 `with` 语句，adnn 还提供了装饰器形式的梯度上下文管理工具，用于控制整个函数的梯度跟踪行为。

.. code-block:: python

    import adnn

    # 创建需要梯度跟踪的张量
    x = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)

    # 使用 @no_grad 装饰器禁用函数内的梯度跟踪
    @adnn.no_grad
    def inference_fn(tensor):
        """推理函数，不需要梯度跟踪"""
        result = tensor * 2 + 1
        print("inference_fn: result.requires_grad =", result.requires_grad)
        return result

    # 使用 @enable_grad 装饰器启用函数内的梯度跟踪
    @adnn.enable_grad
    def training_fn(tensor):
        """训练函数，需要梯度跟踪"""
        result = tensor * 3 + 2
        print("training_fn: result.requires_grad =", result.requires_grad)
        return result

    # 测试装饰器效果
    print("\n测试 @no_grad 装饰器:")
    output1 = inference_fn(x)
    
    print("\n测试 @enable_grad 装饰器:")
    output2 = training_fn(x)

**梯度上下文管理的应用场景**

1. **推理阶段**：在模型推理时禁用梯度跟踪，提高性能并节省内存
2. **部分计算**：在复杂计算中，只对需要的部分启用梯度跟踪
3. **嵌套上下文**：在不同层级的代码中灵活切换梯度跟踪状态
4. **函数级别控制**：通过装饰器为整个函数设置统一的梯度跟踪策略

索引操作
--------

adnn 的索引操作分为两类：按索引读取（``x[idx]``）和按索引写入（``setat``/``scatter`` 系列函数以及 ``x[idx] = val`` 语法）。本节依次介绍“按索引读取”“按索引写入”和“索引类函数汇总列表”，读、写两条路径都支持自动微分。

.. _index-read:

按索引读取
~~~~~~~~~~

读取操作由 ``TN.__getitem__`` 实现，支持与 NumPy 一致的索引表达式。

**1. 整数索引与负整数索引**

整数索引获取张量中特定位置的元素，多维张量用逗号分隔多个整数索引。整数索引会使结果的维度数减少 1（全部维度都用整数索引时得到 0 维标量张量）。负整数索引从末尾开始计数，``-1`` 表示最后一个元素。

.. code-block:: python

    import adnn

    x = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    print(x[0, 0])    # tensor(1)：0 维张量
    print(x[1, 2])    # tensor(6)
    print(x[-1, -1])  # tensor(9)：最后一行最后一列
    print(x[-2, -3])  # tensor(4)
    print(x[0])       # tensor([1, 2, 3])：维度数减 1

**2. 切片索引**

切片使用 ``start:end:step`` 形式，``end`` 不包含在内，``step`` 可以为负数：

.. code-block:: python

    x = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    print(x[:, 0])      # tensor([1, 4, 7])：所有行的第 0 列
    print(x[1:, 1:])    # tensor([[5, 6], [8, 9]])
    print(x[::2, ::2])  # tensor([[1, 3], [7, 9]])：隔行隔列
    print(x[::-1])      # 行逆序

**3. 整数数组索引**

整数数组（``TN`` 或整型的 ``numpy.ndarray``）按 NumPy 的花式索引规则取元素：多个索引数组按广播规则组合，结果形状为索引数组广播后的形状。

.. code-block:: python

    x = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    idx = adnn.tensor([0, 1, 2])
    print(x[idx, idx])            # tensor([1, 5, 9])：对角线元素
    print(x[adnn.tensor([2, 0])])   # tensor([[7, 8, 9], [1, 2, 3]])：按行重排

**4. 布尔索引**

布尔索引使用与张量形状一致的布尔张量作为掩码，返回满足条件的元素组成的 1 维张量：

.. code-block:: python

    x = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    mask = x > 5
    print(mask)
    print(x[mask])  # tensor([6, 7, 8, 9])：返回 1 维张量

**5. 混合索引**

同一个索引表达式中可以混用整数、切片、整数数组、布尔掩码和省略号 ``...``：

.. code-block:: python

    y = adnn.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])

    print(y[0, 1:])      # tensor([[3, 4]])：第 0 块的第 2 行
    print(y[..., 0])     # tensor([[1, 3], [5, 7]])：每个矩阵的第 0 列
    print(y[0, [1, 0]])  # tensor([[3, 4], [1, 2]])：第 0 块内按行重排

**视图与副本**

索引结果可能是原张量的视图（与原张量共享底层数据），也可能是副本（复制出一份新数据）。判定规则与 NumPy 一致：

.. list-table:: 索引形式与结果类型
  :widths: 26 32 25 17
  :header-rows: 1

  * - 索引形式
    - 示例
    - 结果形状
    - 视图/副本
  * - 整数、切片、省略号（基本索引）
    - ``x[0]``、``x[1:3]``、``x[..., 0]``
    - 去掉被整数索引的维度
    - 视图
  * - 整数数组
    - ``x[[0, 2]]``、``x[idx]``
    - 索引数组广播后的形状
    - 副本
  * - 布尔掩码
    - ``x[mask]``
    - 1 维（满足条件的元素个数）
    - 副本
  * - 混合索引
    - ``x[0, [1, 0]]``
    - 遵循 NumPy 规则
    - 含整数数组或布尔掩码时为副本，否则为视图

视图与副本的差别在于是否共享底层数据：修改原张量时，视图会同步变化，副本不受影响。

.. code-block:: python

    x = adnn.tensor([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])

    y = x[0:2]     # 切片：视图
    z = x[[0, 2]]  # 整数数组：副本

    x.setat_((0, 0), 99.)   # 原地修改原张量

    print(y)  # tensor([[99., 2., 3.], [4., 5., 6.]])：视图同步变化
    print(z)  # tensor([[1., 2., 3.], [7., 8., 9.]])：副本保持不变

结果张量上的内部标记 ``_is_view`` 记录了该结果是否为视图（``True`` 为视图、``False`` 为副本），``_base`` 指向产生该结果的原始张量。

实践建议：

- 只读取数据时优先使用切片（视图），避免复制大张量带来的额外内存与时间开销；
- 需要一份独立数据时，使用整数数组索引/布尔索引，或显式调用 ``clone()``/``copy()``；
- 通过视图做原地写入会同时修改原张量，使用前要确认这是期望的行为。

**按维度收集：gather**

``gather`` 是“按索引读取”的函数化形式，语义与 ``torch.gather`` 一致：沿指定维度 ``dim``，用与输出同形状的 ``index`` 逐位置选择元素。

adnn 提供两种等价写法：

.. code-block:: python

    adnn.gather(input, dim, index)   # 模块级函数
    input.gather(dim, index)            # TN 方法

**参数说明**

- ``input``：源张量（``adnn.TN``），被读取的数据；
- ``dim``：收集维度，支持负数（``-1`` 表示最后一个维度）；
- ``index``：索引张量（``adnn.TN``），维数必须与 ``input`` 相同；不是 int64 时会自动转换为 int64；结果形状与 ``index`` 完全相同；
- ``sparse_grad``：是否产生稀疏梯度，当前版本仅支持 ``False``，传入 ``True`` 会抛出 ``NotImplementedError``；
- ``out``：可选的输出张量，形状、dtype、device 须与计算结果一致；仅在模块级 ``adnn.gather`` 中提供，使用 ``out`` 时不支持自动微分。

**行为规则**

对输出中的每个位置 ``(i0, ..., i(n-1))``，取值为：

``out[i0, ..., i(n-1)] = input[i0, ..., index[i0, ..., i(n-1)], ..., i(n-1)]``

其中第 ``dim`` 个下标由 ``index`` 在该位置的值给出，其余下标与输出位置相同。由此得到以下约束：

- ``index`` 在 ``dim`` 维上的取值必须在 ``[0, input.shape[dim])`` 内，越界抛 ``IndexError``；
- 对 ``dim`` 之外的维度，``index`` 的形状不能超过 ``input`` 对应维度的大小，否则会因索引越界报错；
- ``index`` 的维数与 ``input`` 的维数必须相同，否则抛 ``ValueError``；
- 返回结果是副本，不与 ``input`` 共享内存。

.. code-block:: python

    input = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    index = adnn.tensor([[0, 1], [1, 2]], dtype=adnn.int64)

    print(input.gather(0, index))
    # tensor([[1, 5],
    #         [4, 8]])

    print(adnn.gather(input, 1, index))
    # tensor([[1, 2],
    #         [5, 6]])

**用途**

- 交叉熵、负对数似然等损失中按标签取对应类别的预测值；
- 序列模型解码、重排时按预设顺序选取元素；
- 依据采样或排序得到的索引整理输出。

**gather 的梯度**

``gather`` 支持自动微分：反向传播时，上游梯度被散射回 ``input`` 的对应位置，未被选中的位置梯度为 0，同一位置被选中多次时梯度累加。

.. code-block:: python

    input = adnn.tensor([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]], requires_grad=True)
    index = adnn.tensor([[0, 1], [1, 2]], dtype=adnn.int64)

    out = adnn.gather(input, 1, index)
    out.sum().backward()

    print(input.grad)
    # tensor([[1., 1., 0.],
    #         [0., 1., 1.],
    #         [0., 0., 0.]])

**更多选择函数：index_select、masked_select 与 take**

除 ``gather`` 外，adnn 还提供三个与 PyTorch 接口对应的专用读取函数。它们都基于 ``x[idx]`` 实现，因此索引规则一致，并自动支持自动微分。

.. list-table:: 更多读取函数
  :widths: 18 42 40
  :header-rows: 1

  * - 函数
    - 签名
    - 语义
  * - ``index_select``
    - ``index_select(input, dim, index, *, out=None)``；``x.index_select(dim, index)``
    - 用一维索引沿 ``dim`` 选择，结果维数不变，``dim`` 的长度变为 ``len(index)``
  * - ``masked_select``
    - ``masked_select(input, mask, *, out=None)``；``x.masked_select(mask)``
    - 用可广播的布尔掩码选择元素，按行主序返回一维副本
  * - ``take``
    - ``take(input, index)``；``x.take(index)``
    - 把输入按行主序展平后按下标选择，返回与 ``index`` 同形状的张量

**index_select**

``index_select`` 语义与 ``torch.index_select`` 一致。``index`` 必须是一维整数张量（其他整数 dtype 会自动转换为 int64），取值须在 ``[0, input.shape[dim])`` 内，越界抛 ``IndexError``。结果的维数与 ``input`` 相同，``dim`` 维的长度等于 ``len(index)``：

.. code-block:: python

    input = adnn.tensor([[1, 2, 3], [4, 5, 6]])
    index = adnn.tensor([1, 0], dtype=adnn.int64)

    print(adnn.index_select(input, 0, index))
    # tensor([[4, 5, 6],
    #         [1, 2, 3]])

    print(input.index_select(1, adnn.tensor([2, 0], dtype=adnn.int64)))
    # tensor([[3, 1],
    #         [6, 4]])

反向传播时梯度散射回被选中的位置，同一位置被选中多次时梯度累加。

**masked_select**

``masked_select`` 语义与 ``torch.masked_select`` 一致。``mask`` 必须是布尔张量，形状须可广播到 ``input`` 的形状，非布尔掩码抛 ``TypeError``。结果始终是一维张量，按行主序保存被选中的元素；掩码全为 ``False`` 时返回空张量：

.. code-block:: python

    input = adnn.tensor([[1., -2., 3.], [-4., 5., -6.]])
    mask = input > 0

    print(adnn.masked_select(input, mask))   # tensor([1., 3., 5.])

梯度只回传给被选中的位置，未被选中的位置梯度为 0。

**take**

``take`` 语义与 ``torch.take`` 一致。它把 ``input`` 按行主序展平后按下标选择，``index`` 形状任意；负下标遵循 Python 语义（``-1`` 表示最后一个元素），取值须在 ``[-input.numel(), input.numel())`` 内，越界抛 ``IndexError``。``index`` 为 0 维时返回 0 维张量：

.. code-block:: python

    input = adnn.tensor([[1., 2.], [3., 4.]])

    print(adnn.take(input, adnn.tensor([[3, 0], [1, 2]], dtype=adnn.int64)))
    # tensor([[4., 1.],
    #         [2., 3.]])

    print(adnn.take(input, adnn.tensor(2, dtype=adnn.int64)))   # tensor(3.)

梯度经“展平 + 整数数组索引”路径回传，重复下标会在原张量的对应位置累加梯度。

**索引读取的梯度跟踪**

``x[idx]`` 的结果无论是视图还是副本，都可以正常参与自动微分。反向传播时，梯度按索引散射回原张量的对应位置：未被索引到的位置梯度为 0，同一位置被重复索引时梯度累加。视图与副本只影响内存共享，不影响梯度回传的正确性。

.. code-block:: python

    import adnn

    # 整数数组索引：副本
    a = adnn.tensor([1., 2., 3.], requires_grad=True)
    b = a[[0, 2]]
    (b * b).sum().backward()
    print(a.grad)   # tensor([2., 0., 6.])：只有被选中的位置有梯度

    # 重复索引：梯度累加
    a = adnn.tensor([1., 2., 3.], requires_grad=True)
    b = a[[1, 1]]
    (b * b).sum().backward()
    print(a.grad)   # tensor([0., 8., 0.])

    # 切片索引：视图
    a = adnn.tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
    b = a[:, 1]
    (b * 2).sum().backward()
    print(a.grad)
    # tensor([[0., 2., 0.],
    #         [0., 2., 0.]])

    # 布尔掩码：副本
    a = adnn.tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
    b = a[a > 3]
    (b * 10).sum().backward()
    print(a.grad)
    # tensor([[ 0.,  0.,  0.],
    #         [10., 10., 10.]])

按索引写入
~~~~~~~~~~~

写入操作按定位方式分类。非原地版本返回新张量、原张量不变；原地版本（函数名以 ``_`` 结尾）直接修改张量本身并返回 ``self``。基础 ``setat``/``scatter`` 函数通常同时提供两种形式，PyTorch 兼容的部分写接口以及 ``maxat``/``minat`` 当前仅提供非原地形式，具体见下表。

- ``setat`` 家族：用 NumPy 风格索引表达式定位，与 ``x[idx] = val`` 语法一致；
- ``scatter`` 家族：用 ``dim`` + ``index`` 定位，与 ``torch.scatter``/``torch.scatter_add`` 语义一致。

**1. setat 家族**

.. list-table:: setat 家族函数
  :widths: 18 30 16 36
  :header-rows: 1

  * - 函数
    - 语义
    - 原地版本
    - 等效写法
  * - ``setat``
    - 将指定位置设为给定值
    - ``setat_``
    - ``x[idx] = val``
  * - ``addat``
    - 在指定位置上累加
    - ``addat_``
    - ``x[idx] += val``
  * - ``subat``
    - 在指定位置上相减
    - ``subat_``
    - ``x[idx] -= val``
  * - ``mulat``
    - 在指定位置上相乘
    - ``mulat_``
    - ``x[idx] *= val``
  * - ``divat``
    - 在指定位置上相除
    - ``divat_``
    - ``x[idx] /= val``
  * - ``powat``
    - 在指定位置上做幂运算
    - ``powat_``
    - ``x[idx] **= val``
  * - ``maxat``
    - 将指定位置与 ``val`` 做最大值归约
    - 无
    - ``out[idx] = max(out[idx], val)`` （示意）
  * - ``minat``
    - 将指定位置与 ``val`` 做最小值归约
    - 无
    - ``out[idx] = min(out[idx], val)`` （示意）

**参数说明**

- ``indices``：NumPy 风格索引表达式，支持整数、切片、整数数组、布尔掩码及其元组组合，规则与“按索引读取”一节完全一致；
- ``val``：右值，可以是标量、``adnn.TN`` 或可被转换为 ``TN`` 的对象，形状需与索引选中区域的形状一致（可广播时按 NumPy 规则广播）。

**行为规则**

- ``setat`` 是覆盖语义：同一个位置被多次写入时，最后写入的值生效；
- ``addat`` 使用 ``numpy.add.at`` 语义：同一个位置被多次写入时累加，因此天然适合重复索引；``subat``/``mulat``/``divat``/``powat`` 同理，按对应运算逐次作用到目标位置。
- ``maxat``/``minat`` 分别类似 ``numpy.maximum.at``/``numpy.minimum.at``：同一目标被重复索引时，原值与所有对应的 ``val`` 共同参与最值归约，而不是相互覆盖；未被索引的位置保持不变。

.. code-block:: python

    import adnn

    x = adnn.tensor([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])

    # 单点覆盖：setat 返回新张量，x 本身不变
    print(x.setat((0, 1), 99.))
    # tensor([[ 1., 99.,  3.],
    #         [ 4.,  5.,  6.],
    #         [ 7.,  8.,  9.]])

    # 切片区域覆盖：把第 0~1 行、第 1~2 列置零
    print(x.setat((slice(0, 2), slice(1, 3)), adnn.zeros((2, 2))))
    # tensor([[1., 0., 0.],
    #         [4., 0., 0.],
    #         [7., 8., 9.]])

    # 重复索引：setat 覆盖 vs addat 累加
    b = adnn.tensor([1., 2., 3.])
    print(b.setat([1, 1], adnn.tensor([10., 20.])))  # tensor([ 1., 20.,  3.])
    print(b.addat([1, 1], adnn.tensor([10., 20.])))  # tensor([ 1., 32.,  3.])

**用途**

- 按位置更新少量元素，例如掩码赋值、padding 填充、把某些位置写成固定常量；
- 用重复索引做累加统计（``addat``），例如把多个样本投射到同一位置；
- 结构更规整的“按类别写值”场景，推荐使用下面的 ``scatter`` 家族。

**2. scatter 家族**

``scatter`` 家族沿 ``dim`` 指定的维度，把 ``src`` 中的值写入 ``index`` 指定的位置，适合按类别、分组或位置批量写回数据。其定位方式与 PyTorch 的 ``scatter``/``scatter_add``/``scatter_reduce`` 一致。以下以 ``TN`` 方法为例，模块级的 ``adnn.scatter(input, ...)`` 等函数具有相同语义：

.. code-block:: python

    input.scatter(dim, index, src=None, *, value=None)
    input.scatter_add(dim, index, src)
    input.scatter_reduce(dim, index, src, reduce, *, include_self=True)

.. list-table:: scatter 家族函数
  :widths: 22 36 14 28
  :header-rows: 1

  * - 函数
    - 语义
    - 原地版本
    - 重复索引
  * - ``scatter``
    - 用 ``src`` 或 ``value`` 覆盖目标位置的值
    - ``scatter_``
    - 最后写入生效
  * - ``scatter_add``
    - 将 ``src`` 加到目标位置的原值上
    - ``scatter_add_``
    - 所有来源值累加
  * - ``scatter_reduce``
    - 将映射到同一目标的来源值按 ``reduce`` 归约
    - 无
    - 按 ``reduce`` 规则归约

**参数与形状规则**

- ``dim``：要沿哪个维度定位目标，支持负数，例如二维张量的 ``dim=1`` 表示按列号定位；
- ``index``：整数索引张量，dtype 会规范化为 ``int64``，**维数必须与 ``input`` 相同**。其中的值是目标在 ``dim`` 维上的下标，必须在 ``[0, input.shape[dim])`` 内；不支持用负数表示倒数位置，越界会抛出 ``IndexError``；
- ``src``：提供写入值的源张量，dtype 必须与 ``input`` 相同。``scatter``/``scatter_add`` 要求张量 ``src`` 的形状与 ``index`` 完全相同，保证每个来源元素都有一个对应的索引；``scatter_add`` 还接受标量。``scatter_reduce`` 要求 ``src`` 与 ``input`` 的维数相同，并允许 ``src`` 的各维大于 ``index``，此时只使用 ``index`` 所覆盖的前缀区域；
- ``value``：仅 ``scatter``/``scatter_`` 使用的标量，与 ``src`` 互斥。传入 ``value`` 时，等价于使用一个形状与 ``index`` 相同、所有元素都为 ``value`` 的源张量；
- ``reduce`` 与 ``include_self``：``scatter_reduce`` 的归约类型，以及归约时是否包含目标位置的原值，详见下文；
- 返回值：非原地版本返回与 ``input`` 同形状的新张量，``scatter_``/``scatter_add_`` 直接修改并返回 ``input``。

``index`` 的形状决定本次有多少个来源元素参与写入，**不决定输出形状**。除 ``dim`` 维外，``index`` 在每一维的长度都不能超过 ``input`` 对应维度的长度；``dim`` 维的长度可以更大，只要其中的索引值都在有效范围内。

**index 如何确定写入位置**

``index`` 中的每个元素只给出目标在 ``dim`` 维上的下标，目标在其余维度上的下标来自该元素自身在 ``index`` 中的坐标。对于 ``index[i0, ..., i(n-1)]``，令 ``d = dim``，``m`` 为该位置保存的索引值，则 ``scatter`` 的映射关系为：

.. code-block:: text

    out[i0, ..., i(d-1), m, i(d+1), ..., i(n-1)] = src[i0, ..., i(n-1)]

其中 ``m`` 位于第 ``dim`` 维。对于二维张量，这条规则可以写成：

.. code-block:: text

    # dim=1：index[j, k] 的值是目标列号，目标行号是 j
    out[j, index[j, k]] = src[j, k]

    # dim=0：index[j, k] 的值是目标行号，目标列号是 k
    out[index[j, k], k] = src[j, k]

例如，``dim=1`` 时，``src[j, k]`` 写到第 ``j`` 行的某一列，列号由 ``index[j, k]`` 的**值**给出；``k`` 只是该来源元素在 ``index``/``src`` 中的位置，并不是目标列号。

下面的例子展示同一份 ``index`` 在 ``dim=1`` 和 ``dim=0`` 时的不同映射，以及使用 ``value`` 写常量的方式：

.. code-block:: python

    import adnn

    base = adnn.zeros((3, 3))
    index = adnn.tensor([[2, 0], [1, 2]], dtype=adnn.int64)
    src = adnn.tensor([[10., 20.], [30., 40.]])

    result = base.scatter(1, index, src)
    # src[0, 0] -> result[0, 2]，src[0, 1] -> result[0, 0]
    # src[1, 0] -> result[1, 1]，src[1, 1] -> result[1, 2]
    print(result)
    # tensor([[20.,  0., 10.],
    #         [ 0., 30., 40.],
    #         [ 0.,  0.,  0.]])

    print(base.scatter(0, index, src))
    # tensor([[ 0., 20.,  0.],
    #         [30.,  0.,  0.],
    #         [10., 40.,  0.]])

    # 不需要逐个提供 src 时，可用 value 写同一个常量
    print(base.scatter(1, index, value=5.))
    # tensor([[5., 0., 5.],
    #         [0., 5., 5.],
    #         [0., 0., 0.]])

**重复索引：覆盖与累加**

多个来源元素可以映射到同一个目标。此时 ``scatter`` 后写入的值覆盖先写入的值，而 ``scatter_add`` 会把所有来源值加到目标上：

.. code-block:: python

    base = adnn.zeros((2, 4))
    index = adnn.tensor([[1, 1, 3], [0, 2, 0]], dtype=adnn.int64)
    src = adnn.tensor([[1., 2., 3.], [4., 5., 6.]])

    # 第 0 行的 1 和 2 都写入列 1，最后写入的 2 生效；
    # 第 1 行的 4 和 6 都写入列 0，最后写入的 6 生效
    print(base.scatter(1, index, src))
    # tensor([[0., 2., 0., 3.],
    #         [6., 0., 5., 0.]])

    # 同样的映射下，重复目标分别得到 1 + 2 和 4 + 6
    print(base.scatter_add(1, index, src))
    # tensor([[ 0.,  3.,  0.,  3.],
    #         [10.,  0.,  5.,  0.]])

``scatter_`` 和 ``scatter_add_`` 使用相同的定位与重复索引规则，但会直接修改原张量。对 ``requires_grad=True`` 的叶子张量执行这些原地操作会抛出 ``RuntimeError``，需要自动微分时通常应使用非原地版本。

**scatter_reduce：按目标位置归约**

``scatter_reduce`` 将映射到同一目标的来源值作为一组，执行 ``reduce`` 指定的归约：

- ``"sum"``：求和；``"prod"``：求积；``"mean"``：求平均；
- ``"amax"``：求最大值；``"amin"``：求最小值；
- ``include_self=True``（默认）时，目标位置的原值也参与归约；``include_self=False`` 时，只归约来源值，不包含目标位置的原值；
- 未被 ``index`` 选中的位置始终保持原值，即使 ``include_self=False`` 也不例外；
- ``reduce="sum", include_self=True`` 与 ``scatter_add`` 等价；``mean`` 的分母是实际参与归约的元素数，包含原值时也计入这一项；
- ``mean`` 仅支持浮点和复数张量，``amax``/``amin`` 不支持复数张量。

下面的一维例子中，``src[0]`` 和 ``src[1]`` 都写入目标位置 1，``src[2]`` 写入目标位置 3：

.. code-block:: python

    base = adnn.tensor([1., 1., 5., 7.])
    index = adnn.tensor([1, 1, 3], dtype=adnn.int64)
    src = adnn.tensor([2., 6., 10.])

    for reduce in ("sum", "prod", "mean", "amax", "amin"):
        result = base.scatter_reduce(0, index, src, reduce)
        print(reduce, result.tolist())

    # sum  [1.0, 9.0, 5.0, 17.0]
    # prod [1.0, 12.0, 5.0, 70.0]
    # mean [1.0, 3.0, 5.0, 8.5]
    # amax [1.0, 6.0, 5.0, 10.0]
    # amin [1.0, 1.0, 5.0, 7.0]

    # 排除目标位置的原值：位置 1 不再包含 base[1] = 1
    print(base.scatter_reduce(0, index, src, "sum", include_self=False).tolist())
    # [1.0, 8.0, 5.0, 10.0]

    print(base.scatter_reduce(0, index, src, "mean", include_self=False).tolist())
    # [1.0, 4.0, 5.0, 10.0]

默认情况下，位置 1 的 ``sum`` 为 ``1 + 2 + 6 = 9``，``mean`` 为 ``(1 + 2 + 6) / 3 = 3``；排除原值后，二者分别变为 ``2 + 6 = 8`` 和 ``(2 + 6) / 2 = 4``。位置 0 和 2 没有被选中，所以保持为 1 和 5。

**用途**

- ``scatter(..., value=...)``：构造 one-hot 编码，或按类别索引写入固定标签、权重；
- ``scatter_add``：统计每个类别的样本数或权重和，以及聚合图神经网络中指向同一节点的消息；
- ``scatter_reduce``：执行分段求和、平均值、最大/最小池化等分组归约；
- 词表或嵌入重建：把 batch 中的向量按索引写回全局表格。

**3. PyTorch 兼容的非原地索引写函数**

以下接口与对应的 PyTorch 非原地函数对齐，均返回新张量，不修改 ``input``，并支持反向自动微分与 JVP。模块级函数和同名 ``TN`` 方法均可使用；``out`` 仅在模块级 ``index_copy``/``index_add``/``index_reduce`` 中提供，使用 ``out`` 时不支持自动微分。

.. list-table:: 非原地索引写函数
  :widths: 20 48 32
  :header-rows: 1

  * - 函数
    - 签名
    - 语义
  * - ``index_put``
    - ``index_put(input, indices, values, accumulate=False)``
    - 用索引元组写入；``False`` 覆盖，``True`` 累加并正确处理重复索引
  * - ``index_copy``
    - ``index_copy(input, dim, index, source, *, out=None)``
    - 沿 ``dim`` 将一维 ``index`` 选中的位置覆盖为 ``source``
  * - ``index_add``
    - ``index_add(input, dim, index, source, *, alpha=1, out=None)``
    - 沿 ``dim`` 将 ``alpha * source`` 累加到选中位置，重复索引累加
  * - ``index_fill``
    - ``index_fill(input, dim, index, value)``
    - 沿 ``dim`` 将选中位置填充为标量或 0 维张量 ``value``
  * - ``put``
    - ``put(input, index, source, accumulate=False)``
    - 将输入按行主序展平后写入，再恢复原形状；支持覆盖或累加
  * - ``select_scatter``
    - ``select_scatter(input, src, dim, index)``
    - 将 ``src`` 写入 ``input.select(dim, index)`` 对应的位置
  * - ``slice_scatter``
    - ``slice_scatter(input, src, dim=0, start=None, end=None, step=1)``
    - 将 ``src`` 写入指定维度上的切片区域
  * - ``masked_scatter``
    - ``masked_scatter(input, mask, source)``
    - ``input`` 与布尔 ``mask`` 可双向广播，结果采用广播后的形状；按行主序消费 ``source``，允许来源有多余元素
  * - ``index_reduce``
    - ``index_reduce(input, dim, index, source, reduce, *, include_self=True, out=None)``
    - 沿 ``dim`` 对一维索引执行 ``prod``/``mean``/``amax``/``amin`` 归约

``scatter_reduce(input, dim, index, src, reduce, *, include_self=True)`` 与 ``index_reduce`` 都是归约写接口，其中 ``index_reduce`` 仅支持浮点输入。``include_self=True`` 时，每个命中位置的原输入值参与一次归约；``False`` 时排除命中位置的原值，只对来源值归约，未命中位置仍保持原值。``mean`` 的分母相应为“来源数量 + 1”或“来源数量”。极值归约中同一位置有多个并列最值时，梯度在获胜的输入和来源元素之间分配。

**4. 原地写入语法与限制**

``x[idx] = val``、``x[idx] += val`` 等语法等价于对应的 ``setat_``/``addat_`` 系列，属于原地写入。原地写入有两条限制：

- 对 ``requires_grad=True`` 的叶子张量执行原地写入会抛 ``RuntimeError``，因为这会破坏计算图；需要先 ``clone()`` 得到非叶子张量再写入；
- 原地写入不会创建新的计算图节点，若后续还要做精确的梯度计算，应改用非原地版本（``setat``/``scatter`` 等）。

.. code-block:: python

    x0 = adnn.tensor([1., 2., 3.], requires_grad=True)
    x = x0.clone()      # 非叶子张量，允许原地写入

    x[1] = 10.          # 等价于 x.setat_(1, 10.)
    print(x)            # tensor([ 1., 10.,  3.], requires_grad=True)
    print(x0)           # tensor([1., 2., 3.], requires_grad=True)：x0 未被修改

**写入操作的梯度跟踪**

上述所有非原地写函数均支持反向自动微分和 JVP，求解过程等价于“读取 + 运算 + 回写”，微分会同时传递给被写入的张量和右值：

- 对**被写入的张量**：``setat``/``scatter`` 中被覆盖的位置不再参与前向计算，这些位置的梯度为 0，未被写入的位置梯度与上游梯度一致；``addat``/``scatter_add`` 中原值仍参与计算，所有位置都保留梯度；
- 对**右值**（``val``、``src``、``values`` 或 ``source``）：每个被写入的元素得到对应位置的上游梯度；``addat``/``scatter_add`` 中同一位置被写入多次时梯度累加；
- 对**归约写入**：``sum``/``prod``/``mean`` 按相应归约规则求导，``amax``/``amin`` 只向最终取得最值的输入或来源元素传递微分；``include_self=False`` 时，命中位置的原输入不参与归约。

需要注意 ``setat`` 的重复索引：前向取“最后写入值”，反向却会把梯度回传给所有被重复写入的右值元素，前后不一致。含重复索引的写入请使用 ``addat``/``scatter_add``。

.. code-block:: python

    import adnn

    # setat：被覆盖位置的梯度为 0，右值按写入次数获得梯度
    base = adnn.tensor([[1., 2.], [3., 4.]], requires_grad=True)
    val = adnn.tensor([10., 20.], requires_grad=True)
    out = base.setat(([0, 1], [0, 1]), val)   # 写入 (0,0) 和 (1,1)
    (out * 2).sum().backward()
    print(base.grad)
    # tensor([[0., 2.],
    #         [2., 0.]])
    print(val.grad)   # tensor([2., 2.])

.. code-block:: python

    # scatter：右值梯度逐元素回传，原张量被覆盖位置梯度为 0
    base = adnn.zeros((2, 3), requires_grad=True)
    index = adnn.tensor([[0, 1], [1, 0]], dtype=adnn.int64)
    src = adnn.tensor([[1., 2.], [3., 4.]], requires_grad=True)

    out = base.scatter(1, index, src)
    out.sum().backward()
    print(base.grad)
    # tensor([[0., 0., 1.],
    #         [0., 0., 1.]])
    print(src.grad)
    # tensor([[1., 1.],
    #         [1., 1.]])

.. code-block:: python

    # scatter_add：原值仍参与计算，所有位置都保留梯度
    base = adnn.ones((2, 3), requires_grad=True)
    index = adnn.tensor([[0, 0], [0, 0]], dtype=adnn.int64)   # 重复索引
    src = adnn.tensor([[1., 2.], [3., 4.]], requires_grad=True)

    out = base.scatter_add(1, index, src)
    out.sum().backward()
    print(base.grad)
    # tensor([[1., 1., 1.],
    #         [1., 1., 1.]])
    print(src.grad)
    # tensor([[1., 1.],
    #         [1., 1.]])

.. code-block:: python

    # 原地写入 x[idx] = val 的梯度同样可用
    x0 = adnn.tensor([1., 2., 3.], requires_grad=True)
    y = adnn.tensor([5., 6.], requires_grad=True)

    x = x0.clone()
    x[[0, 2]] = y
    x.sum().backward()

    print(x0.grad)  # tensor([0., 1., 0.])：被覆盖的位置不回传梯度
    print(y.grad)   # tensor([1., 1.])

索引类函数汇总列表
~~~~~~~~~~~~~~~~~~~

下表汇总了 adnn 的索引类函数。“原地”一列标出对应的原地版本，“梯度”一列说明非原地版本是否支持自动微分。

.. list-table:: 索引类函数汇总
  :widths: 16 34 14 36
  :header-rows: 1

  * - 函数
    - 签名
    - 原地版本
    - 说明与梯度
  * - ``gather``
    - ``gather(input, dim, index, *, sparse_grad=False, out=None)``；``x.gather(dim, index)``
    - 无
    - 按维度读取，返回与 index 同形状的副本；支持梯度
  * - ``index_select``
    - ``index_select(input, dim, index, *, out=None)``；``x.index_select(dim, index)``
    - 无
    - 按一维索引沿维度选择；支持梯度
  * - ``masked_select``
    - ``masked_select(input, mask, *, out=None)``；``x.masked_select(mask)``
    - 无
    - 按可广播的布尔掩码选择元素，返回一维副本；支持梯度
  * - ``take``
    - ``take(input, index)``；``x.take(index)``
    - 无
    - 按行主序展平后的下标选择，返回与 index 同形状的张量；支持梯度
  * - ``index_put``
    - ``x.index_put(indices, values, accumulate=False)``
    - ``index_put_``
    - 按索引元组覆盖或累加写入；支持梯度
  * - ``index_copy``
    - ``x.index_copy(dim, index, source)``
    - 无
    - 沿维度按一维索引覆盖写入；支持梯度
  * - ``index_add``
    - ``x.index_add(dim, index, source, *, alpha=1)``
    - 无
    - 沿维度累加 alpha * source，重复索引累加；支持梯度
  * - ``index_fill``
    - ``x.index_fill(dim, index, value)``
    - 无
    - 沿维度填充标量或 0 维张量；支持梯度
  * - ``index_reduce``
    - ``x.index_reduce(dim, index, source, reduce, *, include_self=True)``
    - 无
    - 沿维度执行 prod/mean/amax/amin 归约；支持梯度
  * - ``put``
    - ``x.put(index, source, accumulate=False)``
    - 无
    - 按展平后的下标覆盖或累加写入；支持梯度
  * - ``select_scatter``
    - ``x.select_scatter(src, dim, index)``
    - 无
    - 写入 select 选择的切片；支持梯度
  * - ``slice_scatter``
    - ``x.slice_scatter(src, dim=0, start=None, end=None, step=1)``
    - 无
    - 写入指定维度上的切片区域；支持梯度
  * - ``masked_scatter``
    - ``x.masked_scatter(mask, source)``
    - 无
    - 按广播后的布尔掩码顺序写入来源元素；支持梯度
  * - ``masked_fill``
    - ``masked_fill(input, mask, value)``；``x.masked_fill(mask, value)``
    - ``masked_fill_``
    - 按可广播的布尔掩码填充标量或 0 维张量；支持梯度（非原地）
  * - ``scatter``
    - ``x.scatter(dim, index, src=None, *, value=None)``
    - ``scatter_``
    - 按维度覆盖写入；支持梯度（非原地）
  * - ``scatter_add``
    - ``x.scatter_add(dim, index, src)``
    - ``scatter_add_``
    - 按维度累加写入，重复索引累加；支持梯度（非原地）
  * - ``scatter_reduce``
    - ``x.scatter_reduce(dim, index, src, reduce, *, include_self=True)``
    - 无
    - 按维度执行 sum/prod/mean/amax/amin 归约；支持梯度
  * - ``setat``
    - ``x.setat(indices, val)``
    - ``setat_``
    - 按 NumPy 索引覆盖写入；支持梯度（非原地）
  * - ``addat``
    - ``x.addat(indices, val)``
    - ``addat_``
    - 按 NumPy 索引累加，重复索引累加；支持梯度（非原地）
  * - ``subat``
    - ``x.subat(indices, val)``
    - ``subat_``
    - 按 NumPy 索引相减；支持梯度（非原地）
  * - ``mulat``
    - ``x.mulat(indices, val)``
    - ``mulat_``
    - 按 NumPy 索引相乘；支持梯度（非原地）
  * - ``divat``
    - ``x.divat(indices, val)``
    - ``divat_``
    - 按 NumPy 索引相除；支持梯度（非原地）
  * - ``floordivat``
    - ``x.floordivat(indices, val)``
    - ``floordivat_``
    - 按 NumPy 索引做向下整除；不可微
  * - ``modat``
    - ``x.modat(indices, val)``
    - ``modat_``
    - 按 NumPy 索引做取余归约；支持梯度（非原地）
  * - ``powat``
    - ``x.powat(indices, val)``
    - ``powat_``
    - 按 NumPy 索引做幂运算；支持梯度（非原地）
  * - ``maxat``
    - ``x.maxat(indices, val)``
    - 无
    - 按 NumPy 索引做最大值归约，重复索引共同归约；支持梯度
  * - ``minat``
    - ``x.minat(indices, val)``
    - 无
    - 按 NumPy 索引做最小值归约，重复索引共同归约；支持梯度

**相关函数**

以下函数同样以“索引”为结果，但属于极值/排序/条件运算，详见“张量操作”章节中的对应小节：

- ``argmax``/``argmin``：返回极值所在的索引；
- ``argsort``：返回排序后的索引；
- ``topk``：返回前 k 个元素及其索引；
- ``nonzero``：返回非零元素的索引；
- ``where``：按条件选择元素，条件为 None 时返回满足条件的索引元组。

原地操作
--------

原地操作直接修改张量而不创建新张量：

.. code-block:: python

    x = adnn.tensor([1, 2, 3])
    
    # 原地加法
    x += 1  # 同 x.add_(1)
    
    # 原地乘法
    x *= 2  # 同 x.mul_(2)
    
    # 原地赋值
    x[0] = 10

原地操作函数和运算符
~~~~~~~~~~~~~~~~~~~~

adnn 支持以下原地操作函数和运算符：

.. list-table:: 原地操作函数和运算符
  :widths: 15 35 30 20
  :header-rows: 1

  * - 函数名
    - 功能描述
    - 等效运算符
    - 示例
  * - ``add_``
    - 原地加法
    - ``+=``
    - ``x.add_(y)`` 或 ``x += y``
  * - ``sub_``
    - 原地减法
    - ``-=``
    - ``x.sub_(y)`` 或 ``x -= y``
  * - ``mul_``
    - 原地乘法
    - ``*=``
    - ``x.mul_(y)`` 或 ``x *= y``
  * - ``div_``
    - 原地除法
    - ``/=``
    - ``x.div_(y)`` 或 ``x /= y``
  * - ``pow_``
    - 原地幂运算
    - ``**=``
    - ``x.pow_(y)`` 或 ``x **= y``
  * - ``floor_divide_``
    - 原地向下取整除法
    - ``//=``
    - ``x.floor_divide_(y)`` 或 ``x //= y``
  * - ``remainder_``
    - 原地取余
    - ``%=``
    - ``x.remainder_(y)`` 或 ``x %= y``
  * - ``neg_``
    - 原地取负（布尔张量不支持，无符号整型按位宽回绕）
    - 无
    - ``x.neg_()``
  * - ``abs_``
    - 原地取绝对值（布尔与复数张量不支持）
    - 无
    - ``x.abs_()``
  * - ``zero_``
    - 原地将所有元素置为0
    - 无
    - ``x.zero_()``
  * - ``fill_``
    - 原地将所有元素填充为指定值
    - 无
    - ``x.fill_(5)``
  * - ``copy_``
    - 原地从另一个张量复制数据
    - 无
    - ``x.copy_(y)``
  * - ``set_``
    - 原地改写底层存储、形状与步长（与源张量共享内存）
    - 无
    - ``x.set_(y)``
  * - ``detach_``
    - 原地分离梯度，使张量不再跟踪梯度
    - 无
    - ``x.detach_()``
  * - ``masked_fill_``
    - 原地根据掩码填充值
    - 无
    - ``x.masked_fill_(mask, value)``
  * - ``fill_diagonal_``
    - 原地填充对角线元素
    - 无
    - ``x.fill_diagonal_(value)``
  * - ``setat_``
    - 原地设置指定位置的值
    - ``x[index] = val``
    - ``x.setat_(index, val)``
  * - ``addat_``
    - 原地在指定位置执行加法
    - ``x[index] += val``
    - ``x.addat_(index, val)``
  * - ``subat_``
    - 原地在指定位置执行减法
    - ``x[index] -= val``
    - ``x.subat_(index, val)``
  * - ``mulat_``
    - 原地在指定位置执行乘法
    - ``x[index] *= val``
    - ``x.mulat_(index, val)``
  * - ``divat_``
    - 原地在指定位置执行除法
    - ``x[index] /= val``
    - ``x.divat_(index, val)``
  * - ``powat_``
    - 原地在指定位置执行幂运算
    - ``x[index] **= val``
    - ``x.powat_(index, val)``
  * - ``scatter_``
    - 原地根据索引分散值
    - 无
    - ``x.scatter_(dim, index, src)``
  * - ``scatter_add_``
    - 原地根据索引分散并累加值
    - 无
    - ``x.scatter_add_(dim, index, src)``
  * - ``index_put_``
    - 原地按索引元组写入值
    - 无
    - ``x.index_put_(indices, values, accumulate=False)``

.. note::

   ``neg_()`` / ``abs_()`` 是一元原地操作：布尔张量均不支持（抛 ``NotImplementedError``）；
   ``abs_()`` 不支持复数张量（抛 ``RuntimeError``，与 PyTorch 一致）；``neg_()`` 对无符号整型按位宽回绕。
   二者都直接修改数据并返回张量本身，可链式调用。

.. note::

   ``index_put_`` 接受形如 ``(rows, cols)`` 或 ``(mask,)`` 的索引元组，语义与 ``torch.Tensor.index_put_`` 一致：``accumulate=False`` 时覆盖写入（``setat_`` 语义，重复索引以最后一次写入为准），``accumulate=True`` 时对重复索引累加（``addat_`` 语义）。写入值 ``values`` 的 dtype 须与目标张量一致，否则抛 ``RuntimeError``。对应的非原地函数为 ``index_put``，它返回写入后的新张量，且不修改原张量。

.. code-block:: python

    x = adnn.tensor([[1., 2.], [3., 4.]])
    rows = adnn.tensor([0, 1], dtype=adnn.int64)
    cols = adnn.tensor([1, 0], dtype=adnn.int64)

    # 覆盖写入指定位置
    print(x.clone().index_put_((rows, cols), adnn.tensor([10., 20.])))
    # tensor([[ 1., 10.],
    #         [20.,  4.]])

    # 对指定位置累加一个广播标量
    print(x.clone().index_put_((rows, cols), adnn.tensor(5.), accumulate=True))
    # tensor([[1., 7.],
    #         [8., 4.]])

原地操作的注意事项
~~~~~~~~~~~~~~~~~~

使用原地操作时需要注意以下几点：

1. **带梯度跟踪属性的叶子节点限制**

   - 对于 ``requires_grad=True`` 的叶子节点张量，不允许执行原地操作
   - 这是因为原地操作会修改张量的值，可能会破坏梯度计算的正确性

2. **右值的梯度跟踪**

   - 原地操作的右值（如 ``x += y`` 中的 ``y``）的梯度可以正常跟踪
   - 这意味着即使使用原地操作，右值张量的梯度计算不受影响

3. **原地操作对象的梯度跟踪**

   - 对于非叶子节点的张量，原地操作的梯度跟踪结果比较复杂
   - 特别是按索引对数组赋值（如 ``x[index] = val``）时，梯度计算可能会出现意外行为
   - 建议在需要梯度跟踪的场景中谨慎使用原地操作

4. **推荐使用场景**

   - 对新建的无梯度跟踪属性的张量（``requires_grad=False``），可以使用原地操作
   - 对 ``clone()`` 或 ``copy()`` 后的对象，这些对象不是可梯度跟踪的叶子节点，可以使用原地操作
   - 在不需要梯度计算的推理阶段，使用原地操作可以节省内存

5. **内存优化**

   - 原地操作不会创建新的张量对象，因此可以节省内存
   - 在处理大型张量时，适当使用原地操作可以显著减少内存使用

6. **链式操作**

   - 原地操作返回``self``，因此可以进行链式调用
   - 例如：``x.add_(y).mul_(z)`` 是可行的， ``(x + y) * z`` 是非原地操作的链式调用

原地操作的梯度跟踪示例
~~~~~~~~~~~~~~~~~~~~~~~~

以下是按索引对数组原地赋值的梯度跟踪示例：

.. code-block:: python

    import adnn

    # 创建需要梯度跟踪的张量
    x0 = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = adnn.tensor([10.0, 20.0, 30.0], requires_grad=True)

    # 打印原始值
    print("原始值:")
    print("x0:", x0)
    print("y:", y)

    # 对x进行clone，使其不再是叶子节点，可以执行原地操作
    x = x0.clone()
    print("\nx.clone()后，x不再是叶子节点")
    print("x.is_leaf:", x.is_leaf)

    # 按索引进行原地赋值
    print("\n执行原地赋值 x[1] = y[0]")
    x[1] = y[0]

    # 打印赋值后的值
    print("\n赋值后:")
    print("x0:", x0)
    print("x:", x)
    print("y:", y)

    # 计算损失函数
    loss = x.sum()
    print("\n损失值:", loss)

    # 反向传播计算梯度
    loss.backward()

    # 打印梯度
    print("\n梯度跟踪结果:")
    print("x0.grad:", x0.grad)  # 左值方向的梯度
    print("y.grad:", y.grad)  # 右值方向的梯度

**输出结果分析**:

- 原地赋值后，`x` 的值变为 `[1.0, 10.0, 3.0]`，而 `y` 的值保持不变
- 梯度计算结果显示：

  - `x0.grad` 为 `[1.0, 0.0, 1.0]`，说明除了原地赋值的位置外，其他位置的梯度正常跟踪
  - `y.grad` 为 `[1.0, 0.0, 0.0]`，说明右值方向的梯度正常跟踪

**结论**:

- 右值方向的梯度跟踪不受原地操作影响，正常工作
- 左值方向的梯度跟踪在原地赋值位置可能会出现异常行为
- 对于带梯度跟踪属性的叶子节点，必须先clone()后才能执行原地操作
- 因此，在需要精确梯度计算的场景中，应谨慎使用原地操作

对角化操作
--------------

adnn 提供了多种对角化操作函数，用于处理张量的对角线元素、三角部分等。以下是常用的对角化操作函数：

**diagonal 函数**

从输入张量中提取对角线元素。

.. code-block:: python

    import adnn
    
    # 创建示例张量
    x = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    print("原始张量:")
    print(x)
    
    # 提取主对角线
    print("\n主对角线:")
    print(adnn.diagonal(x))  # tensor([1, 5, 9])
    
    # 提取偏移对角线
    print("\n偏移对角线 (offset=1):")
    print(adnn.diagonal(x, offset=1))  # tensor([2, 6])
    
    # 提取负偏移对角线
    print("\n负偏移对角线 (offset=-1):")
    print(adnn.diagonal(x, offset=-1))  # tensor([4, 8])

**diag 函数**

提取张量的对角线元素或从1D张量创建对角矩阵。

.. code-block:: python

    import adnn
    
    # 从1D张量创建对角矩阵
    v = adnn.tensor([1, 2, 3])
    print("\n从1D张量创建对角矩阵:")
    print(adnn.diag(v))
    # 输出:
    # tensor([[1, 0, 0],
    #         [0, 2, 0],
    #         [0, 0, 3]])
    
    # 提取2D张量的对角线元素
    x = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    print("\n提取2D张量的对角线元素:")
    print(adnn.diag(x))  # tensor([1, 5, 9])

**batch_diag 函数**

从批量1D张量生成批量对角矩阵。

.. code-block:: python

    import adnn
    
    # 创建批量1D张量
    batch_v = adnn.tensor([[1, 2], [3, 4]])
    print("\n批量1D张量:")
    print(batch_v)
    
    # 生成批量对角矩阵
    print("\n批量对角矩阵:")
    print(adnn.batch_diag(batch_v))
    # 输出:
    # tensor([[[1, 0],
    #          [0, 2]],
    #         
    #         [[3, 0],
    #          [0, 4]]])

**fill_diagonal 函数**

用指定值填充张量指定维度之间的对角线元素，返回新张量。

.. code-block:: python

    import adnn
    
    # 创建示例张量
    x = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    print("\n原始张量:")
    print(x)
    
    # 用0填充主对角线
    print("\n用0填充主对角线:")
    print(adnn.fill_diagonal(x, 0))
    # 输出:
    # tensor([[0, 2, 3],
    #         [4, 0, 6],
    #         [7, 8, 0]])
    
    # 用5填充偏移对角线
    print("\n用5填充偏移对角线 (offset=1):")
    print(adnn.fill_diagonal(x, 5, offset=1))

**fill_diagonal_ 函数**

用指定值原地填充张量指定维度之间的对角线元素，返回原张量。

.. code-block:: python

    import adnn
    
    # 创建示例张量
    x = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    print("\n原始张量:")
    print(x)
    
    # 原地用0填充主对角线
    print("\n原地用0填充主对角线:")
    result = adnn.fill_diagonal_(x, 0)
    print(result)
    print("原张量是否被修改:")
    print(x)

**tril 函数**

提取张量的下三角部分（包括对角线）。

.. code-block:: python

    import adnn
    
    # 创建示例张量
    x = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    print("\n原始张量:")
    print(x)
    
    # 提取下三角部分
    print("\n下三角部分:")
    print(adnn.tril(x))
    # 输出:
    # tensor([[1, 0, 0],
    #         [4, 5, 0],
    #         [7, 8, 9]])
    
    # 提取偏移下三角部分
    print("\n偏移下三角部分 (diagonal=-1):")
    print(adnn.tril(x, diagonal=-1))

**triu 函数**

提取张量的上三角部分（包括对角线）。

.. code-block:: python

    import adnn
    
    # 创建示例张量
    x = adnn.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    print("\n原始张量:")
    print(x)
    
    # 提取上三角部分
    print("\n上三角部分:")
    print(adnn.triu(x))
    # 输出:
    # tensor([[1, 2, 3],
    #         [0, 5, 6],
    #         [0, 0, 9]])
    
    # 提取偏移上三角部分
    print("\n偏移上三角部分 (diagonal=1):")
    print(adnn.triu(x, diagonal=1))

**函数参数说明**

.. list-table:: 对角化操作函数参数
    :widths: 15 35 25 25
    :header-rows: 1

    * - 函数名
      - 主要参数
      - 默认值
      - 说明
    * - ``diagonal``
      - input, offset, dim1, dim2
      - offset=0, dim1=0, dim2=1
      - 提取指定维度间的对角线元素
    * - ``diag``
      - input, offset
      - offset=0
      - 提取对角线元素或创建对角矩阵
    * - ``batch_diag``
      - v
      - 无
      - 从批量1D张量生成批量对角矩阵
    * - ``fill_diagonal``
      - input, value, offset, dim1, dim2
      - offset=0, dim1=-2, dim2=-1
      - 填充对角线元素，返回新张量
    * - ``fill_diagonal_``
      - input, value, offset, dim1, dim2
      - offset=0, dim1=-2, dim2=-1
      - 原地填充对角线元素，返回原张量
    * - ``tril``
      - input_tensor, diagonal
      - diagonal=0
      - 提取下三角部分
    * - ``triu``
      - input_tensor, diagonal
      - diagonal=0
      - 提取上三角部分

**注意事项**

1. ``diagonal`` 函数：

   - 输入张量必须至少是2维的
   - dim1 和 dim2 不能相同
   - 支持负索引（-1表示最后一个维度）

2. ``diag`` 函数：

   - 当输入是1D张量时，返回对角矩阵
   - 当输入是2D张量时，返回对角线元素
   - 不支持3D及以上维度的输入

3. ``batch_diag`` 函数：

   - 输入张量的最后一维是对角线元素的长度
   - 输出张量的形状为 ``(*, n, n)``，其中 n 是输入张量的最后一维大小

4. ``fill_diagonal`` 和 ``fill_diagonal_`` 函数：

   - input 张量必须至少是2维的
   - dim1 和 dim2 不能相同
   - 支持负索引（默认填充最后两个维度的对角线）
   - ``fill_diagonal_`` 是原地操作，会修改原张量

5. ``tril`` 和 ``triu`` 函数：

   - diagonal 参数控制对角线的偏移量
   - diagonal=0 表示主对角线
   - diagonal>0 表示主对角线以上
   - diagonal<0 表示主对角线以下

保存和加载张量
--------------

adnn 提供了与 PyTorch 兼容的序列化功能，支持保存和加载张量、参数、模块状态以及训练检查点。这些功能使用 ZIP 格式进行序列化，确保跨平台兼容性和高效的存储。

基本用法
~~~~~~~~

保存和加载单个张量：

.. code-block:: python

    import adnn
    
    # 创建张量
    x = adnn.tensor([1, 2, 3])
    
    # 保存到文件
    adnn.save(x, 'tensor.pt')
    
    # 从文件加载
    y = adnn.load('tensor.pt')
    print(y)  # tensor([1, 2, 3])

保存多维张量
~~~~~~~~~~~~

可以保存任意形状和维度的张量：

.. code-block:: python

    # 创建多维张量
    matrix = adnn.randn(3, 4)
    tensor_3d = adnn.randn(2, 3, 4)
    
    # 保存多维张量
    adnn.save(matrix, 'matrix.pt')
    adnn.save(tensor_3d, 'tensor_3d.pt')
    
    # 加载并验证
    loaded_matrix = adnn.load('matrix.pt')
    loaded_tensor_3d = adnn.load('tensor_3d.pt')
    
    print(f"矩阵形状: {loaded_matrix.shape}")  # (3, 4)
    print(f"3D张量形状: {loaded_tensor_3d.shape}")  # (2, 3, 4)

保存模型状态字典
~~~~~~~~~~~~~~~~

在训练深度学习模型时，通常需要保存模型的参数状态：

.. code-block:: python

    # 创建一个简单的神经网络
    model = adnn.nn.Sequential(
        adnn.nn.Linear(10, 64),
        adnn.nn.ReLU(),
        adnn.nn.Linear(64, 10)
    )
    
    # 保存模型状态字典
    adnn.save(model.state_dict(), 'model_weights.pt')
    
    # 创建新模型并加载权重
    new_model = adnn.nn.Sequential(
        adnn.nn.Linear(10, 64),
        adnn.nn.ReLU(),
        adnn.nn.Linear(64, 10)
    )
    new_model.load_state_dict(adnn.load('model_weights.pt'))

保存训练检查点
~~~~~~~~~~~~~~

训练过程中，可以保存包含模型状态、优化器状态和训练进度的完整检查点：

.. code-block:: python

    # 假设正在进行模型训练
    model = adnn.nn.Linear(10, 5)
    optimizer = adnn.optim.Adam(model.parameters(), lr=0.001)
    
    # 训练若干轮次
    for epoch in range(10):
        # ... 训练代码 ...
        pass
    
    # 保存完整的训练检查点
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': 0.5,  # 当前损失值
    }
    adnn.save(checkpoint, 'checkpoint.pt')
    
    # 从检查点恢复训练
    checkpoint = adnn.load('checkpoint.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    loss = checkpoint['loss']
    
    print(f"从第 {start_epoch} 轮继续训练，上次损失: {loss}")

设备映射加载
~~~~~~~~~~~~

当在不同设备（CPU/GPU）之间加载模型时，可以使用 ``map_location`` 参数指定加载位置：

.. code-block:: python

    # 在GPU上保存的张量，在CPU上加载
    # 假设在GPU上训练并保存
    # adnn.save(gpu_tensor, 'gpu_tensor.pt')
    
    # 在CPU上加载
    cpu_tensor = adnn.load('gpu_tensor.pt', map_location='cpu')
    
    # 使用字典进行设备映射
    map_location = {'cuda:0': 'cpu', 'cuda:1': 'cpu'}
    cpu_tensor = adnn.load('model.pt', map_location=map_location)

保存多个张量
~~~~~~~~~~~~

可以将多个张量保存在同一个文件中：

.. code-block:: python

    # 创建多个张量
    tensor_a = adnn.randn(3, 3)
    tensor_b = adnn.randn(4, 4)
    tensor_c = adnn.tensor([1, 2, 3, 4, 5])
    
    # 保存为字典
    tensor_dict = {
        'weights': tensor_a,
        'biases': tensor_b,
        'labels': tensor_c
    }
    adnn.save(tensor_dict, 'tensors.pt')
    
    # 加载并访问各个张量
    loaded_dict = adnn.load('tensors.pt')
    weights = loaded_dict['weights']
    biases = loaded_dict['biases']
    labels = loaded_dict['labels']

注意事项
~~~~~~~~

1. **文件格式**：adnn 使用 ZIP 格式进行序列化，文件扩展名通常为 ``.pt`` 或 ``.pth``

2. **兼容性**：序列化格式与 PyTorch 兼容，可以加载 PyTorch 保存的张量（部分限制）

3. **设备信息**：保存的张量会保留设备信息（CPU/GPU），加载时可以通过 ``map_location`` 重新映射

4. **梯度信息**：保存张量时会保留梯度计算图信息（requires_grad 属性）

5. **大文件处理**：对于大型模型，建议使用检查点机制分块保存，避免内存不足

爱因斯坦求和约定 (einsum)
--------------------------

爱因斯坦求和约定是数学和物理学中描述张量运算的简洁表示法。adnn 的 ``einsum`` 函数利用这一约定，提供了一种统一、优雅且强大的方式来表达各种张量运算。

**核心概念**

爱因斯坦求和约定的核心规则是：**当同一个索引在一个项中出现两次时，表示对该索引进行求和**。

例如，矩阵乘法 :math:`C_{ik} = \sum_{j} A_{ij} B_{jk}` 可以简写为 ``ij,jk->ik``。

**基本语法**

.. code-block:: python

    # 矩阵乘法
    C = adnn.einsum('ij,jk->ik', A, B)

    # 批量矩阵乘法
    C = adnn.einsum('bij,bjk->bik', A, B)

    # 使用省略号支持任意批量维度
    C = adnn.einsum('...ij,...jk->...ik', A, B)

    # 矩阵迹
    trace = adnn.einsum('ii->', A)

    # 对角线提取
    diag = adnn.einsum('ii->i', A)

**einsum 可以替代的计算**

einsum 可以统一表达多种张量运算：

.. list-table:: einsum 计算场景
    :widths: 25 35 40
    :header-rows: 1

    * - 运算类型
      - einsum 方程
      - 说明
    * - 矩阵乘法
      - ``ij,jk->ik``
      - 标准矩阵乘法
    * - 批量矩阵乘法
      - ``...ij,...jk->...ik``
      - 支持任意批量维度
    * - 矩阵迹
      - ``ii->``
      - 对角线元素求和
    * - 对角线提取
      - ``ii->i``
      - 提取对角线元素为向量
    * - 矩阵转置
      - ``ij->ji``
      - 行列互换
    * - 向量点积
      - ``i,i->``
      - 向量内积
    * - 向量外积
      - ``i,j->ij``
      - 生成秩1矩阵
    * - Hadamard积
      - ``ij,ij->ij``
      - 逐元素乘法
    * - Frobenius内积
      - ``ij,ij->``
      - 矩阵内积
    * - 全元素求和
      - ``ij->``
      - 所有元素求和
    * - 按行/列求和
      - ``ij->i`` / ``ij->j``
      - 沿指定维度求和
    * - 多操作数链式
      - ``ij,jk,kl->il``
      - 连续矩阵乘法

**使用示例**

.. code-block:: python

    import adnn

    # 矩阵乘法
    A = adnn.tensor([[1, 2], [3, 4]])
    B = adnn.tensor([[5, 6], [7, 8]])
    C = adnn.einsum('ij,jk->ik', A, B)

    # 批量矩阵乘法
    batch_A = adnn.randn(2, 3, 4)
    batch_B = adnn.randn(2, 4, 5)
    batch_C = adnn.einsum('bij,bjk->bik', batch_A, batch_B)

    # 迹运算
    trace = adnn.einsum('ii->', A)

    # 向量运算
    a = adnn.tensor([1, 2, 3])
    b = adnn.tensor([4, 5, 6])
    dot = adnn.einsum('i,i->', a, b)  # 点积
    outer = adnn.einsum('i,j->ij', a, b)  # 外积

**详细文档**

关于 einsum 的完整文档，包括详细的语法规则、所有计算场景和更多示例，请参阅 :doc:`einsum_chapter`。