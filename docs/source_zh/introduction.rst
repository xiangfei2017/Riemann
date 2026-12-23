简介
====

adnn 是什么？
----------------

**adnn** 是一个轻量的自动微分（AD）与神经网络（NN）框架，同时支持前向与反向模式自动微分，提供神经网络组件，API 兼容 PyTorch，便于开发者快速上手，为神经网络相关的学习、教育和研究目的而设计。项目已在 GitHub 和 Gitee 开源：

- `GitHub 仓库 <https://github.com/xiangfei2017/Riemann>`_
- `Gitee 仓库 <https://gitee.com/xfcode2021/Riemann>`_

.. note::

   - GitHub / Gitee 仓库名：**Riemann**
   - PyPI 包名与 Python 导入名：**adnn**

adnn 能做什么？
~~~~~~~~~~~~~~~~~~

- **张量计算**：支持 0 到多维张量的数学运算，支持复数张量，支持 CPU/GPU 异构计算
- **自动求导**：支持双模式自动求导——基于反向传播的反向模式梯度跟踪（作为神经网络框架的训练机制）与前向模式方向导数（JVP），二者均支持高阶求导和自定义规则
- **神经网络**：提供搭建神经网络所需的组件（层、激活函数、损失函数、优化器等）
- **计算机视觉**：提供图像数据集加载和图像变换功能
- **线性代数**：支持矩阵分解、特征值计算、线性方程组求解等

adnn 的核心价值在于其**简洁性**和**可学习性**——代码结构清晰，便于理解深度学习框架的内部工作原理，是学习和研究自动求导及神经网络实现的理想工具。

主要功能
--------

张量操作
~~~~~~~~

- 提供张量创建函数（tensor, zeros, ones, randn, normal 等，支持复数张量）
- 支持基本的数学运算（加减乘除幂运算，指数、对数、三角、双曲等初等函数，求和、均值、方差、标准差等统计函数）
- 支持向量、矩阵运算（批量矩阵乘法、向量点积、矩阵行列式、矩阵逆、矩阵分解等）
- 支持张量形状重塑、维度扩缩、索引和切片、元素收集/散射、拼接/分割等操作
- 支持张量序列化/反序列化，方便模型训练和部署

自动求导
~~~~~~~~

- **反向模式（反向传播）**：记录动态计算图并计算梯度，是神经网络训练所采用的机制，也可用于计算向量-雅可比积（VJP）
- **前向模式（方向导数）**：由各算子的前向规则驱动，计算雅可比-向量积（JVP），适合输入较少、输出较多的函数
- **计算图接口**：``TN.backward()`` / ``autograd.backward()`` 将梯度累积到张量的 ``grad`` 属性；``autograd.grad()`` 直接返回指定输入的梯度，不写入该属性
- **函数式求导接口**：``adnn.func`` 提供 ``torch.func`` 风格的柯里化接口，包括 ``grad``、``jvp``、``vjp``、``linearize``、``jacrev``、``jacfwd`` 和 ``hessian``；``autograd.functional`` 提供 ``jacobian``、``hessian``、``jvp``、``vjp``、``hvp`` 和 ``vhp``，覆盖雅可比矩阵、海森矩阵及其向量积
- **配套函数变换**：``vmap`` 用于函数的批量向量化，``functional_call`` 和 ``stack_module_state`` 用于以显式参数和状态调用或批量运行模块
- **高阶求导**：前向与反向接口支持嵌套组合，可按需保留导数的计算过程，进而计算任意阶导数或混合偏导，例如用 ``jacrev(grad(f))`` 构造海森矩阵
- **自定义反向规则**：使用 ``@register_grad_rule`` 为函数自定义反向梯度规则（adnn 特有）
- **自定义前向规则**：使用 ``@register_jvp_rule`` 登记直接前向（JVP）规则，可单独使用，也可与 ``@register_grad_rule`` 配合使用（adnn 特有）
- **Function 类**：通过继承 ``Function`` 自定义前向、反向及可选的前向模式 ``jvp`` 规则，支持 ``setup_context``、``save_for_forward`` 等接口


线性代数模块
~~~~~~~~~~~~

- 提供矩阵分解及其反向梯度跟踪（SVD、PLU, QR 等）
- 支持求矩阵逆、广义逆、行列式、特征值/特征向量
- 矩阵范数、条件数计算
- 支持线性方程组求解、最小二乘求解

神经网络模块
~~~~~~~~~~~~

- 基本层（Linear, Dropout, BatchNorm, LayerNorm, Embedding, 各类归一化层等）
- 激活函数（ReLU, Sigmoid, Softmax, Tanh, GELU, SiLU 等）
- 损失函数（MSE, CrossEntropy, BCE, L1Loss, NLLLoss 等）
- 卷积池化（Conv1d/2d/3d, MaxPool1d/2d/3d, AvgPool1d/2d/3d, AdaptivePool 等）
- Transformer（MultiheadAttention, TransformerEncoder, TransformerDecoder, Transformer等）
- KAN网络（KAN, KANLinear等）
- 优化器（GD, SGD, Adam, AdamW, Adamax, Adagrad, RMSprop, Adadelta, LBFGS 等）
- 学习率调度器（StepLR, ExponentialLR, CosineAnnealingLR 等）
- 网络模块容器（Sequential, ModuleList, ModuleDict 等）

计算机视觉模块
~~~~~~~~~~~~~~

- 数据集类：

  - **MNIST**：手写数字识别数据集
  - **CIFAR10**：10 类彩色图像数据集
  - **ImageFolder**：从文件夹加载图像数据集（按类别分子文件夹）
  - **DatasetFolder**：通用文件夹数据集基类

- 图像变换（40+ 种变换）：

  - **类型转换**：ToTensor, PILToTensor, ToPILImage, ConvertImageDtype
  - **几何变换**：Resize, CenterCrop, RandomCrop, RandomResizedCrop, FiveCrop, TenCrop, Pad
  - **翻转旋转**：RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, RandomAffine, RandomPerspective
  - **颜色变换**：ColorJitter, Grayscale, RandomGrayscale, Invert, Posterize, Solarize, Equalize, AutoContrast, Sharpness, Brightness, Contrast, Saturation, Hue
  - **数据增强**：AutoAugment, RandAugment, TrivialAugmentWide, RandomErasing
  - **其他变换**：Normalize, GaussianBlur, Lambda, SanitizeBoundingBox

CUDA/GPU 支持
~~~~~~~~~~~~~

- 提供 GPU 加速，支持张量、模型在 CPU 和 GPU 之间迁移
- 优化的 GPU 计算性能
- 支持 Windows 和 Linux 平台（macOS 仅支持 CPU 模式）

adnn包的模块结构
--------------------

.. code-block:: text

    adnn                     # 主包；张量 API 直接在顶层提供
    ├── autograd             # 自动求导模块
    │   └── functional       # 自动求导函数式接口
    ├── func                 # torch.func 风格函数式自动求导 API
    ├── linalg               # 线性代数模块
    ├── nn                   # 神经网络模块
    │   └── functional       # 神经网络函数
    ├── optim                # 优化器模块
    │   └── lr_scheduler     # 学习率调度器模块
    ├── utils                # 工具函数模块
    │   └── data             # 数据处理工具
    ├── vision               # 计算机视觉模块
    │   ├── datasets         # 数据集类
    │   └── transforms       # 图像变换操作
    └── cuda                 # CUDA/GPU支持

模块导入示例
------------

**整体导入adnn模块：**

.. code-block:: python

    import adnn

    # 使用张量创建函数
    t = adnn.tensor([1.0, 2.0, 3.0])

    # 使用自动求导功能
    x = adnn.tensor([1.0, 2.0], requires_grad=True)
    y = x ** 2
    y.sum().backward()
    print(x.grad)  # 输出: [2. 4.]

**按模块树导入需要的函数和类：**

.. code-block:: python

    # 导入张量相关功能
    from adnn import tensor, zeros, ones, randn

    # 导入自动求导功能
    from adnn.autograd import grad, backward
    from adnn.autograd.functional import jacobian, hessian

    # 导入函数式自动求导 API（torch.func 风格，柯里化，支持高阶求导）
    from adnn import func
    from adnn.func import grad as fgrad, jvp, vjp, jacrev, jacfwd, hessian, vmap, functional_call

    # 导入线性代数功能
    from adnn import linalg
    from adnn.linalg import svd, det, inv

    # 导入神经网络组件
    from adnn.nn import Linear, Conv2d, ReLU, CrossEntropyLoss
    from adnn.nn.functional import relu, cross_entropy

    # 导入优化器
    from adnn.optim import SGD, Adam, Adagrad

    # 导入计算机视觉功能
    from adnn.vision.datasets import MNIST, CIFAR10, ImageFolder
    from adnn.vision.transforms import Compose, ToTensor, Normalize, RandomHorizontalFlip

    # 导入CUDA支持
    from adnn import cuda
    from adnn.cuda import is_available, Device

应用场景
--------

- **深度学习研究**：适合构建和调试自定义模型、算子与训练流程，开展自动求导机制、网络结构和优化算法的原型验证及小规模实验。
- **科学计算**：支持前向与反向模式自动求导（JVP/VJP）、高阶导数、雅可比矩阵和海森矩阵计算，适用于非线性优化、灵敏度分析及依赖导数信息的数值算法验证；还可结合线性代数工具进行矩阵分解与方程求解。
- **教育教学**：适合演示张量计算、动态计算图、前向/反向自动求导和神经网络组件的实现原理；清晰的源码与接近 PyTorch 的接口便于开展课程实验、阅读框架源码和验证算法细节。

PyTorch 兼容性说明
------------------

adnn 设计时注重与 PyTorch 接口的兼容性，同名的函数和类保持一致的接口，方便 PyTorch 用户快速上手。

兼容特性
~~~~~~~~

- **张量操作**：支持与 PyTorch 同名的张量操作函数和方法
- **神经网络组件**：``nn`` 模块中的层、激活函数和损失函数与 PyTorch 保持接口兼容
- **优化器**：``optim`` 模块中的优化器（如 SGD、Adam 等）接口与 PyTorch 保持一致
- **自动求导机制**：``requires_grad``、反向传播机制与 PyTorch 相似
- **torch.func 兼容**：顶层 ``func`` 模块对齐 ``torch.func`` 接口——柯里化的 ``grad``、``jacrev``/``jacfwd``、``jvp``/``vjp``、``linearize``、``hessian``、``vmap``、``functional_call``、``stack_module_state``
- **计算机视觉**：``vision`` 模块中的数据集和变换与 torchvision 保持接口兼容
- **跨框架互操作**：adnn 张量可与 NumPy 数组、CuPy 数组以及 PyTorch 等其它张量框架互相转换或共享数据，入口包括 ``adnn.tensor()``、``adnn.as_tensor()``、``adnn.from_dlpack()``、``TN.array()``、``TN.numpy()``，底层依托 ``__array__``、``__cuda_array_interface__``、``__dlpack__``、``__buffer__`` 协议（``__buffer__`` 需 Python 3.12+）；设备与 dtype 一致时为零拷贝

adnn 不支持的 PyTorch 特性
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

adnn 作为轻量级框架，以下 PyTorch 的高级特性**暂不支持**：

- **分布式训练**：不支持 DataParallel、DistributedDataParallel 等多 GPU 分布式训练
- **JIT 编译**：不支持 TorchScript 编译和优化
- **量化**：不支持模型量化（INT8 等）
- **ONNX 导出**：不支持导出为 ONNX 格式
- **移动端部署**：不支持 TorchMobile、Core ML 等移动端部署
- **高级优化器**：部分优化器尚未实现（如 SparseAdam、NAdam、RAdam、Rprop、ASGD、Adafactor、Muon）
- **动态图高级特性**：如某些复杂的控制流和动态形状操作

adnn 特有功能
~~~~~~~~~~~~~~~~

adnn 提供了一些 PyTorch 没有的功能：

- **KAN 网络支持**：Kolmogorov-Arnold Networks (KAN) 网络实现，包括 KAN、KANLinear等模块
- **自定义梯度和jvp规则装饰器** (``@register_grad_rule`` / ``@register_jvp_rule``)：使用装饰器快速为函数添加自动求导支持，无需定义完整的 Function 类
- **新函数**：adnn 特有接口如下表所示。

.. list-table:: adnn 特有函数
   :widths: 30 50 20
   :header-rows: 1

   * - 函数
     - 说明
     - 原地版本
   * - ``sumall``
     - 将多个张量或非张量相加，返回总和
     - 无
   * - ``isum``
     - 智能求和函数，根据参数自动选择合适的求和方式
     - 无
   * - ``batch_diag``
     - 将形状为 ``(*, n)`` 的批量向量转换为形状为 ``(*, n, n)`` 的批量对角矩阵
     - 无
   * - ``batch_outer``
     - 计算批量向量外积，将 ``(..., M)`` 与 ``(..., N)`` 转换为 ``(..., M, N)``
     - 无
   * - ``TN.d(*args, create_graph=False)``
     - 张量方法，按变量顺序链式计算高阶偏导或混合偏导，支持 ``(变量, 阶数)`` 形式
     - 无
   * - ``autograd.diff(tensor, *args, create_graph=False)``
     - ``TN.d()`` 的函数形式，计算张量对指定变量的高阶偏导或混合偏导
     - 无
   * - ``autograd.functional.derivative(func, create_graph=False)``
     - 返回输入函数的导函数，支持构造可继续求导的结果
     - 无
   * - ``setat``
     - 按 NumPy 风格索引覆盖写入，返回新张量
     - ``setat_``
   * - ``addat``
     - 按索引累加右值，重复索引全部累加
     - ``addat_``
   * - ``subat``
     - 按索引从目标位置减去右值
     - ``subat_``
   * - ``mulat``
     - 按索引将目标位置与右值相乘，重复索引执行完整乘积归约
     - ``mulat_``
   * - ``divat``
     - 按索引将目标位置除以右值
     - ``divat_``
   * - ``powat``
     - 按索引将目标位置作为底数、右值作为指数执行幂运算归约
     - ``powat_``
   * - ``maxat``
     - 按索引执行最大值归约，重复索引的原值与所有右值共同参与
     - 无（仅非原地）
   * - ``minat``
     - 按索引执行最小值归约，重复索引的原值与所有右值共同参与
     - 无（仅非原地）
   * - ``modat``
     - 按索引执行取余归约
     - ``modat_``
   * - ``floordivat``
     - 按索引执行向下整除归约，不支持微分
     - ``floordivat_``

安装指南
--------

直接从 PyPI 安装 adnn：

.. code-block:: bash

    pip install adnn

如需使用最新开发版本或参与贡献，可按下方说明从源码安装。

**Python 版本**：adnn 要求 Python >= 3.9，支持 Python 3.9 ~ 3.14。

依赖一览
~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 16 34 50

   * - 类别
     - 依赖
     - 说明
   * - 基础依赖
     - numpy>=1.20.0、pillow>=8.0.0、tqdm>=4.0.0
     - 运行 adnn 必需
   * - 测试依赖
     - pytest>=7.0.0、torch>=2.0.0、torchvision>=0.15.0
     - 仅运行测试时需要
   * - CUDA 依赖
     - cupy-cuda12x（默认）、cupy-cuda13x、cupy-cuda11x
     - 仅 NVIDIA GPU 加速时需要

源码安装
~~~~~~~~

.. code-block:: bash

    git clone https://gitee.com/xfcode2021/Riemann.git
    cd Riemann

    # 基础安装（-e 为可编辑模式，修改代码后无需重装）
    pip install -e .

    # 可选：测试依赖
    pip install -e .[tests]

    # 可选：CUDA 依赖（默认 CUDA 12.x，也可指定 cuda13 / cuda11）
    pip install -e .[cuda]

手动安装依赖
~~~~~~~~~~~~

若 pip/conda 因网络或依赖解析失败，可手动逐个安装：

.. code-block:: bash

    # 基础依赖
    pip install numpy pillow tqdm
    # 测试依赖
    pip install pytest torch torchvision
    # CUDA 依赖（按 nvcc --version 显示的版本选择）
    pip install cupy-cuda12x

- 系统环境可用操作系统包管理器安装（如 ``apt install python3-numpy``、``brew install numpy``）；**自建虚拟环境只能用 pip 安装**；
- torch 请按 `PyTorch 官网 <https://pytorch.org/get-started/locally/>`_ 给出的命令单独安装；
- Conda 环境可用 ``conda create -n adnn python=3.10`` 创建，但 CuPy 仍建议用 pip 安装。

装好依赖后执行 ``pip install -e . --no-deps`` 完成 adnn 本体安装。

CUDA 依赖与平台兼容性
~~~~~~~~~~~~~~~~~~~~~

CUDA 依赖不会自动安装，需用 ``pip install -e .[cuda]`` 显式安装，并保证已装对应版本的 NVIDIA 驱动。

可选的 extra：``cuda13``、``cuda12``（由 ``cuda`` 默认指向）、``cuda11``。说明：

- CuPy 从 v11 起才有 ``cupy-cudaXXx`` 这种带 "x" 后缀的发行名，PyPI 上并不存在 ``cupy-cuda10x``，且 CuPy 已停止 CUDA 10.2 的 legacy 构建，因此不提供 CUDA 10.x 选项；
- ``cupy-cuda11x`` 最后一版为 13.6.0，没有 Python 3.14 的 wheel，故 ``cuda11`` 要求 Python < 3.14；
- ``cuda`` extra 直接重复 ``cuda12`` 的依赖，而不是写成 ``adnn[cuda12]`` 自引用——自引用会让 pip 把 ``adnn`` 自身当成索引依赖去解析，本地 editable 安装或离线环境下容易出错。

.. list-table::
   :header-rows: 1
   :widths: 18 18 18 46

   * - 平台
     - 架构
     - CUDA 支持
     - 说明
   * - Linux
     - x86_64/AMD64
     - ✅ 支持
     - 用 ``pip install cupy-cudaXX``
   * - Windows
     - x86_64/AMD64
     - ✅ 支持
     - 用 ``pip install cupy-cudaXX``
   * - macOS
     - x86_64/ARM64
     - ❌ 不支持
     - 无 NVIDIA 驱动，自动使用 CPU 模式
   * - Linux (ARM64)
     - aarch64/arm64
     - ✅ 支持
     - CuPy 提供 manylinux aarch64 wheel，NVIDIA Jetson 可直接安装
   * - Windows (ARM64)
     - aarch64/arm64
     - ❌ 不支持
     - 暂不支持 CUDA

CUDA 驱动安装
~~~~~~~~~~~~~

1. 运行 ``nvcc --version`` 查看已安装的 CUDA Toolkit 版本（``nvidia-smi`` 显示的是驱动支持的最高版本，不等于已安装版本）。
2. 从 `CUDA Toolkit Archive <https://developer.nvidia.com/cuda-toolkit-archive>`_ 下载并安装匹配版本的驱动/工具包。
3. 重启后再次运行 ``nvcc --version`` 确认版本。

验证安装
~~~~~~~~

安装完成后，可以运行以下代码验证：

.. code-block:: python

    import adnn
    print("CUDA 可用:", adnn.cuda.is_available())
    print("使用设备:", adnn.device('cuda' if adnn.cuda.is_available() else 'cpu'))

如果 CUDA 安装成功，会显示 ``CUDA 可用: True``，否则会显示 ``CUDA 可用: False`` 并自动使用 CPU 模式。
