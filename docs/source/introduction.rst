Introduction
============

What is adnn?
----------------

**adnn** is a lightweight framework for automatic differentiation (AD) and neural networks (NN). It supports both forward- and reverse-mode automatic differentiation and includes a set of neural network components. Its PyTorch-compatible API keeps the learning curve short, and it is designed for learning, education, and research on neural networks. The project is open source on GitHub and Gitee:

- `GitHub repository <https://github.com/xiangfei2017/Riemann>`_
- `Gitee repository <https://gitee.com/xfcode2021/Riemann>`_

.. note::

   - GitHub / Gitee repository: **Riemann**
   - PyPI package and Python import: **adnn**

What Can adnn Do?
~~~~~~~~~~~~~~~~~~~~

- **Tensor Computation**: Support mathematical operations for 0 to multi-dimensional tensors, complex tensors, and CPU/GPU heterogeneous computing
- **Automatic Differentiation**: Dual-mode automatic differentiation — reverse-mode gradient tracking via backpropagation (used by the neural network framework for training) and forward-mode directional derivatives (JVP); both support higher-order derivatives and user-defined rules
- **Neural Networks**: Common components for building neural networks (layers, activation functions, loss functions, optimizers, etc.)
- **Computer Vision**: Image dataset loading and image transformation functions
- **Linear Algebra**: Matrix decomposition, eigenvalue computation, linear equation solving, etc.

adnn's core value lies in its **simplicity** and **learnability** — clear code structure makes it easy to understand the internal workings of deep learning frameworks, making it an ideal tool for learning and researching automatic differentiation and neural network implementations.

Key Features
------------

Tensor Operations
~~~~~~~~~~~~~~~~~

- Tensor creation functions (tensor, zeros, ones, randn, normal, etc., supporting complex tensors)
- Basic mathematical operations (addition, subtraction, multiplication, division, power operations, elementary functions like exponential, logarithmic, trigonometric, hyperbolic functions, statistical functions like sum, mean, variance, standard deviation)
- Vector and matrix operations (batch matrix multiplication, vector dot product, matrix determinant, matrix inverse, matrix decomposition)
- Tensor shape reshaping, dimension expansion/reduction, indexing and slicing, element gathering/scattering, concatenation/splitting
- Tensor serialization/deserialization for easy model training and deployment

Automatic Differentiation
~~~~~~~~~~~~~~~~~~~~~~~~~

- **Reverse mode (backpropagation)**: Records a dynamic computation graph and computes gradients; this is the mechanism used for neural network training and can also compute vector-Jacobian products (VJP)
- **Forward mode (directional derivatives)**: Uses per-operator forward rules to compute Jacobian-vector products (JVP), making it suitable for functions with few inputs and many outputs
- **Graph-based APIs**: ``TN.backward()`` / ``autograd.backward()`` accumulate gradients into the tensor's ``grad`` attribute; ``autograd.grad()`` returns gradients for the specified inputs directly without writing to that attribute
- **Functional differentiation APIs**: ``adnn.func`` provides curried, ``torch.func``-style interfaces, including ``grad``, ``jvp``, ``vjp``, ``linearize``, ``jacrev``, ``jacfwd``, and ``hessian``; ``autograd.functional`` provides ``jacobian``, ``hessian``, ``jvp``, ``vjp``, ``hvp``, and ``vhp``, covering Jacobians, Hessians, and their vector products
- **Supporting function transforms**: ``vmap`` vectorizes functions over batches, while ``functional_call`` and ``stack_module_state`` call or batch modules with explicit parameters and state
- **Higher-order differentiation**: Forward- and reverse-mode interfaces can be nested and retain derivative computations as needed to obtain derivatives of arbitrary order or mixed partials, for example, constructing a Hessian with ``jacrev(grad(f))``
- **Custom reverse rules**: Use ``@register_grad_rule`` to define custom reverse-mode gradient rules for functions (adnn-specific)
- **Custom forward rules**: Use ``@register_jvp_rule`` to register direct forward-mode (JVP) rules, either independently or together with ``@register_grad_rule`` (adnn-specific)
- **Function class**: Subclass ``Function`` to customize forward and backward propagation plus optional forward-mode ``jvp`` rules, with support for ``setup_context`` and ``save_for_forward``

Linear Algebra Module
~~~~~~~~~~~~~~~~~~~~~

- Matrix decomposition and backward gradient tracking (SVD, PLU, QR, etc.)
- Matrix inverse, pseudo-inverse, determinant, eigenvalues/eigenvectors
- Matrix norms and condition number computation
- Linear equation solving and least squares solving

Neural Network Modules
~~~~~~~~~~~~~~~~~~~~~~

- Basic layers (Linear, Dropout, BatchNorm, LayerNorm, Embedding, various normalization layers)
- Activation functions (ReLU, Sigmoid, Softmax, Tanh, GELU, SiLU, etc.)
- Loss functions (MSE, CrossEntropy, BCE, L1Loss, NLLLoss, etc.)
- Convolution and pooling (Conv1d/2d/3d, MaxPool1d/2d/3d, AvgPool1d/2d/3d, AdaptivePool, etc.)
- Transformer (MultiheadAttention, TransformerEncoder, TransformerDecoder, Transformer, etc.)
- KAN Networks (KAN, KANLinear etc.)
- Optimizers (GD, SGD, Adam, AdamW, Adamax, Adagrad, RMSprop, Adadelta, LBFGS, etc.)
- Learning rate schedulers (StepLR, ExponentialLR, CosineAnnealingLR, etc.)
- Network module containers (Sequential, ModuleList, ModuleDict, etc.)

Computer Vision Module
~~~~~~~~~~~~~~~~~~~~~~

- Dataset classes:

  - **MNIST**: Handwritten digit recognition dataset
  - **CIFAR10**: 10-class color image dataset
  - **ImageFolder**: Load image dataset from folder (organized by class subfolders)
  - **DatasetFolder**: Generic folder dataset base class

- Image transformations (40+ transforms):

  - **Type Conversion**: ToTensor, PILToTensor, ToPILImage, ConvertImageDtype
  - **Geometric Transforms**: Resize, CenterCrop, RandomCrop, RandomResizedCrop, FiveCrop, TenCrop, Pad
  - **Flip and Rotation**: RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, RandomAffine, RandomPerspective
  - **Color Transforms**: ColorJitter, Grayscale, RandomGrayscale, Invert, Posterize, Solarize, Equalize, AutoContrast, Sharpness, Brightness, Contrast, Saturation, Hue
  - **Data Augmentation**: AutoAugment, RandAugment, TrivialAugmentWide, RandomErasing
  - **Other Transforms**: Normalize, GaussianBlur, Lambda, SanitizeBoundingBox

CUDA/GPU Support
~~~~~~~~~~~~~~~~

- GPU acceleration, supporting tensor and model migration between CPU and GPU
- Optimized GPU computing performance
- Support for Windows and Linux platforms (macOS CPU-only mode)

adnn Package Module Structure
--------------------------------

.. code-block:: text

    adnn                  # Main package; tensor APIs (TN, tensor, zeros, ...) exposed directly at the top level
    ├── autograd             # Automatic differentiation module
    │   └── functional       # Automatic differentiation functional interface
    ├── func                 # torch.func-style functional autodiff API
    ├── linalg               # Linear algebra module
    ├── nn                   # Neural network module
    │   └── functional       # Neural network functions
    ├── optim                # Optimizer module
    │   └── lr_scheduler     # Learning rate scheduler module
    ├── utils                # Utility functions module
    │   └── data             # Data processing tools
    ├── vision               # Computer vision module
    │   ├── datasets         # Dataset classes
    │   └── transforms       # Image transformation operations
    └── cuda                 # CUDA/GPU support

Module Import Examples
----------------------

**Import the entire adnn module:**

.. code-block:: python

    import adnn

    # Use tensor creation functions
    t = adnn.tensor([1.0, 2.0, 3.0])

    # Use automatic differentiation functionality
    x = adnn.tensor([1.0, 2.0], requires_grad=True)
    y = x ** 2
    y.sum().backward()
    print(x.grad)  # Output: [2. 4.]

**Import required functions and classes by module tree:**

.. code-block:: python

    # Import tensor-related functionality
    from adnn import tensor, zeros, ones, randn

    # Import automatic differentiation functionality
    from adnn.autograd import grad, backward
    from adnn.autograd.functional import jacobian, hessian

    # Import functional autodiff API (torch.func-style, curried, supports higher-order)
    from adnn import func
    from adnn.func import grad as fgrad, jvp, vjp, jacrev, jacfwd, hessian, vmap, functional_call

    # Import linear algebra functionality
    from adnn import linalg
    from adnn.linalg import svd, det, inv

    # Import neural network components
    from adnn.nn import Linear, Conv2d, ReLU, CrossEntropyLoss
    from adnn.nn.functional import relu, cross_entropy

    # Import optimizers
    from adnn.optim import SGD, Adam, Adagrad

    # Import computer vision functionality
    from adnn.vision.datasets import MNIST, CIFAR10, ImageFolder
    from adnn.vision.transforms import Compose, ToTensor, Normalize, RandomHorizontalFlip

    # Import CUDA support
    from adnn import cuda
    from adnn.cuda import is_available, Device

Application Scenarios
---------------------

- **Deep Learning Research**: Suitable for building and debugging custom models, operators, and training workflows, as well as prototyping and running small-scale experiments on automatic differentiation, network architectures, and optimization algorithms.
- **Scientific Computing**: Supports forward- and reverse-mode automatic differentiation (JVP/VJP), higher-order derivatives, Jacobians, and Hessians for nonlinear optimization, sensitivity analysis, and validating numerical algorithms that require derivative information. Linear algebra tools are also available for matrix factorization and equation solving.
- **Education and Teaching**: Useful for demonstrating tensor operations, dynamic computation graphs, forward/reverse automatic differentiation, and the implementation of neural network components. The clear source code and PyTorch-like interfaces support coursework, framework source-code reading, and detailed algorithm verification.

PyTorch Compatibility
---------------------

adnn is designed with PyTorch interface compatibility in mind. Functions and classes with the same name maintain consistent interfaces, making it easy for PyTorch users to get started quickly.

Compatible Features
~~~~~~~~~~~~~~~~~~~

- **Tensor Operations**: Supports tensor operation functions and methods with the same names as PyTorch
- **Neural Network Components**: Layers, activation functions, and loss functions in the ``nn`` module maintain interface compatibility with PyTorch
- **Optimizers**: Optimizers in the ``optim`` module (such as SGD, Adam, etc.) maintain consistent interfaces with PyTorch
- **Automatic Differentiation Mechanism**: ``requires_grad`` and backpropagation mechanisms are similar to PyTorch
- **torch.func Compatibility**: Top-level ``func`` module mirrors ``torch.func`` API — curried ``grad``, ``jacrev``/``jacfwd``, ``jvp``/``vjp``, ``linearize``, ``hessian``, ``vmap``, ``functional_call``, ``stack_module_state``
- **Computer Vision**: Datasets and transforms in the ``vision`` module maintain interface compatibility with torchvision
- **Cross-framework interoperability**: adnn tensors can be converted to and from NumPy arrays, CuPy arrays and other tensor frameworks such as PyTorch, or share data with them, through ``adnn.tensor()``, ``adnn.as_tensor()``, ``adnn.from_dlpack()``, ``TN.array()`` and ``TN.numpy()``, built on the ``__array__``, ``__cuda_array_interface__``, ``__dlpack__`` and ``__buffer__`` protocols (``__buffer__`` requires Python 3.12+). Conversion is zero-copy when device and dtype match

PyTorch Features Not Supported by adnn
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

As a lightweight framework, adnn **does not support** the following advanced PyTorch features:

- **Distributed Training**: Does not support DataParallel, DistributedDataParallel, and other multi-GPU distributed training
- **JIT Compilation**: Does not support TorchScript compilation and optimization
- **Quantization**: Does not support model quantization (INT8, etc.)
- **ONNX Export**: Does not support exporting to ONNX format
- **Mobile Deployment**: Does not support TorchMobile, Core ML, and other mobile deployment
- **Advanced Optimizers**: Some optimizers are not implemented yet (e.g. SparseAdam, NAdam, RAdam, Rprop, ASGD, Adafactor, Muon)
- **Advanced Dynamic Graph Features**: Such as certain complex control flows and dynamic shape operations

adnn-Specific Features
~~~~~~~~~~~~~~~~~~~~~~~~~

adnn provides some features that PyTorch does not have:

- **KAN Network Support**: Kolmogorov-Arnold Networks (KAN) implementation, including KAN, KANLinear modules
- **Custom Gradient and JVP Rule Decorators** (``@register_grad_rule`` / ``@register_jvp_rule``): Quickly add automatic differentiation support to functions using decorators, without defining a complete Function class
- **New functions**: The adnn-specific interfaces are listed in the table below.

.. list-table:: adnn-Specific Functions
   :widths: 30 50 20
   :header-rows: 1

   * - Function
     - Description
     - In-place version
   * - ``sumall``
     - Add multiple tensors or non-tensors and return the total sum
     - None
   * - ``isum``
     - Intelligent summation that automatically selects the appropriate method based on the arguments
     - None
   * - ``batch_diag``
     - Convert batched vectors shaped ``(*, n)`` into batched diagonal matrices shaped ``(*, n, n)``
     - None
   * - ``batch_outer``
     - Compute batched vector outer products from ``(..., M)`` and ``(..., N)`` to ``(..., M, N)``
     - None
   * - ``TN.d(*args, create_graph=False)``
     - Tensor method for chained higher-order or mixed partial derivatives, including ``(variable, order)`` arguments
     - None
   * - ``autograd.diff(tensor, *args, create_graph=False)``
     - Functional form of ``TN.d()`` for higher-order or mixed partial derivatives with respect to the given variables
     - None
   * - ``autograd.functional.derivative(func, create_graph=False)``
     - Return the derivative of a function, with support for constructing differentiable results
     - None
   * - ``setat``
     - Overwrite NumPy-style indexed positions and return a new tensor
     - ``setat_``
   * - ``addat``
     - Add right-hand values at indexed positions, accumulating every duplicate index
     - ``addat_``
   * - ``subat``
     - Subtract right-hand values from indexed positions
     - ``subat_``
   * - ``mulat``
     - Multiply indexed positions by right-hand values, using the full product reduction for duplicate indices
     - ``mulat_``
   * - ``divat``
     - Divide indexed positions by right-hand values
     - ``divat_``
   * - ``powat``
     - Raise indexed positions to right-hand exponents using repeated reduction for duplicate indices
     - ``powat_``
   * - ``maxat``
     - Maximum reduction at indexed positions; duplicate targets include the original and all right-hand values
     - None (non-in-place only)
   * - ``minat``
     - Minimum reduction at indexed positions; duplicate targets include the original and all right-hand values
     - None (non-in-place only)
   * - ``modat``
     - Remainder reduction at indexed positions
     - ``modat_``
   * - ``floordivat``
     - Floor-division reduction at indexed positions; not differentiable
     - ``floordivat_``

Installation Guide
------------------

Install adnn from PyPI:

.. code-block:: bash

    pip install adnn

To use the latest development version or to contribute, install from source as described below.

**Python version**: adnn requires Python >= 3.9 and supports Python 3.9 ~ 3.14.

Dependencies
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 16 34 50

   * - Category
     - Dependencies
     - Notes
   * - Base
     - numpy>=1.20.0, pillow>=8.0.0, tqdm>=4.0.0
     - Required to run adnn
   * - Test
     - pytest>=7.0.0, torch>=2.0.0, torchvision>=0.15.0
     - Only needed to run the test suite
   * - CUDA
     - cupy-cuda12x (default), cupy-cuda13x, cupy-cuda11x
     - Only needed for NVIDIA GPU acceleration

Installing from Source
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

    git clone https://github.com/xiangfei2017/Riemann.git
    cd Riemann

    # Base install (-e is editable mode: no reinstall after code changes)
    pip install -e .

    # Optional: test dependencies
    pip install -e .[tests]

    # Optional: CUDA dependencies (CUDA 12.x by default; cuda13 / cuda11 also available)
    pip install -e .[cuda]

Installing Dependencies Manually
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If pip/conda fails due to network or dependency resolution issues, install packages one by one:

.. code-block:: bash

    # Base dependencies
    pip install numpy pillow tqdm
    # Test dependencies
    pip install pytest torch torchvision
    # CUDA dependencies (choose by the version shown by nvcc --version)
    pip install cupy-cuda12x

- On a system-wide environment the OS package manager also works (e.g. ``apt install python3-numpy``, ``brew install numpy``); **a virtual environment can only use pip**;
- Install torch separately with the command from the `PyTorch website <https://pytorch.org/get-started/locally/>`_;
- Conda users can create the env with ``conda create -n adnn python=3.10``, but CuPy is still best installed via pip.

Then finish the adnn install with ``pip install -e . --no-deps``.

CUDA Dependencies and Platform Compatibility
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

CUDA dependencies are not installed automatically. Install them explicitly with ``pip install -e .[cuda]`` and make sure a matching NVIDIA driver is installed.

Available extras: ``cuda13``, ``cuda12`` (default via ``cuda``) and ``cuda11``. Notes:

- CuPy only publishes wheels named ``cupy-cudaXXx`` from v11 onwards; there is no ``cupy-cuda10x`` distribution on PyPI, and CuPy no longer ships CUDA 10.2 legacy builds, so CUDA 10.x is not offered;
- ``cupy-cuda11x`` stops at 13.6.0 and has no Python 3.14 wheel, so ``cuda11`` requires Python < 3.14;
- the ``cuda`` extra repeats the ``cuda12`` requirements directly instead of using a self-reference like ``adnn[cuda12]``, which would make pip resolve ``adnn`` itself from the index.

.. list-table::
   :header-rows: 1
   :widths: 18 18 18 46

   * - Platform
     - Architecture
     - CUDA Support
     - Notes
   * - Linux
     - x86_64/AMD64
     - ✅ Supported
     - Use ``pip install cupy-cudaXX``
   * - Windows
     - x86_64/AMD64
     - ✅ Supported
     - Use ``pip install cupy-cudaXX``
   * - macOS
     - x86_64/ARM64
     - ❌ Not supported
     - No NVIDIA driver; CPU mode is used automatically
   * - Linux (ARM64)
     - aarch64/arm64
     - ✅ Supported
     - CuPy ships manylinux aarch64 wheels; works on NVIDIA Jetson
   * - Windows (ARM64)
     - aarch64/arm64
     - ❌ Not supported
     - CUDA is not supported yet

Installing the CUDA Driver
~~~~~~~~~~~~~~~~~~~~~~~~~~

1. Run ``nvcc --version`` to check the installed CUDA Toolkit version (``nvidia-smi`` shows the highest version supported by the driver, which may differ from the installed one).
2. Download and install the matching driver/toolkit from the `CUDA Toolkit Archive <https://developer.nvidia.com/cuda-toolkit-archive>`_.
3. Reboot and run ``nvcc --version`` again to confirm.

Verifying Installation
~~~~~~~~~~~~~~~~~~~~~~

After installation, you can verify with the following code:

.. code-block:: python

    import adnn
    print("CUDA Available:", adnn.cuda.is_available())
    print("Using Device:", adnn.device('cuda' if adnn.cuda.is_available() else 'cpu'))

If CUDA is installed successfully, it will display ``CUDA Available: True``, otherwise it will display ``CUDA Available: False`` and automatically use CPU mode.
