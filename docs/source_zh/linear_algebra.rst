线性代数
========

adnn 通过 ``adnn.linalg`` 模块提供全面的线性代数运算。所有函数都支持带批量维的输入，
并且除特别说明外均支持自动微分。

公共函数按类别组织如下：

- 矩阵运算：``matmul``、``cross``、``inv``、``pinv``、``det``、``skew``、``cond``
- 矩阵分解：``svd``、``svdvals``、``eig``、``eigh``、``qr``、``lu``、``cholesky``
- 范数：``norm``、``vector_norm``、``matrix_norm``
- 线性方程组：``solve``、``solve_triangular``、``lstsq``

矩阵运算
--------

矩阵乘法
~~~~~~~~

**函数**: ``linalg.matmul(A, B, *, out=None)``

**描述**: 计算矩阵乘法。一维输入按向量处理，二维输入按矩阵处理，更高维输入按批量矩阵处理并支持广播。

**参数**:

- ``A``、``B``: 输入张量。
- ``out``: 可选的输出张量。

**返回值**: 乘积张量。当两个输入都是一维时返回标量。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 4)
    B = adnn.randn(4, 5)
    C = linalg.matmul(A, B)
    print(C.shape)  # (3, 5)

    # 矩阵乘向量
    v = adnn.randn(4)
    print(linalg.matmul(A, v).shape)  # (3,)

    # 批量矩阵乘法
    A_batch = adnn.randn(10, 3, 4)
    B_batch = adnn.randn(10, 4, 5)
    print(linalg.matmul(A_batch, B_batch).shape)  # (10, 3, 5)

叉积
~~~~

**函数**: ``linalg.cross(input, other, *, dim=-1, out=None)``

**描述**: 沿 ``dim`` 计算两个三维向量的叉积。结果向量同时垂直于两个输入向量，方向遵循
右手定则，模长为 ``|a| * |b| * sin(theta)``。分量公式为::

    (a x b)[0] = a[1] * b[2] - a[2] * b[1]
    (a x b)[1] = a[2] * b[0] - a[0] * b[2]
    (a x b)[2] = a[0] * b[1] - a[1] * b[0]

两个输入按广播规则对齐；``dim`` 指定的维度长度必须为 3，其余维度可以不同，但必须能够
广播。例如 ``(2, 1, 3)`` 与 ``(1, 4, 3)`` 沿 ``dim=-1`` 计算得到 ``(2, 4, 3)``。

**参数**:

- ``input``、``other``: 输入张量，指定维度长度必须为 3，且两个张量须位于同一设备。
- ``dim``: 三维向量所在的维度，默认 ``-1``；支持负数。
- ``out``: 可选的输出张量，形状须与广播后的结果一致。

**返回值**: 形状为广播结果的叉积张量。

**异常**:

- ``TypeError``: 输入不是 ``TN`` 张量。
- ``RuntimeError``: 指定维度长度不为 3，或两个输入设备不一致。
- ``IndexError``: ``dim`` 超出输入维度范围。

**说明**:

- 反交换性: ``cross(a, b) == -cross(b, a)``；向量与自身叉积为零。
- 叉积可微。给定上游梯度 ``g``，有 ``grad_input = other x g``、``grad_other = g x input``。
- 常用于三维几何（法向量、旋转轴）、刚体力学和计算机图形学。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    a = adnn.tensor([1.0, 2.0, 3.0])
    b = adnn.tensor([4.0, 5.0, 6.0])

    print(linalg.cross(a, b))  # tensor([-3.,  6., -3.])
    print(linalg.cross(b, a))  # tensor([ 3., -6.,  3.])

    # 沿 dim=0 计算 (3, 2) 张量中的列向量叉积
    a_col = adnn.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    b_col = adnn.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
    print(linalg.cross(a_col, b_col, dim=0).shape)  # (3, 2)

    # 广播: (2, 1, 3) x (1, 4, 3) -> (2, 4, 3)
    a_batch = adnn.tensor([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]])
    b_batch = adnn.tensor([[[7.0, 8.0, 9.0], [10.0, 11.0, 12.0],
                            [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]]])
    print(linalg.cross(a_batch, b_batch).shape)  # (2, 4, 3)

    # 自动微分
    a = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = adnn.tensor([4.0, 5.0, 6.0], requires_grad=True)
    c = linalg.cross(a, b)
    c.sum().backward()
    print(a.grad)  # tensor([-1.,  2., -1.])
    print(b.grad)  # tensor([ 1., -2.,  1.])

矩阵求逆
~~~~~~~~

**函数**: ``linalg.inv(A)``

**描述**: 计算非奇异方阵的逆矩阵 ``A_inv``，满足 ``A @ A_inv == A_inv @ A == I``。
输入形状必须为 ``(..., n, n)``，前导维度视为批量维，逐矩阵求逆。

**参数**:

- ``A``: 形状为 ``(..., n, n)`` 的方阵或批量方阵。

**返回值**: 与 ``A`` 形状相同的逆矩阵。

**异常**:

- ``ValueError``: 输入维度小于 2，或最后两维不相等。
- ``RuntimeError``: 矩阵奇异（行列式为 0）或数值上不可逆。

**说明**:

- 矩阵奇异时 ``inv`` 会报错；若需要稳健处理秩亏、超定或欠定问题，请改用
  ``linalg.pinv`` 或 ``linalg.lstsq``。
- 病态矩阵（条件数很大）会放大数值误差。可先用 ``linalg.cond`` 检查条件数，
  必要时使用双精度或正则化方法。
- 求解 ``A @ X == B`` 时优先使用 ``linalg.solve``，它比显式计算逆矩阵更稳定、更快。
- 可微：``d(A_inv) = -A_inv @ dA @ A_inv``；反向传播中
  ``grad_A = -A_inv^H @ grad_A_inv @ A_inv^H``。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.tensor([[2.0, 1.0], [1.0, 3.0]])
    A_inv = linalg.inv(A)
    print(A_inv)  # tensor([[ 0.6000, -0.2000],
                  #        [-0.2000,  0.4000]])
    print(adnn.allclose(A @ A_inv, adnn.eye(2), rtol=1e-5, atol=1e-5))  # True

    # 对角矩阵的逆: 对角线元素取倒数
    D = adnn.diag(adnn.tensor([2.0, 4.0, 0.5]))
    print(linalg.inv(D))  # 对角线为 [0.5000, 0.2500, 2.0000]

    # 批量求逆: (2, 2, 2) -> (2, 2, 2)
    A_batch = adnn.tensor([[[2.0, 1.0], [1.0, 3.0]],
                           [[4.0, 0.0], [0.0, 2.0]]])
    A_batch_inv = linalg.inv(A_batch)
    print(A_batch_inv.shape)  # (2, 2, 2)
    print(adnn.allclose((A_batch @ A_batch_inv)[0], adnn.eye(2),
                        rtol=1e-5, atol=1e-5))  # True

    # 自动微分
    A = adnn.tensor([[2.0, 1.0], [1.0, 3.0]], requires_grad=True)
    loss = linalg.inv(A)[0, 0]
    loss.backward()
    print(A.grad.shape)  # (2, 2)

Moore-Penrose 伪逆
~~~~~~~~~~~~~~~~~~

**函数**: ``linalg.pinv(A, atol=None, rtol=None, hermitian=False, out=None)``

**描述**: 计算矩阵的 Moore-Penrose 伪逆 ``A_pinv``。伪逆对任意 ``(..., m, n)`` 矩阵都有
定义，包括非方阵、奇异矩阵和秩亏矩阵，并满足四个条件::

    A @ A_pinv @ A == A
    A_pinv @ A @ A_pinv == A_pinv
    (A @ A_pinv)^H == A @ A_pinv
    (A_pinv @ A)^H == A_pinv @ A

默认通过 SVD 计算: ``A = U @ diag(S) @ Vh``，则 ``A_pinv = Vh^H @ diag(1/S) @ U^H``。
``hermitian=True`` 时假定输入为实对称或复 Hermitian 矩阵，改用 ``eigh`` 特征分解，
速度更快，但要求输入确实满足对称性。

**参数**:

- ``A``: 形状为 ``(..., m, n)`` 的输入张量。
- ``atol``: 绝对阈值，默认 ``0``。
- ``rtol``: 相对阈值，默认 ``max(m, n) * eps``，其中 ``eps`` 是输入 dtype 的机器精度。
- ``hermitian``: 输入是否为 Hermitian 矩阵，默认 ``False``。
- ``out``: 可选的输出张量。

**返回值**: 形状为 ``(..., n, m)`` 的伪逆。

**阈值规则**: 奇异值（``hermitian=True`` 时为特征值绝对值）满足
``sigma <= atol + rtol * sigma_max`` 时被视为零，其倒数置为 0。该规则决定了数值秩。

**说明**:

- 对满秩方阵，``pinv(A)`` 与 ``inv(A)`` 数值一致，但计算成本更高。
- 对超定矩阵 ``m > n``，``pinv(A) @ A == I_n``，伪逆给出最小二乘解。
- 对欠定矩阵 ``m < n``，``A @ pinv(A) == I_m``，伪逆给出最小范数解。
- 对秩亏矩阵，``A @ pinv(A) @ A == A`` 仍成立，可用于求解不相容方程组。
- 伪逆通过 SVD/eigh 实现，支持自动微分；大矩阵的 SVD 开销较高。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    # 满秩方阵: 伪逆等于逆
    A = adnn.tensor([[1.0, 2.0], [3.0, 4.0]])
    print(adnn.allclose(linalg.pinv(A), linalg.inv(A), rtol=1e-5, atol=1e-5))  # True

    # 超定矩阵 m > n: A_pinv @ A == I_n
    A_tall = adnn.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # (3, 2)
    A_tall_pinv = linalg.pinv(A_tall)                            # (2, 3)
    print(A_tall_pinv.shape)  # (2, 3)
    print(A_tall_pinv @ A_tall)  # 近似单位矩阵 (2, 2)

    # 欠定矩阵 m < n: A @ A_pinv == I_m
    A_wide = adnn.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])  # (2, 3)
    A_wide_pinv = linalg.pinv(A_wide)                         # (3, 2)
    print(A_wide_pinv.shape)  # (3, 2)
    print(A_wide @ A_wide_pinv)  # 近似单位矩阵 (2, 2)

    # 秩亏矩阵: 伪逆仍然存在，且 A @ A_pinv @ A == A
    R = adnn.tensor([[1.0, 2.0], [2.0, 4.0]])  # rank == 1
    R_pinv = linalg.pinv(R)
    print(R_pinv)  # tensor([[0.0400, 0.0800],
                   #        [0.0800, 0.1600]])
    print(adnn.allclose(R @ R_pinv @ R, R))  # True

    # 阈值: 小于 atol 的奇异值被当作零
    D = adnn.tensor([[1.0, 0.0], [0.0, 1e-5]])
    print(linalg.pinv(D))                # 第二个对角元约为 1e5
    print(linalg.pinv(D, atol=1e-3))     # 第二个对角元被置为 0

    # Hermitian 输入使用 eigh 路径
    H = adnn.tensor([[2.0, 1.0], [1.0, 2.0]])
    print(linalg.pinv(H, hermitian=True))

    # 批量输入与自动微分
    A_batch = adnn.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    print(linalg.pinv(A_batch).shape)  # (1, 2, 3)

    A = adnn.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    linalg.pinv(A).sum().backward()
    print(A.grad.shape)  # (2, 2)

矩阵行列式
~~~~~~~~~~

**函数**: ``linalg.det(A)``

**描述**: 计算方阵的行列式。行列式是线性变换对体积的带符号缩放因子：``|det(A)|`` 表示
单位体积经 ``A`` 变换后的体积倍数，符号表示是否翻转方向。``det(A) == 0`` 当且仅当
``A`` 奇异。输入形状必须为 ``(..., n, n)``，前导维度视为批量维。

**参数**:

- ``A``: 形状为 ``(..., n, n)`` 的方阵或批量方阵。

**返回值**: 形状为 ``(...)`` 的行列式张量；单个矩阵时返回 0 维张量。

**异常**:

- ``ValueError``: 输入维度小于 2，或最后两维不相等。

**说明**:

- 常用性质: ``det(I) == 1``、``det(A @ B) == det(A) * det(B)``、
  ``det(inv(A)) == 1 / det(A)``。
- 对奇异矩阵，行列式为 0；此时 ``inv(A)`` 会报错，但 ``det`` 仍可正常计算。
- 可微：``d(det(A)) = det(A) * tr(inv(A) @ dA)``，等价地 ``grad_A = det(A) * inv(A)^T``
  （实矩阵）。奇异点处实现会回退到伪逆，以保证梯度有限。
- 行列式可能随矩阵规模快速上溢或下溢；数值敏感场景建议改用奇异值或特征值分析。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.tensor([[1.0, 2.0], [3.0, 4.0]])
    print(linalg.det(A))        # tensor(-2.)
    print(linalg.det(A).shape)  # ()

    print(linalg.det(adnn.eye(3)))  # tensor(1.)

    # 批量: (10, 3, 3) -> (10,)
    A_batch = adnn.randn(10, 3, 3)
    print(linalg.det(A_batch).shape)  # (10,)

    # 乘法性质与逆矩阵关系
    B = adnn.tensor([[2.0, 0.0], [0.0, 3.0]])
    print(linalg.det(A @ B))              # tensor(-12.)
    print(linalg.det(A) * linalg.det(B))  # tensor(-12.)

    print(linalg.det(linalg.inv(adnn.tensor([[2.0, 1.0], [1.0, 3.0]]))))  # tensor(0.2000)

    # 自动微分: 对 A = [[2, 1], [1, 3]]，grad = det(A) * inv(A)^T
    A = adnn.tensor([[2.0, 1.0], [1.0, 3.0]], requires_grad=True)
    d = linalg.det(A)
    d.backward()
    print(d)       # tensor(5.)
    print(A.grad)  # tensor([[ 3., -1.],
                   #        [-1.,  2.]])

反对称部分
~~~~~~~~~~

**函数**: ``linalg.skew(A)``

**描述**: 返回方阵的反对称部分 ``(A - A.T) / 2``。

**参数**:

- ``A``: 形状为 ``(..., n, n)`` 的方阵。

**返回值**: 与 ``A`` 形状相同的反对称矩阵。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3)
    S = linalg.skew(A)
    print(adnn.allclose(S + S.T, adnn.zeros(3, 3), rtol=1e-6, atol=1e-6))  # True

条件数
~~~~~~

**函数**: ``linalg.cond(A, p=None, *, out=None)``

**描述**: 计算方阵相对于某种矩阵范数的条件数。奇异矩阵返回 ``inf``，支持批量输入。

**参数**:

- ``A``: 形状为 ``(..., n, n)`` 的方阵或批量方阵。
- ``p``: 计算条件数所用的矩阵范数：

  - ``None`` 或 ``2``：2-范数（最大奇异值与最小奇异值之比）
  - ``'fro'``：Frobenius 范数
  - ``'nuc'``：核范数
  - ``inf``、``-inf``、``1``、``-1``：诱导矩阵范数
  - ``-2``：基于最小奇异值的范数

- ``out``: 可选的输出张量。

**返回值**: 形状为 ``(...)`` 的条件数。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3)
    print(linalg.cond(A))       # 2-范数条件数
    print(linalg.cond(A, p=1))  # 1-范数条件数

    A_batch = adnn.randn(5, 3, 3)
    print(linalg.cond(A_batch, p='fro').shape)  # (5,)

矩阵分解
--------

奇异值分解 (SVD)
~~~~~~~~~~~~~~~~

**函数**: ``linalg.svd(A, full_matrices=True, driver=None, out=None)``

**描述**: 计算奇异值分解 ``A = U @ diag(S) @ Vh``。

**参数**:

- ``A``: 形状为 ``(..., m, n)`` 的输入张量。
- ``full_matrices``: 为 ``True``（默认）时 ``U`` 为 ``(..., m, m)``、``Vh`` 为 ``(..., n, n)``；
  为 ``False`` 时 ``U`` 为 ``(..., m, k)``、``Vh`` 为 ``(..., k, n)``，其中 ``k = min(m, n)``。
- ``driver``: 预留参数，当前被忽略。
- ``out``: 可选输出元组 ``(U, S, Vh)``。

**返回值**: 元组 ``(U, S, Vh)``，其中 ``S`` 按降序排列。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(4, 3)
    U, S, Vh = linalg.svd(A, full_matrices=False)
    print(U.shape, S.shape, Vh.shape)  # (4, 3) (3,) (3, 3)
    print(adnn.allclose(U @ adnn.diag(S) @ Vh, A, rtol=1e-4, atol=1e-4))  # True

    U_full, S_full, Vh_full = linalg.svd(A)
    print(U_full.shape, Vh_full.shape)  # (4, 4) (3, 3)

奇异值
~~~~~~

**函数**: ``linalg.svdvals(A)``

**描述**: 仅计算矩阵或批量矩阵的奇异值。

**参数**:

- ``A``: 形状为 ``(..., m, n)`` 的输入张量。

**返回值**: 形状为 ``(..., k)`` 的奇异值，其中 ``k = min(m, n)``。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(4, 3)
    S = linalg.svdvals(A)
    print(S.shape)  # (3,)

    A_batch = adnn.randn(2, 4, 3)
    print(linalg.svdvals(A_batch).shape)  # (2, 3)

特征值分解
~~~~~~~~~~

**函数**: ``linalg.eig(A, *, out=None)``

**描述**: 计算方阵的特征值与右特征向量。即使输入为实数矩阵，特征值也可能是复数。

**参数**:

- ``A``: 形状为 ``(..., n, n)`` 的方阵或批量方阵。
- ``out``: 可选输出元组 ``(w, V)``。

**返回值**: 元组 ``(w, V)``，其中 ``w`` 形状为 ``(..., n)``，``V`` 的每一列是一个特征向量，
满足 ``A @ V = V @ diag(w)``。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    # 对称矩阵具有实特征值和正交特征向量
    A = adnn.randn(3, 3)
    A = A + A.T
    w, V = linalg.eig(A)
    print(w.shape, V.shape)  # (3,) (3, 3)
    print(adnn.allclose(A @ V, V @ adnn.diag(w), rtol=1e-4, atol=1e-4))  # True

Hermitian 特征值分解
~~~~~~~~~~~~~~~~~~~~

**函数**: ``linalg.eigh(A, *, UPLO='L', out=None)``

**描述**: 计算实对称或复 Hermitian 矩阵的特征值与特征向量。特征值为实数且按升序排列。

**参数**:

- ``A``: 形状为 ``(..., n, n)`` 的 Hermitian 矩阵或批量矩阵。
- ``UPLO``: ``'L'``（默认）读取下三角部分；``'U'`` 读取上三角部分。
- ``out``: 可选输出元组 ``(w, V)``。

**返回值**: 元组 ``(w, V)``，其中 ``w`` 为实数且升序，``V`` 的列是标准正交特征向量，
满足 ``A @ V = V @ diag(w)``。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3)
    A = A + A.T
    w, V = linalg.eigh(A)
    print(w.shape, V.shape)  # (3,) (3, 3)
    print(adnn.allclose(A @ V, V @ adnn.diag(w), rtol=1e-4, atol=1e-4))  # True

QR 分解
~~~~~~~

**函数**: ``linalg.qr(A, mode='reduced', *, out=None)``

**描述**: 计算 QR 分解 ``A = Q @ R``。

**参数**:

- ``A``: 形状为 ``(..., m, n)`` 的输入张量。
- ``mode``: 可为 ``'reduced'``（默认）、``'complete'`` 或 ``'r'``。

  - ``'reduced'``：``Q`` 为 ``(..., m, k)``，``R`` 为 ``(..., k, n)``，``k = min(m, n)``。
  - ``'complete'``：``Q`` 为 ``(..., m, m)``，``R`` 为 ``(..., m, n)``。
  - ``'r'``：只有 ``R`` 有意义，``Q`` 为空张量。

- ``out``: 可选输出元组 ``(Q, R)``。

**返回值**: 元组 ``(Q, R)``。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(4, 3)
    Q, R = linalg.qr(A)
    print(Q.shape, R.shape)  # (4, 3) (3, 3)
    print(adnn.allclose(Q @ R, A, rtol=1e-4, atol=1e-4))  # True

    Q_c, R_c = linalg.qr(A, mode='complete')
    print(Q_c.shape, R_c.shape)  # (4, 4) (4, 3)

LU 分解
~~~~~~~

**函数**: ``linalg.lu(A, *, pivot=True, out=None)``

**描述**: 计算带部分主元的 LU 分解 ``A = P @ L @ U``（``pivot=True``）。采用与
``torch.linalg.lu`` 一致的 reduced 形式。

**参数**:

- ``A``: 形状为 ``(..., m, n)`` 的输入张量。
- ``pivot``: 是否进行行交换，默认 ``True``。``pivot=False`` 时 ``P`` 为空，且 ``A = L @ U``。
- ``out``: 可选输出元组 ``(P, L, U)``。

**返回值**: 元组 ``(P, L, U)``，其中 ``P`` 形状为 ``(..., m, m)``，``L`` 形状为
``(..., m, k)``，``U`` 形状为 ``(..., k, n)``，``k = min(m, n)``。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(4, 4)
    P, L, U = linalg.lu(A)
    print(P.shape, L.shape, U.shape)  # (4, 4) (4, 4) (4, 4)
    print(adnn.allclose(P @ L @ U, A, rtol=1e-4, atol=1e-4))  # True

    # 支持矩形矩阵
    P, L, U = linalg.lu(adnn.randn(3, 5))
    print(P.shape, L.shape, U.shape)  # (3, 3) (3, 3) (3, 5)

Cholesky 分解
~~~~~~~~~~~~~

**函数**: ``linalg.cholesky(input, upper=False, *, out=None)``

**描述**: 计算实对称或复 Hermitian 正定矩阵的 Cholesky 分解。

**参数**:

- ``input``: 形状为 ``(..., n, n)`` 的正定矩阵或批量矩阵。
- ``upper``: 为 ``False``（默认）时返回下三角因子 ``L``，满足 ``A = L @ L.T``；为 ``True`` 时
  返回上三角因子 ``U``，满足 ``A = U.T @ U``。
- ``out``: 可选的输出张量。

**返回值**: 形状为 ``(..., n, n)`` 的三角因子。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3)
    A = A @ A.T  # 对称正定矩阵
    L = linalg.cholesky(A)
    print(L.shape)  # (3, 3)
    print(adnn.allclose(L @ L.T, A, rtol=1e-4, atol=1e-4))  # True

    U = linalg.cholesky(A, upper=True)
    print(adnn.allclose(U.T @ U, A, rtol=1e-4, atol=1e-4))  # True

    # 批量输入
    A_batch = adnn.randn(4, 3, 3)
    A_batch = A_batch @ A_batch.transpose(1, 2)
    print(linalg.cholesky(A_batch).shape)  # (4, 3, 3)

范数
----

通用范数
~~~~~~~~

**函数**: ``linalg.norm(A, ord=None, dim=None, keepdim=False, out=None, dtype=None)``

**描述**: 计算向量范数、矩阵范数或多轴范数。

**参数**:

- ``A``: 输入张量。
- ``ord``: 范数阶数。

  - 向量范数：``None`` 或 ``2``（欧几里得）、``0``、``1``、``-1``、``-2``、``inf``、``-inf``
    以及其他正数 ``p``。
  - 矩阵范数：``None`` 或 ``'fro'``（Frobenius）、``'nuc'``（核范数）、``1``、``-1``、``2``、
    ``-2``、``inf``、``-inf``。

- ``dim``: 归约维度，可以是 ``int``、长度为 1 或 2 的 tuple/list；``None`` 表示对所有元素归约。
- ``keepdim``: 是否保留被归约的维度，默认 ``False``。
- ``out``: 可选的输出张量。
- ``dtype``: 可选的输出数据类型。

**返回值**: 范数，形状取决于 ``dim`` 与 ``keepdim``。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    v = adnn.randn(5)
    print(linalg.norm(v))                          # L2 范数
    print(linalg.norm(v, ord=1))                   # L1 范数
    print(linalg.norm(v, ord=float('inf')))        # 无穷范数

    A = adnn.randn(3, 4)
    print(linalg.norm(A, ord='fro'))               # Frobenius 范数
    print(linalg.norm(A, ord='nuc'))               # 核范数
    print(linalg.norm(A, ord=2))                   # 谱范数
    print(linalg.norm(A, dim=1).shape)             # (3,)

    # 批量多轴范数
    A_batch = adnn.randn(2, 3, 4)
    print(linalg.norm(A_batch, ord='fro', dim=(-2, -1)).shape)   # (2,)
    print(linalg.norm(A_batch, dim=(-2, -1), keepdim=True).shape)  # (2, 1, 1)

向量范数
~~~~~~~~

**函数**: ``linalg.vector_norm(x, p=None, dim=None, keepdim=False, out=None, dtype=None)``

**描述**: 仅计算向量范数。与 ``norm`` 不同，不接受 ``'fro'`` 和 ``'nuc'`` 阶数。

**参数**:

- ``x``: 输入张量。
- ``p``: 范数阶数：``None`` 或 ``2``（默认）、``0``、``1``、``2``、``-1``、``-2``、``inf``、
  ``-inf``。
- ``dim``: 归约维度，``int`` 或 ``None``。
- ``keepdim``、``out``、``dtype``: 与 ``norm`` 相同。

**返回值**: 向量范数。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    v = adnn.randn(5)
    print(linalg.vector_norm(v))          # L2 范数
    print(linalg.vector_norm(v, p=1))     # L1 范数

    A = adnn.randn(3, 4)
    print(linalg.vector_norm(A, p=2, dim=1).shape)  # (3,)

矩阵范数
~~~~~~~~

**函数**: ``linalg.matrix_norm(A, p=None, dim=None, keepdim=False, out=None, dtype=None)``

**描述**: 在两个维度上计算矩阵范数。

**参数**:

- ``A``: 输入张量。
- ``p``: ``None`` 或 ``'fro'``（默认）、``'nuc'``、``1``、``-1``、``2``、``-2``、``inf``、
  ``-inf``。
- ``dim``: 长度为 2 的 tuple；``None`` 表示使用最后两维。
- ``keepdim``、``out``、``dtype``: 与 ``norm`` 相同。

**返回值**: 矩阵范数。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 4)
    print(linalg.matrix_norm(A))            # Frobenius 范数
    print(linalg.matrix_norm(A, p='nuc'))   # 核范数
    print(linalg.matrix_norm(A, p=2))       # 谱范数

    A_batch = adnn.randn(2, 3, 4)
    print(linalg.matrix_norm(A_batch, p='fro', dim=(1, 2)).shape)  # (2,)

线性方程组
----------

求解线性方程组
~~~~~~~~~~~~~~

**函数**: ``linalg.solve(A, B, *, left=True, out=None)``

**描述**: 求解 ``A @ X = B``（``left=True``，默认）或 ``X @ A = B``（``left=False``）。
``B`` 可以是向量、批量向量或矩阵（批量矩阵）。

**参数**:

- ``A``: 形状为 ``(..., n, n)`` 的方阵或批量方阵。
- ``B``: 右端项。``left=True`` 时接受 ``(n,)``、``(*, n)`` 或 ``(*, n, k)``；
  ``left=False`` 时接受 ``(n,)``、``(*, n)`` 或 ``(*, m, n)``。
- ``left``: 求解方向，默认 ``True``。
- ``out``: 可选的输出张量。

**返回值**: 解 ``X``，形状由 ``B`` 决定。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3)
    b = adnn.randn(3)
    x = linalg.solve(A, b)
    print(x.shape)  # (3,)
    print(adnn.allclose(A @ x, b, rtol=1e-4, atol=1e-4))  # True

    # 矩阵右端项
    B = adnn.randn(3, 2)
    X = linalg.solve(A, B)
    print(X.shape)  # (3, 2)

    # 批量
    A_batch = adnn.randn(10, 3, 3)
    b_batch = adnn.randn(10, 3)
    print(linalg.solve(A_batch, b_batch).shape)  # (10, 3)

三角方程组求解
~~~~~~~~~~~~~~

**函数**: ``linalg.solve_triangular(A, B, *, upper=False, unit_diagonal=False)``

**描述**: 求解三角方程组 ``A @ X = B``。``B`` 为形状 ``(..., n, p)`` 的矩阵或批量矩阵。

**参数**:

- ``A``: 形状为 ``(..., n, n)`` 的三角矩阵或批量矩阵。
- ``B``: 形状为 ``(..., n, p)`` 的右端项。
- ``upper``: ``A`` 是否为上三角矩阵，默认 ``False``。
- ``unit_diagonal``: 为 ``True`` 时把 ``A`` 的对角线视为 1。

**返回值**: 与 ``B`` 形状相同的解。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    L = adnn.tensor([[2.0, 0.0, 0.0],
                   [1.0, 3.0, 0.0],
                   [4.0, 5.0, 6.0]])
    B = adnn.randn(3, 2)

    X = linalg.solve_triangular(L, B)
    print(X.shape)  # (3, 2)
    print(adnn.allclose(L @ X, B, rtol=1e-5, atol=1e-5))  # True

    U = L.T
    X = linalg.solve_triangular(U, B, upper=True)
    print(adnn.allclose(U @ X, B, rtol=1e-5, atol=1e-5))  # True

最小二乘
~~~~~~~~

**函数**: ``linalg.lstsq(A, B, *, rcond=None, out=None)``

**描述**: 求解最小二乘问题 ``min_X ||A @ X - B||``。

**参数**:

- ``A``: 形状为 ``(..., m, n)`` 的系数矩阵或批量矩阵。
- ``B``: 右端项。``(m,)`` 表示单个向量，``(*, m)`` 表示批量向量，``(*, m, k)`` 表示矩阵右端项。
- ``rcond``: 奇异值的相对阈值，默认 ``max(m, n) * eps``。
- ``out``: 可选输出元组。

**返回值**: 元组 ``(X, residuals, rank, singular_values)``。

- ``X``: 最小二乘解；向量 ``B`` 时形状为 ``(..., n)``，矩阵 ``B`` 时形状为 ``(..., n, k)``。
- ``residuals``: 按列的残差平方和，形状 ``(*, k)``（向量 ``B`` 为 ``(*, 1)``）。当 ``m <= n``
  或矩阵秩亏时返回空张量 ``(0,)``。
- ``rank``: 数值秩，形状 ``(...)``。
- ``singular_values``: ``A`` 的奇异值（降序），形状 ``(..., min(m, n))``。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    # 超定系统：方程数多于未知数
    A = adnn.randn(5, 3)
    b = adnn.randn(5)
    X, residuals, rank, s = linalg.lstsq(A, b)
    print(X.shape, residuals.shape, rank.shape, s.shape)  # (3,) (1,) () (3,)
    print(rank)

    # 欠定系统：方程数少于未知数
    A = adnn.randn(3, 5)
    b = adnn.randn(3)
    X, residuals, rank, s = linalg.lstsq(A, b)
    print(X.shape)          # (5,)
    print(residuals.shape)  # (0,)  因为 m <= n

相关矩阵辅助函数
----------------

以下便捷函数位于顶层 ``adnn`` 命名空间，常与 ``adnn.linalg`` 搭配使用。

.. code-block:: python

    import adnn

    # 单位矩阵
    I = adnn.eye(3)
    print(I.shape)  # (3, 3)

    # 从向量构造对角矩阵，或提取矩阵对角线
    v = adnn.randn(3)
    print(adnn.diag(v).shape)               # (3, 3)
    print(adnn.diag(adnn.randn(3, 3)).shape)  # (3,)

    # 上三角与下三角部分
    A = adnn.randn(3, 3)
    print(adnn.triu(A).shape)  # (3, 3)
    print(adnn.tril(A).shape)  # (3, 3)

自动微分
--------

线性代数函数可微，可以直接用于计算图中。

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3, requires_grad=True)
    loss = linalg.norm(A @ A.T, ord='fro')
    loss.backward()
    print(A.grad.shape)  # (3, 3)
