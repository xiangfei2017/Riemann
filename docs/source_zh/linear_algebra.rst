线性代数
========

Riemann 通过 ``riemann.linalg`` 模块提供全面的线性代数运算。所有函数都支持带批量维的输入，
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

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 4)
    B = rm.randn(4, 5)
    C = linalg.matmul(A, B)
    print(C.shape)  # (3, 5)

    # 矩阵乘向量
    v = rm.randn(4)
    print(linalg.matmul(A, v).shape)  # (3,)

    # 批量矩阵乘法
    A_batch = rm.randn(10, 3, 4)
    B_batch = rm.randn(10, 4, 5)
    print(linalg.matmul(A_batch, B_batch).shape)  # (10, 3, 5)

叉积
~~~~

**函数**: ``linalg.cross(input, other, *, dim=-1, out=None)``

**描述**: 沿 ``dim`` 计算三维向量的叉积，两个输入会先广播到相同形状。

**参数**:

- ``input``、``other``: 输入张量，``dim`` 维的长度必须为 3。
- ``dim``: 三维向量所在的维度，默认 ``-1``。
- ``out``: 可选的输出张量。

**返回值**: 广播后形状的叉积。

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    a = rm.tensor([1.0, 2.0, 3.0])
    b = rm.tensor([4.0, 5.0, 6.0])
    print(linalg.cross(a, b))  # tensor([-3., 6., -3.])

    # 批量叉积
    a_batch = rm.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b_batch = rm.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
    print(linalg.cross(a_batch, b_batch).shape)  # (2, 3)

矩阵求逆
~~~~~~~~

**函数**: ``linalg.inv(A)``

**描述**: 计算方阵的逆矩阵，支持批量输入。

**参数**:

- ``A``: 形状为 ``(..., n, n)`` 的方阵或批量方阵。

**返回值**: 与 ``A`` 形状相同的逆矩阵。

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    A_inv = linalg.inv(A)
    print(A_inv.shape)  # (3, 3)
    print(rm.allclose(A @ A_inv, rm.eye(3), rtol=1e-4, atol=1e-4))  # True

Moore-Penrose 伪逆
~~~~~~~~~~~~~~~~~~

**函数**: ``linalg.pinv(A, atol=None, rtol=None, hermitian=False, out=None)``

**描述**: 计算 Moore-Penrose 伪逆。默认使用 SVD；``hermitian=True`` 时假定输入为实对称或复
Hermitian 矩阵并使用 ``eigh``。小于 ``atol + rtol * sigma_max`` 的奇异值按零处理。

**参数**:

- ``A``: 形状为 ``(..., m, n)`` 的输入张量。
- ``atol``: 绝对阈值，默认 ``0``。
- ``rtol``: 相对阈值，默认 ``max(m, n) * eps``。
- ``hermitian``: 输入是否为 Hermitian 矩阵，默认 ``False``。
- ``out``: 可选的输出张量。

**返回值**: 形状为 ``(..., n, m)`` 的伪逆。

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 4)
    A_pinv = linalg.pinv(A)
    print(A_pinv.shape)  # (4, 3)
    print(rm.allclose(A @ A_pinv @ A, A, rtol=1e-4, atol=1e-4))  # True

矩阵行列式
~~~~~~~~~~

**函数**: ``linalg.det(A)``

**描述**: 计算方阵的行列式，支持批量输入。

**参数**:

- ``A``: 形状为 ``(..., n, n)`` 的方阵或批量方阵。

**返回值**: 形状为 ``(...)`` 的行列式；单个矩阵时返回标量。

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    print(linalg.det(A).shape)  # ()
    print(linalg.det(rm.eye(3)))  # tensor(1.)

    A_batch = rm.randn(10, 3, 3)
    print(linalg.det(A_batch).shape)  # (10,)

反对称部分
~~~~~~~~~~

**函数**: ``linalg.skew(A)``

**描述**: 返回方阵的反对称部分 ``(A - A.T) / 2``。

**参数**:

- ``A``: 形状为 ``(..., n, n)`` 的方阵。

**返回值**: 与 ``A`` 形状相同的反对称矩阵。

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    S = linalg.skew(A)
    print(rm.allclose(S + S.T, rm.zeros(3, 3), rtol=1e-6, atol=1e-6))  # True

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

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    print(linalg.cond(A))       # 2-范数条件数
    print(linalg.cond(A, p=1))  # 1-范数条件数

    A_batch = rm.randn(5, 3, 3)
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

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(4, 3)
    U, S, Vh = linalg.svd(A, full_matrices=False)
    print(U.shape, S.shape, Vh.shape)  # (4, 3) (3,) (3, 3)
    print(rm.allclose(U @ rm.diag(S) @ Vh, A, rtol=1e-4, atol=1e-4))  # True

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

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(4, 3)
    S = linalg.svdvals(A)
    print(S.shape)  # (3,)

    A_batch = rm.randn(2, 4, 3)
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

    import riemann as rm
    import riemann.linalg as linalg

    # 对称矩阵具有实特征值和正交特征向量
    A = rm.randn(3, 3)
    A = A + A.T
    w, V = linalg.eig(A)
    print(w.shape, V.shape)  # (3,) (3, 3)
    print(rm.allclose(A @ V, V @ rm.diag(w), rtol=1e-4, atol=1e-4))  # True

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

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    A = A + A.T
    w, V = linalg.eigh(A)
    print(w.shape, V.shape)  # (3,) (3, 3)
    print(rm.allclose(A @ V, V @ rm.diag(w), rtol=1e-4, atol=1e-4))  # True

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

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(4, 3)
    Q, R = linalg.qr(A)
    print(Q.shape, R.shape)  # (4, 3) (3, 3)
    print(rm.allclose(Q @ R, A, rtol=1e-4, atol=1e-4))  # True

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

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(4, 4)
    P, L, U = linalg.lu(A)
    print(P.shape, L.shape, U.shape)  # (4, 4) (4, 4) (4, 4)
    print(rm.allclose(P @ L @ U, A, rtol=1e-4, atol=1e-4))  # True

    # 支持矩形矩阵
    P, L, U = linalg.lu(rm.randn(3, 5))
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

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    A = A @ A.T  # 对称正定矩阵
    L = linalg.cholesky(A)
    print(L.shape)  # (3, 3)
    print(rm.allclose(L @ L.T, A, rtol=1e-4, atol=1e-4))  # True

    U = linalg.cholesky(A, upper=True)
    print(rm.allclose(U.T @ U, A, rtol=1e-4, atol=1e-4))  # True

    # 批量输入
    A_batch = rm.randn(4, 3, 3)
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

    import riemann as rm
    import riemann.linalg as linalg

    v = rm.randn(5)
    print(linalg.norm(v))                          # L2 范数
    print(linalg.norm(v, ord=1))                   # L1 范数
    print(linalg.norm(v, ord=float('inf')))        # 无穷范数

    A = rm.randn(3, 4)
    print(linalg.norm(A, ord='fro'))               # Frobenius 范数
    print(linalg.norm(A, ord='nuc'))               # 核范数
    print(linalg.norm(A, ord=2))                   # 谱范数
    print(linalg.norm(A, dim=1).shape)             # (3,)

    # 批量多轴范数
    A_batch = rm.randn(2, 3, 4)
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

    import riemann as rm
    import riemann.linalg as linalg

    v = rm.randn(5)
    print(linalg.vector_norm(v))          # L2 范数
    print(linalg.vector_norm(v, p=1))     # L1 范数

    A = rm.randn(3, 4)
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

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 4)
    print(linalg.matrix_norm(A))            # Frobenius 范数
    print(linalg.matrix_norm(A, p='nuc'))   # 核范数
    print(linalg.matrix_norm(A, p=2))       # 谱范数

    A_batch = rm.randn(2, 3, 4)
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

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    b = rm.randn(3)
    x = linalg.solve(A, b)
    print(x.shape)  # (3,)
    print(rm.allclose(A @ x, b, rtol=1e-4, atol=1e-4))  # True

    # 矩阵右端项
    B = rm.randn(3, 2)
    X = linalg.solve(A, B)
    print(X.shape)  # (3, 2)

    # 批量
    A_batch = rm.randn(10, 3, 3)
    b_batch = rm.randn(10, 3)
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

    import riemann as rm
    import riemann.linalg as linalg

    L = rm.tensor([[2.0, 0.0, 0.0],
                   [1.0, 3.0, 0.0],
                   [4.0, 5.0, 6.0]])
    B = rm.randn(3, 2)

    X = linalg.solve_triangular(L, B)
    print(X.shape)  # (3, 2)
    print(rm.allclose(L @ X, B, rtol=1e-5, atol=1e-5))  # True

    U = L.T
    X = linalg.solve_triangular(U, B, upper=True)
    print(rm.allclose(U @ X, B, rtol=1e-5, atol=1e-5))  # True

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

    import riemann as rm
    import riemann.linalg as linalg

    # 超定系统：方程数多于未知数
    A = rm.randn(5, 3)
    b = rm.randn(5)
    X, residuals, rank, s = linalg.lstsq(A, b)
    print(X.shape, residuals.shape, rank.shape, s.shape)  # (3,) (1,) () (3,)
    print(rank)

    # 欠定系统：方程数少于未知数
    A = rm.randn(3, 5)
    b = rm.randn(3)
    X, residuals, rank, s = linalg.lstsq(A, b)
    print(X.shape)          # (5,)
    print(residuals.shape)  # (0,)  因为 m <= n

相关矩阵辅助函数
----------------

以下便捷函数位于顶层 ``riemann`` 命名空间，常与 ``riemann.linalg`` 搭配使用。

.. code-block:: python

    import riemann as rm

    # 单位矩阵
    I = rm.eye(3)
    print(I.shape)  # (3, 3)

    # 从向量构造对角矩阵，或提取矩阵对角线
    v = rm.randn(3)
    print(rm.diag(v).shape)               # (3, 3)
    print(rm.diag(rm.randn(3, 3)).shape)  # (3,)

    # 上三角与下三角部分
    A = rm.randn(3, 3)
    print(rm.triu(A).shape)  # (3, 3)
    print(rm.tril(A).shape)  # (3, 3)

自动微分
--------

线性代数函数可微，可以直接用于计算图中。

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3, requires_grad=True)
    loss = linalg.norm(A @ A.T, ord='fro')
    loss.backward()
    print(A.grad.shape)  # (3, 3)
