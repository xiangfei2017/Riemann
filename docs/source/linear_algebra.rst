Linear Algebra
==============

Riemann provides comprehensive linear algebra operations through the ``riemann.linalg`` module.
All functions accept tensors with optional leading batch dimensions and participate in automatic
differentiation unless stated otherwise.

The public functions are grouped as follows:

- Matrix operations: ``matmul``, ``cross``, ``inv``, ``pinv``, ``det``, ``skew``, ``cond``
- Decompositions: ``svd``, ``svdvals``, ``eig``, ``eigh``, ``qr``, ``lu``, ``cholesky``
- Norms: ``norm``, ``vector_norm``, ``matrix_norm``
- Linear systems: ``solve``, ``solve_triangular``, ``lstsq``

Matrix Operations
-----------------

Matrix Multiplication
~~~~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.matmul(A, B, *, out=None)``

**Description**: Computes matrix multiplication. 1D inputs are treated as vectors, 2D inputs as
matrices, and higher-dimensional inputs as batches of matrices with broadcasting.

**Parameters**:

- ``A``, ``B``: Input tensors.
- ``out``: Optional output tensor.

**Returns**: The product tensor. When both inputs are 1D the result is a scalar.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 4)
    B = rm.randn(4, 5)
    C = linalg.matmul(A, B)
    print(C.shape)  # (3, 5)

    # Matrix-vector product
    v = rm.randn(4)
    print(linalg.matmul(A, v).shape)  # (3,)

    # Batched matrix multiplication
    A_batch = rm.randn(10, 3, 4)
    B_batch = rm.randn(10, 4, 5)
    print(linalg.matmul(A_batch, B_batch).shape)  # (10, 3, 5)

Cross Product
~~~~~~~~~~~~~

**Function**: ``linalg.cross(input, other, *, dim=-1, out=None)``

**Description**: Computes the cross product of 3-dimensional vectors along ``dim``.
The two inputs are broadcast to a common shape.

**Parameters**:

- ``input``, ``other``: Input tensors whose size along ``dim`` must be 3.
- ``dim``: Dimension containing the 3D vectors, default ``-1``.
- ``out``: Optional output tensor.

**Returns**: Cross product with the broadcast shape.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    a = rm.tensor([1.0, 2.0, 3.0])
    b = rm.tensor([4.0, 5.0, 6.0])
    print(linalg.cross(a, b))  # tensor([-3., 6., -3.])

    # Batched cross product
    a_batch = rm.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b_batch = rm.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
    print(linalg.cross(a_batch, b_batch).shape)  # (2, 3)

Matrix Inverse
~~~~~~~~~~~~~~

**Function**: ``linalg.inv(A)``

**Description**: Computes the inverse of square matrices. Batched inputs are supported.

**Parameters**:

- ``A``: Square matrix (or batch of square matrices) with shape ``(..., n, n)``.

**Returns**: The inverse with the same shape as ``A``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    A_inv = linalg.inv(A)
    print(A_inv.shape)  # (3, 3)
    print(rm.allclose(A @ A_inv, rm.eye(3), rtol=1e-4, atol=1e-4))  # True

Moore-Penrose Pseudoinverse
~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.pinv(A, atol=None, rtol=None, hermitian=False, out=None)``

**Description**: Computes the Moore-Penrose pseudoinverse. By default it uses the SVD;
``hermitian=True`` assumes a real symmetric or complex Hermitian input and uses ``eigh``.
Singular values below ``atol + rtol * sigma_max`` are treated as zero.

**Parameters**:

- ``A``: Input tensor with shape ``(..., m, n)``.
- ``atol``: Absolute threshold, default ``0``.
- ``rtol``: Relative threshold, default ``max(m, n) * eps``.
- ``hermitian``: Whether the input is Hermitian, default ``False``.
- ``out``: Optional output tensor.

**Returns**: Pseudoinverse with shape ``(..., n, m)``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 4)
    A_pinv = linalg.pinv(A)
    print(A_pinv.shape)  # (4, 3)
    print(rm.allclose(A @ A_pinv @ A, A, rtol=1e-4, atol=1e-4))  # True

Matrix Determinant
~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.det(A)``

**Description**: Computes the determinant of square matrices. Batched inputs are supported.

**Parameters**:

- ``A``: Square matrix (or batch of square matrices) with shape ``(..., n, n)``.

**Returns**: Determinant with shape ``(...)``; a scalar for a single matrix.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    print(linalg.det(A).shape)  # ()
    print(linalg.det(rm.eye(3)))  # tensor(1.)

    A_batch = rm.randn(10, 3, 3)
    print(linalg.det(A_batch).shape)  # (10,)

Skew-Symmetric Part
~~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.skew(A)``

**Description**: Returns the skew-symmetric part of a square matrix, ``(A - A.T) / 2``.

**Parameters**:

- ``A``: Square matrix with shape ``(..., n, n)``.

**Returns**: Skew-symmetric matrix with the same shape as ``A``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    S = linalg.skew(A)
    print(rm.allclose(S + S.T, rm.zeros(3, 3), rtol=1e-6, atol=1e-6))  # True

Condition Number
~~~~~~~~~~~~~~~~

**Function**: ``linalg.cond(A, p=None, *, out=None)``

**Description**: Computes the condition number of square matrices with respect to a matrix norm.
Singular matrices produce ``inf``. Batched inputs are supported.

**Parameters**:

- ``A``: Square matrix (or batch of square matrices) with shape ``(..., n, n)``.
- ``p``: Matrix norm used for the condition number:

  - ``None`` or ``2``: 2-norm (ratio of largest to smallest singular value)
  - ``'fro'``: Frobenius norm
  - ``'nuc'``: nuclear norm
  - ``inf``, ``-inf``, ``1``, ``-1``: induced matrix norms
  - ``-2``: smallest singular value based norm

- ``out``: Optional output tensor.

**Returns**: Condition number with shape ``(...)``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    print(linalg.cond(A))       # 2-norm condition number
    print(linalg.cond(A, p=1))  # 1-norm condition number

    A_batch = rm.randn(5, 3, 3)
    print(linalg.cond(A_batch, p='fro').shape)  # (5,)

Decompositions
--------------

Singular Value Decomposition (SVD)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.svd(A, full_matrices=True, driver=None, out=None)``

**Description**: Computes the singular value decomposition ``A = U @ diag(S) @ Vh``.

**Parameters**:

- ``A``: Input tensor with shape ``(..., m, n)``.
- ``full_matrices``: If ``True`` (default), ``U`` is ``(..., m, m)`` and ``Vh`` is ``(..., n, n)``.
  If ``False``, ``U`` is ``(..., m, k)`` and ``Vh`` is ``(..., k, n)`` with ``k = min(m, n)``.
- ``driver``: Reserved; currently ignored.
- ``out``: Optional tuple of output tensors ``(U, S, Vh)``.

**Returns**: Tuple ``(U, S, Vh)``, where ``S`` is sorted in descending order.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(4, 3)
    U, S, Vh = linalg.svd(A, full_matrices=False)
    print(U.shape, S.shape, Vh.shape)  # (4, 3) (3,) (3, 3)
    print(rm.allclose(U @ rm.diag(S) @ Vh, A, rtol=1e-4, atol=1e-4))  # True

    U_full, S_full, Vh_full = linalg.svd(A)
    print(U_full.shape, Vh_full.shape)  # (4, 4) (3, 3)

Singular Values
~~~~~~~~~~~~~~~

**Function**: ``linalg.svdvals(A)``

**Description**: Computes only the singular values of a matrix or a batch of matrices.

**Parameters**:

- ``A``: Input tensor with shape ``(..., m, n)``.

**Returns**: Singular values with shape ``(..., k)``, where ``k = min(m, n)``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(4, 3)
    S = linalg.svdvals(A)
    print(S.shape)  # (3,)

    A_batch = rm.randn(2, 4, 3)
    print(linalg.svdvals(A_batch).shape)  # (2, 3)

Eigenvalue Decomposition
~~~~~~~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.eig(A, *, out=None)``

**Description**: Computes eigenvalues and right eigenvectors of square matrices.
Eigenvalues may be complex even for real inputs.

**Parameters**:

- ``A``: Square matrix (or batch) with shape ``(..., n, n)``.
- ``out``: Optional tuple of output tensors ``(w, V)``.

**Returns**: Tuple ``(w, V)``, where ``w`` has shape ``(..., n)`` and each column of ``V`` is an
eigenvector satisfying ``A @ V = V @ diag(w)``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    # A symmetric matrix has real eigenvalues and orthonormal eigenvectors
    A = rm.randn(3, 3)
    A = A + A.T
    w, V = linalg.eig(A)
    print(w.shape, V.shape)  # (3,) (3, 3)
    print(rm.allclose(A @ V, V @ rm.diag(w), rtol=1e-4, atol=1e-4))  # True

Hermitian Eigenvalue Decomposition
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.eigh(A, *, UPLO='L', out=None)``

**Description**: Computes eigenvalues and eigenvectors of real symmetric or complex Hermitian
matrices. Eigenvalues are real and returned in ascending order.

**Parameters**:

- ``A``: Hermitian matrix (or batch) with shape ``(..., n, n)``.
- ``UPLO``: ``'L'`` (default) reads the lower triangle; ``'U'`` reads the upper triangle.
- ``out``: Optional tuple of output tensors ``(w, V)``.

**Returns**: Tuple ``(w, V)``, where ``w`` is real and ascending, and the columns of ``V`` are
orthonormal eigenvectors satisfying ``A @ V = V @ diag(w)``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    A = A + A.T
    w, V = linalg.eigh(A)
    print(w.shape, V.shape)  # (3,) (3, 3)
    print(rm.allclose(A @ V, V @ rm.diag(w), rtol=1e-4, atol=1e-4))  # True

QR Decomposition
~~~~~~~~~~~~~~~~

**Function**: ``linalg.qr(A, mode='reduced', *, out=None)``

**Description**: Computes the QR decomposition ``A = Q @ R``.

**Parameters**:

- ``A``: Input tensor with shape ``(..., m, n)``.
- ``mode``: One of ``'reduced'`` (default), ``'complete'``, or ``'r'``.

  - ``'reduced'``: ``Q`` is ``(..., m, k)``, ``R`` is ``(..., k, n)``, ``k = min(m, n)``.
  - ``'complete'``: ``Q`` is ``(..., m, m)``, ``R`` is ``(..., m, n)``.
  - ``'r'``: only ``R`` is meaningful, ``Q`` is an empty tensor.

- ``out``: Optional tuple of output tensors ``(Q, R)``.

**Returns**: Tuple ``(Q, R)``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(4, 3)
    Q, R = linalg.qr(A)
    print(Q.shape, R.shape)  # (4, 3) (3, 3)
    print(rm.allclose(Q @ R, A, rtol=1e-4, atol=1e-4))  # True

    Q_c, R_c = linalg.qr(A, mode='complete')
    print(Q_c.shape, R_c.shape)  # (4, 4) (4, 3)

LU Decomposition
~~~~~~~~~~~~~~~~

**Function**: ``linalg.lu(A, *, pivot=True, out=None)``

**Description**: Computes the LU decomposition ``A = P @ L @ U`` with partial pivoting
(``pivot=True``). The decomposition is the reduced form used by ``torch.linalg.lu``.

**Parameters**:

- ``A``: Input tensor with shape ``(..., m, n)``.
- ``pivot``: Whether to perform row exchanges, default ``True``. With ``pivot=False``, ``P`` is
  empty and ``A = L @ U``.
- ``out``: Optional tuple of output tensors ``(P, L, U)``.

**Returns**: Tuple ``(P, L, U)`` with ``P`` of shape ``(..., m, m)``, ``L`` of shape
``(..., m, k)``, and ``U`` of shape ``(..., k, n)``, where ``k = min(m, n)``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(4, 4)
    P, L, U = linalg.lu(A)
    print(P.shape, L.shape, U.shape)  # (4, 4) (4, 4) (4, 4)
    print(rm.allclose(P @ L @ U, A, rtol=1e-4, atol=1e-4))  # True

    # Rectangular matrices are supported
    P, L, U = linalg.lu(rm.randn(3, 5))
    print(P.shape, L.shape, U.shape)  # (3, 3) (3, 3) (3, 5)

Cholesky Decomposition
~~~~~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.cholesky(input, upper=False, *, out=None)``

**Description**: Computes the Cholesky factorization of real symmetric or complex Hermitian
positive-definite matrices.

**Parameters**:

- ``input``: Positive-definite matrix (or batch) with shape ``(..., n, n)``.
- ``upper``: If ``False`` (default), returns lower triangular ``L`` with ``A = L @ L.T``. If
  ``True``, returns upper triangular ``U`` with ``A = U.T @ U``.
- ``out``: Optional output tensor.

**Returns**: Triangular factor with shape ``(..., n, n)``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    A = A @ A.T  # symmetric positive-definite
    L = linalg.cholesky(A)
    print(L.shape)  # (3, 3)
    print(rm.allclose(L @ L.T, A, rtol=1e-4, atol=1e-4))  # True

    U = linalg.cholesky(A, upper=True)
    print(rm.allclose(U.T @ U, A, rtol=1e-4, atol=1e-4))  # True

    # Batched input
    A_batch = rm.randn(4, 3, 3)
    A_batch = A_batch @ A_batch.transpose(1, 2)
    print(linalg.cholesky(A_batch).shape)  # (4, 3, 3)

Norms
-----

General Norm
~~~~~~~~~~~~

**Function**: ``linalg.norm(A, ord=None, dim=None, keepdim=False, out=None, dtype=None)``

**Description**: Computes vector, matrix, or multi-axis norms.

**Parameters**:

- ``A``: Input tensor.
- ``ord``: Norm order.

  - Vector norms: ``None`` or ``2`` (Euclidean), ``0``, ``1``, ``-1``, ``-2``, ``inf``, ``-inf``,
    and other positive ``p``.
  - Matrix norms: ``None`` or ``'fro'`` (Frobenius), ``'nuc'`` (nuclear), ``1``, ``-1``, ``2``,
    ``-2``, ``inf``, ``-inf``.

- ``dim``: Reduction dimension(s). May be an ``int``, a tuple/list of one or two dimensions, or
  ``None`` (reduce over all elements).
- ``keepdim``: Whether to retain the reduced dimensions, default ``False``.
- ``out``: Optional output tensor.
- ``dtype``: Optional output data type.

**Returns**: The norm. Its shape depends on ``dim`` and ``keepdim``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    v = rm.randn(5)
    print(linalg.norm(v))                          # L2 norm
    print(linalg.norm(v, ord=1))                   # L1 norm
    print(linalg.norm(v, ord=float('inf')))        # infinity norm

    A = rm.randn(3, 4)
    print(linalg.norm(A, ord='fro'))               # Frobenius norm
    print(linalg.norm(A, ord='nuc'))               # nuclear norm
    print(linalg.norm(A, ord=2))                   # spectral norm
    print(linalg.norm(A, dim=1).shape)             # (3,)

    # Batched multi-axis norm
    A_batch = rm.randn(2, 3, 4)
    print(linalg.norm(A_batch, ord='fro', dim=(-2, -1)).shape)   # (2,)
    print(linalg.norm(A_batch, dim=(-2, -1), keepdim=True).shape)  # (2, 1, 1)

Vector Norm
~~~~~~~~~~~

**Function**: ``linalg.vector_norm(x, p=None, dim=None, keepdim=False, out=None, dtype=None)``

**Description**: Computes vector norms only. Unlike ``norm``, the orders ``'fro'`` and ``'nuc'``
are not accepted.

**Parameters**:

- ``x``: Input tensor.
- ``p``: Norm order: ``None`` or ``2`` (default), ``0``, ``1``, ``2``, ``-1``, ``-2``, ``inf``,
  ``-inf``.
- ``dim``: Dimension to reduce; an ``int`` or ``None``.
- ``keepdim``, ``out``, ``dtype``: Same as in ``norm``.

**Returns**: Vector norm.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    v = rm.randn(5)
    print(linalg.vector_norm(v))          # L2 norm
    print(linalg.vector_norm(v, p=1))     # L1 norm

    A = rm.randn(3, 4)
    print(linalg.vector_norm(A, p=2, dim=1).shape)  # (3,)

Matrix Norm
~~~~~~~~~~~

**Function**: ``linalg.matrix_norm(A, p=None, dim=None, keepdim=False, out=None, dtype=None)``

**Description**: Computes matrix norms over two dimensions.

**Parameters**:

- ``A``: Input tensor.
- ``p``: ``None`` or ``'fro'`` (default), ``'nuc'``, ``1``, ``-1``, ``2``, ``-2``, ``inf``,
  ``-inf``.
- ``dim``: A tuple of two dimensions, or ``None`` (last two dimensions).
- ``keepdim``, ``out``, ``dtype``: Same as in ``norm``.

**Returns**: Matrix norm.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 4)
    print(linalg.matrix_norm(A))            # Frobenius norm
    print(linalg.matrix_norm(A, p='nuc'))   # nuclear norm
    print(linalg.matrix_norm(A, p=2))       # spectral norm

    A_batch = rm.randn(2, 3, 4)
    print(linalg.matrix_norm(A_batch, p='fro', dim=(1, 2)).shape)  # (2,)

Linear Systems
--------------

Solving Linear Systems
~~~~~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.solve(A, B, *, left=True, out=None)``

**Description**: Solves ``A @ X = B`` (``left=True``, default) or ``X @ A = B``
(``left=False``). ``B`` may be a vector, a batch of vectors, or a matrix (batch of matrices).

**Parameters**:

- ``A``: Square coefficient matrix (or batch) with shape ``(..., n, n)``.
- ``B``: Right-hand side. ``left=True`` accepts ``(n,)``, ``(*, n)``, or ``(*, n, k)``;
  ``left=False`` accepts ``(n,)``, ``(*, n)``, or ``(*, m, n)``.
- ``left``: Solve direction, default ``True``.
- ``out``: Optional output tensor.

**Returns**: Solution ``X`` with the shape implied by ``B``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3)
    b = rm.randn(3)
    x = linalg.solve(A, b)
    print(x.shape)  # (3,)
    print(rm.allclose(A @ x, b, rtol=1e-4, atol=1e-4))  # True

    # Matrix right-hand side
    B = rm.randn(3, 2)
    X = linalg.solve(A, B)
    print(X.shape)  # (3, 2)

    # Batched
    A_batch = rm.randn(10, 3, 3)
    b_batch = rm.randn(10, 3)
    print(linalg.solve(A_batch, b_batch).shape)  # (10, 3)

Triangular Solve
~~~~~~~~~~~~~~~~

**Function**: ``linalg.solve_triangular(A, B, *, upper=False, unit_diagonal=False)``

**Description**: Solves triangular systems ``A @ X = B`` without forming ``A`` inverse in the
common case. ``B`` is a matrix (or batch of matrices) with shape ``(..., n, p)``.

**Parameters**:

- ``A``: Triangular matrix (or batch) with shape ``(..., n, n)``.
- ``B``: Right-hand side with shape ``(..., n, p)``.
- ``upper``: Whether ``A`` is upper triangular, default ``False``.
- ``unit_diagonal``: If ``True``, the diagonal of ``A`` is treated as ones.

**Returns**: Solution with the same shape as ``B``.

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

Least Squares
~~~~~~~~~~~~~

**Function**: ``linalg.lstsq(A, B, *, rcond=None, out=None)``

**Description**: Solves the least-squares problem ``min_X ||A @ X - B||``.

**Parameters**:

- ``A``: Coefficient matrix (or batch) with shape ``(..., m, n)``.
- ``B``: Right-hand side. ``(m,)`` is a single vector, ``(*, m)`` is a batch of vectors, and
  ``(*, m, k)`` is a matrix right-hand side.
- ``rcond``: Relative threshold for singular values, default ``max(m, n) * eps``.
- ``out``: Optional tuple of output tensors.

**Returns**: Tuple ``(X, residuals, rank, singular_values)``.

- ``X``: Least-squares solution, shape ``(..., n)`` for vector ``B`` or ``(..., n, k)`` for
  matrix ``B``.
- ``residuals``: Sum of squared residuals per column, shape ``(*, k)`` (``(*, 1)`` for vector
  ``B``). Empty ``(0,)`` when ``m <= n`` or the matrix is rank-deficient.
- ``rank``: Numerical rank with shape ``(...)``.
- ``singular_values``: Singular values of ``A`` in descending order, shape ``(..., min(m, n))``.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    # Overdetermined system: more equations than unknowns
    A = rm.randn(5, 3)
    b = rm.randn(5)
    X, residuals, rank, s = linalg.lstsq(A, b)
    print(X.shape, residuals.shape, rank.shape, s.shape)  # (3,) (1,) () (3,)
    print(rank)

    # Underdetermined system: fewer equations than unknowns
    A = rm.randn(3, 5)
    b = rm.randn(3)
    X, residuals, rank, s = linalg.lstsq(A, b)
    print(X.shape)         # (5,)
    print(residuals.shape)  # (0,)  because m <= n

Related Matrix Helpers
----------------------

The following convenience functions live in the top-level ``riemann`` namespace and are often
used together with ``riemann.linalg``.

.. code-block:: python

    import riemann as rm

    # Identity matrix
    I = rm.eye(3)
    print(I.shape)  # (3, 3)

    # Build a diagonal matrix from a vector, or extract the diagonal of a matrix
    v = rm.randn(3)
    print(rm.diag(v).shape)          # (3, 3)
    print(rm.diag(rm.randn(3, 3)).shape)  # (3,)

    # Upper and lower triangular parts
    A = rm.randn(3, 3)
    print(rm.triu(A).shape)  # (3, 3)
    print(rm.tril(A).shape)  # (3, 3)

Automatic Differentiation
-------------------------

Linear algebra functions are differentiable and can be used inside a computation graph.

.. code-block:: python

    import riemann as rm
    import riemann.linalg as linalg

    A = rm.randn(3, 3, requires_grad=True)
    loss = linalg.norm(A @ A.T, ord='fro')
    loss.backward()
    print(A.grad.shape)  # (3, 3)
