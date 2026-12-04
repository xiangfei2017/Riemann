Linear Algebra
==============

adnn provides comprehensive linear algebra operations through the ``adnn.linalg`` module.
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

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 4)
    B = adnn.randn(4, 5)
    C = linalg.matmul(A, B)
    print(C.shape)  # (3, 5)

    # Matrix-vector product
    v = adnn.randn(4)
    print(linalg.matmul(A, v).shape)  # (3,)

    # Batched matrix multiplication
    A_batch = adnn.randn(10, 3, 4)
    B_batch = adnn.randn(10, 4, 5)
    print(linalg.matmul(A_batch, B_batch).shape)  # (10, 3, 5)

Cross Product
~~~~~~~~~~~~~

**Function**: ``linalg.cross(input, other, *, dim=-1, out=None)``

**Description**: Computes the cross product of two 3-dimensional vectors along ``dim``.
The result is perpendicular to both inputs, follows the right-hand rule, and has magnitude
``|a| * |b| * sin(theta)``. The component formula is::

    (a x b)[0] = a[1] * b[2] - a[2] * b[1]
    (a x b)[1] = a[2] * b[0] - a[0] * b[2]
    (a x b)[2] = a[0] * b[1] - a[1] * b[0]

Inputs are aligned by broadcasting; the size along ``dim`` must be 3 for both tensors,
while the remaining dimensions may differ as long as they are broadcastable. For example,
``(2, 1, 3)`` and ``(1, 4, 3)`` along ``dim=-1`` produce ``(2, 4, 3)``.

**Parameters**:

- ``input``, ``other``: Input tensors whose size along ``dim`` must be 3. Both tensors must be
  on the same device.
- ``dim``: Dimension containing the 3D vectors, default ``-1``. Negative values are supported.
- ``out``: Optional output tensor whose shape must match the broadcast result.

**Returns**: Cross product with the broadcast shape.

**Raises**:

- ``TypeError``: An input is not a ``TN`` tensor.
- ``RuntimeError``: The size along ``dim`` is not 3, or the inputs are on different devices.
- ``IndexError``: ``dim`` is out of range for the input dimensions.

**Notes**:

- Anti-commutativity: ``cross(a, b) == -cross(b, a)``; a vector crossed with itself is zero.
- The operation is differentiable. Given an upstream gradient ``g``,
  ``grad_input = other x g`` and ``grad_other = g x input``.
- Commonly used in 3D geometry (normal vectors, rotation axes), rigid-body mechanics, and
  computer graphics.

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    a = adnn.tensor([1.0, 2.0, 3.0])
    b = adnn.tensor([4.0, 5.0, 6.0])

    print(linalg.cross(a, b))  # tensor([-3.,  6., -3.])
    print(linalg.cross(b, a))  # tensor([ 3., -6.,  3.])

    # Cross product of column vectors in a (3, 2) tensor
    a_col = adnn.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    b_col = adnn.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
    print(linalg.cross(a_col, b_col, dim=0).shape)  # (3, 2)

    # Broadcasting: (2, 1, 3) x (1, 4, 3) -> (2, 4, 3)
    a_batch = adnn.tensor([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]])
    b_batch = adnn.tensor([[[7.0, 8.0, 9.0], [10.0, 11.0, 12.0],
                            [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]]])
    print(linalg.cross(a_batch, b_batch).shape)  # (2, 4, 3)

    # Automatic differentiation
    a = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = adnn.tensor([4.0, 5.0, 6.0], requires_grad=True)
    c = linalg.cross(a, b)
    c.sum().backward()
    print(a.grad)  # tensor([-1.,  2., -1.])
    print(b.grad)  # tensor([ 1., -2.,  1.])

Matrix Inverse
~~~~~~~~~~~~~~

**Function**: ``linalg.inv(A)``

**Description**: Computes the inverse ``A_inv`` of non-singular square matrices, satisfying
``A @ A_inv == A_inv @ A == I``. The input must have shape ``(..., n, n)``; leading
dimensions are treated as batch dimensions and inverted independently.

**Parameters**:

- ``A``: Square matrix (or batch of square matrices) with shape ``(..., n, n)``.

**Returns**: The inverse with the same shape as ``A``.

**Raises**:

- ``ValueError``: The input has fewer than 2 dimensions, or its last two dimensions differ.
- ``RuntimeError``: The matrix is singular (zero determinant) or numerically not invertible.

**Notes**:

- ``inv`` raises an error for singular matrices. For rank-deficient, overdetermined, or
  underdetermined problems, use ``linalg.pinv`` or ``linalg.lstsq`` instead.
- Ill-conditioned matrices amplify numerical error. Use ``linalg.cond`` to inspect the
  condition number, and consider double precision or regularization when needed.
- To solve ``A @ X == B``, prefer ``linalg.solve``; it is more stable and faster than
  forming the inverse explicitly.
- Differentiable: ``d(A_inv) = -A_inv @ dA @ A_inv``. The backward rule is
  ``grad_A = -A_inv^H @ grad_A_inv @ A_inv^H``.

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.tensor([[2.0, 1.0], [1.0, 3.0]])
    A_inv = linalg.inv(A)
    print(A_inv)  # tensor([[ 0.6000, -0.2000],
                  #        [-0.2000,  0.4000]])
    print(adnn.allclose(A @ A_inv, adnn.eye(2), rtol=1e-5, atol=1e-5))  # True

    # Inverse of a diagonal matrix: reciprocals of the diagonal entries
    D = adnn.diag(adnn.tensor([2.0, 4.0, 0.5]))
    print(linalg.inv(D))  # diagonal entries are [0.5000, 0.2500, 2.0000]

    # Batched inverse: (2, 2, 2) -> (2, 2, 2)
    A_batch = adnn.tensor([[[2.0, 1.0], [1.0, 3.0]],
                           [[4.0, 0.0], [0.0, 2.0]]])
    A_batch_inv = linalg.inv(A_batch)
    print(A_batch_inv.shape)  # (2, 2, 2)
    print(adnn.allclose((A_batch @ A_batch_inv)[0], adnn.eye(2),
                        rtol=1e-5, atol=1e-5))  # True

    # Automatic differentiation
    A = adnn.tensor([[2.0, 1.0], [1.0, 3.0]], requires_grad=True)
    loss = linalg.inv(A)[0, 0]
    loss.backward()
    print(A.grad.shape)  # (2, 2)

Moore-Penrose Pseudoinverse
~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.pinv(A, atol=None, rtol=None, hermitian=False, out=None)``

**Description**: Computes the Moore-Penrose pseudoinverse ``A_pinv``. The pseudoinverse is
defined for any ``(..., m, n)`` matrix, including non-square, singular, and rank-deficient
matrices, and satisfies the four conditions::

    A @ A_pinv @ A == A
    A_pinv @ A @ A_pinv == A_pinv
    (A @ A_pinv)^H == A @ A_pinv
    (A_pinv @ A)^H == A_pinv @ A

By default it uses the SVD: ``A = U @ diag(S) @ Vh``, so
``A_pinv = Vh^H @ diag(1/S) @ U^H``. With ``hermitian=True`` the input is assumed to be a
real symmetric or complex Hermitian matrix and an ``eigh`` decomposition is used instead.
That path is faster but requires the input to actually be symmetric.

**Parameters**:

- ``A``: Input tensor with shape ``(..., m, n)``.
- ``atol``: Absolute threshold, default ``0``.
- ``rtol``: Relative threshold, default ``max(m, n) * eps``, where ``eps`` is the machine
  epsilon of the input dtype.
- ``hermitian``: Whether the input is Hermitian, default ``False``.
- ``out``: Optional output tensor.

**Returns**: Pseudoinverse with shape ``(..., n, m)``.

**Threshold rule**: Singular values (or absolute eigenvalues when ``hermitian=True``) with
``sigma <= atol + rtol * sigma_max`` are treated as zero, and their reciprocals are set to 0.
This rule determines the numerical rank.

**Notes**:

- For a full-rank square matrix, ``pinv(A)`` matches ``inv(A)`` numerically but costs more.
- For an overdetermined matrix ``m > n``, ``pinv(A) @ A == I_n`` and the pseudoinverse gives
  the least-squares solution.
- For an underdetermined matrix ``m < n``, ``A @ pinv(A) == I_m`` and the pseudoinverse gives
  the minimum-norm solution.
- For a rank-deficient matrix, ``A @ pinv(A) @ A == A`` still holds, which is useful for
  inconsistent systems.
- Implemented via SVD/eigh and differentiable. The SVD cost grows quickly for large matrices.

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    # Full-rank square matrix: the pseudoinverse equals the inverse
    A = adnn.tensor([[1.0, 2.0], [3.0, 4.0]])
    print(adnn.allclose(linalg.pinv(A), linalg.inv(A), rtol=1e-5, atol=1e-5))  # True

    # Overdetermined m > n: A_pinv @ A == I_n
    A_tall = adnn.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # (3, 2)
    A_tall_pinv = linalg.pinv(A_tall)                            # (2, 3)
    print(A_tall_pinv.shape)  # (2, 3)
    print(A_tall_pinv @ A_tall)  # approximately the identity (2, 2)

    # Underdetermined m < n: A @ A_pinv == I_m
    A_wide = adnn.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])  # (2, 3)
    A_wide_pinv = linalg.pinv(A_wide)                         # (3, 2)
    print(A_wide_pinv.shape)  # (3, 2)
    print(A_wide @ A_wide_pinv)  # approximately the identity (2, 2)

    # Rank-deficient matrix: the pseudoinverse still exists and A @ A_pinv @ A == A
    R = adnn.tensor([[1.0, 2.0], [2.0, 4.0]])  # rank == 1
    R_pinv = linalg.pinv(R)
    print(R_pinv)  # tensor([[0.0400, 0.0800],
                   #        [0.0800, 0.1600]])
    print(adnn.allclose(R @ R_pinv @ R, R))  # True

    # Threshold: singular values below atol are treated as zero
    D = adnn.tensor([[1.0, 0.0], [0.0, 1e-5]])
    print(linalg.pinv(D))                # second diagonal entry is about 1e5
    print(linalg.pinv(D, atol=1e-3))     # second diagonal entry becomes 0

    # Hermitian input uses the eigh path
    H = adnn.tensor([[2.0, 1.0], [1.0, 2.0]])
    print(linalg.pinv(H, hermitian=True))

    # Batched input and automatic differentiation
    A_batch = adnn.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    print(linalg.pinv(A_batch).shape)  # (1, 2, 3)

    A = adnn.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    linalg.pinv(A).sum().backward()
    print(A.grad.shape)  # (2, 2)

Matrix Determinant
~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.det(A)``

**Description**: Computes the determinant of square matrices. The determinant is the signed
volume scaling factor of the linear transformation: ``|det(A)|`` is the factor by which unit
volume is scaled, and the sign indicates whether orientation is flipped. ``det(A) == 0``
if and only if ``A`` is singular. The input must have shape ``(..., n, n)``; leading
dimensions are treated as batch dimensions.

**Parameters**:

- ``A``: Square matrix (or batch of square matrices) with shape ``(..., n, n)``.

**Returns**: Determinant with shape ``(...)``; a 0-dimensional tensor for a single matrix.

**Raises**:

- ``ValueError``: The input has fewer than 2 dimensions, or its last two dimensions differ.

**Notes**:

- Useful identities: ``det(I) == 1``, ``det(A @ B) == det(A) * det(B)``, and
  ``det(inv(A)) == 1 / det(A)``.
- For singular matrices the determinant is 0; ``inv(A)`` raises an error in that case, but
  ``det`` still returns a valid result.
- Differentiable: ``d(det(A)) = det(A) * tr(inv(A) @ dA)``, equivalently
  ``grad_A = det(A) * inv(A)^T`` for real matrices. At singular points the implementation
  falls back to the pseudoinverse so that gradients remain finite.
- Determinants can overflow or underflow quickly as the matrix size grows; for numerically
  sensitive problems, prefer singular-value or eigenvalue analysis.

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.tensor([[1.0, 2.0], [3.0, 4.0]])
    print(linalg.det(A))        # tensor(-2.)
    print(linalg.det(A).shape)  # ()

    print(linalg.det(adnn.eye(3)))  # tensor(1.)

    # Batched: (10, 3, 3) -> (10,)
    A_batch = adnn.randn(10, 3, 3)
    print(linalg.det(A_batch).shape)  # (10,)

    # Multiplicative property and relation to the inverse
    B = adnn.tensor([[2.0, 0.0], [0.0, 3.0]])
    print(linalg.det(A @ B))              # tensor(-12.)
    print(linalg.det(A) * linalg.det(B))  # tensor(-12.)

    print(linalg.det(linalg.inv(adnn.tensor([[2.0, 1.0], [1.0, 3.0]]))))  # tensor(0.2000)

    # Automatic differentiation: for A = [[2, 1], [1, 3]], grad = det(A) * inv(A)^T
    A = adnn.tensor([[2.0, 1.0], [1.0, 3.0]], requires_grad=True)
    d = linalg.det(A)
    d.backward()
    print(d)       # tensor(5.)
    print(A.grad)  # tensor([[ 3., -1.],
                   #        [-1.,  2.]])

Skew-Symmetric Part
~~~~~~~~~~~~~~~~~~~

**Function**: ``linalg.skew(A)``

**Description**: Returns the skew-symmetric part of a square matrix, ``(A - A.T) / 2``.

**Parameters**:

- ``A``: Square matrix with shape ``(..., n, n)``.

**Returns**: Skew-symmetric matrix with the same shape as ``A``.

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3)
    S = linalg.skew(A)
    print(adnn.allclose(S + S.T, adnn.zeros(3, 3), rtol=1e-6, atol=1e-6))  # True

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

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3)
    print(linalg.cond(A))       # 2-norm condition number
    print(linalg.cond(A, p=1))  # 1-norm condition number

    A_batch = adnn.randn(5, 3, 3)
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

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(4, 3)
    U, S, Vh = linalg.svd(A, full_matrices=False)
    print(U.shape, S.shape, Vh.shape)  # (4, 3) (3,) (3, 3)
    print(adnn.allclose(U @ adnn.diag(S) @ Vh, A, rtol=1e-4, atol=1e-4))  # True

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

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(4, 3)
    S = linalg.svdvals(A)
    print(S.shape)  # (3,)

    A_batch = adnn.randn(2, 4, 3)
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

    import adnn
    import adnn.linalg as linalg

    # A symmetric matrix has real eigenvalues and orthonormal eigenvectors
    A = adnn.randn(3, 3)
    A = A + A.T
    w, V = linalg.eig(A)
    print(w.shape, V.shape)  # (3,) (3, 3)
    print(adnn.allclose(A @ V, V @ adnn.diag(w), rtol=1e-4, atol=1e-4))  # True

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

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3)
    A = A + A.T
    w, V = linalg.eigh(A)
    print(w.shape, V.shape)  # (3,) (3, 3)
    print(adnn.allclose(A @ V, V @ adnn.diag(w), rtol=1e-4, atol=1e-4))  # True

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

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(4, 3)
    Q, R = linalg.qr(A)
    print(Q.shape, R.shape)  # (4, 3) (3, 3)
    print(adnn.allclose(Q @ R, A, rtol=1e-4, atol=1e-4))  # True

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

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(4, 4)
    P, L, U = linalg.lu(A)
    print(P.shape, L.shape, U.shape)  # (4, 4) (4, 4) (4, 4)
    print(adnn.allclose(P @ L @ U, A, rtol=1e-4, atol=1e-4))  # True

    # Rectangular matrices are supported
    P, L, U = linalg.lu(adnn.randn(3, 5))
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

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3)
    A = A @ A.T  # symmetric positive-definite
    L = linalg.cholesky(A)
    print(L.shape)  # (3, 3)
    print(adnn.allclose(L @ L.T, A, rtol=1e-4, atol=1e-4))  # True

    U = linalg.cholesky(A, upper=True)
    print(adnn.allclose(U.T @ U, A, rtol=1e-4, atol=1e-4))  # True

    # Batched input
    A_batch = adnn.randn(4, 3, 3)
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

    import adnn
    import adnn.linalg as linalg

    v = adnn.randn(5)
    print(linalg.norm(v))                          # L2 norm
    print(linalg.norm(v, ord=1))                   # L1 norm
    print(linalg.norm(v, ord=float('inf')))        # infinity norm

    A = adnn.randn(3, 4)
    print(linalg.norm(A, ord='fro'))               # Frobenius norm
    print(linalg.norm(A, ord='nuc'))               # nuclear norm
    print(linalg.norm(A, ord=2))                   # spectral norm
    print(linalg.norm(A, dim=1).shape)             # (3,)

    # Batched multi-axis norm
    A_batch = adnn.randn(2, 3, 4)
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

    import adnn
    import adnn.linalg as linalg

    v = adnn.randn(5)
    print(linalg.vector_norm(v))          # L2 norm
    print(linalg.vector_norm(v, p=1))     # L1 norm

    A = adnn.randn(3, 4)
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

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 4)
    print(linalg.matrix_norm(A))            # Frobenius norm
    print(linalg.matrix_norm(A, p='nuc'))   # nuclear norm
    print(linalg.matrix_norm(A, p=2))       # spectral norm

    A_batch = adnn.randn(2, 3, 4)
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

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3)
    b = adnn.randn(3)
    x = linalg.solve(A, b)
    print(x.shape)  # (3,)
    print(adnn.allclose(A @ x, b, rtol=1e-4, atol=1e-4))  # True

    # Matrix right-hand side
    B = adnn.randn(3, 2)
    X = linalg.solve(A, B)
    print(X.shape)  # (3, 2)

    # Batched
    A_batch = adnn.randn(10, 3, 3)
    b_batch = adnn.randn(10, 3)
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

    import adnn
    import adnn.linalg as linalg

    # Overdetermined system: more equations than unknowns
    A = adnn.randn(5, 3)
    b = adnn.randn(5)
    X, residuals, rank, s = linalg.lstsq(A, b)
    print(X.shape, residuals.shape, rank.shape, s.shape)  # (3,) (1,) () (3,)
    print(rank)

    # Underdetermined system: fewer equations than unknowns
    A = adnn.randn(3, 5)
    b = adnn.randn(3)
    X, residuals, rank, s = linalg.lstsq(A, b)
    print(X.shape)         # (5,)
    print(residuals.shape)  # (0,)  because m <= n

Related Matrix Helpers
----------------------

The following convenience functions live in the top-level ``adnn`` namespace and are often
used together with ``adnn.linalg``.

.. code-block:: python

    import adnn

    # Identity matrix
    I = adnn.eye(3)
    print(I.shape)  # (3, 3)

    # Build a diagonal matrix from a vector, or extract the diagonal of a matrix
    v = adnn.randn(3)
    print(adnn.diag(v).shape)          # (3, 3)
    print(adnn.diag(adnn.randn(3, 3)).shape)  # (3,)

    # Upper and lower triangular parts
    A = adnn.randn(3, 3)
    print(adnn.triu(A).shape)  # (3, 3)
    print(adnn.tril(A).shape)  # (3, 3)

Automatic Differentiation
-------------------------

Linear algebra functions are differentiable and can be used inside a computation graph.

.. code-block:: python

    import adnn
    import adnn.linalg as linalg

    A = adnn.randn(3, 3, requires_grad=True)
    loss = linalg.norm(A @ A.T, ord='fro')
    loss.backward()
    print(A.grad.shape)  # (3, 3)
