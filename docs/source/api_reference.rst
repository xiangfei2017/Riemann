API Reference
=============

This section provides a comprehensive reference for all functions, classes, and modules in the adnn library.

Tensor Operations
-----------------

Tensor Creation Functions
~~~~~~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.tensor(data, dtype=None, device=None, requires_grad=False)

   Create a tensor from data.

   :param data: Data to initialize the tensor
   :type data: array_like
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Tensor containing the given data
   :rtype: adnn.TN

.. function:: adnn.as_tensor(data, dtype=None, device=None, requires_grad=False)

   Convert data to a tensor, sharing storage whenever possible. If ``data`` is already a ``TN`` with matching dtype and device, return that object unchanged; in this case ``requires_grad`` is ignored.

   :param data: Data to convert
   :type data: array_like or adnn.TN
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to place the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Tensor containing the given data
   :rtype: adnn.TN

.. function:: adnn.zeros(*shape, dtype=None, device=None, requires_grad=False)

   Create a tensor filled with zeros.

   :param shape: Shape of the tensor
   :type shape: int or tuple of integers
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Tensor filled with zeros
   :rtype: adnn.TN

.. function:: adnn.ones(*shape, dtype=None, device=None, requires_grad=False)

   Create a tensor filled with ones.

   :param shape: Shape of the tensor
   :type shape: int or tuple of integers
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Tensor filled with ones
   :rtype: adnn.TN

.. function:: adnn.empty(*shape, dtype=None, device=None, requires_grad=False)

   Create an uninitialized tensor.

   :param shape: Shape of the tensor
   :type shape: int or tuple of integers
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Uninitialized tensor
   :rtype: adnn.TN

.. function:: adnn.full(*shape, fill_value, dtype=None, device=None, requires_grad=False)

   Create a tensor filled with a specific value.

   :param shape: Shape of the tensor
   :type shape: int or tuple of integers
   :param fill_value: Value to fill the tensor with
   :type fill_value: scalar
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Tensor filled with the specified value
   :rtype: adnn.TN

.. function:: adnn.eye(n, m=None, dtype=None, device=None, requires_grad=False)

   Create a 2D tensor with ones on the diagonal and zeros elsewhere.

   :param n: Number of rows
   :type n: int
   :param m: Number of columns (default: n)
   :type m: int, optional
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: 2D tensor with ones on the diagonal
   :rtype: adnn.TN

.. function:: adnn.zeros_like(tsr, dtype=None, device=None, requires_grad=False)

   Create a zero tensor with the same shape as the input tensor.

   :param tsr: Reference tensor
   :type tsr: adnn.TN
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Zero tensor with the same shape as the input tensor
   :rtype: adnn.TN

.. function:: adnn.ones_like(tsr, dtype=None, device=None, requires_grad=False)

   Create a one tensor with the same shape as the input tensor.

   :param tsr: Reference tensor
   :type tsr: adnn.TN
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: One tensor with the same shape as the input tensor
   :rtype: adnn.TN

.. function:: adnn.empty_like(tsr, dtype=None, device=None, requires_grad=False)

   Create an uninitialized tensor with the same shape as the input tensor.

   :param tsr: Reference tensor
   :type tsr: adnn.TN
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Uninitialized tensor with the same shape as the input tensor
   :rtype: adnn.TN

.. function:: adnn.full_like(tsr, fill_value, dtype=None, device=None, requires_grad=False)

   Create a tensor with the same shape as the input tensor, filled with a specific value.

   :param tsr: Reference tensor
   :type tsr: adnn.TN
   :param fill_value: Value to fill the tensor with
   :type fill_value: scalar
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Tensor with the same shape as the input tensor, filled with the specified value
   :rtype: adnn.TN

Random Number Generation
~~~~~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.rand(*size, requires_grad=False, dtype=None, device=None)

   Create a tensor filled with random numbers from a uniform distribution over [0, 1).

   :param size: Shape of the tensor
   :type size: int or tuple of integers
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :return: Tensor filled with random values
   :rtype: adnn.TN

.. function:: adnn.randn(*size, requires_grad=False, dtype=None, device=None)

   Create a tensor filled with random numbers from a standard normal distribution.

   :param size: Shape of the tensor
   :type size: int or tuple of integers
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :return: Tensor filled with random values
   :rtype: adnn.TN

.. function:: adnn.randint(low, high=None, size=None, dtype=int64, device=None, requires_grad=False)

   Create a tensor filled with random integers from low (inclusive) to high (exclusive). With one integer argument, draw from ``[0, low)``.

   :param low: Minimum integer to draw, or the exclusive upper bound when ``high`` is None
   :type low: int
   :param high: Maximum integer plus one to draw
   :type high: int, optional
   :param size: Shape of the tensor
   :type size: int or tuple of integers, optional
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Tensor filled with random integers
   :rtype: adnn.TN

.. function:: adnn.randperm(n, *, dtype=int64, device=None, requires_grad=False)

   Create a tensor containing numbers from 0 to n-1 in random order.

   :param n: Upper bound (exclusive)
   :type n: int
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Tensor containing randomly permuted integers
   :rtype: adnn.TN

.. function:: adnn.normal(mean, std, size, dtype=None, device=None, requires_grad=False)

   Create a tensor filled with random numbers from a normal distribution.

   :param mean: Mean of the normal distribution
   :type mean: float
   :param std: Standard deviation of the normal distribution
   :type std: float
   :param size: Shape of the tensor
   :type size: int or tuple of integers
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: Tensor filled with random values
   :rtype: adnn.TN

.. function:: adnn.multinomial(input, num_samples, replacement=False, *, generator=None, out=None)

   Draw samples from a multinomial distribution given by the weights in the input tensor and return the category indices.

   :param input: 1-D or 2-D weight tensor
   :type input: adnn.TN
   :param num_samples: Number of samples to draw
   :type num_samples: int
   :param replacement: Whether to sample with replacement
   :type replacement: bool, optional
   :param generator: Random number generator, kept for PyTorch signature compatibility and currently ignored
   :type generator: optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``).
   :type out: adnn.TN, optional
   :return: Category index tensor of dtype int64
   :rtype: adnn.TN

Random Seed Control
~~~~~~~~~~~~~~~~~~~

.. function:: adnn.manual_seed(seed)

   Set the seed for the random number generator to ensure reproducibility of random operations.

   :param seed: Random seed value
   :type seed: int
   :return: Random number generator object
   :rtype: torch.Generator

Sequence and Range Functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.arange(start, end=None, step=1.0, dtype=None, device=None, requires_grad=False)

   Create a 1-D tensor of evenly spaced values from start to end with step.

   :param start: Start value
   :type start: float
   :param end: End value (exclusive)
   :type end: float, optional
   :param step: Spacing between values
   :type step: float, optional
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: 1-D tensor containing evenly spaced values
   :rtype: adnn.TN

.. function:: adnn.linspace(start, end, steps=100, endpoint=True, dtype=None, device=None, requires_grad=False)

   Create a 1-D tensor of evenly spaced values within a given interval.

   :param start: Start value
   :type start: float
   :param end: End value
   :type end: float
   :param steps: Number of samples to generate
   :type steps: int, optional
   :param endpoint: Whether to include the end value
   :type endpoint: bool, optional
   :param dtype: Expected data type of the tensor
   :type dtype: numpy.dtype, optional
   :param device: Device on which to create the tensor
   :type device: str, int, or Device, optional
   :param requires_grad: Whether to track operations on this tensor
   :type requires_grad: bool, optional
   :return: 1-D tensor containing evenly spaced values
   :rtype: adnn.TN

.. class:: adnn.TN(data=None, requires_grad=False)

   N-dimensional array with automatic differentiation support.

   :param data: Data used to initialize the tensor; ``None`` creates an empty tensor
   :type data: array_like, optional
   :param requires_grad: Whether operations on this tensor are recorded for gradient computation
   :type requires_grad: bool, optional

Tensor Attributes
~~~~~~~~~~~~~~~~~

.. method:: adnn.TN.dtype

   Return the data type of the tensor.

   :return: Data type of the tensor
   :rtype: numpy.dtype

.. method:: adnn.TN.real

   Return the real part of a complex tensor.

   :return: Tensor containing the real parts
   :rtype: adnn.TN

.. method:: adnn.TN.imag

   Return the imaginary part of a complex tensor.

   :return: Tensor containing the imaginary parts
   :rtype: adnn.TN

.. method:: adnn.TN.shape

   Return the shape of the tensor.

   :return: Tuple of tensor dimensions
   :rtype: tuple

.. method:: adnn.TN.ndim

   Return the number of dimensions of the tensor.

   :return: Number of dimensions of the tensor
   :rtype: int

.. method:: adnn.TN.device

   Return the device where the tensor is located.

   :return: Device object where the tensor is located
   :rtype: Device

.. method:: adnn.TN.is_cuda

   Check if the tensor is on a CUDA device.

   :return: True if the tensor is on a CUDA device, False otherwise
   :rtype: bool

.. method:: adnn.TN.is_cpu

   Check if the tensor is on a CPU device.

   :return: True if the tensor is on a CPU device, False otherwise
   :rtype: bool

.. method:: adnn.TN.is_leaf

   Check if the tensor is a leaf node.

   :return: True if the tensor is a leaf node, False otherwise
   :rtype: bool

.. method:: adnn.TN.is_floating_point()

   Check if the tensor is of floating point type.

   :return: True if the tensor is of floating point type, False otherwise
   :rtype: bool

.. method:: adnn.TN.is_complex()

   Check if the tensor is of complex type.

   :return: True if the tensor is of complex type, False otherwise
   :rtype: bool

.. method:: adnn.TN.isreal()

   Determine if tensor elements are real numbers.

   :return: Boolean tensor, True indicates the corresponding element is real
   :rtype: adnn.TN

.. method:: adnn.TN.isinf()

   Determine if tensor elements are infinity.

   :return: Boolean tensor, True indicates the corresponding element is infinity
   :rtype: adnn.TN

.. method:: adnn.TN.isnan()

   Determine if tensor elements are NaN (Not a Number).

   :return: Boolean tensor, True indicates the corresponding element is NaN
   :rtype: adnn.TN

.. method:: adnn.TN.conj()

   Return the complex conjugate of the tensor.

   :return: Tensor containing conjugate elements
   :rtype: adnn.TN

.. method:: adnn.TN.size(dim=None)

   Return the size of the tensor.

   :param dim: Dimension index to query, if None return the entire shape
   :type dim: int, optional
   :return: Shape tuple if dim is None, otherwise size of the specified dimension
   :rtype: tuple or int

.. method:: adnn.TN.numel()

   Return the total number of elements in the tensor.

   :return: Number of elements in the tensor
   :rtype: int

.. method:: adnn.TN.is_contiguous()

   Check if the memory layout of the tensor is contiguous.

   :return: True if the tensor is contiguous, False otherwise
   :rtype: bool

Tensor Shape Operations
~~~~~~~~~~~~~~~~~~~~~~~

.. method:: adnn.TN.reshape(*new_shape)

   Return a tensor with the same data but a different shape.

   :param new_shape: New dimensions, supplied separately or as one shape tuple
   :type new_shape: int or tuple of integers
   :return: Tensor with the new shape
   :rtype: adnn.TN

.. method:: adnn.TN.squeeze(dim=None)

   Remove dimensions of size 1 from the tensor shape.

   :param dim: Dimension or dimensions to squeeze; ``None`` removes all singleton dimensions
   :type dim: int or tuple of int, optional
   :return: Tensor with squeezed dimensions
   :rtype: adnn.TN

.. method:: adnn.TN.unsqueeze(dim=None)

   Insert dimensions of size 1 at the specified positions.

   :param dim: Position or positions at which to insert dimensions
   :type dim: int or tuple of int, optional
   :return: Tensor with expanded dimensions
   :rtype: adnn.TN

.. method:: adnn.TN.transpose(dim1, dim2)

   Swap two dimensions of the tensor.

   :param dim1: First dimension to swap
   :type dim1: int
   :param dim2: Second dimension to swap
   :type dim2: int
   :return: Tensor with swapped dimensions
   :rtype: adnn.TN

.. attribute:: adnn.TN.mT

   Matrix transpose, i.e., transpose between the last two dimensions of the tensor.

   For a row vector (1, n), transpose to column vector (n, 1); for a column vector (n, 1), transpose to row vector (1, n).

   :return: Transposed tensor
   :rtype: adnn.TN

.. method:: adnn.TN.contiguous()

   Return a tensor with contiguous memory.

   :return: Tensor with contiguous memory
   :rtype: adnn.TN

.. function:: adnn.index_select(input, dim, index, *, out=None)

   Select entries along ``dim`` using a one-dimensional integer index tensor.

   :param input: Source tensor
   :param dim: Selection dimension; negative dimensions are supported
   :param index: One-dimensional integer index tensor
   :param out: Optional output tensor; automatic differentiation is unsupported when provided
   :return: Tensor with ``dim`` replaced by the selected entries
   :rtype: adnn.TN

.. function:: adnn.gather(input, dim, index, *, sparse_grad=False, out=None)

   Gather elements from the tensor along a specified dimension.

   :param input: Input tensor
   :type input: adnn.TN
   :param dim: Dimension to gather
   :type dim: int
   :param index: Index tensor
   :type index: adnn.TN
   :param sparse_grad: Whether to produce a sparse gradient for input. Not supported in adnn; True raises NotImplementedError.
   :type sparse_grad: bool, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``).
   :type out: adnn.TN, optional
   :return: Gathered tensor
   :rtype: adnn.TN

.. function:: adnn.scatter(input, dim, index, src=None, *, value=None)

   Overwrite elements in a copy of the input along a specified dimension; ``input.scatter(dim, index, src, value=value)`` is also available.

   :param input: Target tensor
   :type input: adnn.TN
   :param dim: Dimension to scatter
   :type dim: int
   :param index: Index tensor
   :type index: adnn.TN
   :param src: Source tensor, mutually exclusive with value
   :type src: adnn.TN, optional
   :param value: Scalar fill value, mutually exclusive with src
   :return: New tensor after writing
   :rtype: adnn.TN

.. function:: adnn.scatter_add(input, dim, index, src)

   Add ``src`` into a copy of the input along a dimension; all sources with duplicate indices are accumulated. The same-named ``TN`` method is also available.

   :param input: Input tensor
   :param dim: Dimension along which to add
   :param index: Index tensor
   :param src: Source tensor
   :return: New tensor after accumulation
   :rtype: adnn.TN

.. function:: adnn.scatter_reduce(input, dim, index, src, reduce, *, include_self=True)

   Perform non-in-place reduction writes along a dimension, including duplicate indices; the same-named ``TN`` method is also available.

   :param input: Input tensor
   :param dim: Reduction dimension
   :param index: Index tensor with the same rank as input
   :param src: Source tensor whose dimensions are at least as large as those of index
   :param reduce: ``sum``, ``prod``, ``mean``, ``amax`` or ``amin``
   :param include_self: Whether to include the original value at each selected target once; unselected positions remain unchanged when False
   :return: New tensor shaped like input, with reverse-mode automatic differentiation and JVP support
   :rtype: adnn.TN

.. function:: adnn.index_put(input, indices, values, accumulate=False)

   Write ``values`` through an index tuple without modifying the input. ``accumulate=False`` overwrites, while True accumulates duplicate indices. ``input.index_put(...)`` is also available; the in-place variant is ``index_put_``.

   :param input: Input tensor
   :param indices: Integer index tensor or tuple of index tensors
   :param values: Values broadcastable to the selected region, with the same dtype as input
   :param accumulate: Whether to accumulate instead of overwrite
   :return: New tensor after writing, with gradients and JVP for input and values
   :rtype: adnn.TN

.. function:: adnn.index_copy(input, dim, index, source, *, out=None)

   Overwrite positions selected by a 1-D index along ``dim`` with ``source``. The same-named ``TN`` method is available without ``out``.

   :param input: Input tensor
   :param dim: Write dimension
   :param index: One-dimensional integer index tensor
   :param source: Source tensor shaped like the selected region
   :param out: Optional output tensor; automatic differentiation is unsupported when provided
   :return: New tensor after overwriting
   :rtype: adnn.TN

.. function:: adnn.index_add(input, dim, index, source, *, alpha=1, out=None)

   Add ``alpha * source`` to positions selected by a 1-D index along ``dim``, accumulating duplicate indices. The same-named ``TN`` method is available without ``out``.

   :param input: Input tensor
   :param dim: Write dimension
   :param index: One-dimensional integer index tensor
   :param source: Source tensor
   :param alpha: Multiplier for source
   :param out: Optional output tensor; automatic differentiation is unsupported when provided
   :return: New tensor after accumulation
   :rtype: adnn.TN

.. function:: adnn.index_fill(input, dim, index, value)

   Fill positions selected by a 1-D index along ``dim`` with a scalar or 0-d tensor ``value``. The same-named ``TN`` method is also available.

   :param input: Input tensor
   :param dim: Write dimension
   :param index: One-dimensional integer index tensor
   :param value: Scalar or 0-d tensor with the same dtype as input
   :return: New tensor after filling, with gradient and JVP support
   :rtype: adnn.TN

.. function:: adnn.index_reduce(input, dim, index, source, reduce, *, include_self=True, out=None)

   Perform non-in-place reductions with a 1-D index along ``dim``; floating-point inputs only. The same-named ``TN`` method is available without ``out``.

   :param input: Input tensor
   :param dim: Reduction dimension
   :param index: One-dimensional integer index tensor
   :param source: Source tensor with the shape required by the indexing rules
   :param reduce: ``prod``, ``mean``, ``amax`` or ``amin``
   :param include_self: Whether to include the original value at each selected target once
   :param out: Optional output tensor; automatic differentiation is unsupported when provided
   :return: New tensor shaped like input, with reverse-mode automatic differentiation and JVP support
   :rtype: adnn.TN

.. function:: adnn.put(input, index, source, accumulate=False)

   Write ``source`` into row-major flattened positions and restore the input shape. Supports overwrite or accumulation with duplicate indices; the same-named ``TN`` method is also available.

   :param input: Input tensor
   :param index: Integer indices into the flattened input
   :param source: Source tensor broadcastable to the index shape
   :param accumulate: Whether to accumulate instead of overwrite
   :return: New tensor shaped like input
   :rtype: adnn.TN

.. function:: adnn.select_scatter(input, src, dim, index)

   Write ``src`` without modifying the input into the positions corresponding to ``input.select(dim, index)``; the same-named ``TN`` method is also available.

   :param input: Input tensor
   :param src: Source tensor shaped like the selected slice
   :param dim: Selection dimension
   :param index: Integer position; negative indices are supported
   :return: New tensor shaped like input
   :rtype: adnn.TN

.. function:: adnn.slice_scatter(input, src, dim=0, start=None, end=None, step=1, *, out=None)

   Write ``src`` without modifying the input into a slice along the specified dimension; the same-named ``TN`` method is also available.

   :param input: Input tensor
   :param src: Source tensor shaped like the target slice
   :param dim: Slice dimension
   :param start: Slice start, defaulting to None
   :param end: Slice end, defaulting to None
   :param step: Slice step, defaulting to 1
   :param out: Optional output tensor; automatic differentiation is unsupported when provided
   :return: New tensor shaped like input
   :rtype: adnn.TN

.. function:: adnn.masked_scatter(input, mask, source)

   Write source elements through a boolean mask without modifying the input. ``input`` and ``mask`` can broadcast in either direction and the result uses the broadcast shape. ``source`` is consumed in row-major order and may contain excess elements. The same-named ``TN`` method is also available.

   :param input: Input tensor
   :param mask: Broadcastable boolean mask
   :param source: Source tensor with at least as many elements as there are True mask entries
   :return: New tensor after writing, with gradients and JVP for input and source
   :rtype: adnn.TN

.. function:: adnn.masked_select(input, mask, *, out=None)

   Return a one-dimensional tensor containing elements selected by a broadcastable boolean mask.

   :param input: Source tensor
   :param mask: Boolean mask broadcastable to ``input``
   :param out: Optional output tensor; automatic differentiation is unsupported when provided
   :return: Selected elements in row-major order
   :rtype: adnn.TN

.. function:: adnn.take(input, index)

   Select elements from the row-major flattened input.

   :param input: Source tensor
   :param index: Integer index tensor of any shape; negative indices are supported
   :return: Tensor with the same shape as ``index``
   :rtype: adnn.TN

.. function:: adnn.setat(input, index, val)

   Return a copy with ``input[index] = val`` applied using NumPy-style indices.

   :param input: Input tensor
   :param index: Integer, slice, integer array, boolean mask, or a tuple thereof
   :param val: Value broadcastable to the selected region
   :return: New tensor after assignment
   :rtype: adnn.TN

.. function:: adnn.addat(input, index, val)

   Return a copy with ``input[index] += val`` applied; repeated indices accumulate.

   :param input: Input tensor
   :param index: NumPy-style index or index tuple
   :param val: Value broadcastable to the selected region
   :return: New tensor after addition
   :rtype: adnn.TN

.. function:: adnn.subat(input, index, val)

   Return a copy with ``input[index] -= val`` applied; repeated indices accumulate.

   :param input: Input tensor
   :param index: NumPy-style index or index tuple
   :param val: Value broadcastable to the selected region
   :return: New tensor after subtraction
   :rtype: adnn.TN

.. function:: adnn.mulat(input, index, val)

   Return a copy with ``input[index] *= val`` applied; repeated indices accumulate multiplicatively.

   :param input: Input tensor
   :param index: NumPy-style index or index tuple
   :param val: Value broadcastable to the selected region
   :return: New tensor after multiplication
   :rtype: adnn.TN

.. function:: adnn.divat(input, index, val)

   Return a copy with ``input[index] /= val`` applied; repeated indices accumulate the division.

   :param input: Input tensor
   :param index: NumPy-style index or index tuple
   :param val: Value broadcastable to the selected region
   :return: New tensor after division
   :rtype: adnn.TN

.. function:: adnn.powat(input, index, val)

   Return a copy with ``input[index] **= val`` applied using NumPy-style indices.

   :param input: Input tensor
   :param index: NumPy-style index or index tuple
   :param val: Exponent broadcastable to the selected region
   :return: New tensor after exponentiation
   :rtype: adnn.TN

.. function:: adnn.floordivat(input, index, val)

   Apply non-in-place floor division using NumPy-style indices. The same-named ``TN`` method and the in-place ``floordivat_`` variant are also available. This operation is not differentiable.

   :param input: Input tensor
   :param index: Integer, slice, integer array, boolean mask or a tuple thereof
   :param val: Right-hand value broadcastable to the selected region
   :return: New tensor after the operation
   :rtype: adnn.TN

.. function:: adnn.modat(input, index, val)

   Apply non-in-place remainder reduction using NumPy-style indices. The same-named ``TN`` method and the in-place ``modat_`` variant are also available.

   :param input: Input tensor
   :param index: Integer, slice, integer array, boolean mask or a tuple thereof
   :param val: Right-hand value broadcastable to the selected region
   :return: New tensor after the operation, with gradient and JVP support
   :rtype: adnn.TN

.. function:: adnn.maxat(input, index, val)

   Perform a non-in-place maximum reduction using NumPy-style indices. For duplicate targets, the original value and all source values participate in the reduction. The same-named ``TN`` method is also available.

   :param input: Input tensor
   :param index: Integer, slice, integer array, boolean mask or a tuple thereof
   :param val: Right-hand value participating in the maximum reduction
   :return: New reduced tensor, with gradient and JVP support; complex tensors are unsupported
   :rtype: adnn.TN

.. function:: adnn.minat(input, index, val)

   Perform a non-in-place minimum reduction using NumPy-style indices. For duplicate targets, the original value and all source values participate in the reduction. The same-named ``TN`` method is also available.

   :param input: Input tensor
   :param index: Integer, slice, integer array, boolean mask or a tuple thereof
   :param val: Right-hand value participating in the minimum reduction
   :return: New reduced tensor, with gradient and JVP support; complex tensors are unsupported
   :rtype: adnn.TN

.. function:: adnn.broadcast_to(input, size)

   Broadcast the tensor to a new shape.

   :param input: Input tensor
   :type input: adnn.TN
   :param size: Target shape
   :type size: tuple of integers
   :return: Broadcasted tensor
   :rtype: adnn.TN

.. function:: adnn.flip(input, dims)

   Reverse the order of elements along specified dimensions.

   :param input: Input tensor
   :type input: adnn.TN
   :param dims: Dimensions to flip
   :type dims: list or tuple of int
   :return: Flipped tensor
   :rtype: adnn.TN

.. function:: adnn.unfold(tensor_obj, dimension, size, step=None)

   Return all sliding windows of length ``size`` along ``dimension``, appending the window dimension at the end.

   :param tensor_obj: Input tensor
   :param dimension: Dimension from which windows are taken
   :param size: Window length
   :param step: Distance between window starts; defaults to ``size``
   :return: Tensor of sliding windows
   :rtype: adnn.TN

.. function:: adnn.fold(tensor_obj, dimension, size, step=None, output_size=None)

   Combine sliding windows produced by :func:`adnn.unfold`, summing overlapping values.

   :param tensor_obj: Unfolded tensor whose last dimension contains window elements
   :param dimension: Window-index dimension to fold
   :param size: Window length
   :param step: Distance between window starts; defaults to ``size``
   :param output_size: Size of the restored dimension; inferred from the windows when omitted
   :return: Folded tensor
   :rtype: adnn.TN

.. function:: adnn.split(input, split_size_or_sections, dim=0)

   Split a tensor into multiple sub-tensors.

   :param input: Input tensor
   :type input: adnn.TN
   :param split_size_or_sections: Size of each section or a list of section sizes
   :type split_size_or_sections: int or list of integers
   :param dim: Dimension along which to split
   :type dim: int, optional
   :return: List of tensors
   :rtype: List of adnn.TN

.. function:: adnn.stack(tensors, dim=0)

   Stack tensors along a new dimension.

   :param tensors: Sequence of tensors to stack
   :type tensors: Sequence of adnn.TN
   :param dim: Dimension to insert
   :type dim: int, optional
   :return: Stacked tensor
   :rtype: adnn.TN

.. function:: adnn.cat(tensors, dim=0)

   Concatenate tensors along an existing dimension.

   :param tensors: Sequence of tensors to concatenate
   :type tensors: Sequence of adnn.TN
   :param dim: Dimension along which to concatenate
   :type dim: int, optional
   :return: Concatenated tensor
   :rtype: adnn.TN

.. function:: adnn.concatenate(tensors, dim=0)

   Concatenate tensors along an existing dimension.

   :param tensors: Sequence of tensors to concatenate
   :type tensors: Sequence of adnn.TN
   :param dim: Dimension along which to concatenate
   :type dim: int, optional
   :return: Concatenated tensor
   :rtype: adnn.TN

.. function:: adnn.vstack(tensors)

   Stack tensors vertically (row-wise).

   :param tensors: Sequence of tensors to stack
   :type tensors: Sequence of adnn.TN
   :return: Vertically stacked tensor
   :rtype: adnn.TN

.. function:: adnn.hstack(tensors)

   Stack tensors horizontally (column-wise).

   :param tensors: Sequence of tensors to stack
   :type tensors: Sequence of adnn.TN
   :return: Horizontally stacked tensor
   :rtype: adnn.TN

.. function:: adnn.dstack(tensors)

   Stack tensors in depth (along dimension 2).

   1D tensors are first reshaped to (1, N, 1), 2D tensors are reshaped to (M, N, 1), then stacked along dimension 2.

   :param tensors: Sequence of tensors to stack
   :type tensors: Sequence of adnn.TN
   :return: Depth-stacked tensor
   :rtype: adnn.TN

.. function:: adnn.tensor_split(input, indices_or_sections, dim=0)

   Split a tensor into multiple sub-tensors along a specified dimension.

   When ``indices_or_sections`` is an integer, it specifies the number of sections to split the tensor into.
   When ``indices_or_sections`` is a list, it specifies the indices at which to split.

   :param input: Input tensor
   :type input: adnn.TN
   :param indices_or_sections: Split parameter (number of sections or list of indices)
   :type indices_or_sections: int or list[int]
   :param dim: Dimension along which to split, defaults to 0
   :type dim: int, optional
   :return: Tuple of split tensors
   :rtype: tuple[adnn.TN, ...]

.. function:: adnn.vsplit(input, indices_or_sections)

   Split a tensor vertically (along dimension 0).

   Splits the tensor along dimension 0 (vertical direction) into multiple sub-tensors.

   :param input: Input tensor
   :type input: adnn.TN
   :param indices_or_sections: Split parameter (number of sections or list of indices)
   :type indices_or_sections: int or list[int]
   :return: Tuple of split tensors
   :rtype: tuple[adnn.TN, ...]

.. function:: adnn.hsplit(input, indices_or_sections)

   Split a tensor horizontally (along dimension 1).

   Splits the tensor along dimension 1 (horizontal direction) into multiple sub-tensors.

   :param input: Input tensor
   :type input: adnn.TN
   :param indices_or_sections: Split parameter (number of sections or list of indices)
   :type indices_or_sections: int or list[int]
   :return: Tuple of split tensors
   :rtype: tuple[adnn.TN, ...]

.. function:: adnn.dsplit(input, indices_or_sections)

   Split a tensor in depth (along dimension 2).

   Splits a 3D+ tensor along dimension 2 (depth direction) into multiple sub-tensors.

   :param input: Input tensor (at least 3D)
   :type input: adnn.TN
   :param indices_or_sections: Split parameter (number of sections or list of indices)
   :type indices_or_sections: int or list[int]
   :return: Tuple of split tensors
   :rtype: tuple[adnn.TN, ...]

Tensor Operators
~~~~~~~~~~~~~~~~

The adnn framework supports a rich set of tensor operators, including arithmetic operators, comparison operators, bitwise operators, and in-place operators. These operators can directly act on tensor objects, support automatic differentiation, and follow Python's operator precedence rules.

Arithmetic Operators
````````````````````

.. method:: __add__(right_obj)

   Tensor addition operator, equivalent to `+`.

   :param right_obj: Another tensor or scalar value
   :type right_obj: adnn.TN or int or float or complex
   :return: Addition result tensor
   :rtype: adnn.TN

.. method:: __radd__(left_obj)

   Reverse tensor addition operator, used when the left operand is not a tensor.

   :param left_obj: Non-tensor left operand
   :type left_obj: int or float or complex
   :return: Addition result tensor
   :rtype: adnn.TN

.. method:: __sub__(right_obj)

   Tensor subtraction operator, equivalent to `-`.

   :param right_obj: Another tensor or scalar value
   :type right_obj: adnn.TN or int or float or complex
   :return: Subtraction result tensor
   :rtype: adnn.TN

.. method:: __rsub__(left_obj)

   Reverse tensor subtraction operator, used when the left operand is not a tensor.

   :param left_obj: Non-tensor left operand
   :type left_obj: int or float or complex
   :return: Subtraction result tensor
   :rtype: adnn.TN

.. method:: __mul__(right_obj)

   Tensor multiplication operator, equivalent to `*`.

   :param right_obj: Another tensor or scalar value
   :type right_obj: adnn.TN or int or float or complex
   :return: Multiplication result tensor
   :rtype: adnn.TN

.. method:: __rmul__(left_obj)

   Reverse tensor multiplication operator, used when the left operand is not a tensor.

   :param left_obj: Non-tensor left operand
   :type left_obj: int or float or complex
   :return: Multiplication result tensor
   :rtype: adnn.TN

.. method:: __matmul__(right_obj)

   Tensor matrix multiplication operator, equivalent to `@`.

   :param right_obj: Another tensor
   :type right_obj: adnn.TN
   :return: Matrix multiplication result tensor
   :rtype: adnn.TN
   :raises RuntimeError: If either operand is a scalar

.. method:: __rmatmul__(left_obj)

   Reverse tensor matrix multiplication operator, used when the left operand is not a tensor.

   :param left_obj: Non-tensor left operand
   :type left_obj: int or float or complex
   :return: Matrix multiplication result tensor
   :rtype: adnn.TN

.. method:: __truediv__(right_obj)

   Tensor division operator, equivalent to `/`.

   :param right_obj: Another tensor or scalar value
   :type right_obj: adnn.TN or int or float or complex
   :return: Division result tensor
   :rtype: adnn.TN

.. method:: __rtruediv__(left_obj)

   Reverse tensor division operator, used when the left operand is not a tensor.

   :param left_obj: Non-tensor left operand
   :type left_obj: int or float or complex
   :return: Division result tensor
   :rtype: adnn.TN

.. method:: __pow__(right_obj)

   Tensor power operator, equivalent to `**`.

   :param right_obj: Exponent tensor or scalar value
   :type right_obj: adnn.TN or int or float or complex
   :return: Power operation result tensor
   :rtype: adnn.TN

.. method:: __rpow__(left_obj)

   Reverse tensor power operator, used when the left operand is not a tensor.

   :param left_obj: Non-tensor left operand
   :type left_obj: int or float or complex
   :return: Power operation result tensor
   :rtype: adnn.TN

.. method:: __pos__()

   Tensor unary plus operator, equivalent to `+`.

   :return: Original tensor
   :rtype: adnn.TN

.. method:: __neg__()

   Tensor unary minus operator, equivalent to `-`.

   :return: Negated result tensor
   :rtype: adnn.TN

Comparison Operators
````````````````````

.. method:: __lt__(other)

   Tensor less than operator, equivalent to `<`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int or float or complex
   :return: Boolean result tensor
   :rtype: adnn.TN
   :raises TypeError: If other is None

.. method:: __le__(other)

   Tensor less than or equal operator, equivalent to `<=`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int or float or complex
   :return: Boolean result tensor
   :rtype: adnn.TN
   :raises TypeError: If other is None

.. method:: __gt__(other)

   Tensor greater than operator, equivalent to `>`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int or float or complex
   :return: Boolean result tensor
   :rtype: adnn.TN
   :raises TypeError: If other is None

.. method:: __ge__(other)

   Tensor greater than or equal operator, equivalent to `>=`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int or float or complex
   :return: Boolean result tensor
   :rtype: adnn.TN
   :raises TypeError: If other is None

.. method:: __eq__(other)

   Tensor equality operator, equivalent to `==`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int or float or complex
   :return: Boolean result tensor
   :rtype: adnn.TN

.. method:: __ne__(other)

   Tensor inequality operator, equivalent to `!=`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int or float or complex
   :return: Boolean result tensor
   :rtype: adnn.TN

Bitwise Operators
`````````````````

.. method:: __and__(other)

   Tensor bitwise AND operator, equivalent to `&`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int
   :return: Bitwise AND result tensor
   :rtype: adnn.TN

.. method:: __or__(other)

   Tensor bitwise OR operator, equivalent to `|`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int
   :return: Bitwise OR result tensor
   :rtype: adnn.TN

.. method:: __xor__(other)

   Tensor bitwise XOR operator, equivalent to `^`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int
   :return: Bitwise XOR result tensor
   :rtype: adnn.TN

.. method:: __invert__()

   Tensor bitwise NOT operator, equivalent to `~`.

   :return: Bitwise NOT result tensor
   :rtype: adnn.TN

.. method:: __lshift__(other)

   Tensor left shift operator, equivalent to `<<`.

   :param other: Number of bits to shift
   :type other: adnn.TN or int
   :return: Left shift result tensor
   :rtype: adnn.TN

.. method:: __rshift__(other)

   Tensor right shift operator, equivalent to `>>`.

   :param other: Number of bits to shift
   :type other: adnn.TN or int
   :return: Right shift result tensor
   :rtype: adnn.TN

.. method:: __rand__(other)

   Reflected tensor bitwise AND operator, equivalent to `other & tensor` (invoked when the left operand is a scalar).

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int
   :return: Bitwise AND result tensor
   :rtype: adnn.TN

.. method:: __ror__(other)

   Reflected tensor bitwise OR operator, equivalent to `other | tensor`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int
   :return: Bitwise OR result tensor
   :rtype: adnn.TN

.. method:: __rxor__(other)

   Reflected tensor bitwise XOR operator, equivalent to `other ^ tensor`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int
   :return: Bitwise XOR result tensor
   :rtype: adnn.TN

.. method:: __rlshift__(other)

   Reflected tensor left shift operator, equivalent to `other << tensor`.

   :param other: Number of bits to shift
   :type other: adnn.TN or int
   :return: Left shift result tensor
   :rtype: adnn.TN

.. method:: __rrshift__(other)

   Reflected tensor right shift operator, equivalent to `other >> tensor`.

   :param other: Number of bits to shift
   :type other: adnn.TN or int
   :return: Right shift result tensor
   :rtype: adnn.TN

In-place Operators
``````````````````

.. method:: __iadd__(other)

   Tensor in-place addition operator, equivalent to `+=`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int or float or complex
   :return: In-place modified tensor
   :rtype: adnn.TN
   :raises RuntimeError: If the tensor is a leaf node that requires gradients

.. method:: __isub__(other)

   Tensor in-place subtraction operator, equivalent to `-=`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int or float or complex
   :return: In-place modified tensor
   :rtype: adnn.TN
   :raises RuntimeError: If the tensor is a leaf node that requires gradients

.. method:: __imul__(other)

   Tensor in-place multiplication operator, equivalent to `*=`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int or float or complex
   :return: In-place modified tensor
   :rtype: adnn.TN
   :raises RuntimeError: If the tensor is a leaf node that requires gradients

.. method:: __itruediv__(other)

   Tensor in-place division operator, equivalent to `/=`.

   :param other: Another tensor or scalar value
   :type other: adnn.TN or int or float or complex
   :return: In-place modified tensor
   :rtype: adnn.TN
   :raises RuntimeError: If the tensor is a leaf node that requires gradients

.. method:: __ipow__(other)

   Tensor in-place power operator, equivalent to `**=`.

   :param other: Exponent tensor or scalar value
   :type other: adnn.TN or int or float or complex
   :return: In-place modified tensor
   :rtype: adnn.TN
   :raises RuntimeError: If the tensor is a leaf node that requires gradients

Mathematical Operations
~~~~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.add(x, y, *, alpha=1)

   Element-wise addition, equivalent to ``x + alpha * y``; the ``x + y``
   operator calls this function internally.

   :param x: Left operand (tensor, array, sequence, or scalar)
   :param y: Right operand (tensor, array, sequence, or scalar)
   :param alpha: Multiplier of the right operand, keyword-only, defaults to 1
   :return: Element-wise sum
   :rtype: adnn.TN

.. function:: adnn.sub(x, y, *, alpha=1)

   Element-wise subtraction, equivalent to ``x - alpha * y``; the ``x - y``
   operator calls this function internally.

   :param x: Minuend (tensor, array, sequence, or scalar)
   :param y: Subtrahend (tensor, array, sequence, or scalar)
   :param alpha: Multiplier of the subtrahend, keyword-only, defaults to 1
   :return: Element-wise difference
   :rtype: adnn.TN

.. function:: adnn.mul(x, y)

   Element-wise multiplication, equivalent to ``x * y``.

   :param x: Left operand (tensor, array, sequence, or scalar)
   :param y: Right operand (tensor, array, sequence, or scalar)
   :return: Element-wise product
   :rtype: adnn.TN

.. function:: adnn.div(x, y)

   Element-wise true division, equivalent to ``x / y``.

   :param x: Dividend (tensor, array, sequence, or scalar)
   :param y: Divisor (tensor, array, sequence, or scalar)
   :return: Element-wise quotient
   :rtype: adnn.TN

.. function:: adnn.floor_divide(x, y)

   Element-wise floor division, equivalent to ``x // y``. As in PyTorch, this
   operation does not provide a backward gradient.

   :param x: Dividend (tensor, array, sequence, or scalar)
   :param y: Divisor (tensor, array, sequence, or scalar)
   :return: Element-wise floor division result
   :rtype: adnn.TN

.. function:: adnn.remainder(x, y)

   Element-wise remainder, equivalent to ``x % y``; the sign of the result follows
   the divisor.

   :param x: Dividend (tensor, array, sequence, or scalar)
   :param y: Divisor (tensor, array, sequence, or scalar)
   :return: Element-wise remainder
   :rtype: adnn.TN

.. function:: adnn.matmul(x, y)

   Matrix multiplication of two tensors.

   :param x: First tensor
   :type x: adnn.TN
   :param y: Second tensor
   :type y: adnn.TN
   :return: Matrix product of the tensors
   :rtype: adnn.TN

.. function:: adnn.dot(x, y)

   Calculate the dot product of two tensors.

   :param x: First tensor
   :type x: adnn.TN
   :param y: Second tensor
   :type y: adnn.TN
   :return: Dot product result
   :rtype: adnn.TN

.. function:: adnn.outer(x, y)

   Calculate the outer product of two tensors.

   :param x: First tensor
   :type x: adnn.TN
   :param y: Second tensor
   :type y: adnn.TN
   :return: Outer product result
   :rtype: adnn.TN

.. function:: adnn.batch_outer(x, y)

   Compute outer products between vectors in the last dimensions of batched inputs.

   :param x: Tensor of shape ``(..., M)``
   :type x: adnn.TN
   :param y: Tensor of shape ``(..., N)`` with batch dimensions matching ``x``
   :type y: adnn.TN
   :return: Batch outer product of shape ``(..., M, N)``
   :rtype: adnn.TN

.. function:: adnn.einsum(equation, *operands)

   Compute tensor operations using Einstein summation convention.

   :param equation: Einstein summation equation string, e.g., "ij,jk->ik"
   :type equation: str
   :param operands: Input tensor sequence
   :type operands: adnn.TN
   :return: Result tensor
   :rtype: adnn.TN
   :raises ValueError: If equation format is invalid or tensor dimensions don't match

.. function:: adnn.trace(input)

   Return the sum of the elements of the diagonal of the input 2-D matrix.

   :param input: Input 2-D tensor
   :type input: adnn.TN
   :return: Scalar tensor with sum of diagonal elements
   :rtype: adnn.TN
   :raises ValueError: If input is not a 2-D tensor

.. function:: adnn.kron(input, other, *, out=None)

   Compute the Kronecker product of input and other.

   :param input: First input tensor
   :type input: adnn.TN
   :param other: Second input tensor
   :type other: adnn.TN
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``).
   :type out: adnn.TN, optional
   :return: Kronecker product result tensor
   :rtype: adnn.TN
   :raises ValueError: If the two tensors have different number of dimensions

.. function:: adnn.sum(x, dim=None, keepdim=False)

   Calculate the sum of elements across dimensions.

   :param x: Input tensor
   :type x: adnn.TN
   :param dim: Dimensions to sum
   :type dim: int or tuple of integers, optional
   :param keepdim: Whether to keep the reduced dimensions
   :type keepdim: bool, optional
   :return: Sum of elements
   :rtype: adnn.TN

.. function:: adnn.logsumexp(x, dim=None, keepdim=False)

   Calculate ``log(sum(exp(x)))`` with a numerically stable max-shift. Both real
   and complex inputs are supported.

   :param x: Input tensor
   :type x: adnn.TN
   :param dim: Dimensions to reduce; ``None`` reduces all elements
   :type dim: int or tuple of integers, optional
   :param keepdim: Whether to keep the reduced dimensions
   :type keepdim: bool, optional
   :return: Log-sum-exp of elements
   :rtype: adnn.TN

.. function:: adnn.prod(x, dim=None, keepdim=False)

   Calculate the product of elements across dimensions.

   :param x: Input tensor
   :type x: adnn.TN
   :param dim: Dimensions to multiply
   :type dim: int or tuple of integers, optional
   :param keepdim: Whether to keep the reduced dimensions
   :type keepdim: bool, optional
   :return: Product of elements
   :rtype: adnn.TN

.. function:: adnn.mean(x, dim=None, keepdim=False)

   Calculate the mean of elements across dimensions.

   :param x: Input tensor
   :type x: adnn.TN
   :param dim: Dimensions to average
   :type dim: int or tuple of integers, optional
   :param keepdim: Whether to keep the reduced dimensions
   :type keepdim: bool, optional
   :return: Mean of elements
   :rtype: adnn.TN

.. function:: adnn.var(x, dim=None, unbiased=True, keepdim=False)

   Calculate the variance of elements across dimensions.

   :param x: Input tensor
   :type x: adnn.TN
   :param dim: Dimensions to calculate variance
   :type dim: int or tuple of integers, optional
   :param unbiased: Whether to use unbiased estimation
   :type unbiased: bool, optional
   :param keepdim: Whether to keep the reduced dimensions
   :type keepdim: bool, optional
   :return: Variance of elements
   :rtype: adnn.TN

.. function:: adnn.std(x, dim=None, unbiased=True, keepdim=False)

   Calculate the standard deviation of elements across dimensions.

   :param x: Input tensor
   :type x: adnn.TN
   :param dim: Dimensions to calculate standard deviation
   :type dim: int or tuple of integers, optional
   :param unbiased: Whether to use unbiased estimation
   :type unbiased: bool, optional
   :param keepdim: Whether to keep the reduced dimensions
   :type keepdim: bool, optional
   :return: Standard deviation of elements
   :rtype: adnn.TN

.. function:: adnn.max(x, dim=None, keepdim=False, *, out=None)

   Calculate the maximum value of elements across dimensions.

   :param x: Input tensor
   :type x: adnn.TN
   :param dim: Dimension to find maximum
   :type dim: int, optional
   :param keepdim: Whether to keep the reduced dimensions
   :type keepdim: bool, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``). When dim is None, pass a single tensor; otherwise pass a (values, indices) tuple.
   :type out: adnn.TN or tuple of adnn.TN, optional
   :return: Maximum value
   :rtype: adnn.TN

.. function:: adnn.min(x, dim=None, keepdim=False, *, out=None)

   Calculate the minimum value of elements across dimensions.

   :param x: Input tensor
   :type x: adnn.TN
   :param dim: Dimension to find minimum
   :type dim: int, optional
   :param keepdim: Whether to keep the reduced dimensions
   :type keepdim: bool, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``). When dim is None, pass a single tensor; otherwise pass a (values, indices) tuple.
   :type out: adnn.TN or tuple of adnn.TN, optional
   :return: Minimum value
   :rtype: adnn.TN

.. method:: adnn.TN.argmax(dim=None, keepdim=False)

   Return the indices of maximum values across dimensions.

   :param dim: Dimension to reduce; ``None`` returns the index into the flattened tensor
   :type dim: int, optional
   :param keepdim: Whether to keep the reduced dimension
   :type keepdim: bool, optional
   :return: Indices of maximum values
   :rtype: adnn.TN

.. method:: adnn.TN.argmin(dim=None, keepdim=False)

   Return the indices of minimum values across dimensions.

   :param dim: Dimension to reduce; ``None`` returns the index into the flattened tensor
   :type dim: int, optional
   :param keepdim: Whether to keep the reduced dimension
   :type keepdim: bool, optional
   :return: Indices of minimum values
   :rtype: adnn.TN

.. function:: adnn.neg(x)

   Element-wise negation, equivalent to ``-x``.

   Boolean tensors are not supported (raises ``NotImplementedError``); unsigned integer
   types wrap around modulo the bit width and keep their dtype.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Element-wise negation
   :rtype: adnn.TN

.. function:: adnn.neg_(x)

   In-place negation (equivalent to ``torch.neg_``): modifies the input tensor directly
   and returns it.

   :param x: Input tensor
   :type x: adnn.TN
   :return: The modified input tensor (same object as the input)
   :rtype: adnn.TN
   :raises RuntimeError: If the input is a leaf tensor that requires grad
   :raises NotImplementedError: If the input is a boolean tensor

.. function:: adnn.positive(x)

   Element-wise positive, returns the input tensor itself, equivalent to ``+x``.

   :param x: Input tensor
   :type x: adnn.TN
   :return: The input tensor
   :rtype: adnn.TN

.. function:: adnn.abs_(x)

   In-place absolute value (equivalent to ``torch.abs_``): modifies the input tensor
   directly and returns it.

   :param x: Input tensor
   :type x: adnn.TN
   :return: The modified input tensor (same object as the input)
   :rtype: adnn.TN
   :raises RuntimeError: If the input is a leaf tensor that requires grad, or a complex tensor
   :raises NotImplementedError: If the input is a boolean tensor

.. function:: adnn.abs(x)

   Calculate the absolute value of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Absolute value of each element
   :rtype: adnn.TN

.. function:: adnn.sqrt(x)

   Calculate the square root of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Square root of each element
   :rtype: adnn.TN

.. function:: adnn.pow(input, exponent)

   Raise each element to a power.

   :param input: Input tensor
   :type input: adnn.TN
   :param exponent: Exponent value
   :type exponent: adnn.TN or scalar
   :return: Power of the input tensor
   :rtype: adnn.TN

.. function:: adnn.log(x)

   Calculate the natural logarithm of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Natural logarithm of each element
   :rtype: adnn.TN

.. function:: adnn.log1p(x)

   Calculate the natural logarithm of each element plus one.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Natural logarithm of each element plus one
   :rtype: adnn.TN

.. function:: adnn.log2(x)

   Calculate the base-2 logarithm of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Base-2 logarithm of each element
   :rtype: adnn.TN

.. function:: adnn.log10(x)

   Calculate the base-10 logarithm of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Base-10 logarithm of each element
   :rtype: adnn.TN

.. function:: adnn.exp(x)

   Calculate the exponential of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Exponential of each element
   :rtype: adnn.TN

.. function:: adnn.exp2(x)

   Calculate 2 raised to the power of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: 2 raised to the power of each element
   :rtype: adnn.TN

.. function:: adnn.square(x)

   Calculate the square of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Square of each element
   :rtype: adnn.TN

.. function:: adnn.sin(x)

   Calculate the sine of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Sine of each element
   :rtype: adnn.TN

.. function:: adnn.cos(x)

   Calculate the cosine of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Cosine of each element
   :rtype: adnn.TN

.. function:: adnn.tan(x)

   Calculate the tangent of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Tangent of each element
   :rtype: adnn.TN

.. function:: adnn.cot(x)

   Calculate the cotangent of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Cotangent of each element
   :rtype: adnn.TN

.. function:: adnn.sec(x)

   Calculate the secant of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Secant of each element
   :rtype: adnn.TN

.. function:: adnn.csc(x)

   Calculate the cosecant of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Cosecant of each element
   :rtype: adnn.TN

.. function:: adnn.asin(x)

   Calculate the arcsine of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Arcsine of each element
   :rtype: adnn.TN

.. function:: adnn.arcsin(x)

   Alias of :func:`adnn.asin`.

   :param x: Input tensor
   :return: Arcsine of each element
   :rtype: adnn.TN

.. function:: adnn.acos(x)

   Calculate the arccosine of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Arccosine of each element
   :rtype: adnn.TN

.. function:: adnn.arccos(x)

   Alias of :func:`adnn.acos`.

   :param x: Input tensor
   :return: Arccosine of each element
   :rtype: adnn.TN

.. function:: adnn.atan(x)

   Calculate the arctangent of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Arctangent of each element
   :rtype: adnn.TN

.. function:: adnn.arctan(x)

   Alias of :func:`adnn.atan`.

   :param x: Input tensor
   :return: Arctangent of each element
   :rtype: adnn.TN

.. function:: adnn.asinh(x)

   Calculate the inverse hyperbolic sine of each element (alias of ``arcsinh``).

   :param x: Input tensor
   :type x: adnn.TN
   :return: Inverse hyperbolic sine of each element
   :rtype: adnn.TN

.. function:: adnn.acosh(x)

   Calculate the inverse hyperbolic cosine of each element (alias of ``arccosh``).

   :param x: Input tensor
   :type x: adnn.TN
   :return: Inverse hyperbolic cosine of each element
   :rtype: adnn.TN

.. function:: adnn.atanh(x)

   Calculate the inverse hyperbolic tangent of each element (alias of ``arctanh``).

   :param x: Input tensor
   :type x: adnn.TN
   :return: Inverse hyperbolic tangent of each element
   :rtype: adnn.TN

.. function:: adnn.atan2(input, other)

   Calculate the element-wise arctangent of ``input / other``, using the signs of
   both arguments to determine the correct quadrant. Complex inputs are not supported.

   :param input: y-coordinate tensor
   :type input: adnn.TN
   :param other: x-coordinate tensor or scalar
   :type other: adnn.TN or float
   :return: Angle in radians, in the range (-π, π]
   :rtype: adnn.TN

.. function:: adnn.arctan2(input, other)

   Alias of ``atan2``.

   :param input: y-coordinate tensor
   :param other: x-coordinate tensor or scalar
   :return: Angle in radians
   :rtype: adnn.TN

.. function:: adnn.sinh(x)

   Calculate the hyperbolic sine of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Hyperbolic sine of each element
   :rtype: adnn.TN

.. function:: adnn.cosh(x)

   Calculate the hyperbolic cosine of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Hyperbolic cosine of each element
   :rtype: adnn.TN

.. function:: adnn.tanh(x)

   Calculate the hyperbolic tangent of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Hyperbolic tangent of each element
   :rtype: adnn.TN

.. function:: adnn.coth(x)

   Calculate the hyperbolic cotangent of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Hyperbolic cotangent of each element
   :rtype: adnn.TN

.. function:: adnn.sech(x)

   Calculate the hyperbolic secant of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Hyperbolic secant of each element
   :rtype: adnn.TN

.. function:: adnn.csch(x)

   Calculate the hyperbolic cosecant of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Hyperbolic cosecant of each element
   :rtype: adnn.TN

.. function:: adnn.arcsinh(x)

   Calculate the inverse hyperbolic sine of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Inverse hyperbolic sine of each element
   :rtype: adnn.TN

.. function:: adnn.arccosh(x)

   Calculate the inverse hyperbolic cosine of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Inverse hyperbolic cosine of each element
   :rtype: adnn.TN

.. function:: adnn.arctanh(x)

   Calculate the inverse hyperbolic tangent of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Inverse hyperbolic tangent of each element
   :rtype: adnn.TN

.. function:: adnn.ceil(x)

   Round up each element to the smallest integer greater than or equal to the element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Ceil of each element
   :rtype: adnn.TN

.. function:: adnn.floor(x)

   Round down each element to the largest integer less than or equal to the element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Floor of each element
   :rtype: adnn.TN

.. function:: adnn.round(x)

   Round each element to the nearest integer.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Rounded tensor
   :rtype: adnn.TN

.. function:: adnn.trunc(x)

   Truncate the decimal part of each element, returning the integer part.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Truncated tensor
   :rtype: adnn.TN

.. function:: adnn.sign(x)

   Calculate the sign of each element.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Sign of each element
   :rtype: adnn.TN

.. function:: adnn.conj(x)

   Return the element-wise complex conjugate; real inputs are unchanged.

   :param x: Input tensor, array, or scalar
   :return: Complex conjugate of the input
   :rtype: adnn.TN or array or scalar

.. function:: adnn.where(cond, x=None, y=None)

   Select elements from x or y based on condition.

   :param cond: Condition tensor
   :type cond: adnn.TN
   :param x: Tensor to select when condition is True
   :type x: adnn.TN, optional
   :param y: Tensor to select when condition is False
   :type y: adnn.TN, optional
   :return: Tensor composed of elements selected from x or y
   :rtype: adnn.TN

.. function:: adnn.clamp(x, min=None, max=None, out=None)

   Clamp all elements within a specified range.

   :param x: Input tensor
   :type x: adnn.TN
   :param min: Minimum value
   :type min: float, optional
   :param max: Maximum value
   :type max: float, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``).
   :type out: adnn.TN, optional
   :return: Tensor with elements clamped within the specified range
   :rtype: adnn.TN

.. function:: adnn.clamp_(input, min=None, max=None)

   Clamp all elements in place to the range ``[min, max]`` and return ``input``.

   :param input: Input tensor to modify
   :param min: Lower bound, or ``None`` for no lower bound
   :param max: Upper bound, or ``None`` for no upper bound
   :return: The modified input tensor
   :rtype: adnn.TN

.. function:: adnn.masked_fill(input, mask, value)

   Fill values according to a mask and return a new tensor without modifying the input; ``input.masked_fill(mask, value)`` is also available.

   :param input: Input tensor
   :type input: adnn.TN
   :param mask: Boolean mask tensor broadcastable to the input shape
   :type mask: adnn.TN
   :param value: Value to fill; a scalar or 0-d tensor
   :type value: scalar or 0-d adnn.TN
   :return: Filled tensor
   :rtype: adnn.TN

.. function:: adnn.maximum(input, other)

   Calculate the element-wise maximum of two tensors.

   :param input: First input tensor
   :type input: adnn.TN
   :param other: Second input tensor
   :type other: adnn.TN
   :return: Tensor composed of element-wise maximum values
   :rtype: adnn.TN

.. function:: adnn.minimum(input, other)

   Calculate the element-wise minimum of two tensors.

   :param input: First input tensor
   :type input: adnn.TN
   :param other: Second input tensor
   :type other: adnn.TN
   :return: Tensor composed of element-wise minimum values
   :rtype: adnn.TN

.. function:: adnn.diagonal(input, offset=0, dim1=0, dim2=1)

   Return the diagonal of the tensor.

   :param input: Input tensor
   :type input: adnn.TN
   :param offset: Offset of the diagonal
   :type offset: int, optional
   :param dim1: First dimension of the diagonal
   :type dim1: int, optional
   :param dim2: Second dimension of the diagonal
   :type dim2: int, optional
   :return: Diagonal of the tensor
   :rtype: adnn.TN

.. function:: adnn.diag(input, offset=0)

   Return the diagonal of a 2D tensor or construct a diagonal matrix.

   :param input: Input tensor
   :type input: adnn.TN
   :param offset: Offset of the diagonal
   :type offset: int, optional
   :return: Diagonal of the tensor or diagonal matrix
   :rtype: adnn.TN

.. function:: adnn.fill_diagonal(input, value, offset=0, dim1=-2, dim2=-1)

   Fill the diagonal of the tensor with a specified value.

   :param input: Input tensor
   :type input: adnn.TN
   :param value: Value to fill the diagonal
   :type value: scalar
   :param offset: Offset of the diagonal
   :type offset: int, optional
   :param dim1: First dimension of the diagonal
   :type dim1: int, optional
   :param dim2: Second dimension of the diagonal
   :type dim2: int, optional
   :return: Tensor with filled diagonal
   :rtype: adnn.TN

.. function:: adnn.batch_diag(v)

   Return the batch diagonal of the tensor.

   :param v: Input tensor
   :type v: adnn.TN
   :return: Batch diagonal of the tensor
   :rtype: adnn.TN

.. function:: adnn.nonzero(input, *, as_tuple=False)

   Return the indices of non-zero elements.

   :param input: Input tensor
   :type input: adnn.TN
   :param as_tuple: Whether to return as a tuple of tensors
   :type as_tuple: bool, optional
   :return: Indices of non-zero elements
   :rtype: adnn.TN or tuple of adnn.TN

.. function:: adnn.tril(input_tensor, diagonal=0)

   Return the lower triangular part of the matrix.

   :param input_tensor: Input tensor
   :type input_tensor: adnn.TN
   :param diagonal: Diagonal offset
   :type diagonal: int, optional
   :return: Lower triangular part of the matrix
   :rtype: adnn.TN

.. function:: adnn.triu(input_tensor, diagonal=0)

   Return the upper triangular part of the matrix.

   :param input_tensor: Input tensor
   :type input_tensor: adnn.TN
   :param diagonal: Diagonal offset
   :type diagonal: int, optional
   :return: Upper triangular part of the matrix
   :rtype: adnn.TN

.. function:: adnn.cumsum(input, dim, *, dtype=None, out=None)

   Calculate the cumulative sum of a tensor along a specified dimension.

   :param input: Input tensor
   :type input: adnn.TN
   :param dim: Dimension along which to compute cumulative sum
   :type dim: int
   :param dtype: Data type of the output tensor
   :type dtype: adnn.dtype, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``).
   :type out: adnn.TN, optional
   :return: Cumulative sum result
   :rtype: adnn.TN

.. function:: adnn.unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None)

   Return the unique elements of a tensor.

   :param input: Input tensor
   :type input: adnn.TN
   :param sorted: Whether to sort the unique values
   :type sorted: bool, optional
   :param return_inverse: Whether to return inverse indices
   :type return_inverse: bool, optional
   :param return_counts: Whether to return counts of each unique value
   :type return_counts: bool, optional
   :param dim: Dimension along which to find unique values, default is None (flattened)
   :type dim: int, optional
   :return: Unique values, or tuple if return_inverse or return_counts is specified
   :rtype: adnn.TN or tuple

.. function:: adnn.broadcast_tensors(*tensors)

   Broadcast multiple tensors to the same shape.

   :param tensors: Sequence of tensors to broadcast
   :type tensors: adnn.TN
   :return: Tuple of broadcasted tensors
   :rtype: tuple of adnn.TN

.. function:: adnn.repeat(input, repeats)

   Repeat dimensions of a tensor according to ``repeats``.

   :param input: Input tensor
   :type input: adnn.TN
   :param repeats: Number of repetitions for each dimension
   :type repeats: int or tuple of int
   :return: Repeated tensor
   :rtype: adnn.TN

Comparison Operations
~~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.equal(a, b)

   Calculate element-wise equality.

   :param a: First tensor
   :type a: adnn.TN
   :param b: Second tensor
   :type b: adnn.TN
   :return: Boolean tensor indicating equality
   :rtype: bool

.. function:: adnn.not_equal(a, b)

   Calculate element-wise inequality.

   :param a: First tensor
   :type a: adnn.TN
   :param b: Second tensor
   :type b: adnn.TN
   :return: Boolean tensor indicating inequality
   :rtype: bool

.. function:: adnn.lt(x, y)

   Element-wise less-than comparison, equivalent to ``x < y``.

   :param x: Left operand
   :param y: Right operand
   :return: Boolean comparison result
   :rtype: adnn.TN

.. function:: adnn.le(x, y)

   Element-wise less-than-or-equal comparison, equivalent to ``x <= y``.

   :param x: Left operand
   :param y: Right operand
   :return: Boolean comparison result
   :rtype: adnn.TN

.. function:: adnn.gt(x, y)

   Element-wise greater-than comparison, equivalent to ``x > y``.

   :param x: Left operand
   :param y: Right operand
   :return: Boolean comparison result
   :rtype: adnn.TN

.. function:: adnn.ge(x, y)

   Element-wise greater-than-or-equal comparison, equivalent to ``x >= y``.

   :param x: Left operand
   :param y: Right operand
   :return: Boolean comparison result
   :rtype: adnn.TN

.. function:: adnn.eq(x, y)

   Element-wise equality comparison, equivalent to ``x == y``.

   :param x: Left operand
   :param y: Right operand
   :return: Boolean comparison result
   :rtype: adnn.TN

.. function:: adnn.ne(x, y)

   Element-wise inequality comparison, equivalent to ``x != y``.

   :param x: Left operand
   :param y: Right operand
   :return: Boolean comparison result
   :rtype: adnn.TN

.. function:: adnn.bitwise_and(x, y)

   Element-wise bitwise AND, equivalent to ``x & y``.

   :param x: Left operand
   :param y: Right operand
   :return: Bitwise AND result
   :rtype: adnn.TN

.. function:: adnn.bitwise_or(x, y)

   Element-wise bitwise OR, equivalent to ``x | y``.

   :param x: Left operand
   :param y: Right operand
   :return: Bitwise OR result
   :rtype: adnn.TN

.. function:: adnn.bitwise_xor(x, y)

   Element-wise bitwise XOR, equivalent to ``x ^ y``.

   :param x: Left operand
   :param y: Right operand
   :return: Bitwise XOR result
   :rtype: adnn.TN

.. function:: adnn.bitwise_not(x)

   Element-wise bitwise NOT, equivalent to ``~x``.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Result of the bitwise NOT
   :rtype: adnn.TN

.. function:: adnn.bitwise_left_shift(x, y)

   Element-wise bitwise left shift, equivalent to ``x << y``.

   :param x: Value to shift
   :param y: Number of bits to shift
   :return: Left shift result
   :rtype: adnn.TN

.. function:: adnn.bitwise_right_shift(x, y)

   Element-wise bitwise right shift, equivalent to ``x >> y``.

   :param x: Value to shift
   :param y: Number of bits to shift
   :return: Right shift result
   :rtype: adnn.TN

.. function:: adnn.allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False)

   Return True if two tensors are element-wise equal within a tolerance.

   :param a: First tensor
   :type a: adnn.TN
   :param b: Second tensor
   :type b: adnn.TN
   :param rtol: Relative tolerance
   :type rtol: float, optional
   :param atol: Absolute tolerance
   :type atol: float, optional
   :param equal_nan: Whether to treat NaN values as equal
   :type equal_nan: bool, optional
   :return: Whether the tensors are close
   :rtype: bool

.. function:: adnn.isinf(x)

   Element-wise test for infinity.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Boolean tensor indicating infinity
   :rtype: adnn.TN

.. function:: adnn.isnan(x)

   Element-wise test for NaN.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Boolean tensor indicating NaN
   :rtype: adnn.TN

.. function:: adnn.isreal(x)

   Element-wise test for real numbers.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Boolean tensor indicating real numbers
   :rtype: adnn.TN

.. function:: adnn.logical_and(input, other)

   Element-wise logical AND. Non-zero values are treated as True.

   :param input: Input tensor
   :type input: adnn.TN
   :param other: Tensor or scalar to compute with, broadcastable to input
   :type other: adnn.TN or Number
   :return: Boolean tensor, True where both inputs are non-zero
   :rtype: adnn.TN

.. function:: adnn.logical_or(input, other)

   Element-wise logical OR. Non-zero values are treated as True.

   :param input: Input tensor
   :type input: adnn.TN
   :param other: Tensor or scalar to compute with, broadcastable to input
   :type other: adnn.TN or Number
   :return: Boolean tensor, True where at least one input is non-zero
   :rtype: adnn.TN

.. function:: adnn.logical_xor(input, other)

   Element-wise logical XOR. Non-zero values are treated as True.

   :param input: Input tensor
   :type input: adnn.TN
   :param other: Tensor or scalar to compute with, broadcastable to input
   :type other: adnn.TN or Number
   :return: Boolean tensor, True where exactly one input is non-zero
   :rtype: adnn.TN

.. function:: adnn.logical_not(x)

   Element-wise logical NOT. Non-zero values are treated as True.

   :param x: Input tensor
   :type x: adnn.TN
   :return: Boolean tensor, True where the input is zero
   :rtype: adnn.TN

Sorting Operations
~~~~~~~~~~~~~~~~~~

.. function:: adnn.sort(input, dim=-1, descending=False, stable=False, *, out=None)

   Sort tensor elements along a given dimension.

   :param input: Input tensor
   :type input: adnn.TN
   :param dim: Dimension to sort
   :type dim: int, optional
   :param descending: Whether to sort in descending order
   :type descending: bool, optional
   :param stable: Whether to use stable sort
   :type stable: bool, optional
   :param out: Optional tuple of output tensors, one element per returned value (in the order (values, indices)); each element must be a ``adnn.TN`` with matching shape, dtype and device. Results are written into these tensors and the tuple itself is returned. Not supported when any input or out element requires grad (raises ``RuntimeError``).
   :type out: tuple of adnn.TN, optional
   :return: Sorted tensor and indices
   :rtype: adnn.TN, adnn.TN

.. function:: adnn.argsort(input, dim=-1, descending=False, stable=False, *, out=None)

   Return indices that would sort the tensor along a given dimension.

   :param input: Input tensor
   :type input: adnn.TN
   :param dim: Dimension to sort
   :type dim: int, optional
   :param descending: Whether to sort in descending order
   :type descending: bool, optional
   :param stable: Whether to use stable sort
   :type stable: bool, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``).
   :type out: adnn.TN, optional
   :return: Sorting indices
   :rtype: adnn.TN

.. function:: adnn.topk(input, k, dim=-1, largest=True, sorted=True, *, out=None)

   Return the values and indices of the k largest (or smallest) elements along a given dimension.

   :param input: Input tensor, at least 1-D
   :type input: adnn.TN
   :param k: Number of elements to return
   :type k: int
   :param dim: Dimension to search, default is the last dimension
   :type dim: int, optional
   :param largest: If True, return the k largest elements; otherwise the k smallest elements
   :type largest: bool, optional
   :param sorted: Whether to guarantee that the returned elements are sorted by value
   :type sorted: bool, optional
   :param out: Optional tuple of output tensors, one element per returned value (in the order (values, indices)); each element must be a ``adnn.TN`` with matching shape, dtype and device. Results are written into these tensors and the tuple itself is returned. Not supported when any input or out element requires grad (raises ``RuntimeError``).
   :type out: tuple of adnn.TN, optional
   :return: Tuple of (values, indices)
   :rtype: tuple

In-place Operations
~~~~~~~~~~~~~~~~~~~

.. function:: adnn.setat_(input, index, val)

   Apply ``input[index] = val`` in place and return ``input``.

   :param input: Tensor to modify
   :param index: NumPy-style index or index tuple
   :param val: Value broadcastable to the selected region
   :return: The modified input tensor
   :rtype: adnn.TN

.. function:: adnn.addat_(input, index, val)

   Apply ``input[index] += val`` in place; repeated indices accumulate.

   :param input: Tensor to modify
   :param index: NumPy-style index or index tuple
   :param val: Value to add
   :return: The modified input tensor
   :rtype: adnn.TN

.. function:: adnn.subat_(input, index, val)

   Apply ``input[index] -= val`` in place; repeated indices accumulate.

   :param input: Tensor to modify
   :param index: NumPy-style index or index tuple
   :param val: Value to subtract
   :return: The modified input tensor
   :rtype: adnn.TN

.. function:: adnn.mulat_(input, index, val)

   Apply ``input[index] *= val`` in place using NumPy-style indices.

   :param input: Tensor to modify
   :param index: NumPy-style index or index tuple
   :param val: Multiplier
   :return: The modified input tensor
   :rtype: adnn.TN

.. function:: adnn.divat_(input, index, val)

   Apply ``input[index] /= val`` in place using NumPy-style indices.

   :param input: Tensor to modify
   :param index: NumPy-style index or index tuple
   :param val: Divisor
   :return: The modified input tensor
   :rtype: adnn.TN

.. function:: adnn.powat_(input, index, val)

   Apply ``input[index] **= val`` in place using NumPy-style indices.

   :param input: Tensor to modify
   :param index: NumPy-style index or index tuple
   :param val: Exponent
   :return: The modified input tensor
   :rtype: adnn.TN

.. function:: adnn.floordivat_(input, index, val)

   Apply ``input[index] //= val`` in place. This operation is not differentiable.

   :param input: Tensor to modify
   :param index: NumPy-style index or index tuple
   :param val: Divisor
   :return: The modified input tensor
   :rtype: adnn.TN

.. function:: adnn.modat_(input, index, val)

   Apply ``input[index] %= val`` in place using NumPy-style indices.

   :param input: Tensor to modify
   :param index: NumPy-style index or index tuple
   :param val: Divisor
   :return: The modified input tensor
   :rtype: adnn.TN

.. function:: adnn.index_put_(input, indices, values, accumulate=False)

   Write ``values`` through indices in place. Duplicate indices are accumulated when ``accumulate=True`` and overwritten otherwise.

   :param input: Tensor to modify
   :param indices: Integer index tensor or tuple of index tensors
   :param values: Values broadcastable to the selected region
   :param accumulate: Whether to accumulate instead of overwrite
   :return: The modified input tensor
   :rtype: adnn.TN

.. function:: adnn.scatter_(input, dim, index, src=None, *, value=None)

   Write ``src`` or the keyword-only scalar ``value`` into ``input`` along ``dim`` in place.

   :param input: Tensor to modify
   :param dim: Write dimension
   :param index: Index tensor
   :param src: Source tensor, mutually exclusive with ``value``
   :param value: Scalar fill value, mutually exclusive with ``src``
   :return: The modified input tensor
   :rtype: adnn.TN

.. function:: adnn.scatter_add_(input, dim, index, src)

   Add ``src`` into ``input`` along ``dim`` in place, accumulating duplicate indices.

   :param input: Tensor to modify
   :param dim: Write dimension
   :param index: Index tensor
   :param src: Source tensor
   :return: The modified input tensor
   :rtype: adnn.TN

.. method:: adnn.TN.setat_(index, val)

   In-place set values at specified positions in the tensor.

   :param index: Index specifying positions to set values
   :type index: int, slice, tuple, or array
   :param val: Values to set
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.addat_(index, val)

   In-place add values to specified positions in the tensor.

   :param index: Index specifying positions to operate
   :type index: int, slice, tuple, or array
   :param val: Values to add
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.subat_(index, val)

   In-place subtract values from specified positions in the tensor.

   :param index: Index specifying positions to operate
   :type index: int, slice, tuple, or array
   :param val: Values to subtract
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.mulat_(index, val)

   In-place multiply specified positions in the tensor by given values.

   :param index: Index specifying positions to operate
   :type index: int, slice, tuple, or array
   :param val: Values to multiply
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.divat_(index, val)

   In-place divide specified positions in the tensor by given values.

   :param index: Index specifying positions to operate
   :type index: int, slice, tuple, or array
   :param val: Divisor
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.powat_(index, val)

   In-place exponentiate specified positions in the tensor.

   :param index: Index specifying positions to operate
   :type index: int, slice, tuple, or array
   :param val: Exponent
   :type val: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.scatter_(dim, index, src=None, *, value=None)
   :no-index:

   In-place fill values into the tensor according to indices.

   :param dim: Dimension along which to index
   :type dim: int
   :param index: Index tensor
   :type index: adnn.TN
   :param src: Source tensor providing values to fill
   :type src: adnn.TN, optional
   :param value: Scalar value providing values to fill
   :type value: int, float, complex, optional
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.scatter_add_(dim, index, src)
   :no-index:

   In-place accumulate values into the tensor according to indices.

   :param dim: Dimension along which to index
   :type dim: int
   :param index: Index tensor
   :type index: adnn.TN
   :param src: Source tensor providing values to accumulate
   :type src: adnn.TN
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.requires_grad_(requires_grad=True)

   In-place set whether the tensor requires gradient calculation.

   :param requires_grad: Whether to require gradient calculation
   :type requires_grad: bool, optional
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.add_(other)

   In-place addition operation.

   :param other: Value to add to the current tensor
   :type other: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.sub_(other)

   In-place subtraction operation.

   :param other: Value to subtract from the current tensor
   :type other: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.mul_(other)

   In-place multiplication operation.

   :param other: Value to multiply with the current tensor
   :type other: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.div_(other)

   In-place division operation.

   :param other: Divisor
   :type other: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.pow_(other)

   In-place power operation.

   :param other: Exponent
   :type other: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.detach_()

   In-place detach the tensor from the computation graph.

   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.copy_(src)

   In-place copy source tensor to current tensor.

   :param src: Source tensor
   :type src: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.zero_()

   In-place set all elements of the tensor to 0.

   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.fill_(value)

   In-place fill all elements of the tensor with a specified value.

   :param value: Fill value
   :type value: adnn.TN, numpy.ndarray, list, or scalar
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.clamp_(min=None, max=None)

   In-place clamp tensor elements within a specified range.

   :param min: Minimum value
   :type min: float, optional
   :param max: Maximum value
   :type max: float, optional
   :return: In-place modified tensor
   :rtype: adnn.TN

.. function:: adnn.masked_fill_(input, mask, value)

   In-place version of masked_fill; ``input.masked_fill_(mask, value)`` is also available.

   :param input: Input tensor
   :type input: adnn.TN
   :param mask: Boolean mask tensor broadcastable to the input shape
   :type mask: adnn.TN
   :param value: Value to fill; a scalar or 0-d tensor
   :type value: scalar or 0-d adnn.TN
   :return: In-place modified tensor
   :rtype: adnn.TN

.. function:: adnn.set_(input, source=None, storage_offset=0, size=None, stride=None)

   In-place rebind of the underlying storage, size and strides; ``input.set_(source, ...)``
   is also available. After the call ``input`` and ``source`` share the same storage, so
   writes on either side are visible to the other. With ``source=None`` the tensor becomes
   an empty tensor of length 0. As in PyTorch, leaf tensors that require grad are rejected,
   nodes in a graph raise on backward, and forward AD is not supported.

   :param input: Input tensor
   :type input: adnn.TN
   :param source: Tensor providing the storage; None empties the tensor
   :type source: adnn.TN, optional
   :param storage_offset: Element offset from the start of the source storage
   :type storage_offset: int, optional
   :param size: New shape; defaults to the source shape
   :type size: tuple of int, optional
   :param stride: New strides in elements; defaults to C-contiguous strides of ``size``
   :type stride: tuple of int, optional
   :return: In-place modified tensor
   :rtype: adnn.TN

.. function:: adnn.fill_diagonal_(input, value, offset=0, dim1=-2, dim2=-1)

   In-place version of fill_diagonal.

   :param input: Input tensor
   :type input: adnn.TN
   :param value: Value to fill the diagonal
   :type value: scalar
   :param offset: Offset of the diagonal
   :type offset: int, optional
   :param dim1: First dimension of the diagonal
   :type dim1: int, optional
   :param dim2: Second dimension of the diagonal
   :type dim2: int, optional
   :return: Input tensor with filled diagonal
   :rtype: adnn.TN

Gather and Scatter Functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. method:: adnn.TN.gather(dim, index)

   Gather elements according to specified dimension and indices.

   :param dim: Gathering dimension
   :type dim: int
   :param index: Index tensor
   :type index: adnn.TN
   :return: Gathered tensor
   :rtype: adnn.TN

.. method:: adnn.TN.scatter(dim, index, src=None, *, value=None)

   Fill values into a new tensor according to indices.

   :param dim: Dimension along which to index
   :type dim: int
   :param index: Index tensor
   :type index: adnn.TN
   :param src: Source tensor providing values to fill
   :type src: adnn.TN, optional
   :param value: Scalar value providing values to fill
   :type value: int, float, complex, optional
   :return: New tensor with filled values
   :rtype: adnn.TN

.. method:: adnn.TN.scatter_(dim, index, src=None, *, value=None)

   In-place fill values into the tensor according to indices.

   :param dim: Dimension along which to index
   :type dim: int
   :param index: Index tensor
   :type index: adnn.TN
   :param src: Source tensor providing values to fill
   :type src: adnn.TN, optional
   :param value: Scalar value providing values to fill
   :type value: int, float, complex, optional
   :return: In-place modified tensor
   :rtype: adnn.TN

.. method:: adnn.TN.scatter_add(dim, index, src)

   Accumulate values into a new tensor according to indices.

   :param dim: Dimension along which to index
   :type dim: int
   :param index: Index tensor
   :type index: adnn.TN
   :param src: Source tensor providing values to accumulate
   :type src: adnn.TN
   :return: New tensor with accumulated values
   :rtype: adnn.TN

.. method:: adnn.TN.scatter_add_(dim, index, src)

   In-place accumulate values into the tensor according to indices.

   :param dim: Dimension along which to index
   :type dim: int
   :param index: Index tensor
   :type index: adnn.TN
   :param src: Source tensor providing values to accumulate
   :type src: adnn.TN
   :return: In-place modified tensor
   :rtype: adnn.TN

Data Conversion
~~~~~~~~~~~~~~~

.. function:: adnn.from_numpy(arr)

   Convert a NumPy array to an adnn tensor.

   :param arr: Input NumPy array
   :type arr: numpy.ndarray
   :return: adnn tensor sharing memory with the input array when possible
   :rtype: adnn.TN

.. function:: adnn.from_dlpack(ext_tensor, *, device=None, copy=None)

   Create a tensor from an object implementing the DLPack protocol.

   :param ext_tensor: Object exposing ``__dlpack__`` and ``__dlpack_device__``, or a DLPack capsule
   :param device: Optional destination device override
   :type device: str, int, or Device, optional
   :param copy: Whether to force or forbid a copy; ``None`` copies only when a different device is requested
   :type copy: bool, optional
   :return: Tensor wrapping or copying the imported data
   :rtype: adnn.TN

.. method:: adnn.TN.item()

   Convert a single-element tensor to a Python scalar.

   :return: Python scalar
   :rtype: int, float, complex, or bool

.. method:: adnn.TN.tolist()

   Convert the tensor to a Python list.

   :return: Python list or scalar
   :rtype: list, int, float, complex

.. method:: adnn.TN.numpy()

   Convert the tensor to a NumPy array.

   :return: NumPy array
   :rtype: numpy.ndarray

.. method:: adnn.TN.to(*args, **kwargs)

   Convert the tensor to a specified data type and/or device.

   Positional arguments accept device and dtype in either order (e.g.
   ``x.to('cuda:0', adnn.float64)`` or ``x.to(adnn.float64, 'cuda:0')``); another
   tensor can also be passed as ``x.to(other)``.

   :param args: Positional device, dtype, or reference-tensor arguments
   :param kwargs: Keyword conversion options described below
   :param other: Another tensor whose dtype and device are used as the target
   :type other: adnn.TN, optional
   :param dtype: Target data type
   :type dtype: dtype, optional
   :param device: Target device
   :type device: str, Device, optional
   :param non_blocking: Whether a CPU→GPU transfer is asynchronous; if False (default), returns after the copy finishes. GPU→CPU is always synchronous
   :type non_blocking: bool, optional
   :param copy: Always return a copy even if dtype and device are unchanged
   :type copy: bool, optional
   :return: Converted tensor; the tensor itself is returned when dtype, device and copy are all unchanged
   :rtype: adnn.TN

.. method:: adnn.TN.type(dtype=None, non_blocking=False)

   Return or convert the data type of the tensor.

   :param dtype: Data type, if None return current data type
   :type dtype: dtype, optional
   :param non_blocking: Whether a CPU-to-GPU conversion is asynchronous
   :type non_blocking: bool, optional
   :return: Current data type if dtype is None, otherwise converted data type
   :rtype: dtype or adnn.TN

.. method:: adnn.TN.type_as(other)

   Convert the tensor to the same data type as another tensor.

   :param other: Reference tensor for target data type
   :type other: adnn.TN
   :return: Converted data type
   :rtype: adnn.TN

.. method:: adnn.TN.bool()

   Convert the tensor to boolean type.

   :return: Boolean type tensor
   :rtype: adnn.TN

.. method:: adnn.TN.float()

   Convert the tensor to single-precision floating point type (float32).

   :return: float32 type tensor
   :rtype: adnn.TN

.. method:: adnn.TN.double()

   Convert the tensor to double-precision floating point type (float64).

   :return: float64 type tensor
   :rtype: adnn.TN

Copy Functions
~~~~~~~~~~~~~~

.. method:: adnn.TN.clone()

   Return a copy of the tensor that preserves its autograd history.

   :return: Tensor copy
   :rtype: adnn.TN

.. method:: adnn.TN.copy()

   Return a copy of the tensor, not sharing memory and not dependent on the original tensor.

   :return: Tensor copy
   :rtype: adnn.TN

.. method:: adnn.TN.detach()

   Return a tensor sharing the same data but detached from the computation graph.

   :return: Detached tensor that does not require gradients
   :rtype: adnn.TN

Data Types
----------

.. module:: adnn.dtype

Predefined Data Types
~~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.get_default_dtype()

   Return the default floating-point dtype used by tensor creation functions.

   :return: Current default floating-point dtype
   :rtype: numpy.dtype

.. function:: adnn.get_default_complex()

   Return the complex dtype corresponding to the current default floating-point dtype.

   :return: ``complex64`` for default ``float32``, or ``complex128`` for default ``float64``
   :rtype: numpy.dtype

.. function:: adnn.set_default_dtype(dtype)

   Set the default floating-point dtype used by tensor creation functions.

   :param dtype: New default dtype; must be a floating-point dtype
   :type dtype: numpy.dtype
   :raises TypeError: If ``dtype`` is not floating point

.. function:: adnn.is_numeric_array(numpy_arr)

   Check if a NumPy array has a numeric data type

   :param numpy_arr: The NumPy array to check
   :type numpy_arr: numpy.ndarray
   :return: Whether the array has a numeric data type
   :rtype: bool

.. function:: adnn.is_number(v)

   Check if a value is a numeric type

   :param v: The value to check
   :type v: Any
   :return: Whether the value is a numeric type
   :rtype: bool

.. function:: adnn.is_float_or_complex(dtype)

   Check if a data type is a floating point or complex number type

   :param dtype: The data type to check
   :type dtype: numpy.dtype
   :return: Whether the data type is a floating point or complex number type
   :rtype: bool

.. function:: adnn.is_float(dtype)

   Check whether a dtype is a real floating-point type.

   :param dtype: Data type to check
   :type dtype: numpy.dtype
   :return: True for floating-point dtypes, False otherwise
   :rtype: bool

.. function:: adnn.is_complex(dtype)

   Check whether a dtype is a complex floating-point type.

   :param dtype: Data type to check
   :type dtype: numpy.dtype
   :return: True for complex dtypes, False otherwise
   :rtype: bool

.. function:: adnn.is_scalar(value)

   Check if a value is a scalar (including adnn tensor scalars)

   :param value: The value to check
   :type value: Any
   :return: Whether the value is a scalar
   :rtype: bool

Data Type Inference
~~~~~~~~~~~~~~~~~~~

.. function:: adnn.infer_data_type(v)

   Infer an appropriate data type from Python values, NumPy arrays, or collections of values

   :param v: The value or collection of values from which to infer the data type
   :type v: Any
   :return: The inferred data type
   :rtype: numpy.dtype

Gradient Mode Control
---------------------

.. module:: adnn.core.ad_context

.. function:: adnn.is_grad_enabled()

   Get the gradient computation state for the current thread

   :return: The current gradient computation mode (True for enabled, False for disabled)
   :rtype: bool

.. function:: adnn.no_grad(func=None)

   Context manager to temporarily disable gradient computation

   Can also be used as a function decorator, disabling gradient tracking for all computations within the decorated function.

   :param func: Optional, if provided, applies no_grad as a decorator to the function
   :type func: callable, optional
   :return: If func is not provided, returns a context manager instance; if func is provided, returns the decorated function

   Example:
   
   .. code-block:: python
      
      # Used as a context manager
      with adnn.no_grad():
          # Computations within this block will not track gradients
          output = model(input_data)
      
      # Used as a decorator
      @adnn.no_grad
      def inference(x):
          # Computations within this function will not track gradients
          return model(x)

.. function:: adnn.enable_grad(func=None)

   Context manager to temporarily enable gradient computation

   Can also be used as a function decorator, ensuring that computations within the decorated function track gradients.

   :param func: Optional, if provided, applies enable_grad as a decorator to the function
   :type func: callable, optional
   :return: If func is not provided, returns a context manager instance; if func is provided, returns the decorated function

   Example:
   
   .. code-block:: python
      
      # Used as a context manager
      with adnn.enable_grad():
          # Computations within this block will track gradients
          output = model(input_data)
          loss = loss_fn(output, target)
          loss.backward()
      
      # Used as a decorator
      @adnn.enable_grad
      def train_step(x, y):
          # Computations within this function will track gradients
          pred = model(x)
          loss = loss_fn(pred, y)
          loss.backward()
          return loss

.. function:: adnn.set_grad_enabled(mode=True, func=None)

   Context manager to set the gradient computation mode

   Similar to PyTorch's set_grad_enabled(), it can explicitly enable or disable gradient computation.
   Supports usage as both a context manager and a decorator, providing the most flexible way to control gradients.

   :param mode: If True, enables gradient computation; if False, disables gradient computation
   :type mode: bool
   :param func: Optional, the function passed when used as a decorator
   :type func: callable, optional
   :return: If func is None, returns a context manager instance; if the func parameter is provided, returns the wrapped function

   Example:
   
   .. code-block:: python
      
      # Used as a context manager
      with adnn.set_grad_enabled(False):
          # Computations within this block will not track gradients
          output = model(input_data)
      
      with adnn.set_grad_enabled(True):
          # Computations within this block will track gradients
          output = model(input_data)
          loss = loss_fn(output, target)
          loss.backward()
      
      # Used as a decorator
      @adnn.set_grad_enabled(False)
      def inference(x):
          return model(x)
      
      @adnn.set_grad_enabled(True)
      def train(x, y):
          pred = model(x)
          loss = loss_fn(pred, y)
          loss.backward()
          return loss


Serialization
-------------

.. module:: adnn.serialization

.. function:: adnn.save(obj, f, pickle_module=None, pickle_protocol=2, _use_new_zipfile_serialization=True, _disable_byteorder_record=False)

   Save an object to a disk file.

   This function uses pickle serialization to save adnn tensors, parameters, modules, or any Python objects to a disk file.
   The signature matches ``torch.save``. Note that adnn inlines tensor data in ``data.pkl`` while PyTorch writes
   separate ``data/<key>`` storage records, so each framework can read the other's files but returns objects of its
   own tensor type.

   :param obj: The object to save. Can be a tensor, parameter, module, or any picklable object
   :type obj: Any
   :param f: File path or file-like object to write to
   :type f: str, os.PathLike, or file-like object
   :param pickle_module: Module to use for pickling (default: pickle)
   :type pickle_module: Any, optional
   :param pickle_protocol: Pickle protocol version (default: 2)
   :type pickle_protocol: int, optional
   :param _use_new_zipfile_serialization: Whether to use zip-based serialization (default: True)
   :type _use_new_zipfile_serialization: bool, optional
   :param _disable_byteorder_record: Whether to skip writing the byteorder record (internal use)
   :type _disable_byteorder_record: bool, optional

   Example:
       >>> import adnn
       >>> # Save a tensor
       >>> tensor = adnn.randn(3, 4)
       >>> adnn.save(tensor, 'tensor.pt')
       >>> 
       >>> # Save a module
       >>> model = adnn.nn.Linear(10, 5)
       >>> adnn.save(model.state_dict(), 'model_weights.pt')
       >>> 
       >>> # Save multiple objects
       >>> adnn.save({
       ...     'model': model.state_dict(),
       ...     'optimizer_state': optimizer.state_dict(),
       ...     'epoch': 10
       ... }, 'checkpoint.pt')

.. function:: adnn.load(f, map_location=None, pickle_module=None, \*, weights_only=None, mmap=None, \**pickle_load_args)

   Load an object from a disk file.

   This function uses pickle deserialization to load adnn tensors, parameters, modules, or any Python objects from a disk file.
   The signature matches ``torch.load``; both zip and legacy (non-zip) checkpoints are supported.

   :param f: File path or file-like object to read from
   :type f: str, os.PathLike, or file-like object
   :param map_location: Function or dictionary for remapping storage locations
   :type map_location: Any, optional
   :param pickle_module: Module to use for unpickling (default: pickle)
   :type pickle_module: Any, optional
   :param weights_only: Accepted for ``torch.load`` compatibility; adnn has no restricted unpickler, so ``True`` raises
   :type weights_only: bool, optional
   :param mmap: Accepted for ``torch.load`` compatibility; ``True`` raises
   :type mmap: bool, optional
   :param \**pickle_load_args: Additional arguments passed to pickle.load
   :return: The loaded object

   Example:
       >>> import adnn
       >>> # Load a tensor
       >>> tensor = adnn.load('tensor.pt')
       >>> 
       >>> # Load model weights
       >>> state_dict = adnn.load('model_weights.pt')
       >>> model.load_state_dict(state_dict)
       >>> 
       >>> # Load a checkpoint
       >>> checkpoint = adnn.load('checkpoint.pt')
       >>> model.load_state_dict(checkpoint['model'])
       >>> optimizer.load_state_dict(checkpoint['optimizer_state'])
       >>> epoch = checkpoint['epoch']

CUDA Support
------------

.. module:: adnn.cuda

.. class:: adnn.cuda.Device(type, index=None)

   Represents a device (CPU or CUDA GPU).

   :param type: Device type or index. Can be a string such as ``'cpu'``, ``'cuda'`` or ``'cuda:0'``, or an integer CUDA device index
   :type type: str or int
   :param index: Optional CUDA device index when ``type`` does not already specify one
   :type index: int, optional

   Example:
       >>> import adnn
       >>> # Create a CPU device
       >>> cpu_device = adnn.Device('cpu')
       >>> # Create a CUDA device
       >>> cuda_device = adnn.Device('cuda')
       >>> # Create a specific CUDA device
       >>> cuda_device_1 = adnn.Device('cuda:1')
       >>> # Create a CUDA device by type and index
       >>> cuda_device_2 = adnn.Device('cuda', 2)

   .. method:: __enter__()

      Enter the device context. Within the context, this device becomes
      the return value of :func:`adnn.get_default_device`, so tensor
      creation functions called without an explicit ``device`` argument
      use this device (aligned with ``torch.device`` context semantics).
      For a CUDA device, the current CuPy device is also switched.

   .. method:: __exit__(exc_type, exc_val, exc_tb)

      Exit the device context and restore the default device and the
      current CUDA device to their states before entering.

      :param exc_type: Exception type, if an exception occurred
      :param exc_val: Exception value, if an exception occurred
      :param exc_tb: Exception traceback, if an exception occurred

   .. method:: __eq__(other)

      Compare with another device.

      :param other: Object to compare with this device

   .. method:: __str__()

      Return the string representation of the device.

   .. method:: __repr__()

      Return the official string representation of the device.

.. function:: adnn.cuda.is_available()

   Check if CUDA is available.

   :return: True if CUDA is available, False otherwise
   :rtype: bool

.. function:: adnn.cuda.device_count()

   Return the number of available CUDA devices.

   :return: Number of available CUDA devices
   :rtype: int

.. function:: adnn.cuda.current_device()

   Return the index of the current CUDA device.

   :return: Index of the current CUDA device
   :rtype: int

.. function:: adnn.cuda.get_device_name(device_idx)

   Return the name of the CUDA device at the given index.

   :param device_idx: Index of the CUDA device
   :type device_idx: int
   :return: Name of the CUDA device
   :rtype: str

.. function:: adnn.cuda.set_device(device_idx)

   Set the current CUDA device.

   :param device_idx: CUDA device index to set as current
   :type device_idx: int

.. function:: adnn.cuda.empty_cache()

   Clear the CUDA cache.

.. function:: adnn.cuda.synchronize(device=None)

   Wait for all operations on the current CUDA device to complete.

   :param device: Device to synchronize, default is current device
   :type device: str, int, or Device, optional

.. function:: adnn.cuda.memory_allocated(device_idx=None)

   Return the amount of memory allocated on the given CUDA device.

   :param device_idx: Index of the CUDA device. If None, use the current device
   :type device_idx: int, optional
   :return: Amount of allocated memory (bytes)
   :rtype: int

.. function:: adnn.get_default_device()

   Get the default device for tensor creation.

   Priority: the device override inside a ``with Device(...)`` context
   takes precedence over the global default device set by
   :func:`adnn.set_default_device`, which in turn takes precedence
   over CPU (aligned with PyTorch).

   :return: The current default device
   :rtype: Device

.. function:: adnn.set_default_device(device)

   Set the global default device for tensor creation. The device override
   inside a ``with Device(...)`` context takes precedence over this
   global default.

   :param device: The device to set as default. Can be:
       - String: 'cpu', 'cuda' or 'cuda:0', 'cuda:1'
       - Integer: CUDA device index
       - Device object
   :type device: str, int, or Device

   Example:
       >>> import adnn
       >>> adnn.get_default_device()
       device(type='cpu', index=None)
       >>> adnn.set_default_device('cuda')
       >>> adnn.get_default_device()
       device(type='cuda', index=0)
       >>> adnn.set_default_device('cuda:1')
       >>> adnn.get_default_device()
       device(type='cuda', index=1)

Automatic Differentiation
-------------------------

.. module:: adnn.autograd

Gradient Computation
~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.autograd.backward(tensors, grad_tensors=None, retain_graph=None, create_graph=False, inputs=None)

   Perform reverse-mode automatic differentiation from one or more roots and accumulate
   gradients into the ``.grad`` attribute of the relevant tensors. A "root" is an output
   tensor produced by the forward computation and the starting point of backpropagation.

   **Differences from torch.autograd.backward**: the interface matches torch, but the
   deprecated ``grad_variables`` argument is removed; ``retain_graph`` is kept only for
   compatibility (adnn does not rely on it and allows repeated backward passes);
   gradient accumulation into ``.grad`` follows torch semantics.

   :param tensors: The starting point for differentiation, a single tensor or a sequence of tensors
   :type tensors: adnn.TN or list/tuple of adnn.TN
   :param grad_tensors: Initial cotangent(s) (initial/upstream gradients) for the roots. Explicit cotangents must match the corresponding root in shape and device; they may be a single tensor, a sequence of the same length as tensors, or None, and sequence elements may be TN or None. A whole-argument or per-element None uses an implicit 1.0, which is allowed only if the corresponding root is a real scalar; non-scalar roots must provide an explicit cotangent
   :type grad_tensors: adnn.TN or list/tuple of (adnn.TN or None) or None, optional
   :param retain_graph: Kept only for PyTorch compatibility; adnn backpropagation does not rely on it
   :type retain_graph: bool, optional
   :param create_graph: Whether to create a computation graph during gradient computation, set to True for higher-order derivative calculations
   :type create_graph: bool, optional
   :param inputs: When provided, gradients are accumulated only into these tensors; other leaf nodes receive no gradient
   :type inputs: adnn.TN or list/tuple of adnn.TN, optional
   :return: None
   :rtype: None

.. function:: adnn.autograd.grad(outputs, inputs, retain_graph=False, grad_outputs=None, create_graph=False, allow_unused=False)

   Compute and return the gradients of outputs with respect to inputs. A "root" is an
   output tensor produced by the forward computation and the starting point of
   backpropagation.

   This is the core gradient computation function in the adnn framework. Similar to the backward() method,
   but it directly returns the computed gradient tensors instead of storing them in the .grad attribute of input tensors.
   This makes it more suitable for advanced gradient computation scenarios, such as calculating Jacobian matrices,
   Hessian matrices, etc.

   **Differences from torch.autograd.grad**: ``retain_graph`` is kept only for compatibility;
   torch options such as ``materialize_grads`` and ``is_grads_batched`` are not implemented;
   the tuple return value, the fact that ``.grad`` is not written, and ``allow_unused``
   semantics match torch. Multiple roots, duplicate roots, and roots that depend on each
   other are also handled the same way as in torch; when ``grad_outputs=None`` or an
   element of the sequence is ``None``, that position uses an implicit 1.0, so the
   corresponding root must be a real scalar (non-scalar roots must provide an explicit
   cotangent).

   :param outputs: One or more output tensors for which to compute gradients
   :type outputs: adnn.TN or list/tuple of adnn.TN
   :param inputs: Input tensor(s) or list/tuple of input tensors for which to compute gradients
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param grad_outputs: Initial cotangent(s) (initial/upstream gradients) for the roots. Explicit cotangents can have any shape but must match the corresponding root in shape and device; they may be a single tensor (single output only) or a sequence of the same length as outputs, and sequence elements may be TN or None. A whole-argument or per-element None uses an implicit 1.0, which is allowed only if the corresponding root is a real scalar; non-scalar roots must provide an explicit cotangent
   :type grad_outputs: adnn.TN or list/tuple of (adnn.TN or None) or None, optional
   :param retain_graph: This parameter is for PyTorch compatibility, adnn backpropagation does not rely on it
   :type retain_graph: bool, optional
   :param create_graph: Whether to create a computation graph during gradient computation
   :type create_graph: bool, optional
   :param allow_unused: Whether to allow unused inputs
   :type allow_unused: bool, optional
   :return: Tuple of gradient tensors corresponding to the inputs
   :rtype: tuple of adnn.TN

.. function:: adnn.autograd.diff(tensor, *args, create_graph=False)

   Compute higher-order or mixed partial derivatives of a scalar tensor with respect to the specified variables.

   Each derivative specification is either a tensor, requesting a first derivative, or a ``(tensor, k)`` pair,
   requesting a derivative of order ``k >= 1``. Repeated variables accumulate their orders. Derivatives are
   evaluated in the order specified by ``args``.

   :param tensor: Scalar tensor with ``requires_grad=True`` to differentiate
   :type tensor: adnn.TN
   :param args: One or more tensors or ``(tensor, order)`` pairs
   :param create_graph: Whether to track the result's computation graph for further differentiation
   :type create_graph: bool, optional
   :return: Derivative tensor whose shape is the flattened concatenation of the variable shapes in ``args`` order
   :rtype: adnn.TN
   :raises ValueError: If ``tensor`` is not a scalar requiring gradients, no variables are given, or a specification is invalid

.. function:: adnn.autograd.gradcheck(func, inputs, *, eps=1e-06, atol=1e-05, rtol=0.001, raise_exception=True, nondet_tol=0.0, check_undefined_grad=True, check_grad_dtypes=False, check_batched_grad=False, check_batched_forward_grad=False, check_forward_ad=False, check_backward_ad=True, fast_mode=False, masked=None)

   Compare analytical and central-difference numerical Jacobians element by element.

   :param func: Function returning one tensor or a tuple/list of output tensors
   :type func: callable
   :param inputs: Input tensor or sequence of tensors requiring gradients; float64 is required
   :type inputs: adnn.TN or tuple/list of adnn.TN
   :param eps: Keyword-only perturbation for central differences
   :type eps: float, optional
   :param atol: Keyword-only absolute error tolerance
   :type atol: float, optional
   :param rtol: Keyword-only relative error tolerance
   :type rtol: float, optional
   :param raise_exception: Whether a failed check raises ``RuntimeError``
   :type raise_exception: bool, optional
   :param nondet_tol: Absolute tolerance for nondeterministic operations
   :type nondet_tol: float, optional
   :param check_undefined_grad: Whether undefined analytical gradients are treated as zero and compared
   :type check_undefined_grad: bool, optional
   :param check_grad_dtypes: Whether to check that analytical gradient dtypes match their inputs
   :type check_grad_dtypes: bool, optional
   :param check_batched_grad: Batched-gradient checking; ``True`` raises ``NotImplementedError``
   :type check_batched_grad: bool, optional
   :param check_batched_forward_grad: Batched forward-gradient checking; ``True`` raises ``NotImplementedError``
   :type check_batched_forward_grad: bool, optional
   :param check_forward_ad: Forward-mode checking; ``True`` raises ``NotImplementedError``
   :type check_forward_ad: bool, optional
   :param check_backward_ad: Whether to perform reverse-mode checking; only ``True`` is supported
   :type check_backward_ad: bool, optional
   :param fast_mode: Compare random projections of the full Jacobian instead of every element
   :type fast_mode: bool, optional
   :param masked: Sparse mask checking; any value other than ``None`` raises ``NotImplementedError``
   :return: True if the check passes; otherwise False when ``raise_exception=False``
   :rtype: bool

.. function:: adnn.register_grad_rule(grad_func)

   Create a gradient tracking decorator for adding automatic differentiation support to functions.

   ``register_grad_rule`` is a **adnn-specific** interface; PyTorch has no decorator with this name.

   This decorator factory receives a gradient function and returns a decorator that can convert ordinary tensor operation functions
   into functions that support automatic differentiation. It automatically creates backpropagation functions and manages gradient computation graph construction.

   :param grad_func: Gradient computation function with signature ``grad_func(result, *args, **kwargs)``:
                    the first parameter ``result`` is the output tensor of the forward function, and the remaining
                    parameters match the forward function. It returns a tuple containing gradients for each input
                    tensor, already including the upstream gradient from the chain rule (accessible via
                    ``result._grad_value``). Tuple elements follow the ``grad_func`` signature order; non-TN
                    parameters do not occupy a position, and tensors that don't require gradients should have
                    ``None`` at their position. Keyword argument order at call time does not affect gradient
                    alignment.
   :type grad_func: callable
   :return: A decorator function for wrapping forward computation functions to support automatic differentiation
   :rtype: callable

   For more scenarios (named parameters, defaults, ``*args/**kwargs``, matrix multiplication, etc.),
   see :doc:`autograd_basics`.

   Example:
   
   .. code-block:: python
      
      # Define single-input derivative function (d/dx log(x) = 1/x)
      def _log_derivative(result, x):
          return (result._grad_value * (1. / x.conj()),)
      
      # Use register_grad_rule decorator to create automatic differentiation-supported log function
      @register_grad_rule(_log_derivative)
      def mylog(x):
          return tensor(np.log(x.detach().array()))
      
      # Use automatic differentiation-supported log function
      x = tensor(2., requires_grad=True)
      y = mylog(x)
      y.backward()
      print(f'x.grad = {x.grad}')  # Output: x.grad = 0.5
      
      # Define multi-input derivative function (d/dx (x + y) = 1, d/dy (x + y) = 1)
      def _add_derivative(result, x, y):
          return (result._grad_value, result._grad_value)
      
      # Use register_grad_rule decorator to create automatic differentiation-supported addition function
      @register_grad_rule(_add_derivative)
      def myadd(x, y):
          return tensor(x.detach().array() + y.detach().array())
      
      # Use automatic differentiation-supported addition function
      x = tensor(2., requires_grad=True)
      y = tensor(3., requires_grad=True)
      z = myadd(x, y)
      z.backward()
      print(f'x.grad = {x.grad}')  # Output: x.grad = 1.0
      print(f'y.grad = {y.grad}')  # Output: y.grad = 1.0

.. function:: adnn.register_jvp_rule(jvp_func)

   Create a forward-rule decorator that registers a direct forward (JVP) rule for a function.

   ``register_jvp_rule`` is **adnn-specific**; PyTorch has no decorator of this name
   (forward-mode rules there are provided through ``autograd.Function.jvp``).

   :param jvp_func: Forward rule function whose call shape mirrors the original
                    function and whose first parameter is the output:
                    ``jvp_func(result, *args, **kwargs)``. Each **TN argument** is
                    passed as ``TangentPair(primal, tangent)`` (a ``tuple`` subclass,
                    so it unpacks directly), where ``tangent`` is ``None`` when that
                    direction is zero. Non-TN arguments (including tuple parameters
                    such as ``dim=(0, 1)``) are passed through unchanged; variadic
                    rules can use ``isinstance(arg, TangentPair)`` to distinguish
                    pairs from ordinary tuple arguments. Return the output tangent
                    with the same shape as ``result``, or ``None`` if the output has
                    no differentiable dependency
   :type jvp_func: callable
   :return: A decorator that registers the JVP rule for a forward function
   :rtype: callable

   The decorator is independent of ``register_grad_rule``: use either alone or decorate the
   same function with both in any order. The rule never touches the internal ``JVPFrame``;
   positional parameters, keyword parameters, ``*args``/``**kwargs`` and defaults are paired
   automatically according to the original signature. Custom operators without a forward
   rule raise an error when ``func.jvp`` reaches that node.

.. class:: adnn.autograd.Function

   Base class for custom gradient implementations in the adnn framework, designed with an interface similar to PyTorch's torch.autograd.Function.

   To use this class, inherit from it and implement the ``forward`` and ``backward`` static
   methods; implement the optional ``jvp`` static method for forward-mode autodiff:

   - forward: Perform forward computation, return output tensor(s)
   - backward: Receive output gradient(s), return input gradient(s)
   - jvp (optional): Receive one tangent per input (``None`` for non-tensor positions) and
     return the output tangent; inside ``jvp``, ``ctx.saved_tensors`` contains only tensors
     saved with ``save_for_forward``
   - setup_context (optional): new style — ``forward(*inputs)`` plus
     ``setup_context(ctx, inputs, output)``
   - ``ctx.needs_input_grad``: per-input boolean tuple; ``False`` for non-tensor positions
     and entirely ``False`` under ``no_grad``

   If ``jvp`` is not implemented, ``func.jvp`` raises when it reaches the node. ``apply``
   currently supports single-output functions only.

   Example:
   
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

Functional Autodiff Functions (adnn.func)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The public interfaces in this module match the same-named ``torch.func`` functions exactly
(parameter names, defaults, and positional/keyword kinds). No extra switches are added:
results of the same-named derivative functions always keep the graph so they can be nested
for higher-order derivatives, selected arguments need not carry ``requires_grad``, and
disconnected inputs/outputs yield zero blocks.

.. function:: adnn.func.grad(func, argnums=0, has_aux=False)

   Return the derivative of ``func``, which must return a scalar tensor.

   :param func: Differentiable function returning a 0-dim tensor
   :param argnums: Position(s) to differentiate, int or tuple[int, ...], default 0
   :param has_aux: If True, ``func`` returns ``(value, aux)`` and the derivative returns ``(grad, aux)``
   :return: The derivative function (accepts the same arguments as ``func``)

   As in ``torch.func.grad``, selected arguments need not carry ``requires_grad`` (an
   internal differentiable copy is used); disconnected or non-differentiable positions
   return a zero tensor of the same shape.

.. function:: adnn.func.grad_and_value(func, argnums=0, has_aux=False)

   Return the derivative of ``func`` together with its forward value.

   :param func: Scalar-valued function to differentiate
   :param argnums: Position or positions to differentiate; defaults to 0
   :param has_aux: If True, ``func`` returns ``(value, aux)`` and auxiliary data is returned unchanged
   :return: The derivative function returning ``(grad, value)``, or ``(grad, value, aux)``
            when ``has_aux=True``

   Same as ``func.grad``: disconnected or non-differentiable positions yield zero tensors.

.. function:: adnn.func.jvp(func, primals, tangents, *, strict=False, has_aux=False)

   Compute the Jacobian-vector product (forward-mode automatic differentiation).

   Driven by per-node direct forward rules: the PRIMAL phase builds the graph and registers
   rules; the TANGENT phase traverses the topological order once and computes each node's
   tangent. Missing rules raise an error (all built-in operators are covered). In-place
   operators are applied to the tangent as ordered steps.

   :param func: Differentiable function taking one or more tensors and returning a tensor or tuple of tensors
   :param primals: Evaluation point tuple (wrap a single input in a 1-tuple)
   :param tangents: One tangent per primal with matching shapes
   :param strict: Keyword-only. Raise when an output is independent of an input, default ``False``
   :param has_aux: Keyword-only. Set True when ``func`` returns ``(output, aux)``
   :return: ``(output, jvp_result)``, with ``aux`` appended when ``has_aux=True``
   :rtype: tuple

.. function:: adnn.func.vjp(func, *primals, has_aux=False)

   Compute the vector-Jacobian product (reverse-mode automatic differentiation) with a
   single forward evaluation.

   :param func: Function to evaluate and differentiate
   :param primals: Evaluation point inputs, in the positional order of ``func``
   :param has_aux: If True, ``func`` returns ``(output, aux)``
   :return: ``(output, vjp_fn)`` or ``(output, vjp_fn, aux)``. Call
            ``vjp_fn(cotangents, retain_graph=True, create_graph=None)``; it always returns
            a tuple (a 1-tuple for a single primal). ``create_graph=None`` uses the current
            grad mode. ``retain_graph`` is accepted for interface parity only (graphs are
            not freed by this implementation).

.. function:: adnn.func.linearize(func, *primals)

   Linearize a pure ``func`` at ``primals``: the forward pass runs once and records the
   primal graph, returning ``(primal_out, linear_fn)`` where ``linear_fn(*tangents)``
   reuses the same graph to compute J(x)·v. ``linear_fn`` is linear in the tangents, so a
   second derivative with respect to the tangents yields a zero tensor (consistent with
   ``torch.func``); however, when the ``primals`` themselves have ``requires_grad=True``
   the output stays connected to them (yielding H(x)·v), which differs from
   ``torch.func.linearize``.

   :param func: Pure function to linearize (no randomness/side effects); the forward
                pass runs only once
   :param primals: Evaluation-point inputs; at least one is required (``torch.func``
                   allows zero inputs, this raises ``RuntimeError``)
   :return: ``(primal_out, linear_fn)``; tangent elements may be ``None`` (zero
            direction; a adnn extension not supported by ``torch.func``)

.. function:: adnn.func.jacrev(func, argnums=0, *, has_aux=False, chunk_size=None)

   Compute the Jacobian matrix in reverse mode, implemented as vmap(vjp) with a single
   forward pass.

   :param func: Function for which to compute the Jacobian
   :param argnums: Position(s) to differentiate, int or tuple[int, ...], default 0;
                   a tuple is returned when multiple positions are given
   :param has_aux: Keyword-only. If True, return ``(jacobian, aux)``
   :param chunk_size: Keyword-only. Number of output basis vectors per chunk; None processes all

.. function:: adnn.func.jacfwd(func, argnums=0, has_aux=False, *, randomness='error')

   Return a function computing the Jacobian matrix in forward mode, built on
   ``adnn.func.jvp``: the primal graph is recorded once and each input basis vector
   re-propagates its one-hot tangent through the operators' JVP rules.

   :param func: Function for which to compute the Jacobian
   :param argnums: Position(s) to differentiate, int, tuple[int, ...] or None (all args), default 0
   :param has_aux: If True, return ``(jacobian, aux)``
   :param randomness: Keyword-only. Accepts ``'error'`` / ``'different'`` / ``'same'``;
                      invalid values raise ``RuntimeError`` when the derivative function is
                      called (matching ``torch.func``). No randomness re-parameterization is
                      performed. Like ``torch.func``, there is no ``chunk_size``.

.. function:: adnn.func.hessian(func, argnums=0)

   Compute the Hessian matrix of a scalar-valued function, implemented as
   jacrev(grad(func)) (reverse over reverse).

   :param func: Scalar-valued function returning a 0-dim tensor
   :param argnums: Position(s) to differentiate, int or tuple[int, ...], default 0;
                   with multiple positions, a tuple of diagonal Hessian blocks is returned

.. function:: adnn.func.vmap(func, in_dims=0, out_dims=0, randomness='error', *, chunk_size=None)

   Vectorized map: loop over the batch dimension and stack the results (interface aligned
   with ``torch.func.vmap``).

   :param func: Function to map over batched inputs
   :param in_dims: Input batch dimension(s): an int, or a tuple of the same length as the
                   number of inputs whose elements may be None to skip batching for that
                   input; a top-level None is invalid (matching ``torch.func``)
   :param out_dims: Output batch dimension(s), same semantics as ``in_dims``; when a tuple
                    is given it must match the number of outputs and its elements cannot be None
   :param randomness: Accepts ``'error'`` / ``'different'`` / ``'same'``; invalid values
                      raise ``RuntimeError`` when the wrapped function is created
                      (matching ``torch.func``)
   :param chunk_size: Keyword-only. Samples executed and stacked per chunk; None
                      processes the whole batch. Chunking bounds the peak memory of
                      intermediate samples. Invalid values raise ``ValueError``.

   A batch dimension of length 0 raises ``ValueError`` (the loop-based implementation
   cannot infer the output shape without executing ``func``); an out-of-range
   ``out_dims`` raises ``ValueError``.

.. function:: adnn.func.functional_call(module, parameter_and_buffer_dicts, args=None, kwargs=None, *, tie_weights=True, strict=False)

   Call ``module.forward`` with custom parameters and buffers: values are substituted by
   name, the call is executed, and the original state is restored unconditionally in a
   ``finally`` block, so the module itself is never modified.

   :param module: Object with a ``forward`` method (usually a ``adnn.nn.Module``)
   :param parameter_and_buffer_dicts: ``{name: tensor}``, or a sequence of dictionaries with
                                      distinct keys; names follow state_dict conventions
                                      (e.g. ``l1.weight``). ``None`` uses the module's own
                                      state; for backward compatibility, a tensor (or a
                                      sequence of tensors) ordered like
                                      ``named_parameters()`` is also accepted
   :param args: Positional arguments for ``forward``; None means no arguments. Non-tuple
                values (a single tensor, a list, etc.) are passed as one positional
                argument, matching ``torch.func``
   :param kwargs: Keyword arguments for ``forward``
   :param tie_weights: Keyword-only. When True, the original weight-tying semantics are
                       kept (any provided name of a tied group satisfies strict);
                       conflicting objects for one tied group raise ``ValueError``
                       (before the missing/unexpected check)
   :param strict: Keyword-only. When True, names must exactly match the module's
                  parameters/buffers (missing or unexpected keys raise ``RuntimeError``)
   :return: Whatever ``module.forward(*args, **kwargs)`` returns

.. function:: adnn.func.stack_module_state(models)

   Stack the parameters and buffers of several isomorphic Modules along a new leading
   dimension 0 and return two ``{name: stacked tensor}`` dictionaries ``(params, buffers)``
   that plug directly into ``functional_call`` + ``vmap`` for model ensembling. As in
   ``torch``, tied aliases (the same object under multiple names) are deduplicated,
   keeping the first name, and ``functional_call`` refills them via ``tie_weights``.

   :param models: Sequence or ModuleList of Modules, at least one; all must share the same
                  class, training/eval mode, parameter/buffer names, and ``requires_grad``
                  per name, otherwise ``RuntimeError`` is raised.

.. note::

   ``adnn.func.jvp(func, primals, tangents)`` and
   ``adnn.autograd.functional.jvp(func, inputs, v)`` are two parallel interfaces: the
   former is a torch.func-style curried primitive (multi-input/multi-output, direct rules),
   while the latter is an autograd.functional-style one-shot call. Both produce identical
   results; pick according to your usage style.

Functional Differentiation
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.autograd.functional.jacobian(func, inputs, create_graph=False, strict=True)

   Compute the Jacobian matrix of a function.

   This function computes the Jacobian matrix of a given function at the input point, supporting single or multiple inputs,
   single or multiple outputs, and maintains compatibility with PyTorch's jacobian function behavior.

   :param func: Function for which to compute the Jacobian matrix
   :type func: callable
   :param inputs: Input tensor(s) or list/tuple of input tensors for the function
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param create_graph: Whether to create a computation graph during gradient computation
   :type create_graph: bool, optional
   :param strict: Whether to strictly follow PyTorch's behavior specifications
   :type strict: bool, optional
   :return: Jacobian matrix representation corresponding to the input/output types
   :rtype: adnn.TN or list/tuple of adnn.TN

.. function:: adnn.autograd.functional.hessian(func, inputs, create_graph=False, strict=True)

   Compute the Hessian matrix of a function.

   This function computes the Hessian matrix of a given function at the input point, which is the Jacobian matrix of the gradient.
   It supports single or multiple inputs and maintains compatibility with PyTorch's hessian function behavior.

   :param func: Scalar-valued function for which to compute the Hessian matrix
   :type func: callable
   :param inputs: Input tensor(s) or list/tuple of input tensors for the function
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param create_graph: Whether to create a computation graph during gradient computation
   :type create_graph: bool, optional
   :param strict: If True, raises an error when output is detected to be independent of input
   :type strict: bool, optional
   :return: Hessian matrix representation corresponding to the input types
   :rtype: adnn.TN or list/tuple of adnn.TN

.. function:: adnn.autograd.functional.jvp(func, inputs, v=None, create_graph=False, strict=False)

   Compute the Jacobian-Vector Product (JVP).

   :param func: Function for which to compute JVP
   :type func: callable
   :param inputs: Input tensor(s) or list/tuple of input tensors for the function
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param v: Vector to multiply with the Jacobian matrix
   :type v: adnn.TN or list/tuple of adnn.TN, optional
   :param create_graph: Whether to create a computation graph during gradient computation, for higher-order derivative calculations
   :type create_graph: bool, optional
   :param strict: Whether to raise an error for unused inputs
   :type strict: bool, optional
   :return: Function output and JVP value
   :rtype: tuple of (adnn.TN, adnn.TN or list/tuple of adnn.TN)

.. function:: adnn.autograd.functional.vjp(func, inputs, v=None, create_graph=False, strict=False)

   Compute the Vector-Jacobian Product (VJP).

   :param func: Function for which to compute VJP
   :type func: callable
   :param inputs: Input tensor(s) or list/tuple of input tensors for the function
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param v: Vector to multiply with the Jacobian matrix
   :type v: adnn.TN or list/tuple of adnn.TN, optional
   :param create_graph: Whether to create a computation graph during gradient computation, for higher-order derivative calculations
   :type create_graph: bool, optional
   :param strict: Whether to raise an error for unused inputs
   :type strict: bool, optional
   :return: Function output and VJP value
   :rtype: tuple of (adnn.TN, adnn.TN or list/tuple of adnn.TN)

.. function:: adnn.autograd.functional.hvp(func, inputs, v, create_graph=False, strict=False)

   Compute the Hessian-Vector Product (HVP).

   :param func: Scalar-valued function for which to compute HVP
   :type func: callable
   :param inputs: Input tensor(s) or list/tuple of input tensors for the function
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param v: Vector to multiply with the Hessian matrix
   :type v: adnn.TN or list/tuple of adnn.TN
   :param create_graph: Whether to create a computation graph during gradient computation, for higher-order derivative calculations
   :type create_graph: bool, optional
   :param strict: Whether to raise an error for unused inputs
   :type strict: bool, optional
   :return: Function output and HVP value
   :rtype: tuple of (adnn.TN, adnn.TN or list/tuple of adnn.TN)

.. function:: adnn.autograd.functional.vhp(func, inputs, v, create_graph=False, strict=False)

   Compute the Vector-Hessian Product (VHP).

   :param func: Scalar-valued function for which to compute VHP
   :type func: callable
   :param inputs: Input tensor(s) or list/tuple of input tensors for the function
   :type inputs: adnn.TN or list/tuple of adnn.TN
   :param v: Vector to multiply with the Hessian matrix
   :type v: adnn.TN or list/tuple of adnn.TN
   :param create_graph: Whether to create a computation graph during gradient computation, for higher-order derivative calculations
   :type create_graph: bool, optional
   :param strict: Whether to raise an error for unused inputs
   :type strict: bool, optional
   :return: Function output and VHP value
   :rtype: tuple of (adnn.TN, adnn.TN or list/tuple of adnn.TN)

.. function:: adnn.autograd.functional.derivative(func, create_graph=False)

   Compute the derivative function of a function.

   This function returns a new function that, when called, computes the derivative of the original function func at the input point.
   Supports func with single or multiple tensor inputs, returning single or multiple tensors or scalars.
   Internally implements derivative computation based on the jacobian function.

   :param func: Function to differentiate
   :type func: callable
   :param create_graph: Whether to create a computation graph during gradient computation, defaults to False
   :type create_graph: bool, optional
   :return: Derivative function that accepts the same inputs as the original function
   :rtype: callable

Context Managers
----------------

.. function:: adnn.no_grad(func=None)

   Context manager or decorator that disables gradient computation. Operations within this context will not be recorded in the computation graph.

   :param func: Optional function to decorate
   :type func: callable, optional

.. function:: adnn.enable_grad(func=None)

   Context manager or decorator that enables gradient computation.

   :param func: Optional function to decorate
   :type func: callable, optional

.. function:: adnn.set_grad_enabled(mode=True, func=None)

   Context manager or decorator that enables or disables gradient computation.

   :param mode: True to enable gradient computation, False to disable
   :type mode: bool, optional
   :param func: Optional function to decorate
   :type func: callable, optional

Linear Algebra Module
---------------------

The ``adnn.linalg`` module provides various linear algebra operations, including matrix multiplication, decomposition, and solving.

Matrix Operations
~~~~~~~~~~~~~~~~~

.. function:: adnn.linalg.matmul(A, B, *, out=None)

   Compute the matrix product of two tensors.

   :param A: First input tensor
   :type A: adnn.TN
   :param B: Second input tensor
   :type B: adnn.TN
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``).
   :type out: adnn.TN, optional
   :return: Matrix product result
   :rtype: adnn.TN

.. function:: adnn.linalg.cross(input, other, *, dim=-1, out=None)

   Compute the cross product (vector product) of two tensors.

   :param input: First input tensor
   :type input: adnn.TN
   :param other: Second input tensor
   :type other: adnn.TN
   :param dim: Dimension along which to compute cross product, default is -1
   :type dim: int, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``).
   :type out: adnn.TN, optional
   :return: Cross product result
   :rtype: adnn.TN

Norm Computation
~~~~~~~~~~~~~~~~

.. function:: adnn.linalg.norm(A, ord=None, dim=None, keepdim=False, out=None, dtype=None)

   Compute the norm of a tensor or matrix.

   :param A: Input tensor
   :type A: adnn.TN
   :param ord: Order of norm, default is Frobenius norm
   :type ord: int or float or str, optional
   :param dim: Dimension along which to compute norm, default is None (compute norm of all elements)
   :type dim: int or tuple, optional
   :param keepdim: Whether to keep the reduced dimensions
   :type keepdim: bool, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Like torch, inputs that require grad are allowed; ``out`` is then linked into the autograd graph via an in-place copy (CopyBackwards), while ``out.requires_grad=True`` raises.
   :type out: adnn.TN, optional
   :param dtype: Data type of the output tensor
   :type dtype: adnn.dtype, optional
   :return: Norm value
   :rtype: adnn.TN

.. function:: adnn.linalg.vector_norm(x, p=None, dim=None, keepdim=False, out=None, dtype=None)

   Compute the vector norm.

   :param x: Input tensor
   :type x: adnn.TN
   :param p: Order of norm, None means the 2-norm (default); supports 0, 1, 2, -1, -2, inf, -inf; 'fro' and 'nuc' are rejected with ``ValueError``
   :type p: int or float or str, optional
   :param dim: Dimension along which to compute norm
   :type dim: int or tuple, optional
   :param keepdim: Whether to keep the reduced dimensions
   :type keepdim: bool, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Like torch, inputs that require grad are allowed; ``out`` is then linked into the autograd graph via an in-place copy (CopyBackwards), while ``out.requires_grad=True`` raises.
   :type out: adnn.TN, optional
   :param dtype: Data type of the output tensor
   :type dtype: adnn.dtype, optional
   :return: Norm value
   :rtype: adnn.TN

.. function:: adnn.linalg.matrix_norm(A, p=None, dim=None, keepdim=False, out=None, dtype=None)

   Compute the matrix norm.

   :param A: Input tensor
   :type A: adnn.TN
   :param p: Order of norm, None means the Frobenius norm (default); supports 1, 2, -1, -2, inf, -inf, 'fro', 'nuc'; 0 is rejected with ``ValueError``
   :type p: str or int or float, optional
   :param dim: Dimensions along which to compute the norm; must be a tuple of length 2 or None (an int raises ``ValueError``)
   :type dim: tuple, optional
   :param keepdim: Whether to keep the reduced dimensions
   :type keepdim: bool, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Like torch, inputs that require grad are allowed; ``out`` is then linked into the autograd graph via an in-place copy (CopyBackwards), while ``out.requires_grad=True`` raises.
   :type out: adnn.TN, optional
   :param dtype: Data type of the output tensor
   :type dtype: adnn.dtype, optional
   :return: Matrix norm value
   :rtype: adnn.TN

.. function:: adnn.linalg.cond(A, p=None, *, out=None)

   Compute the condition number of a matrix.

   :param A: Input matrix
   :type A: adnn.TN
   :param p: Type of norm, default is None (2-norm condition number)
   :type p: int or float or str, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Like torch, inputs that require grad are allowed; ``out`` is then linked into the autograd graph via an in-place copy (CopyBackwards), while ``out.requires_grad=True`` raises.
   :type out: adnn.TN, optional
   :return: Condition number
   :rtype: adnn.TN

.. function:: adnn.linalg.svdvals(A)

   Compute the singular values of a matrix.

   :param A: Input matrix
   :type A: adnn.TN
   :return: Singular values
   :rtype: adnn.TN

Matrix Decomposition
~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.linalg.det(A)

   Compute the determinant of a matrix.

   :param A: Input matrix
   :type A: adnn.TN
   :return: Determinant value
   :rtype: adnn.TN

.. function:: adnn.linalg.inv(A)

   Compute the inverse of a square matrix.

   :param A: Input square matrix
   :type A: adnn.TN
   :return: Inverse matrix
   :rtype: adnn.TN

.. function:: adnn.linalg.skew(A)

   Compute the skew-symmetric part of a matrix.

   :param A: Input matrix
   :type A: adnn.TN
   :return: Skew-symmetric matrix
   :rtype: adnn.TN

.. function:: adnn.linalg.svd(A, full_matrices=True, driver=None, out=None)

   Compute the singular value decomposition (SVD) of a matrix.

   :param A: Input matrix
   :type A: adnn.TN
   :param full_matrices: Whether to return full U and Vh matrices
   :type full_matrices: bool, optional
   :param driver: Optional LAPACK driver name; ``None`` selects the implementation default
   :type driver: str, optional
   :param out: Optional tuple of output tensors, one element per returned value (in the order (U, S, Vh)); each element must be a ``adnn.TN`` with matching shape, dtype and device. Results are written into these tensors and the tuple itself is returned. Not supported when any input or out element requires grad (raises ``RuntimeError``).
   :type out: tuple of adnn.TN, optional
   :return: Tuple of (U, S, Vh)
   :rtype: tuple

.. function:: adnn.linalg.pinv(A, atol=None, rtol=None, hermitian=False, out=None)

   Compute the Moore-Penrose pseudoinverse of a matrix.

   :param A: Input matrix of shape (\*, m, n), where \* denotes any number of batch dimensions
   :type A: adnn.TN
   :param atol: Absolute threshold used to decide whether a singular value is zero; when None, ``max singular value × rtol`` is used
   :type atol: float, optional
   :param rtol: Relative threshold used to decide whether a singular value is zero; when None, ``min(m, n) × eps`` is used
   :type rtol: float, optional
   :param hermitian: Whether to assume the input is Hermitian or real symmetric, default False; kept for signature compatibility with torch and currently has no special treatment
   :type hermitian: bool, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``).
   :type out: adnn.TN, optional
   :return: Pseudoinverse matrix of shape (\*, n, m)
   :rtype: adnn.TN

Eigenvalue Decomposition
~~~~~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.linalg.eig(A, *, out=None)

   Compute the eigenvalues and eigenvectors of a square matrix.

   :param A: Input square matrix
   :type A: adnn.TN
   :param out: Optional tuple of output tensors, one element per returned value (in the order (eigenvalues, eigenvectors)); each element must be a ``adnn.TN`` with matching shape, dtype and device. Results are written into these tensors and the tuple itself is returned. Not supported when any input or out element requires grad (raises ``RuntimeError``).
   :type out: tuple of adnn.TN, optional
   :return: Tuple of (eigenvalues, eigenvectors)
   :rtype: tuple

.. function:: adnn.linalg.eigh(A, *, UPLO='L', out=None)

   Compute the eigenvalues and eigenvectors of a Hermitian (or real symmetric) matrix.

   :param A: Input Hermitian matrix
   :type A: adnn.TN
   :param UPLO: Specifies whether to use upper ('U') or lower ('L') triangular part
   :type UPLO: str, optional
   :param out: Optional tuple of output tensors, one element per returned value (in the order (eigenvalues, eigenvectors)); each element must be a ``adnn.TN`` with matching shape, dtype and device. Results are written into these tensors and the tuple itself is returned. Not supported when any input or out element requires grad (raises ``RuntimeError``).
   :type out: tuple of adnn.TN, optional
   :return: Tuple of (eigenvalues, eigenvectors)
   :rtype: tuple

Linear Equation Solving
~~~~~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.linalg.lstsq(A, B, *, rcond=None, out=None)

   Compute the least-squares solution.

   :param A: Coefficient matrix of shape (\*, m, n)
   :type A: adnn.TN
   :param B: Observation vector or matrix of shape (\*, m) or (\*, m, k)
   :type B: adnn.TN
   :param rcond: Relative condition number threshold for singular value truncation (keyword-only); when None, ``max(m, n) × eps`` is used
   :type rcond: float, optional
   :param out: Optional tuple of output tensors, one element per returned value (in the order (solution, residuals, rank, singular_values)); each element must be a ``adnn.TN`` with matching shape, dtype and device. Results are written into these tensors and the tuple itself is returned. Not supported when any input or out element requires grad (raises ``RuntimeError``).
   :type out: tuple of adnn.TN, optional
   :return: Tuple of (solution, residuals, rank, singular_values)
   :rtype: tuple

.. function:: adnn.linalg.lu(A, *, pivot=True, out=None)

   Compute the LU decomposition of a matrix.

   :param A: Input matrix
   :type A: adnn.TN
   :param pivot: Whether to perform pivoting
   :type pivot: bool, optional
   :param out: Optional tuple of output tensors, one element per returned value (in the order (P, L, U)); each element must be a ``adnn.TN`` with matching shape, dtype and device. Results are written into these tensors and the tuple itself is returned. Not supported when any input or out element requires grad (raises ``RuntimeError``).
   :type out: tuple of adnn.TN, optional
   :return: Tuple of (P, L, U)
   :rtype: tuple

.. function:: adnn.linalg.solve(A, B, *, left=True, out=None)

   Solve ``AX = B`` when ``left=True``, or ``XA = B`` when ``left=False``.

   :param A: Coefficient matrix
   :type A: adnn.TN
   :param B: Right-hand side vector or matrix
   :type B: adnn.TN
   :param left: Whether to solve a left-sided system
   :type left: bool, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``).
   :type out: adnn.TN, optional
   :return: Solution vector or matrix
   :rtype: adnn.TN

.. function:: adnn.linalg.solve_triangular(A, B, *, upper=False, unit_diagonal=False)

   Solve a triangular system ``AX = B``.

   :param A: Square triangular coefficient matrix or batch of matrices
   :type A: adnn.TN
   :param B: Right-hand side matrix or batch of matrices with shape ``(..., n, p)``
   :type B: adnn.TN
   :param upper: Whether ``A`` is upper triangular; otherwise it is lower triangular
   :type upper: bool, optional
   :param unit_diagonal: Whether to treat the diagonal of ``A`` as all ones
   :type unit_diagonal: bool, optional
   :return: Solution with the broadcast batch shape and right-hand side shape
   :rtype: adnn.TN

.. function:: adnn.linalg.qr(A, mode='reduced', *, out=None)

   Compute the QR decomposition of a matrix.

   :param A: Input matrix
   :type A: adnn.TN
   :param mode: Decomposition mode, 'reduced' or 'complete'
   :type mode: str, optional
   :param out: Optional tuple of output tensors, one element per returned value (in the order (Q, R)); each element must be a ``adnn.TN`` with matching shape, dtype and device. Results are written into these tensors and the tuple itself is returned. Not supported when any input or out element requires grad (raises ``RuntimeError``).
   :type out: tuple of adnn.TN, optional
   :return: Tuple of (Q, R)
   :rtype: tuple

.. function:: adnn.linalg.cholesky(input, upper=False, *, out=None)

   Compute the Cholesky decomposition of a positive-definite matrix.

   :param input: Input positive-definite matrix
   :type input: adnn.TN
   :param upper: Whether to return upper triangular matrix, default is False (lower)
   :type upper: bool, optional
   :param out: Optional output tensor. Must be a ``adnn.TN`` with the same shape, dtype and device as the result; when provided, the result is written into it and the tensor itself is returned. Not supported when any input or ``out`` requires grad (raises ``RuntimeError``).
   :type out: adnn.TN, optional
   :return: Cholesky factor
   :rtype: adnn.TN

Neural Network Modules
----------------------

Base Classes
~~~~~~~~~~~~

.. class:: adnn.nn.Module()

   Base class for all neural network modules.

   .. method:: __init__()

      Initialize the module.

   .. method:: forward(*args, **kwargs)

      Define the forward pass of the module.

      :param args: Input arguments
      :param kwargs: Keyword arguments
      :return: Output of the forward pass

   .. method:: parameters(recurse=True)

      Get all trainable parameters.

      :param recurse: Whether to include parameters of descendant modules
      :type recurse: bool, optional
      :return: Iterator over parameters
      :rtype: iterator of adnn.nn.Parameter

   .. method:: register_buffer(name, a_tensor, persistent=True)

      Register a buffer with the module.

      :param name: Buffer name
      :type name: str
      :param a_tensor: The ``adnn.TN`` or ``None`` to register
      :param persistent: Whether to include the buffer in ``state_dict()``. When ``False``, the buffer remains accessible but is omitted when saving; it is not required when loading, and an explicitly supplied key is reported as unexpected
      :type persistent: bool, optional

   .. method:: get_extra_state()

      Return extra state to include in ``state_dict()``. The default implementation saves no state.

      Subclasses may override this method to save any serializable object and should also
      override ``set_extra_state()``. Once overridden, the result is saved under
      ``<prefix>_extra_state`` even when it is ``None``.

      :return: Extra state
      :rtype: Any

   .. method:: set_extra_state(state)

      Set extra state loaded from a ``state_dict``. The default implementation ignores it.

      When a subclass overrides this method, the corresponding ``_extra_state`` key becomes
      required during loading.

      :param state: Extra state to restore
      :type state: Any

   .. method:: state_dict(destination=None, prefix='', keep_vars=False)

      Return an ordered state dictionary containing parameters, persistent buffers, and extra
      state, recursively including child modules.

      :param destination: Optional destination dictionary; a new ``OrderedDict`` is created when omitted
      :param prefix: Prefix added to state keys
      :type prefix: str
      :param keep_vars: When ``True``, preserve the original parameter and buffer objects; by default, return ``TN`` objects detached from the graph but sharing their underlying storage
      :type keep_vars: bool
      :return: State dictionary
      :rtype: collections.OrderedDict

   .. method:: load_state_dict(state_dict, strict=True, assign=False)

      Load a state dictionary into this module and its children.

      :param state_dict: State Mapping whose values may be ``TN``, NumPy arrays, or CuPy arrays
      :param strict: Whether state keys must match exactly. When ``False``, missing and unexpected keys are returned, but type, shape, copy, and extra-state setter errors are still raised
      :type strict: bool
      :param assign: When ``True``, replace parameter and buffer objects using the input dtype/device while preserving the target parameter's ``requires_grad``; by default, copy in place and preserve target object properties
      :type assign: bool
      :return: NamedTuple containing ``missing_keys`` and ``unexpected_keys``; displays ``<All keys matched successfully>`` when both are empty
      :raises TypeError: If ``state_dict`` is not a Mapping
      :raises RuntimeError: If strict loading finds missing or unexpected keys, or if a type, shape, or copy error occurs

   .. method:: register_state_dict_pre_hook(hook)

      Register a pre-hook executed before saving this module's state.

      The hook signature is ``hook(module, prefix, keep_vars) -> None``.

      :param hook: Hook to register
      :return: Handle that can remove the hook
      :rtype: RemovableHandle

   .. method:: register_state_dict_post_hook(hook)

      Register a post-hook executed after this module and its children have been saved.

      The hook signature is ``hook(module, state_dict, prefix, local_metadata) -> None``.
      It may modify the state dictionary in place; returning a non-``None`` value raises
      ``RuntimeError``.

      :param hook: Hook to register
      :return: Handle that can remove the hook
      :rtype: RemovableHandle

   .. method:: register_load_state_dict_pre_hook(hook)

      Register a pre-hook executed before loading this module's state.

      The hook signature is ``hook(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs) -> None``.
      The hook receives the loading process's shallow copy, so it does not directly modify
      the caller's Mapping.

      :param hook: Hook to register
      :return: Handle that can remove the hook
      :rtype: RemovableHandle

   .. method:: register_load_state_dict_post_hook(hook)

      Register a post-hook executed after this module and its children have been loaded.

      The hook signature is ``hook(module, incompatible_keys) -> None``. It may modify
      ``missing_keys`` and ``unexpected_keys`` in place, affecting the final strict check;
      returning a non-``None`` value raises ``AssertionError``.

      :param hook: Hook to register
      :return: Handle that can remove the hook
      :rtype: RemovableHandle

.. class:: adnn.nn.RemovableHandle(hook_dict)

   Handle returned by hook-registration methods, used to remove the registered hook.

   :param hook_dict: Dictionary managed by the module in which the hook is stored
   :type hook_dict: dict

   .. method:: remove()

      Remove the hook if it is still registered. Calling this method more than once is safe.

   The handle is also a context manager and removes its hook when the context exits.

.. class:: adnn.nn.Parameter(data=None, requires_grad=True)

   Trainable parameter class for storing model parameters.

   :param data: Parameter tensor, or ``None`` for an empty parameter
   :type data: adnn.TN, optional
   :param requires_grad: Whether to track gradients
   :type requires_grad: bool, optional

Container Modules
~~~~~~~~~~~~~~~~~~

.. class:: adnn.nn.Sequential(*modules)

   Container that applies a sequence of modules in order.

   :param modules: List of modules
   :type modules: list of adnn.Module

.. class:: adnn.nn.ModuleList(modules=None)

   Container class for storing a list of modules.

   This container allows storing multiple modules in list form and provides convenient access and iteration methods. All submodules are properly registered to appear in the parameter list.

   :param modules: List of modules for initialization
   :type modules: list of adnn.Module, optional

.. class:: adnn.nn.ModuleDict(modules=None)

   Container class for storing a dictionary of modules.

   This container allows storing modules using string keys and provides dictionary-like access methods. All submodules are properly registered.

   :param modules: Dictionary of modules for initialization
   :type modules: dict of {str: adnn.Module}, optional

.. class:: adnn.nn.ParameterList(parameters=None)

   Container class for storing a list of parameters.

   This container allows storing multiple parameters in list form. All parameters are properly registered to appear in the parameter list.

   :param parameters: List of parameters for initialization
   :type parameters: list of adnn.Parameter, optional

.. class:: adnn.nn.ParameterDict(parameters=None)

   Container class for storing a dictionary of parameters.

   This container allows storing parameters using string keys and provides dictionary-like access methods. All parameters are properly registered.

   :param parameters: Dictionary of parameters for initialization
   :type parameters: dict of {str: adnn.Parameter}, optional

Linear Layers
~~~~~~~~~~~~~

.. class:: adnn.nn.Linear(in_features, out_features, bias=True, device=None, dtype=None)

   Fully connected linear layer. By default, weights use ``kaiming_uniform_(weight, a=sqrt(5))``;
   when enabled, bias is sampled uniformly from ``[-1 / sqrt(in_features), 1 / sqrt(in_features)]``.

   :param in_features: Number of input features
   :type in_features: int
   :param out_features: Number of output features
   :type out_features: int
   :param bias: Whether to include bias term
   :type bias: bool, optional
   :param device: Device for the parameters
   :param dtype: Data type for the parameters

.. class:: adnn.nn.SwiGLU(in_features, hidden_features=None, bias=True)

   Gated feed-forward block applying a linear projection, splitting its output into ``gate`` and ``up``, and returning ``silu(gate) * up``.

   :param in_features: Number of input features
   :param hidden_features: Output feature size; defaults to ``in_features``
   :param bias: Whether the linear projection includes a bias
   :type bias: bool, optional

.. class:: adnn.nn.KANLinear(in_features, out_features, grid_size=5, spline_order=3, scale_noise=0.1, scale_base=1.0, scale_spline=1.0, enable_standalone_scale_spline=True, base_activation=adnn.nn.SiLU, grid_eps=0.02, grid_range=[-1, 1])

   Kolmogorov-Arnold linear layer combining a base-activation path with a learnable B-spline path.

   :param in_features: Number of input features
   :param out_features: Number of output features
   :param grid_size: Number of grid intervals
   :param spline_order: B-spline order
   :param scale_noise: Noise scale used to initialize spline coefficients
   :param scale_base: Base-weight initialization scale
   :param scale_spline: Spline-weight scale
   :param enable_standalone_scale_spline: Whether to learn an independent spline scaler
   :param base_activation: Activation class for the base path; instantiated without arguments
   :param grid_eps: Interpolation coefficient used when updating the grid
   :param grid_range: Initial grid range

.. class:: adnn.nn.KAN(layers_hidden, grid_size=5, spline_order=3, scale_noise=0.1, scale_base=1.0, scale_spline=1.0, base_activation=adnn.nn.SiLU, grid_eps=0.02, grid_range=[-1, 1])

   Multi-layer Kolmogorov-Arnold network composed of consecutive :class:`adnn.nn.KANLinear` layers.

   :param layers_hidden: Sequence of input, hidden, and output feature sizes
   :param grid_size: Number of grid intervals in each layer
   :param spline_order: B-spline order
   :param scale_noise: Noise scale used to initialize spline coefficients
   :param scale_base: Base-weight initialization scale
   :param scale_spline: Spline-weight scale
   :param base_activation: Activation class for each base path
   :param grid_eps: Interpolation coefficient used when updating grids
   :param grid_range: Initial grid range

Convolutional Layers
~~~~~~~~~~~~~~~~~~~~

All convolution layers accept unbatched input ``(C_in, *)`` and batched input ``(N, C_in, *)``, with corresponding output forms. Numeric ``padding`` means zero padding; ``'same'`` requires unit stride and preserves spatial dimensions, while ``'valid'`` applies no padding. Non-zero ``padding_mode`` explicitly pads the input before applying a zero-padded convolution.

.. class:: adnn.nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)

   1D convolutional layer.

   Applies convolution operations to 1D inputs, extracting features and generating new feature maps.

   :param in_channels: Number of input channels
   :type in_channels: int
   :param out_channels: Number of output channels
   :type out_channels: int
   :param kernel_size: Kernel size
   :type kernel_size: int or tuple
   :param stride: Stride
   :type stride: int or tuple, optional
   :param padding: Numeric zero padding, or the string ``'same'`` or ``'valid'``
   :type padding: int, tuple or str, optional
   :param dilation: Spacing between kernel elements
   :type dilation: int or tuple, optional
   :param groups: Grouping between input and output channels; both channel counts must be divisible by groups
   :type groups: int, optional
   :param bias: Whether to use bias term
   :type bias: bool, optional
   :param padding_mode: ``zeros``, ``reflect``, ``replicate``, or ``circular``
   :type padding_mode: str, optional
   :param device: Device for the parameters
   :param dtype: Data type for the parameters

.. class:: adnn.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)

   2D convolutional layer.

   Applies convolution operations to 2D inputs, extracting image features and generating new feature maps.

   :param in_channels: Number of input channels
   :type in_channels: int
   :param out_channels: Number of output channels
   :type out_channels: int
   :param kernel_size: Kernel size
   :type kernel_size: int or tuple
   :param stride: Stride
   :type stride: int or tuple, optional
   :param padding: Numeric zero padding, or the string ``'same'`` or ``'valid'``
   :type padding: int, tuple or str, optional
   :param dilation: Spacing between kernel elements
   :type dilation: int or tuple, optional
   :param groups: Grouping between input and output channels; both channel counts must be divisible by groups
   :type groups: int, optional
   :param bias: Whether to use bias term
   :type bias: bool, optional
   :param padding_mode: ``zeros``, ``reflect``, ``replicate``, or ``circular``
   :type padding_mode: str, optional
   :param device: Device for the parameters
   :param dtype: Data type for the parameters

.. class:: adnn.nn.Conv3d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)

   3D convolutional layer.

   Applies convolution operations to 3D inputs, commonly used for feature extraction in video, volumetric data, etc.

   :param in_channels: Number of input channels
   :type in_channels: int
   :param out_channels: Number of output channels
   :type out_channels: int
   :param kernel_size: Kernel size
   :type kernel_size: int or tuple
   :param stride: Stride
   :type stride: int or tuple, optional
   :param padding: Numeric zero padding, or the string ``'same'`` or ``'valid'``
   :type padding: int, tuple or str, optional
   :param dilation: Spacing between kernel elements
   :type dilation: int or tuple, optional
   :param groups: Grouping between input and output channels; both channel counts must be divisible by groups
   :type groups: int, optional
   :param bias: Whether to use a bias term
   :type bias: bool, optional
   :param padding_mode: ``zeros``, ``reflect``, ``replicate``, or ``circular``
   :type padding_mode: str, optional
   :param device: Device for the parameters
   :param dtype: Data type for the parameters

Pooling Layers
~~~~~~~~~~~~~~~

Standard pooling layers support unbatched input with the same shape convention as convolution layers. Max pooling uses negative-infinity padding and returns indices flattened over each sample's spatial dimensions. ``ceil_mode`` discards windows starting in trailing padding. For average pooling, ``count_include_pad`` controls only explicit zero padding; implicit cells added to complete a trailing ``ceil_mode`` window never contribute to the divisor.

.. class:: adnn.nn.MaxPool1d(kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False)

   1D max pooling layer.

   Applies max pooling to 1D inputs, used for extracting key features from sequence data and reducing data dimensions.

   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window
   :type stride: int or tuple, optional
   :param padding: Negative-infinity padding added to the input
   :type padding: int or tuple, optional
   :param dilation: Spacing between pooling window elements
   :type dilation: int or tuple, optional
   :param return_indices: Whether to return indices of maximum values
   :type return_indices: bool, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional

.. class:: adnn.nn.MaxPool2d(kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False)

   2D max pooling layer.

   Applies max pooling to 2D inputs, commonly used for feature extraction and dimension reduction in image data.

   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window
   :type stride: int or tuple, optional
   :param padding: Negative-infinity padding added to the input
   :type padding: int or tuple, optional
   :param dilation: Spacing between pooling window elements
   :type dilation: int or tuple, optional
   :param return_indices: Whether to return indices of maximum values
   :type return_indices: bool, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional

.. class:: adnn.nn.MaxPool3d(kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False)

   3D max pooling layer.

   Applies max pooling to 3D inputs, commonly used for feature extraction in video, volumetric data, etc.

   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window
   :type stride: int or tuple, optional
   :param padding: Negative-infinity padding added to the input
   :type padding: int or tuple, optional
   :param dilation: Spacing between pooling window elements
   :type dilation: int or tuple, optional
   :param return_indices: Whether to return indices of maximum values
   :type return_indices: bool, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional

.. class:: adnn.nn.AvgPool1d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True)

   1D average pooling layer.

   Applies average pooling to 1D inputs, used for smoothing sequence data features and reducing data dimensions.

   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window
   :type stride: int or tuple, optional
   :param padding: Zero-padding added to all sides of the input
   :type padding: int or tuple, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional
   :param count_include_pad: Whether to include explicit zero-padding when calculating the average
   :type count_include_pad: bool, optional

.. class:: adnn.nn.AvgPool2d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

   2D average pooling layer.

   Applies average pooling to 2D inputs, commonly used for feature smoothing and dimension reduction in image data.

   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window
   :type stride: int or tuple, optional
   :param padding: Zero-padding added to all sides of the input
   :type padding: int or tuple, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional
   :param count_include_pad: Whether to include explicit zero-padding when calculating the average
   :type count_include_pad: bool, optional
   :param divisor_override: Non-zero value used as the averaging divisor
   :type divisor_override: int or float, optional

.. class:: adnn.nn.AvgPool3d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

   3D average pooling layer.

   Applies average pooling to 3D inputs, commonly used for feature smoothing and dimension reduction in video, volumetric data, etc.

   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window
   :type stride: int or tuple, optional
   :param padding: Zero-padding added to all sides of the input
   :type padding: int or tuple, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional
   :param count_include_pad: Whether to include explicit zero-padding when calculating the average
   :type count_include_pad: bool, optional
   :param divisor_override: Non-zero value used as the averaging divisor
   :type divisor_override: int or float, optional

Adaptive Pooling Layers
~~~~~~~~~~~~~~~~~~~~~~~

All adaptive pooling layers support unbatched input. Along each spatial dimension, output ``i`` uses the half-open interval ``[floor(i*L_in/L_out), ceil((i+1)*L_in/L_out))``. ``output_size`` accepts an integer or a list/tuple; in 2D and 3D, individual entries may be ``None`` to inherit the input dimension, while 1D does not accept ``None``. Zero-length outputs are supported in the forward pass, but backward propagation raises an error. Adaptive max-pooling indices are also flattened over each sample's spatial dimensions.

.. class:: adnn.nn.AdaptiveAvgPool1d(output_size)

   1D adaptive average pooling layer.

   Divides each channel into windows according to the requested output length.

   :param output_size: Target output length; an integer or single-element list/tuple, with no support for None; an integer or single-element list/tuple, with no support for None
   :type output_size: int, list or tuple

.. class:: adnn.nn.AdaptiveAvgPool2d(output_size)

   2D adaptive average pooling layer.

   Divides the input into windows according to the requested spatial output size.

   :param output_size: Target size; an integer or (H, W) list/tuple, whose entries may be None to preserve input dimensions
   :type output_size: int, list or tuple

.. class:: adnn.nn.AdaptiveAvgPool3d(output_size)

   3D adaptive average pooling layer.

   Divides volumetric data into windows according to the requested spatial output size.

   :param output_size: Target size; an integer or (D, H, W) list/tuple, whose entries may be None to preserve input dimensions
   :type output_size: int, list or tuple

.. class:: adnn.nn.AdaptiveMaxPool1d(output_size, return_indices=False)

   1D adaptive max pooling layer.

   Divides each channel into windows according to the requested output length.

   :param output_size: Target output length; an integer or single-element list/tuple, with no support for None; an integer or single-element list/tuple, with no support for None
   :type output_size: int, list or tuple
   :param return_indices: Whether to return indices of maximum values
   :type return_indices: bool, optional

.. class:: adnn.nn.AdaptiveMaxPool2d(output_size, return_indices=False)

   2D adaptive max pooling layer.

   Divides the input into windows according to the requested spatial output size.

   :param output_size: Target size; an integer or (H, W) list/tuple, whose entries may be None to preserve input dimensions
   :type output_size: int, list or tuple
   :param return_indices: Whether to return indices of maximum values
   :type return_indices: bool, optional

.. class:: adnn.nn.AdaptiveMaxPool3d(output_size, return_indices=False)

   3D adaptive max pooling layer.

   Divides volumetric data into windows according to the requested spatial output size.

   :param output_size: Target size; an integer or (D, H, W) list/tuple, whose entries may be None to preserve input dimensions
   :type output_size: int, list or tuple
   :param return_indices: Whether to return indices of maximum values
   :type return_indices: bool, optional

Normalization Layers
~~~~~~~~~~~~~~~~~~~~

.. class:: adnn.nn.BatchNorm1d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None)

   1D batch normalization layer.

   Normalizes the channel dimension of 2D or 3D input tensors to have zero mean and unit variance, improving training convergence and model generalization.

   :param num_features: Number of features (channel dimension)
   :type num_features: int
   :param eps: Small value to avoid division by zero
   :type eps: float, optional
   :param momentum: Momentum for running statistics
   :type momentum: float, optional
   :param affine: Whether to include learnable affine parameters
   :type affine: bool, optional
   :param track_running_stats: Whether to track running mean and variance
   :type track_running_stats: bool, optional
   :param device: Device for parameters and buffers
   :param dtype: Data type for parameters and buffers

.. class:: adnn.nn.BatchNorm2d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None)

   2D batch normalization layer.

   :param num_features: Number of features
   :type num_features: int
   :param eps: Small value to avoid division by zero
   :type eps: float, optional
   :param momentum: Momentum for running statistics
   :type momentum: float, optional
   :param affine: Whether to include learnable affine parameters
   :type affine: bool, optional
   :param track_running_stats: Whether to track running mean and variance
   :type track_running_stats: bool, optional
   :param device: Device for parameters and buffers
   :param dtype: Data type for parameters and buffers

.. class:: adnn.nn.BatchNorm3d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None)

   3D batch normalization layer.

   Normalizes the channel dimension of 5D input tensors (N, C, D, H, W) to have zero mean and unit variance, improving training convergence and model generalization.

   :param num_features: Number of features (channel dimension)
   :type num_features: int
   :param eps: Small value to avoid division by zero
   :type eps: float, optional
   :param momentum: Momentum for running statistics
   :type momentum: float, optional
   :param affine: Whether to include learnable affine parameters
   :type affine: bool, optional
   :param track_running_stats: Whether to track running mean and variance
   :type track_running_stats: bool, optional
   :param device: Device for parameters and buffers
   :param dtype: Data type for parameters and buffers

.. class:: adnn.nn.LayerNorm(normalized_shape, eps=1e-05, affine=True, bias=True, device=None, dtype=None)

   Layer normalization layer, normalizes specified dimensions.

   Compatible with torch.nn.LayerNorm, normalizes specified dimensions of input tensors to have zero mean and unit variance.

   :param normalized_shape: Integer or tuple specifying dimensions to normalize
   :type normalized_shape: int or tuple
   :param eps: Small value added to variance to avoid division by zero
   :type eps: float, optional
   :param affine: Whether to include the learnable affine weight; default True
   :type affine: bool, optional
   :param bias: Whether to include a learnable bias when affine=True; bias=False registers it as None
   :type bias: bool, optional
   :param device: Device for parameters and buffers
   :type device: optional
   :param dtype: Data type for parameters and buffers
   :type dtype: optional

.. class:: adnn.nn.RMSNorm(normalized_shape, eps=None, elementwise_affine=True, device=None, dtype=None)

   Normalize the trailing dimensions by their root mean square without subtracting the mean, optionally applying a learned weight. RMSNorm has no bias term.

   :param normalized_shape: Integer or tuple specifying the trailing dimensions to normalize
   :param eps: Value added to the mean square; None uses the machine epsilon of the input's real dtype
   :type eps: float or None, optional
   :param elementwise_affine: Whether to learn an affine weight
   :type elementwise_affine: bool, optional
   :param device: Device for the weight
   :param dtype: Data type for the weight

.. class:: adnn.nn.Flatten(start_dim=1, end_dim=-1)

   Layer that flattens tensor dimensions, removing all dimensions from start_dim to end_dim.

   Typically used after convolutional layers and before fully connected layers to flatten multi-dimensional convolution results into 1D vectors.

   :param start_dim: Dimension to start flattening from
   :type start_dim: int, optional
   :param end_dim: Dimension to end flattening at
   :type end_dim: int, optional

Activation Function Modules
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. class:: adnn.nn.CELU(alpha=1.0, inplace=False)

   Apply ``max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`` element-wise.

   :param alpha: Scale of the negative-value exponential term
   :param inplace: Accepted for interface compatibility
   :type inplace: bool, optional

.. class:: adnn.nn.ELU(alpha=1.0, inplace=False)

   Apply ``x`` for positive inputs and ``alpha * (exp(x) - 1)`` otherwise.

   :param alpha: Scale of the negative-value exponential term
   :param inplace: Accepted for interface compatibility
   :type inplace: bool, optional

.. class:: adnn.nn.SELU(inplace=False)

   Apply the scaled exponential linear unit with its standard fixed scale and alpha constants.

   :param inplace: Accepted for interface compatibility
   :type inplace: bool, optional

.. class:: adnn.nn.SiLU()

   Apply the sigmoid linear unit ``x * sigmoid(x)`` element-wise.

.. class:: adnn.nn.ReLU()

   ReLU activation function.

   Applies the rectified linear unit function element-wise: ``ReLU(x) = max(0, x)``.

.. class:: adnn.nn.LeakyReLU(alpha=0.01)

   Leaky ReLU activation function.

   Applies ``max(x, alpha * x)`` element-wise.

   :param alpha: Slope of the negative region
   :type alpha: float, optional

.. class:: adnn.nn.RReLU(lower=0.125, upper=0.3333333333333333)

   Randomized Leaky ReLU activation function.

   :param lower: Lower bound of the uniform distribution used during training
   :type lower: float, optional
   :param upper: Upper bound of the uniform distribution used during training
   :type upper: float, optional

.. class:: adnn.nn.PReLU(num_parameters=1, init=0.25)

   Parametric ReLU activation function

   Applies the parametric rectified linear unit function element-wise, where a is a learnable parameter

   :param num_parameters: Number of learnable parameters
   :type num_parameters: int, optional
   :param init: Initial value of parameters
   :type init: float, optional

.. class:: adnn.nn.Sigmoid()

   Sigmoid activation function

   Applies the sigmoid function element-wise, mapping values to the [0, 1] range

.. class:: adnn.nn.Tanh()

   Tanh activation function

   Applies the hyperbolic tangent function element-wise, mapping values to the [-1, 1] range

.. class:: adnn.nn.Softmax(dim=-1)

   Softmax activation function

   Applies the softmax function along the specified dimension

   :param dim: Dimension to apply softmax
   :type dim: int, optional

.. class:: adnn.nn.LogSoftmax(dim=-1)

   Log-Softmax activation function

   Applies the log-softmax function along the specified dimension

   :param dim: Dimension to apply log-softmax
   :type dim: int, optional

.. class:: adnn.nn.GELU(approximate='none')

   Gaussian Error Linear Unit activation. ``approximate='none'`` uses the exact formula
   ``GELU(x) = x * Φ(x)``; ``approximate='tanh'`` uses the tanh approximation.

   :param approximate: Computation mode, either 'none' or 'tanh'; default 'none'
   :type approximate: str, optional

.. class:: adnn.nn.Softplus(beta=1, threshold=20)

   Softplus activation function

   Applies the Softplus activation function element-wise: Softplus(x) = (1 / beta) * log(1 + exp(beta * x))

   :param beta: Slope of the linear part
   :type beta: float, optional
   :param threshold: Threshold for numerical stability
   :type threshold: float, optional

Dropout Layers
~~~~~~~~~~~~~~~

.. class:: adnn.nn.Dropout(p=0.5, inplace=False)

   Dropout layer for preventing overfitting.

   :param p: Dropout probability in [0, 1]; p=1 produces zero outputs and zero input gradients
   :type p: float, optional
   :param inplace: Whether to perform the operation in place
   :type inplace: bool, optional

.. class:: adnn.nn.Dropout2d(p=0.5, inplace=False)

   2D dropout layer for preventing overfitting.

   During training, randomly zeroes entire channels of the input tensor with probability p, and scales remaining channels by 1/(1-p).
   During evaluation, no operation is performed.

   :param p: Dropout probability
   :type p: float, optional
   :param inplace: Whether to perform operation in-place
   :type inplace: bool, optional

.. class:: adnn.nn.Dropout3d(p=0.5, inplace=False)

   3D dropout layer for preventing overfitting.

   During training, randomly zeroes entire channels of the input tensor with probability p, and scales remaining channels by 1/(1-p).
   During evaluation, no operation is performed.

   :param p: Dropout probability
   :type p: float, optional
   :param inplace: Whether to perform operation in-place
   :type inplace: bool, optional

Embedding Layer
~~~~~~~~~~~~~~~~

.. class:: adnn.nn.Embedding(num_embeddings, embedding_dim, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False, device=None, dtype=None)

   Embedding layer that converts int32 or int64 indices to dense vectors. Out-of-range indices raise IndexError.

   The embedding layer is a fundamental component in neural networks for handling categorical features and sequence data.
   
   :param num_embeddings: Number of embedding vectors, i.e., vocabulary size
   :type num_embeddings: int
   :param embedding_dim: Dimension of each embedding vector
   :type embedding_dim: int
   :param padding_idx: If specified, embedding vectors at this index do not participate in gradient computation and remain unchanged during training
   :type padding_idx: int, optional
   :param max_norm: If specified, each forward pass in-place renormalizes only referenced embedding rows whose norms exceed this value
   :type max_norm: float, optional
   :param norm_type: p-value for norm calculation, defaults to 2 (L2 norm)
   :type norm_type: float, optional
   :param scale_grad_by_freq: If True, gradients will be scaled by frequency of each word in mini-batch
   :type scale_grad_by_freq: bool, optional
   :param sparse: Sparse gradients are not supported; sparse=True raises NotImplementedError
   :type sparse: bool, optional
   :param dtype: Data type for embedding weights
   :type dtype: np.dtype, optional
   :param device: Device for embedding weights
   :type device: str|int|Device, optional

Loss Function Modules
~~~~~~~~~~~~~~~~~~~~~

.. class:: adnn.nn.L1Loss(reduction='mean')

   Mean absolute error loss, computes absolute error between input and target values.

   :param reduction: Specifies the reduction to apply to the output
   :type reduction: str, optional

.. class:: adnn.nn.MSELoss(reduction='mean')

   Mean squared error loss, computes squared error between input and target values.

   :param reduction: Specifies the reduction to apply to the output
   :type reduction: str, optional

.. class:: adnn.nn.NLLLoss(weight=None, ignore_index=-100, reduction='mean')

   Negative log likelihood loss, used for probability prediction in classification tasks.

   :param weight: Manual scaling weight for each class
   :type weight: adnn.TN, optional
   :param ignore_index: Specifies target value to ignore
   :type ignore_index: int, optional
   :param reduction: Specifies the reduction to apply to the output
   :type reduction: str, optional

.. class:: adnn.nn.CrossEntropyLoss(weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0)

   Cross entropy loss, combines LogSoftmax and NLLLoss in one class, commonly used for multi-class classification tasks.

   :param weight: Manual scaling weight for each class
   :type weight: adnn.TN, optional
   :param ignore_index: Specifies target value to ignore
   :type ignore_index: int, optional
   :param reduction: Specifies the reduction to apply to the output
   :param label_smoothing: Amount of label smoothing in ``[0, 1]``
   :type label_smoothing: float, optional
   :type reduction: str, optional

.. class:: adnn.nn.BCELoss(weight=None, reduction='mean')

   Binary cross entropy loss, computes binary classification error between target and output on probability inputs.
   The log is clamped to -100 (same as PyTorch); the gradient is zero inside the clamped region.

   :param weight: Manual scaling weight for each batch element
   :type weight: adnn.TN, optional
   :param reduction: Specifies the reduction to apply to the output
   :type reduction: str, optional

.. class:: adnn.nn.BCEWithLogitsLoss(weight=None, pos_weight=None, reduction='mean')

   Binary cross entropy loss with logits, computes binary cross entropy directly on input logits.

   :param weight: Manual scaling weight for each batch element
   :type weight: adnn.TN, optional
   :param pos_weight: Weight for positive examples
   :type pos_weight: adnn.TN, optional
   :param reduction: Specifies the reduction to apply to the output
   :type reduction: str, optional

.. class:: adnn.nn.HuberLoss(delta=1.0, reduction='mean')

   Huber loss function, uses squared error when error is less than delta, otherwise uses linear error.

   :param delta: Threshold at which the loss function changes from quadratic to linear
   :type delta: float, optional
   :param reduction: Specifies the reduction to apply to the output
   :type reduction: str, optional

.. class:: adnn.nn.SmoothL1Loss(beta=1.0, reduction='mean')

   Smooth L1 loss, combines advantages of L1 and L2 losses, uses quadratic loss for small errors and linear loss for large errors.

   :param beta: Threshold controlling transition from quadratic to linear loss
   :type beta: float, optional
   :param reduction: Specifies the reduction to apply to the output
   :type reduction: str, optional

.. class:: adnn.nn.KLDivLoss(reduction='mean', log_target=False)

   Kullback-Leibler divergence loss in point-wise form.
   ``reduction='batchmean'`` divides by the batch size and is the mathematically correct KL divergence.

   :param reduction: Specifies the reduction to apply to the output ('none' | 'mean' | 'sum' | 'batchmean')
   :type reduction: str, optional
   :param log_target: Whether the target is passed in log space
   :type log_target: bool, optional

.. class:: adnn.nn.PoissonNLLLoss(log_input=True, full=False, eps=1e-08, reduction='mean')

   Poisson negative log likelihood loss used for count regression.

   :param log_input: Whether the input is expected in log space
   :type log_input: bool, optional
   :param full: Whether to add the Stirling approximation term (full KL form)
   :type full: bool, optional
   :param eps: Small value added to the input when ``log_input=False`` to avoid log(0)
   :type eps: float, optional
   :param reduction: Specifies the reduction to apply to the output
   :type reduction: str, optional

.. class:: adnn.nn.GaussianNLLLoss(*, full=False, eps=1e-06, reduction='mean')

   Gaussian negative log likelihood loss, ``forward(input, target, var)``.

   :param full: Whether to include the constant term 0.5 * log(2 * pi)
   :type full: bool, optional
   :param eps: Lower bound applied to the variance
   :type eps: float, optional
   :param reduction: Specifies the reduction to apply to the output
   :type reduction: str, optional

Transformer Modules
~~~~~~~~~~~~~~~~~~~

.. class:: adnn.nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False, device=None, dtype=None)

   Multi-head attention mechanism, allows the model to attend to information from different representation subspaces.
   It accepts unbatched 2D and batched 3D inputs; batch_first has no effect on unbatched inputs. Q/K/V and output
   projection weights use Xavier uniform initialization, and projection biases are initialized to zero.

   attn_mask supports only 2D ``(tgt_len, src_len)`` or 3D ``(batch_size * num_heads, tgt_len, src_len)`` masks.
   Boolean True blocks attention, while floating masks are added to attention scores. key_padding_mask also accepts
   Boolean or floating values. is_causal=True requires an explicit attn_mask; need_weights=False returns None weights.

   :param embed_dim: Dimension of input and output vectors, must be divisible by num_heads
   :type embed_dim: int
   :param num_heads: Number of attention heads
   :type num_heads: int
   :param dropout: Dropout probability for attention weights
   :type dropout: float, optional
   :param bias: Whether to add bias to projection layers
   :type bias: bool, optional
   :param add_bias_kv: Whether to add learnable bias to key and value sequences
   :type add_bias_kv: bool, optional
   :param add_zero_attn: Whether to add a column of zeros to attention weights
   :type add_zero_attn: bool, optional
   :param kdim: Dimension of key vectors, defaults to embed_dim
   :type kdim: int, optional
   :param vdim: Dimension of value vectors, defaults to embed_dim
   :type vdim: int, optional
   :param batch_first: Whether input/output shape is (batch, seq, feature) instead of (seq, batch, feature)
   :type batch_first: bool, optional
   :param device: Device for tensors
   :type device: optional
   :param dtype: Data type for tensors
   :type dtype: optional

.. class:: adnn.nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation=relu, layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)

   Single layer of Transformer encoder, consisting of self-attention mechanism and feed-forward network.

   :param d_model: Dimension of input and output features
   :type d_model: int
   :param nhead: Number of attention heads
   :type nhead: int
   :param dim_feedforward: Dimension of feed-forward hidden layer
   :type dim_feedforward: int, optional
   :param dropout: Dropout probability
   :type dropout: float, optional
   :param activation: String 'relu' or 'gelu', or a custom unary callable; defaults to functional.relu
   :type activation: str or callable, optional
   :param layer_norm_eps: Epsilon value for layer normalization
   :type layer_norm_eps: float, optional
   :param batch_first: Whether input/output shape is (batch, seq, feature)
   :type batch_first: bool, optional
   :param norm_first: Whether to use Pre-LN mode
   :type norm_first: bool, optional
   :param bias: Whether Linear, MultiheadAttention and LayerNorm layers learn additive biases
   :type bias: bool, optional
   :param device: Device for tensors
   :type device: optional
   :param dtype: Data type for tensors
   :type dtype: optional

.. class:: adnn.nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation=relu, layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)

   Single layer of Transformer decoder, consisting of self-attention, cross-attention, and feed-forward network.

   :param d_model: Dimension of input and output features
   :type d_model: int
   :param nhead: Number of attention heads
   :type nhead: int
   :param dim_feedforward: Dimension of feed-forward hidden layer
   :type dim_feedforward: int, optional
   :param dropout: Dropout probability
   :type dropout: float, optional
   :param activation: String 'relu' or 'gelu', or a custom unary callable; defaults to functional.relu
   :type activation: str or callable, optional
   :param layer_norm_eps: Epsilon value for layer normalization
   :type layer_norm_eps: float, optional
   :param batch_first: Whether input/output shape is (batch, seq, feature)
   :type batch_first: bool, optional
   :param norm_first: Whether to use Pre-LN mode
   :type norm_first: bool, optional
   :param bias: Whether Linear, MultiheadAttention and LayerNorm layers learn additive biases
   :type bias: bool, optional
   :param device: Device for tensors
   :type device: optional
   :param dtype: Data type for tensors
   :type dtype: optional

.. class:: adnn.nn.TransformerEncoder(encoder_layer, num_layers, norm=None, enable_nested_tensor=True, mask_check=True)

   Transformer encoder consisting of N stacked TransformerEncoderLayer layers. With is_causal=None, forward detects
   an exact square causal mask matching the sequence length; an explicit Boolean hint takes precedence.
   Only 2D/3D masks are supported, not 4D. adnn never converts inputs to nested tensors, and use_nested_tensor is always False.

   :param encoder_layer: Single encoder layer instance to be cloned
   :type encoder_layer: TransformerEncoderLayer
   :param num_layers: Number of encoder layers
   :type num_layers: int
   :param norm: Final layer normalization, optional
   :type norm: Module, optional
   :param enable_nested_tensor: Stores the requested value only; no nested-tensor computation is enabled
   :type enable_nested_tensor: bool, optional
   :param mask_check: Whether to perform mask checking (interface compatibility only)
   :type mask_check: bool, optional

.. class:: adnn.nn.TransformerDecoder(decoder_layer, num_layers, norm=None)

   Transformer decoder consisting of N stacked TransformerDecoderLayer layers. tgt_is_causal=None enables exact causal-mask
   detection. memory_is_causal defaults to False and is forwarded as the causal hint to every cross-attention layer.

   :param decoder_layer: Single decoder layer instance to be cloned
   :type decoder_layer: TransformerDecoderLayer
   :param num_layers: Number of decoder layers
   :type num_layers: int
   :param norm: Final layer normalization, optional
   :type norm: Module, optional

.. class:: adnn.nn.Transformer(d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048, dropout=0.1, activation=relu, custom_encoder=None, custom_decoder=None, layer_norm_eps=1e-05, batch_first=False, norm_first=False, bias=True, device=None, dtype=None)

   Complete Transformer architecture containing both encoder and decoder.

   :param d_model: Dimension of encoder/decoder inputs
   :type d_model: int, optional
   :param nhead: Number of attention heads
   :type nhead: int, optional
   :param num_encoder_layers: Number of encoder layers
   :type num_encoder_layers: int, optional
   :param num_decoder_layers: Number of decoder layers
   :type num_decoder_layers: int, optional
   :param dim_feedforward: Dimension of feed-forward network
   :type dim_feedforward: int, optional
   :param dropout: Dropout value
   :type dropout: float, optional
   :param activation: String 'relu' or 'gelu', or a custom unary callable; defaults to functional.relu
   :type activation: str or callable, optional
   :param custom_encoder: Custom encoder module
   :type custom_encoder: Module, optional
   :param custom_decoder: Custom decoder module
   :type custom_decoder: Module, optional
   :param layer_norm_eps: Epsilon value for layer normalization
   :type layer_norm_eps: float, optional
   :param batch_first: Whether input/output shape is (batch, seq, feature)
   :type batch_first: bool, optional
   :param norm_first: Whether to perform LayerNorm before attention and feed-forward
   :type norm_first: bool, optional
   :param bias: Whether linear and LayerNorm layers learn additive bias
   :type bias: bool, optional
   :param device: Device for tensors
   :type device: optional
   :param dtype: Data type for tensors
   :type dtype: optional

   Batched src and tgt must have equal batch sizes, and both final dimensions must equal d_model.
   After construction, every parameter with two or more dimensions is reset with Xavier uniform initialization,
   including parameters in custom encoders and decoders. The static method
   ``Transformer.generate_square_subsequent_mask(sz, device=None, dtype=None)`` creates a causal mask with -inf
   above the diagonal and zero elsewhere; Boolean dtypes produce the corresponding True/False mask.

Functional Interface
~~~~~~~~~~~~~~~~~~~~

The ``adnn.nn.functional`` module provides functional implementations of various neural network operations.

Linear Functions
````````````````
.. function:: adnn.nn.functional.linear(input, weight, bias=None)

   Applies linear transformation: y = xA^T + b

   :param input: Input tensor with shape ``(*, in_features)``
   :type input: adnn.TN
   :param weight: Weight tensor with shape ``(out_features, in_features)``
   :type weight: adnn.TN
   :param bias: Bias tensor with shape ``(out_features)``. Default: None
   :type bias: adnn.TN, optional
   :return: Output tensor with shape ``(*, out_features)``
   :rtype: adnn.TN

Activation Functions
````````````````````
.. function:: adnn.nn.functional.sigmoid(x)

   Applies element-wise sigmoid function: sigmoid(x) = 1 / (1 + exp(-x))

   :param x: Input tensor
   :type x: adnn.TN
   :return: Output tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.celu(x, alpha=1.0)

   Apply ``max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`` element-wise.

   :param x: Input tensor
   :param alpha: Scale of the negative-value exponential term
   :return: Activated tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.elu(x, alpha=1.0)

   Apply ``x`` for positive inputs and ``alpha * (exp(x) - 1)`` otherwise.

   :param x: Input tensor
   :param alpha: Scale of the negative-value exponential term
   :return: Activated tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.selu(x)

   Apply the scaled exponential linear unit with its standard fixed scale and alpha constants.

   :param x: Input tensor
   :return: Activated tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.silu(input)

   Applies Sigmoid Linear Unit (SiLU) activation function: silu(x) = x * sigmoid(x)

   :param input: Input tensor
   :type input: adnn.TN
   :return: Output tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.tanh(input)

   Applies hyperbolic tangent activation function: tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))

   :param input: Input tensor
   :type input: adnn.TN

Dropout Functions
`````````````````

.. function:: adnn.nn.functional.dropout(input, p=0.5, training=True, inplace=False)

   During training, randomly zeroes elements of the input tensor with probability p, and scales remaining elements by 1/(1-p).
   During evaluation, no operation is performed.

   :param input: Input tensor
   :type input: adnn.TN
   :param p: Dropout probability in [0, 1]; p=1 produces zero outputs and zero input gradients
   :type p: float, optional
   :param training: Whether in training mode
   :type training: bool, optional
   :param inplace: Whether to perform operation in-place
   :type inplace: bool, optional
   :return: Tensor after applying dropout
   :rtype: adnn.TN

.. function:: adnn.nn.functional.dropout2d(input, p=0.5, training=True, inplace=False)

   During training, randomly zeroes entire channels of the input tensor with probability p, and scales remaining channels by 1/(1-p).
   During evaluation, no operation is performed.

   :param input: Input tensor with shape (N, C, H, W)
   :type input: adnn.TN
   :param p: Dropout probability
   :type p: float, optional
   :param training: Whether in training mode
   :type training: bool, optional
   :param inplace: Whether to perform operation in-place
   :type inplace: bool, optional
   :return: Tensor after applying dropout
   :rtype: adnn.TN

.. function:: adnn.nn.functional.dropout3d(input, p=0.5, training=True, inplace=False)

   During training, randomly zeroes entire channels of the input tensor with probability p, and scales remaining channels by 1/(1-p).
   During evaluation, no operation is performed.

   :param input: Input tensor with shape (N, C, D, H, W)
   :type input: adnn.TN
   :param p: Dropout probability
   :type p: float, optional
   :param training: Whether in training mode
   :type training: bool, optional
   :param inplace: Whether to perform operation in-place
   :type inplace: bool, optional
   :return: Tensor after applying dropout
   :rtype: adnn.TN

Normalization Functions
```````````````````````
.. function:: adnn.nn.functional.batch_norm(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5)

   Apply batch normalization to floating inputs ``(N, C, *)`` with at least two dimensions. Statistics are computed
   over the batch and all spatial dimensions. running_mean and running_var must both be None or both be provided;
   evaluation requires both. Training normalizes with biased batch variance but updates running variance with the
   unbiased estimate. Empty batches return empty outputs without updating running statistics. weight and bias may
   independently be None, and all provided parameters must have the same dtype as input.

   :param input: Floating input tensor with shape ``(N, C, *)``, including batch and channel dimensions
   :type input: adnn.TN
   :param running_mean: Running mean with shape (C,); may be None together with running_var during training
   :type running_mean: adnn.TN or None
   :param running_var: Running variance with shape (C,); may be None together with running_mean during training
   :type running_var: adnn.TN or None
   :param weight: Optional learnable scaling parameter γ with shape (C,)
   :type weight: adnn.TN, optional
   :param bias: Optional learnable offset parameter β with shape (C,)
   :type bias: adnn.TN, optional
   :param training: Whether in training mode
   :type training: bool, optional
   :param momentum: Momentum for running statistics
   :type momentum: float, optional
   :param eps: Small constant for numerical stability
   :type eps: float, optional
   :return: Normalized tensor with same shape as input
   :rtype: adnn.TN

.. function:: adnn.nn.functional.layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-05)

   Apply layer normalization over trailing dimensions of a floating input tensor. normalized_shape must be a non-empty
   list or tuple matching the input's trailing dimensions. weight and bias may independently be None; provided parameters
   must have the same dtype as input.

   :param input: Floating input tensor
   :type input: adnn.TN
   :param normalized_shape: Non-empty list or tuple of integers specifying trailing dimensions to normalize
   :type normalized_shape: list or tuple
   :param weight: Optional weight tensor (γ) for affine transformation
   :type weight: adnn.TN, optional
   :param bias: Optional bias tensor (β) for affine transformation
   :type bias: adnn.TN, optional
   :param eps: Small value added to variance to avoid division by zero
   :type eps: float, optional
   :return: Normalized tensor with same shape as input
   :rtype: adnn.TN

.. function:: adnn.nn.functional.rms_norm(input, normalized_shape, weight=None, eps=None)

   Normalize trailing dimensions by the root mean square of ``input ** 2`` without mean subtraction, optionally applying
   a weight and no bias. Floating and complex inputs are supported; complex inputs use ``input ** 2``, not magnitude squared.
   The weight is cast to the input dtype before multiplication.

   :param input: Floating or complex input tensor
   :type input: adnn.TN
   :param normalized_shape: Non-empty list or tuple of integers specifying trailing dimensions to normalize
   :type normalized_shape: list or tuple
   :param weight: Optional affine weight
   :param eps: Value added to the mean square; None uses the machine epsilon of the input's real dtype
   :type eps: float or None, optional
   :return: Normalized tensor with the same shape as ``input``
   :rtype: adnn.TN

Embedding Functions
```````````````````
.. function:: adnn.nn.functional.embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)

   Looks up embedding vectors for input indices from an embedding matrix. Only int32/int64 indices are accepted;
   out-of-range indices raise IndexError.

   :param input: Tensor containing int32 or int64 indices with arbitrary shape
   :type input: adnn.TN
   :param weight: Embedding matrix with shape (num_embeddings, embedding_dim)
   :type weight: adnn.TN
   :param padding_idx: If specified, embedding vectors at this index do not participate in gradient computation and remain unchanged during training
   :type padding_idx: int, optional
   :param max_norm: If specified, each forward pass in-place renormalizes only referenced embedding rows whose norms exceed this value
   :type max_norm: float, optional
   :param norm_type: p-value for norm calculation, defaults to 2 (L2 norm)
   :type norm_type: float, optional
   :param scale_grad_by_freq: If True, gradients will be scaled by frequency of each word in mini-batch
   :type scale_grad_by_freq: bool, optional
   :param sparse: Sparse gradients are not supported; sparse=True raises NotImplementedError
   :type sparse: bool, optional
   :return: Output tensor with shape (``*``, embedding_dim), where ``*`` is the shape of input
   :rtype: adnn.TN

.. function:: adnn.nn.functional.softmax(x, dim)

   Applies softmax function along the specified dimension

   :param x: Input tensor
   :type x: adnn.TN
   :param dim: Dimension to compute softmax
   :type dim: int
   :return: Output tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.log_softmax(x, dim=-1)

   Applies log softmax function for numerical stability

   :param x: Input tensor
   :type x: adnn.TN
   :param dim: Dimension to compute log_softmax
   :type dim: int, optional
   :return: Output tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.relu(x)

   Applies rectified linear unit activation function: relu(x) = max(0, x)

   :param x: Input tensor
   :type x: adnn.TN
   :return: Output tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.leaky_relu(x, alpha=0.01)

   Applies leaky rectified linear unit activation function

   :param x: Input tensor
   :type x: adnn.TN
   :param alpha: Slope of the negative region
   :type alpha: float, optional
   :return: Output tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.prelu(x, alpha)

   Applies parametric rectified linear unit activation function

   :param x: Input tensor
   :type x: adnn.TN
   :param alpha: Learnable parameter tensor
   :type alpha: adnn.TN
   :return: Output tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.rrelu(x, lower=0.125, upper=0.3333333333333333, training=True)

   Applies randomized rectified linear unit activation function

   :param x: Input tensor
   :type x: adnn.TN
   :param lower: Lower bound of uniform distribution
   :type lower: float, optional
   :param upper: Upper bound of uniform distribution
   :type upper: float, optional
   :param training: Whether to use randomized alpha (training) or fixed alpha (evaluation)
   :type training: bool, optional
   :return: Output tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.gelu(x, approximate='none')

   Apply Gaussian Error Linear Unit activation. ``approximate='none'`` uses the exact formula ``x * Φ(x)`` and matches
   PyTorch's default; ``approximate='tanh'`` uses the tanh approximation. Exact mode rejects complex inputs, while tanh
   mode preserves the complex analytic extension. Other approximate values raise RuntimeError.

   :param x: Input tensor
   :type x: adnn.TN
   :param approximate: Computation mode, either 'none' or 'tanh'; default 'none'
   :type approximate: str, optional
   :return: Output tensor
   :rtype: adnn.TN

.. function:: adnn.nn.functional.softplus(x, beta=1.0, threshold=20.0)

   Applies Softplus activation function: softplus(x) = (1 / beta) * log(1 + exp(beta * x))

   :param x: Input tensor
   :type x: adnn.TN
   :param beta: Slope of the linear part
   :type beta: float, optional
   :param threshold: Threshold for numerical stability
   :type threshold: float, optional
   :return: Output tensor
   :rtype: adnn.TN

Loss Functions
``````````````

.. function:: adnn.nn.functional.l1_loss(input, target, size_average=None, reduce=None, reduction='mean')

Compute L1 (absolute error) loss

:param input: Input tensor

:type input: adnn.TN

:param target: Target tensor

:type target: adnn.TN

:param size_average: Deprecated

:type size_average: bool, optional

:param reduce: Deprecated

:type reduce: bool, optional

:param reduction: Specifies the reduction to apply to the output

:type reduction: str, optional

:return: Loss value

:rtype: adnn.TN

.. function:: adnn.nn.functional.mse_loss(input, target, size_average=None, reduce=None, reduction='mean')

   Compute the mean squared error between input and target.

   :param input: Predicted tensor
   :param target: Target tensor
   :param size_average: Deprecated; use ``reduction``
   :param reduce: Deprecated; use ``reduction``
   :param reduction: ``'none'``, ``'mean'``, or ``'sum'``
   :return: Mean squared error loss
   :rtype: adnn.TN

.. function:: adnn.nn.functional.smooth_l1_loss(input, target, size_average=None, reduce=None, reduction='mean', beta=1.0)

Compute smooth L1 loss

:param input: Input tensor

:type input: adnn.TN

:param target: Target tensor

:type target: adnn.TN

:param size_average: Deprecated

:type size_average: bool, optional

:param reduce: Deprecated

:type reduce: bool, optional

:param reduction: Specifies the reduction to apply to the output

:type reduction: str, optional

:param beta: Threshold at which the loss function changes from quadratic to linear

:type beta: float, optional

:return: Loss value

:rtype: adnn.TN

.. function:: adnn.nn.functional.cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0)

Compute cross entropy loss

:param input: Input tensor

:type input: adnn.TN

:param target: Target tensor

:type target: adnn.TN

:param weight: Manual scaling weight for each class

:type weight: adnn.TN, optional

:param size_average: Deprecated

:type size_average: bool, optional

:param ignore_index: Specifies target value to ignore

:type ignore_index: int, optional

:param reduce: Deprecated

:type reduce: bool, optional

:param reduction: Specifies the reduction to apply to the output

:type reduction: str, optional

:param label_smoothing: Amount of label smoothing

:type label_smoothing: float, optional

:return: Loss value

:rtype: adnn.TN

.. function:: adnn.nn.functional.binary_cross_entropy_with_logits(input, target, weight=None, size_average=None, reduce=None, reduction='mean', pos_weight=None)

Compute binary cross entropy loss with logits

:param input: Input tensor

:type input: adnn.TN

:param target: Target tensor

:type target: adnn.TN

:param weight: Manual scaling weight for each batch element

:type weight: adnn.TN, optional

:param size_average: Deprecated

:type size_average: bool, optional

:param reduce: Deprecated

:type reduce: bool, optional

:param reduction: Specifies the reduction to apply to the output

:type reduction: str, optional

:param pos_weight: Weight of positive class

:type pos_weight: adnn.TN, optional

:return: Loss value

:rtype: adnn.TN

.. function:: adnn.nn.functional.huber_loss(input, target, delta=1.0, size_average=None, reduce=None, reduction='mean')

Compute Huber loss

:param input: Input tensor

:type input: adnn.TN

:param target: Target tensor

:type target: adnn.TN

:param delta: Threshold at which the loss function changes from quadratic to linear

:type delta: float, optional

:param size_average: Deprecated

:type size_average: bool, optional

:param reduce: Deprecated

:type reduce: bool, optional

:param reduction: Specifies the reduction to apply to the output

:type reduction: str, optional

:return: Loss value

:rtype: adnn.TN

.. function:: adnn.nn.functional.nll_loss(input, target, weight=None, ignore_index=-100, reduction='mean')

Compute negative log likelihood loss

:param input: Input tensor

:type input: adnn.TN

:param target: Target tensor

:type target: adnn.TN

:param weight: Manual scaling weight for each class

:type weight: adnn.TN, optional

:param ignore_index: Specifies target value to ignore

:type ignore_index: int, optional

:param reduction: Specifies the reduction to apply to the output

:type reduction: str, optional

:return: Loss value

:rtype: adnn.TN

.. function:: adnn.nn.functional.binary_cross_entropy(input, target, weight=None, size_average=None, reduce=None, reduction='mean')

   Compute binary cross entropy loss on probability inputs

   :param input: Input probabilities in [0, 1]

   :type input: adnn.TN

   :param target: Target values in [0, 1]

   :type target: adnn.TN

   :param weight: Manual scaling weight for each element

   :type weight: adnn.TN, optional

   :param size_average: Deprecated

   :type size_average: bool, optional

   :param reduce: Deprecated

   :type reduce: bool, optional

   :param reduction: Specifies the reduction to apply to the output

   :type reduction: str, optional

   :return: Loss value

   :rtype: adnn.TN

.. function:: adnn.nn.functional.kl_div(input, target, size_average=None, reduce=None, reduction='mean', log_target=False)

   Compute Kullback-Leibler divergence loss in point-wise form

   :param input: Input tensor (log probabilities when ``log_target=False``)

   :type input: adnn.TN

   :param target: Target tensor, same shape as input

   :type target: adnn.TN

   :param size_average: Deprecated

   :type size_average: bool, optional

   :param reduce: Deprecated

   :type reduce: bool, optional

   :param reduction: Specifies the reduction to apply to the output ('none' | 'mean' | 'sum' | 'batchmean')

   :type reduction: str, optional

   :param log_target: Whether the target is passed in log space

   :type log_target: bool, optional

   :return: Loss value

   :rtype: adnn.TN

.. function:: adnn.nn.functional.poisson_nll_loss(input, target, log_input=True, full=False, size_average=None, eps=1e-08, reduce=None, reduction='mean')

   Compute Poisson negative log likelihood loss

   :param input: Expected counts (or log counts when ``log_input=True``)

   :type input: adnn.TN

   :param target: Target counts

   :type target: adnn.TN

   :param log_input: Whether the input is expected in log space

   :type log_input: bool, optional

   :param full: Whether to add the Stirling approximation term

   :type full: bool, optional

   :param size_average: Deprecated

   :type size_average: bool, optional

   :param eps: Small value added to the input when ``log_input=False``

   :type eps: float, optional

   :param reduce: Deprecated

   :type reduce: bool, optional

   :param reduction: Specifies the reduction to apply to the output

   :type reduction: str, optional

   :return: Loss value

   :rtype: adnn.TN

.. function:: adnn.nn.functional.gaussian_nll_loss(input, target, var, full=False, eps=1e-06, reduction='mean')

   Compute Gaussian negative log likelihood loss

   :param input: Predicted means

   :type input: adnn.TN

   :param target: Target values

   :type target: adnn.TN

   :param var: Predicted variances, broadcastable to input; negative values raise ValueError

   :type var: adnn.TN

   :param full: Whether to include the constant term 0.5 * log(2 * pi)

   :type full: bool, optional

   :param eps: Lower bound applied to the variance

   :type eps: float, optional

   :param reduction: Specifies the reduction to apply to the output

   :type reduction: str, optional

   :return: Loss value

   :rtype: adnn.TN

Padding and Convolution Functions
`````````````````````````````````

.. function:: adnn.nn.functional.pad(input, pad, mode='constant', value=None)

   Pad or crop the input using ``(left, right)`` pairs, starting from the last dimension.

   :param input: Input tensor
   :type input: adnn.TN
   :param pad: Even-length sequence of padding widths; negative cropping widths are allowed only in ``constant`` mode
   :type pad: list or tuple of int
   :param mode: ``constant``, ``reflect``, ``replicate``, or ``circular``
   :type mode: str, optional
   :param value: Fill value for ``constant`` mode, defaulting to 0; must be None for other modes
   :type value: int or float, optional
   :return: Padded or cropped tensor
   :rtype: adnn.TN

   Each ``reflect`` width must be smaller than its input dimension, and each ``circular`` width must not exceed it. Non-constant modes reject negative widths.

The convolution shapes below use batched notation; omitting ``N`` gives the corresponding unbatched forms. Numeric ``padding`` means zero padding; ``'same'`` requires unit stride and preserves spatial dimensions, while ``'valid'`` applies no padding. Input and output channel counts must both be divisible by ``groups``.

.. function:: adnn.nn.functional.conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)

   Apply 1D convolution to input signals

   :param input: Input tensor with shape (N, C_in, L_in)
   :type input: adnn.TN
   :param weight: Weight tensor with shape (C_out, C_in/groups, K)
   :type weight: adnn.TN
   :param bias: Bias tensor with shape (C_out). Default: None
   :type bias: adnn.TN, optional
   :param stride: Convolution stride
   :type stride: int or tuple, optional
   :param padding: Numeric zero padding, or the string ``'same'`` or ``'valid'``
   :type padding: int, tuple or str, optional
   :param dilation: Spacing between kernel elements
   :type dilation: int or tuple, optional
   :param groups: Number of blocked connections from input channels to output channels
   :type groups: int, optional
   :return: Output tensor with shape (N, C_out, L_out)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)

   Apply 2D convolution to input images

   :param input: Input tensor with shape (N, C_in, H_in, W_in)
   :type input: adnn.TN
   :param weight: Weight tensor with shape (C_out, C_in/groups, K_h, K_w)
   :type weight: adnn.TN
   :param bias: Bias tensor with shape (C_out). Default: None
   :type bias: adnn.TN, optional
   :param stride: Convolution stride
   :type stride: int or tuple, optional
   :param padding: Numeric zero padding, or the string ``'same'`` or ``'valid'``
   :type padding: int, tuple or str, optional
   :param dilation: Spacing between kernel elements
   :type dilation: int or tuple, optional
   :param groups: Number of blocked connections from input channels to output channels
   :type groups: int, optional
   :return: Output tensor with shape (N, C_out, H_out, W_out)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)

   Apply 3D convolution to input volumes

   :param input: Input tensor with shape (N, C_in, D_in, H_in, W_in)
   :type input: adnn.TN
   :param weight: Weight tensor with shape (C_out, C_in/groups, K_d, K_h, K_w)
   :type weight: adnn.TN
   :param bias: Bias tensor with shape (C_out). Default: None
   :type bias: adnn.TN, optional
   :param stride: Convolution stride
   :type stride: int or tuple, optional
   :param padding: Numeric zero padding, or the string ``'same'`` or ``'valid'``
   :type padding: int, tuple or str, optional
   :param dilation: Spacing between kernel elements
   :type dilation: int or tuple, optional
   :param groups: Number of blocked connections from input channels to output channels
   :type groups: int, optional
   :return: Output tensor with shape (N, C_out, D_out, H_out, W_out)
   :rtype: adnn.TN

Pooling Functions
`````````````````

All functions below support unbatched input. Shapes use batched notation; omitting ``N`` gives the corresponding unbatched forms. Max pooling uses negative-infinity padding and spatially flattened indices. Only 2D and 3D average pooling accept a non-zero ``divisor_override``. Adaptive pooling uses ``[floor(i*L_in/L_out), ceil((i+1)*L_in/L_out))`` windows and supports zero-length forward outputs, but backward propagation through them raises an error.

.. function:: adnn.nn.functional.max_pool1d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)

   Apply 1D max pooling to input signals

   :param input: Input tensor with shape (N, C, L_in)
   :type input: adnn.TN
   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window. Default: kernel_size
   :type stride: int or tuple, optional
   :param padding: Negative-infinity padding added to both sides of the input
   :type padding: int or tuple, optional
   :param dilation: Spacing between pooling window elements
   :type dilation: int or tuple, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional
   :param return_indices: Whether to return indices of maximum values
   :type return_indices: bool, optional
   :return: Output tensor with shape (N, C, L_out), or tuple (TN, TN) if return_indices is True
   :rtype: adnn.TN or tuple

.. function:: adnn.nn.functional.max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)

   Apply 2D max pooling to input images

   :param input: Input tensor with shape (N, C, H_in, W_in)
   :type input: adnn.TN
   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window. Default: kernel_size
   :type stride: int or tuple, optional
   :param padding: Negative-infinity padding added to both sides of the input
   :type padding: int or tuple, optional
   :param dilation: Spacing between pooling window elements
   :type dilation: int or tuple, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional
   :param return_indices: Whether to return indices of maximum values
   :type return_indices: bool, optional
   :return: Output tensor with shape (N, C, H_out, W_out), or tuple (TN, TN) if return_indices is True
   :rtype: adnn.TN or tuple

.. function:: adnn.nn.functional.max_pool3d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)

   Apply 3D max pooling to input volume data

   :param input: Input tensor with shape (N, C, D_in, H_in, W_in)
   :type input: adnn.TN
   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window. Default: kernel_size
   :type stride: int or tuple, optional
   :param padding: Negative-infinity padding added to the input
   :type padding: int or tuple, optional
   :param dilation: Spacing between pooling window elements
   :type dilation: int or tuple, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional
   :param return_indices: Whether to return indices of maximum values
   :type return_indices: bool, optional
   :return: Output tensor with shape (N, C, D_out, H_out, W_out), or tuple (TN, TN) if return_indices is True
   :rtype: adnn.TN or tuple

.. function:: adnn.nn.functional.avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True)

   Apply 1D average pooling to input signals

   :param input: Input tensor with shape (N, C, L_in)
   :type input: adnn.TN
   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window. Default: kernel_size
   :type stride: int or tuple, optional
   :param padding: Zero-padding added to both sides of the input
   :type padding: int or tuple, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional
   :param count_include_pad: Whether to include explicit zero-padding when calculating the average
   :type count_include_pad: bool, optional
   :return: Output tensor with shape (N, C, L_out)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

   Apply 2D average pooling to input images

   :param input: Input tensor with shape (N, C, H_in, W_in)
   :type input: adnn.TN
   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window. Default: kernel_size
   :type stride: int or tuple, optional
   :param padding: Zero-padding added to both sides of the input
   :type padding: int or tuple, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional
   :param count_include_pad: Whether to include explicit zero-padding when calculating the average
   :type count_include_pad: bool, optional
   :param divisor_override: Non-zero value used as the averaging divisor
   :type divisor_override: int or float, optional
   :return: Output tensor with shape (N, C, H_out, W_out)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.avg_pool3d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

   Apply 3D average pooling to input volume data

   :param input: Input tensor with shape (N, C, D_in, H_in, W_in)
   :type input: adnn.TN
   :param kernel_size: Pooling window size
   :type kernel_size: int or tuple
   :param stride: Stride of the pooling window. Default: kernel_size
   :type stride: int or tuple, optional
   :param padding: Zero-padding added to all sides of the input
   :type padding: int or tuple, optional
   :param ceil_mode: Whether to use ceiling instead of floor to compute output shape
   :type ceil_mode: bool, optional
   :param count_include_pad: Whether to include explicit zero-padding when calculating the average
   :type count_include_pad: bool, optional
   :param divisor_override: Non-zero value used as the averaging divisor
   :type divisor_override: int or float, optional
   :return: Output tensor with shape (N, C, D_out, H_out, W_out)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.adaptive_avg_pool1d(input, output_size)

   Apply 1D adaptive average pooling.

   :param input: Input tensor with shape ``(N, C, L_in)``
   :param output_size: Target output length; an integer or single-element list/tuple, with no support for None
   :return: Tensor with shape ``(N, C, output_size)``
   :rtype: adnn.TN

.. function:: adnn.nn.functional.adaptive_avg_pool2d(input, output_size)

   Apply 2D adaptive average pooling.

   :param input: Input tensor with shape ``(N, C, H_in, W_in)``
   :param output_size: Target size; an integer or ``(H_out, W_out)`` list/tuple, whose entries may be None to preserve input dimensions
   :return: Tensor with the requested spatial dimensions
   :rtype: adnn.TN

.. function:: adnn.nn.functional.adaptive_avg_pool3d(input, output_size)

   Apply 3D adaptive average pooling.

   :param input: Input tensor with shape ``(N, C, D_in, H_in, W_in)``
   :param output_size: Target size; an integer or ``(D_out, H_out, W_out)`` list/tuple, whose entries may be None to preserve input dimensions
   :return: Tensor with the requested spatial dimensions
   :rtype: adnn.TN

.. function:: adnn.nn.functional.adaptive_max_pool1d(input, output_size, return_indices=False)

   Apply 1D adaptive max pooling.

   :param input: Input tensor with shape ``(N, C, L_in)``
   :param output_size: Target output length; an integer or single-element list/tuple, with no support for None
   :param return_indices: Whether to return ``(output, indices)`` instead of only the output
   :return: Pooled tensor, or a tensor and flattened index tensor
   :rtype: adnn.TN or tuple of adnn.TN

.. function:: adnn.nn.functional.adaptive_max_pool2d(input, output_size, return_indices=False)

   Apply 2D adaptive max pooling.

   :param input: Input tensor with shape ``(N, C, H_in, W_in)``
   :param output_size: Target size; an integer or ``(H_out, W_out)`` list/tuple, whose entries may be None to preserve input dimensions
   :param return_indices: Whether to return ``(output, indices)`` instead of only the output
   :return: Pooled tensor, or a tensor and flattened spatial index tensor
   :rtype: adnn.TN or tuple of adnn.TN

.. function:: adnn.nn.functional.adaptive_max_pool3d(input, output_size, return_indices=False)

   Apply 3D adaptive max pooling.

   :param input: Input tensor with shape ``(N, C, D_in, H_in, W_in)``
   :param output_size: Target size; an integer or ``(D_out, H_out, W_out)`` list/tuple, whose entries may be None to preserve input dimensions
   :param return_indices: Whether to return ``(output, indices)`` instead of only the output
   :return: Pooled tensor, or a tensor and flattened spatial index tensor
   :rtype: adnn.TN or tuple of adnn.TN

Utility Functions
`````````````````
.. function:: adnn.nn.functional.one_hot(target, num_classes)

   Convert category indices to one-hot encoded tensors

   :param target: Target tensor with shape ``(N, *)``
   :type target: adnn.TN
   :param num_classes: Number of classes
   :type num_classes: int
   :return: One-hot encoded tensor with shape ``(N, *, num_classes)``
   :rtype: adnn.TN

.. function:: adnn.nn.functional.unfold(input, kernel_size, dilation=1, padding=0, stride=1)

   Extract sliding local blocks from batched input tensor

   :param input: Input tensor with shape (N, C, H, W)
   :type input: adnn.TN
   :param kernel_size: Sliding block size
   :type kernel_size: int or tuple
   :param dilation: Spacing between kernel elements
   :type dilation: int or tuple, optional
   :param padding: Zero-padding added to both sides of the input
   :type padding: int or tuple, optional
   :param stride: Stride of the sliding block
   :type stride: int or tuple, optional
   :return: Unfolded tensor with shape (N, C * kernel_size[0] * kernel_size[1], L)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1)

Fold the unfolded tensor back to its original shape

:param input: Input tensor with shape (N, C * kernel_size[0] * kernel_size[1], L)

:type input: adnn.TN

:param output_size: Output tensor size (H, W)

:type output_size: int or tuple

:param kernel_size: Sliding block size

:type kernel_size: int or tuple

:param dilation: Spacing between kernel elements

:type dilation: int or tuple, optional

:param padding: Zero-padding added to both sides of the input

:type padding: int or tuple, optional

:param stride: Stride of the sliding block
:type stride: int or tuple, optional
:return: Folded tensor with shape (N, C, H, W)
:rtype: adnn.TN

.. function:: adnn.nn.functional.unfold2d(input, kernel_size, dilation=1, padding=0, padvalue=0.0, stride=None, ceil_mode=False, check_pad=True)

   Extract sliding local blocks from 2D input tensor (2D-specific version of unfold)

   :param input: Input tensor with shape (N, C, H, W)
   :type input: adnn.TN
   :param kernel_size: Sliding block size
   :type kernel_size: int or tuple
   :param dilation: Spacing between kernel elements
   :type dilation: int or tuple, optional
   :param padding: Padding added to both sides of the input
   :type padding: int or tuple, optional
   :param padvalue: Value used for padding
   :type padvalue: float, optional
   :param stride: Stride of the sliding block; defaults to 1
   :type stride: int or tuple, optional
   :param ceil_mode: Whether to use ceiling when computing the number of blocks
   :type ceil_mode: bool, optional
   :param check_pad: Whether to validate the padding configuration
   :type check_pad: bool, optional
   :return: Unfolded tensor with shape (N, C * kernel_size[0] * kernel_size[1], L)
   :rtype: adnn.TN

.. function:: adnn.nn.functional.unfold3d(input, kernel_size, dilation=1, padding=0, padvalue=0.0, stride=None, ceil_mode=False, check_pad=True)

   Extract sliding local blocks from 3D input tensor (3D-specific version of unfold)

   :param input: Input tensor with shape (N, C, D, H, W)
   :type input: adnn.TN
   :param kernel_size: Sliding block size
   :type kernel_size: int or tuple
   :param dilation: Spacing between kernel elements
   :type dilation: int or tuple, optional
   :param padding: Padding added to all sides of the input
   :type padding: int or tuple, optional
   :param padvalue: Value used for padding
   :type padvalue: float, optional
   :param stride: Stride of the sliding block; defaults to 1
   :type stride: int or tuple, optional
   :param ceil_mode: Whether to use ceiling when computing the number of blocks
   :type ceil_mode: bool, optional
   :param check_pad: Whether to validate the padding configuration
   :type check_pad: bool, optional
   :return: Unfolded tensor with shape (N, C * kernel_size[0] * kernel_size[1] * kernel_size[2], L)
   :rtype: adnn.TN

Parameter Initialization
~~~~~~~~~~~~~~~~~~~~~~~~

The ``adnn.nn.init`` module provides in-place parameter initialization functions. Unless noted otherwise, they return the initialized input tensor.

.. function:: adnn.nn.init.calculate_gain(nonlinearity, param=None)

   Return the recommended gain for a nonlinearity.

   :param nonlinearity: Name of the nonlinearity, such as ``'linear'``, ``'sigmoid'``, ``'tanh'``, ``'relu'``, ``'leaky_relu'``, or ``'selu'``
   :param param: Optional slope parameter used by ``'leaky_relu'``
   :return: Recommended gain
   :rtype: float

.. function:: adnn.nn.init.uniform_(tensor, a=0.0, b=1.0)

   Fill ``tensor`` in place with samples from the uniform distribution ``U(a, b)``.

   :param tensor: Tensor to initialize
   :param a: Lower bound
   :param b: Upper bound
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.normal_(tensor, mean=0.0, std=1.0)

   Fill ``tensor`` in place with samples from a normal distribution.

   :param tensor: Tensor to initialize
   :param mean: Distribution mean
   :param std: Distribution standard deviation
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0)

   Fill ``tensor`` in place with normal samples redrawn until they lie in ``[a, b]``.

   :param tensor: Tensor to initialize
   :param mean: Mean of the untruncated normal distribution
   :param std: Standard deviation of the untruncated normal distribution
   :param a: Minimum accepted value
   :param b: Maximum accepted value
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.constant_(tensor, val)

   Fill ``tensor`` in place with a constant.

   :param tensor: Tensor to initialize
   :param val: Fill value
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.ones_(tensor)

   Fill ``tensor`` in place with ones.

   :param tensor: Tensor to initialize
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.zeros_(tensor)

   Fill ``tensor`` in place with zeros.

   :param tensor: Tensor to initialize
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.eye_(tensor)

   Fill a 2D tensor in place with an identity matrix.

   :param tensor: Matrix to initialize
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.dirac_(tensor, groups=1)

   Fill a 3D, 4D, or 5D convolution kernel with Dirac delta functions, preserving identity mappings where possible.

   :param tensor: Convolution kernel to initialize
   :param groups: Number of convolution groups
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.xavier_uniform_(tensor, gain=1.0)

   Fill ``tensor`` from the Xavier/Glorot uniform distribution.

   :param tensor: Tensor to initialize
   :param gain: Optional scaling factor
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.xavier_normal_(tensor, gain=1.0)

   Fill ``tensor`` from the Xavier/Glorot normal distribution.

   :param tensor: Tensor to initialize
   :param gain: Optional scaling factor
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.kaiming_uniform_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu')

   Fill ``tensor`` from the Kaiming/He uniform distribution.

   :param tensor: Tensor to initialize
   :param a: Negative slope used to compute the nonlinearity gain
   :param mode: ``'fan_in'`` or ``'fan_out'``
   :param nonlinearity: Nonlinearity name used to compute the gain
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.kaiming_normal_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu')

   Fill ``tensor`` from the Kaiming/He normal distribution.

   :param tensor: Tensor to initialize
   :param a: Negative slope used to compute the nonlinearity gain
   :param mode: ``'fan_in'`` or ``'fan_out'``
   :param nonlinearity: Nonlinearity name used to compute the gain
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.orthogonal_(tensor, gain=1.0)

   Fill a tensor of at least two dimensions with a scaled semi-orthogonal matrix; trailing dimensions are flattened.

   :param tensor: Tensor to initialize
   :param gain: Optional scaling factor
   :return: The initialized tensor
   :rtype: adnn.TN

.. function:: adnn.nn.init.sparse_(tensor, sparsity, std=0.01)

   Initialize a 2D tensor as a sparse matrix, zeroing the requested fraction of each column and drawing nonzero values from a normal distribution.

   :param tensor: Matrix to initialize
   :param sparsity: Fraction of elements in each column to set to zero
   :param std: Standard deviation of nonzero values
   :return: The initialized tensor
   :rtype: adnn.TN

Datasets
--------

Dataset Classes
~~~~~~~~~~~~~~~

.. class:: adnn.utils.Dataset

   Abstract base class for datasets, defining the standard interface that all datasets must implement.

   .. method:: __len__()

      Return the number of samples in the dataset.

   .. method:: __getitem__(index)

      Get a single sample from the dataset at the given index.

      :param index: Sample index

.. class:: adnn.utils.TensorDataset(*tensors)

   Simple tensor dataset implementation that uses the first dimension of multiple tensors as the dataset dimension.

   :param \*tensors: Variable number of tensors, all tensors must have the same size in the first dimension
   :type \*tensors: adnn.TN

   .. method:: __len__()

      Return the size of the dataset, which is the size of the first dimension of the tensors.

   .. method:: __getitem__(idx)

      Get sample data at the specified index.

      :param idx: Sample index

Data Loaders
~~~~~~~~~~~~

.. class:: adnn.utils.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=None, drop_last=False)

   Efficient data loader supporting batch processing, data shuffling, and multi-process loading.

   :param dataset: Dataset to load data from
   :type dataset: adnn.utils.Dataset
   :param batch_size: Size of each batch, defaults to 1
   :type batch_size: int, optional
   :param shuffle: Whether to shuffle the data at the beginning of each epoch, defaults to False
   :type shuffle: bool, optional
   :param num_workers: Number of worker processes for data loading, 0 means loading in the main process, defaults to 0
   :type num_workers: int, optional
   :param collate_fn: Batch processing function for combining samples into batches, defaults to default_collate
   :type collate_fn: callable, optional
   :param drop_last: Whether to drop the last incomplete batch if dataset size is not divisible by batch size, defaults to False
   :type drop_last: bool, optional

   .. method:: __len__()

      Return the number of batches in the data loader.

   .. method:: __iter__()

      Return an iterator for the data loader.

Dataset Utility Functions
~~~~~~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.utils.get_project_root()

   Return the absolute path of the project root derived from the installed package location.

   :return: Project root path
   :rtype: str

.. function:: adnn.utils.get_data_root()

   Return the ``data`` directory under :func:`adnn.utils.get_project_root`.

   :return: Data root path
   :rtype: str

.. function:: adnn.utils.default_collate(batch)

Default batch processing function that converts a batch of sample data into tensor format suitable for model input.

:param batch: List of samples in a batch, each sample can be various data types

:type batch: list

:return: Batch data combined according to input type

.. function:: adnn.utils.clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False)

Clip gradients by norm.

:param parameters: Collection of parameters whose gradients need to be clipped

:type parameters: Iterable[adnn.TN]

:param max_norm: Maximum norm of gradients

:type max_norm: float or int

:param norm_type: Type of norm, defaults to 2 (L2 norm)

:type norm_type: float or int, optional

:param error_if_nonfinite: Whether to throw an error if gradients contain non-finite values (such as NaN or inf), defaults to False

:type error_if_nonfinite: bool, optional

:return: Gradient norm before clipping

:rtype: float

.. function:: adnn.utils.clip_grad_value_(parameters, clip_value, error_if_nonfinite=False)

Clip gradients by value.

:param parameters: Collection of parameters whose gradients need to be clipped

:type parameters: Iterable[adnn.TN]

:param clip_value: Threshold value for gradient clipping

:type clip_value: float or int

:param error_if_nonfinite: Whether to throw an error if gradients contain non-finite values (such as NaN or inf), defaults to False

:type error_if_nonfinite: bool, optional

Vision
------

.. module:: adnn.vision

Datasets
~~~~~~~~

.. class:: adnn.vision.datasets.MNIST(root, train=True, transform=None, target_transform=None, download=False)

   MNIST dataset class for loading and processing the MNIST handwritten digit dataset.

   :param root: Root directory of the dataset
   :type root: str
   :param train: Whether to load the training set, defaults to True
   :type train: bool
   :param transform: Transformation function applied to images
   :type transform: callable, optional
   :param target_transform: Transformation function applied to targets
   :type target_transform: callable, optional
   :param download: Whether to download the dataset if not found
   :type download: bool, optional

   .. method:: __len__()

      Return the number of samples in the dataset.

   .. method:: __getitem__(index)

      Get a single sample from the dataset at the given index.

      :param index: Sample index

.. class:: adnn.vision.datasets.EasyMNIST(root, train=True, onehot_label=True, download=False)

   Subclass inherited from MNIST, applies normalization, standardization, and flattening transformations to image data during initialization, and performs one-hot encoding or conversion to scalar tensors for labels.

   :param root: Root directory of the dataset
   :type root: str
   :param train: Whether to load the training set, defaults to True
   :type train: bool
   :param onehot_label: Whether to use one-hot encoded labels, defaults to True
   :type onehot_label: bool
   :param download: Whether to download the dataset if not found, defaults to False
   :type download: bool, optional

   .. method:: __len__()

      Return the size of the dataset.

   .. method:: __getitem__(index)

      Get sample data at the specified index.

      :param index: Sample index

.. class:: adnn.vision.datasets.FashionMNIST(root, train=True, transform=None, target_transform=None, download=False)

   Fashion-MNIST dataset class for loading and processing the Fashion-MNIST fashion product dataset.

   :param root: Root directory of the dataset
   :type root: str
   :param train: Whether to load the training set, defaults to True
   :type train: bool
   :param transform: Transformation function applied to images
   :type transform: callable, optional
   :param target_transform: Transformation function applied to targets
   :type target_transform: callable, optional
   :param download: Whether to download the dataset if not found, defaults to False
   :type download: bool, optional

   .. attribute:: classes

      List of class names: ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

   .. method:: __len__()

      Return the number of samples in the dataset.

   .. method:: __getitem__(index)

      Get a single sample from the dataset at the given index.

      :param index: Sample index

.. class:: adnn.vision.datasets.CIFAR10(root, train=True, transform=None, target_transform=None, download=False)

   CIFAR-10 dataset class for loading and processing the CIFAR-10 image dataset.

   :param root: Root directory of the dataset
   :type root: str
   :param train: Whether to load the training set, defaults to True
   :type train: bool
   :param transform: Transformation function applied to images
   :type transform: callable, optional
   :param target_transform: Transformation function applied to targets
   :type target_transform: callable, optional
   :param download: Whether to download the dataset if not found, defaults to False
   :type download: bool, optional

   .. method:: __len__()

      Return the size of the dataset.

   .. method:: __getitem__(index)

      Get sample data at the specified index.

      :param index: Sample index

.. class:: adnn.vision.datasets.CIFAR100(root, train=True, transform=None, target_transform=None, download=False, coarse=False)

   CIFAR-100 dataset with 60,000 32x32 color images and either fine or coarse labels.

   :param root: Root directory of the dataset
   :param train: Whether to load the training split instead of the test split
   :param transform: Transformation applied to images
   :param target_transform: Transformation applied to targets
   :param download: Whether to download and extract the dataset when necessary
   :param coarse: If True, use the 20 coarse labels; otherwise use the 100 fine labels
   :type coarse: bool, optional

.. class:: adnn.vision.datasets.Flowers102(root, split='train', transform=None, target_transform=None, download=False)

   Oxford 102 Flower dataset class for loading and processing the flower classification dataset.

   :param root: Root directory of the dataset
   :type root: str
   :param split: Dataset split ('train', 'val', or 'test'), defaults to 'train'
   :type split: str, optional
   :param transform: Transformation function applied to images
   :type transform: callable, optional
   :param target_transform: Transformation function applied to targets
   :type target_transform: callable, optional
   :param download: Whether to download the dataset if not found, defaults to False
   :type download: bool, optional

   .. method:: __len__()

      Return the size of the dataset.

   .. method:: __getitem__(idx)

      Get sample data at the specified index.

      :param idx: Sample index

.. class:: adnn.vision.datasets.OxfordIIITPet(root, split='trainval', target_types='category', transform=None, target_transform=None, download=False)

   Oxford-IIIT Pet dataset class for loading and processing the pet classification dataset.

   :param root: Root directory of the dataset
   :type root: str
   :param split: Dataset split ('trainval' or 'test'), defaults to 'trainval'
   :type split: str, optional
   :param target_types: Type of target ('category', 'binary-category', or 'segmentation'), defaults to 'category'
   :type target_types: str or list, optional
   :param transform: Transformation function applied to images
   :type transform: callable, optional
   :param target_transform: Transformation function applied to targets
   :type target_transform: callable, optional
   :param download: Whether to download the dataset if not found, defaults to False
   :type download: bool, optional

   .. method:: __len__()

      Return the size of the dataset.

   .. method:: __getitem__(idx)

      Get sample data at the specified index.

      :param idx: Sample index

.. class:: adnn.vision.datasets.LFWPeople(root, split='10fold', image_set='funneled', transform=None, target_transform=None, download=False)

   LFW People dataset class for loading and processing the face recognition dataset.

   :param root: Root directory of the dataset
   :type root: str
   :param split: Dataset split ('10fold', 'train', or 'test'), defaults to '10fold'
   :type split: str, optional
   :param image_set: Image alignment type ('original', 'funneled', or 'deepfunneled'), defaults to 'funneled'
   :type image_set: str, optional
   :param transform: Transformation function applied to images
   :type transform: callable, optional
   :param target_transform: Transformation function applied to targets
   :type target_transform: callable, optional
   :param download: Whether to download the dataset if not found, defaults to False
   :type download: bool, optional

   .. attribute:: classes

      List of person names.

   .. method:: __len__()

      Return the size of the dataset.

   .. method:: __getitem__(idx)

      Get sample data at the specified index.

      :param idx: Sample index

.. class:: adnn.vision.datasets.SVHN(root, split='train', transform=None, target_transform=None, download=False)

   SVHN (Street View House Numbers) dataset class for loading and processing the digit recognition dataset.

   :param root: Root directory of the dataset
   :type root: str
   :param split: Dataset split ('train', 'test', or 'extra'), defaults to 'train'
   :type split: str, optional
   :param transform: Transformation function applied to images
   :type transform: callable, optional
   :param target_transform: Transformation function applied to targets
   :type target_transform: callable, optional
   :param download: Whether to download the dataset if not found, defaults to False
   :type download: bool, optional

   .. method:: __len__()

      Return the size of the dataset.

   .. method:: __getitem__(index)

      Get sample data at the specified index.

      :param index: Sample index

.. class:: adnn.vision.datasets.DatasetFolder(root, loader, extensions=None, transform=None, target_transform=None, is_valid_file=None, allow_empty=False)

   Generic folder dataset class for loading custom datasets from folders.

   :param root: Root directory path of the dataset
   :type root: str
   :param loader: Image loading function
   :type loader: callable
   :param extensions: Tuple of allowed file extensions
   :type extensions: tuple, optional
   :param transform: Transformation function applied to images
   :type transform: callable, optional
   :param target_transform: Transformation function applied to targets
   :type target_transform: callable, optional
   :param is_valid_file: Function to validate if a file is valid
   :type is_valid_file: callable, optional
   :param allow_empty: Whether to allow empty folders, defaults to False
   :type allow_empty: bool

   .. attribute:: classes

      List of class names.

   .. attribute:: class_to_idx

      Dictionary mapping class names to indices.

   .. method:: __len__()

      Return the number of samples in the dataset.

   .. method:: __getitem__(index)

      Get a single sample from the dataset at the given index.

      :param index: Sample index

.. class:: adnn.vision.datasets.ImageFolder(root, transform=None, target_transform=None, loader=default_loader, is_valid_file=None, allow_empty=False)

   Image folder dataset class, inherited from DatasetFolder, for loading image datasets from folders.

   :param root: Root directory path of the dataset
   :type root: str
   :param transform: Transformation function applied to images
   :type transform: callable, optional
   :param target_transform: Transformation function applied to targets
   :type target_transform: callable, optional
   :param loader: Image loading function, defaults to PIL Image loader
   :type loader: callable, optional
   :param is_valid_file: Function to validate if a file is valid
   :type is_valid_file: callable, optional
   :param allow_empty: Whether to allow empty class folders
   :type allow_empty: bool, optional

   .. attribute:: classes

      List of class names.

   .. attribute:: class_to_idx

      Dictionary mapping class names to indices.

   .. method:: __len__()

      Return the number of samples in the dataset.

   .. method:: __getitem__(index)

      Get a single sample from the dataset at the given index.

      :param index: Sample index

Dataset Helper Functions
~~~~~~~~~~~~~~~~~~~~~~~~

.. function:: adnn.vision.datasets.check_md5(filepath, expected_md5)

   Check whether a file exists and its MD5 digest matches ``expected_md5``.

   :param filepath: File to check
   :param expected_md5: Expected hexadecimal MD5 digest
   :return: True if the digest matches, False otherwise
   :rtype: bool

.. function:: adnn.vision.datasets.download_file(url, filepath, expected_md5=None)

   Download a URL to ``filepath``, reusing an existing file when no digest is supplied or its digest matches.

   :param url: Source URL
   :param filepath: Destination path
   :param expected_md5: Optional expected hexadecimal MD5 digest
   :return: True when the file is available or downloaded successfully
   :rtype: bool
   :raises RuntimeError: If downloading fails

.. function:: adnn.vision.datasets.extract_archive(filepath, extract_dir, archive_type='auto')

   Extract a gzip-compressed single file or a tar.gz archive.

   :param filepath: Archive path
   :param extract_dir: Destination directory for tar archives
   :param archive_type: ``'auto'``, ``'gzip'``, or ``'tar'``
   :raises ValueError: If the archive type cannot be inferred or is unsupported
   :raises RuntimeError: If extraction fails

.. function:: adnn.vision.datasets.default_loader(path)

   Open an image with PIL and convert it to RGB.

   :param path: Image file path
   :return: RGB PIL image
   :rtype: PIL.Image.Image

Image Transforms
~~~~~~~~~~~~~~~~

.. module:: adnn.vision.transforms

.. class:: adnn.vision.transforms.InterpolationMode(*values)

   Enumeration of interpolation modes used by image transforms.

   :param values: Values accepted by the standard :class:`enum.Enum` constructor

   Members are ``NEAREST``, ``NEAREST_EXACT``, ``BILINEAR``, ``BICUBIC``, ``BOX``, ``HAMMING``, and ``LANCZOS``.

.. class:: adnn.vision.transforms.Transform

   Base class for all transformation classes.

   .. method:: __call__(img)

      Execute the transformation.

      :param img: Input image, array, or tensor

.. class:: adnn.vision.transforms.Compose(transforms)

   Combine multiple transformations into a single transformation.

   :param transforms: List of transformations to combine
   :type transforms: list of Transform objects

.. class:: adnn.vision.transforms.ToTensor

   Convert PIL image or NumPy array to TN tensor.

.. class:: adnn.vision.transforms.ToPILImage

   Convert TN tensor or NumPy array to PIL image.

.. class:: adnn.vision.transforms.Normalize(mean, std, inplace=False)

   Normalize tensor using mean and standard deviation.

   :param mean: Mean for each channel
   :type mean: sequence
   :param std: Standard deviation for each channel
   :type std: sequence
   :param inplace: Whether to perform operation in-place, defaults to False
   :type inplace: bool, optional

.. class:: adnn.vision.transforms.Resize(size, interpolation=Image.Resampling.BILINEAR)

   Resize PIL image.

   :param size: Target size. If int, the smaller edge will be resized to this size while maintaining aspect ratio. If (h, w), resize directly to this size.
   :type size: int or tuple
   :param interpolation: Interpolation method, defaults to BILINEAR
   :type interpolation: int, optional

.. class:: adnn.vision.transforms.CenterCrop(size)

   Center crop.

   :param size: Crop size. If int, crop to square (size, size). If (h, w), crop to this size.
   :type size: int or tuple

.. class:: adnn.vision.transforms.RandomHorizontalFlip(p=0.5)

   Random horizontal flip.

   :param p: Flip probability, defaults to 0.5
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomVerticalFlip(p=0.5)

   Random vertical flip.

   :param p: Flip probability, defaults to 0.5
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomRotation(degrees, resample=Image.Resampling.NEAREST, expand=False, center=None)

   Random rotation.

   :param degrees: Rotation angle range. If int, select from (-degrees, degrees). If (min, max), select from (min, max).
   :type degrees: int or tuple
   :param resample: Resampling method, defaults to NEAREST
   :type resample: int, optional
   :param expand: Whether to expand image to accommodate rotation, defaults to False
   :type expand: bool, optional
   :param center: Rotation center, defaults to image center
   :type center: tuple, optional

.. class:: adnn.vision.transforms.ColorJitter(brightness=0, contrast=0, saturation=0, hue=0)

   Random color transformation.

   :param brightness: Brightness adjustment factor
   :type brightness: float or tuple
   :param contrast: Contrast adjustment factor
   :type contrast: float or tuple
   :param saturation: Saturation adjustment factor
   :type saturation: float or tuple
   :param hue: Hue adjustment factor
   :type hue: float or tuple

.. class:: adnn.vision.transforms.Grayscale(num_output_channels=1)

   Convert image to grayscale.

   :param num_output_channels: Number of output channels, 1 or 3, defaults to 1
   :type num_output_channels: int

.. class:: adnn.vision.transforms.RandomGrayscale(p=0.1)

   Randomly convert to grayscale.

   :param p: Probability of converting to grayscale, defaults to 0.1
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomCrop(size, padding=None)

   Crop image at random position.

   :param size: Crop size. If int, crop to square (size, size). If (h, w), crop to this size.
   :type size: int or tuple
   :param padding: Padding size, defaults to None
   :type padding: int or tuple, optional

.. class:: adnn.vision.transforms.RandomResizedCrop(size, scale=(0.08, 1.0), ratio=(0.75, 1.3333333333333333), interpolation=Image.Resampling.BILINEAR)

   Random crop and resize.

   :param size: Target size. If int, resize to square (size, size). If (h, w), resize to this size.
   :type size: int or tuple
   :param scale: Crop area ratio range relative to original image, defaults to (0.08, 1.0)
   :type scale: tuple, optional
   :param ratio: Crop aspect ratio range, defaults to (3/4, 4/3)
   :type ratio: tuple, optional
   :param interpolation: Interpolation method, defaults to BILINEAR
   :type interpolation: int, optional

.. class:: adnn.vision.transforms.FiveCrop(size)

   Five crop.

   :param size: Crop size. If int, crop to square (size, size). If (h, w), crop to this size.
   :type size: int or tuple

.. class:: adnn.vision.transforms.TenCrop(size, vertical_flip=False)

   Ten crop.

   :param size: Crop size. If int, crop to square (size, size). If (h, w), crop to this size.
   :type size: int or tuple
   :param vertical_flip: Whether to include vertical flip version, defaults to False
   :type vertical_flip: bool, optional

.. class:: adnn.vision.transforms.Pad(padding, fill=0, padding_mode='constant')

   Padding.

   :param padding: Padding size. If int, pad all sides equally. If (pad_l, pad_r, pad_t, pad_b), specify left, right, top, bottom padding respectively. If (pad_h, pad_w), specify height and width padding respectively.
   :type padding: int or tuple
   :param fill: Fill value, defaults to 0
   :type fill: int or tuple
   :param padding_mode: Padding mode, defaults to 'constant'
   :type padding_mode: str, optional

.. class:: adnn.vision.transforms.Lambda(lambd)

   Use user-defined lambda function as transformation.

   :param lambd: Lambda function
   :type lambd: function

.. class:: adnn.vision.transforms.PILToTensor

   Convert PIL Image to tensor (without scaling).

.. class:: adnn.vision.transforms.ConvertImageDtype(dtype)

   Convert image data type.

   :param dtype: Target data type
   :type dtype: torch.dtype

.. class:: adnn.vision.transforms.GaussianBlur(kernel_size, sigma=None)

   Apply Gaussian blur to image.

   :param kernel_size: Size of Gaussian kernel
   :type kernel_size: int or tuple
   :param sigma: Standard deviation or range; ``None`` derives it from ``kernel_size``
   :type sigma: float or tuple, optional

.. class:: adnn.vision.transforms.RandomAffine(degrees, translate=None, scale=None, shear=None, interpolation=InterpolationMode.NEAREST, fill=0, center=None)

   Random affine transformation.

   :param degrees: Rotation angle range
   :type degrees: float or tuple
   :param translate: Translation range
   :type translate: tuple, optional
   :param scale: Scale range
   :type scale: tuple, optional
   :param shear: Shear angle range
   :type shear: float or tuple, optional
   :param interpolation: Interpolation mode
   :param fill: Fill value
   :param center: Rotation center; defaults to the image center
   :type center: tuple, optional

.. class:: adnn.vision.transforms.RandomPerspective(distortion_scale=0.5, p=0.5, interpolation=InterpolationMode.BILINEAR, fill=0)

   Random perspective transformation.

   :param distortion_scale: Distortion degree
   :type distortion_scale: float
   :param p: Probability of applying transformation
   :type p: float
   :param interpolation: Interpolation mode
   :type interpolation: int
   :param fill: Fill value
   :type fill: int or tuple

.. class:: adnn.vision.transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0, inplace=False)

   Random erasing for data augmentation.

   :param p: Probability of applying erasing
   :type p: float
   :param scale: Erasing area range
   :type scale: tuple
   :param ratio: Erasing aspect ratio range
   :type ratio: tuple
   :param value: Erasing fill value
   :type value: int or float or tuple
   :param inplace: Whether to operate in-place
   :type inplace: bool

.. class:: adnn.vision.transforms.AutoAugment(policy='imagenet', interpolation=InterpolationMode.NEAREST, fill=None)

   Automatic data augmentation based on a predefined policy.

   :param policy: Policy name: ``'imagenet'``, ``'cifar10'``, or ``'svhn'``
   :type policy: str
   :param interpolation: Interpolation mode used by geometric operations
   :param fill: Fill value used by geometric operations

.. class:: adnn.vision.transforms.RandAugment(num_ops=2, magnitude=9, num_magnitude_bins=31, interpolation=InterpolationMode.NEAREST, fill=None)

   Random data augmentation.

   :param num_ops: Number of operations
   :type num_ops: int
   :param magnitude: Augmentation magnitude
   :type magnitude: int
   :param num_magnitude_bins: Number of magnitude bins
   :type num_magnitude_bins: int
   :param interpolation: Interpolation mode
   :type interpolation: int
   :param fill: Fill value
   :type fill: int or tuple or None

.. class:: adnn.vision.transforms.TrivialAugmentWide(num_magnitude_bins=31, interpolation=InterpolationMode.NEAREST, fill=None)

   Wide range simple augmentation.

   :param num_magnitude_bins: Number of magnitude bins
   :type num_magnitude_bins: int
   :param interpolation: Interpolation mode
   :type interpolation: int
   :param fill: Fill value
   :type fill: int or tuple or None

.. class:: adnn.vision.transforms.SanitizeBoundingBox(min_size=1.0, labels_getter=None)

   Remove bounding boxes with invalid coordinates or dimensions below ``min_size``, optionally filtering corresponding labels.

   :param min_size: Minimum permitted width or height
   :type min_size: float, optional
   :param labels_getter: Optional callable used to obtain labels for filtering
   :type labels_getter: callable, optional

.. class:: adnn.vision.transforms.Invert

   Invert colors.

.. class:: adnn.vision.transforms.Posterize(bits)

   Reduce color bits.

   :param bits: Number of bits to keep
   :type bits: int

.. class:: adnn.vision.transforms.Solarize(threshold=128)

   Invert pixels above threshold.

   :param threshold: Threshold value
   :type threshold: int

.. class:: adnn.vision.transforms.Equalize

   Histogram equalization.

.. class:: adnn.vision.transforms.AutoContrast

   Auto contrast adjustment.

.. class:: adnn.vision.transforms.Sharpness(sharpness_factor)

   Sharpness adjustment.

   :param sharpness_factor: Sharpness factor
   :type sharpness_factor: float

.. class:: adnn.vision.transforms.Brightness(brightness_factor)

   Brightness adjustment.

   :param brightness_factor: Brightness factor
   :type brightness_factor: float

.. class:: adnn.vision.transforms.Contrast(contrast_factor)

   Contrast adjustment.

   :param contrast_factor: Contrast factor
   :type contrast_factor: float

.. class:: adnn.vision.transforms.Saturation(saturation_factor)

   Saturation adjustment.

   :param saturation_factor: Saturation factor
   :type saturation_factor: float

.. class:: adnn.vision.transforms.Hue(hue_factor)

   Hue adjustment.

   :param hue_factor: Hue factor
   :type hue_factor: float

.. class:: adnn.vision.transforms.RandomApply(transforms, p=0.5)

   Randomly apply a list of transformations with probability ``p``.

   :param transforms: List of transformations
   :type transforms: sequence of Transform objects
   :param p: Probability of applying the transforms
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomChoice(transforms, p=None)

   Apply one randomly selected transformation from a list.

   :param transforms: List of transformations
   :type transforms: sequence of Transform objects
   :param p: Optional sequence of sampling weights
   :type p: sequence of float, optional

.. class:: adnn.vision.transforms.RandomOrder(transforms)

   Apply a list of transformations in random order.

   :param transforms: List of transformations
   :type transforms: sequence of Transform objects

.. class:: adnn.vision.transforms.RandomInvert(p=0.5)

   Randomly invert image colors with probability ``p``.

   :param p: Probability of applying the transform
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomPosterize(bits, p=0.5)

   Randomly reduce bits per color channel with probability ``p``.

   :param bits: Number of bits to keep
   :type bits: int
   :param p: Probability of applying the transform
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomSolarize(threshold, p=0.5)

   Randomly invert pixels above a threshold with probability ``p``.

   :param threshold: Threshold value
   :type threshold: int
   :param p: Probability of applying the transform
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomAutocontrast(p=0.5)

   Randomly apply autocontrast with probability ``p``.

   :param p: Probability of applying the transform
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomEqualize(p=0.5)

   Randomly equalize the histogram with probability ``p``.

   :param p: Probability of applying the transform
   :type p: float, optional

.. class:: adnn.vision.transforms.RandomAdjustSharpness(sharpness_factor, p=0.5)

   Randomly adjust image sharpness with probability ``p``.

   :param sharpness_factor: Sharpness factor
   :type sharpness_factor: float
   :param p: Probability of applying the transform
   :type p: float, optional

.. class:: adnn.vision.transforms.LinearTransformation(transformation_matrix, mean_vector)

   Apply a linear transformation to TN tensor images using a square matrix and mean vector.

   :param transformation_matrix: Transformation matrix of shape [D, D]
   :type transformation_matrix: TN or numpy.ndarray
   :param mean_vector: Mean vector of length D
   :type mean_vector: TN or numpy.ndarray

.. class:: adnn.vision.transforms.ElasticTransform(alpha=50.0, sigma=5.0, interpolation=InterpolationMode.BILINEAR, fill=0)

   Apply elastic transformations using random displacement fields.

   :param alpha: Displacement magnitude
   :type alpha: float or sequence of float
   :param sigma: Displacement smoothness
   :type sigma: float or sequence of float
   :param interpolation: Interpolation mode
   :type interpolation: InterpolationMode or int
   :param fill: Boundary fill value
   :type fill: int or float or sequence

.. class:: adnn.vision.transforms.AugMix(severity=3, mixture_width=3, chain_depth=-1, alpha=1.0, all_ops=True, interpolation=InterpolationMode.BILINEAR, fill=None)

   AugMix data augmentation strategy.

   :param severity: Augmentation intensity in [1, 10]
   :type severity: int
   :param mixture_width: Number of augmentation chains
   :type mixture_width: int
   :param chain_depth: Depth of each chain; negative values sample randomly
   :type chain_depth: int
   :param alpha: Dirichlet distribution parameter
   :type alpha: float
   :param all_ops: Whether to include brightness, contrast, color and sharpness ops
   :type all_ops: bool
   :param interpolation: Interpolation mode
   :type interpolation: InterpolationMode or int
   :param fill: Boundary fill values
   :type fill: list of float, optional

Optimization
------------

Optimizers
~~~~~~~~~~

.. class:: adnn.optim.Optimizer(params, defaults)

   Base class for all optimizers.

   :param params: Iterator of parameters to optimize or list of dictionaries defining parameter groups
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param defaults: Default hyperparameters for the optimizer
   :type defaults: Dict[str, Any]

   .. method:: step(closure=None)

      Perform a single optimization step

      :param closure: A closure that reevaluates the model and returns the loss
      :type closure: callable, optional
      :return: Loss value if closure is provided, otherwise None
      :rtype: float or None

   .. method:: zero_grad(set_to_none=False)

      Set the gradients of all optimized parameters to zero

      :param set_to_none: Whether to set gradients to None instead of zero
      :type set_to_none: bool, optional

   .. method:: add_param_group(param_group)

      Add a parameter group to the optimizer

      :param param_group: Parameter group to add
      :type param_group: Dict[str, Any]

   .. method:: state_dict()

      Return the optimizer's state dictionary

      :return: Optimizer state
      :rtype: Dict[str, Any]

   .. method:: load_state_dict(state_dict)

      Load the optimizer state

      :param state_dict: State dictionary to load
      :type state_dict: Dict[str, Any]

.. class:: adnn.optim.GD(params, lr=0.01, weight_decay=0.0)

   Gradient Descent optimizer

   :param params: Iterator of parameters to optimize or list of dictionaries defining parameter groups
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: Learning rate
   :type lr: float, optional
   :param weight_decay: Weight decay (L2 regularization) coefficient
   :type weight_decay: float, optional

   .. method:: step()

      Perform a single optimization step

.. class:: adnn.optim.SGD(params, lr=0.01, momentum=0.0, weight_decay=0.0, dampening=0.0, nesterov=False)

   Stochastic Gradient Descent optimizer

   :param params: Iterator of parameters to optimize or list of dictionaries defining parameter groups
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: Learning rate
   :type lr: float, optional
   :param momentum: Momentum factor
   :type momentum: float, optional
   :param weight_decay: Weight decay (L2 regularization) coefficient
   :type weight_decay: float, optional
   :param dampening: Dampening for momentum
   :type dampening: float, optional
   :param nesterov: Whether to enable Nesterov momentum
   :type nesterov: bool, optional

   .. method:: step(closure=None)

      Perform a single optimization step

      :param closure: A closure that reevaluates the model and returns the loss
      :type closure: callable, optional
      :return: Loss value if closure is provided, otherwise None
      :rtype: float or None

.. class:: adnn.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False)

   Adam (Adaptive Moment Estimation) optimizer

   :param params: Iterator of parameters to optimize or list of dictionaries defining parameter groups
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: Learning rate
   :type lr: float, optional
   :param betas: Coefficients used for computing running averages of gradient and its square
   :type betas: Tuple[float, float], optional
   :param eps: Term added to the denominator to improve numerical stability
   :type eps: float, optional
   :param weight_decay: Weight decay (L2 regularization) coefficient
   :type weight_decay: float, optional
   :param amsgrad: Whether to use the AMSGrad variant
   :type amsgrad: bool, optional

   .. method:: step()

      Perform a single optimization step

.. class:: adnn.optim.Adamax(params, lr=0.002, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0)

   Adamax optimizer, using the infinity-norm variant of Adam.

   :param params: Parameters to optimize or parameter-group dictionaries
   :param lr: Learning rate
   :param betas: Coefficients for the first-moment and infinity-norm estimates
   :param eps: Numerical-stability term
   :param weight_decay: L2 weight-decay coefficient

   .. method:: step()

      Perform a single optimization step.

.. class:: adnn.optim.Adagrad(params, lr=0.01, lr_decay=0.0, weight_decay=0.0, initial_accumulator_value=0.0, eps=1e-10)

   Adagrad (Adaptive Gradient Algorithm) optimizer

   :param params: Iterator of parameters to optimize or list of dictionaries defining parameter groups
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: Learning rate
   :type lr: float, optional
   :param lr_decay: Learning rate decay
   :type lr_decay: float, optional
   :param weight_decay: Weight decay (L2 regularization) coefficient
   :type weight_decay: float, optional
   :param initial_accumulator_value: Initial value for the accumulator
   :type initial_accumulator_value: float, optional
   :param eps: Term added to the denominator to improve numerical stability
   :type eps: float, optional

   .. method:: step()

      Perform a single optimization step

.. class:: adnn.optim.Adadelta(params, lr=1.0, rho=0.9, eps=1e-06, weight_decay=0.0)

   Adadelta optimizer with exponentially decaying squared-gradient and update averages.

   :param params: Parameters to optimize or parameter-group dictionaries
   :param lr: Update scaling coefficient
   :param rho: Decay rate for the running averages
   :param eps: Numerical-stability term
   :param weight_decay: L2 weight-decay coefficient

   .. method:: step()

      Perform a single optimization step.

.. class:: adnn.optim.LBFGS(params, lr=1.0, max_iter=20, max_eval=None, tolerance_grad=1e-05, tolerance_change=1e-09, history_size=100, line_search_fn=None)

   L-BFGS (Limited-memory Broyden-Fletcher-Goldfarb-Shanno) optimizer

   :param params: Iterator of parameters to optimize or list of dictionaries defining parameter groups
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: Learning rate
   :type lr: float, optional
   :param max_iter: Maximum number of iterations per optimization step
   :type max_iter: int, optional
   :param max_eval: Maximum number of function evaluations per optimization step
   :type max_eval: int, optional
   :param tolerance_grad: Gradient tolerance for convergence
   :type tolerance_grad: float, optional
   :param tolerance_change: Parameter change tolerance for convergence
   :type tolerance_change: float, optional
   :param history_size: Update history size
   :type history_size: int, optional
   :param line_search_fn: Line search function
   :type line_search_fn: callable, optional

   .. method:: step(closure=None)

      Perform a single optimization step

      :param closure: A closure that reevaluates the model and returns the loss
      :type closure: callable, optional
      :return: Loss value
      :rtype: float

.. class:: adnn.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False)

   AdamW (Adam with Weight Decay) optimizer

   An improved version of Adam that treats weight decay as a separate regularization term
   instead of modifying the gradients in Adam. This allows weight decay to more effectively
   act as L2 regularization, avoiding the weight decay side effects present in Adam.

   :param params: Iterator of parameters to optimize or list of dictionaries defining parameter groups
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: Learning rate
   :type lr: float, optional
   :param betas: Coefficients used for computing running averages of gradient and its square
   :type betas: Tuple[float, float], optional
   :param eps: Term added to the denominator to improve numerical stability
   :type eps: float, optional
   :param weight_decay: Weight decay (L2 regularization) coefficient
   :type weight_decay: float, optional
   :param amsgrad: Whether to use the AMSGrad variant
   :type amsgrad: bool, optional

   .. method:: step()

      Perform a single optimization step

.. class:: adnn.optim.RMSprop(params, lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0, momentum=0, centered=False)

   RMSprop (Root Mean Square Propagation) optimizer

   An adaptive learning rate optimizer particularly suitable for recurrent neural networks (RNNs).
   It adjusts the learning rate for each parameter by maintaining a moving average of squared gradients.

   :param params: Iterator of parameters to optimize or list of dictionaries defining parameter groups
   :type params: Iterable[adnn.TN or adnn.nn.Parameter] or List[Dict[str, Any]]
   :param lr: Learning rate
   :type lr: float, optional
   :param alpha: Smoothing constant used for computing the exponential moving average of squared gradients
   :type alpha: float, optional
   :param eps: Term added to the denominator to improve numerical stability
   :type eps: float, optional
   :param weight_decay: Weight decay (L2 regularization) coefficient
   :type weight_decay: float, optional
   :param momentum: Momentum factor
   :type momentum: float, optional
   :param centered: Whether to use centered RMSprop (using a moving average of gradients)
   :type centered: bool, optional

   .. method:: step()

      Perform a single optimization step

Learning Rate Schedulers
~~~~~~~~~~~~~~~~~~~~~~~~

.. class:: adnn.optim.lr_scheduler.LRScheduler(optimizer, last_epoch=-1, verbose=False)

   Base class for all learning rate schedulers

   :param optimizer: Optimizer whose learning rate will be adjusted
   :type optimizer: adnn.optim.Optimizer
   :param last_epoch: The index of last epoch
   :type last_epoch: int, optional
   :param verbose: Whether to print learning rate updates
   :type verbose: bool, optional

   .. method:: step(epoch=None)

      Perform a single scheduler step

      :param epoch: Current epoch index
      :type epoch: int, optional

   .. method:: get_lr()

      Get the current learning rate for the current epoch

      :return: Learning rate for each parameter group
      :rtype: List[float]

   .. method:: get_last_lr()

      Return the last computed learning rate

      :return: Learning rate for each parameter group
      :rtype: List[float]

   .. method:: state_dict()

      Return the scheduler's state dictionary

      :return: Scheduler state
      :rtype: Dict[str, Any]

   .. method:: load_state_dict(state_dict)

      Load the scheduler state

      :param state_dict: State dictionary to load
      :type state_dict: Dict[str, Any]

.. class:: adnn.optim.lr_scheduler.StepLR(optimizer, step_size, gamma=0.1, last_epoch=-1, verbose=False)

   Decays the learning rate by gamma every step_size epochs

   :param optimizer: Optimizer whose learning rate will be adjusted
   :type optimizer: adnn.optim.Optimizer
   :param step_size: Period of learning rate decay
   :type step_size: int
   :param gamma: Multiplicative factor of learning rate decay
   :type gamma: float, optional
   :param last_epoch: The index of last epoch
   :type last_epoch: int, optional
   :param verbose: Whether to print learning rate updates
   :type verbose: bool, optional

.. class:: adnn.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1, last_epoch=-1, verbose=False)

   Decays the learning rate by gamma at specified milestones

   :param optimizer: Optimizer whose learning rate will be adjusted
   :type optimizer: adnn.optim.Optimizer
   :param milestones: List of epoch indices
   :type milestones: List[int]
   :param gamma: Multiplicative factor of learning rate decay
   :type gamma: float, optional
   :param last_epoch: The index of last epoch
   :type last_epoch: int, optional
   :param verbose: Whether to print learning rate updates
   :type verbose: bool, optional

.. class:: adnn.optim.lr_scheduler.ExponentialLR(optimizer, gamma, last_epoch=-1, verbose=False)

   Exponentially decays the learning rate

   :param optimizer: Optimizer whose learning rate will be adjusted
   :type optimizer: adnn.optim.Optimizer
   :param gamma: Multiplicative factor of learning rate decay
   :type gamma: float
   :param last_epoch: The index of last epoch
   :type last_epoch: int, optional
   :param verbose: Whether to print learning rate updates
   :type verbose: bool, optional

.. class:: adnn.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max, eta_min=0, last_epoch=-1, verbose=False)

   Anneals the learning rate using cosine function

   :param optimizer: Optimizer whose learning rate will be adjusted
   :type optimizer: adnn.optim.Optimizer
   :param T_max: Maximum number of iterations
   :type T_max: int
   :param eta_min: Minimum learning rate
   :type eta_min: float, optional
   :param last_epoch: The index of last epoch
   :type last_epoch: int, optional
   :param verbose: Whether to print learning rate updates
   :type verbose: bool, optional

.. class:: adnn.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=False, threshold=1e-4, threshold_mode='rel', cooldown=0, min_lr=0, eps=1e-8)

   Reduces learning rate when a metric has stopped improving

   :param optimizer: Optimizer whose learning rate will be adjusted
   :type optimizer: adnn.optim.Optimizer
   :param mode: One of 'min' or 'max'
   :type mode: str, optional
   :param factor: Multiplicative factor of learning rate reduction
   :type factor: float, optional
   :param patience: Number of epochs with no improvement after which learning rate will be reduced
   :type patience: int, optional
   :param verbose: Whether to print learning rate updates
   :type verbose: bool, optional
   :param threshold: Threshold for measuring the new optimum
   :type threshold: float, optional
   :param threshold_mode: One of 'rel' or 'abs'
   :type threshold_mode: str, optional
   :param cooldown: Number of epochs to wait before resuming normal operation after learning rate has been reduced
   :type cooldown: int, optional
   :param min_lr: Minimum learning rate
   :type min_lr: float or List[float], optional
   :param eps: Minimal decay applied to lr
   :type eps: float, optional

   .. method:: step(metrics, epoch=None)

      Perform a single scheduler step

      :param metrics: Metric value to check
      :type metrics: float
      :param epoch: Current epoch index
      :type epoch: int, optional


