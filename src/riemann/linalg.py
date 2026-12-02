# BSD 3-Clause License
#
# Copyright (c) 2025, Fei Xiang
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


"""
Riemann Library Linear Algebra Module: Matrix Operations and Decompositions

This module provides comprehensive linear algebra operations for the Riemann
machine learning framework. It implements matrix operations, decompositions,
and norm calculations with full gradient support and automatic differentiation
compatibility, following the interface conventions of PyTorch's torch.linalg.

Main features:
    - Matrix operations: Matrix multiplication, transpose, inverse, and
      other fundamental linear algebra operations
    - Matrix decompositions: LU, QR, SVD, eigenvalue decomposition, and
      other factorization methods with gradient support
    - Norm calculations: Vector norms, matrix norms, and multi-dimensional
      norms with automatic differentiation
    - Linear system solving: Direct and iterative methods for solving
      systems of linear equations
    - Tensor linear algebra: Extended linear algebra operations for
      multi-dimensional tensors
    - Numerical stability: Robust implementations with proper handling of
      edge cases and numerical precision issues

Using this module, you can perform advanced linear algebra computations within
the Riemann automatic differentiation framework, enabling implementation of
sophisticated machine learning algorithms that rely on matrix operations
and decompositions.
"""

from __future__ import annotations

import numpy as np
from .core import *
from .core.tensordef import (
    _apply_out, _apply_out_tuple, _same_device, api_registry
)
import builtins

def matmul(A, B, *, out=None):
    """计算两个张量的矩阵乘法
    
    根据输入张量的维度自动选择适当的矩阵乘法方式：
    - 1D × 1D: 向量内积（标量）
    - 2D × 1D: 矩阵乘向量
    - 1D × 2D: 向量乘矩阵
    - 2D × 2D: 矩阵乘法
    - ≥3D: 批量矩阵乘法（支持广播）
    
    参数:
        A: 第一个张量
        type A: riemann.TN
        B: 第二个张量
        type B: riemann.TN
        out: 输出张量（可选）
        type out: riemann.TN, optional
        
    返回:
        矩阵乘法结果
        rtype: riemann.TN
        
    示例:
        >>> A = tensor([[1, 2], [3, 4]])
        >>> B = tensor([[5, 6], [7, 8]])
        >>> C = matmul(A, B)  # 返回 [[19, 22], [43, 50]]
        
        >>> a = tensor([1, 2, 3])
        >>> b = tensor([4, 5, 6])
        >>> c = matmul(a, b)  # 返回标量 32
        
        >>> A = tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])  # 形状 (2, 2, 2)
        >>> B = tensor([[[9, 10], [11, 12]], [[13, 14], [15, 16]]])  # 形状 (2, 2, 2)
        >>> C = matmul(A, B)  # 返回形状 (2, 2, 2) 的张量
    """
    # 输入验证
    if not isinstance(A, TN):
        raise TypeError(f"matmul: Expected A to be TN type, got {type(A)}")
    if not isinstance(B, TN):
        raise TypeError(f"matmul: Expected B to be TN type, got {type(B)}")
    
    # 检查 device 是否一致
    if not _same_device(A, B):
        raise RuntimeError(f"Expected all tensors to be on the same device, but found at least two devices, {A.device} and {B.device}!")
    
    # 执行矩阵乘法
    result = A @ B
    
    # 处理out参数
    return _apply_out(out, result, (A, B), "matmul")

def cross(input, other, *, dim=-1, out=None):
    """计算两个3D向量的叉积
    
    使用底层数组库的 cross 函数计算前向传播，
    手动维护计算图以支持梯度跟踪。
    
    叉积公式：
        result[i] = input[j] * other[k] - input[k] * other[j]
        其中 (i, j, k) 是 (0, 1, 2) 的循环排列
    
    梯度公式（利用叉积的恒等式）：
        grad_input  = other × grad_output
        grad_other = grad_output × input
    
    参数:
        input: 第一个输入张量，指定维度长度必须是3
        type input: TN
        other: 第二个输入张量，指定维度长度必须是3
        type other: TN
        dim: 计算叉积的维度，默认为-1（最后一个维度）
        type dim: int
        out: 输出张量（可选）
        type out: TN, optional
        
    返回:
        叉积结果，形状与广播后的输入张量相同
        rtype: TN
        
    异常:
        RuntimeError: 如果指定维度的长度不是3
        TypeError: 如果输入不是TN类型
        
    示例:
        >>> a = tensor([1, 2, 3])
        >>> b = tensor([4, 5, 6])
        >>> cross(a, b)  # 返回 [-3, 6, -3]
        
        >>> a_batch = tensor([[1, 2, 3], [4, 5, 6]])
        >>> b_batch = tensor([[7, 8, 9], [10, 11, 12]])
        >>> cross(a_batch, b_batch)  # 返回 [[-6, 12, -6], [-6, 12, -6]]
        
        >>> # 梯度计算
        >>> a = tensor([1.0, 2.0, 3.0], requires_grad=True)
        >>> b = tensor([4.0, 5.0, 6.0], requires_grad=True)
        >>> c = cross(a, b)
        >>> c.sum().backward()
        >>> # a.grad = b × grad_c = [4,5,6] × [1,1,1] = [-1, 2, -1]
        >>> # b.grad = grad_c × a = [1,1,1] × [1,2,3] = [1, -2, 1]
    """
    # 输入验证
    if not isinstance(input, TN):
        raise TypeError(f"cross: Expected input to be TN type, got {type(input)}")
    if not isinstance(other, TN):
        raise TypeError(f"cross: Expected other to be TN type, got {type(other)}")
    
    # 检查 device 是否一致
    if not _same_device(input, other):
        raise RuntimeError(f"Expected all tensors to be on the same device, but found at least two devices, {input.device} and {other.device}!")
    
    # 处理负维度
    input_dim = dim if dim >= 0 else input.ndim + dim
    other_dim = dim if dim >= 0 else other.ndim + dim
    
    # 检查维度是否有效
    if input_dim < 0 or input_dim >= input.ndim:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-input.ndim}, {input.ndim-1}], but got {dim})")
    if other_dim < 0 or other_dim >= other.ndim:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-other.ndim}, {other.ndim-1}], but got {dim})")
    
    # 检查指定维度的长度是否为3
    if input.shape[input_dim] != 3:
        raise RuntimeError(f"cross() only supports 3D vectors, but got dimension {input_dim} with size {input.shape[input_dim]}")
    if other.shape[other_dim] != 3:
        raise RuntimeError(f"cross() only supports 3D vectors, but got dimension {other_dim} with size {other.shape[other_dim]}")
    
    # 广播输入张量到相同的形状
    input, other = broadcast_tensors(input, other)
    
    # 广播后重新计算 dim
    if dim < 0:
        dim = input.ndim + dim
    
    # 使用底层数组库计算叉积
    arrlib = input._get_array_lib()
    result_data = arrlib.cross(input._array, other._array, axis=dim)
    
    requires_grad = is_grad_enabled() and (input.requires_grad or other.requires_grad)
    ret = as_tensor(result_data, device=input.device, requires_grad=requires_grad)
    
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (input, other)
        ret._grad_rule = _cross_grad
        ret._jvp_rule = _cross_jvp
        ret.parms = (dim, dim)
    
    # 处理out参数
    return _apply_out(out, ret, (input, other), "cross")


def _cross_jvp(frame, result_tensor: TN):
    """叉积 JVP：y = a × b → y_t = a_t × b + a × b_t。"""
    dim = result_tensor.parms[0]
    a, b = result_tensor.fromvars
    a_t = frame.tangent(a)
    b_t = frame.tangent(b)
    total = None
    if a_t is not None:
        total = cross(a_t, b, dim=dim)
    if b_t is not None:
        term = cross(a, b_t, dim=dim)
        total = term if total is None else total + term
    return total


def _cross_grad(result_tensor: TN):
    """grad_a = b × grad_c；grad_b = grad_c × a"""
    dim = result_tensor.parms[0]
    a, b = result_tensor.fromvars
    grad = result_tensor._grad_value
    return (cross(b, grad, dim=dim), cross(grad, a, dim=dim))

@api_registry.register
def norm(A, ord:int|float|str|None=None, dim=None, keepdim=False, out=None, dtype=None):
    """计算张量的向量范数、矩阵范数或多轴范数
    
    支持向量范数、矩阵范数和多轴范数
    
    参数:
        A: 输入张量
        ord: 范数类型，支持None, 0, 1, 2, -1, -2, inf, -inf, 'fro', 'nuc'
        dim: 计算范数的维度，可以是整数、元组或None
        keepdim: 是否保持维度
        out: 输出张量
        dtype: 输出数据类型
    
    返回:
        范数计算结果
    """
    # 输入验证
    if not isinstance(A, TN):
        raise TypeError(f"Input must be TN type, got {type(A)}")
    
    # 类型检查：只有浮点型或复数型张量才能用于范数计算，与PyTorch行为一致
    if A.dtype.kind not in ['f', 'c']:
        raise RuntimeError(f"linalg.norm: Expected a floating point or complex tensor as input. Got {A.dtype.name}")
    
    dev = A.device

    # 处理dtype参数
    if dtype is not None:
        A = A.type(dtype)
    
    # 处理dim参数：与 torch 一致，接受 int/tuple/list/None
    if isinstance(dim, list):
        if len(dim) == 1:
            dim = dim[0]
        elif len(dim) == 2:
            dim = tuple(dim)
        else:
            raise RuntimeError(
                f"linalg.norm: If dim is specified, it must be of length 1 or 2. Got {dim}")
    elif isinstance(dim, tuple):
        if len(dim) == 1:
            # 单元素 tuple 与单轴维度等价
            dim = dim[0]
        elif len(dim) == 0:
            raise RuntimeError(
                "linalg.norm: If dim is specified, it must be of length 1 or 2. Got []")
    
    # 预先验证一些无效的p值
    valid_ps = [None, 0, 1, 2, -1, -2, float('inf'), float('-inf'), 'fro', 'nuc']
    if ord not in valid_ps and not isinstance(ord, (int, float)):
        raise ValueError(f"Unsupported norm type: ord={ord}")
    
    # 扁平化范数情况
    if dim is None:
        if ord is None:
            # L2范数，支持复数
            abs_A = abs(A)
            squared_A = abs_A * abs_A
            ret = sqrt(sum(squared_A))
        else:
            # dim=None且p!=None的情况
            if A.ndim > 2:
                raise ValueError("When dim=None and ord!=None, input must be 1D or 2D tensor")
            
            if A.ndim == 1:
                # 向量范数
                ret = _vector_norm(A, ord)
            else:  # A.ndim == 2
                # 矩阵范数
                ret = _matrix_norm(A, ord)                
        # 与 torch 一致：keepdim=True 时保留全部原始维度（各维长度为1）
        if keepdim:
            for _ in range(A.ndim):
                ret = ret.unsqueeze(0)
    else:
        # 向量范数（dim是整数）
        if isinstance(dim, int):
            if ord == 'fro' or ord == 'nuc':
                raise ValueError(f"Norm type '{ord}' is not applicable to vectors")
            if ord == 0:
                # L0范数: 非零元素的个数
                epsilon = tensor(np.finfo(float).eps, device=dev, requires_grad=False)
                abs_A = abs(A)
                mask = abs_A > epsilon
                ones = tensor(1.0, device=dev, requires_grad=False)
                zeros = tensor(0.0, device=dev, requires_grad=False)
                mask_float = where(mask, ones, zeros)
                ret = sum(mask_float, dim=dim, keepdim=keepdim)
            else:
                ret = _compute_axis_norm(A, ord, dim, keepdim)
        # 矩阵范数或多轴范数（dim是元组）
        elif isinstance(dim, tuple):
            if len(dim) != 2:
                raise ValueError(f"dim must be a tuple of length 2, got {len(dim)}")
            
            # 对于两个维度的情况，根据p值决定是矩阵范数还是多轴范数
            # 关键修复：在高维张量上，即使是矩阵范数类型，也应该根据张量维度决定调用哪个函数
            if ord in ['fro', 'nuc']:
                # 特殊矩阵范数类型始终调用矩阵范数函数
                ret = _compute_matrix_norm(A, ord, dim, keepdim)
            elif A.ndim == 2:
                # 2D张量始终调用矩阵范数函数
                ret = _compute_matrix_norm(A, ord, dim, keepdim)
            else:
                # 高维张量上，p为1, -1, inf, -inf时也应该调用矩阵范数函数
                # 这是与PyTorch行为一致的关键
                if ord in [1, -1, float('inf'), float('-inf')]:
                    ret = _compute_matrix_norm(A, ord, dim, keepdim)
                else:
                    # 其他情况调用多轴范数函数
                    ret = _compute_multi_axis_norm(A, ord, dim, keepdim)
        else:
            raise TypeError(f"dim must be an integer, tuple, or None, got {type(dim).__name__}")
    
    # 注意：各归约路径在 keepdim=False 时已移除对应维度，
    # 这里不要再按原始 dim（尤其是负下标）做 squeeze，否则会越界或误删批量维。
    
    # 在返回前强制转换数据类型
    if dtype is not None:
        ret = ret.type(dtype)
    
    # 处理out参数
    # torch 对 norm 的复合实现允许 out= 与梯度输入共存（CopyBackwards）
    return _apply_out(out, ret, (A,), "norm", allow_grad=True)


def _vector_norm(A, p):
    """计算1D向量的范数（内部函数）"""
    arrlib = A._get_array_lib()
    dev = A.device

    # 检查是否是全零向量
    is_all_zero = all(abs(A) < tensor(arrlib.finfo(float).eps, device=dev, requires_grad=False))
    if is_all_zero:
        # 对于全零向量，负阶范数返回0，与PyTorch行为一致
        if p in [-1, -2]:
            return tensor(0.0, device=dev, requires_grad=False)
        # 其他范数正常处理
    
    if p == 0:
        # L0范数: 非零元素的个数        
        epsilon = tensor(arrlib.finfo(float).eps, device=dev, requires_grad=False)
        abs_A = abs(A)
        mask = abs_A > epsilon
        ones = tensor(1.0, device=dev, requires_grad=False)
        zeros = tensor(0.0, device=dev, requires_grad=False)
        mask_float = where(mask, ones, zeros)
        return sum(mask_float)
    elif p == 1:
        return sum(abs(A))
    elif p == 2 or p is None:
        abs_A = abs(A)
        squared_A = abs_A * abs_A
        return sqrt(sum(squared_A))
    elif p == float('inf'):
        abs_A = abs(A)
        max_result = max(abs_A)
        return max_result.values if hasattr(max_result, 'values') else max_result
    elif p == float('-inf'):
        abs_A = abs(A)
        min_result = min(abs_A)
        return min_result.values if hasattr(min_result, 'values') else min_result
    elif isinstance(p, (int, float)) and p > 0:
        abs_A = abs(A)
        float_p = A.dtype.type(p)
        value = abs_A ** float_p
        return sum(value) ** A.dtype.type(1.0 / p)
    elif p == -1:
        abs_A = abs(A)
        # 避免除以零
        epsilon = tensor(arrlib.finfo(float).eps, device=dev, requires_grad=False)
        safe_abs_A = where(abs_A > epsilon, abs_A, tensor(float('inf'), device=dev, requires_grad=False))
        # L-1范数: (sum(|x_i|^(-1)))^(-1)
        value = 1.0 / safe_abs_A  # p=-1, 相当于1/|x_i|
        return 1.0 / sum(value)   # 1/p=-1
    elif p == -2:
        abs_A = abs(A)
        # 避免除以零
        epsilon = tensor(arrlib.finfo(float).eps, device=dev, requires_grad=False)
        safe_abs_A = where(abs_A > epsilon, abs_A, tensor(float('inf'), device=dev, requires_grad=False))
        # L-2范数: (sum(|x_i|^(-2)))^(-1/2)
        value = safe_abs_A ** (-2.0)  # p=-2, 相当于1/(|x_i|^2)
        return sum(value) ** (-0.5)  # 1/p=-1/2
    else:
        raise ValueError(f"vector norm does not support p value: {p}")


def _matrix_norm(A, p):
    """计算2D矩阵的范数（内部函数）"""
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 计算矩阵范数
    if p == 'fro' or (p is None):
        abs_A = abs(A)
        squared_A = abs_A * abs_A
        return sqrt(sum(squared_A))
    elif p == 'nuc':
        _, S, _ = svd(A, full_matrices=False)
        return sum(S)
    elif p == float('inf'):
        abs_A = abs(A)
        sum_abs = sum(abs_A, dim=1)
        max_result = max(sum_abs)
        return max_result.values if hasattr(max_result, 'values') else max_result
    elif p == float('-inf'):
        abs_A = abs(A)
        sum_abs = sum(abs_A, dim=1)
        min_result = min(sum_abs)
        return min_result.values if hasattr(min_result, 'values') else min_result
    elif p == 1:
        abs_A = abs(A)
        sum_abs = sum(abs_A, dim=0)
        max_result = max(sum_abs)
        return max_result.values if hasattr(max_result, 'values') else max_result
    elif p == -1:
        abs_A = abs(A)
        sum_abs = sum(abs_A, dim=0)
        min_result = min(sum_abs)
        return min_result.values if hasattr(min_result, 'values') else min_result
    elif p == 2:
        _, S, _ = svd(A, full_matrices=False)
        max_result = max(S)
        return max_result.values if hasattr(max_result, 'values') else max_result
    elif p == -2:
        _, S, _ = svd(A, full_matrices=False)
        epsilon = tensor(arrlib.finfo(float).eps * S.max()._array, device=dev, requires_grad=False)
        S_non_zero = where(S > epsilon, S, tensor(float('inf'), device=dev, requires_grad=False))
        min_result = min(S_non_zero)
        ret = min_result.values if hasattr(min_result, 'values') else min_result
        if (ret._array == float('inf')).any():
            ret = tensor(arrlib.finfo(float).eps, device=dev, requires_grad=A.requires_grad)
        return ret
    else:
        raise ValueError(f"Matrix norm does not support p value: {p}")


def _compute_axis_norm(A, p, dim, keepdim):
    """计算指定单轴的范数（内部函数）"""
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 对于负阶范数，检查是否在指定维度上全为零
    if p in [-1, -2]:
        # 计算指定维度上的最大绝对值
        max_abs = max(abs(A), dim=dim, keepdim=True)
        max_abs_value = max_abs.values if hasattr(max_abs, 'values') else max_abs
        # 如果所有元素都接近零，返回0
        epsilon = tensor(arrlib.finfo(float).eps, device=dev, requires_grad=False)
        all_zero_mask = max_abs_value < epsilon
        # 创建与结果形状匹配的零张量
        result_shape = list(A.shape)
        result_shape[dim] = 1
        if not keepdim:
            result_shape.pop(dim)
        zero_result = zeros(result_shape, dtype=A.dtype, device=dev, requires_grad=A.requires_grad)
        # 如果是全零，返回0；否则执行正常计算
        if all_zero_mask.all():
            return zero_result
    
    if p == 1:
        return sum(abs(A), dim=dim, keepdim=keepdim)
    elif p == 2 or p is None:
        abs_A = abs(A)
        squared_A = abs_A * abs_A
        sum_squared = sum(squared_A, dim=dim, keepdim=keepdim)
        return sqrt(sum_squared)
    elif p == float('inf'):
        abs_A = abs(A)
        max_result = max(abs_A, dim=dim, keepdim=keepdim)
        return max_result.values if hasattr(max_result, 'values') else max_result
    elif p == float('-inf'):
        abs_A = abs(A)
        min_result = min(abs_A, dim=dim, keepdim=keepdim)
        return min_result.values if hasattr(min_result, 'values') else min_result
    elif isinstance(p, (int, float)) and p > 0:
        abs_A = abs(A)
        float_p = A.dtype.type(p)
        value = abs_A ** float_p
        return sum(value, dim=dim, keepdim=keepdim) ** A.dtype.type(1.0 / p)
    elif p == -1:
        abs_A = abs(A)
        # 避免除以零
        epsilon = tensor(arrlib.finfo(float).eps, device=dev, requires_grad=False)
        safe_abs_A = where(abs_A > epsilon, abs_A, tensor(float('inf'), device=dev, requires_grad=False))
        # L-1范数: (sum(|x_i|^(-1)))^(-1)
        value = -1.0 / safe_abs_A  # p=-1, 相当于1/|x_i|
        return -1.0 / sum(value, dim=dim, keepdim=keepdim)  # 1/p=-1
    elif p == -2:
        abs_A = abs(A)
        # 避免除以零
        epsilon = tensor(arrlib.finfo(float).eps, device=dev, requires_grad=False)
        safe_abs_A = where(abs_A > epsilon, abs_A, tensor(float('inf'), device=dev, requires_grad=False))
        # L-2范数: (sum(|x_i|^(-2)))^(-1/2)
        value = safe_abs_A ** (-2.0)  # p=-2, 相当于1/(|x_i|^2)
        return sum(value, dim=dim, keepdim=keepdim) ** (-0.5)  # 1/p=-1/2
    else:
        raise ValueError(f"Single-axis norm does not support p value: {p}")


# 修复_compute_matrix_norm函数，确保正确处理高维张量
def _compute_matrix_norm(A, p, dim, keepdim):
    """计算指定维度的矩阵范数（内部函数）"""
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 验证维度索引是否有效
    for d in dim:
        if d < 0:
            d = A.ndim + d
        if d < 0 or d >= A.ndim:
                raise ValueError(f"Dimension index {d} out of range for tensor with {A.ndim} dimensions")
    
    if p == 'fro' or p is None:
        # Frobenius范数: 平方和的平方根
        # 直接对指定维度求和，避免多次嵌套sum
        abs_A = abs(A)
        squared_A = abs_A * abs_A
        sum_squared = sum(squared_A, dim=dim, keepdim=keepdim)
        return sqrt(sum_squared)
    elif p == 'nuc':
        # 核范数: 奇异值之和；支持批量与任意 dim 对
        d0, d1 = dim[0] % A.ndim, dim[1] % A.ndim
        if A.ndim == 2:
            _, S, _ = svd(A, full_matrices=False)
            ret = sum(S)
        else:
            # 把待归约的两维移到末尾，做批量 SVD 后对奇异值求和
            perm = [i for i in range(A.ndim) if i not in (d0, d1)] + [d0, d1]
            Ap = A.permute(*perm) if perm != list(range(A.ndim)) else A
            ret = sum(svdvals(Ap), dim=-1)
            if keepdim:
                for d in sorted((d0, d1)):
                    ret = ret.unsqueeze(d)
        if A.ndim == 2 and keepdim:
            ret = ret.unsqueeze(0).unsqueeze(0)
        return ret
    elif p == float('inf'):
        # 矩阵无穷范数: max_i sum_j |a_ij|（行和的最大值）
        d0, d1 = dim[0] % A.ndim, dim[1] % A.ndim
        abs_A = abs(A)
        sum_abs = sum(abs_A, dim=d1, keepdim=True)
        r = max(sum_abs, dim=d0, keepdim=True)
        r = r.values if hasattr(r, 'values') else r
        if not keepdim:
            for d in sorted((d0, d1), reverse=True):
                r = r.squeeze(d)
        return r
    elif p == float('-inf'):
        # 矩阵负无穷范数: min_i sum_j |a_ij|
        d0, d1 = dim[0] % A.ndim, dim[1] % A.ndim
        abs_A = abs(A)
        sum_abs = sum(abs_A, dim=d1, keepdim=True)
        r = min(sum_abs, dim=d0, keepdim=True)
        r = r.values if hasattr(r, 'values') else r
        if not keepdim:
            for d in sorted((d0, d1), reverse=True):
                r = r.squeeze(d)
        return r
    elif p == 1:
        # 矩阵L1范数: max_j sum_i |a_ij|
        d0, d1 = dim[0] % A.ndim, dim[1] % A.ndim
        abs_A = abs(A)
        sum_abs = sum(abs_A, dim=d0, keepdim=True)
        r = max(sum_abs, dim=d1, keepdim=True)
        r = r.values if hasattr(r, 'values') else r
        if not keepdim:
            for d in sorted((d0, d1), reverse=True):
                r = r.squeeze(d)
        return r
    elif p == -1:
        # 矩阵-1范数: min_j sum_i |a_ij|
        d0, d1 = dim[0] % A.ndim, dim[1] % A.ndim
        abs_A = abs(A)
        sum_abs = sum(abs_A, dim=d0, keepdim=True)
        r = min(sum_abs, dim=d1, keepdim=True)
        r = r.values if hasattr(r, 'values') else r
        if not keepdim:
            for d in sorted((d0, d1), reverse=True):
                r = r.squeeze(d)
        return r
    elif p == 2 and A.ndim == 2:
        # 矩阵2范数(谱范数): 最大奇异值
        _, S, _ = svd(A, full_matrices=False)
        max_result = max(S)
        ret = max_result.values if hasattr(max_result, 'values') else max_result
        if keepdim:
            ret = ret.unsqueeze(0).unsqueeze(0)
        return ret
    elif p == -2 and A.ndim == 2:
        # 矩阵-2范数: 最小奇异值
        _, S, _ = svd(A, full_matrices=False)
        epsilon = tensor(arrlib.finfo(float).eps * S.max()._array, device=dev, requires_grad=False)
        S_non_zero = where(S > epsilon, S, tensor(float('inf'), device=dev, requires_grad=False))
        min_result = min(S_non_zero)
        ret = min_result.values if hasattr(min_result, 'values') else min_result
        if (ret._array == float('inf')).any():
            ret = tensor(arrlib.finfo(float).eps, device=dev, requires_grad=A.requires_grad)
        if keepdim:
            ret = ret.unsqueeze(0).unsqueeze(0)
        return ret
    else:
        raise ValueError(f"Matrix norm does not support p value: {p}")

def _compute_max_singular_value_norm(A: TN, dim: tuple, keepdim: bool = False) -> TN:
    """
    计算多维数组在指定两个轴上的谱范数（最大奇异值）
    
    参数:
        A: 输入张量，形状为任意维度
        dim: 元组，指定两个轴，沿着这些轴计算谱范数
        keepdim: 布尔值，是否在结果中保持计算维度
        
    返回:
        TN: 计算得到的谱范数值，形状为A.shape但移除了指定的两个维度（除非keepdim=True）
    """
    # 输入验证 
    if not isinstance(A, TN): 
        raise TypeError(f"Input must be TN type, got {type(A)}") 
    
    arrlib = A._get_array_lib()
    dev = A.device
    
    if not isinstance(dim, tuple) or len(dim) != 2: 
        raise ValueError(f"dim must be a tuple of length 2, got {dim}") 
    
    # 验证维度索引是否有效并转换为正数索引
    pos_dim = []
    for d in dim:
        if d < 0:
            d = A.ndim + d
        if d < 0 or d >= A.ndim:
            raise ValueError(f"Dimension index {d} out of range for tensor with {A.ndim} dimensions")
        pos_dim.append(d)
    
    # 确保维度索引不重复
    if pos_dim[0] == pos_dim[1]:
        raise ValueError(f"dim cannot contain duplicate dimensions, got {dim}")
    
    # 获取所有轴的索引
    all_dims = list(range(A.ndim))
    
    # 确定非计算轴（即除了dim之外的轴）
    non_compute_axes = [ax for ax in all_dims if ax not in pos_dim]
    
    # 重塑数组，将计算轴放在最后两个维度
    new_per = tuple(non_compute_axes + pos_dim)
    
    # 验证维度列表长度是否正确
    if len(new_per) != A.ndim:
        raise ValueError(f"Internal error: Invalid dimension permutation. Expected {A.ndim} dimensions, got {len(new_per)}")
    
    # 使用permute重排维度
    A_permuted = A.permute(new_per)
    
    # 检查是否全为零矩阵
    is_all_zero = (abs(A_permuted) < tensor(arrlib.finfo(float).eps, device=dev, requires_grad=False)).all()
    if is_all_zero:
        # 确定结果形状
        output_shape = list(A.shape)
        for d in pos_dim:
            output_shape[d] = 1
        # 创建与结果形状匹配的零张量
        zero_result = zeros(tuple(output_shape), dtype=A.dtype, device=dev, requires_grad=A.requires_grad)
        if not keepdim:
            # 如果不需要保持维度，移除计算的两个维度
            for d in sorted(pos_dim, reverse=True):
                zero_result = zero_result.squeeze(d)
        return zero_result
    
    # 重排后的张量形状：(batch_dims..., m, n)，其中m和n是指定轴的大小
    # 使用svd获取奇异值
    _, S, _ = svd(A_permuted, full_matrices=False)
    
    # 正确的max_dim设置：奇异值维度是最后一维
    max_dim = S.ndim - 1  # 只在奇异值维度上取最大值
    
    # 计算最大奇异值，正确传递keepdim参数
    max_result = max(S, dim=max_dim, keepdim=True)  # 这里先保持维度
    spectral_norm = max_result.values if hasattr(max_result, 'values') else max_result
    
    # 处理keepdim参数
    if keepdim:
        # 我们需要将结果的形状调整回原始张量的形状，但在计算的两个维度上大小为1
        # 1. 首先确定要恢复的形状
        output_shape = list(A.shape)
        # 将指定的两个维度大小设为1
        for d in pos_dim:
            output_shape[d] = 1
        # 2. 重塑结果张量
        spectral_norm = spectral_norm._reshape(tuple(output_shape))
    else:
        # 如果不需要保持维度，移除计算的两个维度
        # 由于我们已经在奇异值维度上取了最大值，现在需要移除原始的两个计算维度
        # 先创建一个不包含计算维度的新形状
        output_shape = []
        for i in range(A.ndim):
            if i not in pos_dim:
                output_shape.append(A.shape[i])
        # 重塑结果张量
        spectral_norm = spectral_norm._reshape(tuple(output_shape))
    
    return spectral_norm


# 计算最小奇异值范数
def _compute_min_singular_value_norm(A: TN, dim: tuple, keepdim: bool = False) -> TN:
    """
    计算多维数组在指定两个轴上的最小奇异值（-2范数）
    
    参数:
        A: 输入张量，形状为任意维度
        dim: 元组，指定两个轴，沿着这些轴计算最小奇异值
        keepdim: 布尔值，是否在结果中保持计算维度
        
    返回:
        TN: 计算得到的最小奇异值，形状为A.shape但移除了指定的两个维度（除非keepdim=True）
    """
    # 输入验证 
    if not isinstance(A, TN): 
        raise TypeError(f"Input must be TN type, got {type(A)}") 
    
    if not isinstance(dim, tuple) or len(dim) != 2: 
        raise ValueError(f"dim must be a tuple of length 2, got {dim}") 
    
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 验证维度索引是否有效并转换为正数索引
    pos_dim = []
    for d in dim:
        if d < 0:
            d = A.ndim + d
        if d < 0 or d >= A.ndim:
            raise ValueError(f"Dimension index {d} out of range for tensor with {A.ndim} dimensions")
        pos_dim.append(d)
    
    # 确保维度索引不重复
    if pos_dim[0] == pos_dim[1]:
        raise ValueError(f"dim cannot contain duplicate dimensions, got {dim}")
    
    # 获取所有轴的索引
    all_dims = list(range(A.ndim))
    
    # 确定非计算轴（即除了dim之外的轴）
    non_compute_axes = [ax for ax in all_dims if ax not in pos_dim]
    
    # 重塑数组，将计算轴放在最后两个维度
    new_per = tuple(non_compute_axes + pos_dim)
    
    # 使用permute重排维度
    A_permuted = A.permute(new_per)
    
    # 使用svd获取奇异值
    _, S, _ = svd(A_permuted, full_matrices=False)
    
    # 设置min_dim
    min_dim = S.ndim - 1
    
    # 计算最小非零奇异值
    epsilon = tensor(arrlib.finfo(float).eps * S.max()._array, device=dev, requires_grad=False)
    S_non_zero = where(S > epsilon, S, tensor(float('inf'), device=dev, requires_grad=False))
    min_result = min(S_non_zero, dim=min_dim, keepdim=True)
    min_singular = min_result.values if hasattr(min_result, 'values') else min_result
    
    # 处理无穷大情况（当所有奇异值都接近零时）
    if (min_singular._array == float('inf')).any():
        # 对于全零矩阵，返回0而不是eps，与PyTorch行为一致
        min_singular = tensor(0.0, device=dev, requires_grad=A.requires_grad)
    
    # 处理keepdim参数
    if keepdim:
        # 调整结果形状，保持原始张量的形状，但计算的两个维度大小为1
        output_shape = list(A.shape)
        for d in pos_dim:
            output_shape[d] = 1
        min_singular = min_singular._reshape(tuple(output_shape))
    else:
        # 移除计算的两个维度
        output_shape = []
        for i in range(A.ndim):
            if i not in pos_dim:
                output_shape.append(A.shape[i])
        min_singular = min_singular._reshape(tuple(output_shape))
    
    return min_singular

# 计算多维数组在指定两个轴上的范数
def _compute_multi_axis_norm(A: TN, p: int | float | str | None, dim: tuple, keepdim: bool = False) -> TN:
    """
    计算多维数组在指定两个轴上的范数（内部函数）
    参数:
        A: 输入张量，形状为任意维度
        p: 范数的阶数，或None表示Frobenius范数
        dim: 元组，指定两个轴，沿着这些轴计算范数
        keepdim: 布尔值，是否在结果中保持计算维度
        
    返回:
        TN: 计算得到的范数，形状为A.shape但移除了指定的两个维度（除非keepdim=True）
    """
    
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 对于负阶范数，检查是否在指定维度上全为零
    if p == -1:
        # 计算指定维度上的最大绝对值
        abs_A = abs(A)
        # 先沿第一个维度取最大
        max_abs_dim0 = max(abs_A, dim=dim[0], keepdim=True)
        max_abs_dim0 = max_abs_dim0.values if hasattr(max_abs_dim0, 'values') else max_abs_dim0
        # 再沿第二个维度取最大
        max_abs_result = max(max_abs_dim0, dim=dim[1], keepdim=True)
        max_abs_value = max_abs_result.values if hasattr(max_abs_result, 'values') else max_abs_result
        
        # 如果所有元素都接近零，返回0
        epsilon = tensor(arrlib.finfo(float).eps, device=dev, requires_grad=False)
        all_zero_mask = max_abs_value < epsilon
        
        # 创建与结果形状匹配的零张量
        if all_zero_mask.all():
            # 确定结果形状
            result_shape = list(A.shape)
            for d in sorted(dim, reverse=True):
                if keepdim:
                    result_shape[d] = 1
                else:
                    result_shape.pop(d)
            return zeros(tuple(result_shape), device=dev, requires_grad=A.requires_grad)
    
    if p == 0:
        raise ValueError("Multi-axis norm does not support p=0")
    elif p == 1:
        # 多轴L1范数：对指定维度内的元素取绝对值后求和
        abs_A = abs(A)
        return sum(abs_A, dim=dim, keepdim=keepdim)
    elif p == 2:
        return _compute_max_singular_value_norm(A, dim=dim, keepdim=keepdim)
    elif p == -2:  # 修复：为-2范数添加特殊处理
        # 对于-2范数，在_compute_min_singular_value_norm函数中已经处理了全零情况
        return _compute_min_singular_value_norm(A, dim=dim, keepdim=keepdim)
    elif p is None:
        # 使用Frobenius范数计算矩阵范数
        abs_A = abs(A)
        squared_A = abs_A * abs_A
        sum_squared = sum(squared_A, dim=dim, keepdim=keepdim)  # 沿指定维度求和
        result = sqrt(sum_squared)  # 开平方根
        return result        
    elif isinstance(p, (int, float)) and p > 0:
        # 通用p-范数
        abs_A = abs(A)
        float_p = A.dtype.type(p)
        value = abs_A ** float_p
        return sum(value, dim=dim, keepdim=keepdim) ** A.dtype.type(1.0 / p)
    elif p == float('inf'):
        # 多轴无穷范数：最大值
        abs_A = abs(A)
        # 对第一个维度应用max
        max_result = max(abs_A, dim=dim[0], keepdim=True)
        # 对第二个维度应用max
        max_result = max(max_result.values if hasattr(max_result, 'values') else max_result, 
                         dim=dim[1], keepdim=keepdim)
        return max_result.values if hasattr(max_result, 'values') else max_result
    elif p == float('-inf'):
        # 多轴负无穷范数：最小值 - 分别处理每个维度
        abs_A = abs(A)
        # 对第一个维度应用min
        min_result = min(abs_A, dim=dim[0], keepdim=True)
        # 对第二个维度应用min
        min_result = min(min_result.values if hasattr(min_result, 'values') else min_result, 
                         dim=dim[1], keepdim=keepdim)
        return min_result.values if hasattr(min_result, 'values') else min_result
    elif p == -1:
        # 多轴-1范数：(sum(|x_ij|^(-1)))^(-1)
        abs_A = abs(A)
        # 避免除以零
        epsilon = tensor(arrlib.finfo(float).eps, device=dev, requires_grad=False)
        safe_abs_A = where(abs_A > epsilon, abs_A, tensor(float('inf'), device=dev, requires_grad=False))
        # 计算每个元素的-1次方
        value = 1. / safe_abs_A  # p=-1
        # 对两个维度求和
        sum_value = sum(value, dim=dim, keepdim=keepdim)
        # 取-1次方根
        return 1. / sum_value  # 1/p=-1
    else:
        raise ValueError(f"Multi-axis norm does not support p value: {p}")

def vector_norm(x, p=None, dim=None, keepdim=False, out=None, dtype=None):
    """计算向量的向量范数
    
    专门用于计算向量范数的函数，接口与PyTorch的torch.linalg.vector_norm一致
    
    参数:
        x: 输入张量
        p: 范数类型，支持None(默认2范数), 0, 1, 2, -1, -2, inf, -inf
        dim: 计算范数的维度，可以是整数、元组或None
        keepdim: 是否保持维度
        out: 输出张量
        dtype: 输出数据类型
    
    返回:
        范数计算结果
    """
    # 类型检查：只有浮点型或复数型张量才能用于范数计算，与PyTorch行为一致
    if not isinstance(x, TN) or x.dtype.kind not in ['f', 'c']:
        raise RuntimeError(f"linalg.vector_norm: Expected a floating point or complex tensor as input. Got {x.dtype.name if isinstance(x, TN) else type(x).__name__}")
    
    # 验证p参数，vector_norm不支持'fro'和'nuc'范数
    if p in ['fro', 'nuc']:
        raise ValueError(f"vector_norm does not support norm type: p={p}")
    
    # 直接调用通用的norm函数处理
    return norm(x, ord=p, dim=dim, keepdim=keepdim, out=out, dtype=dtype)


def matrix_norm(A, p=None, dim=None, keepdim=False, out=None, dtype=None):
    """计算矩阵的矩阵范数
    
    专门用于计算矩阵范数的函数，接口与PyTorch的torch.linalg.matrix_norm一致
    
    参数:
        A: 输入张量
        p: 范数类型，支持None(默认Frobenius范数), 1, 2, -1, -2, inf, -inf, 'fro', 'nuc'
        dim: 计算范数的维度，必须是长度为2的元组或None
        keepdim: 是否保持维度
        out: 输出张量
        dtype: 输出数据类型
    
    返回:
        范数计算结果
    """
    # 类型检查：只有浮点型或复数型张量才能用于范数计算，与PyTorch行为一致
    if not isinstance(A, TN) or A.dtype.kind not in ['f', 'c']:
        raise RuntimeError(f"linalg.matrix_norm: Expected a floating point or complex tensor as input. Got {A.dtype.name if isinstance(A, TN) else type(A).__name__}")
    
    # 验证p参数，matrix_norm不支持0范数
    if p == 0:
        raise ValueError(f"matrix_norm does not support norm type: p={p}")
    
    # 如果dim是整数，转换为元组
    if isinstance(dim, int):
        raise ValueError(f"matrix_norm's dim must be a tuple of length 2, got {type(dim).__name__}")
    elif dim is not None and (not isinstance(dim, tuple) or len(dim) != 2):
        raise ValueError(f"matrix_norm's dim must be a tuple of length 2, got {dim}")
    
    # 直接调用通用的norm函数处理
    return norm(A, ord=p, dim=dim, keepdim=keepdim, out=out, dtype=dtype)


# - slogdet ：计算方阵行列式的符号和对数绝对值
# - cond ：计算矩阵相对于矩阵范数的条件数
# - matrix_rank ：计算矩阵的数值秩

def _cond_matrix_norm(A: TN, p) -> TN:
    """按矩阵范数计算 ||A||_p，支持批量（在最后两维上归约）。

    仅覆盖 cond 用到的 p：'fro'、'nuc'、1、-1、inf、-inf；返回形状为 (*,)，
    与 torch.linalg.cond 的内部实现一致。
    """
    if p == 'fro':
        return sqrt((abs(A) ** 2).sum(dim=(-2, -1)))
    if p == 'nuc':
        return svdvals(A).sum(dim=-1)
    if p == 1:
        r = max(abs(A).sum(dim=-2), dim=-1, keepdim=False)
    elif p == -1:
        r = min(abs(A).sum(dim=-2), dim=-1, keepdim=False)
    elif p == float('inf'):
        r = max(abs(A).sum(dim=-1), dim=-1, keepdim=False)
    else:  # p == -inf
        r = min(abs(A).sum(dim=-1), dim=-1, keepdim=False)
    return r.values if hasattr(r, 'values') else r


def cond(A: TN, p=None, *, out=None) -> TN:
    """计算矩阵相对于矩阵范数的条件数。

    条件数衡量了线性系统`AX = B`相对于矩阵范数的数值稳定性。

    支持float、double、cfloat和cdouble数据类型的输入。
    也支持批量矩阵，如果A是批量矩阵，则输出具有相同的批量维度。

    :attr:`p`定义了要计算的矩阵范数。支持以下范数：

    =========    ==================================
    :attr:`p`    矩阵范数
    =========    ==================================
    None         2-范数（最大奇异值）
    'fro'        Frobenius范数
    'nuc'        核范数
    inf          max(sum(abs(x), dim=1))
    -inf         min(sum(abs(x), dim=1))
    1            max(sum(abs(x), dim=0))
    -1           min(sum(abs(x), dim=0))
    2            最大奇异值
    -2           最小奇异值
    =========    ==================================

    其中inf指的是float('inf')，NumPy的inf对象或任何等效对象。

    对于:attr:p为('fro', 'nuc', inf, -inf, 1, -1)之一时，此函数使用
    `riemann.linalg.norm`和`riemann.linalg.inv`。
    因此，在这种情况下，矩阵（或批量中的每个矩阵）:attr:A必须是方阵且可逆。

    对于:attr:p为`(2, -2)`时，此函数可以根据奇异值计算条件数。
    在这些情况下，它使用:riemann.linalg.svdvals计算。对于这些范数，矩阵
    （或批量中的每个矩阵）:attr:A可以具有任何形状。

    参数:
        A (TN): 张量，形状为`(*, m, n)`，其中`*`是零个或多个批量维度
                对于:attr:`p`为`(2, -2)`，以及形状为`(*, n, n)`，其中每个矩阵
                对于:attr:`p`为`('fro', 'nuc', inf, -inf, 1, -1)`时必须可逆。
        p (int, inf, -inf, 'fro', 'nuc', optional):
            用于计算的矩阵范数类型（见上文）。默认值: `None`

    关键字参数:
        out (TN, optional): 输出张量。如果为`None`则忽略。默认值: `None`。

    返回:
        一个实值张量，即使:attr:`A`是复数。

    异常:
        RuntimeError:
            如果:attr:`p`是`('fro', 'nuc', inf, -inf, 1, -1)`之一
            且:attr:`A`矩阵或批量:attr:`A`中的任何矩阵不是方阵
            或不可逆。
        
    注意:
        p=2/-2 直接由奇异值计算（σ_max/σ_min 或 σ_min/σ_max）：奇异矩阵在 p=2 时
        返回 inf、p=-2 时返回 0（零矩阵为 nan，与 torch 一致）。
        其他 p 按 ||A||_p·||A⁻¹||_p 计算，批量时逐批判断：奇异批次返回 inf，
        近奇异但可逆的矩阵返回有限大值（与 torch 一致）。
    """
    # 输入验证
    if not isinstance(A, TN):
        raise TypeError(f"Input must be TN type, got {type(A)}")
    
    # 类型检查：只有浮点型或复数型张量才能用于条件数计算
    if A.dtype.kind not in ['f', 'c']:
        raise TypeError(f"Expected a floating point or complex tensor as input. Got {A.dtype.name}")
    
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 处理默认参数
    if p is None:
        p = 2
    
    # 检查p是否是支持的值
    supported_p = [2, -2, 'fro', 'nuc', np.inf, -np.inf, 1, -1]
    if p not in supported_p:
        raise ValueError(f"p must be one of {supported_p}, got {p}")
    
    # 对于p=2或p=-2，使用奇异值计算，不需要矩阵是方阵
    if p == 2 or p == -2:
        # 获取奇异值
        S = svdvals(A)
        
        # 最大奇异值
        max_S = max(S, dim=-1, keepdim=False)
        max_S = max_S.values if hasattr(max_S, 'values') else max_S
        # 最小奇异值
        min_S = min(S, dim=-1, keepdim=False)
        min_S = min_S.values if hasattr(min_S, 'values') else min_S
        
        # 定义一个小的阈值，用于判断奇异值是否接近0（考虑数值计算误差）
        eps = arrlib.finfo(float).eps
        
        # 对于p=2，条件数是最大奇异值除以最小奇异值
        if p == 2:
            # 检查矩阵是否奇异（最小奇异值接近0）
            cond_value = max_S / min_S
        else:  # p == -2
            # 对于p=-2，条件数是最小奇异值除以最大奇异值
            cond_value = min_S / max_S
        
        # 确保结果是实数
        if A.dtype.kind == 'c':
            cond_value = cond_value.abs()
    else:
        # 对于其他p值，矩阵必须是方阵
        # 检查是否是方阵
        if A.ndim < 2:
            raise ValueError(f"Input matrix must be at least 2-dimensional, got dimension {A.ndim}")
        
        # 对于非2/-2的p值，要求矩阵是方阵
        if A.shape[-1] != A.shape[-2]:
            raise RuntimeError(f"Input must be a square matrix for p={p}, got shape {A.shape}")
        
        # 条件数 = ||A||_p · ||A⁻¹||_p；批量时在最后两维上计算范数
        norm_A = _cond_matrix_norm(A, p)
        try:
            inv_A = inv(A)
            norm_inv_A = _cond_matrix_norm(inv_A, p)
            cond_value = norm_A * norm_inv_A
        except RuntimeError:
            # 批量中存在奇异矩阵：逐批求逆，奇异批次保持 nan，
            # 最后统一替换为 inf（与 torch 一致）
            arr = A._array
            inv_data = arrlib.full(arr.shape, arrlib.nan, dtype=arr.dtype)
            for idx in np.ndindex(*arr.shape[:-2]):
                try:
                    inv_data[idx] = arrlib.linalg.inv(arr[idx])
                except arrlib.linalg.LinAlgError:
                    pass
            inv_A = as_tensor(inv_data, device=dev)
            norm_inv_A = _cond_matrix_norm(inv_A, p)
            cond_value = norm_A * norm_inv_A

        # 奇异矩阵的条件数为无穷大（nan/inf 统一为 inf）
        inf_value = full_like(cond_value, float('inf'), device=dev)
        cond_value = where(isinf(cond_value) | isnan(cond_value),
                           inf_value, cond_value)
        
        # 确保结果是实数
        if A.dtype.kind == 'c':
            cond_value = cond_value.abs()
    
    # 处理out参数
    # torch 对 cond 的复合实现允许 out= 与梯度输入共存（CopyBackwards）
    return _apply_out(out, cond_value, (A,), "cond", allow_grad=True)

def svdvals(A: TN) -> TN:
    """返回矩阵的奇异值。
    
    该函数计算矩阵A的奇异值，与torch.linalg.svdvals保持一致。
    
    参数:
        A (TN): 输入张量，形状为(*, m, n)
    
    返回:
        TN: 奇异值，形状为(*, k)，其中k = min(m, n)
    """
    # 输入验证
    if not isinstance(A, TN):
        raise TypeError(f"Input must be TN type, got {type(A)}")
    
    # 使用svd函数获取奇异值
    _, S, _ = svd(A, full_matrices=False)
    
    return S

# - det ：计算方阵的行列式
@api_registry.register
def det(A:TN):
    """计算方阵的行列式。
    
    该函数计算方阵A的行列式，与torch.linalg.det保持一致。
    矩阵必须是方阵。
    
    参数:
        A (TN): 输入张量，必须是方阵
    
    返回:
        TN: 计算得到的行列式值
    
    异常:
        TypeError: 当输入不是TN类型时
        ValueError: 当输入不是方阵时
    """
    # 输入验证
    if not isinstance(A, TN):
        raise TypeError(f"Input must be TN type, got {type(A)}")
    
    # 检查是否是方阵
    if A.ndim < 2:
        raise ValueError(f"Input matrix must be at least 2-dimensional, got dimension {A.ndim}")
    
    if A.shape[-1] != A.shape[-2]:
        raise ValueError(f"Input must be a square matrix, got shape {A.shape}")
    
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 计算行列式
    detvalue = arrlib.linalg.det(A._array)
    
    ret = as_tensor(detvalue, device=dev, requires_grad=(is_grad_enabled() and A.requires_grad))
    
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (A,)
        ret._grad_rule = _det_grad
        ret._jvp_rule = _det_jvp
    
    return ret

def _det_jvp(frame, result_tensor:TN):
    """行列式的直接前向规则：d(det A) = det(A) · tr(A⁻¹ dA)。"""
    A = result_tensor.fromvars[0]
    tangent = frame.tangent(A)
    if tangent is None:
        return None
    
    # tr(A⁻¹ dA) 对批量矩阵逐矩阵计算
    prod = inv(A) @ tangent
    tr = prod.diagonal(dim1=-2, dim2=-1).sum(-1)
    return result_tensor * tr

def _det_grad(result_tensor:TN):
    """计算行列式的反向传播梯度：∂ℓ/∂A = g · conj(det) · A⁻ᴴ。"""
    
    A = result_tensor.fromvars[0]
    grad_value = result_tensor._grad_value

    # det 与上游梯度形状为 (*batch,)，都扩展成 (..., 1, 1) 才能与 (..., n, n) 广播
    det = result_tensor.unsqueeze(-1).unsqueeze(-1).conj()
    g = grad_value.unsqueeze(-1).unsqueeze(-1)
    try:
        A_inv_H = inv(A).mH
    except RuntimeError:
        # 奇异矩阵不可求逆：torch 此时梯度为 0（det=0），用伪逆保持有限值
        A_inv_H = pinv(A).mH

    return (g * det * A_inv_H,)

@api_registry.register
def inv(A:TN):
    """计算方阵的逆矩阵。
    
    该函数计算方阵A的逆矩阵，与torch.linalg.inv保持一致。
    矩阵必须是方阵且非奇异（行列式不为零）。
    
    参数:
        A (TN): 输入张量，必须是方阵
    
    返回:
        TN: 计算得到的逆矩阵
    
    异常:
        TypeError: 当输入不是TN类型时
        ValueError: 当输入不是方阵时
        RuntimeError: 当矩阵不可逆时
    """
    # 输入验证
    if not isinstance(A, TN):
        raise TypeError(f"Input must be TN type, got {type(A)}")
    
    # 检查是否是方阵
    if A.ndim < 2:
        raise ValueError(f"Input matrix must be at least 2-dimensional, got dimension {A.ndim}")
    
    if A.shape[-1] != A.shape[-2]:
        raise ValueError(f"Input must be a square matrix, got shape {A.shape}")
    
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 计算逆矩阵并处理异常
    try:
        invarr = arrlib.linalg.inv(A._array)
        
    except arrlib.linalg.LinAlgError as e:
        raise RuntimeError(f"linalg.inv: Matrix is not invertible: {str(e)}")
    
    ret = as_tensor(invarr, device=dev, requires_grad=(is_grad_enabled() and A.requires_grad))
        
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (A,)
        ret._grad_rule = _inv_grad
        ret._jvp_rule = _inv_jvp
    
    return ret

def _inv_jvp(frame, result_tensor:TN):
    """矩阵求逆的直接前向规则：d(A⁻¹) = -A⁻¹ (dA) A⁻¹。"""
    A = result_tensor.fromvars[0]
    tangent = frame.tangent(A)
    if tangent is None:
        return None
    
    y = result_tensor
    return -(y @ tangent @ y)

def _inv_grad(result_tensor:TN):
    """计算矩阵求逆的反向传播梯度。"""
    
    inv_trans = result_tensor.mH    
    grad = - inv_trans @ result_tensor._grad_value @ inv_trans
    
    return (grad,)

def skew(A:TN):
    """计算方阵的反对称部分。
    
    反对称部分的定义为：(M - M^T) / 2，其中M^T是矩阵M的转置。
    
    参数:
        A (TN): 输入张量，必须是方阵
    
    返回:
        TN: 计算得到的反对称矩阵
    
    异常:
        TypeError: 当输入不是TN类型时
        ValueError: 当输入不是方阵时
    """
    # 输入验证
    if not isinstance(A, TN):
        raise TypeError(f"Input must be TN type, got {type(A)}")
    
    # 检查是否是方阵
    if A.ndim < 2:
        raise ValueError(f"Input matrix must be at least 2-dimensional, got dimension {A.ndim}")
    
    if A.shape[-1] != A.shape[-2]:
        raise ValueError(f"Input must be a square matrix, got shape {A.shape}")
    
    # 计算反对称部分：(A - A^T) / 2
    A_T = A.mT  # 获取转置
    result = (A - A_T) * 0.5
    
    return result


# 替换整个svd函数及其梯度计算函数
def svd(A, full_matrices=True, driver=None, out=None):
    """计算矩阵的奇异值分解(SVD)。
    
    该函数计算矩阵A的奇异值分解，与torch.linalg.svd保持一致。

    注意：奇异向量的符号/相位不唯一（u_k→u_k·e^{iφ}, v_k→v_k·e^{−iφ} 不改变
    U·diag(S)·Vᴴ），numpy 与 torch 可能选择不同规范；比较因子或梯度时需按列
    对齐符号/相位（本模块的 JVP 采用"平行移动"规范，与 torch.func.jvp 一致）。
    
    参数:
        A (TN): 输入张量，形状为(*, m, n)，其中*表示任意数量的批处理维度
        full_matrices (bool, optional): 控制是否计算完整或精简的SVD，默认为True
        driver (str, optional): 仅 CUDA 后端相关的占位参数，当前忽略
        out (tuple, optional): 输出元组的三个张量，默认为None
        
    返回:
        一个包含(U, S, Vh)的元组，其中:
        - U: 左奇异向量矩阵，形状为(*, m, m)（如果full_matrices=True）或(*, m, min(m,n))（如果full_matrices=False）
        - S: 奇异值向量（降序），形状为(*, min(m,n))
        - Vh: 右奇异向量的共轭转置矩阵，形状为(*, n, n)（如果full_matrices=True）或(*, min(m,n), n)（如果full_matrices=False）
    """
    # 输入验证 
    if not isinstance(A, TN): 
        raise TypeError(f"Input must be TN type, got {type(A)}") 
    
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 验证输入维度至少为2 
    if A.ndim < 2: 
        raise ValueError(f"Input matrix must be at least 2-dimensional, got dimension {A.ndim}") 
    
    # driver 参数未实现（后端统一走 arrlib.linalg.svd）
    if driver is not None: 
        print("Warning: driver parameter is ignored in the current implementation") 
    
    # 使用底层数组库（numpy/cupy）的 SVD，正确传递 full_matrices 参数 
    try: 
        U_data, S_data, Vh_data = arrlib.linalg.svd(A._array, full_matrices=full_matrices) 
    except arrlib.linalg.LinAlgError as e: 
        raise RuntimeError(f"SVD computation failed: {str(e)}")
    
    # 创建结果张量
    requires_grad = is_grad_enabled() and A.requires_grad
    U = as_tensor(U_data, device=dev, requires_grad=requires_grad)
    S = as_tensor(S_data, device=dev, requires_grad=requires_grad)
    Vh = as_tensor(Vh_data, device=dev, requires_grad=requires_grad)
    
    # 如果需要梯度，设置fromvars和梯度规则，并保存中间计算结果到parms中
    if requires_grad or forward_ad_trace_active():
        U.fromvars = (A,)
        U._grad_rule = _svd_u_grad
        U.parms = ((U, S, Vh, full_matrices),)  # 保存full_matrices参数供梯度计算使用
        
        S.fromvars = (A,)
        S._grad_rule = _svd_s_grad
        S.parms = ((U, S, Vh, full_matrices),)  # 保存full_matrices参数供梯度计算使用
        S._jvp_rule = _svd_s_jvp
        
        Vh.fromvars = (A,)
        Vh._grad_rule = _svd_vh_grad
        Vh.parms = ((U, S, Vh, full_matrices),)  # 保存full_matrices参数供梯度计算使用
        
        # SVD 前向规则统一采用"平行移动"相位规范（与 torch.func.jvp 一致）：
        # 复数时该规范与后端 LAPACK 因子的数值相位演化不同，有限差分对比
        # 不适用；以 torch 为对照基准。
        U._jvp_rule = _svd_u_jvp
        Vh._jvp_rule = _svd_vh_jvp
    
    # 处理out参数
    return _apply_out_tuple(out, (U, S, Vh), (A,), "svd")


def _svd_thin_parts(frame, result_tensor: TN):
    """
    SVD 前向规则共用的精简分解量。

    返回 (U_r, S, Vh_r, dP, tangent, m, n, r, A)；无输入 tangent 时返回 None。
    其中 U_r/Vh_r 是裁剪到 r=min(m,n) 的精简因子，dP = U_rᴴ (dA) V_r。
    """
    U, S, Vh, full_matrices = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    tangent = frame.tangent(A)
    if tangent is None:
        return None
    m, n = A.shape[-2], A.shape[-1]
    r = builtins.min(m, n)
    U_r, Vh_r = U, Vh
    if full_matrices:
        if m > r:
            U_r = U[..., :, :r]
        if n > r:
            Vh_r = Vh[..., :r, :]
    dP = U_r.mH @ tangent @ Vh_r.mH
    return U_r, S, Vh_r, dP, tangent, m, n, r, A


def _svd_cauchy_matrix(S, A, r):
    """F_ij = 1/(s_i² − s_j²)（i≠j），对角线为 0。"""
    S2 = S * S
    denominator = S2.unsqueeze(-2) - S2.unsqueeze(-1)  # [i,j] = s_i² - s_j²
    eye_mask = eye(r, dtype=bool_, device=A.device)
    return where(eye_mask, 0.0, 1.0 / where(eye_mask, 1.0, denominator))


def _svd_s_reciprocal(S):
    """奇异值倒数：接近 0 的位置置 0，避免 JVP 中除零（与反向规则一致）。"""
    eps = 1e-12
    mask = S > eps
    return where(mask, 1.0 / where(mask, S, 1.0), zeros_like(S))


def _svd_phase_matrix(dP, S, A):
    """复数 SVD 的相位修正项 diag(i·Im(dP_ii)/(2 s_i))，实数为零矩阵。"""
    if A.dtype.kind != 'c':
        return None
    diag_imag = dP.diagonal(dim1=-2, dim2=-1).imag
    return batch_diag(diag_imag * (0.5 / S)) * (1j)


def _pad_last_dims(value: TN, target_shape, device):
    """在最后两维按需补零到 target_shape（用于 full_matrices/complete 等完整因子布局）。"""
    if tuple(value.shape) == tuple(target_shape):
        return value
    row_gap = target_shape[-2] - value.shape[-2]
    col_gap = target_shape[-1] - value.shape[-1]
    if row_gap > 0 and col_gap > 0:
        raise RuntimeError("分解算子前向规则：不支持同时补齐行和列的完整因子布局")
    if col_gap > 0:
        pad_shape = tuple(value.shape[:-1]) + (col_gap,)
        return concatenate((value, zeros(pad_shape, dtype=value.dtype, device=device)), dim=-1)
    pad_shape = tuple(value.shape[:-2]) + (row_gap, value.shape[-1])
    return concatenate((value, zeros(pad_shape, dtype=value.dtype, device=device)), dim=-2)


def _svd_s_jvp(frame, result_tensor: TN):
    """奇异值的直接前向规则：dS = Re diag(Uᴴ dA V)。"""
    parts = _svd_thin_parts(frame, result_tensor)
    if parts is None:
        return None
    U_r, S, Vh_r, dP, tangent, m, n, r, A = parts
    return dP.diagonal(dim1=-2, dim2=-1).real


def _svd_u_jvp(frame, result_tensor: TN):
    """U 的直接前向规则（精简分解；full_matrices 时多出的列补零）。

    记 dP = U_rᴴ·dA·V_r，F_ij = 1/(s_i² − s_j²)（i≠j，对角为 0）：
        Ω    = F ∘ (dP·diag(S) + diag(S)·dPᴴ) + diag(i·Im(dP_ii)/(2s_i))（复数项）
        perp = (dA·V_r) ⊘ S
        dU   = U_r·Ω + perp − U_r·(U_rᴴ·perp)
    """
    parts = _svd_thin_parts(frame, result_tensor)
    if parts is None:
        return None
    U_r, S, Vh_r, dP, tangent, m, n, r, A = parts
    V_r = Vh_r.mH
    S_diag = batch_diag(S)
    F = _svd_cauchy_matrix(S, A, r)
    Omega = F * (dP @ S_diag + S_diag @ dP.mH)
    phase = _svd_phase_matrix(dP, S, A)
    if phase is not None:
        Omega = Omega + phase.type(Omega.dtype)
    perp = (tangent @ V_r) * _svd_s_reciprocal(S).unsqueeze(-2)
    dU = U_r @ Omega + perp - U_r @ (U_r.mH @ perp)
    return _pad_last_dims(
        dU, result_tensor.shape, result_tensor.device)


def _svd_vh_jvp(frame, result_tensor: TN):
    """Vh 的直接前向规则（精简分解；full_matrices 时多出的行补零）。

    记 dP = U_rᴴ·dA·V_r，F_ij = 1/(s_i² − s_j²)（i≠j，对角为 0）：
        Γ    = F ∘ (dPᴴ·diag(S) + diag(S)·dP) − diag(i·Im(dP_ii)/(2s_i))（复数项）
        perp = (dAᴴ·U_r) ⊘ S
        dV   = V_r·Γ + perp − V_r·(V_rᴴ·perp)，返回 dVᴴ
    """
    parts = _svd_thin_parts(frame, result_tensor)
    if parts is None:
        return None
    U_r, S, Vh_r, dP, tangent, m, n, r, A = parts
    V_r = Vh_r.mH
    S_diag = batch_diag(S)
    F = _svd_cauchy_matrix(S, A, r)
    Gamma = F * (dP.mH @ S_diag + S_diag @ dP)
    phase = _svd_phase_matrix(dP, S, A)
    if phase is not None:
        Gamma = Gamma - phase.type(Gamma.dtype)
    perp = (tangent.mH @ U_r) * _svd_s_reciprocal(S).unsqueeze(-2)
    dV = V_r @ Gamma + perp - V_r @ (V_r.mH @ perp)
    return _pad_last_dims(
        dV.mH, result_tensor.shape, result_tensor.device)

# U的梯度计算函数 - 支持full_matrices参数
def _svd_u_grad(result_tensor: TN):
    """计算 SVD 中 U 的反向梯度。G = ∂ℓ/∂U，精简因子为 U_r、Vh_r、S（r=min(m,n)）。

    记 F = Gᴴ·U_r（m>r 时 G 截断到前 r 列），D_ij = S_i² − S_j²（对角置 1 再保护），
        Ψ     = (F − Fᴴ) ⊘ D
        term1 = U_r·Ψ·diag(S)·Vh_r
        term2 = (I − U_r·U_rᴴ)·G·diag(1/S)·Vh_r     仅 m > n 时存在
        ∂ℓ/∂A = term1 + term2                       （n > r 时右侧补零）
    """
    # 从parms中获取保存的SVD张量结果
    U, S, Vh, full_matrices = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    
    # 获取上游传来的梯度 dL/dU
    G = result_tensor._grad_value
    
    # 获取矩阵维度
    m, n = A.shape[-2], A.shape[-1]
    r = builtins.min(m, n)  # 矩阵的最大可能秩，实际秩≤r
    # 数值稳定性处理时将接近0数值换为epsilon
    epsilon = 1e-12

    # 处理精简SVD情况：裁剪U, Vh到有效秩r
    if full_matrices:
        if m > r:
            U = U[..., :, :r]  # 形状 (m, r)
            G = G[..., :, :r]  # 形状 (m, r)
        if n > r:
            Vh = Vh[..., :r, :] # 形状 (r, n)

    # 计算奇异值的倒数，小于阈值的奇异值被设置为0
    # 为了避免除零错误，先创建一个掩码
    mask = S > epsilon
    # 只对非零奇异值计算倒数，0奇异值位置保持为0
    S_reciprocal = where(mask, 1.0 / where(mask, S, 1.0), 0.0)

    # 创建奇异值S的对角矩阵及其逆矩阵(非0奇异值取倒数，0奇异值不变，实际为伪逆矩阵)
    S_diag = batch_diag(S)
    S_inv_diag = batch_diag(S_reciprocal)
        
    # 使用矩阵广播直接计算分母矩阵 (S_i² - S_j²)
    S_squared = S ** 2.0
    S_squared_col = S_squared.unsqueeze(-1)
    S_squared_row = S_squared.unsqueeze(-2)
    denominator = S_squared_col - S_squared_row

    # 数值稳定性处理，避免除零错误
    # 将denominator对角线置1.0
    # 当denominator为0时，使用epsilon而不是0作为替代值
    denominator = denominator + eye(r, dtype=A.dtype, device=A.device)
    safe_denominator = where(denominator.abs() < epsilon, 
                            where(denominator >= 0, epsilon, -epsilon), 
                            denominator).type(A.dtype)
    
    # F = Gᴴ·U（实数时退化为 Gᵀ·U）
    F = G.mH @ U
    FS = (F - F.mH )/safe_denominator
    term1 = U @ FS @ S_diag @ Vh  # 形状 (m, n)

    if m > n:
        I_m = eye(m, dtype=A.dtype, device=A.device)
        proj = I_m - U @ U.mH  # 形状 (m, m)
    
        # 计算第2项
        term2 = proj @ G @ S_inv_diag @ Vh  # 形状 (m, n)
        
        # 最终梯度为两项之和
        grad_A = term1 + term2  # 形状 (m, n)
    else:
        # 最终梯度为两项之和
        grad_A = term1  # 形状 (m, n)
    
    return (grad_A,)

# Vh的梯度计算函数 - 支持full_matrices参数
def _svd_vh_grad(result_tensor: TN):
    """计算 SVD 中 Vh 的反向梯度。H = ∂ℓ/∂Vh，精简因子为 U_r、Vh_r、S。

    记 V_r = Vh_rᴴ，F = H_r·V_r（n>r 时 H 截断到前 r 行），D_ij = S_i² − S_j²，
        Ψ     = (F − Fᴴ) ⊘ D
        term1 = U_r·diag(S)·Ψ·Vh_r
        term2 = U_r·diag(1/S)·H_r·(I − V_r·Vh_r)     仅 m < n 时存在
        ∂ℓ/∂A = term1 + term2                       （m > r 时底部补零）
    """
    U, S, Vh, full_matrices = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    
    # 获取上游传来的梯度 dL/dVh
    H = result_tensor._grad_value  # 形状 (n, n)
    
    # 获取矩阵维度
    m, n = A.shape[-2], A.shape[-1]
    r = builtins.min(m, n)
    # 数值稳定性处理时将接近0数值换为epsilon
    epsilon = 1e-12
    
    # 处理精简SVD情况
    if full_matrices:
        if m > r:
            U = U[..., :, :r]  # 形状 (m, r)
        if n > r:
            Vh = Vh[..., :r, :] # 形状 (r, n)
            H = H[..., :r, :] # 形状 (r, n)

    # 计算奇异值的倒数，小于阈值的奇异值被设置为0
    # 为了避免除零错误，先创建一个掩码
    mask = S > epsilon
    # 只对非零奇异值计算倒数，0奇异值位置保持为0
    S_reciprocal = where(mask, 1.0 / where(mask, S, 1.0), 0.0)

    # 创建奇异值S的对角矩阵及其逆矩阵(非0奇异值取倒数，0奇异值不变，实际为伪逆矩阵)
    S_diag = batch_diag(S)
    S_inv_diag = batch_diag(S_reciprocal)
        
    # 计算分母矩阵 K
    S_squared = S ** 2.0
    S_squared_col = S_squared.unsqueeze(-1)
    S_squared_row = S_squared.unsqueeze(-2)
    denominator = S_squared_col - S_squared_row
    
    # 数值稳定性处理，避免除零错误
    # 将denominator对角线置1.0
    # 当denominator为0时，使用epsilon而不是0作为替代值
    denominator = denominator + eye(r, dtype=A.dtype, device=A.device)
    safe_denominator = where(denominator.abs() < epsilon, 
                            where(denominator >= 0, epsilon, -epsilon), 
                            denominator).type(A.dtype)
    
    # 计算反对称部分 - 修正复数矩阵的梯度计算
    V = Vh.mH  # 形状 (n, r)
    F = H @ V  # 形状 (r, n) @ (n, r) = (r, r)
    FS = (F - F.mH) / safe_denominator  # 形状 (r, r)

    # 调整term1的计算顺序以匹配PyTorch的实现
    term1 = U @ S_diag @ FS @ Vh  # 形状 (m, n)

    if m < n:
        I_n = eye(n, dtype=A.dtype, device=A.device)
        # 对于复数矩阵，投影矩阵计算需要考虑共轭
        proj = I_n - V @ Vh  # 形状 (n, n)
        
        # 调整term2的计算以正确处理复数矩阵
        term2 = U @ S_inv_diag @ H @ proj  # 形状 (m, n)
    
        # 最终梯度
        grad_A = term1 + term2
    else:
        grad_A = term1
    
    return (grad_A,)

# S的梯度计算函数 - 支持full_matrices参数
def _svd_s_grad(result_tensor: TN):
    """SVD分解中S的反向梯度传播函数 - 支持full_matrices参数"""
    # 从result_tensor中获取所需参数
    U, S, Vh, full_matrices = result_tensor.parms[0]
    A = result_tensor.fromvars[0]  # 原始输入张量
    grad_S = result_tensor._grad_value
    
    # 1. 首先检查并获取正确的维度信息
    orig_shape = A.shape
    
    # 2. 创建正确大小的对角矩阵
    # 确定对角矩阵的大小 - 它应该是min(orig_shape[-2], orig_shape[-1])
    m, n = A.shape[-2], A.shape[-1]
    r = builtins.min(m, n)
    
    # 处理精简SVD情况
    if full_matrices:
        if m > r:
            U = U[..., :, :r]  # 形状 (..., m, r)
        if n > r:
            Vh = Vh[..., :r, :]  # 形状 (..., r, n)

    # 3. 创建对角矩阵
    S_grad_diag = batch_diag(grad_S)
    
    # 4. 计算梯度
    grad_A = U @ S_grad_diag @ Vh
    
    return (grad_A,)

@api_registry.register
def pinv(A, atol=None, rtol=None, hermitian=False, out=None):
    """
    计算矩阵的Moore-Penrose伪逆。

    默认走 SVD：pinv(A) = V·diag(1/σ)·Uᴴ，其中被判定为零的奇异值取倒数 0；
    hermitian=True 时走 eigh：pinv(A) = V·diag(1/w)·Vᴴ。
    判定阈值为 atol + rtol·σ_max（hermitian 时 σ_max 为最大 |w|）。
    
    参数:
        A (TN): 输入张量，形状为(*, m, n)，其中*表示任意数量的批处理维度
        atol (float, optional): 绝对阈值，默认为 0
        rtol (float, optional): 相对阈值，默认为 max(m, n)·eps
        hermitian (bool, optional): 是否假设输入是厄米特矩阵或实对称矩阵，默认为False；True 时与 torch 一致走 eigh 路径
        
    返回:
        伪逆矩阵，形状为(*, n, m)
    """
    # 输入验证
    if not isinstance(A, TN):
        raise TypeError(f"Input must be TN type, got {type(A)}")
    
    # 验证输入维度至少为2
    if A.ndim < 2:
        raise ValueError(f"Input matrix must be at least 2-dimensional, got dimension {A.ndim}")
    
    arrlib = A._get_array_lib()

    # hermitian=True：与 torch 一致，按 Hermitian 特征分解（eigh）计算伪逆
    m, n = A.shape[-2], A.shape[-1]
    if hermitian:
        w, V = eigh(A)
        abs_w = w.abs()
        if rtol is None:
            rtol = builtins.max(m, n) * arrlib.finfo(abs_w.dtype).eps
        if atol is None:
            atol = 0.0
        threshold = atol + rtol * abs_w[..., -1:]  # eigh 升序，最大在末尾
        mask = abs_w > threshold
        inv_w = where(mask, 1.0 / where(mask, w, 1.0), 0.0)
        pinv_A = (V * inv_w.unsqueeze(-2)) @ V.mH
        return _apply_out(out, pinv_A, (A,), "pinv")

    # 使用SVD分解
    U, S, Vh = svd(A, full_matrices=False)

    # 与 torch 一致的阈值：atol + rtol * 最大奇异值
    if rtol is None:
        rtol = builtins.max(m, n) * arrlib.finfo(S.dtype).eps
    if atol is None:
        atol = 0.0
    threshold = atol + rtol * S[..., :1]
    mask = S > threshold
    S_reciprocal = where(mask, 1.0 / where(mask, S, 1.0), 0.0)
    
    # 确保S_reciprocal的数据类型与输入矩阵A一致，避免反向传播时的类型不匹配
    if A.dtype in (np.complex64, np.complex128):
        S_reciprocal = S_reciprocal.type(A.dtype)
    
    # 创建S的伪逆对角矩阵
    S_inv = batch_diag(S_reciprocal)
    
    # 计算伪逆：pinv(A) = V @ S_inv @ U^H
    pinv_A = Vh.mH @ S_inv @ U.mH
    
    # 处理out参数
    return _apply_out(out, pinv_A, (A,), "pinv")


def eig(A, *, out=None):
    """计算方阵的特征值和特征向量。
    
    该函数计算矩阵A的特征值分解
    
    参数:
        A (TN): 输入张量，形状为(*, n, n)，其中*表示任意数量的批处理维度
        out (tuple, optional): 输出元组的两个张量，默认为None
        
    返回:
        一个包含(w, V)的元组，其中:
        - w: 特征值，形状为(*, n)
        - V: 特征向量矩阵，形状为(*, n, n)，每一列是一个特征向量
        
    注意:
        - 输入必须是方阵
        - 特征值可能为复数，即使输入是实数矩阵
        - 特征向量矩阵V满足：A @ V = V @ diag(w)
        - 复特征向量存在相位任意性（v_k → v_k·e^{iφ}），实数时为符号任意性；
          依赖特征向量的损失需构造相位无关量（如 |V|），否则梯度无定义
          （torch 在此情形直接拒绝反向）
    """
    # 输入验证 
    if not isinstance(A, TN): 
        raise TypeError(f"Input must be TN type, got {type(A)}") 
    
    # 验证输入维度至少为2 
    if A.ndim < 2: 
        raise ValueError(f"Input matrix must be at least 2-dimensional, got dimension {A.ndim}") 
    
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 验证输入是方阵
    m, n = A.shape[-2], A.shape[-1]
    if m != n:
        raise ValueError(f"Input matrix must be square, got shape {A.shape}")
    
    # 使用numpy.linalg.eig计算特征值分解 - 支持批量计算
    try: 
        # numpy.linalg.eig 原生支持批处理维度
        w_data, V_data = arrlib.linalg.eig(A._array)
    except arrlib.linalg.LinAlgError as e: 
        raise RuntimeError(f"Eig computation failed: {str(e)}")
        
    # 创建结果张量
    requires_grad = is_grad_enabled() and A.requires_grad
    # data_type = get_default_complex()
    w = as_tensor(w_data, device=dev, requires_grad = requires_grad)
    V = as_tensor(V_data, device=dev, requires_grad = requires_grad)
        
    # 如果需要梯度，设置fromvars和梯度规则，并保存中间计算结果到parms中
    if requires_grad or forward_ad_trace_active():
        U = inv(V).mH # 计算左特征向量矩阵U

        w.fromvars = (A,)
        w._grad_rule = _eig_w_grad
        w.parms = ((w, V, U),)  # 保存特征值和特征向量供梯度计算使用
        w._jvp_rule = _eig_w_jvp
        
        V.fromvars = (A,)
        V._grad_rule = _eig_v_grad
        V.parms = ((w, V, U),)  # 保存特征值和特征向量供梯度计算使用
        V._jvp_rule = _eig_v_jvp
    
    # 处理out参数
    return _apply_out_tuple(out, (w, V), (A,), "eig")


def _eig_cauchy_matrix(w, device, n):
    """特征向量前向规则用到的 F_ij = 1/(w_j - w_i)（i≠j），对角线为 0。

    结果 dtype 与特征值一致，避免 complex64 输入下 eps 常量把 F 提升为
    complex128（进而使 tangent 与输出 dtype 不一致）。
    """
    eps = 1e-12
    eye_mask = eye(n, dtype=bool_, device=device)
    w_diff = w.unsqueeze(-2) - w.unsqueeze(-1)  # [i,j] = w_j - w_i
    w_diff = where(eye_mask, 1.0, w_diff)
    w_diff = where(w_diff.abs() < eps, where(w_diff >= 0.0, eps, -eps), w_diff)
    return where(eye_mask, 0.0, 1.0 / w_diff).type(w.dtype)


def _eig_w_jvp(frame, result_tensor: TN):
    """特征值的直接前向规则：dw = diag(Uᴴ dA V)，U = V⁻ᴴ。"""
    w, V, U = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    tangent = frame.tangent(A)
    if tangent is None:
        return None
    M = U.mH @ tangent.type(V.dtype) @ V
    return M.diagonal(dim1=-2, dim2=-1)


def _eig_v_jvp(frame, result_tensor: TN):
    """特征向量的直接前向规则。

    dV_off = V (F ∘ (Uᴴ dA V))，F_ij = 1/(w_j - w_i)，再按特征向量的单位
    2-范数归一化约定扣除径向分量：Re(v_jᴴ dv_j) = 0。与 torch.func.jvp 一致。
    """
    w, V, U = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    tangent = frame.tangent(A)
    if tangent is None:
        return None
    M = U.mH @ tangent.type(V.dtype) @ V
    F = _eig_cauchy_matrix(w, A.device, V.shape[-1])
    dV = V @ (F * M)
    radial = (V.mH @ dV).diagonal(dim1=-2, dim2=-1).real
    return dV - V * radial.unsqueeze(-2)


def _eig_w_grad(result_tensor: TN):
    """计算特征值的反向传播梯度 - 使用正确的解析公式"""
    w, V, U = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    
    # 获取上游传来的梯度 dL/dw
    G = result_tensor._grad_value
    
    # 使用特征值梯度解析公式：dL/dA = V^(-T) @ diag(G) @ V^T
    # 基于矩阵微分理论：如果 A = V @ diag(w) @ V^(-1)，那么
    # dL/dA = V^(-T) @ diag(dL/dw) @ V^T， U = V^(-T)
    
    # 创建对角矩阵 diag(G) - 使用Riemann张量操作
    G_diag = batch_diag(G)
    
    # 计算梯度：dL/dA = V^(-H) @ G_diag @ V^H - 使用Riemann张量计算
    grad_A = U @ G_diag @ V.mH

    # 实矩阵的梯度应为实数：上游 G 为复数时取实部，与 torch.linalg.eig 一致，
    # 避免反向累加阶段把 complex 梯度写回实数节点。
    if A.dtype.kind != 'c':
        grad_A = grad_A.real

    return (grad_A,)

def _eig_v_grad(result_tensor: TN):
    """特征向量 V 的反向规则：取 `_eig_v_jvp` 线性映射的伴随。

    JVP 为 dV = V(F∘M) − V·diag(Re diag(VᴴV(F∘M)))，其中 M = V⁻¹ dA V、
    F_ij = 1/(w_j − w_i)（i≠j）。记 B = Vᴴ·gV、b = Re diag(B)、P = VᴴV，
    则 M 空间的系数与最终梯度为
        C    = (B − P·diag(b)) ∘ conj(F)
        grad = V⁻ᴴ·C·Vᴴ
    其中 −P·diag(b) 是径向（单位 2-范数）投影的伴随项：非正规矩阵 P ≠ I 时
    不可省略；eigh 中 V 酉且 F 实反对称，该项自动为 0。
    """
    w, V, U = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    G = result_tensor._grad_value

    F = _eig_cauchy_matrix(w, A.device, A.shape[-1])
    B = V.mH @ G
    b = B.diagonal(dim1=-2, dim2=-1).real
    P = V.mH @ V
    C = (B - P @ batch_diag(b)) * F.conj()
    grad_A = U @ C @ V.mH

    # 实矩阵的梯度应为实数，避免反向累加阶段把 complex 梯度写回实数节点
    if A.dtype.kind != 'c':
        grad_A = grad_A.real

    return (grad_A,)

def lstsq(A, B, *, rcond=None, out=None):
    """
    求解线性最小二乘问题：min_X ||AX - B||₂²
    
    参数:
        A (TN): 系数矩阵，形状为(*, m, n)，其中*表示任意数量的批处理维度
        B (TN): 观测值矩阵或向量，形状为 (*, m, k) 或 (*, m)；矩阵右端项的批量维可广播
        （批量向量要求批量维与 A 完全一致）
        rcond (float, optional): 相对条件数阈值，默认为 max(m, n)·eps；
            奇异值满足 σ <= rcond·σ_max 时视为零（与 torch 默认一致）
        out (tuple, optional): 输出元组，包含(X, residuals, rank, singular_values)
        
    返回:
        一个包含四个元素的元组 (X, residuals, rank, singular_values):
        - X: 最小二乘解，形状为 (*, n, k)；B 为 (*, m) 时形状为 (*, n)
        - residuals: 按列的残差平方和，形状 (*, k)（向量 B 为 (*, 1)）；
                     当 m <= n 或秩亏时返回空张量 (0,)
        - rank: 矩阵A的数值秩，形状为(*)
        - singular_values: 奇异值向量（降序），形状为(*, min(m, n))
    """
    # 输入验证
    if not isinstance(A, TN):
        raise TypeError(f"Input A must be TN type, got {type(A)}")
    if not isinstance(B, TN):
        raise TypeError(f"Input B must be TN type, got {type(B)}")
    if not _same_device(A, B):
        raise ValueError(f"Input A and B must have the same device, got {A.device} and {B.device}")
    
    arrlib = A._get_array_lib()
        
    # 验证输入维度至少为2
    if A.ndim < 2:
        raise ValueError(f"Input matrix A must be at least 2-dimensional, got dimension {A.ndim}")
    
    # 形状语义与 torch.linalg.lstsq 一致：
    #   (m,)        -> 单向量（A 必须无批量维）
    #   (*, m)      -> 批量向量（B.ndim = A.ndim - 1，批量维需完全一致）
    #   (*, m, k)   -> 矩阵右端项（B.ndim = A.ndim，批量维可广播）
    m, n = A.shape[-2], A.shape[-1]
    a_batch = tuple(A.shape[:-2])
    vec = False
    if B.ndim == 1:
        if a_batch:
            raise RuntimeError(
                "torch.linalg.lstsq: input.dim() must be greater or equal "
                "to other.dim()")
        if B.shape[0] != m:
            raise ValueError(f"Input B must have shape ({m},), got {B.shape}")
        Bm = B.unsqueeze(-1)
        vec = True
    elif B.ndim == A.ndim and B.shape[-2] == m:
        Bm = B
    elif B.ndim == A.ndim - 1 and B.shape[-1] == m:
        if tuple(B.shape[:-1]) != a_batch:
            raise RuntimeError(
                "torch.linalg.lstsq: input.size(-2) should match "
                "other.size(-2)")
        Bm = B.unsqueeze(-1)
        vec = True
    else:
        raise ValueError(
            f"Input B must have shape (*, {m}) or (*, {m}, k), got {B.shape}")

    # 批量维按 numpy 规则广播（仅矩阵右端项；向量批量维已要求完全一致）
    batch = _broadcast_batch_shape(a_batch, Bm.shape[:-2])
    if batch is None:
        raise ValueError(
            f"Batch shape of B {tuple(Bm.shape[:-2])} and A {a_batch} "
            "are not broadcastable")
    k = Bm.shape[-1]
    A_b = A if a_batch == batch else A.expand(*(batch + (m, n)))
    B_b = Bm if tuple(Bm.shape[:-2]) == batch else Bm.expand(*(batch + (m, k)))

    # 使用SVD分解
    U, S, Vh = svd(A_b, full_matrices=False)

    if rcond is None:
        rcond = builtins.max(m, n) * arrlib.finfo(S.dtype).eps
    threshold = rcond * S[..., :1]
    mask = S > threshold
    S_reciprocal = where(mask, 1.0 / where(mask, S, 1.0), 0.0)
    pinv_A = Vh.mH @ batch_diag(S_reciprocal) @ U.mH
    X = pinv_A @ B_b

    # 计算秩（非零奇异值的个数）
    rank = sum(mask, dim=-1)

    # 残差与 torch 一致：仅当 m > n 且所有批次满秩时返回按列的平方和，
    # 否则返回空张量 (0,)
    if m > n and bool(mask._array.all()):
        residual = B_b - A_b @ X
        residuals = (abs(residual) ** 2).sum(dim=-2)  # (*batch, k)，向量时为 (...,1)
    else:
        residuals = zeros((0,), dtype=S.dtype, device=A.device)

    if vec:
        X = X.squeeze(-1)

    # 处理out参数
    return _apply_out_tuple(out, (X, residuals, rank, S), (A, B), "lstsq")

def eigh(A, *, UPLO='L', out=None):
    """计算Hermitian（复数域对称）或实对称矩阵的特征值分解。
    
    该函数计算Hermitian矩阵的特征值分解，与torch.linalg.eigh保持一致。
    Hermitian矩阵满足 Aᴴ = A（复数域）或 Aᵀ = A（实数域）。
    
    参数:
        A (TN): 输入张量，形状为(*, n, n)，其中*表示任意数量的批处理维度
        UPLO (str, 可选): 指定使用矩阵的上三角('U')还是下三角('L')部分，默认为'L'
        out (tuple, 可选): 输出元组的两个张量，默认为None
        
    返回:
        一个包含(w, V)的元组，其中:
        - w: 特征值（实数），形状为(*, n)，按升序排列
        - V: 特征向量矩阵，形状为(*, n, n)，每一列是一个特征向量
        
    注意:
        - 输入必须是方阵
        - 特征值总是实数，即使输入是复数矩阵
        - 特征向量矩阵V满足：A @ V = V @ diag(w) 且 Vᴴ @ V = I
        - 特征值按升序排列
        - 特征向量仍有逐列符号/相位任意性，与 torch 相比可能整体差一个符号/相位；
          比较时需按列对齐（不影响依赖 |V| 的损失）
    """
    # 输入验证 
    if not isinstance(A, TN): 
        raise TypeError(f"Input must be TN type, got {type(A)}") 
    
    # 验证UPLO参数
    if UPLO not in ['L', 'U']:
        raise ValueError(f"UPLO must be 'L' or 'U', got {UPLO}")
    
    # 验证输入维度至少为2 
    if A.ndim < 2: 
        raise ValueError(f"Input matrix must be at least 2-dimensional, got dimension {A.ndim}") 
    
    # 验证输入是方阵
    m, n = A.shape[-2], A.shape[-1]
    if m != n:
        raise ValueError(f"Input matrix must be square, got shape {A.shape}")
    
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 使用numpy.linalg.eigh计算特征值分解 - 支持批量计算
    try: 
        # numpy.linalg.eig 原生支持批处理维度
        w_data, V_data = arrlib.linalg.eigh(A._array,UPLO)
    except arrlib.linalg.LinAlgError as e: 
        raise RuntimeError(f"Eigh computation failed: {str(e)}")
    
    # 创建结果张量
    requires_grad = is_grad_enabled() and A.requires_grad
    w = as_tensor(w_data, device=dev, requires_grad = requires_grad)
    V = as_tensor(V_data, device=dev, requires_grad=requires_grad)
    
    # 如果需要梯度，设置fromvars和梯度规则，并保存中间计算结果到parms中
    if requires_grad or forward_ad_trace_active():
        w.fromvars = (A,)
        w._grad_rule = _eigh_w_grad
        w.parms = ((w, V),)  # 保存特征值和特征向量供梯度计算使用
        w._jvp_rule = _eigh_w_jvp
        
        V.fromvars = (A,)
        V._grad_rule = _eigh_v_grad
        V.parms = ((w, V),)  # 保存特征值和特征向量供梯度计算使用
        V._jvp_rule = _eigh_v_jvp
    
    # 处理out参数
    return _apply_out_tuple(out, (w, V), (A,), "eigh")


def _eigh_w_jvp(frame, result_tensor: TN):
    """特征值的直接前向规则：dw = Re diag(Vᴴ dA V)。"""
    w, V = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    tangent = frame.tangent(A)
    if tangent is None:
        return None
    M = V.mH @ tangent @ V
    return M.diagonal(dim1=-2, dim2=-1).real


def _eigh_v_jvp(frame, result_tensor: TN):
    """特征向量的直接前向规则：dV = V (F ∘ (Vᴴ dA V))，F_ij = 1/(w_j - w_i)。"""
    w, V = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    tangent = frame.tangent(A)
    if tangent is None:
        return None
    M = V.mH @ tangent @ V
    F = _eig_cauchy_matrix(w, A.device, V.shape[-1])
    return V @ (F * M)

def _eigh_w_grad(result_tensor: TN):
    """计算特征值的反向传播梯度 - 使用正确的解析公式"""
    w, V = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    
    # 获取上游传来的梯度 dL/dw
    G = result_tensor._grad_value
    
    # 使用特征值梯度解析公式：dL/dA = V^(-T) @ diag(G) @ V^T
    # 基于矩阵微分理论：如果 A = V @ diag(w) @ V^(-1)，那么
    # dL/dA = V^(-T) @ diag(dL/dw) @ V^T
    
    # 计算 V^(-H) = (V^H)^(-1)
    # 对于对称矩阵或Hermitian矩阵的特征向量矩阵（单位化后），V^(-1) = V.mH
    # V_inv_H = inv(V).mH = V
    V_inv_H = V
    
    # 创建对角矩阵 diag(G) - 使用Riemann张量操作
    G_diag = batch_diag(G)
    
    # 计算梯度：dL/dA = V^(-H) @ G_diag @ V^H
    grad_A = V_inv_H @ G_diag @ V.mH
    
    return (grad_A,)

def _eigh_v_grad(result_tensor: TN):
    """改进的特征向量梯度计算"""
    w, V = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    G = result_tensor._grad_value
    
    n = A.shape[-1]
        
    # 向量化计算特征值差异矩阵
    w_col = w.unsqueeze(-1)  # (..., n, 1)
    w_row = w.unsqueeze(-2)  # (..., 1, n)  
    w_diff = w_row - w_col   # (..., n, n)
    
    # w_diff对角线置为1，非对角线接近0元素置为epsilon，避免除零错误
    epsilon = 1e-12
    eye_mask = eye(n, dtype=bool_, device=A.device)
    w_diff = where(eye_mask, 1.0, w_diff)
    w_diff_safe = where(w_diff.abs() < epsilon,
                        where(w_diff>=0.0,epsilon,-epsilon), 
                        w_diff)

    # 计算 F 矩阵
    Vh = V.mH
    Vh_G = Vh @ G  # (..., n, n)
    Vh_G_div_w_diff = Vh_G / w_diff_safe
    # 处理对角线元素：F_ii = 0
    F = where(eye_mask, 0.0, Vh_G_div_w_diff)

    # 计算最终梯度：V 为酉矩阵，inv(Vᴴ) = V，直接使用 V 省去一次求逆
    grad = V @ F @ Vh
    grad_A = (grad + grad.mH) / 2.0

    return (grad_A.type(A.dtype),)

# 三角求解的规模阈值：逐行代入的代价由 Python 层 O(n) 次小算子调用与行拼接
# 主导，实测 CPU 上（含批量）显式求逆在 n≥4 时都不慢于逐行代入，故默认 0 即
# 始终走求逆路径；保留该常量便于在特殊后端/精度下回退。unit_diagonal 模式
# 没有等价的简单求逆形式，始终走逐行代入。
_TRIANGULAR_SOLVE_ROW_LIMIT = 0


def solve_triangular(A, B, *, upper: bool = False, unit_diagonal: bool = False):
    """解批量三角方程组 A·X = B。

    默认用 ``inv(A) @ B``：求逆由 LAPACK 完成，避免 Python 层逐行循环的开销
    （此时不利用三角结构）；可通过模块常量 ``_TRIANGULAR_SOLVE_ROW_LIMIT``
    切回逐行代入（第 i 行只依赖已求出的行，按 0→n-1 或 n-1→0 顺序计算）。
    ``unit_diagonal=True`` 只支持逐行代入。两条路径都是 out-of-place，可参与
    自动微分。

    精度权衡：显式求逆的误差放大约为 cond(A)²·eps，逐行代入约为 cond(A)·eps。
    良态三角矩阵（如 LU 因子、对角占优矩阵）两者误差都在 1e-15 量级；对病态
    三角矩阵，求逆路径的精度会明显更差，此时可把常量调大以走逐行路径。

    参数:
        A (TN): 形状 (..., n, n)；upper=True 视为上三角，否则下三角。
        B (TN): 形状 (..., n, p) 的右端项（规则内部总以矩阵形式调用）。
        upper (bool): A 是否为上三角。
        unit_diagonal (bool): 是否忽略 A 的对角线（按 1 处理）。

    返回:
        TN: 与 B 同形，满足 A·X = B。
    """
    if not isinstance(A, TN) or not isinstance(B, TN):
        raise TypeError("solve_triangular: A and B must be TN type")
    n = A.shape[-1]
    if n > _TRIANGULAR_SOLVE_ROW_LIMIT and not unit_diagonal:
        return inv(A) @ B
    rows = {}
    idx = range(n - 1, -1, -1) if upper else range(n)
    for i in idx:
        rhs = B[..., i, :]
        if not upper and i > 0:
            prev = concatenate(
                tuple(rows[j].unsqueeze(-2) for j in range(i)), dim=-2)
            rhs = rhs - (A[..., i:i + 1, :i] @ prev).squeeze(-2)
        elif upper and i < n - 1:
            prev = concatenate(
                tuple(rows[j].unsqueeze(-2) for j in range(i + 1, n)), dim=-2)
            rhs = rhs - (A[..., i:i + 1, i + 1:] @ prev).squeeze(-2)
        if not unit_diagonal:
            rhs = rhs / A[..., i, i].unsqueeze(-1)
        rows[i] = rhs
    return concatenate(
        tuple(rows[i].unsqueeze(-2) for i in range(n)), dim=-2)


def _lu_factor(arrlib, a, pivot=True):
    """对批量矩阵做 reduced LU（可选部分主元），返回 (P, L, U)。

    分解形式与 torch.linalg.lu 一致：
        A = P·L·U（pivot=True） 或  A = L·U（pivot=False，P=None）

    A: (..., m, n)，k = min(m, n)；P: (..., m, m) 置换矩阵，L: (..., m, k)
    单位下梯形，U: (..., k, n) 上梯形。高矩阵 m>n 时 L = [L11; L21]（L11 为
    n×n），宽矩阵 m<n 时 U = [U11 | U12]（U11 为 m×m）——这两种分块正是
    梯度/JVP 通用公式所使用的结构。

    实现:
        1. 展平批量维到 (B, m, n)，在 U 上原地消元，只做 k 步；
        2. 每步在 U[:, i:, i] 中选绝对值最大的行作主元（复数按 LAPACK 的
           |Re|+|Im| 准则，与 torch 选出的主元一致），交换 U 的整行，并只
           交换 L 中已计算的乘数（列 < i），保持 L 的单位对角；
        3. 主元为零时该列乘数置 0，避免除零产生 inf/nan（与 torch 一致）；
        4. 行交换序列记入 swaps；对单位阵**逆序**施加这些交换得到 P = Sᵀ，
           其中 S 是消元时的左乘置换，从而 A = P·L·U。
    """
    m, n = a.shape[-2], a.shape[-1]
    k = builtins.min(m, n)
    batch_shape = a.shape[:-2]
    B = 1
    for s in batch_shape:
        B *= s

    U = a.reshape(B, m, n).copy()
    L = arrlib.zeros((B, m, k), dtype=a.dtype)
    diag = arrlib.arange(k)
    L[:, diag, diag] = 1.0

    rows = arrlib.arange(B)
    swaps = []
    is_complex = arrlib.iscomplexobj(U)
    for i in range(k):
        # 第 i 步：选主元、交换行，再用乘数消去第 i 列下方元素
        if pivot:
            col = U[:, i:, i]
            if is_complex:
                # LAPACK 的 IZAMAX/ICAMAX 以 |Re|+|Im| 比较复数模，torch 的
                # lu 走 LAPACK，这里沿用同一准则才能与 torch 选出相同主元。
                col = arrlib.abs(arrlib.real(col)) + arrlib.abs(arrlib.imag(col))
            else:
                col = arrlib.abs(col)
            piv = arrlib.argmax(col, axis=-1) + i
            swaps.append((i, piv))
            # U 交换整行；L 只交换已计算的乘数，保持单位对角
            ui = U[:, i, :].copy()
            U[:, i, :] = U[rows, piv, :]
            U[rows, piv, :] = ui
            if i > 0:
                li = L[:, i, :i].copy()
                L[:, i, :i] = L[rows, piv, :i]
                L[rows, piv, :i] = li

        # 零主元保护：该列乘数置 0（与 torch 的行为一致）
        p = U[:, i, i]
        zero = p == 0
        safe_p = arrlib.where(zero, 1.0, p)
        mult = arrlib.where(zero[:, None], 0.0, U[:, i + 1:, i] / safe_p[:, None])
        L[:, i + 1:, i] = mult
        U[:, i + 1:, i + 1:] -= mult[:, :, None] * U[:, i:i + 1, i + 1:]
        U[:, i + 1:, i] = 0.0

    if pivot:
        # P = Sᵀ：S 为消元时依次左乘的行交换，对单位阵逆序施加这些交换即得 Sᵀ
        P = arrlib.tile(arrlib.eye(m, dtype=a.dtype), (B, 1, 1))
        for i, piv in reversed(swaps):
            pi = P[:, i, :].copy()
            P[:, i, :] = P[rows, piv, :]
            P[rows, piv, :] = pi
        P = P.reshape(batch_shape + (m, m))
    else:
        P = None

    return (P,
            L.reshape(batch_shape + (m, k)),
            U[:, :k, :].reshape(batch_shape + (k, n)))


def _lu_right_upper(U, Y):
    """计算 Y·U⁻¹（U 为上三角），用于 JVP。

    右乘逆通过转置化为左解：Y·U⁻¹ = (U⁻ᵀ·Yᵀ)ᵀ。这里用普通转置（.mT），
    因为 JVP 是解析方向导数，不取共轭。
    """
    return solve_triangular(U.mT, Y.mT, upper=False).mT


def _lu_left_adj_lower(L, Y):
    """计算 L⁻ᴴ·Y（L 为单位下三角），用于 VJP。

    Lᴴ 是上三角且对角为 1（L 存储时已显式写入对角线），直接按上三角求解。
    """
    return solve_triangular(L.mH, Y, upper=True)


def _lu_right_adj_upper(U, Y):
    """计算 Y·U⁻ᴴ（U 为上三角），用于 VJP。

    Y·U⁻ᴴ = (U⁻¹·Yᴴ)ᴴ：先解 U·X = Yᴴ（上三角），再取共轭转置。
    """
    return solve_triangular(U, Y.mH, upper=True).mH


def _lu_jvp_middle(frame, result_tensor):
    """计算两种分块形状共用的中间量，返回 (L, U, A', N, m, n)；无切线返回 None。

    记 A' = Pᵀ dA（pivot=False 时 A' = dA）。由 P·A = L·U 微分得
        A' = dL·U + L·dU。
    按行/列分块并把可逆块移到等式一侧，可分离出
        N = L11⁻¹·A'[:n]·U⁻¹        （m ≥ n，L11 为 L 的前 n 行）
        N = L⁻¹·A'[:, :m]·U11⁻¹     （m < n，U11 为 U 的前 m 列）
    N 的严格下三角部分对应 dL，上三角部分对应 dU（见两个 JVP 规则）。
    """
    P, L, U = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    dA = frame.tangent(A)
    if dA is None:
        return None
    m, n = A.shape[-2], A.shape[-1]
    A_p = P.mT @ dA if P.shape != (0,) else dA
    if m >= n:
        N = solve_triangular(L[..., :n, :], A_p[..., :n, :])
        N = _lu_right_upper(U, N)
    else:
        N = solve_triangular(L, A_p[..., :, :m])
        N = _lu_right_upper(U[..., :, :m], N)
    return L, U, A_p, N, m, n


def _lu_l_jvp(frame, result_tensor):
    """L 的 JVP。

    m ≥ n（含方阵）：L11⁻¹·dL11 是严格下三角、dU·U⁻¹ 是上三角，
        dL11 = L11·tril(N,-1)
        dL21 = A'[n:]·U⁻¹ − L21·triu(N)   （下块同时受 A' 下块与 L21 影响）
    结果按行拼成 dL = [dL11; dL21]。

    m < n：只有方阵块，dL = L·tril(N,-1)。
    """
    middle = _lu_jvp_middle(frame, result_tensor)
    if middle is None:
        return None
    L, U, A_p, N, m, n = middle
    if m >= n:
        dL = L[..., :n, :] @ tril(N, diagonal=-1)
        if m > n:
            dL_bot = (_lu_right_upper(U, A_p[..., n:, :])
                      - L[..., n:, :] @ triu(N))
            dL = concatenate((dL, dL_bot), dim=-2)
        return dL
    return L @ tril(N, diagonal=-1)


def _lu_u_jvp(frame, result_tensor):
    """U 的 JVP。

    m ≥ n：dU = triu(N)·U。

    m < n：把 U 按列分块为 [U11 | U12]，
        dU11 = triu(N)·U11
        dU12 = L⁻¹·A'[:, m:] − tril(N,-1)·U12
    结果按列拼成 dU = [dU11 | dU12]。
    """
    middle = _lu_jvp_middle(frame, result_tensor)
    if middle is None:
        return None
    L, U, A_p, N, m, n = middle
    if m >= n:
        return triu(N) @ U
    dU_right = (solve_triangular(L, A_p[..., :, m:])
                - tril(N, diagonal=-1) @ U[..., :, m:])
    return concatenate((triu(N) @ U[..., :, :m], dU_right), dim=-1)


def _lu_l_grad(result_tensor: TN):
    """L 的 VJP（JVP 的伴随：投影与三角求解位置对称）。

    m ≥ n：记上游 ḠL，
        Z = tril(L11ᴴ·ḠL[:n], -1) − triu(L21ᴴ·ḠL[n:])
        grad_A' = [L11⁻ᴴ·Z·U⁻ᴴ ; ḠL[n:]·U⁻ᴴ]，最后 grad_A = P·grad_A'。

    m < n：dL 不依赖 A' 的右侧块，
        Z = tril(Lᴴ·ḠL, -1)
        grad_A' = [L⁻ᴴ·Z·U11⁻ᴴ | 0]。
    """
    P, L, U = result_tensor.parms[0]
    GL = result_tensor._grad_value
    A = result_tensor.fromvars[0]
    m, n = A.shape[-2], A.shape[-1]

    if m >= n:
        L11, L21 = L[..., :n, :], L[..., n:, :]
        Z = tril(L11.mH @ GL[..., :n, :], diagonal=-1)
        if m > n:
            Z = Z - triu(L21.mH @ GL[..., n:, :])
        g_top = _lu_right_adj_upper(U, _lu_left_adj_lower(L11, Z))
        if m > n:
            g = concatenate(
                (g_top, _lu_right_adj_upper(U, GL[..., n:, :])), dim=-2)
        else:
            g = g_top
    else:
        Z = tril(L.mH @ GL, diagonal=-1)
        g_left = _lu_right_adj_upper(
            U[..., :, :m], _lu_left_adj_lower(L, Z))
        g = concatenate((g_left, zeros_like(A[..., :, m:])), dim=-1)

    return (P @ g if P.shape != (0,) else g,)


def _lu_u_grad(result_tensor: TN):
    """U 的 VJP。

    m ≥ n：dU 只与 A' 的上 n 行有关，
        Z = triu(ḠU·Uᴴ)
        grad_A' = [L11⁻ᴴ·Z·U⁻ᴴ ; 0]，最后 grad_A = P·grad_A'。

    m < n：
        Z = triu(ḠU[:, :m]·U11ᴴ) − tril(ḠU[:, m:]·U12ᴴ, -1)
        grad_A' = [L⁻ᴴ·Z·U11⁻ᴴ | L⁻ᴴ·ḠU[:, m:]]。
    """
    P, L, U = result_tensor.parms[0]
    GU = result_tensor._grad_value
    A = result_tensor.fromvars[0]
    m, n = A.shape[-2], A.shape[-1]

    if m >= n:
        Z = triu(GU @ U.mH)
        g_top = _lu_right_adj_upper(
            U, _lu_left_adj_lower(L[..., :n, :], Z))
        if m > n:
            g = concatenate((g_top, zeros_like(A[..., n:, :])), dim=-2)
        else:
            g = g_top
    else:
        U11, U12 = U[..., :, :m], U[..., :, m:]
        Z = (triu(GU[..., :, :m] @ U11.mH)
             - tril(GU[..., :, m:] @ U12.mH, diagonal=-1))
        g_left = _lu_right_adj_upper(U11, _lu_left_adj_lower(L, Z))
        g_right = _lu_left_adj_lower(L, GU[..., :, m:])
        g = concatenate((g_left, g_right), dim=-1)

    return (P @ g if P.shape != (0,) else g,)


def lu(A, *, pivot=True, out=None):
    """计算矩阵的 LU 分解 A = P·L·U，不依赖 scipy。

    与 ``torch.linalg.lu`` 的 reduced 形式一致：直接对 m×n 矩阵做
    k = min(m, n) 步部分主元消元（不把矩形补成方阵），复杂度 O(m·n·k)。

    参数:
        A (TN): 输入张量，形状 (..., m, n)，支持批量、复数与 numpy/cupy。
        pivot (bool): 是否做行交换，默认 True。
        out (tuple, optional): 三个输出张量 (P, L, U)。

    返回:
        (P, L, U): P 为 (..., m, m) 置换矩阵，L 为 (..., m, k) 单位下梯形，
        U 为 (..., k, n) 上梯形，满足 A = P·L·U。pivot=False 时不做行交换，
        P 为空张量，此时 A = L·U。

    注意:
        L 的对角线元素始终为 1；梯度/JVP 采用按 m≥n / m<n 分块的通用公式，
        三角求解由 ``solve_triangular`` 完成。
    """
    if not isinstance(A, TN):
        raise TypeError(f"lu: Input must be TN type, got {type(A).__name__}")
    if A.ndim < 2:
        raise ValueError(
            f"lu: Input matrix must be at least 2-dimensional, got {A.ndim}")

    arrlib = A._get_array_lib()
    try:
        P_data, L_data, U_data = _lu_factor(arrlib, A._array, pivot=pivot)
    except Exception as e:
        raise RuntimeError(f"lu decomposition failed: {str(e)}")

    requires_grad = is_grad_enabled() and A.requires_grad
    dev = A.device
    P = (as_tensor(P_data, device=dev) if P_data is not None
         else as_tensor([], device=dev))
    L = as_tensor(L_data, device=dev, requires_grad=requires_grad)
    U = as_tensor(U_data, device=dev, requires_grad=requires_grad)

    if requires_grad or forward_ad_trace_active():
        L.fromvars = (A,)
        L._grad_rule = _lu_l_grad
        L._jvp_rule = _lu_l_jvp
        L.parms = ((P, L, U),)

        U.fromvars = (A,)
        U._grad_rule = _lu_u_grad
        U._jvp_rule = _lu_u_jvp
        U.parms = ((P, L, U),)

    return _apply_out_tuple(out, (P, L, U), (A,), "lu")


def _broadcast_batch_shape(shape_a, shape_b):
    """按 numpy 广播规则合并两个批量形状，返回结果或 None。

    从最低维对齐，每维必须相等或其中之一为 1；不兼容时返回 None。
    solve 用它同时完成"能否广播"的判断与目标批量形状的计算。
    """
    nd = builtins.max(len(shape_a), len(shape_b))
    pa = (1,) * (nd - len(shape_a)) + tuple(shape_a)
    pb = (1,) * (nd - len(shape_b)) + tuple(shape_b)
    out = []
    for da, db in zip(pa, pb):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            return None
    return tuple(out)


def _sum_to_shape(t, shape):
    """把广播后的梯度按目标形状求和归约。

    前向为了让批量维对齐会对 A/B 做零拷贝广播，反向必须把多出来的批量维
    （以及原为 1、被扩展的维）求和回去，才能得到与原始输入同形的梯度。
    """
    if t.shape == shape:
        return t
    extra = t.ndim - len(shape)
    if extra > 0:
        t = t.sum(dim=tuple(range(extra)))
    for i, s in enumerate(shape):
        if s == 1 and t.shape[i] != 1:
            t = t.sum(dim=i, keepdim=True)
    return t


def solve(A, B, *, left=True, out=None):
    """求解线性方程组 A·X = B（left=True）或 X·A = B（left=False）。

    形状语义与 ``torch.linalg.solve`` 对齐，支持批量广播与矩阵右端项：

    - left=True：
        * B 为 (n,) 或 (*, n)（批量向量）时按向量求解，结果为 (*, n)；
        * B 为 (*, n, k)（矩阵右端项）时结果为 (*, n, k)。
    - left=False：
        * B 为 (n,) 或 (*, n) 时按行向量求解（X·A = B），结果与 B 同形；
        * B 为 (*, m, n) 时按矩阵求解，结果为 (*, m, n)。

    批量维遵循 numpy 广播规则（不要求严格相等）。B 的语义按以下顺序判定：
    1D 视为向量；``B.ndim == A.ndim - 1`` 且末维为 n 且批量维可与 A 广播时
    视为批量向量（否则退回矩阵语义）；其余要求 ``B.shape[-2] == n``。

    前向直接调用底层数组库的 ``linalg.solve``（LAPACK getrf+getrs），不构造
    A⁻¹ 或额外张量；梯度/JVP 由本模块的手写规则给出（见 ``_solve_grad`` /
    ``_solve_jvp``）。因此误差为 cond(A)·eps 量级，优于显式求逆的 cond² 量级。

    参数:
        A (TN): 系数矩阵 (*, n, n)，浮点或复数。
        B (TN): 右端项，形状见上；dtype 必须与 A 一致。
        left (bool): True 求 A·X = B，False 求 X·A = B，默认 True。
        out (TN, optional): 输出张量，形状需与结果一致。

    返回:
        TN: 解 X，形状见上。

    异常:
        TypeError: 输入不是 TN。
        ValueError: 设备不一致、A 非方阵、A/B 形状不兼容。
        RuntimeError: dtype 不一致或 A 不可逆。
    """
    # 输入验证
    if not isinstance(A, TN):
        raise TypeError(f"A must be TN type, got {type(A)}")
    if not isinstance(B, TN):
        raise TypeError(f"B must be TN type, got {type(B)}")
    if not _same_device(A, B):
        raise ValueError(
            f"A and B must have the same device, got {A.device} and {B.device}")

    if A.dtype.kind not in ['f', 'c']:
        raise RuntimeError(
            f"linalg.solve: A must be floating point or complex tensor, "
            f"got {A.dtype.name}")
    if B.dtype.kind not in ['f', 'c']:
        raise RuntimeError(
            f"linalg.solve: B must be floating point or complex tensor, "
            f"got {B.dtype.name}")
    if A.dtype != B.dtype:
        raise RuntimeError(
            "linalg.solve: Expected A and B to have the same dtype, but found "
            f"A of type {A.dtype} and B of type {B.dtype}")

    if A.ndim < 2:
        raise ValueError(f"A must be at least 2-dimensional, got {A.ndim}")
    if B.ndim < 1:
        raise ValueError(f"B must be at least 1-dimensional, got {B.ndim}")
    if A.shape[-1] != A.shape[-2]:
        raise ValueError(
            f"A must be square in the last two dimensions, got shape {A.shape}")

    n = A.shape[-1]
    a_batch = A.shape[:-2]

    if not left:
        # X·A = B ⟺ Aᵀ·Xᵀ = Bᵀ；转置复用左除路径，梯度自动链式传播
        if B.shape[-1] != n:
            raise ValueError(
                f"linalg.solve: Incompatible shapes of A {A.shape} and "
                f"B {B.shape} for the equation XA = B")
        if B.ndim == 1:
            X = solve(A.mT, B)
        elif (B.ndim == A.ndim - 1
              and _broadcast_batch_shape(B.shape[:-1], a_batch) is not None):
            # (*, n) 批量行向量：每个 B[i] 是一行
            X = solve(A.mT, B.unsqueeze(-1)).squeeze(-1)
        else:
            X = solve(A.mT, B.mT).mT
        return _apply_out(out, X, (A, B), "solve")

    # left=True：选择 B 的语义（1D 向量 / 批量向量 / 矩阵右端项）
    if B.ndim == 1:
        if B.shape[0] != n:
            raise ValueError(
                f"linalg.solve: Incompatible shapes of A {A.shape} and "
                f"B {B.shape} for the equation AX = B")
        b_batch, vector_rhs = (), True
    else:
        as_vector = (
            B.ndim == A.ndim - 1 and B.shape[-1] == n
            and _broadcast_batch_shape(B.shape[:-1], a_batch) is not None)
        if as_vector:
            b_batch, vector_rhs = B.shape[:-1], True
        elif B.shape[-2] == n:
            b_batch, vector_rhs = B.shape[:-2], False
        else:
            raise ValueError(
                f"linalg.solve: Incompatible shapes of A {A.shape} and "
                f"B {B.shape} for the equation AX = B")

    batch = _broadcast_batch_shape(a_batch, b_batch)
    if batch is None:
        raise ValueError(
            f"linalg.solve: Batch dimensions of A {tuple(a_batch)} and "
            f"B {tuple(b_batch)} are not broadcastable")

    # 非张量化前向：显式广播到公共批量维后调用 LAPACK solve
    arrlib = A._get_array_lib()
    A_data = A._array
    if batch != a_batch:
        A_data = arrlib.broadcast_to(A_data, batch + (n, n))
    B_data = B._array[..., None] if vector_rhs else B._array
    if batch != b_batch:
        B_data = arrlib.broadcast_to(
            B_data, batch + (n, 1 if vector_rhs else B.shape[-1]))
    try:
        X_data = arrlib.linalg.solve(A_data, B_data)
    except arrlib.linalg.LinAlgError:
        raise RuntimeError("Matrix is not invertible")
    if vector_rhs:
        X_data = X_data.reshape(batch + (n,))

    requires_grad = is_grad_enabled() and (A.requires_grad or B.requires_grad)
    X = as_tensor(X_data, device=A.device, requires_grad=requires_grad)
    if X.requires_grad or forward_ad_trace_active():
        X.fromvars = (A, B)
        X.parms = (vector_rhs,)
        X._grad_rule = _solve_grad
        X._jvp_rule = _solve_jvp
    return _apply_out(out, X, (A, B), "solve")


def _solve_jvp(frame, result_tensor: TN):
    """solve 的前向规则：X = A⁻¹B → dX = A⁻¹(dB − dA·X)。

    先按向量/矩阵语义把 X 转成矩阵形式，再对 A 的原始形状求解；批量广播由
    张量级 solve 自动处理，返回结果与 X 同形。
    """
    A, B = result_tensor.fromvars
    vector_rhs = result_tensor.parms[0]
    dA = frame.tangent(A)
    dB = frame.tangent(B)
    if dA is None and dB is None:
        return None
    Xm = result_tensor.unsqueeze(-1) if vector_rhs else result_tensor
    rhs = None
    if dB is not None:
        rhs = dB.unsqueeze(-1) if vector_rhs else dB
    if dA is not None:
        term = dA @ Xm
        rhs = -term if rhs is None else rhs - term
    dX = solve(A, rhs)
    return dX.squeeze(-1) if vector_rhs else dX


def _solve_grad(result_tensor: TN):
    """solve 的反向规则（VJP）。

    X = A⁻¹B，记上游梯度 G：
        gB = A⁻ᴴ·G
        gA = −A⁻ᴴ·G·Xᴴ = −gB·Xᴴ
    批量广播产生的多余维度用 ``_sum_to_shape`` 求和回原输入形状；B 为向量
    语义时先 reshape 成 (..., n, 1) 参与矩阵运算。
    """
    A, B = result_tensor.fromvars
    vector_rhs = result_tensor.parms[0]
    G = result_tensor._grad_value
    Xm = result_tensor.unsqueeze(-1) if vector_rhs else result_tensor
    Gm = G.unsqueeze(-1) if vector_rhs else G
    gB = solve(A.mH, Gm)
    gA = -(gB @ Xm.mH)
    if vector_rhs:
        gB = gB.squeeze(-1)
    return _sum_to_shape(gA, A.shape), _sum_to_shape(gB, B.shape)

def qr(A, mode='reduced', *, out=None):
    """计算矩阵的QR分解。
    
    该函数计算矩阵A的QR分解，与torch.linalg.qr保持一致。支持批处理矩阵和
    多种数据类型（float、double、cfloat、cdouble）。
    
    QR分解将矩阵A分解为正交矩阵Q和上三角矩阵R，使得A = QR。
    根据mode参数的不同，可以返回简化QR分解、完全QR分解或仅返回R矩阵。
    
    参数:
        A (TN): 输入张量，形状为(*, m, n)，其中*表示任意数量的批处理维度
        mode (str, 可选): QR分解模式，可选值为'reduced'、'complete'、'r'。默认为'reduced'
            - 'reduced': 返回简化QR分解，Q形状为(*, m, k)，R形状为(*, k, n)，k=min(m,n)
            - 'complete': 返回完全QR分解，Q形状为(*, m, m)，R形状为(*, m, n)
            - 'r': 仅返回R矩阵，Q为空张量，R形状为(*, k, n)，k=min(m,n)
        out (tuple, 可选): 输出元组的两个张量，默认为None
        
    返回:
        tuple: (Q, R)元组，其中Q和R是QR分解的结果
        
    异常:
        TypeError: 如果输入不是TN类型
        ValueError: 如果mode参数无效或维度不匹配
        RuntimeError: 如果QR分解计算失败
        
    注意:
        - mode='r'不支持梯度反向传播
        - R矩阵的对角线元素不一定为正
        - QR分解仅在A的前k=min(m,n)列线性独立时才可计算
    """
    # 输入验证
    if not isinstance(A, TN):
        raise TypeError(f"Input must be TN type, got {type(A)}")
    
    arrlib = A._get_array_lib()
    dev = A.device
    
    # 验证输入维度至少为2
    if A.ndim < 2:
        raise ValueError(f"Input matrix must be at least 2-dimensional, got dimension {A.ndim}")
    
    # 验证mode参数
    valid_modes = ['reduced', 'complete', 'r']
    if mode not in valid_modes:
        raise ValueError(f"qr() got an invalid mode: '{mode}'. Expected one of {valid_modes}")
    
    # 获取矩阵维度
    m, n = A.shape[-2], A.shape[-1]
    k = builtins.min(m, n)
    
    # 使用numpy.linalg.qr计算QR分解
    try:
        if mode == 'r':
            # mode='r'时，只计算R矩阵
            R_data = arrlib.linalg.qr(A._array, mode='r')
            with device_context(A):
                Q_data = arrlib.empty((0,), dtype=A.dtype)
        else:
            # mode='reduced'或'complete'时，计算完整的QR分解
            Q_data, R_data = arrlib.linalg.qr(A._array, mode=mode)
    except arrlib.linalg.LinAlgError as e:
        raise RuntimeError(f"QR decomposition failed: {str(e)}")
    
    # 创建结果张量
    requires_grad = is_grad_enabled() and A.requires_grad and mode != 'r'
    
    if mode == 'r':
        Q = as_tensor(Q_data, device=dev, requires_grad=False)  # mode='r'的Q始终不需要梯度
        R = as_tensor(R_data, device=dev, requires_grad=False)  # mode='r'的R始终不需要梯度
    else:
        Q = as_tensor(Q_data, device=dev, requires_grad=requires_grad)
        R = as_tensor(R_data, device=dev, requires_grad=requires_grad)
    
    # 如果需要梯度，设置fromvars和梯度规则（mode='r'除外）
    if (requires_grad or forward_ad_trace_active()) and mode != 'r':
        Q.fromvars = (A,)
        Q._grad_rule = _qr_q_grad
        Q.parms = ((Q, R, mode),)  # 保存Q, R和mode参数供梯度计算使用
        
        R.fromvars = (A,)
        R._grad_rule = _qr_r_grad
        R.parms = ((Q, R, mode),)  # 保存Q, R和mode参数供梯度计算使用
        
        # QR 前向规则：实数与复数均适用（复数的 R 对角实数约定已在
        # _qr_thin_parts 中处理）。
        Q._jvp_rule = _qr_q_jvp
        R._jvp_rule = _qr_r_jvp
    
    # 处理out参数
    return _apply_out_tuple(out, (Q, R), (A,), "qr")


def _qr_thin_parts(frame, result_tensor: TN):
    """QR 前向规则共用的精简分解量，返回 (Q_r, R_r, M, Omega, tangent, m, n, k, Rk)。"""
    Q, R, mode = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    tangent = frame.tangent(A)
    if tangent is None:
        return None
    m, n = A.shape[-2], A.shape[-1]
    if mode == 'complete' and m > n:
        raise RuntimeError(
            "The QR decomposition is not differentiable when mode='complete' "
            "and nrows > ncols")
    k = builtins.min(m, n)
    Q_r = Q[..., :, :k]
    R_r = R[..., :k, :]
    Rk = R_r[..., :k, :k]
    M = Q_r.mH @ tangent
    # Ω 由 M 的严格下三角部分解出：Ω_lower = tril_strict(tril_strict(M_k) R_k⁻¹)
    lower = M[..., :k, :k].tril(diagonal=-1)
    lower = (lower @ inv(Rk)).tril(diagonal=-1)
    # Q^H dQ 是反 Hermitian 矩阵
    Omega = lower - lower.mH
    # 后端 Householder QR 的 R 对角恒为实数，故 dR 对角也须为实数；由此确定
    # Ω 的纯虚对角元（实数 dtype 下 Im 项恒为 0，无需处理）。
    if A.dtype.kind == 'c':
        M_diag = M[..., :k, :k].diagonal(dim1=-2, dim2=-1)
        strict_term = (lower @ Rk).diagonal(dim1=-2, dim2=-1)
        R_diag = Rk.diagonal(dim1=-2, dim2=-1).real
        t = (M_diag - strict_term).imag / R_diag
        Omega = Omega + batch_diag(t) * (1j)
    return Q_r, R_r, M, Omega, tangent, m, n, k, Rk


def _qr_q_jvp(frame, result_tensor: TN):
    """Q 的直接前向规则：dQ = Q Ω + (I - Q Qᴴ) dA R⁻¹。"""
    parts = _qr_thin_parts(frame, result_tensor)
    if parts is None:
        return None
    Q_r, R_r, M, Omega, tangent, m, n, k, Rk = parts
    dQ = Q_r @ Omega
    if m > k:
        perp = tangent @ inv(Rk)
        dQ = dQ + perp - Q_r @ (Q_r.mH @ perp)
    return _pad_last_dims(
        dQ, result_tensor.shape, result_tensor.device)


def _qr_r_jvp(frame, result_tensor: TN):
    """R 的直接前向规则：dR = Qᴴ dA - Ω R。"""
    parts = _qr_thin_parts(frame, result_tensor)
    if parts is None:
        return None
    Q_r, R_r, M, Omega, tangent, m, n, k, Rk = parts
    dR = M - Omega @ R_r
    return _pad_last_dims(
        dR, result_tensor.shape, result_tensor.device)

def _qr_vjp(A, Q, R, gQ, gR, mode):
    """QR 的通用 VJP，返回 dL/dA（实数/复数、方/高/宽矩阵共用）。

    记 k = min(m, n)，thin 因子 Q_r (..., m, k)、R_r (..., k, n)、R_k (..., k, k)：
        G      = Q_rᴴ·gQ − gR·R_rᴴ
        Y      = G − Gᴴ − i·diag(w)·R_kᴴ        （复数项，w 见下）
        core   = tril(Y, -1)·R_k⁻ᴴ + i·diag(w)
        grad_A = (I − Q_r Q_rᴴ)·gQ·R_k⁻ᴴ + Q_r·(gR + core)

    复数时 w = Im(diag(G)) / Re(diag(R_k))，来自"R 对角为实数"约束对 Ω 对角
    纯虚部的贡献。complete 且 m > n 时该梯度没有定义（与 torch 一致），直接报错。
    """
    m, n = A.shape[-2], A.shape[-1]
    if mode == 'complete' and m > n:
        raise RuntimeError(
            "The QR decomposition is not differentiable when mode='complete' "
            "and nrows > ncols")
    k = builtins.min(m, n)
    Qr = Q[..., :, :k]
    Rr = R[..., :k, :]
    Rk = Rr[..., :k, :k]
    G = Qr.mH @ gQ - gR @ Rr.mH
    R_inv_H = inv(Rk.mH)
    Y = G - G.mH
    w = None
    if A.dtype.kind == 'c':
        w = (G.diagonal(dim1=-2, dim2=-1).imag
             / Rk.diagonal(dim1=-2, dim2=-1).real)
        Y = Y + (-1j) * (batch_diag(w) @ Rk.mH)
    core = Y.tril(diagonal=-1) @ R_inv_H
    if w is not None:
        core = core + (1j) * batch_diag(w)
    proj = gQ @ R_inv_H
    if k < n:
        core = concatenate(
            (core, zeros(core.shape[:-1] + (n - k,), dtype=core.dtype,
                         device=core.device)), dim=-1)
        proj = concatenate(
            (proj, zeros(proj.shape[:-1] + (n - k,), dtype=proj.dtype,
                         device=proj.device)), dim=-1)
    return Qr @ (gR + core) + proj - Qr @ (Qr.mH @ proj)


# Q的梯度计算函数
def _qr_q_grad(result_tensor: TN):
    """QR 分解中 Q 的反向规则（VJP）。"""
    Q, R, mode = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    return (_qr_vjp(A, Q, R, result_tensor._grad_value, zeros_like(R), mode),)


# R的梯度计算函数
def _qr_r_grad(result_tensor: TN):
    """QR 分解中 R 的反向规则（VJP）。"""
    Q, R, mode = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    return (_qr_vjp(A, Q, R, zeros_like(Q), result_tensor._grad_value, mode),)


def cholesky(input: TN, upper: bool = False, *, out: TN = None) -> TN:
    """计算实对称/Hermitian 正定矩阵的 Cholesky 分解。

    默认返回下三角因子 L，满足 A = L·Lᴴ（实数域为 A = L·Lᵀ）。
    upper=True 时与 torch 一致：读取输入的上三角，返回上三角因子 U，
    满足 A = Uᴴ·U。

    参数:
        input (TN): 输入张量，形状为 (*, n, n)，必须是实对称或 Hermitian 正定矩阵
        upper (bool, optional): False 返回下三角 L（读取输入下三角）；
            True 返回上三角 U（读取输入上三角），默认为 False
        out (TN, optional): 输出张量，默认为None

    返回:
        TN: 形状为 (*, n, n) 的三角因子（下三角 L 或上三角 U）

    注意:
        - 输入矩阵必须是正定的，否则抛出异常
        - 支持批量输入（upper=True 也支持批量）
        - 支持梯度计算与 JVP
    """
    # 输入验证
    if not isinstance(input, TN):
        raise TypeError(f"Input must be TN type, got {type(input)}")
    
    arrlib = input._get_array_lib()
    dev = input.device
    
    # 验证输入维度至少为2
    if input.ndim < 2:
        raise ValueError(f"Input matrix must be at least 2-dimensional, got dimension {input.ndim}")
    
    # 验证输入是否为方阵
    last_dim = input.shape[-1]
    second_last_dim = input.shape[-2]
    if last_dim != second_last_dim:
        raise ValueError(f"Input matrix must be square, got shape {input.shape[-2:]} at last two dimensions")
    
    # 使用arrlib.linalg.cholesky计算Cholesky分解
    # upper=True 与 torch 一致：读取输入的上三角并返回 U（A = UᴴU）。
    # 等价于对 Aᴴ（实数时为 Aᵀ）做下三角分解再取共轭转置；swapaxes 对批量安全。
    try:
        if upper:
            work = arrlib.swapaxes(input._array, -1, -2)
            if input.dtype.kind == 'c':
                work = arrlib.conj(work)
            L_data = arrlib.linalg.cholesky(work)
            L_data = arrlib.swapaxes(L_data, -1, -2)
            if input.dtype.kind == 'c':
                L_data = arrlib.conj(L_data)
        else:
            L_data = arrlib.linalg.cholesky(input._array)
    except arrlib.linalg.LinAlgError as e:
        raise RuntimeError(f"Cholesky decomposition failed: {str(e)}. The input matrix must be symmetric positive definite.")
    
    # 创建结果张量
    requires_grad = is_grad_enabled() and input.requires_grad
    result = as_tensor(L_data, device=dev, requires_grad=requires_grad)
    
    # 如果需要梯度，设置fromvars和梯度规则
    if requires_grad or forward_ad_trace_active():
        result.fromvars = (input,)
        result._grad_rule = _cholesky_grad
        result.parms = (upper,)  # 保存upper参数供梯度计算使用
        result._jvp_rule = _cholesky_jvp
    
    # 处理out参数
    return _apply_out(out, result, (input,), "cholesky")


def _cholesky_jvp(frame, result_tensor: TN):
    """
    Cholesky 分解的直接前向规则。

    令 A = L Lᴴ，M = L⁻¹ (dA) L⁻ᴴ，取 N = Φ(M)（下三角且对角线减半），则
    dL = L N；upper=True 时返回 dLᴴ。

    与后端前向实现保持一致：直接使用完整 dA（不做对称化），
    与 torch.func.jvp 对 cholesky 的约定相同。
    """
    upper = result_tensor.parms[0]
    A = result_tensor.fromvars[0]
    tangent = frame.tangent(A)
    if tangent is None:
        return None
    
    # upper=True 时 result_tensor = Lᴴ（L 为下三角因子）：先恢复 L 计算切线，
    # 再共轭转置回去。切线本身直接用 dA（与 torch 的 upper JVP 约定一致）。
    if upper:
        L = result_tensor.mH
    else:
        L = result_tensor
    L_inv = inv(L)
    M = L_inv @ tangent @ L_inv.mH
    phi = M.tril() - 0.5 * batch_diag(M.diagonal(dim1=-2, dim2=-1))
    dL = L @ phi
    return dL.mH if upper else dL

def _cholesky_grad(result_tensor: TN):
    """Cholesky 分解的反向梯度计算（实数/复数统一，upper=True 先转回下三角）。

    数学背景（下三角形式 A = L·Lᴴ，L 对角为正实数）：
    给定上游梯度 G = ∂ℓ/∂L，记
        P       = Lᴴ·G
        P_lower = tril(P, -1) + diag(diag(P)/2)
        grad_A  = L⁻ᴴ·P_lower·L⁻¹
    最后按 Hermitian 约定对称化：
        ∂ℓ/∂A = (grad_A + grad_Aᴴ)/2

    upper=True 时，前向返回 U = Lᴴ，先恢复 L = Uᴴ、G_L = G_Uᴴ 再套用上式；
    由于 L 可逆（正定输入保证对角非零），直接使用 inv(L) 而不做奇异值截断。
    """
    upper = result_tensor.parms[0]
    grad_L = result_tensor._grad_value
    
    L = result_tensor
    if upper:
        L = L.mH
        grad_L = grad_L.mH
    
    # 因为 L 是下三角矩阵，所以 grad_L 也应该只有下三角部分非零
    grad_L = grad_L.tril()
    
    # 1. 计算 P = Lᴴ @ grad_L
    P = L.mH @ grad_L
    
    # 2. 处理 P：取下三角，对角线减半
    # 对于批量矩阵，需要从最后两个维度提取对角线
    P_lower = P.tril(diagonal = -1) + batch_diag(P.diagonal(dim1=-2, dim2=-1) * 0.5)

    # 3. 计算 grad_A = L^{-H} @ P_lower @ L^{-1}
    L_inv = inv(L)
    grad_A = L_inv.mH @ P_lower @ L_inv
            
    # 4. 对称化
    grad_A = (grad_A + grad_A.mH) * 0.5
    
    return (grad_A,)