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


"""卷积与池化模块。

提供 Conv1d/2d/3d、MaxPool1d/2d/3d、AvgPool1d/2d/3d、
AdaptiveAvgPool1d/2d/3d 和 AdaptiveMaxPool1d/2d/3d，封装 functional 中的对应操作。
接口参考 PyTorch，但不保证覆盖其全部功能。
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from ..core import empty
from . import init
from .module import *
from .functional import *

# ==================== 卷积模块 ====================


def _ntuple(value, n):
    if isinstance(value, Iterable):
        return tuple(value)
    return (value,) * n


class _ConvNd(Module):
    _spatial_dims = None
    _conv_function = None

    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 dilation, groups, bias, padding_mode, device, dtype):
        super().__init__()
        dims = self._spatial_dims
        kernel_size = _ntuple(kernel_size, dims)
        stride = _ntuple(stride, dims)
        dilation = _ntuple(dilation, dims)
        if not isinstance(padding, str):
            padding = _ntuple(padding, dims)

        if groups <= 0:
            raise ValueError("groups must be a positive integer")
        if in_channels % groups != 0:
            raise ValueError("in_channels must be divisible by groups")
        if out_channels % groups != 0:
            raise ValueError("out_channels must be divisible by groups")
        if isinstance(padding, str):
            if padding not in {'same', 'valid'}:
                raise ValueError(
                    f"Invalid padding string {padding!r}, should be one of {{'same', 'valid'}}"
                )
            if padding == 'same' and any(s != 1 for s in stride):
                raise ValueError("padding='same' is not supported for strided convolutions")
        if padding_mode not in {'zeros', 'reflect', 'replicate', 'circular'}:
            raise ValueError(
                "padding_mode must be one of {'zeros', 'reflect', 'replicate', 'circular'}, "
                f"but got padding_mode='{padding_mode}'"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.transposed = False
        self.output_padding = (0,) * dims
        self.groups = groups
        self.padding_mode = padding_mode

        # F.pad 从最后一个空间维开始，左右填充值成对排列。
        if isinstance(padding, str):
            self._reversed_padding_repeated_twice = [0, 0] * dims
            if padding == 'same':
                for dilation_size, kernel, i in zip(
                    dilation, kernel_size, range(dims - 1, -1, -1)
                ):
                    total_padding = dilation_size * (kernel - 1)
                    left_padding = total_padding // 2
                    self._reversed_padding_repeated_twice[2 * i] = left_padding
                    self._reversed_padding_repeated_twice[2 * i + 1] = total_padding - left_padding
        else:
            self._reversed_padding_repeated_twice = [
                value for pad in reversed(padding) for value in (pad, pad)
            ]

        weight_shape = (out_channels, in_channels // groups, *kernel_size)
        self.weight = Parameter(empty(weight_shape, dtype=dtype, device=device))
        if bias:
            self.bias = Parameter(empty(out_channels, dtype=dtype, device=device))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def _conv_forward(self, input, weight, bias):
        if self.padding_mode != 'zeros':
            input = pad(
                input, self._reversed_padding_repeated_twice, self.padding_mode
            )
            return self._conv_function(
                input, weight, bias, self.stride, (0,) * self._spatial_dims,
                self.dilation, self.groups
            )
        return self._conv_function(
            input, weight, bias, self.stride, self.padding, self.dilation, self.groups
        )

    def forward(self, input):
        return self._conv_forward(input, self.weight, self.bias)

    def extra_repr(self):
        s = "{in_channels}, {out_channels}, kernel_size={kernel_size}, stride={stride}"
        if self.padding != (0,) * len(self.padding):
            s += ", padding={padding}"
        if self.dilation != (1,) * len(self.dilation):
            s += ", dilation={dilation}"
        if self.output_padding != (0,) * len(self.output_padding):
            s += ", output_padding={output_padding}"
        if self.groups != 1:
            s += ", groups={groups}"
        if self.bias is None:
            s += ", bias=False"
        if self.padding_mode != 'zeros':
            s += ", padding_mode={padding_mode}"
        return s.format(**self.__dict__)


class Conv1d(_ConvNd):
    """对输入的一维空间维执行卷积（互相关）。

    Args:
        in_channels (int): 输入通道数。
        out_channels (int): 输出通道数。
        kernel_size (int or tuple): 卷积核长度。
        stride (int or tuple, optional): 步长，默认为 1。
        padding (int, tuple or str, optional): 数值填充大小，或 'same'、'valid'，默认为 0。
        dilation (int or tuple, optional): 卷积核元素间距，默认为 1。
        groups (int, optional): 分组数，默认为 1。
        bias (bool, optional): 是否使用可学习偏置，默认为 True。
        padding_mode (str, optional): 'zeros'、'reflect'、'replicate' 或 'circular'，
            默认为 'zeros'。
        device (str or int or Device, optional): 参数所在设备，默认为 None。
        dtype (np.dtype, optional): 参数数据类型，默认为 None。

    Shape:
        - Input: (N, C_in, L_in) 或 (C_in, L_in)。
        - Output: 对应为 (N, C_out, L_out) 或 (C_out, L_out)。
        - Weight: (C_out, C_in // groups, K)。
        - Bias: (C_out,)；bias=False 时不存在。

    Examples::

        >>> m = Conv1d(16, 32, kernel_size=3, padding=1)
        >>> output = m(adnn.randn(8, 16, 100))
        >>> print(output.shape)  # (8, 32, 100)

    Note:
        - 数值 padding 时，L_out = floor((L_in + 2*p - d*(k-1) - 1)/s + 1)。
        - padding='same' 仅支持 stride=1，且保持输入长度；'valid' 表示不填充。
        - groups 必须为正数，in_channels 和 out_channels 均须能被 groups 整除。
        - padding_mode 非 'zeros' 时，先按该模式执行 F.pad，再以数值 padding=0 卷积。
        - 权重使用 Kaiming 均匀分布初始化（a=sqrt(5)）；偏置按 fan_in 使用
          U(-1/sqrt(fan_in), 1/sqrt(fan_in)) 初始化。
    """

    _spatial_dims = 1
    _conv_function = staticmethod(conv1d)

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros',
                 device=None, dtype=None):
        super().__init__(in_channels, out_channels, kernel_size, stride, padding,
                         dilation, groups, bias, padding_mode, device, dtype)


class Conv2d(_ConvNd):
    """对输入的两个空间维执行卷积（互相关）。

    Args:
        in_channels (int): 输入通道数。
        out_channels (int): 输出通道数。
        kernel_size (int or tuple): 卷积核大小；整数表示两个维度相同。
        stride (int or tuple, optional): 步长，默认为 1。
        padding (int, tuple or str, optional): 数值填充大小，或 'same'、'valid'，默认为 0。
        dilation (int or tuple, optional): 卷积核元素间距，默认为 1。
        groups (int, optional): 分组数，默认为 1。
        bias (bool, optional): 是否使用可学习偏置，默认为 True。
        padding_mode (str, optional): 'zeros'、'reflect'、'replicate' 或 'circular'，
            默认为 'zeros'。
        device (str or int or Device, optional): 参数所在设备，默认为 None。
        dtype (np.dtype, optional): 参数数据类型，默认为 None。

    Shape:
        - Input: (N, C_in, H_in, W_in) 或 (C_in, H_in, W_in)。
        - Output: 对应为 (N, C_out, H_out, W_out) 或 (C_out, H_out, W_out)。
        - Weight: (C_out, C_in // groups, K_h, K_w)。
        - Bias: (C_out,)；bias=False 时不存在。

    Examples::

        >>> m = Conv2d(3, 64, kernel_size=3, padding=1)
        >>> output = m(adnn.randn(4, 3, 224, 224))
        >>> print(output.shape)  # (4, 64, 224, 224)

    Note:
        - 数值 padding 时，每个空间维 X（H、W）均满足
          X_out = floor((X_in + 2*p - d*(k-1) - 1)/s + 1)。
        - padding='same' 仅支持 stride=1，且保持输入空间尺寸；'valid' 表示不填充。
        - groups 必须为正数，in_channels 和 out_channels 均须能被 groups 整除。
        - padding_mode 非 'zeros' 时，先按该模式执行 F.pad，再以数值 padding=0 卷积。
        - 权重使用 Kaiming 均匀分布初始化（a=sqrt(5)）；偏置按 fan_in 使用
          U(-1/sqrt(fan_in), 1/sqrt(fan_in)) 初始化。
    """

    _spatial_dims = 2
    _conv_function = staticmethod(conv2d)

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros',
                 device=None, dtype=None):
        super().__init__(in_channels, out_channels, kernel_size, stride, padding,
                         dilation, groups, bias, padding_mode, device, dtype)


class Conv3d(_ConvNd):
    """对输入的三个空间维执行卷积（互相关）。

    Args:
        in_channels (int): 输入通道数。
        out_channels (int): 输出通道数。
        kernel_size (int or tuple): 卷积核大小；整数表示三个维度相同。
        stride (int or tuple, optional): 步长，默认为 1。
        padding (int, tuple or str, optional): 数值填充大小，或 'same'、'valid'，默认为 0。
        dilation (int or tuple, optional): 卷积核元素间距，默认为 1。
        groups (int, optional): 分组数，默认为 1。
        bias (bool, optional): 是否使用可学习偏置，默认为 True。
        padding_mode (str, optional): 'zeros'、'reflect'、'replicate' 或 'circular'，
            默认为 'zeros'。
        device (str or int or Device, optional): 参数所在设备，默认为 None。
        dtype (np.dtype, optional): 参数数据类型，默认为 None。

    Shape:
        - Input: (N, C_in, D_in, H_in, W_in) 或 (C_in, D_in, H_in, W_in)。
        - Output: 对应为 (N, C_out, D_out, H_out, W_out) 或
          (C_out, D_out, H_out, W_out)。
        - Weight: (C_out, C_in // groups, K_d, K_h, K_w)。
        - Bias: (C_out,)；bias=False 时不存在。

    Examples::

        >>> m = Conv3d(3, 16, kernel_size=3, padding=1)
        >>> output = m(adnn.randn(4, 3, 10, 64, 64))
        >>> print(output.shape)  # (4, 16, 10, 64, 64)

    Note:
        - 数值 padding 时，每个空间维 X（D、H、W）均满足
          X_out = floor((X_in + 2*p - d*(k-1) - 1)/s + 1)。
        - padding='same' 仅支持 stride=1，且保持输入空间尺寸；'valid' 表示不填充。
        - groups 必须为正数，in_channels 和 out_channels 均须能被 groups 整除。
        - padding_mode 非 'zeros' 时，先按该模式执行 F.pad，再以数值 padding=0 卷积。
        - 权重使用 Kaiming 均匀分布初始化（a=sqrt(5)）；偏置按 fan_in 使用
          U(-1/sqrt(fan_in), 1/sqrt(fan_in)) 初始化。
    """

    _spatial_dims = 3
    _conv_function = staticmethod(conv3d)

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros',
                 device=None, dtype=None):
        super().__init__(in_channels, out_channels, kernel_size, stride, padding,
                         dilation, groups, bias, padding_mode, device, dtype)


# ==================== 最大池化模块 ====================

class MaxPool1d(Module):
    """在一维滑动窗口内取最大值。

    Args:
        kernel_size (int or tuple): 池化窗口长度。
        stride (int or tuple, optional): 步长，默认为 kernel_size。
        padding (int, optional): 两侧的隐式填充大小，默认为 0。
        dilation (int, optional): 窗口元素间距，默认为 1。
        return_indices (bool, optional): 是否同时返回最大值索引，默认为 False。
        ceil_mode (bool, optional): 是否以 ceil 代替 floor 计算输出长度，默认为 False。

    Shape:
        - Input: (N, C, L_in) 或 (C, L_in)。
        - Output: 对应为 (N, C, L_out) 或 (C, L_out)。
        - Indices: 与 Output 形状相同；仅 return_indices=True 时返回。

    Examples::

        >>> m = MaxPool1d(kernel_size=3, stride=2, padding=1)
        >>> output = m(adnn.randn(4, 16, 100))
        >>> print(output.shape)  # (4, 16, 50)

    Note:
        - L_out = floor((L_in + 2*p - d*(k-1) - 1)/s + 1)。
        - padding 使用负无穷填充，不是零填充。
        - ceil_mode=True 时将公式中的 floor 改为 ceil；起点位于左侧 padding 或输入内的
          窗口可以越界，从右侧 padding 区域开始的窗口会被忽略。
        - 索引是每个 (N, C) 样本的空间维展平索引，不含 batch 和通道偏移。
    """

    def __init__(self, kernel_size, stride=None, padding=0, dilation=1,
                 return_indices=False, ceil_mode=False):
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.ceil_mode = ceil_mode
        self.return_indices = return_indices

    def forward(self, input):
        return max_pool1d(input, self.kernel_size, self.stride, self.padding,
                         self.dilation, self.ceil_mode, self.return_indices)

    def extra_repr(self):
        return (
            f'kernel_size={self.kernel_size}, stride={self.stride}, '
            f'padding={self.padding}, dilation={self.dilation}, '
            f'ceil_mode={self.ceil_mode}'
        )


class MaxPool2d(Module):
    """在二维滑动窗口内取最大值。

    Args:
        kernel_size (int or tuple): 池化窗口大小；整数表示两个维度相同。
        stride (int or tuple, optional): 步长，默认为 kernel_size。
        padding (int or tuple, optional): 各维两侧的隐式填充大小，默认为 0。
        dilation (int or tuple, optional): 窗口元素间距，默认为 1。
        return_indices (bool, optional): 是否同时返回最大值索引，默认为 False。
        ceil_mode (bool, optional): 是否以 ceil 代替 floor 计算输出尺寸，默认为 False。

    Shape:
        - Input: (N, C, H_in, W_in) 或 (C, H_in, W_in)。
        - Output: 对应为 (N, C, H_out, W_out) 或 (C, H_out, W_out)。
        - Indices: 与 Output 形状相同；仅 return_indices=True 时返回。

    Examples::

        >>> m = MaxPool2d(kernel_size=2, stride=2)
        >>> output = m(adnn.randn(4, 64, 32, 32))
        >>> print(output.shape)  # (4, 64, 16, 16)

    Note:
        - 每个空间维 X（H、W）均满足
          X_out = floor((X_in + 2*p - d*(k-1) - 1)/s + 1)。
        - padding 使用负无穷填充，不是零填充。
        - ceil_mode=True 时将公式中的 floor 改为 ceil；起点位于左侧 padding 或输入内的
          窗口可以越界，从右侧 padding 区域开始的窗口会被忽略。
        - 索引是每个 (N, C) 样本的空间维展平索引，即 h*W_in+w，不含 batch 和通道偏移。
    """

    def __init__(self, kernel_size, stride=None, padding=0, dilation=1,
                 return_indices=False, ceil_mode=False):
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.ceil_mode = ceil_mode
        self.return_indices = return_indices

    def forward(self, input):
        return max_pool2d(input, self.kernel_size, self.stride, self.padding,
                         self.dilation, self.ceil_mode, self.return_indices)

    def extra_repr(self):
        return (
            f'kernel_size={self.kernel_size}, stride={self.stride}, '
            f'padding={self.padding}, dilation={self.dilation}, '
            f'ceil_mode={self.ceil_mode}'
        )


class MaxPool3d(Module):
    """在三维滑动窗口内取最大值。

    Args:
        kernel_size (int or tuple): 池化窗口大小；整数表示三个维度相同。
        stride (int or tuple, optional): 步长，默认为 kernel_size。
        padding (int or tuple, optional): 各维两侧的隐式填充大小，默认为 0。
        dilation (int or tuple, optional): 窗口元素间距，默认为 1。
        return_indices (bool, optional): 是否同时返回最大值索引，默认为 False。
        ceil_mode (bool, optional): 是否以 ceil 代替 floor 计算输出尺寸，默认为 False。

    Shape:
        - Input: (N, C, D_in, H_in, W_in) 或 (C, D_in, H_in, W_in)。
        - Output: 对应为 (N, C, D_out, H_out, W_out) 或 (C, D_out, H_out, W_out)。
        - Indices: 与 Output 形状相同；仅 return_indices=True 时返回。

    Examples::

        >>> m = MaxPool3d(kernel_size=2, stride=2)
        >>> output = m(adnn.randn(4, 3, 16, 32, 32))
        >>> print(output.shape)  # (4, 3, 8, 16, 16)

    Note:
        - 每个空间维 X（D、H、W）均满足
          X_out = floor((X_in + 2*p - d*(k-1) - 1)/s + 1)。
        - padding 使用负无穷填充，不是零填充。
        - ceil_mode=True 时将公式中的 floor 改为 ceil；起点位于左侧 padding 或输入内的
          窗口可以越界，从右侧 padding 区域开始的窗口会被忽略。
        - 索引是每个 (N, C) 样本的空间维展平索引，即 (d*H_in+h)*W_in+w，
          不含 batch 和通道偏移。
    """

    def __init__(self, kernel_size, stride=None, padding=0, dilation=1,
                 return_indices=False, ceil_mode=False):
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.ceil_mode = ceil_mode
        self.return_indices = return_indices

    def forward(self, input):
        return max_pool3d(input, self.kernel_size, self.stride, self.padding,
                         self.dilation, self.ceil_mode, self.return_indices)

    def extra_repr(self):
        return (
            f'kernel_size={self.kernel_size}, stride={self.stride}, '
            f'padding={self.padding}, dilation={self.dilation}, '
            f'ceil_mode={self.ceil_mode}'
        )


# ==================== 平均池化模块 ====================

class AvgPool1d(Module):
    """在一维滑动窗口内计算平均值。

    Args:
        kernel_size (int or tuple): 池化窗口长度。
        stride (int or tuple, optional): 步长，默认为 kernel_size。
        padding (int, optional): 两侧的隐式零填充大小，默认为 0。
        ceil_mode (bool, optional): 是否以 ceil 代替 floor 计算输出长度，默认为 False。
        count_include_pad (bool, optional): 平均分母是否包含显式零填充，默认为 True。

    Shape:
        - Input: (N, C, L_in) 或 (C, L_in)。
        - Output: 对应为 (N, C, L_out) 或 (C, L_out)。

    Examples::

        >>> m = AvgPool1d(kernel_size=3, stride=2, padding=1)
        >>> output = m(adnn.randn(4, 16, 100))
        >>> print(output.shape)  # (4, 16, 50)

    Note:
        - 平均池化不使用 dilation；L_out = floor((L_in + 2*p - k)/s + 1)。
        - ceil_mode=True 时将公式中的 floor 改为 ceil；起点位于左侧 padding 或输入内的
          窗口可以越界，从右侧 padding 区域开始的窗口会被忽略。
        - count_include_pad=True 时，用户指定的显式零填充计入平均分母；False 时仅对
          窗口内的有效输入求平均。ceil_mode 为凑齐窗口添加的隐式末尾填充不计入分母。
    """

    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False,
                 count_include_pad=True):
        super().__init__()

        self.kernel_size = _ntuple(kernel_size, 1)
        self.stride = _ntuple(stride, 1) if stride is not None else self.kernel_size
        self.padding = _ntuple(padding, 1)
        self.ceil_mode = ceil_mode
        self.count_include_pad = count_include_pad

    def forward(self, input):
        return avg_pool1d(input, self.kernel_size, self.stride, self.padding,
                         self.ceil_mode, self.count_include_pad)

    def extra_repr(self):
        return f'kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}'


class AvgPool2d(Module):
    """在二维滑动窗口内计算平均值。

    Args:
        kernel_size (int or tuple): 池化窗口大小；整数表示两个维度相同。
        stride (int or tuple, optional): 步长，默认为 kernel_size。
        padding (int or tuple, optional): 各维两侧的隐式零填充大小，默认为 0。
        ceil_mode (bool, optional): 是否以 ceil 代替 floor 计算输出尺寸，默认为 False。
        count_include_pad (bool, optional): 平均分母是否包含显式零填充，默认为 True。
        divisor_override (int, optional): 自定义平均除数，默认为 None。

    Shape:
        - Input: (N, C, H_in, W_in) 或 (C, H_in, W_in)。
        - Output: 对应为 (N, C, H_out, W_out) 或 (C, H_out, W_out)。

    Examples::

        >>> m = AvgPool2d(kernel_size=2, stride=2)
        >>> output = m(adnn.randn(4, 64, 32, 32))
        >>> print(output.shape)  # (4, 64, 16, 16)

    Note:
        - 平均池化不使用 dilation；每个空间维 X（H、W）均满足
          X_out = floor((X_in + 2*p - k)/s + 1)。
        - ceil_mode=True 时将公式中的 floor 改为 ceil；起点位于左侧 padding 或输入内的
          窗口可以越界，从右侧 padding 区域开始的窗口会被忽略。
        - 未指定 divisor_override 时，count_include_pad=True 将显式零填充计入平均分母，
          False 则仅对窗口内的有效输入求平均；ceil_mode 为凑齐窗口添加的隐式末尾填充
          不计入分母。
        - divisor_override 指定后直接作为平均除数，不能为 0。
    """

    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False,
                 count_include_pad=True, divisor_override=None):
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.ceil_mode = ceil_mode
        self.count_include_pad = count_include_pad
        self.divisor_override = divisor_override

    def forward(self, input):
        return avg_pool2d(input, self.kernel_size, self.stride, self.padding,
                         self.ceil_mode, self.count_include_pad, self.divisor_override)

    def extra_repr(self):
        return f'kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}'


class AvgPool3d(Module):
    """在三维滑动窗口内计算平均值。

    Args:
        kernel_size (int or tuple): 池化窗口大小；整数表示三个维度相同。
        stride (int or tuple, optional): 步长，默认为 kernel_size。
        padding (int or tuple, optional): 各维两侧的隐式零填充大小，默认为 0。
        ceil_mode (bool, optional): 是否以 ceil 代替 floor 计算输出尺寸，默认为 False。
        count_include_pad (bool, optional): 平均分母是否包含显式零填充，默认为 True。
        divisor_override (int, optional): 自定义平均除数，默认为 None。

    Shape:
        - Input: (N, C, D_in, H_in, W_in) 或 (C, D_in, H_in, W_in)。
        - Output: 对应为 (N, C, D_out, H_out, W_out) 或 (C, D_out, H_out, W_out)。

    Examples::

        >>> m = AvgPool3d(kernel_size=2, stride=2)
        >>> output = m(adnn.randn(4, 32, 16, 32, 32))
        >>> print(output.shape)  # (4, 32, 8, 16, 16)

    Note:
        - 平均池化不使用 dilation；每个空间维 X（D、H、W）均满足
          X_out = floor((X_in + 2*p - k)/s + 1)。
        - ceil_mode=True 时将公式中的 floor 改为 ceil；起点位于左侧 padding 或输入内的
          窗口可以越界，从右侧 padding 区域开始的窗口会被忽略。
        - 未指定 divisor_override 时，count_include_pad=True 将显式零填充计入平均分母，
          False 则仅对窗口内的有效输入求平均；ceil_mode 为凑齐窗口添加的隐式末尾填充
          不计入分母。
        - divisor_override 指定后直接作为平均除数，不能为 0。
    """

    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False,
                 count_include_pad=True, divisor_override=None):
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.ceil_mode = ceil_mode
        self.count_include_pad = count_include_pad
        self.divisor_override = divisor_override

    def forward(self, input):
        return avg_pool3d(input, self.kernel_size, self.stride, self.padding,
                         self.ceil_mode, self.count_include_pad, self.divisor_override)

    def extra_repr(self):
        return f'kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}'


class AdaptiveAvgPool1d(Module):
    """将一维输入自适应平均池化到指定长度。

    Args:
        output_size (int, list or tuple): 目标输出长度；list/tuple 的长度须为 1。

    Shape:
        - Input: (N, C, L_in) 或 (C, L_in)。
        - Output: 对应为 (N, C, L_out) 或 (C, L_out)。

    Examples::

        >>> m = AdaptiveAvgPool1d(output_size=5)
        >>> output = m(adnn.randn(8, 16, 100))
        >>> print(output.shape)  # (8, 16, 5)

    Note:
        - 对输出索引 i，start=floor(i*L_in/L_out)，end=ceil((i+1)*L_in/L_out)，
          对半开区间 [start, end) 求平均。
        - output_size 可以为 0，返回零长度输出；其 backward 与 PyTorch 一样不受支持，
          会报错。
    """

    def __init__(self, output_size: int | None | tuple[int | None, ...]):
        super().__init__()
        self.output_size = output_size

    def forward(self, input):
        return adaptive_avg_pool1d(input, self.output_size)

    def extra_repr(self) -> str:
        return f'output_size={self.output_size}'


class AdaptiveAvgPool2d(Module):
    """将二维输入自适应平均池化到指定空间尺寸。

    Args:
        output_size (int, list or tuple): 目标空间尺寸。整数应用于两个空间维；
            长度为 2 的 list/tuple 逐维指定，其中 None 表示继承对应输入维。

    Shape:
        - Input: (N, C, H_in, W_in) 或 (C, H_in, W_in)。
        - Output: 对应为 (N, C, H_out, W_out) 或 (C, H_out, W_out)。

    Examples::

        >>> m = AdaptiveAvgPool2d(output_size=(7, 7))
        >>> output = m(adnn.randn(8, 16, 32, 32))
        >>> print(output.shape)  # (8, 16, 7, 7)

    Note:
        - 每个空间维独立计算：对输出索引 i 及该维输入/输出长度 L_in/L_out，
          start=floor(i*L_in/L_out)，end=ceil((i+1)*L_in/L_out)，在各维
          [start, end) 界定的区域上求平均。
        - 目标空间维可以为 0，返回含零长度维的输出；其 backward 与 PyTorch 一样
          不受支持，会报错。
    """

    def __init__(self, output_size: int | None | tuple[int | None, ...]):
        super().__init__()
        self.output_size = output_size

    def forward(self, input):
        return adaptive_avg_pool2d(input, self.output_size)

    def extra_repr(self) -> str:
        return f'output_size={self.output_size}'


class AdaptiveAvgPool3d(Module):
    """将三维输入自适应平均池化到指定空间尺寸。

    Args:
        output_size (int, list or tuple): 目标空间尺寸。整数应用于三个空间维；
            长度为 3 的 list/tuple 逐维指定，其中 None 表示继承对应输入维。

    Shape:
        - Input: (N, C, D_in, H_in, W_in) 或 (C, D_in, H_in, W_in)。
        - Output: 对应为 (N, C, D_out, H_out, W_out) 或 (C, D_out, H_out, W_out)。

    Examples::

        >>> m = AdaptiveAvgPool3d(output_size=(4, 4, 4))
        >>> output = m(adnn.randn(2, 8, 16, 32, 32))
        >>> print(output.shape)  # (2, 8, 4, 4, 4)

    Note:
        - 每个空间维独立计算：对输出索引 i 及该维输入/输出长度 L_in/L_out，
          start=floor(i*L_in/L_out)，end=ceil((i+1)*L_in/L_out)，在各维
          [start, end) 界定的区域上求平均。
        - 目标空间维可以为 0，返回含零长度维的输出；其 backward 与 PyTorch 一样
          不受支持，会报错。
    """

    def __init__(self, output_size: int | None | tuple[int | None, ...]):
        super().__init__()
        self.output_size = output_size

    def forward(self, input):
        return adaptive_avg_pool3d(input, self.output_size)

    def extra_repr(self) -> str:
        return f'output_size={self.output_size}'


class AdaptiveMaxPool1d(Module):
    """将一维输入自适应最大池化到指定长度。

    Args:
        output_size (int, list or tuple): 目标输出长度；list/tuple 的长度须为 1。
        return_indices (bool, optional): 是否同时返回最大值索引，默认为 False。

    Shape:
        - Input: (N, C, L_in) 或 (C, L_in)。
        - Output: 对应为 (N, C, L_out) 或 (C, L_out)。
        - Indices: 与 Output 形状相同；仅 return_indices=True 时返回。

    Examples::

        >>> m = AdaptiveMaxPool1d(output_size=5, return_indices=True)
        >>> output, indices = m(adnn.randn(8, 16, 100))
        >>> print(output.shape, indices.shape)  # (8, 16, 5) (8, 16, 5)

    Note:
        - 对输出索引 i，start=floor(i*L_in/L_out)，end=ceil((i+1)*L_in/L_out)，
          对半开区间 [start, end) 求最大值。
        - 索引是每个 (N, C) 样本的空间维展平索引，不含 batch 和通道偏移。
        - output_size 可以为 0，返回零长度输出；其 backward 与 PyTorch 一样不受支持，
          会报错。
    """

    def __init__(self, output_size: int | None | tuple[int | None, ...], return_indices: bool = False):
        super().__init__()
        self.output_size = output_size
        self.return_indices = return_indices

    def forward(self, input):
        return adaptive_max_pool1d(input, self.output_size, self.return_indices)

    def extra_repr(self) -> str:
        return f'output_size={self.output_size}'


class AdaptiveMaxPool2d(Module):
    """将二维输入自适应最大池化到指定空间尺寸。

    Args:
        output_size (int, list or tuple): 目标空间尺寸。整数应用于两个空间维；
            长度为 2 的 list/tuple 逐维指定，其中 None 表示继承对应输入维。
        return_indices (bool, optional): 是否同时返回最大值索引，默认为 False。

    Shape:
        - Input: (N, C, H_in, W_in) 或 (C, H_in, W_in)。
        - Output: 对应为 (N, C, H_out, W_out) 或 (C, H_out, W_out)。
        - Indices: 与 Output 形状相同；仅 return_indices=True 时返回。

    Examples::

        >>> m = AdaptiveMaxPool2d(output_size=(7, 7), return_indices=True)
        >>> output, indices = m(adnn.randn(8, 16, 32, 32))
        >>> print(output.shape, indices.shape)  # (8, 16, 7, 7) (8, 16, 7, 7)

    Note:
        - 每个空间维独立计算：对输出索引 i 及该维输入/输出长度 L_in/L_out，
          start=floor(i*L_in/L_out)，end=ceil((i+1)*L_in/L_out)，在各维
          [start, end) 界定的区域上求最大值。
        - 索引是每个 (N, C) 样本的空间维展平索引，即 h*W_in+w，不含 batch 和通道偏移。
        - 目标空间维可以为 0，返回含零长度维的输出；其 backward 与 PyTorch 一样
          不受支持，会报错。
    """

    def __init__(self, output_size: int | None | tuple[int | None, ...], return_indices: bool = False):
        super().__init__()
        self.output_size = output_size
        self.return_indices = return_indices

    def forward(self, input):
        return adaptive_max_pool2d(input, self.output_size, self.return_indices)

    def extra_repr(self) -> str:
        return f'output_size={self.output_size}'


class AdaptiveMaxPool3d(Module):
    """将三维输入自适应最大池化到指定空间尺寸。

    Args:
        output_size (int, list or tuple): 目标空间尺寸。整数应用于三个空间维；
            长度为 3 的 list/tuple 逐维指定，其中 None 表示继承对应输入维。
        return_indices (bool, optional): 是否同时返回最大值索引，默认为 False。

    Shape:
        - Input: (N, C, D_in, H_in, W_in) 或 (C, D_in, H_in, W_in)。
        - Output: 对应为 (N, C, D_out, H_out, W_out) 或 (C, D_out, H_out, W_out)。
        - Indices: 与 Output 形状相同；仅 return_indices=True 时返回。

    Examples::

        >>> m = AdaptiveMaxPool3d(output_size=(4, 4, 4), return_indices=True)
        >>> output, indices = m(adnn.randn(2, 8, 16, 32, 32))
        >>> print(output.shape, indices.shape)  # (2, 8, 4, 4, 4) (2, 8, 4, 4, 4)

    Note:
        - 每个空间维独立计算：对输出索引 i 及该维输入/输出长度 L_in/L_out，
          start=floor(i*L_in/L_out)，end=ceil((i+1)*L_in/L_out)，在各维
          [start, end) 界定的区域上求最大值。
        - 索引是每个 (N, C) 样本的空间维展平索引，即 (d*H_in+h)*W_in+w，
          不含 batch 和通道偏移。
        - 目标空间维可以为 0，返回含零长度维的输出；其 backward 与 PyTorch 一样
          不受支持，会报错。
    """

    def __init__(self, output_size: int | None | tuple[int | None, ...], return_indices: bool = False):
        super().__init__()
        self.output_size = output_size
        self.return_indices = return_indices

    def forward(self, input):
        return adaptive_max_pool3d(input, self.output_size, self.return_indices)

    def extra_repr(self) -> str:
        return f'output_size={self.output_size}'
