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
adnn Library Vision Module: Image Transforms

This module provides various image transformation functions for data augmentation
and preprocessing, designed to work with the adnn automatic differentiation
framework. The transforms are compatible with PyTorch's torchvision.transforms
API and adapted to work with the adnn TN (Tensor) data structure.

Main features:
    - Basic transformations: Cropping, flipping, rotation, resizing, etc.
    - Color transformations: Brightness, contrast, saturation adjustments
    - Data augmentation: Random transformations, normalization, etc.
    - Tensor transformations: Conversion between PIL images, NumPy arrays, and TN tensors
    - Composable transformations: Chain multiple transforms together

Usage examples:
    >>> import adnn.vision.transforms as transforms
    >>> transform = transforms.Compose([
    ...     transforms.Resize((256, 256)),
    ...     transforms.RandomHorizontalFlip(),
    ...     transforms.ToTensor(),
    ...     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ... ])
    >>> transformed_image = transform(original_image)

Using this module, you can create flexible data preprocessing pipelines for
computer vision tasks, enhance your training data with various augmentation
techniques, and seamlessly integrate with the adnn framework for building
and training computer vision models.
"""

from __future__ import annotations
import random
import math
import numbers
import sys
import warnings
from collections.abc import Sequence
from typing import Callable, Any
from enum import Enum
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
from ..core import as_tensor, TN, get_default_dtype

# 处理PIL库版本兼容性问题
try:
    # 对于较新版本的PIL (Pillow >= 10.0)
    from PIL.Image import Resampling as PilResampling
    BILINEAR = PilResampling.BILINEAR
    NEAREST = PilResampling.NEAREST
    LANCZOS = PilResampling.LANCZOS
    BICUBIC = PilResampling.BICUBIC
except ImportError:
    # 对于旧版本的PIL
    PilResampling = None  # type: ignore
    BILINEAR = Image.BILINEAR  # type: ignore
    NEAREST = Image.NEAREST  # type: ignore
    LANCZOS = Image.LANCZOS  # type: ignore
    BICUBIC = Image.BICUBIC  # type: ignore

# 定义其他常用常量
FLIP_LEFT_RIGHT = Image.FLIP_LEFT_RIGHT  # type: ignore
FLIP_TOP_BOTTOM = Image.FLIP_TOP_BOTTOM  # type: ignore


class InterpolationMode(Enum):
    """插值模式枚举类
    
    定义图像变换中使用的插值方法，与torchvision.transforms.InterpolationMode兼容。
    
    成员:
        NEAREST: 最近邻插值 - 最快的插值方法，但质量较低
        NEAREST_EXACT: 精确最近邻插值 - 与OpenCV的INTER_NEAREST行为一致
        BILINEAR: 双线性插值 - 默认插值方法，质量和速度的平衡
        BICUBIC: 双三次插值 - 质量较高，但速度较慢
        BOX: 盒式滤波 - 用于缩小图像
        HAMMING: Hamming窗滤波 - 用于缩小图像
        LANCZOS: Lanczos滤波 - 质量最高，但速度最慢
    """
    NEAREST = "nearest"
    NEAREST_EXACT = "nearest-exact"
    BILINEAR = "bilinear"
    BICUBIC = "bicubic"
    BOX = "box"
    HAMMING = "hamming"
    LANCZOS = "lanczos"


def _interpolation_mode_to_pil(mode: InterpolationMode) -> int:
    """将InterpolationMode转换为PIL的插值常量"""
    mapping = {
        InterpolationMode.NEAREST: 0,
        InterpolationMode.NEAREST_EXACT: 0,
        InterpolationMode.BILINEAR: BILINEAR,
        InterpolationMode.BICUBIC: BICUBIC,
        InterpolationMode.BOX: 4,
        InterpolationMode.HAMMING: 5,
        InterpolationMode.LANCZOS: LANCZOS,
    }
    if not isinstance(mode, InterpolationMode):
        raise ValueError(f'Unsupported interpolation mode: {mode}')
    return mapping[mode]


def _normalize_interpolation(mode: InterpolationMode | int) -> InterpolationMode:
    """接受本模块枚举及旧版PIL整数插值参数。"""
    if isinstance(mode, InterpolationMode):
        return mode
    if isinstance(mode, int):
        mapping = {
            0: InterpolationMode.NEAREST,
            2: InterpolationMode.BILINEAR,
            3: InterpolationMode.BICUBIC,
            4: InterpolationMode.BOX,
            5: InterpolationMode.HAMMING,
            1: InterpolationMode.LANCZOS,
        }
        if mode in mapping:
            return mapping[mode]
    raise ValueError(f'Unsupported interpolation mode: {mode}')


def _setup_size(size: Any, error_msg: str) -> tuple[int, int]:
    if isinstance(size, numbers.Number):
        return int(size), int(size)
    if isinstance(size, Sequence) and len(size) == 1:
        return size[0], size[0]
    if len(size) != 2:
        raise ValueError(error_msg)
    return size[0], size[1]


def _check_sequence_input(value: Any, name: str, req_sizes: tuple[int, ...]) -> None:
    sizes = str(req_sizes[0]) if len(req_sizes) == 1 else ' or '.join(str(s) for s in req_sizes)
    if not isinstance(value, Sequence):
        raise TypeError(f'{name} should be a sequence of length {sizes}.')
    if len(value) not in req_sizes:
        raise ValueError(f'{name} should be a sequence of length {sizes}.')


def _setup_angle(value: Any, name: str, req_sizes: tuple[int, ...] = (2,)) -> list[float]:
    if isinstance(value, numbers.Number):
        if value < 0:
            raise ValueError(f'If {name} is a single number, it must be positive.')
        value = [-value, value]
    else:
        _check_sequence_input(value, name, req_sizes)
    return [float(v) for v in value]


def _check_fill(fill: Any) -> Any:
    if fill is None:
        return 0
    if not isinstance(fill, (Sequence, numbers.Number)):
        raise TypeError('Fill should be either a sequence or a number.')
    return fill


def _parse_pil_fill(fill: Any, img: Image.Image) -> Any:
    """按torchvision的PIL路径扩展并校验填充值。"""
    channels = len(img.getbands())
    if fill is None:
        fill = 0
    if isinstance(fill, numbers.Number) and channels > 1:
        fill = (fill,) * channels
    if isinstance(fill, (list, tuple)):
        if len(fill) == 1:
            fill = fill * channels
        elif len(fill) != channels:
            raise ValueError("The number of elements in 'fill' does not match the number of channels of the image")
        fill = tuple(fill)
    if img.mode != 'F':
        fill = tuple(int(v) for v in fill) if isinstance(fill, tuple) else int(fill)
    return fill


def _pil_from_array(array: np.ndarray, mode: str | None = None) -> Image.Image:
    """兼容 Pillow 12+：避免 mode 参数触发 dtype 转换弃用告警。"""
    array = np.ascontiguousarray(array)
    if mode == 'I;16' and array.dtype == np.int16:
        array = array.view(np.uint16 if sys.byteorder == 'little' else np.dtype('>u2'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        image = Image.fromarray(array)
        if mode is None or image.mode == mode:
            return image
        return Image.fromarray(array, mode=mode)


def _get_image_hw(img: Any) -> tuple[int, int]:
    if isinstance(img, Image.Image):
        return img.size[1], img.size[0]
    if isinstance(img, TN):
        if img.ndim < 3:
            raise ValueError(f'Expected image tensor with at least 3 dimensions, got {img.ndim}')
        return int(img.shape[-2]), int(img.shape[-1])
    raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')


def _normalize_pad_padding(padding: Any) -> tuple[int, int, int, int]:
    """返回 (left, top, right, bottom)。"""
    if isinstance(padding, list):
        padding = tuple(padding)
    if isinstance(padding, tuple) and len(padding) == 1:
        padding = padding[0]
    if isinstance(padding, numbers.Number):
        value = int(padding)
        return value, value, value, value
    if len(padding) == 2:
        return int(padding[0]), int(padding[1]), int(padding[0]), int(padding[1])
    return int(padding[0]), int(padding[1]), int(padding[2]), int(padding[3])


def _split_channel_fill(fill: Any, channels: int) -> list:
    if fill is None or isinstance(fill, numbers.Number):
        return [fill] * channels
    values = list(fill)
    if len(values) == 1:
        return values * channels
    if len(values) != channels:
        raise ValueError("The number of elements in 'fill' does not match the number of channels of the image")
    return values


def _tn_apply_planes(img: TN, plane_fn: Callable, fill: Any = None) -> TN:
    """TN 图像逐通道应用 PIL 平面运算，支持前导批量维并保持 dtype 值域。

    plane_fn(pil_plane, parsed_fill) 接收单通道 PIL 平面（uint8 为 L，浮点为 F）。
    """
    array = img.detach().cpu().numpy()
    leading = array.shape[:-3]
    channels, height, width = array.shape[-3:]
    dtype = np.dtype(img.dtype)
    is_float = dtype.kind == 'f'
    if not is_float and dtype != np.uint8:
        raise TypeError(f'Unsupported image tensor dtype: {dtype}')
    fill_values = _split_channel_fill(fill, channels)
    items = array.reshape(-1, channels, height, width)
    outputs = []
    for item in items:
        planes = []
        for ch in range(channels):
            if is_float:
                plane = Image.fromarray(np.ascontiguousarray(item[ch].astype(np.float32)), mode='F')
            else:
                plane = Image.fromarray(np.ascontiguousarray(item[ch]))
            parsed_fill = _parse_pil_fill(fill_values[ch], plane)
            out = plane_fn(plane, parsed_fill)
            plane_array = np.asarray(out).astype(dtype, copy=False)
            planes.append(plane_array)
        outputs.append(np.stack(planes))
    out_h, out_w = outputs[0].shape[-2:]
    stacked = np.stack(outputs).reshape(leading + (channels, out_h, out_w))
    return as_tensor(stacked, device=img.device)


def _resize_output_size(image_size: tuple[int, int], size: Any,
                        max_size: int | None = None) -> tuple[int, int]:
    """按 torchvision 规则计算 (new_h, new_w)。"""
    height, width = image_size
    short, long = (width, height) if width <= height else (height, width)
    if isinstance(size, numbers.Number):
        size = [size]
    if max_size is not None and len(size) != 1:
        raise ValueError('max_size should only be passed if size specifies the length of the '
                         'smaller edge, i.e. size should be an int or a sequence of length 1')
    if len(size) == 1:
        requested_new_short = int(size[0])
        new_short, new_long = requested_new_short, int(requested_new_short * long / short)
        if max_size is not None:
            if max_size <= requested_new_short:
                raise ValueError(f'max_size = {max_size} must be strictly greater than the requested '
                                 f'size for the smaller edge size = {size}')
            if new_long > max_size:
                new_short, new_long = int(max_size * new_short / new_long), int(max_size)
        new_w, new_h = (new_short, new_long) if width <= height else (new_long, new_short)
    else:
        new_h, new_w = int(size[0]), int(size[1])
    return new_h, new_w


def _pad_array(array: np.ndarray, padding: tuple[int, int, int, int],
               mode: str = 'constant', fill: Any = 0) -> np.ndarray:
    """在 (..., C, H, W) 数组上按 torchvision 语义执行填充与负边界裁剪。"""
    left, top, right, bottom = padding
    crop_left, crop_top = max(-left, 0), max(-top, 0)
    crop_right, crop_bottom = max(-right, 0), max(-bottom, 0)
    height, width = array.shape[-2], array.shape[-1]
    if crop_left or crop_top or crop_right or crop_bottom:
        array = array[..., crop_top:height - crop_bottom if crop_bottom else height,
                      crop_left:width - crop_right if crop_right else width]
    left, top = max(left, 0), max(top, 0)
    right, bottom = max(right, 0), max(bottom, 0)
    pad_width = [(0, 0)] * (array.ndim - 2) + [(top, bottom), (left, right)]
    if mode == 'constant':
        channels = array.shape[-3]
        values = np.asarray(fill)
        if values.ndim == 0 or values.size == 1:
            return np.pad(array, pad_width, mode='constant', constant_values=values.reshape(-1)[0].item())
        values = values.reshape(-1)
        if values.size != channels:
            raise ValueError("The number of elements in 'fill' does not match the number of channels of the image")
        planes = [np.pad(array[..., ch, :, :], [(top, bottom), (left, right)],
                         mode='constant', constant_values=values[ch].item())
                  for ch in range(channels)]
        return np.stack(planes, axis=-3)
    np_mode = {'edge': 'edge', 'reflect': 'reflect', 'symmetric': 'symmetric'}[mode]
    return np.pad(array, pad_width, mode=np_mode)


def _tn_crop(img: TN, top: int, left: int, height: int, width: int) -> TN:
    array = img.detach().cpu().numpy()
    return as_tensor(array[..., top:top + height, left:left + width], device=img.device)


def _array_chw_to_pil(pixels: np.ndarray) -> Image.Image:
    channels = pixels.shape[0]
    if channels == 1:
        return Image.fromarray(np.ascontiguousarray(pixels[0]))
    hwc = np.ascontiguousarray(pixels.transpose(1, 2, 0))
    if channels == 2:
        return Image.fromarray(hwc, mode='LA')
    if channels == 3:
        return Image.fromarray(hwc)
    if channels == 4:
        return Image.fromarray(hwc, mode='RGBA')
    raise ValueError(f'Unsupported number of channels: {channels}')


def _pil_to_chw(pil: Image.Image) -> np.ndarray:
    array = np.asarray(pil)
    if array.ndim == 2:
        return array[None]
    return array.transpose(2, 0, 1)


def _tn_apply_image(img: TN, fn: Callable) -> TN:
    """TN 图像逐样本转换为 PIL 执行整图运算，支持前导批量维。"""
    array = img.detach().cpu().numpy()
    leading = array.shape[:-3]
    channels, height, width = array.shape[-3:]
    dtype = np.dtype(img.dtype)
    is_float = dtype.kind == 'f'
    if not is_float and dtype != np.uint8:
        raise TypeError(f'Unsupported image tensor dtype: {dtype}')
    items = array.reshape(-1, channels, height, width)
    outputs = []
    for item in items:
        if is_float:
            pixels = np.clip(np.rint(item.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
        else:
            pixels = item
        pil = fn(_array_chw_to_pil(pixels))
        out = _pil_to_chw(pil).astype(dtype, copy=False)
        if is_float:
            out = (out.astype(np.float32) / 255.0).astype(dtype)
        outputs.append(out)
    out_c = outputs[0].shape[0]
    out_h, out_w = outputs[0].shape[1:]
    stacked = np.stack(outputs).reshape(leading + (out_c, out_h, out_w))
    return as_tensor(stacked, device=img.device)


def _tn_max_value(dtype: Any) -> float:
    return 1.0 if np.dtype(dtype).kind == 'f' else float(np.iinfo(dtype).max)


def _tn_validate_image(img: TN, allowed_channels: tuple[int, ...] = (1, 3)) -> None:
    if img.ndim < 3:
        raise TypeError(f'Input image tensor should have at least 3 dimensions, but found {img.ndim}')
    if img.shape[-3] not in allowed_channels:
        raise TypeError(f'Input image tensor permitted channel values are {list(allowed_channels)}, '
                        f'but found {img.shape[-3]}')


def _tn_rgb_to_gray(array: np.ndarray, quantize_dtype: Any = None) -> np.ndarray:
    gray = 0.2989 * array[..., 0, :, :] + 0.5870 * array[..., 1, :, :] + 0.1140 * array[..., 2, :, :]
    if quantize_dtype is not None:
        gray = np.clip(gray, 0, _tn_max_value(quantize_dtype)).astype(quantize_dtype).astype(np.float32)
    return gray


def _tn_blend_array(array: np.ndarray, other: np.ndarray, ratio: float, bound: float) -> np.ndarray:
    return np.clip(ratio * array + (1.0 - ratio) * other, 0, bound)


def _tn_adjust_hue(img: TN, hue_factor: float) -> TN:
    """按 torchvision 张量路径（RGB<->HSV 浮点变换）调整色相。"""
    array = img.detach().cpu().numpy()
    dtype = np.dtype(img.dtype)
    if dtype == np.uint8:
        values = array.astype(np.float32) / np.float32(255.0)
    elif dtype.kind == 'f':
        values = array.astype(np.float32)
    else:
        raise TypeError(f'Unsupported image tensor dtype: {dtype}')

    r, g, b = values[..., 0, :, :], values[..., 1, :, :], values[..., 2, :, :]
    maxc = np.max(values, axis=-3)
    minc = np.min(values, axis=-3)
    eqc = maxc == minc
    cr = maxc - minc
    ones = np.ones_like(maxc)
    s = cr / np.where(eqc, ones, maxc)
    cr_divisor = np.where(eqc, ones, cr)
    rc = (maxc - r) / cr_divisor
    gc = (maxc - g) / cr_divisor
    bc = (maxc - b) / cr_divisor
    hr = (maxc == r) * (bc - gc)
    hg = ((maxc == g) & (maxc != r)) * (2.0 + rc - bc)
    hb = ((maxc != g) & (maxc != r)) * (4.0 + gc - rc)
    h = np.fmod((hr + hg + hb) / 6.0 + 1.0, 1.0)
    h = (h + hue_factor) % 1.0

    i = np.floor(h * 6.0)
    f = (h * 6.0) - i
    i = i.astype(np.int32) % 6
    v = maxc
    p = np.clip(v * (1.0 - s), 0.0, 1.0)
    q = np.clip(v * (1.0 - s * f), 0.0, 1.0)
    t = np.clip(v * (1.0 - s * (1.0 - f)), 0.0, 1.0)
    out_r = np.select([i == 0, i == 1, i == 2, i == 3, i == 4], [v, q, p, p, t], v)
    out_g = np.select([i == 0, i == 1, i == 2, i == 3, i == 4], [t, v, v, q, p], p)
    out_b = np.select([i == 0, i == 1, i == 2, i == 3, i == 4], [p, p, t, v, v], q)
    rgb = np.stack([out_r, out_g, out_b], axis=-3)
    if dtype == np.uint8:
        rgb = np.clip(rgb * np.float32(255.999), 0, 255).astype(np.uint8)
    else:
        rgb = rgb.astype(dtype)
    return as_tensor(rgb, device=img.device)


def _get_inverse_affine_matrix(center: Sequence[float], angle: float, translate: Sequence[float],
                               scale: float, shear: Sequence[float]) -> list[float]:
    """计算PIL仿射变换所需的逆矩阵。"""
    rot = math.radians(angle)
    sx = math.radians(shear[0])
    sy = math.radians(shear[1])
    cx, cy = center
    tx, ty = translate

    a = math.cos(rot - sy) / math.cos(sy)
    b = -math.cos(rot - sy) * math.tan(sx) / math.cos(sy) - math.sin(rot)
    c = math.sin(rot - sy) / math.cos(sy)
    d = -math.sin(rot - sy) * math.tan(sx) / math.cos(sy) + math.cos(rot)

    matrix = [d / scale, -b / scale, 0.0, -c / scale, a / scale, 0.0]
    matrix[2] += matrix[0] * (-cx - tx) + matrix[1] * (-cy - ty)
    matrix[5] += matrix[3] * (-cx - tx) + matrix[4] * (-cy - ty)
    matrix[2] += cx
    matrix[5] += cy
    return matrix


class Transform:
    """所有变换类的基类
    
    所有变换类都应该继承这个基类，并实现__call__方法。
    """
    
    def __call__(self, img: Any) -> Any:
        """执行变换
        
        Args:
            img: 输入图像，可以是PIL图像、NumPy数组或TN张量
            
        Returns:
            变换后的图像
        """
        raise NotImplementedError
    
    def __repr__(self) -> str:
        return self.__class__.__name__ + '()'


class Compose(Transform):
    """将多个变换组合成一个变换
    
    Args:
        transforms (list of Transform objects): 要组合的变换列表
        
    Example:
        >>> transforms.Compose([
        ...     transforms.CenterCrop(10),
        ...     transforms.ToTensor(),
        ... ])
    """
    
    def __init__(self, transforms: list[Callable]) -> None:
        self.transforms = transforms
    
    def __call__(self, img: Any) -> Any:
        for t in self.transforms:
            img = t(img)
        return img
    
    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += '\n    {0}'.format(t)
        format_string += '\n)'
        return format_string


class RandomTransforms(Transform):
    """随机变换工具基类，对齐 torchvision.transforms.transforms.RandomTransforms。"""

    def __init__(self, transforms: Sequence[Callable]) -> None:
        self.transforms = transforms

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError()

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += '\n    {0}'.format(t)
        format_string += '\n)'
        return format_string


class RandomApply(Transform):
    """以给定概率随机应用一组变换。

    Args:
        transforms (sequence): 变换列表
        p (float): 应用概率，默认 0.5
    """

    def __init__(self, transforms: Sequence[Callable], p: float = 0.5) -> None:
        self.transforms = transforms
        self.p = p

    def __call__(self, img: Any) -> Any:
        if random.random() < self.p:
            for t in self.transforms:
                img = t(img)
        return img

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + '('
        format_string += f'\n    p={self.p}'
        for t in self.transforms:
            format_string += '\n    {0}'.format(t)
        format_string += '\n)'
        return format_string


class RandomChoice(RandomTransforms):
    """从变换列表中随机选择一个应用。"""

    def __init__(self, transforms: Sequence[Callable], p: Sequence[float] | None = None) -> None:
        super().__init__(transforms)
        if p is not None and not isinstance(p, Sequence):
            raise TypeError('Argument p should be a sequence')
        self.p = p

    def __call__(self, *args: Any) -> Any:
        t = random.choices(self.transforms, weights=self.p)[0]
        return t(*args)

    def __repr__(self) -> str:
        return f'{super().__repr__()}(p={self.p})'


class RandomOrder(RandomTransforms):
    """以随机顺序应用变换列表。"""

    def __call__(self, img: Any) -> Any:
        order = list(range(len(self.transforms)))
        random.shuffle(order)
        for i in order:
            img = self.transforms[i](img)
        return img


class PILToTensor(Transform):
    """将PIL图像转换为TN张量（不缩放）
    
    与ToTensor不同，PILToTensor不进行[0, 255]到[0.0, 1.0]的缩放。
    输出张量的数据类型与输入图像的数据类型一致。
    
    将PIL图像(H x W x C)转换为TN张量(C x H x W)。
    如果输入是灰度图像(H x W)，则输出张量形状为(1 x H x W)。
    
    Args:
        pic (PIL.Image): 要转换的PIL图像
        
    Returns:
        TN: 转换后的张量，值范围[0, 255]，类型为uint8或原始类型
        
    Example:
        >>> transform = transforms.PILToTensor()
        >>> tensor_img = transform(pil_image)  # 值在[0, 255]范围内
    """
    
    def __call__(self, pic: Image.Image) -> TN:
        if not isinstance(pic, Image.Image):
            raise TypeError(f'Input should be PIL.Image, got {type(pic)}')
        
        # 转换为numpy数组
        np_img = np.array(pic)
        
        # 处理不同维度的图像
        if np_img.ndim == 2:
            # 灰度图像，添加通道维度
            np_img = np_img[np.newaxis, :, :]
        elif np_img.ndim == 3:
            # 彩色图像，HWC -> CHW
            np_img = np_img.transpose(2, 0, 1)
        
        return as_tensor(np_img)
    
    def __repr__(self) -> str:
        return self.__class__.__name__ + '()'


class ToTensor(Transform):
    """将PIL图像或NumPy数组转换为TN张量
    
    将PIL图像(H x W x C)或NumPy数组(H x W x C)转换为TN张量(C x H x W)。
    如果输入是灰度图像(H x W)，则输出张量形状为(1 x H x W)。
    
    转换后的张量值会被缩放到[0.0, 1.0]范围内。
    """
    
    def __call__(self, pic: Any) -> TN:
        """
        Args:
            pic (PIL.Image or numpy.ndarray): 要转换的图像
            
        Returns:
            TN: 转换后的张量
        """
        if isinstance(pic, TN):
            return pic

        if isinstance(pic, np.ndarray):
            if pic.ndim not in (2, 3):
                raise ValueError(f'pic should be 2/3 dimensional. Got {pic.ndim} dimensions.')
            np_img = pic[:, :, None] if pic.ndim == 2 else pic
            np_img = np.ascontiguousarray(np_img.transpose(2, 0, 1))
        elif isinstance(pic, Image.Image):
            mode_to_dtype = {
                'I': np.int32,
                'I;16' if sys.byteorder == 'little' else 'I;16B': np.int16,
                'F': np.float32,
            }
            np_img = np.array(pic, mode_to_dtype.get(pic.mode, np.uint8), copy=True)
            if pic.mode == '1':
                # 与参考实现一致，在位图原始uint8值上执行乘法
                np_img = np_img * 255
            channels = len(pic.getbands())
            np_img = np_img.reshape(pic.size[1], pic.size[0], channels)
            np_img = np.ascontiguousarray(np_img.transpose(2, 0, 1))
        else:
            raise TypeError(f'pic should be PIL Image or ndarray. Got {type(pic)}')

        if np_img.dtype == np.uint8:
            return as_tensor(np_img, dtype=get_default_dtype()) / 255.0
        return as_tensor(np_img)
    
    def __repr__(self) -> str:
        return self.__class__.__name__ + '()'


class ToPILImage(Transform):
    """将TN张量或NumPy数组转换为PIL图像
    
    将TN张量(C x H x W)或NumPy数组(H x W x C)转换为PIL图像。
    张量值应该在[0.0, 1.0]范围内，会被缩放到[0, 255]。
    """
    
    def __init__(self, mode: str | None = None) -> None:
        self.mode = mode

    def __call__(self, pic: Any) -> Image.Image:
        if isinstance(pic, TN):
            if pic.ndim == 3:
                pic = pic.permute(1, 2, 0)
            np_pic = pic.detach().cpu().numpy()
        elif isinstance(pic, np.ndarray):
            np_pic = pic
        else:
            raise TypeError(f'pic should be Tensor or ndarray. Got {type(pic)}.')

        if np_pic.ndim == 2:
            np_pic = np_pic[:, :, None]
        if np_pic.ndim != 3:
            raise ValueError(f'pic should be 2/3 dimensional. Got {np_pic.ndim} dimensions.')
        if np_pic.shape[-1] > 4:
            raise ValueError(f'pic should not have > 4 channels. Got {np_pic.shape[-1]} channels.')
        if np_pic.shape[-1] == 0:
            raise ValueError('pic should have at least 1 channel.')

        mode = self.mode
        npimg = np_pic
        if np.issubdtype(npimg.dtype, np.floating) and mode != 'F':
            npimg = (npimg * 255).astype(np.uint8)

        channels = npimg.shape[2]
        if channels == 1:
            npimg = npimg[:, :, 0]
            expected_mode = None
            if npimg.dtype == np.uint8:
                expected_mode = 'L'
            elif npimg.dtype == np.int16:
                expected_mode = 'I;16' if sys.byteorder == 'little' else 'I;16B'
            elif npimg.dtype == np.int32:
                expected_mode = 'I'
            elif npimg.dtype == np.float32:
                expected_mode = 'F'
            if mode is not None and mode != expected_mode:
                raise ValueError(f'Incorrect mode ({mode}) supplied for input type {np.dtype}'
                                 f'. Should be {expected_mode}')
            mode = expected_mode
        elif channels == 2:
            permitted = ['LA']
            if mode is not None and mode not in permitted:
                raise ValueError(f'Only modes {permitted} are supported for 2D inputs')
            if mode is None and npimg.dtype == np.uint8:
                mode = 'LA'
        elif channels == 4:
            permitted = ['RGBA', 'CMYK', 'RGBX']
            if mode is not None and mode not in permitted:
                raise ValueError(f'Only modes {permitted} are supported for 4D inputs')
            if mode is None and npimg.dtype == np.uint8:
                mode = 'RGBA'
        else:
            permitted = ['RGB', 'YCbCr', 'HSV']
            if mode is not None and mode not in permitted:
                raise ValueError(f'Only modes {permitted} are supported for 3D inputs')
            if mode is None and npimg.dtype == np.uint8:
                mode = 'RGB'

        if mode is None:
            raise TypeError(f'Input type {npimg.dtype} is not supported')

        return _pil_from_array(npimg, mode)

    def __repr__(self) -> str:
        if self.mode is not None:
            return f'{self.__class__.__name__}(mode={self.mode})'
        return self.__class__.__name__ + '()'


class ConvertImageDtype(Transform):
    """将图像张量转换为指定的数据类型
    
    与ToTensor不同，这个变换只改变数据类型，不改变值的范围。
    适用于已经转换为张量的图像，需要改变其数据类型的场景。
    
    Args:
        dtype: 目标数据类型，如np.float32, np.float64, np.uint8等
        
    Example:
        >>> transform = transforms.ConvertImageDtype(np.float32)
        >>> float_tensor = transform(uint8_tensor)
    """
    
    def __init__(self, dtype: np.dtype) -> None:
        self.dtype = np.dtype(dtype)
    
    def __call__(self, tensor_obj: TN) -> TN:
        """
        Args:
            tensor_obj (TN): 输入张量
            
        Returns:
            TN: 转换数据类型后的张量
        """ 
        if not isinstance(tensor_obj, TN):
            raise TypeError(f'Input should be a TN tensor, got {type(tensor_obj)}')

        input_dtype = np.dtype(tensor_obj.dtype)
        output_dtype = self.dtype
        if input_dtype == output_dtype:
            return tensor_obj
        if input_dtype.kind not in 'fiu' or output_dtype.kind not in 'fiu':
            raise TypeError('Input and output dtypes should be floating point or integer')

        if input_dtype.kind == 'f':
            if output_dtype.kind == 'f':
                return tensor_obj.to(dtype=output_dtype)
            if ((input_dtype == np.dtype(np.float32) and output_dtype in (np.dtype(np.int32), np.dtype(np.int64)))
                    or (input_dtype == np.dtype(np.float64) and output_dtype == np.dtype(np.int64))):
                raise RuntimeError(f'The cast from {input_dtype} to {output_dtype} cannot be performed safely.')
            max_value = float(np.iinfo(output_dtype).max)
            return (tensor_obj * (max_value + 1.0 - 1e-3)).to(dtype=output_dtype)

        input_max = int(np.iinfo(input_dtype).max)
        if output_dtype.kind == 'f':
            return tensor_obj.to(dtype=output_dtype) / float(input_max)

        output_max = int(np.iinfo(output_dtype).max)
        if input_max > output_max:
            factor = (input_max + 1) // (output_max + 1)
            return (tensor_obj // factor).to(dtype=output_dtype)
        factor = (output_max + 1) // (input_max + 1)
        return tensor_obj.to(dtype=output_dtype) * factor

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(dtype={self.dtype})'


class Normalize(Transform):
    """使用均值和标准差标准化张量
    
    给定均值(mean)和标准差(std)，对张量进行标准化：
        output = (input - mean) / std
    
    Args:
        mean (sequence): 每个通道的均值
        std (sequence): 每个通道的标准差
        inplace (bool, optional): 是否原地操作。默认值：False
        
    Example:
        >>> transforms.Normalize(mean=[0.485, 0.456, 0.406],
        ...                      std=[0.229, 0.224, 0.225])
    """
    
    def __init__(self, mean: list[float], std: list[float], inplace: bool = False) -> None:
        self.mean = mean
        self.std = std
        self.inplace = inplace
    
    def __call__(self, tensor_obj: TN) -> TN:
        """
        Args:
            tensor_obj (TN): 要标准化的张量，形状为(... x C x H x W)
            
        Returns:
            TN: 标准化后的张量
        """
        if not isinstance(tensor_obj, TN):
            raise TypeError(f'Input should be a TN tensor, got {type(tensor_obj)}')
        if tensor_obj.dtype.kind != 'f':
            raise TypeError(f'Input tensor should be a float tensor. Got {tensor_obj.dtype}.')
        if tensor_obj.ndim < 3:
            raise ValueError(f'Expected tensor to be a tensor image of size (..., C, H, W). Got {tensor_obj.shape}')

        mean_array = np.asarray(self.mean, dtype=tensor_obj.dtype)
        std_array = np.asarray(self.std, dtype=tensor_obj.dtype)
        if np.any(std_array == 0):
            raise ValueError(f'std evaluated to zero after conversion to {tensor_obj.dtype}, leading to division by zero.')
        mean = as_tensor(mean_array, device=tensor_obj.device)
        std = as_tensor(std_array, device=tensor_obj.device)
        if mean.ndim == 1:
            mean = mean.reshape(-1, 1, 1)
        if std.ndim == 1:
            std = std.reshape(-1, 1, 1)

        result = tensor_obj if self.inplace else tensor_obj.clone()
        return result.sub_(mean).div_(std)
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(mean={self.mean}, std={self.std})'


class Resize(Transform):
    """调整PIL图像大小
    
    Args:
        size (int or tuple): 目标大小。如果是int，则较小边会被调整为该大小，
                           保持宽高比。如果是(h, w)，则直接调整为该大小。
        interpolation (int, optional): 插值方法。默认值：BILINEAR
        
    Example:
        >>> transforms.Resize(256)  # 较小边调整为256
        >>> transforms.Resize((256, 256))  # 直接调整为256x256
    """
    
    def __init__(self, size: int | Sequence[int],
                 interpolation: InterpolationMode | int = InterpolationMode.BILINEAR,
                 max_size: int | None = None, antialias: bool = True) -> None:
        if not isinstance(size, (int, Sequence)):
            raise TypeError(f'Size should be int or sequence. Got {type(size)}')
        if isinstance(size, Sequence) and len(size) not in (1, 2):
            raise ValueError('If size is a sequence, it should have 1 or 2 values')
        self.size = size
        self.interpolation = _normalize_interpolation(interpolation)
        self.max_size = max_size
        self.antialias = antialias

    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        image_h, image_w = _get_image_hw(img)
        new_h, new_w = _resize_output_size((image_h, image_w), self.size, self.max_size)
        if [image_h, image_w] == [new_h, new_w]:
            return img
        pil_interpolation = _interpolation_mode_to_pil(self.interpolation)
        if isinstance(img, TN):
            return _tn_apply_planes(img, lambda plane, fill: plane.resize((new_w, new_h), pil_interpolation))
        if self.antialias is False:
            warnings.warn('Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.')
        return img.resize((new_w, new_h), pil_interpolation)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(size={self.size}, '
                f'interpolation={self.interpolation.value}, max_size={self.max_size}, '
                f'antialias={self.antialias})')


class CenterCrop(Transform):
    """中心裁剪
    
    Args:
        size (int or tuple): 裁剪大小。如果是int，则裁剪为正方形(size, size)。
                           如果是(h, w)，则裁剪为该大小。
        
    Example:
        >>> transforms.CenterCrop(224)  # 裁剪为224x224
        >>> transforms.CenterCrop((224, 256))  # 裁剪为224x256
    """
    
    def __init__(self, size: int | Sequence[int]) -> None:
        self.size = _setup_size(size, 'Please provide only two dimensions (h, w) for size.')
    
    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        height, width = _get_image_hw(img)
        crop_height, crop_width = self.size
        if isinstance(img, TN):
            array = img.detach().cpu().numpy()
            if crop_width > width or crop_height > height:
                padding = (
                    (crop_width - width) // 2 if crop_width > width else 0,
                    (crop_height - height) // 2 if crop_height > height else 0,
                    (crop_width - width + 1) // 2 if crop_width > width else 0,
                    (crop_height - height + 1) // 2 if crop_height > height else 0,
                )
                array = _pad_array(array, padding, 'constant', 0)
                width, height = array.shape[-1], array.shape[-2]
                if crop_width == width and crop_height == height:
                    return as_tensor(array, device=img.device)
            left = int(round((width - crop_width) / 2.0))
            top = int(round((height - crop_height) / 2.0))
            return _tn_crop(as_tensor(array, device=img.device), top, left, crop_height, crop_width)

        if crop_width > width or crop_height > height:
            padding = (
                (crop_width - width) // 2 if crop_width > width else 0,
                (crop_height - height) // 2 if crop_height > height else 0,
                (crop_width - width + 1) // 2 if crop_width > width else 0,
                (crop_height - height + 1) // 2 if crop_height > height else 0,
            )
            img = Pad(padding, fill=0)(img)
            width, height = img.size
            if crop_width == width and crop_height == height:
                return img

        left = int(round((width - crop_width) / 2.0))
        top = int(round((height - crop_height) / 2.0))
        right = left + crop_width
        bottom = top + crop_height
        return img.crop((left, top, right, bottom))
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(size={self.size})'


class RandomHorizontalFlip(Transform):
    """随机水平翻转
    
    以给定的概率随机水平翻转图像。
    
    Args:
        p (float, optional): 翻转概率。默认值：0.5
    """
    
    def __init__(self, p: float = 0.5) -> None:
        self.p = p
    
    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        if random.random() < self.p:
            if isinstance(img, TN):
                return as_tensor(np.flip(img.detach().cpu().numpy(), axis=-1).copy(), device=img.device)
            return img.transpose(FLIP_LEFT_RIGHT)
        return img

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(p={self.p})'


class RandomVerticalFlip(Transform):
    """随机垂直翻转
    
    以给定的概率随机垂直翻转图像。
    
    Args:
        p (float, optional): 翻转概率。默认值：0.5
    """
    
    def __init__(self, p: float = 0.5) -> None:
        self.p = p
    
    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        if random.random() < self.p:
            if isinstance(img, TN):
                return as_tensor(np.flip(img.detach().cpu().numpy(), axis=-2).copy(), device=img.device)
            return img.transpose(FLIP_TOP_BOTTOM)
        return img
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(p={self.p})'


class RandomRotation(Transform):
    """随机旋转
    
    随机旋转图像一个角度。
    
    Args:
        degrees (int or tuple): 旋转角度范围。如果是int，则在(-degrees, degrees)范围内选择。
                               如果是(min, max)，则在(min, max)范围内选择。
        resample (int, optional): 重采样方法。默认值：NEAREST
        expand (bool, optional): 是否扩展图像以适应旋转。默认值：False
        center (tuple, optional): 旋转中心。默认值：图像中心
        
    Example:
        >>> transforms.RandomRotation(30)  # 在(-30, 30)度范围内随机旋转
        >>> transforms.RandomRotation((10, 30))  # 在(10, 30)度范围内随机旋转
    """
    
    def __init__(self, degrees: int | float | Sequence[float],
                 interpolation: InterpolationMode | int = InterpolationMode.NEAREST,
                 expand: bool = False, center: tuple[float, float] | None = None,
                 fill: int | float | Sequence[float] = 0) -> None:
        self.degrees = _setup_angle(degrees, 'degrees')
        self.interpolation = _normalize_interpolation(interpolation)
        self.expand = expand
        if center is not None:
            _check_sequence_input(center, 'center', (2,))
        self.center = center
        self.fill = _check_fill(fill)

    @staticmethod
    def get_params(degrees: Sequence[float]) -> float:
        return float(random.uniform(float(degrees[0]), float(degrees[1])))

    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        angle = self.get_params(self.degrees)
        pil_interpolation = _interpolation_mode_to_pil(self.interpolation)
        if isinstance(img, TN):
            def rotate_plane(plane, parsed_fill):
                return plane.rotate(angle, resample=pil_interpolation, expand=self.expand,
                                    center=self.center, fillcolor=parsed_fill)
            return _tn_apply_planes(img, rotate_plane, self.fill)
        return img.rotate(angle, resample=pil_interpolation, expand=self.expand,
                          center=self.center, fillcolor=_parse_pil_fill(self.fill, img))

    def __repr__(self) -> str:
        s = (f'{self.__class__.__name__}(degrees={self.degrees}, '
             f'interpolation={self.interpolation.value}, expand={self.expand}')
        if self.center is not None:
            s += f', center={self.center}'
        return s + f', fill={self.fill})'


class ColorJitter(Transform):
    """随机颜色变换
    
    随机改变图像的亮度、对比度、饱和度和色调。
    
    Args:
        brightness (float or tuple): 亮度调整因子。如果是float，则在(0, brightness)范围内选择。
                                    如果是(min, max)，则在(min, max)范围内选择。
        contrast (float or tuple): 对比度调整因子，同上。
        saturation (float or tuple): 饱和度调整因子，同上。
        hue (float or tuple): 色调调整因子，如果是float，则在(-hue, hue)范围内选择。
                             如果是(min, max)，则在(min, max)范围内选择。
                             应该在[-0.5, 0.5]范围内。
        
    Example:
        >>> transforms.ColorJitter(brightness=0.2, contrast=0.2)
        >>> transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
    """
    
    def __init__(self, brightness: float | tuple[float, float] | None = 0,
                 contrast: float | tuple[float, float] | None = 0,
                 saturation: float | tuple[float, float] | None = 0,
                 hue: float | tuple[float, float] | None = 0) -> None:
        self.brightness = self._check_input(brightness, 'brightness')
        self.contrast = self._check_input(contrast, 'contrast')
        self.saturation = self._check_input(saturation, 'saturation')
        self.hue = self._check_input(hue, 'hue', center=0, bound=(-0.5, 0.5),
                                     clip_first_on_zero=False)

    def _check_input(self, value, name: str, center: float = 1,
                     bound: tuple[float, float] = (0, float('inf')),
                     clip_first_on_zero: bool = True) -> tuple[float, float] | None:
        if value is None:
            return None
        if isinstance(value, numbers.Number):
            if value < 0:
                raise ValueError(f"If {name} is a single number, it must be non negative.")
            value = [center - float(value), center + float(value)]
            if clip_first_on_zero:
                value[0] = max(value[0], 0.0)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            value = [float(value[0]), float(value[1])]
        else:
            raise TypeError(f"{name} should be a single number or a list/tuple with length 2.")

        if not bound[0] <= value[0] <= value[1] <= bound[1]:
            raise ValueError(f"{name} values should be between {bound}, but got {value}.")
        if value[0] == value[1] == center:
            return None
        return tuple(value)

    @staticmethod
    def get_params(brightness: tuple[float, float] | None,
                   contrast: tuple[float, float] | None,
                   saturation: tuple[float, float] | None,
                   hue: tuple[float, float] | None
                   ) -> tuple[list[int], float | None, float | None, float | None, float | None]:
        """随机采样因子与执行顺序，与 torchvision.transforms.ColorJitter.get_params 对齐。"""
        fn_idx = list(range(4))
        random.shuffle(fn_idx)
        b = None if brightness is None else random.uniform(brightness[0], brightness[1])
        c = None if contrast is None else random.uniform(contrast[0], contrast[1])
        s = None if saturation is None else random.uniform(saturation[0], saturation[1])
        h = None if hue is None else random.uniform(hue[0], hue[1])
        return fn_idx, b, c, s, h

    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        fn_idx, brightness_factor, contrast_factor, saturation_factor, hue_factor = self.get_params(
            self.brightness, self.contrast, self.saturation, self.hue)

        if isinstance(img, TN):
            for fn_id in fn_idx:
                if fn_id == 0 and brightness_factor is not None:
                    img = Brightness(brightness_factor)(img)
                elif fn_id == 1 and contrast_factor is not None:
                    img = Contrast(contrast_factor)(img)
                elif fn_id == 2 and saturation_factor is not None:
                    img = Saturation(saturation_factor)(img)
                elif fn_id == 3 and hue_factor is not None:
                    img = Hue(hue_factor)(img)
            return img

        for fn_id in fn_idx:
            if fn_id == 0 and brightness_factor is not None:
                img = ImageEnhance.Brightness(img).enhance(brightness_factor)
            elif fn_id == 1 and contrast_factor is not None:
                img = ImageEnhance.Contrast(img).enhance(contrast_factor)
            elif fn_id == 2 and saturation_factor is not None:
                img = ImageEnhance.Color(img).enhance(saturation_factor)
            elif fn_id == 3 and hue_factor is not None:
                img = Hue(hue_factor)(img)
        return img
    
    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}('
                f'brightness={self.brightness}, '
                f'contrast={self.contrast}, '
                f'saturation={self.saturation}, '
                f'hue={self.hue})')


class Grayscale(Transform):
    """将图像转换为灰度
    
    Args:
        num_output_channels (int): 输出通道数，1或3。默认值：1
        
    Example:
        >>> transforms.Grayscale()  # 转换为单通道灰度图像
        >>> transforms.Grayscale(3)  # 转换为3通道灰度图像
    """
    
    def __init__(self, num_output_channels: int = 1) -> None:
        self.num_output_channels = num_output_channels
    
    def __call__(self, img: Any) -> Any:
        """
        Args:
            img (PIL.Image or TN): 要转换的图像
            
        Returns:
            PIL.Image or TN: 转换后的图像
        """
        if self.num_output_channels not in (1, 3):
            raise ValueError('num_output_channels should be either 1 or 3')
        if isinstance(img, TN):
            if img.ndim < 3:
                raise TypeError(f'Input image tensor should have at least 3 dimensions, but found {img.ndim}')
            channels = img.shape[-3]
            if channels not in (1, 3):
                raise TypeError(f'Input image tensor permitted channel values are [1, 3], but found {channels}')

            if channels == 3:
                r, g, b = img[..., 0, :, :], img[..., 1, :, :], img[..., 2, :, :]
                if img.dtype.kind != 'f':
                    # 整数与标量运算在参考实现中先提升到默认浮点类型
                    dtype = get_default_dtype()
                    r, g, b = r.to(dtype=dtype), g.to(dtype=dtype), b.to(dtype=dtype)
                gray = (0.2989 * r + 0.5870 * g + 0.1140 * b).to(dtype=img.dtype)
                gray = gray.unsqueeze(-3)
            else:
                gray = img.clone()

            if self.num_output_channels == 3:
                return gray.expand(img.shape)
            return gray
        elif isinstance(img, Image.Image):
            if self.num_output_channels == 1:
                return img.convert('L')
            # PIL直接转RGB不会按参考路径生成三通道灰度图
            return img.convert('L').convert('RGB')
        else:
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(num_output_channels={self.num_output_channels})'


class RandomGrayscale(Transform):
    """随机转换为灰度
    
    以给定的概率随机将图像转换为灰度。
    
    Args:
        p (float, optional): 转换为灰度的概率。默认值：0.1
        
    Example:
        >>> transforms.RandomGrayscale(p=0.2)  # 20%概率转换为灰度
    """
    
    def __init__(self, p: float = 0.1) -> None:
        self.p = p
    
    def __call__(self, img: Any) -> Any:
        """
        Args:
            img (PIL.Image or TN): 要转换的图像
            
        Returns:
            PIL.Image or TN: 可能转换后的图像
        """
        if isinstance(img, TN):
            if img.ndim < 3:
                raise TypeError(f'Input image tensor should have at least 3 dimensions, but found {img.ndim}')
            channels = img.shape[-3]
        elif isinstance(img, Image.Image):
            channels = len(img.getbands())
        else:
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')

        if random.random() < self.p:
            return Grayscale(num_output_channels=channels)(img)
        return img
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(p={self.p})'


class RandomCrop(Transform):
    """随机裁剪
    
    在随机位置裁剪图像。
    
    Args:
        size (int or tuple): 裁剪大小。如果是int，则裁剪为正方形(size, size)。
                           如果是(h, w)，则裁剪为该大小。
        padding (int or tuple, optional): 填充大小。默认值：None
        
    Example:
        >>> transforms.RandomCrop(224)  # 随机裁剪为224x224
        >>> transforms.RandomCrop((224, 256))  # 随机裁剪为224x256
    """
    
    def __init__(self, size: int | Sequence[int],
                 padding: int | Sequence[int] | None = None, pad_if_needed: bool = False,
                 fill: int | float | Sequence[float] = 0, padding_mode: str = 'constant') -> None:
        self.size = _setup_size(size, 'Please provide only two dimensions (h, w) for size.')
        self.padding = padding
        self.pad_if_needed = pad_if_needed
        self.fill = fill
        self.padding_mode = padding_mode

    @staticmethod
    def get_params(img: Any, output_size: Sequence[int]) -> tuple[int, int, int, int]:
        height, width = _get_image_hw(img)
        th, tw = output_size
        if height < th or width < tw:
            raise ValueError(f'Required crop size {(th, tw)} is larger than input image size {(height, width)}')
        if width == tw and height == th:
            return 0, 0, height, width
        i = random.randint(0, height - th)
        j = random.randint(0, width - tw)
        return i, j, th, tw

    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        if isinstance(img, TN):
            array = img.detach().cpu().numpy()
            if self.padding is not None:
                array = _pad_array(array, _normalize_pad_padding(self.padding),
                                   self.padding_mode, self.fill)
            height, width = array.shape[-2], array.shape[-1]
            if self.pad_if_needed and width < self.size[1]:
                diff = self.size[1] - width
                array = _pad_array(array, (diff, 0, diff, 0), self.padding_mode, self.fill)
            if self.pad_if_needed and height < self.size[0]:
                diff = self.size[0] - height
                array = _pad_array(array, (0, diff, 0, diff), self.padding_mode, self.fill)
            img = as_tensor(array, device=img.device)
            i, j, h, w = self.get_params(img, self.size)
            return _tn_crop(img, i, j, h, w)

        if self.padding is not None:
            img = Pad(self.padding, self.fill, self.padding_mode)(img)

        width, height = img.size
        if self.pad_if_needed and width < self.size[1]:
            img = Pad([self.size[1] - width, 0], self.fill, self.padding_mode)(img)
        if self.pad_if_needed and height < self.size[0]:
            img = Pad([0, self.size[0] - height], self.fill, self.padding_mode)(img)

        i, j, h, w = self.get_params(img, self.size)
        return img.crop((j, i, j + w, i + h))

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(size={self.size}, padding={self.padding})'


class RandomResizedCrop(Transform):
    """随机裁剪并调整大小
    
    随机裁剪图像并调整到指定大小。
    
    Args:
        size (int or tuple): 目标大小。如果是int，则调整为正方形(size, size)。
                           如果是(h, w)，则调整为该大小。
        scale (tuple, optional): 裁剪面积相对于原图的比例范围。默认值：(0.08, 1.0)
        ratio (tuple, optional): 裁剪的宽高比范围。默认值：(3/4, 4/3)
        interpolation (int, optional): 插值方法。默认值：BILINEAR
        
    Example:
        >>> transforms.RandomResizedCrop(224)  # 随机裁剪并调整为224x224
    """
    
    def __init__(self, size: int | Sequence[int],
                 scale: Sequence[float] = (0.08, 1.0),
                 ratio: Sequence[float] = (3. / 4., 4. / 3.),
                 interpolation: InterpolationMode | int = InterpolationMode.BILINEAR,
                 antialias: bool = True) -> None:
        self.size = _setup_size(size, 'Please provide only two dimensions (h, w) for size.')
        if not isinstance(scale, Sequence):
            raise TypeError('Scale should be a sequence')
        if not isinstance(ratio, Sequence):
            raise TypeError('Ratio should be a sequence')
        if scale[0] > scale[1] or ratio[0] > ratio[1]:
            warnings.warn('Scale and ratio should be of kind (min, max)')
        self.scale = scale
        self.ratio = ratio
        self.interpolation = _normalize_interpolation(interpolation)
        self.antialias = antialias

    @staticmethod
    def get_params(img: Any, scale: Sequence[float],
                   ratio: Sequence[float]) -> tuple[int, int, int, int]:
        height, width = _get_image_hw(img)
        area = height * width
        log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
        for _ in range(10):
            target_area = area * random.uniform(scale[0], scale[1])
            aspect_ratio = math.exp(random.uniform(log_ratio[0], log_ratio[1]))
            w = int(round(math.sqrt(target_area * aspect_ratio)))
            h = int(round(math.sqrt(target_area / aspect_ratio)))
            if 0 < w <= width and 0 < h <= height:
                i = random.randint(0, height - h)
                j = random.randint(0, width - w)
                return i, j, h, w

        in_ratio = float(width) / float(height)
        if in_ratio < min(ratio):
            w = width
            h = int(round(w / min(ratio)))
        elif in_ratio > max(ratio):
            h = height
            w = int(round(h * max(ratio)))
        else:
            w = width
            h = height
        i = (height - h) // 2
        j = (width - w) // 2
        return i, j, h, w

    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        i, j, h, w = self.get_params(img, self.scale, self.ratio)
        pil_interpolation = _interpolation_mode_to_pil(self.interpolation)
        if isinstance(img, TN):
            cropped = _tn_crop(img, i, j, h, w)
            return _tn_apply_planes(
                cropped,
                lambda plane, fill: plane.resize((self.size[1], self.size[0]), pil_interpolation))
        cropped = img.crop((j, i, j + w, i + h))
        return cropped.resize((self.size[1], self.size[0]), pil_interpolation)

    def __repr__(self) -> str:
        scale = tuple(round(s, 4) for s in self.scale)
        ratio = tuple(round(r, 4) for r in self.ratio)
        return (f'{self.__class__.__name__}(size={self.size}, scale={scale}, '
                f'ratio={ratio}, interpolation={self.interpolation.value}, '
                f'antialias={self.antialias})')


class FiveCrop(Transform):
    """五裁剪
    
    从图像的四个角和中心裁剪指定大小的区域。
    
    Args:
        size (int or tuple): 裁剪大小。如果是int，则裁剪为正方形(size, size)。
                           如果是(h, w)，则裁剪为该大小。
        
    Example:
        >>> transforms.FiveCrop(224)  # 裁剪为5个224x224的图像
    """
    
    def __init__(self, size: int | Sequence[int]) -> None:
        self.size = _setup_size(size, 'Please provide only two dimensions (h, w) for size.')
    
    def __call__(self, img: Any) -> tuple:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        height, width = _get_image_hw(img)
        crop_height, crop_width = self.size
        if crop_width > width or crop_height > height:
            raise ValueError(f'Required crop size {self.size} is larger than '
                             f'input image size {(width, height)}')
        if isinstance(img, TN):
            tl = _tn_crop(img, 0, 0, crop_height, crop_width)
            tr = _tn_crop(img, 0, width - crop_width, crop_height, crop_width)
            bl = _tn_crop(img, height - crop_height, 0, crop_height, crop_width)
            br = _tn_crop(img, height - crop_height, width - crop_width, crop_height, crop_width)
            center = CenterCrop(self.size)(img)
            return (tl, tr, bl, br, center)
        tl = (0, 0, crop_width, crop_height)
        tr = (width - crop_width, 0, width, crop_height)
        bl = (0, height - crop_height, crop_width, height)
        br = (width - crop_width, height - crop_height, width, height)
        center = CenterCrop(self.size)(img)
        return (img.crop(tl), img.crop(tr), img.crop(bl), img.crop(br), center)
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(size={self.size})'


class TenCrop(Transform):
    """十裁剪
    
    从图像的四个角和中心裁剪指定大小的区域，并包括它们的水平翻转版本。
    
    Args:
        size (int or tuple): 裁剪大小。如果是int，则裁剪为正方形(size, size)。
                           如果是(h, w)，则裁剪为该大小。
        vertical_flip (bool, optional): 是否包括垂直翻转版本。默认值：False
        
    Example:
        >>> transforms.TenCrop(224)  # 裁剪为10个224x224的图像
    """
    
    def __init__(self, size: int | Sequence[int], vertical_flip: bool = False) -> None:
        self.size = _setup_size(size, 'Please provide only two dimensions (h, w) for size.')
        self.vertical_flip = vertical_flip
    
    def __call__(self, img: Any) -> tuple:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        first_five = FiveCrop(self.size)(img)
        if isinstance(img, TN):
            axis = -2 if self.vertical_flip else -1
            flipped = as_tensor(np.flip(img.detach().cpu().numpy(), axis=axis).copy(),
                                device=img.device)
        else:
            flipped = img.transpose(FLIP_TOP_BOTTOM if self.vertical_flip else FLIP_LEFT_RIGHT)
        second_five = FiveCrop(self.size)(flipped)
        return first_five + second_five
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(size={self.size}, vertical_flip={self.vertical_flip})'


class Pad(Transform):
    """填充
    
    在图像周围填充指定大小的像素。
    
    Args:
        padding (int or tuple): 填充大小。如果是int，则在所有方向填充相同大小。
                               如果是(pad_l, pad_r, pad_t, pad_b)，则分别指定左右上下的填充大小。
                               如果是(pad_h, pad_w)，则分别指定高度和宽度方向的填充大小。
        fill (int or tuple): 填充值。默认值：0
        padding_mode (str, optional): 填充模式。默认值：'constant'
        
    Example:
        >>> transforms.Pad(4)  # 在所有方向填充4像素
        >>> transforms.Pad((2, 4))  # 高度方向填充2像素，宽度方向填充4像素
    """
    
    def __init__(self, padding: int | tuple[int, int] | tuple[int, int, int, int],
                 fill: int | tuple[int, ...] = 0, padding_mode: str = 'constant') -> None:
        if not isinstance(padding, (numbers.Number, tuple, list)):
            raise TypeError('Got inappropriate padding arg')
        if not isinstance(fill, (numbers.Number, tuple, list)):
            raise TypeError('Got inappropriate fill arg')
        if not isinstance(padding_mode, str):
            raise TypeError('Got inappropriate padding_mode arg')
        if padding_mode not in ('constant', 'edge', 'reflect', 'symmetric'):
            raise ValueError('Padding mode should be either constant, edge, reflect or symmetric')
        if isinstance(padding, (tuple, list)) and len(padding) not in (1, 2, 4):
            raise ValueError(f'Padding must be an int or a 1, 2, or 4 element tuple, not a {len(padding)} element tuple')
        self.padding = padding
        self.fill = fill
        self.padding_mode = padding_mode
    
    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        if isinstance(img, TN):
            padding = _normalize_pad_padding(self.padding)
            array = img.detach().cpu().numpy()
            return as_tensor(_pad_array(array, padding, self.padding_mode, self.fill),
                             device=img.device)

        padding = tuple(self.padding) if isinstance(self.padding, list) else self.padding
        if isinstance(padding, tuple) and len(padding) == 1:
            padding = padding[0]

        if self.padding_mode == 'constant':
            fill = self.fill
            channels = len(img.getbands())
            if isinstance(fill, (int, float)) and channels > 1:
                fill = tuple([fill] * channels)
            if isinstance(fill, (list, tuple)):
                if len(fill) == 1:
                    fill = fill * channels
                elif len(fill) != channels:
                    raise ValueError("The number of elements in 'fill' does not match the number of channels")
                fill = tuple(fill)
            if img.mode != 'F':
                fill = tuple(int(x) for x in fill) if isinstance(fill, tuple) else int(fill)
            if img.mode == 'P':
                palette = img.getpalette()
                result = ImageOps.expand(img, border=padding, fill=fill)
                result.putpalette(palette)
                return result
            return ImageOps.expand(img, border=padding, fill=fill)

        if isinstance(padding, int):
            left = right = top = bottom = padding
        elif len(padding) == 2:
            left = right = padding[0]
            top = bottom = padding[1]
        else:
            left, top, right, bottom = padding

        pads = [left, top, right, bottom]
        cropping = -np.minimum(pads, 0)
        if cropping.any():
            crop_left, crop_top, crop_right, crop_bottom = (int(x) for x in cropping)
            img = img.crop((crop_left, crop_top, img.width - crop_right, img.height - crop_bottom))
        left, top, right, bottom = np.maximum(pads, 0)

        if img.mode == 'P':
            palette = img.getpalette()
            array = np.asarray(img)
            array = np.pad(array, ((top, bottom), (left, right)), mode=self.padding_mode)
            result = Image.fromarray(array)
            result.putpalette(palette)
            return result

        array = np.asarray(img)
        pad_width = ((top, bottom), (left, right))
        if array.ndim == 3:
            pad_width = pad_width + ((0, 0),)
        return Image.fromarray(np.pad(array, pad_width, mode=self.padding_mode))
    
    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(padding={self.padding}, fill={self.fill}, '
                f'padding_mode={self.padding_mode})')


class Lambda(Transform):
    """Lambda变换
    
    使用用户定义的lambda函数作为变换。
    
    Args:
        lambd (function): Lambda函数
        
    Example:
        >>> transforms.Lambda(lambda x: x.convert('L'))  # 转换为灰度图像
    """
    
    def __init__(self, lambd: Callable) -> None:
        if not callable(lambd):
            raise TypeError(f"Argument lambd should be callable, got '{type(lambd).__name__}'")
        self.lambd = lambd
    
    def __call__(self, img: Any) -> Any:
        return self.lambd(img)
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}()'


def _gaussian_blur_array(array: np.ndarray, kernel_size: Sequence[int],
                         sigma: float | Sequence[float]) -> np.ndarray:
    """以浮点卷积复现 torchvision 高斯模糊，支持任意前导维度与分轴 sigma。"""
    source_dtype = np.dtype(array.dtype)
    is_float = source_dtype.kind == 'f'
    calc_dtype = np.dtype(np.float32)
    source = np.asarray(array, dtype=calc_dtype)
    kx, ky = kernel_size
    if isinstance(sigma, numbers.Number):
        sigma_x = sigma_y = sigma
    else:
        sigma_x, sigma_y = sigma[0], sigma[1]

    def kernel1d(size: int, axis_sigma: float) -> np.ndarray:
        half = (size - 1) * 0.5
        x = np.linspace(-half, half, num=size, dtype=calc_dtype)
        pdf = np.exp(-0.5 * np.square(x / np.asarray(axis_sigma, dtype=calc_dtype)))
        return pdf / pdf.sum()

    kernel = np.matmul(kernel1d(ky, sigma_y)[:, None], kernel1d(kx, sigma_x)[None, :])
    pad_width = [(0, 0)] * (source.ndim - 2) + [(ky // 2, ky // 2), (kx // 2, kx // 2)]
    padded = np.pad(source, pad_width, mode='reflect')
    height, width = source.shape[-2], source.shape[-1]
    output = np.zeros_like(source, dtype=calc_dtype)
    for y in range(ky):
        for x in range(kx):
            output += padded[..., y:y + height, x:x + width] * kernel[y, x]
    if not is_float:
        output = np.rint(output)
    return output.astype(source_dtype, copy=False)


def _gaussian_blur_pil(img: Image.Image, kernel_size: Sequence[int], sigma: float) -> Image.Image:
    array = np.asarray(img)
    if array.ndim == 3:
        output = _gaussian_blur_array(array.transpose(2, 0, 1), kernel_size, sigma).transpose(1, 2, 0)
    else:
        output = _gaussian_blur_array(array, kernel_size, sigma)
    return Image.fromarray(np.ascontiguousarray(output), mode=img.mode)


class GaussianBlur(Transform):
    """高斯模糊
    
    使用高斯滤波器对图像进行模糊处理。
    
    Args:
        kernel_size (int or sequence): 高斯核的大小。必须是正奇数。
                                      如果是int，则使用相同的核大小进行高度和宽度方向的模糊。
                                      如果是(sequence, sequence)，则分别指定高度和宽度方向的核大小。
        sigma (float or sequence): 高斯核的标准差。如果是float，则使用相同的标准差。
                                  如果是(sequence, sequence)，则分别指定高度和宽度方向的标准差。
                                  如果为None，则自动根据kernel_size计算：sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8
                                  
    Example:
        >>> transforms.GaussianBlur(kernel_size=5, sigma=2.0)
        >>> transforms.GaussianBlur(kernel_size=(5, 7), sigma=(1.0, 2.0))
    """
    
    def __init__(self, kernel_size: int | Sequence[int],
                 sigma: float | Sequence[float] = (0.1, 2.0)) -> None:
        self.kernel_size = _setup_size(
            kernel_size, 'Kernel size should be a tuple/list of two integers')
        for size in self.kernel_size:
            if size <= 0 or size % 2 == 0:
                raise ValueError('Kernel size value should be an odd and positive number.')

        if isinstance(sigma, numbers.Number):
            if sigma <= 0:
                raise ValueError('If sigma is a single number, it must be positive.')
            sigma = (sigma, sigma)
        elif isinstance(sigma, Sequence) and len(sigma) == 2:
            if not 0.0 < sigma[0] <= sigma[1]:
                raise ValueError('sigma values should be positive and of the form (min, max).')
        else:
            raise ValueError('sigma should be a single number or a list/tuple with length 2.')
        self.sigma = sigma

    @staticmethod
    def get_params(sigma_min: float, sigma_max: float) -> float:
        return float(random.uniform(sigma_min, sigma_max))

    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        sigma = self.get_params(self.sigma[0], self.sigma[1])
        if isinstance(img, TN):
            array = img.detach().cpu().numpy()
            result = _gaussian_blur_array(array, self.kernel_size, sigma)
            return as_tensor(result, device=img.device)
        return _gaussian_blur_pil(img, self.kernel_size, sigma)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(kernel_size={self.kernel_size}, sigma={self.sigma})'


class RandomAffine(Transform):
    """随机仿射变换
    
    对图像进行随机的仿射变换，包括旋转、平移、缩放和剪切。
    
    Args:
        degrees (sequence or float): 旋转角度范围。如果是float，则旋转范围为(-degrees, degrees)。
                                    如果是(sequence, sequence)，则旋转范围为(min, max)。
        translate (tuple, optional): 平移范围，以图像尺寸的比例表示。例如(0.1, 0.1)表示在宽度和高度方向上最多平移10%。
        scale (tuple, optional): 缩放范围。例如(0.8, 1.2)表示缩放因子在0.8到1.2之间。
        shear (sequence or float, optional): 剪切角度范围。可以是单个float或sequence。
        interpolation (InterpolationMode): 插值模式。默认值：InterpolationMode.NEAREST。
        fill (int or tuple): 填充值。默认值：0。
        center (tuple, optional): 旋转中心点。如果为None，则使用图像中心。
        
    Example:
        >>> transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1))
    """
    
    def __init__(self, degrees: float | Sequence[float],
                 translate: Sequence[float] | None = None,
                 scale: Sequence[float] | None = None,
                 shear: float | Sequence[float] | None = None,
                 interpolation: InterpolationMode | int = InterpolationMode.NEAREST,
                 fill: int | float | Sequence[float] = 0,
                 center: tuple[float, float] | None = None) -> None:
        self.degrees = _setup_angle(degrees, 'degrees')
        if translate is not None:
            _check_sequence_input(translate, 'translate', (2,))
            for value in translate:
                if not 0.0 <= value <= 1.0:
                    raise ValueError('translation values should be between 0 and 1')
        self.translate = translate
        if scale is not None:
            _check_sequence_input(scale, 'scale', (2,))
            for value in scale:
                if value <= 0:
                    raise ValueError('scale values should be positive')
        self.scale = scale
        self.shear = None if shear is None else _setup_angle(shear, 'shear', (2, 4))
        self.interpolation = _normalize_interpolation(interpolation)
        self.fill = _check_fill(fill)
        if center is not None:
            _check_sequence_input(center, 'center', (2,))
        self.center = center

    @staticmethod
    def get_params(degrees: Sequence[float], translate: Sequence[float] | None,
                   scale_ranges: Sequence[float] | None, shears: Sequence[float] | None,
                   img_size: Sequence[int]) -> tuple[float, tuple[int, int], float, tuple[float, float]]:
        angle = float(random.uniform(float(degrees[0]), float(degrees[1])))
        if translate is not None:
            max_dx = float(translate[0] * img_size[0])
            max_dy = float(translate[1] * img_size[1])
            translations = (int(round(random.uniform(-max_dx, max_dx))),
                            int(round(random.uniform(-max_dy, max_dy))))
        else:
            translations = (0, 0)

        scale = (float(random.uniform(scale_ranges[0], scale_ranges[1]))
                 if scale_ranges is not None else 1.0)
        shear_x = shear_y = 0.0
        if shears is not None:
            shear_x = float(random.uniform(shears[0], shears[1]))
            if len(shears) == 4:
                shear_y = float(random.uniform(shears[2], shears[3]))
        return angle, translations, scale, (shear_x, shear_y)

    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        height, width = _get_image_hw(img)
        params = self.get_params(self.degrees, self.translate, self.scale,
                                 self.shear, [width, height])
        angle, translations, scale, shear = params
        if scale <= 0.0:
            raise ValueError('Argument scale should be positive')
        center = self.center if self.center is not None else (width * 0.5, height * 0.5)
        matrix = _get_inverse_affine_matrix(center, angle, translations, scale, shear)
        pil_interpolation = _interpolation_mode_to_pil(self.interpolation)
        if isinstance(img, TN):
            def affine_plane(plane, parsed_fill):
                return plane.transform((width, height), Image.AFFINE, matrix,
                                       resample=pil_interpolation, fillcolor=parsed_fill)
            return _tn_apply_planes(img, affine_plane, self.fill)
        return img.transform(img.size, Image.AFFINE, matrix,
                             resample=pil_interpolation,
                             fillcolor=_parse_pil_fill(self.fill, img))

    def __repr__(self) -> str:
        s = f'{self.__class__.__name__}(degrees={self.degrees}'
        if self.translate is not None:
            s += f', translate={self.translate}'
        if self.scale is not None:
            s += f', scale={self.scale}'
        if self.shear is not None:
            s += f', shear={self.shear}'
        if self.interpolation != InterpolationMode.NEAREST:
            s += f', interpolation={self.interpolation.value}'
        if self.fill != 0:
            s += f', fill={self.fill}'
        if self.center is not None:
            s += f', center={self.center}'
        return s + ')'


class RandomPerspective(Transform):
    """随机透视变换
    
    对图像进行随机的透视变换。
    
    Args:
        distortion_scale (float): 扭曲程度，范围[0, 1]。默认值：0.5。
        p (float): 应用变换的概率。默认值：0.5。
        interpolation (InterpolationMode): 插值模式。默认值：InterpolationMode.BILINEAR。
        fill (int or tuple): 填充值。默认值：0。
        
    Example:
        >>> transforms.RandomPerspective(distortion_scale=0.5, p=0.5)
    """
    
    def __init__(self, distortion_scale: float = 0.5, p: float = 0.5,
                 interpolation: InterpolationMode | int = InterpolationMode.BILINEAR,
                 fill: int | float | Sequence[float] = 0) -> None:
        self.distortion_scale = distortion_scale
        self.p = p
        self.interpolation = _normalize_interpolation(interpolation)
        self.fill = _check_fill(fill)

    @staticmethod
    def get_params(width: int, height: int,
                   distortion_scale: float) -> tuple[list[list[int]], list[list[int]]]:
        half_height = height // 2
        half_width = width // 2
        topleft = [random.randint(0, int(distortion_scale * half_width)),
                   random.randint(0, int(distortion_scale * half_height))]
        topright = [random.randint(width - int(distortion_scale * half_width) - 1, width - 1),
                    random.randint(0, int(distortion_scale * half_height))]
        botright = [random.randint(width - int(distortion_scale * half_width) - 1, width - 1),
                    random.randint(height - int(distortion_scale * half_height) - 1, height - 1)]
        botleft = [random.randint(0, int(distortion_scale * half_width)),
                   random.randint(height - int(distortion_scale * half_height) - 1, height - 1)]
        startpoints = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        return startpoints, [topleft, topright, botright, botleft]

    def __call__(self, img: Any) -> Any:
        if not isinstance(img, (Image.Image, TN)):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        if random.random() >= self.p:
            return img
        height, width = _get_image_hw(img)
        startpoints, endpoints = self.get_params(width, height, self.distortion_scale)
        coeffs = self._find_coeffs(startpoints, endpoints)
        pil_interpolation = _interpolation_mode_to_pil(self.interpolation)
        if isinstance(img, TN):
            def perspective_plane(plane, parsed_fill):
                return plane.transform((width, height), Image.PERSPECTIVE, coeffs,
                                       resample=pil_interpolation, fillcolor=parsed_fill)
            return _tn_apply_planes(img, perspective_plane, self.fill)
        return img.transform(img.size, Image.PERSPECTIVE, coeffs,
                             resample=pil_interpolation,
                             fillcolor=_parse_pil_fill(self.fill, img))

    @staticmethod
    def _find_coeffs(startpoints: Sequence[Sequence[float]],
                     endpoints: Sequence[Sequence[float]]) -> tuple[float, ...]:
        """由目标角点反求原图坐标，得到PIL所需的逆映射。"""
        if len(startpoints) != 4 or len(endpoints) != 4:
            raise ValueError('Please provide exactly four corners')
        matrix = []
        for p1, p2 in zip(endpoints, startpoints):
            matrix.append([p1[0], p1[1], 1, 0, 0, 0,
                           -p2[0] * p1[0], -p2[0] * p1[1]])
            matrix.append([0, 0, 0, p1[0], p1[1], 1,
                           -p2[1] * p1[0], -p2[1] * p1[1]])
        a = np.asarray(matrix, dtype=np.float64)
        b = np.asarray(startpoints, dtype=np.float64).reshape(8)
        result = np.linalg.lstsq(a, b, rcond=None)[0].astype(np.float32)
        return tuple(result.tolist())

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(p={self.p})'


class RandomErasing(Transform):
    """随机擦除
    
    随机选择图像中的一个矩形区域，并用随机值或给定值填充。
    常用于数据增强，模拟遮挡情况。
    
    Args:
        p (float): 应用擦除的概率。默认值：0.5。
        scale (tuple): 擦除区域的面积范围，相对于图像面积的比例。默认值：(0.02, 0.33)。
        ratio (tuple): 擦除区域的宽高比范围。默认值：(0.3, 3.3)。
        value (int or float or str): 填充值。可以是数字，或"random"表示随机值。默认值：0。
        inplace (bool): 是否原地修改。默认值：False。
        
    Example:
        >>> transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3))
    """
    
    def __init__(self, p: float = 0.5, scale: Sequence[float] = (0.02, 0.33),
                 ratio: Sequence[float] = (0.3, 3.3),
                 value: int | float | str | Sequence[float] = 0, inplace: bool = False) -> None:
        if not isinstance(value, (numbers.Number, str, tuple, list)):
            raise TypeError('Argument value should be either a number or str or a sequence')
        if isinstance(value, str) and value != 'random':
            raise ValueError("If value is str, it should be 'random'")
        if not isinstance(scale, Sequence):
            raise TypeError('Scale should be a sequence')
        if not isinstance(ratio, Sequence):
            raise TypeError('Ratio should be a sequence')
        if scale[0] > scale[1] or ratio[0] > ratio[1]:
            warnings.warn('Scale and ratio should be of kind (min, max)')
        if scale[0] < 0 or scale[1] > 1:
            raise ValueError('Scale should be between 0 and 1')
        if p < 0 or p > 1:
            raise ValueError('Random erasing probability should be between 0 and 1')
        self.p = p
        self.scale = scale
        self.ratio = ratio
        self.value = value
        self.inplace = inplace

    @staticmethod
    def get_params(img: TN, scale: Sequence[float], ratio: Sequence[float],
                   value: Sequence[float] | None = None) -> tuple[int, int, int, int, TN]:
        if img.ndim < 3:
            raise ValueError('Expected a tensor image with at least 3 dimensions')
        img_c, img_h, img_w = img.shape[-3:]
        area = img_h * img_w
        log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
        for _ in range(10):
            erase_area = area * random.uniform(scale[0], scale[1])
            aspect_ratio = math.exp(random.uniform(log_ratio[0], log_ratio[1]))
            h = int(round(math.sqrt(erase_area * aspect_ratio)))
            w = int(round(math.sqrt(erase_area / aspect_ratio)))
            if not (h < img_h and w < img_w):
                continue

            if value is None:
                random_value = np.random.standard_normal((img_c, h, w)).astype(np.float32)
                v = as_tensor(random_value, device=img.device)
            else:
                v = as_tensor(np.asarray(value, dtype=np.float32).reshape(-1, 1, 1),
                              device=img.device)
            i = random.randint(0, img_h - h)
            j = random.randint(0, img_w - w)
            return i, j, h, w, v

        return 0, 0, img_h, img_w, img

    def __call__(self, img: TN) -> TN:
        if not isinstance(img, TN):
            raise TypeError(f'Expected TN tensor, got {type(img)}')
        if random.random() >= self.p:
            return img
        if img.ndim < 3:
            raise ValueError('Expected a tensor image with at least 3 dimensions')

        if isinstance(self.value, numbers.Number):
            value = [float(self.value)]
        elif isinstance(self.value, str):
            value = None
        else:
            value = [float(v) for v in self.value]
        if value is not None and len(value) not in (1, img.shape[-3]):
            raise ValueError('If value is a sequence, it should have either a single value or '
                             f'{img.shape[-3]} (number of input channels)')

        i, j, h, w, v = self.get_params(img, self.scale, self.ratio, value)
        result = img if self.inplace else img.clone()
        result[..., i:i + h, j:j + w] = v.to(dtype=result.dtype)
        return result

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(p={self.p}, scale={self.scale}, '
                f'ratio={self.ratio}, value={self.value}, inplace={self.inplace})')


class AutoAugmentPolicy(Enum):
    """AutoAugment 策略枚举，与 torchvision.transforms.AutoAugmentPolicy 对齐。"""

    IMAGENET = 'imagenet'
    CIFAR10 = 'cifar10'
    SVHN = 'svhn'


def _resolve_autoaugment_policy(policy: Any) -> AutoAugmentPolicy:
    if isinstance(policy, AutoAugmentPolicy):
        return policy
    value = policy if isinstance(policy, str) else getattr(policy, 'value', None)
    if isinstance(value, str) and value.lower() in {item.value for item in AutoAugmentPolicy}:
        return AutoAugmentPolicy(value.lower())
    raise ValueError(f'The provided policy {policy} is not recognized.')


def _get_image_dimensions(img: Any) -> tuple[int, int, int]:
    if isinstance(img, Image.Image):
        return len(img.getbands()), img.size[1], img.size[0]
    if isinstance(img, TN):
        if img.ndim < 3:
            raise ValueError(f'Expected tensor image with at least 3 dimensions, got {img.ndim}')
        return int(img.shape[-3]), int(img.shape[-2]), int(img.shape[-1])
    raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')


def _prepare_fill(fill: Any, img: Any, channels: int) -> Any:
    if isinstance(img, TN):
        if isinstance(fill, numbers.Number):
            return [float(fill)] * channels
        if fill is not None:
            return [float(f) for f in fill]
    return fill


def _pil_affine(img: Image.Image, angle: float, translate: Sequence[float], scale: float,
                shear: Sequence[float], interpolation: InterpolationMode, fill: Any,
                center: Sequence[float] | None = None) -> Image.Image:
    width, height = img.size
    if center is None:
        center = [width * 0.5, height * 0.5]
    matrix = _get_inverse_affine_matrix(center, angle, translate, scale, shear)
    return img.transform(img.size, Image.AFFINE, matrix,
                         resample=_interpolation_mode_to_pil(interpolation),
                         fillcolor=_parse_pil_fill(fill, img))


def _apply_autoaugment_op_pil(img: Image.Image, op_name: str, magnitude: float,
                              interpolation: InterpolationMode, fill: Any) -> Image.Image:
    """按 torchvision 的 PIL 路径执行单个自动增强算子。"""
    if op_name == 'ShearX':
        shear = math.degrees(math.atan(magnitude))
        return _pil_affine(img, 0.0, [0, 0], 1.0, [shear, 0.0], interpolation, fill, center=[0, 0])
    if op_name == 'ShearY':
        shear = math.degrees(math.atan(magnitude))
        return _pil_affine(img, 0.0, [0, 0], 1.0, [0.0, shear], interpolation, fill, center=[0, 0])
    if op_name == 'TranslateX':
        return _pil_affine(img, 0.0, [int(magnitude), 0], 1.0, [0.0, 0.0], interpolation, fill)
    if op_name == 'TranslateY':
        return _pil_affine(img, 0.0, [0, int(magnitude)], 1.0, [0.0, 0.0], interpolation, fill)
    if op_name == 'Rotate':
        return img.rotate(magnitude, resample=_interpolation_mode_to_pil(interpolation),
                          expand=False, center=None, fillcolor=_parse_pil_fill(fill, img))
    if op_name == 'Brightness':
        return ImageEnhance.Brightness(img).enhance(1.0 + magnitude)
    if op_name == 'Color':
        return ImageEnhance.Color(img).enhance(1.0 + magnitude)
    if op_name == 'Contrast':
        return ImageEnhance.Contrast(img).enhance(1.0 + magnitude)
    if op_name == 'Sharpness':
        return ImageEnhance.Sharpness(img).enhance(1.0 + magnitude)
    if op_name == 'Posterize':
        return ImageOps.posterize(img, int(magnitude))
    if op_name == 'Solarize':
        return ImageOps.solarize(img, magnitude)
    if op_name == 'AutoContrast':
        return ImageOps.autocontrast(img)
    if op_name == 'Equalize':
        return ImageOps.equalize(img)
    if op_name == 'Invert':
        return ImageOps.invert(img)
    if op_name == 'Identity':
        return img
    raise ValueError(f'The provided operator {op_name} is not recognized.')


def _apply_autoaugment_op_tn(img: TN, op_name: str, magnitude: float,
                             interpolation: InterpolationMode, fill: Any) -> TN:
    """TN 输入按前导维度展开，逐个图像复用 PIL 算子路径。"""
    channels, height, width = _get_image_dimensions(img)
    if channels not in (1, 3):
        raise ValueError(f'Only 1 or 3 channel image tensors are supported, got {channels}')
    fill = _prepare_fill(fill, img, channels)
    source_dtype = np.dtype(img.dtype)
    array = img.detach().cpu().numpy()
    leading_shape = array.shape[:-3]
    images = array.reshape(-1, channels, height, width)
    outputs = []
    for item in images:
        if source_dtype == np.uint8:
            pixels = item
        elif source_dtype.kind == 'f':
            pixels = np.clip(item.astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
        else:
            raise TypeError(f'Unsupported image tensor dtype: {source_dtype}')
        if channels == 1:
            pil_image = Image.fromarray(pixels[0])
        else:
            pil_image = Image.fromarray(np.ascontiguousarray(pixels.transpose(1, 2, 0)))
        pil_image = _apply_autoaugment_op_pil(pil_image, op_name, magnitude, interpolation, fill)
        result = np.asarray(pil_image)
        if result.ndim == 2:
            result = result[None]
        else:
            result = result.transpose(2, 0, 1)
        if source_dtype.kind == 'f':
            result = (result.astype(np.float32) / 255.0).astype(source_dtype)
        outputs.append(result)
    stacked = np.stack(outputs).reshape(leading_shape + (channels, height, width))
    return as_tensor(stacked, device=img.device)


def _apply_autoaugment_op(img: Any, op_name: str, magnitude: float,
                          interpolation: InterpolationMode, fill: Any) -> Any:
    if isinstance(img, Image.Image):
        return _apply_autoaugment_op_pil(img, op_name, magnitude, interpolation, fill)
    if isinstance(img, TN):
        return _apply_autoaugment_op_tn(img, op_name, magnitude, interpolation, fill)
    raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')


def _posterize_magnitudes(num_bins: int, divisor: float) -> np.ndarray:
    indices = np.arange(num_bins, dtype=np.float32) / np.float32((num_bins - 1) / divisor)
    return 8 - np.round(indices).astype(np.int64)


class AutoAugment(Transform):
    """AutoAugment 自动增强，策略与幅度空间对齐 torchvision。"""

    def __init__(self, policy: AutoAugmentPolicy | str = AutoAugmentPolicy.IMAGENET,
                 interpolation: InterpolationMode | int = InterpolationMode.NEAREST,
                 fill: int | float | Sequence[float] | None = None) -> None:
        self.policy = _resolve_autoaugment_policy(policy)
        self.interpolation = _normalize_interpolation(interpolation)
        self.fill = fill
        self.policies = self._get_policies(self.policy)

    def _get_policies(self, policy: AutoAugmentPolicy) -> list:
        if policy is AutoAugmentPolicy.IMAGENET:
            return [
                (('Posterize', 0.4, 8), ('Rotate', 0.6, 9)),
                (('Solarize', 0.6, 5), ('AutoContrast', 0.6, None)),
                (('Equalize', 0.8, None), ('Equalize', 0.6, None)),
                (('Posterize', 0.6, 7), ('Posterize', 0.6, 6)),
                (('Equalize', 0.4, None), ('Solarize', 0.2, 4)),
                (('Equalize', 0.4, None), ('Rotate', 0.8, 8)),
                (('Solarize', 0.6, 3), ('Equalize', 0.6, None)),
                (('Posterize', 0.8, 5), ('Equalize', 1.0, None)),
                (('Rotate', 0.2, 3), ('Solarize', 0.6, 8)),
                (('Equalize', 0.6, None), ('Posterize', 0.4, 6)),
                (('Rotate', 0.8, 8), ('Color', 0.4, 0)),
                (('Rotate', 0.4, 9), ('Equalize', 0.6, None)),
                (('Equalize', 0.0, None), ('Equalize', 0.8, None)),
                (('Invert', 0.6, None), ('Equalize', 1.0, None)),
                (('Color', 0.6, 4), ('Contrast', 1.0, 8)),
                (('Rotate', 0.8, 8), ('Color', 1.0, 2)),
                (('Color', 0.8, 8), ('Solarize', 0.8, 7)),
                (('Sharpness', 0.4, 7), ('Invert', 0.6, None)),
                (('ShearX', 0.6, 5), ('Equalize', 1.0, None)),
                (('Color', 0.4, 0), ('Equalize', 0.6, None)),
                (('Equalize', 0.4, None), ('Solarize', 0.2, 4)),
                (('Solarize', 0.6, 5), ('AutoContrast', 0.6, None)),
                (('Invert', 0.6, None), ('Equalize', 1.0, None)),
                (('Color', 0.6, 4), ('Contrast', 1.0, 8)),
                (('Equalize', 0.8, None), ('Equalize', 0.6, None)),
            ]
        if policy is AutoAugmentPolicy.CIFAR10:
            return [
                (('Invert', 0.1, None), ('Contrast', 0.2, 6)),
                (('Rotate', 0.7, 2), ('TranslateX', 0.3, 9)),
                (('Sharpness', 0.8, 1), ('Sharpness', 0.9, 3)),
                (('ShearY', 0.5, 8), ('TranslateY', 0.7, 9)),
                (('AutoContrast', 0.5, None), ('Equalize', 0.9, None)),
                (('ShearY', 0.2, 7), ('Posterize', 0.3, 7)),
                (('Color', 0.4, 3), ('Brightness', 0.6, 7)),
                (('Sharpness', 0.3, 9), ('Brightness', 0.7, 9)),
                (('Equalize', 0.6, None), ('Equalize', 0.5, None)),
                (('Contrast', 0.6, 7), ('Sharpness', 0.6, 5)),
                (('Color', 0.7, 7), ('TranslateX', 0.5, 8)),
                (('Equalize', 0.3, None), ('AutoContrast', 0.4, None)),
                (('TranslateY', 0.4, 3), ('Sharpness', 0.2, 6)),
                (('Brightness', 0.9, 6), ('Color', 0.2, 8)),
                (('Solarize', 0.5, 2), ('Invert', 0.0, None)),
                (('Equalize', 0.2, None), ('AutoContrast', 0.6, None)),
                (('Equalize', 0.2, None), ('Equalize', 0.6, None)),
                (('Color', 0.9, 9), ('Equalize', 0.6, None)),
                (('AutoContrast', 0.8, None), ('Solarize', 0.2, 8)),
                (('Brightness', 0.1, 3), ('Color', 0.7, 0)),
                (('Solarize', 0.4, 5), ('AutoContrast', 0.9, None)),
                (('TranslateY', 0.9, 9), ('TranslateY', 0.7, 9)),
                (('AutoContrast', 0.9, None), ('Solarize', 0.8, 3)),
                (('Equalize', 0.8, None), ('Invert', 0.1, None)),
                (('TranslateY', 0.7, 9), ('AutoContrast', 0.9, None)),
            ]
        return [
            (('ShearX', 0.9, 4), ('Invert', 0.2, None)),
            (('ShearY', 0.9, 8), ('Invert', 0.7, None)),
            (('Equalize', 0.6, None), ('Solarize', 0.6, 6)),
            (('Invert', 0.9, None), ('Equalize', 0.6, None)),
            (('Equalize', 0.6, None), ('Rotate', 0.9, 3)),
            (('ShearX', 0.9, 4), ('AutoContrast', 0.8, None)),
            (('ShearY', 0.9, 8), ('Invert', 0.4, None)),
            (('ShearY', 0.9, 5), ('Solarize', 0.2, 6)),
            (('Invert', 0.9, None), ('AutoContrast', 0.8, None)),
            (('Equalize', 0.6, None), ('Rotate', 0.9, 3)),
            (('ShearX', 0.9, 4), ('Solarize', 0.3, 3)),
            (('ShearY', 0.8, 8), ('Invert', 0.7, None)),
            (('Equalize', 0.9, None), ('TranslateY', 0.6, 6)),
            (('Invert', 0.9, None), ('Equalize', 0.6, None)),
            (('Contrast', 0.3, 3), ('Rotate', 0.8, 4)),
            (('Invert', 0.8, None), ('TranslateY', 0.0, 2)),
            (('ShearY', 0.7, 6), ('Solarize', 0.4, 8)),
            (('Invert', 0.6, None), ('Rotate', 0.8, 4)),
            (('ShearY', 0.3, 7), ('TranslateX', 0.9, 3)),
            (('ShearX', 0.1, 6), ('Invert', 0.6, None)),
            (('Solarize', 0.7, 2), ('TranslateY', 0.6, 7)),
            (('ShearY', 0.8, 4), ('Invert', 0.8, None)),
            (('ShearX', 0.7, 9), ('TranslateY', 0.8, 3)),
            (('ShearY', 0.8, 5), ('AutoContrast', 0.7, None)),
            (('ShearX', 0.7, 2), ('Invert', 0.1, None)),
        ]

    @staticmethod
    def _augmentation_space(num_bins: int, image_size: tuple[int, int]) -> dict:
        height, width = image_size

        def linear(high: float) -> np.ndarray:
            return np.linspace(0.0, high, num_bins, dtype=np.float32)

        return {
            'ShearX': (linear(0.3), True),
            'ShearY': (linear(0.3), True),
            'TranslateX': (linear(150.0 / 331.0 * width), True),
            'TranslateY': (linear(150.0 / 331.0 * height), True),
            'Rotate': (linear(30.0), True),
            'Brightness': (linear(0.9), True),
            'Color': (linear(0.9), True),
            'Contrast': (linear(0.9), True),
            'Sharpness': (linear(0.9), True),
            'Posterize': (_posterize_magnitudes(num_bins, 4), False),
            'Solarize': (np.linspace(255.0, 0.0, num_bins, dtype=np.float32), False),
            'AutoContrast': (np.array(0.0, dtype=np.float32), False),
            'Equalize': (np.array(0.0, dtype=np.float32), False),
            'Invert': (np.array(0.0, dtype=np.float32), False),
        }

    @staticmethod
    def get_params(transform_num: int) -> tuple[int, list[float], list[int]]:
        policy_id = random.randrange(transform_num)
        probs = [random.random(), random.random()]
        signs = [random.randint(0, 1), random.randint(0, 1)]
        return policy_id, probs, signs

    def __call__(self, img: Any) -> Any:
        channels, height, width = _get_image_dimensions(img)
        fill = _prepare_fill(self.fill, img, channels)
        transform_id, probs, signs = self.get_params(len(self.policies))
        op_meta = self._augmentation_space(10, (height, width))
        for i, (op_name, p, magnitude_id) in enumerate(self.policies[transform_id]):
            if probs[i] <= p:
                magnitudes, signed = op_meta[op_name]
                magnitude = float(magnitudes[magnitude_id]) if magnitude_id is not None else 0.0
                if signed and signs[i] == 0:
                    magnitude *= -1.0
                img = _apply_autoaugment_op(img, op_name, magnitude, self.interpolation, fill)
        return img

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(policy={self.policy}, fill={self.fill})'


class RandAugment(Transform):
    """RandAugment 随机增强，操作/幅度空间与 torchvision 对齐。"""

    def __init__(self, num_ops: int = 2, magnitude: int = 9, num_magnitude_bins: int = 31,
                 interpolation: InterpolationMode | int = InterpolationMode.NEAREST,
                 fill: int | float | Sequence[float] | None = None) -> None:
        self.num_ops = num_ops
        self.magnitude = magnitude
        self.num_magnitude_bins = num_magnitude_bins
        self.interpolation = _normalize_interpolation(interpolation)
        self.fill = fill

    @staticmethod
    def _augmentation_space(num_bins: int, image_size: tuple[int, int]) -> dict:
        height, width = image_size

        def linear(high: float) -> np.ndarray:
            return np.linspace(0.0, high, num_bins, dtype=np.float32)

        return {
            'Identity': (np.array(0.0, dtype=np.float32), False),
            'ShearX': (linear(0.3), True),
            'ShearY': (linear(0.3), True),
            'TranslateX': (linear(150.0 / 331.0 * width), True),
            'TranslateY': (linear(150.0 / 331.0 * height), True),
            'Rotate': (linear(30.0), True),
            'Brightness': (linear(0.9), True),
            'Color': (linear(0.9), True),
            'Contrast': (linear(0.9), True),
            'Sharpness': (linear(0.9), True),
            'Posterize': (_posterize_magnitudes(num_bins, 4), False),
            'Solarize': (np.linspace(255.0, 0.0, num_bins, dtype=np.float32), False),
            'AutoContrast': (np.array(0.0, dtype=np.float32), False),
            'Equalize': (np.array(0.0, dtype=np.float32), False),
        }

    def __call__(self, img: Any) -> Any:
        channels, height, width = _get_image_dimensions(img)
        fill = _prepare_fill(self.fill, img, channels)
        op_meta = self._augmentation_space(self.num_magnitude_bins, (height, width))
        for _ in range(self.num_ops):
            op_name = random.choice(list(op_meta.keys()))
            magnitudes, signed = op_meta[op_name]
            magnitude = float(magnitudes[self.magnitude]) if magnitudes.ndim > 0 else 0.0
            if signed and random.randint(0, 1):
                magnitude *= -1.0
            img = _apply_autoaugment_op(img, op_name, magnitude, self.interpolation, fill)
        return img

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(num_ops={self.num_ops}, magnitude={self.magnitude}, '
                f'num_magnitude_bins={self.num_magnitude_bins}, '
                f'interpolation={self.interpolation}, fill={self.fill})')


class TrivialAugmentWide(Transform):
    """TrivialAugmentWide 简单宽范围增强，操作/幅度空间与 torchvision 对齐。"""

    def __init__(self, num_magnitude_bins: int = 31,
                 interpolation: InterpolationMode | int = InterpolationMode.NEAREST,
                 fill: int | float | Sequence[float] | None = None) -> None:
        self.num_magnitude_bins = num_magnitude_bins
        self.interpolation = _normalize_interpolation(interpolation)
        self.fill = fill

    @staticmethod
    def _augmentation_space(num_bins: int) -> dict:
        def linear(high: float) -> np.ndarray:
            return np.linspace(0.0, high, num_bins, dtype=np.float32)

        return {
            'Identity': (np.array(0.0, dtype=np.float32), False),
            'ShearX': (linear(0.99), True),
            'ShearY': (linear(0.99), True),
            'TranslateX': (linear(32.0), True),
            'TranslateY': (linear(32.0), True),
            'Rotate': (linear(135.0), True),
            'Brightness': (linear(0.99), True),
            'Color': (linear(0.99), True),
            'Contrast': (linear(0.99), True),
            'Sharpness': (linear(0.99), True),
            'Posterize': (_posterize_magnitudes(num_bins, 6), False),
            'Solarize': (np.linspace(255.0, 0.0, num_bins, dtype=np.float32), False),
            'AutoContrast': (np.array(0.0, dtype=np.float32), False),
            'Equalize': (np.array(0.0, dtype=np.float32), False),
        }

    def __call__(self, img: Any) -> Any:
        channels, height, width = _get_image_dimensions(img)
        fill = _prepare_fill(self.fill, img, channels)
        op_meta = self._augmentation_space(self.num_magnitude_bins)
        op_name = random.choice(list(op_meta.keys()))
        magnitudes, signed = op_meta[op_name]
        if magnitudes.ndim > 0:
            magnitude = float(magnitudes[random.randrange(len(magnitudes))])
            if signed and random.randint(0, 1):
                magnitude *= -1.0
        else:
            magnitude = 0.0
        return _apply_autoaugment_op(img, op_name, magnitude, self.interpolation, fill)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(num_magnitude_bins={self.num_magnitude_bins}, '
                f'interpolation={self.interpolation}, fill={self.fill})')


def _boxes_to_xyxy(boxes: np.ndarray, fmt: str | Any) -> np.ndarray:
    """将常见边界框格式转换为 XYXY，用于统一的合法性判断。"""
    name = fmt.name if hasattr(fmt, 'name') else str(fmt)
    name = name.upper()
    if name == 'XYXY':
        return boxes
    if name == 'XYWH':
        x, y, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
        return np.stack([x, y, x + w, y + h], axis=-1)
    if name == 'CXCYWH':
        cx, cy, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
        return np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=-1)
    raise ValueError(f'Unsupported bounding box format: {fmt}')


def _sanitize_boxes_mask(boxes: TN, fmt: str | Any, canvas_size: Sequence[int] | None,
                         min_size: float, min_area: float) -> np.ndarray:
    if not isinstance(boxes, TN):
        raise TypeError(f'Expected TN tensor for boxes, got {type(boxes)}')
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f'Expected boxes shape (N, 4), got {boxes.shape}')
    array = boxes.detach().cpu().numpy().astype(np.float64)
    xyxy = _boxes_to_xyxy(array, fmt)
    widths = xyxy[:, 2] - xyxy[:, 0]
    heights = xyxy[:, 3] - xyxy[:, 1]
    valid = (widths >= min_size) & (heights >= min_size) & (widths * heights >= min_area)
    valid &= np.all(xyxy >= 0, axis=-1) & np.all(np.isfinite(xyxy), axis=-1)
    if canvas_size is not None:
        image_h, image_w = int(canvas_size[0]), int(canvas_size[1])
        valid &= (xyxy[:, 0] <= image_w) & (xyxy[:, 2] <= image_w)
        valid &= (xyxy[:, 1] <= image_h) & (xyxy[:, 3] <= image_h)
    return valid


def _select_with_mask(value: Any, mask: np.ndarray) -> Any:
    if not isinstance(value, TN):
        return value
    array = value.detach().cpu().numpy()
    if array.ndim == 0 or array.shape[0] != mask.shape[0]:
        raise ValueError('Number of boxes and labels must match.')
    return as_tensor(array[mask])


class SanitizeBoundingBox(Transform):
    """边界框清理，语义对齐 torchvision.transforms.v2.SanitizeBoundingBoxes。

    支持 min_size/min_area、labels_getter、canvas_size 越界过滤、
    结构化样本以及多个关联张量；默认兼容旧的 ``transform(boxes, labels)`` 调用。
    """

    def __init__(self, min_size: float = 1.0, min_area: float = 1.0,
                 labels_getter: Callable | str | None = 'default') -> None:
        if min_size < 1:
            raise ValueError(f'min_size must be >= 1, got {min_size}.')
        if min_area < 1:
            raise ValueError(f'min_area must be >= 1, got {min_area}.')
        self.min_size = min_size
        self.min_area = min_area
        self.labels_getter = labels_getter

    def _labels_for(self, inputs: Any) -> Any:
        if self.labels_getter is None:
            return None
        if isinstance(self.labels_getter, str):
            if self.labels_getter != 'default':
                raise ValueError(f'Unsupported labels_getter: {self.labels_getter}')
            sample = inputs[0] if isinstance(inputs, tuple) and len(inputs) == 1 else inputs
            if isinstance(sample, dict):
                for key, value in sample.items():
                    if isinstance(key, str) and key.lower() == 'labels':
                        return value
            if isinstance(sample, (tuple, list)) and len(sample) == 2 and isinstance(sample[1], dict):
                return self._labels_for((sample[1],))
            return None
        if callable(self.labels_getter):
            return self.labels_getter(inputs)
        raise TypeError('labels_getter should be a callable, "default" or None.')

    @staticmethod
    def _find_boxes_key(sample: dict):
        return next((key for key in sample
                     if isinstance(key, str) and key.lower() in ('boxes', 'bboxes')), None)

    @staticmethod
    def _collect_label_tensors(labels: Any) -> list:
        if isinstance(labels, TN):
            return [labels]
        if isinstance(labels, (tuple, list)):
            if not all(isinstance(item, TN) for item in labels):
                raise ValueError('Labels returned by labels_getter must be tensors.')
            return list(labels)
        if labels is not None:
            raise ValueError('Labels returned by labels_getter must be a tensor or tuple/list of tensors.')
        return []

    def _sanitize_dict(self, sample: dict, canvas_size: Sequence[int] | None,
                       fmt: str | Any, labels: Any = None, labels_given: bool = False) -> dict:
        boxes_key = self._find_boxes_key(sample)
        if boxes_key is None:
            raise ValueError('Could not find a "boxes" key in the structured sample.')
        boxes = sample[boxes_key]
        mask = _sanitize_boxes_mask(boxes, fmt, canvas_size, self.min_size, self.min_area)
        if not labels_given:
            labels = self._labels_for(sample)
        label_tensors = self._collect_label_tensors(labels)
        labels_active = self.labels_getter is not None
        result = dict(sample)
        instance_count = mask.shape[0]
        for key, value in sample.items():
            if key == boxes_key:
                result[key] = _select_with_mask(value, mask)
                continue
            is_label = labels_active and isinstance(key, str) and key.lower() == 'labels'
            is_getter_label = any(value is label for label in label_tensors)
            is_mask = isinstance(value, TN) and value.ndim == 3 and value.shape[0] == instance_count
            if isinstance(value, TN) and (is_label or is_getter_label or is_mask):
                result[key] = _select_with_mask(value, mask)
        return result

    def _sanitize_sequence(self, values: tuple, canvas_size: Sequence[int] | None,
                           fmt: str | Any) -> tuple:
        if any(isinstance(item, dict) and self._find_boxes_key(item) is not None
               for item in values):
            labels = self._labels_for(values)
            output = []
            for item in values:
                if isinstance(item, dict) and self._find_boxes_key(item) is not None:
                    output.append(self._sanitize_dict(item, canvas_size, fmt,
                                                      labels=labels, labels_given=True))
                else:
                    output.append(item)
            return tuple(output)
        boxes = values[0]
        mask = _sanitize_boxes_mask(boxes, fmt, canvas_size, self.min_size, self.min_area)
        labels = self._labels_for(values)
        getter_tensors = self._collect_label_tensors(labels)
        output = [_select_with_mask(boxes, mask)]
        for item in values[1:]:
            if isinstance(item, dict):
                output.append(self._filter_dict_with_mask(item, mask, boxes, getter_tensors))
            elif isinstance(item, TN):
                output.append(_select_with_mask(item, mask))
            else:
                output.append(item)
        return tuple(output)

    def _filter_dict_with_mask(self, sample: dict, mask: np.ndarray, boxes: TN,
                               getter_tensors: list) -> dict:
        result = dict(sample)
        count = mask.shape[0]
        labels_active = self.labels_getter is not None
        for key, value in sample.items():
            is_label = labels_active and isinstance(key, str) and key.lower() == 'labels'
            is_getter_label = any(value is label for label in getter_tensors)
            is_mask = isinstance(value, TN) and value.ndim == 3 and value.shape[0] == count
            if isinstance(value, TN) and (is_label or is_getter_label or is_mask):
                result[key] = _select_with_mask(value, mask)
        return result

    def __call__(self, *inputs: Any, canvas_size: Sequence[int] | None = None,
                 format: str | Any = 'XYXY') -> Any:
        if len(inputs) == 0:
            raise TypeError('SanitizeBoundingBox expects at least one input.')
        if len(inputs) == 1:
            sample = inputs[0]
            if isinstance(sample, dict):
                return self._sanitize_dict(sample, canvas_size, format)
            if isinstance(sample, (tuple, list)):
                return self._sanitize_sequence(tuple(sample), canvas_size, format)
            mask = _sanitize_boxes_mask(sample, format, canvas_size, self.min_size, self.min_area)
            self._labels_for(sample)
            return _select_with_mask(sample, mask)
        return self._sanitize_sequence(inputs, canvas_size, format)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(min_size={self.min_size}, '
                f'min_area={self.min_area}, labels_getter={self.labels_getter})')


class Invert(Transform):
    """反转图像颜色
    
    对图像进行颜色反转（负片效果）。
    
    Example:
        >>> transform = transforms.Invert()
        >>> inverted_img = transform(img)
    """
    
    def __call__(self, img: Any) -> Any:
        if isinstance(img, TN):
            _tn_validate_image(img)
            array = img.detach().cpu().numpy()
            max_value = _tn_max_value(array.dtype)
            return as_tensor((max_value - array).astype(array.dtype), device=img.device)
        if not isinstance(img, Image.Image):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        return ImageOps.invert(img)
    
    def __repr__(self) -> str:
        return self.__class__.__name__ + '()'


class Posterize(Transform):
    """减少图像颜色的位数
    
    减少每个颜色通道的位数，产生海报化效果。
    
    Args:
        bits (int): 保留的位数，范围[0, 8]。值越小，效果越明显。
        
    Example:
        >>> transform = transforms.Posterize(bits=4)
        >>> posterized_img = transform(img)
    """
    
    def __init__(self, bits: int) -> None:
        if not 0 <= bits <= 8:
            raise ValueError(f'bits must be between 0 and 8, got {bits}')
        self.bits = bits
    
    def __call__(self, img: Any) -> Any:
        if isinstance(img, TN):
            _tn_validate_image(img)
            if img.dtype != np.uint8:
                raise TypeError(f'Only uint8 image tensors are supported, but found {img.dtype}')
            array = img.detach().cpu().numpy().astype(np.int16)
            mask = -int(2 ** (8 - self.bits))
            return as_tensor((array & mask).astype(np.uint8), device=img.device)
        if not isinstance(img, Image.Image):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        return ImageOps.posterize(img, self.bits)
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(bits={self.bits})'


class Solarize(Transform):
    """反转高于阈值的所有像素值
    
    对图像进行太阳化效果处理，反转高于阈值的所有像素值。
    
    Args:
        threshold (int): 阈值，范围[0, 256]。默认值：128。
        
    Example:
        >>> transform = transforms.Solarize(threshold=128)
        >>> solarized_img = transform(img)
    """
    
    def __init__(self, threshold: int = 128) -> None:
        if not 0 <= threshold <= 256:
            raise ValueError(f'threshold must be between 0 and 256, got {threshold}')
        self.threshold = threshold
    
    def __call__(self, img: Any) -> Any:
        if isinstance(img, TN):
            _tn_validate_image(img)
            array = img.detach().cpu().numpy()
            max_value = _tn_max_value(array.dtype)
            if self.threshold > max_value:
                raise TypeError('Threshold should be less than bound of img.')
            inverted = (max_value - array).astype(array.dtype)
            result = np.where(array >= self.threshold, inverted, array).astype(array.dtype)
            return as_tensor(result, device=img.device)
        if not isinstance(img, Image.Image):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        return ImageOps.solarize(img, self.threshold)
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(threshold={self.threshold})'


class Equalize(Transform):
    """均衡化图像直方图
    
    对图像进行直方图均衡化，增强对比度。
    
    Example:
        >>> transform = transforms.Equalize()
        >>> equalized_img = transform(img)
    """
    
    def __call__(self, img: Any) -> Any:
        if isinstance(img, TN):
            _tn_validate_image(img)
            if img.ndim not in (3, 4):
                raise TypeError(f'Input image tensor should have 3 or 4 dimensions, but found {img.ndim}')
            if img.dtype != np.uint8:
                raise TypeError(f'Only uint8 image tensors are supported, but found {img.dtype}')
            return _tn_apply_image(img, ImageOps.equalize)
        if not isinstance(img, Image.Image):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        return ImageOps.equalize(img)
    
    def __repr__(self) -> str:
        return self.__class__.__name__ + '()'


class AutoContrast(Transform):
    """自动调整图像对比度
    
    自动调整图像对比度，使图像使用完整的颜色范围。
    
    Example:
        >>> transform = transforms.AutoContrast()
        >>> adjusted_img = transform(img)
    """
    
    def __call__(self, img: Any) -> Any:
        if isinstance(img, TN):
            _tn_validate_image(img)
            dtype = np.dtype(img.dtype)
            bound = _tn_max_value(dtype)
            calc_dtype = dtype if dtype.kind == 'f' else np.dtype(np.float32)
            values = img.detach().cpu().numpy().astype(calc_dtype, copy=False)
            minimum = values.min(axis=(-2, -1), keepdims=True)
            maximum = values.max(axis=(-2, -1), keepdims=True)
            with np.errstate(divide='ignore', invalid='ignore'):
                # 与 torch 标量/张量除法的 1/denorm 乘法路径保持一致
                scale = calc_dtype.type(bound) * (calc_dtype.type(1.0) / (maximum - minimum))
            invalid = ~np.isfinite(scale)
            minimum = np.where(invalid, 0.0, minimum)
            scale = np.where(invalid, 1.0, scale)
            result = np.clip((values - minimum) * scale, 0, bound).astype(dtype)
            return as_tensor(result, device=img.device)
        if not isinstance(img, Image.Image):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        return ImageOps.autocontrast(img)
    
    def __repr__(self) -> str:
        return self.__class__.__name__ + '()'


class Sharpness(Transform):
    """调整图像锐度
    
    调整图像的锐度。
    
    Args:
        sharpness_factor (float): 锐度因子。0表示模糊，1表示原始图像，大于1表示锐化。
        
    Example:
        >>> transform = transforms.Sharpness(sharpness_factor=2.0)
        >>> sharpened_img = transform(img)
    """
    
    def __init__(self, sharpness_factor: float) -> None:
        self.sharpness_factor = sharpness_factor
    
    def __call__(self, img: Any) -> Any:
        if isinstance(img, TN):
            _tn_validate_image(img)
            if self.sharpness_factor < 0:
                raise ValueError(f'sharpness_factor ({self.sharpness_factor}) is not non-negative.')
            if img.shape[-1] <= 2 or img.shape[-2] <= 2:
                return img
            array = img.detach().cpu().numpy().astype(np.float32)
            height, width = array.shape[-2], array.shape[-1]
            kernel = np.array([[1, 1, 1], [1, 5, 1], [1, 1, 1]], dtype=np.float32) / 13.0
            interior = np.zeros_like(array[..., 1:-1, 1:-1])
            for dy in range(3):
                for dx in range(3):
                    interior += kernel[dy, dx] * array[..., dy:dy + height - 2, dx:dx + width - 2]
            blurred = array.copy()
            blurred[..., 1:-1, 1:-1] = interior
            if np.dtype(img.dtype).kind != 'f':
                blurred = np.clip(np.rint(blurred), 0, 255).astype(img.dtype).astype(np.float32)
            out = _tn_blend_array(array, blurred, self.sharpness_factor, _tn_max_value(img.dtype))
            return as_tensor(out.astype(img.dtype), device=img.device)
        if not isinstance(img, Image.Image):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        return ImageEnhance.Sharpness(img).enhance(self.sharpness_factor)
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(sharpness_factor={self.sharpness_factor})'


class Brightness(Transform):
    """调整图像亮度
    
    调整图像的亮度。
    
    Args:
        brightness_factor (float): 亮度因子。0表示黑色图像，1表示原始图像，大于1表示更亮。
        
    Example:
        >>> transform = transforms.Brightness(brightness_factor=1.5)
        >>> brightened_img = transform(img)
    """
    
    def __init__(self, brightness_factor: float) -> None:
        self.brightness_factor = brightness_factor
    
    def __call__(self, img: Any) -> Any:
        if isinstance(img, TN):
            _tn_validate_image(img)
            if self.brightness_factor < 0:
                raise ValueError(f'brightness_factor ({self.brightness_factor}) is not non-negative.')
            array = img.detach().cpu().numpy().astype(np.float32)
            bound = _tn_max_value(img.dtype)
            out = np.clip(array * self.brightness_factor, 0, bound)
            return as_tensor(out.astype(img.dtype), device=img.device)
        if not isinstance(img, Image.Image):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        return ImageEnhance.Brightness(img).enhance(self.brightness_factor)
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(brightness_factor={self.brightness_factor})'


class Contrast(Transform):
    """调整图像对比度
    
    调整图像的对比度。
    
    Args:
        contrast_factor (float): 对比度因子。0表示灰色图像，1表示原始图像，大于1表示更高对比度。
        
    Example:
        >>> transform = transforms.Contrast(contrast_factor=1.5)
        >>> adjusted_img = transform(img)
    """
    
    def __init__(self, contrast_factor: float) -> None:
        self.contrast_factor = contrast_factor
    
    def __call__(self, img: Any) -> Any:
        if isinstance(img, TN):
            _tn_validate_image(img)
            if self.contrast_factor < 0:
                raise ValueError(f'contrast_factor ({self.contrast_factor}) is not non-negative.')
            array = img.detach().cpu().numpy().astype(np.float32)
            quantize_dtype = None if np.dtype(img.dtype).kind == 'f' else img.dtype
            if img.shape[-3] == 3:
                gray = _tn_rgb_to_gray(array, quantize_dtype)
                mean = gray.mean(axis=(-2, -1), keepdims=True)[..., None, :, :]
            else:
                mean = array.mean(axis=(-3, -2, -1), keepdims=True)
            out = _tn_blend_array(array, mean, self.contrast_factor, _tn_max_value(img.dtype))
            return as_tensor(out.astype(img.dtype), device=img.device)
        if not isinstance(img, Image.Image):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        return ImageEnhance.Contrast(img).enhance(self.contrast_factor)
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(contrast_factor={self.contrast_factor})'


class Saturation(Transform):
    """调整图像饱和度
    
    调整图像的饱和度。
    
    Args:
        saturation_factor (float): 饱和度因子。0表示灰度图像，1表示原始图像，大于1表示更高饱和度。
        
    Example:
        >>> transform = transforms.Saturation(saturation_factor=1.5)
        >>> adjusted_img = transform(img)
    """
    
    def __init__(self, saturation_factor: float) -> None:
        self.saturation_factor = saturation_factor
    
    def __call__(self, img: Any) -> Any:
        if isinstance(img, TN):
            _tn_validate_image(img)
            if self.saturation_factor < 0:
                raise ValueError(f'saturation_factor ({self.saturation_factor}) is not non-negative.')
            if img.shape[-3] == 1:
                return img
            array = img.detach().cpu().numpy().astype(np.float32)
            quantize_dtype = None if np.dtype(img.dtype).kind == 'f' else img.dtype
            gray = _tn_rgb_to_gray(array, quantize_dtype)[..., None, :, :]
            out = _tn_blend_array(array, gray, self.saturation_factor, _tn_max_value(img.dtype))
            return as_tensor(out.astype(img.dtype), device=img.device)
        if not isinstance(img, Image.Image):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')
        return ImageEnhance.Color(img).enhance(self.saturation_factor)
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(saturation_factor={self.saturation_factor})'


class Hue(Transform):
    """调整图像色调
    
    调整图像的色调。
    
    Args:
        hue_factor (float): 色调因子，范围[-0.5, 0.5]。0表示原始图像，正数表示向红色偏移，负数表示向蓝色偏移。
        
    Example:
        >>> transform = transforms.Hue(hue_factor=0.1)
        >>> adjusted_img = transform(img)
    """
    
    def __init__(self, hue_factor: float) -> None:
        if not -0.5 <= hue_factor <= 0.5:
            raise ValueError(f'hue_factor must be between -0.5 and 0.5, got {hue_factor}')
        self.hue_factor = hue_factor
    
    def __call__(self, img: Any) -> Any:
        if isinstance(img, TN):
            _tn_validate_image(img)
            if img.shape[-3] == 1:
                return img
            return _tn_adjust_hue(img, self.hue_factor)
        if not isinstance(img, Image.Image):
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')

        input_mode = img.mode
        if input_mode in {'L', '1', 'I', 'F'}:
            return img

        # 使用PIL的8位HSV转换及回绕规则，避免colorsys量化差异
        h, s, v = img.convert('HSV').split()
        np_h = np.array(h, dtype=np.uint8)
        np_h += np.int32(self.hue_factor * 255).astype(np.uint8)
        h = Image.fromarray(np_h, mode='L')
        return Image.merge('HSV', (h, s, v)).convert(input_mode)
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(hue_factor={self.hue_factor})'


class RandomInvert(Transform):
    """以给定概率随机反转图像颜色。"""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, img: Any) -> Any:
        if random.random() < self.p:
            return Invert()(img)
        return img

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(p={self.p})'


class RandomPosterize(Transform):
    """以给定概率随机减少每个颜色通道的位数。"""

    def __init__(self, bits: int, p: float = 0.5) -> None:
        self.bits = bits
        self.p = p

    def __call__(self, img: Any) -> Any:
        if random.random() < self.p:
            return Posterize(self.bits)(img)
        return img

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(bits={self.bits},p={self.p})'


class RandomSolarize(Transform):
    """以给定概率随机反转高于阈值的像素。"""

    def __init__(self, threshold: int, p: float = 0.5) -> None:
        self.threshold = threshold
        self.p = p

    def __call__(self, img: Any) -> Any:
        if random.random() < self.p:
            return Solarize(self.threshold)(img)
        return img

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(threshold={self.threshold},p={self.p})'


class RandomAutocontrast(Transform):
    """以给定概率随机自动调整对比度。"""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, img: Any) -> Any:
        if random.random() < self.p:
            return AutoContrast()(img)
        return img

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(p={self.p})'


class RandomEqualize(Transform):
    """以给定概率随机均衡化图像直方图。"""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, img: Any) -> Any:
        if random.random() < self.p:
            return Equalize()(img)
        return img

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(p={self.p})'


class RandomAdjustSharpness(Transform):
    """以给定概率随机调整图像锐度。"""

    def __init__(self, sharpness_factor: float, p: float = 0.5) -> None:
        self.sharpness_factor = sharpness_factor
        self.p = p

    def __call__(self, img: Any) -> Any:
        if random.random() < self.p:
            return Sharpness(self.sharpness_factor)(img)
        return img

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(sharpness_factor={self.sharpness_factor},p={self.p})'


def _as_tn_parameter(value: Any) -> TN:
    if isinstance(value, TN):
        return value
    if isinstance(value, np.ndarray):
        return as_tensor(value)
    raise TypeError(f'Expected TN tensor or numpy.ndarray, got {type(value)}')


class LinearTransformation(Transform):
    """使用方阵与均值向量对张量图像做线性变换（仅支持 TN 张量）。"""

    def __init__(self, transformation_matrix: Any, mean_vector: Any) -> None:
        transformation_matrix = _as_tn_parameter(transformation_matrix)
        mean_vector = _as_tn_parameter(mean_vector)
        if transformation_matrix.shape[0] != transformation_matrix.shape[1]:
            raise ValueError(
                'transformation_matrix should be square. Got '
                f'{tuple(transformation_matrix.shape)} rectangular matrix.'
            )
        if mean_vector.shape[0] != transformation_matrix.shape[0]:
            raise ValueError(
                f'mean_vector should have the same length {mean_vector.shape[0]}'
                f' as any one of the dimensions of the transformation_matrix [{tuple(transformation_matrix.shape)}]'
            )
        if transformation_matrix.device != mean_vector.device:
            raise ValueError(
                f'Input tensors should be on the same device. Got {transformation_matrix.device} and {mean_vector.device}'
            )
        if transformation_matrix.dtype != mean_vector.dtype:
            raise ValueError(
                f'Input tensors should have the same dtype. Got {transformation_matrix.dtype} and {mean_vector.dtype}'
            )
        self.transformation_matrix = transformation_matrix
        self.mean_vector = mean_vector

    def __call__(self, tensor_obj: TN) -> TN:
        if not isinstance(tensor_obj, TN):
            raise TypeError(f'Input should be a TN tensor, got {type(tensor_obj)}')
        shape = tensor_obj.shape
        n = int(shape[-3]) * int(shape[-2]) * int(shape[-1])
        if n != self.transformation_matrix.shape[0]:
            raise ValueError(
                'Input tensor and transformation matrix have incompatible shape.'
                + f'[{shape[-3]} x {shape[-2]} x {shape[-1]}] != '
                + f'{self.transformation_matrix.shape[0]}'
            )
        if tensor_obj.device != self.mean_vector.device:
            raise ValueError(
                'Input tensor should be on the same device as transformation matrix and mean vector. '
                f'Got {tensor_obj.device} vs {self.mean_vector.device}'
            )
        flat = tensor_obj.detach().cpu().numpy().reshape(-1, n)
        mean = self.mean_vector.detach().cpu().numpy().reshape(-1)
        flat = flat - mean
        matrix = self.transformation_matrix.detach().cpu().numpy().astype(flat.dtype, copy=False)
        transformed = np.matmul(flat, matrix).reshape(shape)
        return as_tensor(transformed, device=tensor_obj.device)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(transformation_matrix='
                f'{self.transformation_matrix.tolist()}'
                f', mean_vector={self.mean_vector.tolist()})')


def _create_identity_grid(size: Sequence[int]) -> np.ndarray:
    """按 torchvision 规则创建 align_corners=False 的单位采样网格 (1, H, W, 2)。"""
    height, width = size
    ys = np.linspace((-height + 1) / height, (height - 1) / height, height, dtype=np.float32)
    xs = np.linspace((-width + 1) / width, (width - 1) / width, width, dtype=np.float32)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing='ij')
    return np.stack([grid_x, grid_y], axis=-1)[None]


def _grid_sample_numpy(img: np.ndarray, grid: np.ndarray, mode: str) -> np.ndarray:
    """复现 torch.nn.functional.grid_sample(align_corners=False, padding_mode='zeros')。

    img: (N, C, H, W) 浮点数组；grid: (N, H, W, 2) 归一化 (x, y) 坐标。
    """
    n, c, height, width = img.shape
    if mode not in ('bilinear', 'nearest'):
        raise NotImplementedError(f'grid_sample only supports bilinear and nearest, got {mode}')
    x = grid[..., 0].astype(np.float32)
    y = grid[..., 1].astype(np.float32)
    ix = (x + 1.0) * (width / 2.0) - 0.5
    iy = (y + 1.0) * (height / 2.0) - 0.5
    flat_img = img.reshape(n, c, height * width)

    def gather(yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
        valid = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
        yy_clip = np.clip(yy, 0, height - 1).astype(np.int64)
        xx_clip = np.clip(xx, 0, width - 1).astype(np.int64)
        indices = (yy_clip * width + xx_clip).reshape(n, 1, height * width)
        values = np.take_along_axis(flat_img, indices, axis=2).reshape(n, c, height, width)
        return np.where(valid[:, None, :, :], values, 0.0).astype(np.float32)

    if mode == 'nearest':
        return gather(np.rint(iy), np.rint(ix))

    # bilinear
    x0 = np.floor(ix)
    y0 = np.floor(iy)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = (ix - x0).astype(np.float32)[:, None, :, :]
    wy = (iy - y0).astype(np.float32)[:, None, :, :]
    top_left = gather(y0, x0)
    top_right = gather(y0, x1)
    bottom_left = gather(y1, x0)
    bottom_right = gather(y1, x1)
    return (top_left * ((1 - wx) * (1 - wy))
            + top_right * (wx * (1 - wy))
            + bottom_left * ((1 - wx) * wy)
            + bottom_right * (wx * wy))


def _elastic_transform_numpy(array: np.ndarray, displacement: np.ndarray,
                             interpolation: InterpolationMode, fill: Any) -> np.ndarray:
    """在 (C, H, W) 或 (N, C, H, W) 数组上执行弹性变换。"""
    is_batched = array.ndim == 4
    source = array if is_batched else array[None]
    n, c, height, width = source.shape
    expected = (1, height, width, 2)
    if tuple(displacement.shape) != expected:
        raise ValueError(f'Argument displacement shape should be {expected}, but given {tuple(displacement.shape)}')
    if interpolation is InterpolationMode.NEAREST:
        mode = 'nearest'
    elif interpolation is InterpolationMode.BILINEAR:
        mode = 'bilinear'
    else:
        raise NotImplementedError(f'ElasticTransform only supports NEAREST and BILINEAR, got {interpolation}')
    grid = (_create_identity_grid((height, width)) + displacement).astype(np.float32)
    grid = np.broadcast_to(grid, (n, height, width, 2))
    img = source.astype(np.float32)
    if fill is not None:
        mask = np.ones((n, 1, height, width), dtype=np.float32)
        sampled = _grid_sample_numpy(np.concatenate([img, mask], axis=1), grid, mode)
        sampled_mask = sampled[:, -1:, :, :]
        sampled_img = sampled[:, :-1, :, :]
        fill_list = list(fill) if isinstance(fill, (tuple, list)) else [float(fill)]
        if len(fill_list) not in (1, c):
            raise ValueError("The number of elements in 'fill' does not match the number of channels of the image")
        fill_img = np.asarray(fill_list, dtype=np.float32).reshape(1, len(fill_list), 1, 1)
        if mode == 'nearest':
            invalid = sampled_mask < 0.5
            result = np.where(invalid, np.broadcast_to(fill_img, sampled_img.shape), sampled_img)
        else:
            result = sampled_img * sampled_mask + (1.0 - sampled_mask) * fill_img
    else:
        result = _grid_sample_numpy(img, grid, mode)
    if np.dtype(array.dtype).kind != 'f':
        result = np.rint(result)
    result = result.astype(array.dtype)
    return result if is_batched else result[0]


class ElasticTransform(Transform):
    """使用随机位移场对图像执行弹性变换。"""

    def __init__(self, alpha: float | Sequence[float] = 50.0,
                 sigma: float | Sequence[float] = 5.0,
                 interpolation: InterpolationMode | int = InterpolationMode.BILINEAR,
                 fill: int | float | Sequence[float] = 0) -> None:
        if not isinstance(alpha, (float, Sequence)):
            raise TypeError(f'alpha should be float or a sequence of floats. Got {type(alpha)}')
        if isinstance(alpha, Sequence) and len(alpha) != 2:
            raise ValueError(f'If alpha is a sequence its length should be 2. Got {len(alpha)}')
        if isinstance(alpha, Sequence):
            for element in alpha:
                if not isinstance(element, float):
                    raise TypeError(f'alpha should be a sequence of floats. Got {type(element)}')
        if isinstance(alpha, float):
            alpha = [alpha, alpha]
        if isinstance(alpha, (list, tuple)) and len(alpha) == 1:
            alpha = [alpha[0], alpha[0]]
        self.alpha = alpha

        if not isinstance(sigma, (float, Sequence)):
            raise TypeError(f'sigma should be float or a sequence of floats. Got {type(sigma)}')
        if isinstance(sigma, Sequence) and len(sigma) != 2:
            raise ValueError(f'If sigma is a sequence its length should be 2. Got {len(sigma)}')
        if isinstance(sigma, Sequence):
            for element in sigma:
                if not isinstance(element, float):
                    raise TypeError(f'sigma should be a sequence of floats. Got {type(element)}')
        if isinstance(sigma, float):
            sigma = [sigma, sigma]
        if isinstance(sigma, (list, tuple)) and len(sigma) == 1:
            sigma = [sigma[0], sigma[0]]
        self.sigma = sigma

        self.interpolation = _normalize_interpolation(interpolation)

        if isinstance(fill, (int, float)):
            fill = [float(fill)]
        elif isinstance(fill, (list, tuple)):
            fill = [float(f) for f in fill]
        else:
            raise TypeError(f'fill should be int or float or a list or tuple of them. Got {type(fill)}')
        self.fill = fill

    @staticmethod
    def get_params(alpha: list[float], sigma: list[float], size: list[int]) -> TN:
        height, width = size
        dx = np.random.rand(1, 1, height, width).astype(np.float32) * 2.0 - 1.0
        if sigma[0] > 0.0:
            kx = int(8 * sigma[0] + 1)
            if kx % 2 == 0:
                kx += 1
            dx = _gaussian_blur_array(dx, [kx, kx], sigma)
        dx = dx * alpha[0] / width

        dy = np.random.rand(1, 1, height, width).astype(np.float32) * 2.0 - 1.0
        if sigma[1] > 0.0:
            ky = int(8 * sigma[1] + 1)
            if ky % 2 == 0:
                ky += 1
            dy = _gaussian_blur_array(dy, [ky, ky], sigma)
        dy = dy * alpha[1] / height
        displacement = np.concatenate([dx, dy], axis=1).transpose(0, 2, 3, 1)
        return as_tensor(displacement)

    def __call__(self, img: Any) -> Any:
        _, height, width = _get_image_dimensions(img)
        displacement = self.get_params(self.alpha, self.sigma, [height, width])
        displacement_array = displacement.detach().cpu().numpy()
        if isinstance(img, Image.Image):
            array = _pil_to_chw(img)
            result = _elastic_transform_numpy(array, displacement_array, self.interpolation, self.fill)
            out = _array_chw_to_pil(result)
            if out.mode != img.mode:
                out = _pil_from_array(result[0], img.mode) if result.shape[0] == 1 else out.convert(img.mode)
            return out
        if isinstance(img, TN):
            array = img.detach().cpu().numpy()
            result = _elastic_transform_numpy(array, displacement_array, self.interpolation, self.fill)
            return as_tensor(result, device=img.device)
        raise TypeError(f'Expected PIL.Image or TN tensor, got {type(img)}')

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(alpha={self.alpha}, sigma={self.sigma}, '
                f'interpolation={self.interpolation}, fill={self.fill})')


class AugMix(Transform):
    """AugMix 数据增强，对齐 torchvision.transforms.AugMix。"""

    def __init__(self, severity: int = 3, mixture_width: int = 3, chain_depth: int = -1,
                 alpha: float = 1.0, all_ops: bool = True,
                 interpolation: InterpolationMode | int = InterpolationMode.BILINEAR,
                 fill: list[float] | None = None) -> None:
        self._PARAMETER_MAX = 10
        if not (1 <= severity <= self._PARAMETER_MAX):
            raise ValueError(f'The severity must be between [1, {self._PARAMETER_MAX}]. Got {severity} instead.')
        self.severity = severity
        self.mixture_width = mixture_width
        self.chain_depth = chain_depth
        self.alpha = alpha
        self.all_ops = all_ops
        self.interpolation = _normalize_interpolation(interpolation)
        self.fill = fill

    @staticmethod
    def _linspace_float32(start: float, stop: float, num_bins: int) -> np.ndarray:
        """复现 torch.linspace(float32) 的双端对称填充算法。"""
        start32 = np.float32(start)
        stop32 = np.float32(stop)
        step = np.float32((stop32 - start32) / np.float32(num_bins - 1))
        values = np.empty(num_bins, dtype=np.float32)
        half = num_bins // 2
        for i in range(half):
            values[i] = start32 + np.float32(i) * step
        for i in range(half, num_bins):
            values[i] = stop32 - np.float32(num_bins - 1 - i) * step
        if num_bins % 2 == 1:
            values[half] = (start32 + stop32) / np.float32(2.0)
        return values

    def _augmentation_space(self, num_bins: int, image_size: tuple[int, int]) -> dict[str, tuple]:
        space = {
            'ShearX': (self._linspace_float32(0.0, 0.3, num_bins), True),
            'ShearY': (self._linspace_float32(0.0, 0.3, num_bins), True),
            'TranslateX': (self._linspace_float32(0.0, image_size[1] / 3.0, num_bins), True),
            'TranslateY': (self._linspace_float32(0.0, image_size[0] / 3.0, num_bins), True),
            'Rotate': (self._linspace_float32(0.0, 30.0, num_bins), True),
            'Posterize': (4 - np.round(np.arange(num_bins) / ((num_bins - 1) / 4)).astype(np.int64), False),
            'Solarize': (self._linspace_float32(255.0, 0.0, num_bins), False),
            'AutoContrast': (np.float32(0.0), False),
            'Equalize': (np.float32(0.0), False),
        }
        if self.all_ops:
            space.update({
                'Brightness': (self._linspace_float32(0.0, 0.9, num_bins), True),
                'Color': (self._linspace_float32(0.0, 0.9, num_bins), True),
                'Contrast': (self._linspace_float32(0.0, 0.9, num_bins), True),
                'Sharpness': (self._linspace_float32(0.0, 0.9, num_bins), True),
            })
        return space

    def _pil_to_tensor(self, img: Image.Image) -> TN:
        return as_tensor(_pil_to_chw(img))

    def _tensor_to_pil(self, img: TN) -> Image.Image:
        return _array_chw_to_pil(img.detach().cpu().numpy())

    def _sample_dirichlet(self, params: Any) -> np.ndarray:
        """独立方法便于测试替换，默认使用 numpy 采样 Dirichlet。"""
        params_array = np.atleast_2d(np.asarray(params, dtype=np.float32))
        return np.stack([np.random.dirichlet(row) for row in params_array]).astype(np.float32)

    def __call__(self, orig_img: Any) -> Any:
        is_pil = isinstance(orig_img, Image.Image)
        channels, height, width = _get_image_dimensions(orig_img)
        if is_pil:
            img = self._pil_to_tensor(orig_img)
        elif isinstance(orig_img, TN):
            img = orig_img
        else:
            raise TypeError(f'Expected PIL.Image or TN tensor, got {type(orig_img)}')

        arr = img.detach().cpu().numpy()
        orig_dims = arr.shape
        at_least_4d = arr.reshape([1] * max(4 - arr.ndim, 0) + list(orig_dims))
        batch_n = int(np.prod(at_least_4d.shape[:-3])) if at_least_4d.ndim > 4 else int(at_least_4d.shape[0])
        batch = at_least_4d.reshape(batch_n, channels, height, width)
        batch_dims = (batch_n, 1, 1, 1)

        op_meta = self._augmentation_space(self._PARAMETER_MAX, (height, width))
        m = self._sample_dirichlet(np.tile(np.array([self.alpha, self.alpha], dtype=np.float32), (batch_n, 1)))
        combined_weights = self._sample_dirichlet(
            np.tile(np.array([self.alpha] * self.mixture_width, dtype=np.float32), (batch_n, 1))
        ) * m[:, 1].reshape(batch_n, 1)

        mix = m[:, 0].reshape(batch_dims) * batch.astype(np.float32)
        for i in range(self.mixture_width):
            aug = batch
            depth = self.chain_depth if self.chain_depth > 0 else random.randint(1, 3)
            for _ in range(depth):
                op_index = random.randrange(len(op_meta))
                op_name = list(op_meta.keys())[op_index]
                magnitudes, signed = op_meta[op_name]
                if np.ndim(magnitudes) > 0:
                    magnitude = float(magnitudes[random.randrange(self.severity)])
                else:
                    magnitude = 0.0
                if signed and random.randint(0, 1):
                    magnitude *= -1.0
                aug = _apply_autoaugment_op_tn(
                    as_tensor(aug, device=img.device), op_name, magnitude, self.interpolation, self.fill
                ).detach().cpu().numpy()
            mix = mix + combined_weights[:, i].reshape(batch_dims) * aug.astype(np.float32)
        mix = mix.reshape(orig_dims).astype(img.dtype)

        if is_pil:
            return self._tensor_to_pil(as_tensor(mix, device=img.device))
        return as_tensor(mix, device=img.device)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(severity={self.severity}'
                f', mixture_width={self.mixture_width}'
                f', chain_depth={self.chain_depth}'
                f', alpha={self.alpha}'
                f', all_ops={self.all_ops}'
                f', interpolation={self.interpolation}'
                f', fill={self.fill})')