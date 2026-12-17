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
adnn Library Serialization Module: Model Persistence and Data Storage

This module provides comprehensive serialization and deserialization capabilities for the
adnn machine learning framework. It implements save and load functions for persisting
adnn tensors, parameters, modules, and training states to disk, with an interface
compatible with PyTorch's torch.save and torch.load functions.

Main features:
    - Tensor serialization: Efficient saving and loading of adnn tensors with
      gradient information and computation graph metadata
    - Module persistence: Complete model state serialization including parameters,
      buffers, and submodule hierarchies
    - Training checkpointing: Save and restore training states for resuming training
    - Multiple format support: Flexible serialization formats including pickle and
      custom binary formats
    - Cross-platform compatibility: Ensures models can be saved and loaded across
      different platforms and Python versions
    - Memory-efficient loading: Lazy loading mechanisms for large models and datasets

Using this module, you can save trained models, checkpoint training progress,
and share models across different environments, with full compatibility with
PyTorch's serialization ecosystem.
"""

from __future__ import annotations

import numpy as np
import pickle
import os
import sys
import io
import uuid
import struct
import zipfile
from typing import Any
from .tensordef import as_tensor
from ..nn.module import Parameter
from ..cuda import Device, cp

# Magic number for adnn serialization format
# This unique identifier is used to verify the validity of serialized files
# and ensure compatibility with adnn's serialization system.
# 
# The value is identical to PyTorch's magic number so that legacy (non-zip) files can be
# shared between the two frameworks; only the zip layout differs (adnn inlines tensor data
# in data.pkl while PyTorch writes separate data/<key> storage records).
# 
# Usage:
# - Written to the beginning of legacy serialized files during save operations
# - Verified during load operations to detect corrupt or incompatible files
MAGIC_NUMBER = 0x1950A86A20F9469CFC6C

# Protocol version for adnn serialization format
# This version number is used to track changes in the serialization format
# and ensure compatibility between different versions of adnn.
# 
# When the serialization format changes in a way that breaks backward compatibility,
# this version number should be incremented.
# 
# Usage:
# - Written to serialized files during save operations
# - Verified during load operations to ensure format compatibility
PROTOCOL_VERSION = 1001


def _is_zipfile(f) -> bool:
    """检查文件是否是ZIP文件"""
    start = f.tell()
    local_header_magic_number = b"PK\x03\x04"
    read_bytes = f.read(len(local_header_magic_number))
    f.seek(start)
    return read_bytes == local_header_magic_number


def _open_file_like(f, mode):
    """打开文件或返回文件对象"""
    if isinstance(f, (str, os.PathLike)):
        return open(f, mode)
    return f


def _open_zipfile_writer(f):
    """打开ZIP文件用于写入"""
    if isinstance(f, (str, os.PathLike)):
        zf = zipfile.ZipFile(f, 'w', compression=zipfile.ZIP_STORED, allowZip64=True)
        writer = _ZipFileWriter(zf)
        return writer
    return _ZipFileWriter(f)


def _open_zipfile_reader(f):
    """打开ZIP文件用于读取"""
    if isinstance(f, (str, os.PathLike)):
        zf = zipfile.ZipFile(f, 'r', allowZip64=True)
        reader = _ZipFileReader(zf, should_close=True)
        return reader
    else:
        # f 已经是文件对象，不要关闭它
        # 创建一个临时的BytesIO来避免文件指针问题
        f.seek(0)
        data = f.read()
        f.seek(0)
        zf = zipfile.ZipFile(io.BytesIO(data), 'r', allowZip64=True)
        reader = _ZipFileReader(zf, should_close=True)
        return reader


class _ZipFileReader:
    """ZIP文件读取器，兼容torch的接口"""
    def __init__(self, zipfile_obj, should_close=True):
        if isinstance(zipfile_obj, zipfile.ZipFile):
            self.zipfile = zipfile_obj
        else:
            self.zipfile = zipfile_obj.zipfile
        self._should_close = should_close
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._should_close:
            self.zipfile.close()
    
    def get_record(self, name):
        """获取记录内容"""
        return self.zipfile.read(name)
    
    def write_record(self, name, data, length):
        """写入记录（仅用于兼容接口）"""
        raise NotImplementedError("write_record not supported on reader")
    
    def write_record_metadata(self, name, size):
        """写入记录元数据（仅用于兼容接口）"""
        raise NotImplementedError("write_record_metadata not supported on reader")


class _ZipFileWriter:
    """ZIP文件写入器，兼容torch的接口"""
    def __init__(self, zipfile_obj):
        if isinstance(zipfile_obj, zipfile.ZipFile):
            self.zipfile = zipfile_obj
        elif hasattr(zipfile_obj, 'write'):
            # 如果是文件类对象（如BytesIO），创建一个ZipFile对象来包装它
            self.zipfile = zipfile.ZipFile(zipfile_obj, 'w', compression=zipfile.ZIP_STORED, allowZip64=True)
        else:
            self.zipfile = zipfile_obj.zipfile
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.zipfile.close()
    
    def write_record(self, name, data, length):
        """写入记录"""
        if isinstance(data, (bytes, bytearray)):
            self.zipfile.writestr(name, data)
        elif hasattr(data, '__array__'):
            self.zipfile.writestr(name, data.tobytes())
        else:
            self.zipfile.writestr(name, data)
    
    def write_record_metadata(self, name, size):
        """写入记录元数据（仅写入空数据）"""
        self.zipfile.writestr(name, b'\x00' * size)


def _maybe_decode_ascii(bytes_str):
    """将字节串解码为ASCII字符串"""
    if isinstance(bytes_str, bytes):
        return bytes_str.decode('ascii')
    return bytes_str


def _get_storage_type_name(storage_type):
    """取 torch 存储类型的名字（torch 的 pid 里是类对象，兼容字符串输入）"""
    if isinstance(storage_type, str):
        return storage_type
    return getattr(storage_type, "__name__", str(storage_type))


def _get_dtype_from_storage_type(storage_type):
    """从存储类型获取dtype

    torch 的 persistent id 里的存储类型是类对象（如 ``torch.FloatStorage``），
    旧版 adnn 自己写的是字符串，这里统一取名字后查表。
    """
    dtype_map = {
        'FloatStorage': np.dtype(np.float32),
        'DoubleStorage': np.dtype(np.float64),
        'HalfStorage': np.dtype(np.float16),
        'ByteStorage': np.dtype(np.uint8),
        'CharStorage': np.dtype(np.int8),
        'ShortStorage': np.dtype(np.int16),
        'IntStorage': np.dtype(np.int32),
        'LongStorage': np.dtype(np.int64),
        'BoolStorage': np.dtype(np.bool_),
        'ComplexFloatStorage': np.dtype(np.complex64),
        'ComplexDoubleStorage': np.dtype(np.complex128),
    }
    name = _get_storage_type_name(storage_type)
    if name == 'BFloat16Storage':
        raise RuntimeError(
            "bfloat16 checkpoints are not supported: numpy/adnn has no bfloat16 dtype. "
            "Convert the tensor to float32 (or float16) before saving.")
    if name not in dtype_map:
        raise RuntimeError(f"Unknown storage type: {name}")
    return dtype_map[name]


def _get_element_size(dtype):
    """获取dtype的元素大小"""
    return np.dtype(dtype).itemsize


def _storage_device_index(location):
    """解析 'cuda:N' 中的设备索引，缺省为当前设备"""
    if ':' in location:
        return int(location.split(':', 1)[1])
    return None


def _default_restore_location(storage, location):
    """默认的存储位置恢复函数

    与 torch 一致：按 location 里记录的设备（含索引）恢复；没有 CuPy 时保持 CPU。
    """
    if location == 'cpu':
        return storage
    if location.startswith('cuda'):
        if cp is None:
            return storage
        index = _storage_device_index(location)
        if isinstance(storage, np.ndarray):
            with cp.cuda.Device(index if index is not None else 0):
                return cp.asarray(storage)
        if isinstance(storage, cp.ndarray):
            target = index if index is not None else 0
            if storage.device.id != target:
                with cp.cuda.Device(target):
                    return cp.asarray(storage)
        return storage
    return storage


def _device_from_storage(storage):
    """根据存储数组所在位置推断设备字符串"""
    if cp is not None and isinstance(storage, cp.ndarray):
        return f'cuda:{storage.device.id}'
    return 'cpu'


def _get_restore_location(map_location):
    """获取存储位置恢复函数"""
    if map_location is None:
        return _default_restore_location
    elif isinstance(map_location, dict):
        def restore_location(storage, location):
            location = map_location.get(location, location)
            return _default_restore_location(storage, location)
        return restore_location
    elif isinstance(map_location, (str, bytes)):
        def restore_location(storage, location):
            return _default_restore_location(storage, map_location)
        return restore_location
    elif isinstance(map_location, Device):
        def restore_location(storage, location):
            return _default_restore_location(storage, str(map_location))
        return restore_location
    else:
        def restore_location(storage, location):
            result = map_location(storage, location)
            if result is None:
                result = _default_restore_location(storage, location)
            return result
        return restore_location


def _reshape_data(data, shape):
    """把底层数组整理成指定形状，并保证结果可写、连续"""
    if isinstance(data, np.ndarray):
        data = data.reshape(shape)
        if not data.flags.writeable:
            data = data.copy()
        return data
    if cp is not None and isinstance(data, cp.ndarray):
        return data.reshape(shape)
    return data


def _make_tensor_constructor(restore_location):
    """
    生成张量重建函数（携带本次加载的 map_location 语义）

    adnn 自身格式把数据内联在 pickle 里，没有独立的 storage 记录，因此 map_location
    只能在重建张量时生效；这里根据恢复后的数组所在位置反推设备。
    """
    def _tensor_constructor(data, shape, dtype_str, device_str, requires_grad):
        if data is None:
            return None

        # 让 map_location / 默认恢复逻辑作用于数据，再按结果推断设备
        data = restore_location(data, device_str)
        data = _reshape_data(data, shape)
        device = _device_from_storage(data)

        return as_tensor(data, dtype=np.dtype(dtype_str), device=Device(device),
                         requires_grad=requires_grad)

    return _tensor_constructor


def _make_parameter_constructor(restore_location):
    """生成参数重建函数（规则同 _make_tensor_constructor）"""
    tensor_constructor = _make_tensor_constructor(restore_location)

    def _parameter_constructor(*args):
        if len(args) == 2 and args[0] is None:
            # 空参数情况
            return Parameter(None, args[1])
        if len(args) == 5:
            data, shape, dtype_str, device_str, requires_grad = args
            if data is None:
                return Parameter(None, requires_grad)
            tensor_obj = tensor_constructor(data, shape, dtype_str, device_str, requires_grad)
            return Parameter(tensor_obj, requires_grad)
        raise ValueError(f"Invalid arguments for Parameter constructor: {args}")

    return _parameter_constructor


# 模块级构造器：必须是模块级函数，pickle 才能按限定名引用（TN/Parameter 的 __reduce__ 用它们）
def _tensor_constructor(data, shape, dtype_str, device_str, requires_grad):
    """从序列化数据重建 adnn 张量（默认恢复逻辑，供 pickle 与外部调用）"""
    return _make_tensor_constructor(_default_restore_location)(
        data, shape, dtype_str, device_str, requires_grad)


def _parameter_constructor(*args):
    """从序列化数据重建 adnn 参数（默认恢复逻辑，供 pickle 与外部调用）"""
    return _make_parameter_constructor(_default_restore_location)(*args)

# pickle 里可能出现的 adnn 序列化模块名
_ADNN_SERIALIZATION_MODULES = ('adnn.core.serialization', 'adnn.serialization')


def _rebuild_from_storage(storage, storage_offset, size, stride, copy_view=True):
    """按 offset/size/stride 从存储还原数组

    torch 的存储是"扁平 + 视图元数据"语义，非连续张量（转置、切片）只能靠 stride
    还原；直接 reshape 会得到错误数值。

    copy_view=False 时保留对 storage 的视图而不复制，供 legacy 格式使用：那里的存储
    数据在反序列化之后才读入，必须让张量共享同一块内存才能看到最终数据。
    """
    size = tuple(int(s) for s in (size if size is not None else ()))
    offset = int(storage_offset or 0)

    if stride is None:
        stride, acc = [], 1
        for dim in reversed(size):
            stride.insert(0, acc)
            acc *= dim
    stride = tuple(int(s) for s in stride)

    # 负 stride（如 torch.flip 的结果）下 storage_offset 指向逻辑首元素，
    # 视图起点要前移到最小下标，否则会越界读到存储之外
    start = offset + sum((dim - 1) * st for dim, st in zip(size, stride) if st < 0)
    base = storage[start:]

    xp = cp if (cp is not None and isinstance(base, cp.ndarray)) else np
    if any(dim == 0 for dim in size):
        view = xp.empty(size, dtype=base.dtype)
        copy_view = True  # 空数组不与存储共享内存
    elif not size:
        view = base[:1].reshape(())
    else:
        view = xp.lib.stride_tricks.as_strided(
            base[offset - start:], shape=size,
            strides=tuple(st * base.dtype.itemsize for st in stride))

    # 复制成连续、可写的数组（torch 载入的张量同样是可写的）
    return view.copy() if copy_view else view


def _build_tensor(storage, storage_offset, size, stride, requires_grad, copy_view=True):
    """按存储 + 视图元数据创建 adnn 张量"""
    data = _rebuild_from_storage(storage, storage_offset, size, stride, copy_view=copy_view)
    requires_grad = bool(requires_grad) and data.dtype.kind in 'fc'
    return as_tensor(data, device=Device(_device_from_storage(data)),
                     requires_grad=requires_grad)


def _rebuild_tensor(*args, **kwargs):
    """替代 torch 的 _rebuild_tensor / _rebuild_tensor_v2"""
    if len(args) < 3:
        raise RuntimeError(f"Unexpected _rebuild_tensor arguments: {args}")
    storage, storage_offset, size = args[0], args[1], args[2]
    stride = args[3] if len(args) > 3 else kwargs.get("stride")
    requires_grad = bool(args[4]) if len(args) > 4 and isinstance(args[4], bool) else False
    return _build_tensor(storage, storage_offset, size, stride, requires_grad)


def _rebuild_parameter(*args, **kwargs):
    """替代 torch 的 _rebuild_parameter / _rebuild_parameter_with_state"""
    data = args[0] if args else kwargs.get("data")
    requires_grad = bool(args[1]) if len(args) > 1 else True
    return Parameter(data, requires_grad)


def _make_class_finder(restore_location, copy_view=True):
    """生成 find_class 实现：把 adnn / torch 的重建函数绑定到本次加载的 map_location"""
    tensor_constructor = _make_tensor_constructor(restore_location)
    parameter_constructor = _make_parameter_constructor(restore_location)

    def rebuild_tensor(*args, **kwargs):
        if len(args) < 3:
            raise RuntimeError(f"Unexpected _rebuild_tensor arguments: {args}")
        storage, storage_offset, size = args[0], args[1], args[2]
        stride = args[3] if len(args) > 3 else kwargs.get("stride")
        requires_grad = bool(args[4]) if len(args) > 4 and isinstance(args[4], bool) else False
        return _build_tensor(storage, storage_offset, size, stride, requires_grad,
                             copy_view=copy_view)

    def find_class(module, name, default):
        if module in _ADNN_SERIALIZATION_MODULES:
            if name == '_tensor_constructor':
                return tensor_constructor
            if name == '_parameter_constructor':
                return parameter_constructor
        if module == 'torch._utils':
            if name in ('_rebuild_tensor', '_rebuild_tensor_v2'):
                return rebuild_tensor
            if name in ('_rebuild_parameter', '_rebuild_parameter_with_state'):
                return _rebuild_parameter
        return default(module, name)

    return find_class


def save(obj: Any, f: str | os.PathLike | Any,
         pickle_module: Any = None,
         pickle_protocol: int = 2,
         _use_new_zipfile_serialization: bool = True,
         _disable_byteorder_record: bool = False) -> None:
    """
    将对象保存到磁盘文件，格式与PyTorch兼容（参数名与torch.save逐一对齐）。
    
    此函数使用与PyTorch兼容的序列化格式保存adnn张量、参数、模块或任何Python对象
    到磁盘文件。注意：adnn把张量数据内联在data.pkl里，而PyTorch写入独立的
    data/<key>存储记录，因此PyTorch能把adnn文件读回为adnn对象，反之亦然，
    但不会把对方张量转换成自己的类型。
    
    参数：
        obj: 要保存的对象。可以是张量、参数、模块或任何可pickle的对象
        f: 要写入的文件路径或类文件对象
        pickle_module: 用于pickle的模块（默认：pickle）
        pickle_protocol: Pickle协议版本（默认：2）
        _use_new_zipfile_serialization: 是否使用基于zip的序列化（默认：True）
        _disable_byteorder_record: 是否禁用字节序记录（内部使用）
        
    示例：
        >>> import adnn
        >>> # 保存张量
        >>> tensor = adnn.randn(3, 4)
        >>> adnn.save(tensor, 'tensor.pt')
        >>> 
        >>> # 保存模块
        >>> model = adnn.nn.Linear(10, 5)
        >>> adnn.save(model.state_dict(), 'model_weights.pt')
        >>> 
        >>> # 保存多个对象
        >>> adnn.save({
        ...     'model': model.state_dict(),
        ...     'optimizer_state': optimizer.state_dict(),
        ...     'epoch': 10
        ... }, 'checkpoint.pt')
    """
    if pickle_module is None:
        pickle_module = pickle
    
    if isinstance(f, (str, os.PathLike)):
        f = os.fspath(f)
    
    if _use_new_zipfile_serialization:
        with _open_zipfile_writer(f) as opened_zipfile:
            _save(
                obj,
                opened_zipfile,
                pickle_module,
                pickle_protocol,
                _disable_byteorder_record,
            )
            return
    else:
        with _open_file_like(f, 'wb') as opened_file:
            _legacy_save(obj, opened_file, pickle_module, pickle_protocol)


def _save(obj, zip_file, pickle_module, pickle_protocol, _disable_byteorder_record):
    """使用ZIP格式保存对象（兼容PyTorch格式）"""
        
def _save(obj, zip_file, pickle_module, pickle_protocol, _disable_byteorder_record):
    """使用ZIP格式保存对象（兼容PyTorch格式）

    adnn 的张量/参数通过 __reduce__ 内联底层数据，没有独立的 storage 对象，
    因此不使用 persistent_id，直接把对象 pickle 进 data.pkl。
    """
    data_buf = io.BytesIO()
    pickle_module.dump(obj, data_buf, protocol=pickle_protocol)
    data_value = data_buf.getvalue()

    # 创建一个随机的子目录名称，就像PyTorch一样
    subdir = uuid.uuid4().hex[:8]

    zip_file.write_record(f"{subdir}/data.pkl", data_value, len(data_value))
    zip_file.write_record(f"{subdir}/.format_version", "1", len("1"))
    zip_file.write_record(f"{subdir}/.storage_alignment", "64", len("64"))

    if not _disable_byteorder_record:
        if sys.byteorder not in ["little", "big"]:
            raise ValueError("Unknown endianness type: " + sys.byteorder)
        zip_file.write_record(f"{subdir}/byteorder", sys.byteorder, len(sys.byteorder))

    # 添加version文件，PyTorch需要它
    zip_file.write_record(f"{subdir}/version", "1", len("1"))


def _legacy_save(obj, f, pickle_module, pickle_protocol):
    """使用传统格式（非 zip）保存对象

    adnn 的张量在 __reduce__ 里内联底层数据，没有独立的 storage 对象可拦截，因此这里
    直接按常规 pickle 写出对象，再写一个空的 storage key 列表保持文件结构一致。
    因此 adnn 的 legacy 文件可以被本模块读回，但读不了 torch 的 legacy 文件（其存储
    与对象分段存放），读取端会给出明确提示。
    """
    sys_info = dict(
        protocol_version=PROTOCOL_VERSION,
        little_endian=sys.byteorder == "little",
        type_sizes=dict(
            short=struct.Struct("=h").size,
            int=struct.Struct("=i").size,
            long=struct.Struct("=l").size,
        ),
    )

    pickle_module.dump(MAGIC_NUMBER, f, protocol=pickle_protocol)
    pickle_module.dump(PROTOCOL_VERSION, f, protocol=pickle_protocol)
    pickle_module.dump(sys_info, f, protocol=pickle_protocol)
    pickle_module.dump(obj, f, protocol=pickle_protocol)
    pickle_module.dump([], f, protocol=pickle_protocol)
    f.flush()


def load(f: str | os.PathLike | Any,
         map_location: Any | None = None,
         pickle_module: Any = None,
         *,
         weights_only: bool | None = None,
         mmap: bool | None = None,
         **pickle_load_args: Any) -> Any:
    """
    从磁盘文件加载对象，格式与PyTorch兼容（参数名与torch.load逐一对齐）。
    
    此函数使用与PyTorch兼容的反序列化格式从磁盘文件加载adnn张量、参数、模块或任何Python对象。
    
    参数：
        f: 要读取的文件路径或类文件对象
        map_location: 指定如何重新映射存储位置的函数或字典
        pickle_module: 用于unpickle的模块（默认：pickle）
        weights_only: 仅为对齐torch.load的接口而保留；adnn没有受限反序列化器，
            传True会直接报错而不是静默放宽限制
        mmap: 仅为对齐torch.load的接口而保留；传True会直接报错
        **pickle_load_args: 传递给pickle.load的额外参数
        
    返回：
        加载的对象
        
    示例：
        >>> import adnn
        >>> # 加载张量
        >>> tensor = adnn.load('tensor.pt')
        >>> 
        >>> # 加载模型权重
        >>> state_dict = adnn.load('model_weights.pt')
        >>> model.load_state_dict(state_dict)
        >>> 
        >>> # 加载检查点
        >>> checkpoint = adnn.load('checkpoint.pt')
        >>> model.load_state_dict(checkpoint['model'])
        >>> optimizer.load_state_dict(checkpoint['optimizer_state'])
        >>> epoch = checkpoint['epoch']
    """
    if weights_only:
        raise NotImplementedError(
            "weights_only=True is not supported: adnn has no restricted unpickler. "
            "Use weights_only=False (default) or torch.load for restricted loading.")
    if mmap:
        raise NotImplementedError("mmap=True is not supported by adnn.load.")

    if pickle_module is None:
        pickle_module = pickle
    
    if isinstance(f, (str, os.PathLike)):
        with _open_file_like(f, 'rb') as opened_file:
            return _load(opened_file, map_location, pickle_module, **pickle_load_args)
    else:
        return _load(f, map_location, pickle_module, **pickle_load_args)


def _load(f, map_location, pickle_module, **pickle_load_args):
    """加载对象（兼容PyTorch格式）

    与 torch 一致：按文件头判断 zip / legacy，不做"zip 失败就静默回退 legacy"的兜底，
    否则真实错误会被 legacy 解析的无关异常掩盖。
    """
    is_zip = False
    try:
        is_zip = _is_zipfile(f)
    except Exception:
        f.seek(0)

    if is_zip:
        f.seek(0)
        zip_file = _open_zipfile_reader(f)
        try:
            return _load_from_zip(zip_file, map_location, pickle_module, **pickle_load_args)
        finally:
            if hasattr(zip_file, '__exit__'):
                zip_file.__exit__(None, None, None)

    f.seek(0)
    return _legacy_load(f, map_location, pickle_module, **pickle_load_args)


def _load_from_zip(zip_file, map_location, pickle_module, **pickle_load_args):
    """从ZIP文件加载对象（兼容PyTorch格式）"""
    restore_location = _get_restore_location(map_location)
    loaded_storages = {}
    
    byteorderdata = None
    
    # 列出所有文件，找到子目录中的配置文件
    files = zip_file.zipfile.namelist()
    
    # 查找byteorder
    byteorder_file = None
    for file in files:
        if file.endswith("byteorder"):
            byteorder_file = file
            break
    
    if byteorder_file:
        byteorderdata = zip_file.get_record(byteorder_file)
    
    def load_tensor(dtype, numel, key, location):
        """加载张量数据"""
        # 尝试直接查找data/{key}文件
        try:
            name = f"data/{key}"
            data_bytes = zip_file.get_record(name)
        except KeyError:
            # 如果找不到，尝试在子目录中查找
            data_file = None
            for file in files:
                if file.endswith(f"data/{key}"):
                    data_file = file
                    break

            if data_file is None:
                raise KeyError(f"data/{key} not found in zip file")

            data_bytes = zip_file.get_record(data_file)

        expected = numel * _get_element_size(dtype)
        if len(data_bytes) < expected:
            raise RuntimeError(
                f"storage '{key}' is truncated: expected {expected} bytes for "
                f"{numel} elements of {dtype}, got {len(data_bytes)}")

        if byteorderdata is not None and byteorderdata.decode() != sys.byteorder:
            data_bytes = np.frombuffer(data_bytes, dtype=dtype).byteswap().tobytes()

        # np.frombuffer 是只读视图，重建张量时统一 copy，避免载入后的张量不可写
        storage = np.frombuffer(data_bytes, dtype=dtype)
        storage = restore_location(storage, location)

        return storage
    
    def persistent_load(saved_id):
        """自定义pickle的persistent_load方法"""
        typename = _maybe_decode_ascii(saved_id[0])
        data = saved_id[1:]
        
        if typename == "storage":
            storage_type_str, key, location, numel = data
            dtype = _get_dtype_from_storage_type(storage_type_str)
            
            if key in loaded_storages:
                storage = loaded_storages[key]
            else:
                storage = load_tensor(dtype, numel, key, _maybe_decode_ascii(location))
                loaded_storages[key] = storage
            
            # 直接返回numpy数组
            return storage
        
        return None
    
    find_class_impl = _make_class_finder(restore_location)

    class UnpicklerWrapper(pickle_module.Unpickler):
        def persistent_load(self, saved_id):
            return persistent_load(saved_id)

        def find_class(self, module, name):
            return find_class_impl(module, name, super().find_class)
    
    # 尝试直接查找data.pkl文件
    try:
        data_file = io.BytesIO(zip_file.get_record("data.pkl"))
    except KeyError:
        # 如果找不到，尝试在子目录中查找
        data_pkl_file = None
        for file in files:
            if file.endswith("data.pkl"):
                data_pkl_file = file
                break
        
        if data_pkl_file is None:
            raise KeyError("data.pkl not found in zip file")
        
        data_file = io.BytesIO(zip_file.get_record(data_pkl_file))
    
    unpickler = UnpicklerWrapper(data_file, **pickle_load_args)
    unpickler.persistent_load = persistent_load
    
    result = unpickler.load()
    
    return result


def _legacy_load(f, map_location, pickle_module, **pickle_load_args):
    """使用传统格式（非 zip）加载对象

    支持两种布局：
    - adnn 自己写出的：magic/protocol/sys_info + 内联对象 + 空 key 列表
    - torch 的 legacy：magic/protocol/sys_info + 对象 + key 列表 + 各存储的原始字节，
      存储数据位于 pickle 之后，因此先分配占位数组（张量持有其视图），读完数据再原地填充
    """
    restore_location = _get_restore_location(map_location)
    # 存储数据在对象之后才读入，张量必须共享占位数组而不是复制
    find_class_impl = _make_class_finder(restore_location, copy_view=False)
    storages = {}

    # 极老版本的 torch legacy 是 tar 包：偏移 257 处的 magic 为 "ustar"
    f.seek(0)
    head = f.read(262)
    f.seek(0)
    if head[257:262] == b'ustar':
        raise RuntimeError(
            "tar-based legacy checkpoints are not supported; "
            "re-save with the default zip format (torch.save) and load again.")

    def persistent_load(saved_id):
        typename = _maybe_decode_ascii(saved_id[0])
        if typename != 'storage':
            raise RuntimeError(f"Unexpected persistent id: {saved_id!r}")
        storage_type, key, location, numel = saved_id[1:5]
        key = _maybe_decode_ascii(key)
        if key not in storages:
            dtype = _get_dtype_from_storage_type(storage_type)
            placeholder = np.empty(int(numel), dtype=dtype)
            storages[key] = restore_location(placeholder, _maybe_decode_ascii(location))
        return storages[key]

    class UnpicklerWrapper(pickle_module.Unpickler):
        def persistent_load(self, saved_id):
            return persistent_load(saved_id)

        def find_class(self, module, name):
            return find_class_impl(module, name, super().find_class)

    unpickler = UnpicklerWrapper(f, **pickle_load_args)

    magic_number = unpickler.load()
    if magic_number != MAGIC_NUMBER:
        raise RuntimeError("Invalid magic number; corrupt file?")

    protocol_version = unpickler.load()
    if protocol_version != PROTOCOL_VERSION:
        raise RuntimeError(f"Invalid protocol version: {protocol_version}")

    unpickler.load()  # sys_info
    result = unpickler.load()

    # 存储 key 列表之后紧跟各存储的原始字节，按顺序原地填充占位数组
    storage_keys = unpickler.load()

    # torch 写存储时，若文件流不是"可直接读"的（如普通缓冲文件），每个存储前面会多一个
    # 8 字节的元素数前缀；用剩余字节数判断是否带前缀，避免猜测
    sizes = {key: int(storages[key].size * storages[key].dtype.itemsize) for key in storage_keys}
    start = f.tell()
    remaining = f.seek(0, os.SEEK_END) - start
    f.seek(start)
    has_prefix = remaining == sum(sizes.values()) + 8 * len(storage_keys)

    for key in storage_keys:
        storage = storages[key]
        if has_prefix:
            f.read(8)
        data_bytes = f.read(sizes[key])
        if len(data_bytes) < sizes[key]:
            raise RuntimeError(f"storage '{key}' is truncated: expected {sizes[key]} bytes, "
                               f"got {len(data_bytes)}")
        host = np.frombuffer(data_bytes, dtype=storage.dtype).reshape(storage.shape)
        storage[...] = host if isinstance(storage, np.ndarray) else cp.asarray(host)

    return result


