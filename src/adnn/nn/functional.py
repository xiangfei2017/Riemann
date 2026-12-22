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
Neural Network Functional Module for the adnn Library
This module implements essential building blocks for neural networks in the adnn library,
including various activation functions, loss functions, linear transformations, convolution operations,
and pooling functions. These functions serve as the foundation for the higher-level modules 
defined in activation.py, loss.py, conv.py, and pool.py.
Implemented Functions:
Linear Functions:
- linear: Linear transformation y = xA^T + b (compatible with torch.nn.functional.linear)
Activation Functions:
- sigmoid: Element-wise sigmoid function
- silu: Sigmoid Linear Unit (Swish) activation function
- tanh: Hyperbolic tangent activation function
- softmax: Softmax function along specified dimension
- log_softmax: Logarithm of softmax function for numerical stability
- relu: Rectified Linear Unit activation
- leaky_relu: Leaky ReLU with learnable negative slope
- prelu: Parametric ReLU with learnable parameters
- rrelu: Randomized ReLU with learnable bounds
- gelu: Gaussian Error Linear Unit
- softplus: Smooth approximation to ReLU
Convolution Functions:
- pad: Pad a tensor (compatible with torch.nn.functional.pad)
- conv1d: 1D convolution operation (compatible with torch.nn.functional.conv1d)
- conv2d: 2D convolution operation (compatible with torch.nn.functional.conv2d)
- conv3d: 3D convolution operation (compatible with torch.nn.functional.conv3d)
Pooling Functions:
- max_pool1d: 1D max pooling operation (compatible with torch.nn.functional.max_pool1d)
- max_pool2d: 2D max pooling operation (compatible with torch.nn.functional.max_pool2d)
- max_pool3d: 3D max pooling operation (compatible with torch.nn.functional.max_pool3d)
- avg_pool1d: 1D average pooling operation (compatible with torch.nn.functional.avg_pool1d)
- avg_pool2d: 2D average pooling operation (compatible with torch.nn.functional.avg_pool2d)
- avg_pool3d: 3D average pooling operation (compatible with torch.nn.functional.avg_pool3d)
- adaptive_avg_pool1d/2d/3d: Adaptive average pooling operations
- adaptive_max_pool1d/2d/3d: Adaptive max pooling operations
Loss Functions:
- mse_loss: Mean Squared Error loss
- l1_loss: L1 (absolute error) loss
- smooth_l1_loss: Smooth L1 loss
- cross_entropy: Cross entropy loss with optional label smoothing
- binary_cross_entropy: Binary cross entropy on probability inputs
- binary_cross_entropy_with_logits: Binary cross entropy with logits
- huber_loss: Huber loss
- nll_loss: Negative log likelihood loss
- kl_div: Kullback-Leibler divergence (point-wise form)
- poisson_nll_loss: Poisson negative log likelihood loss
- gaussian_nll_loss: Gaussian negative log likelihood loss
Utility Functions:
- one_hot: Convert class indices to one-hot encoded tensors
- _get_reduction: Helper function to handle reduction parameters
All functions in this module are designed to work with the adnn Tensor (TN) type and
support automatic differentiation through properly implemented backward functions.
"""
from __future__ import annotations
import builtins
import math
from ..core import *
from ..core.tensordef import _same_device
from ..core.tensorfuncs import _reject_complex

def linear(input: TN, weight: TN, bias: TN | None = None) -> TN:
    """
    应用线性变换：y = xA^T + b
    
    接口与torch.nn.functional.linear完全一致
    
    参数:
        input (TN): 输入张量，形状为 (*, in_features)
        weight (TN): 权重张量，形状为 (out_features, in_features)
        bias (TN, optional): 偏置张量，形状为 (out_features,)。默认为None
    
    返回:
        TN: 输出张量，形状为 (*, out_features)
    
    数学公式:
        output = input @ weight.T + bias
        
    其中：
        - input: 输入张量，形状为 (*, in_features)
        - weight: 权重矩阵，形状为 (out_features, in_features)
        - bias: 偏置向量，形状为 (out_features,)
        - output: 输出张量，形状为 (*, out_features)
    
    示例:
        >>> input = tensor([[1.0, 2.0], [3.0, 4.0]])  # (2, 2)
        >>> weight = tensor([[1.0, 0.0], [0.0, 1.0]])  # (2, 2)
        >>> bias = tensor([1.0, 2.0])  # (2,)
        >>> output = linear(input, weight, bias)
        >>> # 结果: [[2.0, 4.0], [4.0, 6.0]]
    
    注意:
        - 支持任意维度的输入张量，只要最后一个维度是in_features
        - 如果bias为None，则不添加偏置
        - 自动支持梯度计算
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(weight, TN):
        raise TypeError(f"Expected weight type to be TN tensor, but received type: {type(weight)}")
    if bias is not None and not isinstance(bias, TN):
        raise TypeError(f"Expected bias type to be TN tensor or None, but received type: {type(bias)}")
    
    if not _same_device(input, weight) or (bias is not None and not _same_device(bias, weight)):
        raise ValueError("input, weight, and bias must have the same device")
    
    # 检查维度兼容性
    if input.ndim < 1:
        raise ValueError("input must have at least 1 dimension")
    if weight.ndim != 2:
        raise ValueError("weight must be 2-dimensional")
    if bias is not None and bias.ndim != 1:
        raise ValueError("bias must be 1-dimensional")
    
    # 检查特征维度匹配
    in_features = input.shape[-1]
    weight_in_features = weight.shape[1]
    out_features = weight.shape[0]
    
    if in_features != weight_in_features:
        raise ValueError(f"input.shape[-1] ({in_features}) must equal weight.shape[1] ({weight_in_features})")
    
    if bias is not None and bias.shape[0] != out_features:
        raise ValueError(f"bias.shape[0] ({bias.shape[0]}) must equal weight.shape[0] ({out_features})")
    
    # 执行线性变换：input @ weight.T
    output = input @ weight.mT
    
    # 添加偏置（如果提供）
    if bias is not None:
        # 广播bias到output的形状
        # bias需要广播到output的所有维度，除了最后一个特征维度
        output = output + bias
    
    return output

def sigmoid(x: TN) -> TN:
    """
    Sigmoid 激活函数
    
    数学公式:
        sigmoid(x) = 1 / (1 + exp(-x))
    
    数值稳定性优化:
        - 实数：利用 exp(-|x|) 的等价分支形式，指数实部恒 <= 0，任何输入都不
          上溢，极端值自然收敛到 0 / 1
        - 复数：按实部符号选择稳定分支；在极点 iπ + 2πik 处发散
        - fp16：中间量提升到 fp32 计算后回转，精度与 torch 的 fp16 结果一致
    
    参数:
        x (TN): 输入张量，形状任意
        
    返回:
        TN: Sigmoid 激活后的张量，输出范围 (0, 1)
        
    示例:
        >>> x = tensor([-1.0, 0.0, 1.0])
        >>> sigmoid(x)
        tensor([0.2689, 0.5000, 0.7311])
    """
    if not isinstance(x, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")
    x_data = x._array
    arrlib = x._get_array_lib()
    # ---- 类型处理：只决定计算精度与回转，不参与公式本身 ----
    # fp16 的动态范围和舍入精度不足以承载 exp / 除法的中间量，计算时统一提升到
    # fp32，最后再转回原 dtype；这样类型策略与下面的数学表达式互不耦合。
    out_dtype = x_data.dtype
    compute_dtype = float32 if out_dtype == float16 else out_dtype
    calc = x_data if compute_dtype == out_dtype else x_data.astype(compute_dtype)
    # ---- 计算处理：与 dtype、设备无关的稳定解析式 ----
    if compute_dtype.kind == 'c':
        # 复数没有全序，按实部符号选择稳定分支：
        #   Re(x) >= 0: 1 / (1 + exp(-x))
        #   Re(x) <  0: exp(x) / (1 + exp(x))
        # 两支的指数实部都 <= 0，不会上溢；同时避开 numpy/cupy 对实部溢出的复数
        # 取 exp 时虚部得到 inf·0=nan 的问题（torch 的 exp 对 inf+0j 有特判）。
        nonneg = calc.real >= 0
        ez = arrlib.exp(arrlib.where(nonneg, -calc, calc))
        data = arrlib.where(nonneg, 1.0, ez) / (1.0 + ez)
    else:
        # 实数用等价改写：ez = exp(-|x|)，则
        #   x >= 0: sigmoid = 1 / (1 + ez)
        #   x <  0: sigmoid = ez / (1 + ez)
        # -|x| <= 0 保证 exp 永不上溢，极端负值下 ez 自然下溢为 0 并给出精确的
        # 饱和值，因此不需要 ±20 的硬截断，也不再产生 overflow 运行时警告。
        ez = arrlib.exp(-arrlib.abs(calc))
        data = arrlib.where(calc >= 0, 1.0, ez) / (1.0 + ez)
    # 回转原始 dtype（仅 fp16 提升时生效）
    if data.dtype != out_dtype:
        data = data.astype(out_dtype)
    
    ret = TN(data, 
        requires_grad = is_grad_enabled() and x.requires_grad
    )
    
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x,)
        ret._grad_rule = _sigmoid_grad
        ret._jvp_rule = _sigmoid_jvp
    return ret

def _sigmoid_jvp(frame, result_tensor: TN):
    """前向规则：y_t = y · (1 − y) · x_t，直接复用前向输出 y 避免重复计算。"""
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        return x_t * result_tensor * (1.0 - result_tensor)
    return None

def _sigmoid_grad(result_tensor: TN):
    """梯度：按 Wirtinger 约定对导数因子取共轭（实数时为恒等操作）。"""
    derivative = (result_tensor * (1.0 - result_tensor)).conj()
    return (result_tensor._grad_value * derivative,)

def silu(input: TN) -> TN:
    """
    Sigmoid Linear Unit (SiLU) 激活函数，也称为Swish
    
    参数:
        input (TN): 输入张量
    
    返回:
        TN: SiLU激活后的张量
    
    数学公式:
        silu(x) = x * sigmoid(x)
        
    其中：
        - input: 输入张量
        - sigmoid: sigmoid函数，1/(1 + exp(-x))
        - output: 输出张量，形状与输入相同
    
    示例:
        >>> input = tensor([-2.0, 0.0, 2.0])
        >>> output = silu(input)
        >>> # 结果约: [-0.2384, 0.0, 1.7616]
    
    注意:
        - SiLU是平滑的非单调激活函数
        - 相比ReLU，在某些任务上表现更好
        - 前向复用 sigmoid 输出，供直接梯度 / 前向规则使用
        - 与PyTorch的F.silu行为完全一致
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    # SiLU = x · sigmoid(x)；sigmoid 结果保存在 parms 中供规则复用
    s = sigmoid(input)
    data = input._array * s._array
    ret = TN(
        data,
        requires_grad=is_grad_enabled() and input.requires_grad
    )
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (input,)
        ret.parms = (s,)
        ret._grad_rule = _silu_grad
        ret._jvp_rule = _silu_jvp
    return ret

def _silu_grad(result_tensor: TN):
    """SiLU 梯度：dy/dx = s + y·(1 − s)，其中 s = sigmoid(x)，y 为前向输出。"""
    s = result_tensor.parms[0]
    derivative = (s + result_tensor * (1.0 - s)).conj()
    return (result_tensor._grad_value * derivative,)

def _silu_jvp(frame, result_tensor: TN):
    """前向规则：y_t = (s + y·(1 − s))·x_t，复用 sigmoid 输出与前向结果。"""
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        s = result_tensor.parms[0]
        return (s + result_tensor * (1.0 - s)) * x_t
    return None

def _shift_logits(x: TN, dim: int, arrlib):
    """softmax / log_softmax 共用的平移计算。
    沿 dim 归约时，每组元素（同一次归一化的那组）单独平移。arrlib 由调用方
    传入（调用方计算 exp / log 时本来就需要它），避免在 helper 里重复解析后端。
    返回 (shifted, empty)：
        shifted = x - max(x)：实数按最大值、复数按实部最大值平移，避免 exp 上溢；
                  复数的全局相位 exp(-max) 在归一化时约掉，不影响结果；
        empty   = 该组元素是否全为 -inf。此时最大值也是 -inf，直接相减会得到
                  -inf - (-inf) = nan，故把平移量取 0；调用方据此把该组结果
                  定义为 0（softmax）或 -inf（log_softmax）。
    """
    if x.dtype.kind == 'c':
        max_result = x._array.real.max(axis=dim, keepdims=True)
    else:
        max_result = x._array.max(axis=dim, keepdims=True)
    empty = max_result == float('-inf')
    # 标量 0.0 保持 max_result 的 dtype，且省去一次全量分配
    shifted = x._array - arrlib.where(empty, 0.0, max_result)
    return shifted, empty

def _sum_keepdim(arr, dim: int, arrlib):
    """沿 dim 求和并保持维度。
    归约轴是最后一维时改用 BLAS 矩阵乘（ones 向量），实测比 numpy 的
    reduce 快一个数量级；其它轴退回普通求和。
    """
    ndim = arr.ndim
    d = dim if dim >= 0 else dim + ndim
    if d == ndim - 1:
        # ones 取 (C, 1)，矩阵乘直接得到 keepdim 形状，无需再扩维
        ones = arrlib.ones((arr.shape[-1], 1), dtype=arr.dtype)
        return arr @ ones
    return arr.sum(axis=dim, keepdims=True)

def _softmax_node(x: TN, data, dim: int) -> TN:
    """把已算好的 softmax 数值包装成张量节点（softmax 与 log_softmax 共用）。
    softmax 与 log_softmax 在前向都会先算出 softmax 的原始数组
    (e = exp(x - max)，p = e / sum(e))；log_softmax 的反向与 JVP 也需要同一个
    p。本函数负责把该数组挂到输入 x 上，并登记 softmax 自身的 grad/jvp 规则，
    调用方无需重复计算 exp，也不用各自处理建图逻辑。
    Args:
        x (TN): 输入张量（softmax 的自变量）。p 的梯度/JVP 都相对它定义，
            建图时它会被记为 p 的 fromvars。
        data: softmax 的数值结果（numpy/cupy 数组），形状与 x 相同。
            由调用方用已算好的 e/denom 直接传入，避免在这里重复求 exp。
        dim (int): 归一化所在的维度，仅存入 parms 供 _softmax_grad /
            _softmax_jvp 做归约时使用（本函数不参与数值计算）。
    Returns:
        TN: 包装后的 softmax 张量。需要建图时带 fromvars=(x,) 及
            _grad_rule/_jvp_rule；否则为 requires_grad=False 的常量节点。
    """
    requires_grad = is_grad_enabled() and x.requires_grad
    ret = TN(data, requires_grad=requires_grad)
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x,)
        ret.parms = (dim,)
        ret._grad_rule = _softmax_grad
        ret._jvp_rule = _softmax_jvp
    return ret

def softmax(x:TN, dim:int)->TN:
    """
    Softmax 激活函数
    
    数学公式:
        softmax(x_i) = exp(x_i) / sum(exp(x_j))
    
    使用数值稳定的实现：先减去最大值再计算指数。
    
    参数:
        x (TN): 输入张量
        dim (int): 计算 softmax 的维度
        
    返回:
        TN: Softmax 激活后的张量，沿指定 dim 维度的元素和为 1；
            沿 dim 归约的某组元素全为 -inf 时，该组输出全 0
        
    示例:
        >>> x = tensor([[1.0, 2.0, 3.0]])
        >>> softmax(x, dim=1)
        tensor([[0.0900, 0.2447, 0.6652]])
    """
    if not isinstance(x, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")
    # 确保dim是整数类型
    if not isinstance(dim, int):
        raise ValueError(f"dim must be an integer, got type: {type(dim)}")
    
    arrlib = x._get_array_lib()
    shifted, empty = _shift_logits(x, dim, arrlib)
    ex = arrlib.exp(shifted)
    denom = _sum_keepdim(ex, dim, arrlib)
    # 沿 dim 每组元素全为 -inf 时没有有效项，该组结果定义为全 0。
    ret_data = ex / arrlib.where(empty, 1.0, denom)
    return _softmax_node(x, ret_data, dim)

def _softmax_grad(result_tensor: TN):
    """梯度：grad = conj(y)·(g − Σ conj(y)·g)，实数时退化为 y·(g − Σ y·g)。"""
    y = result_tensor
    g = y._grad_value
    dim = y.parms[0]
    yc = y.conj()
    d = (yc*g).sum(dim=dim, keepdim=True)
    return (yc * (g - d),)

def _softmax_jvp(frame, result_tensor: TN):
    """前向规则：y_t = y · (x_t − Σ(y·x_t))。"""
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        dim = result_tensor.parms[0]
        y = result_tensor
        return y * (x_t - (y * x_t).sum(dim=dim, keepdim=True))
    return None

def log_softmax(x: TN, dim: int = -1) -> TN:
    """
    Log Softmax 激活函数
    数学公式（log-sum-exp 稳定形式）:
        令 m = max(x)，则
        log_softmax(x_i) = (x_i - m) - log(sum_j exp(x_j - m))
    减去最大值后 exp 的参数不大于 0，不会上溢；分母中至少含
    exp(0)=1，log 不会取到 0，避免了「先 softmax 再 log」在
    小概率元素下溢为 0 后得到 -inf 的问题。
    沿 dim 归约的某组元素全为 -inf 时，该组输出 -inf。
    参数:
        x (TN): 输入张量
        dim (int): 计算 log_softmax 的维度，默认为 -1（最后一维）
    返回:
        TN: Log Softmax 激活后的张量；沿 dim 归约的全 -inf 组输出 -inf
    示例:
        >>> x = tensor([[1.0, 2.0, 3.0]])
        >>> log_softmax(x, dim=1)
        tensor([[-2.4076, -1.4076, -0.4076]])
    """
    if not isinstance(x, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")
    # 确保dim是整数类型
    if not isinstance(dim, int):
        raise ValueError(f"dim must be an integer, got type: {type(dim)}")
    arrlib = x._get_array_lib()
    shifted, empty = _shift_logits(x, dim, arrlib)
    e = arrlib.exp(shifted)
    denom = _sum_keepdim(e, dim, arrlib)
    # 非全 -inf 组的指数和至少含 exp(0)=1，log 参数恒 >= 1；
    # 全 -inf 组取 log(1)=0，结果收敛为 -inf。
    # 这里顺带把分母修正为安全值，反向可直接用 e/denom 得到 softmax。
    denom = arrlib.where(empty, e.dtype.type(1.0), denom)
    lse = arrlib.log(denom)
    # shifted 是 _shift_logits 新建的私有数组，求完分母后已不再使用，
    # 就地减法复用其缓冲区，省去一次同尺寸分配与全量写回。
    shifted -= lse
    requires_grad = is_grad_enabled() and x.requires_grad
    ret = TN(shifted, requires_grad=requires_grad)
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x,)
        # 缓存 e 与安全分母：反向/JVP 用 e/denom 重建 softmax，免去重复 exp(y)
        ret.parms = (dim, e, denom)
        ret._grad_rule = _log_softmax_grad
        ret._jvp_rule = _log_softmax_jvp
    return ret

def _log_softmax_grad(result_tensor: TN):
    """梯度：g − conj(softmax)·Σg。
    用前向缓存的 e/denom 重建 softmax 节点（复用 softmax 的规则），规则本身
    是纯张量表达式；高阶导时该节点仍可正确回传到 x。
    """
    y = result_tensor
    g = y._grad_value
    dim, e, denom = y.parms
    x = y.fromvars[0]
    p = _softmax_node(x, e / denom, dim)
    # 复数才需要共轭；实数跳过 conj，避免一次全量拷贝
    pc = p.conj() if p.dtype.kind == 'c' else p
    return (g - pc * g.sum(dim=dim, keepdim=True),)

def _log_softmax_jvp(frame, result_tensor: TN):
    """前向规则：y_t = x_t − Σ(softmax·x_t)，softmax 复用前向缓存的 e/denom。"""
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        dim, e, denom = result_tensor.parms
        p = _softmax_node(x, e / denom, dim)
        return x_t - (p * x_t).sum(dim=dim, keepdim=True)
    return None

def relu(x: TN) -> TN:
    """
    ReLU (Rectified Linear Unit) 激活函数
    
    数学公式:
        ReLU(x) = max(0, x)
        
        即: 当 x > 0 时，输出 x；当 x <= 0 时，输出 0
    
    参数:
        x (TN): 输入张量，形状任意
        
    返回:
        TN: ReLU 激活后的张量，所有负值被置为 0
        
    示例:
        >>> x = tensor([-1.0, 0.0, 1.0, 2.0])
        >>> relu(x)
        tensor([0., 0., 1., 2.])
    """
    if not isinstance(x, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")
    
    # 复数无全序，ReLU 的 max(0, x) 没有公认定义，与 torch 一致直接报错
    _reject_complex('relu', x)
    arrlib = x._get_array_lib()
    data = arrlib.maximum(0, x._array)
    ret = TN(
        data, 
        requires_grad = is_grad_enabled() and x.requires_grad
    )
    
    # 注册梯度函数
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x,)
        ret._grad_rule = _relu_grad
        ret._jvp_rule = _relu_jvp
    return ret

def _relu_grad(result_tensor: TN):
    """梯度计算：输入>0时梯度为1，否则为0"""
    x = result_tensor.fromvars[0]
    mask = (x > 0.0) 
    return (result_tensor._grad_value * mask,)

def _relu_jvp(frame, result_tensor: TN):
    """前向规则：y_t = x_t · 1{x > 0}。"""
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        return x_t * (x > 0.0)
    return None

def leaky_relu(x: TN, alpha: float = 0.01) -> TN:
    """
    Leaky ReLU 激活函数
    
    数学公式:
        LeakyReLU(x) = x           (当 x > 0 时)
        LeakyReLU(x) = alpha * x   (当 x <= 0 时)
    
    参数:
        x (TN): 输入张量，形状任意
        alpha (float): 负值部分的斜率，默认为 0.01
        
    返回:
        TN: Leaky ReLU 激活后的张量
        
    示例:
        >>> x = tensor([-1.0, 0.0, 1.0])
        >>> leaky_relu(x, alpha=0.1)
        tensor([-0.1,  0.0,  1.0])
    """
    _reject_complex('leaky_relu', x)
    arrlib = x._get_array_lib()
    data = arrlib.where(x._array > 0, x._array, alpha * x._array)
    ret = TN(
        data, 
        requires_grad = is_grad_enabled() and x.requires_grad
    )
    
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x,)
        ret.parms = (alpha,)  # 保存alpha值供反向传播使用
        ret._grad_rule = _leaky_relu_grad
        ret._jvp_rule = _leaky_relu_jvp
    return ret

def _leaky_relu_grad(result_tensor: TN):
    alpha = result_tensor.parms[0]
    x = result_tensor.fromvars[0]
    # 计算梯度：x>0时梯度为1，否则为alpha
    mask = (x > 0.) 
    grad = result_tensor._grad_value * (mask + (1.0 - mask) * alpha).type(x.dtype)
    return (grad,)

def _leaky_relu_jvp(frame, result_tensor: TN):
    """前向规则：y_t = x_t · (mask + (1 − mask)·alpha)。"""
    alpha = result_tensor.parms[0]
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        mask = (x > 0.0)
        return x_t * (mask + (1.0 - mask) * alpha)
    return None

def prelu(x: TN, alpha: TN) -> TN:
    if not isinstance(x, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")
    _reject_complex('prelu', x, alpha)
    # 前向计算：alpha为可训练参数，用于控制负值的缩放
    arrlib = x._get_array_lib()
    data = arrlib.where(x._array > 0, x._array, alpha._array * x._array)
    ret = TN(
        data, 
        requires_grad = is_grad_enabled() and x.requires_grad
    )
    
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x, alpha)
        # 融合梯度规则同时计算x和alpha的梯度
        ret._grad_rule = _prelu_grad
        ret._jvp_rule = _prelu_jvp
    return ret

def _prelu_grad(result_tensor: TN):
    x, alpha = result_tensor.fromvars
    mask = (x > 0.) 
    grad_x = result_tensor._grad_value * (mask + (~mask) * alpha).type(x.dtype)
    # alpha 的梯度：只对 alpha 被广播出去的维度求和，归约后形状必须与 alpha 一致。
    # 前向按 numpy 广播规则把 alpha 对齐到 x 的尾部维度，故领先维度全部求和，
    # 对齐维度中 alpha 尺寸为 1 的轴也要求和（如 alpha=(1,) 时退化为全元素和）。
    neg = result_tensor._grad_value * (~mask) * x
    lead = x.ndim - alpha.ndim
    dims = tuple(range(lead)) + tuple(
        lead + i for i, size in enumerate(alpha.shape) if size == 1)
    grad_alpha = neg.sum(dim=dims, keepdim=True).reshape(alpha.shape) if dims else neg
    return (grad_x, grad_alpha.type(alpha.dtype))

def _prelu_jvp(frame, result_tensor: TN):
    """前向规则：x_t·z + alpha_t·(~mask)·x，其中 z = mask + (~mask)·alpha。"""
    x, alpha = result_tensor.fromvars
    x_t = frame.tangent(x)
    alpha_t = frame.tangent(alpha)
    if x_t is None and alpha_t is None:
        return None
    mask = (x > 0.0)
    total = None
    if x_t is not None:
        z = mask + (~mask) * alpha
        total = x_t * z
    if alpha_t is not None:
        # alpha 的形状可能是标量或向量，依靠 TN 广播对齐到输出形状
        term = alpha_t * ((~mask) * x)
        total = term if total is None else total + term
    return total

def rrelu(x: TN, lower: float = 1.0/8.0, upper: float = 1.0/3.0, training: bool = True) -> TN:
    if not isinstance(x, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")
    # 训练时随机生成alpha，测试时用平均值作为alpha
    _reject_complex('rrelu', x)
    arrlib = x._get_array_lib()
    with device_context(x):
        if training:
            alpha = arrlib.random.uniform(low=lower, high=upper)
        else:
            alpha = (lower + upper) / 2.0
        alpha = arrlib.array(alpha, dtype=x.dtype)
    # 前向计算
    data = arrlib.where(x._array > 0, x._array, alpha * x._array)
    ret = TN(
        data, 
        requires_grad = is_grad_enabled() and x.requires_grad
    )
    
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x,)
        ret.parms = (training, lower, upper, alpha)
        ret._grad_rule = _rrelu_grad
        ret._jvp_rule = _rrelu_jvp
    return ret

def _rrelu_grad(result_tensor: TN):
    x = result_tensor.fromvars[0]
    alpha = result_tensor.parms[3]
    mask = (x > 0.) 
    grad = result_tensor._grad_value * (mask + (1.0 - mask) * alpha).type(x.dtype)
    return (grad,)

def _rrelu_jvp(frame, result_tensor: TN):
    """前向规则：y_t = x_t · (mask + (1 − mask)·alpha)，alpha 取自 parms。"""
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        alpha = result_tensor.parms[3]
        mask = (x > 0.0)
        return x_t * (mask + (1.0 - mask) * alpha)
    return None

def elu(x: TN, alpha: float = 1.0) -> TN:
    """
    ELU (Exponential Linear Unit) 激活函数
    
    数学公式:
        当 x > 0 时:  ELU(x) = x
        当 x <= 0 时: ELU(x) = alpha * (exp(x) - 1)
    
    论文: Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)
    
    参数:
        x (TN): 输入张量
        alpha (float): ELU公式中的alpha值，控制负值区域的饱和程度。默认值: 1.0
        
    返回:
        TN: ELU激活后的张量
        
    示例:
        >>> x = tensor([-1.0, 0.0, 1.0])
        >>> elu(x)
        tensor([-0.6321,  0.0000,  1.0000])
        >>> elu(x, alpha=0.5)
        tensor([-0.3161,  0.0000,  1.0000])
    """
    if not isinstance(x, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")
    
    _reject_complex('elu', x)
    arrlib = x._get_array_lib()
    x_data = x._array
    
    # 计算 ELU: x (if x > 0) else alpha * (exp(x) - 1)
    # 指数入参先截到 <= 0，exp 不会上溢。这里不用 expm1：部分平台（如 Termux +
    # NumPy 2.4）的 expm1 会对负输入误报 overflow，而 exp 无此问题。
    negative_part = alpha * (arrlib.exp(arrlib.minimum(x_data, 0.0)) - 1.0)
    data = arrlib.where(x_data > 0, x_data, negative_part)
    
    ret = TN(
        data,
        requires_grad=is_grad_enabled() and x.requires_grad
    )
    
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x,)
        ret.parms = (alpha,)
        ret._grad_rule = _elu_grad
        ret._jvp_rule = _elu_jvp
    
    return ret

def _elu_grad(result_tensor: TN):
    """ELU 梯度计算函数：x>0 时 1，否则 alpha·exp(x) = y + alpha。"""
    x = result_tensor.fromvars[0]
    alpha = result_tensor.parms[0]
    grad = where(x > 0, 1.0, result_tensor + alpha).conj()
    return (result_tensor._grad_value * grad,)

def _elu_jvp(frame, result_tensor: TN):
    """前向规则：y_t = where(x > 0, x_t, (y + alpha)·x_t)。
    负区间有 y = alpha·(exp(x) − 1)，故 alpha·exp(x) = y + alpha，
    直接复用前向输出，省去一次 exp。
    """
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        alpha = result_tensor.parms[0]
        return where(
            x > 0, x_t, (result_tensor + alpha) * x_t)
    return None

def celu(x: TN, alpha: float = 1.0) -> TN:
    """
    CELU (Continuously Differentiable Exponential Linear Unit) 激活函数
    
    数学公式:
        CELU(x) = max(0, x) + min(0, alpha * (exp(x / alpha) - 1))
        
    等价于:
        当 x > 0 时:  CELU(x) = x
        当 x <= 0 时: CELU(x) = alpha * (exp(x / alpha) - 1)
    
    论文: Continuously Differentiable Exponential Linear Units
    
    与ELU的区别: CELU在x=0处连续可微，而ELU在x=0处的导数有跳跃。
    
    参数:
        x (TN): 输入张量
        alpha (float): CELU公式中的alpha值。默认值: 1.0
        
    返回:
        TN: CELU激活后的张量
        
    示例:
        >>> x = tensor([-1.0, 0.0, 1.0])
        >>> celu(x)
        tensor([-0.6321,  0.0000,  1.0000])
        >>> celu(x, alpha=2.0)
        tensor([-0.8647,  0.0000,  1.0000])
    """
    if not isinstance(x, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")
    
    _reject_complex('celu', x)
    arrlib = x._get_array_lib()
    x_data = x._array
    
    # 计算 CELU: x (if x > 0) else alpha * (exp(x / alpha) - 1)
    # 与 ELU 相同：指数入参先截到 <= 0 防上溢，且不使用 expm1（见 ELU 处说明）。
    negative_part = alpha * (arrlib.exp(arrlib.minimum(x_data, 0.0) / alpha) - 1.0)
    data = arrlib.where(x_data > 0, x_data, negative_part)
    
    ret = TN(
        data,
        requires_grad=is_grad_enabled() and x.requires_grad
    )
    
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x,)
        ret.parms = (alpha,)
        ret._grad_rule = _celu_grad
        ret._jvp_rule = _celu_jvp
    
    return ret

def _celu_grad(result_tensor: TN):
    """CELU 梯度：x>0 时 1，否则 exp(x/alpha) = (y + alpha)/alpha。"""
    x = result_tensor.fromvars[0]
    alpha = result_tensor.parms[0]
    inv_alpha = 1.0 / alpha
    grad = where(x > 0, 1.0, (result_tensor + alpha) * inv_alpha).conj()
    return (result_tensor._grad_value * grad,)

def _celu_jvp(frame, result_tensor: TN):
    """前向规则：y_t = where(x > 0, x_t, ((y + alpha)/alpha)·x_t)。"""
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        alpha = result_tensor.parms[0]
        # 负区间 y = alpha·(exp(x/alpha) − 1) → exp(x/alpha) = (y + alpha)/alpha
        inv_alpha = 1.0 / alpha
        return where(
            x > 0, x_t, ((result_tensor + alpha) * inv_alpha) * x_t)
    return None

def tanh(input: TN) -> TN:
    """
    Tanh (双曲正切) 激活函数
    
    数学公式:
        tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
                = sinh(x) / cosh(x)
                = 2 * sigmoid(2x) - 1
    
    输出范围在 (-1, 1) 之间，具有零中心化特性。
    
    参数:
        input (TN): 输入张量
        
    返回:
        TN: Tanh激活后的张量
        
    示例:
        >>> x = tensor([-1.0, 0.0, 1.0])
        >>> tanh(x)
        tensor([-0.7616,  0.0000,  0.7616])
    """
    if not isinstance(input, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    arrlib = input._get_array_lib()
    
    # 计算 tanh
    data = arrlib.tanh(input._array)
    
    ret = TN(
        data,
        requires_grad=is_grad_enabled() and input.requires_grad
    )
    
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (input,)
        ret._grad_rule = _tanh_grad
        ret._jvp_rule = _tanh_jvp
    
    return ret

def _tanh_grad(result_tensor: TN):
    """Tanh 梯度计算函数
    
    导数公式: tanh'(x) = 1 - tanh(x)^2
    """
    # tanh'(x) = 1 - tanh(x)^2；按 Wirtinger 约定取共轭（实数时为恒等操作）
    tanh_x = result_tensor
    grad = (1.0 - tanh_x * tanh_x).conj()
    
    return (result_tensor._grad_value * grad,)

def _tanh_jvp(frame, result_tensor: TN):
    """Tanh 前向规则：y = tanh(x) → y_t = (1 − y²)·x_t。"""
    x = result_tensor.fromvars[0]
    if isinstance(x, TN):
        x_t = frame.tangent(x)
        if x_t is not None:
            return (1.0 - result_tensor * result_tensor) * x_t
    return None

def selu(x: TN) -> TN:
    """
    SELU (Scaled Exponential Linear Unit) 激活函数
    
    数学公式:
        当 x > 0 时:  SELU(x) = scale * x
        当 x <= 0 时: SELU(x) = scale * alpha * (exp(x) - 1)
    
    其中 scale = 1.0507009873554804934193349852946,
          alpha = 1.6732632423543772848170429916717
    
    SELU 具有自归一化属性，在网络深度增加时仍能保持输出的均值和方差稳定。
    
    参数:
        x (TN): 输入张量，形状任意
        
    返回:
        TN: SELU 激活后的张量
        
    示例:
        >>> x = tensor([-1.0, 0.0, 1.0])
        >>> selu(x)
        tensor([-1.1113,  0.0000,  1.0507])
    """
    if not isinstance(x, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")
    
    _reject_complex('selu', x)
    # SELU 参数 (来自论文: Self-Normalizing Neural Networks)
    alpha = 1.6732632423543772848170429916717
    scale = 1.0507009873554804934193349852946
    
    arrlib = x._get_array_lib()
    x_data = x._array
    
    # 计算 SELU: scale * x (if x > 0) else scale * alpha * (exp(x) - 1)
    # 与 ELU 相同：指数入参先截到 <= 0 防上溢，且不使用 expm1（见 ELU 处说明）。
    positive_part = scale * x_data
    negative_part = scale * alpha * (arrlib.exp(arrlib.minimum(x_data, 0.0)) - 1.0)
    data = arrlib.where(x_data > 0, positive_part, negative_part)
    
    ret = TN(
        data,
        requires_grad=is_grad_enabled() and x.requires_grad
    )
    
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x,)
        ret.parms = (alpha, scale)
        ret._grad_rule = _selu_grad
        ret._jvp_rule = _selu_jvp
    
    return ret

def _selu_grad(result_tensor: TN):
    """SELU 梯度：x>0 时 scale，否则 scale·alpha·exp(x) = y + scale·alpha。"""
    x = result_tensor.fromvars[0]
    alpha = result_tensor.parms[0]
    scale = result_tensor.parms[1]
    grad = where(x > 0, scale, result_tensor + scale * alpha).conj()
    return (result_tensor._grad_value * grad,)

def _selu_jvp(frame, result_tensor: TN):
    """前向规则：x>0 时 y_t = scale·x_t，否则 y_t = (y + scale·alpha)·x_t。"""
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        alpha = result_tensor.parms[0]
        scale = result_tensor.parms[1]
        # 负区间 y = scale·alpha·(exp(x) − 1) → scale·alpha·exp(x) = y + scale·alpha
        return where(
            x > 0, scale * x_t, (result_tensor + scale * alpha) * x_t)
    return None

def _polyval(x, coefficients):
    """向量化多项式求值，仅用于正态分布 CDF 的有理逼近。"""
    result = x * 0.0 + coefficients[0]
    for coefficient in coefficients[1:]:
        result = result * x + coefficient
    return result


def _normal_cdf(x, arrlib):
    """Cephes 精度的正态 CDF，支持 NumPy/CuPy 数组。"""
    x = x / (2.0 ** 0.5)  # Φ(x) = [1 + erf(x / sqrt(2))] / 2

    def p1evl(value, coefficients):
        result = value + coefficients[0]
        for coefficient in coefficients[1:]:
            result = result * value + coefficient
        return result

    def erfc_positive(value):
        # value >= 0；两种有理式分别覆盖 [0, 8) 和 [8, +inf)。
        value = arrlib.clip(value, 0.0, 10.0)
        z = arrlib.exp(-value * value)
        p = (2.46196981473530512524e-10, 5.64189564831068821977e-1,
             7.46321056442269912687e0, 4.86371970985681366614e1,
             1.96520832956077098242e2, 5.26445194995477358631e2,
             9.34528527171957607540e2, 1.02755188689515710272e3,
             5.57535335369399327526e2)
        q = (1.32281951154744992588e1, 8.67072140885989742329e1,
             3.54937778887819891062e2, 9.75708501743205489753e2,
             1.82390916687909736289e3, 2.24633760818710981792e3,
             1.65666309194161350182e3, 5.57535340817727675546e2)
        r = (5.64189583547755073984e-1, 1.27536670759978104416e0,
             5.01905042251180477414e0, 6.16021097993053585195e0,
             7.40974269950448939160e0, 2.97886665372100240670e0)
        s = (2.26052863220117276590e0, 9.39603524938001434673e0,
             1.20489539808096656605e1, 1.70814450747565897222e1,
             9.60896809063285878198e0, 3.36907645100081516050e0)
        low = z * _polyval(value, p) / p1evl(value, q)
        high = z * _polyval(value, r) / p1evl(value, s)
        return arrlib.where(value < 8.0, low, high)

    abs_x = arrlib.abs(x)
    small_x = arrlib.clip(x, -1.0, 1.0)
    z = small_x * small_x
    t = (9.60497373987051638749e0, 9.00260197203842689217e1,
         2.23200534594684319226e3, 7.00332514112805075473e3,
         5.55923013010394962768e4)
    u = (3.35617141647503099647e1, 5.21357949780152679795e2,
         4.59432382970980127983e3, 2.26290000613890934246e4,
         4.92673942608635921086e4)
    erf_small = small_x * _polyval(z, t) / p1evl(z, u)
    tail = erfc_positive(abs_x)
    tail = arrlib.where(abs_x >= 10.0, 0.0, tail)
    erf_large = arrlib.where(x >= 0.0, 1.0 - tail, tail - 1.0)
    erf_value = arrlib.where(abs_x < 1.0, erf_small, erf_large)
    return 0.5 * (1.0 + erf_value)


def gelu(x: TN, approximate: str = 'none') -> TN:
    """
    GELU (Gaussian Error Linear Unit) 激活函数。

    approximate='none' 使用 x * Φ(x)，与 PyTorch 默认精确公式一致；
    approximate='tanh' 使用 tanh 近似式。
    
    注意:
        - 精确模式与 PyTorch 一样拒绝复数；tanh 模式保留复数解析延拓。

    参数:
        x (TN): 输入张量，形状任意
        approximate (str): 'none' 或 'tanh'，默认为 'none'
        
    返回:
        TN: GELU 激活后的张量
        
    示例:
        >>> x = tensor([-1.0, 0.0, 1.0])
        >>> gelu(x)
        tensor([-0.1587, 0.0000, 0.8413])
    """
    if not isinstance(x, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")
    if approximate not in ('none', 'tanh'):
        raise RuntimeError("approximate must be 'none' or 'tanh'")

    if approximate == 'none':
        if x.dtype.kind == 'c':
            raise NotImplementedError('"gelu" is not implemented for complex inputs')
        arrlib = x._get_array_lib()
        calc = x._array.astype(float32) if x.dtype == float16 else x._array
        cdf_data = _normal_cdf(calc, arrlib)
        data = calc * cdf_data
        if data.dtype != x.dtype:
            data = data.astype(x.dtype)
        ret = TN(data, requires_grad=is_grad_enabled() and x.requires_grad)
        if ret.requires_grad or forward_ad_trace_active():
            ret.fromvars = (x,)
            ret.parms = (TN(cdf_data),)
            ret._grad_rule = _gelu_exact_grad
            ret._jvp_rule = _gelu_exact_jvp
        return ret

    c = (2.0 / pi) ** 0.5
    # tanh 在 |参数| > ~19 时已精确饱和为 ±1。实数先把 x 截到 ±10（此时参数约
    # ±43.7），饱和区结果逐位不变，同时避免 |x| 很大时 x**3 上溢触发 overflow
    # 告警；复数没有饱和语义，保持解析式不做截断。
    x_eval = x if x.dtype.kind == 'c' else clamp(x, -10.0, 10.0)
    # 前向保留 tanh 项，供梯度 / 前向规则复用，避免规则里重算 tanh 与 x³
    tanh_term = tanh(c * (x_eval + 0.044715 * x_eval ** 3.0))
    data = 0.5 * x._array * (1.0 + tanh_term._array)
    ret = TN(
        data, 
        requires_grad = is_grad_enabled() and x.requires_grad
    )
    
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x,)
        ret.parms = (c, tanh_term, x_eval)
        ret._grad_rule = _gelu_grad
        ret._jvp_rule = _gelu_jvp
    return ret

def _gelu_exact_grad(result_tensor: TN):
    """精确 GELU：d = Φ(x) + x·φ(x)。"""
    x = result_tensor.fromvars[0]
    cdf = result_tensor.parms[0]
    pdf = exp(-0.5 * x * x) / ((2.0 * pi) ** 0.5)
    return (result_tensor._grad_value * (cdf + x * pdf),)


def _gelu_exact_jvp(frame, result_tensor: TN):
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        cdf = result_tensor.parms[0]
        pdf = exp(-0.5 * x * x) / ((2.0 * pi) ** 0.5)
        return (cdf + x * pdf) * x_t
    return None


def _gelu_grad(result_tensor: TN):
    """tanh 近似 GELU 的导数。"""
    c, tanh_term, x_eval = result_tensor.parms
    grad = (0.5 * (1.0 + tanh_term) + 0.5 * x_eval * (1.0 - tanh_term * tanh_term)
            * c * (1.0 + 0.134145 * (x_eval * x_eval))).conj()
    return (result_tensor._grad_value * grad,)

def _gelu_jvp(frame, result_tensor: TN):
    """前向规则：y_t = d·x_t，d 与 _gelu_grad 的导数因子严格一致。"""
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        c, tanh_term, x_eval = result_tensor.parms
        d = (0.5 * (1.0 + tanh_term) + 0.5 * x_eval * (1.0 - tanh_term * tanh_term)
             * c * (1.0 + 0.134145 * (x_eval * x_eval)))
        return d * x_t
    return None

def softplus(x: TN, beta: float = 1.0, threshold: float = 20.0) -> TN:
    """
    带阈值切换的稳定softplus实现
    特性：
    1. beta参数控制曲线陡峭度
    2. 输入超过阈值时切换为线性计算
    """
    if not isinstance(x, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")
    _reject_complex('softplus', x)
    arrlib = x._get_array_lib()
    z = x * beta
    # exp 只在 z <= threshold 的分支有意义：先把 z 截到 threshold 再取 exp，
    # 避免 z 很大时 exp(z) 上溢（饱和区导数由 mask 直接取 1，不依赖 ez 的斜率）。
    ez = exp(where(z > threshold, threshold, z))   # 前向中间量，供规则复用 σ(βx) = e^z/(1+e^z)
    mask_data = z._array > threshold
    data = arrlib.where(
        mask_data,
        x._array,
        arrlib.log1p(ez._array) / beta,
    )
    ret = TN(
        data,
        requires_grad=is_grad_enabled() and x.requires_grad
    )
    if ret.requires_grad or forward_ad_trace_active():
        ret.fromvars = (x,)
        # mask 与 exp(βx) 前向已算出，直接复用，规则里无需再 exp / 比较
        ret.parms = (ez, TN(mask_data))
        ret._grad_rule = _softplus_grad
        ret._jvp_rule = _softplus_jvp
    return ret

def _softplus_grad(result_tensor: TN):
    """Softplus 梯度：x 超过阈值时为 1，否则为 σ(βx) = e^z/(1+e^z)。"""
    ez, mask = result_tensor.parms
    derivative = where(mask, 1.0, ez / (1.0 + ez)).conj()
    return (result_tensor._grad_value * derivative,)

def _softplus_jvp(frame, result_tensor: TN):
    """前向规则：y_t = where(βx > threshold, x_t, σ(βx)·x_t)。"""
    x = result_tensor.fromvars[0]
    x_t = frame.tangent(x)
    if x_t is not None:
        ez, mask = result_tensor.parms
        return where(
            mask, x_t, (ez / (1.0 + ez)) * x_t)
    return None

def nll_loss(input: TN, target: TN, weight: TN | None = None,
             ignore_index: int = -100, reduction: str = 'mean') -> TN:
    """
    负对数似然损失 (Negative Log Likelihood Loss)
    
    数学公式:
        loss = -sum(input[target])
    
    通常与 log_softmax 配合使用，input 应为 log 概率。
    
    参数:
        input (TN): 输入张量，形状为 (N, C) 或 (N, C, ...)，应为 log 概率
        target (TN): 目标类别索引，形状为 (N,) 或 (N, ...)
        weight (TN, optional): 各类别的权重，形状为 (C,)
        ignore_index (int): 忽略的类别索引，默认为 -100
        reduction (str): 损失聚合方式，可选 'none' | 'sum' | 'mean'，默认为 'mean'
        
    返回:
        TN: 负对数似然损失值
        
    示例:
        >>> input = tensor([[-1.0, -2.0, -0.5]])  # log probabilities
        >>> target = tensor([2])
        >>> nll_loss(input, target)
        tensor(0.5)
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    # 对数似然在复数域没有概率语义（损失应为实值），与 torch 一致直接报错
    # target 是类别索引、weight 是各类别权重，二者同样必须为实数
    # _reject_complex 会跳过 None，weight 缺省时无需额外判断
    _reject_complex('nll_loss', input, target, weight)
    # 维度校验
    if input.ndim < 2:
        raise ValueError("Input must be at least 2-dimensional")
    if input.shape[0] != target.shape[0]:
        raise ValueError(f"Expected input batch_size ({input.shape[0]}) to match target batch_size ({target.shape[0]})")
    original_shape = input.shape
    # 创建忽略索引掩码
    mask = (target != ignore_index)
    valid_samples = sum(mask).type(input.dtype)
    # 处理边界情况：没有有效样本时
    if valid_samples == 0:
        if reduction == 'none':
            # 返回与 target 形状匹配的零张量
            return zeros(target.shape, dtype=input.dtype, device=input.device)
        elif reduction == 'sum':
            return tensor(0.0, dtype=input.dtype, device=input.device)
        elif reduction == 'mean':
            # PyTorch在这种情况下返回nan（除以零）
            return tensor(float('nan'), dtype=input.dtype, device=input.device)
    # 优化2：只创建一次zeros_like并复用
    temp_zeros = zeros_like(target)
    temp_target = where(mask, target, temp_zeros)
    # 核心计算：沿类别维（dim=1）直接 gather，index 与 input 维数相同，
    # 高维输入无需 reshape/transpose，避免整块内存拷贝
    selected_log_probs = input.gather(1, temp_target.unsqueeze(1)).squeeze(1)
    loss = -selected_log_probs
    # 权重处理
    weight_sum = None
    if weight is not None:
        if weight.ndim != 1:
            raise ValueError('weight must be 1D tensor')
        if weight.shape[0] != original_shape[1]:
            raise ValueError(f'weight size ({weight.shape}) must match number of classes ({original_shape[1]})')
        # 获取对应类别的权重并直接应用到损失
        # weight 是 1D，gather 要求 index 与 input 维数相同，故先展平再恢复形状
        class_weights = weight.gather(0, temp_target.reshape(-1)).view(temp_target.shape)
        loss = loss * class_weights
        weight_sum = sum(class_weights * mask)
    # 优化4：根据reduction模式选择性应用掩码
    if reduction == 'none':
        # non-reduction模式：应用掩码（loss 已与 target 同形，无需恢复形状）
        return where(mask, loss, temp_zeros)  # 复用temp_zeros
    elif reduction == 'sum':
        # sum模式：直接对mask后的损失求和
        return (loss * mask).sum()
    elif reduction == 'mean':
        # mean模式：使用有效样本数或权重和进行归一化
        if weight is None:
            return (loss * mask).sum() / valid_samples
        else:
            return (loss * mask).sum() / weight_sum if weight_sum > 0 else tensor(float('nan'), dtype=input.dtype, device=input.device)
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

def one_hot(target: TN, num_classes: int) -> TN:
    """
    将类别索引转换为one-hot编码
    参数：
        target: (N, *) 整数张量，元素值在[0, num_classes-1]范围内
        num_classes: 类别总数
    返回：
        (N, *, num_classes) 的one-hot编码张量，与PyTorch一致
    """
    if not isinstance(target, TN): 
        raise TypeError(f"Expected target type to be TN tensor, but received type: {type(target)}")
    # 检查负索引
    if (target < 0).any():  # 检查是否有任何元素小于0
        raise RuntimeError("Class values must be non-negative.")
    # 创建结果形状 (N, *, num_classes)
    result_shape = target.shape + (num_classes,)
    
    # 创建全零张量
    result = zeros(result_shape,device=target.device)
    
    # 获取最后一个维度作为scatter的维度
    dim = -1
    
    # 使用scatter_在指定位置设置1.0
    # target扩展维度以匹配result的维度数
    index = target.unsqueeze(dim)
    result.scatter_(dim, index, 1.0)
    
    return result

def _get_reduction(size_average, reduce):
    """
    处理PyTorch中旧版的size_average和reduce参数
    """
    if reduce is None:
        reduce = True
    
    if reduce:
        if size_average is None:
            return 'mean'
        else:
            return 'mean' if size_average else 'sum'
    else:
        return 'none'

def _reduce_loss(loss: TN, reduction: str) -> TN:
    """按 reduction 聚合逐元素损失（'none' | 'mean' | 'sum'）。"""
    if reduction == 'none':
        return loss
    elif reduction == 'sum':
        return loss.sum()
    elif reduction == 'mean':
        return loss.mean()
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

def mse_loss(input: TN, target: TN, size_average=None, reduce=None, reduction: str = 'mean') -> TN:
    """
    均方误差损失 (Mean Squared Error Loss)
    
    数学公式:
        MSE = (1/n) * sum((input - target)^2)
    
    参数:
        input (TN): 预测值张量，形状任意
        target (TN): 目标值张量，形状与 input 相同
        size_average (bool, optional): 已弃用，请使用 reduction
        reduce (bool, optional): 已弃用，请使用 reduction
        reduction (str): 损失聚合方式，可选 'none' | 'sum' | 'mean'，默认为 'mean'
        
    返回:
        TN: 均方误差损失值
        
    示例:
        >>> input = tensor([1.0, 2.0, 3.0])
        >>> target = tensor([1.5, 2.5, 3.5])
        >>> mse_loss(input, target)
        tensor(0.25)
    """
    if not isinstance(input, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(target, TN): 
        raise TypeError(f"Expected target type to be TN tensor, but received type: {type(target)}")
    if not _same_device(input, target):
        raise ValueError("Input and target must be on the same device")
    # 处理旧版参数
    if size_average is not None or reduce is not None:
        reduction = _get_reduction(size_average, reduce)
    
    # 计算平方差
    diff = input - target
    # |diff|²：实数直接 diff²（比 abs² 省一次 sqrt）；复数取模后再平方，得到
    # 连续的实数数组，比 (diff*conj(diff)).real 的非连续视图更利于后续归约。
    if diff.is_complex():
        abs_diff = diff.abs()
        square_diff = abs_diff * abs_diff
    else:
        square_diff = diff * diff
    # 根据reduction参数聚合结果
    if reduction == 'none':
        return square_diff
    elif reduction == 'sum':
        return square_diff.sum()
    elif reduction == 'mean':
        return square_diff.mean()
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

def l1_loss(input: TN, target: TN, size_average=None, reduce=None, reduction: str = 'mean') -> TN:
    """
    L1 损失 (Mean Absolute Error Loss)
    
    数学公式:
        L1 = (1/n) * sum(|input - target|)
    
    参数:
        input (TN): 预测值张量，形状任意
        target (TN): 目标值张量，形状与 input 相同
        size_average (bool, optional): 已弃用，请使用 reduction
        reduce (bool, optional): 已弃用，请使用 reduction
        reduction (str): 损失聚合方式，可选 'none' | 'sum' | 'mean'，默认为 'mean'
        
    返回:
        TN: L1 损失值
        
    示例:
        >>> input = tensor([1.0, 2.0, 3.0])
        >>> target = tensor([1.5, 2.5, 3.5])
        >>> l1_loss(input, target)
        tensor(0.5)
    """
    if not isinstance(input, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(target, TN): 
        raise TypeError(f"Expected target type to be TN tensor, but received type: {type(target)}")
    if not _same_device(input, target):
        raise ValueError("Input and target must be on the same device")
    # 处理旧版参数
    if size_average is not None or reduce is not None:
        reduction = _get_reduction(size_average, reduce)
    
    # 计算绝对差
    abs_diff = abs(input - target)
    
    # 根据reduction参数聚合结果
    if reduction == 'none':
        return abs_diff
    elif reduction == 'sum':
        return abs_diff.sum()
    elif reduction == 'mean':
        return abs_diff.mean()
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

def smooth_l1_loss(input: TN, target: TN, size_average=None, reduce=None, reduction: str = 'mean', beta: float = 1.0) -> TN:
    """
    平滑 L1 损失 (Smooth L1 Loss / Huber Loss)
    
    数学公式:
        当 |input - target| < beta 时:
            loss = 0.5 * (input - target)^2 / beta
        当 |input - target| >= beta 时:
            loss = |input - target| - 0.5 * beta
    
    特点:
        - 对小误差使用平方损失，对大误差使用线性损失
        - 比 L1 损失更平滑，比 MSE 对异常值更鲁棒
    
    参数:
        input (TN): 预测值张量，形状任意
        target (TN): 目标值张量，形状与 input 相同
        size_average (bool, optional): 已弃用，请使用 reduction
        reduce (bool, optional): 已弃用，请使用 reduction
        reduction (str): 损失聚合方式，可选 'none' | 'sum' | 'mean'，默认为 'mean'
        beta (float): 平滑阈值，默认为 1.0
        
    返回:
        TN: 平滑 L1 损失值
        
    示例:
        >>> input = tensor([1.0, 2.0, 3.0])
        >>> target = tensor([1.5, 2.5, 10.0])
        >>> smooth_l1_loss(input, target, beta=1.0)
        tensor(2.125)
    """
    if not isinstance(input, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(target, TN): 
        raise TypeError(f"Expected target type to be TN tensor, but received type: {type(target)}")
    if not _same_device(input, target):
        raise ValueError("Input and target must be on the same device")
    # 处理旧版参数
    if size_average is not None or reduce is not None:
        reduction = _get_reduction(size_average, reduce)
    
    # 计算绝对差
    diff = abs(input - target)
    
    # 分段计算：diff <= beta时使用0.5*diff^2/beta，否则使用diff - 0.5*beta
    condition = diff < beta
    loss = where(condition, 
                 0.5 * (diff * diff) / beta,
                 diff - 0.5 * beta)
    # 根据reduction参数聚合结果
    if reduction == 'none':
        return loss
    elif reduction == 'sum':
        return loss.sum()
    elif reduction == 'mean':
        return loss.mean()
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

def cross_entropy(input: TN, target: TN, weight: TN | None = None,
                 size_average=None, ignore_index: int = -100,
                 reduce=None, reduction: str = 'mean',
                 label_smoothing: float = 0.0) -> TN:
    """
    交叉熵损失 (Cross Entropy Loss)
    
    数学公式:
        loss = -sum(log(softmax(input)[target]))
    
    结合 log_softmax 和 nll_loss，用于多分类问题。
    
    参数:
        input (TN): 预测 logits 张量，形状为 (N, C) 或 (N, C, ...)
        target (TN): 目标类别索引，形状为 (N,) 或 (N, ...)
        weight (TN, optional): 各类别的权重，形状为 (C,)
        size_average (bool, optional): 已弃用，请使用 reduction
        ignore_index (int): 忽略的类别索引，默认为 -100
        reduce (bool, optional): 已弃用，请使用 reduction
        reduction (str): 损失聚合方式，可选 'none' | 'sum' | 'mean'，默认为 'mean'
        label_smoothing (float): 标签平滑系数，范围 [0.0, 1.0]，默认为 0.0
        
    返回:
        TN: 交叉熵损失值
        
    示例:
        >>> input = tensor([[1.0, 2.0, 3.0]])  # logits
        >>> target = tensor([2])  # 类别索引
        >>> cross_entropy(input, target)
        tensor(0.4076)
    """
    if not isinstance(input, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(target, TN): 
        raise TypeError(f"Expected target type to be TN tensor, but received type: {type(target)}")
    if not _same_device(input, target):
        raise ValueError("Input and target must be on the same device")
    # 处理旧版参数
    if size_average is not None or reduce is not None:
        reduction = _get_reduction(size_average, reduce)
    
    # 交叉熵损失必须是实值，复数 logits 没有概率语义，与 torch 一致直接报错
    # target 是类别索引、weight 是各类别权重，二者同样必须为实数
    # _reject_complex 会跳过 None，weight 缺省时无需额外判断
    _reject_complex('cross_entropy', input, target, weight)
    # 如果不需要标签平滑，直接使用nll_loss
    # （nll_loss 内部会按 ignore_index 自行创建掩码，这里无需提前计算）
    if label_smoothing == 0:
        return nll_loss(
            log_softmax(input, dim=1), 
            target, 
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction
        )
    
    # 标签平滑处理 - 优化版本（无one-hot编码）
    epsilon = label_smoothing
    # 创建有效样本掩码
    mask = (target != ignore_index)
    
    # 创建安全的临时target，确保所有值都在有效范围内
    temp_target = where(mask, target, zeros_like(target))
    
    # 计算log_softmax（只需一次）
    log_probs = log_softmax(input, dim=1)
    
    # 获取目标类别的log概率（使用gather，避免one-hot编码）
    target_log_probs = log_probs.gather(1, temp_target.unsqueeze(1)).squeeze(1)
    
    # 标签平滑交叉熵计算 - 根据是否有权重选择不同路径
    target_weights = None
    if weight is not None:
        if weight.ndim != 1:
            raise ValueError('weight must be 1D tensor')
        # 带权重的标签平滑计算：
        # loss = -Σ_j smooth_target[j] * weight[j] * log_probs[j]
        #      = -(1-ε) * weight[target] * log_probs[target] - ε/C * Σ_j weight[j] * log_probs[j]
        target_weights = weight.gather(0, temp_target.view(-1)).view(target_log_probs.shape)
        # Σ_j weight[j] * log_probs[j] / C：用 einsum 直接做类别维点积，
        # 避免 (log_probs * weight) 生成同尺寸临时张量；对任意输入维数都适用
        weighted_entropy_term = einsum('nc...,c->n...', log_probs, weight) / input.shape[1]
        loss = -((1.0 - epsilon) * target_log_probs * target_weights + epsilon * weighted_entropy_term)
    else:
        # 基本标签平滑计算：
        # H = -(1-ε) * log(p_target) - ε * mean(log(p))
        # 优化：使用mean替代sum/num_classes，语义更清晰且避免除法
        entropy_term = log_probs.mean(dim=1)
        loss = -((1.0 - epsilon) * target_log_probs + epsilon * entropy_term)
    # 根据reduction模式选择性应用掩码和计算
    if reduction == 'none':
        # none模式：需要应用掩码保持形状
        return where(mask, loss, zeros_like(loss))
    elif reduction == 'sum':
        # sum模式：直接对mask后的损失求和，无需预先where
        return (loss * mask).sum()
    elif reduction == 'mean':
        # 只转换一次mask类型并复用
        mask_typed = mask.type(input.dtype)
        valid_count = sum(mask_typed)
        if valid_count > 0:
            if weight is not None:
                # 直接使用之前计算的target_weights，无需重复检查
                weight_sum = sum(target_weights.view(loss.shape) * mask_typed)
                if weight_sum > 0:
                    return (loss * mask).sum() / weight_sum
                else:
                    return zeros_like(loss.sum())
            else:
                return (loss * mask).sum() / valid_count
        else:
            return zeros_like(loss.sum())
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

def _clamp_log(x: TN, lo: float = -100.0) -> TN:
    """log(x)，并把结果下界截断到 lo（BCE 的数值稳定写法）

    - x == 0：入参先抬成 1 再取 log，避免 log(0)=-inf（以及反向的 1/0、inf*0 告警），
      结果随后用 where 直接取截断值 lo，梯度为 0
    - 0 < x < exp(lo)：log 结果为有限值，由 clamp 截断到 lo，梯度同样被 clamp 挡掉
    - x < 0：属于越界输入，保持 log 给出的 nan（正常调用会先被范围校验拦下）
    """
    is_zero = x == 0
    log_x = clamp(log(where(is_zero, 1.0, x)), min=lo)
    return where(is_zero, lo, log_x)


def binary_cross_entropy(input: TN, target: TN, weight: TN | None = None,
                         size_average=None, reduce=None,
                         reduction: str = 'mean') -> TN:
    """
    二分类交叉熵损失（概率输入版，接口与 torch.nn.functional.binary_cross_entropy 一致）

    数学公式:
        loss = -[y * log(x) + (1 - y) * log(1 - x)]

    数值稳定性:
        - log 的结果下界截断到 -100（与 torch 一致），x 取 0 / 1 时不会得到 ±inf，
          也不会产生 log(0) / 除零告警
        - 注意：截断区间的梯度为 0；torch 的前向同样截断，但反向用解析式给出 ±inf
        - 输入越界（x<0 或 x>1）时抛出 ValueError（与 torch 一致）

    参数:
        input (TN): 概率输入，元素在 [0, 1]
        target (TN): 目标值，元素在 [0, 1]，形状与 input 相同
        weight (TN, optional): 逐元素权重，可广播到 input 形状。默认为 None
        size_average (bool, optional): 已弃用，请使用 reduction
        reduce (bool, optional): 已弃用，请使用 reduction
        reduction (str): 损失聚合方式，可选 'none' | 'sum' | 'mean'，默认为 'mean'

    返回:
        TN: 二分类交叉熵损失

    示例:
        >>> input = tensor([0.9, 0.1])
        >>> target = tensor([1.0, 0.0])
        >>> binary_cross_entropy(input, target)
        tensor(0.1054)
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(target, TN):
        raise TypeError(f"Expected target type to be TN tensor, but received type: {type(target)}")
    if not _same_device(input, target):
        raise ValueError("Input and target must be on the same device")

    _reject_complex('binary_cross_entropy', input, target, weight)

    # 与 torch 一致：概率输入必须落在 [0, 1]；同时判断是否存在 0/1（sigmoid 饱和）。
    # 这里用"逐元素比较 + any"而不是 min/max 归约：min/max 需要同时算 argmin/argmax，
    # 在 CPU 上贵一个数量级，而 0/1 的判定本身只是两次布尔归约
    has_lo_edge = (input <= 0).any()
    has_hi_edge = (input >= 1).any()
    if has_lo_edge and (input < 0).any():
        raise ValueError("all elements of input should be between 0 and 1")
    if has_hi_edge and (input > 1).any():
        raise ValueError("all elements of input should be between 0 and 1")

    if size_average is not None or reduce is not None:
        reduction = _get_reduction(size_average, reduce)

    if has_lo_edge or has_hi_edge:
        # 输入含 0/1（如 sigmoid 饱和）：log 会得到 -inf，走精确截断路径。
        # 这条路径多几个算子，只在出现饱和值时触发
        log_x = _clamp_log(input)
        log_1mx = _clamp_log(1.0 - input)
    else:
        # 常规路径：log 恒为有限值，只需 clamp 兜住极小的次正规值，与 torch 一致
        log_x = clamp(log(input), min=-100.0)
        log_1mx = clamp(log(1.0 - input), min=-100.0)

    loss = -(target * log_x + (1.0 - target) * log_1mx)

    if weight is not None:
        loss = loss * weight

    return _reduce_loss(loss, reduction)


def binary_cross_entropy_with_logits(input: TN, target: TN, weight: TN | None = None,
                                      size_average=None, reduce=None,
                                      reduction: str = 'mean',
                                      pos_weight: TN | None = None) -> TN:
    """
    计算带 logits 的二分类交叉熵损失（由张量算子组合实现，自动支持 grad / jvp）
    数学公式（数值稳定形式）:
        loss = max(-x, 0) - x*y + log1p(exp(-|x|))
             = x*(0.5 - y) + 0.5*|x| + log1p(exp(-|x|))
    当给出 pos_weight = p 时:
        loss = (1 - y)*softplus(x) + y*p*softplus(-x)
             = (1 - y)*(relu(x) + b) + y*p*(relu(-x) + b)，b = log1p(exp(-|x|))
    逐元素结果再乘 weight（若给出），最后按 reduction 聚合。
    weight / pos_weight 按普通张量参与计算（通常不需要梯度）。
    参数:
        input (TN): 预测 logits 张量，形状任意
        target (TN): 目标值张量，元素在 [0, 1]，形状与 input 相同
        weight (TN, optional): 逐元素样本权重
        size_average (bool, optional): 已弃用，请使用 reduction
        reduce (bool, optional): 已弃用，请使用 reduction
        reduction (str): 损失聚合方式，可选 'none' | 'sum' | 'mean'，默认为 'mean'
        pos_weight (TN, optional): 正类权重，可广播到 input 形状
    返回:
        TN: 二分类交叉熵损失
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(target, TN):
        raise TypeError(f"Expected target type to be TN tensor, but received type: {type(target)}")
    _reject_complex('binary_cross_entropy_with_logits', input, target, weight, pos_weight)
    if size_average is not None or reduce is not None:
        reduction = _get_reduction(size_average, reduce)
    # b = log1p(exp(-|x|)) = softplus(-|x|)，两条分支与 0.5*|x| 项共用同一个 |x| 节点：
    # exp 的入参恒 <= 0 不会上溢；float32 下 log(1+e) 有 SIMD 加速，比 log1p 快约 4 倍，
    # 二者差异仅在 exp(-|x|) 低于机器精度时，绝对误差 <= eps。
    abs_x = abs(input)
    b = log(1.0 + exp(-abs_x))
    if pos_weight is None:
        loss = input * (0.5 - target) + 0.5 * abs_x + b
    else:
        # softplus(x) = relu(x) + b，softplus(-x) = relu(-x) + b = (|x| - relu(x)) + b
        relu_pos = relu(input)
        loss = target * pos_weight * (abs_x - relu_pos + b) + (1.0 - target) * (relu_pos + b)
    if weight is not None:
        loss = loss * weight
    if reduction == 'none':
        return loss
    elif reduction == 'sum':
        return loss.sum()
    elif reduction == 'mean':
        return loss.mean()
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

def huber_loss(input: TN, target: TN, delta: float = 1.0, 
               size_average=None, reduce=None, reduction: str = 'mean') -> TN:
    """
    计算Huber损失
    接口与torch.nn.functional.huber_loss一致
    """
    if not isinstance(input, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(target, TN): 
        raise TypeError(f"Expected target type to be TN tensor, but received type: {type(target)}")
    if not _same_device(input, target):
        raise ValueError("Input and target must be on the same device")
    
    # 处理旧版参数
    if size_average is not None or reduce is not None:
        reduction = _get_reduction(size_average, reduce)
    
    # 计算绝对差
    diff = abs(input - target)
    
    # 分段计算：diff <= delta时使用0.5*diff^2，否则使用delta*(diff - 0.5*delta)
    # diff = |input - target| 已为实数（复数输入取模），故 diff*diff 即模平方。
    loss = where(diff <= delta, 0.5 * (diff * diff), delta * (diff - 0.5 * delta))
    
    # 根据reduction参数聚合结果
    if reduction == 'none':
        return loss
    elif reduction == 'sum':
        return loss.sum()
    elif reduction == 'mean':
        return loss.mean()
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

def kl_div(input: TN, target: TN, size_average=None, reduce=None,
           reduction: str = 'mean', log_target: bool = False) -> TN:
    """
    KL 散度损失（逐点形式，接口与 torch.nn.functional.kl_div 一致）

    数学公式:
        log_target=False: loss = target * (log(target) - input)
        log_target=True : loss = exp(target) * (target - input)

    说明:
        - 与 torch 一致，这是逐点形式而不是完整 KL 散度：target 为概率分布时，
          reduction='batchmean' 才对应数学意义上的 KL 散度
        - target <= 0 的位置贡献 0（与 torch 相同），不会产生 nan

    参数:
        input (TN): 预测的对数概率（log_target=False 时）
        target (TN): 目标值，形状与 input 相同；log_target=True 时为对数空间
        size_average (bool, optional): 已弃用，请使用 reduction
        reduce (bool, optional): 已弃用，请使用 reduction
        reduction (str): 损失聚合方式，可选 'none' | 'sum' | 'mean' | 'batchmean'，
            默认为 'mean'。'mean' 除以元素总数，'batchmean' 除以 batch 大小
        log_target (bool): target 是否已处于对数空间，默认 False

    返回:
        TN: KL 散度损失

    示例:
        >>> input = tensor([0.3, -0.2])
        >>> target = tensor([0.5, 0.5])
        >>> kl_div(input, target, reduction='batchmean')
        tensor(-0.1886)
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(target, TN):
        raise TypeError(f"Expected target type to be TN tensor, but received type: {type(target)}")
    if not _same_device(input, target):
        raise ValueError("Input and target must be on the same device")

    _reject_complex('kl_div', input, target)

    if size_average is not None or reduce is not None:
        reduction = _get_reduction(size_average, reduce)

    if log_target:
        loss = exp(target) * (target - input)
    else:
        # target=0 处 log(0)=-inf，0*(-inf)=nan；先把非正位置替换成 1 再取 log，
        # 最后用 where 把这些位置的贡献置 0（与 torch 的 where 处理一致）
        safe_target = where(target > 0, target, 1.0)
        loss = where(target > 0, target * (log(safe_target) - input), zeros_like(input))

    # 与 torch 一致：'batchmean' 只按 batch（第 0 维）归一化
    if reduction == 'batchmean':
        if input.ndim == 0:
            raise ValueError("batchmean reduction requires at least 1-dimensional input")
        return loss.sum() / input.shape[0]
    return _reduce_loss(loss, reduction)


def poisson_nll_loss(input: TN, target: TN, log_input: bool = True, full: bool = False,
                     size_average=None, eps: float = 1e-8, reduce=None,
                     reduction: str = 'mean') -> TN:
    """
    泊松负对数似然损失（接口与 torch.nn.functional.poisson_nll_loss 一致）

    数学公式:
        log_input=True : loss = exp(input) - target * input
        log_input=False: loss = input - target * log(input + eps)
        full=True 时再加上 Stirling 近似项（target > 1 的位置）:
            target * log(target) - target + 0.5 * log(2 * pi * target)

    参数:
        input (TN): log_input=True 时为对数空间下的期望计数，否则为期望计数
        target (TN): 目标计数，形状与 input 相同
        log_input (bool): 输入是否处于对数空间，默认 True
        full (bool): 是否计算完整的 KL 形式（加 Stirling 项），默认 False
        size_average (bool, optional): 已弃用，请使用 reduction
        eps (float): log_input=False 时 log 的数值保护项，默认 1e-8
        reduce (bool, optional): 已弃用，请使用 reduction
        reduction (str): 损失聚合方式，可选 'none' | 'sum' | 'mean'，默认为 'mean'

    返回:
        TN: 泊松负对数似然损失
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(target, TN):
        raise TypeError(f"Expected target type to be TN tensor, but received type: {type(target)}")
    if not _same_device(input, target):
        raise ValueError("Input and target must be on the same device")

    _reject_complex('poisson_nll_loss', input, target)

    if size_average is not None or reduce is not None:
        reduction = _get_reduction(size_average, reduce)

    if log_input:
        loss = exp(input) - target * input
    else:
        loss = input - target * log(input + eps)

    if full:
        # 与 torch 一致：Stirling 项只在 target > 1 时累加；其余位置把 target
        # 换成 1 再取 log，避免 0*(-inf)=nan
        safe_target = where(target > 1, target, 1.0)
        stirling = (target * log(safe_target) - target
                    + 0.5 * log(2.0 * pi * safe_target))
        loss = loss + where(target > 1, stirling, zeros_like(stirling))

    return _reduce_loss(loss, reduction)


def gaussian_nll_loss(input: TN, target: TN, var: TN, full: bool = False,
                      eps: float = 1e-6, reduction: str = 'mean') -> TN:
    """
    高斯负对数似然损失（接口与 torch.nn.functional.gaussian_nll_loss 一致）

    数学公式:
        loss = 0.5 * (log(max(var, eps)) + (input - target)² / max(var, eps))
        full=True 时再加上 0.5 * log(2 * pi)

    参数:
        input (TN): 高斯分布的均值预测
        target (TN): 目标值
        var (TN): 方差预测，按广播规则与 input 对齐；负值直接报错，小于 eps 的值被截断
        full (bool): 是否包含常数项 0.5 * log(2 * pi)，默认 False
        eps (float): 方差下界，默认 1e-6
        reduction (str): 损失聚合方式，可选 'none' | 'sum' | 'mean'，默认为 'mean'

    返回:
        TN: 高斯负对数似然损失

    注意:
        - 与 torch 一致，方差为负时抛出 ValueError；方差按 element-wise 广播，
          因此除"形状完全相同"外也支持广播形式（torch 要求 var 与 input 元素数相同）
        - 方差小于 eps 时按 eps 计算，该区间的梯度为 0（torch 反向用解析式给出很大值）
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(target, TN):
        raise TypeError(f"Expected target type to be TN tensor, but received type: {type(target)}")
    if not isinstance(var, TN):
        raise TypeError(f"Expected var type to be TN tensor, but received type: {type(var)}")
    if not (_same_device(input, target) and _same_device(var, input)):
        raise ValueError("input, target and var must be on the same device")

    _reject_complex('gaussian_nll_loss', input, target, var)

    if (var < 0).any():
        raise ValueError("var has negative entry/entries")

    var_clamped = clamp(var, min=eps)
    loss = 0.5 * (log(var_clamped) + (input - target) * (input - target) / var_clamped)
    if full:
        # 0.5 * log(2 * pi) 的常量，直接内联省去一次标量节点运算
        loss = loss + 0.9189385332046727

    return _reduce_loss(loss, reduction)


def _single(x):
    '''
    确保输入参数是一个整数。
    如果输入是一个整数，直接返回它。
    如果输入是一个长度为1的元组，返回元组中的唯一元素。
    否则，抛出 ValueError 异常。
    '''
    if isinstance(x, int):
        return x
    elif isinstance(x, tuple) and len(x) == 1:
        return x[0]
    else:
        raise ValueError(f"Expected int or tuple of length 1, but got {type(x)}")

def _pair(x):
    '''
    确保输入参数是一个2元组。
    如果输入是一个整数，返回一个2元组，其中的元素都是该整数。
    如果输入是一个2元组，直接返回它。
    否则，抛出 ValueError 异常。
    '''
    if isinstance(x, int):
        return (x, x)
    elif isinstance(x, tuple) and len(x) == 2:
        return x
    else:
        raise ValueError(f"Expected int or tuple of length 2, but got {type(x)}")

def _triple(x):
    '''
    确保输入参数是一个3元组。
    如果输入是一个整数，返回一个3元组，其中的元素都是该整数。
    如果输入是一个3元组，直接返回它。
    否则，抛出 ValueError 异常。
    '''
    if isinstance(x, int):
        return (x, x, x)
    elif isinstance(x, tuple) and len(x) == 3:
        return x
    else:
        raise ValueError(f"Expected int or tuple of length 3, but got {type(x)}")

def pad(input: TN, pad, mode: str = 'constant', value=None) -> TN:
    """从最后一个维度开始，按 ``(前侧, 后侧)`` 对依次向前填充输入。
    参数:
        input (TN): 输入张量。
        pad (偶数长度的 int 序列): 每个维度的一对填充量，序列长度不能超过
            ``2 * input.ndim``。
        mode (str, 可选): ``'constant'``、``'reflect'``、``'replicate'`` 或
            ``'circular'``。默认为 ``'constant'``。
        value (可选): constant 模式的填充值，默认为 0；其他模式不能传入。
    返回:
        TN: 填充后的张量；被处理维度的大小变为 ``原大小 + 前侧填充 + 后侧填充``。
    注意:
        - constant 模式允许负 padding，表示从对应侧裁剪，但裁剪总量不能超过该维大小。
        - reflect、replicate、circular 不支持负 padding，且被填充维度不能为空。
        - 当前实现要求 reflect 的每侧填充量小于该维大小；circular 的每侧填充量
          不得大于该维大小，即不能环绕超过一次。replicate 可重复边缘任意次。
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if isinstance(pad, int):
        pad = (pad,)
    else:
        try:
            pad = tuple(pad)
        except TypeError:
            raise TypeError("pad must be an int or a sequence of ints") from None
    if len(pad) % 2 != 0:
        raise ValueError("Padding length must be divisible by 2")
    if len(pad) > 2 * input.ndim:
        raise ValueError("Padding length is too large for the input dimensions")
    if not all(isinstance(item, int) for item in pad):
        raise TypeError("pad must contain only integers")
    if mode not in {'constant', 'reflect', 'replicate', 'circular'}:
        raise ValueError(f"Unsupported padding mode: {mode!r}")
    if mode != 'constant':
        if value is not None:
            raise ValueError("Padding value is only used in constant mode")
        if any(item < 0 for item in pad):
            raise ValueError(f"{mode} padding does not support negative values")
    for i, axis in enumerate(range(input.ndim - 1, -1, -1)):
        if 2 * i >= len(pad):
            break
        left, right = pad[2 * i:2 * i + 2]
        if left == 0 and right == 0:
            continue
        if mode == 'constant':
            size = input.shape[axis]
            output_size = size + left + right
            source_start = builtins.max(0, -left)
            source_end = size - builtins.max(0, -right)
            copy_size = source_end - source_start
            if output_size < 0 or copy_size < 0:
                raise ValueError("Padding removes more elements than the input dimension contains")
            output_shape = list(input.shape)
            output_shape[axis] = output_size
            output = full(
                tuple(output_shape), fill_value=0 if value is None else value,
                dtype=input.dtype, device=input.device
            )
            source_index = [slice(None)] * input.ndim
            output_index = [slice(None)] * input.ndim
            source_index[axis] = slice(source_start, source_end)
            destination_start = builtins.max(0, left)
            output_index[axis] = slice(destination_start, destination_start + copy_size)
            output.setat_(tuple(output_index), input[tuple(source_index)])
            input = output
            continue
        size = input.shape[axis]
        if size == 0:
            raise ValueError(f"Cannot apply {mode} padding to an empty dimension")
        arrlib = input._get_array_lib()
        with device_context(input):
            positions = arrlib.arange(-left, size + right)
            if mode == 'replicate':
                indices = arrlib.clip(positions, 0, size - 1)
            elif mode == 'circular':
                if left > size or right > size:
                    raise ValueError("Padding value causes wrapping around more than once")
                indices = positions % size
            else:
                if left >= size or right >= size:
                    raise ValueError(
                        f"Padding size should be less than the corresponding input dimension, "
                        f"but got padding ({left}, {right}) for dimension {axis} of size {size}"
                    )
                period = 2 * (size - 1)
                indices = positions % period
                indices = arrlib.where(indices < size, indices, period - indices)
        indexer = [slice(None)] * input.ndim
        indexer[axis] = indices
        input = input[tuple(indexer)]
    return input

def _conv_tuple(value, dims, name):
    """将 int 或指定长度的 list/tuple 规范化为 int 元组。"""
    if isinstance(value, int):
        return (value,) * dims
    if isinstance(value, (tuple, list)) and len(value) == dims:
        if all(isinstance(item, int) for item in value):
            return tuple(value)
        raise TypeError(f"{name} must contain only integers")
    raise ValueError(f"{name} must be an int or a tuple of length {dims}")

def _prepare_conv(input, weight, bias, stride, padding, dilation, groups, spatial_dims):
    """校验卷积参数、通道、dtype 和 device，并统一为带 batch 的计算。"""
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(weight, TN):
        raise TypeError(f"Expected weight type to be TN tensor, but received type: {type(weight)}")
    if bias is not None and not isinstance(bias, TN):
        raise TypeError(f"Expected bias type to be TN tensor or None, but received type: {type(bias)}")
    if not _same_device(input, weight) or (bias is not None and not _same_device(bias, weight)):
        raise ValueError("input, weight, and bias must have the same device")
    if input.dtype != weight.dtype or (bias is not None and bias.dtype != weight.dtype):
        raise RuntimeError("input, weight, and bias must have the same dtype")
    expected_input_dims = (spatial_dims + 1, spatial_dims + 2)
    if input.ndim not in expected_input_dims or weight.ndim != spatial_dims + 2:
        raise ValueError(
            f"Expected input with {expected_input_dims[0]} or {expected_input_dims[1]} dimensions "
            f"and weight with {spatial_dims + 2} dimensions, but got input dim: "
            f"{input.ndim}, weight dim: {weight.ndim}"
        )
    stride = _conv_tuple(stride, spatial_dims, 'stride')
    dilation = _conv_tuple(dilation, spatial_dims, 'dilation')
    if any(item <= 0 for item in stride):
        raise ValueError("stride must be greater than zero")
    if any(item <= 0 for item in dilation):
        raise ValueError("dilation must be greater than zero")
    if not isinstance(groups, int) or groups <= 0:
        raise ValueError(f"groups must be a positive integer, but got {groups}")
    out_channels, channels_per_group = weight.shape[:2]
    kernel_size = weight.shape[2:]
    if out_channels <= 0 or channels_per_group <= 0 or any(size <= 0 for size in kernel_size):
        raise ValueError("weight dimensions must be greater than zero")
    if out_channels % groups != 0:
        raise ValueError("out_channels must be divisible by groups")
    if bias is not None and bias.shape != (out_channels,):
        raise ValueError(f"bias shape ({bias.shape}) must match output channels ({out_channels})")
    unbatched = input.ndim == spatial_dims + 1
    if unbatched:
        input = input.unsqueeze(0)
    in_channels = input.shape[1]
    if in_channels != channels_per_group * groups:
        raise ValueError(
            f"input channels ({in_channels}) must match weight channels "
            f"({channels_per_group} * {groups})"
        )
    if isinstance(padding, str):
        if padding not in {'same', 'valid'}:
            raise ValueError(
                f"Invalid padding string {padding!r}, should be one of {{'same', 'valid'}}"
            )
        if padding == 'same' and any(item != 1 for item in stride):
            raise ValueError("padding='same' is not supported for strided convolutions")
        pad_width = []
        if padding == 'same':
            for i in range(spatial_dims - 1, -1, -1):
                total_padding = dilation[i] * (kernel_size[i] - 1)
                left_padding = total_padding // 2
                pad_width.extend((left_padding, total_padding - left_padding))
            input = pad(input, pad_width)
        padding = (0,) * spatial_dims
    else:
        padding = _conv_tuple(padding, spatial_dims, 'padding')
        if any(item < 0 for item in padding):
            raise ValueError("negative padding is not supported")
    for input_size, kernel, dilation_size, padding_size in zip(
        input.shape[2:], kernel_size, dilation, padding
    ):
        effective_kernel = dilation_size * (kernel - 1) + 1
        if input_size + 2 * padding_size < effective_kernel:
            raise RuntimeError("Kernel size can't be greater than actual input size")
    return input, stride, padding, dilation, unbatched

def _get_slide_win_count_and_size(input_size, kernel_size, dilation, padding, stride, ceil_mode):
    """计算单个空间维的输出窗口数和有效核大小。"""
    effective_K = dilation * (kernel_size - 1) + 1
    numerator = input_size + 2 * padding - effective_K
    if not ceil_mode:
        L_out = (numerator + stride) // stride if numerator >= 0 else 1
    else:
        L_out = (numerator + stride - 1) // stride if numerator >= 0 else 1
        # ceil_mode 仅保留仍覆盖原始输入元素的额外末尾窗口。
        next_l_start = L_out * stride
        next_orig_l_start = next_l_start - padding
        next_orig_l_end = next_l_start + effective_K - padding
        next_contains_orig = next_orig_l_start < input_size and next_orig_l_end > 0
        if next_contains_orig:
            L_out += 1
    L_out = L_out if L_out > 1 else 1
    return L_out, effective_K

def unfold(input: TN, kernel_size, dilation=1, padding=0, stride=1) -> TN:
    """从批处理输入张量中提取滑动局部块。
    .. warning::
        目前仅支持4D输入张量（批处理图像类张量）。
    .. warning::
        展开后的张量中可能有多个元素引用单个内存位置。因此，原地操作（尤其是向量化的操作）可能会导致不正确的行为。
        如果需要写入张量，请先克隆它。
    参数:
        input (TN): 输入张量，形状为 (N, C, H, W)
        kernel_size (int 或 tuple): 滑动块的大小
        dilation (int 或 tuple, 可选): 内核点之间的间距。默认值: 1
        padding (int 或 tuple, 可选): 两侧的隐式零填充。默认值: 0
        stride (int 或 tuple, 可选): 滑动块的步幅。默认值: 1
    返回:
        TN: 展开后的张量，形状为 (N, C * kernel_size[0] * kernel_size[1], L)
        其中 L 是滑动块的总数。
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 4:
        raise ValueError(f"Expected 4D tensor as input, but got {input.ndim}D tensor")
        
    kernel_size = _pair(kernel_size)
    padding = _pair(padding)
    stride = _pair(stride)
    dilation = _pair(dilation)
    # 检查膨胀率是否大于0
    if dilation[0] <= 0 or dilation[1] <= 0:
        raise RuntimeError(f"dilation should be greater than zero, but got dilation_height: {dilation[0]} dilation_width: {dilation[1]}")
        
    # 计算输出维度
    N, C, H, W = input.shape
    kh, kw = kernel_size
    H_out = (H + 2 * padding[0] - dilation[0] * (kernel_size[0] - 1) - 1) // stride[0] + 1
    W_out = (W + 2 * padding[1] - dilation[1] * (kernel_size[1] - 1) - 1) // stride[1] + 1
        
    # 创建展开张量
    # 首先，根据需要对输入进行填充
    if padding != (0, 0):
        # 使用adnn张量函数创建带零填充的张量，保持计算图
        # 计算填充后的形状
        padded_shape = (N, C, H + 2 * padding[0], W + 2 * padding[1])
        # 直接创建形状为padded_shape的零张量
        padded_input = zeros(padded_shape, dtype=input.dtype, device=input.device)
        # 使用索引赋值将原始数据复制到填充后的张量中
        # padded_input[:, :, padding[0]:padding[0]+H, padding[1]:padding[1]+W] = input
        index = (slice(None), slice(None), slice(padding[0],padding[0]+H), slice(padding[1],padding[1]+W))
        padded_input.setat_(index,input)
    else:
        padded_input = input
    
    # 完全向量化版本：展开输入，避免双重循环
    arrlib = input._get_array_lib()
    with device_context(input):
        h_starts = arrlib.arange(H_out) * stride[0]
        w_starts = arrlib.arange(W_out) * stride[1]
        h_k_range = arrlib.arange(kernel_size[0]) * dilation[0]
        w_k_range = arrlib.arange(kernel_size[1]) * dilation[1]
        
        # 生成所有内核位置的坐标偏移 (kh, kw)
        kh_indices, kw_indices = arrlib.meshgrid(h_k_range, w_k_range, indexing='ij')
        
        # 生成所有输出位置的坐标网格 (H_out, W_out)
        h_indices, w_indices = arrlib.meshgrid(h_starts, w_starts, indexing='ij')
    
    # 计算所有需要提取的高度和宽度索引，形状为 (kh, kw, H_out, W_out)
    all_h_indices = h_indices[arrlib.newaxis, arrlib.newaxis, :, :] + kh_indices[:, :, arrlib.newaxis, arrlib.newaxis]
    all_w_indices = w_indices[arrlib.newaxis, arrlib.newaxis, :, :] + kw_indices[:, :, arrlib.newaxis, arrlib.newaxis]
    
    # 一次性提取所有展开块，避免双重循环，直接得到形状 (N, C, kh, kw, H_out, W_out)
    unfolded_blocks = padded_input[:, :, all_h_indices, all_w_indices]
    
    # 直接返回池化函数所需的形状 (N, C*kh*kw, H_out*W_out)
    # 只需要一次reshape即可
    unfolded_result = unfolded_blocks._reshape((N, C*kh*kw, H_out*W_out))    
    
    return unfolded_result

def unfold2d(input: TN, kernel_size, dilation=1, padding=0, padvalue=0.0, stride=None, ceil_mode=False, check_pad=True) -> tuple[TN, int, int]:
    """将输入张量从(N, C, H, W)转换为(N, C, kernel_size[0], kernel_size[1], H_out, W_out)的格式。
    .. warning::
        目前仅支持4D输入张量（批处理图像类张量）。
    参数:
        input (TN): 输入张量，形状为 (N, C, H, W)
        kernel_size (tuple): 滑动块的大小
        dilation (tuple, 可选): 内核点之间的间距。默认值: 1
        padding (tuple, 可选): 两侧的隐式零填充。默认值: 0
        stride (tuple, 可选): 滑动块的步幅。默认值: 1
        ceil_mode (bool, 可选): 是否使用向上取整计算输出尺寸。默认值: False
    返回:
        TN: 转换后的张量，形状为 (N, C, kernel_size[0], kernel_size[1], H_out, W_out)
        其中 H_out, W_out 是输出张量的高度和宽度。
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 4:
        raise ValueError(f"Expected 4D tensor as input, but got {input.ndim}D tensor")
     
    N, C, H_in, W_in = input.shape
    kernel_size = _pair(kernel_size)
    padding = _pair(padding)
    stride = _pair(stride) if stride is not None else kernel_size
    dilation = _pair(dilation)
    if dilation[0] <= 0 or dilation[1] <= 0:
        raise RuntimeError(f"dilation should be greater than zero, but got dilation_height: {dilation[0]} dilation_width: {dilation[1]}")
    
    kh, kw = kernel_size
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    H_out, effective_kh = _get_slide_win_count_and_size(H_in, 
                                                       kh, 
                                                       dh, 
                                                       ph, 
                                                       sh, 
                                                       ceil_mode)
    W_out, effective_kw = _get_slide_win_count_and_size(W_in, 
                                                       kw, 
                                                       dw, 
                                                       pw, 
                                                       sw, 
                                                       ceil_mode)
        
    if check_pad:
        max_pad_h = effective_kh // 2
        max_pad_w = effective_kw // 2
        
        if ph > max_pad_h:
            raise RuntimeError(f"pad should be at most half of effective kernel size, but got pad={ph}, kernel_size={kh} and dilation={dh}")
        if pw > max_pad_w:
            raise RuntimeError(f"pad should be at most half of effective kernel size, but got pad={pw}, kernel_size={kw} and dilation={dw}")
    
    if padding != (0, 0) or ceil_mode:
        # 显式 padding 作用于两侧；ceil_mode 的隐式填充只补在底部和右侧。
        base_padded_height = H_in + 2 * ph
        base_padded_width = W_in + 2 * pw
        
        if ceil_mode:
            min_padded_height = (H_out - 1) * sh + effective_kh
            min_padded_width = (W_out - 1) * sw + effective_kw
        else:
            min_padded_height = base_padded_height
            min_padded_width = base_padded_width
        
        extra_pad_bottom = builtins.max(0, min_padded_height - base_padded_height)
        extra_pad_right = builtins.max(0, min_padded_width - base_padded_width)
        
        final_padded_height = base_padded_height + extra_pad_bottom
        final_padded_width = base_padded_width + extra_pad_right
        
        # padvalue 同时用于显式和隐式填充。
        padded_shape = (N, C, final_padded_height, final_padded_width)
        padded_input = full(padded_shape, fill_value=padvalue, dtype=input.dtype, device=input.device)
        
        data_index = (slice(None), slice(None), slice(ph, ph + H_in), slice(pw, pw + W_in))
        padded_input.setat_(data_index, input)
    else:
        padded_input = input
        
    # 广播输出窗口起点与核内偏移，索引布局为 (kh, kw, H_out, W_out)。
    arrlib = input._get_array_lib()
    with device_context(input):
        h_starts = arrlib.arange(H_out) * stride[0]
        w_starts = arrlib.arange(W_out) * stride[1]
        h_k_range = arrlib.arange(kernel_size[0]) * dilation[0]
        w_k_range = arrlib.arange(kernel_size[1]) * dilation[1]
        kh_indices, kw_indices = arrlib.meshgrid(h_k_range, w_k_range, indexing='ij')
        h_indices, w_indices = arrlib.meshgrid(h_starts, w_starts, indexing='ij')
        all_h_indices = h_indices[arrlib.newaxis, arrlib.newaxis, :, :] + kh_indices[:, :, arrlib.newaxis, arrlib.newaxis]
        all_w_indices = w_indices[arrlib.newaxis, arrlib.newaxis, :, :] + kw_indices[:, :, arrlib.newaxis, arrlib.newaxis]
    # 高级索引结果为 (N, C, kh, kw, H_out, W_out)。
    unfolded_blocks = padded_input[:, :, all_h_indices, all_w_indices]
    
    return unfolded_blocks, H_out, W_out

def fold(input: TN, output_size, kernel_size, dilation=1, padding=0, stride=1) -> TN:
    """将展开的张量折叠回原始形状。
    .. warning::
        目前仅支持4D输入张量（批处理图像类张量）的逆操作。
    参数:
        input (TN): 输入张量，形状为 (N, C * kernel_size[0] * kernel_size[1], L)
            其中 L 是滑动块的总数。
        output_size (int 或 tuple): 输出张量的空间维度 (H, W)
        kernel_size (int 或 tuple): 滑动块的大小
        dilation (int 或 tuple, 可选): 内核点之间的间距。默认值: 1
        padding (int 或 tuple, 可选): 两侧的隐式零填充。默认值: 0
        stride (int 或 tuple, 可选): 滑动块的步幅。默认值: 1
    返回:
        TN: 折叠后的张量，形状为 (N, C, H, W)
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 3:
        raise ValueError(f"Expected 3D tensor as input, but got {input.ndim}D tensor")
        
    kernel_size = _pair(kernel_size)
    padding = _pair(padding)
    stride = _pair(stride)
    output_size = _pair(output_size)
    dilation = _pair(dilation)
    if dilation[0] <= 0 or dilation[1] <= 0:
        raise RuntimeError(f"dilation should be greater than zero, but got dilation_height: {dilation[0]} dilation_width: {dilation[1]}")
    
    # 计算输出维度
    N, C_kern, L = input.shape
    C = C_kern // (kernel_size[0] * kernel_size[1])
    
    if C_kern % (kernel_size[0] * kernel_size[1]) != 0:
        raise ValueError(f"Expected input channel dimension to be divisible by kernel size product, but got C * kernel_size: {C_kern} and kernel_size product: {kernel_size[0] * kernel_size[1]}")
    
    # 计算H_out和W_out
    H_out = (output_size[0] + 2 * padding[0] - dilation[0] * (kernel_size[0] - 1) - 1) // stride[0] + 1
    W_out = (output_size[1] + 2 * padding[1] - dilation[1] * (kernel_size[1] - 1) - 1) // stride[1] + 1
    
    if H_out * W_out != L:
        raise ValueError(f"Expected input L dimension to be equal to H_out * W_out, but got L: {L} and H_out * W_out: {H_out * W_out}")
    
    # 创建输出张量（填充后的形状）
    padded_H = output_size[0] + 2 * padding[0]
    padded_W = output_size[1] + 2 * padding[1]
    
    # 创建形状为(N, C, padded_H, padded_W)的零张量
    output = zeros((N, C, padded_H, padded_W), dtype=input.dtype,device=input.device)
    
    # 向量化版本：将展开的块放回输出张量的正确位置
    arrlib = input._get_array_lib()
    with device_context(input):
        h_starts = arrlib.arange(H_out) * stride[0]
        w_starts = arrlib.arange(W_out) * stride[1]
        h_k_range = arrlib.arange(kernel_size[0]) * dilation[0]
        w_k_range = arrlib.arange(kernel_size[1]) * dilation[1]
        
        kh, kw = kernel_size
        
        # 生成所有内核位置的坐标偏移 (kh, kw)
        kh_indices, kw_indices = arrlib.meshgrid(h_k_range, w_k_range, indexing='ij')
        
        # 生成所有输出位置的坐标网格 (H_out, W_out)
        h_indices, w_indices = arrlib.meshgrid(h_starts, w_starts, indexing='ij')
        
        # 计算所有需要更新的高度和宽度索引，形状为 (kh, kw, H_out, W_out)
        all_h_indices = h_indices[arrlib.newaxis, arrlib.newaxis, :, :] + kh_indices[:, :, arrlib.newaxis, arrlib.newaxis]
        all_w_indices = w_indices[arrlib.newaxis, arrlib.newaxis, :, :] + kw_indices[:, :, arrlib.newaxis, arrlib.newaxis]
    
    # 直接将输入重塑为 (N, C, kh, kw, H_out, W_out)，无需额外reshape
    folded_input = input._reshape((N, C, kh, kw, H_out, W_out))
    
    # 使用高级索引一次性将所有块添加到输出张量的正确位置
    # output[:, :, all_h_indices, all_w_indices] += folded_input
    output.addat_((slice(None), slice(None), all_h_indices, all_w_indices), folded_input)
    # 去除填充
    if padding != (0, 0):
        output = output[:, :, padding[0]:padding[0]+output_size[0], padding[1]:padding[1]+output_size[1]]
    
    return output

def unfold3d(input: TN, kernel_size, dilation=1, padding=0, padvalue=0.0, stride=None, ceil_mode=False, check_pad=True) -> tuple[TN, int, int, int]:
    """将输入张量从(N, C, D_in, H_in, W_in)转换为(N, C, kd, kh, kw, D_out, H_out, W_out)的格式。
    .. warning::
        目前仅支持5D输入张量（批处理3D数据类张量）。
    参数:
        input (TN): 输入张量，形状为 (C, D_in, H_in, W_in) 或 (N, C, D_in, H_in, W_in)
        kernel_size (tuple): 滑动块的大小，格式为 (kd, kh, kw)，分别对应深度、高度、宽度方向的内核大小
        dilation (tuple, 可选): 内核点之间的间距，格式为 (dd, dh, dw)。默认值: (1,1,1)
        padding (tuple, 可选): 两侧的隐式零填充，格式为 (pd, ph, pw)。默认值: (0,0,0)
        padvalue (float, 可选): 填充值。默认值: 0.0
        stride (tuple, 可选): 滑动块的步幅，格式为 (sd, sh, sw)。默认值: None（使用kernel_size）
        ceil_mode (bool, 可选): 是否使用向上取整计算输出尺寸。默认值: False
        check_pad (bool, 可选): 是否检查padding是否超过有效kernel大小的一半。默认值: True
    返回:
        tuple: 包含以下元素的元组：
            - TN: 转换后的张量，形状为 (N, C, kd, kh, kw, D_out, H_out, W_out)
            - int: 深度方向的输出尺寸 D_out
            - int: 高度方向的输出尺寸 H_out  
            - int: 宽度方向的输出尺寸 W_out
    形状说明:
        - 输入: (N, C, D_in, H_in, W_in)
        - 输出张量: (N, C, kd, kh, kw, D_out, H_out, W_out)
        - 其中:
            D_out = floor((D_in + 2*pd - dd*(kd-1) - 1)/sd + 1)
            H_out = floor((H_in + 2*ph - dh*(kh-1) - 1)/sh + 1)  
            W_out = floor((W_in + 2*pw - dw*(kw-1) - 1)/sw + 1)
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 5:
        raise ValueError(f"Expected 5D tensor as input, but got {input.ndim}D tensor")
     
    N, C, D_in, H_in, W_in = input.shape
    kernel_size = _triple(kernel_size)
    padding = _triple(padding)
    stride = _triple(stride) if stride is not None else kernel_size
    dilation = _triple(dilation)
    if dilation[0] <= 0 or dilation[1] <= 0 or dilation[2] <= 0:
        raise RuntimeError(f"dilation should be greater than zero, but got dilation_height: {dilation[0]} dilation_width: {dilation[1]} dilation_depth: {dilation[2]}")
    
    kd, kh, kw = kernel_size
    sd, sh, sw = stride
    pd, ph, pw = padding
    dd, dh, dw = dilation
    H_out, effective_kh = _get_slide_win_count_and_size(H_in, 
                                                       kh, 
                                                       dh, 
                                                       ph, 
                                                       sh, 
                                                       ceil_mode)
    W_out, effective_kw = _get_slide_win_count_and_size(W_in, 
                                                       kw, 
                                                       dw, 
                                                       pw, 
                                                       sw, 
                                                       ceil_mode)
    D_out, effective_kd = _get_slide_win_count_and_size(D_in, 
                                                       kd, 
                                                       dd, 
                                                       pd, 
                                                       sd, 
                                                       ceil_mode)
        
    if check_pad:
        max_pad_h = effective_kh // 2
        max_pad_w = effective_kw // 2
        max_pad_d = effective_kd // 2
        
        if ph > max_pad_h:
            raise RuntimeError(f"pad should be at most half of effective kernel size, but got pad={ph}, kernel_size={kh} and dilation={dh}")
        if pw > max_pad_w:
            raise RuntimeError(f"pad should be at most half of effective kernel size, but got pad={pw}, kernel_size={kw} and dilation={dw}")
        if pd > max_pad_d:
            raise RuntimeError(f"pad should be at most half of effective kernel size, but got pad={pd}, kernel_size={kd} and dilation={dd}")
    
    if padding != (0, 0, 0) or ceil_mode:
        # 显式 padding 作用于两侧；ceil_mode 的隐式填充只补在各空间维末尾。
        base_padded_depth = D_in + 2 * pd
        base_padded_height = H_in + 2 * ph
        base_padded_width = W_in + 2 * pw
        
        if ceil_mode:
            min_padded_depth = (D_out - 1) * sd + effective_kd
            min_padded_height = (H_out - 1) * sh + effective_kh
            min_padded_width = (W_out - 1) * sw + effective_kw
        else:
            min_padded_depth = base_padded_depth
            min_padded_height = base_padded_height
            min_padded_width = base_padded_width
        
        extra_pad_back = builtins.max(0, min_padded_depth - base_padded_depth)
        extra_pad_bottom = builtins.max(0, min_padded_height - base_padded_height)
        extra_pad_right = builtins.max(0, min_padded_width - base_padded_width)
        
        final_padded_depth = base_padded_depth + extra_pad_back
        final_padded_height = base_padded_height + extra_pad_bottom
        final_padded_width = base_padded_width + extra_pad_right
        
        # padvalue 同时用于显式和隐式填充。
        padded_shape = (N, C, final_padded_depth, final_padded_height, final_padded_width)
        padded_input = full(padded_shape, fill_value=padvalue, dtype=input.dtype,device=input.device)
        
        data_index = (slice(None), slice(None), 
                      slice(pd, pd + D_in), 
                      slice(ph, ph + H_in), 
                      slice(pw, pw + W_in))
        padded_input.setat_(data_index, input)
    else:
        padded_input = input
        
    # 广播输出窗口起点与核内偏移，索引布局为 (kd, kh, kw, D_out, H_out, W_out)。
    arrlib = input._get_array_lib()
    with device_context(input):
        d_starts = arrlib.arange(D_out) * stride[0]
        h_starts = arrlib.arange(H_out) * stride[1]
        w_starts = arrlib.arange(W_out) * stride[2]
        d_k_range = arrlib.arange(kernel_size[0]) * dilation[0]
        h_k_range = arrlib.arange(kernel_size[1]) * dilation[1]
        w_k_range = arrlib.arange(kernel_size[2]) * dilation[2]
        
        kd, kh, kw = kernel_size
        
        kd_indices, kh_indices, kw_indices = arrlib.meshgrid(d_k_range, h_k_range, w_k_range, indexing='ij')
        
        d_indices, h_indices, w_indices = arrlib.meshgrid(d_starts, h_starts, w_starts, indexing='ij')
        
        all_d_indices = d_indices[arrlib.newaxis, arrlib.newaxis, arrlib.newaxis, :, :, :] + kd_indices[:, :, :, arrlib.newaxis, arrlib.newaxis, arrlib.newaxis]
        all_h_indices = h_indices[arrlib.newaxis, arrlib.newaxis, arrlib.newaxis, :, :, :] + kh_indices[:, :, :, arrlib.newaxis, arrlib.newaxis, arrlib.newaxis]
        all_w_indices = w_indices[arrlib.newaxis, arrlib.newaxis, arrlib.newaxis, :, :, :] + kw_indices[:, :, :, arrlib.newaxis, arrlib.newaxis, arrlib.newaxis]
    
    # 高级索引结果为 (N, C, kd, kh, kw, D_out, H_out, W_out)。
    unfolded_blocks = padded_input[:, :, all_d_indices, all_h_indices, all_w_indices]
    
    return unfolded_blocks, D_out, H_out, W_out


def _fast_conv_unfold(input, weight, stride, padding, dilation):
    """为 1×1 和无重叠窗口卷积生成展平输入；不满足快路径条件时返回 None。"""
    N, C_in = input.shape[:2]
    spatial_shape = input.shape[2:]
    kernel_size = weight.shape[2:]

    # 1×1、单位步长且不填充时，每个输入元素就是一个完整窗口，可直接展平。
    if (all(kernel == 1 for kernel in kernel_size)
            and all(step == 1 for step in stride)
            and all(pad == 0 for pad in padding)):
        return input._reshape((N, C_in, math.prod(spatial_shape))), spatial_shape

    # stride 与 kernel 相等且空间尺寸整除时，窗口互不重叠，可用形状变换代替高级索引。
    # 非连续输入可能需要额外复制，保留通用路径以避免快路径反而变慢。
    if (input.is_contiguous()
            and stride == kernel_size
            and all(pad == 0 for pad in padding)
            and all(step == 1 for step in dilation)
            and all(size % kernel == 0 for size, kernel in zip(spatial_shape, kernel_size))):
        output_shape = tuple(
            size // kernel for size, kernel in zip(spatial_shape, kernel_size)
        )
        # 先排成 (N, C, out0, k0, out1, k1, ...)，再调整为
        # (N, C, k0, k1, ..., out0, out1, ...)，与通用 im2col 布局一致。
        interleaved_shape = tuple(
            value
            for output_size, kernel in zip(output_shape, kernel_size)
            for value in (output_size, kernel)
        )
        spatial_dims = len(kernel_size)
        kernel_axes = range(3, 2 * spatial_dims + 2, 2)
        output_axes = range(2, 2 * spatial_dims + 2, 2)
        blocks = input._reshape((N, C_in, *interleaved_shape)).permute(
            0, 1, *kernel_axes, *output_axes
        )
        unfolded = blocks._reshape((
            N, C_in * math.prod(kernel_size), math.prod(output_shape)
        ))
        return unfolded, output_shape

    return None


def _conv_matmul(unfolded_input, weight, groups):
    """对展平窗口执行卷积矩阵乘法，分组时按 batch 广播权重而不复制。"""
    N, _, locations = unfolded_input.shape
    C_out = weight.shape[0]
    inner_size = math.prod(weight.shape[1:])
    if groups == 1:
        return weight._reshape((C_out, inner_size)) @ unfolded_input

    grouped_input = unfolded_input._reshape((N, groups, inner_size, locations))
    grouped_weight = weight._reshape((
        groups, C_out // groups, inner_size
    )).unsqueeze(0)
    output = grouped_weight @ grouped_input
    return output._reshape((N, C_out, locations))


def conv1d(input: TN, weight: TN, bias: TN | None = None, stride=1, padding=0, dilation=1, groups=1) -> TN:
    """对无 batch 或带 batch 的输入应用 1D 分组卷积。
    参数:
        input (TN): 形状为 ``(C_in, L_in)`` 或 ``(N, C_in, L_in)``。
        weight (TN): 卷积核，形状为 ``(C_out, C_in/groups, K)``。
        bias (TN, 可选): 形状为 ``(C_out,)`` 的偏置，默认为 None。
        stride (int 或 list/tuple, 可选): 步长，默认为 1。
        padding (int、list/tuple 或 str, 可选): 两侧零填充，或 ``'same'``、
            ``'valid'``，默认为 0。
        dilation (int 或 list/tuple, 可选): 核元素间距，默认为 1。
        groups (int, 可选): 分组数，默认为 1。
    返回:
        TN: 无 batch 时形状为 ``(C_out, L_out)``，带 batch 时为
        ``(N, C_out, L_out)``。数值 padding 下
        ``L_out = floor((L_in + 2*p - d*(K-1) - 1) / s) + 1``。
    注意:
        ``'same'`` 仅支持 stride 为 1 并保持空间尺寸，``'valid'`` 不填充。
        输入维度、参数范围、通道与分组关系以及 dtype/device 一致性均会校验。
    """
    input, stride, padding, dilation, unbatched = _prepare_conv(
        input, weight, bias, stride, padding, dilation, groups, 1
    )
    N, C_in, L_in = input.shape
    C_out, C_in_per_group, K = weight.shape

    if C_in != C_in_per_group * groups:
        raise ValueError(f"input channels ({C_in}) must match weight channels ({C_in_per_group} * {groups})")

    fast_path = _fast_conv_unfold(input, weight, stride, padding, dilation)
    if fast_path is not None:
        unfolded_input, output_shape = fast_path
    else:
        stride, padding, dilation = stride[0], padding[0], dilation[0]
        L_out = (L_in + 2 * padding - dilation * (K - 1) - 1) // stride + 1
        output_shape = (L_out,)

        if padding != 0:
            left_pad = zeros((N, C_in, padding), dtype=input.dtype,device=input.device)
            right_pad = zeros((N, C_in, padding), dtype=input.dtype,device=input.device)
            padded_input = concatenate((left_pad, input, right_pad), dim=2)
        else:
            padded_input = input

        # 广播窗口起点与膨胀核偏移，得到 (L_out, K) 采样索引。
        arrlib = input._get_array_lib()
        with device_context(input):
            l_starts = arrlib.arange(L_out) * stride
            k_range = arrlib.arange(K) * dilation
            all_indices = l_starts[:, arrlib.newaxis] + k_range

        # 提取后转置为 (N, C_in, K, L_out)，使通道与核维连续展平。
        unfolded_temp = padded_input[:, :, all_indices]
        unfolded_temp = unfolded_temp.transpose(2, 3)
        unfolded_input = unfolded_temp._reshape((N, C_in*K, L_out))

    output = _conv_matmul(unfolded_input, weight, groups)
    output = output._reshape((N, C_out, *output_shape))

    if bias is not None:
        if not isinstance(bias, TN):
            raise TypeError(f"Expected bias to be TN tensor, but received type: {type(bias)}")
        if bias.shape != (C_out,):
            raise ValueError(f"bias shape ({bias.shape}) must match output channels ({C_out})")
        
        output = output + bias._reshape((1, C_out, 1))
    return output.squeeze(0) if unbatched else output

def conv2d(input: TN, weight: TN, bias: TN | None = None, stride=1, padding=0, dilation=1, groups=1) -> TN:
    """对无 batch 或带 batch 的输入应用 2D 分组卷积。
    参数:
        input (TN): 形状为 ``(C_in, H_in, W_in)`` 或 ``(N, C_in, H_in, W_in)``。
        weight (TN): 卷积核，形状为 ``(C_out, C_in/groups, K_h, K_w)``。
        bias (TN, 可选): 形状为 ``(C_out,)`` 的偏置，默认为 None。
        stride (int 或 list/tuple, 可选): 高、宽方向的步长，默认为 1。
        padding (int、list/tuple 或 str, 可选): 两侧零填充，或 ``'same'``、
            ``'valid'``，默认为 0。
        dilation (int 或 list/tuple, 可选): 核元素间距，默认为 1。
        groups (int, 可选): 分组数，默认为 1。
    返回:
        TN: 无 batch 时形状为 ``(C_out, H_out, W_out)``，带 batch 时为
        ``(N, C_out, H_out, W_out)``。数值 padding 下：
        ``H_out = floor((H_in + 2*p_h - d_h*(K_h-1) - 1) / s_h) + 1``，
        ``W_out = floor((W_in + 2*p_w - d_w*(K_w-1) - 1) / s_w) + 1``。
    注意:
        ``'same'`` 仅支持各方向 stride 均为 1 并保持空间尺寸，``'valid'`` 不填充。
        输入维度、参数范围、通道与分组关系以及 dtype/device 一致性均会校验。
    """
    input, stride, padding, dilation, unbatched = _prepare_conv(
        input, weight, bias, stride, padding, dilation, groups, 2
    )
    N, C_in, H_in, W_in = input.shape
    C_out, C_in_per_group, K_h, K_w = weight.shape
    
    if C_in != C_in_per_group * groups:
        raise ValueError(f"input channels ({C_in}) must match weight channels ({C_in_per_group} * {groups})")
    
    fast_path = _fast_conv_unfold(input, weight, stride, padding, dilation)
    if fast_path is not None:
        unfolded_input, output_shape = fast_path
    else:
        unfolded_blocks, H_out, W_out = unfold2d(input,
                                                kernel_size=(K_h, K_w),
                                                dilation=dilation,
                                                padding=padding,
                                                padvalue=0.0,
                                                stride=stride,
                                                ceil_mode=False,
                                                check_pad=False)
        output_shape = (H_out, W_out)
        unfolded_input = unfolded_blocks._reshape((
            N, C_in * K_h * K_w, H_out * W_out
        ))

    output = _conv_matmul(unfolded_input, weight, groups)
    output = output._reshape((N, C_out, *output_shape))
    
    if bias is not None:
        if bias.shape != (C_out,):
            raise ValueError(f"bias shape ({bias.shape}) must match output channels ({C_out})")
        
        output = output + bias._reshape((1, C_out, 1, 1))
    return output.squeeze(0) if unbatched else output

def conv3d(input: TN, weight: TN, bias: TN | None = None, stride=1, padding=0, dilation=1, groups=1) -> TN:
    """对无 batch 或带 batch 的输入应用 3D 分组卷积。
    参数:
        input (TN): 形状为 ``(C_in, D_in, H_in, W_in)`` 或
            ``(N, C_in, D_in, H_in, W_in)``。
        weight (TN): 卷积核，形状为 ``(C_out, C_in/groups, K_d, K_h, K_w)``。
        bias (TN, 可选): 形状为 ``(C_out,)`` 的偏置，默认为 None。
        stride (int 或 list/tuple, 可选): 深、高、宽方向的步长，默认为 1。
        padding (int、list/tuple 或 str, 可选): 两侧零填充，或 ``'same'``、
            ``'valid'``，默认为 0。
        dilation (int 或 list/tuple, 可选): 核元素间距，默认为 1。
        groups (int, 可选): 分组数，默认为 1。
    返回:
        TN: 无 batch 时形状为 ``(C_out, D_out, H_out, W_out)``，带 batch 时为
        ``(N, C_out, D_out, H_out, W_out)``。数值 padding 下：
        ``D_out = floor((D_in + 2*p_d - d_d*(K_d-1) - 1) / s_d) + 1``，
        ``H_out = floor((H_in + 2*p_h - d_h*(K_h-1) - 1) / s_h) + 1``，
        ``W_out = floor((W_in + 2*p_w - d_w*(K_w-1) - 1) / s_w) + 1``。
    注意:
        ``'same'`` 仅支持各方向 stride 均为 1 并保持空间尺寸，``'valid'`` 不填充。
        输入维度、参数范围、通道与分组关系以及 dtype/device 一致性均会校验。
    """
    input, stride, padding, dilation, unbatched = _prepare_conv(
        input, weight, bias, stride, padding, dilation, groups, 3
    )
    N, C_in, D_in, H_in, W_in = input.shape
    C_out, C_in_per_group, K_d, K_h, K_w = weight.shape
    
    if C_in != C_in_per_group * groups:
        raise ValueError(f"input channels ({C_in}) must match weight channels ({C_in_per_group} * {groups})")
    
    fast_path = _fast_conv_unfold(input, weight, stride, padding, dilation)
    if fast_path is not None:
        unfolded_input, output_shape = fast_path
    else:
        unfolded_blocks, D_out, H_out, W_out = unfold3d(input,
                                                       kernel_size=(K_d, K_h, K_w),
                                                       dilation=dilation,
                                                       padding=padding,
                                                       padvalue=0.0,
                                                       stride=stride,
                                                       ceil_mode=False,
                                                       check_pad=False)
        output_shape = (D_out, H_out, W_out)
        unfolded_input = unfolded_blocks._reshape((
            N, C_in * K_d * K_h * K_w, D_out * H_out * W_out
        ))

    output = _conv_matmul(unfolded_input, weight, groups)
    output = output._reshape((N, C_out, *output_shape))
    
    if bias is not None:
        if bias.shape != (C_out,):
            raise ValueError(f"bias shape ({bias.shape}) must match output channels ({C_out})")
        
        output = output + bias._reshape((1, C_out, 1, 1, 1))
    return output.squeeze(0) if unbatched else output

def _pool_tuple(value, dims, name):
    """将 int 或指定长度的 list/tuple 规范化为 int 元组。"""
    if isinstance(value, int):
        return (value,) * dims
    if isinstance(value, (tuple, list)) and len(value) == dims:
        if all(isinstance(item, int) for item in value):
            return tuple(value)
        raise TypeError(f"{name} must contain only integers")
    raise ValueError(f"{name} must be an int or a tuple of length {dims}")

def _prepare_pool(input, kernel_size, stride, padding, dilation, spatial_dims,
                  divisor_override=None):
    """校验普通池化参数，规范化为元组，并统一为带 batch 的计算。"""
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if input.dtype.kind == 'c':
        raise NotImplementedError("pooling does not support complex input")
    expected_dims = (spatial_dims + 1, spatial_dims + 2)
    if input.ndim not in expected_dims:
        raise ValueError(
            f"Expected {expected_dims[0]}D or {expected_dims[1]}D input, "
            f"but got {input.ndim}D tensor"
        )
    kernel_size = _pool_tuple(kernel_size, spatial_dims, 'kernel_size')
    stride = kernel_size if stride is None else _pool_tuple(stride, spatial_dims, 'stride')
    padding = _pool_tuple(padding, spatial_dims, 'padding')
    dilation = _pool_tuple(dilation, spatial_dims, 'dilation')
    if any(size <= 0 for size in kernel_size):
        raise RuntimeError("kernel_size must be greater than zero")
    if any(step <= 0 for step in stride):
        raise RuntimeError("stride must be greater than zero")
    if any(pad < 0 for pad in padding):
        raise RuntimeError("padding must be non-negative")
    if any(value <= 0 for value in dilation):
        raise RuntimeError("dilation must be greater than zero")
    if divisor_override == 0:
        raise RuntimeError("divisor must be not zero")
    unbatched = input.ndim == spatial_dims + 1
    if unbatched:
        input = input.unsqueeze(0)
    for input_size, kernel, pad, dilation_size in zip(
        input.shape[2:], kernel_size, padding, dilation
    ):
        if pad > kernel // 2:
            raise RuntimeError(
                f"padding should be at most half of kernel size, but got "
                f"padding={pad} and kernel_size={kernel}"
            )
        effective_kernel = dilation_size * (kernel - 1) + 1
        if input_size + 2 * pad < effective_kernel:
            raise RuntimeError("Calculated output size is too small")
    return input, kernel_size, stride, padding, dilation, unbatched


def _fast_pool_unfold(input, kernel_size, stride, padding, dilation, ceil_mode):
    """用形状变换展开无重叠窗口，不满足快路径条件时返回 None。"""
    spatial_shape = input.shape[2:]
    if not (input.is_contiguous()
            and not ceil_mode
            and stride == kernel_size
            and all(pad == 0 for pad in padding)
            and all(value == 1 for value in dilation)
            and all(size % kernel == 0
                    for size, kernel in zip(spatial_shape, kernel_size))):
        return None

    N, C = input.shape[:2]
    output_shape = tuple(
        size // kernel for size, kernel in zip(spatial_shape, kernel_size)
    )
    # (N, C, out0, k0, out1, k1, ...) 调整为
    # (N, C, k0, k1, ..., out0, out1, ...)，与 im2col 的窗口布局一致。
    interleaved_shape = tuple(
        value
        for output_size, kernel in zip(output_shape, kernel_size)
        for value in (output_size, kernel)
    )
    spatial_dims = len(kernel_size)
    kernel_axes = range(3, 2 * spatial_dims + 2, 2)
    output_axes = range(2, 2 * spatial_dims + 2, 2)
    blocks = input._reshape((N, C, *interleaved_shape)).permute(
        0, 1, *kernel_axes, *output_axes
    )
    unfolded = blocks._reshape((
        N * C, math.prod(kernel_size), math.prod(output_shape)
    ))
    return unfolded, output_shape


def _max_pool_reduce(unfolded, dim, return_indices):
    """池化归约；纯前向且无需索引时直接求最大值，跳过 argmax。"""
    if (return_indices or forward_ad_trace_active()
            or (is_grad_enabled() and unfolded.requires_grad)):
        result = max(unfolded, dim=dim, keepdim=False)
        return result.values, result.indices

    arrlib = unfolded._get_array_lib()
    return TN(arrlib.max(unfolded._array, axis=dim)), None


def _avg_pool_effective_counts(input, kernel_size, stride, padding, output_shape,
                               count_include_pad):
    """按窗口与有效区间的交集解析计算除数，避免展开同尺寸掩码。"""
    arrlib = input._get_array_lib()
    with device_context(input):
        per_dim_counts = []
        for input_size, kernel, step, pad, output_size in zip(
            input.shape[2:], kernel_size, stride, padding, output_shape
        ):
            starts = arrlib.arange(output_size) * step
            # 窗口起点基于显式填充后的坐标；include_pad 排除 ceil_mode
            # 末尾隐式填充，exclude_pad 进一步排除两侧显式填充。
            if count_include_pad:
                valid_start, valid_end = 0, input_size + 2 * pad
            else:
                valid_start, valid_end = pad, pad + input_size
            overlap_starts = arrlib.maximum(starts, valid_start)
            overlap_ends = arrlib.minimum(starts + kernel, valid_end)
            per_dim_counts.append(arrlib.maximum(
                0, overlap_ends - overlap_starts
            ))

        counts = per_dim_counts[0]
        for dim, dim_counts in enumerate(per_dim_counts[1:], start=1):
            counts = (counts.reshape((*counts.shape, 1))
                      * dim_counts.reshape((1,) * dim + (-1,)))
        # 保留与输入同设备、同 dtype 的后端数组，由 TN 除法负责广播。
        counts = counts.reshape(1, -1).astype(input.dtype, copy=False)

    return counts


def max_pool1d(input: TN, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False) -> TN | tuple[TN, TN]:
    """对无 batch 或带 batch 的输入应用 1D 最大池化。
    参数:
        input (TN): 形状为 ``(C, L_in)`` 或 ``(N, C, L_in)``。
        kernel_size (int 或 list/tuple): 池化核大小。
        stride (int 或 list/tuple, 可选): 步长；None 时等于 kernel_size。
        padding (int 或 list/tuple, 可选): 两侧隐式负无穷填充，不是零填充，默认为 0。
        dilation (int 或 list/tuple, 可选): 核元素间距，默认为 1。
        ceil_mode (bool, 可选): 是否向上取整输出尺寸，默认为 False。
        return_indices (bool, 可选): 是否同时返回最大值索引，默认为 False。
    返回:
        TN 或 tuple(TN, TN): 无 batch 时输出形状为 ``(C, L_out)``，带 batch 时为
        ``(N, C, L_out)``；return_indices=True 时返回 ``(output, indices)``。
        indices 与 output 同形，是每个 ``(N, C)`` 样本在 ``L_in`` 上的展平索引，
        不含 batch 或 channel 偏移。
    注意:
        ceil_mode=True 时，额外末尾窗口须仍覆盖原始输入元素。空间参数接受 int
        或长度为 1 的 list/tuple；输入维度、参数范围和输出大小会在运行时校验。
    """
    input, kernel_size, stride, padding, dilation, unbatched = _prepare_pool(
        input, kernel_size, stride, padding, dilation, 1
    )
    kernel_size, stride, padding, dilation = (
        kernel_size[0], stride[0], padding[0], dilation[0]
    )
    N, C, L_in = input.shape
    K = kernel_size
    
    arrlib = input._get_array_lib()
    fast_path = _fast_pool_unfold(
        input, (K,), (stride,), (padding,), (dilation,), ceil_mode
    )
    if fast_path is not None:
        unfolded_result, (L_out,) = fast_path
        reduction_dim = 1
    else:
        L_out, _ = _get_slide_win_count_and_size(
            L_in, K, dilation, padding, stride, ceil_mode
        )
        # 最大池化使用负无穷填充，避免显式 padding 成为最大值候选。
        if padding != 0:
            neg_inf = -arrlib.inf
            left_pad = full((N, C, padding), fill_value=neg_inf, dtype=input.dtype,device=input.device)
            right_pad = full((N, C, padding), fill_value=neg_inf, dtype=input.dtype,device=input.device)
            padded_input = concatenate((left_pad, input, right_pad), dim=2)
        else:
            padded_input = input

        # 通用重叠路径保留高级索引，采样布局为 (L_out, K)。
        with device_context(input):
            l_starts = arrlib.arange(L_out) * stride
            k_range = arrlib.arange(K) * dilation
            all_indices = l_starts[:, arrlib.newaxis] + k_range
            all_indices = arrlib.clip(all_indices, 0, padded_input.shape[2] - 1)

        unfolded_temp = padded_input[:, :, all_indices]
        unfolded_result = unfolded_temp._reshape((N * C, L_out, K))
        reduction_dim = 2

    values, indices = _max_pool_reduce(
        unfolded_result, reduction_dim, return_indices
    )
    
    output = values._reshape((N, C, L_out))
    
    if return_indices:
        indices_data = indices._array
        
        indices_reshaped = indices_data.reshape(N * C, L_out)
        
        with device_context(input):
            grid_l = arrlib.arange(L_out).reshape(1, L_out).repeat(N * C, axis=0)
        
        indices_k = indices_reshaped
        
        input_l = grid_l * stride - padding + indices_k * dilation
        
        # 每个 (N, C) 样本独立使用 L_in 内索引，不含 batch/channel 偏移。
        input_l = arrlib.clip(input_l, 0, L_in - 1)
        
        flattened_indices = input_l.reshape(N, C, L_out)
        flattened_indices = TN(flattened_indices)
        if unbatched:
            return output.squeeze(0), flattened_indices.squeeze(0)
        return output, flattened_indices
    return output.squeeze(0) if unbatched else output

def max_pool2d(input: TN, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False) -> TN | tuple[TN, TN]:
    """对无 batch 或带 batch 的输入应用 2D 最大池化。
    参数:
        input (TN): 形状为 ``(C, H_in, W_in)`` 或 ``(N, C, H_in, W_in)``。
        kernel_size (int 或 list/tuple): 高、宽方向的池化核大小。
        stride (int 或 list/tuple, 可选): 步长；None 时等于 kernel_size。
        padding (int 或 list/tuple, 可选): 两侧隐式负无穷填充，不是零填充，默认为 0。
        dilation (int 或 list/tuple, 可选): 核元素间距，默认为 1。
        ceil_mode (bool, 可选): 是否向上取整输出尺寸，默认为 False。
        return_indices (bool, 可选): 是否同时返回最大值索引，默认为 False。
    返回:
        TN 或 tuple(TN, TN): 无 batch 时输出形状为 ``(C, H_out, W_out)``，带 batch
        时为 ``(N, C, H_out, W_out)``；return_indices=True 时返回
        ``(output, indices)``。indices 与 output 同形，是每个 ``(N, C)`` 样本在
        ``H_in * W_in`` 上的空间展平索引，不含 batch 或 channel 偏移。
    注意:
        ceil_mode=True 时，额外末尾窗口须仍覆盖原始输入元素，所需隐式填充只补在
        高、宽方向末尾。空间参数接受 int 或长度为 2 的 list/tuple；输入维度、
        参数范围和输出大小会在运行时校验。
    """
    input, kernel_size, stride, padding, dilation, unbatched = _prepare_pool(
        input, kernel_size, stride, padding, dilation, 2
    )
    N, C, H_in, W_in = input.shape
    kh, kw = kernel_size
    arrlib = input._get_array_lib()
    fast_path = _fast_pool_unfold(
        input, kernel_size, stride, padding, dilation, ceil_mode
    )
    if fast_path is not None:
        unfolded_result, (H_out, W_out) = fast_path
    else:
        # 通用重叠路径的显式 padding 和 ceil_mode 隐式填充均使用负无穷。
        neg_inf = -arrlib.inf
        unfolded_input, H_out, W_out = unfold2d(input,
                                                kernel_size=kernel_size,
                                                dilation=dilation,
                                                padding=padding,
                                                padvalue=neg_inf,
                                                stride=stride,
                                                ceil_mode=ceil_mode,
                                                check_pad=True)
        unfolded_result = unfolded_input._reshape((N * C, kh*kw, H_out*W_out))

    values, indices = _max_pool_reduce(unfolded_result, 1, return_indices)

    output = values._reshape((N, C, H_out, W_out))
    
    if return_indices:
        indices_data = indices._array
        
        indices_reshaped = indices_data.reshape((N * C, H_out*W_out))
        
        with device_context(input):
            grid_y, grid_x = arrlib.meshgrid(arrlib.arange(H_out), arrlib.arange(W_out), indexing='ij')
        grid_y = grid_y.reshape(1, H_out*W_out).repeat(N*C, axis=0)
        grid_x = grid_x.reshape(1, H_out*W_out).repeat(N*C, axis=0)
        
        indices_kh = indices_reshaped // kw
        indices_kw = indices_reshaped % kw
        
        input_y = grid_y * stride[0] - padding[0] + indices_kh * dilation[0]
        input_x = grid_x * stride[1] - padding[1] + indices_kw * dilation[1]
        
        # 按 H_in * W_in 行优先布局计算每个 (N, C) 平面的展平索引。
        flattened_indices = input_y * W_in + input_x
        flattened_indices = flattened_indices.reshape(N, C, H_out, W_out)
        indices_output = TN(flattened_indices)
        if unbatched:
            return output.squeeze(0), indices_output.squeeze(0)
        return output, indices_output
    return output.squeeze(0) if unbatched else output

def max_pool3d(input: TN, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False) -> TN | tuple[TN, TN]:
    """对无 batch 或带 batch 的输入应用 3D 最大池化。
    参数:
        input (TN): 形状为 ``(C, D_in, H_in, W_in)`` 或
            ``(N, C, D_in, H_in, W_in)``。
        kernel_size (int 或 list/tuple): 深、高、宽方向的池化核大小。
        stride (int 或 list/tuple, 可选): 步长；None 时等于 kernel_size。
        padding (int 或 list/tuple, 可选): 两侧隐式负无穷填充，不是零填充，默认为 0。
        dilation (int 或 list/tuple, 可选): 核元素间距，默认为 1。
        ceil_mode (bool, 可选): 是否向上取整输出尺寸，默认为 False。
        return_indices (bool, 可选): 是否同时返回最大值索引，默认为 False。
    返回:
        TN 或 tuple(TN, TN): 无 batch 时输出形状为 ``(C, D_out, H_out, W_out)``，
        带 batch 时为 ``(N, C, D_out, H_out, W_out)``；return_indices=True 时返回
        ``(output, indices)``。indices 与 output 同形，是每个 ``(N, C)`` 样本在
        ``D_in * H_in * W_in`` 上的空间展平索引，不含 batch 或 channel 偏移。
    注意:
        ceil_mode=True 时，额外末尾窗口须仍覆盖原始输入元素，所需隐式填充只补在
        深、高、宽方向末尾。空间参数接受 int 或长度为 3 的 list/tuple；输入维度、
        参数范围和输出大小会在运行时校验。
    """
    input, kernel_size, stride, padding, dilation, unbatched = _prepare_pool(
        input, kernel_size, stride, padding, dilation, 3
    )
    N, C, D_in, H_in, W_in = input.shape
    kd, kh, kw = kernel_size
    arrlib = input._get_array_lib()
    fast_path = _fast_pool_unfold(
        input, kernel_size, stride, padding, dilation, ceil_mode
    )
    if fast_path is not None:
        unfolded_result, (D_out, H_out, W_out) = fast_path
    else:
        # 通用重叠路径的显式 padding 和 ceil_mode 隐式填充均使用负无穷。
        neg_inf = -arrlib.inf
        unfolded_input, D_out, H_out, W_out = unfold3d(input,
                                                        kernel_size=kernel_size,
                                                        dilation=dilation,
                                                        padding=padding,
                                                        padvalue=neg_inf,
                                                        stride=stride,
                                                        ceil_mode=ceil_mode,
                                                        check_pad=True)
        unfolded_result = unfolded_input._reshape((N * C, kd*kh*kw, D_out*H_out*W_out))

    values, indices = _max_pool_reduce(unfolded_result, 1, return_indices)

    output = values._reshape((N, C, D_out, H_out, W_out))
    
    if return_indices:
        indices_data = indices._array
        
        indices_reshaped = indices_data.reshape(N*C, D_out*H_out*W_out)
        
        with device_context(input):
            grid_d, grid_h, grid_w = arrlib.meshgrid(arrlib.arange(D_out), arrlib.arange(H_out), arrlib.arange(W_out), indexing='ij')
        grid_d = grid_d.reshape(1, D_out*H_out*W_out).repeat(N*C, axis=0)
        grid_h = grid_h.reshape(1, D_out*H_out*W_out).repeat(N*C, axis=0)
        grid_w = grid_w.reshape(1, D_out*H_out*W_out).repeat(N*C, axis=0)
        
        indices_k = indices_reshaped
        indices_d = indices_k // (kh * kw)
        indices_h = (indices_k % (kh * kw)) // kw
        indices_w = indices_k % kw
        
        # 计算输入坐标
        input_d = grid_d * stride[0] + indices_d * dilation[0] - padding[0]
        input_h = grid_h * stride[1] + indices_h * dilation[1] - padding[1]
        input_w = grid_w * stride[2] + indices_w * dilation[2] - padding[2]
        
        # 按 D_in * H_in * W_in 行优先布局计算每个 (N, C) 样本的空间展平索引。
        input_indices = (input_d * H_in + input_h) * W_in + input_w
        
        # 重塑为最终形状
        indices_output = input_indices.reshape(N, C, D_out, H_out, W_out)
        
        # 将indices_output转换为TN张量
        indices_output = TN(indices_output)
        
        if unbatched:
            return output.squeeze(0), indices_output.squeeze(0)
        return output, indices_output
    return output.squeeze(0) if unbatched else output

def avg_pool1d(input: TN, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True) -> TN:
    """对无 batch 或带 batch 的输入应用 1D 平均池化。
    参数:
        input (TN): 形状为 ``(C, L_in)`` 或 ``(N, C, L_in)``。
        kernel_size (int 或 list/tuple): 池化核大小。
        stride (int 或 list/tuple, 可选): 步长；None 时等于 kernel_size。
        padding (int 或 list/tuple, 可选): 两侧隐式零填充，默认为 0。
        ceil_mode (bool, 可选): 是否向上取整输出尺寸，默认为 False。
        count_include_pad (bool, 可选): True 时除数包含显式零填充，False 时只统计
            原始输入元素，默认为 True。
    返回:
        TN: 无 batch 时形状为 ``(C, L_out)``，带 batch 时为 ``(N, C, L_out)``。
    注意:
        ceil_mode=True 时，额外末尾窗口须仍覆盖原始输入元素；为凑足窗口在右侧
        添加的隐式填充不计入除数。空间参数接受 int 或长度为 1 的 list/tuple，
        运行时会校验输入维度、参数范围和输出大小。本接口没有 dilation 或
        divisor_override 参数。
    """
    input, kernel_size, stride, padding, _, unbatched = _prepare_pool(
        input, kernel_size, stride, padding, 1, 1
    )
    kernel_size, stride, padding = kernel_size[0], stride[0], padding[0]
    dilation = 1
    N, C, L_in = input.shape
    K = kernel_size

    fast_path = _fast_pool_unfold(
        input, (K,), (stride,), (padding,), (1,), ceil_mode
    )
    if fast_path is not None:
        unfolded_result, (L_out,) = fast_path
        output = (unfolded_result.sum(dim=1) / input.dtype.type(K))._reshape((N, C, L_out))
        return output.squeeze(0) if unbatched else output

    L_out, effective_K = _get_slide_win_count_and_size(L_in, 
                                                       K, 
                                                       dilation, 
                                                       padding, 
                                                       stride, 
                                                       ceil_mode)
    # 显式零填充作用于两侧；ceil_mode 的隐式零填充只补在右侧。
    if padding != 0 or ceil_mode:
        base_padded_length = L_in + 2 * padding
        
        if ceil_mode:
            min_padded_length = (L_out - 1) * stride + effective_K
        else:
            min_padded_length = base_padded_length
        
        extra_pad_right = builtins.max(0, min_padded_length - base_padded_length)
        
        final_padded_length = base_padded_length + extra_pad_right
        
        padded_shape = (N, C, final_padded_length)
        padded_input = zeros(padded_shape, dtype=input.dtype,device=input.device)
        
        data_index = (slice(None), slice(None), slice(padding, padding + L_in))
        padded_input.setat_(data_index, input)
    else:
        padded_input = input
    
    # 广播窗口起点与核内偏移，采样索引布局为 (L_out, K)。
    arrlib = input._get_array_lib()
    with device_context(input):
        l_starts = arrlib.arange(L_out) * stride
        
        k_range = arrlib.arange(K) * dilation
        
        all_indices = l_starts[:, arrlib.newaxis] + k_range
        
        all_indices = arrlib.clip(all_indices, 0, padded_input.shape[2] - 1)
    
    unfolded_temp = padded_input[:, :, all_indices]
    
    unfolded_input_reshaped = unfolded_temp._reshape((N * C, L_out, K))
    
    effective_counts = _avg_pool_effective_counts(
        input, (K,), (stride,), (padding,), (L_out,), count_include_pad
    )
    avg_values = unfolded_input_reshaped.sum(dim=2) / effective_counts
    
    output = avg_values._reshape((N, C, L_out))
    return output.squeeze(0) if unbatched else output

def avg_pool2d(input: TN, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None) -> TN:
    """对无 batch 或带 batch 的输入应用 2D 平均池化。
    参数:
        input (TN): 形状为 ``(C, H_in, W_in)`` 或 ``(N, C, H_in, W_in)``。
        kernel_size (int 或 list/tuple): 高、宽方向的池化核大小。
        stride (int 或 list/tuple, 可选): 步长；None 时等于 kernel_size。
        padding (int 或 list/tuple, 可选): 两侧隐式零填充，默认为 0。
        ceil_mode (bool, 可选): 是否向上取整输出尺寸，默认为 False。
        count_include_pad (bool, 可选): True 时除数包含显式零填充，False 时只统计
            原始输入元素，默认为 True。
        divisor_override (可选): 非零的自定义除数；指定后优先于默认除数计算。
    返回:
        TN: 无 batch 时形状为 ``(C, H_out, W_out)``，带 batch 时为
        ``(N, C, H_out, W_out)``。
    注意:
        ceil_mode=True 时，额外末尾窗口须仍覆盖原始输入元素；为凑足窗口在高、宽
        末尾添加的隐式填充不计入除数。空间参数接受 int 或长度为 2 的 list/tuple，
        运行时会校验输入维度、参数范围、非零 divisor_override 和输出大小。
    """
    input, kernel_size, stride, padding, dilation, unbatched = _prepare_pool(
        input, kernel_size, stride, padding, 1, 2, divisor_override
    )
    N, C = input.shape[:2]
    kh, kw = kernel_size
    fast_path = _fast_pool_unfold(
        input, kernel_size, stride, padding, dilation, ceil_mode
    )
    if fast_path is not None:
        unfolded_result, (H_out, W_out) = fast_path
    else:
        unfolded_input, H_out, W_out = unfold2d(input,
                                                kernel_size=kernel_size,
                                                dilation=dilation,
                                                padding=padding,
                                                padvalue=0.0,
                                                stride=stride,
                                                ceil_mode=ceil_mode,
                                                check_pad=True)
        unfolded_result = unfolded_input._reshape((N * C, kh*kw, H_out*W_out))
    if divisor_override is not None:
        avg_values = unfolded_result.sum(dim=1) / input.dtype.type(divisor_override)
    elif fast_path is not None:
        avg_values = unfolded_result.sum(dim=1) / input.dtype.type(kh * kw)
    else:
        effective_counts = _avg_pool_effective_counts(
            input, kernel_size, stride, padding, (H_out, W_out), count_include_pad
        )
        avg_values = unfolded_result.sum(dim=1) / effective_counts
    
    output = avg_values._reshape((N, C, H_out, W_out))
    return output.squeeze(0) if unbatched else output

def avg_pool3d(input: TN, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None) -> TN:
    """对无 batch 或带 batch 的输入应用 3D 平均池化。
    参数:
        input (TN): 形状为 ``(C, D_in, H_in, W_in)`` 或
            ``(N, C, D_in, H_in, W_in)``。
        kernel_size (int 或 list/tuple): 深、高、宽方向的池化核大小。
        stride (int 或 list/tuple, 可选): 步长；None 时等于 kernel_size。
        padding (int 或 list/tuple, 可选): 两侧隐式零填充，默认为 0。
        ceil_mode (bool, 可选): 是否向上取整输出尺寸，默认为 False。
        count_include_pad (bool, 可选): True 时除数包含显式零填充，False 时只统计
            原始输入元素，默认为 True。
        divisor_override (可选): 非零的自定义除数；指定后优先于默认除数计算。
    返回:
        TN: 无 batch 时形状为 ``(C, D_out, H_out, W_out)``，带 batch 时为
        ``(N, C, D_out, H_out, W_out)``。
    注意:
        ceil_mode=True 时，额外末尾窗口须仍覆盖原始输入元素；为凑足窗口在深、高、
        宽末尾添加的隐式填充不计入除数。空间参数接受 int 或长度为 3 的 list/tuple，
        运行时会校验输入维度、参数范围、非零 divisor_override 和输出大小。
    """
    input, kernel_size, stride, padding, dilation, unbatched = _prepare_pool(
        input, kernel_size, stride, padding, 1, 3, divisor_override
    )
    N, C = input.shape[:2]
    kd, kh, kw = kernel_size
    fast_path = _fast_pool_unfold(
        input, kernel_size, stride, padding, dilation, ceil_mode
    )
    if fast_path is not None:
        unfolded_result, (D_out, H_out, W_out) = fast_path
    else:
        unfolded_input, D_out, H_out, W_out = unfold3d(input,
                                                      kernel_size=kernel_size,
                                                      dilation=dilation,
                                                      padding=padding,
                                                      padvalue=0.0,
                                                      stride=stride,
                                                      ceil_mode=ceil_mode,
                                                      check_pad=True)
        unfolded_result = unfolded_input._reshape((N * C, kd*kh*kw, D_out*H_out*W_out))
    if divisor_override is not None:
        avg_values = unfolded_result.sum(dim=1) / input.dtype.type(divisor_override)
    elif fast_path is not None:
        avg_values = unfolded_result.sum(dim=1) / input.dtype.type(kd * kh * kw)
    else:
        effective_counts = _avg_pool_effective_counts(
            input, kernel_size, stride, padding, (D_out, H_out, W_out),
            count_include_pad
        )
        avg_values = unfolded_result.sum(dim=1) / effective_counts
    
    output = avg_values._reshape((N, C, D_out, H_out, W_out))
    return output.squeeze(0) if unbatched else output

def batch_norm(input: TN, running_mean: TN | None, running_var: TN | None,
              weight: TN | None = None, bias: TN | None = None, training: bool = False,
              momentum: float = 0.1, eps: float = 1e-5) -> TN:
    """
    对输入张量应用批量归一化。
    
    参数:
        input (TN): 输入张量，形状为 (N, C, *)，至少包含 batch 和 channel 两个维度
        running_mean (TN 或 None): 运行时均值，形状为 (C,)；训练时可与 running_var 同时为 None
        running_var (TN 或 None): 运行时方差，形状为 (C,)；训练时可与 running_mean 同时为 None
        weight (TN, 可选): 可学习的缩放参数γ，形状为 (C,)。默认值: None
        bias (TN, 可选): 可学习的偏移参数β，形状为 (C,)。默认值: None
        training (bool, 可选): 是否为训练模式。默认值: False
        momentum (float, 可选): 运行时统计量的动量。默认值: 0.1
        eps (float, 可选): 数值稳定性的小常数。默认值: 1e-5
    
    返回:
        TN: 归一化后的张量，形状与输入相同
    
    形状转换:
        - 输入: (N, C, *)，至少包含 batch 和 channel 两个维度
        - 输出: 与输入形状相同
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input to be TN tensor, but received type: {type(input)}")
    if (running_mean is None) != (running_var is None):
        raise ValueError("running_mean and running_var must either both be None or neither be None")
    if input.ndim < 2:
        raise ValueError(f"Expected at least 2D input, but got {input.ndim}D tensor")
    if input.dtype.kind != 'f':
        raise NotImplementedError(f'"batch_norm" is not implemented for {input.dtype}')
    if weight is not None:
        if not isinstance(weight, TN):
            raise TypeError(f"Expected weight to be TN tensor, but received type: {type(weight)}")
        elif not _same_device(weight, input):
            raise ValueError(f"Expected weight to have device {input.device}, but got {weight.device}")
    
    if bias is not None:
        if not isinstance(bias, TN):
            raise TypeError(f"Expected bias to be TN tensor, but received type: {type(bias)}")
        elif not _same_device(bias, input):
            raise ValueError(f"Expected bias to have device {input.device}, but got {bias.device}")

    for parameter in (running_mean, running_var, weight, bias):
        if parameter is not None and parameter.dtype != input.dtype:
            raise RuntimeError("mixed dtype: input and normalization parameters must have the same dtype")
    if training and input.shape[1] > 0 and input.numel() // input.shape[1] == 1:
        raise ValueError(
            f"Expected more than 1 value per channel when training, got input size {input.shape}"
        )

    # 获取通道数
    C = input.shape[1]

    # PyTorch 对空批次直接返回空输出，并保持运行统计量不变。
    if training and input.numel() == 0:
        normalized = input
        stat_shape = (1, C) + (1,) * (input.ndim - 2)
        if weight is not None:
            normalized = normalized * weight.reshape(stat_shape)
        if bias is not None:
            normalized = normalized + bias.reshape(stat_shape)
        return normalized

    # 沿 batch 和全部空间维度计算每个通道的统计量。
    dims = (0, *range(2, input.ndim))
    
    # 训练模式：使用当前批次的统计量
    if training:
        # 计算当前批次的均值和方差
        mean = input.mean(dim=dims, keepdim=False)  # 形状: (C,)
        var_biased = input.var(dim=dims, unbiased=False, keepdim=False)  # 形状: (C,)
        
        # 计算无偏估计用于更新运行时统计量（与PyTorch保持一致）
        # PyTorch使用无偏估计(ddof=1)来更新运行时统计量
        total_elements = input.numel()  # 总元素数
        elements_per_channel = total_elements // C if C > 0 else 0  # 每个通道的元素数
        
        if elements_per_channel > 1:
            unbiased_correction = elements_per_channel / (elements_per_channel - 1)
            var_unbiased = var_biased * unbiased_correction
        else:
            var_unbiased = var_biased
        
        # 更新运行时统计量
        if running_mean is not None and running_var is not None:
            # 使用指数移动平均更新运行时统计量
            # 注意：PyTorch使用无偏方差来更新运行时统计量
            running_mean_new = (1 - momentum) * running_mean + momentum * mean
            running_var_new = (1 - momentum) * running_var + momentum * var_unbiased
            
            # 更新运行时统计量（原地操作）
            running_mean._array = running_mean_new._array
            running_var._array = running_var_new._array
        
        # 前向传播使用有偏方差（与PyTorch保持一致）
        var = var_biased
    else:
        # 评估模式：使用运行时统计量
        if running_mean is None or running_var is None:
            raise RuntimeError("running_mean and running_var must be provided in evaluation mode")
        mean = running_mean
        var = running_var
    
    # 任意空间维度共用同一组通道统计量。
    stat_shape = (1, input.shape[1]) + (1,) * (input.ndim - 2)
    mean_reshaped = mean.reshape(stat_shape)
    var_reshaped = var.reshape(stat_shape)

    # 归一化: (x - mean) / sqrt(var + eps)
    inv_std = 1.0 / sqrt(var_reshaped + eps)
    normalized = (input - mean_reshaped) * inv_std

    # PyTorch 允许 weight 和 bias 独立缺省。
    if weight is not None:
        normalized = normalized * weight.reshape(stat_shape)
    if bias is not None:
        normalized = normalized + bias.reshape(stat_shape)
    return normalized

def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-05):
    """Layer normalization function that normalizes over specified dimensions.
    Compatible with torch.nn.functional.layer_norm.

    Args:
        input: The input tensor to normalize.
        normalized_shape: A list or tuple specifying the trailing dimensions to normalize over.
        weight: Optional weight tensor (gamma) for affine transformation.
        bias: Optional bias tensor (beta) for affine transformation.
        eps: Small value added to variance to avoid division by zero.
    """
    if not isinstance(normalized_shape, (list, tuple)):
        raise TypeError("layer_norm(): normalized_shape must be a list or tuple of ints")
    normalized_shape = tuple(normalized_shape)
    if not normalized_shape:
        raise RuntimeError("Expected normalized_shape to contain at least one element")
    if input.dtype.kind != 'f':
        raise NotImplementedError(f'"LayerNormKernelImpl" is not implemented for {input.dtype}')
    for parameter in (weight, bias):
        if parameter is not None and parameter.dtype != input.dtype:
            raise RuntimeError("mixed dtype: input and normalization parameters must have the same dtype")

    if len(normalized_shape) > input.ndim:
        raise RuntimeError(
            f"normalized_shape {normalized_shape} is longer than input shape {input.shape}"
        )
    start_dim = input.ndim - len(normalized_shape)
    for i, dim in enumerate(normalized_shape):
        if input.shape[start_dim + i] != dim:
            raise RuntimeError(
                f"normalized_shape {normalized_shape} does not match input shape "
                f"{input.shape} starting from dimension {start_dim}"
            )

    dims = tuple(range(start_dim, input.ndim))
    mean_val = input.mean(dim=dims, keepdim=True)
    var_val = input.var(dim=dims, unbiased=False, keepdim=True)
    normalized = (input - mean_val) / sqrt(var_val + eps)

    reshape_size = (1,) * start_dim + normalized_shape
    if weight is not None:
        normalized = normalized * weight.reshape(reshape_size)
    if bias is not None:
        normalized = normalized + bias.reshape(reshape_size)
    return normalized

def rms_norm(input: TN, normalized_shape, weight: TN | None = None,
             eps: float | None = None) -> TN:
    """Root Mean Square Layer Normalization (RMSNorm).
    Compatible with torch.nn.functional.rms_norm.
    Normalizes over the last ``len(normalized_shape)`` dimensions by the
    root mean square of ``input**2`` (no mean subtraction), optionally
    applying a per-dimension affine weight.
    Unlike LayerNorm, RMSNorm does **not** subtract the mean and does
    **not** have a bias term.
    Args:
        input: The input tensor to normalize.
        normalized_shape: A list or tuple of ints specifying the trailing
            dimensions to normalize over (same semantics as LayerNorm).
        weight: Optional per-channel affine weight. Default: None.
        eps: Small value added to the mean square. None uses the machine
            epsilon of the input's real dtype, matching PyTorch.
    Returns:
        TN: RMS-normalized tensor with the same shape as input.
    """
    if not isinstance(normalized_shape, (list, tuple)):
        raise TypeError("rms_norm(): normalized_shape must be a list or tuple of ints")
    normalized_shape = tuple(normalized_shape)
    if not normalized_shape:
        raise RuntimeError("Expected normalized_shape to contain at least one element")
    if input.dtype.kind not in ('f', 'c'):
        raise NotImplementedError(f'"rms_norm" is not implemented for {input.dtype}')

    if len(normalized_shape) > input.ndim:
        raise RuntimeError(
            f"normalized_shape {normalized_shape} is longer than input shape {input.shape}"
        )
    start_dim = input.ndim - len(normalized_shape)
    for i, dim in enumerate(normalized_shape):
        if input.shape[start_dim + i] != dim:
            raise RuntimeError(
                f"normalized_shape {normalized_shape} does not match input shape "
                f"{input.shape} starting from dimension {start_dim}"
            )
    dims = tuple(range(start_dim, input.ndim))
    if eps is None:
        arrlib = input._get_array_lib()
        eps = arrlib.finfo(input._array.real.dtype).eps

    # 与 PyTorch 一致，复数同样直接计算 x²，而不是 |x|²。
    ms = (input * input).mean(dim=dims, keepdim=True)
    inv_rms = 1.0 / sqrt(ms + eps)
    normalized = input * inv_rms
    if weight is not None:
        reshape_size = (1,) * start_dim + normalized_shape
        weight_reshaped = weight.to(dtype=input.dtype).reshape(reshape_size)
        normalized = normalized * weight_reshaped
    return normalized

def embedding(
    input: TN,
    weight: TN,
    padding_idx: int | None = None,
    max_norm: float | None = None,
    norm_type: float = 2.0,
    scale_grad_by_freq: bool = False,
    sparse: bool = False,
) -> TN:
    """
    从嵌入矩阵中查找输入索引的嵌入向量（使用自定义梯度跟踪实现）。
    
    参数:
        input (TN): 包含索引的张量，形状为任意维度
        weight (TN): 嵌入矩阵，形状为 (num_embeddings, embedding_dim)
        padding_idx (int, optional): 如果指定，该索引的嵌入向量不参与梯度计算，
                                     且在训练过程中保持不变。默认为None
        max_norm (float, optional): 如果指定，所有嵌入向量的范数超过max_norm时，
                                    将被重归一化到max_norm。默认为None
        norm_type (float, optional): 计算范数时使用的p值，默认为2（L2范数）
        scale_grad_by_freq (bool, optional): 如果为True，梯度将按mini-batch中每个词的频率进行缩放。
                                             默认为False
        sparse (bool, optional): 如果为True，权重的梯度将是稀疏张量。默认为False
    
    返回:
        TN: 输出张量，形状为 (*, embedding_dim)，其中*是输入的形状
    
    注意:
        - 该实现使用自定义的梯度跟踪机制，更便于支持scale_grad_by_freq参数
        - 支持任意维度的输入张量
        - 输入张量的数据类型应为整数类型（通常是long）
        - 如果设置了padding_idx，它必须在[0, num_embeddings-1]范围内
        - 自动支持梯度计算
        - 与PyTorch行为一致：不会自动将padding_idx的输出设为0，需要手动将权重中对应的值设为0
        - 当前版本支持scale_grad_by_freq参数
        - 当前版本不支持sparse参数，sparse=True时明确抛出NotImplementedError
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input to be TN tensor, but received type: {type(input)}")
    if not isinstance(weight, TN):
        raise TypeError(f"Expected weight type to be TN tensor, but received type: {type(weight)}")
    if not _same_device(input, weight):
        raise ValueError("input and weight must have the same device")
    
    # PyTorch embedding 仅接受 int32/int64 索引。
    if input.dtype not in (int32, int64):
        raise RuntimeError(
            f"Expected input tensor to have dtype int32 or int64, but got: {input.dtype}"
        )
    
    # 检查权重矩阵的维度
    if weight.ndim != 2:
        raise ValueError(f"Expected weight to be 2-dimensional, but received: {weight.ndim} dimensions")
    
    if sparse:
        raise NotImplementedError("embedding(): sparse=True is not supported")

    arrlib = input._get_array_lib()
    num_embeddings, embedding_dim = weight.shape
    input_data = input._array
    if input_data.size and bool(arrlib.any((input_data < 0) | (input_data >= num_embeddings))):
        raise IndexError("index out of range in self")
    
    # 处理padding_idx
    if padding_idx is not None:
        if padding_idx is not None and padding_idx >= 0:  # type: ignore
            if padding_idx >= num_embeddings:  # type: ignore
                raise ValueError(f"padding_idx ({padding_idx}) must be within num_embeddings ({num_embeddings})")
        elif padding_idx is not None and padding_idx < 0:  # type: ignore
            padding_idx = num_embeddings + padding_idx
            if padding_idx < 0:  # type: ignore
                raise ValueError(f"padding_idx ({padding_idx}) must be within num_embeddings ({num_embeddings})")
    
    # 与 PyTorch 一致，只原地重归一化输入中出现的唯一索引。
    if max_norm is not None:
        selected_indices = arrlib.unique(input_data)
        if selected_indices.size:
            selected = weight._array[selected_indices]
            norms = arrlib.linalg.norm(selected, ord=norm_type, axis=1, keepdims=True)
            mask = (norms > max_norm).reshape(-1)
            if bool(arrlib.any(mask)):
                rows = selected_indices[mask]
                selected_norms = norms[mask, 0]
                # 仅对超限行除法，零范数行不会产生 0/0 告警。
                weight._array[rows] = (
                    selected[mask] / selected_norms[:, None] * max_norm
                )
    
    # PyTorch不会自动将padding_idx的权重设为0，只是不计算其梯度
    # 因此这里不做额外处理，保持与PyTorch行为一致
    
    # 处理scale_grad_by_freq参数，计算频率信息
    freq = None
    if scale_grad_by_freq:
        # 统计每个索引出现的频率
        input_flat = input.flatten()
        unique_indices, counts = unique(input_flat, return_counts=True)  # type: ignore
        
        # 创建频率数组
        freq = ones(num_embeddings,device=input.device)
        
        # 更新出现过的索引的频率
        for idx, count in zip(unique_indices, counts):
            if idx != padding_idx:  # 不考虑padding_idx
                freq[idx] = count
            
    # 使用 NumPy/CuPy 索引收集可能已原地重归一化的嵌入向量。
    output_data = weight._array[input_data]
    
    # 创建输出张量
    requires_grad = (is_grad_enabled() and weight.requires_grad)
    output = TN(output_data, requires_grad =requires_grad )
    
    # 如果需要跟踪梯度
    if requires_grad or forward_ad_trace_active():
        # 设置fromvars，记录参与计算的变量
        output.fromvars = (weight,)        
        # 设置parms，记录计算所需的参数
        output.parms = ((input, scale_grad_by_freq, freq),)
                
        # 定义反向传播函数
        def _embedding_grad(result_tensor: TN):
            """
            embedding的反向传播函数
            
            参数:
                result_tensor: 结果张量
            
            返回:
                梯度张量
            """
            # 获取相关变量和参数
            weight_var = result_tensor.fromvars[0]
            input_tensor,scale_grad,freq_tensor = result_tensor.parms[0]
            grad_value = result_tensor._grad_value
            
            # 初始化权重梯度
            weight_grad = zeros_like(weight_var)
            
            # 处理scale_grad_by_freq
            if scale_grad:
                # 对梯度进行缩放
                freq_values = freq_tensor[input_tensor]
                # 将频率张量扩展一个维度，以便正确广播到嵌入维度
                freq_values_expanded = freq_values.unsqueeze(-1)
                scaled_grad = grad_value / freq_values_expanded
                # 将缩放后的梯度添加到权重梯度中
                weight_grad = weight_grad.addat(input_tensor, scaled_grad)
            else:
                # 直接将梯度添加到权重梯度中
                weight_grad = weight_grad.addat(input_tensor, grad_value)
            
            # 将padding_idx的梯度设为0（与PyTorch行为一致）
            if padding_idx is not None:
                weight_grad[padding_idx] = 0.0
            
            return (weight_grad,)
        
        # 设置梯度规则，记录反向传播函数
        output._grad_rule = _embedding_grad
        def _embedding_jvp(frame, result_tensor: TN):
            """前向规则：按 input 收集 weight tangent 的行（等价于 weight_t[input]）。
            注意：PyTorch 的前向 AD 对 padding_idx 行并不清零（清零仅发生在反向），
            因此这里保持纯 gather 语义，与 torch.func.jvp 一致。
            """
            weight_var = result_tensor.fromvars[0]
            weight_t = frame.tangent(weight_var)
            if weight_t is None:
                return None
            return weight_t[input]
        # 设置前向规则，记录前向传播函数
        output._jvp_rule = _embedding_jvp
    
    return output

def dropout(input: TN, p: float = 0.5, training: bool = True, inplace: bool = False) -> TN:
    """
    在训练期间，以概率p随机将输入张量的元素置为0，并对剩余元素乘以1/(1-p)进行缩放。
    在评估期间，不执行任何操作。
    
    接口与torch.nn.functional.dropout完全一致
    
    参数:
        input (TN): 输入张量
        p (float): dropout概率，默认为0.5
        training (bool): 是否在训练模式，默认为True
        inplace (bool): 是否原地操作，默认为False
        
    返回:
        TN: 应用dropout后的张量
    """
    # 验证参数；PyTorch 允许 p=1，此时输出和梯度均为零。
    if p < 0 or p > 1:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")

    # 评估模式下，不执行任何操作
    if not training or p == 0:
        return input
    if p == 1:
        if inplace:
            input.zero_()
            return input
        return input * input.dtype.type(0)

    # 训练模式下应用dropout
    # 生成dropout掩码，保留概率为(1-p)
    # 将scale转换为输入张量的数据类型，避免类型提升
    scale = input.dtype.type(1.0 / (1.0 - p))
    # 使用rand生成[0,1)之间均匀分布的随机数，保留小于(1-p)的元素
    mask = (rand(*input.shape, dtype=input.dtype, device=input.device) < (1 - p)) * scale
    
    if inplace:
        # 原地操作
        input.mul_(mask)
    else:
        # 创建新张量
        input = input * mask
        
    return input

def dropout2d(input: TN, p: float = 0.5, training: bool = True, inplace: bool = False) -> TN:
    """
    在训练期间，以概率p随机将输入张量的整个通道置为0，并对剩余通道乘以1/(1-p)进行缩放。
    在评估期间，不执行任何操作。
    
    接口与torch.nn.functional.dropout2d完全一致
    
    参数:
        input (TN): 输入张量，形状为 (N, C, H, W)
        p (float): dropout概率，默认为0.5
        training (bool): 是否在训练模式，默认为True
        inplace (bool): 是否原地操作，默认为False
        
    返回:
        TN: 应用dropout后的张量
    """
    # 验证参数
    if p < 0 or p >= 1:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
    
    # 评估模式下，不执行任何操作
    if not training or p == 0:
        return input
    
    # 验证输入形状是否为4D
    if input.ndim != 4:
        raise ValueError(f"Expected 4D tensor as input, got {input.ndim}D tensor instead")
    
    # 训练模式下应用dropout
    # 生成通道级别的dropout掩码，保留概率为(1-p)
    scale = 1.0 / (1.0 - p)
    
    # 对于2D dropout，掩码的形状为 (N, C, 1, 1)，这样可以对整个通道进行dropout
    mask_shape = (input.shape[0], input.shape[1], 1, 1)
    mask = (rand(*mask_shape, dtype=input.dtype, device=input.device) < (1 - p)) * scale
    
    if inplace:
        # 原地操作
        input.mul_(mask)
    else:
        # 创建新张量
        input = input * mask
    
    return input

def dropout3d(input: TN, p: float = 0.5, training: bool = True, inplace: bool = False) -> TN:
    """
    在训练期间，以概率p随机将输入张量的整个通道置为0，并对剩余通道乘以1/(1-p)进行缩放。
    在评估期间，不执行任何操作。
    
    接口与torch.nn.functional.dropout3d完全一致
    
    参数:
        input (TN): 输入张量，形状为 (N, C, D, H, W)
        p (float): dropout概率，默认为0.5
        training (bool): 是否在训练模式，默认为True
        inplace (bool): 是否原地操作，默认为False
        
    返回:
        TN: 应用dropout后的张量
    """
    # 验证参数
    if p < 0 or p >= 1:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
    
    # 评估模式下，不执行任何操作
    if not training or p == 0:
        return input
    
    # 验证输入形状是否为5D
    if input.ndim != 5:
        raise ValueError(f"Expected 5D tensor as input, got {input.ndim}D tensor instead")
    
    # 训练模式下应用dropout
    # 生成通道级别的dropout掩码，保留概率为(1-p)
    scale = 1.0 / (1.0 - p)
    
    # 对于3D dropout，掩码的形状为 (N, C, 1, 1, 1)，这样可以对整个通道进行dropout
    mask_shape = (input.shape[0], input.shape[1], 1, 1, 1)
    mask = (rand(*mask_shape, dtype=input.dtype, device=input.device) < (1 - p)) * scale
    
    if inplace:
        # 原地操作
        input.mul_(mask)
    else:
        # 创建新张量
        input = input * mask
    
    return input

# ==================== Adaptive Pooling Functions ====================
def _prepare_adaptive_pool(input, output_size, spatial_dims):
    """校验并规范化目标尺寸；2D/3D 的 None 继承输入维，无 batch 输入临时补齐。"""
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    expected_dims = (spatial_dims + 1, spatial_dims + 2)
    if input.ndim not in expected_dims:
        raise ValueError(
            f"Expected {expected_dims[0]}D or {expected_dims[1]}D input, "
            f"but got {input.ndim}D tensor"
        )
    unbatched = input.ndim == spatial_dims + 1
    if unbatched:
        input = input.unsqueeze(0)
    if isinstance(output_size, int):
        output_size = (output_size,) * spatial_dims
    elif isinstance(output_size, (tuple, list)) and len(output_size) == spatial_dims:
        output_size = tuple(output_size)
    else:
        raise ValueError(
            f"output_size must be an int or a tuple of length {spatial_dims}, "
            f"got {output_size}"
        )
    normalized_size = []
    for size, input_size in zip(output_size, input.shape[2:]):
        if size is None and spatial_dims > 1:
            size = input_size
        if not isinstance(size, int):
            raise TypeError("output_size elements must be integers" +
                            (" or None" if spatial_dims > 1 else ""))
        if size < 0:
            raise RuntimeError("output_size must be non-negative")
        normalized_size.append(size)
    return input, tuple(normalized_size), unbatched

def _finish_adaptive_pool(output, unbatched, indices=None):
    """恢复无 batch 输出形状，并按需同时返回索引。"""
    if indices is not None:
        if unbatched:
            return output.squeeze(0), indices.squeeze(0)
        return output, indices
    return output.squeeze(0) if unbatched else output

def _empty_adaptive_pool(input, output_size, return_indices=False):
    """构造零长度空间输出的值和可选 int64 索引。"""
    output_shape = (input.shape[0], input.shape[1], *output_size)
    output = zeros(output_shape, dtype=input.dtype, device=input.device)
    indices = zeros(output_shape, dtype='int64', device=input.device) if return_indices else None
    return output, indices

def adaptive_avg_pool1d(input: TN, output_size: int) -> TN:
    """将无 batch 或带 batch 的输入自适应平均池化到指定长度。
    参数:
        input (TN): 形状为 ``(C, L_in)`` 或 ``(N, C, L_in)``。
        output_size (int 或长度为 1 的 list/tuple): 非负目标长度 ``L_out``。
    返回:
        TN: 无 batch 时形状为 ``(C, L_out)``，带 batch 时为 ``(N, C, L_out)``。
    计算方式:
        对每个输出位置 ``i``，按 ``start = floor(i * L_in / L_out)``、
        ``end = ceil((i + 1) * L_in / L_out)`` 精确确定半开区间
        ``[start, end)``，并对区间内元素取平均。
    注意:
        允许 ``L_out = 0``，此时返回相应空张量；其 backward 与 PyTorch 一样会报错。
    """
    input, output_size, unbatched = _prepare_adaptive_pool(input, output_size, 1)
    L_out = output_size[0]
    if L_out == 0:
        output, _ = _empty_adaptive_pool(input, output_size)
        return _finish_adaptive_pool(output, unbatched)
    N, C, L_in = input.shape
    if L_in == L_out:
        return _finish_adaptive_pool(input.clone(), unbatched)
    
    output = zeros((N, C, L_out), dtype=input.dtype, device=input.device)
    
    for i in range(L_out):
        # 整数运算实现 floor(i * L_in / L_out) 与 ceil((i + 1) * L_in / L_out)。
        start = i * L_in // L_out
        end = ((i + 1) * L_in + L_out - 1) // L_out
        
        end = end if end < L_in else L_in
        
        if end > start:
            region = input[:, :, start:end]
            output[:, :, i] = region.mean(dim=2)
        else:
            output[:, :, i] = input[:, :, start]
    
    return _finish_adaptive_pool(output, unbatched)

def adaptive_avg_pool2d(input: TN, output_size: tuple[int | None, ...] | int) -> TN:
    """将无 batch 或带 batch 的输入自适应平均池化到指定空间尺寸。
    参数:
        input (TN): 形状为 ``(C, H_in, W_in)`` 或 ``(N, C, H_in, W_in)``。
        output_size (int 或长度为 2 的 list/tuple): 目标 ``(H_out, W_out)``；
            int 会广播到两个空间维。元素为非负 int 或 None，None 继承对应输入维。
    返回:
        TN: 无 batch 时形状为 ``(C, H_out, W_out)``，带 batch 时为
        ``(N, C, H_out, W_out)``。
    计算方式:
        每个空间维独立按 ``start = floor(i * L_in / L_out)``、
        ``end = ceil((i + 1) * L_in / L_out)`` 精确确定半开区间
        ``[start, end)``，再对二维窗口内元素取平均。
    注意:
        允许任一目标空间维为 0，此时返回相应空张量；其 backward 与 PyTorch 一样会报错。
    """
    input, output_size, unbatched = _prepare_adaptive_pool(input, output_size, 2)
    H_out, W_out = output_size
    if 0 in output_size:
        output, _ = _empty_adaptive_pool(input, output_size)
        return _finish_adaptive_pool(output, unbatched)
    N, C, H_in, W_in = input.shape
    if H_in == H_out and W_in == W_out:
        return _finish_adaptive_pool(input.clone(), unbatched)
    
    output = zeros((N, C, H_out, W_out), dtype=input.dtype, device=input.device)
    
    # 各空间维均用整数 floor/ceil 计算精确输入边界。
    for i in range(H_out):
        start_h = i * H_in // H_out
        end_h = ((i + 1) * H_in + H_out - 1) // H_out
        end_h = end_h if end_h < H_in else H_in
        
        if end_h > start_h:
            row_region = input[:, :, start_h:end_h, :]
            
            for j in range(W_out):
                start_w = j * W_in // W_out
                end_w = ((j + 1) * W_in + W_out - 1) // W_out
                end_w = end_w if end_w < W_in else W_in
                
                if end_w > start_w:
                    cell_region = row_region[:, :, :, start_w:end_w]
                    output[:, :, i, j] = cell_region.mean(dim=(2, 3))
                else:
                    output[:, :, i, j] = row_region[:, :, :, start_w].mean(dim=2)
        else:
            row_slice = input[:, :, start_h, :]
            
            for j in range(W_out):
                start_w = j * W_in // W_out
                end_w = ((j + 1) * W_in + W_out - 1) // W_out
                end_w = end_w if end_w < W_in else W_in
                
                if end_w > start_w:
                    output[:, :, i, j] = row_slice[:, :, start_w:end_w].mean(dim=2)
                else:
                    output[:, :, i, j] = row_slice[:, :, start_w]
    
    return _finish_adaptive_pool(output, unbatched)

def adaptive_avg_pool3d(input: TN, output_size: tuple[int | None, ...] | int) -> TN:
    """将无 batch 或带 batch 的输入自适应平均池化到指定空间尺寸。
    参数:
        input (TN): 形状为 ``(C, D_in, H_in, W_in)`` 或
            ``(N, C, D_in, H_in, W_in)``。
        output_size (int 或长度为 3 的 list/tuple): 目标
            ``(D_out, H_out, W_out)``；int 会广播到三个空间维。元素为非负 int
            或 None，None 继承对应输入维。
    返回:
        TN: 无 batch 时形状为 ``(C, D_out, H_out, W_out)``，带 batch 时为
        ``(N, C, D_out, H_out, W_out)``。
    计算方式:
        每个空间维独立按 ``start = floor(i * L_in / L_out)``、
        ``end = ceil((i + 1) * L_in / L_out)`` 精确确定半开区间
        ``[start, end)``，再对三维窗口内元素取平均。
    注意:
        允许任一目标空间维为 0，此时返回相应空张量；其 backward 与 PyTorch 一样会报错。
    """
    input, output_size, unbatched = _prepare_adaptive_pool(input, output_size, 3)
    D_out, H_out, W_out = output_size
    if 0 in output_size:
        output, _ = _empty_adaptive_pool(input, output_size)
        return _finish_adaptive_pool(output, unbatched)
    N, C, D_in, H_in, W_in = input.shape
    if D_in == D_out and H_in == H_out and W_in == W_out:
        return _finish_adaptive_pool(input.clone(), unbatched)
    
    output = zeros((N, C, D_out, H_out, W_out), dtype=input.dtype, device=input.device)
    
    # 各空间维均用整数 floor/ceil 计算精确输入边界。
    for d in range(D_out):
        start_d = d * D_in // D_out
        end_d = ((d + 1) * D_in + D_out - 1) // D_out
        end_d = end_d if end_d < D_in else D_in
        
        if end_d > start_d:
            depth_region = input[:, :, start_d:end_d, :, :]
            
            for i in range(H_out):
                start_h = i * H_in // H_out
                end_h = ((i + 1) * H_in + H_out - 1) // H_out
                end_h = end_h if end_h < H_in else H_in
                
                for j in range(W_out):
                    start_w = j * W_in // W_out
                    end_w = ((j + 1) * W_in + W_out - 1) // W_out
                    end_w = end_w if end_w < W_in else W_in
                    
                    if end_h > start_h and end_w > start_w:
                        cell_region = depth_region[:, :, :, start_h:end_h, start_w:end_w]
                        output[:, :, d, i, j] = cell_region.mean(dim=(2, 3, 4))
                    elif end_h > start_h:
                        cell_region = depth_region[:, :, :, start_h:end_h, start_w]
                        output[:, :, d, i, j] = cell_region.mean(dim=(2, 3))
                    elif end_w > start_w:
                        cell_region = depth_region[:, :, :, start_h, start_w:end_w]
                        output[:, :, d, i, j] = cell_region.mean(dim=(2, 3))
                    else:
                        output[:, :, d, i, j] = depth_region[:, :, :, start_h, start_w].mean(dim=2)
        else:
            depth_slice = input[:, :, start_d, :, :]
            
            for i in range(H_out):
                start_h = i * H_in // H_out
                end_h = ((i + 1) * H_in + H_out - 1) // H_out
                end_h = end_h if end_h < H_in else H_in
                
                for j in range(W_out):
                    start_w = j * W_in // W_out
                    end_w = ((j + 1) * W_in + W_out - 1) // W_out
                    end_w = end_w if end_w < W_in else W_in
                    
                    if end_h > start_h and end_w > start_w:
                        cell_region = depth_slice[:, :, start_h:end_h, start_w:end_w]
                        output[:, :, d, i, j] = cell_region.mean(dim=(2, 3))
                    elif end_h > start_h:
                        output[:, :, d, i, j] = depth_slice[:, :, start_h:end_h, start_w].mean(dim=2)
                    elif end_w > start_w:
                        output[:, :, d, i, j] = depth_slice[:, :, start_h, start_w:end_w].mean(dim=2)
                    else:
                        output[:, :, d, i, j] = depth_slice[:, :, start_h, start_w]
    
    return _finish_adaptive_pool(output, unbatched)

def adaptive_max_pool1d(input: TN, output_size: int, return_indices: bool = False) -> TN | tuple[TN, TN]:
    """将无 batch 或带 batch 的输入自适应最大池化到指定长度。
    参数:
        input (TN): 形状为 ``(C, L_in)`` 或 ``(N, C, L_in)``。
        output_size (int 或长度为 1 的 list/tuple): 非负目标长度 ``L_out``。
        return_indices (bool, 可选): 是否同时返回最大值索引，默认为 False。
    返回:
        TN 或 tuple(TN, TN): 无 batch 时输出形状为 ``(C, L_out)``，带 batch 时为
        ``(N, C, L_out)``；return_indices=True 时返回 ``(output, indices)``。
        indices 与 output 同形，是每个 ``(N, C)`` 样本在 ``L_in`` 上的展平索引，
        不含 batch 或 channel 偏移。
    计算方式:
        对每个输出位置 ``i``，按 ``start = floor(i * L_in / L_out)``、
        ``end = ceil((i + 1) * L_in / L_out)`` 精确确定半开区间
        ``[start, end)``，并取区间内最大值。
    注意:
        允许 ``L_out = 0``，此时返回相应空张量及可选空索引；其 backward 与
        PyTorch 一样会报错。
    """
    input, output_size, unbatched = _prepare_adaptive_pool(input, output_size, 1)
    L_out = output_size[0]
    if L_out == 0:
        output, indices = _empty_adaptive_pool(input, output_size, return_indices)
        return _finish_adaptive_pool(output, unbatched, indices)
    N, C, L_in = input.shape
    if L_in == L_out:
        indices = None
        if return_indices:
            indices = arange(L_in, dtype='int64', device=input.device).reshape(1, 1, L_in).broadcast_to((N, C, L_in))
        return _finish_adaptive_pool(input.clone(), unbatched, indices)
    
    output = zeros((N, C, L_out), dtype=input.dtype, device=input.device)
    if return_indices:
        indices = zeros((N, C, L_out), dtype='int64', device=input.device)
    
    for i in range(L_out):
        # 整数运算实现 floor(i * L_in / L_out) 与 ceil((i + 1) * L_in / L_out)。
        start = i * L_in // L_out
        end = ((i + 1) * L_in + L_out - 1) // L_out
        end = end if end < L_in else L_in
        
        if end > start:
            region = input[:, :, start:end]
            max_result = region.max(dim=2)
            output[:, :, i] = max_result.values
            if return_indices:
                # 加上 start，将核内 argmax 还原为原输入位置。
                max_idx = region.argmax(dim=2)
                indices[:, :, i] = max_idx + start
        else:
            output[:, :, i] = input[:, :, start]
            if return_indices:
                indices[:, :, i] = start
    
    return _finish_adaptive_pool(
        output, unbatched, indices if return_indices else None
    )

def adaptive_max_pool2d(input: TN, output_size: tuple[int | None, ...] | int, return_indices: bool = False) -> TN | tuple[TN, TN]:
    """将无 batch 或带 batch 的输入自适应最大池化到指定空间尺寸。
    参数:
        input (TN): 形状为 ``(C, H_in, W_in)`` 或 ``(N, C, H_in, W_in)``。
        output_size (int 或长度为 2 的 list/tuple): 目标 ``(H_out, W_out)``；
            int 会广播到两个空间维。元素为非负 int 或 None，None 继承对应输入维。
        return_indices (bool, 可选): 是否同时返回最大值索引，默认为 False。
    返回:
        TN 或 tuple(TN, TN): 无 batch 时输出形状为 ``(C, H_out, W_out)``，带 batch
        时为 ``(N, C, H_out, W_out)``；return_indices=True 时返回
        ``(output, indices)``。indices 与 output 同形，是每个 ``(N, C)`` 样本在
        ``H_in * W_in`` 上的空间展平索引，不含 batch 或 channel 偏移。
    计算方式:
        每个空间维独立按 ``start = floor(i * L_in / L_out)``、
        ``end = ceil((i + 1) * L_in / L_out)`` 精确确定半开区间
        ``[start, end)``，再取二维窗口内最大值。
    注意:
        允许任一目标空间维为 0，此时返回相应空张量及可选空索引；其 backward
        与 PyTorch 一样会报错。
    """
    input, output_size, unbatched = _prepare_adaptive_pool(input, output_size, 2)
    H_out, W_out = output_size
    if 0 in output_size:
        output, indices = _empty_adaptive_pool(input, output_size, return_indices)
        return _finish_adaptive_pool(output, unbatched, indices)
    N, C, H_in, W_in = input.shape
    if H_in == H_out and W_in == W_out:
        indices = None
        if return_indices:
            indices = arange(H_in * W_in, dtype='int64', device=input.device).reshape(1, 1, H_in, W_in).broadcast_to((N, C, H_in, W_in))
        return _finish_adaptive_pool(input.clone(), unbatched, indices)
    
    output = zeros((N, C, H_out, W_out), dtype=input.dtype, device=input.device)
    if return_indices:
        indices = zeros((N, C, H_out, W_out), dtype='int64', device=input.device)
    
    # 各空间维均用整数 floor/ceil 计算精确输入边界。
    for i in range(H_out):
        start_h = i * H_in // H_out
        end_h = ((i + 1) * H_in + H_out - 1) // H_out
        end_h = end_h if end_h < H_in else H_in
        
        if end_h > start_h:
            row_region = input[:, :, start_h:end_h, :]
            
            for j in range(W_out):
                start_w = j * W_in // W_out
                end_w = ((j + 1) * W_in + W_out - 1) // W_out
                end_w = end_w if end_w < W_in else W_in
                
                if end_w > start_w:
                    cell_region = row_region[:, :, :, start_w:end_w]
                    cell_reshaped = cell_region.reshape(N, C, -1)
                    max_result = cell_reshaped.max(dim=2)
                    output[:, :, i, j] = max_result.values
                    if return_indices:
                        max_idx = cell_reshaped.argmax(dim=2)
                        max_idx_data = max_idx._array
                        # 将窗口内 argmax 还原为 (h, w)，再按 W_in 展平，不含 N/C 偏移。
                        idx_h_data = max_idx_data // (end_w - start_w) + start_h
                        idx_w_data = max_idx_data % (end_w - start_w) + start_w
                        indices[:, :, i, j] = idx_h_data * W_in + idx_w_data
                else:
                    col_region = row_region[:, :, :, start_w]
                    max_result = col_region.max(dim=2)
                    output[:, :, i, j] = max_result.values
                    if return_indices:
                        max_idx = col_region.argmax(dim=2)
                        indices[:, :, i, j] = (max_idx._array + start_h) * W_in + start_w
        else:
            row_slice = input[:, :, start_h, :]
            
            for j in range(W_out):
                start_w = j * W_in // W_out
                end_w = ((j + 1) * W_in + W_out - 1) // W_out
                end_w = end_w if end_w < W_in else W_in
                
                if end_w > start_w:
                    cell_region = row_slice[:, :, start_w:end_w]
                    max_result = cell_region.max(dim=2)
                    output[:, :, i, j] = max_result.values
                    if return_indices:
                        max_idx = cell_region.argmax(dim=2)
                        indices[:, :, i, j] = start_h * W_in + max_idx._array + start_w
                else:
                    output[:, :, i, j] = row_slice[:, :, start_w]
                    if return_indices:
                        indices[:, :, i, j] = start_h * W_in + start_w
    
    return _finish_adaptive_pool(
        output, unbatched, indices if return_indices else None
    )

def adaptive_max_pool3d(input: TN, output_size: tuple[int | None, ...] | int, return_indices: bool = False) -> TN | tuple[TN, TN]:
    """将无 batch 或带 batch 的输入自适应最大池化到指定空间尺寸。
    参数:
        input (TN): 形状为 ``(C, D_in, H_in, W_in)`` 或
            ``(N, C, D_in, H_in, W_in)``。
        output_size (int 或长度为 3 的 list/tuple): 目标
            ``(D_out, H_out, W_out)``；int 会广播到三个空间维。元素为非负 int
            或 None，None 继承对应输入维。
        return_indices (bool, 可选): 是否同时返回最大值索引，默认为 False。
    返回:
        TN 或 tuple(TN, TN): 无 batch 时输出形状为 ``(C, D_out, H_out, W_out)``，
        带 batch 时为 ``(N, C, D_out, H_out, W_out)``；return_indices=True 时返回
        ``(output, indices)``。indices 与 output 同形，是每个 ``(N, C)`` 样本在
        ``D_in * H_in * W_in`` 上的空间展平索引，不含 batch 或 channel 偏移。
    计算方式:
        每个空间维独立按 ``start = floor(i * L_in / L_out)``、
        ``end = ceil((i + 1) * L_in / L_out)`` 精确确定半开区间
        ``[start, end)``，再取三维窗口内最大值。
    注意:
        允许任一目标空间维为 0，此时返回相应空张量及可选空索引；其 backward
        与 PyTorch 一样会报错。
    """
    input, output_size, unbatched = _prepare_adaptive_pool(input, output_size, 3)
    D_out, H_out, W_out = output_size
    if 0 in output_size:
        output, indices = _empty_adaptive_pool(input, output_size, return_indices)
        return _finish_adaptive_pool(output, unbatched, indices)
    N, C, D_in, H_in, W_in = input.shape
    if D_in == D_out and H_in == H_out and W_in == W_out:
        indices = None
        if return_indices:
            indices = arange(D_in * H_in * W_in, dtype='int64', device=input.device).reshape(1, 1, D_in, H_in, W_in).broadcast_to((N, C, D_in, H_in, W_in))
        return _finish_adaptive_pool(input.clone(), unbatched, indices)
    
    output = zeros((N, C, D_out, H_out, W_out), dtype=input.dtype, device=input.device)
    if return_indices:
        indices = zeros((N, C, D_out, H_out, W_out), dtype='int64', device=input.device)
    
    # 各空间维均用整数 floor/ceil 计算精确输入边界。
    for d in range(D_out):
        start_d = d * D_in // D_out
        end_d = ((d + 1) * D_in + D_out - 1) // D_out
        end_d = end_d if end_d < D_in else D_in
        
        if end_d > start_d:
            depth_region = input[:, :, start_d:end_d, :, :]
            
            for i in range(H_out):
                start_h = i * H_in // H_out
                end_h = ((i + 1) * H_in + H_out - 1) // H_out
                end_h = end_h if end_h < H_in else H_in
                
                for j in range(W_out):
                    start_w = j * W_in // W_out
                    end_w = ((j + 1) * W_in + W_out - 1) // W_out
                    end_w = end_w if end_w < W_in else W_in
                    
                    if end_h > start_h and end_w > start_w:
                        cell_region = depth_region[:, :, :, start_h:end_h, start_w:end_w]
                        cell_reshaped = cell_region.reshape(N, C, -1)
                        max_result = cell_reshaped.max(dim=2)
                        output[:, :, d, i, j] = max_result.values
                        if return_indices:
                            max_idx = cell_reshaped.argmax(dim=2)
                            d_size = end_d - start_d
                            h_size = end_h - start_h
                            w_size = end_w - start_w
                            max_idx_data = max_idx._array
                            # 将窗口内 argmax 还原为 (d, h, w)，再按 H_in * W_in、W_in 展平。
                            idx_d_data = max_idx_data // (h_size * w_size) + start_d
                            rem_data = max_idx_data % (h_size * w_size)
                            idx_h_data = rem_data // w_size + start_h
                            idx_w_data = rem_data % w_size + start_w
                            indices[:, :, d, i, j] = idx_d_data * H_in * W_in + idx_h_data * W_in + idx_w_data
                    elif end_h > start_h:
                        cell_region = depth_region[:, :, :, start_h:end_h, start_w]
                        cell_reshaped = cell_region.reshape(N, C, -1)
                        max_result = cell_reshaped.max(dim=2)
                        output[:, :, d, i, j] = max_result.values
                        if return_indices:
                            max_idx = cell_reshaped.argmax(dim=2)
                            d_size = end_d - start_d
                            max_idx_data = max_idx._array
                            idx_d_data = max_idx_data // d_size + start_d
                            idx_h_data = max_idx_data % d_size + start_h
                            indices[:, :, d, i, j] = idx_d_data * H_in * W_in + idx_h_data * W_in + start_w
                    elif end_w > start_w:
                        cell_region = depth_region[:, :, :, start_h, start_w:end_w]
                        cell_reshaped = cell_region.reshape(N, C, -1)
                        max_result = cell_reshaped.max(dim=2)
                        output[:, :, d, i, j] = max_result.values
                        if return_indices:
                            max_idx = cell_reshaped.argmax(dim=2)
                            d_size = end_d - start_d
                            max_idx_data = max_idx._array
                            idx_d_data = max_idx_data // d_size + start_d
                            idx_w_data = max_idx_data % d_size + start_w
                            indices[:, :, d, i, j] = idx_d_data * H_in * W_in + start_h * W_in + idx_w_data
                    else:
                        cell_region = depth_region[:, :, :, start_h, start_w]
                        max_result = cell_region.max(dim=2)
                        output[:, :, d, i, j] = max_result.values
                        if return_indices:
                            max_idx = cell_region.argmax(dim=2)
                            indices[:, :, d, i, j] = (max_idx._array + start_d) * H_in * W_in + start_h * W_in + start_w
        else:
            depth_slice = input[:, :, start_d, :, :]
            
            for i in range(H_out):
                start_h = i * H_in // H_out
                end_h = ((i + 1) * H_in + H_out - 1) // H_out
                end_h = end_h if end_h < H_in else H_in
                
                for j in range(W_out):
                    start_w = j * W_in // W_out
                    end_w = ((j + 1) * W_in + W_out - 1) // W_out
                    end_w = end_w if end_w < W_in else W_in
                    
                    if end_h > start_h and end_w > start_w:
                        cell_region = depth_slice[:, :, start_h:end_h, start_w:end_w]
                        cell_reshaped = cell_region.reshape(N, C, -1)
                        max_result = cell_reshaped.max(dim=2)
                        output[:, :, d, i, j] = max_result.values
                        if return_indices:
                            max_idx = cell_reshaped.argmax(dim=2)
                            h_size = end_h - start_h
                            max_idx_data = max_idx._array
                            idx_h_data = max_idx_data // h_size + start_h
                            idx_w_data = max_idx_data % h_size + start_w
                            indices[:, :, d, i, j] = start_d * H_in * W_in + idx_h_data * W_in + idx_w_data
                    elif end_h > start_h:
                        cell_region = depth_slice[:, :, start_h:end_h, start_w]
                        max_result = cell_region.max(dim=2)
                        output[:, :, d, i, j] = max_result.values
                        if return_indices:
                            max_idx = cell_region.argmax(dim=2)
                            indices[:, :, d, i, j] = start_d * H_in * W_in + (max_idx._array + start_h) * W_in + start_w
                    elif end_w > start_w:
                        cell_region = depth_slice[:, :, start_h, start_w:end_w]
                        max_result = cell_region.max(dim=2)
                        output[:, :, d, i, j] = max_result.values
                        if return_indices:
                            max_idx = cell_region.argmax(dim=2)
                            indices[:, :, d, i, j] = start_d * H_in * W_in + start_h * W_in + max_idx._array + start_w
                    else:
                        output[:, :, d, i, j] = depth_slice[:, :, start_h, start_w]
                        if return_indices:
                            indices[:, :, d, i, j] = start_d * H_in * W_in + start_h * W_in + start_w
    
    return _finish_adaptive_pool(
        output, unbatched, indices if return_indices else None
    )

