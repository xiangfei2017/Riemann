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


# softmax函数定义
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

# 修改gelu函数实现，使用PyTorch兼容的精确版本
def gelu(x: TN) -> TN:
    """
    GELU (Gaussian Error Linear Unit) 激活函数
    
    数学公式:
        GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    
    基于 Hendrycks & Gimpel 2016 的精确实现，与 PyTorch 完全一致。
    
    注意:
        - 复数输入按 tanh 解析式自然延拓（全纯函数），数学上自洽；
          PyTorch 的 gelu 不支持复数，这里保留复数计算能力。
    
    参数:
        x (TN): 输入张量，形状任意
        
    返回:
        TN: GELU 激活后的张量
        
    示例:
        >>> x = tensor([-1.0, 0.0, 1.0])
        >>> gelu(x)
        tensor([-0.1587, 0.0000, 0.8413])
    """
    if not isinstance(x, TN): 
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(x)}")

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

def _gelu_grad(result_tensor: TN):
    """GELU导数：复用前向的 tanh 项与截断后的 x，d = 0.5(1+t) + 0.5x(1−t²)c(1+3·0.044715x²)。"""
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

# 在non-reduction模式下保留所有样本位置，只是将被忽略样本的损失值设为0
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
# endof nll_loss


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

# 辅助函数：处理旧版参数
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

# 新增损失函数实现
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

# 修改smooth_l1_loss函数，使用正确的方式创建beta常量张量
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
    r"""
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
    r"""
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
    r"""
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

def _get_slide_win_count_and_size(input_size, kernel_size, dilation, padding, stride, ceil_mode):
    '''
    计算单个维度滑动窗口的数量和有效大小
    '''
    # 计算有效kernel大小 - 与im2col一致
    effective_K = dilation * (kernel_size - 1) + 1
    
    # 计算输出维度 - 与im2col逻辑一致
    numerator = input_size + 2 * padding - effective_K
    
    if not ceil_mode:
        # ceil_mode=False时的正确公式
        L_out = (numerator + stride) // stride if numerator >= 0 else 1
    else:
        # ceil_mode=True时的计算 - 与im2col一致
        # 先用地板除法计算基础输出尺寸
        L_out = (numerator + stride - 1) // stride if numerator >= 0 else 1
        
        # 检查是否需要再增加一个窗口
        # 如果再移动一个步长后仍包含原始图像元素，则增加输出尺寸
        next_l_start = L_out * stride
        next_orig_l_start = next_l_start - padding
        next_orig_l_end = next_l_start + effective_K - padding
        next_contains_orig = next_orig_l_start < input_size and next_orig_l_end > 0
        
        # 如果下一个窗口包含原始元素，则增加输出尺寸
        if next_contains_orig:
            L_out += 1
    
    # 确保输出尺寸至少为1
    L_out = L_out if L_out > 1 else 1
    return L_out, effective_K

def unfold(input: TN, kernel_size, dilation=1, padding=0, stride=1) -> TN:
    r"""从批处理输入张量中提取滑动局部块。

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
    r"""将输入张量从(N, C, H, W)转换为(N, C, kernel_size[0], kernel_size[1], H_out, W_out)的格式。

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
     
    # 计算输出维度 - 与PyTorch实际行为一致
    N, C, H_in, W_in = input.shape
    kernel_size = _pair(kernel_size)
    padding = _pair(padding)
    stride = _pair(stride) if stride is not None else kernel_size
    dilation = _pair(dilation)
    # 检查膨胀率是否大于0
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
        
    # 检查padding是否超过有效kernel大小的一半（与PyTorch行为一致）
    if check_pad:
        max_pad_h = effective_kh // 2
        max_pad_w = effective_kw // 2
        
        if ph > max_pad_h:
            raise RuntimeError(f"pad should be at most half of effective kernel size, but got pad={ph}, kernel_size={kh} and dilation={dh}")
        if pw > max_pad_w:
            raise RuntimeError(f"pad should be at most half of effective kernel size, but got pad={pw}, kernel_size={kw} and dilation={dw}")
    
    # 创建展开张量
    # 首先，根据需要对输入进行填充
    if padding != (0, 0) or ceil_mode:
        # 计算基础填充后的形状（仅包括显式padding）
        base_padded_height = H_in + 2 * ph
        base_padded_width = W_in + 2 * pw
        
        # 当ceil_mode=True时，计算需要的最小填充大小
        if ceil_mode:
            min_padded_height = (H_out - 1) * sh + effective_kh
            min_padded_width = (W_out - 1) * sw + effective_kw
        else:
            min_padded_height = base_padded_height
            min_padded_width = base_padded_width
        
        # 计算需要额外添加的填充（只在底部和右侧）
        # 显式padding已经包含了顶部和左侧的填充
        extra_pad_bottom = builtins.max(0, min_padded_height - base_padded_height)
        extra_pad_right = builtins.max(0, min_padded_width - base_padded_width)
        
        # 计算最终填充后的形状
        final_padded_height = base_padded_height + extra_pad_bottom
        final_padded_width = base_padded_width + extra_pad_right
        
        # 创建最终填充后的张量
        padded_shape = (N, C, final_padded_height, final_padded_width)
        padded_input = full(padded_shape, fill_value=padvalue, dtype=input.dtype, device=input.device)
        
        # 将原始数据复制到填充后的张量中（考虑显式padding和额外填充）
        data_index = (slice(None), slice(None), slice(ph, ph + H_in), slice(pw, pw + W_in))
        padded_input.setat_(data_index, input)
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
    
    return unfolded_blocks, H_out, W_out

def fold(input: TN, output_size, kernel_size, dilation=1, padding=0, stride=1) -> TN:
    r"""将展开的张量折叠回原始形状。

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
    r"""将输入张量从(N, C, D_in, H_in, W_in)转换为(N, C, kd, kh, kw, D_out, H_out, W_out)的格式。

    .. warning::
        目前仅支持5D输入张量（批处理3D数据类张量）。

    参数:
        input (TN): 输入张量，形状为 (N, C, D_in, H_in, W_in)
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
     
    # 计算输出维度 - 与PyTorch实际行为一致
    N, C, D_in, H_in, W_in = input.shape
    kernel_size = _triple(kernel_size)
    padding = _triple(padding)
    stride = _triple(stride) if stride is not None else kernel_size
    dilation = _triple(dilation)
    
    # 检查膨胀率是否大于0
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
        
    # 检查padding是否超过有效kernel大小的一半（与PyTorch行为一致）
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
    
    # 创建展开张量
    # 首先，根据需要对输入进行填充
    if padding != (0, 0, 0) or ceil_mode:
        # 计算基础填充后的形状（仅包括显式padding）
        base_padded_depth = D_in + 2 * pd
        base_padded_height = H_in + 2 * ph
        base_padded_width = W_in + 2 * pw
        
        # 当ceil_mode=True时，计算需要的最小填充大小
        if ceil_mode:
            min_padded_depth = (D_out - 1) * sd + effective_kd
            min_padded_height = (H_out - 1) * sh + effective_kh
            min_padded_width = (W_out - 1) * sw + effective_kw
        else:
            min_padded_depth = base_padded_depth
            min_padded_height = base_padded_height
            min_padded_width = base_padded_width
        
        # 计算需要额外添加的填充（只在底部、右侧和后侧）
        # 显式padding已经包含了顶部、左侧和前侧的填充
        extra_pad_back = builtins.max(0, min_padded_depth - base_padded_depth)
        extra_pad_bottom = builtins.max(0, min_padded_height - base_padded_height)
        extra_pad_right = builtins.max(0, min_padded_width - base_padded_width)
        
        # 计算最终填充后的形状
        final_padded_depth = base_padded_depth + extra_pad_back
        final_padded_height = base_padded_height + extra_pad_bottom
        final_padded_width = base_padded_width + extra_pad_right
        
        # 创建最终填充后的张量
        padded_shape = (N, C, final_padded_depth, final_padded_height, final_padded_width)
        padded_input = full(padded_shape, fill_value=padvalue, dtype=input.dtype,device=input.device)
        
        # 将原始数据复制到填充后的张量中（考虑显式padding和额外填充）
        data_index = (slice(None), slice(None), 
                      slice(pd, pd + D_in), 
                      slice(ph, ph + H_in), 
                      slice(pw, pw + W_in))
        padded_input.setat_(data_index, input)
    else:
        padded_input = input
        
    # 完全向量化版本：展开输入，避免三重循环
    arrlib = input._get_array_lib()
    with device_context(input):
        d_starts = arrlib.arange(D_out) * stride[0]
        h_starts = arrlib.arange(H_out) * stride[1]
        w_starts = arrlib.arange(W_out) * stride[2]
        d_k_range = arrlib.arange(kernel_size[0]) * dilation[0]
        h_k_range = arrlib.arange(kernel_size[1]) * dilation[1]
        w_k_range = arrlib.arange(kernel_size[2]) * dilation[2]
        
        kd, kh, kw = kernel_size
        
        # 生成所有内核位置的坐标偏移 (kd, kh, kw)
        kd_indices, kh_indices, kw_indices = arrlib.meshgrid(d_k_range, h_k_range, w_k_range, indexing='ij')
        
        # 生成所有输出位置的坐标网格 (D_out, H_out, W_out)
        d_indices, h_indices, w_indices = arrlib.meshgrid(d_starts, h_starts, w_starts, indexing='ij')
        
        # 计算所有需要提取的深度、高度和宽度索引，形状为 (kd, kh, kw, D_out, H_out, W_out)
        all_d_indices = d_indices[arrlib.newaxis, arrlib.newaxis, arrlib.newaxis, :, :, :] + kd_indices[:, :, :, arrlib.newaxis, arrlib.newaxis, arrlib.newaxis]
        all_h_indices = h_indices[arrlib.newaxis, arrlib.newaxis, arrlib.newaxis, :, :, :] + kh_indices[:, :, :, arrlib.newaxis, arrlib.newaxis, arrlib.newaxis]
        all_w_indices = w_indices[arrlib.newaxis, arrlib.newaxis, arrlib.newaxis, :, :, :] + kw_indices[:, :, :, arrlib.newaxis, arrlib.newaxis, arrlib.newaxis]
    
    # 一次性提取所有展开块，避免三重循环，直接得到形状 (N, C, kd, kh, kw, D_out, H_out, W_out)
    unfolded_blocks = padded_input[:, :, all_d_indices, all_h_indices, all_w_indices]
    
    return unfolded_blocks, D_out, H_out, W_out

def conv1d(input: TN, weight: TN, bias: TN | None = None, stride=1, padding=0, dilation=1, groups=1) -> TN:
    r"""对输入张量应用1D卷积。

    参数:
        input (TN): 输入张量，形状为 (N, C_in, L_in)
        weight (TN): 卷积核，形状为 (C_out, C_in/groups, K)
        bias (TN, 可选): 偏置项，形状为 (C_out)。默认值: None
        stride (int 或 tuple, 可选): 卷积步长。默认值: 1
        padding (int 或 tuple, 可选): 两侧的隐式零填充。默认值: 0
        dilation (int 或 tuple, 可选): 内核点之间的间距。默认值: 1
        groups (int, 可选): 分组卷积组数。默认值: 1

    返回:
        TN: 输出张量，形状为 (N, C_out, L_out)

    形状转换:
        - 输入: (N, C_in, L_in)
        - 卷积核: (C_out, C_in/groups, K)
        - 偏置: (C_out)
        - 输出: (N, C_out, L_out)
        其中:
        L_out = floor((L_in + 2*padding - dilation*(K-1) - 1)/stride + 1)
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(weight, TN):
        raise TypeError(f"Expected weight type to be TN tensor, but received type: {type(weight)}")
    if bias is not None and not isinstance(bias, TN):
        raise TypeError(f"Expected bias type to be TN tensor or None, but received type: {type(bias)}")
    
    if not _same_device(input, weight) or (bias is not None and not _same_device(bias, weight)):
        raise ValueError("input, weight, and bias must have the same device")
    
    if input.ndim != 3 or weight.ndim != 3:
        raise ValueError(f"Expected 3D tensors for input and weight, but got input dim: {input.ndim}, weight dim: {weight.ndim}")
    
    stride = _single(stride)
    padding = _single(padding)
    dilation = _single(dilation)
    
    # 检查groups参数
    if not isinstance(groups, int) or groups <= 0:
        raise ValueError(f"groups must be a positive integer, but got {groups}")
    
    N, C_in, L_in = input.shape
    C_out, C_in_per_group, K = weight.shape
    
    # 检查输入通道数是否与卷积核匹配
    if C_in != C_in_per_group * groups:
        raise ValueError(f"input channels ({C_in}) must match weight channels ({C_in_per_group} * {groups})")
    
    # 计算输出维度
    L_out = (L_in + 2 * padding - dilation * (K - 1) - 1) // stride + 1
    
    # 为1D卷积实现展开操作
    # 先对输入进行填充
    if padding != 0:
        # 使用非原地操作创建填充后的输入，确保计算图完整
        left_pad = zeros((N, C_in, padding), dtype=input.dtype,device=input.device)
        right_pad = zeros((N, C_in, padding), dtype=input.dtype,device=input.device)
        padded_input = concatenate((left_pad, input, right_pad), dim=2)
    else:
        padded_input = input
    
    # 展开输入 - 向量化实现
    arrlib = input._get_array_lib()
    with device_context(input):
        l_starts = arrlib.arange(L_out) * stride
        
        # 预计算所有内核块的索引范围
        k_range = arrlib.arange(K) * dilation
        
        # 一次性生成所有需要的索引
        all_indices = l_starts[:, arrlib.newaxis] + k_range
    
    # 使用高级索引一次性提取所有内核块
    # 首先创建一个形状为 (N, C_in, L_out, K) 的临时张量
    unfolded_temp = padded_input[:, :, all_indices]
    
    # 转置维度，将K维度放在L_out前面，确保正确的展开顺序
    unfolded_temp = unfolded_temp.transpose(2, 3)
    
    # 重塑为 (N, C_in*K, L_out) 形状
    unfolded_input = unfolded_temp._reshape((N, C_in*K, L_out))

    # 处理分组卷积
    if groups > 1:
        # 优化：使用批量矩阵乘法替代Python循环
        # 将输入直接reshape为 (N*groups, C_in_per_group*K, L_out)
        unfolded_reshaped = unfolded_input._reshape((N * groups, C_in_per_group * K, L_out))
        # 将权重reshape为 (groups, C_out//groups, C_in_per_group*K)
        weight_reshaped = weight._reshape((groups, C_out // groups, C_in_per_group * K))

        # weight_reshaped: (groups, C_out//groups, C_in_per_group*K)
        # 需要扩展为 (N*groups, C_out//groups, C_in_per_group*K)
        # 先unsqueeze为 (1, groups, C_out//groups, C_in_per_group*K) 然后扩展到 N
        weight_expanded = weight_reshaped.unsqueeze(0).expand(N, -1, -1, -1)
        weight_reshaped2 = weight_expanded._reshape((N * groups, C_out // groups, C_in_per_group * K)).contiguous()

        # 批量矩阵乘法: (N*groups, C_out//groups, C_in*K) @ (N*groups, C_in*K, L_out)
        # 结果: (N*groups, C_out//groups, L_out)
        output = weight_reshaped2 @ unfolded_reshaped

        # 直接reshape为 (N, C_out, L_out)
        output = output._reshape((N, C_out, L_out))
    else:
        # 将权重reshape为 (C_out, C_in*K)
        weight_reshaped = weight._reshape((C_out, C_in * K))
        
        # 直接使用批量矩阵乘法
        # weight_reshaped形状: (C_out, C_in*K)
        # unfolded_input形状: (N, C_in*K, L_out)
        # 矩阵乘法后直接得到: (N, C_out, L_out)
        output = weight_reshaped @ unfolded_input
    
    # 添加偏置项
    if bias is not None:
        if not isinstance(bias, TN):
            raise TypeError(f"Expected bias to be TN tensor, but received type: {type(bias)}")
        if bias.shape != (C_out,):
            raise ValueError(f"bias shape ({bias.shape}) must match output channels ({C_out})")
        
        # 广播偏置到输出张量
        output = output + bias._reshape((1, C_out, 1))
    
    return output

def conv2d(input: TN, weight: TN, bias: TN | None = None, stride=1, padding=0, dilation=1, groups=1) -> TN:
    r"""对输入张量应用2D卷积。

    参数:
        input (TN): 输入张量，形状为 (N, C_in, H_in, W_in)
        weight (TN): 卷积核，形状为 (C_out, C_in/groups, K_h, K_w)
        bias (TN, 可选): 偏置项，形状为 (C_out)。默认值: None
        stride (int 或 tuple, 可选): 卷积步长。默认值: 1
        padding (int 或 tuple, 可选): 两侧的隐式零填充。默认值: 0
        dilation (int 或 tuple, 可选): 内核点之间的间距。默认值: 1
        groups (int, 可选): 分组卷积组数。默认值: 1

    返回:
        TN: 输出张量，形状为 (N, C_out, H_out, W_out)

    形状转换:
        - 输入: (N, C_in, H_in, W_in)
        - 卷积核: (C_out, C_in/groups, K_h, K_w)
        - 偏置: (C_out)
        - 输出: (N, C_out, H_out, W_out)
        其中:
        H_out = floor((H_in + 2*padding[0] - dilation[0]*(K_h-1) - 1)/stride[0] + 1)
        W_out = floor((W_in + 2*padding[1] - dilation[1]*(K_w-1) - 1)/stride[1] + 1)
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(weight, TN):
        raise TypeError(f"Expected weight type to be TN tensor, but received type: {type(weight)}")
    if bias is not None and not isinstance(bias, TN):
        raise TypeError(f"Expected bias type to be TN tensor or None, but received type: {type(bias)}")
    
    if not _same_device(input, weight) or (bias is not None and not _same_device(bias, weight)):
        raise ValueError("input, weight, and bias must have the same device")
    
    if input.ndim != 4 or weight.ndim != 4:
        raise ValueError(f"Expected 4D tensors for input and weight, but got input dim: {input.ndim}, weight dim: {weight.ndim}")
    
    stride = _pair(stride)
    padding = _pair(padding)
    dilation = _pair(dilation)
    
    # 检查groups参数
    if not isinstance(groups, int) or groups <= 0:
        raise ValueError(f"groups must be a positive integer, but got {groups}")
    
    N, C_in, H_in, W_in = input.shape
    C_out, C_in_per_group, K_h, K_w = weight.shape
    
    # 检查输入通道数是否与卷积核匹配
    if C_in != C_in_per_group * groups:
        raise ValueError(f"input channels ({C_in}) must match weight channels ({C_in_per_group} * {groups})")
    
    # 使用unfold2d函数展开输入并获取H_out和W_out
    unfolded_input, H_out, W_out = unfold2d(input, 
                                            kernel_size=(K_h, K_w), 
                                            dilation=dilation, 
                                            padding=padding, 
                                            padvalue=0.0, 
                                            stride=stride, 
                                            ceil_mode=False,
                                            check_pad=False)
        
    # 处理分组卷积
    if groups > 1:
        # 优化：使用批量矩阵乘法替代Python循环
        # 将输入直接reshape为 (N*groups, C_in_per_group*K_h*K_w, H_out*W_out)
        unfolded_reshaped = unfolded_input._reshape((N * groups, C_in_per_group * K_h * K_w, H_out * W_out))
        # 将权重reshape为 (groups, C_out//groups, C_in_per_group*K_h*K_w)
        weight_reshaped = weight._reshape((groups, C_out // groups, C_in_per_group * K_h * K_w))

        # weight_reshaped: (groups, C_out//groups, C_in_per_group*K_h*K_w)
        # 需要扩展为 (N*groups, C_out//groups, C_in_per_group*K_h*K_w)
        # 先unsqueeze为 (1, groups, C_out//groups, C_in_per_group*K_h*K_w) 然后扩展到 N
        weight_expanded = weight_reshaped.unsqueeze(0).expand(N, -1, -1, -1)
        weight_reshaped2 = weight_expanded._reshape((N * groups, C_out // groups, C_in_per_group * K_h * K_w)).contiguous()

        # 批量矩阵乘法: (N*groups, C_out//groups, C_in*K_h*K_w) @ (N*groups, C_in*K_h*K_w, L)
        # 结果: (N*groups, C_out//groups, L)
        output = weight_reshaped2 @ unfolded_reshaped

        # 直接reshape为 (N, C_out, L)
        output = output._reshape((N, C_out, H_out * W_out))
    else:
        # 将展开后输入reshape为形状 (N, C_in*K_h*K_w, H_out*W_out)
        unfolded_result = unfolded_input._reshape((N, C_in*K_h*K_w, H_out*W_out))

        # 将权重reshape为 (C_out, C_in*K_h*K_w)
        weight_reshaped = weight._reshape((C_out, C_in * K_h * K_w))
        
        # 直接使用批量矩阵乘法，避免冗余转置
        # weight_reshaped形状: (C_out, C_in*K_h*K_w)
        # unfolded_input形状: (N, C_in*K_h*K_w, L)
        # 矩阵乘法后直接得到: (N, C_out, L)
        output = weight_reshaped @ unfolded_result
    
    # 将结果reshape为 (N, C_out, H_out, W_out)
    output = output._reshape((N, C_out, H_out, W_out))
    
    # 添加偏置项
    if bias is not None:
        if bias.shape != (C_out,):
            raise ValueError(f"bias shape ({bias.shape}) must match output channels ({C_out})")
        
        # 广播偏置到输出张量
        output = output + bias._reshape((1, C_out, 1, 1))
    
    return output

def conv3d(input: TN, weight: TN, bias: TN | None = None, stride=1, padding=0, dilation=1, groups=1) -> TN:
    r"""对输入张量应用3D卷积。

    参数:
        input (TN): 输入张量，形状为 (N, C_in, D_in, H_in, W_in)
        weight (TN): 卷积核，形状为 (C_out, C_in/groups, K_d, K_h, K_w)
        bias (TN, 可选): 偏置项，形状为 (C_out)。默认值: None
        stride (int 或 tuple, 可选): 卷积步长。默认值: 1
        padding (int 或 tuple, 可选): 两侧的隐式零填充。默认值: 0
        dilation (int 或 tuple, 可选): 内核点之间的间距。默认值: 1
        groups (int, 可选): 分组卷积组数。默认值: 1

    返回:
        TN: 输出张量，形状为 (N, C_out, D_out, H_out, W_out)

    形状转换:
        - 输入: (N, C_in, D_in, H_in, W_in)
        - 卷积核: (C_out, C_in/groups, K_d, K_h, K_w)
        - 偏置: (C_out)
        - 输出: (N, C_out, D_out, H_out, W_out)
        其中:
        D_out = floor((D_in + 2*padding[0] - dilation[0]*(K_d-1) - 1)/stride[0] + 1)
        H_out = floor((H_in + 2*padding[1] - dilation[1]*(K_h-1) - 1)/stride[1] + 1)
        W_out = floor((W_in + 2*padding[2] - dilation[2]*(K_w-1) - 1)/stride[2] + 1)
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    if not isinstance(weight, TN):
        raise TypeError(f"Expected weight type to be TN tensor, but received type: {type(weight)}")
    if bias is not None and not isinstance(bias, TN):
        raise TypeError(f"Expected bias type to be TN tensor or None, but received type: {type(bias)}")
    
    if not _same_device(input, weight) or (bias is not None and not _same_device(bias, weight)):
        raise ValueError("input, weight, and bias must have the same device")
    
    if input.ndim != 5 or weight.ndim != 5:
        raise ValueError(f"Expected 5D tensors for input and weight, but got input dim: {input.ndim}, weight dim: {weight.ndim}")
    
    stride = _triple(stride)
    padding = _triple(padding)
    dilation = _triple(dilation)
    
    # 检查groups参数
    if not isinstance(groups, int) or groups <= 0:
        raise ValueError(f"groups must be a positive integer, but got {groups}")
    
    N, C_in, D_in, H_in, W_in = input.shape
    C_out, C_in_per_group, K_d, K_h, K_w = weight.shape
    
    # 检查输入通道数是否与卷积核匹配
    if C_in != C_in_per_group * groups:
        raise ValueError(f"input channels ({C_in}) must match weight channels ({C_in_per_group} * {groups})")
    
    # 使用unfold3d函数展开输入并获取D_out, H_out和W_out
    unfolded_input, D_out, H_out, W_out = unfold3d(input, 
                                            kernel_size=(K_d, K_h, K_w), 
                                            dilation=dilation, 
                                            padding=padding, 
                                            padvalue=0.0, 
                                            stride=stride, 
                                            ceil_mode=False,
                                            check_pad=False)
        
    # 处理分组卷积
    if groups > 1:
        # 优化：使用批量矩阵乘法替代Python循环
        # 将输入直接reshape为 (N*groups, C_in_per_group*K_d*K_h*K_w, D_out*H_out*W_out)
        unfolded_reshaped = unfolded_input._reshape((N * groups, C_in_per_group * K_d * K_h * K_w, D_out * H_out * W_out))
        # 将权重reshape为 (groups, C_out//groups, C_in_per_group*K_d*K_h*K_w)
        weight_reshaped = weight._reshape((groups, C_out // groups, C_in_per_group * K_d * K_h * K_w))

        # weight_reshaped: (groups, C_out//groups, C_in_per_group*K_d*K_h*K_w)
        # 需要扩展为 (N*groups, C_out//groups, C_in_per_group*K_d*K_h*K_w)
        # 先unsqueeze为 (1, groups, C_out//groups, C_in_per_group*K_d*K_h*K_w) 然后扩展到 N
        weight_expanded = weight_reshaped.unsqueeze(0).expand(N, -1, -1, -1)
        weight_reshaped2 = weight_expanded._reshape((N * groups, C_out // groups, C_in_per_group * K_d * K_h * K_w)).contiguous()

        # 批量矩阵乘法: (N*groups, C_out//groups, C_in*K_d*K_h*K_w) @ (N*groups, C_in*K_d*K_h*K_w, L)
        # 结果: (N*groups, C_out//groups, L)
        output = weight_reshaped2 @ unfolded_reshaped

        # 直接reshape为 (N, C_out, L)
        output = output._reshape((N, C_out, D_out * H_out * W_out))
    else:
        # 将展开后输入reshape为形状 (N, C_in*K_d*K_h*K_w, D_out*H_out*W_out)
        unfolded_result = unfolded_input._reshape((N, C_in*K_d*K_h*K_w, D_out*H_out*W_out))

        # 将权重reshape为 (C_out, C_in*K_d*K_h*K_w)
        weight_reshaped = weight._reshape((C_out, C_in * K_d * K_h * K_w))
        
        # 直接使用批量矩阵乘法，避免冗余转置
        # weight_reshaped形状: (C_out, C_in*K_d*K_h*K_w)
        # unfolded_input形状: (N, C_in*K_d*K_h*K_w, L)
        # 矩阵乘法后直接得到: (N, C_out, L)
        output = weight_reshaped @ unfolded_result
    
    # 将结果reshape为 (N, C_out, D_out, H_out, W_out)
    output = output._reshape((N, C_out, D_out, H_out, W_out))
    
    # 添加偏置项
    if bias is not None:
        if bias.shape != (C_out,):
            raise ValueError(f"bias shape ({bias.shape}) must match output channels ({C_out})")
        
        # 广播偏置到输出张量
        output = output + bias._reshape((1, C_out, 1, 1, 1))
    
    return output

def max_pool1d(input: TN, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False) -> TN | tuple[TN, TN]:
    r"""对输入张量应用1D最大池化。

    参数:
        input (TN): 输入张量，形状为 (N, C, L_in)
        kernel_size (int 或 tuple): 池化核大小
        stride (int 或 tuple, 可选): 池化步长。默认值: kernel_size
        padding (int 或 tuple, 可选): 两侧的隐式零填充。默认值: 0
        dilation (int 或 tuple, 可选): 内核点之间的间距。默认值: 1
        ceil_mode (bool, 可选): 是否使用向上取整计算输出大小。默认值: False
        return_indices (bool, 可选): 是否返回最大值的索引。默认值: False
        
    返回:
        TN 或 tuple(TN, TN): 输出张量，形状为 (N, C, L_out)
            如果 return_indices 为 True，则返回 (output, indices)

    形状转换:
        - 输入: (N, C, L_in)
        - 输出: (N, C, L_out)
        其中:
        L_out = floor((L_in + 2*padding - dilation*(K-1) - 1)/stride + 1)
        当 ceil_mode=True 时，使用 ceil 替代 floor 进行计算
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 3:
        raise ValueError(f"Expected 3D tensor for input, but got {input.ndim}D tensor")
    
    # 处理参数
    kernel_size = _single(kernel_size)
    stride = _single(stride) if stride is not None else kernel_size
    padding = _single(padding)
    dilation = _single(dilation)
    
    # 获取输入形状
    N, C, L_in = input.shape
    K = kernel_size
    
    L_out, effective_K = _get_slide_win_count_and_size(L_in, 
                                                       K, 
                                                       dilation, 
                                                       padding, 
                                                       stride, 
                                                       ceil_mode)

    # 检查padding是否超过有效kernel大小的一半（与PyTorch行为一致）
    max_pad = effective_K // 2
    if padding > max_pad:
        raise RuntimeError(f"pad should be at most half of effective kernel size, but got pad={padding}, kernel_size={K} and dilation={dilation}")
    
    # 为1D池化实现展开操作
    # 先对输入进行填充
    arrlib = input._get_array_lib()
    if padding != 0:
        # 使用非原地操作创建填充后的输入，确保计算图完整
        # 创建左右填充张量，使用负无穷大填充以正确计算边界窗口的最大值
        # 优化：使用 arrlib 获取 inf 值，避免 numpy 依赖
        neg_inf = -arrlib.inf
        left_pad = full((N, C, padding), fill_value=neg_inf, dtype=input.dtype,device=input.device)
        right_pad = full((N, C, padding), fill_value=neg_inf, dtype=input.dtype,device=input.device)
        # 沿时间维度拼接填充和原始输入
        padded_input = concatenate((left_pad, input, right_pad), dim=2)
    else:
        padded_input = input
    
    # 展开输入 - 优化版本
    # 直接生成形状为 (N*C, L_out, K) 的张量，避免多次转置和重塑
    with device_context(input):
        l_starts = arrlib.arange(L_out) * stride
        k_range = arrlib.arange(K) * dilation
        # 优化：使用 arrlib.newaxis 替代 np.newaxis，避免 GPU/CPU 数据传输
        all_indices = l_starts[:, arrlib.newaxis] + k_range
        all_indices = arrlib.clip(all_indices, 0, padded_input.shape[2] - 1)
    
    # 使用高级索引提取所有内核块，然后直接重塑为 (N*C, L_out, K)
    unfolded_temp = padded_input[:, :, all_indices]
    
    # 直接重塑为 (N*C, L_out, K) 形状，避免不必要的转置
    unfolded_input_reshaped = unfolded_temp._reshape((N * C, L_out, K))
    
    # 在核维度上计算最大值
    max_result = max(unfolded_input_reshaped, dim=2, keepdim=False)
    values = max_result.values
    indices = max_result.indices
    
    # 将输出重塑为 (N, C, L_out)
    output = values._reshape((N, C, L_out))
    
    if return_indices:
        # 修复索引计算，使其与PyTorch一致
        indices_data = indices._array
        
        # 将indices_data转换为形状为(N*C, L_out)
        indices_reshaped = indices_data.reshape(N * C, L_out)
        
        # 创建网格坐标 (L_out)
        with device_context(input):
            grid_l = arrlib.arange(L_out).reshape(1, L_out).repeat(N * C, axis=0)
        
        # 计算核内坐标
        indices_k = indices_reshaped
        
        # 计算输入位置坐标
        input_l = grid_l * stride - padding + indices_k * dilation
        
        # 将输入坐标转换为展平的索引 (L_in)
        # 确保坐标在有效范围内
        input_l = arrlib.clip(input_l, 0, L_in - 1)
        
        flattened_indices = input_l.reshape(N, C, L_out)
        flattened_indices = TN(flattened_indices)
        return output, flattened_indices
    else:
        return output

def max_pool2d(input: TN, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False) -> TN | tuple[TN, TN]:
    r"""对输入张量应用2D最大池化。

    参数:
        input (TN): 输入张量，形状为 (N, C, H_in, W_in)
        kernel_size (int 或 tuple): 池化核大小
        stride (int 或 tuple, 可选): 池化步长。默认值: kernel_size
        padding (int 或 tuple, 可选): 两侧的隐式零填充。默认值: 0
        dilation (int 或 tuple, 可选): 内核点之间的间距。默认值: 1
        ceil_mode (bool, 可选): 是否使用向上取整计算输出大小。默认值: False
        return_indices (bool, 可选): 是否返回最大值的索引。默认值: False
        
    返回:
        TN 或 tuple(TN, TN): 输出张量，形状为 (N, C, H_out, W_out)
            如果 return_indices 为 True，则返回 (output, indices)

    形状转换:
        - 输入: (N, C, H_in, W_in)
        - 输出: (N, C, H_out, W_out)
        其中:
        H_out = floor((H_in + 2*padding[0] - dilation[0]*(K_h-1) - 1)/stride[0] + 1)
        W_out = floor((W_in + 2*padding[1] - dilation[1]*(K_w-1) - 1)/stride[1] + 1)
        当 ceil_mode=True 时，使用 ceil 替代 floor 进行计算
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 4:
        raise ValueError(f"Expected 4D tensor for input, but got {input.ndim}D tensor")
    
    # 参数处理
    kernel_size = _pair(kernel_size)
    padding = _pair(padding)
    stride = _pair(stride) if stride is not None else kernel_size
    dilation = _pair(dilation)
    # 检查膨胀率是否大于0
    if dilation[0] <= 0 or dilation[1] <= 0:
        raise RuntimeError(f"dilation should be greater than zero, but got dilation_height: {dilation[0]} dilation_width: {dilation[1]}")
    
    # 获取输入形状
    N, C, H_in, W_in = input.shape
    kh, kw = kernel_size

    # 优化：使用 arrlib 获取 inf 值，避免 Python 标量
    arrlib = input._get_array_lib()
    neg_inf = -arrlib.inf

    # 使用unfold2d函数展开输入为(N, C, kernel_size[0], kernel_size[1], H_out, W_out)
    # 支持ceil_mode、check_pad，并获取H_out和W_out
    unfolded_input, H_out, W_out = unfold2d(input,
                                            kernel_size=kernel_size,
                                            dilation=dilation,
                                            padding=padding,
                                            padvalue=neg_inf,
                                            stride=stride,
                                            ceil_mode=ceil_mode,
                                            check_pad=True)
    
    # 直接reshape返回池化函数所需的形状 (N*C, kh*kw, H_out*W_out)
    unfolded_result = unfolded_input._reshape((N * C, kh*kw, H_out*W_out))
    
    # 在核维度上计算最大值
    max_result = max(unfolded_result, dim=1, keepdim=False)
    values = max_result.values
    indices = max_result.indices
    
    # 将输出重塑为 (N, C, H_out, W_out)
    output = values._reshape((N, C, H_out, W_out))
    
    if return_indices:
        # 计算每个输出位置对应的输入位置
        indices_data = indices._array
        
        # 将indices_data转换为形状为(N*C, H_out*W_out)
        indices_reshaped = indices_data.reshape((N * C, H_out*W_out))
        
        # 创建网格坐标 (H_out, W_out)
        with device_context(input):
            grid_y, grid_x = arrlib.meshgrid(arrlib.arange(H_out), arrlib.arange(W_out), indexing='ij')
        grid_y = grid_y.reshape(1, H_out*W_out).repeat(N*C, axis=0)
        grid_x = grid_x.reshape(1, H_out*W_out).repeat(N*C, axis=0)
        
        # 计算核内坐标
        indices_kh = indices_reshaped // kw
        indices_kw = indices_reshaped % kw
        
        # 计算输入位置坐标
        input_y = grid_y * stride[0] - padding[0] + indices_kh * dilation[0]
        input_x = grid_x * stride[1] - padding[1] + indices_kw * dilation[1]
        
        # 将输入坐标转换为展平的索引 (H*W)        
        flattened_indices = input_y * W_in + input_x
        flattened_indices = flattened_indices.reshape(N, C, H_out, W_out)
        indices_output = TN(flattened_indices)
        return output, indices_output
    else:
        return output

def max_pool3d(input: TN, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False) -> TN | tuple[TN, TN]:
    r"""对输入张量应用3D最大池化。

    参数:
        input (TN): 输入张量，形状为 (N, C, D_in, H_in, W_in)
        kernel_size (int 或 tuple): 池化核大小
        stride (int 或 tuple, 可选): 池化步长。默认值: kernel_size
        padding (int 或 tuple, 可选): 两侧的隐式零填充。默认值: 0
        dilation (int 或 tuple, 可选): 内核点之间的间距。默认值: 1
        ceil_mode (bool, 可选): 是否使用向上取整计算输出大小。默认值: False
        return_indices (bool, 可选): 是否返回最大值的索引。默认值: False
        
    返回:
        TN 或 tuple(TN, TN): 输出张量，形状为 (N, C, D_out, H_out, W_out)
            如果 return_indices 为 True，则返回 (output, indices)

    形状转换:
        - 输入: (N, C, D_in, H_in, W_in)
        - 输出: (N, C, D_out, H_out, W_out)
        其中:
        D_out = floor((D_in + 2*padding[0] - dilation[0]*(K_d-1) - 1)/stride[0] + 1)
        H_out = floor((H_in + 2*padding[1] - dilation[1]*(K_h-1) - 1)/stride[1] + 1)
        W_out = floor((W_in + 2*padding[2] - dilation[2]*(K_w-1) - 1)/stride[2] + 1)
        当 ceil_mode=True 时，使用 ceil 替代 floor 进行计算
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 5:
        raise ValueError(f"Expected 5D tensor for input, but got {input.ndim}D tensor")
    
    # 参数处理
    kernel_size = _triple(kernel_size)
    padding = _triple(padding)
    stride = _triple(stride) if stride is not None else kernel_size
    dilation = _triple(dilation)
    
    # 检查膨胀率是否大于0
    if dilation[0] <= 0 or dilation[1] <= 0 or dilation[2] <= 0:
        raise RuntimeError(f"dilation should be greater than zero, but got dilation_depth: {dilation[0]} dilation_height: {dilation[1]} dilation_width: {dilation[2]}")
    
    # 获取输入形状
    N, C, D_in, H_in, W_in = input.shape
    kd, kh, kw = kernel_size

    # 优化：使用 arrlib 获取 inf 值，避免 Python 标量
    arrlib = input._get_array_lib()
    neg_inf = -arrlib.inf

    # 使用unfold3d函数展开输入为(N, C, kd, kh, kw, D_out, H_out, W_out)
    # 支持ceil_mode、check_pad，并获取D_out、H_out和W_out
    unfolded_input, D_out, H_out, W_out = unfold3d(input,
                                                    kernel_size=kernel_size,
                                                    dilation=dilation,
                                                    padding=padding,
                                                    padvalue=neg_inf,
                                                    stride=stride,
                                                    ceil_mode=ceil_mode,
                                                    check_pad=True)
    
    # 直接reshape返回池化函数所需的形状 (N*C, kd*kh*kw, D_out*H_out*W_out)
    unfolded_result = unfolded_input._reshape((N * C, kd*kh*kw, D_out*H_out*W_out))
    
    # 在核维度上计算最大值
    max_result = max(unfolded_result, dim=1, keepdim=False)
    values = max_result.values
    indices = max_result.indices
    
    # 将输出重塑为 (N, C, D_out, H_out, W_out)
    output = values._reshape((N, C, D_out, H_out, W_out))
    
    if return_indices:
        # 计算每个输出位置对应的输入位置
        indices_data = indices._array
        
        # 将indices_data转换为形状为(N*C, D_out*H_out*W_out)
        indices_reshaped = indices_data.reshape(N*C, D_out*H_out*W_out)
        
        # 创建网格坐标 (D_out, H_out, W_out)
        with device_context(input):
            grid_d, grid_h, grid_w = arrlib.meshgrid(arrlib.arange(D_out), arrlib.arange(H_out), arrlib.arange(W_out), indexing='ij')
        grid_d = grid_d.reshape(1, D_out*H_out*W_out).repeat(N*C, axis=0)
        grid_h = grid_h.reshape(1, D_out*H_out*W_out).repeat(N*C, axis=0)
        grid_w = grid_w.reshape(1, D_out*H_out*W_out).repeat(N*C, axis=0)
        
        # 计算核内坐标
        indices_k = indices_reshaped
        indices_d = indices_k // (kh * kw)
        indices_h = (indices_k % (kh * kw)) // kw
        indices_w = indices_k % kw
        
        # 计算输入坐标
        input_d = grid_d * stride[0] + indices_d * dilation[0] - padding[0]
        input_h = grid_h * stride[1] + indices_h * dilation[1] - padding[1]
        input_w = grid_w * stride[2] + indices_w * dilation[2] - padding[2]
        
        # 计算线性索引
        input_indices = (input_d * H_in + input_h) * W_in + input_w
        
        # 重塑为最终形状
        indices_output = input_indices.reshape(N, C, D_out, H_out, W_out)
        
        # 将indices_output转换为TN张量
        indices_output = TN(indices_output)
        
        return output, indices_output
    
    return output

def avg_pool1d(input: TN, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None) -> TN:
    r"""对输入张量应用1D平均池化。
    
    参数:
        input (TN): 输入张量，形状为 (N, C, L_in)
        kernel_size (int 或 tuple): 池化核大小
        stride (int 或 tuple, 可选): 步长。默认值: None（与kernel_size相同）
        padding (int 或 tuple, 可选): 两侧的隐式零填充。默认值: 0
        ceil_mode (bool, 可选): 是否使用向上取整计算输出形状。默认值: False
        count_include_pad (bool, 可选): 是否在计算平均值时包含填充区域。默认值: True
        divisor_override (int, 可选): 如果指定，将使用此值代替kernel_size进行除法。默认值: None
    
    返回:
        TN: 池化后的张量，形状为 (N, C, L_out)
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 3:
        raise ValueError(f"Expected 3D tensor for input, but got {input.ndim}D tensor")
    
    # 参数处理
    kernel_size = _single(kernel_size)
    stride = _single(stride) if stride is not None else kernel_size
    padding = _single(padding)
    dilation = 1  # avg_pool1d不支持dilation参数，固定为1
    
    N, C, L_in = input.shape
    K = kernel_size
    
    L_out, effective_K = _get_slide_win_count_and_size(L_in, 
                                                       K, 
                                                       dilation, 
                                                       padding, 
                                                       stride, 
                                                       ceil_mode)

    # 检查padding是否超过有效kernel大小的一半（与PyTorch行为一致）
    max_pad = effective_K // 2
    if padding > max_pad:
        raise RuntimeError(f"pad should be at most half of effective kernel size, but got pad={padding}, kernel_size={K} and dilation={dilation}")
    
    # 先对输入进行填充
    if padding != 0 or ceil_mode:
        # 计算基础填充后的形状（仅包括显式padding）
        base_padded_length = L_in + 2 * padding
        
        # 当ceil_mode=True时，计算需要的最小填充大小 - 与im2col一致
        if ceil_mode:
            min_padded_length = (L_out - 1) * stride + effective_K
        else:
            min_padded_length = base_padded_length
        
        # 计算需要额外添加的填充（只在右侧）
        # 显式padding已经包含了左侧的填充
        extra_pad_right = builtins.max(0, min_padded_length - base_padded_length)
        
        # 计算最终填充后的形状
        final_padded_length = base_padded_length + extra_pad_right
        
        # 创建最终填充后的张量
        padded_shape = (N, C, final_padded_length)
        padded_input = zeros(padded_shape, dtype=input.dtype,device=input.device)
        
        # 将原始数据复制到填充后的张量中（考虑显式padding和额外填充）
        data_index = (slice(None), slice(None), slice(padding, padding + L_in))
        padded_input.setat_(data_index, input)
    else:
        padded_input = input
    
    # 展开输入 - 优化版本
    arrlib = input._get_array_lib()
    with device_context(input):
        l_starts = arrlib.arange(L_out) * stride
        
        # 预计算所有内核块的索引范围
        k_range = arrlib.arange(K) * dilation
        
        # 一次性生成所有需要的索引
        all_indices = l_starts[:, arrlib.newaxis] + k_range
        
        # 确保索引在有效范围内
        all_indices = arrlib.clip(all_indices, 0, padded_input.shape[2] - 1)
    
    # 使用高级索引一次性提取所有内核块
    # 首先创建一个形状为 (N, C, L_out, K) 的临时张量
    unfolded_temp = padded_input[:, :, all_indices]
    
    # 直接重塑为 (N*C, L_out, K) 形状，避免不必要的转置
    unfolded_input_reshaped = unfolded_temp._reshape((N * C, L_out, K))
    
    # 计算平均值
    if divisor_override is not None:
        # 使用指定的除数，确保除数与输入张量具有相同的数据类型
        divisor_tensor = tensor(divisor_override, dtype=input.dtype,device=input.device)
        avg_values = unfolded_input_reshaped.sum(dim=2) / divisor_tensor
    elif not count_include_pad:
        # 不包含填充区域时，使用实际元素数作为除数
        # 创建一个与输入相同的张量来计算有效区域
        input_mask = ones_like(input)

        # 对掩码进行填充，与输入的填充方式相同
        if padding != 0 or ceil_mode:
            mask_padded_shape = (N, C, final_padded_length)
            mask_padded_input = zeros(mask_padded_shape, dtype=input.dtype,device=input.device)
            mask_data_index = (slice(None), slice(None), slice(padding, padding + L_in))
            mask_padded_input.setat_(mask_data_index, input_mask)
        else:
            mask_padded_input = input_mask

        # 使用与输入相同的优化方式展开掩码
        # 先创建形状为 (N, C, L_out, K) 的临时张量
        mask_unfolded_temp = mask_padded_input[:, :, all_indices]

        # 直接重塑为 (N*C, L_out, K) 形状，避免不必要的转置
        mask_unfolded_reshaped = mask_unfolded_temp._reshape((N * C, L_out, K))

        # 计算每个输出位置的有效元素数
        effective_counts = mask_unfolded_reshaped.sum(dim=2)

        # 计算平均值，使用有效元素数作为除数
        avg_values = unfolded_input_reshaped.sum(dim=2) / effective_counts
    else:
        # 包含填充区域时的处理，与avg_pool2d保持一致
        # 辅助函数：向量化计算所有窗口位置的有效元素数
        def compute_effective_counts_vectorized():
            with device_context(input):
                # 生成所有窗口的起始位置
                l_starts = arrlib.arange(L_out) * stride
                
                # 计算每个窗口的结束位置
                l_ends = l_starts + effective_K
                
                # 显式padding后的输入边界
                padded_l_start = 0
                padded_l_end = L_in + 2 * padding
                
                # 计算窗口与显式padding后输入的交集（向量化操作）
                valid_l_starts = arrlib.maximum(l_starts, padded_l_start)
                valid_l_ends = arrlib.minimum(l_ends, padded_l_end)
                valid_l = arrlib.maximum(0, valid_l_ends - valid_l_starts)
            
            return valid_l
                
        # 向量化计算所有窗口的有效元素数
        all_counts = compute_effective_counts_vectorized()
        
        # 将numpy数组转换为Tensor并扩展到批次和通道维度
        effective_counts = tensor(all_counts, dtype=input.dtype,device=input.device)
        effective_counts = effective_counts.unsqueeze(0)  # 添加维度变为(1, L_out)
        effective_counts = effective_counts.expand(N * C, -1)  # 扩展到(N*C, L_out)
        
        # 计算平均值
        avg_values = unfolded_input_reshaped.sum(dim=2) / effective_counts
    
    # 将输出重塑为 (N, C, L_out)
    output = avg_values._reshape((N, C, L_out))
    return output

def avg_pool2d(input: TN, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None) -> TN:
    r"""对输入张量应用2D平均池化。
    
    参数:
        input (TN): 输入张量，形状为 (N, C, H_in, W_in)
        kernel_size (int 或 tuple): 池化核大小
        stride (int 或 tuple, 可选): 步长。默认值: None（与kernel_size相同）
        padding (int 或 tuple, 可选): 两侧的隐式零填充。默认值: 0
        ceil_mode (bool, 可选): 是否使用向上取整计算输出形状。默认值: False
        count_include_pad (bool, 可选): 是否在计算平均值时包含填充区域。默认值: True
        divisor_override (int, 可选): 如果指定，将使用此值代替kernel_size的乘积进行除法。默认值: None
    
    返回:
        TN: 池化后的张量，形状为 (N, C, H_out, W_out)
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 4:
        raise ValueError(f"Expected 4D tensor for input, but got {input.ndim}D tensor")
    
    # 参数处理
    kernel_size = _pair(kernel_size)
    padding = _pair(padding)
    stride = _pair(stride) if stride is not None else kernel_size
    dilation = _pair(1)
    
    N, C, H_in, W_in = input.shape
    kh, kw = kernel_size

    # 使用unfold2d函数提取滑动块，展开为(N, C, kernel_size[0], kernel_size[1], H_out, W_out)
    # 支持ceil_mode、check_pad，并获取H_out和W_out
    unfolded_input, H_out, W_out = unfold2d(input,
                                            kernel_size=kernel_size,
                                            dilation=dilation,
                                            padding=padding,
                                            padvalue=0.0,
                                            stride=stride,
                                            ceil_mode=ceil_mode,
                                            check_pad=True)

    # 直接返回池化函数所需的形状 (N*C, kh*kw, H_out*W_out)
    # 只需要一次reshape即可
    unfolded_result = unfolded_input._reshape((N * C, kh*kw, H_out*W_out))

    # 计算平均值
    if divisor_override is not None:
        # 使用指定的除数，确保除数与输入张量具有相同的数据类型
        divisor_tensor = tensor(divisor_override, dtype=input.dtype,device=input.device)
        avg_values = unfolded_result.sum(dim=1) / divisor_tensor
    elif not count_include_pad:
        # 不包含填充区域时，使用实际元素数作为除数
        # 创建一个与输入相同的张量来计算有效区域
        input_mask = ones_like(input)

        # 对掩码进行unfold操作，与输入的unfold操作相同，直接返回池化所需形状
        unfolded_mask, H_out, W_out = unfold2d(input_mask,
                                            kernel_size=kernel_size,
                                            dilation=dilation,
                                            padding=padding,
                                            padvalue=0.0,
                                            stride=stride,
                                            ceil_mode=ceil_mode)
        
        unfolded_mask_reshaped = unfolded_mask._reshape((N * C, kh*kw, H_out*W_out))
        
        # 计算每个输出位置的有效元素数
        effective_counts = unfolded_mask_reshaped.sum(dim=1)
        
        # 计算平均值，使用有效元素数作为除数
        avg_values = unfolded_result.sum(dim=1) / effective_counts
    else:
        # count_include_pad=True时的处理
        # 辅助函数：向量化计算所有窗口位置的有效元素数
        def compute_effective_counts_vectorized():
            arrlib = input._get_array_lib()
            with device_context(input):
                # 生成所有窗口的坐标网格 (H_out, W_out)
                i_indices, j_indices = arrlib.meshgrid(arrlib.arange(H_out), arrlib.arange(W_out), indexing='ij')
                
                # 计算每个窗口的起始和结束位置
                h_start = i_indices * stride[0]
                h_end = h_start + kh
                w_start = j_indices * stride[1]
                w_end = w_start + kw
                
                # 显式padding后的输入边界
                padded_h_start = 0
                padded_h_end = H_in + 2 * padding[0]
                padded_w_start = 0
                padded_w_end = W_in + 2 * padding[1]
                
                # 计算窗口与显式padding后输入的交集
                valid_h_start = arrlib.maximum(h_start, padded_h_start)
                valid_h_end = arrlib.minimum(h_end, padded_h_end)
                valid_h = arrlib.maximum(0, valid_h_end - valid_h_start)
                
                valid_w_start = arrlib.maximum(w_start, padded_w_start)
                valid_w_end = arrlib.minimum(w_end, padded_w_end)
                valid_w = arrlib.maximum(0, valid_w_end - valid_w_start)
                
                # 计算每个窗口的有效元素数
                counts = valid_h * valid_w
                
                # 将结果展平为1D数组
                return counts.flatten()
        
        # 使用向量化方法计算所有窗口的有效元素数
        all_counts = compute_effective_counts_vectorized()
        
        # 创建结果张量并重复到所有N*C批次
        effective_counts = tensor(all_counts, dtype=input.dtype,device=input.device)
        effective_counts = effective_counts.unsqueeze(0)  # 添加一个维度，形状变为(1, total_windows)
        effective_counts = effective_counts.expand(N * C, -1) # 扩展到N*C批次
        
        # 计算平均值
        avg_values = unfolded_result.sum(dim=1) / effective_counts
    
    # 将输出重塑为 (N, C, H_out, W_out)
    output = avg_values._reshape((N, C, H_out, W_out))
    
    return output

def avg_pool3d(input: TN, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None) -> TN:
    r"""对输入张量应用3D平均池化。
    
    参数:
        input (TN): 输入张量，形状为 (N, C, D_in, H_in, W_in)
        kernel_size (int 或 tuple): 池化核大小
        stride (int 或 tuple, 可选): 步长。默认值: None（与kernel_size相同）
        padding (int 或 tuple, 可选): 各侧的隐式零填充。默认值: 0
        ceil_mode (bool, 可选): 是否使用向上取整计算输出形状。默认值: False
        count_include_pad (bool, 可选): 是否在计算平均值时包含填充区域。默认值: True
        divisor_override (int, 可选): 如果指定，将使用此值代替kernel_size的乘积进行除法。默认值: None
    
    返回:
        TN: 池化后的张量，形状为 (N, C, D_out, H_out, W_out)
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 5:
        raise ValueError(f"Expected 5D tensor for input, but got {input.ndim}D tensor")
    
    # 参数处理
    kernel_size = _triple(kernel_size)
    padding = _triple(padding)
    stride = _triple(stride) if stride is not None else kernel_size
    dilation = _triple(1)
    
    N, C, D_in, H_in, W_in = input.shape
    kd, kh, kw = kernel_size

    # 使用unfold3d函数提取滑动块，展开为(N, C, kd, kh, kw, D_out, H_out, W_out)
    # 支持ceil_mode、check_pad，并获取D_out、H_out和W_out
    unfolded_input, D_out, H_out, W_out = unfold3d(input,
                                                  kernel_size=kernel_size,
                                                  dilation=dilation,
                                                  padding=padding,
                                                  padvalue=0.0,
                                                  stride=stride,
                                                  ceil_mode=ceil_mode,
                                                  check_pad=True)

    # 直接返回池化函数所需的形状 (N*C, kd*kh*kw, D_out*H_out*W_out)
    # 只需要一次reshape即可
    unfolded_result = unfolded_input._reshape((N * C, kd*kh*kw, D_out*H_out*W_out))

    # 计算平均值
    if divisor_override is not None:
        # 使用指定的除数，确保除数与输入张量具有相同的数据类型
        divisor_tensor = tensor(divisor_override, dtype=input.dtype,device=input.device)
        avg_values = unfolded_result.sum(dim=1) / divisor_tensor
    elif not count_include_pad:
        # 不包含填充区域时，使用实际元素数作为除数
        # 创建一个与输入相同的张量来计算有效区域
        input_mask = ones_like(input)

        # 对掩码进行unfold操作，与输入的unfold操作相同，直接返回池化所需形状
        unfolded_mask, D_out, H_out, W_out = unfold3d(input_mask,
                                                      kernel_size=kernel_size,
                                                      dilation=dilation,
                                                      padding=padding,
                                                      padvalue=0.0,
                                                      stride=stride,
                                                      ceil_mode=ceil_mode)
        
        unfolded_mask_reshaped = unfolded_mask._reshape((N * C, kd*kh*kw, D_out*H_out*W_out))
        
        # 计算每个输出位置的有效元素数
        effective_counts = unfolded_mask_reshaped.sum(dim=1)
        
        # 计算平均值，使用有效元素数作为除数
        avg_values = unfolded_result.sum(dim=1) / effective_counts
    else:
        # count_include_pad=True时的处理
        # 辅助函数：向量化计算所有窗口位置的有效元素数
        def compute_effective_counts_vectorized():
            arrlib = input._get_array_lib()
            with device_context(input):
                # 生成所有窗口的坐标网格
                d_indices, h_indices, w_indices = arrlib.meshgrid(arrlib.arange(D_out), arrlib.arange(H_out), arrlib.arange(W_out), indexing='ij')
                
                # 计算每个窗口的起始和结束位置
                d_start = d_indices * stride[0]
                d_end = d_start + kd
                h_start = h_indices * stride[1]
                h_end = h_start + kh
                w_start = w_indices * stride[2]
                w_end = w_start + kw
                
                # 显式padding后的输入边界
                padded_d_start = 0
                padded_d_end = D_in + 2 * padding[0]
                padded_h_start = 0
                padded_h_end = H_in + 2 * padding[1]
                padded_w_start = 0
                padded_w_end = W_in + 2 * padding[2]
                
                # 计算窗口与显式padding后输入的交集
                valid_d_start = arrlib.maximum(d_start, padded_d_start)
                valid_d_end = arrlib.minimum(d_end, padded_d_end)
                valid_d = arrlib.maximum(0, valid_d_end - valid_d_start)
                
                valid_h_start = arrlib.maximum(h_start, padded_h_start)
                valid_h_end = arrlib.minimum(h_end, padded_h_end)
                valid_h = arrlib.maximum(0, valid_h_end - valid_h_start)
                
                valid_w_start = arrlib.maximum(w_start, padded_w_start)
                valid_w_end = arrlib.minimum(w_end, padded_w_end)
                valid_w = arrlib.maximum(0, valid_w_end - valid_w_start)
                
                # 计算每个窗口的有效元素数
                counts = valid_d * valid_h * valid_w
                
                # 将结果展平为1D数组
            return counts.flatten()
        
        # 使用向量化方法计算所有窗口的有效元素数
        all_counts = compute_effective_counts_vectorized()
        
        # 创建结果张量并重复到所有N*C批次
        effective_counts = tensor(all_counts, dtype=input.dtype,device=input.device)
        effective_counts = effective_counts.unsqueeze(0)  # 添加一个维度，形状变为(1, total_windows)
        effective_counts = effective_counts.expand(N * C, -1)  # 扩展到N*C批次
        
        # 计算平均值
        avg_values = unfolded_result.sum(dim=1) / effective_counts
    
    # 将输出重塑为 (N, C, D_out, H_out, W_out)
    output = avg_values._reshape((N, C, D_out, H_out, W_out))

    return output

def batch_norm(input: TN, running_mean: TN | None = None, running_var: TN | None = None,
              weight: TN | None = None, bias: TN | None = None, training: bool = False,
              momentum: float = 0.1, eps: float = 1e-5) -> TN:
    """
    对输入张量应用批量归一化。
    
    参数:
        input (TN): 输入张量，形状为 (N, C), (N, C, L), (N, C, H, W) 或 (N, C, D, H, W)
        running_mean (TN, 可选): 运行时均值，形状为 (C,)。默认值: None
        running_var (TN, 可选): 运行时方差，形状为 (C,)。默认值: None
        weight (TN, 可选): 可学习的缩放参数γ，形状为 (C,)。默认值: None
        bias (TN, 可选): 可学习的偏移参数β，形状为 (C,)。默认值: None
        training (bool, 可选): 是否为训练模式。默认值: False
        momentum (float, 可选): 运行时统计量的动量。默认值: 0.1
        eps (float, 可选): 数值稳定性的小常数。默认值: 1e-5
    
    返回:
        TN: 归一化后的张量，形状与输入相同
    
    形状转换:
        - 输入: (N, C), (N, C, L), (N, C, H, W) 或 (N, C, D, H, W)
        - 输出: 与输入形状相同
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input to be TN tensor, but received type: {type(input)}")
    
    if input.ndim not in [2, 3, 4, 5]:
        raise ValueError(f"Expected 2D, 3D, 4D or 5D tensor for input, but got {input.ndim}D tensor")
    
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
    
    # 获取通道数
    C = input.shape[1]
    
    # 根据输入维度确定计算统计量的维度
    if input.ndim == 2:
        # 输入形状: (N, C)
        dims = (0,)  # type: ignore  # 沿着批次维度计算统计量
    elif input.ndim == 3:
        # 输入形状: (N, C, L)
        dims = (0, 2)  # type: ignore  # 沿着批次和序列长度维度计算统计量
    elif input.ndim == 4:
        # 输入形状: (N, C, H, W)
        dims = (0, 2, 3)  # type: ignore  # 沿着批次、高度和宽度维度计算统计量
    else:  # input.ndim == 5
        # 输入形状: (N, C, D, H, W)
        dims = (0, 2, 3, 4)  # type: ignore  # 沿着批次、深度、高度和宽度维度计算统计量
    
    # 训练模式：使用当前批次的统计量
    if training:
        # 计算当前批次的均值和方差
        mean = input.mean(dim=dims, keepdim=False)  # 形状: (C,)
        var_biased = input.var(dim=dims, unbiased=False, keepdim=False)  # 形状: (C,)
        
        # 计算无偏估计用于更新运行时统计量（与PyTorch保持一致）
        # PyTorch使用无偏估计(ddof=1)来更新运行时统计量
        total_elements = input.numel()  # 总元素数
        elements_per_channel = total_elements // C  # 每个通道的元素数
        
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
            raise ValueError("running_mean and running_var must be provided in evaluation mode")
        mean = running_mean
        var = running_var
    
    # 计算归一化
    # 根据输入维度重塑统计量以匹配输入形状
    if input.ndim == 2:
        # 对于2D输入
        mean_reshaped = mean.reshape(1, -1)  # 形状: (1, C)
        var_reshaped = var.reshape(1, -1)    # 形状: (1, C)
    elif input.ndim == 3:
        # 对于3D输入
        mean_reshaped = mean.reshape(1, -1, 1)  # 形状: (1, C, 1)
        var_reshaped = var.reshape(1, -1, 1)    # 形状: (1, C, 1)
    elif input.ndim == 4:
        # 对于4D输入
        mean_reshaped = mean.reshape(1, -1, 1, 1)  # 形状: (1, C, 1, 1)
        var_reshaped = var.reshape(1, -1, 1, 1)    # 形状: (1, C, 1, 1)
    else:  # input.ndim == 5
        # 对于5D输入
        mean_reshaped = mean.reshape(1, -1, 1, 1, 1)  # 形状: (1, C, 1, 1, 1)
        var_reshaped = var.reshape(1, -1, 1, 1, 1)    # 形状: (1, C, 1, 1, 1)
    
    # 归一化: (x - mean) / sqrt(var + eps)
    inv_std = 1.0 / sqrt(var_reshaped + eps)
    normalized = (input - mean_reshaped) * inv_std
    
    # 应用仿射变换
    if weight is not None and bias is not None:
        # 根据输入维度重塑权重和偏置以匹配输入形状
        if input.ndim == 2:
            # 对于2D输入
            weight_reshaped = weight.reshape(1, -1)  # 形状: (1, C)
            bias_reshaped = bias.reshape(1, -1)     # 形状: (1, C)
        elif input.ndim == 3:
            # 对于3D输入
            weight_reshaped = weight.reshape(1, -1, 1)  # 形状: (1, C, 1)
            bias_reshaped = bias.reshape(1, -1, 1)     # 形状: (1, C, 1)
        elif input.ndim == 4:
            # 对于4D输入
            weight_reshaped = weight.reshape(1, -1, 1, 1)  # 形状: (1, C, 1, 1)
            bias_reshaped = bias.reshape(1, -1, 1, 1)     # 形状: (1, C, 1, 1)
        else:  # input.ndim == 5
            # 对于5D输入
            weight_reshaped = weight.reshape(1, -1, 1, 1, 1)  # 形状: (1, C, 1, 1, 1)
            bias_reshaped = bias.reshape(1, -1, 1, 1, 1)     # 形状: (1, C, 1, 1, 1)
        
        return normalized * weight_reshaped + bias_reshaped
    else:
        return normalized


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-05):
    """Layer normalization function that normalizes over specified dimensions.
    Compatible with torch.nn.functional.layer_norm.
    
    Args:
        input: The input tensor to normalize.
        normalized_shape: An integer or tuple specifying the dimensions to normalize over.
        weight: Optional weight tensor (gamma) for affine transformation.
        bias: Optional bias tensor (beta) for affine transformation.
        eps: Small value added to variance to avoid division by zero.
    """
    # 计算需要归一化的维度
    if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)
    
    # 确定归一化的维度索引
    if len(normalized_shape) > len(input.shape):
        raise ValueError(f"normalized_shape {normalized_shape} is longer than input shape {input.shape}")
    
    start_dim = len(input.shape) - len(normalized_shape)
    
    # 验证输入形状是否与 normalized_shape 匹配
    for i, dim in enumerate(normalized_shape):
        if input.shape[start_dim + i] != dim:
            raise ValueError(f"normalized_shape {normalized_shape} does not match input shape {input.shape} starting from dimension {start_dim}")
    
    # 计算归一化维度
    dims = tuple(range(start_dim, len(input.shape)))
    
    # 计算均值和方差
    mean_val = input.mean(dim=dims, keepdim=True)
    var_val = input.var(dim=dims, unbiased=False, keepdim=True)
    
    # 归一化
    normalized = (input - mean_val) / sqrt(var_val + eps)
    
    # 应用仿射变换
    if weight is not None and bias is not None:
        # 重塑 weight 和 bias 以匹配输入形状
        reshape_size = (1,) * start_dim + normalized_shape
        weight_reshaped = weight.reshape(reshape_size)
        bias_reshaped = bias.reshape(reshape_size)
        
        return normalized * weight_reshaped + bias_reshaped
    else:
        return normalized

def rms_norm(input: TN, normalized_shape, weight: TN | None = None, eps: float = 1e-05) -> TN:
    """Root Mean Square Layer Normalization (RMSNorm).

    Compatible with torch.nn.functional.rms_norm.
    Normalizes over the last ``len(normalized_shape)`` dimensions by the
    root mean square of ``input**2`` (no mean subtraction), optionally
    applying a per-dimension affine weight.

    Unlike LayerNorm, RMSNorm does **not** subtract the mean and does
    **not** have a bias term.

    Args:
        input: The input tensor to normalize.
        normalized_shape: An int or tuple of ints specifying the trailing
            dimensions to normalize over (same semantics as LayerNorm).
        weight: Optional per-channel affine weight. Default: None.
        eps: Small value added to the mean square to avoid division by zero.

    Returns:
        TN: RMS-normalized tensor with the same shape as input.
    """
    if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)

    if len(normalized_shape) > len(input.shape):
        raise ValueError(
            f"normalized_shape {normalized_shape} is longer than input shape {input.shape}"
        )

    start_dim = len(input.shape) - len(normalized_shape)

    for i, dim in enumerate(normalized_shape):
        if input.shape[start_dim + i] != dim:
            raise ValueError(
                f"normalized_shape {normalized_shape} does not match input shape "
                f"{input.shape} starting from dimension {start_dim}"
            )

    dims = tuple(range(start_dim, len(input.shape)))

    # RMS = sqrt(mean(|x|²) + eps)
    # 实数：x² 即 |x|²，直接相乘可省去 abs 的 sqrt；复数：abs² 得到模平方。
    if input.is_complex():
        ms = (input.abs() ** 2).mean(dim=dims, keepdim=True)
    else:
        ms = (input * input).mean(dim=dims, keepdim=True)
    inv_rms = 1.0 / sqrt(ms + eps)

    normalized = input * inv_rms

    if weight is not None:
        reshape_size = (1,) * start_dim + normalized_shape
        weight_reshaped = weight.reshape(reshape_size)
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
        - 当前版本不支持sparse参数（会忽略该参数并使用密集存储）
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input to be TN tensor, but received type: {type(input)}")
    if not isinstance(weight, TN):
        raise TypeError(f"Expected weight type to be TN tensor, but received type: {type(weight)}")
    if not _same_device(input, weight):
        raise ValueError("input and weight must have the same device")
    
    # 检查输入数据类型是否为整数类型
    if input.dtype.kind not in ['i', 'u']:
        raise TypeError(f"Expected input tensor to have integer type, but received: {input.dtype}")
    
    # 检查权重矩阵的维度
    if weight.ndim != 2:
        raise ValueError(f"Expected weight to be 2-dimensional, but received: {weight.ndim} dimensions")
    
    arrlib = input._get_array_lib()
    num_embeddings, embedding_dim = weight.shape
    
    # 处理padding_idx
    if padding_idx is not None:
        if padding_idx is not None and padding_idx >= 0:  # type: ignore
            if padding_idx >= num_embeddings:  # type: ignore
                raise ValueError(f"padding_idx ({padding_idx}) must be within num_embeddings ({num_embeddings})")
        elif padding_idx is not None and padding_idx < 0:  # type: ignore
            padding_idx = num_embeddings + padding_idx
            if padding_idx < 0:  # type: ignore
                raise ValueError(f"padding_idx ({padding_idx}) must be within num_embeddings ({num_embeddings})")
    
    weight_data = weight._array

    # 处理max_norm
    if max_norm is not None:
        # 使用张量操作计算每个嵌入向量的范数，保持维度
        norms = arrlib.linalg.norm(weight._array, ord=norm_type, axis=1, keepdims=True)
        # 创建掩码，找出范数超过max_norm的嵌入向量
        mask = norms > max_norm  # type: ignore
        
        # 如果有需要重归一化的嵌入向量
        mask = norms > max_norm  # type: ignore
        # 计算重归一化后的嵌入向量
        normalized = weight._array / norms * max_norm
        # 使用where操作更新权重
        weight_data = arrlib.where(mask, normalized, weight._array)
    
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
            
    # 获取输入的数据    
    input_data = input._array
    
    # 使用numpy的索引操作直接获取嵌入向量
    output_data = weight_data[input_data]
    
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
    # 验证参数
    if p < 0 or p >= 1:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
    
    # 评估模式下，不执行任何操作
    if not training or p == 0:
        return input
    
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
# end of dropout()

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
# end of dropout2d()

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
# end of dropout3d()


# ==================== Adaptive Pooling Functions ====================

def adaptive_avg_pool1d(input: TN, output_size: int) -> TN:
    r"""对输入张量应用1D自适应平均池化。
    
    自适应池化会根据输入尺寸和目标输出尺寸自动计算池化核大小和步长，
    确保输出尺寸始终为指定的output_size。
    
    参数:
        input (TN): 输入张量，形状为 (N, C, L_in)
        output_size (int): 目标输出长度
        
    返回:
        TN: 池化后的张量，形状为 (N, C, output_size)
        
    形状转换:
        - 输入: (N, C, L_in)
        - 输出: (N, C, output_size)
        
    计算逻辑:
        对于每个输出位置i，计算对应的输入区域[start, end]，然后取平均值：
        - stride = L_in / output_size
        - kernel_size = ceil(stride)
        - start = floor(i * stride)
        - end = min(start + kernel_size, L_in)
        
    示例::
    
        >>> # 输入长度为8，输出长度为3
        >>> input = adnn.randn(2, 3, 8)
        >>> output = adaptive_avg_pool1d(input, 3)
        >>> print(output.shape)  # (2, 3, 3)
        
        >>> # 输入长度为5，输出长度为1（全局平均池化）
        >>> output = adaptive_avg_pool1d(input, 1)
        >>> print(output.shape)  # (2, 3, 1)
        
    注意:
        - 与标准avg_pool1d不同，不需要指定kernel_size和stride
        - 输出尺寸固定为output_size，不受输入尺寸影响
        - 当input.size(-1) < output_size时，使用1x1的kernel
        - 常用于需要固定输出尺寸的场景，如分类器的全局池化
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 3:
        raise ValueError(f"Expected 3D tensor for input, but got {input.ndim}D tensor")
    
    if not isinstance(output_size, int) or output_size <= 0:
        raise ValueError(f"output_size must be a positive integer, got {output_size}")
    
    N, C, L_in = input.shape
    L_out = output_size
    
    if L_in == L_out:
        # 输入输出尺寸相同，直接返回
        return input.clone()
    
    # 创建输出张量
    output = zeros((N, C, L_out), dtype=input.dtype, device=input.device)
    
    for i in range(L_out):
        # 计算当前输出位置对应的输入起始和结束索引
        # 使用PyTorch的算法: start = floor(i * L_in / L_out), end = ceil((i+1) * L_in / L_out)
        start = i * L_in // L_out
        end = ((i + 1) * L_in + L_out - 1) // L_out  # 整数ceil运算
        
        # 确保end不超过L_in
        end = end if end < L_in else L_in
        
        # 提取对应区域并计算平均值
        if end > start:
            region = input[:, :, start:end]
            output[:, :, i] = region.mean(dim=2)
        else:
            # 当start == end时，复制单个元素
            output[:, :, i] = input[:, :, start]
    
    return output


def adaptive_avg_pool2d(input: TN, output_size: tuple[int, int] | int) -> TN:
    r"""对输入张量应用2D自适应平均池化。
    
    自适应池化会根据输入尺寸和目标输出尺寸自动计算池化核大小和步长，
    确保输出尺寸始终为指定的output_size。
    
    参数:
        input (TN): 输入张量，形状为 (N, C, H_in, W_in)
        output_size (tuple[int, int] | int): 目标输出尺寸 (H_out, W_out) 或单个整数（正方形输出）
        
    返回:
        TN: 池化后的张量，形状为 (N, C, H_out, W_out)
        
    形状转换:
        - 输入: (N, C, H_in, W_in)
        - 输出: (N, C, H_out, W_out)
        
    计算逻辑:
        对于每个输出位置(i, j)，计算对应的输入区域并取平均值：
        - stride_h = H_in / H_out, stride_w = W_in / W_out
        - start_h = floor(i * stride_h), end_h = ceil((i + 1) * stride_h)
        - start_w = floor(j * stride_w), end_w = ceil((j + 1) * stride_w)
        
    示例::
    
        >>> # 输入为32x32，输出为7x7
        >>> input = adnn.randn(2, 3, 32, 32)
        >>> output = adaptive_avg_pool2d(input, (7, 7))
        >>> print(output.shape)  # (2, 3, 7, 7)
        
        >>> # 输出为正方形1x1（全局平均池化）
        >>> output = adaptive_avg_pool2d(input, 1)
        >>> print(output.shape)  # (2, 3, 1, 1)
        
        >>> # 输出为1x1，等价于全局平均池化
        >>> output = adaptive_avg_pool2d(input, (1, 1))
        >>> print(output.shape)  # (2, 3, 1, 1)
        
    注意:
        - 与标准avg_pool2d不同，不需要指定kernel_size和stride
        - 输出尺寸固定为output_size，不受输入尺寸影响
        - 常用于分类器的全局池化，将任意尺寸特征图转换为固定尺寸
        - 是ResNet、VGG等网络中常用的全局池化方式
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 4:
        raise ValueError(f"Expected 4D tensor for input, but got {input.ndim}D tensor")
    
    # 处理output_size参数
    if isinstance(output_size, int):
        H_out, W_out = output_size, output_size
    elif isinstance(output_size, (tuple, list)) and len(output_size) == 2:
        H_out, W_out = output_size
        if not (isinstance(H_out, int) and isinstance(W_out, int) and H_out > 0 and W_out > 0):
            raise ValueError(f"output_size elements must be positive integers, got {output_size}")
    else:
        raise ValueError(f"output_size must be int or tuple of two ints, got {output_size}")
    
    N, C, H_in, W_in = input.shape
    
    if H_in == H_out and W_in == W_out:
        # 输入输出尺寸相同，直接返回
        return input.clone()
    
    # 创建输出张量
    output = zeros((N, C, H_out, W_out), dtype=input.dtype, device=input.device)
    
    # 优化版本：使用行向量化策略
    # 对每一行输出，预先提取高度方向的区域，然后在列方向循环
    for i in range(H_out):
        # 计算高度方向的起始和结束索引
        start_h = i * H_in // H_out
        end_h = ((i + 1) * H_in + H_out - 1) // H_out
        end_h = end_h if end_h < H_in else H_in
        
        if end_h > start_h:
            # 高度方向有多个元素，提取整行区域
            row_region = input[:, :, start_h:end_h, :]  # (N, C, h_size, W_in)
            
            # 对每一列输出位置计算平均值
            for j in range(W_out):
                start_w = j * W_in // W_out
                end_w = ((j + 1) * W_in + W_out - 1) // W_out
                end_w = end_w if end_w < W_in else W_in
                
                if end_w > start_w:
                    # 提取子区域并计算平均值
                    cell_region = row_region[:, :, :, start_w:end_w]
                    output[:, :, i, j] = cell_region.mean(dim=(2, 3))
                else:
                    # 宽度方向只有一个元素
                    output[:, :, i, j] = row_region[:, :, :, start_w].mean(dim=2)
        else:
            # 高度方向只有一个元素
            row_slice = input[:, :, start_h, :]  # (N, C, W_in)
            
            for j in range(W_out):
                start_w = j * W_in // W_out
                end_w = ((j + 1) * W_in + W_out - 1) // W_out
                end_w = end_w if end_w < W_in else W_in
                
                if end_w > start_w:
                    output[:, :, i, j] = row_slice[:, :, start_w:end_w].mean(dim=2)
                else:
                    output[:, :, i, j] = row_slice[:, :, start_w]
    
    return output


def adaptive_avg_pool3d(input: TN, output_size: tuple[int, int, int] | int) -> TN:
    r"""对输入张量应用3D自适应平均池化。
    
    自适应池化会根据输入尺寸和目标输出尺寸自动计算池化核大小和步长，
    确保输出尺寸始终为指定的output_size。
    
    参数:
        input (TN): 输入张量，形状为 (N, C, D_in, H_in, W_in)
        output_size (tuple[int, int, int] | int): 目标输出尺寸 (D_out, H_out, W_out) 或单个整数（立方体输出）
        
    返回:
        TN: 池化后的张量，形状为 (N, C, D_out, H_out, W_out)
        
    形状转换:
        - 输入: (N, C, D_in, H_in, W_in)
        - 输出: (N, C, D_out, H_out, W_out)
        
    计算逻辑:
        对于每个输出位置(d, i, j)，计算对应的输入区域并取平均值：
        - stride_d = D_in / D_out, stride_h = H_in / H_out, stride_w = W_in / W_out
        - start_d = floor(d * stride_d), end_d = ceil((d + 1) * stride_d)
        - start_h = floor(i * stride_h), end_h = ceil((i + 1) * stride_h)
        - start_w = floor(j * stride_w), end_w = ceil((j + 1) * stride_w)
        
    示例::
    
        >>> # 输入为8x8x8，输出为4x4x4
        >>> input = adnn.randn(2, 3, 8, 8, 8)
        >>> output = adaptive_avg_pool3d(input, (4, 4, 4))
        >>> print(output.shape)  # (2, 3, 4, 4, 4)
        
        >>> # 输出为1x1x1（全局平均池化）
        >>> output = adaptive_avg_pool3d(input, 1)
        >>> print(output.shape)  # (2, 3, 1, 1, 1)
        
    注意:
        - 与标准avg_pool3d不同，不需要指定kernel_size和stride
        - 输出尺寸固定为output_size，不受输入尺寸影响
        - 常用于3D卷积网络的全局池化，如视频分析、医学图像处理
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 5:
        raise ValueError(f"Expected 5D tensor for input, but got {input.ndim}D tensor")
    
    # 处理output_size参数
    if isinstance(output_size, int):
        D_out, H_out, W_out = output_size, output_size, output_size
    elif isinstance(output_size, (tuple, list)) and len(output_size) == 3:
        D_out, H_out, W_out = output_size
        if not all(isinstance(x, int) and x > 0 for x in (D_out, H_out, W_out)):
            raise ValueError(f"output_size elements must be positive integers, got {output_size}")
    else:
        raise ValueError(f"output_size must be int or tuple of three ints, got {output_size}")
    
    N, C, D_in, H_in, W_in = input.shape
    
    if D_in == D_out and H_in == H_out and W_in == W_out:
        # 输入输出尺寸相同，直接返回
        return input.clone()
    
    # 创建输出张量
    output = zeros((N, C, D_out, H_out, W_out), dtype=input.dtype, device=input.device)
    
    # 优化版本：使用层向量化策略
    # 对每一层（深度）输出，预先提取深度方向的区域，然后在高宽方向循环
    for d in range(D_out):
        # 计算深度方向的起始和结束索引
        start_d = d * D_in // D_out
        end_d = ((d + 1) * D_in + D_out - 1) // D_out
        end_d = end_d if end_d < D_in else D_in
        
        if end_d > start_d:
            # 深度方向有多个元素，提取整个深度区域
            depth_region = input[:, :, start_d:end_d, :, :]  # (N, C, d_size, H_in, W_in)
            
            # 在高宽方向循环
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
            # 深度方向只有一个元素
            depth_slice = input[:, :, start_d, :, :]  # (N, C, H_in, W_in)
            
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
    
    return output


def adaptive_max_pool1d(input: TN, output_size: int, return_indices: bool = False) -> TN | tuple[TN, TN]:
    r"""对输入张量应用1D自适应最大池化。
    
    自适应池化会根据输入尺寸和目标输出尺寸自动计算池化核大小和步长，
    确保输出尺寸始终为指定的output_size。
    
    参数:
        input (TN): 输入张量，形状为 (N, C, L_in)
        output_size (int): 目标输出长度
        return_indices (bool, optional): 是否返回最大值的索引。默认值: False
        
    返回:
        TN 或 tuple(TN, TN): 池化后的张量，形状为 (N, C, output_size)
            如果 return_indices 为 True，则返回 (output, indices)
            
    形状转换:
        - 输入: (N, C, L_in)
        - 输出: (N, C, output_size)
        
    计算逻辑:
        对于每个输出位置i，计算对应的输入区域[start, end]，然后取最大值：
        - stride = L_in / output_size
        - kernel_size = ceil(stride)
        - start = floor(i * stride)
        - end = min(start + kernel_size, L_in)
        
    示例::
    
        >>> # 输入长度为8，输出长度为3
        >>> input = adnn.randn(2, 3, 8)
        >>> output = adaptive_max_pool1d(input, 3)
        >>> print(output.shape)  # (2, 3, 3)
        
        >>> # 返回索引
        >>> output, indices = adaptive_max_pool1d(input, 3, return_indices=True)
        >>> print(indices.shape)  # (2, 3, 3)
        
    注意:
        - 与标准max_pool1d不同，不需要指定kernel_size和stride
        - 输出尺寸固定为output_size，不受输入尺寸影响
        - 返回的indices可用于adaptive_max_pool1d的逆操作
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 3:
        raise ValueError(f"Expected 3D tensor for input, but got {input.ndim}D tensor")
    
    if not isinstance(output_size, int) or output_size <= 0:
        raise ValueError(f"output_size must be a positive integer, got {output_size}")
    
    N, C, L_in = input.shape
    L_out = output_size
    
    if L_in == L_out:
        # 输入输出尺寸相同，直接返回
        if return_indices:
            # 返回0到L_in-1的索引
            indices = arange(L_in, dtype='int64', device=input.device).reshape(1, 1, L_in).broadcast_to((N, C, L_in))
            return input.clone(), indices
        return input.clone()
    
    # 创建输出张量
    output = zeros((N, C, L_out), dtype=input.dtype, device=input.device)
    if return_indices:
        indices = zeros((N, C, L_out), dtype='int64', device=input.device)
    
    # 对每个输出位置计算对应的输入区域并取最大值
    for i in range(L_out):
        # 计算当前输出位置对应的输入起始和结束索引
        # 使用PyTorch的算法: start = floor(i * L_in / L_out), end = ceil((i+1) * L_in / L_out)
        start = i * L_in // L_out
        end = ((i + 1) * L_in + L_out - 1) // L_out  # 整数ceil运算
        end = end if end < L_in else L_in
        
        if end > start:
            region = input[:, :, start:end]
            max_result = region.max(dim=2)
            output[:, :, i] = max_result.values
            if return_indices:
                # 找到最大值的索引（在原始输入中的位置）
                max_idx = region.argmax(dim=2)
                indices[:, :, i] = max_idx + start
        else:
            # 当start == end时，复制单个元素
            output[:, :, i] = input[:, :, start]
            if return_indices:
                indices[:, :, i] = start
    
    if return_indices:
        return output, indices
    return output


def adaptive_max_pool2d(input: TN, output_size: tuple[int, int] | int, return_indices: bool = False) -> TN | tuple[TN, TN]:
    r"""对输入张量应用2D自适应最大池化。
    
    自适应池化会根据输入尺寸和目标输出尺寸自动计算池化核大小和步长，
    确保输出尺寸始终为指定的output_size。
    
    参数:
        input (TN): 输入张量，形状为 (N, C, H_in, W_in)
        output_size (tuple[int, int] | int): 目标输出尺寸 (H_out, W_out) 或单个整数（正方形输出）
        return_indices (bool, optional): 是否返回最大值的索引。默认值: False
        
    返回:
        TN 或 tuple(TN, TN): 池化后的张量，形状为 (N, C, H_out, W_out)
            如果 return_indices 为 True，则返回 (output, indices)
            indices的形状为 (N, C, H_out, W_out)，存储的是flatten后的索引
            
    形状转换:
        - 输入: (N, C, H_in, W_in)
        - 输出: (N, C, H_out, W_out)
        
    计算逻辑:
        对于每个输出位置(i, j)，计算对应的输入区域并取最大值：
        - stride_h = H_in / H_out, stride_w = W_in / W_out
        - start_h = floor(i * stride_h), end_h = ceil((i + 1) * stride_h)
        - start_w = floor(j * stride_w), end_w = ceil((j + 1) * stride_w)
        
    示例::
    
        >>> # 输入为32x32，输出为7x7
        >>> input = adnn.randn(2, 3, 32, 32)
        >>> output = adaptive_max_pool2d(input, (7, 7))
        >>> print(output.shape)  # (2, 3, 7, 7)
        
        >>> # 返回索引
        >>> output, indices = adaptive_max_pool2d(input, (7, 7), return_indices=True)
        >>> print(indices.shape)  # (2, 3, 7, 7)
        
    注意:
        - 与标准max_pool2d不同，不需要指定kernel_size和stride
        - 输出尺寸固定为output_size，不受输入尺寸影响
        - 返回的indices是flatten后的索引，可用于max_unpool2d
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 4:
        raise ValueError(f"Expected 4D tensor for input, but got {input.ndim}D tensor")
    
    # 处理output_size参数
    if isinstance(output_size, int):
        H_out, W_out = output_size, output_size
    elif isinstance(output_size, (tuple, list)) and len(output_size) == 2:
        H_out, W_out = output_size
        if not (isinstance(H_out, int) and isinstance(W_out, int) and H_out > 0 and W_out > 0):
            raise ValueError(f"output_size elements must be positive integers, got {output_size}")
    else:
        raise ValueError(f"output_size must be int or tuple of two ints, got {output_size}")
    
    N, C, H_in, W_in = input.shape
    
    if H_in == H_out and W_in == W_out:
        # 输入输出尺寸相同，直接返回
        if return_indices:
            indices = arange(H_in * W_in, dtype='int64', device=input.device).reshape(1, 1, H_in, W_in).broadcast_to((N, C, H_in, W_in))
            return input.clone(), indices
        return input.clone()
    
    # 创建输出张量
    output = zeros((N, C, H_out, W_out), dtype=input.dtype, device=input.device)
    if return_indices:
        indices = zeros((N, C, H_out, W_out), dtype='int64', device=input.device)
    
    # 优化版本：使用行向量化策略
    # 对每一行输出，预先提取高度方向的区域，然后在列方向循环
    for i in range(H_out):
        # 计算高度方向的起始和结束索引
        start_h = i * H_in // H_out
        end_h = ((i + 1) * H_in + H_out - 1) // H_out
        end_h = end_h if end_h < H_in else H_in
        
        if end_h > start_h:
            # 高度方向有多个元素，提取整行区域
            row_region = input[:, :, start_h:end_h, :]  # (N, C, h_size, W_in)
            
            # 对每一列输出位置计算最大值
            for j in range(W_out):
                start_w = j * W_in // W_out
                end_w = ((j + 1) * W_in + W_out - 1) // W_out
                end_w = end_w if end_w < W_in else W_in
                
                if end_w > start_w:
                    # 提取子区域并计算最大值
                    cell_region = row_region[:, :, :, start_w:end_w]
                    cell_reshaped = cell_region.reshape(N, C, -1)
                    max_result = cell_reshaped.max(dim=2)
                    output[:, :, i, j] = max_result.values
                    if return_indices:
                        max_idx = cell_reshaped.argmax(dim=2)
                        max_idx_data = max_idx._array
                        idx_h_data = max_idx_data // (end_w - start_w) + start_h
                        idx_w_data = max_idx_data % (end_w - start_w) + start_w
                        indices[:, :, i, j] = idx_h_data * W_in + idx_w_data
                else:
                    # 宽度方向只有一个元素
                    col_region = row_region[:, :, :, start_w]
                    max_result = col_region.max(dim=2)
                    output[:, :, i, j] = max_result.values
                    if return_indices:
                        max_idx = col_region.argmax(dim=2)
                        indices[:, :, i, j] = (max_idx._array + start_h) * W_in + start_w
        else:
            # 高度方向只有一个元素
            row_slice = input[:, :, start_h, :]  # (N, C, W_in)
            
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
    
    if return_indices:
        return output, indices
    return output


def adaptive_max_pool3d(input: TN, output_size: tuple[int, int, int] | int, return_indices: bool = False) -> TN | tuple[TN, TN]:
    r"""对输入张量应用3D自适应最大池化。
    
    自适应池化会根据输入尺寸和目标输出尺寸自动计算池化核大小和步长，
    确保输出尺寸始终为指定的output_size。
    
    参数:
        input (TN): 输入张量，形状为 (N, C, D_in, H_in, W_in)
        output_size (tuple[int, int, int] | int): 目标输出尺寸 (D_out, H_out, W_out) 或单个整数（立方体输出）
        return_indices (bool, optional): 是否返回最大值的索引。默认值: False
        
    返回:
        TN 或 tuple(TN, TN): 池化后的张量，形状为 (N, C, D_out, H_out, W_out)
            如果 return_indices 为 True，则返回 (output, indices)
            indices的形状为 (N, C, D_out, H_out, W_out)，存储的是flatten后的索引
            
    形状转换:
        - 输入: (N, C, D_in, H_in, W_in)
        - 输出: (N, C, D_out, H_out, W_out)
        
    计算逻辑:
        对于每个输出位置(d, i, j)，计算对应的输入区域并取最大值：
        - stride_d = D_in / D_out, stride_h = H_in / H_out, stride_w = W_in / W_out
        - start_d = floor(d * stride_d), end_d = ceil((d + 1) * stride_d)
        - start_h = floor(i * stride_h), end_h = ceil((i + 1) * stride_h)
        - start_w = floor(j * stride_w), end_w = ceil((j + 1) * stride_w)
        
    示例::
    
        >>> # 输入为8x8x8，输出为4x4x4
        >>> input = adnn.randn(2, 3, 8, 8, 8)
        >>> output = adaptive_max_pool3d(input, (4, 4, 4))
        >>> print(output.shape)  # (2, 3, 4, 4, 4)
        
        >>> # 返回索引
        >>> output, indices = adaptive_max_pool3d(input, (4, 4, 4), return_indices=True)
        >>> print(indices.shape)  # (2, 3, 4, 4, 4)
        
    注意:
        - 与标准max_pool3d不同，不需要指定kernel_size和stride
        - 输出尺寸固定为output_size，不受输入尺寸影响
        - 返回的indices是flatten后的索引
    """
    if not isinstance(input, TN):
        raise TypeError(f"Expected input type to be TN tensor, but received type: {type(input)}")
    
    if input.ndim != 5:
        raise ValueError(f"Expected 5D tensor for input, but got {input.ndim}D tensor")
    
    # 处理output_size参数
    if isinstance(output_size, int):
        D_out, H_out, W_out = output_size, output_size, output_size
    elif isinstance(output_size, (tuple, list)) and len(output_size) == 3:
        D_out, H_out, W_out = output_size
        if not all(isinstance(x, int) and x > 0 for x in (D_out, H_out, W_out)):
            raise ValueError(f"output_size elements must be positive integers, got {output_size}")
    else:
        raise ValueError(f"output_size must be int or tuple of three ints, got {output_size}")
    
    N, C, D_in, H_in, W_in = input.shape
    
    if D_in == D_out and H_in == H_out and W_in == W_out:
        # 输入输出尺寸相同，直接返回
        if return_indices:
            indices = arange(D_in * H_in * W_in, dtype='int64', device=input.device).reshape(1, 1, D_in, H_in, W_in).broadcast_to((N, C, D_in, H_in, W_in))
            return input.clone(), indices
        return input.clone()
    
    # 创建输出张量
    output = zeros((N, C, D_out, H_out, W_out), dtype=input.dtype, device=input.device)
    if return_indices:
        indices = zeros((N, C, D_out, H_out, W_out), dtype='int64', device=input.device)
    
    # 优化版本：使用层向量化策略
    # 对每一层（深度）输出，预先提取深度方向的区域，然后在高宽方向循环
    for d in range(D_out):
        # 计算深度方向的起始和结束索引
        start_d = d * D_in // D_out
        end_d = ((d + 1) * D_in + D_out - 1) // D_out
        end_d = end_d if end_d < D_in else D_in
        
        if end_d > start_d:
            # 深度方向有多个元素，提取整个深度区域
            depth_region = input[:, :, start_d:end_d, :, :]  # (N, C, d_size, H_in, W_in)
            
            # 在高宽方向循环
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
            # 深度方向只有一个元素
            depth_slice = input[:, :, start_d, :, :]  # (N, C, H_in, W_in)
            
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
    
    if return_indices:
        return output, indices
    return output


