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
Transformer Module for the adnn Library

This module provides Transformer-related components for the adnn library,
including MultiheadAttention, TransformerEncoderLayer, TransformerDecoderLayer,
TransformerEncoder, TransformerDecoder, and Transformer. All components are designed to be
compatible with PyTorch's interface and behavior.

Implemented Classes:
- MultiheadAttention: Multi-head attention mechanism, compatible with torch.nn.MultiheadAttention
- TransformerEncoderLayer: Single layer of Transformer encoder
- TransformerDecoderLayer: Single layer of Transformer decoder
- TransformerEncoder: Stack of N TransformerEncoderLayer layers
- TransformerDecoder: Stack of N TransformerDecoderLayer layers
- Transformer: Complete Transformer model with encoder and decoder
"""

from __future__ import annotations

import math
import copy
from ..core import *
from .module import Module, Parameter, Linear, Dropout, LayerNorm, ModuleList
from .functional import linear, softmax, dropout, relu, gelu
from .activation import ReLU, GELU
from .init import xavier_uniform_, xavier_normal_


def _get_activation_fn(activation):
    if activation == 'relu':
        return relu
    if activation == 'gelu':
        return gelu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}")


def _generate_square_subsequent_mask(sz, device=None, dtype=None):
    mask = full((sz, sz), fill_value=float('-inf'), device=device, dtype=dtype)
    return mask.triu(diagonal=1)


def _detect_is_causal_mask(mask, is_causal, size):
    """在未显式指定提示时，检测形状完全匹配的方形因果掩码。"""
    make_causal = is_causal is True
    if is_causal is None and mask is not None:
        causal_mask = _generate_square_subsequent_mask(
            size, device=mask.device, dtype=mask.dtype
        )
        if mask.shape == causal_mask.shape:
            make_causal = bool((mask == causal_mask).all())
        else:
            make_causal = False
    return make_causal


def _get_seq_len(src, batch_first):
    if src.ndim == 2:
        return src.shape[0]
    return src.shape[1 if batch_first else 0]


class MultiheadAttention(Module):
    """
    多头注意力机制 (Multi-head Attention Mechanism)
    
    实现多头注意力机制，允许模型同时关注来自不同表示子空间的信息。
    接口和行为与 torch.nn.MultiheadAttention 完全一致。
    
    内部结构:
        - in_proj: Q/K/V 输入线性投影
        - 注意力权重计算
        - 应用注意力掩码
        - dropout
        - 计算输出的上下文向量
        - 多头合并
        - out_proj: 输出投影线性投影
        
    前向计算流程:
        1. 将 Query、Key、Value 通过输入投影层得到 q、k、v
        2. 可选：添加 bias_k/bias_v（当 add_bias_kv=True）
        3. 可选：添加零注意力（当 add_zero_attn=True）
        4. 将 q、k、v 分头 reshape: (seq_len, bsz, embed_dim) -> (bsz*num_heads, seq_len, head_dim)
        5. 计算注意力分数：attn_scores = q @ k.T / sqrt(head_dim)
        6. 应用因果掩码（当 is_causal=True）
        7. 应用注意力掩码 attn_mask（如果提供，支持2D/3D）
        8. 应用 key_padding_mask（如果提供，支持bool/float）
        9. 计算 softmax 得到注意力权重，应用 dropout
        10. 计算输出：output = attn_weights @ v
        11. 多头合并: (bsz*num_heads, tgt_len, head_dim) -> (tgt_len, bsz, embed_dim)
        12. 通过输出投影层 out_proj
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        add_bias_kv: bool = False,
        add_zero_attn: bool = False,
        kdim: int | None = None,
        vdim: int | None = None,
        batch_first: bool = False,
        device=None,
        dtype=None
    ):
        """
        初始化 MultiheadAttention 模块
        
        Args:
            embed_dim (int): 输入和输出向量的维度大小，必须能被 num_heads 整除
            num_heads (int): 多头注意力中使用的头部数量，每个头部负责不同的表示子空间
            dropout (float, optional): 训练过程中对注意力权重应用的 dropout 概率，默认为 0.0
            bias (bool, optional): 是否在投影层中添加偏置项，默认为 True
            add_bias_kv (bool, optional): 是否在 key 和 value 序列的末尾添加可学习的偏置项，默认为 False
            add_zero_attn (bool, optional): 是否在注意力权重中添加一列零，默认为 False
            kdim (int, optional): key 向量的维度，默认为 None（使用 embed_dim）
            vdim (int, optional): value 向量的维度，默认为 None（使用 embed_dim）
            batch_first (bool, optional): 输入输出的形状格式，默认为 False（seq_len, batch_size, embed_dim）
            device: 张量设备，默认为 None
            dtype: 张量数据类型，默认为 None
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.bias = bias
        self.add_bias_kv = add_bias_kv
        self.add_zero_attn = add_zero_attn
        self.kdim = kdim if kdim is not None else embed_dim
        self.vdim = vdim if vdim is not None else embed_dim
        self.batch_first = batch_first
        
        if self.embed_dim % self.num_heads != 0:
            raise AssertionError("embed_dim must be divisible by num_heads")
        
        self.head_dim = self.embed_dim // self.num_heads
        
        factory_kwargs = {'device': device, 'dtype': dtype}
        
        self._qkv_same_embed_dim = self.kdim == self.embed_dim and self.vdim == self.embed_dim
        
        if self._qkv_same_embed_dim:
            self.in_proj_weight = Parameter(
                empty((3 * self.embed_dim, self.embed_dim), **factory_kwargs)
            )
            if self.bias:
                self.in_proj_bias = Parameter(empty((3 * self.embed_dim,), **factory_kwargs))
            else:
                self.register_parameter('in_proj_bias', None)
        else:
            self.q_proj_weight = Parameter(
                empty((self.embed_dim, self.embed_dim), **factory_kwargs)
            )
            self.k_proj_weight = Parameter(
                empty((self.embed_dim, self.kdim), **factory_kwargs)
            )
            self.v_proj_weight = Parameter(
                empty((self.embed_dim, self.vdim), **factory_kwargs)
            )
            if self.bias:
                self.q_proj_bias = Parameter(empty((self.embed_dim,), **factory_kwargs))
                self.k_proj_bias = Parameter(empty((self.embed_dim,), **factory_kwargs))
                self.v_proj_bias = Parameter(empty((self.embed_dim,), **factory_kwargs))
            else:
                self.register_parameter('q_proj_bias', None)
                self.register_parameter('k_proj_bias', None)
                self.register_parameter('v_proj_bias', None)
        
        self.out_proj = Linear(self.embed_dim, self.embed_dim, bias=self.bias, **factory_kwargs)
        
        if self.add_bias_kv:
            self.bias_k = Parameter(empty((1, 1, self.embed_dim), **factory_kwargs))
            self.bias_v = Parameter(empty((1, 1, self.embed_dim), **factory_kwargs))
        else:
            self.register_parameter('bias_k', None)
            self.register_parameter('bias_v', None)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """
        重置模型参数 (Reset Model Parameters)
        
        使用均匀分布初始化权重参数，偏置参数初始化为 0。
        初始化范围为 [-sqrt(1/embed_dim), sqrt(1/embed_dim)]。
        """
        if self._qkv_same_embed_dim:
            xavier_uniform_(self.in_proj_weight)
            if self.in_proj_bias is not None:
                self.in_proj_bias._array.fill(0.)
        else:
            xavier_uniform_(self.q_proj_weight)
            xavier_uniform_(self.k_proj_weight)
            xavier_uniform_(self.v_proj_weight)
            if self.q_proj_bias is not None:
                self.q_proj_bias._array.fill(0.)
                self.k_proj_bias._array.fill(0.)
                self.v_proj_bias._array.fill(0.)

        if self.out_proj.bias is not None:
            self.out_proj.bias._array.fill(0.)
        if self.bias_k is not None:
            xavier_normal_(self.bias_k)
            xavier_normal_(self.bias_v)
    
    def forward(
        self,
        query: TN,
        key: TN,
        value: TN,
        key_padding_mask: TN | None = None,
        need_weights: bool = True,
        attn_mask: TN | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False
    ) -> tuple[TN, TN | None]:
        """
        多头注意力前向传播 (Multi-head Attention Forward Pass)
        
        Args:
            query (TN): 查询（Query）张量，用于确定关注哪些位置。
                形状: (seq_len, embed_dim)、(seq_len, batch_size, embed_dim) 或
                (batch_size, seq_len, embed_dim)（batch_first 对无 batch 输入无影响）
            
            key (TN): 键（Key）张量，用于与 query 计算相似度。
                形状: (key_len, batch_size, kdim) 或 (batch_size, key_len, kdim)
            
            value (TN): 值（Value）张量，包含实际要聚合的信息。
                形状: (key_len, batch_size, vdim) 或 (batch_size, key_len, vdim)
            
            key_padding_mask (TN, optional): Key 序列的填充掩码，用于忽略填充的 token。
                形状: 带 batch 时为 (batch_size, key_len)，无 batch 时为 (key_len,)
                填充位置为 True，有效位置为 False，默认为 None
                使用场景: 处理变长序列时，忽略 padding 位置
                
            need_weights (bool, optional): 是否返回注意力权重，默认为 True。
                设为 False 时不返回注意力权重
                
            attn_mask (TN, optional): 注意力掩码，用于控制注意力模式。
                支持两种形状（与PyTorch一致）:
                - 2D: (tgt_len, src_len) - 对所有批次和头部使用相同的掩码
                - 3D: (batch_size * num_heads, tgt_len, src_len) - 对不同批次/头部使用不同掩码
                使用场景: 因果掩码、自定义注意力模式等
                默认为 None
                
            average_attn_weights (bool, optional): 是否对多头的注意力权重进行平均，默认为 True。
                - True: 返回 (batch_size, seq_len, key_len)，各头平均
                - False: 返回 (batch_size, num_heads, seq_len, key_len)，保留各头信息
                
            is_causal (bool, optional): 是否使用因果掩码，用于自回归任务。
                启用后，每个位置只能关注当前和之前的位置（上三角被 mask）。
                使用场景: GPT 等自回归语言模型
                与 PyTorch 模块一致，启用时必须同时提供显式 attn_mask；
                is_causal 声明该掩码具有因果结构
                默认为 False
        
        Returns:
            tuple[TN, TN | None]:
                - attn_output: 注意力输出，形状与 query 相同
                - attn_output_weights: 注意力权重，形状取决于 average_attn_weights 和 need_weights
                    如果 need_weights=False，则返回 None
        """
        if is_causal and attn_mask is None:
            raise RuntimeError("Need attn_mask if specifying the is_causal hint")
        if query.ndim not in (2, 3) or key.ndim != query.ndim or value.ndim != query.ndim:
            raise ValueError(
                "query, key and value must have the same rank and be either 2D or 3D"
            )

        # PyTorch 的无 batch 输入等价于 batch=1，batch_first 对其无影响。
        unbatched = query.ndim == 2
        if unbatched:
            query = query.unsqueeze(1)
            key = key.unsqueeze(1)
            value = value.unsqueeze(1)
            if key_padding_mask is not None:
                if key_padding_mask.ndim != 1:
                    raise AssertionError("Expected unbatched key_padding_mask to be 1D")
                key_padding_mask = key_padding_mask.unsqueeze(0)
        elif self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        if not unbatched and key_padding_mask is not None and key_padding_mask.ndim != 2:
            raise AssertionError("Expected batched key_padding_mask to be 2D")

        tgt_len, bsz, embed_dim = query.shape
        src_len = key.shape[0]
        if embed_dim != self.embed_dim:
            raise ValueError(f"Expected query embedding dimension {self.embed_dim}, got {embed_dim}")
        if key.shape != (src_len, bsz, self.kdim):
            raise ValueError(
                f"Expected key shape {(src_len, bsz, self.kdim)}, got {key.shape}"
            )
        if value.shape != (src_len, bsz, self.vdim):
            raise ValueError(
                f"Expected value shape {(src_len, bsz, self.vdim)}, got {value.shape}"
            )

        q, k, v = self._in_proj_qkv(query, key, value)
        
        if self.add_bias_kv:
            k = concatenate([k, self.bias_k.expand(1, bsz, self.embed_dim)], dim=0)
            v = concatenate([v, self.bias_v.expand(1, bsz, self.embed_dim)], dim=0)
            if key_padding_mask is not None:
                key_padding_mask = concatenate(
                    [key_padding_mask, zeros((bsz, 1), dtype=key_padding_mask.dtype, device=key_padding_mask.device)],
                    dim=1
                )
            src_len += 1  # 更新src_len
        
        if self.add_zero_attn:
            k = concatenate([k, zeros((1, bsz, self.embed_dim), dtype=k.dtype, device=k.device)], dim=0)
            v = concatenate([v, zeros((1, bsz, self.embed_dim), dtype=v.dtype, device=v.device)], dim=0)
            if key_padding_mask is not None:
                key_padding_mask = concatenate(
                    [key_padding_mask, zeros((bsz, 1), dtype=key_padding_mask.dtype, device=key_padding_mask.device)],
                    dim=1
                )
            src_len += 1  # 更新src_len

        if attn_mask is not None:
            if attn_mask.dtype != bool and attn_mask.dtype.kind != 'f':
                raise AssertionError("only bool and floating types of attn_mask are supported")
            if attn_mask.ndim == 2:
                expected_shape = (tgt_len, src_len)
            elif attn_mask.ndim == 3:
                expected_shape = (bsz * self.num_heads, tgt_len, src_len)
            else:
                raise ValueError(f"attn_mask must be 2D or 3D, got {attn_mask.ndim}D")
            if attn_mask.shape != expected_shape:
                raise RuntimeError(
                    f"attn_mask has shape {attn_mask.shape}, but should be {expected_shape}"
                )

        if key_padding_mask is not None:
            if key_padding_mask.dtype != bool and key_padding_mask.dtype.kind != 'f':
                raise AssertionError("only bool and floating types of key_padding_mask are supported")
            expected_shape = (bsz, src_len)
            if key_padding_mask.shape != expected_shape:
                raise AssertionError(
                    f"Expected key_padding_mask shape {expected_shape}, got {key_padding_mask.shape}"
                )

        q = q.reshape(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.reshape(-1, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.reshape(-1, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        
        # 计算注意力分数
        attn_scores = q @ k.mT / math.sqrt(self.head_dim)
        
        # 应用因果掩码：直接在attn_scores上操作，避免创建完整掩码矩阵
        if is_causal:
            attn_scores = attn_scores.view(bsz, self.num_heads, tgt_len, src_len)
            # 创建因果掩码：上三角（不包括对角线）为True，需要被mask
            causal_mask = ones((tgt_len, src_len), dtype=bool, device=attn_scores.device).triu(diagonal=1)
            attn_scores.masked_fill_(causal_mask, float('-inf'))
            attn_scores = attn_scores.view(bsz * self.num_heads, tgt_len, src_len)
        
        # 布尔掩码的 True 表示屏蔽；浮点掩码直接加到注意力分数。
        if attn_mask is not None:
            mask = attn_mask.unsqueeze(0) if attn_mask.ndim == 2 else attn_mask
            if attn_mask.dtype == bool:
                attn_scores.masked_fill_(mask, float('-inf'))
            else:
                attn_scores += mask
        
        if key_padding_mask is not None:
            # 支持bool或float类型的key_padding_mask
            attn_scores = attn_scores.view(bsz, self.num_heads, tgt_len, src_len)
            if key_padding_mask.dtype == bool:
                # bool类型：使用masked_fill_
                attn_scores.masked_fill_(
                    key_padding_mask.unsqueeze((1, 2)),
                    float('-inf')
                )
            else:
                # float类型：直接加到attn_scores上（与attn_mask处理方式一致）
                attn_scores += key_padding_mask.unsqueeze((1, 2))
            attn_scores = attn_scores.view(bsz * self.num_heads, tgt_len, src_len)
        
        if need_weights:
            # 需要返回权重时，计算完整的注意力权重矩阵并保存
            attn_weights = softmax(attn_scores, dim=-1)
            attn_weights = dropout(attn_weights, p=self.dropout, training=self.training)
            
            attn_output = attn_weights @ v
            
            # 处理返回的权重形状
            attn_output_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
            if average_attn_weights:
                attn_output_weights = attn_output_weights.mean(dim=1)
        else:
            # 不需要权重时，只省略返回权重的整形，不额外构造返回值
            attn_weights = softmax(attn_scores, dim=-1)
            attn_weights = dropout(attn_weights, p=self.dropout, training=self.training)
            
            attn_output = attn_weights @ v
            attn_output_weights = None
        
        attn_output = attn_output.transpose(0, 1).reshape(tgt_len, bsz, self.embed_dim)
        attn_output = self.out_proj(attn_output)
        
        if unbatched:
            attn_output = attn_output.squeeze(1)
            if attn_output_weights is not None:
                attn_output_weights = attn_output_weights.squeeze(0)
        elif self.batch_first:
            attn_output = attn_output.transpose(0, 1)

        return attn_output, attn_output_weights
    
    def _in_proj_qkv(self, query, key, value):
        """
        对 Query、Key、Value 进行线性投影 (Linear Projection for Q, K, V)
        
        当 query=key=value 且 _qkv_same_embed_dim=True 时，使用单次矩阵乘法优化，
        然后通过切片得到 q、k、v，提高计算效率。
        
        Args:
            query (TN): 查询张量
            key (TN): 键张量
            value (TN): 值张量
            
        Returns:
            tuple[TN, TN, TN]: 投影后的 q、k、v 张量
        """
        if self._qkv_same_embed_dim and query is key and key is value:
            projected = linear(query, self.in_proj_weight, self.in_proj_bias)
            q = projected[..., :self.embed_dim]
            k = projected[..., self.embed_dim:2*self.embed_dim]
            v = projected[..., 2*self.embed_dim:]
            return q, k, v
        
        if self._qkv_same_embed_dim:
            q_proj_weight = self.in_proj_weight[:self.embed_dim, :]
            k_proj_weight = self.in_proj_weight[self.embed_dim:2*self.embed_dim, :]
            v_proj_weight = self.in_proj_weight[2*self.embed_dim:, :]
            
            if self.in_proj_bias is not None:
                q_proj_bias = self.in_proj_bias[:self.embed_dim]
                k_proj_bias = self.in_proj_bias[self.embed_dim:2*self.embed_dim]
                v_proj_bias = self.in_proj_bias[2*self.embed_dim:]
            else:
                q_proj_bias = k_proj_bias = v_proj_bias = None
        else:
            q_proj_weight = self.q_proj_weight
            k_proj_weight = self.k_proj_weight
            v_proj_weight = self.v_proj_weight
            
            if self.q_proj_bias is not None:
                q_proj_bias = self.q_proj_bias
                k_proj_bias = self.k_proj_bias
                v_proj_bias = self.v_proj_bias
            else:
                q_proj_bias = k_proj_bias = v_proj_bias = None
        
        q = linear(query, q_proj_weight, q_proj_bias)
        k = linear(key, k_proj_weight, k_proj_bias)
        v = linear(value, v_proj_weight, v_proj_bias)
        
        return q, k, v


class TransformerEncoderLayer(Module):
    """
    Transformer 编码器层 (Transformer Encoder Layer)
    
    实现 Transformer 编码器的单个层，由自注意力机制和前馈网络组成。
    
    内部结构:
        - self_attn: 多头自注意力层 (MultiheadAttention)
        - linear1: 前馈网络第一层线性变换 (d_model -> dim_feedforward)
        - activation: 激活函数（relu、gelu 或自定义一元可调用对象）
        - linear2: 前馈网络第二层线性变换 (dim_feedforward -> d_model)
        - norm1: 第一层的层归一化 (LayerNorm)
        - norm2: 第二层的层归一化 (LayerNorm)
        - dropout: 前馈网络激活后的 dropout
        - dropout1: 自注意力输出的 dropout
        - dropout2: 前馈网络最终输出的 dropout
        
    前向计算流程（两种模式）:
        Post-LN 模式（原始 Transformer 论文）:
            1. 自注意力 -> dropout1 -> 残差连接 -> norm1
            2. 前馈网络 (linear1 -> activation -> dropout -> linear2) -> dropout2 -> 残差连接 -> norm2
            
        Pre-LN 模式（更稳定的训练）:
            1. norm1 -> 自注意力 -> dropout1 -> 残差连接
            2. norm2 -> 前馈网络 (linear1 -> activation -> dropout -> linear2) -> dropout2 -> 残差连接
    """
    
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation=relu,
        layer_norm_eps: float = 1e-05,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
        device=None,
        dtype=None
    ):
        """
        初始化 TransformerEncoderLayer 模块
        
        Args:
            d_model (int): 输入和输出特征的维度大小
            nhead (int): 多头注意力中使用的头部数量
            dim_feedforward (int, optional): 前馈网络中隐藏层的维度大小，默认为 2048
            dropout (float, optional): 训练过程中对各层输出应用的 dropout 概率，默认为 0.1
            activation (str | callable, optional): 字符串 'relu'、'gelu' 或自定义一元可调用对象，默认为 relu
            layer_norm_eps (float, optional): 层归一化中使用的 epsilon 值，默认为 1e-05
            batch_first (bool, optional): 输入输出的形状格式，默认为 False（seq_len, batch_size, d_model）
            norm_first (bool, optional): 是否使用 Pre-LN 模式，默认为 False（Post-LN 模式）
            bias (bool, optional): Linear 和 LayerNorm 层是否学习加性偏置，默认为 True
            device: 张量设备，默认为 None
            dtype: 张量数据类型，默认为 None
        """
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = Dropout(dropout)
        if isinstance(activation, str):
            activation = _get_activation_fn(activation)
        if activation is relu or isinstance(activation, ReLU):
            self.activation_relu_or_gelu = 1
        elif activation is gelu or isinstance(activation, GELU):
            self.activation_relu_or_gelu = 2
        else:
            self.activation_relu_or_gelu = 0
        self.activation = activation
        self.layer_norm_eps = layer_norm_eps
        self.batch_first = batch_first
        self.norm_first = norm_first
        self.bias = bias
        
        factory_kwargs = {'device': device, 'dtype': dtype}
        
        self.self_attn = MultiheadAttention(
            d_model, nhead, dropout=dropout, bias=bias,
            batch_first=batch_first, **factory_kwargs
        )
        
        self.linear1 = Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout1 = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)
        
        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)

        self.dropout2 = Dropout(dropout)
        

    
    def forward(
        self,
        src: TN,
        src_mask: TN | None = None,
        src_key_padding_mask: TN | None = None,
        is_causal: bool = False
    ) -> TN:
        """
        Transformer 编码器层前向传播 (Transformer Encoder Layer Forward Pass)
        
        Args:
            src (TN): 编码器输入序列，形状为 (seq_len, batch_size, d_model) 
                或 (batch_size, seq_len, d_model)（取决于 batch_first）
            src_mask (TN, optional): 自注意力掩码，形状为 (seq_len, seq_len)
                或 (batch_size * nhead, seq_len, seq_len)，默认为 None；不支持 4D 掩码
            src_key_padding_mask (TN, optional): key 序列的填充掩码，
                形状为 (batch_size, seq_len)，默认为 None
            is_causal (bool, optional): 是否使用因果掩码，默认为 False
        
        Returns:
            TN: 编码器层输出，形状与 src 相同
        """
        if self.norm_first:
            src2 = self.norm1(src)
            src2, _ = self.self_attn(
                src2, src2, src2,
                attn_mask=src_mask,
                key_padding_mask=src_key_padding_mask,
                is_causal=is_causal,
                need_weights=False
            )
            src = src + self.dropout1(src2)
            
            src2 = self.norm2(src)
            src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
            src = src + self.dropout2(src2)
        else:
            src2, _ = self.self_attn(
                src, src, src,
                attn_mask=src_mask,
                key_padding_mask=src_key_padding_mask,
                is_causal=is_causal,
                need_weights=False
            )
            src = src + self.dropout1(src2)
            src = self.norm1(src)
            
            src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
            src = src + self.dropout2(src2)
            src = self.norm2(src)
        
        return src


class TransformerDecoderLayer(Module):
    """
    Transformer 解码器层 (Transformer Decoder Layer)
    
    实现 Transformer 解码器的单个层，由自注意力、交叉注意力和前馈网络组成。
    接口和行为与 torch.nn.TransformerDecoderLayer 完全一致。
    
    内部结构:
        - self_attn: 多头自注意力层 (MultiheadAttention)，用于目标序列内部的注意力
        - multihead_attn: 多头交叉注意力层 (MultiheadAttention)，连接解码器和编码器
        - linear1: 前馈网络第一层线性变换 (d_model -> dim_feedforward)
        - activation: 激活函数（relu、gelu 或自定义一元可调用对象）
        - linear2: 前馈网络第二层线性变换 (dim_feedforward -> d_model)
        - norm1: 自注意力的层归一化 (LayerNorm)
        - norm2: 交叉注意力的层归一化 (LayerNorm)
        - norm3: 前馈网络的层归一化 (LayerNorm)
        - dropout: 前馈网络激活后的 dropout
        - dropout1: 自注意力输出的 dropout
        - dropout2: 交叉注意力输出的 dropout
        - dropout3: 前馈网络最终输出的 dropout
        
    前向计算流程（两种模式）:
        Post-LN 模式（原始 Transformer 论文）:
            1. 自注意力 (tgt) -> dropout1 -> 残差连接 -> norm1
            2. 交叉注意力 (tgt, memory, memory) -> dropout2 -> 残差连接 -> norm2
            3. 前馈网络 (linear1 -> activation -> dropout -> linear2) -> dropout3 -> 残差连接 -> norm3
            
        Pre-LN 模式（更稳定的训练）:
            1. norm1 -> 自注意力 (tgt) -> dropout1 -> 残差连接
            2. norm2 -> 交叉注意力 (tgt, memory, memory) -> dropout2 -> 残差连接
            3. norm3 -> 前馈网络 (linear1 -> activation -> dropout -> linear2) -> dropout3 -> 残差连接
    """
    
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation=relu,
        layer_norm_eps: float = 1e-05,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
        device=None,
        dtype=None
    ):
        """
        初始化 TransformerDecoderLayer 模块
        
        Args:
            d_model (int): 输入和输出特征的维度大小
            nhead (int): 多头注意力中使用的头部数量
            dim_feedforward (int, optional): 前馈网络中隐藏层的维度大小，默认为 2048
            dropout (float, optional): 训练过程中对各层输出应用的 dropout 概率，默认为 0.1
            activation (str | callable, optional): 字符串 'relu'、'gelu' 或自定义一元可调用对象，默认为 relu
            layer_norm_eps (float, optional): 层归一化中使用的 epsilon 值，默认为 1e-05
            batch_first (bool, optional): 输入输出的形状格式，默认为 False（seq_len, batch_size, d_model）
            norm_first (bool, optional): 是否使用 Pre-LN 模式，默认为 False（Post-LN 模式）
            bias (bool, optional): Linear 和 LayerNorm 层是否学习加性偏置，默认为 True
            device: 张量设备，默认为 None
            dtype: 张量数据类型，默认为 None
        """
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = Dropout(dropout)
        self.activation = _get_activation_fn(activation) if isinstance(activation, str) else activation
        self.layer_norm_eps = layer_norm_eps
        self.batch_first = batch_first
        self.norm_first = norm_first
        self.bias = bias
        
        factory_kwargs = {'device': device, 'dtype': dtype}
        
        self.self_attn = MultiheadAttention(
            d_model, nhead, dropout=dropout, bias=bias,
            batch_first=batch_first, **factory_kwargs
        )
        
        self.multihead_attn = MultiheadAttention(
            d_model, nhead, dropout=dropout, bias=bias,
            batch_first=batch_first, **factory_kwargs
        )
        
        self.linear1 = Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout1 = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)
        
        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.norm3 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        
        self.dropout2 = Dropout(dropout)
        self.dropout3 = Dropout(dropout)
        

    
    def forward(
        self,
        tgt: TN,
        memory: TN,
        tgt_mask: TN | None = None,
        memory_mask: TN | None = None,
        tgt_key_padding_mask: TN | None = None,
        memory_key_padding_mask: TN | None = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False
    ) -> TN:
        """
        Transformer 解码器层前向传播 (Transformer Decoder Layer Forward Pass)
        
        Args:
            tgt (TN): 解码器输入序列（目标序列），
                形状为 (tgt_len, batch_size, d_model) 或 (batch_size, tgt_len, d_model)
            memory (TN): 编码器输出（记忆），
                形状为 (src_len, batch_size, d_model) 或 (batch_size, src_len, d_model)
            tgt_mask (TN, optional): 自注意力掩码，形状为 (tgt_len, tgt_len)，
                默认为 None
            memory_mask (TN, optional): 交叉注意力掩码，形状为 (tgt_len, src_len)，
                默认为 None
            tgt_key_padding_mask (TN, optional): 目标序列的填充掩码，
                形状为 (batch_size, tgt_len)，默认为 None
            memory_key_padding_mask (TN, optional): 编码器输出的填充掩码，
                形状为 (batch_size, src_len)，默认为 None
            tgt_is_causal (bool, optional): 是否对自注意力使用因果掩码（自回归模式），
                默认为 False
            memory_is_causal (bool, optional): 是否对交叉注意力使用因果掩码，
                默认为 False
        
        Returns:
            TN: 解码器层输出，形状与 tgt 相同
        """
        if self.norm_first:
            tgt2 = self.norm1(tgt)
            tgt2, _ = self.self_attn(
                tgt2, tgt2, tgt2,
                attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask,
                is_causal=tgt_is_causal,
                need_weights=False
            )
            tgt = tgt + self.dropout1(tgt2)
            
            tgt2 = self.norm2(tgt)
            tgt2, _ = self.multihead_attn(
                tgt2, memory, memory,
                attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask,
                is_causal=memory_is_causal,
                need_weights=False
            )
            tgt = tgt + self.dropout2(tgt2)
            
            tgt2 = self.norm3(tgt)
            tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
            tgt = tgt + self.dropout3(tgt2)
        else:
            tgt2, _ = self.self_attn(
                tgt, tgt, tgt,
                attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask,
                is_causal=tgt_is_causal,
                need_weights=False
            )
            tgt = tgt + self.dropout1(tgt2)
            tgt = self.norm1(tgt)
            
            tgt2, _ = self.multihead_attn(
                tgt, memory, memory,
                attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask,
                is_causal=memory_is_causal,
                need_weights=False
            )
            tgt = tgt + self.dropout2(tgt2)
            tgt = self.norm2(tgt)
            
            tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
            tgt = tgt + self.dropout3(tgt2)
            tgt = self.norm3(tgt)
        
        return tgt


def _get_clones(module, N):
    """
    克隆模块 (Clone Module)
    
    创建一个包含 N 个模块克隆的 ModuleList。
    
    Args:
        module: 需要克隆的模块
        N: 克隆的数量
    
    Returns:
        ModuleList: 包含 N 个克隆模块的 ModuleList
    """
    return ModuleList([copy.deepcopy(module) for i in range(N)])


class TransformerEncoder(Module):
    """
    Transformer 编码器 (Transformer Encoder)
    
    由 N 个 TransformerEncoderLayer 层堆叠而成。
    接口和行为与 torch.nn.TransformerEncoder 完全一致。
    
    内部结构:
        - layers: ModuleList，包含 num_layers 个 TransformerEncoderLayer 实例
        - num_layers: 编码器层的数量
        - norm: 可选的最终层归一化 (LayerNorm)
        - enable_nested_tensor: 是否启用嵌套张量优化（adnn 暂不支持，仅接口兼容）
        - use_nested_tensor: 是否实际使用嵌套张量（adnn 不支持，始终为 False）
        - mask_check: 是否进行掩码检查（adnn 暂不支持，仅接口兼容）
        
    前向计算流程:
        1. 将输入 src 依次通过所有 layers（编码器层）
           每个层：output = layer(output, src_mask, src_key_padding_mask, is_causal)
        2. 如果提供了 norm，则对最终输出进行层归一化
    """
    
    def __init__(
        self,
        encoder_layer: 'TransformerEncoderLayer',
        num_layers: int,
        norm: Module | None = None,
        enable_nested_tensor: bool = True,
        mask_check: bool = True
    ):
        """
        初始化 TransformerEncoder 模块
        
        Args:
            encoder_layer (TransformerEncoderLayer): 单个编码器层实例，将被克隆 num_layers 次
            num_layers (int): 编码器层的数量
            norm (Module, optional): 最后的层归一化层，默认为 None
            enable_nested_tensor (bool, optional): 保留用户请求值；adnn 不支持嵌套张量，默认为 True
            mask_check (bool, optional): 是否进行掩码检查（adnn 暂不支持，仅接口兼容），默认为 True
        """
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        # 保留用户配置和公开属性；adnn 不支持嵌套张量，因此始终走普通张量路径。
        self.enable_nested_tensor = enable_nested_tensor
        self.use_nested_tensor = False
        self.mask_check = mask_check
    
    def forward(
        self,
        src: TN,
        mask: TN | None = None,
        src_key_padding_mask: TN | None = None,
        is_causal: bool | None = None
    ) -> TN:
        """
        Transformer 编码器前向传播 (Transformer Encoder Forward Pass)
        
        Args:
            src (TN): 编码器输入序列，形状为 (seq_len, batch_size, d_model)
                或 (batch_size, seq_len, d_model)（取决于 batch_first）
            mask (TN, optional): 源序列的注意力掩码，默认为 None
            src_key_padding_mask (TN, optional): 源序列的填充掩码，默认为 None
            is_causal (bool, optional): 是否使用因果掩码，默认为 None
        
        Returns:
            TN: 编码器输出，形状与 src 相同
        """
        output = src
        seq_len = _get_seq_len(src, self.layers[0].self_attn.batch_first)
        is_causal = _detect_is_causal_mask(mask, is_causal, seq_len)

        for mod in self.layers:
            output = mod(
                output,
                src_mask=mask,
                src_key_padding_mask=src_key_padding_mask,
                is_causal=is_causal
            )
        
        if self.norm is not None:
            output = self.norm(output)
        
        return output


class TransformerDecoder(Module):
    """
    Transformer 解码器 (Transformer Decoder)
    
    由 N 个 TransformerDecoderLayer 层堆叠而成。
    接口和行为与 torch.nn.TransformerDecoder 完全一致。
    
    内部结构:
        - layers: ModuleList，包含 num_layers 个 TransformerDecoderLayer 实例
        - num_layers: 解码器层的数量
        - norm: 可选的最终层归一化 (LayerNorm)
        
    前向计算流程:
        1. 将输入 tgt 依次通过所有 layers（解码器层）
           每个层：
               output = layer(
                   output, memory,
                   tgt_mask, memory_mask,
                   tgt_key_padding_mask, memory_key_padding_mask,
                   tgt_is_causal, memory_is_causal
               )
        2. 如果提供了 norm，则对最终输出进行层归一化
    """
    
    def __init__(
        self,
        decoder_layer: 'TransformerDecoderLayer',
        num_layers: int,
        norm: Module | None = None
    ):
        """
        初始化 TransformerDecoder 模块
        
        Args:
            decoder_layer (TransformerDecoderLayer): 单个解码器层实例，将被克隆 num_layers 次
            num_layers (int): 解码器层的数量
            norm (Module, optional): 最后的层归一化层，默认为 None
        """
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
    
    def forward(
        self,
        tgt: TN,
        memory: TN,
        tgt_mask: TN | None = None,
        memory_mask: TN | None = None,
        tgt_key_padding_mask: TN | None = None,
        memory_key_padding_mask: TN | None = None,
        tgt_is_causal: bool | None = None,
        memory_is_causal: bool = False
    ) -> TN:
        """
        Transformer 解码器前向传播 (Transformer Decoder Forward Pass)
        
        Args:
            tgt (TN): 解码器输入序列（目标序列），
                形状为 (tgt_len, batch_size, d_model) 或 (batch_size, tgt_len, d_model)
            memory (TN): 编码器输出（记忆），
                形状为 (src_len, batch_size, d_model) 或 (batch_size, src_len, d_model)
            tgt_mask (TN, optional): 目标序列的自注意力掩码，默认为 None
            memory_mask (TN, optional): 记忆序列的交叉注意力掩码，默认为 None
            tgt_key_padding_mask (TN, optional): 目标序列的填充掩码，默认为 None
            memory_key_padding_mask (TN, optional): 记忆序列的填充掩码，默认为 None
            tgt_is_causal (bool, optional): 是否对目标序列使用因果掩码，默认为 None
            memory_is_causal (bool, optional): 是否对记忆序列使用因果掩码，默认为 False
        
        Returns:
            TN: 解码器输出，形状与 tgt 相同
        """
        output = tgt
        seq_len = _get_seq_len(tgt, self.layers[0].self_attn.batch_first)
        tgt_is_causal = _detect_is_causal_mask(tgt_mask, tgt_is_causal, seq_len)

        for mod in self.layers:
            output = mod(
                output,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                tgt_is_causal=tgt_is_causal,
                memory_is_causal=memory_is_causal
            )
        
        if self.norm is not None:
            output = self.norm(output)
        
        return output


class Transformer(Module):
    """
    Transformer 模型 (Transformer Model)
    
    实现完整的 Transformer 架构，包含编码器和解码器。
    接口和行为与 torch.nn.Transformer 完全一致。
    
    内部结构:
        - encoder: Transformer 编码器 (TransformerEncoder 模块)
        - decoder: Transformer 解码器 (TransformerDecoder 模块)
        
    前向计算流程:
        1. 将 src 通过 encoder 得到 memory
        2. 将 tgt 和 memory 通过 decoder 得到输出
    """
    
    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation=relu,
        custom_encoder: Module | None = None,
        custom_decoder: Module | None = None,
        layer_norm_eps: float = 1e-05,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
        device=None,
        dtype=None
    ):
        """
        初始化 Transformer 模块
        
        Args:
            d_model (int, optional): 编码器/解码器输入的特征维度，默认为 512
            nhead (int, optional): 多头注意力模型中的头数，默认为 8
            num_encoder_layers (int, optional): 编码器中子编码器层的数量，默认为 6
            num_decoder_layers (int, optional): 解码器中子解码器层的数量，默认为 6
            dim_feedforward (int, optional): 前馈网络模型的维度，默认为 2048
            dropout (float, optional): dropout 值，默认为 0.1
            activation (str | callable, optional): 字符串 'relu'、'gelu' 或自定义一元可调用对象，默认为 relu
            custom_encoder (Module, optional): 自定义编码器，默认为 None
            custom_decoder (Module, optional): 自定义解码器，默认为 None
            layer_norm_eps (float, optional): 层归一化组件中的 eps 值，默认为 1e-05
            batch_first (bool, optional): 输入输出张量是否为 (batch, seq, feature) 格式，默认为 False（seq, batch, feature）
            norm_first (bool, optional): 是否在其他注意力和前馈操作之前执行 LayerNorm，默认为 False（之后）
            bias (bool, optional): Linear 和 LayerNorm 层是否学习加性偏置，默认为 True
            device: 张量设备，默认为 None
            dtype: 张量数据类型，默认为 None
        """
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first
        
        factory_kwargs = {'device': device, 'dtype': dtype}
        
        if custom_encoder is not None:
            self.encoder = custom_encoder
        else:
            encoder_layer = TransformerEncoderLayer(
                d_model, nhead, dim_feedforward, dropout, activation,
                layer_norm_eps, batch_first, norm_first, bias, **factory_kwargs
            )
            encoder_norm = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
            self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)
        
        if custom_decoder is not None:
            self.decoder = custom_decoder
        else:
            decoder_layer = TransformerDecoderLayer(
                d_model, nhead, dim_feedforward, dropout, activation,
                layer_norm_eps, batch_first, norm_first, bias, **factory_kwargs
            )
            decoder_norm = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
            self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm)

        self._reset_parameters()

    def _reset_parameters(self):
        """对全部二维及更高维参数执行 Xavier 均匀分布初始化。"""
        for parameter in self.parameters():
            if parameter.ndim > 1:
                xavier_uniform_(parameter)

    def forward(
        self,
        src: TN,
        tgt: TN,
        src_mask: TN | None = None,
        tgt_mask: TN | None = None,
        memory_mask: TN | None = None,
        src_key_padding_mask: TN | None = None,
        tgt_key_padding_mask: TN | None = None,
        memory_key_padding_mask: TN | None = None,
        src_is_causal: bool | None = None,
        tgt_is_causal: bool | None = None,
        memory_is_causal: bool = False
    ) -> TN:
        """
        Transformer 前向传播 (Transformer Forward Pass)
        
        Args:
            src (TN): 源序列，形状为 (seq_len, batch_size, d_model) 或 (batch_size, seq_len, d_model)
            tgt (TN): 目标序列，形状为 (tgt_len, batch_size, d_model) 或 (batch_size, tgt_len, d_model)
            src_mask (TN, optional): 源序列的注意力掩码，默认为 None
            tgt_mask (TN, optional): 目标序列的注意力掩码，默认为 None
            memory_mask (TN, optional): 编码器输出的注意力掩码，默认为 None
            src_key_padding_mask (TN, optional): 源序列的填充掩码，默认为 None
            tgt_key_padding_mask (TN, optional): 目标序列的填充掩码，默认为 None
            memory_key_padding_mask (TN, optional): 编码器输出的填充掩码，默认为 None
            src_is_causal (bool, optional): 源序列是否使用因果掩码，默认为 None
            tgt_is_causal (bool, optional): 目标序列是否使用因果掩码，默认为 None
            memory_is_causal (bool, optional): 编码器输出是否使用因果掩码，默认为 False
        
        Returns:
            TN: Transformer 输出，形状与 tgt 相同
        """
        is_batched = src.ndim == 3
        if not self.batch_first and src.shape[1] != tgt.shape[1] and is_batched:
            raise RuntimeError("the batch number of src and tgt must be equal")
        elif self.batch_first and src.shape[0] != tgt.shape[0] and is_batched:
            raise RuntimeError("the batch number of src and tgt must be equal")

        if src.shape[-1] != self.d_model or tgt.shape[-1] != self.d_model:
            raise RuntimeError("the feature number of src and tgt must be equal to d_model")

        memory = self.encoder(
            src,
            mask=src_mask,
            src_key_padding_mask=src_key_padding_mask,
            is_causal=src_is_causal
        )
        
        output = self.decoder(
            tgt,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            tgt_is_causal=tgt_is_causal,
            memory_is_causal=memory_is_causal
        )
        
        return output
    
    @staticmethod
    def generate_square_subsequent_mask(sz: int, device=None, dtype=None) -> TN:
        """
        生成后续序列的方形掩码 (Generate Square Subsequent Mask)
        
        生成一个方形掩码，用于自回归解码，防止每个位置关注后面的位置。
        
        Args:
            sz (int): 序列长度
            device: 掩码所在设备，默认为 None
            dtype: 掩码数据类型，默认为 None

        Returns:
            TN: 形状为 (sz, sz) 的掩码矩阵，上三角为 -inf，下三角为 0
        """
        return _generate_square_subsequent_mask(sz, device=device, dtype=dtype)
