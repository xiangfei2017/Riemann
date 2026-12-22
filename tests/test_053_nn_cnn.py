#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
adnn nn.conv 卷积和池化函数测试脚本

测试脚本文件名：test_051_nn_cnn.py
存在tests目录下，可以作为独立脚本运行，也可以被pytest调用测试

参考tests\test_005_shape_operations.py里的测试框架、测试统计输出代码

对1D、2D、3D场景，各设计一个测试用例，每个测试用例里用nn模块里的模块构建一个基本的卷积网络，
其中包括1个卷积层、1个ReLU激活函数层、1个池化层、1个展平层、1个全连接层、1个输出层、1个交叉熵损失函数层

每个用例包含两个子用例，分别使用Max池化和均值池化

每个子用例均要比较adnn的网络和torch的网络，二者输入数据一样，网络结构完全一样，
比较前向函数结果值和权重参数的反向跟踪梯度

测试代码结构清晰、简洁，重复代码设计为函数以便重用
"""

import sys
import os
import time
import inspect
import math
import numpy as np
import pytest
from typing import Tuple, Dict, Any


# 导入adnn模块
try:
    import adnn
    # 从rm.cuda获取cupy引用和CUDA可用性
    CUDA_AVAILABLE = adnn.cuda.CUPY_AVAILABLE
    cp = adnn.cuda.cp
    from adnn.nn import (
        Conv1d, Conv2d, Conv3d, 
        MaxPool1d, MaxPool2d, MaxPool3d, 
        AvgPool1d, AvgPool2d, AvgPool3d,
        ReLU,Linear, CrossEntropyLoss
    )
except ImportError as e:
    print(f"无法导入adnn模块: {e}")
    print("请确保项目路径设置正确")
    sys.exit(1)

# 尝试导入PyTorch进行比较
try:
    import torch
    import torch.nn as tnn
    TORCH_AVAILABLE = True
    if torch.cuda.is_available():
        print("PyTorch CUDA可用")
    else:
        print("PyTorch CUDA不可用")
except ImportError:
    print("警告: 无法导入PyTorch，将只测试adnn的形状操作函数")
    TORCH_AVAILABLE = False


class Colors:
    """终端颜色类"""
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

# 清屏函数
def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

class StatisticsCollector:
    """测试统计类"""
    
    def __init__(self):
        self.function_stats = {}
        self.current_function = None
        self.function_start_time = None
        self.total_tests = 0
        self.total_passed = 0
        self.total_start_time = time.time()
    
    def start_function(self, func_name: str):
        """开始测试一个函数"""
        self.current_function = func_name
        self.function_start_time = time.time()
        if func_name not in self.function_stats:
            self.function_stats[func_name] = {
                'total': 0,
                'passed': 0,
                'failed': 0,
                'time': 0,
                'details': []
            }
        print(f"\n{Colors.HEADER}测试 {func_name}{Colors.ENDC}")
    
    def end_function(self):
        """结束测试一个函数"""
        if self.current_function and self.function_start_time:
            elapsed = time.time() - self.function_start_time
            self.function_stats[self.current_function]['time'] = elapsed
            self.function_start_time = None
            self.current_function = None
    
    def add_result(self, test_name: str, passed: bool, details: str = ""):
        """添加测试结果"""
        if self.current_function:
            stats = self.function_stats[self.current_function]
            stats['total'] += 1
            self.total_tests += 1
            
            if passed:
                stats['passed'] += 1
                self.total_passed += 1
                status = f"{Colors.OKGREEN}通过{Colors.ENDC}"
            else:
                stats['failed'] += 1
                status = f"{Colors.FAIL}失败{Colors.ENDC}"
            
            stats['details'].append({
                'name': test_name,
                'passed': passed,
                'details': details
            })
            
            print(f"  {test_name}: {status}")
            if details:
                print(f"    详情: {details}")
    
    def print_summary(self):
        # 计算列宽 - 分别计算表头和数据的宽度需求
        headers = ['用例名', '通过/总数', '通过率', '耗时(秒)']
        header_widths = [self._get_display_width(h) for h in headers]
        
        # 为数据列单独计算宽度需求
        data_widths = [0, 0, 0, 0]
        for func_name, stats in self.function_stats.items():
            data_widths[0] = max(data_widths[0], self._get_display_width(func_name))
            data_widths[1] = max(data_widths[1], len(f"{stats['passed']}/{stats['total']}"))
            data_widths[2] = max(data_widths[2], len(f"{stats['passed']/stats['total']*100:.1f}%"))
            data_widths[3] = max(data_widths[3], len(f"{stats['time']:.4f}"))
        
        # 结合表头和数据宽度确定最终列宽
        col_widths = [
            max(header_widths[0], data_widths[0]) + 6,  # 增加4个空格（原来是+2）
            max(header_widths[1], data_widths[1]) + 4,
            max(header_widths[2], data_widths[2]) + 8,
            max(header_widths[3], data_widths[3]) + 4
        ]

        """打印测试汇总"""
        total_time = time.time() - self.total_start_time
        total_pass_rate = (self.total_passed / self.total_tests * 100) if self.total_tests > 0 else 0
        
        print(f"\n{Colors.HEADER}{'='*sum(col_widths)}{Colors.ENDC}")
        print(f"{Colors.HEADER}测试汇总{Colors.ENDC}")
        print(f"{Colors.HEADER}{'='*sum(col_widths)}{Colors.ENDC}")
        
        # 打印总体统计
        print(f"总测试数: {self.total_tests}")
        print(f"通过数: {self.total_passed}")
        print(f"失败数: {self.total_tests - self.total_passed}")
        print(f"总通过率: {total_pass_rate:.1f}%")
        print(f"总耗时: {total_time:.4f}秒")
        
        print(f"\n{Colors.HEADER}各函数测试详情{Colors.ENDC}")
        print(f"{'-'*sum(col_widths)}")
                
        # 打印表头 - 精确计算每个标题的填充
        header_line = ""
        for i, header in enumerate(headers):
            header_width = self._get_display_width(header)
            padding = col_widths[i] - header_width
            header_line += header + " " * padding
        print(header_line)
        print(f"{'-'*sum(col_widths)}")
        
        # 打印数据行 - 精确计算每个值的填充
        for func_name, stats in self.function_stats.items():
            pass_rate = stats['passed'] / stats['total'] * 100
            color = Colors.OKGREEN if pass_rate == 100 else Colors.WARNING if pass_rate >= 80 else Colors.FAIL
            
            # 计算每个字段的显示宽度并添加适当的填充
            func_name_display = func_name
            func_name_width = self._get_display_width(func_name_display)
            func_name_padding = col_widths[0] - func_name_width
            
            pass_total_display = f"{stats['passed']}/{stats['total']}"
            pass_total_width = len(pass_total_display)  # 纯ASCII，直接用len
            pass_total_padding = col_widths[1] - pass_total_width
            
            # 通过率字段包含颜色代码，但显示宽度只计算实际文本
            pass_rate_display = f"{pass_rate:.1f}%"
            pass_rate_width = len(pass_rate_display)  # 纯ASCII，直接用len
            pass_rate_padding = col_widths[2] - pass_rate_width
            
            time_display = f"{stats['time']:.4f}"
            time_width = len(time_display)  # 纯ASCII，直接用len
            time_padding = col_widths[3] - time_width
            
            # 构建完整的行
            print(
                f"{func_name_display}{' ' * func_name_padding}" +
                f"{pass_total_display}{' ' * pass_total_padding}" +
                f"{color}{pass_rate_display}{' ' * pass_rate_padding}{Colors.ENDC}" +
                f"{time_display}{' ' * time_padding}"
            )
        
        print("="*sum(col_widths))
    
    def _get_display_width(self, text):
        """计算字符串的显示宽度，中文字符算2个宽度，英文字符算1个宽度"""
        width = 0
        for char in text:
            if '\u4e00' <= char <= '\u9fff':
                width += 2
            else:
                width += 1
        return width
    
    def _ljust_display_width(self, text, width):
        """按显示宽度左对齐字符串，中文字符算2个宽度"""
        display_width = self._get_display_width(text)
        if display_width >= width:
            return text
        padding = width - display_width
        return text + " " * padding
    
    def _ljust_with_color(self, text, width, color_code):
        """按显示宽度左对齐字符串，支持颜色代码"""
        # 先计算纯文本的显示宽度
        text_display_width = self._get_display_width(text)
        
        if text_display_width >= width:
            # 如果文本宽度已经足够，直接返回带颜色的文本
            return f"{color_code}{text}{Colors.ENDC}"
        
        # 计算需要的填充空格数
        padding = width - text_display_width
        
        # 在添加颜色代码之前添加填充
        return f"{color_code}{text}{' ' * padding}{Colors.ENDC}"


# ==================== 网络定义 ====================

# 1D卷积网络 - 确保adnn和PyTorch网络结构完全一致
class AdnnCNN1D(adnn.nn.Module):
    """adnn 1D卷积网络"""
    def __init__(self, pool_type='max'):
        super().__init__()
        # 使用与PyTorch完全相同的层参数
        self.conv1 = Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.relu = ReLU()
        if pool_type == 'max':
            self.pool = MaxPool1d(kernel_size=2, stride=2)
        else:
            self.pool = AvgPool1d(kernel_size=2, stride=2)
        
        # 计算展平后的特征维度：输入长度50 -> 卷积后50 -> 池化后25
        self.flatten_size = 16 * 25  # out_channels * pooled_length
        self.fc1 = Linear(self.flatten_size, 64)
        self.relu_fc = ReLU()  # 添加激活函数，增加非线性表达能力
        self.fc2 = Linear(64, 10)  # 10分类
        self.criterion = CrossEntropyLoss()
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.flatten(1)  # 展平除batch维外的所有维度
        x = self.fc1(x)
        x = self.relu_fc(x)  # 添加非线性激活
        x = self.fc2(x)
        return x


class TorchCNN1D(tnn.Module):
    """PyTorch 1D卷积网络 - 与adnn网络结构完全一致"""
    def __init__(self, pool_type='max'):
        super().__init__()
        # 使用与adnn完全相同的层参数
        self.conv1 = tnn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.relu = tnn.ReLU()
        if pool_type == 'max':
            self.pool = tnn.MaxPool1d(kernel_size=2, stride=2)
        else:
            self.pool = tnn.AvgPool1d(kernel_size=2, stride=2)
        
        # 计算展平后的特征维度：输入长度50 -> 卷积后50 -> 池化后25
        self.flatten_size = 16 * 25  # out_channels * pooled_length
        self.fc1 = tnn.Linear(self.flatten_size, 64)
        self.relu_fc = tnn.ReLU()  # 添加激活函数，增加非线性表达能力
        self.fc2 = tnn.Linear(64, 10)
        self.criterion = tnn.CrossEntropyLoss()
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.relu_fc(x)  # 添加非线性激活
        x = self.fc2(x)
        return x


# 2D卷积网络 - 确保adnn和PyTorch网络结构完全一致
class AdnnCNN2D(adnn.nn.Module):
    """adnn 2D卷积网络"""
    def __init__(self, pool_type='max'):
        super().__init__()
        # 使用与PyTorch完全相同的层参数
        self.conv1 = Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.relu = ReLU()
        if pool_type == 'max':
            self.pool = MaxPool2d(kernel_size=2, stride=2)
        else:
            self.pool = AvgPool2d(kernel_size=2, stride=2)
        
        # 计算展平后的特征维度：输入32x32 -> 卷积后32x32 -> 池化后16x16
        self.flatten_size = 16 * 16 * 16  # out_channels * height * width
        self.fc1 = Linear(self.flatten_size, 64)
        self.relu_fc = ReLU()  # 添加激活函数，增加非线性表达能力
        self.fc2 = Linear(64, 10)  # 10分类
        self.criterion = CrossEntropyLoss()
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.flatten(1)  # 展平除batch维外的所有维度
        x = self.fc1(x)
        x = self.relu_fc(x)  # 添加非线性激活
        x = self.fc2(x)
        return x


class TorchCNN2D(tnn.Module):
    """PyTorch 2D卷积网络 - 与adnn网络结构完全一致"""
    def __init__(self, pool_type='max'):
        super().__init__()
        # 使用与adnn完全相同的层参数
        self.conv1 = tnn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.relu = tnn.ReLU()
        if pool_type == 'max':
            self.pool = tnn.MaxPool2d(kernel_size=2, stride=2)
        else:
            self.pool = tnn.AvgPool2d(kernel_size=2, stride=2)
        
        # 计算展平后的特征维度：输入32x32 -> 卷积后32x32 -> 池化后16x16
        self.flatten_size = 16 * 16 * 16  # out_channels * height * width
        self.fc1 = tnn.Linear(self.flatten_size, 64)
        self.relu_fc = tnn.ReLU()  # 添加激活函数，增加非线性表达能力
        self.fc2 = tnn.Linear(64, 10)
        self.criterion = tnn.CrossEntropyLoss()
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.relu_fc(x)  # 添加非线性激活
        x = self.fc2(x)
        return x


# 3D卷积网络 - 确保adnn和PyTorch网络结构完全一致
class AdnnCNN3D(adnn.nn.Module):
    """adnn 3D卷积网络"""
    def __init__(self, pool_type='max'):
        super().__init__()
        # 使用与PyTorch完全相同的层参数
        self.conv1 = Conv3d(in_channels=1, out_channels=8, kernel_size=3, padding=1)
        self.relu = ReLU()
        if pool_type == 'max':
            self.pool = MaxPool3d(kernel_size=2, stride=2)
        else:
            self.pool = AvgPool3d(kernel_size=2, stride=2)
        
        # 计算展平后的特征维度：输入16x16x16 -> 卷积后16x16x16 -> 池化后8x8x8
        self.flatten_size = 8 * 8 * 8 * 8  # out_channels * depth * height * width
        self.fc1 = Linear(self.flatten_size, 32)
        self.relu_fc = ReLU()  # 添加激活函数，增加非线性表达能力
        self.fc2 = Linear(32, 5)  # 5分类
        self.criterion = CrossEntropyLoss()
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.flatten(1)  # 展平除batch维外的所有维度
        x = self.fc1(x)
        x = self.relu_fc(x)  # 添加非线性激活
        x = self.fc2(x)
        return x


class TorchCNN3D(tnn.Module):
    """PyTorch 3D卷积网络 - 与adnn网络结构完全一致"""
    def __init__(self, pool_type='max'):
        super().__init__()
        # 使用与adnn完全相同的层参数
        self.conv1 = tnn.Conv3d(in_channels=1, out_channels=8, kernel_size=3, padding=1)
        self.relu = tnn.ReLU()
        if pool_type == 'max':
            self.pool = tnn.MaxPool3d(kernel_size=2, stride=2)
        else:
            self.pool = tnn.AvgPool3d(kernel_size=2, stride=2)
        
        # 计算展平后的特征维度：输入16x16x16 -> 卷积后16x16x16 -> 池化后8x8x8
        self.flatten_size = 8 * 8 * 8 * 8  # out_channels * depth * height * width
        self.fc1 = tnn.Linear(self.flatten_size, 32)
        self.relu_fc = tnn.ReLU()  # 添加激活函数，增加非线性表达能力
        self.fc2 = tnn.Linear(32, 5)
        self.criterion = tnn.CrossEntropyLoss()
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.relu_fc(x)  # 添加非线性激活
        x = self.fc2(x)
        return x


# ==================== 工具函数 ====================

def copy_weights_torch_to_adnn(torch_layer, adnn_layer, device="cpu"):
    """将PyTorch层的权重复制到adnn层，使用深拷贝避免内存共享"""
    if hasattr(torch_layer, 'weight') and hasattr(adnn_layer, 'weight'):
        # 现在Linear层的权重格式与PyTorch一致，都是 [out_features, in_features]
        if isinstance(torch_layer, tnn.Linear) and isinstance(adnn_layer, Linear):
            torch_weight = torch_layer.weight.detach().cpu().numpy()  # [out_features, in_features]
            # 使用深拷贝创建独立的numpy数组，避免内存共享
            torch_weight_copy = np.array(torch_weight, copy=True)
            # 创建一个新的adnn张量
            if device == "cuda" and CUDA_AVAILABLE:
                # 创建CPU张量，然后移动到CUDA设备
                new_weight_tensor = adnn.tensor(torch_weight_copy, requires_grad=True)
                # 移动到CUDA设备，然后detach_()并设置is_leaf=True
                new_weight_tensor = new_weight_tensor.to(device).detach_()
                new_weight_tensor.requires_grad = True
                # 创建Parameter对象
                new_weight = adnn.nn.Parameter(new_weight_tensor, requires_grad=True)
            else:
                # 创建CPU张量
                new_weight_tensor = adnn.tensor(torch_weight_copy, requires_grad=True)
                # 创建Parameter对象
                new_weight = adnn.nn.Parameter(new_weight_tensor, requires_grad=True)
            # 替换权重
            adnn_layer.weight = new_weight
        else:
            # 对于卷积层，权重格式相同
            torch_weight = torch_layer.weight.detach().cpu().numpy()
            # 使用深拷贝创建独立的numpy数组，避免内存共享
            torch_weight_copy = np.array(torch_weight, copy=True)
            # 创建一个新的adnn张量
            if device == "cuda" and CUDA_AVAILABLE:
                # 创建CPU张量，然后移动到CUDA设备
                new_weight_tensor = adnn.tensor(torch_weight_copy, requires_grad=True)
                # 移动到CUDA设备，然后detach_()并设置is_leaf=True
                new_weight_tensor = new_weight_tensor.to(device).detach_()
                new_weight_tensor.requires_grad = True
                # 创建Parameter对象
                new_weight = adnn.nn.Parameter(new_weight_tensor, requires_grad=True)
            else:
                # 创建CPU张量
                new_weight_tensor = adnn.tensor(torch_weight_copy, requires_grad=True)
                # 创建Parameter对象
                new_weight = adnn.nn.Parameter(new_weight_tensor, requires_grad=True)
            # 替换权重
            adnn_layer.weight = new_weight
    
    if hasattr(torch_layer, 'bias') and hasattr(adnn_layer, 'bias'):
        if torch_layer.bias is not None:
            torch_bias = torch_layer.bias.detach().cpu().numpy()
            # 使用深拷贝创建独立的numpy数组，避免内存共享
            torch_bias_copy = np.array(torch_bias, copy=True)
            # 创建一个新的adnn张量
            if device == "cuda" and CUDA_AVAILABLE:
                # 创建CPU张量，然后移动到CUDA设备
                new_bias_tensor = adnn.tensor(torch_bias_copy, requires_grad=True)
                # 移动到CUDA设备，然后detach_()并设置is_leaf=True
                new_bias_tensor = new_bias_tensor.to(device).detach_()
                new_bias_tensor.requires_grad = True
                # 创建Parameter对象
                new_bias = adnn.nn.Parameter(new_bias_tensor, requires_grad=True)
            else:
                # 创建CPU张量
                new_bias_tensor = adnn.tensor(torch_bias_copy, requires_grad=True)
                # 创建Parameter对象
                new_bias = adnn.nn.Parameter(new_bias_tensor, requires_grad=True)
            # 替换偏置
            adnn_layer.bias = new_bias
        else:
            adnn_layer.register_parameter('bias', None)


def tensor_allclose(adnn_tensor, torch_tensor, rtol=1e-4, atol=1e-6):
    """比较adnn张量和PyTorch张量是否接近"""
    adnn_data = adnn_tensor.detach().cpu().numpy()
    torch_data = torch_tensor.detach().numpy()
    return np.allclose(adnn_data, torch_data, rtol=rtol, atol=atol)


def compare_values(adnn_result, torch_result, atol=1e-6, rtol=1e-6):
    """比较adnn和PyTorch的值是否接近"""
    # 处理None值的情况
    if not TORCH_AVAILABLE:
        # 如果没有PyTorch，只检查adnn结果是否存在
        return adnn_result is not None
    
    if adnn_result is None and torch_result is None:
        return True
    if adnn_result is None or torch_result is None:
        return False
    
    # 处理嵌套元组/列表的情况
    if isinstance(adnn_result, (list, tuple)) and isinstance(torch_result, (list, tuple)):
        if len(adnn_result) != len(torch_result):
            return False
        
        all_passed = True
        for r, t in zip(adnn_result, torch_result):
            if not compare_values(r, t, atol, rtol):
                all_passed = False
                break
        
        return all_passed
    
    # 转换为numpy数组
    try:
        # 处理adnn结果
        adnn_data = adnn_result.detach().cpu().numpy()
        
        # 处理PyTorch结果
        torch_data = torch_result.detach().cpu().numpy()
    except Exception as e:
        print(f"比较值转换错误: {e}")
        return False
    
    # 处理形状不匹配的情况
    try:
        np.testing.assert_allclose(adnn_data, torch_data, rtol=rtol, atol=atol)
        return True
    except AssertionError:
        return False


def compare_gradients(torch_param, adnn_param, name="parameter"):
    """比较PyTorch和adnn参数的梯度"""
    if torch_param.grad is None and adnn_param.grad is None:
        return True, "两个梯度都为None"
    
    if torch_param.grad is None:
        return False, f"PyTorch梯度为None"
    
    # 对于adnn，即使grad为None，也尝试从data.grad获取
    if adnn_param.grad is None:
        return False, f"adnn梯度为None"
    else:
        adnn_grad = adnn_param.grad
    
    # 处理CUDA张量 - torch .cpu() 对 CPU tensor 就是 self-return
    torch_grad = torch_param.grad.detach().cpu().numpy()
    
    adnn_grad_data = adnn_grad.detach().cpu().numpy()
    
    # 确保adnn_grad_data是numpy数组
    if not isinstance(adnn_grad_data, np.ndarray):
        try:
            adnn_grad_data = np.array(adnn_grad_data)
        except Exception as e:
            return False, f"无法转换adnn梯度为numpy数组: {e}"
    
    close_result = np.allclose(torch_grad, adnn_grad_data, rtol=1e-4, atol=1e-6)
    diff = np.abs(torch_grad - adnn_grad_data).max()
    
    return close_result, f"梯度差异: {diff:.6f}"


def compare_network(adnn_net, torch_net, input_data, targets, pool_type, network_type, stats, device="cpu"):
    """测试adnn网络与PyTorch网络的比较"""
    def record_and_check(test_name, passed, details=""):
        stats.add_result(test_name, passed, details)
        assert passed, f"{test_name}: {details}"

    # 确保网络在正确的设备上初始化
    # 先创建新的网络实例，确保它们在正确的设备上
    if network_type == "1D":
        adnn_net = AdnnCNN1D(pool_type=pool_type)
        torch_net = TorchCNN1D(pool_type=pool_type)
    elif network_type == "2D":
        adnn_net = AdnnCNN2D(pool_type=pool_type)
        torch_net = TorchCNN2D(pool_type=pool_type)
    elif network_type == "3D":
        adnn_net = AdnnCNN3D(pool_type=pool_type)
        torch_net = TorchCNN3D(pool_type=pool_type)
    
    # 将网络移动到指定设备
    if device == "cuda":
        if CUDA_AVAILABLE:
            # 先移动整个网络
            adnn_net.to(device)
            # 再确保所有层都移动到CUDA设备
            adnn_net.conv1.to(device)
            adnn_net.fc1.to(device)
            adnn_net.fc2.to(device)
            # 确保池化层也移动到CUDA设备
            adnn_net.pool.to(device)
        if torch.cuda.is_available():
            torch_net.to(device)
    
    # 复制权重，确保两个网络参数完全一致
    copy_weights_torch_to_adnn(torch_net.conv1, adnn_net.conv1, device=device)
    copy_weights_torch_to_adnn(torch_net.fc1, adnn_net.fc1, device=device)
    copy_weights_torch_to_adnn(torch_net.fc2, adnn_net.fc2, device=device)
    
    # 确保输入数据完全一致：使用深拷贝创建独立的numpy数组，避免内存共享
    input_data_copy = np.array(input_data, copy=True)
    adnn_input = adnn.tensor(input_data_copy, requires_grad=True, device=device)
    torch_input = torch.tensor(input_data_copy, requires_grad=True, device=device if device == "cuda" and torch.cuda.is_available() else "cpu")
    
    # 确保目标数据完全一致：使用深拷贝创建独立的numpy数组，避免内存共享
    targets_copy = np.array(targets, copy=True)
    adnn_targets = adnn.tensor(targets_copy, device=device)
    torch_targets = torch.tensor(targets_copy, dtype=torch.long, device=device if device == "cuda" and torch.cuda.is_available() else "cpu")
    
    # 验证输入张量形状一致
    input_shape_match = adnn_input.shape == torch_input.shape
    record_and_check(f"网络比较 {network_type} {pool_type.upper()}池化-{device}-输入形状", input_shape_match,
                    f"adnn: {adnn_input.shape}, PyTorch: {torch_input.shape}")
    
    # 前向传播
    adnn_output = adnn_net(adnn_input)
    torch_output = torch_net(torch_input)
    
    # 比较前向传播结果
    forward_close = compare_values(adnn_output, torch_output)
    record_and_check(f"网络比较 {network_type} {pool_type.upper()}池化-{device}-前向传播", forward_close,
                    f"输出形状: adnn={adnn_output.shape}, torch={torch_output.shape}")
    
    # 计算损失
    adnn_loss = adnn_net.criterion(adnn_output, adnn_targets)
    torch_loss = torch_net.criterion(torch_output, torch_targets)
    
    # 比较损失
    loss_close = compare_values(adnn_loss, torch_loss)
    record_and_check(f"网络比较 {network_type} {pool_type.upper()}池化-{device}-损失计算", loss_close,
                    f"损失值: adnn={adnn_loss.item():.6f}, torch={torch_loss.item():.6f}")
    
    # 执行完整的梯度测试，无论设备类型
    # 反向传播
    adnn_loss.backward()
    torch_loss.backward()
    
    # 比较梯度
    gradient_tests_passed = 0
    gradient_tests_total = 0
    
    # 比较conv1梯度
    gradient_tests_total += 2
    conv1_weight_close, conv1_weight_msg = compare_gradients(torch_net.conv1.weight, adnn_net.conv1.weight, "conv1.weight")
    record_and_check(f"网络比较 {network_type} {pool_type.upper()}池化-{device}-conv1.weight梯度", conv1_weight_close, conv1_weight_msg)
    if conv1_weight_close:
        gradient_tests_passed += 1
    
    if torch_net.conv1.bias is not None:
        conv1_bias_close, conv1_bias_msg = compare_gradients(torch_net.conv1.bias, adnn_net.conv1.bias, "conv1.bias")
        record_and_check(f"网络比较 {network_type} {pool_type.upper()}池化-{device}-conv1.bias梯度", conv1_bias_close, conv1_bias_msg)
        if conv1_bias_close:
            gradient_tests_passed += 1
    
    # 比较fc1梯度
    gradient_tests_total += 2
    fc1_weight_close, fc1_weight_msg = compare_gradients(torch_net.fc1.weight, adnn_net.fc1.weight, "fc1.weight")
    record_and_check(f"网络比较 {network_type} {pool_type.upper()}池化-{device}-fc1.weight梯度", fc1_weight_close, fc1_weight_msg)
    if fc1_weight_close:
        gradient_tests_passed += 1
    
    fc1_bias_close, fc1_bias_msg = compare_gradients(torch_net.fc1.bias, adnn_net.fc1.bias, "fc1.bias")
    record_and_check(f"网络比较 {network_type} {pool_type.upper()}池化-{device}-fc1.bias梯度", fc1_bias_close, fc1_bias_msg)
    if fc1_bias_close:
        gradient_tests_passed += 1
    
    # 比较fc2梯度
    gradient_tests_total += 2
    fc2_weight_close, fc2_weight_msg = compare_gradients(torch_net.fc2.weight, adnn_net.fc2.weight, "fc2.weight")
    record_and_check(f"网络比较 {network_type} {pool_type.upper()}池化-{device}-fc2.weight梯度", fc2_weight_close, fc2_weight_msg)
    if fc2_weight_close:
        gradient_tests_passed += 1
    
    fc2_bias_close, fc2_bias_msg = compare_gradients(torch_net.fc2.bias, adnn_net.fc2.bias, "fc2.bias")
    record_and_check(f"网络比较 {network_type} {pool_type.upper()}池化-{device}-fc2.bias梯度", fc2_bias_close, fc2_bias_msg)
    if fc2_bias_close:
        gradient_tests_passed += 1
    
    # 梯度总体通过率
    gradient_pass_rate = gradient_tests_passed / gradient_tests_total * 100
    record_and_check(f"网络比较 {network_type} {pool_type.upper()}池化-{device}-梯度总体", gradient_pass_rate >= 90,
                    f"梯度通过率: {gradient_pass_rate:.1f}% ({gradient_tests_passed}/{gradient_tests_total})")


# ==================== 测试函数 ====================

def test_cnn_1d(stats=None):
    """测试1D卷积网络"""
    # 如果没有传入stats实例，创建一个（用于pytest调用）
    if stats is None:
        stats = StatisticsCollector()
    
    stats.start_function("1D卷积网络")
    
    # 设置随机种子确保可重现性
    np.random.seed(42)
    
    # 测试数据（只生成一次）
    batch_size = 4
    input_length = 50
    input_data = np.random.randn(batch_size, 1, input_length).astype(np.float32)
    targets = np.random.randint(0, 10, batch_size)
    
    print(f"输入数据形状: {input_data.shape}")
    print(f"目标: {targets}")
    print(f"输入数据范围: [{input_data.min():.6f}, {input_data.max():.6f}]")
    print()
    
    pool_types = ['max', 'avg']
    devices = ["cpu"]
    if CUDA_AVAILABLE and torch.cuda.is_available():
        devices.append("cuda")
    
    for pool_type in pool_types:
        for device in devices:
            print(f"测试1D {pool_type.upper()}池化 - {device}...")
            
            # 直接进行网络比较
            print(f"  直接比较adnn网络与PyTorch网络...")
            adnn_net = AdnnCNN1D(pool_type=pool_type)
            torch_net = TorchCNN1D(pool_type=pool_type)
            compare_network(adnn_net, torch_net, input_data, targets, pool_type, "1D", stats, device=device)
            
    stats.end_function()


def test_cnn_2d(stats=None):
    """测试2D卷积网络"""
    # 如果没有传入stats实例，创建一个（用于pytest调用）
    if stats is None:
        stats = StatisticsCollector()
    
    stats.start_function("2D卷积网络")
    
    try:
        # 设置随机种子确保可重现性
        np.random.seed(42)
        
        # 测试数据
        batch_size = 4
        input_shape = (3, 32, 32)  # 3通道，32x32图像
        input_data = np.random.randn(batch_size, *input_shape).astype(np.float32)
        targets = np.random.randint(0, 10, batch_size)
        
        print(f"输入数据形状: {input_data.shape}")
        print(f"目标: {targets}")
        print(f"输入数据范围: [{input_data.min():.6f}, {input_data.max():.6f}]")
        print()
        
        pool_types = ['max', 'avg']
        devices = ["cpu"]
        if CUDA_AVAILABLE and torch.cuda.is_available():
            devices.append("cuda")
        
        for pool_type in pool_types:
            for device in devices:
                print(f"测试2D {pool_type.upper()}池化 - {device}...")
                
                # 修复：直接进行网络比较，避免重复使用PyTorch网络
                print(f"  直接比较adnn网络与PyTorch网络...")
                adnn_net = AdnnCNN2D(pool_type=pool_type)
                torch_net = TorchCNN2D(pool_type=pool_type)
                compare_network(adnn_net, torch_net, input_data, targets, pool_type, "2D", stats, device=device)
                
    finally:
        stats.end_function()


def test_cnn_3d(stats=None):
    """测试3D卷积网络"""
    # 如果没有传入stats实例，创建一个（用于pytest调用）
    if stats is None:
        stats = StatisticsCollector()
    
    stats.start_function("3D卷积网络")
    
    try:
        # 设置随机种子确保可重现性
        np.random.seed(42)
        
        # 测试数据（只生成一次）
        batch_size = 2  # 3D数据内存占用较大，减小batch size
        input_shape = (1, 16, 16, 16)  # 1通道，16x16x16体积
        input_data = np.random.randn(batch_size, *input_shape).astype(np.float32)
        targets = np.random.randint(0, 5, batch_size)
        
        print(f"输入数据形状: {input_data.shape}")
        print(f"目标: {targets}")
        print(f"输入数据范围: [{input_data.min():.6f}, {input_data.max():.6f}]")
        print()
        
        pool_types = ['max', 'avg']
        devices = ["cpu"]
        if CUDA_AVAILABLE and torch.cuda.is_available():
            devices.append("cuda")
        
        for pool_type in pool_types:
            for device in devices:
                print(f"测试3D {pool_type.upper()}池化 - {device}...")
                
                # 修复：直接进行网络比较，避免重复使用PyTorch网络
                print(f"  直接比较adnn网络与PyTorch网络...")
                adnn_net = AdnnCNN3D(pool_type=pool_type)
                torch_net = TorchCNN3D(pool_type=pool_type)
                compare_network(adnn_net, torch_net, input_data, targets, pool_type, "3D", stats, device=device)
                
    finally:
        stats.end_function()


# ==================== 卷积模块接口对齐测试 ====================

def test_conv_module_interface_and_initialization():
    """三个卷积模块的签名、属性、表示和初始化范围与 PyTorch 对齐。"""
    for name in ('Conv1d', 'Conv2d', 'Conv3d'):
        adnn_class = getattr(adnn.nn, name)
        torch_class = getattr(tnn, name)
        adnn_params = list(inspect.signature(adnn_class).parameters.values())
        torch_params = list(inspect.signature(torch_class).parameters.values())
        assert [(p.name, p.default, p.kind) for p in adnn_params] == [
            (p.name, p.default, p.kind) for p in torch_params
        ]
        assert list(inspect.signature(adnn_class.forward).parameters) == ['self', 'input']

        kwargs = dict(in_channels=4, out_channels=6, kernel_size=3, groups=2)
        adnn_layer = adnn_class(**kwargs, dtype=np.float64)
        torch_layer = torch_class(**kwargs, dtype=torch.float64)
        for attr in ('in_channels', 'out_channels', 'kernel_size', 'stride', 'padding',
                     'dilation', 'groups', 'padding_mode', 'transposed', 'output_padding'):
            assert getattr(adnn_layer, attr) == getattr(torch_layer, attr)
        assert repr(adnn_layer) == repr(torch_layer)
        assert adnn_layer.weight.shape == tuple(torch_layer.weight.shape)
        assert adnn_layer.bias.shape == tuple(torch_layer.bias.shape)

        fan_in = math.prod(adnn_layer.weight.shape[1:])
        bound = 1 / math.sqrt(fan_in)
        weight = adnn_layer.weight.detach().numpy()
        bias = adnn_layer.bias.detach().numpy()
        assert np.all(np.isfinite(weight)) and np.max(np.abs(weight)) <= bound
        assert np.all(np.isfinite(bias)) and np.max(np.abs(bias)) <= bound

        previous_weight = weight.copy()
        adnn_layer.reset_parameters()
        reset_weight = adnn_layer.weight.detach().numpy()
        assert not np.array_equal(previous_weight, reset_weight)
        assert np.max(np.abs(reset_weight)) <= bound

        adnn_no_bias = adnn_class(4, 6, 3, bias=False)
        torch_no_bias = torch_class(4, 6, 3, bias=False)
        assert adnn_no_bias.bias is None
        assert repr(adnn_no_bias) == repr(torch_no_bias)
        assert list(adnn_no_bias.state_dict()) == list(torch_no_bias.state_dict())


def test_conv_module_constructor_validation():
    """非法 groups、padding 和 padding_mode 在构造时即被拒绝。"""
    invalid_cases = (
        dict(in_channels=4, out_channels=6, kernel_size=3, groups=0),
        dict(in_channels=3, out_channels=6, kernel_size=3, groups=2),
        dict(in_channels=4, out_channels=5, kernel_size=3, groups=2),
        dict(in_channels=4, out_channels=6, kernel_size=3, padding='invalid'),
        dict(in_channels=4, out_channels=6, kernel_size=3, padding='same', stride=2),
        dict(in_channels=4, out_channels=6, kernel_size=3, padding_mode='invalid'),
    )
    for name in ('Conv1d', 'Conv2d', 'Conv3d'):
        for kwargs in invalid_cases:
            with pytest.raises(ValueError):
                getattr(adnn.nn, name)(**kwargs)
            with pytest.raises(ValueError):
                getattr(tnn, name)(**kwargs)


def test_conv_module_padding_and_unbatched_gradients():
    """无 batch 输入及各种 padding 的前向和梯度均与 PyTorch 一致。"""
    np.random.seed(20261221)
    cases = (
        ('Conv1d', (2, 9), (2,)),
        ('Conv2d', (2, 6, 7), (2, 3)),
        ('Conv3d', (2, 4, 5, 6), (2, 3, 2)),
    )
    configs = (
        dict(padding='valid'),
        dict(padding='same'),
        dict(padding='same', padding_mode='reflect'),
        dict(padding=1, padding_mode='reflect'),
        dict(padding=1, padding_mode='replicate'),
        dict(padding=1, padding_mode='circular'),
        dict(padding='valid', bias=False),
    )
    for name, input_shape, kernel_size in cases:
        for config in configs:
            adnn_layer = getattr(adnn.nn, name)(
                2, 4, kernel_size, dtype=np.float64, **config
            )
            torch_layer = getattr(tnn, name)(
                2, 4, kernel_size, dtype=torch.float64, **config
            )
            copy_weights_torch_to_adnn(torch_layer, adnn_layer)
            input_data = np.random.randn(*input_shape)
            adnn_input = adnn.tensor(input_data, requires_grad=True)
            torch_input = torch.tensor(input_data, requires_grad=True)
            adnn_output = adnn_layer(input=adnn_input)
            torch_output = torch_layer(input=torch_input)
            assert adnn_output.shape == tuple(torch_output.shape)
            np.testing.assert_allclose(
                adnn_output.detach().numpy(), torch_output.detach().numpy(),
                atol=1e-10, rtol=1e-10
            )

            grad = np.random.randn(*tuple(torch_output.shape))
            (adnn_output * adnn.tensor(grad)).sum().backward()
            (torch_output * torch.tensor(grad)).sum().backward()
            gradient_pairs = [
                (adnn_input.grad, torch_input.grad),
                (adnn_layer.weight.grad, torch_layer.weight.grad),
            ]
            if adnn_layer.bias is not None:
                gradient_pairs.append((adnn_layer.bias.grad, torch_layer.bias.grad))
            for adnn_grad, torch_grad in gradient_pairs:
                np.testing.assert_allclose(
                    adnn_grad.detach().numpy(), torch_grad.detach().numpy(),
                    atol=1e-10, rtol=1e-10
                )


# ==================== 池化模块接口对齐测试 ====================

def _pool_module_cases():
    return (
        ('MaxPool1d', (7,), dict(kernel_size=3, stride=2, padding=1, dilation=1,
                                return_indices=True, ceil_mode=False)),
        ('AvgPool1d', (7,), dict(kernel_size=3, stride=2, padding=1,
                                count_include_pad=False)),
        ('MaxPool2d', (5, 6), dict(kernel_size=(3, 2), stride=(2, 1), padding=(1, 1),
                                  dilation=(2, 1), return_indices=True, ceil_mode=False)),
        ('AvgPool2d', (5, 6), dict(kernel_size=(3, 2), stride=(2, 1), padding=(1, 1),
                                  count_include_pad=False, divisor_override=2)),
        ('MaxPool3d', (4, 5, 6), dict(kernel_size=(2, 3, 2), stride=(2, 1, 2),
                                      padding=(1, 0, 1), dilation=(1, 2, 1),
                                      return_indices=True, ceil_mode=False)),
        ('AvgPool3d', (4, 5, 6), dict(kernel_size=(2, 3, 2), stride=(2, 1, 2),
                                      padding=(1, 0, 1), count_include_pad=False,
                                      divisor_override=2)),
        ('AdaptiveAvgPool1d', (7,), dict(output_size=3)),
        ('AdaptiveMaxPool1d', (7,), dict(output_size=3, return_indices=True)),
        ('AdaptiveAvgPool2d', (5, 6), dict(output_size=(3, 4))),
        ('AdaptiveMaxPool2d', (5, 6), dict(output_size=(3, 4), return_indices=True)),
        ('AdaptiveAvgPool3d', (4, 5, 6), dict(output_size=(2, 3, 4))),
        ('AdaptiveMaxPool3d', (4, 5, 6), dict(output_size=(2, 3, 4), return_indices=True)),
    )


def test_pool_module_interface_and_repr():
    """十二个池化模块的构造、属性、前向签名和表示与 PyTorch 对齐。"""
    attributes = (
        'kernel_size', 'stride', 'padding', 'dilation', 'return_indices',
        'ceil_mode', 'count_include_pad', 'divisor_override', 'output_size',
    )
    for name, _, kwargs in _pool_module_cases():
        adnn_class = getattr(adnn.nn, name)
        torch_class = getattr(tnn, name)
        adnn_params = list(inspect.signature(adnn_class).parameters.values())
        torch_params = list(inspect.signature(torch_class).parameters.values())
        assert [(p.name, p.default, p.kind) for p in adnn_params] == [
            (p.name, p.default, p.kind) for p in torch_params
        ]
        assert list(inspect.signature(adnn_class.forward).parameters) == ['self', 'input']
        assert list(inspect.signature(torch_class.forward).parameters) == ['self', 'input']

        adnn_layer = adnn_class(**kwargs)
        torch_layer = torch_class(**kwargs)
        for attr in attributes:
            if hasattr(torch_layer, attr):
                assert getattr(adnn_layer, attr) == getattr(torch_layer, attr)
        assert repr(adnn_layer) == repr(torch_layer)
        assert list(adnn_layer.state_dict()) == list(torch_layer.state_dict())

    for name in ('MaxPool1d', 'MaxPool2d', 'MaxPool3d'):
        positional_args = (3, None, 0, 1, True, False)
        adnn_layer = getattr(adnn.nn, name)(*positional_args)
        torch_layer = getattr(tnn, name)(*positional_args)
        assert adnn_layer.return_indices is True
        assert adnn_layer.ceil_mode is False
        assert repr(adnn_layer) == repr(torch_layer)

    adnn_avg1d = AvgPool1d([3], [2], [1])
    torch_avg1d = tnn.AvgPool1d([3], [2], [1])
    assert adnn_avg1d.kernel_size == torch_avg1d.kernel_size == (3,)
    assert adnn_avg1d.stride == torch_avg1d.stride == (2,)
    assert adnn_avg1d.padding == torch_avg1d.padding == (1,)


def test_pool_module_forward_and_gradients():
    """十二个池化模块支持关键字调用、无 batch 输入和相同梯度。"""
    np.random.seed(20261221)

    def check_forward(name, input_shape, kwargs):
        adnn_layer = getattr(adnn.nn, name)(**kwargs)
        torch_layer = getattr(tnn, name)(**kwargs)
        input_data = np.random.randn(*input_shape)
        adnn_input = adnn.tensor(input_data, requires_grad=True)
        torch_input = torch.tensor(input_data, requires_grad=True)
        adnn_result = adnn_layer(input=adnn_input)
        torch_result = torch_layer(input=torch_input)
        adnn_values = adnn_result if isinstance(adnn_result, tuple) else (adnn_result,)
        torch_values = torch_result if isinstance(torch_result, tuple) else (torch_result,)
        assert len(adnn_values) == len(torch_values)
        for adnn_value, torch_value in zip(adnn_values, torch_values):
            adnn_array = adnn_value.detach().numpy()
            torch_array = torch_value.detach().numpy()
            assert adnn_array.shape == torch_array.shape
            assert adnn_array.dtype == torch_array.dtype
            np.testing.assert_allclose(
                adnn_array, torch_array, atol=1e-10, rtol=1e-10
            )

        torch_output = torch_values[0]
        if torch_output.requires_grad and torch_output.numel():
            grad = np.random.randn(*tuple(torch_output.shape))
            (adnn_values[0] * adnn.tensor(grad)).sum().backward()
            (torch_output * torch.tensor(grad)).sum().backward()
            np.testing.assert_allclose(
                adnn_input.grad.detach().numpy(), torch_input.grad.detach().numpy(),
                atol=1e-10, rtol=1e-10
            )
        elif torch_output.requires_grad:
            with pytest.raises(RuntimeError):
                adnn_values[0].sum().backward()
            with pytest.raises(RuntimeError):
                torch_output.sum().backward()

    for name, spatial_shape, kwargs in _pool_module_cases():
        check_forward(name, (1, 2, *spatial_shape), kwargs)
        check_forward(name, (2, *spatial_shape), kwargs)

    special_sizes = {1: 0, 2: (None, 2), 3: (2, None, 2)}
    for dims, output_size in special_sizes.items():
        spatial_shape = {1: (7,), 2: (5, 6), 3: (4, 5, 6)}[dims]
        for family in ('Avg', 'Max'):
            name = f'Adaptive{family}Pool{dims}d'
            kwargs = dict(output_size=output_size)
            if family == 'Max':
                kwargs['return_indices'] = True
            check_forward(name, (1, 2, *spatial_shape), kwargs)


def main():
    """主测试函数"""
    print(f"{Colors.HEADER}adnn nn.conv 卷积和池化函数测试{Colors.ENDC}")
    print(f"{Colors.OKCYAN}测试1D、2D和3D卷积网络的前向传播和反向传播{Colors.ENDC}")
    
    # 创建测试统计对象
    stats = StatisticsCollector()
    
    # 运行所有测试
    test_cnn_1d(stats)
    test_cnn_2d(stats)
    test_cnn_3d(stats)
    
    # 打印测试汇总
    stats.print_summary()

if __name__ == "__main__":
    clear_screen()
    main()
