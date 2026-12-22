#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
adnn nn.BatchNorm 批量归一化模块测试脚本

测试脚本文件名：test_051_nn_batchnorm.py
存在tests目录下，可以作为独立脚本运行，也可以被pytest调用

参考tests\test_051_nn_cnn.py里的测试框架、测试统计输出代码

对BatchNorm1d、BatchNorm2d、BatchNorm3d三个类模块，各设计一个测试用例，
每个测试用例包含多个子用例，用于覆盖参数组合（训练/评估模式、affine参数、track_running_stats参数等）

每个子用例均要比较adnn的BatchNorm模块和torch的BatchNorm模块，二者输入数据一样，模块参数完全一样，
比较前向函数结果值和权重参数的反向跟踪梯度

测试代码结构清晰、简洁，重复代码设计为函数以便重用
"""

import os
import time
import numpy as np
import pytest
from typing import Tuple, Dict, Any


# 导入adnn库
import adnn
from adnn.nn import BatchNorm1d, BatchNorm2d, BatchNorm3d
from adnn.nn import LayerNorm, RMSNorm
from adnn.nn import MSELoss
from adnn.nn import functional as AF

# 从rm.cuda获取cupy引用和CUDA可用性
CUDA_AVAILABLE = adnn.cuda.CUPY_AVAILABLE
cp = adnn.cuda.cp

import torch
import torch.nn as tnn
import torch.nn.functional as TF

# 设置PyTorch可用性标志
TORCH_AVAILABLE = True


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


# ==================== 工具函数 ====================

def copy_weights_torch_to_adnn(torch_layer, adnn_layer):
    """将PyTorch层的权重复制到adnn层（独立拷贝，不共享内存，不直接访问data属性）"""
    # 复制权重参数（Parameter）：用新的Parameter对象替换，自动处理dtype/设备
    if hasattr(torch_layer, 'weight') and hasattr(adnn_layer, 'weight'):
        if torch_layer.weight is not None:
            old = adnn_layer.weight
            adnn_layer.weight = adnn.Parameter(
                adnn.tensor(torch_layer.weight.detach().numpy(), dtype=old.dtype, device=old.device),
                requires_grad=old.requires_grad,
            )

    # 复制偏置参数（Parameter）
    if hasattr(torch_layer, 'bias') and hasattr(adnn_layer, 'bias'):
        if torch_layer.bias is not None:
            old = adnn_layer.bias
            adnn_layer.bias = adnn.Parameter(
                adnn.tensor(torch_layer.bias.detach().numpy(), dtype=old.dtype, device=old.device),
                requires_grad=old.requires_grad,
            )

    # 复制BatchNorm的运行时统计量（缓冲区，普通TN）：直接构造新张量替换
    for attr in ('running_mean', 'running_var'):
        if hasattr(torch_layer, attr) and hasattr(adnn_layer, attr):
            src = getattr(torch_layer, attr)
            if src is not None:
                old = getattr(adnn_layer, attr)
                setattr(adnn_layer, attr,
                        adnn.tensor(src.detach().numpy(), dtype=old.dtype, device=old.device))


def tensor_allclose(adnn_tensor, torch_tensor, rtol=1e-4, atol=1e-6):
    """比较adnn张量和PyTorch张量是否接近"""
    # 处理adnn结果
    adnn_data = adnn_tensor.detach().cpu().numpy()
    
    # 处理PyTorch结果
    torch_data = torch_tensor.detach().cpu().numpy()
        
    return np.allclose(adnn_data, torch_data, rtol=rtol, atol=atol)


def compare_gradients(torch_param, adnn_param, name="parameter"):
    """比较PyTorch和adnn参数的梯度"""
    if torch_param.grad is None and adnn_param.grad is None:
        return True, "两个梯度都为None"
    
    if torch_param.grad is None or adnn_param.grad is None:
        return False, f"梯度状态不一致: torch={torch_param.grad is not None}, adnn={adnn_param.grad is not None}"
    
    # 处理PyTorch梯度
    if torch_param.grad.is_cuda:
        torch_grad = torch_param.grad.detach().cpu().numpy()
    else:
        torch_grad = torch_param.grad.detach().numpy()
    
    # 处理adnn梯度 - 使用与PyTorch相同的转换方式
    if adnn_param.grad.is_cuda:
        adnn_grad = adnn_param.grad.detach().cpu().numpy()
    else:
        adnn_grad = adnn_param.grad.detach().cpu().numpy()
    
    # 对于CUDA设备，增加容差阈值，因为不同实现之间可能存在细微差异
    if torch_param.grad.is_cuda or adnn_param.grad.is_cuda:
        close_result = np.allclose(torch_grad, adnn_grad, rtol=1e-3, atol=1e-3)
    else:
        close_result = np.allclose(torch_grad, adnn_grad, rtol=1e-4, atol=1e-6)
    
    diff = np.abs(torch_grad - adnn_grad).max()
    
    return close_result, f"梯度差异: {diff:.6f}"


def compare_layer_norm(adnn_ln_class, torch_ln, input_data, test_name, stats, **adnn_ln_kwargs):
    """测试adnn LayerNorm与PyTorch LayerNorm的比较"""
    try:
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE and TORCH_AVAILABLE:
            devices.append("cuda")
        
        for device in devices:
            device_test_name = f"{test_name}-{device}"
            
            # 创建新的adnn LayerNorm层实例，指定设备
            adnn_ln = adnn_ln_class(device=device, **adnn_ln_kwargs)
            
            # 为每个设备测试创建一个新的PyTorch LayerNorm层
            # 获取原始LayerNorm的参数
            normalized_shape = torch_ln.normalized_shape
            eps = torch_ln.eps
            elementwise_affine = torch_ln.elementwise_affine
            
            # 创建新的PyTorch LayerNorm层
            new_torch_ln = tnn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)
            
            # 复制原始PyTorch层的权重和偏置到新层
            if elementwise_affine:
                with torch.no_grad():
                    new_torch_ln.weight.copy_(torch_ln.weight)
                    new_torch_ln.bias.copy_(torch_ln.bias)
            
            # 复制权重，确保两个模块参数完全一致
            copy_weights_torch_to_adnn(new_torch_ln, adnn_ln)
            
            # 确保输入数据完全一致：使用深拷贝创建独立的numpy数组，避免内存共享
            input_data_copy = np.array(input_data, copy=True)
            
            # 创建adnn张量，指定设备
            adnn_input = adnn.tensor(input_data_copy, requires_grad=True, device=device)
            
            # 创建PyTorch张量，指定设备
            torch_input = torch.tensor(input_data_copy, requires_grad=True, device=device)
            new_torch_ln.to(device)
            
            # 将adnn层移动到指定设备
            adnn_ln.to(device)
            
            # 验证输入张量形状一致
            input_shape_match = adnn_input.shape == torch_input.shape
            stats.add_result(f"{device_test_name}-输入形状", input_shape_match,
                            f"adnn: {adnn_input.shape}, PyTorch: {torch_input.shape}")
            
            # 前向传播
            adnn_output = adnn_ln(adnn_input)
            torch_output = new_torch_ln(torch_input)
            
            # 比较输出
            forward_close = tensor_allclose(adnn_output, torch_output, rtol=1e-4, atol=1e-6)
            stats.add_result(f"{device_test_name}-前向传播", forward_close, 
                            f"输出形状: adnn={adnn_output.shape}, torch={torch_output.shape}")
            
            # 计算损失
            target_data = np.random.randn(*adnn_output.shape).astype(np.float32)
            target_rm = adnn.tensor(target_data, device=device)
            target_torch = torch.tensor(target_data, device=device)
            
            adnn_loss = MSELoss()(adnn_output, target_rm)
            torch_loss = tnn.MSELoss()(torch_output, target_torch)
            
            # 比较损失
            loss_close = tensor_allclose(adnn_loss, torch_loss, rtol=1e-4, atol=1e-6)
            stats.add_result(f"{device_test_name}-损失计算", loss_close,
                            f"损失值: adnn={adnn_loss.item():.6f}, torch={torch_loss.item():.6f}")
            
            # 反向传播
            adnn_loss.backward()
            torch_loss.backward()
            
            # 比较梯度
            gradient_tests_passed = 0
            gradient_tests_total = 0
            
            # 比较权重梯度
            if hasattr(adnn_ln, 'weight') and adnn_ln.weight is not None:
                gradient_tests_total += 1
                weight_close, weight_msg = compare_gradients(new_torch_ln.weight, adnn_ln.weight, "weight")
                stats.add_result(f"{device_test_name}-weight梯度", weight_close, weight_msg)
                if weight_close:
                    gradient_tests_passed += 1
            
            # 比较偏置梯度
            if hasattr(adnn_ln, 'bias') and adnn_ln.bias is not None:
                gradient_tests_total += 1
                bias_close, bias_msg = compare_gradients(new_torch_ln.bias, adnn_ln.bias, "bias")
                stats.add_result(f"{device_test_name}-bias梯度", bias_close, bias_msg)
                if bias_close:
                    gradient_tests_passed += 1
            
            # 梯度总体通过率
            if gradient_tests_total > 0:
                gradient_pass_rate = gradient_tests_passed / gradient_tests_total * 100
                stats.add_result(f"{device_test_name}-梯度总体", gradient_pass_rate >= 90,
                                f"梯度通过率: {gradient_pass_rate:.1f}% ({gradient_tests_passed}/{gradient_tests_total})")
        
    except Exception as e:
        stats.add_result(f"{test_name}", False, f"测试异常: {str(e)}")


def compare_rms_norm(adnn_rn_class, torch_rn, input_data, test_name, stats, **adnn_rn_kwargs):
    """测试adnn RMSNorm与PyTorch RMSNorm的比较（仅weight, 无bias）"""
    try:
        devices = ["cpu"]
        if CUDA_AVAILABLE and TORCH_AVAILABLE:
            devices.append("cuda")

        for device in devices:
            device_test_name = f"{test_name}-{device}"

            adnn_rn = adnn_rn_class(device=device, **adnn_rn_kwargs)

            normalized_shape = torch_rn.normalized_shape
            eps = torch_rn.eps
            elementwise_affine = torch_rn.elementwise_affine

            new_torch_rn = tnn.RMSNorm(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)

            if elementwise_affine:
                with torch.no_grad():
                    new_torch_rn.weight.copy_(torch_rn.weight)

            copy_weights_torch_to_adnn(new_torch_rn, adnn_rn)

            input_data_copy = np.array(input_data, copy=True)

            adnn_input = adnn.tensor(input_data_copy, requires_grad=True, device=device)
            torch_input = torch.tensor(input_data_copy, requires_grad=True, device=device)
            new_torch_rn.to(device)
            adnn_rn.to(device)

            stats.add_result(
                f"{device_test_name}-输入形状",
                adnn_input.shape == torch_input.shape,
                f"adnn: {adnn_input.shape}, PyTorch: {torch_input.shape}",
            )

            adnn_output = adnn_rn(adnn_input)
            torch_output = new_torch_rn(torch_input)

            forward_close = tensor_allclose(adnn_output, torch_output, rtol=1e-4, atol=1e-6)
            stats.add_result(
                f"{device_test_name}-前向传播",
                forward_close,
                f"输出形状: adnn={adnn_output.shape}, torch={torch_output.shape}",
            )

            target_data = np.random.randn(*adnn_output.shape).astype(np.float32)
            target_rm = adnn.tensor(target_data, device=device)
            target_torch = torch.tensor(target_data, device=device)

            adnn_loss = MSELoss()(adnn_output, target_rm)
            torch_loss = tnn.MSELoss()(torch_output, target_torch)

            loss_close = tensor_allclose(adnn_loss, torch_loss, rtol=1e-4, atol=1e-6)
            stats.add_result(
                f"{device_test_name}-损失计算",
                loss_close,
                f"损失值: adnn={adnn_loss.item():.6f}, torch={torch_loss.item():.6f}",
            )

            adnn_loss.backward()
            torch_loss.backward()

            gradient_tests_passed = 0
            gradient_tests_total = 0

            if adnn_rn.weight is not None:
                gradient_tests_total += 1
                weight_close, weight_msg = compare_gradients(new_torch_rn.weight, adnn_rn.weight, "weight")
                stats.add_result(f"{device_test_name}-weight梯度", weight_close, weight_msg)
                if weight_close:
                    gradient_tests_passed += 1

            # 检查输入梯度（RMSNorm 唯一的梯度来源）
            input_grad_close, input_grad_msg = compare_gradients(torch_input.grad, adnn_input.grad, "input")
            stats.add_result(f"{device_test_name}-input梯度", input_grad_close, input_grad_msg)
            gradient_tests_total += 1
            if input_grad_close:
                gradient_tests_passed += 1

            if gradient_tests_total > 0:
                gradient_pass_rate = gradient_tests_passed / gradient_tests_total * 100
                stats.add_result(
                    f"{device_test_name}-梯度总体",
                    gradient_pass_rate >= 90,
                    f"梯度通过率: {gradient_pass_rate:.1f}% ({gradient_tests_passed}/{gradient_tests_total})",
                )

    except Exception as e:
        stats.add_result(f"{test_name}", False, f"测试异常: {str(e)}")


def compare_batch_norm(adnn_bn_class, torch_bn, input_data, test_name, stats, mode="train", **adnn_bn_kwargs):
    """测试adnn BatchNorm与PyTorch BatchNorm的比较"""
    try:
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE and TORCH_AVAILABLE:
            devices.append("cuda")
        
        for device in devices:
            device_test_name = f"{test_name}-{device}"
            
            # 创建新的adnn BatchNorm层实例，指定设备
            adnn_bn = adnn_bn_class(device=device, **adnn_bn_kwargs)
            
            # 为每个设备测试创建一个新的PyTorch BatchNorm层，确保状态一致
            # 获取原始PyTorch层的参数
            num_features = torch_bn.num_features
            affine = torch_bn.affine
            track_running_stats = torch_bn.track_running_stats
            
            # 创建新的PyTorch BatchNorm层
            new_torch_bn = tnn.BatchNorm1d(num_features, affine=affine, track_running_stats=track_running_stats) if adnn_bn_class.__name__ == 'BatchNorm1d' else \
                         tnn.BatchNorm2d(num_features, affine=affine, track_running_stats=track_running_stats) if adnn_bn_class.__name__ == 'BatchNorm2d' else \
                         tnn.BatchNorm3d(num_features, affine=affine, track_running_stats=track_running_stats)
            
            # 复制原始PyTorch层的权重和运行时统计量到新层
            if affine:
                with torch.no_grad():
                    new_torch_bn.weight.copy_(torch_bn.weight)
                    new_torch_bn.bias.copy_(torch_bn.bias)
            if track_running_stats:
                new_torch_bn.running_mean.copy_(torch_bn.running_mean)
                new_torch_bn.running_var.copy_(torch_bn.running_var)
            
            # 设置模式
            if mode == "train":
                adnn_bn.train()
                new_torch_bn.train()
            else:
                adnn_bn.eval()
                new_torch_bn.eval()
            
            # 复制权重和运行时统计量到adnn层
            copy_weights_torch_to_adnn(new_torch_bn, adnn_bn)
            
            # 确保输入数据完全一致：使用深拷贝创建独立的numpy数组，避免内存共享
            input_data_copy = np.array(input_data, copy=True)
            
            # 创建adnn张量，指定设备
            adnn_input = adnn.tensor(input_data_copy, requires_grad=True, device=device)
            
            # 创建PyTorch张量，指定设备
            torch_input = torch.tensor(input_data_copy, requires_grad=True, device=device)
            new_torch_bn.to(device)
            
            # 将adnn层移动到指定设备
            adnn_bn.to(device)
            
            # 验证输入张量形状一致
            input_shape_match = adnn_input.shape == torch_input.shape
            stats.add_result(f"{device_test_name}-输入形状", input_shape_match,
                            f"adnn: {adnn_input.shape}, PyTorch: {torch_input.shape}")
            
            # 前向传播
            adnn_output = adnn_bn(adnn_input)
            torch_output = new_torch_bn(torch_input)
            
            # 比较输出
            forward_close = tensor_allclose(adnn_output, torch_output, rtol=1e-4, atol=1e-6)
            stats.add_result(f"{device_test_name}-前向传播", forward_close, 
                            f"输出形状: adnn={adnn_output.shape}, torch={torch_output.shape}")
            
            # 计算损失
            target_data = np.random.randn(*adnn_output.shape).astype(np.float32)
            target_rm = adnn.tensor(target_data, device=device)
            target_torch = torch.tensor(target_data, device=device)
            
            adnn_loss = MSELoss()(adnn_output, target_rm)
            torch_loss = tnn.MSELoss()(torch_output, target_torch)
            
            # 比较损失
            loss_close = tensor_allclose(adnn_loss, torch_loss, rtol=1e-4, atol=1e-6)
            stats.add_result(f"{device_test_name}-损失计算", loss_close,
                            f"损失值: adnn={adnn_loss.item():.6f}, torch={torch_loss.item():.6f}")
            
            # 反向传播
            adnn_loss.backward()
            torch_loss.backward()
            
            # 比较梯度
            gradient_tests_passed = 0
            gradient_tests_total = 0
            
            # 比较权重梯度
            if adnn_bn.weight is not None:
                gradient_tests_total += 1
                weight_close, weight_msg = compare_gradients(new_torch_bn.weight, adnn_bn.weight, "weight")
                stats.add_result(f"{device_test_name}-weight梯度", weight_close, weight_msg)
                if weight_close:
                    gradient_tests_passed += 1
            
            # 比较偏置梯度
            if adnn_bn.bias is not None:
                gradient_tests_total += 1
                bias_close, bias_msg = compare_gradients(new_torch_bn.bias, adnn_bn.bias, "bias")
                stats.add_result(f"{device_test_name}-bias梯度", bias_close, bias_msg)
                if bias_close:
                    gradient_tests_passed += 1
            
            # 梯度总体通过率
            if gradient_tests_total > 0:
                gradient_pass_rate = gradient_tests_passed / gradient_tests_total * 100
                stats.add_result(f"{device_test_name}-梯度总体", gradient_pass_rate >= 90,
                                f"梯度通过率: {gradient_pass_rate:.1f}% ({gradient_tests_passed}/{gradient_tests_total})")
        
    except Exception as e:
        stats.add_result(f"{test_name}", False, f"测试异常: {str(e)}")


# ==================== 测试函数 ====================

def test_batch_norm_1d(stats=None):
    """测试BatchNorm1d模块"""
    # 如果没有传入stats实例，创建一个（用于pytest调用）
    if stats is None:
        stats = StatisticsCollector()
    
    stats.start_function("BatchNorm1d模块")
    
    try:
        # 设置随机种子确保可重现性
        np.random.seed(42)
        
        # 测试参数组合
        test_configs = [
            {"affine": True, "track_running_stats": True, "mode": "train", "desc": "训练模式+affine+跟踪统计"},
            {"affine": True, "track_running_stats": True, "mode": "eval", "desc": "评估模式+affine+跟踪统计"},
            {"affine": False, "track_running_stats": True, "mode": "train", "desc": "训练模式+无affine+跟踪统计"},
            {"affine": True, "track_running_stats": False, "mode": "train", "desc": "训练模式+affine+不跟踪统计"},
        ]
        
        # 测试2D输入 (N, C)
        print("\n测试2D输入 (N, C):")
        batch_size, num_features = 4, 3
        input_data_2d = np.random.randn(batch_size, num_features).astype(np.float32)
        
        for i, config in enumerate(test_configs):
            print(f"  配置{i+1}: {config['desc']}")
            
            # 创建PyTorch的BatchNorm1d
            torch_bn = tnn.BatchNorm1d(num_features, affine=config['affine'], track_running_stats=config['track_running_stats'])
            
            test_name = f"BatchNorm1d-2D-配置{i+1}"
            compare_batch_norm(BatchNorm1d, torch_bn, input_data_2d, test_name, stats, config['mode'], 
                             num_features=num_features, affine=config['affine'], track_running_stats=config['track_running_stats'])
        
        # 测试3D输入 (N, C, L)
        print("\n测试3D输入 (N, C, L):")
        batch_size, num_features, seq_len = 2, 3, 4
        input_data_3d = np.random.randn(batch_size, num_features, seq_len).astype(np.float32)
        
        for i, config in enumerate(test_configs):
            print(f"  配置{i+1}: {config['desc']}")
            
            # 创建PyTorch的BatchNorm1d
            torch_bn = tnn.BatchNorm1d(num_features, affine=config['affine'], track_running_stats=config['track_running_stats'])
            
            test_name = f"BatchNorm1d-3D-配置{i+1}"
            compare_batch_norm(BatchNorm1d, torch_bn, input_data_3d, test_name, stats, config['mode'], 
                             num_features=num_features, affine=config['affine'], track_running_stats=config['track_running_stats'])
            
    finally:
        stats.end_function()


def test_batch_norm_2d(stats=None):
    """测试BatchNorm2d模块"""
    # 如果没有传入stats实例，创建一个（用于pytest调用）
    if stats is None:
        stats = StatisticsCollector()
    
    stats.start_function("BatchNorm2d模块")
    
    try:
        # 设置随机种子确保可重现性
        np.random.seed(42)
        
        # 测试参数组合
        test_configs = [
            {"affine": True, "track_running_stats": True, "mode": "train", "desc": "训练模式+affine+跟踪统计"},
            {"affine": True, "track_running_stats": True, "mode": "eval", "desc": "评估模式+affine+跟踪统计"},
            {"affine": False, "track_running_stats": True, "mode": "train", "desc": "训练模式+无affine+跟踪统计"},
            {"affine": True, "track_running_stats": False, "mode": "train", "desc": "训练模式+affine+不跟踪统计"},
        ]
        
        # 测试4D输入 (N, C, H, W)
        print("\n测试4D输入 (N, C, H, W):")
        batch_size, num_features, height, width = 2, 3, 4, 4
        input_data_4d = np.random.randn(batch_size, num_features, height, width).astype(np.float32)
        
        for i, config in enumerate(test_configs):
            print(f"  配置{i+1}: {config['desc']}")
            
            # 创建PyTorch的BatchNorm2d
            torch_bn = tnn.BatchNorm2d(num_features, affine=config['affine'], track_running_stats=config['track_running_stats'])
            
            test_name = f"BatchNorm2d-4D-配置{i+1}"
            compare_batch_norm(BatchNorm2d, torch_bn, input_data_4d, test_name, stats, config['mode'], 
                             num_features=num_features, affine=config['affine'], track_running_stats=config['track_running_stats'])
            
    finally:
        stats.end_function()


def test_layer_norm(stats=None):
    """测试LayerNorm模块"""
    # 如果没有传入stats实例，创建一个（用于pytest调用）
    if stats is None:
        stats = StatisticsCollector()
    
    stats.start_function("LayerNorm模块")
    
    try:
        # 设置随机种子确保可重现性
        np.random.seed(42)
        
        # 测试参数组合
        test_configs = [
            {"affine": True, "desc": "affine=True"},
            {"affine": False, "desc": "affine=False"},
        ]
        
        # 测试不同输入形状
        print("\n测试不同输入形状:")
        
        # 测试1D输入 (N, D)
        print("  1D输入 (N, D):")
        batch_size, feature_dim = 4, 5
        input_data_1d = np.random.randn(batch_size, feature_dim).astype(np.float32)
        
        for i, config in enumerate(test_configs):
            print(f"    配置{i+1}: {config['desc']}")
            
            # 创建PyTorch的LayerNorm
            torch_ln = tnn.LayerNorm(feature_dim, elementwise_affine=config['affine'])
            
            test_name = f"LayerNorm-1D-配置{i+1}"
            compare_layer_norm(LayerNorm, torch_ln, input_data_1d, test_name, stats, 
                             normalized_shape=feature_dim, affine=config['affine'])
        
        # 测试2D输入 (N, C, L)
        print("\n  2D输入 (N, C, L):")
        batch_size, seq_len, feature_dim = 2, 3, 4
        input_data_2d = np.random.randn(batch_size, seq_len, feature_dim).astype(np.float32)
        
        for i, config in enumerate(test_configs):
            print(f"    配置{i+1}: {config['desc']}")
            
            # 创建PyTorch的LayerNorm
            torch_ln = tnn.LayerNorm((seq_len, feature_dim), elementwise_affine=config['affine'])
            
            test_name = f"LayerNorm-2D-配置{i+1}"
            compare_layer_norm(LayerNorm, torch_ln, input_data_2d, test_name, stats, 
                             normalized_shape=(seq_len, feature_dim), affine=config['affine'])
        
        # 测试3D输入 (N, C, H, W)
        print("\n  3D输入 (N, C, H, W):")
        batch_size, channels, height, width = 2, 3, 4, 4
        input_data_3d = np.random.randn(batch_size, channels, height, width).astype(np.float32)
        
        for i, config in enumerate(test_configs):
            print(f"    配置{i+1}: {config['desc']}")
            
            # 创建PyTorch的LayerNorm
            torch_ln = tnn.LayerNorm((channels, height, width), elementwise_affine=config['affine'])
            
            test_name = f"LayerNorm-3D-配置{i+1}"
            compare_layer_norm(LayerNorm, torch_ln, input_data_3d, test_name, stats, 
                             normalized_shape=(channels, height, width), affine=config['affine'])
            
    finally:
        stats.end_function()


def test_rms_norm(stats=None):
    """测试RMSNorm模块"""
    if stats is None:
        stats = StatisticsCollector()

    stats.start_function("RMSNorm模块")

    try:
        np.random.seed(42)

        test_configs = [
            {"elementwise_affine": True, "desc": "elementwise_affine=True"},
            {"elementwise_affine": False, "desc": "elementwise_affine=False"},
        ]

        # 1D输入 (N, D)
        print("\n  RMSNorm 1D输入 (N, D):")
        batch_size, feature_dim = 4, 5
        input_data_1d = np.random.randn(batch_size, feature_dim).astype(np.float32)

        for i, config in enumerate(test_configs):
            print(f"    配置{i+1}: {config['desc']}")
            torch_rn = tnn.RMSNorm(feature_dim, elementwise_affine=config["elementwise_affine"])
            test_name = f"RMSNorm-1D-配置{i+1}"
            compare_rms_norm(
                RMSNorm, torch_rn, input_data_1d, test_name, stats,
                normalized_shape=feature_dim,
                elementwise_affine=config["elementwise_affine"],
            )

        # 2D输入 (N, C, L) - 对最后两维归一化
        print("\n  RMSNorm 2D输入 (N, C, L):")
        batch_size, seq_len, feature_dim = 2, 3, 4
        input_data_2d = np.random.randn(batch_size, seq_len, feature_dim).astype(np.float32)

        for i, config in enumerate(test_configs):
            print(f"    配置{i+1}: {config['desc']}")
            torch_rn = tnn.RMSNorm((seq_len, feature_dim), elementwise_affine=config["elementwise_affine"])
            test_name = f"RMSNorm-2D-配置{i+1}"
            compare_rms_norm(
                RMSNorm, torch_rn, input_data_2d, test_name, stats,
                normalized_shape=(seq_len, feature_dim),
                elementwise_affine=config["elementwise_affine"],
            )

        # 3D输入 (N, C, H, W) - 对最后三维归一化
        print("\n  RMSNorm 3D输入 (N, C, H, W):")
        batch_size, channels, height, width = 2, 3, 4, 4
        input_data_3d = np.random.randn(batch_size, channels, height, width).astype(np.float32)

        for i, config in enumerate(test_configs):
            print(f"    配置{i+1}: {config['desc']}")
            torch_rn = tnn.RMSNorm((channels, height, width), elementwise_affine=config["elementwise_affine"])
            test_name = f"RMSNorm-3D-配置{i+1}"
            compare_rms_norm(
                RMSNorm, torch_rn, input_data_3d, test_name, stats,
                normalized_shape=(channels, height, width),
                elementwise_affine=config["elementwise_affine"],
            )

    finally:
        stats.end_function()


def test_batch_norm_3d(stats=None):
    """测试BatchNorm3d模块"""
    # 如果没有传入stats实例，创建一个（用于pytest调用）
    if stats is None:
        stats = StatisticsCollector()
    
    stats.start_function("BatchNorm3d模块")
    
    try:
        # 设置随机种子确保可重现性
        np.random.seed(42)
        
        # 测试参数组合
        test_configs = [
            {"affine": True, "track_running_stats": True, "mode": "train", "desc": "训练模式+affine+跟踪统计"},
            {"affine": True, "track_running_stats": True, "mode": "eval", "desc": "评估模式+affine+跟踪统计"},
            {"affine": False, "track_running_stats": True, "mode": "train", "desc": "训练模式+无affine+跟踪统计"},
            {"affine": True, "track_running_stats": False, "mode": "train", "desc": "训练模式+affine+不跟踪统计"},
        ]
        
        # 测试5D输入 (N, C, D, H, W)
        print("\n测试5D输入 (N, C, D, H, W):")
        batch_size, num_features, depth, height, width = 2, 3, 4, 4, 4
        input_data_5d = np.random.randn(batch_size, num_features, depth, height, width).astype(np.float32)
        
        for i, config in enumerate(test_configs):
            print(f"  配置{i+1}: {config['desc']}")
            
            # 创建PyTorch的BatchNorm3d
            torch_bn = tnn.BatchNorm3d(num_features, affine=config['affine'], track_running_stats=config['track_running_stats'])
            
            test_name = f"BatchNorm3d-5D-配置{i+1}"
            compare_batch_norm(BatchNorm3d, torch_bn, input_data_5d, test_name, stats, config['mode'], 
                             num_features=num_features, affine=config['affine'], track_running_stats=config['track_running_stats'])
            
    finally:
        stats.end_function()


def _assert_norm_close(adnn_value, torch_value, atol=1e-10):
    np.testing.assert_allclose(
        adnn_value.detach().numpy(), torch_value.detach().numpy(),
        atol=atol, rtol=atol,
    )


def test_functional_norm_forward_backward_and_jvp():
    """常规数值、反向和前向 AD 与 PyTorch 对齐。"""
    rng = np.random.default_rng(20261222)
    x = rng.standard_normal((2, 3, 4))
    upstream = rng.standard_normal(x.shape)
    weight = rng.standard_normal(4)
    bias = rng.standard_normal(4)

    for name in ('layer_norm', 'rms_norm'):
        adnn_input = adnn.tensor(x, requires_grad=True)
        torch_input = torch.tensor(x, requires_grad=True)
        adnn_weight = adnn.tensor(weight, requires_grad=True)
        torch_weight = torch.tensor(weight, requires_grad=True)
        if name == 'layer_norm':
            adnn_bias = adnn.tensor(bias, requires_grad=True)
            torch_bias = torch.tensor(bias, requires_grad=True)
            adnn_output = AF.layer_norm(adnn_input, [4], adnn_weight, adnn_bias)
            torch_output = TF.layer_norm(torch_input, [4], torch_weight, torch_bias)
        else:
            adnn_output = AF.rms_norm(adnn_input, [4], adnn_weight, eps=1e-5)
            torch_output = TF.rms_norm(torch_input, [4], torch_weight, eps=1e-5)

        _assert_norm_close(adnn_output, torch_output)
        (adnn_output * adnn.tensor(upstream)).sum().backward()
        (torch_output * torch.tensor(upstream)).sum().backward()
        _assert_norm_close(adnn_input.grad, torch_input.grad)
        _assert_norm_close(adnn_weight.grad, torch_weight.grad)
        if name == 'layer_norm':
            _assert_norm_close(adnn_bias.grad, torch_bias.grad)

        tangent = rng.standard_normal(x.shape)
        if name == 'layer_norm':
            adnn_primal, adnn_tangent = adnn.func.jvp(
                lambda value: AF.layer_norm(value, [4], adnn.tensor(weight), adnn.tensor(bias)),
                (adnn.tensor(x),), (adnn.tensor(tangent),),
            )
            torch_primal, torch_tangent = torch.autograd.functional.jvp(
                lambda value: TF.layer_norm(value, [4], torch.tensor(weight), torch.tensor(bias)),
                (torch.tensor(x),), (torch.tensor(tangent),),
            )
        else:
            adnn_primal, adnn_tangent = adnn.func.jvp(
                lambda value: AF.rms_norm(value, [4], eps=1e-5),
                (adnn.tensor(x),), (adnn.tensor(tangent),),
            )
            torch_primal, torch_tangent = torch.autograd.functional.jvp(
                lambda value: TF.rms_norm(value, [4], eps=1e-5),
                (torch.tensor(x),), (torch.tensor(tangent),),
            )
        _assert_norm_close(adnn_primal, torch_primal)
        _assert_norm_close(adnn_tangent, torch_tangent)

    # 六维输入同时覆盖任意空间维度、running stats 和完整仿射。
    x = rng.standard_normal((2, 3, 2, 1, 1, 1))
    upstream = rng.standard_normal(x.shape)
    running_mean = rng.standard_normal(3)
    running_var = rng.random(3) + 0.5
    weight = rng.standard_normal(3)
    bias = rng.standard_normal(3)
    adnn_input = adnn.tensor(x, requires_grad=True)
    torch_input = torch.tensor(x, requires_grad=True)
    adnn_mean = adnn.tensor(running_mean)
    torch_mean = torch.tensor(running_mean)
    adnn_var = adnn.tensor(running_var)
    torch_var = torch.tensor(running_var)
    adnn_weight = adnn.tensor(weight, requires_grad=True)
    torch_weight = torch.tensor(weight, requires_grad=True)
    adnn_bias = adnn.tensor(bias, requires_grad=True)
    torch_bias = torch.tensor(bias, requires_grad=True)
    adnn_output = AF.batch_norm(
        adnn_input, adnn_mean, adnn_var, adnn_weight, adnn_bias,
        training=True, momentum=0.2,
    )
    torch_output = TF.batch_norm(
        torch_input, torch_mean, torch_var, torch_weight, torch_bias,
        training=True, momentum=0.2,
    )
    _assert_norm_close(adnn_output, torch_output)
    _assert_norm_close(adnn_mean, torch_mean)
    _assert_norm_close(adnn_var, torch_var)
    (adnn_output * adnn.tensor(upstream)).sum().backward()
    (torch_output * torch.tensor(upstream)).sum().backward()
    _assert_norm_close(adnn_input.grad, torch_input.grad)
    _assert_norm_close(adnn_weight.grad, torch_weight.grad)
    _assert_norm_close(adnn_bias.grad, torch_bias.grad)

    tangent = rng.standard_normal(x.shape)
    adnn_primal, adnn_tangent = adnn.func.jvp(
        lambda value: AF.batch_norm(
            value, adnn.tensor(running_mean), adnn.tensor(running_var),
            adnn.tensor(weight), adnn.tensor(bias), training=True,
        ),
        (adnn.tensor(x),), (adnn.tensor(tangent),),
    )
    torch_primal, torch_tangent = torch.autograd.functional.jvp(
        lambda value: TF.batch_norm(
            value, torch.tensor(running_mean), torch.tensor(running_var),
            torch.tensor(weight), torch.tensor(bias), training=True,
        ),
        (torch.tensor(x),), (torch.tensor(tangent),),
    )
    _assert_norm_close(adnn_primal, torch_primal)
    _assert_norm_close(adnn_tangent, torch_tangent)


def test_functional_norm_independent_affine():
    """weight 和 bias 可独立缺省，且保留对应梯度。"""
    x = np.arange(6, dtype=np.float64).reshape(2, 3) / 5
    running_mean = np.zeros(3)
    running_var = np.ones(3)
    weight = np.array([2.0, 3.0, 4.0])
    bias = np.array([0.5, -0.5, 1.0])
    for name in ('batch_norm', 'layer_norm'):
        for has_weight, has_bias in ((True, False), (False, True)):
            adnn_weight = adnn.tensor(weight, requires_grad=True) if has_weight else None
            torch_weight = torch.tensor(weight, requires_grad=True) if has_weight else None
            adnn_bias = adnn.tensor(bias, requires_grad=True) if has_bias else None
            torch_bias = torch.tensor(bias, requires_grad=True) if has_bias else None
            if name == 'batch_norm':
                adnn_output = AF.batch_norm(
                    adnn.tensor(x), adnn.tensor(running_mean), adnn.tensor(running_var),
                    adnn_weight, adnn_bias,
                )
                torch_output = TF.batch_norm(
                    torch.tensor(x), torch.tensor(running_mean), torch.tensor(running_var),
                    torch_weight, torch_bias,
                )
            else:
                adnn_output = AF.layer_norm(adnn.tensor(x), [3], adnn_weight, adnn_bias)
                torch_output = TF.layer_norm(torch.tensor(x), [3], torch_weight, torch_bias)
            _assert_norm_close(adnn_output, torch_output)
            adnn_output.sum().backward()
            torch_output.sum().backward()
            if has_weight:
                _assert_norm_close(adnn_weight.grad, torch_weight.grad)
            if has_bias:
                _assert_norm_close(adnn_bias.grad, torch_bias.grad)


def test_functional_rms_norm_default_dtype_and_complex():
    """默认 eps、混合权重 dtype 和复数公式与 PyTorch 对齐。"""
    for dtype, atol in ((np.float32, 1e-7), (np.float64, 1e-12)):
        x = np.full((1, 4), 1e-4, dtype=dtype)
        adnn_output = AF.rms_norm(adnn.tensor(x), [4])
        torch_output = TF.rms_norm(torch.tensor(x), [4])
        assert adnn_output.dtype == torch_output.detach().numpy().dtype
        _assert_norm_close(adnn_output, torch_output, atol=atol)
        assert RMSNorm(4).eps is None

    x = np.array([[1 + 2j, 2 - 1j, 3 + 0.5j]])
    adnn_input = adnn.tensor(x, requires_grad=True)
    torch_input = torch.tensor(x, requires_grad=True)
    adnn_output = AF.rms_norm(adnn_input, [3], eps=1e-5)
    torch_output = TF.rms_norm(torch_input, [3], eps=1e-5)
    _assert_norm_close(adnn_output, torch_output)
    adnn_output.sum().backward(adnn.tensor(1 + 0j, dtype=adnn.complex128))
    torch_output.sum().backward(torch.tensor(1 + 0j, dtype=torch.complex128))
    _assert_norm_close(adnn_input.grad, torch_input.grad)

    x = np.ones((2, 3), dtype=np.float32)
    weight = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    adnn_output = AF.rms_norm(adnn.tensor(x), [3], adnn.tensor(weight))
    with pytest.warns(UserWarning, match='Mismatch dtype'):
        torch_output = TF.rms_norm(torch.tensor(x), [3], torch.tensor(weight))
    assert adnn_output.dtype == adnn.float32
    assert torch_output.dtype == torch.float32
    _assert_norm_close(adnn_output, torch_output, atol=1e-7)


def test_functional_batch_norm_empty_batch():
    """空批次不更新统计量，并保留输入和仿射参数梯度。"""
    x = np.empty((0, 3, 4))
    running_mean = np.arange(3, dtype=np.float64)
    running_var = np.arange(3, dtype=np.float64) + 1
    adnn_input = adnn.tensor(x, requires_grad=True)
    torch_input = torch.tensor(x, requires_grad=True)
    adnn_mean = adnn.tensor(running_mean)
    torch_mean = torch.tensor(running_mean)
    adnn_var = adnn.tensor(running_var)
    torch_var = torch.tensor(running_var)
    adnn_weight = adnn.tensor(np.ones(3), requires_grad=True)
    torch_weight = torch.tensor(np.ones(3), requires_grad=True)
    adnn_bias = adnn.tensor(np.zeros(3), requires_grad=True)
    torch_bias = torch.tensor(np.zeros(3), requires_grad=True)
    adnn_output = AF.batch_norm(
        adnn_input, adnn_mean, adnn_var, adnn_weight, adnn_bias, training=True
    )
    torch_output = TF.batch_norm(
        torch_input, torch_mean, torch_var, torch_weight, torch_bias, training=True
    )
    _assert_norm_close(adnn_output, torch_output)
    _assert_norm_close(adnn_mean, torch_mean)
    _assert_norm_close(adnn_var, torch_var)
    adnn_output.sum().backward()
    torch_output.sum().backward()
    _assert_norm_close(adnn_input.grad, torch_input.grad)
    _assert_norm_close(adnn_weight.grad, torch_weight.grad)
    _assert_norm_close(adnn_bias.grad, torch_bias.grad)


def test_functional_norm_validation_matches_torch():
    """训练边界、形状、dtype 和复数限制与 PyTorch 对齐。"""
    def assert_same_exception(exception_type, adnn_call, torch_call):
        with pytest.raises(exception_type):
            adnn_call()
        with pytest.raises(exception_type):
            torch_call()

    for stats_mode in ('mean', 'var'):
        assert_same_exception(
            ValueError,
            lambda: AF.batch_norm(
                adnn.tensor(np.ones((2, 3))),
                adnn.tensor(np.zeros(3)) if stats_mode == 'mean' else None,
                adnn.tensor(np.ones(3)) if stats_mode == 'var' else None,
                training=True,
            ),
            lambda: TF.batch_norm(
                torch.ones(2, 3),
                torch.zeros(3) if stats_mode == 'mean' else None,
                torch.ones(3) if stats_mode == 'var' else None,
                training=True,
            ),
        )

    assert_same_exception(
        ValueError,
        lambda: AF.batch_norm(adnn.tensor(np.ones((1, 3))), None, None, training=True),
        lambda: TF.batch_norm(torch.ones(1, 3), None, None, training=True),
    )
    assert_same_exception(
        RuntimeError,
        lambda: AF.batch_norm(adnn.tensor(np.ones((2, 3))), None, None, training=False),
        lambda: TF.batch_norm(torch.ones(2, 3), None, None, training=False),
    )

    for adnn_func, torch_func in ((AF.layer_norm, TF.layer_norm), (AF.rms_norm, TF.rms_norm)):
        assert_same_exception(
            TypeError,
            lambda: adnn_func(adnn.tensor(np.ones((2, 3))), 3),
            lambda: torch_func(torch.ones(2, 3), 3),
        )
        assert_same_exception(
            RuntimeError,
            lambda: adnn_func(adnn.tensor(np.ones((2, 3))), []),
            lambda: torch_func(torch.ones(2, 3), []),
        )
        assert_same_exception(
            NotImplementedError,
            lambda: adnn_func(adnn.tensor(np.ones((2, 3), dtype=np.int64)), [3]),
            lambda: torch_func(torch.ones(2, 3, dtype=torch.int64), [3]),
        )

    assert_same_exception(
        NotImplementedError,
        lambda: AF.batch_norm(
            adnn.tensor(np.ones((2, 3), dtype=np.complex128)),
            adnn.tensor(np.zeros(3, dtype=np.complex128)),
            adnn.tensor(np.ones(3, dtype=np.complex128)),
        ),
        lambda: TF.batch_norm(
            torch.ones(2, 3, dtype=torch.complex128), torch.zeros(3, dtype=torch.complex128),
            torch.ones(3, dtype=torch.complex128),
        ),
    )
    assert_same_exception(
        NotImplementedError,
        lambda: AF.batch_norm(
            adnn.tensor(np.ones((2, 3), dtype=np.int64)),
            adnn.tensor(np.zeros(3, dtype=np.int64)),
            adnn.tensor(np.ones(3, dtype=np.int64)),
        ),
        lambda: TF.batch_norm(
            torch.ones(2, 3, dtype=torch.int64), torch.zeros(3, dtype=torch.int64),
            torch.ones(3, dtype=torch.int64),
        ),
    )
    assert_same_exception(
        NotImplementedError,
        lambda: AF.layer_norm(adnn.tensor(np.ones((2, 3), dtype=np.complex128)), [3]),
        lambda: TF.layer_norm(torch.ones(2, 3, dtype=torch.complex128), [3]),
    )
    assert_same_exception(
        RuntimeError,
        lambda: AF.batch_norm(
            adnn.tensor(np.ones((2, 3), dtype=np.float32)),
            adnn.tensor(np.zeros(3, dtype=np.float32)),
            adnn.tensor(np.ones(3, dtype=np.float32)),
            adnn.tensor(np.ones(3, dtype=np.float64)),
        ),
        lambda: TF.batch_norm(
            torch.ones(2, 3, dtype=torch.float32), torch.zeros(3), torch.ones(3),
            torch.ones(3, dtype=torch.float64),
        ),
    )
    assert_same_exception(
        RuntimeError,
        lambda: AF.layer_norm(
            adnn.tensor(np.ones((2, 3), dtype=np.float32)), [3],
            adnn.tensor(np.ones(3, dtype=np.float64)),
        ),
        lambda: TF.layer_norm(
            torch.ones(2, 3, dtype=torch.float32), [3],
            torch.ones(3, dtype=torch.float64),
        ),
    )


def test_layer_norm_bias_false(stats=None):
    """LayerNorm(bias=False) 保留 weight、移除 bias，且前向反向一致。"""
    if stats is None:
        stats = StatisticsCollector()
    stats.start_function("LayerNorm-bias=False")

    try:
        adnn_ln = LayerNorm(4, bias=False)
        torch_ln = tnn.LayerNorm(4, bias=False)
        input_data = np.random.randn(2, 3, 4).astype(np.float32)
        upstream = np.random.randn(2, 3, 4).astype(np.float32)

        adnn_input = adnn.tensor(input_data, requires_grad=True)
        torch_input = torch.tensor(input_data, requires_grad=True)
        adnn_output = adnn_ln(adnn_input)
        torch_output = torch_ln(torch_input)
        (adnn_output * adnn.tensor(upstream)).sum().backward()
        (torch_output * torch.tensor(upstream)).sum().backward()

        checks = [
            (
                "公开参数结构",
                adnn_ln.weight is not None
                and adnn_ln.bias is None
                and torch_ln.bias is None,
            ),
            (
                "前向输出",
                np.allclose(
                    adnn_output.detach().numpy(), torch_output.detach().numpy(),
                    rtol=1e-5, atol=1e-6,
                ),
            ),
            (
                "输入梯度",
                np.allclose(
                    adnn_input.grad.detach().numpy(), torch_input.grad.detach().numpy(),
                    rtol=1e-4, atol=1e-6,
                ),
            ),
            (
                "weight梯度",
                np.allclose(
                    adnn_ln.weight.grad.detach().numpy(),
                    torch_ln.weight.grad.detach().numpy(),
                    rtol=1e-4, atol=1e-6,
                ),
            ),
        ]
        for name, passed in checks:
            stats.add_result(name, bool(passed))
    finally:
        stats.end_function()

    assert all(passed for _, passed in checks)


def main():
    """主测试函数"""
    print(f"{Colors.HEADER}adnn nn.归一化模块测试{Colors.ENDC}")
    print(f"{Colors.OKCYAN}测试BatchNorm1d、BatchNorm2d、BatchNorm3d和LayerNorm模块的前向传播和反向传播{Colors.ENDC}")
    
    # 创建测试统计对象
    stats = StatisticsCollector()
    
    # 运行所有测试
    test_batch_norm_1d(stats)
    test_batch_norm_2d(stats)
    test_batch_norm_3d(stats)
    test_layer_norm(stats)
    test_layer_norm_bias_false(stats)
    test_rms_norm(stats)
    
    # 打印测试汇总
    stats.print_summary()

if __name__ == "__main__":
    clear_screen()
    main()
