#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
adnn vision模块测试脚本

测试脚本文件名：test_052_vision.py
存在tests目录下，可以作为独立脚本运行，也可以被pytest调用测试

参考tests\test_053_nn_cnn.py里的测试框架、测试统计输出代码

对vision模块中的MNIST、CIFAR10数据集类和transforms类进行测试：
1. MNIST数据集测试：与torch的MNIST数据集对比
2. CIFAR10数据集测试：与torch的CIFAR10数据集对比
3. transforms测试：测试transforms.py中的每个类，与torch的同名类测试结果对比

测试代码结构清晰、简洁，重复代码设计为函数以便重用
"""

import os
import math
import time
import inspect
import tempfile
import numpy as np
from PIL import Image
import pytest


import adnn
from adnn.core import TN, tensor
from adnn.vision.datasets import MNIST, CIFAR10, DatasetFolder, ImageFolder, default_loader
from adnn.vision.transforms import (
    Compose, ToTensor, ToPILImage, Normalize, Resize, CenterCrop,
    RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, ColorJitter,
    Grayscale, RandomGrayscale, RandomResizedCrop, FiveCrop, TenCrop,
    Pad, Lambda, RandomCrop,
    # 新增加的类
    InterpolationMode, RandomAffine, RandomPerspective, RandomErasing,
    GaussianBlur, AutoAugment, RandAugment, TrivialAugmentWide,
    SanitizeBoundingBox, ConvertImageDtype, PILToTensor as AdnnPILToTensor,
    # 本次补充的类
    Invert, Posterize, Solarize, Equalize, AutoContrast, Sharpness,
    Brightness, Contrast, Saturation, Hue
)

import torch as t
from torchvision import transforms as torch_transforms
import torchvision.transforms as TV
from torchvision.transforms import functional as F
from torchvision.transforms import autoaugment as TV_AA
from torchvision.transforms.v2 import functional as TV_F2
from torchvision.datasets import MNIST as TorchMNIST, CIFAR10 as TorchCIFAR10

AT = adnn.vision.transforms
torch = t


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


@pytest.fixture
def stats():
    """pytest fixture providing StatisticsCollector instance"""
    return StatisticsCollector()

# 清屏函数
def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

IS_RUNNING_AS_SCRIPT = False


class StatisticsCollector:
    def __init__(self):
        self.total_cases = 0
        self.passed_cases = 0
        self.total_time = 0.0
        self.function_stats = {}
        self.current_function = None
        self.current_function_start_time = 0
        self._case_start_time = 0

    def start_function(self, function_name):
        self.current_function = function_name
        self.current_function_start_time = time.time()
        self._case_start_time = self.current_function_start_time
        if function_name not in self.function_stats:
            self.function_stats[function_name] = {"total": 0, "passed": 0, "time": 0.0}
        if IS_RUNNING_AS_SCRIPT:
            print(f"\n{Colors.HEADER}开始测试: {function_name}{Colors.ENDC}")

    def add_result(self, case_name, passed, details=None):
        self.total_cases += 1
        if passed:
            self.passed_cases += 1
        if self.current_function:
            self.function_stats[self.current_function]["total"] += 1
            if passed:
                self.function_stats[self.current_function]["passed"] += 1
        if IS_RUNNING_AS_SCRIPT:
            now = time.time()
            elapsed = now - self._case_start_time
            self._case_start_time = now
            if passed:
                print(f"  {Colors.OKGREEN}通过{Colors.ENDC}  {case_name}  ({elapsed:.4f}s)")
            else:
                print(f"  {Colors.FAIL}失败{Colors.ENDC}  {case_name}  ({elapsed:.4f}s)"
                      + (f"  — {details}" if details else ""))

    def end_function(self):
        if self.current_function:
            elapsed = time.time() - self.current_function_start_time
            self.function_stats[self.current_function]["time"] += elapsed
            self.total_time += elapsed
            self.current_function = None

    @staticmethod
    def _display_width(text):
        w = 0
        for c in text:
            if '\u4e00' <= c <= '\u9fff':
                w += 2
            else:
                w += 1
        return w

    def print_summary(self):
        headers = ['用例名', '通过/总数', '通过率', '耗时(秒)']
        hw = [self._display_width(h) for h in headers]

        max_name_w = hw[0]
        for fn in self.function_stats.keys():
            max_name_w = max(max_name_w, self._display_width(fn))

        cw = [
            max(max_name_w, hw[0]) + 2,
            hw[1] + 4,
            hw[2] + 4,
            hw[3] + 4,
        ]
        tw = sum(cw)

        print("\n" + "=" * tw)
        print(f"{Colors.BOLD}测试统计摘要{Colors.ENDC}")
        print("=" * tw)
        print(f"总测试用例数: {self.total_cases}")
        c_ok = Colors.OKGREEN if self.passed_cases == self.total_cases else Colors.FAIL
        print(f"通过测试用例数: {c_ok}{self.passed_cases}{Colors.ENDC}")
        rate = self.passed_cases / self.total_cases * 100 if self.total_cases else 0
        print(f"测试通过率: {c_ok}{rate:.2f}%{Colors.ENDC}")
        print(f"总耗时: {self.total_time:.4f} 秒")
        print("\n各用例测试详情:")
        print("-" * tw)

        hl = ""
        for i, h in enumerate(headers):
            hl += h + " " * (cw[i] - hw[i])
        print(hl)
        print("-" * tw)

        for fn, st in self.function_stats.items():
            pr = st["passed"] / st["total"] * 100 if st["total"] else 0
            sc = Colors.OKGREEN if pr == 100 else Colors.FAIL

            fn_w = self._display_width(fn)
            fn_pad = cw[0] - fn_w
            pt = f"{st['passed']}/{st['total']}"
            pt_w = self._display_width(pt)
            pt_pad = cw[1] - pt_w
            pr_s = f"{pr:.2f}"
            pr_w = self._display_width(pr_s)
            pr_pad = cw[2] - pr_w
            ti = f"{st['time']:.4f}"
            ti_w = self._display_width(ti)
            ti_pad = cw[3] - ti_w

            print(
                f"{fn}{' ' * fn_pad}"
                f"{pt}{' ' * pt_pad}"
                f"{sc}{pr_s}{' ' * pr_pad}{Colors.ENDC}"
                f"{ti}{' ' * ti_pad}"
            )

        print("=" * tw)


# ==================== 工具函数 ====================

def create_test_image(size=(32, 32), mode='RGB'):
    """创建测试用的PIL图像"""
    if mode == 'L':
        # 灰度图像
        return Image.fromarray(np.random.randint(0, 256, (*size, 1), dtype=np.uint8).squeeze(2), mode='L')
    elif mode == 'RGB':
        # RGB图像
        return Image.fromarray(np.random.randint(0, 256, (*size, 3), dtype=np.uint8), mode='RGB')
    elif mode == 'RGBA':
        # RGBA图像
        return Image.fromarray(np.random.randint(0, 256, (*size, 4), dtype=np.uint8), mode='RGBA')
    else:
        raise ValueError(f"Unsupported image mode: {mode}")

def tensor_allclose(adnn_tensor, torch_tensor, rtol=1e-4, atol=1e-6):
    """比较adnn张量和PyTorch张量是否接近"""
    adnn_data = adnn_tensor.detach().cpu().numpy()
    torch_data = torch_tensor.detach().numpy()
    return np.allclose(adnn_data, torch_data, rtol=rtol, atol=atol)

def compare_transforms(adnn_transform, torch_transform, test_image, test_name, stats):
    """比较adnn和PyTorch的变换结果"""
    try:
        # 应用变换
        adnn_result = adnn_transform(test_image)
        torch_result = torch_transform(test_image)
        
        # 如果结果是PIL图像，转换为张量进行比较
        if isinstance(adnn_result, Image.Image) and isinstance(torch_result, Image.Image):
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result(f"{test_name}-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result(f"{test_name}-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 转换为数组比较像素值
            adnn_array = np.array(adnn_result)
            torch_array = np.array(torch_result)
            
            if adnn_array.shape == torch_array.shape:
                pixel_match = np.allclose(adnn_array, torch_array, rtol=1e-4, atol=1e-6)
                stats.add_result(f"{test_name}-像素值", pixel_match,
                                f"像素差异: {np.abs(adnn_array - torch_array).max():.6f}")
            else:
                stats.add_result(f"{test_name}-像素值", False,
                                f"形状不匹配: adnn {adnn_array.shape}, PyTorch {torch_array.shape}")
        
        # 如果结果是张量，直接比较
        elif isinstance(adnn_result, adnn.TN) and isinstance(torch_result, t.Tensor):
            tensor_match = tensor_allclose(adnn_result, torch_result)
            stats.add_result(f"{test_name}-张量值", tensor_match,
                            f"张量形状: adnn {adnn_result.shape}, PyTorch {torch_result.shape}")
        
        else:
            stats.add_result(f"{test_name}", False, "结果类型不匹配")
    
    except Exception as e:
        stats.add_result(f"{test_name}", False, f"测试异常: {str(e)}")


# ==================== 测试函数 ====================

def test_mnist_dataset(stats=None):
    """测试MNIST数据集"""
    # 如果没有传入stats实例，创建一个（用于pytest调用）
    if stats is None:
        stats = StatisticsCollector()
    
    stats.start_function("MNIST数据集")
    
    try:
        # 使用data目录下的MNIST数据集
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        mnist_root = os.path.join(project_root, 'data')  # 只指定到data目录，MNIST类会自动添加MNIST/raw'data')
        
        # 测试adnn MNIST
        print("测试adnn MNIST数据集...")
        adnn_mnist_train = MNIST(root=mnist_root, train=True)
        adnn_mnist_test = MNIST(root=mnist_root, train=False)
        
        # 测试PyTorch MNIST
        print("测试PyTorch MNIST数据集...")
        torch_mnist_train = TorchMNIST(root=mnist_root, train=True, download=False)
        torch_mnist_test = TorchMNIST(root=mnist_root, train=False, download=False)
    
        # 测试数据集长度
        stats.add_result("MNIST训练集长度-adnn", len(adnn_mnist_train) == 60000,
                        f"期望: 60000, 实际: {len(adnn_mnist_train)}")
        stats.add_result("MNIST训练集长度-PyTorch", len(torch_mnist_train) == 60000,
                        f"期望: 60000, 实际: {len(torch_mnist_train)}")
        stats.add_result("MNIST训练集长度-一致性", len(adnn_mnist_train) == len(torch_mnist_train),
                        f"adnn: {len(adnn_mnist_train)}, PyTorch: {len(torch_mnist_train)}")
        
        stats.add_result("MNIST测试集长度-adnn", len(adnn_mnist_test) == 10000,
                        f"期望: 10000, 实际: {len(adnn_mnist_test)}")
        stats.add_result("MNIST测试集长度-PyTorch", len(torch_mnist_test) == 10000,
                        f"期望: 10000, 实际: {len(torch_mnist_test)}")
        stats.add_result("MNIST测试集长度-一致性", len(adnn_mnist_test) == len(torch_mnist_test),
                        f"adnn: {len(adnn_mnist_test)}, PyTorch: {len(torch_mnist_test)}")
        
        # 测试数据获取
        adnn_img, adnn_label = adnn_mnist_train[0]
        torch_img, torch_label = torch_mnist_train[0]
        
        stats.add_result("MNIST数据获取-图像类型-adnn", isinstance(adnn_img, Image.Image),
                        f"图像类型: {type(adnn_img)}")
        stats.add_result("MNIST数据获取-图像类型-PyTorch", isinstance(torch_img, Image.Image),
                        f"图像类型: {type(torch_img)}")
        stats.add_result("MNIST数据获取-图像模式-adnn", adnn_img.mode == 'L',
                        f"图像模式: {adnn_img.mode}")
        stats.add_result("MNIST数据获取-图像模式-PyTorch", torch_img.mode == 'L',
                        f"图像模式: {torch_img.mode}")
        stats.add_result("MNIST数据获取-图像大小-adnn", adnn_img.size == (28, 28),
                        f"图像大小: {adnn_img.size}")
        stats.add_result("MNIST数据获取-图像大小-PyTorch", torch_img.size == (28, 28),
                        f"图像大小: {torch_img.size}")
        
        # 比较图像数据
        adnn_img_array = np.array(adnn_img)
        torch_img_array = np.array(torch_img)
        img_match = np.array_equal(adnn_img_array, torch_img_array)
        stats.add_result("MNIST数据获取-图像数据一致性", img_match,
                        f"图像数据差异: {np.abs(adnn_img_array - torch_img_array).max() if not img_match else 0}")
        
        stats.add_result("MNIST数据获取-标签类型-adnn", isinstance(adnn_label, int),
                        f"标签类型: {type(adnn_label)}")
        stats.add_result("MNIST数据获取-标签类型-PyTorch", isinstance(torch_label, int),
                        f"标签类型: {type(torch_label)}")
        stats.add_result("MNIST数据获取-标签值-一致性", adnn_label == torch_label,
                        f"adnn: {adnn_label}, PyTorch: {torch_label}")
    
    except Exception as e:
        stats.add_result("MNIST数据集测试", False, f"测试异常: {str(e)}")
    
    finally:
        stats.end_function()

def test_cifar10_dataset(stats=None):
    """测试CIFAR10数据集"""
    # 如果没有传入stats实例，创建一个（用于pytest调用）
    if stats is None:
        stats = StatisticsCollector()
    
    stats.start_function("CIFAR10数据集")
    
    try:
        # 使用data目录下的CIFAR10数据集
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cifar10_root = os.path.join(project_root, 'data')  # 只指定到data目录，CIFAR10类会自动添加cifar-10-batches-py
        
        # 测试adnn CFAIR10
        print("测试adnn CFAIR10数据集...")
        adnn_cifar10_train = CIFAR10(root=cifar10_root, train=True)
        adnn_cifar10_test = CIFAR10(root=cifar10_root, train=False)
        
        # 测试PyTorch CIFAR10
        print("测试PyTorch CIFAR10数据集...")
        torch_cifar10_train = TorchCIFAR10(root=cifar10_root, train=True, download=False)
        torch_cifar10_test = TorchCIFAR10(root=cifar10_root, train=False, download=False)
        
        # 测试数据集长度
        stats.add_result("CIFAR10训练集长度-adnn", len(adnn_cifar10_train) == 50000,
                       f"期望: 50000, 实际: {len(adnn_cifar10_train)}")
        stats.add_result("CIFAR10训练集长度-PyTorch", len(torch_cifar10_train) == 50000,
                       f"期望: 50000, 实际: {len(torch_cifar10_train)}")
        stats.add_result("CIFAR10训练集长度-一致性", len(adnn_cifar10_train) == len(torch_cifar10_train),
                       f"adnn: {len(adnn_cifar10_train)}, PyTorch: {len(torch_cifar10_train)}")
        
        stats.add_result("CIFAR10测试集长度-adnn", len(adnn_cifar10_test) == 10000,
                       f"期望: 10000, 实际: {len(adnn_cifar10_test)}")
        stats.add_result("CIFAR10测试集长度-PyTorch", len(torch_cifar10_test) == 10000,
                       f"期望: 10000, 实际: {len(torch_cifar10_test)}")
        stats.add_result("CIFAR10测试集长度-一致性", len(adnn_cifar10_test) == len(torch_cifar10_test),
                       f"adnn: {len(adnn_cifar10_test)}, PyTorch: {len(torch_cifar10_test)}")
        
        # 测试数据获取
        adnn_img, adnn_label = adnn_cifar10_train[0]
        torch_img, torch_label = torch_cifar10_train[0]
        
        stats.add_result("CIFAR10数据获取-图像类型-adnn", isinstance(adnn_img, Image.Image),
                       f"图像类型: {type(adnn_img)}")
        stats.add_result("CIFAR10数据获取-图像类型-PyTorch", isinstance(torch_img, Image.Image),
                       f"图像类型: {type(torch_img)}")
        stats.add_result("CIFAR10数据获取-图像模式-adnn", adnn_img.mode == 'RGB',
                       f"图像模式: {adnn_img.mode}")
        stats.add_result("CIFAR10数据获取-图像模式-PyTorch", torch_img.mode == 'RGB',
                       f"图像模式: {torch_img.mode}")
        stats.add_result("CIFAR10数据获取-图像大小-adnn", adnn_img.size == (32, 32),
                       f"图像大小: {adnn_img.size}")
        stats.add_result("CIFAR10数据获取-图像大小-PyTorch", torch_img.size == (32, 32),
                       f"图像大小: {torch_img.size}")
        
        # 比较图像数据
        adnn_img_array = np.array(adnn_img)
        torch_img_array = np.array(torch_img)
        img_match = np.array_equal(adnn_img_array, torch_img_array)
        stats.add_result("CIFAR10数据获取-图像数据一致性", img_match,
                       f"图像数据差异: {np.abs(adnn_img_array - torch_img_array).max() if not img_match else 0}")
        
        stats.add_result("CIFAR10数据获取-标签类型-adnn", isinstance(adnn_label, int),
                       f"标签类型: {type(adnn_label)}")
        stats.add_result("CIFAR10数据获取-标签类型-PyTorch", isinstance(torch_label, int),
                       f"标签类型: {type(torch_label)}")
        stats.add_result("CIFAR10数据获取-标签值-一致性", adnn_label == torch_label,
                       f"adnn: {adnn_label}, PyTorch: {torch_label}")
        
        # 测试类别
        stats.add_result("CIFAR10数据集-类别数量-adnn", len(adnn_cifar10_train.classes) == 10,
                       f"类别数量: {len(adnn_cifar10_train.classes)}")
        stats.add_result("CIFAR10数据集-类别数量-PyTorch", len(torch_cifar10_train.classes) == 10,
                       f"类别数量: {len(torch_cifar10_train.classes)}")
        stats.add_result("CIFAR10数据集-类别名称-一致性", adnn_cifar10_train.classes == torch_cifar10_train.classes,
                       f"类别差异: {set(adnn_cifar10_train.classes) - set(torch_cifar10_train.classes)}")
            
    except Exception as e:
        stats.add_result("CIFAR10数据集测试", False, f"测试异常: {str(e)}")
    
    finally:
        stats.end_function()

def test_transforms(stats=None):
    """测试transforms类"""
    # 如果没有传入stats实例，创建一个（用于pytest调用）
    if stats is None:
        stats = StatisticsCollector()
    
    stats.start_function("Transforms类")
    
    try:
        # 创建测试图像
        rgb_image = create_test_image(size=(64, 64), mode='RGB')
        gray_image = create_test_image(size=(64, 64), mode='L')
        
        # 测试ToTensor
        print("测试ToTensor...")
        adnn_to_tensor = ToTensor()
        torch_to_tensor = torch_transforms.ToTensor()
        compare_transforms(adnn_to_tensor, torch_to_tensor, rgb_image, "ToTensor-RGB", stats)
        compare_transforms(adnn_to_tensor, torch_to_tensor, gray_image, "ToTensor-灰度", stats)
        
        # 测试ToPILImage
        print("测试ToPILImage...")
        adnn_to_pil = ToPILImage()
        torch_to_pil = torch_transforms.ToPILImage()
        
        # 先转换为张量再转回PIL图像
        adnn_tensor = adnn_to_tensor(rgb_image)
        torch_tensor = torch_to_tensor(rgb_image)
        
        # 分别使用各自的张量
        try:
            adnn_result = adnn_to_pil(adnn_tensor)
            torch_result = torch_to_pil(torch_tensor)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("ToPILImage-从张量-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("ToPILImage-从张量-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 转换为数组比较像素值
            adnn_array = np.array(adnn_result)
            torch_array = np.array(torch_result)
            pixel_match = np.array_equal(adnn_array, torch_array)
            stats.add_result("ToPILImage-从张量-像素值", pixel_match,
                            f"像素差异: {np.abs(adnn_array - torch_array).max() if not pixel_match else 0}")
        except Exception as e:
            stats.add_result("ToPILImage-从张量", False, f"测试异常: {str(e)}")
        
        # 测试Normalize
        print("测试Normalize...")
        adnn_normalize = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        torch_normalize = torch_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        # 分别使用各自的张量
        try:
            adnn_result = adnn_normalize(adnn_tensor)
            torch_result = torch_normalize(torch_tensor)
            
            # 比较张量形状
            shape_match = adnn_result.shape == tuple(torch_result.shape)
            stats.add_result("Normalize-RGB-张量形状", shape_match,
                            f"adnn: {adnn_result.shape}, PyTorch: {torch_result.shape}")
            
            # 比较张量值
            adnn_data = adnn_result.detach().cpu().numpy()
            torch_data = torch_result.detach().numpy()
            value_match = np.allclose(adnn_data, torch_data, rtol=1e-5, atol=1e-5)
            stats.add_result("Normalize-RGB-张量值", value_match,
                            f"值差异: {np.abs(adnn_data - torch_data).max() if not value_match else 0}")
        except Exception as e:
            stats.add_result("Normalize-RGB", False, f"测试异常: {str(e)}")
        
        # 测试Resize
        print("测试Resize...")
        adnn_resize = Resize((32, 32))
        torch_resize = torch_transforms.Resize((32, 32))
        compare_transforms(adnn_resize, torch_resize, rgb_image, "Resize-固定大小", stats)
        
        adnn_resize_int = Resize(32)
        torch_resize_int = torch_transforms.Resize(32)
        compare_transforms(adnn_resize_int, torch_resize_int, rgb_image, "Resize-整数大小", stats)
        
        # 测试CenterCrop
        print("测试CenterCrop...")
        adnn_center_crop = CenterCrop(32)
        torch_center_crop = torch_transforms.CenterCrop(32)
        compare_transforms(adnn_center_crop, torch_center_crop, rgb_image, "CenterCrop-正方形", stats)
        
        # 测试RandomHorizontalFlip
        print("测试RandomHorizontalFlip...")
        adnn_h_flip = RandomHorizontalFlip(p=1.0)  # 设置p=1确保总是翻转
        torch_h_flip = torch_transforms.RandomHorizontalFlip(p=1.0)
        compare_transforms(adnn_h_flip, torch_h_flip, rgb_image, "RandomHorizontalFlip", stats)
        
        # 测试RandomVerticalFlip
        print("测试RandomVerticalFlip...")
        adnn_v_flip = RandomVerticalFlip(p=1.0)  # 设置p=1确保总是翻转
        torch_v_flip = torch_transforms.RandomVerticalFlip(p=1.0)
        compare_transforms(adnn_v_flip, torch_v_flip, rgb_image, "RandomVerticalFlip", stats)
        
        # 测试RandomRotation
        print("测试RandomRotation...")
        adnn_rotation = RandomRotation(30)  # 固定角度范围
        torch_rotation = torch_transforms.RandomRotation(30)
        
        # 由于RandomRotation是随机变换，只比较图像大小和模式，不比较像素值
        try:
            adnn_result = adnn_rotation(rgb_image)
            torch_result = torch_rotation(rgb_image)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("RandomRotation-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("RandomRotation-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 不比较像素值，因为随机变换结果不同
            stats.add_result("RandomRotation-像素值", True, "随机变换不比较像素值")
        except Exception as e:
            stats.add_result("RandomRotation", False, f"测试异常: {str(e)}")
        
        # 测试ColorJitter
        print("测试ColorJitter...")
        adnn_color_jitter = ColorJitter(brightness=0.2, contrast=0.2)
        torch_color_jitter = torch_transforms.ColorJitter(brightness=0.2, contrast=0.2)
        
        # 由于ColorJitter是随机变换，只比较图像大小和模式，不比较像素值
        try:
            adnn_result = adnn_color_jitter(rgb_image)
            torch_result = torch_color_jitter(rgb_image)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("ColorJitter-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("ColorJitter-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 不比较像素值，因为随机变换结果不同
            stats.add_result("ColorJitter-像素值", True, "随机变换不比较像素值")
        except Exception as e:
            stats.add_result("ColorJitter", False, f"测试异常: {str(e)}")
        
        # 测试Compose
        print("测试Compose...")
        adnn_compose = Compose([
            Resize((32, 32)),
            CenterCrop(28),
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        torch_compose = torch_transforms.Compose([
            torch_transforms.Resize((32, 32)),
            torch_transforms.CenterCrop(28),
            torch_transforms.ToTensor(),
            torch_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        compare_transforms(adnn_compose, torch_compose, rgb_image, "Compose", stats)
        
        # 测试Lambda
        print("测试Lambda...")
        adnn_lambda = Lambda(lambda x: x.convert('L'))  # 转换为灰度
        torch_lambda = torch_transforms.Lambda(lambda x: x.convert('L'))  # 转换为灰度
        compare_transforms(adnn_lambda, torch_lambda, rgb_image, "Lambda", stats)
        
        # 测试Grayscale
        print("测试Grayscale...")
        try:
            adnn_grayscale = Grayscale(num_output_channels=1)
            torch_grayscale = torch_transforms.Grayscale(num_output_channels=1)
            
            adnn_result = adnn_grayscale(rgb_image)
            torch_result = torch_grayscale(rgb_image)
            
            # 转换为numpy数组进行比较
            adnn_array = np.array(adnn_result)
            torch_array = np.array(torch_result)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("Grayscale-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("Grayscale-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 比较像素值
            pixel_match = np.allclose(adnn_array, torch_array, atol=1)
            stats.add_result("Grayscale-像素值", pixel_match,
                            f"数组形状: adnn {adnn_array.shape}, PyTorch {torch_array.shape}")
        except Exception as e:
            stats.add_result("Grayscale", False, f"测试异常: {str(e)}")
        
        # 测试RandomGrayscale
        print("测试RandomGrayscale...")
        try:
            adnn_random_grayscale = RandomGrayscale(p=0.5)
            torch_random_grayscale = torch_transforms.RandomGrayscale(p=0.5)
            
            adnn_result = adnn_random_grayscale(rgb_image)
            torch_result = torch_random_grayscale(rgb_image)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("RandomGrayscale-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("RandomGrayscale-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 不比较像素值，因为随机变换结果可能不同
            stats.add_result("RandomGrayscale-像素值", True, "随机变换不比较像素值")
        except Exception as e:
            stats.add_result("RandomGrayscale", False, f"测试异常: {str(e)}")
        
        # 测试RandomResizedCrop
        print("测试RandomResizedCrop...")
        try:
            adnn_random_crop = RandomResizedCrop(size=(100, 100), scale=(0.8, 1.0), ratio=(3./4., 4./3.))
            torch_random_crop = torch_transforms.RandomResizedCrop(size=(100, 100), scale=(0.8, 1.0), ratio=(3./4., 4./3.))
            
            adnn_result = adnn_random_crop(rgb_image)
            torch_result = torch_random_crop(rgb_image)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("RandomResizedCrop-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("RandomResizedCrop-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 不比较像素值，因为随机变换结果可能不同
            stats.add_result("RandomResizedCrop-像素值", True, "随机变换不比较像素值")
        except Exception as e:
            stats.add_result("RandomResizedCrop", False, f"测试异常: {str(e)}")
        
        # 测试FiveCrop
        print("测试FiveCrop...")
        try:
            adnn_five_crop = FiveCrop(size=(32, 32))  # 使用更小的尺寸
            torch_five_crop = torch_transforms.FiveCrop(size=(32, 32))
            
            adnn_result = adnn_five_crop(rgb_image)
            torch_result = torch_five_crop(rgb_image)
            
            # FiveCrop返回5个图像的元组
            if len(adnn_result) == 5 and len(torch_result) == 5:
                stats.add_result("FiveCrop-返回数量", True, "都返回5个图像")
                
                # 比较每个图像的大小和模式
                all_size_match = True
                all_mode_match = True
                for i in range(5):
                    if adnn_result[i].size != torch_result[i].size:
                        all_size_match = False
                    if adnn_result[i].mode != torch_result[i].mode:
                        all_mode_match = False
                
                stats.add_result("FiveCrop-图像大小", all_size_match, "所有裁剪图像大小匹配")
                stats.add_result("FiveCrop-图像模式", all_mode_match, "所有裁剪图像模式匹配")
                
                # 比较第一个裁剪的像素值
                adnn_array = np.array(adnn_result[0])
                torch_array = np.array(torch_result[0])
                pixel_match = np.allclose(adnn_array, torch_array, atol=1)
                stats.add_result("FiveCrop-像素值", pixel_match,
                                f"第一个裁剪数组形状: adnn {adnn_array.shape}, PyTorch {torch_array.shape}")
            else:
                stats.add_result("FiveCrop-返回数量", False,
                                f"adnn: {len(adnn_result)}, PyTorch: {len(torch_result)}")
        except Exception as e:
            stats.add_result("FiveCrop", False, f"测试异常: {str(e)}")
        
        # 测试TenCrop
        print("测试TenCrop...")
        try:
            adnn_ten_crop = TenCrop(size=(32, 32))  # 使用更小的尺寸
            torch_ten_crop = torch_transforms.TenCrop(size=(32, 32))
            
            adnn_result = adnn_ten_crop(rgb_image)
            torch_result = torch_ten_crop(rgb_image)
            
            # TenCrop返回10个图像的元组
            if len(adnn_result) == 10 and len(torch_result) == 10:
                stats.add_result("TenCrop-返回数量", True, "都返回10个图像")
                
                # 比较每个图像的大小和模式
                all_size_match = True
                all_mode_match = True
                for i in range(10):
                    if adnn_result[i].size != torch_result[i].size:
                        all_size_match = False
                    if adnn_result[i].mode != torch_result[i].mode:
                        all_mode_match = False
                
                stats.add_result("TenCrop-图像大小", all_size_match, "所有裁剪图像大小匹配")
                stats.add_result("TenCrop-图像模式", all_mode_match, "所有裁剪图像模式匹配")
                
                # 比较第一个裁剪的像素值
                adnn_array = np.array(adnn_result[0])
                torch_array = np.array(torch_result[0])
                pixel_match = np.allclose(adnn_array, torch_array, atol=1)
                stats.add_result("TenCrop-像素值", pixel_match,
                                f"第一个裁剪数组形状: adnn {adnn_array.shape}, PyTorch {torch_array.shape}")
            else:
                stats.add_result("TenCrop-返回数量", False,
                                f"adnn: {len(adnn_result)}, PyTorch: {len(torch_result)}")
        except Exception as e:
            stats.add_result("TenCrop", False, f"测试异常: {str(e)}")
        
        # 测试Pad
        print("测试Pad...")
        try:
            adnn_pad = Pad(padding=10, fill=0)
            torch_pad = torch_transforms.Pad(padding=10, fill=0)
            
            adnn_result = adnn_pad(rgb_image)
            torch_result = torch_pad(rgb_image)
            
            # 转换为numpy数组进行比较
            adnn_array = np.array(adnn_result)
            torch_array = np.array(torch_result)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("Pad-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("Pad-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 比较像素值
            pixel_match = np.allclose(adnn_array, torch_array, atol=1)
            stats.add_result("Pad-像素值", pixel_match,
                            f"数组形状: adnn {adnn_array.shape}, PyTorch {torch_array.shape}")
        except Exception as e:
            stats.add_result("Pad", False, f"测试异常: {str(e)}")
        
        # ==================== 新增加的Transforms类测试 ====================
        print("\n测试新增加的Transforms类...")
        
        # 测试InterpolationMode
        print("测试InterpolationMode...")
        try:
            # 测试枚举值
            stats.add_result("InterpolationMode-NEAREST", InterpolationMode.NEAREST.value == "nearest",
                            f"值: {InterpolationMode.NEAREST.value}")
            stats.add_result("InterpolationMode-BILINEAR", InterpolationMode.BILINEAR.value == "bilinear",
                            f"值: {InterpolationMode.BILINEAR.value}")
            stats.add_result("InterpolationMode-BICUBIC", InterpolationMode.BICUBIC.value == "bicubic",
                            f"值: {InterpolationMode.BICUBIC.value}")
        except Exception as e:
            stats.add_result("InterpolationMode", False, f"测试异常: {str(e)}")
        
        # 测试PILToTensor（与ToTensor区分）
        print("测试PILToTensor...")
        try:
            adnn_pil_to_tensor = AdnnPILToTensor()
            adnn_result = adnn_pil_to_tensor(rgb_image)
            
            # PILToTensor不缩放值到[0,1]，保持原始值[0,255]
            stats.add_result("PILToTensor-输出形状", adnn_result.shape == (3, 64, 64),
                            f"形状: {adnn_result.shape}")
            stats.add_result("PILToTensor-值范围", adnn_result.max() > 1.0,
                            f"最大值: {adnn_result.max():.2f} (应该>1.0，因为不缩放)")
            # 检查是否为TN类型（从adnn导入的tensor类型）
            from adnn.core import TN
            stats.add_result("PILToTensor-类型", isinstance(adnn_result, TN),
                            f"类型: {type(adnn_result)}")
        except Exception as e:
            stats.add_result("PILToTensor", False, f"测试异常: {str(e)}")
        
        # 测试ConvertImageDtype
        print("测试ConvertImageDtype...")
        try:
            # 创建测试张量
            test_tensor = adnn.tensor(np.random.randint(0, 256, (3, 32, 32), dtype=np.uint8))
            adnn_convert = ConvertImageDtype(np.float32)
            adnn_result = adnn_convert(test_tensor)
            
            stats.add_result("ConvertImageDtype-类型转换", adnn_result.dtype == np.float32,
                            f"转换后类型: {adnn_result.dtype}")
            stats.add_result("ConvertImageDtype-形状保持", adnn_result.shape == test_tensor.shape,
                            f"形状: {adnn_result.shape}")
        except Exception as e:
            stats.add_result("ConvertImageDtype", False, f"测试异常: {str(e)}")
        
        # 测试GaussianBlur
        print("测试GaussianBlur...")
        try:
            adnn_blur = GaussianBlur(kernel_size=5, sigma=1.0)
            torch_blur = torch_transforms.GaussianBlur(kernel_size=5, sigma=1.0)
            
            adnn_result = adnn_blur(rgb_image)
            torch_result = torch_blur(rgb_image)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("GaussianBlur-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("GaussianBlur-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 模糊后的图像应该与原始图像不同
            adnn_array = np.array(adnn_result)
            original_array = np.array(rgb_image)
            is_different = not np.array_equal(adnn_array, original_array)
            stats.add_result("GaussianBlur-图像变化", is_different, "模糊后图像应该与原始图像不同")
        except Exception as e:
            stats.add_result("GaussianBlur", False, f"测试异常: {str(e)}")
        
        # 测试RandomAffine
        print("测试RandomAffine...")
        try:
            adnn_affine = RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1))
            torch_affine = torch_transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1))
            
            adnn_result = adnn_affine(rgb_image)
            torch_result = torch_affine(rgb_image)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("RandomAffine-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("RandomAffine-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 不比较像素值，因为随机变换结果不同
            stats.add_result("RandomAffine-像素值", True, "随机变换不比较像素值")
        except Exception as e:
            stats.add_result("RandomAffine", False, f"测试异常: {str(e)}")
        
        # 测试RandomPerspective
        print("测试RandomPerspective...")
        try:
            adnn_perspective = RandomPerspective(distortion_scale=0.3, p=1.0)
            torch_perspective = torch_transforms.RandomPerspective(distortion_scale=0.3, p=1.0)
            
            adnn_result = adnn_perspective(rgb_image)
            torch_result = torch_perspective(rgb_image)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("RandomPerspective-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("RandomPerspective-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 不比较像素值，因为随机变换结果不同
            stats.add_result("RandomPerspective-像素值", True, "随机变换不比较像素值")
        except Exception as e:
            stats.add_result("RandomPerspective", False, f"测试异常: {str(e)}")
        
        # 测试RandomErasing
        print("测试RandomErasing...")
        try:
            from adnn.core import TN
            # RandomErasing需要TN张量作为输入
            test_tensor = adnn.tensor(np.random.rand(3, 64, 64).astype(np.float32))
            adnn_erasing = RandomErasing(p=1.0, scale=(0.1, 0.3), value='random')
            
            adnn_result = adnn_erasing(test_tensor)
            
            stats.add_result("RandomErasing-输出形状", adnn_result.shape == test_tensor.shape,
                            f"形状: {adnn_result.shape}")
            stats.add_result("RandomErasing-类型保持", isinstance(adnn_result, TN),
                            f"类型: {type(adnn_result)}")
            
            # 擦除后的张量应该与原始张量不同
            is_different = not np.allclose(adnn_result.detach().cpu().numpy(), test_tensor.detach().numpy())
            stats.add_result("RandomErasing-张量变化", is_different, "擦除后张量应该与原始张量不同")
        except Exception as e:
            stats.add_result("RandomErasing", False, f"测试异常: {str(e)}")
        
        # 测试AutoAugment
        print("测试AutoAugment...")
        try:
            adnn_autoaugment = AutoAugment(policy='imagenet')
            torch_autoaugment = torch_transforms.AutoAugment(policy=torch_transforms.AutoAugmentPolicy.IMAGENET)
            
            adnn_result = adnn_autoaugment(rgb_image)
            torch_result = torch_autoaugment(rgb_image)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("AutoAugment-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("AutoAugment-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 不比较像素值，因为随机变换结果不同
            stats.add_result("AutoAugment-像素值", True, "随机变换不比较像素值")
        except Exception as e:
            stats.add_result("AutoAugment", False, f"测试异常: {str(e)}")
        
        # 测试RandAugment
        print("测试RandAugment...")
        try:
            adnn_randaugment = RandAugment(num_ops=2, magnitude=9)
            torch_randaugment = torch_transforms.RandAugment(num_ops=2, magnitude=9)
            
            adnn_result = adnn_randaugment(rgb_image)
            torch_result = torch_randaugment(rgb_image)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("RandAugment-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("RandAugment-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 不比较像素值，因为随机变换结果不同
            stats.add_result("RandAugment-像素值", True, "随机变换不比较像素值")
        except Exception as e:
            stats.add_result("RandAugment", False, f"测试异常: {str(e)}")
        
        # 测试TrivialAugmentWide
        print("测试TrivialAugmentWide...")
        try:
            adnn_trivial = TrivialAugmentWide()
            torch_trivial = torch_transforms.TrivialAugmentWide()
            
            adnn_result = adnn_trivial(rgb_image)
            torch_result = torch_trivial(rgb_image)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("TrivialAugmentWide-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("TrivialAugmentWide-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 不比较像素值，因为随机变换结果不同
            stats.add_result("TrivialAugmentWide-像素值", True, "随机变换不比较像素值")
        except Exception as e:
            stats.add_result("TrivialAugmentWide", False, f"测试异常: {str(e)}")
        
        # 测试SanitizeBoundingBox
        print("测试SanitizeBoundingBox...")
        try:
            # 创建测试边界框 (x1, y1, x2, y2)
            boxes = adnn.tensor(np.array([
                [10, 10, 50, 50],   # 有效框
                [5, 5, 100, 100],   # 有效框
                [0, 0, 1, 1],       # 太小，应该被过滤
                [60, 60, 40, 40],   # 无效框 (x1 > x2)
                [-5, -5, 10, 10],   # 部分在图像外
            ], dtype=np.float32))
            labels = adnn.tensor(np.array([1, 2, 3, 4, 5], dtype=np.int64))
            
            sanitize = SanitizeBoundingBox(min_size=5)
            valid_boxes, valid_labels = sanitize(boxes, labels)
            
            stats.add_result("SanitizeBoundingBox-过滤无效框", valid_boxes.shape[0] < boxes.shape[0],
                            f"输入: {boxes.shape[0]}个框, 输出: {valid_boxes.shape[0]}个框")
            stats.add_result("SanitizeBoundingBox-标签同步", valid_labels.shape[0] == valid_boxes.shape[0],
                            f"有效标签数: {valid_labels.shape[0]}")
            stats.add_result("SanitizeBoundingBox-输出形状", valid_boxes.shape[1] == 4,
                            f"边界框形状: {valid_boxes.shape}")
        except Exception as e:
            stats.add_result("SanitizeBoundingBox", False, f"测试异常: {str(e)}")
        
        # ==================== 本次补充的Transforms类测试 ====================
        print("\n测试本次补充的Transforms类...")
        
        # 测试Invert
        print("测试Invert...")
        try:
            adnn_invert = Invert()
            adnn_result = adnn_invert(rgb_image)
            
            # 验证基本功能
            stats.add_result("Invert-图像大小", adnn_result.size == rgb_image.size,
                            f"大小: {adnn_result.size}")
            stats.add_result("Invert-图像模式", adnn_result.mode == rgb_image.mode,
                            f"模式: {adnn_result.mode}")
            
            # 验证反转效果：两次反转应该回到原图
            adnn_restored = adnn_invert(adnn_result)
            restored_array = np.array(adnn_restored)
            original_array = np.array(rgb_image)
            is_restored = np.array_equal(restored_array, original_array)
            stats.add_result("Invert-可逆性", is_restored, "两次反转应该回到原图")
        except Exception as e:
            stats.add_result("Invert", False, f"测试异常: {str(e)}")
        
        # 测试Posterize
        print("测试Posterize...")
        try:
            adnn_posterize = Posterize(bits=4)
            adnn_result = adnn_posterize(rgb_image)
            
            # 验证基本功能
            stats.add_result("Posterize-图像大小", adnn_result.size == rgb_image.size,
                            f"大小: {adnn_result.size}")
            stats.add_result("Posterize-图像模式", adnn_result.mode == rgb_image.mode,
                            f"模式: {adnn_result.mode}")
            
            # 验证posterize效果：颜色数量应该减少
            adnn_array = np.array(adnn_result)
            original_array = np.array(rgb_image)
            is_different = not np.array_equal(adnn_array, original_array)
            stats.add_result("Posterize-图像变化", is_different, "Posterize后图像应该不同")
        except Exception as e:
            stats.add_result("Posterize", False, f"测试异常: {str(e)}")
        
        # 测试Solarize
        print("测试Solarize...")
        try:
            adnn_solarize = Solarize(threshold=128)
            adnn_result = adnn_solarize(rgb_image)
            
            # 验证基本功能
            stats.add_result("Solarize-图像大小", adnn_result.size == rgb_image.size,
                            f"大小: {adnn_result.size}")
            stats.add_result("Solarize-图像模式", adnn_result.mode == rgb_image.mode,
                            f"模式: {adnn_result.mode}")
            
            # 验证solarize效果
            adnn_array = np.array(adnn_result)
            original_array = np.array(rgb_image)
            is_different = not np.array_equal(adnn_array, original_array)
            stats.add_result("Solarize-图像变化", is_different, "Solarize后图像应该不同")
        except Exception as e:
            stats.add_result("Solarize", False, f"测试异常: {str(e)}")
        
        # 测试Equalize
        print("测试Equalize...")
        try:
            adnn_equalize = Equalize()
            adnn_result = adnn_equalize(rgb_image)
            
            # 验证基本功能
            stats.add_result("Equalize-图像大小", adnn_result.size == rgb_image.size,
                            f"大小: {adnn_result.size}")
            stats.add_result("Equalize-图像模式", adnn_result.mode == rgb_image.mode,
                            f"模式: {adnn_result.mode}")
            
            # 验证equalize效果
            adnn_array = np.array(adnn_result)
            original_array = np.array(rgb_image)
            is_different = not np.array_equal(adnn_array, original_array)
            stats.add_result("Equalize-图像变化", is_different, "Equalize后图像应该不同")
        except Exception as e:
            stats.add_result("Equalize", False, f"测试异常: {str(e)}")
        
        # 测试AutoContrast
        print("测试AutoContrast...")
        try:
            adnn_autocontrast = AutoContrast()
            adnn_result = adnn_autocontrast(rgb_image)
            
            # 验证基本功能
            stats.add_result("AutoContrast-图像大小", adnn_result.size == rgb_image.size,
                            f"大小: {adnn_result.size}")
            stats.add_result("AutoContrast-图像模式", adnn_result.mode == rgb_image.mode,
                            f"模式: {adnn_result.mode}")
            
            # 验证autocontrast返回的是PIL图像
            stats.add_result("AutoContrast-返回类型", isinstance(adnn_result, Image.Image),
                            f"类型: {type(adnn_result)}")
        except Exception as e:
            stats.add_result("AutoContrast", False, f"测试异常: {str(e)}")
        
        # 测试Sharpness
        print("测试Sharpness...")
        try:
            adnn_sharpness = Sharpness(sharpness_factor=2.0)
            adnn_result = adnn_sharpness(rgb_image)
            
            # 验证基本功能
            stats.add_result("Sharpness-图像大小", adnn_result.size == rgb_image.size,
                            f"大小: {adnn_result.size}")
            stats.add_result("Sharpness-图像模式", adnn_result.mode == rgb_image.mode,
                            f"模式: {adnn_result.mode}")
            
            # 验证sharpness效果
            adnn_array = np.array(adnn_result)
            original_array = np.array(rgb_image)
            is_different = not np.array_equal(adnn_array, original_array)
            stats.add_result("Sharpness-图像变化", is_different, "Sharpness调整后图像应该不同")
        except Exception as e:
            stats.add_result("Sharpness", False, f"测试异常: {str(e)}")
        
        # 测试Brightness
        print("测试Brightness...")
        try:
            adnn_brightness = Brightness(brightness_factor=1.5)
            torch_brightness = torch_transforms.ColorJitter(brightness=0.5)
            
            adnn_result = adnn_brightness(rgb_image)
            # ColorJitter是随机的，我们直接测试adnn的功能
            
            stats.add_result("Brightness-图像大小", adnn_result.size == rgb_image.size,
                            f"大小: {adnn_result.size}")
            stats.add_result("Brightness-图像模式", adnn_result.mode == rgb_image.mode,
                            f"模式: {adnn_result.mode}")
            
            # 验证亮度确实改变了
            adnn_array = np.array(adnn_result)
            original_array = np.array(rgb_image)
            is_different = not np.array_equal(adnn_array, original_array)
            stats.add_result("Brightness-图像变化", is_different, "亮度调整后图像应该不同")
        except Exception as e:
            stats.add_result("Brightness", False, f"测试异常: {str(e)}")
        
        # 测试Contrast
        print("测试Contrast...")
        try:
            adnn_contrast = Contrast(contrast_factor=1.5)
            
            adnn_result = adnn_contrast(rgb_image)
            
            stats.add_result("Contrast-图像大小", adnn_result.size == rgb_image.size,
                            f"大小: {adnn_result.size}")
            stats.add_result("Contrast-图像模式", adnn_result.mode == rgb_image.mode,
                            f"模式: {adnn_result.mode}")
            
            # 验证对比度确实改变了
            adnn_array = np.array(adnn_result)
            original_array = np.array(rgb_image)
            is_different = not np.array_equal(adnn_array, original_array)
            stats.add_result("Contrast-图像变化", is_different, "对比度调整后图像应该不同")
        except Exception as e:
            stats.add_result("Contrast", False, f"测试异常: {str(e)}")
        
        # 测试Saturation
        print("测试Saturation...")
        try:
            adnn_saturation = Saturation(saturation_factor=1.5)
            
            adnn_result = adnn_saturation(rgb_image)
            
            stats.add_result("Saturation-图像大小", adnn_result.size == rgb_image.size,
                            f"大小: {adnn_result.size}")
            stats.add_result("Saturation-图像模式", adnn_result.mode == rgb_image.mode,
                            f"模式: {adnn_result.mode}")
            
            # 验证饱和度确实改变了
            adnn_array = np.array(adnn_result)
            original_array = np.array(rgb_image)
            is_different = not np.array_equal(adnn_array, original_array)
            stats.add_result("Saturation-图像变化", is_different, "饱和度调整后图像应该不同")
        except Exception as e:
            stats.add_result("Saturation", False, f"测试异常: {str(e)}")
        
        # 测试Hue
        print("测试Hue...")
        try:
            adnn_hue = Hue(hue_factor=0.1)
            
            adnn_result = adnn_hue(rgb_image)
            
            stats.add_result("Hue-图像大小", adnn_result.size == rgb_image.size,
                            f"大小: {adnn_result.size}")
            stats.add_result("Hue-图像模式", adnn_result.mode == rgb_image.mode,
                            f"模式: {adnn_result.mode}")
            
            # 验证色调确实改变了
            adnn_array = np.array(adnn_result)
            original_array = np.array(rgb_image)
            is_different = not np.array_equal(adnn_array, original_array)
            stats.add_result("Hue-图像变化", is_different, "色调调整后图像应该不同")
        except Exception as e:
            stats.add_result("Hue", False, f"测试异常: {str(e)}")
        
        # ==================== 已有但未充分验证的类测试 ====================
        print("\n测试已有但未充分验证的类...")
        
        # 测试RandomCrop
        print("测试RandomCrop...")
        try:
            adnn_random_crop = RandomCrop(size=(32, 32))
            torch_random_crop = torch_transforms.RandomCrop(size=(32, 32))
            
            adnn_result = adnn_random_crop(rgb_image)
            torch_result = torch_random_crop(rgb_image)
            
            # 比较图像大小和模式
            size_match = adnn_result.size == torch_result.size
            mode_match = adnn_result.mode == torch_result.mode
            stats.add_result("RandomCrop-图像大小", size_match,
                            f"adnn: {adnn_result.size}, PyTorch: {torch_result.size}")
            stats.add_result("RandomCrop-图像模式", mode_match,
                            f"adnn: {adnn_result.mode}, PyTorch: {torch_result.mode}")
            
            # 不比较像素值，因为随机裁剪位置不同
            stats.add_result("RandomCrop-像素值", True, "随机变换不比较像素值")
        except Exception as e:
            stats.add_result("RandomCrop", False, f"测试异常: {str(e)}")
        
    except Exception as e:
        stats.add_result("Transforms测试", False, f"测试异常: {str(e)}")
    
    finally:
        stats.end_function()


def create_test_imagefolder_dataset(root_dir):
    """
    创建测试数据集目录结构：
    root/
    ├── cat/
    │   ├── cat1.jpg
    │   ├── cat2.png
    │   └── cat3.jpeg
    ├── dog/
    │   ├── dog1.jpg
    │   ├── dog2.png
    │   └── dog3.jpeg
    └── bird/
        └── bird1.png
    """
    # 创建类别目录
    cat_dir = os.path.join(root_dir, 'cat')
    dog_dir = os.path.join(root_dir, 'dog')
    bird_dir = os.path.join(root_dir, 'bird')
    
    os.makedirs(cat_dir, exist_ok=True)
    os.makedirs(dog_dir, exist_ok=True)
    os.makedirs(bird_dir, exist_ok=True)
    
    # 创建测试图像
    def create_test_image(path, size=(64, 64), color=(255, 0, 0)):
        img = Image.new('RGB', size, color)
        img.save(path)
    
    # cat 类别的图像
    create_test_image(os.path.join(cat_dir, 'cat1.jpg'), color=(255, 100, 100))
    create_test_image(os.path.join(cat_dir, 'cat2.png'), color=(255, 150, 150))
    create_test_image(os.path.join(cat_dir, 'cat3.jpeg'), color=(255, 200, 200))
    
    # dog 类别的图像
    create_test_image(os.path.join(dog_dir, 'dog1.jpg'), color=(100, 255, 100))
    create_test_image(os.path.join(dog_dir, 'dog2.png'), color=(150, 255, 150))
    create_test_image(os.path.join(dog_dir, 'dog3.jpeg'), color=(200, 255, 200))
    
    # bird 类别的图像
    create_test_image(os.path.join(bird_dir, 'bird1.png'), color=(100, 100, 255))


def test_datasetfolder(stats: StatisticsCollector):
    """DatasetFolder 测试用例组"""
    stats.start_function("DatasetFolder")
    
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            create_test_imagefolder_dataset(tmpdir)
            
            # 测试1: 基本初始化
            print("测试基本初始化...")
            try:
                dataset = DatasetFolder(tmpdir, loader=default_loader)
                stats.add_result("基本初始化-数据集大小", len(dataset) == 7,
                                f"大小: {len(dataset)}, 期望: 7")
                stats.add_result("基本初始化-类别数", len(dataset.classes) == 3,
                                f"类别: {dataset.classes}")
                stats.add_result("基本初始化-class_to_idx", set(dataset.class_to_idx.keys()) == {'bird', 'cat', 'dog'},
                                f"class_to_idx: {dataset.class_to_idx}")
            except Exception as e:
                stats.add_result("基本初始化", False, f"异常: {str(e)}")
            
            # 测试2: 获取样本
            print("测试获取样本...")
            try:
                dataset = DatasetFolder(tmpdir, loader=default_loader)
                img, label = dataset[0]
                stats.add_result("获取样本-图像类型", isinstance(img, Image.Image),
                                f"类型: {type(img)}")
                stats.add_result("获取样本-标签类型", isinstance(label, int),
                                f"类型: {type(label)}")
            except Exception as e:
                stats.add_result("获取样本", False, f"异常: {str(e)}")
            
            # 测试3: 扩展名过滤
            print("测试扩展名过滤...")
            try:
                folder_with_ext = DatasetFolder(
                    tmpdir, 
                    loader=default_loader,
                    extensions=('.jpg', '.jpeg')
                )
                stats.add_result("扩展名过滤", len(folder_with_ext) == 4,
                                f"大小: {len(folder_with_ext)}, 期望: 4")
            except Exception as e:
                stats.add_result("扩展名过滤", False, f"异常: {str(e)}")
            
            # 测试4: is_valid_file 功能
            print("测试is_valid_file...")
            try:
                def custom_validator(path):
                    return 'cat' in path
                folder_with_validator = DatasetFolder(
                    tmpdir,
                    loader=default_loader,
                    is_valid_file=custom_validator
                )
                stats.add_result("is_valid_file", len(folder_with_validator) == 3,
                                f"大小: {len(folder_with_validator)}, 期望: 3")
            except Exception as e:
                stats.add_result("is_valid_file", False, f"异常: {str(e)}")
            
            # 测试5: 参数互斥检测
            print("测试参数互斥检测...")
            try:
                DatasetFolder(
                    tmpdir,
                    loader=default_loader,
                    extensions=('.jpg',),
                    is_valid_file=lambda x: True
                )
                stats.add_result("参数互斥检测", False, "应该抛出 ValueError")
            except ValueError:
                stats.add_result("参数互斥检测", True, "正确抛出 ValueError")
            except Exception as e:
                stats.add_result("参数互斥检测", False, f"异常: {str(e)}")
            
            # 测试6: 空目录检测
            print("测试空目录检测...")
            try:
                empty_dir = os.path.join(tmpdir, 'empty')
                os.makedirs(empty_dir)
                DatasetFolder(empty_dir, loader=default_loader, allow_empty=False)
                stats.add_result("空目录检测", False, "应该抛出 FileNotFoundError")
            except FileNotFoundError:
                stats.add_result("空目录检测", True, "正确抛出 FileNotFoundError")
            except Exception as e:
                stats.add_result("空目录检测", False, f"异常: {str(e)}")
            
            # 测试7: allow_empty=True
            print("测试allow_empty=True...")
            try:
                empty_dir = os.path.join(tmpdir, 'empty')
                os.makedirs(empty_dir, exist_ok=True)
                folder = DatasetFolder(empty_dir, loader=default_loader, allow_empty=True)
                stats.add_result("allow_empty=True", len(folder) == 0,
                                f"大小: {len(folder)}, 期望: 0")
            except Exception as e:
                stats.add_result("allow_empty=True", False, f"异常: {str(e)}")
            
            # 测试8: __repr__
            print("测试__repr__...")
            try:
                dataset = DatasetFolder(tmpdir, loader=default_loader)
                repr_str = repr(dataset)
                stats.add_result("__repr__", 'DatasetFolder' in repr_str,
                                f"包含类名: {'DatasetFolder' in repr_str}")
            except Exception as e:
                stats.add_result("__repr__", False, f"异常: {str(e)}")
                
    except Exception as e:
        stats.add_result("DatasetFolder测试", False, f"测试异常: {str(e)}")
    
    finally:
        stats.end_function()


def test_imagefolder(stats: StatisticsCollector):
    """ImageFolder 测试用例组"""
    stats.start_function("ImageFolder")
    
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            create_test_imagefolder_dataset(tmpdir)
            
            # 测试1: 基本初始化
            print("测试基本初始化...")
            try:
                dataset = ImageFolder(tmpdir)
                stats.add_result("基本初始化-数据集大小", len(dataset) == 7,
                                f"大小: {len(dataset)}, 期望: 7")
                stats.add_result("基本初始化-类别数", len(dataset.classes) == 3,
                                f"类别: {dataset.classes}")
                stats.add_result("基本初始化-样本数", len(dataset.samples) == 7,
                                f"样本数: {len(dataset.samples)}")
            except Exception as e:
                stats.add_result("基本初始化", False, f"异常: {str(e)}")
            
            # 测试2: 获取样本
            print("测试获取样本...")
            try:
                dataset = ImageFolder(tmpdir)
                img, label = dataset[0]
                stats.add_result("获取样本-图像类型", isinstance(img, Image.Image),
                                f"类型: {type(img)}")
                stats.add_result("获取样本-标签类型", isinstance(label, int),
                                f"类型: {type(label)}")
            except Exception as e:
                stats.add_result("获取样本", False, f"异常: {str(e)}")
            
            # 测试3: transform 功能
            print("测试transform功能...")
            try:
                transform = ToTensor()
                dataset_with_transform = ImageFolder(tmpdir, transform=transform)
                img, label = dataset_with_transform[0]
                stats.add_result("transform功能", isinstance(img, adnn.TN),
                                f"变换后类型: {type(img)}")
            except Exception as e:
                stats.add_result("transform功能", False, f"异常: {str(e)}")
            
            # 测试4: target_transform 功能
            print("测试target_transform功能...")
            try:
                def target_transform(x):
                    return x * 2
                dataset_with_target = ImageFolder(tmpdir, target_transform=target_transform)
                original_dataset = ImageFolder(tmpdir)
                _, transformed_label = dataset_with_target[0]
                _, original_label = original_dataset[0]
                stats.add_result("target_transform功能", transformed_label == original_label * 2,
                                f"原始: {original_label}, 变换后: {transformed_label}")
            except Exception as e:
                stats.add_result("target_transform功能", False, f"异常: {str(e)}")
            
            # 测试5: __repr__
            print("测试__repr__...")
            try:
                dataset = ImageFolder(tmpdir)
                repr_str = repr(dataset)
                stats.add_result("__repr__", 'ImageFolder' in repr_str and 'Root location' in repr_str,
                                f"包含类名和根目录: {'ImageFolder' in repr_str}, {'Root location' in repr_str}")
            except Exception as e:
                stats.add_result("__repr__", False, f"异常: {str(e)}")
            
            # 测试6: 与DataLoader集成
            print("测试DataLoader集成...")
            try:
                from adnn.utils.data import DataLoader
                dataset = ImageFolder(tmpdir, transform=ToTensor())
                dataloader = DataLoader(dataset, batch_size=4, shuffle=False)
                
                batch_count = 0
                for batch_images, batch_labels in dataloader:
                    batch_count += 1
                    if batch_count >= 1:
                        break
                
                stats.add_result("DataLoader集成", batch_count > 0,
                                f"成功获取批次: {batch_count > 0}")
            except Exception as e:
                stats.add_result("DataLoader集成", False, f"异常: {str(e)}")
            
            # 测试7: 类别分布
            print("测试类别分布...")
            try:
                dataset = ImageFolder(tmpdir)
                class_counts = {}
                for _, label in dataset:
                    class_name = dataset.classes[label]
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                
                correct = (class_counts.get('cat', 0) == 3 and 
                          class_counts.get('dog', 0) == 3 and 
                          class_counts.get('bird', 0) == 1)
                stats.add_result("类别分布", correct,
                                f"分布: {class_counts}")
            except Exception as e:
                stats.add_result("类别分布", False, f"异常: {str(e)}")
                
    except Exception as e:
        stats.add_result("ImageFolder测试", False, f"测试异常: {str(e)}")
    
    finally:
        stats.end_function()





# ==================== Transforms 兼容性对齐测试（原 test_056） ====================

class _MonkeyPatch:
    """脚本模式下替代 pytest monkeypatch fixture 的轻量实现。"""

    def __init__(self):
        self._undo = []

    def setattr(self, obj, name, value):
        old = getattr(obj, name)
        self._undo.append((obj, name, old))
        setattr(obj, name, value)

    def undo(self):
        for obj, name, old in reversed(self._undo):
            setattr(obj, name, old)


def _compat_param_sets(fn):
    marks = [m for m in getattr(fn, "pytestmark", [])
             if getattr(m, "name", "") == "parametrize"]
    if not marks:
        return [({}, "")]
    param_dicts = [{}]
    for mark in marks:
        argnames, argvalues = mark.args[0], mark.args[1]
        names = [a.strip() for a in argnames.split(",")] if isinstance(argnames, str) else list(argnames)
        next_dicts = []
        for base in param_dicts:
            for values in argvalues:
                vals = (values,) if len(names) == 1 else tuple(values)
                item = dict(base)
                item.update(zip(names, vals))
                next_dicts.append(item)
        param_dicts = next_dicts
    return [(item, f"[{index}]") for index, item in enumerate(param_dicts)]


def _run_compat_functions(stats, functions):
    failures = []
    for fn in functions:
        display = fn.__name__.replace("_compat_test_", "")
        for params, suffix in _compat_param_sets(fn):
            mp = _MonkeyPatch()
            case_name = f"{display}{suffix}"
            try:
                kwargs = dict(params)
                if "monkeypatch" in inspect.signature(fn).parameters:
                    kwargs["monkeypatch"] = mp
                fn(**kwargs)
                passed, err = True, ""
            except Exception as exc:
                passed, err = False, f"{type(exc).__name__}: {exc}"
            finally:
                mp.undo()
            stats.add_result(case_name, passed, err)
            if not passed:
                failures.append(case_name)
    return failures


def _run_compat_group(stats, group_name, functions):
    if stats is None:
        stats = StatisticsCollector()
    stats.start_function(group_name)
    try:
        failures = _run_compat_functions(stats, functions)
    finally:
        stats.end_function()
    assert not failures, f"{group_name} 存在失败用例: {failures}"


def test_transforms_compat_type_conversion(stats=None):
    """Transforms 类型转换与归一化对齐测试。"""
    _run_compat_group(stats, "Transforms-类型转换与归一化", [
        _compat_test_interpolation_mode_to_pil_complete_and_invalid,
        _compat_test_to_tensor_numpy_dtype_shape_and_scaling,
        _compat_test_to_tensor_pil_modes,
        _compat_test_to_tensor_passthrough_and_errors,
        _compat_test_to_pil_image_numpy_and_tn,
        _compat_test_to_pil_image_errors,
        _compat_test_convert_image_dtype_value_ranges,
        _compat_test_convert_image_dtype_identity_and_errors,
        _compat_test_normalize_3d_4d_and_broadcast,
        _compat_test_normalize_inplace_semantics,
        _compat_test_normalize_errors_include_zero_after_dtype_conversion,
        _compat_test_to_pil_image_mode_parameter_and_repr,
    ])


def test_transforms_compat_color(stats=None):
    """Transforms 颜色变换对齐测试。"""
    _run_compat_group(stats, "Transforms-颜色对齐", [
        _compat_test_color_jitter_parameter_validation,
        _compat_test_color_jitter_fixed_factors_match_functional,
        _compat_test_color_jitter_does_not_sample_disabled_transforms,
        _compat_test_grayscale_pil_uses_luminance_path,
        _compat_test_grayscale_tn_reference_weights_dtype_and_batches,
        _compat_test_grayscale_errors,
        _compat_test_random_grayscale_p0_p1_and_input_channels,
        _compat_test_hue_rgb_matches_pil_hsv_path,
        _compat_test_hue_grayscale_returns_original_and_validates_factor,
        _compat_test_tn_color_ops_match_reference,
        _compat_test_tn_color_jitter_fixed_factors_match_sequential_reference,
        _compat_test_color_jitter_get_params_sampling_order,
        _compat_test_color_jitter_call_uses_get_params_order,
        _compat_test_autocontrast_exact_dtypes_batches_and_constant,
        _compat_test_tn_hue_matches_reference,
    ])


def test_transforms_compat_basic_geometry(stats=None):
    """Transforms 基础几何与填充对齐测试。"""
    _run_compat_group(stats, "Transforms-基础几何与填充", [
        _compat_test_resize_tuple_uses_height_width_order,
        _compat_test_resize_int_keeps_aspect_ratio,
        _compat_test_center_crop_padding_and_odd_rounding,
        _compat_test_five_crop_order_and_center_match,
        _compat_test_ten_crop_flip_order_and_count,
        _compat_test_pad_constant_matches,
        _compat_test_pad_nonconstant_modes_match,
        _compat_test_pad_validation,
        _compat_test_resize_max_size_and_repr,
        _compat_test_resize_tn_uint8_matches_pil_backend,
        _compat_test_resize_tn_float_preserves_dtype_and_close_to_reference,
        _compat_test_tn_crop_flip_pad_exact_matches_torchvision,
        _compat_test_resize_rejects_float_size,
        _compat_test_pad_negative_two_tuple_and_batch_matches_reference,
    ])


def test_transforms_compat_random_geometry(stats=None):
    """Transforms 随机几何与随机擦除对齐测试。"""
    _run_compat_group(stats, "Transforms-随机几何与擦除", [
        _compat_test_random_rotation_validation_and_sampling,
        _compat_test_random_rotation_fixed_angle_matches_pil,
        _compat_test_random_crop_size_sampling_and_oversize_error,
        _compat_test_random_crop_fixed_position_padding_matches,
        _compat_test_random_resized_crop_sampling_formula_and_fallback,
        _compat_test_random_resized_crop_fixed_crop_and_non_square_resize_match,
        _compat_test_gaussian_blur_validation_and_sigma_sampling,
        _compat_test_gaussian_blur_fixed_kernel_matches_reference,
        _compat_test_random_affine_validation_and_sampling_boundaries,
        _compat_test_random_affine_fixed_params_inverse_matrix_and_fill_match,
        _compat_test_random_perspective_sampling_uses_last_pixel_and_ranges,
        _compat_test_random_perspective_fixed_points_match_and_p0_identity,
        _compat_test_random_erasing_sampling_formula_random_values_and_fallback,
        _compat_test_random_erasing_fixed_values_match_dtype_shape_and_copy,
        _compat_test_random_erasing_fixed_random_fill_supports_leading_batch,
        _compat_test_random_erasing_inplace_p0_and_validation,
        _compat_test_tn_random_crop_with_padding_matches_reference,
        _compat_test_tn_rotation_affine_perspective_match_pil_backend,
        _compat_test_tn_gaussian_blur_matches_reference,
    ])


def test_transforms_compat_autoaugment(stats=None):
    """Transforms 自动增强对齐测试。"""
    _run_compat_group(stats, "Transforms-自动增强", [
        _compat_test_autoaugment_policy_resolution_and_tables,
        _compat_test_autoaugment_invalid_policy_and_repr,
        _compat_test_autoaugment_fixed_policy_matches_reference,
        _compat_test_autoaugment_tn_uint8_matches_reference_for_deterministic_ops,
        _compat_test_autoaugment_randaugment_trivial_repr_fields,
        _compat_test_randaugment_ops_magnitudes_and_sampling,
        _compat_test_trivialaugmentwide_ops_magnitudes_and_sampling,
        _compat_test_autoaugment_tensor_and_pil_backend_differences_are_bounded,
    ])


def test_transforms_compat_bounding_boxes(stats=None):
    """Transforms 边界框清理对齐测试。"""
    _run_compat_group(stats, "Transforms-边界框清理", [
        _compat_test_sanitize_bounding_box_validation_and_legacy_call,
        _compat_test_sanitize_bounding_box_canvas_size_filters_bounds_and_infinity,
        _compat_test_sanitize_bounding_box_min_area_and_formats,
        _compat_test_sanitize_bounding_box_labels_getter_and_multiple_tensors,
        _compat_test_sanitize_bounding_box_structured_sample_and_masks,
    ])


def test_transforms_compat_tools(stats=None):
    """Transforms 工具类、参数校验与 repr 对齐测试。"""
    _run_compat_group(stats, "Transforms-工具与repr对齐", [
        _compat_test_lambda_validation_and_behavior,
        _compat_test_transform_base_and_compose_matches,
        _compat_test_repr_matches_torchvision,
    ])


def test_transforms_compat_extended(stats=None):
    """Transforms 随机工具与扩展变换（LinearTransformation/ElasticTransform/AugMix）对齐测试。"""
    _run_compat_group(stats, "Transforms-随机工具与扩展变换", [
        _compat_test_random_compose_helpers_repr_and_validation,
        _compat_test_random_color_wrappers_p_and_behavior,
        _compat_test_linear_transformation_validation_forward_and_repr,
        _compat_test_elastic_transform_validation_params_and_forward,
        _compat_test_augmix_validation_space_and_deterministic_forward,
    ])


def _numpy(value):
    return value.detach().cpu().numpy()


def _assert_tensor_matches(actual, expected, *, exact=True):
    expected_array = expected.detach().cpu().numpy()
    actual_array = _numpy(actual)
    assert actual.shape == tuple(expected.shape)
    assert actual.dtype == expected_array.dtype
    if exact:
        np.testing.assert_array_equal(actual_array, expected_array)
    else:
        np.testing.assert_allclose(actual_array, expected_array, rtol=1e-6, atol=1e-6)


def _assert_pil_matches(actual, expected):
    assert actual.mode == expected.mode
    assert actual.size == expected.size
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def _rgb_image(width=7, height=5):
    array = np.arange(width * height * 3, dtype=np.uint8).reshape(height, width, 3)
    return Image.fromarray((array * 7 + array // 3).astype(np.uint8), mode="RGB")


def _hwc(channels, dtype=np.uint8):
    array = np.arange(24, dtype=np.int64).reshape(2, 3, 4)[:, :, :channels].copy()
    if np.dtype(dtype).kind == "f":
        return (array / 23).astype(dtype)
    return array.astype(dtype)


def _chw(channels, dtype=np.uint8):
    return _hwc(channels, dtype).transpose(2, 0, 1).copy()


def _compat_test_interpolation_mode_to_pil_complete_and_invalid():
    expected = {
        AT.InterpolationMode.NEAREST: 0,
        AT.InterpolationMode.NEAREST_EXACT: 0,
        AT.InterpolationMode.BILINEAR: 2,
        AT.InterpolationMode.BICUBIC: 3,
        AT.InterpolationMode.BOX: 4,
        AT.InterpolationMode.HAMMING: 5,
        AT.InterpolationMode.LANCZOS: 1,
    }
    assert {mode: AT._interpolation_mode_to_pil(mode) for mode in expected} == expected
    for invalid in ("bilinear", 2, None):
        with pytest.raises(ValueError):
            AT._interpolation_mode_to_pil(invalid)


@pytest.mark.parametrize(
    "array",
    [
        np.array([[0, 1, 255], [128, 64, 32]], dtype=np.uint8),
        np.arange(24, dtype=np.uint8).reshape(2, 3, 4),
        np.linspace(-1.5, 2.5, 12, dtype=np.float64).reshape(3, 4),
        np.arange(24, dtype=np.float64).reshape(2, 3, 4) / 9,
        np.array([[-32768, -2, 32767]], dtype=np.int16),
        np.arange(12, dtype=np.float32).reshape(3, 4),
    ],
)
def _compat_test_to_tensor_numpy_dtype_shape_and_scaling(array):
    actual = AT.ToTensor()(array)
    expected = F.to_tensor(array)
    _assert_tensor_matches(actual, expected)


@pytest.mark.parametrize(
    "mode,array",
    [
        ("I", np.array([[0, 65536], [-3, 2147483647]], dtype=np.int32)),
        ("I;16", np.array([[0, 256], [65535, 32768]], dtype=np.uint16)),
        ("F", np.array([[0, 1.25], [-3, 4.5]], dtype=np.float32)),
        ("1", np.array([[False, True], [True, False]], dtype=np.bool_)),
        ("L", np.array([[0, 255], [1, 128]], dtype=np.uint8)),
        ("LA", np.arange(8, dtype=np.uint8).reshape(2, 2, 2)),
        ("RGB", np.arange(12, dtype=np.uint8).reshape(2, 2, 3)),
        ("RGBA", np.arange(16, dtype=np.uint8).reshape(2, 2, 4)),
        ("HSV", np.arange(12, dtype=np.uint8).reshape(2, 2, 3)),
        ("RGBX", np.arange(16, dtype=np.uint8).reshape(2, 2, 4)),
        ("CMYK", np.arange(16, dtype=np.uint8).reshape(2, 2, 4)),
        ("YCbCr", np.arange(12, dtype=np.uint8).reshape(2, 2, 3)),
    ],
)
def _compat_test_to_tensor_pil_modes(mode, array):
    image = (Image.fromarray(array, mode=mode)
             if mode in {"HSV", "RGBX", "CMYK", "YCbCr"}
             else Image.fromarray(array))
    actual = AT.ToTensor()(image)
    expected = F.to_tensor(image)
    _assert_tensor_matches(actual, expected)
    if mode in {"I", "I;16", "F"}:
        np.testing.assert_array_equal(_numpy(actual)[0], expected.numpy()[0])


def _compat_test_to_tensor_passthrough_and_errors():
    value = tensor(np.ones((1, 2, 2), dtype=np.float32))
    assert AT.ToTensor()(value) is value
    with pytest.raises(ValueError):
        AT.ToTensor()(np.zeros((1, 2, 3, 4), dtype=np.uint8))
    with pytest.raises(TypeError):
        AT.ToTensor()([1, 2, 3])


@pytest.mark.parametrize(
    "array,use_tn",
    [
        (_hwc(1), False),
        (_hwc(2), False),
        (_hwc(3), False),
        (_hwc(4), False),
        (_hwc(1, np.float32), False),
        (_hwc(3, np.float64), False),
        (_hwc(4, np.float32), False),
        (np.array([[-32768, 0], [256, 32767]], dtype=np.int16), False),
        (np.array([[-65536, 0], [65536, 2147483647]], dtype=np.int32), False),
        (_chw(1), True),
        (_chw(2), True),
        (_chw(3, np.float32), True),
        (_chw(4), True),
        (np.array([[-2, 0], [300, 32767]], dtype=np.int16)[None, :, :], True),
        (np.array([[-65536, 0], [65536, 2147483647]], dtype=np.int32)[None, :, :], True),
    ],
)
def _compat_test_to_pil_image_numpy_and_tn(array, use_tn):
    actual_input = tensor(array) if use_tn else array
    expected_input = torch.from_numpy(array) if use_tn else array
    actual = AT.ToPILImage()(actual_input)
    expected = F.to_pil_image(expected_input)
    _assert_pil_matches(actual, expected)


def _compat_test_to_pil_image_errors():
    with pytest.raises(ValueError):
        AT.ToPILImage()(np.zeros((2, 3, 5), dtype=np.uint8))
    with pytest.raises(ValueError):
        AT.ToPILImage()(np.zeros((1, 2, 3, 4), dtype=np.uint8))
    with pytest.raises(TypeError):
        AT.ToPILImage()(np.zeros((2, 3, 3), dtype=np.int32))
    with pytest.raises(TypeError):
        AT.ToPILImage()([[[0]]])


@pytest.mark.parametrize(
    "array,target_dtype",
    [
        (np.array([0, 1, 127, 255], dtype=np.uint8), np.float32),
        (np.array([0, 1, 127, 255], dtype=np.uint8), np.float64),
        (np.array([0, 1, 32767], dtype=np.int16), np.float32),
        (np.array([0, 0.25, 0.5, 1], dtype=np.float32), np.uint8),
        (np.array([0, 0.25, 0.5, 1], dtype=np.float32), np.int16),
        (np.array([0, 0.25, 0.5, 1], dtype=np.float64), np.int32),
        (np.array([0, 0.25, 0.5, 1], dtype=np.float64), np.uint8),
        (np.array([0, 1, 127, 255], dtype=np.uint8), np.int16),
        (np.array([0, 1, 255, 256, 32767], dtype=np.int16), np.uint8),
        (np.array([-128, -1, 0, 127], dtype=np.int8), np.int16),
        (np.array([-32768, -1, 0, 32767], dtype=np.int16), np.int8),
        (np.array([0, 1, 65535, 2147483647], dtype=np.int32), np.int16),
        (np.array([0, 1, 32767], dtype=np.int16), np.int32),
    ],
)
def _compat_test_convert_image_dtype_value_ranges(array, target_dtype):
    target_torch_dtype = torch.from_numpy(np.empty(0, dtype=target_dtype)).dtype
    actual = AT.ConvertImageDtype(target_dtype)(tensor(array))
    expected = F.convert_image_dtype(torch.from_numpy(array), target_torch_dtype)
    _assert_tensor_matches(actual, expected)


def _compat_test_convert_image_dtype_identity_and_errors():
    value = tensor(np.array([0, 1], dtype=np.float32))
    assert AT.ConvertImageDtype(np.float32)(value) is value
    for source_dtype, target_dtype in [
        (np.float32, np.int32),
        (np.float32, np.int64),
        (np.float64, np.int64),
    ]:
        with pytest.raises(RuntimeError):
            AT.ConvertImageDtype(target_dtype)(tensor(np.array([0.5], dtype=source_dtype)))
    with pytest.raises(TypeError):
        AT.ConvertImageDtype(np.float32)(np.array([0, 1], dtype=np.uint8))


@pytest.mark.parametrize(
    "shape,mean,std",
    [
        ((3, 2, 4), [0.2, 0.4, 0.6], [0.5, 1.0, 2.0]),
        ((2, 3, 2, 4), [0.2, 0.4, 0.6], [0.5, 1.0, 2.0]),
        ((2, 3, 2, 4), [0.25], [2.0]),
    ],
)
def _compat_test_normalize_3d_4d_and_broadcast(shape, mean, std):
    array = np.linspace(-1, 2, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    actual = AT.Normalize(mean, std)(tensor(array))
    expected = F.normalize(torch.from_numpy(array), mean, std)
    _assert_tensor_matches(actual, expected, exact=False)


def _compat_test_normalize_inplace_semantics():
    array = np.arange(24, dtype=np.float32).reshape(3, 2, 4) / 10
    original = tensor(array.copy())
    result = AT.Normalize([0.1], [2.0], inplace=False)(original)
    assert result is not original
    np.testing.assert_array_equal(_numpy(original), array)

    inplace = tensor(array.copy())
    returned = AT.Normalize([0.1], [2.0], inplace=True)(inplace)
    assert returned is inplace
    np.testing.assert_allclose(_numpy(inplace), (array - 0.1) / 2.0, rtol=1e-6, atol=1e-6)


def _compat_test_normalize_errors_include_zero_after_dtype_conversion():
    with pytest.raises(ValueError):
        AT.Normalize([0.0], [0.0])(tensor(np.ones((1, 2, 2), dtype=np.float32)))
    normalize = AT.Normalize([0.0], [1e-8])
    with pytest.raises(ValueError):
        normalize(tensor(np.ones((1, 2, 2), dtype=np.float16)))
    with pytest.raises(TypeError):
        AT.Normalize([0.0], [1.0])(tensor(np.ones((1, 2, 2), dtype=np.uint8)))
    with pytest.raises(TypeError):
        AT.Normalize([0.0], [1.0])(np.ones((1, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        AT.Normalize([0.0], [1.0])(tensor(np.ones((2, 2), dtype=np.float32)))


def _compat_test_color_jitter_parameter_validation():
    transform = AT.ColorJitter()
    assert transform.brightness is None
    assert transform.contrast is None
    assert transform.saturation is None
    assert transform.hue is None
    assert AT.ColorJitter(brightness=None, contrast=None, saturation=None, hue=None).hue is None
    assert AT.ColorJitter(brightness=2).brightness == (0.0, 3.0)
    assert AT.ColorJitter(contrast=0.2).contrast == (0.8, 1.2)
    assert AT.ColorJitter(saturation=1.5).saturation == (0.0, 2.5)
    assert AT.ColorJitter(hue=0.5).hue == (-0.5, 0.5)
    assert AT.ColorJitter(brightness=[0.4, 1.7]).brightness == (0.4, 1.7)
    assert AT.ColorJitter(hue=[-0.2, 0.1]).hue == (-0.2, 0.1)
    assert AT.ColorJitter(brightness=(1, 1)).brightness is None
    assert AT.ColorJitter(hue=(0, 0)).hue is None

    for kwargs in [
        {"brightness": -0.1},
        {"contrast": (1.5, 0.5)},
        {"saturation": (-1, 1)},
        {"hue": 0.51},
        {"hue": (-0.2, 0.6)},
    ]:
        with pytest.raises(ValueError):
            AT.ColorJitter(**kwargs)
    for kwargs in [{"brightness": (1, 2, 3)}, {"contrast": "bad"}]:
        with pytest.raises(TypeError):
            AT.ColorJitter(**kwargs)


@pytest.mark.parametrize(
    "name,factor",
    [
        ("brightness", 0.4),
        ("contrast", 1.4),
        ("saturation", 0.6),
        ("hue", 0.1),
        ("hue", -0.25),
    ],
)
def _compat_test_color_jitter_fixed_factors_match_functional(monkeypatch, name, factor):
    monkeypatch.setattr(AT.random, "shuffle", lambda values: None)
    monkeypatch.setattr(AT.random, "uniform", lambda low, high: low)
    image = _rgb_image()
    actual = AT.ColorJitter(**{name: (factor, factor)})(image)
    expected = getattr(F, f"adjust_{name}")(image, factor)
    _assert_pil_matches(actual, expected)


def _compat_test_color_jitter_does_not_sample_disabled_transforms(monkeypatch):
    monkeypatch.setattr(AT.random, "shuffle", lambda values: None)
    calls = []

    def uniform(low, high):
        calls.append((low, high))
        return low

    monkeypatch.setattr(AT.random, "uniform", uniform)
    AT.ColorJitter(brightness=(0.5, 0.75))(_rgb_image())
    assert calls == [(0.5, 0.75)]


@pytest.mark.parametrize("channels", [1, 3])
def _compat_test_grayscale_pil_uses_luminance_path(channels):
    image = _rgb_image()
    actual = AT.Grayscale(channels)(image)
    expected = TV.Grayscale(channels)(image)
    _assert_pil_matches(actual, expected)


@pytest.mark.parametrize(
    "dtype,shape,output_channels",
    [
        (np.float32, (3, 2, 4), 1),
        (np.float32, (3, 2, 4), 3),
        (np.float64, (2, 3, 2, 4), 1),
        (np.float32, (2, 3, 2, 4), 3),
        (np.uint8, (3, 2, 4), 1),
        (np.uint8, (2, 3, 2, 4), 3),
        (np.float32, (1, 2, 4), 1),
        (np.float32, (2, 1, 2, 4), 3),
    ],
)
def _compat_test_grayscale_tn_reference_weights_dtype_and_batches(dtype, shape, output_channels):
    array = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    array = (array % 29).astype(dtype)
    if np.dtype(dtype).kind == "f":
        array = array / 28
    actual = AT.Grayscale(output_channels)(tensor(array))
    expected = F.rgb_to_grayscale(torch.from_numpy(array), output_channels)
    _assert_tensor_matches(actual, expected, exact=dtype != np.float32)


def _compat_test_grayscale_errors():
    with pytest.raises(ValueError):
        AT.Grayscale(2)(tensor(np.ones((3, 2, 2), dtype=np.float32)))
    with pytest.raises(TypeError):
        AT.Grayscale()(tensor(np.ones((2, 2, 3), dtype=np.float32)))
    with pytest.raises(TypeError):
        AT.Grayscale()(tensor(np.ones((2, 3, 4), dtype=np.float32)))
    with pytest.raises(TypeError):
        AT.Grayscale()(np.ones((3, 2, 4), dtype=np.float32))


def _compat_test_random_grayscale_p0_p1_and_input_channels():
    rgb = _rgb_image()
    gray = Image.fromarray(np.arange(35, dtype=np.uint8).reshape(5, 7), mode="L")
    assert AT.RandomGrayscale(p=0)(rgb) is rgb
    _assert_pil_matches(AT.RandomGrayscale(p=1)(rgb), TV.RandomGrayscale(p=1)(rgb))
    _assert_pil_matches(AT.RandomGrayscale(p=1)(gray), TV.RandomGrayscale(p=1)(gray))

    for channels in (1, 3):
        array = _chw(channels, np.float32)
        actual = AT.RandomGrayscale(p=1)(tensor(array))
        expected = TV.RandomGrayscale(p=1)(torch.from_numpy(array))
        _assert_tensor_matches(actual, expected, exact=False)


@pytest.mark.parametrize("factor", [-0.5, -0.25, 0.0, 0.1, 0.5])
def _compat_test_hue_rgb_matches_pil_hsv_path(factor):
    image = _rgb_image(width=11, height=7)
    _assert_pil_matches(AT.Hue(factor)(image), F.adjust_hue(image, factor))


def _compat_test_hue_grayscale_returns_original_and_validates_factor():
    arrays_and_modes = [
        (np.array([[False, True], [True, False]]), "1"),
        (np.arange(12, dtype=np.uint8).reshape(3, 4), "L"),
        (np.arange(12, dtype=np.int32).reshape(3, 4), "I"),
        (np.arange(12, dtype=np.float32).reshape(3, 4), "F"),
    ]
    for array, mode in arrays_and_modes:
        image = Image.fromarray(array, mode=mode)
        assert AT.Hue(0.25)(image) is image
    for factor in (-0.51, 0.51):
        with pytest.raises(ValueError):
            AT.Hue(factor)


@pytest.mark.parametrize("size", [(3, 9), [4, 6]])
def _compat_test_resize_tuple_uses_height_width_order(size):
    image = _rgb_image(width=7, height=5)
    actual = AT.Resize(size)(image)
    expected = TV.Resize(size)(image)
    _assert_pil_matches(actual, expected)
    assert actual.size == (size[1], size[0])


def _compat_test_resize_int_keeps_aspect_ratio():
    image = _rgb_image(width=8, height=5)
    _assert_pil_matches(AT.Resize(4)(image), TV.Resize(4)(image))


@pytest.mark.parametrize("crop_size", [(6, 8), (3, 5), (7, 4), (2, 9)])
def _compat_test_center_crop_padding_and_odd_rounding(crop_size):
    image = _rgb_image(width=8, height=6)
    _assert_pil_matches(AT.CenterCrop(crop_size)(image), TV.CenterCrop(crop_size)(image))


def _compat_test_five_crop_order_and_center_match():
    image = _rgb_image(width=9, height=7)
    actual = AT.FiveCrop((4, 6))(image)
    expected = TV.FiveCrop((4, 6))(image)
    assert len(actual) == 5
    for actual_crop, expected_crop in zip(actual, expected):
        _assert_pil_matches(actual_crop, expected_crop)


@pytest.mark.parametrize("vertical_flip", [False, True])
def _compat_test_ten_crop_flip_order_and_count(vertical_flip):
    image = _rgb_image(width=9, height=7)
    actual = AT.TenCrop((4, 6), vertical_flip=vertical_flip)(image)
    expected = TV.TenCrop((4, 6), vertical_flip=vertical_flip)(image)
    assert len(actual) == len(expected) == 10
    for actual_crop, expected_crop in zip(actual, expected):
        _assert_pil_matches(actual_crop, expected_crop)


@pytest.mark.parametrize(
    "padding,fill",
    [
        (2, 0),
        ((2, 1), (3, 17, 231)),
        ((1, 2, 3, 1), (11, 22, 33)),
        ([2], 9),
    ],
)
def _compat_test_pad_constant_matches(padding, fill):
    image = _rgb_image(width=5, height=4)
    actual = AT.Pad(padding, fill=fill)(image)
    expected = TV.Pad(padding, fill=fill)(image)
    _assert_pil_matches(actual, expected)


@pytest.mark.parametrize("padding_mode", ["edge", "reflect", "symmetric"])
def _compat_test_pad_nonconstant_modes_match(padding_mode):
    image = _rgb_image(width=5, height=4)
    padding = (2, 1, 3, 2)
    actual = AT.Pad(padding, padding_mode=padding_mode)(image)
    expected = TV.Pad(padding, padding_mode=padding_mode)(image)
    _assert_pil_matches(actual, expected)


def _compat_test_pad_validation():
    with pytest.raises(ValueError):
        AT.Pad(1, padding_mode="invalid")
    with pytest.raises(ValueError):
        AT.Pad((1, 2, 3))
    with pytest.raises(TypeError):
        AT.Pad(1, padding_mode=1)
    with pytest.raises(TypeError):
        AT.Pad("1")


def _compat_test_random_rotation_validation_and_sampling(monkeypatch):
    assert AT.RandomRotation(2.5).degrees == [-2.5, 2.5]
    assert AT.RandomRotation((-10, 20)).degrees == [-10.0, 20.0]
    assert AT.RandomRotation(1, interpolation=2).interpolation is AT.InterpolationMode.BILINEAR
    for degrees in (-1, -0.5):
        with pytest.raises(ValueError):
            AT.RandomRotation(degrees)
    with pytest.raises(ValueError):
        AT.RandomRotation((1, 2, 3))
    with pytest.raises(ValueError):
        AT.RandomRotation(1, center=(1, 2, 3))
    with pytest.raises(TypeError):
        AT.RandomRotation(1, fill=object())
    for interpolation in (6, "bilinear", None):
        with pytest.raises(ValueError):
            AT.RandomRotation(1, interpolation=interpolation)

    calls = []
    monkeypatch.setattr(AT.random, "uniform", lambda low, high: calls.append((low, high)) or high)
    assert AT.RandomRotation.get_params([-7, 13]) == 13
    assert calls == [(-7.0, 13.0)]


def _compat_test_random_rotation_fixed_angle_matches_pil(monkeypatch):
    monkeypatch.setattr(AT.RandomRotation, "get_params", staticmethod(lambda degrees: 23.0))
    monkeypatch.setattr(TV.RandomRotation, "get_params", staticmethod(lambda degrees: 23.0))
    image = _rgb_image(width=9, height=7)
    actual = AT.RandomRotation(
        30, interpolation=AT.InterpolationMode.BILINEAR, expand=True,
        center=(2.3, 3.4), fill=13,
    )(image)
    expected = TV.RandomRotation(
        30, interpolation=TV.InterpolationMode.BILINEAR, expand=True,
        center=(2.3, 3.4), fill=13,
    )(image)
    _assert_pil_matches(actual, expected)


def _compat_test_random_crop_size_sampling_and_oversize_error():
    assert AT.RandomCrop(4).size == (4, 4)
    assert AT.RandomCrop([4]).size == (4, 4)
    assert AT.RandomCrop([3, 5]).size == (3, 5)
    with pytest.raises(ValueError):
        AT.RandomCrop((2, 3, 4))

    image = _rgb_image(width=7, height=5)
    original_randint = AT.random.randint
    calls = []

    def randint(low, high):
        calls.append((low, high))
        return high

    AT.random.randint = randint
    try:
        assert AT.RandomCrop.get_params(image, (3, 4)) == (2, 3, 3, 4)
        assert calls == [(0, 2), (0, 3)]
        assert AT.RandomCrop.get_params(image, (5, 7)) == (0, 0, 5, 7)
        assert calls == [(0, 2), (0, 3)]
    finally:
        AT.random.randint = original_randint

    with pytest.raises(ValueError):
        AT.RandomCrop.get_params(image, (6, 7))
    with pytest.raises(ValueError):
        AT.RandomCrop((8, 3), pad_if_needed=False)(image)


@pytest.mark.parametrize(
    "kwargs,params",
    [
        ({"padding": (1, 2), "fill": (3, 17, 231)}, (1, 2, 3, 4)),
        ({"padding": 1, "pad_if_needed": True, "fill": 19}, (1, 1, 4, 5)),
        ({"padding": 1, "fill": 7, "padding_mode": "reflect"}, (1, 2, 3, 4)),
    ],
)
def _compat_test_random_crop_fixed_position_padding_matches(monkeypatch, kwargs, params):
    monkeypatch.setattr(AT.RandomCrop, "get_params", staticmethod(lambda img, size: params))
    monkeypatch.setattr(TV.RandomCrop, "get_params", staticmethod(lambda img, size: params))
    image = _rgb_image(width=5, height=4)
    size = (4, 5) if kwargs.get("pad_if_needed") else (3, 4)
    actual = AT.RandomCrop(size, **kwargs)(image)
    expected = TV.RandomCrop(size, **kwargs)(image)
    _assert_pil_matches(actual, expected)


def _compat_test_random_resized_crop_sampling_formula_and_fallback(monkeypatch):
    image = _rgb_image(width=12, height=8)
    uniform_calls = []
    randint_calls = []

    def uniform(low, high):
        uniform_calls.append((low, high))
        return high

    def randint(low, high):
        randint_calls.append((low, high))
        return high

    monkeypatch.setattr(AT.random, "uniform", uniform)
    monkeypatch.setattr(AT.random, "randint", randint)
    params = AT.RandomResizedCrop.get_params(image, (0.5, 0.5), (0.5, 2.0))
    assert params == (3, 2, 5, 10)
    assert uniform_calls == [(0.5, 0.5), (math.log(0.5), math.log(2.0))]
    assert randint_calls == [(0, 3), (0, 2)]

    uniform_calls.clear()
    monkeypatch.setattr(AT.random, "uniform", lambda low, high: uniform_calls.append((low, high)) or low)
    wide_image = _rgb_image(width=8, height=4)
    assert AT.RandomResizedCrop.get_params(wide_image, (0.0, 0.0), (0.75, 4 / 3)) == (0, 1, 4, 5)
    assert len(uniform_calls) == 20


def _compat_test_random_resized_crop_fixed_crop_and_non_square_resize_match(monkeypatch):
    params = (1, 2, 4, 3)
    monkeypatch.setattr(AT.RandomResizedCrop, "get_params", staticmethod(lambda img, scale, ratio: params))
    monkeypatch.setattr(TV.RandomResizedCrop, "get_params", staticmethod(lambda img, scale, ratio: params))
    image = _rgb_image(width=9, height=7)
    actual = AT.RandomResizedCrop((5, 8), interpolation=AT.InterpolationMode.BICUBIC)(image)
    expected = TV.RandomResizedCrop((5, 8), interpolation=TV.InterpolationMode.BICUBIC)(image)
    _assert_pil_matches(actual, expected)
    assert actual.size == (8, 5)

    assert AT.RandomResizedCrop([4]).size == (4, 4)
    assert AT.RandomResizedCrop(3, interpolation=2).interpolation is AT.InterpolationMode.BILINEAR
    with pytest.raises(TypeError):
        AT.RandomResizedCrop(3, scale=0.5)
    with pytest.raises(TypeError):
        AT.RandomResizedCrop(3, ratio=1.0)
    with pytest.raises(ValueError):
        AT.RandomResizedCrop(3, interpolation=6)


def _compat_test_gaussian_blur_validation_and_sigma_sampling(monkeypatch):
    transform = AT.GaussianBlur([5])
    assert transform.kernel_size == (5, 5)
    assert transform.sigma == (0.1, 2.0)
    assert AT.GaussianBlur(3, sigma=1.2).sigma == (1.2, 1.2)
    assert AT.GaussianBlur(3, sigma=[0.2, 0.7]).sigma == [0.2, 0.7]
    for kernel_size in (0, -3, 2, (3, 4), (3, 3, 3)):
        with pytest.raises(ValueError):
            AT.GaussianBlur(kernel_size)
    for sigma in (0, -1, (0.0, 1.0), (2.0, 1.0), (1.0, 2.0, 3.0), "bad", None):
        with pytest.raises(ValueError):
            AT.GaussianBlur(3, sigma=sigma)

    calls = []
    monkeypatch.setattr(AT.random, "uniform", lambda low, high: calls.append((low, high)) or high)
    assert AT.GaussianBlur.get_params(0.1, 2.0) == 2.0
    assert calls == [(0.1, 2.0)]


@pytest.mark.parametrize("kernel_size,sigma", [((5, 3), 1.25), ((3, 3), 0.65), ((7, 5), 1.8)])
def _compat_test_gaussian_blur_fixed_kernel_matches_reference(kernel_size, sigma):
    image = _rgb_image(width=9, height=7)
    actual = AT.GaussianBlur(kernel_size, sigma=sigma)(image)
    expected = F.gaussian_blur(image, list(kernel_size), [sigma, sigma])
    _assert_pil_matches(actual, expected)


def _compat_test_random_affine_validation_and_sampling_boundaries(monkeypatch):
    assert AT.RandomAffine(2.5).degrees == [-2.5, 2.5]
    assert AT.RandomAffine(0, shear=3).shear == [-3.0, 3.0]
    assert AT.RandomAffine(0, interpolation=3).interpolation is AT.InterpolationMode.BICUBIC
    for kwargs in (
        {"degrees": -1},
        {"degrees": 0, "translate": (-0.1, 0.2)},
        {"degrees": 0, "translate": (0.1, 1.1)},
        {"degrees": 0, "translate": (0.1,)},
        {"degrees": 0, "scale": (0, 1)},
        {"degrees": 0, "scale": (0.5,)},
        {"degrees": 0, "shear": (1, 2, 3)},
        {"degrees": 0, "center": (1,)},
        {"degrees": 0, "fill": object()},
        {"degrees": 0, "interpolation": 6},
    ):
        with pytest.raises((TypeError, ValueError)):
            AT.RandomAffine(**kwargs)

    calls = []
    monkeypatch.setattr(AT.random, "uniform", lambda low, high: calls.append((low, high)) or high)
    params = AT.RandomAffine.get_params(
        [-20, 30], [0.25, 0.5], [0.8, 1.2], [-5, 10, -2, 4], [8, 6])
    assert params == (30.0, (2, 3), 1.2, (10.0, 4.0))
    assert calls == [(-20.0, 30.0), (-2.0, 2.0), (-3.0, 3.0),
                     (0.8, 1.2), (-5, 10), (-2, 4)]


@pytest.mark.parametrize("fill", [17, [17], (11, 22, 33)])
def _compat_test_random_affine_fixed_params_inverse_matrix_and_fill_match(monkeypatch, fill):
    params = (27.0, (2, -1), 0.83, (12.0, -7.0))
    monkeypatch.setattr(AT.RandomAffine, "get_params", staticmethod(lambda *args: params))
    monkeypatch.setattr(TV.RandomAffine, "get_params", staticmethod(lambda *args: params))
    image = _rgb_image(width=9, height=9)
    actual = AT.RandomAffine(
        30, interpolation=AT.InterpolationMode.BILINEAR, fill=fill, center=(3.2, 2.1))(image)
    expected = TV.RandomAffine(
        30, interpolation=TV.InterpolationMode.BILINEAR, fill=fill, center=(3.2, 2.1))(image)
    _assert_pil_matches(actual, expected)

    with pytest.raises(ValueError):
        AT.RandomAffine(0, fill=(1, 2))(image)


def _compat_test_random_perspective_sampling_uses_last_pixel_and_ranges(monkeypatch):
    calls = []

    def randint(low, high):
        calls.append((low, high))
        return high

    monkeypatch.setattr(AT.random, "randint", randint)
    startpoints, endpoints = AT.RandomPerspective.get_params(9, 7, 0.5)
    assert startpoints == [[0, 0], [8, 0], [8, 6], [0, 6]]
    assert endpoints == [[2, 1], [8, 1], [8, 6], [2, 6]]
    assert calls == [(0, 2), (0, 1), (6, 8), (0, 1),
                     (6, 8), (5, 6), (0, 2), (5, 6)]


def _compat_test_random_perspective_fixed_points_match_and_p0_identity(monkeypatch):
    points = (
        [[0, 0], [8, 0], [8, 6], [0, 6]],
        [[1, 0], [8, 2], [6, 5], [0, 6]],
    )
    monkeypatch.setattr(AT.RandomPerspective, "get_params", staticmethod(lambda *args: points))
    monkeypatch.setattr(TV.RandomPerspective, "get_params", staticmethod(lambda *args: points))
    image = _rgb_image(width=9, height=7)
    actual = AT.RandomPerspective(p=1, interpolation=AT.InterpolationMode.BILINEAR, fill=9)(image)
    expected = TV.RandomPerspective(p=1, interpolation=TV.InterpolationMode.BILINEAR, fill=9)(image)
    _assert_pil_matches(actual, expected)

    assert AT.RandomPerspective(p=0)(image) is image
    assert AT.RandomPerspective(interpolation=2).interpolation is AT.InterpolationMode.BILINEAR
    with pytest.raises(ValueError):
        AT.RandomPerspective(interpolation=6)
    with pytest.raises(TypeError):
        AT.RandomPerspective(fill=object())
    with pytest.raises(ValueError):
        AT.RandomPerspective(p=1, fill=(1, 2))(image)


def _compat_test_random_erasing_sampling_formula_random_values_and_fallback(monkeypatch):
    image = tensor(np.ones((3, 8, 12), dtype=np.float32))
    uniform_calls = []
    randint_calls = []
    expected_random = np.random.default_rng(123).standard_normal((3, 7, 3), dtype=np.float32)

    def uniform(low, high):
        uniform_calls.append((low, high))
        return high

    def randint(low, high):
        randint_calls.append((low, high))
        return high

    monkeypatch.setattr(AT.random, "uniform", uniform)
    monkeypatch.setattr(AT.random, "randint", randint)
    monkeypatch.setattr(AT.np.random, "standard_normal",
                        lambda shape: expected_random.astype(np.float64))
    i, j, h, w, value = AT.RandomErasing.get_params(image, (0.25, 0.25), (2.0, 2.0), None)
    assert (i, j, h, w) == (1, 9, 7, 3)
    assert value.dtype == np.float32
    assert value.shape == (3, 7, 3)
    np.testing.assert_array_equal(_numpy(value), expected_random)
    assert uniform_calls == [(0.25, 0.25), (math.log(2.0), math.log(2.0))]
    assert randint_calls == [(0, 1), (0, 9)]

    uniform_calls.clear()
    i, j, h, w, value = AT.RandomErasing.get_params(image, (1.0, 1.0), (1.0, 1.0), [0.0])
    assert (i, j, h, w) == (0, 0, 8, 12)
    assert value is image
    assert len(uniform_calls) == 20


@pytest.mark.parametrize(
    "dtype,erase_value,fill",
    [
        (np.float32, 0.25, [0.25]),
        (np.float64, [0.1, 0.2, 0.3], [0.1, 0.2, 0.3]),
        (np.uint8, [7, 23, 41], [7, 23, 41]),
    ],
)
def _compat_test_random_erasing_fixed_values_match_dtype_shape_and_copy(monkeypatch, dtype, erase_value, fill):
    fill_array = np.asarray(fill, dtype=np.float32).reshape(-1, 1, 1)
    monkeypatch.setattr(
        AT.RandomErasing, "get_params",
        staticmethod(lambda img, scale, ratio, value: (1, 2, 2, 3, tensor(fill_array.copy()))))
    monkeypatch.setattr(
        TV.RandomErasing, "get_params",
        staticmethod(lambda img, scale, ratio, value: (1, 2, 2, 3, torch.from_numpy(fill_array.copy()))))
    array = (np.arange(3 * 6 * 8).reshape(3, 6, 8) % 101).astype(dtype)
    if np.dtype(dtype).kind == "f":
        array /= 100
    original = tensor(array.copy())
    expected_input = torch.from_numpy(array.copy())
    actual = AT.RandomErasing(p=1, value=erase_value, inplace=False)(original)
    expected = TV.RandomErasing(p=1, value=erase_value, inplace=False)(expected_input)
    _assert_tensor_matches(actual, expected)
    assert actual is not original
    np.testing.assert_array_equal(_numpy(original), array)


def _compat_test_random_erasing_fixed_random_fill_supports_leading_batch(monkeypatch):
    fill = np.linspace(-1, 1, 3 * 2 * 2, dtype=np.float32).reshape(3, 2, 2)
    seen_values = []

    def adnn_params(img, scale, ratio, value):
        seen_values.append(value)
        return 1, 2, 2, 2, tensor(fill.copy())

    monkeypatch.setattr(AT.RandomErasing, "get_params", staticmethod(adnn_params))
    monkeypatch.setattr(
        TV.RandomErasing, "get_params",
        staticmethod(lambda img, scale, ratio, value: (1, 2, 2, 2, torch.from_numpy(fill.copy()))))
    array = np.arange(2 * 3 * 6 * 8, dtype=np.float32).reshape(2, 3, 6, 8) / 100
    actual = AT.RandomErasing(p=1, value="random")(tensor(array))
    expected = TV.RandomErasing(p=1, value="random")(torch.from_numpy(array))
    _assert_tensor_matches(actual, expected)
    assert seen_values == [None]


def _compat_test_random_erasing_inplace_p0_and_validation(monkeypatch):
    array = np.arange(3 * 6 * 8, dtype=np.float32).reshape(3, 6, 8) / 100
    original = tensor(array.copy())
    assert AT.RandomErasing(p=0)(original) is original
    np.testing.assert_array_equal(_numpy(original), array)

    monkeypatch.setattr(AT.RandomErasing, "get_params",
                        staticmethod(lambda img, scale, ratio, value: (1, 2, 2, 3, tensor(np.array([[[0.5]]])))))
    returned = AT.RandomErasing(p=1, value=0.5, inplace=True)(original)
    assert returned is original
    np.testing.assert_array_equal(_numpy(original)[:, 1:3, 2:5], np.full((3, 2, 3), 0.5))

    for kwargs in (
        {"value": object()}, {"value": "bad"}, {"scale": 0.2}, {"ratio": 1.0},
        {"scale": (-0.1, 0.2)}, {"scale": (0.1, 1.1)}, {"p": -0.1}, {"p": 1.1},
    ):
        with pytest.raises((TypeError, ValueError)):
            AT.RandomErasing(**kwargs)
    with pytest.raises(ValueError):
        AT.RandomErasing(p=1, value=[1, 2])(tensor(array.copy()))
    with pytest.raises(TypeError):
        AT.RandomErasing(p=1)(array)
    with pytest.raises(ValueError):
        AT.RandomErasing(p=1)(tensor(np.ones((3, 4), dtype=np.float32)))


# ==================== Stage 3: AutoAugment / SanitizeBoundingBox ====================

from torchvision.transforms import autoaugment as TV_AA
from torchvision.transforms.v2 import functional as TV_F2


@pytest.mark.parametrize(
    "policy,reference_policy",
    [
        ("imagenet", TV.AutoAugmentPolicy.IMAGENET),
        (TV.AutoAugmentPolicy.IMAGENET, TV.AutoAugmentPolicy.IMAGENET),
        ("cifar10", TV.AutoAugmentPolicy.CIFAR10),
        (TV.AutoAugmentPolicy.CIFAR10, TV.AutoAugmentPolicy.CIFAR10),
        ("svhn", TV.AutoAugmentPolicy.SVHN),
        (TV.AutoAugmentPolicy.SVHN, TV.AutoAugmentPolicy.SVHN),
        (AT.AutoAugmentPolicy.SVHN, TV.AutoAugmentPolicy.SVHN),
    ],
)
def _compat_test_autoaugment_policy_resolution_and_tables(policy, reference_policy):
    actual = AT.AutoAugment(policy=policy)
    expected = TV.AutoAugment(policy=reference_policy)
    assert len(actual.policies) == len(expected.policies) == 25
    assert [tuple(op) for op in actual.policies] == [tuple(op) for op in expected.policies]
    assert actual.interpolation is AT.InterpolationMode.NEAREST
    assert actual.fill is None
    assert repr(actual) == f"AutoAugment(policy={reference_policy}, fill=None)"


def _compat_test_autoaugment_invalid_policy_and_repr():
    with pytest.raises(ValueError):
        AT.AutoAugment(policy="unknown")
    with pytest.raises(ValueError):
        AT.AutoAugment(policy=object())
    transform = AT.AutoAugment(policy="cifar10", interpolation=2, fill=13)
    assert transform.interpolation is AT.InterpolationMode.BILINEAR
    assert "AutoAugmentPolicy.CIFAR10" in repr(transform)
    assert "fill=13" in repr(transform)


@pytest.mark.parametrize(
    "policy_id,policy,interpolation",
    [
        (0, "imagenet", AT.InterpolationMode.NEAREST),
        (10, "imagenet", AT.InterpolationMode.NEAREST),
        (17, "imagenet", AT.InterpolationMode.NEAREST),
        (18, "imagenet", AT.InterpolationMode.BILINEAR),
        (1, "cifar10", AT.InterpolationMode.BILINEAR),
        (3, "cifar10", AT.InterpolationMode.NEAREST),
        (0, "svhn", AT.InterpolationMode.NEAREST),
        (15, "svhn", AT.InterpolationMode.BILINEAR),
    ],
)
def _compat_test_autoaugment_fixed_policy_matches_reference(monkeypatch, policy_id, policy, interpolation):
    image = _rgb_image(width=11, height=9)
    tv_policy = TV.AutoAugmentPolicy[policy.upper()]
    tv_interpolation = TV.InterpolationMode[interpolation.name]
    signs = [0, 1]
    monkeypatch.setattr(AT.AutoAugment, "get_params",
                        staticmethod(lambda n: (policy_id, [1.0, 1.0], signs)))
    monkeypatch.setattr(TV.AutoAugment, "get_params",
                        staticmethod(lambda n: (policy_id, torch.tensor([1.0, 1.0]), torch.tensor(signs))))
    actual = AT.AutoAugment(policy=policy, interpolation=interpolation, fill=13)(image)
    expected = TV.AutoAugment(policy=tv_policy, interpolation=tv_interpolation, fill=13)(image)
    _assert_pil_matches(actual, expected)


def _compat_test_autoaugment_tn_uint8_matches_reference_for_deterministic_ops(monkeypatch):
    array = (np.arange(3 * 8 * 10).reshape(3, 8, 10) % 251).astype(np.uint8)
    signs = [1, 1]
    monkeypatch.setattr(AT.AutoAugment, "get_params",
                        staticmethod(lambda n: (0, [0.0, 0.0], signs)))
    monkeypatch.setattr(TV.AutoAugment, "get_params",
                        staticmethod(lambda n: (0, torch.tensor([0.0, 0.0]), torch.tensor(signs))))
    actual = AT.AutoAugment()(tensor(array))
    expected = TV.AutoAugment()(torch.from_numpy(array))
    _assert_tensor_matches(actual, expected)


def _compat_test_autoaugment_randaugment_trivial_repr_fields():
    rand = AT.RandAugment(num_ops=3, magnitude=7, num_magnitude_bins=11, interpolation=2, fill=9)
    assert rand.num_ops == 3 and rand.magnitude == 7 and rand.num_magnitude_bins == 11
    assert rand.interpolation is AT.InterpolationMode.BILINEAR and rand.fill == 9
    assert repr(rand) == (
        "RandAugment(num_ops=3, magnitude=7, num_magnitude_bins=11, "
        "interpolation=InterpolationMode.BILINEAR, fill=9)"
    )
    trivial = AT.TrivialAugmentWide(num_magnitude_bins=11, interpolation=2, fill=9)
    assert repr(trivial) == (
        "TrivialAugmentWide(num_magnitude_bins=11, "
        "interpolation=InterpolationMode.BILINEAR, fill=9)"
    )


def _compat_test_randaugment_ops_magnitudes_and_sampling(monkeypatch):
    image = _rgb_image(width=9, height=7)
    space = AT.RandAugment._augmentation_space(31, (7, 9))
    assert list(space) == ["Identity", "ShearX", "ShearY", "TranslateX", "TranslateY",
                           "Rotate", "Brightness", "Color", "Contrast", "Sharpness",
                           "Posterize", "Solarize", "AutoContrast", "Equalize"]
    assert space["Posterize"][0][9] == 7
    assert space["Rotate"][0][9] == pytest.approx(9.0)
    assert space["TranslateX"][0][30] == pytest.approx(150.0 / 331.0 * 9)

    # 同一个 op 可重复被抽中，且幅度来自 magnitude 索引而不是截断 num_ops
    choices = []
    monkeypatch.setattr(AT.random, "choice", lambda ops: choices.append("x") or "Rotate")
    monkeypatch.setattr(AT.random, "randint", lambda low, high: 0)
    actual = AT.RandAugment(num_ops=3, magnitude=9)(image)
    assert len(choices) == 3
    expected = image
    for _ in range(3):
        expected = TV_AA._apply_op(expected, "Rotate", 9.0,
                                   TV.InterpolationMode.NEAREST, None)
    _assert_pil_matches(actual, expected)


def _compat_test_trivialaugmentwide_ops_magnitudes_and_sampling(monkeypatch):
    image = _rgb_image(width=9, height=7)
    space = AT.TrivialAugmentWide._augmentation_space(31)
    assert list(space) == ["Identity", "ShearX", "ShearY", "TranslateX", "TranslateY",
                           "Rotate", "Brightness", "Color", "Contrast", "Sharpness",
                           "Posterize", "Solarize", "AutoContrast", "Equalize"]
    assert space["Posterize"][0][31 // 2] == 5
    assert space["Rotate"][0][-1] == pytest.approx(135.0)

    monkeypatch.setattr(AT.random, "choice", lambda ops: "ShearX")
    monkeypatch.setattr(AT.random, "randrange", lambda n: 30)
    monkeypatch.setattr(AT.random, "randint", lambda low, high: 1)
    actual = AT.TrivialAugmentWide()(image)
    magnitude = -float(space["ShearX"][0][30])
    expected = TV_AA._apply_op(image, "ShearX", magnitude, TV.InterpolationMode.NEAREST, None)
    _assert_pil_matches(actual, expected)


def _compat_test_autoaugment_tensor_and_pil_backend_differences_are_bounded(monkeypatch):
    image = _rgb_image(width=11, height=9)
    array = np.array(image)
    monkeypatch.setattr(AT.AutoAugment, "get_params",
                        staticmethod(lambda n: (0, [1.0, 1.0], [1, 0])))
    monkeypatch.setattr(TV.AutoAugment, "get_params",
                        staticmethod(lambda n: (0, torch.tensor([1.0, 1.0]), torch.tensor([1, 0]))))
    actual = AT.AutoAugment(interpolation=AT.InterpolationMode.BILINEAR, fill=17)(tensor(array.transpose(2, 0, 1)))
    expected = TV.AutoAugment(interpolation=TV.InterpolationMode.BILINEAR, fill=17)(torch.from_numpy(array.transpose(2, 0, 1)))
    # TN 经 PIL 后端，允许抗锯齿/旋转实现带来的量化差异
    assert tuple(actual.shape) == tuple(expected.shape)
    assert np.abs(_numpy(actual).astype(np.int16) - expected.numpy().astype(np.int16)).max() <= 8


def _compat_test_sanitize_bounding_box_validation_and_legacy_call():
    for kwargs in ({"min_size": 0.5}, {"min_size": 0}, {"min_area": 0.5}):
        with pytest.raises(ValueError):
            AT.SanitizeBoundingBox(**kwargs)

    boxes = tensor(np.array([
        [10, 10, 50, 50],
        [5, 5, 100, 100],
        [0, 0, 1, 1],
        [60, 60, 40, 40],
        [-5, -5, 10, 10],
    ], dtype=np.float32))
    labels = tensor(np.array([1, 2, 3, 4, 5], dtype=np.int64))
    valid_boxes, valid_labels = AT.SanitizeBoundingBox(min_size=5)(boxes, labels)
    np.testing.assert_array_equal(_numpy(valid_boxes), np.array([[10, 10, 50, 50], [5, 5, 100, 100]], dtype=np.float32))
    np.testing.assert_array_equal(_numpy(valid_labels), np.array([1, 2], dtype=np.int64))


def _compat_test_sanitize_bounding_box_canvas_size_filters_bounds_and_infinity():
    boxes = np.array([
        [0, 0, 10, 10],
        [90, 0, 101, 10],      # 右越界
        [0, 90, 10, 101],      # 下越界
        [0, 0, np.inf, 10],    # 正无穷
        [0, 0, 100, 100],      # 边界允许
    ], dtype=np.float32)
    actual = AT.SanitizeBoundingBox()(tensor(boxes), canvas_size=(100, 100))
    expected = TV_F2.sanitize_bounding_boxes(
        torch.from_numpy(boxes), format="XYXY", canvas_size=(100, 100))[0]
    _assert_tensor_matches(actual, expected)


def _compat_test_sanitize_bounding_box_min_area_and_formats():
    boxes = np.array([
        [10, 10, 40, 40],
        [0, 0, 5, 5],
        [60, 60, 80, 70],
    ], dtype=np.float32)
    result = AT.SanitizeBoundingBox(min_size=1, min_area=100)(tensor(boxes), canvas_size=(100, 100))
    np.testing.assert_array_equal(_numpy(result), boxes[[0, 2]])

    # 非 XYXY 格式过滤后保持原格式
    xywh = np.array([[10, 10, 30, 30], [0, 0, 5, 5], [60, 60, 20, 10]], dtype=np.float32)
    result_xywh = AT.SanitizeBoundingBox(min_area=50)(tensor(xywh), canvas_size=(100, 100), format="XYWH")
    _assert_tensor_matches(result_xywh, torch.from_numpy(xywh[[0, 2]]))

    cxcywh = np.array([[25, 25, 30, 30], [2, 2, 5, 5], [70, 65, 20, 10]], dtype=np.float32)
    result_cxcywh = AT.SanitizeBoundingBox(min_area=50)(tensor(cxcywh), canvas_size=(100, 100), format="CXCYWH")
    _assert_tensor_matches(result_cxcywh, torch.from_numpy(cxcywh[[0, 2]]))
    with pytest.raises(ValueError):
        AT.SanitizeBoundingBox()(tensor(xywh), format="BAD")


def _compat_test_sanitize_bounding_box_labels_getter_and_multiple_tensors():
    boxes = tensor(np.array([[0, 0, 2, 2], [10, 10, 40, 40], [50, 50, 51, 51]], dtype=np.float32))
    labels = tensor(np.array([1, 2, 3], dtype=np.int64))
    areas = tensor(np.array([1.0, 900.0, 1.0], dtype=np.float32))

    called = []

    def labels_getter(inputs):
        called.append(inputs)
        return (inputs[1], inputs[2])

    result = AT.SanitizeBoundingBox(min_size=5, labels_getter=labels_getter)(boxes, labels, areas)
    assert len(called) == 1
    new_boxes, new_labels, new_areas = result
    np.testing.assert_array_equal(_numpy(new_boxes), [[10, 10, 40, 40]])
    np.testing.assert_array_equal(_numpy(new_labels), [2])
    np.testing.assert_array_equal(_numpy(new_areas), [900.0])


def _compat_test_sanitize_bounding_box_structured_sample_and_masks():
    boxes_np = np.array([[0, 0, 2, 2], [10, 10, 40, 40]], dtype=np.float32)
    labels_np = np.array([1, 2], dtype=np.int64)
    masks_np = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    sample = {
        "boxes": tensor(boxes_np),
        "labels": tensor(labels_np),
        "masks": tensor(masks_np),
        "image": tensor(np.zeros((3, 4, 4), dtype=np.float32)),
    }
    result = AT.SanitizeBoundingBox(min_size=5)(sample)
    np.testing.assert_array_equal(_numpy(result["boxes"]), [[10, 10, 40, 40]])
    np.testing.assert_array_equal(_numpy(result["labels"]), [2])
    np.testing.assert_array_equal(_numpy(result["masks"]), masks_np[[1]])
    np.testing.assert_array_equal(_numpy(result["image"]), np.zeros((3, 4, 4), dtype=np.float32))
    assert set(result) == set(sample)


# ==================== Stage 4: 构造签名 / TN 覆盖 / repr ====================

from torchvision.transforms import functional as TV_F


def _compat_test_to_pil_image_mode_parameter_and_repr():
    array = np.linspace(-1, 1, 12, dtype=np.float32).reshape(1, 3, 4)
    actual = AT.ToPILImage("F")(tensor(array))
    expected = TV.ToPILImage("F")(torch.from_numpy(array))
    _assert_pil_matches(actual, expected)
    assert repr(AT.ToPILImage("F")) == "ToPILImage(mode=F)"
    assert repr(AT.ToPILImage()) == "ToPILImage()"
    with pytest.raises(ValueError):
        AT.ToPILImage("RGB")(tensor(array))
    with pytest.raises(ValueError):
        AT.ToPILImage("F")(tensor(np.zeros((3, 2, 2), dtype=np.uint8)))


@pytest.mark.parametrize("size,max_size", [(4, 6), (6, 8), (3, 10)])
def _compat_test_resize_max_size_and_repr(size, max_size):
    image = _rgb_image(width=16, height=8)
    actual = AT.Resize(size, max_size=max_size)(image)
    expected = TV.Resize(size, max_size=max_size)(image)
    _assert_pil_matches(actual, expected)
    transform = AT.Resize((3, 4), interpolation=2, max_size=None, antialias=False)
    assert repr(transform) == ("Resize(size=(3, 4), interpolation=bilinear, "
                               "max_size=None, antialias=False)")
    with pytest.raises(ValueError):
        AT.Resize(4, max_size=4)(image)
    with pytest.raises(ValueError):
        AT.Resize((3, 4), max_size=8)(image)


def _compat_test_resize_tn_uint8_matches_pil_backend():
    array = (np.arange(3 * 8 * 16).reshape(3, 8, 16) % 251).astype(np.uint8)
    transform = AT.Resize((5, 9), interpolation=AT.InterpolationMode.BILINEAR)
    actual = transform(tensor(array))
    pil_input = AT.ToPILImage()(tensor(array))
    expected = AT.PILToTensor()(transform(pil_input))
    _assert_tensor_matches(actual, expected)


def _compat_test_resize_tn_float_preserves_dtype_and_close_to_reference():
    array = (np.arange(3 * 8 * 16).reshape(3, 8, 16) % 251).astype(np.float32) / 250.0
    actual = AT.Resize((5, 9), interpolation=AT.InterpolationMode.BILINEAR)(tensor(array))
    expected = TV_F.resize(torch.from_numpy(array), [5, 9], TV.Resize((5, 9)).interpolation)
    assert actual.dtype == np.float32
    assert actual.shape == (3, 5, 9)
    np.testing.assert_allclose(_numpy(actual), expected.numpy(), atol=0.03)


def _compat_test_tn_crop_flip_pad_exact_matches_torchvision():
    array = (np.arange(3 * 7 * 9).reshape(3, 7, 9) % 101).astype(np.uint8)
    img, ref = tensor(array), torch.from_numpy(array)
    _assert_tensor_matches(AT.CenterCrop((5, 6))(img), TV.CenterCrop((5, 6))(ref))
    _assert_tensor_matches(AT.CenterCrop((9, 11))(img), TV.CenterCrop((9, 11))(ref))
    for actual_crop, expected_crop in zip(AT.FiveCrop((4, 6))(img), TV.FiveCrop((4, 6))(ref)):
        _assert_tensor_matches(actual_crop, expected_crop)
    for vertical in (False, True):
        for actual_crop, expected_crop in zip(
                AT.TenCrop((4, 6), vertical_flip=vertical)(img),
                TV.TenCrop((4, 6), vertical_flip=vertical)(ref)):
            _assert_tensor_matches(actual_crop, expected_crop)
    for padding_mode in ("constant", "edge", "reflect", "symmetric"):
        kwargs = {"fill": 17} if padding_mode == "constant" else {}
        _assert_tensor_matches(
            AT.Pad((2, 1, 3, 2), padding_mode=padding_mode, **kwargs)(img),
            TV.Pad((2, 1, 3, 2), padding_mode=padding_mode, **kwargs)(ref))
    _assert_tensor_matches(AT.RandomHorizontalFlip(p=1)(img), TV.RandomHorizontalFlip(p=1)(ref))
    _assert_tensor_matches(AT.RandomVerticalFlip(p=1)(img), TV.RandomVerticalFlip(p=1)(ref))
    assert repr(AT.Pad(2, fill=1, padding_mode="edge")) == "Pad(padding=2, fill=1, padding_mode=edge)"


def _compat_test_tn_random_crop_with_padding_matches_reference(monkeypatch):
    params = (1, 2, 4, 5)
    monkeypatch.setattr(AT.RandomCrop, "get_params", staticmethod(lambda img, size: params))
    monkeypatch.setattr(TV.RandomCrop, "get_params", staticmethod(lambda img, size: params))
    array = (np.arange(3 * 5 * 6).reshape(3, 5, 6) % 97).astype(np.uint8)
    img, ref = tensor(array), torch.from_numpy(array)
    for kwargs in (
        {"padding": 1, "fill": 13},
        {"padding": (1, 2), "padding_mode": "reflect"},
        {"pad_if_needed": True, "fill": 7},
    ):
        _assert_tensor_matches(AT.RandomCrop((7, 9), **kwargs)(img), TV.RandomCrop((7, 9), **kwargs)(ref))
    monkeypatch.setattr(AT.RandomResizedCrop, "get_params",
                        staticmethod(lambda img, scale, ratio: (1, 2, 3, 4)))
    monkeypatch.setattr(TV.RandomResizedCrop, "get_params",
                        staticmethod(lambda img, scale, ratio: (1, 2, 3, 4)))
    size = (4, 5)
    transform = AT.RandomResizedCrop(size, interpolation=AT.InterpolationMode.NEAREST)
    actual = transform(img)
    expected = AT.PILToTensor()(transform(AT.ToPILImage()(img)))
    _assert_tensor_matches(actual, expected)
    assert repr(AT.RandomResizedCrop(size, antialias=False)) == (
        "RandomResizedCrop(size=(4, 5), scale=(0.08, 1.0), ratio=(0.75, 1.3333), "
        "interpolation=bilinear, antialias=False)")


def _compat_test_tn_rotation_affine_perspective_match_pil_backend(monkeypatch):
    array = (np.arange(3 * 7 * 9).reshape(3, 7, 9) % 101).astype(np.uint8)
    img, ref = tensor(array), torch.from_numpy(array)
    pil_input = AT.ToPILImage()(img)

    monkeypatch.setattr(AT.RandomRotation, "get_params", staticmethod(lambda degrees: 23.0))
    transform = AT.RandomRotation(30, interpolation=AT.InterpolationMode.BILINEAR,
                                  expand=False, fill=13)
    _assert_tensor_matches(transform(img), AT.PILToTensor()(transform(pil_input)))

    params = (27.0, (2, -1), 0.83, (12.0, -7.0))
    monkeypatch.setattr(AT.RandomAffine, "get_params", staticmethod(lambda *args: params))
    transform = AT.RandomAffine(30, interpolation=AT.InterpolationMode.BILINEAR, fill=11)
    _assert_tensor_matches(transform(img), AT.PILToTensor()(transform(pil_input)))

    points = ([[0, 0], [8, 0], [8, 6], [0, 6]], [[1, 0], [8, 2], [6, 5], [0, 6]])
    monkeypatch.setattr(AT.RandomPerspective, "get_params", staticmethod(lambda *args: points))
    transform = AT.RandomPerspective(p=1, interpolation=AT.InterpolationMode.BILINEAR, fill=9)
    _assert_tensor_matches(transform(img), AT.PILToTensor()(transform(pil_input)))
    assert repr(AT.RandomPerspective(p=0.4)) == "RandomPerspective(p=0.4)"


def _compat_test_tn_gaussian_blur_matches_reference():
    array = (np.arange(3 * 7 * 9).reshape(3, 7, 9) % 251).astype(np.float32) / 250.0
    actual = AT.GaussianBlur((5, 3), sigma=1.25)(tensor(array))
    expected = TV_F.gaussian_blur(torch.from_numpy(array), [5, 3], [1.25, 1.25])
    _assert_tensor_matches(actual, expected, exact=False)


def _compat_test_tn_color_ops_match_reference():
    array = (np.arange(3 * 6 * 8).reshape(3, 6, 8) % 201).astype(np.uint8)
    img, ref = tensor(array), torch.from_numpy(array)
    _assert_tensor_matches(AT.Invert()(img), TV_F.invert(ref))
    for bits in (0, 1, 4, 8):
        _assert_tensor_matches(AT.Posterize(bits)(img), TV_F.posterize(ref, bits))
    for threshold in (0, 64, 128, 255):
        _assert_tensor_matches(AT.Solarize(threshold)(img), TV_F.solarize(ref, threshold))
    _assert_tensor_matches(AT.AutoContrast()(img), TV_F.autocontrast(ref))
    _assert_tensor_matches(AT.Equalize()(img), TV_F.equalize(ref))

    float_array = array.astype(np.float32) / 200.0
    fimg, fref = tensor(float_array), torch.from_numpy(float_array)
    for name, factor in (("adjust_brightness", 1.4), ("adjust_contrast", 0.6),
                         ("adjust_saturation", 1.7), ("adjust_sharpness", 2.0)):
        transform = {
            "adjust_brightness": AT.Brightness(factor),
            "adjust_contrast": AT.Contrast(factor),
            "adjust_saturation": AT.Saturation(factor),
            "adjust_sharpness": AT.Sharpness(factor),
        }[name]
        _assert_tensor_matches(transform(fimg), getattr(TV_F, name)(fref, factor),
                               exact=False)


def _compat_test_tn_color_jitter_fixed_factors_match_sequential_reference(monkeypatch):
    monkeypatch.setattr(AT.random, "shuffle", lambda values: None)
    monkeypatch.setattr(AT.random, "uniform", lambda low, high: low)
    array = (np.arange(3 * 6 * 8).reshape(3, 6, 8) % 201).astype(np.float32) / 200.0
    img, ref = tensor(array), torch.from_numpy(array)
    transform = AT.ColorJitter(brightness=(0.5, 0.5), contrast=(1.3, 1.3),
                               saturation=(0.7, 0.7), hue=(0.2, 0.2))
    actual = transform(img)
    expected = TV_F.adjust_contrast(TV_F.adjust_brightness(ref, 0.5), 1.3)
    expected = TV_F.adjust_hue(TV_F.adjust_saturation(expected, 0.7), 0.2)
    assert tuple(actual.shape) == tuple(expected.shape)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(_numpy(actual), expected.numpy(), atol=0.02)


# ==================== Stage 5: 剩余参数校验 / 采样与数值对齐 ====================


def _compat_test_color_jitter_get_params_sampling_order(monkeypatch):
    shuffled = []
    calls = []

    def shuffle(values):
        shuffled.append(list(values))
        values.reverse()

    def uniform(low, high):
        calls.append((low, high))
        return low + 0.01

    monkeypatch.setattr(AT.random, "shuffle", shuffle)
    monkeypatch.setattr(AT.random, "uniform", uniform)
    transform = AT.ColorJitter(brightness=(0.2, 0.4), contrast=(0.5, 0.7),
                               saturation=(0.8, 1.0), hue=(-0.1, 0.1))
    fn_idx, b, c, s, h = transform.get_params(
        transform.brightness, transform.contrast, transform.saturation, transform.hue)
    assert fn_idx == [3, 2, 1, 0]
    assert shuffled == [[0, 1, 2, 3]]
    # 采样顺序与 torchvision 一致：brightness、contrast、saturation、hue
    assert calls == [(0.2, 0.4), (0.5, 0.7), (0.8, 1.0), (-0.1, 0.1)]
    assert (b, c, s, h) == pytest.approx((0.21, 0.51, 0.81, -0.09))

    calls.clear()
    fn_idx, b, c, s, h = AT.ColorJitter.get_params((0.2, 0.4), None, (0.8, 1.0), None)
    assert calls == [(0.2, 0.4), (0.8, 1.0)]
    assert b is not None and c is None and s is not None and h is None


def _compat_test_color_jitter_call_uses_get_params_order(monkeypatch):
    params = ([1, 2, 0, 3], 0.6, 1.4, 0.7, 0.1)
    monkeypatch.setattr(AT.ColorJitter, "get_params", staticmethod(lambda *args: params))
    transform = AT.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
    image = _rgb_image(width=9, height=7)
    expected = TV_F.adjust_contrast(image, 1.4)
    expected = TV_F.adjust_saturation(expected, 0.7)
    expected = TV_F.adjust_brightness(expected, 0.6)
    expected = TV_F.adjust_hue(expected, 0.1)
    _assert_pil_matches(transform(image), expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def _compat_test_autocontrast_exact_dtypes_batches_and_constant(dtype):
    rng = np.random.RandomState(11)
    if dtype == np.uint8:
        array = rng.randint(0, 256, (2, 3, 5, 6)).astype(dtype)
        constant_value = 7
    else:
        array = rng.rand(2, 3, 5, 6).astype(dtype)
        constant_value = 0.25
    actual = AT.AutoContrast()(tensor(array))
    expected = TV_F.autocontrast(torch.from_numpy(array))
    _assert_tensor_matches(actual, expected)

    constant = np.full((3, 4, 4), constant_value, dtype=dtype)
    _assert_tensor_matches(
        AT.AutoContrast()(tensor(constant)),
        TV_F.autocontrast(torch.from_numpy(constant)),
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("factor", [-0.25, 0.1, 0.5])
def _compat_test_tn_hue_matches_reference(factor, dtype):
    rng = np.random.RandomState(5)
    array = rng.randint(0, 256, (2, 3, 6, 8)).astype(np.uint8)
    if dtype == np.float32:
        array = array.astype(np.float32) / 255.0
    _assert_tensor_matches(
        AT.Hue(factor)(tensor(array)),
        TV_F.adjust_hue(torch.from_numpy(array), factor),
    )


def _compat_test_resize_rejects_float_size():
    for invalid in (4.0, 0.5, object()):
        with pytest.raises(TypeError):
            AT.Resize(invalid)
        with pytest.raises(TypeError):
            TV.Resize(invalid)
    assert AT.Resize([4]).size == [4]
    assert AT.Resize((3, 4)).size == (3, 4)


@pytest.mark.parametrize("padding", [(2, 1), (-1, 2), (-2, -1, 3, 2), [2], (2,)])
def _compat_test_pad_negative_two_tuple_and_batch_matches_reference(padding):
    array = (np.arange(2 * 3 * 5 * 6).reshape(2, 3, 5, 6) % 97).astype(np.uint8)
    img, ref = tensor(array), torch.from_numpy(array)
    for padding_mode in ("constant", "edge", "reflect", "symmetric"):
        kwargs = {"fill": 17} if padding_mode == "constant" else {}
        _assert_tensor_matches(
            AT.Pad(padding, padding_mode=padding_mode, **kwargs)(img),
            TV.Pad(padding, padding_mode=padding_mode, **kwargs)(ref),
        )


def _compat_test_lambda_validation_and_behavior():
    for invalid in (123, "not callable", None):
        with pytest.raises(TypeError) as actual_error:
            AT.Lambda(invalid)
        with pytest.raises(TypeError) as expected_error:
            TV.Lambda(invalid)
        assert str(actual_error.value) == str(expected_error.value)
    transform = AT.Lambda(lambda img: img.transpose(Image.FLIP_LEFT_RIGHT))
    expected = TV.Lambda(lambda img: img.transpose(Image.FLIP_LEFT_RIGHT))
    image = _rgb_image()
    _assert_pil_matches(transform(image), expected(image))
    assert repr(transform) == "Lambda()"


def _compat_test_transform_base_and_compose_matches():
    image = _rgb_image(width=9, height=7)
    with pytest.raises(NotImplementedError):
        AT.Transform()(image)
    assert repr(AT.Transform()) == "Transform()"

    adnn_chain = AT.Compose([
        AT.Resize((5, 8)), AT.CenterCrop((4, 7)), AT.Pad(1, fill=9), AT.Grayscale(3),
    ])
    tv_chain = TV.Compose([
        TV.Resize((5, 8)), TV.CenterCrop((4, 7)), TV.Pad(1, fill=9), TV.Grayscale(3),
    ])
    _assert_pil_matches(adnn_chain(image), tv_chain(image))


def _compat_test_repr_matches_torchvision():
    pairs = [
        (AT.ToTensor(), TV.ToTensor()),
        (AT.PILToTensor(), TV.PILToTensor()),
        (AT.ToPILImage(), TV.ToPILImage()),
        (AT.ToPILImage("F"), TV.ToPILImage("F")),
        (AT.Normalize([0.5], [0.5]), TV.Normalize([0.5], [0.5])),
        (AT.Resize(256), TV.Resize(256)),
        (AT.Resize((3, 4), interpolation=AT.InterpolationMode.BICUBIC, max_size=8, antialias=False),
         TV.Resize((3, 4), interpolation=TV.InterpolationMode.BICUBIC, max_size=8, antialias=False)),
        (AT.CenterCrop((3, 4)), TV.CenterCrop((3, 4))),
        (AT.RandomHorizontalFlip(0.3), TV.RandomHorizontalFlip(0.3)),
        (AT.RandomVerticalFlip(0.3), TV.RandomVerticalFlip(0.3)),
        (AT.RandomRotation((10, 20), interpolation=AT.InterpolationMode.BILINEAR, expand=True,
                           center=(1, 2), fill=3),
         TV.RandomRotation((10, 20), interpolation=TV.InterpolationMode.BILINEAR, expand=True,
                           center=(1, 2), fill=3)),
        (AT.ColorJitter(brightness=0.2, contrast=(0.3, 0.4), saturation=0.5, hue=0.1),
         TV.ColorJitter(brightness=0.2, contrast=(0.3, 0.4), saturation=0.5, hue=0.1)),
        (AT.Grayscale(3), TV.Grayscale(3)),
        (AT.RandomGrayscale(0.2), TV.RandomGrayscale(0.2)),
        (AT.RandomCrop((3, 4), padding=1), TV.RandomCrop((3, 4), padding=1)),
        (AT.RandomResizedCrop((3, 4), scale=(0.1, 0.9), ratio=(0.5, 2.0),
                              interpolation=AT.InterpolationMode.NEAREST, antialias=False),
         TV.RandomResizedCrop((3, 4), scale=(0.1, 0.9), ratio=(0.5, 2.0),
                              interpolation=TV.InterpolationMode.NEAREST, antialias=False)),
        (AT.FiveCrop((3, 4)), TV.FiveCrop((3, 4))),
        (AT.TenCrop((3, 4), vertical_flip=True), TV.TenCrop((3, 4), vertical_flip=True)),
        (AT.Pad((1, 2, 3, 4), fill=5, padding_mode="edge"),
         TV.Pad((1, 2, 3, 4), fill=5, padding_mode="edge")),
        (AT.Lambda(lambda x: x), TV.Lambda(lambda x: x)),
        (AT.GaussianBlur((3, 5), sigma=(0.1, 2.0)), TV.GaussianBlur((3, 5), sigma=(0.1, 2.0))),
        (AT.RandomAffine(10, translate=(0.1, 0.2), scale=(0.8, 1.2), shear=(1, 2),
                         interpolation=AT.InterpolationMode.BILINEAR, fill=3, center=(1, 2)),
         TV.RandomAffine(10, translate=(0.1, 0.2), scale=(0.8, 1.2), shear=(1, 2),
                         interpolation=TV.InterpolationMode.BILINEAR, fill=3, center=(1, 2))),
        (AT.RandomPerspective(0.3, 0.4, AT.InterpolationMode.BILINEAR, 9),
         TV.RandomPerspective(0.3, 0.4, TV.InterpolationMode.BILINEAR, 9)),
        (AT.RandomErasing(0.3, (0.1, 0.2), (0.5, 1.5), 5, True),
         TV.RandomErasing(0.3, (0.1, 0.2), (0.5, 1.5), 5, True)),
        (AT.AutoAugment(), TV.AutoAugment()),
        (AT.AutoAugment(policy="cifar10", fill=13),
         TV.AutoAugment(policy=TV.AutoAugmentPolicy.CIFAR10, fill=13)),
        (AT.RandAugment(3, 7, 11, AT.InterpolationMode.BILINEAR, 9),
         TV.RandAugment(3, 7, 11, TV.InterpolationMode.BILINEAR, 9)),
        (AT.TrivialAugmentWide(11, AT.InterpolationMode.BILINEAR, 9),
         TV.TrivialAugmentWide(11, TV.InterpolationMode.BILINEAR, 9)),
        (AT.Compose([AT.CenterCrop(10), AT.ToTensor()]),
         TV.Compose([TV.CenterCrop(10), TV.ToTensor()])),
    ]
    for actual, expected in pairs:
        assert repr(actual) == repr(expected)


# ==================== Stage 6: RandomApply/RandomChoice/RandomOrder 等扩展变换 ====================


def _compat_test_random_compose_helpers_repr_and_validation(monkeypatch):
    adnn_list = [AT.CenterCrop(10), AT.ToTensor()]
    tv_list = [TV.CenterCrop(10), TV.ToTensor()]
    repr_pairs = [
        (AT.RandomApply(adnn_list, p=0.3), TV.RandomApply(tv_list, p=0.3)),
        (AT.RandomChoice(adnn_list), TV.RandomChoice(tv_list)),
        (AT.RandomChoice(adnn_list, p=[0.2, 0.8]), TV.RandomChoice(tv_list, p=[0.2, 0.8])),
        (AT.RandomOrder(adnn_list), TV.RandomOrder(tv_list)),
    ]
    for actual, expected in repr_pairs:
        assert repr(actual) == repr(expected)

    with pytest.raises(TypeError) as actual_error:
        AT.RandomChoice(adnn_list, p=0.5)
    with pytest.raises(TypeError) as expected_error:
        TV.RandomChoice(tv_list, p=0.5)
    assert str(actual_error.value) == str(expected_error.value)

    sentinel = object()
    monkeypatch.setattr(AT.random, "random", lambda: 0.2)
    assert AT.RandomApply([lambda img: sentinel], p=0.3)("img") is sentinel
    assert AT.RandomApply([lambda img: sentinel], p=0.1)("img") == "img"

    chosen_calls = []

    def fake_choices(items, weights=None):
        chosen_calls.append((list(items), weights))
        return [items[-1]]

    monkeypatch.setattr(AT.random, "choices", fake_choices)
    transforms = [lambda img: img + 1, lambda img: img * 2]
    assert AT.RandomChoice(transforms, p=[0.25, 0.75])(3) == 6
    assert chosen_calls[-1][1] == [0.25, 0.75]
    assert AT.RandomChoice(transforms)(3) == 6
    assert chosen_calls[-1][1] is None

    monkeypatch.setattr(AT.random, "shuffle", lambda order: order.reverse())
    ordered = AT.RandomOrder([lambda img: img * 2, lambda img: img + 1])
    assert ordered(3) == 8  # 先 +1 再 *2


@pytest.mark.parametrize("name,kwargs,tv_kwargs", [
    ("RandomInvert", {"p": 0.3}, {"p": 0.3}),
    ("RandomPosterize", {"bits": 4, "p": 0.3}, {"bits": 4, "p": 0.3}),
    ("RandomSolarize", {"threshold": 100, "p": 0.3}, {"threshold": 100, "p": 0.3}),
    ("RandomAutocontrast", {"p": 0.3}, {"p": 0.3}),
    ("RandomEqualize", {"p": 0.3}, {"p": 0.3}),
    ("RandomAdjustSharpness", {"sharpness_factor": 2.0, "p": 0.3}, {"sharpness_factor": 2.0, "p": 0.3}),
])
def _compat_test_random_color_wrappers_p_and_behavior(name, kwargs, tv_kwargs, monkeypatch):
    adnn_transform = getattr(AT, name)(**kwargs)
    tv_transform = getattr(TV, name)(**tv_kwargs)
    assert repr(adnn_transform) == repr(tv_transform)

    image = _rgb_image(width=9, height=7)
    array = (np.arange(3 * 7 * 9).reshape(3, 7, 9) % 199).astype(np.uint8)
    tn_image = tensor(array)
    deterministic = {
        "RandomInvert": (AT.Invert(), None, "invert", None),
        "RandomPosterize": (AT.Posterize(4), lambda x: TV_F.posterize(x, 4), "posterize", 4),
        "RandomSolarize": (AT.Solarize(100), lambda x: TV_F.solarize(x, 100), "solarize", 100),
        "RandomAutocontrast": (AT.AutoContrast(), TV_F.autocontrast, "autocontrast", None),
        "RandomEqualize": (AT.Equalize(), TV_F.equalize, "equalize", None),
        "RandomAdjustSharpness": (AT.Sharpness(2.0), lambda x: TV_F.adjust_sharpness(x, 2.0), "sharpness", 2.0),
    }
    deterministic_transform, tv_fn, _, _ = deterministic[name]

    # 未命中概率分支：返回原对象
    monkeypatch.setattr(AT.random, "random", lambda: 0.9)
    assert adnn_transform(image) is image
    assert adnn_transform(tn_image) is tn_image

    # 命中概率分支：与确定性算子对齐
    monkeypatch.setattr(AT.random, "random", lambda: 0.1)
    _assert_pil_matches(adnn_transform(image), deterministic_transform(image))
    _assert_tensor_matches(adnn_transform(tn_image), deterministic_transform(tn_image))
    if tv_fn is not None:
        _assert_pil_matches(adnn_transform(image), tv_fn(image))

    # p=0 永不应用，p=1 必然应用
    monkeypatch.setattr(AT.random, "random", lambda: 0.999)
    assert getattr(AT, name)(**{**kwargs, "p": 0.0})(image) is image
    applied = getattr(AT, name)(**{**kwargs, "p": 1.0})(image)
    _assert_pil_matches(applied, deterministic_transform(image))


def _compat_test_linear_transformation_validation_forward_and_repr():
    rng = np.random.RandomState(0)
    matrix = rng.rand(12, 12).astype(np.float32)
    mean = rng.rand(12).astype(np.float32)
    adnn_transform = AT.LinearTransformation(tensor(matrix), tensor(mean))
    tv_transform = TV.LinearTransformation(torch.from_numpy(matrix), torch.from_numpy(mean))
    assert repr(adnn_transform) == repr(tv_transform)

    def _assert_same_error(actual_fn, expected_fn):
        with pytest.raises(Exception) as actual_error:
            actual_fn()
        with pytest.raises(Exception) as expected_error:
            expected_fn()
        assert type(actual_error.value) is type(expected_error.value)

    _assert_same_error(
        lambda: AT.LinearTransformation(tensor(np.ones((2, 3), dtype=np.float32)), tensor(mean[:2])),
        lambda: TV.LinearTransformation(torch.ones(2, 3), torch.ones(2)),
    )
    _assert_same_error(
        lambda: AT.LinearTransformation(tensor(matrix), tensor(mean[:11])),
        lambda: TV.LinearTransformation(torch.from_numpy(matrix), torch.from_numpy(mean[:11])),
    )
    _assert_same_error(
        lambda: AT.LinearTransformation(tensor(matrix), tensor(mean.astype(np.float64))),
        lambda: TV.LinearTransformation(torch.from_numpy(matrix), torch.from_numpy(mean.astype(np.float64))),
    )

    image = rng.rand(3, 2, 2).astype(np.float32)
    _assert_tensor_matches(adnn_transform(tensor(image)), tv_transform(torch.from_numpy(image)),
                           exact=False)
    batch = rng.rand(2, 3, 2, 2).astype(np.float32)
    _assert_tensor_matches(adnn_transform(tensor(batch)), tv_transform(torch.from_numpy(batch)),
                           exact=False)

    # 输入 dtype 提升与错误检查
    image64 = rng.rand(3, 2, 2)
    actual = adnn_transform(tensor(image64))
    expected = tv_transform(torch.from_numpy(image64))
    assert actual.dtype == expected.numpy().dtype
    np.testing.assert_allclose(_numpy(actual), expected.numpy(), atol=1e-9)

    bad = np.ones((3, 3, 3), dtype=np.float32)
    _assert_same_error(
        lambda: adnn_transform(tensor(bad)),
        lambda: tv_transform(torch.from_numpy(bad)),
    )


def _compat_test_elastic_transform_validation_params_and_forward(monkeypatch):
    def _assert_same_error(actual_fn, expected_fn):
        with pytest.raises(Exception) as actual_error:
            actual_fn()
        with pytest.raises(Exception) as expected_error:
            expected_fn()
        assert type(actual_error.value) is type(expected_error.value)
        assert str(actual_error.value) == str(expected_error.value)

    _assert_same_error(lambda: AT.ElasticTransform(alpha=50), lambda: TV.ElasticTransform(alpha=50))
    _assert_same_error(lambda: AT.ElasticTransform(alpha=[50.0]), lambda: TV.ElasticTransform(alpha=[50.0]))
    _assert_same_error(lambda: AT.ElasticTransform(alpha=[50, 30]), lambda: TV.ElasticTransform(alpha=[50, 30]))
    _assert_same_error(lambda: AT.ElasticTransform(sigma='a'), lambda: TV.ElasticTransform(sigma='a'))
    _assert_same_error(lambda: AT.ElasticTransform(fill='a'), lambda: TV.ElasticTransform(fill='a'))

    assert repr(AT.ElasticTransform()) == repr(TV.ElasticTransform())
    custom = AT.ElasticTransform(alpha=[30.0, 20.0], sigma=[4.0, 6.0],
                                 interpolation=AT.InterpolationMode.NEAREST, fill=(1, 2, 3))
    tv_custom = TV.ElasticTransform(alpha=[30.0, 20.0], sigma=[4.0, 6.0],
                                    interpolation=TV.InterpolationMode.NEAREST, fill=(1, 2, 3))
    assert repr(custom) == repr(tv_custom)

    # get_params 确定性对比：统一替换 numpy/torch 随机源
    rng = np.random.RandomState(7)
    values = [rng.rand(1, 1, 41, 43).astype(np.float32) for _ in range(4)]
    np_iter = iter(values)
    torch_iter = iter([torch.from_numpy(value) for value in values])
    monkeypatch.setattr(AT.np.random, "rand", lambda *shape: next(np_iter))
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: next(torch_iter))
    actual_params = custom.get_params(custom.alpha, custom.sigma, [41, 43])
    expected_params = tv_custom.get_params(tv_custom.alpha, tv_custom.sigma, [41, 43])
    assert actual_params.shape == tuple(expected_params.shape)
    assert actual_params.dtype == expected_params.numpy().dtype
    np.testing.assert_allclose(_numpy(actual_params), expected_params.numpy(), atol=1e-5)

    # 无高斯模糊分支
    values2 = [rng.rand(1, 1, 5, 7).astype(np.float32) for _ in range(4)]
    np_iter2 = iter(values2)
    torch_iter2 = iter([torch.from_numpy(value) for value in values2])
    monkeypatch.setattr(AT.np.random, "rand", lambda *shape: next(np_iter2))
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: next(torch_iter2))
    no_blur = AT.ElasticTransform(alpha=[2.0, 3.0], sigma=[0.0, 0.0])
    tv_no_blur = TV.ElasticTransform(alpha=[2.0, 3.0], sigma=[0.0, 0.0])
    actual_params = no_blur.get_params(no_blur.alpha, no_blur.sigma, [5, 7])
    expected_params = tv_no_blur.get_params(tv_no_blur.alpha, tv_no_blur.sigma, [5, 7])
    np.testing.assert_allclose(_numpy(actual_params), expected_params.numpy(), atol=1e-6)

    # 固定位移场后前向输出与 torchvision 对齐
    displacement = (rng.rand(1, 7, 9, 2).astype(np.float32) * 0.4 - 0.2)
    monkeypatch.setattr(AT.ElasticTransform, "get_params",
                        staticmethod(lambda alpha, sigma, size: tensor(displacement)))
    array = (np.arange(3 * 7 * 9).reshape(3, 7, 9) % 101).astype(np.uint8)
    img, ref = tensor(array), torch.from_numpy(array)
    image = _rgb_image(width=9, height=7)
    for interpolation in (AT.InterpolationMode.BILINEAR, AT.InterpolationMode.NEAREST):
        tv_interp = TV.InterpolationMode[interpolation.name]
        for fill in ([7.0], [1.0, 2.0, 3.0]):
            transform = AT.ElasticTransform(interpolation=interpolation, fill=fill)
            _assert_tensor_matches(
                transform(img),
                TV_F.elastic_transform(ref, torch.from_numpy(displacement), tv_interp, fill),
            )
            _assert_pil_matches(
                transform(image),
                TV_F.elastic_transform(image, torch.from_numpy(displacement), tv_interp, fill),
            )

    # 浮点输入与批量维度
    float_array = (rng.rand(3, 7, 9)).astype(np.float32)
    fill = [0.2, 0.3, 0.4]
    transform = AT.ElasticTransform(interpolation=AT.InterpolationMode.BILINEAR, fill=fill)
    _assert_tensor_matches(
        transform(tensor(float_array)),
        TV_F.elastic_transform(torch.from_numpy(float_array), torch.from_numpy(displacement),
                               TV.InterpolationMode.BILINEAR, fill),
        exact=False,
    )
    batch = np.stack([float_array, float_array[::-1]])
    _assert_tensor_matches(
        transform(tensor(batch)),
        TV_F.elastic_transform(torch.from_numpy(batch), torch.from_numpy(displacement),
                               TV.InterpolationMode.BILINEAR, fill),
        exact=False,
    )

    # 位移场形状不匹配
    monkeypatch.setattr(AT.ElasticTransform, "get_params",
                        staticmethod(lambda alpha, sigma, size: tensor(np.zeros((1, 4, 4, 2), dtype=np.float32))))
    with pytest.raises(ValueError):
        transform(tensor(float_array))


def _compat_test_augmix_validation_space_and_deterministic_forward():
    for severity in (0, 11):
        with pytest.raises(ValueError) as actual_error:
            AT.AugMix(severity=severity)
        with pytest.raises(ValueError) as expected_error:
            TV.AugMix(severity=severity)
        assert str(actual_error.value) == str(expected_error.value)

    assert repr(AT.AugMix()) == repr(TV.AugMix())
    custom = AT.AugMix(severity=5, mixture_width=2, chain_depth=2, alpha=0.5, all_ops=False,
                       interpolation=AT.InterpolationMode.NEAREST, fill=[1.0])
    tv_custom = TV.AugMix(severity=5, mixture_width=2, chain_depth=2, alpha=0.5, all_ops=False,
                          interpolation=TV.InterpolationMode.NEAREST, fill=[1.0])
    assert repr(custom) == repr(tv_custom)

    for all_ops in (True, False):
        adnn_mix = AT.AugMix(all_ops=all_ops)
        tv_mix = TV.AugMix(all_ops=all_ops)
        actual_space = adnn_mix._augmentation_space(10, (5, 7))
        expected_space = tv_mix._augmentation_space(10, (5, 7))
        assert list(actual_space.keys()) == list(expected_space.keys())
        for op_name in actual_space:
            actual_magnitudes, actual_signed = actual_space[op_name]
            expected_magnitudes, expected_signed = expected_space[op_name]
            assert actual_signed == expected_signed
            np.testing.assert_allclose(np.asarray(actual_magnitudes),
                                       expected_magnitudes.numpy(), atol=1e-6)

    # 确定性前向：固定算子与混合权重，验证混合计算与 dtype/后端与非确定性分支
    def deterministic_weights(params):
        rows = np.atleast_2d(np.asarray(params)).shape[0]
        width = np.atleast_2d(np.asarray(params)).shape[1]
        if width == 2:
            return np.tile(np.array([0.4, 0.6], dtype=np.float32), (rows, 1))
        return np.tile(np.array([0.25, 0.35], dtype=np.float32), (rows, 1))

    adnn_mix = AT.AugMix(severity=1, mixture_width=2, chain_depth=1, all_ops=True)
    tv_mix = TV.AugMix(severity=1, mixture_width=2, chain_depth=1, all_ops=True)
    adnn_mix._augmentation_space = lambda num_bins, image_size: {'Invert': (np.float32(0.0), False)}
    tv_mix._augmentation_space = lambda num_bins, image_size: {'Invert': (torch.tensor(0.0), False)}
    adnn_mix._sample_dirichlet = lambda params: deterministic_weights(params)
    tv_mix._sample_dirichlet = lambda params: torch.from_numpy(deterministic_weights(params.numpy()))

    array = (np.arange(3 * 5 * 7).reshape(3, 5, 7) % 101).astype(np.uint8)
    image = AT.ToPILImage()(tensor(array))
    _assert_tensor_matches(adnn_mix(tensor(array)), tv_mix(torch.from_numpy(array)))
    _assert_pil_matches(adnn_mix(image), tv_mix(image))


def main():
    """主测试函数"""
    global IS_RUNNING_AS_SCRIPT
    IS_RUNNING_AS_SCRIPT = True
    print(f"{Colors.HEADER}adnn vision模块测试{Colors.ENDC}")
    print(f"{Colors.OKCYAN}测试MNIST、CIFAR10数据集和transforms类{Colors.ENDC}")

    # 创建测试统计对象
    stats = StatisticsCollector()

    # 运行所有测试
    test_mnist_dataset(stats)
    test_cifar10_dataset(stats)
    test_datasetfolder(stats)
    test_imagefolder(stats)
    test_transforms(stats)
    test_transforms_compat_type_conversion(stats)
    test_transforms_compat_color(stats)
    test_transforms_compat_basic_geometry(stats)
    test_transforms_compat_random_geometry(stats)
    test_transforms_compat_autoaugment(stats)
    test_transforms_compat_bounding_boxes(stats)
    test_transforms_compat_tools(stats)
    test_transforms_compat_extended(stats)

    # 打印测试汇总
    stats.print_summary()

if __name__ == "__main__":
    import struct
    clear_screen()
    main()
