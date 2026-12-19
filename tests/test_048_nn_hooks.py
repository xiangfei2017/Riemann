#!/usr/bin/env python3
"""
adnn nn.Module 钩子处理测试套件（重构版）

测试架构：
1. 钩子注册与管理
2. 前向预处理钩子（forward_pre_hook）
3. 前向钩子（forward_hook）
4. 反向预处理钩子（backward_pre_hook）
5. 反向钩子（backward_hook）
6. 组合钩子（同时注册反向预处理+反向钩子）
7. 复杂场景测试
"""

import gc
import weakref

import numpy as np
import time
import sys
import pytest


# ==================== pytest fixtures ====================

@pytest.fixture
def stats():
    """提供StatisticsCollector实例的fixture"""
    return StatisticsCollector()

# 导入adnn模块
try:
    import adnn
    from adnn.nn import Parameter, Module
    ADNN_AVAILABLE = True
except ImportError as e:
    print(f"无法导入adnn模块: {e}")
    ADNN_AVAILABLE = False


# ==================== 工具类和函数 ====================

class Colors:
    """颜色类用于美化输出"""
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


class StatisticsCollector:
    """测试统计类"""
    
    def __init__(self):
        self.total_cases = 0
        self.passed_cases = 0
        self.total_time = 0.0
        self.function_stats = {}
        self.current_function = None
        self.current_function_start_time = 0
        self.current_test_details = []
        self.function_test_details = {}
        self._case_start_time = 0.0

    def start_function(self, function_name):
        self.current_function = function_name
        self.current_function_start_time = time.time()
        self._case_start_time = self.current_function_start_time
        self.current_test_details = []

        if function_name not in self.function_stats:
            self.function_stats[function_name] = {"total": 0, "passed": 0, "time": 0.0}

        if function_name not in self.function_test_details:
            self.function_test_details[function_name] = []

        print(f"\n{Colors.HEADER}开始测试: {function_name}{Colors.ENDC}")

    def add_result(self, case_name, passed, details=None):
        case_end = time.time()
        case_elapsed = case_end - self._case_start_time
        self._case_start_time = case_end
        self.total_cases += 1
        if passed:
            self.passed_cases += 1

        if self.current_function:
            self.function_stats[self.current_function]["total"] += 1
            if passed:
                self.function_stats[self.current_function]["passed"] += 1

            status = "通过" if passed else "失败"
            status_color = Colors.OKGREEN if passed else Colors.FAIL
            test_detail = {
                "name": case_name,
                "status": status,
                "color": status_color,
                "details": details
            }
            self.current_test_details.append(test_detail)
            self.function_test_details[self.current_function].append(test_detail)

            if passed:
                print(f"  {Colors.OKGREEN}通过{Colors.ENDC}  {case_name}  ({case_elapsed:.4f}s)")
            else:
                print(f"  {Colors.FAIL}失败{Colors.ENDC}  {case_name}  ({case_elapsed:.4f}s)"
                      + (f"  — {details}" if details else ""))

    def end_function(self):
        if self.current_function:
            elapsed = time.time() - self.current_function_start_time
            self.function_stats[self.current_function]["time"] += elapsed
            self.total_time += elapsed
            self.current_function = None

    def _get_display_width(self, text):
        """计算字符串的显示宽度"""
        width = 0
        for char in text:
            if '\u4e00' <= char <= '\u9fff':
                width += 2
            else:
                width += 1
        return width

    def _ljust_display_width(self, text, width):
        """按显示宽度左对齐字符串"""
        display_width = self._get_display_width(text)
        if display_width >= width:
            return text
        padding = width - display_width
        return text + " " * padding

    def print_summary(self):
        """打印测试摘要"""
        headers = ['用例组', '通过/总数', '通过率', '耗时(秒)']
        header_widths = [self._get_display_width(h) for h in headers]
        
        max_func_name_width = header_widths[0]
        for func_name in self.function_stats.keys():
            max_func_name_width = max(max_func_name_width, self._get_display_width(func_name))
        
        col_widths = [
            max(max_func_name_width, header_widths[0]) + 2,
            header_widths[1] + 4,
            header_widths[2] + 4,
            header_widths[3] + 4
        ]
        
        total_width = sum(col_widths)
        
        print("\n" + "="*total_width)
        print(f"{Colors.BOLD}测试统计摘要{Colors.ENDC}")
        print("="*total_width)
        print(f"总测试用例数: {self.total_cases}")
        print(f"通过测试用例数: {self.passed_cases}")
        print(f"测试通过率: {100*self.passed_cases/self.total_cases:.2f}%")
        print(f"总耗时: {self.total_time:.4f} 秒")
        print("\n各用例组详情:")
        print("-"*total_width)
        
        header_line = ""
        for i, header in enumerate(headers):
            header_line += self._ljust_display_width(header, col_widths[i])
        print(header_line)
        print("-"*total_width)
        
        for func_name, stats_data in self.function_stats.items():
            pass_rate = 100*stats_data["passed"]/stats_data["total"] if stats_data["total"] > 0 else 0
            
            col1 = self._ljust_display_width(func_name, col_widths[0])
            col2 = f"{stats_data['passed']}/{stats_data['total']}".ljust(col_widths[1])
            col3 = f"{pass_rate:.1f}%".ljust(col_widths[2])
            col4 = f"{stats_data['time']:.4f}".ljust(col_widths[3])
            
            print(f"{col1}{col2}{col3}{col4}")
        
        print("="*total_width)

    def raise_if_failed(self):
        """如果有失败的测试，抛出异常"""
        if self.passed_cases < self.total_cases:
            failed = self.total_cases - self.passed_cases
            raise AssertionError(f"有 {failed} 个测试用例失败")


def tensor_allclose(a, b, rtol=1e-5, atol=1e-8):
    """比较两个张量是否接近"""
    if a is None or b is None:
        return a is b
    if not isinstance(a, adnn.TN) or not isinstance(b, adnn.TN):
        return False
    return np.allclose(a.detach().numpy(), b.detach().numpy(), rtol=rtol, atol=atol)


# ==================== 测试模块定义 ====================

class SimpleLinearModule(Module):
    """简单线性模块"""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = Parameter(adnn.ones((out_features, in_features)))
        self.bias = Parameter(adnn.ones((out_features,)))

    def forward(self, x):
        return x @ self.weight.T + self.bias


class TwoInputModule(Module):
    """双输入模块"""
    def __init__(self):
        super().__init__()
        self.weight = Parameter(adnn.ones((10, 5)))

    def forward(self, x1, x2):
        return (x1 + x2) @ self.weight


class MultiInputModule(Module):
    """多输入模块"""
    def __init__(self):
        super().__init__()
        self.weight = Parameter(adnn.ones((5, 10)))

    def forward(self, x, y):
        return (x + y) @ self.weight.T


class MultiOutputModule(Module):
    """多输出模块"""
    def __init__(self):
        super().__init__()
        self.weight = Parameter(adnn.ones((10, 5)))

    def forward(self, x):
        return x @ self.weight, x @ self.weight * 2


class NoParamModule(Module):
    """无参数模块"""
    def forward(self, x1, x2):
        return x1 * 2 + x2 * 3


class IdentityPassThroughModule(Module):
    """输入透传模块"""
    def __init__(self):
        super().__init__()
        self.weight = Parameter(adnn.ones((5, 10)))

    def forward(self, x1, x2):
        out1 = x1  # 透传
        out2 = x2 @ self.weight.T
        return out1, out2


class InnerModule(Module):
    """内部模块"""
    def __init__(self):
        super().__init__()
        self.weight = Parameter(adnn.ones((5, 10)))

    def forward(self, x):
        return x @ self.weight.T


class OuterModule(Module):
    """外部模块"""
    def __init__(self):
        super().__init__()
        self.inner = InnerModule()

    def forward(self, x):
        return self.inner(x)


class ThreeInputThreeOutputModule(Module):
    """3输入3输出模块"""
    def __init__(self):
        super().__init__()
        self.weight1 = Parameter(adnn.ones(2))
        self.weight2 = Parameter(adnn.ones(3))
        self.weight3 = Parameter(adnn.ones(4))

    def forward(self, x1, x2, x3):
        out1 = x1 * self.weight1
        out2 = x2 * self.weight2
        out3 = x3 * self.weight3
        return out1, out2, out3


# ==================== pytest测试函数 ====================

def test_hook_registration_and_management(stats):
    """测试钩子注册与管理"""
    stats.start_function("钩子注册与管理")
    
    try:
        # 测试1: register_forward_pre_hook

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def forward_pre_hook(module, input):
            nonlocal hook_called
            hook_called = True
            return input
        
        handle = module.register_forward_pre_hook(forward_pre_hook)
        input_data = adnn.randn(2, 10)
        output = module(input_data)
        
        passed = hook_called
        stats.add_result("register_forward_pre_hook调用", passed, f"前向预处理钩子被调用: {hook_called}")
        
        # 测试2: 移除前向预处理钩子

        hook_called = False
        handle.remove()
        input_data = adnn.randn(2, 10)
        output = module(input_data)
        
        passed = not hook_called
        stats.add_result("forward_pre_hook移除", passed, f"前向预处理钩子被正确移除: {not hook_called}")
        
        # 测试3: register_forward_hook

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def forward_hook(module, input, output):
            nonlocal hook_called
            hook_called = True
        
        handle = module.register_forward_hook(forward_hook)
        input_data = adnn.randn(2, 10)
        output = module(input_data)
        
        passed = hook_called
        stats.add_result("register_forward_hook调用", passed, f"前向钩子被调用: {hook_called}")
        
        # 测试4: 移除前向钩子

        hook_called = False
        handle.remove()
        input_data = adnn.randn(2, 10)
        output = module(input_data)
        
        passed = not hook_called
        stats.add_result("forward_hook移除", passed, f"前向钩子被正确移除: {not hook_called}")
        
        # 测试5: register_full_backward_pre_hook

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def backward_pre_hook(module, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_output
        
        handle = module.register_full_backward_pre_hook(backward_pre_hook)
        input_data = adnn.randn(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        passed = hook_called
        stats.add_result("register_full_backward_pre_hook调用", passed, f"反向预处理钩子被调用: {hook_called}")
        
        # 测试6: 移除反向预处理钩子

        hook_called = False
        handle.remove()
        input_data = adnn.randn(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        passed = not hook_called
        stats.add_result("register_full_backward_pre_hook移除", passed, f"反向预处理钩子被正确移除: {not hook_called}")
        
        # 测试7: register_full_backward_hook

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def backward_hook(module, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_input
        
        handle = module.register_full_backward_hook(backward_hook)
        input_data = adnn.randn(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        passed = hook_called
        stats.add_result("register_full_backward_hook调用", passed, f"反向钩子被调用: {hook_called}")
        
        # 测试8: 移除反向钩子

        hook_called = False
        handle.remove()
        input_data = adnn.randn(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        passed = not hook_called
        stats.add_result("register_full_backward_hook移除", passed, f"反向钩子被正确移除: {not hook_called}")
        
        # 测试9: 多个前向预处理钩子同时注册

        module = SimpleLinearModule(10, 5)
        hook_count = 0
        
        def hook1(m, input):
            nonlocal hook_count
            hook_count += 1
            return input
        
        def hook2(m, input):
            nonlocal hook_count
            hook_count += 1
            return input
        
        handle1 = module.register_forward_pre_hook(hook1)
        handle2 = module.register_forward_pre_hook(hook2)
        
        input_data = adnn.randn(2, 10)
        output = module(input_data)
        
        passed = hook_count == 2
        stats.add_result("多个前向预处理钩子同时注册", passed, f"所有钩子被调用: {hook_count == 2}")
        
        handle1.remove()
        handle2.remove()
        
        # 测试10: 多个前向钩子同时注册

        module = SimpleLinearModule(10, 5)
        hook1_called = False
        hook2_called = False
        
        def forward_hook1(m, input, output):
            nonlocal hook1_called
            hook1_called = True
            return output
        
        def forward_hook2(m, input, output):
            nonlocal hook2_called
            hook2_called = True
            return output
        
        handle1 = module.register_forward_hook(forward_hook1)
        handle2 = module.register_forward_hook(forward_hook2)
        
        input_data = adnn.randn(2, 10)
        output = module(input_data)
        
        passed = hook1_called and hook2_called
        stats.add_result("多个前向钩子同时注册", passed, f"所有钩子被调用: hook1={hook1_called}, hook2={hook2_called}")
        
        handle1.remove()
        handle2.remove()
        
        # 测试11: 多个反向预处理钩子同时注册

        module = SimpleLinearModule(10, 5)
        hook_count = 0
        
        def pre_hook1(m, grad_output):
            nonlocal hook_count
            hook_count += 1
            return grad_output
        
        def pre_hook2(m, grad_output):
            nonlocal hook_count
            hook_count += 1
            return grad_output
        
        handle1 = module.register_full_backward_pre_hook(pre_hook1)
        handle2 = module.register_full_backward_pre_hook(pre_hook2)
        
        input_data = adnn.randn(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        passed = hook_count == 2
        stats.add_result("多个反向预处理钩子同时注册", passed, f"所有钩子被调用: {hook_count == 2}")
        
        handle1.remove()
        handle2.remove()
        
        # 测试12: 多个反向钩子同时注册并按顺序传递修改后的梯度

        module = SimpleLinearModule(10, 5)
        hook1_called = False
        hook2_called = False
        hook2_input_grad = None
        
        def backward_hook1(m, grad_input, grad_output):
            nonlocal hook1_called
            hook1_called = True
            return tuple(g * 2 if g is not None else None for g in grad_input)
        
        def backward_hook2(m, grad_input, grad_output):
            nonlocal hook2_called, hook2_input_grad
            hook2_called = True
            hook2_input_grad = grad_input[0].clone()
            return tuple(g * 3 if g is not None else None for g in grad_input)
        
        handle1 = module.register_full_backward_hook(backward_hook1)
        handle2 = module.register_full_backward_hook(backward_hook2)
        
        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()

        base_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy()
        chained_grad_correct = tensor_allclose(hook2_input_grad, base_grad * 2)
        final_grad_correct = tensor_allclose(input_data.grad, base_grad * 6)
        passed = hook1_called and hook2_called and chained_grad_correct and final_grad_correct
        stats.add_result("多个反向钩子同时注册", passed,
                         f"钩子调用: hook1={hook1_called}, hook2={hook2_called}, "
                         f"链式传递: {chained_grad_correct}, 最终梯度: {final_grad_correct}")
        
        handle1.remove()
        handle2.remove()
        
    finally:
        stats.end_function()
        # pytest断言：确保所有测试用例通过
        assert stats.passed_cases == stats.total_cases, f"钩子注册与管理测试失败: {stats.passed_cases}/{stats.total_cases} 通过"


def test_forward_pre_hooks(stats):
    """测试前向预处理钩子"""
    stats.start_function("前向预处理钩子")
    
    try:
        # 测试1: 基本功能

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def pre_hook(m, input):
            nonlocal hook_called
            hook_called = True
            return input
        
        module.register_forward_pre_hook(pre_hook)
        input_data = adnn.randn(2, 10)
        output = module(input_data)
        
        passed = hook_called and output is not None
        stats.add_result("前向预处理钩子基本功能", passed, f"钩子调用: {hook_called}, 输出有效: {output is not None}")
        
        # 测试2: 多输入

        module = MultiInputModule()
        hook_called = False
        input_received = None
        
        def pre_hook_multi(m, input):
            nonlocal hook_called, input_received
            hook_called = True
            input_received = input
            return input
        
        module.register_forward_pre_hook(pre_hook_multi)
        x = adnn.randn(2, 10)
        y = adnn.randn(2, 10)
        output = module(x, y)
        
        passed = hook_called and input_received is not None and len(input_received) == 2
        stats.add_result("前向预处理钩子 - 多输入", passed, 
                        f"钩子被调用: {hook_called}, 收到输入: {input_received is not None}")
        
        # 测试3: 修改输入

        module = SimpleLinearModule(10, 5)
        input_modified = False
        
        def pre_hook_modify(m, input):
            nonlocal input_modified
            input_modified = True
            return (input[0] * 2,)
        
        module.register_forward_pre_hook(pre_hook_modify)
        input_data = adnn.ones(2, 10)
        output = module(input_data)
        expected = input_data * 2 @ module.weight.T + module.bias
        
        passed = input_modified and tensor_allclose(output, expected)
        stats.add_result("前向预处理钩子 - 修改输入", passed, 
                        f"输入被修改: {input_modified}, 输出正确: {tensor_allclose(output, expected)}")
        
        # 测试4: 返回None

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def pre_hook_none(m, input):
            nonlocal hook_called
            hook_called = True
            return None
        
        module.register_forward_pre_hook(pre_hook_none)
        input_data = adnn.ones(2, 10)
        output = module(input_data)
        expected = input_data @ module.weight.T + module.bias
        
        passed = hook_called and tensor_allclose(output, expected)
        stats.add_result("前向预处理钩子 - 返回None", passed, 
                        f"钩子被调用: {hook_called}, 输出正确: {tensor_allclose(output, expected)}")
        
        # 测试5: 验证输入修改效果

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def pre_hook_verify_modify(m, input):
            nonlocal hook_called
            hook_called = True
            # 将输入乘以2
            modified_input = (input[0] * 2,)
            return modified_input
        
        module.register_forward_pre_hook(pre_hook_verify_modify)
        
        input_data = adnn.ones(2, 10)
        output = module(input_data)
        
        # 验证输出（输入被乘以2，所以输出应该是原来的2倍）
        expected_output = (input_data * 2) @ module.weight.detach().numpy().T + module.bias.detach().numpy()
        output_correct = tensor_allclose(output, expected_output)
        passed = hook_called and output_correct
        stats.add_result("前向预处理钩子 - 验证输入修改效果", passed, 
                        f"钩子被调用: {hook_called}, 输出正确: {output_correct}")
        
        # 测试6: 同一模块多次调用

        module = SimpleLinearModule(10, 5)
        call_count = 0
        
        def count_pre_hook(m, input):
            nonlocal call_count
            call_count += 1
            return input
        
        module.register_forward_pre_hook(count_pre_hook)
        
        # 多次调用
        for i in range(3):
            input_data = adnn.randn(2, 10)
            output = module(input_data)
        
        passed = call_count == 3
        stats.add_result("前向预处理钩子 - 同一模块多次调用", passed, 
                        f"钩子被调用次数: {call_count}")
        
        # 测试7: 多个钩子同时注册

        module = SimpleLinearModule(10, 5)
        hook_count = 0
        
        def hook1(m, input):
            nonlocal hook_count
            hook_count += 1
            return input
        
        def hook2(m, input):
            nonlocal hook_count
            hook_count += 1
            return input
        
        handle1 = module.register_forward_pre_hook(hook1)
        handle2 = module.register_forward_pre_hook(hook2)
        
        input_data = adnn.randn(2, 10)
        output = module(input_data)
        
        passed = hook_count == 2
        stats.add_result("前向预处理钩子 - 多个钩子同时注册", passed, 
                        f"所有钩子被调用: {hook_count == 2}")
        
        handle1.remove()
        handle2.remove()
        
    finally:
        stats.end_function()
        # pytest断言：确保所有测试用例通过
        assert stats.passed_cases == stats.total_cases, f"前向预处理钩子测试失败: {stats.passed_cases}/{stats.total_cases} 通过"


def test_forward_hooks(stats):
    """测试前向钩子"""
    stats.start_function("前向钩子")
    
    try:
        # 测试1: 基本功能

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def forward_hook(m, input, output):
            nonlocal hook_called
            hook_called = True
        
        module.register_forward_hook(forward_hook)
        input_data = adnn.randn(2, 10)
        output = module(input_data)
        
        passed = hook_called and output is not None
        stats.add_result("前向钩子基本功能", passed, 
                        f"钩子调用: {hook_called}, 输出有效: {output is not None}")
        
        # 测试2: 多输入

        module = MultiInputModule()
        hook_called = False
        
        def forward_hook_multi(m, input, output):
            nonlocal hook_called
            hook_called = True
        
        module.register_forward_hook(forward_hook_multi)
        x = adnn.randn(2, 10)
        y = adnn.randn(2, 10)
        output = module(x, y)
        
        passed = hook_called and output is not None
        stats.add_result("前向钩子 - 多输入", passed, 
                        f"钩子被调用: {hook_called}, 收到输出: {output is not None}")
        
        # 测试3: 修改输出

        module = SimpleLinearModule(10, 5)
        output_modified = False
        
        def forward_hook_modify(m, input, output):
            nonlocal output_modified
            output_modified = True
            output[:] = output * 2
        
        module.register_forward_hook(forward_hook_modify)
        input_data = adnn.ones(2, 10)
        output = module(input_data)
        expected = (input_data @ module.weight.T + module.bias) * 2
        
        passed = output_modified and tensor_allclose(output, expected)
        stats.add_result("前向钩子 - 修改输出", passed, 
                        f"输出被修改: {output_modified}, 输出正确: {tensor_allclose(output, expected)}")
        
        # 测试4: 返回None

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def forward_hook_none(m, input, output):
            nonlocal hook_called
            hook_called = True
            return None
        
        module.register_forward_hook(forward_hook_none)
        input_data = adnn.randn(2, 10)
        output = module(input_data)
        expected = input_data @ module.weight.T + module.bias
        
        passed = hook_called and tensor_allclose(output, expected)
        stats.add_result("前向钩子 - 返回None", passed, 
                        f"钩子被调用: {hook_called}, 输出正确: {tensor_allclose(output, expected)}")
        
        # 测试5: 多输出模块

        module = MultiOutputModule()
        hook_called = False
        output_received = None
        
        def forward_hook_multi_output(m, input, output):
            nonlocal hook_called, output_received
            hook_called = True
            output_received = output
            return output
        
        module.register_forward_hook(forward_hook_multi_output)
        input_data = adnn.randn(2, 10)
        out1, out2 = module(input_data)
        
        passed = hook_called and output_received is not None
        stats.add_result("前向钩子 - 多输出模块", passed, 
                        f"钩子被调用: {hook_called}, 收到输出: {output_received is not None}")
        
        # 测试6: 验证输出修改效果

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def forward_hook_verify_modify(m, input, output):
            nonlocal hook_called
            hook_called = True
            # 将输出乘以3
            return output * 3
        
        module.register_forward_hook(forward_hook_verify_modify)
        
        input_data = adnn.ones(2, 10)
        output = module(input_data)
        
        # 验证输出（输出被乘以3）
        expected_output = (input_data @ module.weight.T + module.bias) * 3
        output_correct = tensor_allclose(output, expected_output)
        passed = hook_called and output_correct
        stats.add_result("前向钩子 - 验证输出修改效果", passed, 
                        f"钩子被调用: {hook_called}, 输出正确: {output_correct}")
        
        # 测试7: 同一模块多次调用

        module = SimpleLinearModule(10, 5)
        call_count = 0
        
        def count_forward_hook(m, input, output):
            nonlocal call_count
            call_count += 1
            return output
        
        module.register_forward_hook(count_forward_hook)
        
        # 多次调用
        for i in range(3):
            input_data = adnn.randn(2, 10)
            output = module(input_data)
        
        passed = call_count == 3
        stats.add_result("前向钩子 - 同一模块多次调用", passed, 
                        f"钩子被调用次数: {call_count}")
        
    finally:
        stats.end_function()
        # pytest断言：确保所有测试用例通过
        assert stats.passed_cases == stats.total_cases, f"前向钩子测试失败: {stats.passed_cases}/{stats.total_cases} 通过"


def test_backward_pre_hooks(stats):
    """测试反向预处理钩子"""
    stats.start_function("反向预处理钩子")
    
    try:
        # 测试1: 基本功能

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def backward_pre_hook(m, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_output
        
        module.register_full_backward_pre_hook(backward_pre_hook)
        input_data = adnn.randn(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        passed = hook_called
        stats.add_result("反向预处理钩子基本功能", passed, f"钩子调用: {hook_called}")
        
        # 测试2: 修改梯度

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def backward_pre_hook_modify(m, grad_output):
            nonlocal hook_called
            hook_called = True
            return tuple(g * 2 if g is not None else None for g in grad_output)
        
        module.register_full_backward_pre_hook(backward_pre_hook_modify)
        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)
        output.sum().backward()
        
        expected_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy() * 2
        grad_correct = tensor_allclose(input_data.grad, expected_grad)
        
        passed = hook_called and grad_correct
        stats.add_result("反向预处理钩子 - 修改梯度", passed, 
                        f"钩子调用: {hook_called}, 梯度正确: {grad_correct}")
        
        # 测试3: 多输出模块

        module = MultiOutputModule()
        hook_called = False
        
        def backward_pre_hook_multi(m, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_output
        
        module.register_full_backward_pre_hook(backward_pre_hook_multi)
        input_data = adnn.randn(2, 10, requires_grad=True)
        out1, out2 = module(input_data)
        (out1 + out2).sum().backward()
        
        passed = hook_called
        stats.add_result("反向预处理钩子 - 多输出模块", passed, f"钩子调用: {hook_called}")
        
        # 测试4: 无参数模块 + 输入无需梯度

        module = NoParamModule()
        hook_called = False
        
        def backward_pre_hook_no_param(m, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_output
        
        module.register_full_backward_pre_hook(backward_pre_hook_no_param)
        x1 = adnn.tensor([1.0, 2.0, 3.0])
        x2 = adnn.tensor([4.0, 5.0, 6.0])
        out = module(x1, x2)
        out_grad = adnn.tensor(out.detach().numpy(), requires_grad=True)
        out_grad.backward(adnn.ones_like(out_grad))
        
        passed = not hook_called
        stats.add_result("无参数模块 + 反向预处理钩子（输入无需梯度）", passed, 
                        f"钩子未调用（符合预期）: {not hook_called}")
        
        # 测试5: 无参数模块 + 输入需要梯度

        module = NoParamModule()
        hook_called = False
        
        def pre_hook_no_param_grad(m, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_output
        
        module.register_full_backward_pre_hook(pre_hook_no_param_grad)
        x1 = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
        x2 = adnn.tensor([4.0, 5.0, 6.0], requires_grad=True)
        out = module(x1, x2)
        out.backward(adnn.ones_like(out))
        
        passed = hook_called
        stats.add_result("无参数模块 + 反向预处理钩子（输入需要梯度）", passed, 
                        f"钩子调用: {hook_called}")
        
        # 测试6: 多次调用

        module = SimpleLinearModule(10, 5)
        hook_count = 0
        
        def count_pre_hook(m, grad_output):
            nonlocal hook_count
            hook_count += 1
            return grad_output
        
        module.register_full_backward_pre_hook(count_pre_hook)
        
        for i in range(3):
            input_data = adnn.randn(2, 10, requires_grad=True)
            output = module(input_data)
            output.sum().backward()
        
        passed = hook_count == 3
        stats.add_result("反向预处理钩子 - 多次调用", passed, 
                        f"钩子被调用次数: {hook_count}")
        
        # 测试7: 验证grad_output值

        module = SimpleLinearModule(10, 5)
        hook_called = False
        grad_output_values = None
        
        def verify_pre_hook(m, grad_output):
            nonlocal hook_called, grad_output_values
            hook_called = True
            grad_output_values = grad_output
            return grad_output
        
        module.register_full_backward_pre_hook(verify_pre_hook)
        
        input_data = adnn.randn(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        # 验证grad_output的值（对于sum()损失，grad_output应该是全1）
        grad_output_correct = (grad_output_values is not None and 
                               tensor_allclose(grad_output_values[0], adnn.ones((2, 5))))
        passed = hook_called and grad_output_correct
        stats.add_result("反向预处理钩子 - 验证grad_output值", passed, 
                        f"钩子调用: {hook_called}, grad_output正确: {grad_output_correct}")
        
        # 测试8: 多输入模块

        module = TwoInputModule()
        hook_called = False
        
        def multi_input_pre_hook(m, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_output
        
        module.register_full_backward_pre_hook(multi_input_pre_hook)
        
        x1 = adnn.ones(2, 10, requires_grad=True)
        x2 = adnn.ones(2, 10, requires_grad=True)
        output = module(x1, x2)
        output.sum().backward()
        
        passed = hook_called
        stats.add_result("反向预处理钩子 - 多输入模块", passed, 
                        f"钩子调用: {hook_called}")
        
        # 测试9: 单输出模块 + 不修改

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def pre_hook_no_modify(m, grad_output):
            nonlocal hook_called
            hook_called = True
            return None  # 不修改
        
        module.register_full_backward_pre_hook(pre_hook_no_modify)
        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)
        output.sum().backward()
        
        passed = hook_called
        stats.add_result("反向预处理钩子 - 单输出模块 + 不修改", passed, 
                        f"钩子调用: {hook_called}")
        
        # 测试10: 多输出模块 + 部分修改

        module = MultiOutputModule()
        hook_called = False
        grad_modified = False
        
        def pre_hook_partial_modify(m, grad_output):
            nonlocal hook_called, grad_modified
            hook_called = True
            # 只修改第一个输出梯度
            modified = (grad_output[0] * 2,) + grad_output[1:]
            grad_modified = True
            return modified
        
        module.register_full_backward_pre_hook(pre_hook_partial_modify)
        input_data = adnn.ones(2, 10, requires_grad=True)
        out1, out2 = module(input_data)
        (out1 + out2).sum().backward()
        
        passed = hook_called and grad_modified
        stats.add_result("反向预处理钩子 - 多输出模块 + 部分修改", passed, 
                        f"钩子调用: {hook_called}, 梯度被修改: {grad_modified}")
        
        # 测试11: 多输出模块 + 全部修改

        module = MultiOutputModule()
        hook_called = False
        grad_modified = False
        
        def pre_hook_all_modify(m, grad_output):
            nonlocal hook_called, grad_modified
            hook_called = True
            # 修改所有输出梯度
            modified = tuple(g * 2 for g in grad_output)
            grad_modified = True
            return modified
        
        module.register_full_backward_pre_hook(pre_hook_all_modify)
        input_data = adnn.ones(2, 10, requires_grad=True)
        out1, out2 = module(input_data)
        (out1 + out2).sum().backward()
        
        passed = hook_called and grad_modified
        stats.add_result("反向预处理钩子 - 多输出模块 + 全部修改", passed, 
                        f"钩子调用: {hook_called}, 梯度被修改: {grad_modified}")
        
        # 测试12: 有参数模块 + 输入无需梯度但有参数

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def pre_hook_with_param(m, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_output
        
        module.register_full_backward_pre_hook(pre_hook_with_param)
        input_data = adnn.ones(2, 10, requires_grad=False)
        output = module(input_data)
        output.sum().backward()
        
        passed = hook_called
        stats.add_result("反向预处理钩子 - 有参数模块 + 输入无需梯度", passed, 
                        f"钩子调用: {hook_called}")

        # 测试13: 多输出返回数量不匹配时必须报错，且不能静默部分更新

        module = MultiOutputModule()
        module.register_full_backward_pre_hook(lambda m, grad_output: (grad_output[0],))
        input_data = adnn.ones(2, 10, requires_grad=True)
        out1, out2 = module(input_data)
        error_message = ""
        try:
            (out1 + out2).sum().backward()
        except RuntimeError as exc:
            error_message = str(exc)
        passed = "invalid number of grad_output" in error_message and "expected 2" in error_message
        stats.add_result("反向预处理钩子 - 返回数量校验", passed, f"错误信息: {error_message or '未报错'}")

        # 测试14: 多输出接受完整列表返回值，与torch一致

        module = MultiOutputModule()
        module.register_full_backward_pre_hook(lambda m, grad_output: list(grad_output))
        input_data = adnn.ones(2, 10, requires_grad=True)
        out1, out2 = module(input_data)
        (out1 + out2).sum().backward()
        expected_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy().T * 3
        passed = tensor_allclose(input_data.grad, expected_grad)
        stats.add_result("反向预处理钩子 - 列表返回值", passed, f"梯度正确: {passed}")

        # 测试15: retain_grad 保存原始输出梯度，预处理钩子只修改后续传播梯度

        module = NoParamModule()
        module.register_full_backward_pre_hook(
            lambda m, grad_output: tuple(g * 3 if g is not None else None for g in grad_output)
        )
        x1 = adnn.ones(2, requires_grad=True)
        x2 = adnn.ones(2, requires_grad=True)
        output = module(x1, x2)
        output.retain_grad()
        output.sum().backward()
        output_grad_correct = tensor_allclose(output.grad, adnn.ones_like(output))
        input_grad_correct = (
            tensor_allclose(x1.grad, adnn.full_like(x1, 6))
            and tensor_allclose(x2.grad, adnn.full_like(x2, 9))
        )
        passed = output_grad_correct and input_grad_correct
        stats.add_result("反向预处理钩子 - retain_grad 输出", passed,
                         f"输出原梯度: {output_grad_correct}, 输入修改梯度: {input_grad_correct}")
        
    finally:
        stats.end_function()
        # pytest断言：确保所有测试用例通过
        assert stats.passed_cases == stats.total_cases, f"反向预处理钩子测试失败: {stats.passed_cases}/{stats.total_cases} 通过"


def test_backward_hooks(stats):
    """测试反向钩子"""
    stats.start_function("反向钩子")
    
    try:
        # 测试1: 基本功能

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def backward_hook(m, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_input
        
        module.register_full_backward_hook(backward_hook)
        input_data = adnn.randn(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        passed = hook_called
        stats.add_result("反向钩子基本功能", passed, f"钩子调用: {hook_called}")
        
        # 测试2: 修改梯度

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def backward_hook_modify(m, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return tuple(g * 3 if g is not None else None for g in grad_input)
        
        module.register_full_backward_hook(backward_hook_modify)
        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)
        output.sum().backward()
        
        expected_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy() * 3
        grad_correct = tensor_allclose(input_data.grad, expected_grad)
        
        passed = hook_called and grad_correct
        stats.add_result("反向钩子 - 修改梯度", passed, 
                        f"钩子调用: {hook_called}, 梯度正确: {grad_correct}")
        
        # 测试3: 嵌套模块

        module = OuterModule()
        inner_hook_called = False
        outer_hook_called = False
        
        def inner_backward_hook(module, grad_input, grad_output):
            nonlocal inner_hook_called
            inner_hook_called = True
            return grad_input
        
        def outer_backward_hook(module, grad_input, grad_output):
            nonlocal outer_hook_called
            outer_hook_called = True
            return grad_input
        
        module.inner.register_full_backward_hook(inner_backward_hook)
        module.register_full_backward_hook(outer_backward_hook)
        
        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        passed = inner_hook_called and outer_hook_called
        stats.add_result("嵌套模块反向钩子", passed, 
                        f"内部钩子调用: {inner_hook_called}, 外部钩子调用: {outer_hook_called}")
        
        # 测试4: 无参数模块 + 输入无需梯度

        module = NoParamModule()
        hook_called = False
        
        def backward_hook_no_param(m, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_input
        
        module.register_full_backward_hook(backward_hook_no_param)
        x1 = adnn.tensor([1.0, 2.0, 3.0])
        x2 = adnn.tensor([4.0, 5.0, 6.0])
        out = module(x1, x2)
        out_grad = adnn.tensor(out.detach().numpy(), requires_grad=True)
        out_grad.backward(adnn.ones_like(out_grad))
        
        passed = not hook_called
        stats.add_result("无参数模块反向钩子（输入无需梯度）", passed, 
                        f"钩子未调用（符合预期）: {not hook_called}")
        
        # 测试5: 多模块共享输入

        
        class Module1(Module):
            def __init__(self):
                super().__init__()
                self.weight = Parameter(adnn.ones((5, 10)))
            def forward(self, x):
                return x @ self.weight.T
        
        class Module2(Module):
            def __init__(self):
                super().__init__()
                self.weight = Parameter(adnn.ones((3, 10)))
            def forward(self, x):
                return x @ self.weight.T
        
        module1 = Module1()
        module2 = Module2()
        hook1_called = False
        hook2_called = False
        
        def hook1(m, grad_input, grad_output):
            nonlocal hook1_called
            hook1_called = True
            return grad_input
        
        def hook2(m, grad_input, grad_output):
            nonlocal hook2_called
            hook2_called = True
            return grad_input
        
        module1.register_full_backward_hook(hook1)
        module2.register_full_backward_hook(hook2)
        
        x = adnn.ones(2, 10, requires_grad=True)
        out1 = module1(x)
        out2 = module2(x)
        (out1.sum() + out2.sum()).backward()
        
        passed = hook1_called and hook2_called
        stats.add_result("多模块共享输入 + 反向钩子", passed, 
                        f"模块1钩子调用: {hook1_called}, 模块2钩子调用: {hook2_called}")
        
        # 测试6: 返回None

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def backward_hook_none(m, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return None
        
        module.register_full_backward_hook(backward_hook_none)
        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)
        output.sum().backward()
        
        expected_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy()
        grad_correct = tensor_allclose(input_data.grad, expected_grad)
        
        passed = hook_called and grad_correct
        stats.add_result("反向钩子 - 返回None", passed, 
                        f"钩子调用: {hook_called}, 梯度正确: {grad_correct}")
        
        # 测试7: 无参数模块 + 输入需要梯度

        module = NoParamModule()
        hook_called = False
        
        def backward_hook_no_param_grad(m, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_input
        
        module.register_full_backward_hook(backward_hook_no_param_grad)
        x1 = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
        x2 = adnn.tensor([4.0, 5.0, 6.0], requires_grad=True)
        out = module(x1, x2)
        out.backward(adnn.ones_like(out))
        
        passed = hook_called
        stats.add_result("无参数模块反向钩子（输入需要梯度）", passed, 
                        f"钩子调用: {hook_called}")
        
        # 测试8: 修改输入梯度

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def backward_hook_modify_grad(m, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return tuple(g * 2 if g is not None else None for g in grad_input)
        
        module.register_full_backward_hook(backward_hook_modify_grad)
        
        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)
        output.sum().backward()
        
        expected_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy() * 2
        grad_correct = tensor_allclose(input_data.grad, expected_grad)
        passed = hook_called and grad_correct
        stats.add_result("反向钩子 - 修改输入梯度", passed, 
                        f"钩子调用: {hook_called}, 梯度正确: {grad_correct}")
        
        # 测试9: 多次前向传播后的backward

        module = SimpleLinearModule(10, 5)
        hook_call_count = 0
        
        def backward_hook_count(m, grad_input, grad_output):
            nonlocal hook_call_count
            hook_call_count += 1
            return grad_input
        
        module.register_full_backward_hook(backward_hook_count)
        
        for i in range(3):
            input_data = adnn.randn(2, 10, requires_grad=True)
            output = module(input_data)
            loss = output.sum()
            loss.backward()
        
        passed = hook_call_count == 3
        stats.add_result("多次前向传播后的backward", passed, 
                        f"钩子被调用次数: {hook_call_count}")
        
        # 测试10: 单输入模块 + 部分输入需要梯度

        module = TwoInputModule()
        hook_called = False
        
        def backward_hook_partial(m, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_input
        
        module.register_full_backward_hook(backward_hook_partial)
        
        x = adnn.ones(2, 10, requires_grad=True)
        y = adnn.ones(2, 10, requires_grad=False)
        output = module(x, y)
        output.sum().backward()
        
        passed = hook_called and x.grad is not None
        stats.add_result("反向钩子 - 单输入模块 + 部分输入需要梯度", passed, 
                        f"钩子调用: {hook_called}, x.grad不为None: {x.grad is not None}")
        
        # 测试11: 单输入模块 + 不修改

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def backward_hook_no_modify(m, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return None  # 不修改
        
        module.register_full_backward_hook(backward_hook_no_modify)
        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)
        output.sum().backward()
        
        passed = hook_called
        stats.add_result("反向钩子 - 单输入模块 + 不修改", passed, 
                        f"钩子调用: {hook_called}")
        
        # 测试12: 单输入模块 + 修改输入梯度（×3）

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def backward_hook_modify_x3(m, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return tuple(g * 3 if g is not None else None for g in grad_input)
        
        module.register_full_backward_hook(backward_hook_modify_x3)
        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)
        output.sum().backward()
        
        expected_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy() * 3
        grad_correct = tensor_allclose(input_data.grad, expected_grad)
        passed = hook_called and grad_correct
        stats.add_result("反向钩子 - 单输入模块 + 修改输入梯度（×3）", passed, 
                        f"钩子调用: {hook_called}, 梯度正确: {grad_correct}")
        
        # 测试13: 多输入模块 + 部分修改

        module = TwoInputModule()
        hook_called = False
        grad_modified = False
        
        def backward_hook_partial_modify(m, grad_input, grad_output):
            nonlocal hook_called, grad_modified
            hook_called = True
            # 只修改第一个输入梯度
            modified = (grad_input[0] * 2,) + grad_input[1:] if len(grad_input) > 1 else grad_input
            grad_modified = True
            return modified
        
        module.register_full_backward_hook(backward_hook_partial_modify)
        x = adnn.ones(2, 10, requires_grad=True)
        y = adnn.ones(2, 10, requires_grad=True)
        output = module(x, y)
        output.sum().backward()
        
        # TwoInputModule: output = (x + y) @ weight, weight shape is (10, 5)
        # grad_input = grad_output @ weight.T = ones(2, 5) @ (10, 5).T = ones(2, 5) @ (5, 10) = ones(2, 10)
        expected_x_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy().T * 2
        expected_y_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy().T
        x_grad_correct = tensor_allclose(x.grad, expected_x_grad)
        y_grad_correct = tensor_allclose(y.grad, expected_y_grad)
        passed = hook_called and grad_modified and x_grad_correct and y_grad_correct
        stats.add_result("反向钩子 - 多输入模块 + 部分修改", passed, 
                        f"钩子调用: {hook_called}, x梯度正确: {x_grad_correct}, y梯度正确: {y_grad_correct}")
        
        # 测试14: 多输入模块 + 全部修改

        module = TwoInputModule()
        hook_called = False
        grad_modified = False
        
        def backward_hook_all_modify(m, grad_input, grad_output):
            nonlocal hook_called, grad_modified
            hook_called = True
            # 修改所有输入梯度
            modified = tuple(g * 2 if g is not None else None for g in grad_input)
            grad_modified = True
            return modified
        
        module.register_full_backward_hook(backward_hook_all_modify)
        x = adnn.ones(2, 10, requires_grad=True)
        y = adnn.ones(2, 10, requires_grad=True)
        output = module(x, y)
        output.sum().backward()
        
        # TwoInputModule: output = (x + y) @ weight, weight shape is (10, 5)
        # grad_input = grad_output @ weight.T = ones(2, 5) @ (10, 5).T = ones(2, 5) @ (5, 10) = ones(2, 10)
        expected_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy().T * 2
        x_grad_correct = tensor_allclose(x.grad, expected_grad)
        y_grad_correct = tensor_allclose(y.grad, expected_grad)
        passed = hook_called and grad_modified and x_grad_correct and y_grad_correct
        stats.add_result("反向钩子 - 多输入模块 + 全部修改", passed, 
                        f"钩子调用: {hook_called}, x梯度正确: {x_grad_correct}, y梯度正确: {y_grad_correct}")
        
        # 测试15: 有参数模块 + 输入无需梯度但有参数

        module = SimpleLinearModule(10, 5)
        hook_called = False
        
        def backward_hook_with_param(m, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_input
        
        module.register_full_backward_hook(backward_hook_with_param)
        input_data = adnn.ones(2, 10, requires_grad=False)
        output = module(input_data)
        output.sum().backward()
        
        passed = hook_called
        stats.add_result("反向钩子 - 有参数模块 + 输入无需梯度", passed, 
                        f"钩子调用: {hook_called}")
        
        # 测试16: 单输入 requires_grad=True

        module = SimpleLinearModule(10, 5)
        hook_called = False
        grad_input_received = None
        grad_output_received = None
        
        def backward_hook_single_input(m, grad_input, grad_output):
            nonlocal hook_called, grad_input_received, grad_output_received
            hook_called = True
            grad_input_received = grad_input
            grad_output_received = grad_output
            return grad_input
        
        module.register_full_backward_hook(backward_hook_single_input)
        x = adnn.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]], requires_grad=True)
        y = module(x)
        loss = y.sum()
        loss.backward()
        
        passed = (hook_called and grad_input_received is not None and 
                 grad_output_received is not None and
                 isinstance(grad_input_received, tuple) and
                 isinstance(grad_output_received, tuple) and
                 len(grad_input_received) == 1 and
                 len(grad_output_received) == 1)
        stats.add_result("反向钩子 - 单输入 requires_grad=True", passed, 
                        f"钩子被调用: {hook_called}, 收到grad_input: {grad_input_received is not None}")
        
        # 测试17: 多输入，部分 requires_grad=False

        module = TwoInputModule()
        hook_called = False
        grad_input_length = None
        grad_input_none_count = 0
        
        def backward_hook_partial_grad(m, grad_input, grad_output):
            nonlocal hook_called, grad_input_length, grad_input_none_count
            hook_called = True
            grad_input_length = len(grad_input)
            grad_input_none_count = sum(1 for g in grad_input if g is None)
            return grad_input
        
        module.register_full_backward_hook(backward_hook_partial_grad)
        x = adnn.ones((2, 10), requires_grad=True)
        y = adnn.ones((2, 10), requires_grad=False)
        output = module(x, y)
        output.sum().backward()
        
        # 验证：grad_input长度为2，且没有None（与PyTorch行为一致）
        passed = hook_called and grad_input_length == 2 and grad_input_none_count == 0
        stats.add_result("反向钩子 - 多输入，部分 requires_grad=False", passed, 
                        f"钩子被调用: {hook_called}, grad_input长度: {grad_input_length}, None数量: {grad_input_none_count}")
        
        # 测试18: 多输入，全部 requires_grad=False

        module = TwoInputModule()
        hook_called = False
        grad_input_all_none = False
        
        def backward_hook_all_no_grad(m, grad_input, grad_output):
            nonlocal hook_called, grad_input_all_none
            hook_called = True
            grad_input_all_none = all(g is None for g in grad_input)
            return grad_input
        
        module.register_full_backward_hook(backward_hook_all_no_grad)
        x = adnn.ones((2, 10), requires_grad=False)
        y = adnn.ones((2, 10), requires_grad=False)
        output = module(x, y)
        output.sum().backward()
        
        # 与PyTorch行为一致：当所有输入requires_grad=False且模块无参数时，钩子被调用且grad_input为None
        passed = hook_called and grad_input_all_none
        stats.add_result("反向钩子 - 多输入，全部 requires_grad=False", passed, 
                        f"钩子被调用: {hook_called}, 所有grad_input为None: {grad_input_all_none}")

        # 测试19: 仅关键字张量输入，两种反向钩子均应调用且梯度正常传播

        class KeywordOnlyModule(Module):
            def forward(self, *, x):
                return x * 2

        module = KeywordOnlyModule()
        hook_events = []
        grad_input_empty = False

        def keyword_pre_hook(m, grad_output):
            hook_events.append('pre')

        def keyword_backward_hook(m, grad_input, grad_output):
            nonlocal grad_input_empty
            hook_events.append('full')
            grad_input_empty = len(grad_input) == 0

        module.register_full_backward_pre_hook(keyword_pre_hook)
        module.register_full_backward_hook(keyword_backward_hook)
        x = adnn.ones(2, requires_grad=True)
        module(x=x).sum().backward()
        grad_correct = tensor_allclose(x.grad, adnn.full_like(x, 2))
        passed = hook_events == ['pre', 'full'] and grad_input_empty and grad_correct
        stats.add_result("反向钩子 - 仅关键字张量输入", passed,
                         f"钩子顺序: {hook_events}, grad_input为空: {grad_input_empty}, 梯度正确: {grad_correct}")

        # 测试20: 无输入参数模块，full hook 应收到空 grad_input

        class ParameterOnlyModule(Module):
            def __init__(self):
                super().__init__()
                self.p = Parameter(adnn.ones(2))

            def forward(self):
                return self.p * 2

        module = ParameterOnlyModule()
        hook_called = False
        grad_input_empty = False

        def no_input_backward_hook(m, grad_input, grad_output):
            nonlocal hook_called, grad_input_empty
            hook_called = True
            grad_input_empty = len(grad_input) == 0 and len(grad_output) == 1

        module.register_full_backward_hook(no_input_backward_hook)
        module().sum().backward()
        grad_correct = tensor_allclose(module.p.grad, adnn.full_like(module.p, 2))
        passed = hook_called and grad_input_empty and grad_correct
        stats.add_result("反向钩子 - 无输入参数模块", passed,
                         f"钩子调用: {hook_called}, 空grad_input: {grad_input_empty}, 参数梯度正确: {grad_correct}")

        # 测试21: 返回 None 元素表示该输入无梯度贡献，共享输入的其他分支仍需保留

        class NoneGradIdentity(Module):
            def forward(self, x):
                return x

        module = NoneGradIdentity()
        module.register_full_backward_hook(lambda m, grad_input, grad_output: (None,))
        x = adnn.ones(2, requires_grad=True)
        module(x).sum().backward()
        none_grad_correct = x.grad is None

        module = NoneGradIdentity()
        module.register_full_backward_hook(lambda m, grad_input, grad_output: (None,))
        x = adnn.ones(2, requires_grad=True)
        (module(x).sum() + (x * 3).sum()).backward()
        shared_grad_correct = tensor_allclose(x.grad, adnn.full_like(x, 3))
        passed = none_grad_correct and shared_grad_correct
        stats.add_result("反向钩子 - None元素与共享输入", passed,
                         f"无其他贡献时为None: {none_grad_correct}, 共享分支梯度: {shared_grad_correct}")

        # 测试22: 非TN输入和输出保留位置，并在pre/full梯度元组中以None占位
        class MixedIOModule(Module):
            def forward(self, x, tag, y):
                return x * 2, tag, y * 3

        module = MixedIOModule()
        received = {}

        def mixed_pre_hook(m, grad_output):
            received["pre_output"] = grad_output
            return list(grad_output)

        def mixed_full_hook(m, grad_input, grad_output):
            received["full_input"] = grad_input
            received["full_output"] = grad_output
            return list(grad_input)

        module.register_full_backward_pre_hook(mixed_pre_hook)
        module.register_full_backward_hook(mixed_full_hook)
        x = adnn.ones(2, requires_grad=True)
        y = adnn.ones(2, requires_grad=True)
        outputs = module(x, "meta", y)
        (outputs[0].sum() + outputs[2].sum()).backward()

        layout_correct = all(
            len(received.get(name, ())) == 3
            and received[name][1] is None
            and received[name][0] is not None
            and received[name][2] is not None
            for name in ("pre_output", "full_input", "full_output")
        )
        grads_correct = (
            tensor_allclose(x.grad, adnn.full_like(x, 2))
            and tensor_allclose(y.grad, adnn.full_like(y, 3))
        )
        passed = layout_correct and grads_correct
        stats.add_result("反向钩子 - 非TN输入输出保留None位置", passed,
                         f"位置对齐: {layout_correct}, 输入梯度: {grads_correct}")

        # 测试23: 无位置TN需要梯度时，full hook只能返回None或全None元组
        class ScaledParameterModule(Module):
            def __init__(self):
                super().__init__()
                self.p = Parameter(adnn.tensor(2.0))

            def forward(self, x):
                return x * self.p

        def run_no_grad_return(return_kind):
            module = ScaledParameterModule()

            def no_grad_return_hook(m, grad_input, grad_output):
                if return_kind == "numeric":
                    return (adnn.ones_like(grad_output[0]),)
                if return_kind == "all_none":
                    return (None,)
                if return_kind == "list_none":
                    return [None]
                return None

            module.register_full_backward_hook(no_grad_return_hook)
            try:
                module(adnn.ones(2)).sum().backward()
                return None, module.p.grad
            except RuntimeError as exc:
                return str(exc), module.p.grad

        none_error, none_param_grad = run_no_grad_return("none")
        all_none_error, all_none_param_grad = run_no_grad_return("all_none")
        numeric_error, _ = run_no_grad_return("numeric")
        list_none_error, _ = run_no_grad_return("list_none")
        valid_correct = (
            none_error is None and all_none_error is None
            and tensor_allclose(none_param_grad, adnn.tensor(2.0))
            and tensor_allclose(all_none_param_grad, adnn.tensor(2.0))
        )
        invalid_correct = all(
            error is not None and "no input requires gradient" in error
            for error in (numeric_error, list_none_error)
        )
        passed = valid_correct and invalid_correct
        stats.add_result("反向钩子 - 无输入梯度时的返回值限制", passed,
                         f"合法返回: {valid_correct}, 非法返回拦截: {invalid_correct}")
        
    finally:
        stats.end_function()
        # pytest断言：确保所有测试用例通过
        assert stats.passed_cases == stats.total_cases, f"反向钩子测试失败: {stats.passed_cases}/{stats.total_cases} 通过"


def test_combined_hooks(stats):
    """测试组合钩子（同时注册反向预处理+反向钩子）"""
    stats.start_function("组合钩子")
    
    try:
        # 测试1: 同时注册两种钩子

        module = SimpleLinearModule(10, 5)
        pre_hook_called = False
        backward_hook_called = False
        
        def pre_hook(m, grad_output):
            nonlocal pre_hook_called
            pre_hook_called = True
            return grad_output
        
        def backward_hook(m, grad_input, grad_output):
            nonlocal backward_hook_called
            backward_hook_called = True
            return grad_input
        
        module.register_full_backward_pre_hook(pre_hook)
        module.register_full_backward_hook(backward_hook)
        
        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)
        output.sum().backward()
        
        passed = pre_hook_called and backward_hook_called
        stats.add_result("同时注册两种钩子", passed, 
                        f"预处理钩子调用: {pre_hook_called}, 反向钩子调用: {backward_hook_called}")
        
        # 测试2: 两种钩子都修改梯度

        module = SimpleLinearModule(10, 5)
        pre_hook_called = False
        backward_hook_called = False
        
        def pre_hook_modify(m, grad_output):
            nonlocal pre_hook_called
            pre_hook_called = True
            return tuple(g * 2 if g is not None else None for g in grad_output)
        
        def backward_hook_modify(m, grad_input, grad_output):
            nonlocal backward_hook_called
            backward_hook_called = True
            return tuple(g * 3 if g is not None else None for g in grad_input)
        
        module.register_full_backward_pre_hook(pre_hook_modify)
        module.register_full_backward_hook(backward_hook_modify)
        
        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)
        output.sum().backward()
        
        # 预处理钩子×2，反向钩子×3，总共×6
        expected_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy() * 6
        grad_correct = tensor_allclose(input_data.grad, expected_grad)
        
        passed = pre_hook_called and backward_hook_called and grad_correct
        stats.add_result("两种钩子都修改梯度", passed, 
                        f"预处理钩子调用: {pre_hook_called}, 反向钩子调用: {backward_hook_called}, 梯度正确: {grad_correct}")
        
        # 测试3: 多输入多输出 + 输入透传

        module = IdentityPassThroughModule()
        pre_hook_called = False
        backward_hook_called = False
        pre_hook_has_none = False
        backward_hook_has_none = False
        
        def pre_hook_identity(m, grad_output):
            nonlocal pre_hook_called, pre_hook_has_none
            pre_hook_called = True
            pre_hook_has_none = any(g is None for g in grad_output)
            return grad_output
        
        def backward_hook_identity(m, grad_input, grad_output):
            nonlocal backward_hook_called, backward_hook_has_none
            backward_hook_called = True
            backward_hook_has_none = any(g is None for g in grad_output)
            return grad_input
        
        module.register_full_backward_pre_hook(pre_hook_identity)
        module.register_full_backward_hook(backward_hook_identity)
        
        x1 = adnn.ones(2, 10, requires_grad=True)
        x2 = adnn.ones(2, 10, requires_grad=True)
        out1, out2 = module(x1, x2)
        loss = out2.sum()
        loss.backward()
        
        passed = (pre_hook_called and backward_hook_called and 
                 pre_hook_has_none and backward_hook_has_none and
                 x2.grad is not None)
        stats.add_result("多输入多输出 + 输入透传", passed, 
                        f"预处理钩子调用: {pre_hook_called}, 反向钩子调用: {backward_hook_called}, "
                        f"预处理钩子收到None: {pre_hook_has_none}, 反向钩子收到None: {backward_hook_has_none}")
        
        # 测试4: 预处理修改输出梯度 + 反向钩子不修改

        module = SimpleLinearModule(10, 5)
        pre_hook_called = False
        backward_hook_called = False
        
        def pre_hook_modify_out(m, grad_output):
            nonlocal pre_hook_called
            pre_hook_called = True
            return tuple(g * 2 for g in grad_output)
        
        def backward_hook_no_modify(m, grad_input, grad_output):
            nonlocal backward_hook_called
            backward_hook_called = True
            return None  # 不修改
        
        module.register_full_backward_pre_hook(pre_hook_modify_out)
        module.register_full_backward_hook(backward_hook_no_modify)
        
        input_data = adnn.ones((2, 10), requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        # 验证梯度：预处理钩子x2影响反向传播
        expected_grad = adnn.full_like(input_data, 10.0)  # weight.sum() * 2 (pre-hook修改)
        grad_correct = adnn.allclose(input_data.grad, expected_grad)
        
        passed = pre_hook_called and backward_hook_called and grad_correct
        stats.add_result("预处理修改输出梯度 + 反向钩子不修改", passed, 
                        f"预处理钩子调用: {pre_hook_called}, 反向钩子调用: {backward_hook_called}, 梯度正确: {grad_correct}")
        
        # 测试5: 预处理不修改 + 反向钩子修改输入梯度

        module = SimpleLinearModule(10, 5)
        pre_hook_called = False
        backward_hook_called = False
        
        def pre_hook_no_modify2(m, grad_output):
            nonlocal pre_hook_called
            pre_hook_called = True
            return None  # 不修改
        
        def backward_hook_modify_in(m, grad_input, grad_output):
            nonlocal backward_hook_called
            backward_hook_called = True
            return tuple(g * 3 if g is not None else None for g in grad_input)
        
        module.register_full_backward_pre_hook(pre_hook_no_modify2)
        module.register_full_backward_hook(backward_hook_modify_in)
        
        input_data = adnn.ones((2, 10), requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        # 验证梯度：反向钩子x3修改
        expected_grad = adnn.full_like(input_data, 15.0)  # weight.sum() * 3 (backward hook修改)
        grad_correct = adnn.allclose(input_data.grad, expected_grad)
        
        passed = pre_hook_called and backward_hook_called and grad_correct
        stats.add_result("预处理不修改 + 反向钩子修改输入梯度", passed, 
                        f"预处理钩子调用: {pre_hook_called}, 反向钩子调用: {backward_hook_called}, 梯度正确: {grad_correct}")
        
        # 测试6: 预处理修改输出梯度 + 反向钩子修改输入梯度

        module = SimpleLinearModule(10, 5)
        pre_hook_called = False
        backward_hook_called = False
        
        def pre_hook_modify_out2(m, grad_output):
            nonlocal pre_hook_called
            pre_hook_called = True
            return tuple(g * 2 for g in grad_output)
        
        def backward_hook_modify_in2(m, grad_input, grad_output):
            nonlocal backward_hook_called
            backward_hook_called = True
            return tuple(g * 3 if g is not None else None for g in grad_input)
        
        module.register_full_backward_pre_hook(pre_hook_modify_out2)
        module.register_full_backward_hook(backward_hook_modify_in2)
        
        input_data = adnn.ones((2, 10), requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        # 验证梯度：预处理x2 * 反向x3 = x6
        expected_grad = adnn.full_like(input_data, 30.0)  # weight.sum() * 2 * 3
        grad_correct = adnn.allclose(input_data.grad, expected_grad)
        
        passed = pre_hook_called and backward_hook_called and grad_correct
        stats.add_result("预处理修改输出梯度 + 反向钩子修改输入梯度", passed, 
                        f"预处理钩子调用: {pre_hook_called}, 反向钩子调用: {backward_hook_called}, 梯度正确: {grad_correct}")
        
        # 测试7: 多输出模块 + 两种钩子都修改

        
        class MultiOutputBothHooksModule(Module):
            def __init__(self):
                super().__init__()
                self.weight1 = Parameter(adnn.ones((10, 5)))
                self.weight2 = Parameter(adnn.ones((10, 5)))
            
            def forward(self, x):
                out1 = x @ self.weight1
                out2 = x @ self.weight2
                return out1, out2
        
        module = MultiOutputBothHooksModule()
        pre_hook_called = False
        backward_hook_called = False
        
        def pre_hook_multi(m, grad_output):
            nonlocal pre_hook_called
            pre_hook_called = True
            return tuple(g * 2 for g in grad_output)
        
        def backward_hook_multi(m, grad_input, grad_output):
            nonlocal backward_hook_called
            backward_hook_called = True
            return tuple(g * 3 if g is not None else None for g in grad_input)
        
        module.register_full_backward_pre_hook(pre_hook_multi)
        module.register_full_backward_hook(backward_hook_multi)
        
        input_data = adnn.ones((2, 10), requires_grad=True)
        out1, out2 = module(input_data)
        loss = out1.sum() + out2.sum()
        loss.backward()
        
        # 验证梯度：两个输出都参与，预处理x2 * 反向x3 = x6
        # 每个输出贡献 weight.sum() = 5，两个输出共10，再x6 = 60
        expected_grad = adnn.full_like(input_data, 60.0)
        grad_correct = adnn.allclose(input_data.grad, expected_grad)
        
        passed = pre_hook_called and backward_hook_called and grad_correct
        stats.add_result("多输出模块 + 两种钩子都修改", passed, 
                        f"预处理钩子调用: {pre_hook_called}, 反向钩子调用: {backward_hook_called}, 梯度正确: {grad_correct}")
        
    finally:
        stats.end_function()
        # pytest断言：确保所有测试用例通过
        assert stats.passed_cases == stats.total_cases, f"组合钩子测试失败: {stats.passed_cases}/{stats.total_cases} 通过"


def test_complex_scenarios(stats):
    """测试复杂场景"""
    stats.start_function("复杂场景")
    
    try:
        # 测试1: 3输入3输出，部分输出不参与损失

        module = ThreeInputThreeOutputModule()
        pre_hook_called = False
        backward_hook_called = False
        
        def backward_pre_hook(module, grad_output):
            nonlocal pre_hook_called
            pre_hook_called = True
            return grad_output
        
        def backward_hook(module, grad_input, grad_output):
            nonlocal backward_hook_called
            backward_hook_called = True
            return None
        
        module.register_full_backward_pre_hook(backward_pre_hook)
        module.register_full_backward_hook(backward_hook)
        
        x1 = adnn.tensor([1., 2.], requires_grad=True)
        x2 = adnn.tensor([4., 5., 6.], requires_grad=True)
        x3 = adnn.tensor([7., 8., 9., 10.], requires_grad=True)
        out1, out2, out3 = module(x1, x2, x3)
        loss = out2.sum() + out3.sum()
        loss.backward()
        
        passed = (pre_hook_called and backward_hook_called and 
                 x1.grad is not None and x2.grad is not None and x3.grad is not None)
        stats.add_result("复杂场景 - 3输入3输出部分输出不参与损失", passed, 
                        f"钩子调用: {pre_hook_called and backward_hook_called}, "
                        f"x1.grad: {x1.grad is not None}, x2.grad: {x2.grad is not None}, x3.grad: {x3.grad is not None}")
        
        # 测试2: 多次前向传播

        module = SimpleLinearModule(10, 5)
        hook_call_count = 0
        
        def backward_hook_count(module, grad_input, grad_output):
            nonlocal hook_call_count
            hook_call_count += 1
            return grad_input
        
        module.register_full_backward_hook(backward_hook_count)
        
        x1 = adnn.ones(2, 10, requires_grad=True)
        x2 = adnn.ones(2, 10, requires_grad=True)
        x3 = adnn.ones(2, 10, requires_grad=True)
        y1 = module(x1)
        y2 = module(x2)
        y3 = module(x3)
        
        loss = y1.sum() + y2.sum() + y3.sum()
        loss.backward()
        
        passed = hook_call_count == 3
        stats.add_result("多次前向传播 + 反向钩子", passed, 
                        f"钩子调用次数: {hook_call_count} (预期3)")
        
        # 测试3: 单次反向的临时梯度清理

        module = SimpleLinearModule(10, 5)

        def backward_hook_cache(module, grad_input, grad_output):
            return grad_input

        module.register_full_backward_hook(backward_hook_cache)

        input_data = adnn.ones(2, 10, requires_grad=True)
        output = module(input_data)

        state = output._hook_state
        hook_call = state.output_call
        output.sum().backward()

        passed = (state.grad_clone is None
                  and output._hook_state is state
                  and state.output_call is hook_call)
        stats.add_result("单次前向传播后临时梯度清理", passed,
                        f"临时梯度清空: {state.grad_clone is None}, 调用元数据保留: {state.output_call is hook_call}")
        
        # 测试4: 复杂嵌套模块的钩子调用顺序

        
        class MiddleModule(Module):
            def __init__(self):
                super().__init__()
                self.inner = InnerModule()
            
            def forward(self, x):
                return self.inner(x) * 2
        
        class OuterComplexModule(Module):
            def __init__(self):
                super().__init__()
                self.middle = MiddleModule()
            
            def forward(self, x):
                return self.middle(x) + 1
        
        module = OuterComplexModule()
        call_order = []
        
        def inner_hook(module, grad_input, grad_output):
            call_order.append("inner")
            return grad_input
        
        def middle_hook(module, grad_input, grad_output):
            call_order.append("middle")
            return grad_input
        
        def outer_hook(module, grad_input, grad_output):
            call_order.append("outer")
            return grad_input
        
        module.middle.inner.register_full_backward_hook(inner_hook)
        module.middle.register_full_backward_hook(middle_hook)
        module.register_full_backward_hook(outer_hook)
        
        input_data = adnn.randn(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        all_hooks_called = len(call_order) == 3 and set(call_order) == {"outer", "middle", "inner"}
        passed = all_hooks_called
        stats.add_result("复杂嵌套模块的钩子调用顺序", passed, 
                        f"调用顺序: {call_order}, 所有钩子被调用: {all_hooks_called}")
        
        # 测试5: 参数共享模块的钩子行为

        
        class SharedWeightModule(Module):
            def __init__(self):
                super().__init__()
                self.weight = Parameter(adnn.ones((5, 10)))
            
            def forward(self, x):
                return x @ self.weight.T
        
        shared = SharedWeightModule()
        
        class MainSharedModule(Module):
            def __init__(self):
                super().__init__()
                self.shared1 = shared
                self.shared2 = shared
            
            def forward(self, x):
                out1 = self.shared1(x)
                out2 = self.shared2(x)
                return out1 + out2
        
        module = MainSharedModule()
        hook1_called = False
        hook2_called = False
        
        def hook1(module, grad_input, grad_output):
            nonlocal hook1_called
            hook1_called = True
            return grad_input
        
        def hook2(module, grad_input, grad_output):
            nonlocal hook2_called
            hook2_called = True
            return grad_input
        
        module.shared1.register_full_backward_hook(hook1)
        module.shared2.register_full_backward_hook(hook2)
        
        input_data = adnn.randn(2, 10, requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        passed = hook1_called and hook2_called
        stats.add_result("参数共享模块的钩子行为", passed, 
                        f"钩子1被调用: {hook1_called}, 钩子2被调用: {hook2_called}")
        
        # 测试6: 反向钩子验证grad_input值

        module = SimpleLinearModule(10, 5)
        hook_called = False
        grad_input_values = None
        
        def backward_hook_verify_grad(module, grad_input, grad_output):
            nonlocal hook_called, grad_input_values
            hook_called = True
            grad_input_values = grad_input
            return grad_input
        
        module.register_full_backward_hook(backward_hook_verify_grad)
        
        input_data = adnn.ones((2, 10), requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        expected_grad_input = adnn.ones((2, 5)) @ module.weight.detach().numpy()
        grad_input_correct = (grad_input_values is not None and 
                             len(grad_input_values) == 1 and
                             tensor_allclose(grad_input_values[0], expected_grad_input))
        passed = hook_called and grad_input_correct
        stats.add_result("反向钩子 - 验证grad_input值", passed, 
                        f"钩子调用: {hook_called}, grad_input正确: {grad_input_correct}")
        
        # 测试7: 反向预处理钩子验证grad_output值

        module = MultiOutputModule()
        hook_called = False
        grad_output_values = None
        
        def pre_hook_verify_grad(module, grad_output):
            nonlocal hook_called, grad_output_values
            hook_called = True
            grad_output_values = grad_output
            return grad_output
        
        module.register_full_backward_pre_hook(pre_hook_verify_grad)
        
        input_data = adnn.ones((2, 10), requires_grad=True)
        out1, out2 = module(input_data)
        (out1 + out2).sum().backward()
        
        # 对于sum()损失，grad_output应该是全1
        grad_output_correct = (grad_output_values is not None and 
                              len(grad_output_values) == 2 and
                              tensor_allclose(grad_output_values[0], adnn.ones((2, 5))) and
                              tensor_allclose(grad_output_values[1], adnn.ones((2, 5))))
        passed = hook_called and grad_output_correct
        stats.add_result("反向预处理钩子 - 验证grad_output值", passed, 
                        f"钩子调用: {hook_called}, grad_output正确: {grad_output_correct}")
        
        # 测试8: 多个反向预处理钩子级联调用

        module = SimpleLinearModule(10, 5)
        hook_calls = []
        hook2_received_correct = False
        hook3_received_correct = False
        
        def hook1_cascade(module, grad_output):
            hook_calls.append('hook1')
            modified = tuple(g * 2 for g in grad_output)
            return modified
        
        def hook2_cascade(module, grad_output):
            nonlocal hook2_received_correct
            hook_calls.append('hook2')
            hook2_received_correct = adnn.allclose(grad_output[0], adnn.full_like(grad_output[0], 2.0))
            modified = tuple(g + 1 for g in grad_output)
            return modified
        
        def hook3_cascade(module, grad_output):
            nonlocal hook3_received_correct
            hook_calls.append('hook3')
            hook3_received_correct = adnn.allclose(grad_output[0], adnn.full_like(grad_output[0], 3.0))
            return None
        
        module.register_full_backward_pre_hook(hook1_cascade)
        module.register_full_backward_pre_hook(hook2_cascade)
        module.register_full_backward_pre_hook(hook3_cascade)
        
        input_data = adnn.ones((2, 10), requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        correct_order = hook_calls == ['hook1', 'hook2', 'hook3']
        expected_grad = adnn.full_like(input_data, 15.0)  # 5 * 3 = 15
        grad_correct = adnn.allclose(input_data.grad, expected_grad)
        
        passed = correct_order and hook2_received_correct and hook3_received_correct and grad_correct
        stats.add_result("多个反向预处理钩子级联调用", passed, 
                        f"调用顺序: {hook_calls}, hook2收到修改后梯度: {hook2_received_correct}, "
                        f"hook3收到修改后梯度: {hook3_received_correct}, 梯度正确: {grad_correct}")
        
        # 测试9: 多个反向预处理钩子与反向钩子级联

        module = SimpleLinearModule(5, 3)
        pre_hook1_grad = None
        pre_hook2_grad = None
        pre_hook3_grad = None
        backward_hook_grad = None
        
        def pre_hook1_verify(module, grad_output):
            nonlocal pre_hook1_grad
            pre_hook1_grad = grad_output[0].clone() if grad_output[0] is not None else None
            modified = tuple(g * 2 if g is not None else None for g in grad_output)
            return modified
        
        def pre_hook2_verify(module, grad_output):
            nonlocal pre_hook2_grad
            pre_hook2_grad = grad_output[0].clone() if grad_output[0] is not None else None
            modified = tuple(g + 3 if g is not None else None for g in grad_output)
            return modified
        
        def pre_hook3_verify(module, grad_output):
            nonlocal pre_hook3_grad
            pre_hook3_grad = grad_output[0].clone() if grad_output[0] is not None else None
            modified = tuple(g - 1 if g is not None else None for g in grad_output)
            return modified
        
        def backward_hook_verify(module, grad_input, grad_output):
            nonlocal backward_hook_grad
            backward_hook_grad = grad_output[0].clone() if grad_output[0] is not None else None
            return None
        
        module.register_full_backward_pre_hook(pre_hook1_verify)
        module.register_full_backward_pre_hook(pre_hook2_verify)
        module.register_full_backward_pre_hook(pre_hook3_verify)
        module.register_full_backward_hook(backward_hook_verify)
        
        input_data = adnn.ones((2, 5), requires_grad=True)
        output = module(input_data)
        loss = output.sum()
        loss.backward()
        
        pre_hook1_received_correct = adnn.allclose(pre_hook1_grad, adnn.ones_like(pre_hook1_grad))
        pre_hook2_received_correct = adnn.allclose(pre_hook2_grad, adnn.full_like(pre_hook2_grad, 2.0))
        pre_hook3_received_correct = adnn.allclose(pre_hook3_grad, adnn.full_like(pre_hook3_grad, 5.0))
        backward_hook_received_correct = adnn.allclose(backward_hook_grad, adnn.full_like(backward_hook_grad, 4.0))
        
        passed = (pre_hook1_received_correct and 
                 pre_hook2_received_correct and 
                 pre_hook3_received_correct and 
                 backward_hook_received_correct)
        stats.add_result("多个反向预处理钩子与反向钩子级联", passed,
                        f"pre_hook1收到1: {pre_hook1_received_correct}, "
                        f"pre_hook2收到2: {pre_hook2_received_correct}, "
                        f"pre_hook3收到5: {pre_hook3_received_correct}, "
                        f"backward_hook收到4: {backward_hook_received_correct}")
        
        # 测试10: 多输出模块 - 部分输出requires_grad=False

        
        class MixedOutputModule(Module):
            def __init__(self):
                super().__init__()
                self.weight1 = Parameter(adnn.ones((10, 5)))
                self.weight2 = Parameter(adnn.ones((10, 5)))
            
            def forward(self, x):
                y1 = x @ self.weight1
                y2 = x @ self.weight2
                y2 = y2.detach()
                return y1, y2
        
        module = MixedOutputModule()
        hook_called = False
        grad_output_count = 0
        grad_output_has_none = False

        def backward_pre_hook_mixed(module, grad_output):
            nonlocal hook_called, grad_output_count, grad_output_has_none
            hook_called = True
            grad_output_count = len(grad_output)
            grad_output_has_none = grad_output[1] is None
            return grad_output
        
        module.register_full_backward_pre_hook(backward_pre_hook_mixed)
        
        input_data = adnn.ones((2, 10), requires_grad=True)
        y1, y2 = module(input_data)
        y2_requires_grad = y2.requires_grad
        loss = y1.sum()
        loss.backward()
        
        # 与 PyTorch 一致：保留所有输出位置，不需要梯度的输出以 None 占位。
        passed = (hook_called and grad_output_count == 2
                  and grad_output_has_none and not y2_requires_grad)
        stats.add_result("多输出模块 - 部分输出requires_grad=False", passed,
                        f"钩子被调用: {hook_called}, 梯度位置数: {grad_output_count}, "
                        f"第二输出为None: {grad_output_has_none}, y2.requires_grad: {y2_requires_grad}")
        
        # 测试11: 多次前向传播的多输出模块

        module = MultiOutputModule()
        hook_call_count = 0
        hook_outputs = []
        
        def backward_pre_hook_multi_out(module, grad_output):
            nonlocal hook_call_count, hook_outputs
            hook_call_count += 1
            hook_outputs.append(len(grad_output))
            return grad_output
        
        module.register_full_backward_pre_hook(backward_pre_hook_multi_out)
        
        x1 = adnn.ones((2, 10), requires_grad=True)
        y1_a, y1_b = module(x1)
        
        x2 = adnn.ones((2, 10), requires_grad=True)
        y2_a, y2_b = module(x2)
        
        loss = y1_a.sum() + y1_b.sum() + y2_a.sum() + y2_b.sum()
        loss.backward()
        
        passed = hook_call_count == 2 and all(count == 2 for count in hook_outputs)
        stats.add_result("多次前向传播的多输出模块", passed,
                        f"钩子调用次数: {hook_call_count}, 每次输出数量: {hook_outputs}")
        
        # 测试12: 多次前向各自保留调用元数据，反向只清理临时梯度

        module = SimpleLinearModule(10, 5)
        hook_call_count = 0

        def backward_hook_multi_cache(module, grad_input, grad_output):
            nonlocal hook_call_count
            hook_call_count += 1
            return grad_input

        module.register_full_backward_hook(backward_hook_multi_cache)

        input_data = adnn.ones((2, 10), requires_grad=True)
        outputs = [module(input_data) for _ in range(3)]
        states = [output._hook_state for output in outputs]
        hook_calls = [state.output_call for state in states]
        independent_calls = len({id(call) for call in hook_calls}) == 3

        cleanup_checks = []
        for index in (1, 0, 2):
            outputs[index].sum().backward()
            cleanup_checks.append(all(state.grad_clone is None for state in states))

        metadata_retained = all(
            state.output_call is hook_call
            for state, hook_call in zip(states, hook_calls)
        )
        passed = (independent_calls and all(cleanup_checks)
                  and metadata_retained and hook_call_count == 3)
        stats.add_result("多次前向传播后钩子状态清理", passed,
                        f"独立调用: {independent_calls}, 临时梯度清理: {cleanup_checks}, "
                        f"元数据保留: {metadata_retained}, 钩子调用: {hook_call_count}")

        # 测试13: 多输出共享调用元数据，但各自持有临时梯度

        module = MultiOutputModule()
        hook_called = False

        def backward_hook_multi_out_cache(module, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_input

        module.register_full_backward_hook(backward_hook_multi_out_cache)

        input_data = adnn.ones((2, 10), requires_grad=True)
        out1, out2 = module(input_data)
        shared_call = (out1._hook_state.output_call is not None
                       and out1._hook_state.output_call is out2._hook_state.output_call)

        loss = out1.sum() + out2.sum()
        loss.backward()
        grads_cleaned = out1._hook_state.grad_clone is None and out2._hook_state.grad_clone is None

        passed = shared_call and grads_cleaned and hook_called
        stats.add_result("多输出模块钩子状态清理", passed,
                        f"共享调用: {shared_call}, 临时梯度清空: {grads_cleaned}, 钩子调用: {hook_called}")
        
        # 测试14: 嵌套模块钩子状态清理

        
        class InnerCacheModule(Module):
            def __init__(self):
                super().__init__()
                self.weight = Parameter(adnn.ones((5, 10)))
            
            def forward(self, x):
                return x @ self.weight.T
        
        class OuterCacheModule(Module):
            def __init__(self):
                super().__init__()
                self.inner = InnerCacheModule()
            
            def forward(self, x):
                return self.inner(x)
        
        outer = OuterCacheModule()
        inner_hook_called = False
        outer_hook_called = False
        
        def inner_hook_cache(module, grad_input, grad_output):
            nonlocal inner_hook_called
            inner_hook_called = True
            return grad_input
        
        def outer_hook_cache(module, grad_input, grad_output):
            nonlocal outer_hook_called
            outer_hook_called = True
            return grad_input
        
        outer.inner.register_full_backward_hook(inner_hook_cache)
        outer.register_full_backward_hook(outer_hook_cache)
        
        input_data = adnn.ones((2, 10), requires_grad=True)
        output = outer(input_data)
        inner_output = output.fromvars[0]
        inner_state = inner_output._hook_state
        outer_state = output._hook_state
        metadata_correct = (inner_state.output_call.module is outer.inner
                            and outer_state.output_call.module is outer)

        loss = output.sum()
        loss.backward()
        grads_cleaned = inner_state.grad_clone is None and outer_state.grad_clone is None

        passed = (metadata_correct and grads_cleaned
                  and inner_hook_called and outer_hook_called)
        stats.add_result("嵌套模块钩子状态清理", passed,
                        f"调用归属正确: {metadata_correct}, 临时梯度清空: {grads_cleaned}, "
                        f"钩子调用: 内{inner_hook_called}/外{outer_hook_called}")
        
        # 测试15: 无参数模块钩子状态清理

        
        class SingleInputNoParamModule(Module):
            def forward(self, x):
                return x * 2
        
        module = SingleInputNoParamModule()
        hook_called = False
        
        def backward_hook_no_param_cache(module, grad_input, grad_output):
            nonlocal hook_called
            hook_called = True
            return grad_input
        
        module.register_full_backward_hook(backward_hook_no_param_cache)
        
        input_data = adnn.ones((2, 10), requires_grad=True)
        output = module(input_data)
        state = output._hook_state

        loss = output.sum()
        loss.backward()

        passed = state is not None and state.grad_clone is None and hook_called
        stats.add_result("无参数模块钩子状态清理", passed,
                        f"状态按需创建: {state is not None}, 临时梯度清空: {state.grad_clone is None}, "
                        f"钩子调用: {hook_called}")
        
        # 测试16: 钩子抛出异常

        module = SimpleLinearModule(10, 5)
        exception_raised = False
        exception_message_correct = False
        
        def pre_hook_raise(m, grad_output):
            raise ValueError("测试异常：预处理钩子")
        
        module.register_full_backward_pre_hook(pre_hook_raise)
        
        x = adnn.ones((2, 10), requires_grad=True)
        out = module(x)
        loss = out.sum()
        try:
            loss.backward()
        except ValueError as e:
            exception_raised = True
            exception_message_correct = "测试异常" in str(e)
        
        grad_cleaned = out._hook_state.grad_clone is None
        passed = exception_raised and exception_message_correct and grad_cleaned
        stats.add_result("钩子抛出异常", passed,
                        f"异常抛出: {exception_raised}, 异常信息正确: {exception_message_correct}, "
                        f"临时梯度清理: {grad_cleaned}")

        # 测试17: no_grad 前向不创建钩子状态

        module = SingleInputNoParamModule()
        module.register_full_backward_hook(lambda m, grad_input, grad_output: None)
        input_data = adnn.ones((2, 10), requires_grad=True)
        with adnn.no_grad():
            for _ in range(3):
                output = module(input_data)
                assert not output.requires_grad
                assert output._hook_state is None
        passed = not hasattr(module, "_backward_hook_cache")
        stats.add_result("no_grad前向不创建钩子状态", passed,
                         f"模块无反向缓存: {passed}")

        # 测试18: 多次前向传播 + 反向钩子 + 分别backward

        module = SimpleLinearModule(10, 5)
        hook_called = 0
        
        def backward_hook_separate(module, grad_input, grad_output):
            nonlocal hook_called
            hook_called += 1
            return grad_input
        
        module.register_full_backward_hook(backward_hook_separate)
        
        input_data = adnn.ones((2, 10), requires_grad=True)
        output1 = module(input_data)
        output2 = module(input_data)
        output3 = module(input_data)
        
        loss2 = output2.sum()
        loss2.backward()
        
        loss1 = output1.sum()
        loss1.backward()
        
        loss3 = output3.sum()
        loss3.backward()
        
        hook_called_correct = hook_called == 3
        expected_grad = adnn.ones((2, 5)) @ module.weight.detach().numpy() * 3
        grad_correct = tensor_allclose(input_data.grad, expected_grad)
        grads_cleaned = all(
            output._hook_state.grad_clone is None
            for output in (output1, output2, output3)
        )

        passed = hook_called_correct and grad_correct and grads_cleaned
        stats.add_result("多次前向传播 + 反向钩子 + 分别backward", passed,
                        f"钩子调用{hook_called}次(预期3), 梯度正确: {grad_correct}, "
                        f"临时梯度清理: {grads_cleaned}")
        
        # 测试18: 单输出模块 + 部分输出不参与损失

        module = SimpleLinearModule(10, 5)
        pre_hook_called = False
        backward_hook_called = False
        
        def pre_hook_partial_loss(m, grad_output):
            nonlocal pre_hook_called
            pre_hook_called = True
            return grad_output
        
        def backward_hook_partial_loss(m, grad_input, grad_output):
            nonlocal backward_hook_called
            backward_hook_called = True
            return grad_input
        
        module.register_full_backward_pre_hook(pre_hook_partial_loss)
        module.register_full_backward_hook(backward_hook_partial_loss)
        
        x = adnn.ones((2, 10), requires_grad=True)
        out = module(x)
        
        mask = adnn.zeros_like(out)
        mask[0, 0] = 1
        partial_out = out * mask
        loss = partial_out.sum()
        loss.backward()
        
        passed = pre_hook_called and backward_hook_called and x.grad is not None
        stats.add_result("单输出模块 + 部分输出不参与损失", passed,
                        f"预处理钩子调用: {pre_hook_called}, 反向钩子调用: {backward_hook_called}, 梯度计算: {x.grad is not None}")
        
    finally:
        stats.end_function()
        # pytest断言：确保所有测试用例通过
        assert stats.passed_cases == stats.total_cases, f"复杂场景测试失败: {stats.passed_cases}/{stats.total_cases} 通过"


def test_hook_regression_scenarios(stats):
    """覆盖钩子重构涉及的边界传播与状态复用场景。"""
    stats.start_function("钩子回归场景")

    try:
        class IdentityModule(Module):
            def forward(self, x):
                return x

        # 普通张量、普通运算和无钩子模块都不应创建钩子状态对象或保留旧字段。
        plain = adnn.ones(2, requires_grad=True)
        transformed = plain * 2
        plain_module = IdentityModule()
        plain_output = plain_module(transformed)
        legacy_hook_fields = (
            "_output_of", "_output_hook_call", "_input_hook_call",
            "_backward_hook_cache_entry", "_module_input_of",
        )
        passed = (
            all(tensor._hook_state is None for tensor in (plain, transformed, plain_output))
            and plain._inplace_jvp_steps is None
            and all(field not in plain.__dict__ for field in legacy_hook_fields)
            and not hasattr(plain_module, "_backward_hook_cache")
        )
        stats.add_result("非钩子张量不分配钩子状态", passed,
                         f"TN字段数: {len(plain.__dict__)}, Module无缓存: {not hasattr(plain_module, '_backward_hook_cache')}")

        # 非叶子输入收到梯度后，还必须继续传播到其上游节点。
        nonleaf_checks = {}
        for hook_kind in ("pre", "full"):
            module = IdentityModule()
            hook_calls = 0

            def pre_hook(m, grad_output):
                nonlocal hook_calls
                hook_calls += 1

            def full_hook(m, grad_input, grad_output):
                nonlocal hook_calls
                hook_calls += 1

            if hook_kind == "pre":
                module.register_full_backward_pre_hook(pre_hook)
            else:
                module.register_full_backward_hook(full_hook)

            base = adnn.ones(2, requires_grad=True)
            intermediate = base * 2
            intermediate.retain_grad()
            module(intermediate).sum().backward()
            nonleaf_checks[hook_kind] = (
                hook_calls == 1
                and tensor_allclose(intermediate.grad, adnn.ones_like(intermediate))
                and tensor_allclose(base.grad, adnn.full_like(base, 2))
            )

        passed = all(nonleaf_checks.values())
        stats.add_result("非叶子输入的反向钩子传播", passed, f"各钩子检查: {nonleaf_checks}")

        # full hook 返回 list 时，下一个钩子接收该 list，最终梯度仍正常传播。
        module = IdentityModule()
        following_hook_input_types = []
        module.register_full_backward_hook(lambda m, grad_input, grad_output: list(grad_input))

        def following_hook(m, grad_input, grad_output):
            following_hook_input_types.append(type(grad_input).__name__)
            return grad_input

        module.register_full_backward_hook(following_hook)
        x = adnn.ones(2, requires_grad=True)
        module(x).sum().backward()
        passed = (following_hook_input_types == ["list"]
                  and tensor_allclose(x.grad, adnn.ones_like(x)))
        stats.add_result("full hook 链传递 list 梯度", passed,
                         f"后一钩子输入类型: {following_hook_input_types}")

        # 同一张量图默认支持重复反向，每轮都必须重新执行钩子及其梯度替换。
        class DoubleModule(Module):
            def forward(self, x):
                return x * 2

        module = DoubleModule()
        pre_calls = 0
        full_calls = 0

        def repeated_pre_hook(m, grad_output):
            nonlocal pre_calls
            pre_calls += 1
            return tuple(grad * 2 for grad in grad_output)

        def repeated_full_hook(m, grad_input, grad_output):
            nonlocal full_calls
            full_calls += 1
            return tuple(grad * 3 for grad in grad_input)

        module.register_full_backward_pre_hook(repeated_pre_hook)
        module.register_full_backward_hook(repeated_full_hook)
        x = adnn.ones(1, requires_grad=True)
        output = module(x)
        loss = output.sum()
        state = output._hook_state
        hook_call = state.output_call
        loss.backward()
        first_state_cleaned = (state.grad_clone is None
                               and output._hook_state is state
                               and state.output_call is hook_call)
        loss.backward()
        second_state_cleaned = state.grad_clone is None and state.output_call is hook_call
        grad_correct = tensor_allclose(x.grad, adnn.full_like(x, 24))
        passed = (pre_calls == 2 and full_calls == 2 and grad_correct
                  and first_state_cleaned and second_state_cleaned)
        stats.add_result("同一输出重复 backward 的钩子", passed,
                         f"pre/full调用: {pre_calls}/{full_calls}, 梯度累计: {grad_correct}, "
                         f"状态复用及清理: {first_state_cleaned}/{second_state_cleaned}")

        # 同一模块多次前向合并到一次损失，两个钩子按每次前向分别修改梯度。
        module = IdentityModule()
        pre_calls = 0
        full_calls = 0

        def scaling_pre_hook(m, grad_output):
            nonlocal pre_calls
            pre_calls += 1
            return (grad_output[0] * 5,)

        def scaling_full_hook(m, grad_input, grad_output):
            nonlocal full_calls
            full_calls += 1
            return (grad_input[0] * 3,)

        module.register_full_backward_pre_hook(scaling_pre_hook)
        module.register_full_backward_hook(scaling_full_hook)
        x = adnn.ones(2, requires_grad=True)
        y = adnn.ones(2, requires_grad=True)
        (module(x).sum() + 2 * module(y).sum()).backward()
        passed = (pre_calls == 2 and full_calls == 2
                  and tensor_allclose(x.grad, adnn.full_like(x, 15))
                  and tensor_allclose(y.grad, adnn.full_like(y, 30))
                  and not hasattr(module, "_backward_hook_cache"))
        stats.add_result("多次前向的组合钩子梯度", passed,
                         f"pre/full调用: {pre_calls}/{full_calls}, "
                         f"x/y梯度: {tensor_allclose(x.grad, adnn.full_like(x, 15))}/"
                         f"{tensor_allclose(y.grad, adnn.full_like(y, 30))}")

        # pre-hook 单独注册时，多次前向的状态和梯度累计应互不影响。
        module = IdentityModule()
        pre_calls = 0

        def accumulating_pre_hook(m, grad_output):
            nonlocal pre_calls
            pre_calls += 1
            return grad_output

        module.register_full_backward_pre_hook(accumulating_pre_hook)
        x = adnn.ones(2, requires_grad=True)
        outputs = [module(x) for _ in range(3)]
        states = [output._hook_state for output in outputs]
        cleanup_checks = []
        for index in (1, 0, 2):
            outputs[index].sum().backward()
            cleanup_checks.append(all(state.grad_clone is None for state in states))

        grad_correct = tensor_allclose(x.grad, adnn.full_like(x, 3))
        passed = pre_calls == 3 and grad_correct and all(cleanup_checks)
        stats.add_result("pre-hook 多次前向后分别 backward", passed,
                         f"调用次数: {pre_calls}, 梯度累计: {grad_correct}, "
                         f"临时梯度清理: {cleanup_checks}")

        # 多输出分组在不同反向中消费；已结束反向的 grad_clone 必须清空。
        class ScaledMultiOutputModule(Module):
            def forward(self, x):
                return x * 2, x * 3

        module = ScaledMultiOutputModule()
        pre_calls = 0
        full_calls = 0

        def counting_pre_hook(m, grad_output):
            nonlocal pre_calls
            pre_calls += 1

        def counting_full_hook(m, grad_input, grad_output):
            nonlocal full_calls
            full_calls += 1

        module.register_full_backward_pre_hook(counting_pre_hook)
        module.register_full_backward_hook(counting_full_hook)
        x = adnn.ones(2, requires_grad=True)
        y = adnn.ones(2, requires_grad=True)
        first = module(x)
        second = module(y)

        (first[0].sum() + 2 * second[1].sum()).backward(retain_graph=True)
        first_grads_correct = (tensor_allclose(x.grad, adnn.full_like(x, 2))
                               and tensor_allclose(y.grad, adnn.full_like(y, 6)))

        (first[1].sum() + second[0].sum()).backward()
        second_grads_correct = (tensor_allclose(x.grad, adnn.full_like(x, 5))
                                and tensor_allclose(y.grad, adnn.full_like(y, 8)))
        grads_cleaned = all(
            output._hook_state.grad_clone is None
            for output in first + second
        )
        passed = (first_grads_correct and second_grads_correct
                  and pre_calls == 4 and full_calls == 4 and grads_cleaned)
        stats.add_result("多输出分组跨两次反向传播", passed,
                         f"首次梯度: {first_grads_correct}, 累计梯度: {second_grads_correct}, "
                         f"pre/full调用: {pre_calls}/{full_calls}")

        # 并列根可以同时已有种子梯度；pre-hook 的整组修改也必须作用于未出栈输出。
        module = ScaledMultiOutputModule()
        parallel_pre_calls = 0
        parallel_full_calls = 0
        full_grad_outputs = None

        def parallel_pre_hook(m, grad_output):
            nonlocal parallel_pre_calls
            parallel_pre_calls += 1
            return tuple(grad * 10 for grad in grad_output)

        def parallel_full_hook(m, grad_input, grad_output):
            nonlocal parallel_full_calls, full_grad_outputs
            parallel_full_calls += 1
            full_grad_outputs = tuple(grad.item() for grad in grad_output)

        module.register_full_backward_pre_hook(parallel_pre_hook)
        module.register_full_backward_hook(parallel_full_hook)
        x = adnn.ones(1, requires_grad=True)
        outputs = module(x)
        adnn.autograd.backward(outputs, grad_tensors=[adnn.ones(1), adnn.ones(1)])

        passed = (parallel_pre_calls == 1 and parallel_full_calls == 1
                  and full_grad_outputs == (10.0, 10.0)
                  and tensor_allclose(x.grad, adnn.full_like(x, 50))
                  and all(output._hook_state.grad_clone is None for output in outputs))
        stats.add_result("多输出并列根应用整组 pre-hook 梯度", passed,
                         f"输入梯度: {x.grad.item()}, full收到的输出梯度: {full_grad_outputs}, "
                         f"pre/full调用: {parallel_pre_calls}/{parallel_full_calls}")

        # autograd.grad 与 backward 使用同一钩子链，但不向叶子累积 .grad。
        module = DoubleModule()
        grad_pre_calls = 0
        grad_full_calls = 0

        def grad_pre_hook(m, grad_output):
            nonlocal grad_pre_calls
            grad_pre_calls += 1
            return tuple(grad * 3 for grad in grad_output)

        def grad_full_hook(m, grad_input, grad_output):
            nonlocal grad_full_calls
            grad_full_calls += 1
            return tuple(grad * 4 for grad in grad_input)

        module.register_full_backward_pre_hook(grad_pre_hook)
        module.register_full_backward_hook(grad_full_hook)
        x = adnn.ones(1, requires_grad=True)
        output = module(x)
        grad_result = adnn.autograd.grad(output.sum(), x)[0]
        passed = (grad_pre_calls == 1 and grad_full_calls == 1
                  and tensor_allclose(grad_result, adnn.full_like(x, 24))
                  and x.grad is None and output._hook_state.grad_clone is None)
        stats.add_result("autograd.grad 执行钩子且不写 .grad", passed,
                         f"pre/full调用: {grad_pre_calls}/{grad_full_calls}, "
                         f"返回梯度: {grad_result.item()}, x.grad: {x.grad}")

        # 与 PyTorch 一致：每次 forward 固定钩子快照，旧图不随后续增删改变。
        def run_dynamic_case(pre_before=False, full_before=False, pre_after=False,
                             full_after=False, remove_after=False):
            events = []
            module = DoubleModule()

            def dynamic_pre_hook(m, grad_output):
                events.append("pre")
                return tuple(grad * 3 for grad in grad_output)

            def dynamic_full_hook(m, grad_input, grad_output):
                events.append("full")
                return tuple(grad * 4 for grad in grad_input)

            pre_handle = module.register_full_backward_pre_hook(dynamic_pre_hook) if pre_before else None
            full_handle = module.register_full_backward_hook(dynamic_full_hook) if full_before else None
            x = adnn.ones(1, requires_grad=True)
            output = module(x)
            if remove_after:
                if pre_handle is not None:
                    pre_handle.remove()
                if full_handle is not None:
                    full_handle.remove()
            if pre_after:
                module.register_full_backward_pre_hook(dynamic_pre_hook)
            if full_after:
                module.register_full_backward_hook(dynamic_full_hook)
            output.sum().backward()
            return events, x.grad.item()

        dynamic_results = {
            "none_then_pre": run_dynamic_case(pre_after=True),
            "none_then_full": run_dynamic_case(full_after=True),
            "pre_then_add_full": run_dynamic_case(pre_before=True, full_after=True),
            "full_then_add_pre": run_dynamic_case(full_before=True, pre_after=True),
            "both_then_remove": run_dynamic_case(
                pre_before=True, full_before=True, remove_after=True
            ),
        }
        expected_dynamic_results = {
            "none_then_pre": ([], 2.0),
            "none_then_full": ([], 2.0),
            "pre_then_add_full": (["pre"], 6.0),
            "full_then_add_pre": (["full"], 8.0),
            "both_then_remove": (["pre", "full"], 24.0),
        }
        passed = dynamic_results == expected_dynamic_results
        stats.add_result("前向后动态增删钩子保持 forward 快照", passed,
                         f"实际结果: {dynamic_results}")

        # 未参与反向的输出不能被长期存活的 Module 强引用。
        module = IdentityModule()
        module.register_full_backward_hook(lambda m, grad_input, grad_output: grad_input)
        x = adnn.ones(2, requires_grad=True)
        output = module(x)
        output_ref = weakref.ref(output)
        del x, output
        gc.collect()
        output_released = output_ref() is None
        passed = output_released and not hasattr(module, "_backward_hook_cache")
        stats.add_result("未反向输出随计算图释放", passed,
                         f"输出释放: {output_released}, 模块无反向缓存: {not hasattr(module, '_backward_hook_cache')}")

        # 部分前向完成反向后，其余未消费图也不应由 Module 保留。
        module = IdentityModule()
        module.register_full_backward_hook(lambda m, grad_input, grad_output: grad_input)
        x = adnn.ones(2, requires_grad=True)
        consumed = module(x)
        unconsumed = module(x * 2)
        consumed_ref = weakref.ref(consumed)
        unconsumed_ref = weakref.ref(unconsumed)
        consumed.sum().backward()
        del x, consumed, unconsumed
        gc.collect()
        consumed_released = consumed_ref() is None
        unconsumed_released = unconsumed_ref() is None
        passed = consumed_released and unconsumed_released
        stats.add_result("部分反向后的未消费输出释放", passed,
                         f"已消费/未消费输出释放: {consumed_released}/{unconsumed_released}")

    finally:
        stats.end_function()
        assert stats.passed_cases == stats.total_cases, (
            f"钩子回归场景测试失败: {stats.passed_cases}/{stats.total_cases} 通过"
        )


def test_hook_options(stats):
    """测试prepend、with_kwargs和always_call的PyTorch兼容语义"""
    stats.start_function("钩子扩展选项")

    try:
        # 四种钩子均支持prepend，且前插句柄仍可正常移除
        class DoubleModule(Module):
            def forward(self, x):
                return x * 2

        module = DoubleModule()
        events = []
        prepend_handles = []
        for name in ("a", "b"):
            module.register_forward_pre_hook(
                lambda m, args, name=name: events.append(f"pre:{name}"))
            module.register_forward_hook(
                lambda m, args, output, name=name: events.append(f"post:{name}"))
            module.register_full_backward_pre_hook(
                lambda m, grad_output, name=name: events.append(f"backward_pre:{name}"))
            module.register_full_backward_hook(
                lambda m, grad_input, grad_output, name=name: events.append(f"backward:{name}"))

        prepend_handles.append(module.register_forward_pre_hook(
            lambda m, args: events.append("pre:c"), prepend=True))
        prepend_handles.append(module.register_forward_hook(
            lambda m, args, output: events.append("post:c"), prepend=True))
        # 反向钩子的prepend既可作为位置参数，也可作为关键字参数
        prepend_handles.append(module.register_full_backward_pre_hook(
            lambda m, grad_output: events.append("backward_pre:c"), True))
        prepend_handles.append(module.register_full_backward_hook(
            lambda m, grad_input, grad_output: events.append("backward:c"), prepend=True))

        x = adnn.ones(1, requires_grad=True)
        module(x).sum().backward()
        expected = [
            "pre:c", "pre:a", "pre:b",
            "post:c", "post:a", "post:b",
            "backward_pre:c", "backward_pre:a", "backward_pre:b",
            "backward:c", "backward:a", "backward:b",
        ]
        prepend_order_correct = events == expected and tensor_allclose(x.grad, adnn.full_like(x, 2))

        for handle in prepend_handles:
            handle.remove()
        events.clear()
        x = adnn.ones(1, requires_grad=True)
        module(x).sum().backward()
        expected_without_c = [event for event in expected if not event.endswith(":c")]
        passed = prepend_order_correct and events == expected_without_c
        stats.add_result("钩子选项 - 四种钩子的prepend顺序与移除", passed,
                         f"前插顺序: {prepend_order_correct}, 移除后顺序正确: {events == expected_without_c}")

        # with_kwargs可同时修改args/kwargs，forward hook可观察最终参数并修改输出
        class AffineModule(Module):
            def forward(self, x, *, scale, offset):
                return x * scale + offset

        module = AffineModule()
        received = {}
        always_calls = 0

        def kwargs_pre_hook(m, args, kwargs):
            received["pre_args"] = args
            received["pre_kwargs"] = kwargs.copy()
            new_kwargs = dict(kwargs, scale=3, offset=4)
            return (args[0] * 2,), new_kwargs

        def kwargs_forward_hook(m, args, kwargs, output):
            nonlocal always_calls
            always_calls += 1
            received["post_args"] = args
            received["post_kwargs"] = kwargs.copy()
            received["post_output"] = output
            return output * 2

        module.register_forward_pre_hook(kwargs_pre_hook, with_kwargs=True)
        module.register_forward_hook(
            kwargs_forward_hook, with_kwargs=True, always_call=True)
        x = adnn.ones(2)
        output = module(x, scale=2, offset=1)
        values_correct = (
            tensor_allclose(output, adnn.full_like(x, 20))
            and tensor_allclose(received["post_args"][0], adnn.full_like(x, 2))
            and tensor_allclose(received["post_output"], adnn.full_like(x, 10))
        )
        kwargs_correct = (
            received["pre_kwargs"] == {"scale": 2, "offset": 1}
            and received["post_kwargs"] == {"scale": 3, "offset": 4}
        )
        passed = values_correct and kwargs_correct and always_calls == 1
        stats.add_result("钩子选项 - with_kwargs参数修改与输出修改", passed,
                         f"数值: {values_correct}, kwargs: {kwargs_correct}, 正常always调用次数: {always_calls}")

        # with_kwargs预处理钩子可返回None；非法返回值必须报错，always hook仍执行
        module = AffineModule()
        none_kwargs_seen = []
        module.register_forward_pre_hook(
            lambda m, args, kwargs: none_kwargs_seen.append(kwargs.copy()), with_kwargs=True)
        output = module(adnn.ones(1), scale=2, offset=1)
        none_correct = (
            none_kwargs_seen == [{"scale": 2, "offset": 1}]
            and tensor_allclose(output, adnn.tensor([3.0]))
        )

        module = AffineModule()
        always_outputs = []
        module.register_forward_pre_hook(
            lambda m, args, kwargs: (args[0],), with_kwargs=True)
        module.register_forward_hook(
            lambda m, args, output: always_outputs.append(output), always_call=True)
        error_message = ""
        try:
            module(adnn.ones(1), scale=2, offset=1)
        except RuntimeError as exc:
            error_message = str(exc)
        invalid_correct = (
            "of (new_args, new_kwargs)" in error_message
            and always_outputs == [None]
        )
        passed = none_correct and invalid_correct
        stats.add_result("钩子选项 - with_kwargs返回值校验", passed,
                         f"None返回: {none_correct}, 非法返回及always调用: {invalid_correct}")

        # forward失败时，普通forward hook不执行；always hook收到None且异常不会覆盖原异常
        class FailingModule(Module):
            def forward(self, x, **kwargs):
                raise ValueError("forward failed")

        module = FailingModule()
        events = []
        module.register_forward_hook(lambda m, args, output: events.append("normal"))

        def failing_always_hook(m, args, kwargs, output):
            events.append(("bad", output))
            raise KeyError("hook failed")

        module.register_forward_hook(
            failing_always_hook, with_kwargs=True, always_call=True)
        module.register_forward_hook(
            lambda m, args, output: events.append(("good", output)), always_call=True)
        with pytest.warns(UserWarning, match="always_call=True"):
            with pytest.raises(ValueError, match="forward failed"):
                module(adnn.ones(1), scale=2)
        passed = events == [("bad", None), ("good", None)]
        stats.add_result("钩子选项 - always_call处理forward异常", passed,
                         f"钩子事件: {events}")

        # 后续钩子失败时，已执行的always hook不重复，剩余钩子收到当前输出
        module = DoubleModule()
        events = []

        def first_always_hook(m, args, output):
            events.append(("first", output.item()))
            return output + 1

        def later_failing_hook(m, args, output):
            raise ValueError("later failed")

        module.register_forward_hook(first_always_hook, always_call=True)
        module.register_forward_hook(later_failing_hook)
        module.register_forward_hook(
            lambda m, args, output: events.append(("last", output.item())), always_call=True)
        with pytest.raises(ValueError, match="later failed"):
            module(adnn.tensor(3.0))
        passed = events == [("first", 6.0), ("last", 7.0)]
        stats.add_result("钩子选项 - always_call不重复且保留当前输出", passed,
                         f"钩子事件: {events}")

    finally:
        stats.end_function()
        assert stats.passed_cases == stats.total_cases, (
            f"钩子扩展选项测试失败: {stats.passed_cases}/{stats.total_cases} 通过")


# ==================== 主函数 ====================

def run_all_tests():
    """运行所有测试"""
    print("\n" + "="*80)
    print(f"{Colors.BOLD}adnn nn.Module 钩子处理测试套件（重构版）{Colors.ENDC}")
    print("="*80)
    
    # 创建共享的统计收集器
    stats = StatisticsCollector()
    
    test_functions = [
        ("钩子注册与管理", test_hook_registration_and_management),
        ("前向预处理钩子", test_forward_pre_hooks),
        ("前向钩子", test_forward_hooks),
        ("反向预处理钩子", test_backward_pre_hooks),
        ("反向钩子", test_backward_hooks),
        ("组合钩子", test_combined_hooks),
        ("复杂场景", test_complex_scenarios),
        ("钩子回归场景", test_hook_regression_scenarios),
        ("钩子扩展选项", test_hook_options),
    ]
    
    results = []
    for name, test_func in test_functions:
        try:
            test_func(stats)
            results.append((name, True))
        except AssertionError as e:
            print(f"\n{Colors.FAIL}{name} 失败: {e}{Colors.ENDC}")
            results.append((name, False))
    
    # 统计表已包含各用例组结果、通过率和耗时，不再重复输出总体结果。
    stats.print_summary()
    return all(passed for _, passed in results) and stats.passed_cases == stats.total_cases


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
