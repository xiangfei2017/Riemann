#!/usr/bin/env python3
"""
adnn nn.Module 全功能测试套件

本测试文件全面验证 adnn nn.Module 类的所有函数和方法，
确保与 PyTorch nn.Module 的行为一致。

测试覆盖的功能模块：
1. 参数管理 - parameters(), named_parameters(), get_parameter(), set_parameter(), delete_parameter(), has_parameter()
2. 缓冲区管理 - buffers(), named_buffers(), get_buffer(), set_buffer(), delete_buffer(), has_buffer()
3. 子模块管理 - children(), modules(), named_modules(), get_submodule(), set_submodule(), delete_submodule(), has_submodule()
4. 状态管理 - state_dict(), load_state_dict()
5. 模式控制 - train(), eval(), training属性
6. 梯度管理 - zero_grad(), requires_grad_()
7. 类型转换 - type(), float(), double(), half()
8. 函数应用 - apply()
9. 字符串表示 - extra_repr(), __repr__()
10. 模块复制 - copy(), deepcopy(), __copy__(), __deepcopy__()
11. 属性管理 - __setattr__(), __getattr__(), __delattr__()
12. 前向传播 - forward(), __call__()
"""

import numpy as np
import time
import sys
import os
import copy
from collections import OrderedDict


# 导入adnn模块
try:
    import adnn
    from adnn.nn import Parameter, Module, Linear, Sequential, ModuleList, ModuleDict, Dropout
    ADNN_AVAILABLE = True
except ImportError as e:
    print(f"无法导入adnn模块: {e}")
    ADNN_AVAILABLE = False
    sys.exit(1)

# 定义颜色类用于美化输出
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

# 清屏函数
def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

# 测试统计类
class StatisticsCollector:
    def __init__(self):
        self.total_cases = 0
        self.passed_cases = 0
        self.total_time = 0.0
        self.function_stats = {}
        self.current_function = None
        self.current_function_start_time = 0
        self.current_test_details = []
        self.function_test_details = {}  # 存储每个函数的测试用例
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
            # 保存当前函数的测试用例
            self.function_test_details[self.current_function] = self.current_test_details.copy()
    
    def raise_if_failed(self):
        """检查当前函数是否有失败的测试，如果有则抛出AssertionError"""
        if self.current_function:
            function_stats = self.function_stats.get(self.current_function, {})
            total = function_stats.get("total", 0)
            passed = function_stats.get("passed", 0)
            if passed < total:
                failed_count = total - passed
                raise AssertionError(f"{self.current_function} 中有 {failed_count} 个测试用例失败")
    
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
        # 计算需要添加的空格数
        padding = width - display_width
        return text + " " * padding
    
    def print_summary(self):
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
        print(f"通过测试用例数: {Colors.OKGREEN if self.passed_cases == self.total_cases else Colors.FAIL}{self.passed_cases}{Colors.ENDC}")
        print(f"测试通过率: {Colors.OKGREEN if self.passed_cases == self.total_cases else Colors.FAIL}{self.passed_cases/self.total_cases*100:.2f}%{Colors.ENDC}")
        print(f"总耗时: {self.total_time:.4f} 秒")
        print("\n各用例组详情:")
        print("-"*total_width)
        
        header_line = ""
        for i, header in enumerate(headers):
            header_line += self._ljust_display_width(header, col_widths[i])
        print(header_line)
        print("-"*total_width)
        
        for func_name, stats in self.function_stats.items():
            pass_rate = stats["passed"] / stats["total"] * 100
            pass_rate_color = Colors.OKGREEN if pass_rate == 100 else Colors.WARNING if pass_rate >= 80 else Colors.FAIL
            
            # 构建每一列的内容
            # 第一列：用例名（按显示宽度左对齐）
            col1 = self._ljust_display_width(func_name, col_widths[0])
            
            # 第二列：通过/总数（左对齐）
            col2 = f"{stats['passed']}/{stats['total']}".ljust(col_widths[1])
            
            # 第三列：通过率（左对齐，颜色代码不影响显示宽度）
            pass_rate_str = f"{pass_rate:.1f}%"
            pass_rate_display = pass_rate_str.ljust(col_widths[2])
            col3 = f"{pass_rate_color}{pass_rate_display}{Colors.ENDC}"
            
            # 第四列：耗时（左对齐）
            col4 = f"{stats['time']:.4f}".ljust(col_widths[3])
            
            # 组合所有列
            line = col1 + col2 + col3 + col4
            print(line)
        
        print("="*total_width)

# 全局统计收集器
stats = StatisticsCollector()

# 辅助函数
def tensor_allclose(tensor1, tensor2, rtol=1e-05, atol=1e-08):
    """比较两个张量是否近似相等"""
    if isinstance(tensor1, adnn.TN):
        tensor1 = tensor1.detach().numpy()
    if isinstance(tensor2, adnn.TN):
        tensor2 = tensor2.detach().numpy()
    return np.allclose(tensor1, tensor2, rtol=rtol, atol=atol)

# ==================== 测试用的模块类 ====================
class ModuleForTest(adnn.nn.Module):
    """用于测试的简单模块"""
    def __init__(self):
        super().__init__()
        self.param1 = adnn.nn.Parameter(adnn.randn(10, 5))
        self.param2 = adnn.nn.Parameter(adnn.randn(5))
        self.buffer1 = adnn.randn(5)  # 不使用Parameter，会自动注册为buffer
        self.submodule = SubModuleForTest()
    
    def forward(self, x):
        return self.submodule(x + self.buffer1)

class SubModuleForTest(adnn.nn.Module):
    """用于测试的子模块"""
    def __init__(self):
        super().__init__()
        self.linear = Linear(5, 3)
    
    def forward(self, x):
        return self.linear(x)

class CustomModule(adnn.nn.Module):
    """自定义模块用于测试"""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = Linear(in_features, out_features)
        # 注册缓冲区
        self.register_buffer('running_mean', adnn.zeros(out_features))
        self.register_buffer('running_var', adnn.ones(out_features))
    
    def forward(self, x):
        return self.linear(x)

class NestedModule(adnn.nn.Module):
    """嵌套模块用于测试"""
    def __init__(self):
        super().__init__()
        self.layer1 = CustomModule(10, 8)
        self.layer2 = CustomModule(8, 5)
        self.layer3 = SubModuleForTest()
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return self.layer3(x)

# ==================== 参数管理测试 ====================
def test_parameters_management():
    """测试参数管理相关函数"""
    stats.start_function("参数管理")
    
    try:
        # 测试1: parameters() 基本功能
        module = CustomModule(10, 5)
        params = list(module.parameters())
        
        expected_count = 2  # weight and bias
        actual_count = len(params)
        passed = actual_count == expected_count
        stats.add_result("parameters()基本功能", passed, f"期望{expected_count}个参数，实际{actual_count}个")
        
        # 测试2: parameters() recurse=False
        nested = NestedModule()
        params_recurse = list(nested.parameters(recurse=True))
        params_no_recurse = list(nested.parameters(recurse=False))
        
        # NestedModule没有直接参数，只有子模块参数
        passed = len(params_no_recurse) == 0 and len(params_recurse) > 0
        stats.add_result("parameters()递归控制", passed, f"recurse=False: {len(params_no_recurse)}, recurse=True: {len(params_recurse)}")
        
        # 测试3: named_parameters()
        named_params = dict(module.named_parameters())
        
        expected_keys = {'linear.weight', 'linear.bias'}
        actual_keys = set(named_params.keys())
        passed = expected_keys == actual_keys
        stats.add_result("named_parameters()键名", passed, f"期望{expected_keys}，实际{actual_keys}")
        
        # 测试4: get_parameter()
        weight = module.get_parameter('linear.weight')
        passed = weight is not None
        stats.add_result("get_parameter()获取", passed, f"成功获取linear.weight参数")
        
        # 测试5: get_parameter() 不存在的参数
        try:
            module.get_parameter('nonexistent')
            passed = False
        except AttributeError:
            passed = True
        stats.add_result("get_parameter()异常处理", passed, "正确抛出AttributeError")
        
        # 测试6: set_parameter()
        new_param = Parameter(adnn.randn(5, 10))
        module.set_parameter('linear.weight', new_param)
        retrieved = module.get_parameter('linear.weight')
        passed = retrieved is new_param
        stats.add_result("set_parameter()设置", passed, "成功设置新参数")
        
        # 测试7: has_parameter()
        has_weight = module.has_parameter('linear.weight')
        has_nonexistent = module.has_parameter('nonexistent')
        passed = has_weight and not has_nonexistent
        stats.add_result("has_parameter()检查", passed, f"linear.weight: {has_weight}, nonexistent: {has_nonexistent}")
        
        # 测试8: delete_parameter()
        module.register_parameter('temp_param', Parameter(adnn.randn(3, 3)))
        before_delete = module.has_parameter('temp_param')
        module.delete_parameter('temp_param')
        after_delete = module.has_parameter('temp_param')
        passed = before_delete and not after_delete
        stats.add_result("delete_parameter()删除", passed, f"删除前: {before_delete}, 删除后: {after_delete}")
        
    except Exception as e:
        print(f"参数管理测试出现异常: {e}")
        stats.add_result("参数管理异常", False, str(e))
    
    finally:
        stats.end_function()
        stats.raise_if_failed()

# ==================== 缓冲区管理测试 ====================
def test_buffers_management():
    """测试缓冲区管理相关函数"""
    stats.start_function("缓冲区管理")
    
    try:
        # 测试1: buffers() 基本功能
        module = CustomModule(10, 5)
        buffers = list(module.buffers())
        
        expected_count = 2  # running_mean and running_var
        actual_count = len(buffers)
        passed = actual_count == expected_count
        stats.add_result("buffers()基本功能", passed, f"期望{expected_count}个缓冲区，实际{actual_count}个")
        
        # 测试2: named_buffers()
        named_buffers = dict(module.named_buffers())
        
        expected_keys = {'running_mean', 'running_var'}
        actual_keys = set(named_buffers.keys())
        passed = expected_keys == actual_keys
        stats.add_result("named_buffers()键名", passed, f"期望{expected_keys}，实际{actual_keys}")
        
        # 测试3: get_buffer()
        running_mean = module.get_buffer('running_mean')
        passed = running_mean is not None
        stats.add_result("get_buffer()获取", passed, f"成功获取running_mean缓冲区")
        
        # 测试4: set_buffer()
        new_buffer = adnn.ones(5)
        module.set_buffer('running_mean', new_buffer)
        retrieved = module.get_buffer('running_mean')
        passed = tensor_allclose(retrieved, new_buffer)
        stats.add_result("set_buffer()设置", passed, "成功设置新缓冲区")
        
        # 测试5: has_buffer()
        has_mean = module.has_buffer('running_mean')
        has_nonexistent = module.has_buffer('nonexistent')
        passed = has_mean and not has_nonexistent
        stats.add_result("has_buffer()检查", passed, f"running_mean: {has_mean}, nonexistent: {has_nonexistent}")
        
        # 测试6: delete_buffer()
        module.register_buffer('temp_buffer', adnn.ones(3))
        before_delete = module.has_buffer('temp_buffer')
        module.delete_buffer('temp_buffer')
        after_delete = module.has_buffer('temp_buffer')
        passed = before_delete and not after_delete
        stats.add_result("delete_buffer()删除", passed, f"删除前: {before_delete}, 删除后: {after_delete}")
        
    except Exception as e:
        print(f"缓冲区管理测试出现异常: {e}")
        stats.add_result("缓冲区管理异常", False, str(e))
    
    finally:
        stats.end_function()
        stats.raise_if_failed()

# ==================== 子模块管理测试 ====================
def test_submodules_management():
    """测试子模块管理相关函数"""
    stats.start_function("子模块管理")
    
    try:
        # 测试1: children()
        nested = NestedModule()
        children = list(nested.children())
        
        expected_count = 3  # layer1, layer2, seq
        actual_count = len(children)
        passed = actual_count == expected_count
        stats.add_result("children()直接子模块", passed, f"期望{expected_count}个子模块，实际{actual_count}个")
        
        # 测试2: modules()
        modules = list(nested.modules())
        
        # 应该包含自身和所有子模块
        passed = len(modules) > 0 and any(m is nested for m in modules)
        stats.add_result("modules()所有模块", passed, f"总模块数: {len(modules)}, 包含自身: {any(m is nested for m in modules)}")
        
        # 测试3: named_modules()
        named_modules = dict(nested.named_modules())
        
        passed = '' in named_modules and named_modules[''] is nested
        stats.add_result("named_modules()命名", passed, f"包含空键名: {'' in named_modules}, 指向自身: {named_modules.get('') is nested}")
        
        # 测试4: get_submodule()
        layer1 = nested.get_submodule('layer1')
        passed = layer1 is nested.layer1
        stats.add_result("get_submodule()获取", passed, "成功获取layer1子模块")
        
        # 测试5: set_submodule()
        new_module = CustomModule(5, 3)
        nested.set_submodule('new_layer', new_module)
        retrieved = nested.get_submodule('new_layer')
        passed = retrieved is new_module
        stats.add_result("set_submodule()设置", passed, "成功设置新子模块")
        
        # 测试6: has_submodule()
        has_layer1 = nested.has_submodule('layer1')
        has_nonexistent = nested.has_submodule('nonexistent')
        passed = has_layer1 and not has_nonexistent
        stats.add_result("has_submodule()检查", passed, f"layer1: {has_layer1}, nonexistent: {has_nonexistent}")
        
        # 测试7: delete_submodule()
        nested.set_submodule('temp_layer', CustomModule(2, 2))
        before_delete = nested.has_submodule('temp_layer')
        nested.delete_submodule('temp_layer')
        after_delete = nested.has_submodule('temp_layer')
        passed = before_delete and not after_delete
        stats.add_result("delete_submodule()删除", passed, f"删除前: {before_delete}, 删除后: {after_delete}")
        
    except Exception as e:
        print(f"子模块管理测试出现异常: {e}")
        stats.add_result("子模块管理异常", False, str(e))
    
    finally:
        stats.end_function()
        stats.raise_if_failed()

# ==================== 状态字典测试 ====================
def _run_state_management_cases():
    """运行状态字典基本功能用例"""
    try:
        # 测试1: state_dict() 基本功能
        module = CustomModule(10, 5)
        state_dict = module.state_dict()
        
        # 应该包含参数和缓冲区
        expected_keys = {'linear.weight', 'linear.bias', 'running_mean', 'running_var'}
        actual_keys = set(state_dict.keys())
        passed = expected_keys.issubset(actual_keys)
        stats.add_result("state_dict()基本功能", passed, f"期望包含{expected_keys}，实际包含{actual_keys}")
        
        # 测试2: load_state_dict() 基本功能
        new_module = CustomModule(10, 5)
        new_module.load_state_dict(state_dict)
        
        # 比较权重
        weight_close = tensor_allclose(module.linear.weight, new_module.linear.weight)
        bias_close = tensor_allclose(module.linear.bias, new_module.linear.bias)
        passed = weight_close and bias_close
        stats.add_result("load_state_dict()加载", passed, f"weight匹配: {weight_close}, bias匹配: {bias_close}")
        
        # 测试3: state_dict() prefix参数
        prefixed_dict = module.state_dict(prefix='test.')
        
        has_prefix = all(key.startswith('test.') for key in prefixed_dict.keys())
        passed = has_prefix
        stats.add_result("state_dict()前缀", passed, f"所有键都有前缀: {has_prefix}")
        
    except Exception as e:
        print(f"状态管理测试出现异常: {e}")
        stats.add_result("状态管理异常", False, str(e))


def _run_state_dict_pytorch_parity_cases():
    """运行状态字典的正确性、键对齐和detached TN语义用例"""
    try:
        # 默认返回共享存储的detached TN；keep_vars=True保留原对象
        module = Linear(2, 3)
        state = module.state_dict()
        detached_correct = all(
            isinstance(value, adnn.TN) and not value.requires_grad
            for value in state.values()
        )
        shares_storage = all(
            np.shares_memory(state[name].array(), getattr(module, name).array())
            for name in ("weight", "bias")
        )
        kept = module.state_dict(keep_vars=True)
        identity_correct = kept["weight"] is module.weight and kept["bias"] is module.bias
        destination = {"existing": 1}
        returned = module.state_dict(destination=destination, prefix="layer.")
        destination_correct = (
            returned is destination and destination["existing"] == 1
            and "layer.weight" in destination and "layer.bias" in destination
        )
        passed = detached_correct and shares_storage and identity_correct and destination_correct
        stats.add_result("state_dict默认detached TN与共享存储", passed,
                         f"detached: {detached_correct}, 共享存储: {shares_storage}, "
                         f"keep_vars身份: {identity_correct}, destination: {destination_correct}")

        # 即使输入为空，也必须按注册顺序报告全部后代缺失键
        model = Sequential(Linear(3, 4), Dropout(), Linear(4, 2))
        expected_missing = ["0.weight", "0.bias", "2.weight", "2.bias"]
        result = model.load_state_dict({}, strict=False)
        non_strict_correct = (
            result.missing_keys == expected_missing and result.unexpected_keys == []
        )
        strict_error = ""
        try:
            model.load_state_dict({})
        except RuntimeError as exc:
            strict_error = str(exc)
        strict_correct = all(key in strict_error for key in expected_missing)
        passed = non_strict_correct and strict_correct
        stats.add_result("load_state_dict空输入递归与键顺序", passed,
                         f"missing_keys: {result.missing_keys}, strict报错完整: {strict_correct}")

        # 未知根嵌套键和已知子模块下的未知键都必须完整报告且不重复
        state = model.state_dict()
        state["unknown.weight"] = state["0.weight"]
        state["0.unknown"] = state["0.weight"]
        result = model.load_state_dict(state, strict=False)
        expected_unexpected = ["unknown.weight", "0.unknown"]
        non_strict_correct = (
            result.missing_keys == [] and result.unexpected_keys == expected_unexpected
        )
        strict_error = ""
        try:
            model.load_state_dict(state)
        except RuntimeError as exc:
            strict_error = str(exc)
        passed = non_strict_correct and all(key in strict_error for key in expected_unexpected)
        stats.add_result("load_state_dict未知嵌套键检测", passed,
                         f"unexpected_keys: {result.unexpected_keys}")

        # None参数/缓冲区不是必需键；显式提供时应报告unexpected
        model = Linear(3, 2, bias=False)
        result = model.load_state_dict(model.state_dict())
        roundtrip_correct = result.missing_keys == [] and result.unexpected_keys == []
        state = model.state_dict()
        state["bias"] = adnn.zeros(2)
        result = model.load_state_dict(state, strict=False)
        explicit_none_correct = result.missing_keys == [] and result.unexpected_keys == ["bias"]
        passed = roundtrip_correct and explicit_none_correct
        stats.add_result("load_state_dict的None项与bias=False往返", passed,
                         f"往返: {roundtrip_correct}, 显式None键: {explicit_none_correct}")

        class WeightOnlyModule(Module):
            def __init__(self, shape, dtype=np.float64):
                super().__init__()
                self.weight = Parameter(adnn.zeros(shape, dtype=dtype))

        # 可广播但不相等的形状必须拒绝，失败不能修改目标；保留标量兼容规则
        model = WeightOnlyModule((2, 3))
        original = model.weight.detach().numpy().copy()
        shape_error = ""
        try:
            model.load_state_dict({"weight": np.ones(3, dtype=np.float32)}, strict=False)
        except RuntimeError as exc:
            shape_error = str(exc)
        shape_correct = "size mismatch for weight" in shape_error and np.array_equal(
            model.weight.detach().numpy(), original
        )
        scalar = WeightOnlyModule(())
        scalar.load_state_dict({"weight": adnn.tensor([7.0])})
        scalar_correct = tensor_allclose(scalar.weight, adnn.tensor(7.0))
        passed = shape_correct and scalar_correct
        stats.add_result("load_state_dict精确形状与标量兼容", passed,
                         f"拒绝广播且不改参数: {shape_correct}, 标量兼容: {scalar_correct}")

        # 非张量值及损坏数据不得被转换或填零，非Mapping输入直接报TypeError
        invalid_errors = []
        invalid_unchanged = []
        for value in ([[3.0, 4.0]], 3.0, [[1.0], [2.0, 3.0]]):
            model = WeightOnlyModule((1, 2))
            try:
                model.load_state_dict({"weight": value}, strict=False)
            except RuntimeError as exc:
                invalid_errors.append(str(exc))
            invalid_unchanged.append(np.array_equal(model.weight.detach().numpy(), np.zeros((1, 2))))
        invalid_correct = (
            len(invalid_errors) == 3
            and all("expected TN" in error for error in invalid_errors)
            and all(invalid_unchanged)
        )
        try:
            WeightOnlyModule((1,)).load_state_dict([])
            mapping_error = ""
        except TypeError as exc:
            mapping_error = str(exc)
        mapping_correct = "Expected state_dict to be dict-like" in mapping_error
        passed = invalid_correct and mapping_correct
        stats.add_result("load_state_dict非法输入与禁止填零", passed,
                         f"非法值拒绝且参数不变: {invalid_correct}, Mapping校验: {mapping_correct}")

        # 默认复制接受NumPy数组，同时保留目标对象、dtype、设备和requires_grad
        model = WeightOnlyModule((2, 3), dtype=np.float64)
        model.weight.requires_grad = False
        original_weight = model.weight
        model.load_state_dict({"weight": np.full((2, 3), 7, dtype=np.float32)})
        passed = (
            model.weight is original_weight
            and model.weight.dtype == np.dtype(np.float64)
            and not model.weight.requires_grad
            and tensor_allclose(model.weight, adnn.full((2, 3), fill_value=7, dtype=np.float64))
        )
        stats.add_result("load_state_dict默认复制保留目标属性", passed,
                         f"对象身份: {model.weight is original_weight}, dtype: {model.weight.dtype}, "
                         f"requires_grad: {model.weight.requires_grad}")

    except Exception as e:
        stats.add_result("状态字典PyTorch兼容异常", False, str(e))


def _run_state_dict_p0_cases():
    """运行非持久化缓冲区、extra-state和assign加载用例"""
    try:
        # 非持久化缓冲区可正常访问，但不保存、不是加载必需键
        model = Linear(2, 1)
        model.register_buffer("temporary", adnn.tensor([1.0, 2.0]), persistent=False)
        model.register_buffer("saved", adnn.tensor([3.0]))
        state = model.state_dict()
        state_correct = (
            "temporary" not in state
            and "saved" in state
            and tensor_allclose(model.temporary, adnn.tensor([1.0, 2.0]))
            and "temporary" in dict(model.named_buffers())
        )
        result = model.load_state_dict(state)
        not_required = result.missing_keys == [] and result.unexpected_keys == []
        state_with_temporary = dict(state)
        state_with_temporary["temporary"] = adnn.tensor([4.0, 5.0])
        result = model.load_state_dict(state_with_temporary, strict=False)
        unexpected_correct = result.unexpected_keys == ["temporary"]
        passed = state_correct and not_required and unexpected_correct
        stats.add_result("非持久化缓冲区保存与加载", passed,
                         f"排除保存: {state_correct}, 非必需: {not_required}, "
                         f"显式输入为unexpected: {unexpected_correct}")

        # 属性替换保留非持久化标记，重新注册和删除可切换或清除标记
        model.temporary = adnn.tensor([6.0, 7.0])
        model.set_buffer("temporary", adnn.tensor([7.0, 8.0]))
        assignment_correct = "temporary" not in model.state_dict()
        model.register_buffer("temporary", adnn.tensor([8.0, 9.0]))
        persistent_correct = "temporary" in model.state_dict()
        model.register_buffer("temporary", adnn.tensor([1.0, 2.0]), persistent=False)
        del model.temporary
        model.register_buffer("temporary", adnn.tensor([3.0, 4.0]))
        deletion_correct = "temporary" in model.state_dict()
        passed = assignment_correct and persistent_correct and deletion_correct
        stats.add_result("非持久化缓冲区赋值与删除", passed,
                         f"赋值保留: {assignment_correct}, 重新注册: {persistent_correct}, "
                         f"删除清除: {deletion_correct}")

        class ExtraStateModule(Module):
            def __init__(self, extra_state=None):
                super().__init__()
                self.weight = Parameter(adnn.zeros(1))
                self.extra_state = extra_state

            def get_extra_state(self):
                return self.extra_state

            def set_extra_state(self, state):
                self.extra_state = state

        # extra-state支持任意对象和None，并递归应用到子模块
        source = ExtraStateModule({"epoch": 3})
        state = source.state_dict()
        arbitrary_correct = (
            set(state) == {"weight", "_extra_state"}
            and state["_extra_state"] == {"epoch": 3}
        )
        target = ExtraStateModule()
        target.load_state_dict(state)
        restore_correct = target.extra_state == {"epoch": 3}
        source.extra_state = None
        none_state = source.state_dict()
        none_correct = "_extra_state" in none_state and none_state["_extra_state"] is None
        nested_source = Sequential(ExtraStateModule("first"), ExtraStateModule("second"))
        nested_target = Sequential(ExtraStateModule(), ExtraStateModule())
        nested_target.load_state_dict(nested_source.state_dict())
        nested_correct = (
            nested_target[0].extra_state == "first"
            and nested_target[1].extra_state == "second"
        )
        passed = arbitrary_correct and restore_correct and none_correct and nested_correct
        stats.add_result("extra-state保存与递归恢复", passed,
                         f"任意对象: {arbitrary_correct}, 恢复: {restore_correct}, "
                         f"None: {none_correct}, 子模块: {nested_correct}")

        # 覆盖setter时extra-state为必需键；strict=False仍返回缺失键
        result = target.load_state_dict({"weight": adnn.zeros(1)}, strict=False)
        missing_correct = result.missing_keys == ["_extra_state"]
        strict_error = ""
        try:
            target.load_state_dict({"weight": adnn.zeros(1)})
        except RuntimeError as exc:
            strict_error = str(exc)
        strict_correct = "_extra_state" in strict_error
        passed = missing_correct and strict_correct
        stats.add_result("extra-state缺失键与严格模式", passed,
                         f"missing_keys: {result.missing_keys}, strict报错: {strict_correct}")

        # 仅覆盖getter而未覆盖setter时，输入extra-state应报告为unexpected
        class SaveOnlyExtraStateModule(Module):
            def get_extra_state(self):
                return 1

        save_only = SaveOnlyExtraStateModule()
        result = save_only.load_state_dict(save_only.state_dict(), strict=False)
        passed = result.unexpected_keys == ["_extra_state"]
        stats.add_result("extra-state未覆盖setter的unexpected检测", passed,
                         f"unexpected_keys: {result.unexpected_keys}")

        # setter异常即使strict=False也不能被静默忽略
        class BrokenExtraStateModule(ExtraStateModule):
            def set_extra_state(self, state):
                raise ValueError("broken extra state")

        broken = BrokenExtraStateModule()
        setter_error = ""
        try:
            broken.load_state_dict(
                {"weight": adnn.zeros(1), "_extra_state": 1}, strict=False
            )
        except RuntimeError as exc:
            setter_error = str(exc)
        passed = "broken extra state" in setter_error
        stats.add_result("extra-state的setter异常", passed,
                         f"非严格模式仍报错: {passed}")

        # assign=True替换对象并采用输入dtype；Parameter保留目标requires_grad
        model = Module()
        model.weight = Parameter(adnn.zeros((1, 2), dtype=np.float32))
        model.weight.requires_grad = False
        model.register_buffer("cache", adnn.zeros(2, dtype=np.float32))
        original_weight = model.weight
        input_weight = adnn.ones((1, 2), dtype=np.float64)
        input_cache = adnn.ones(2, dtype=np.float16)
        model.load_state_dict({"weight": input_weight, "cache": input_cache}, assign=True)
        passed = (
            model.weight is not original_weight
            and isinstance(model.weight, Parameter)
            and model.weight._array is input_weight._array
            and model.weight.dtype == np.dtype(np.float64)
            and not model.weight.requires_grad
            and model.cache is input_cache
            and model.cache.dtype == np.dtype(np.float16)
        )
        stats.add_result("assign=True替换TN参数与缓冲区", passed,
                         f"参数类型: {type(model.weight).__name__}, dtype: {model.weight.dtype}, "
                         f"requires_grad: {model.weight.requires_grad}, 缓冲区身份: {model.cache is input_cache}")

        # 输入本身是Parameter时保留其身份，但requires_grad仍由目标模块决定
        input_parameter = Parameter(adnn.ones((1, 2), dtype=np.float64))
        model.load_state_dict({"weight": input_parameter, "cache": input_cache}, assign=True)
        passed = model.weight is input_parameter and not model.weight.requires_grad
        stats.add_result("assign=True保留输入Parameter身份", passed,
                         f"对象身份: {model.weight is input_parameter}, "
                         f"requires_grad: {model.weight.requires_grad}")

        # NumPy输入也必须包装为Parameter/TN，不能把裸数组注册进模块
        model.load_state_dict(
            {"weight": np.full((1, 2), 2, dtype=np.float16),
             "cache": np.full(2, 3, dtype=np.float64)},
            assign=True,
        )
        passed = (
            isinstance(model.weight, Parameter)
            and isinstance(model.cache, adnn.TN)
            and model.weight.dtype == np.dtype(np.float16)
            and model.cache.dtype == np.dtype(np.float64)
            and tensor_allclose(model.weight, adnn.full((1, 2), fill_value=2, dtype=np.float16))
            and tensor_allclose(model.cache, adnn.full(2, fill_value=3, dtype=np.float64))
        )
        stats.add_result("assign=True包装NumPy输入", passed,
                         f"weight: {type(model.weight).__name__}/{model.weight.dtype}, "
                         f"cache: {type(model.cache).__name__}/{model.cache.dtype}")

        # assign=True仍执行精确形状校验，strict=False也不能忽略
        original_weight = model.weight
        shape_error = ""
        try:
            model.load_state_dict({"weight": adnn.ones(2), "cache": adnn.ones(2)},
                                  strict=False, assign=True)
        except RuntimeError as exc:
            shape_error = str(exc)
        passed = "size mismatch for weight" in shape_error and model.weight is original_weight
        stats.add_result("assign=True形状错误与对象不变", passed,
                         f"形状错误: {'size mismatch for weight' in shape_error}, "
                         f"参数身份不变: {model.weight is original_weight}")

    except Exception as e:
        stats.add_result("状态字典P0功能异常", False, str(e))


def _run_state_dict_hooks_and_p2_cases():
    """运行四个公开状态字典Hook及P2兼容细节用例"""
    try:
        # 默认state_dict使用OrderedDict；完全匹配时显示All keys matched
        model = Linear(2, 1)
        state = model.state_dict()
        result = model.load_state_dict(state)
        passed = (
            isinstance(state, OrderedDict)
            and repr(result) == "<All keys matched successfully>"
            and str(result) == "<All keys matched successfully>"
        )
        stats.add_result("P2 OrderedDict与空结果显示", passed,
                         f"state_dict类型: {type(state).__name__}, repr: {repr(result)}")

        # 保存Hook按pre-order进入、post-order退出，参数与前缀正确
        model = Sequential(Linear(1, 1))
        events = []

        def root_state_pre(module, prefix, keep_vars):
            events.append(("root_pre", module, prefix, keep_vars))

        def child_state_pre(module, prefix, keep_vars):
            events.append(("child_pre", module, prefix, keep_vars))

        def root_state_post(module, state_dict, prefix, local_metadata):
            events.append(("root_post", module, prefix, local_metadata, state_dict))
            state_dict["root_hook"] = "root"

        def child_state_post(module, state_dict, prefix, local_metadata):
            events.append(("child_post", module, prefix, local_metadata, state_dict))
            state_dict[prefix + "child_hook"] = "child"

        state_handles = [
            model.register_state_dict_pre_hook(root_state_pre),
            model.register_state_dict_post_hook(root_state_post),
            model[0].register_state_dict_pre_hook(child_state_pre),
            model[0].register_state_dict_post_hook(child_state_post),
        ]
        state = model.state_dict(keep_vars=True)
        order_correct = [event[0] for event in events] == [
            "root_pre", "child_pre", "child_post", "root_post"
        ]
        signature_correct = (
            events[0][1] is model and events[0][2] == "" and events[0][3] is True
            and events[1][1] is model[0] and events[1][2] == "0."
            and events[2][1] is model[0] and events[2][2] == "0."
            and events[3][1] is model and events[3][2] == ""
            and events[2][3] == {} and events[3][3] == {}
            and events[2][4] is state and events[3][4] is state
        )
        mutation_correct = state["0.child_hook"] == "child" and state["root_hook"] == "root"
        passed = order_correct and signature_correct and mutation_correct
        stats.add_result("state_dict Hooks顺序、参数与原地修改", passed,
                         f"顺序: {[event[0] for event in events]}, 参数: {signature_correct}, "
                         f"原地修改: {mutation_correct}")

        # 移除保存Hook后不再执行，也不再添加额外键
        for handle in state_handles:
            handle.remove()
        events.clear()
        state = model.state_dict()
        passed = events == [] and "root_hook" not in state and "0.child_hook" not in state
        stats.add_result("state_dict Hooks句柄移除", passed,
                         f"事件数: {len(events)}, 额外键已移除: {'root_hook' not in state}")

        # 公开state_dict post Hook只能原地修改，返回新对象必须报错
        model = Module()
        handle = model.register_state_dict_post_hook(
            lambda module, state_dict, prefix, local_metadata: {}
        )
        return_error = ""
        try:
            model.state_dict()
        except RuntimeError as exc:
            return_error = str(exc)
        handle.remove()
        passed = "state_dict post-hook must return None" in return_error
        stats.add_result("state_dict post Hook非法返回值", passed,
                         f"错误信息匹配: {passed}")

        # 加载前置Hook可补充输入；调用者原字典不被修改
        model = Linear(1, 1)
        source = {}
        load_pre_calls = []

        def load_pre(module, state_dict, prefix, local_metadata, strict,
                     missing_keys, unexpected_keys, error_msgs):
            load_pre_calls.append((module, prefix, dict(local_metadata), strict))
            state_dict["weight"] = adnn.ones((1, 1))
            state_dict["bias"] = adnn.ones(1)

        handle = model.register_load_state_dict_pre_hook(load_pre)
        result = model.load_state_dict(source, strict=False, assign=True)
        passed = (
            source == {}
            and load_pre_calls == [
                (model, "", {"assign_to_params_buffers": True}, True)
            ]
            and tensor_allclose(model.weight, adnn.ones((1, 1)))
            and tensor_allclose(model.bias, adnn.ones(1))
            and repr(result) == "<All keys matched successfully>"
        )
        stats.add_result("load_state_dict pre Hook修改输入", passed,
                         f"调用参数: {load_pre_calls}, 原字典未修改: {source == {}}")

        handle.remove()
        result = model.load_state_dict({}, strict=False)
        passed = result.missing_keys == ["weight", "bias"]
        stats.add_result("load_state_dict pre Hook句柄移除", passed,
                         f"missing_keys: {result.missing_keys}")

        # 加载Hook按前置pre-order、后置post-order执行，并共享最终键列表
        model = Sequential(Linear(1, 1))
        events = []

        def root_load_pre(module, state_dict, prefix, local_metadata, strict,
                          missing_keys, unexpected_keys, error_msgs):
            events.append(("root_pre", prefix))

        def child_load_pre(module, state_dict, prefix, local_metadata, strict,
                           missing_keys, unexpected_keys, error_msgs):
            events.append(("child_pre", prefix))

        def root_load_post(module, incompatible_keys):
            events.append(("root_post", list(incompatible_keys.missing_keys)))

        def child_load_post(module, incompatible_keys):
            events.append(("child_post", list(incompatible_keys.missing_keys)))

        model.register_load_state_dict_pre_hook(root_load_pre)
        model[0].register_load_state_dict_pre_hook(child_load_pre)
        model.register_load_state_dict_post_hook(root_load_post)
        model[0].register_load_state_dict_post_hook(child_load_post)
        model.load_state_dict({}, strict=False)
        passed = events == [
            ("root_pre", ""),
            ("child_pre", "0."),
            ("child_post", ["0.weight", "0.bias"]),
            ("root_post", ["0.weight", "0.bias"]),
        ]
        stats.add_result("load_state_dict Hooks递归顺序与共享结果", passed,
                         f"事件: {events}")

        # 后置Hook清空键列表后，strict=True不再报错；移除句柄后恢复检测
        model = Linear(1, 1)

        def clear_incompatible(module, incompatible_keys):
            incompatible_keys.missing_keys.clear()
            incompatible_keys.unexpected_keys.clear()

        handle = model.register_load_state_dict_post_hook(clear_incompatible)
        result = model.load_state_dict({})
        cleared_correct = repr(result) == "<All keys matched successfully>"
        handle.remove()
        strict_error = ""
        try:
            model.load_state_dict({})
        except RuntimeError as exc:
            strict_error = str(exc)
        restored_correct = "weight" in strict_error and "bias" in strict_error
        passed = cleared_correct and restored_correct
        stats.add_result("load_state_dict post Hook影响strict检查", passed,
                         f"清空结果: {cleared_correct}, 移除后恢复: {restored_correct}")

        # 加载后置Hook必须原地修改，返回新对象时抛出AssertionError
        model = Module()
        handle = model.register_load_state_dict_post_hook(
            lambda module, incompatible_keys: incompatible_keys
        )
        return_error = ""
        try:
            model.load_state_dict({}, strict=False)
        except AssertionError as exc:
            return_error = str(exc)
        handle.remove()
        passed = "it should be done inplace" in return_error
        stats.add_result("load_state_dict post Hook非法返回值", passed,
                         f"错误信息匹配: {passed}")

    except Exception as e:
        stats.add_result("状态字典Hooks与P2异常", False, str(e))


def test_state_dict():
    """在同一个用例组中运行全部状态字典相关场景"""
    stats.start_function("状态字典")
    try:
        _run_state_management_cases()
        _run_state_dict_pytorch_parity_cases()
        _run_state_dict_p0_cases()
        _run_state_dict_hooks_and_p2_cases()
    finally:
        stats.end_function()
    stats.raise_if_failed()


# ==================== 模式控制测试 ====================
def test_mode_control():
    """测试训练/评估模式控制"""
    stats.start_function("模式控制")
    
    try:
        # 测试1: train() 方法
        module = CustomModule(10, 5)
        
        module.train()  # 默认应该是训练模式
        training_after_train = module.training
        
        module.eval()  # 切换到评估模式
        training_after_eval = module.training
        
        module.train(False)  # 显式设置为评估模式
        training_after_train_false = module.training
        
        passed = (training_after_train and not training_after_eval and not training_after_train_false)
        stats.add_result("train()/eval()模式切换", passed, 
                        f"train(): {training_after_train}, eval(): {training_after_eval}, train(False): {training_after_train_false}")
        
        # 测试2: 子模块模式继承
        nested = NestedModule()
        
        nested.eval()
        child_training_states = [child.training for child in nested.children()]
        all_eval = not any(child_training_states)
        
        nested.train()
        child_training_states = [child.training for child in nested.children()]
        all_train = all(child_training_states)
        
        passed = all_eval and all_train
        stats.add_result("子模块模式继承", passed, f"eval()后子模块全评估: {all_eval}, train()后子模块全训练: {all_train}")
        
    except Exception as e:
        print(f"模式控制测试出现异常: {e}")
        stats.add_result("模式控制异常", False, str(e))
    
    finally:
        stats.end_function()
        stats.raise_if_failed()

# ==================== 梯度管理测试 ====================
def test_gradient_management():
    """测试梯度管理相关函数"""
    stats.start_function("梯度管理")
    
    try:
        # 测试1: zero_grad() 基本功能
        module = CustomModule(10, 5)
        
        # 模拟有梯度的情况
        if module.linear.weight.grad is not None:
            initial_grad = module.linear.weight.grad.copy()
        else:
            # 手动设置梯度
            module.linear.weight.grad = adnn.ones_like(module.linear.weight)
            initial_grad = module.linear.weight.grad.copy()
        
        module.zero_grad()
        grad_after_zero = module.linear.weight.grad
        
        passed = grad_after_zero is None or (grad_after_zero.abs().max().item() == 0.0)
        stats.add_result("zero_grad()清零梯度", passed, "梯度已清零")
        
        # 测试2: zero_grad(set_to_none=True)
        # 重新设置梯度
        module.linear.weight.grad = adnn.ones_like(module.linear.weight)
        module.zero_grad(set_to_none=True)
        grad_after_none = module.linear.weight.grad
        
        passed = grad_after_none is None
        stats.add_result("zero_grad()设置为None", passed, f"梯度为None: {grad_after_none is None}")
        
        # 测试3: requires_grad_()
        original_requires_grad = module.linear.weight.requires_grad
        
        module.requires_grad_(False)
        requires_grad_false = module.linear.weight.requires_grad
        
        module.requires_grad_(True)
        requires_grad_true = module.linear.weight.requires_grad
        
        passed = (original_requires_grad and not requires_grad_false and requires_grad_true)
        stats.add_result("requires_grad_()切换", passed, 
                        f"原始: {original_requires_grad}, False: {requires_grad_false}, True: {requires_grad_true}")
        
    except Exception as e:
        print(f"梯度管理测试出现异常: {e}")
        stats.add_result("梯度管理异常", False, str(e))
    
    finally:
        stats.end_function()
        stats.raise_if_failed()

# ==================== 类型转换测试 ====================
def test_type_conversion():
    """测试数据类型转换函数"""
    stats.start_function("类型转换")
    
    try:
        # 测试1: type() 方法
        module = CustomModule(10, 5)
        
        # 转换为float32
        module.type(np.float32)
        weight_dtype = module.linear.weight.detach().numpy().dtype
        passed = weight_dtype == np.float32
        stats.add_result("type()转换为float32", passed, f"权重类型: {weight_dtype}")
        
        # 测试2: float() 方法
        module.float()
        weight_dtype_after_float = module.linear.weight.dtype
        passed = weight_dtype_after_float == np.float32
        stats.add_result("float()转换", passed, f"权重类型: {weight_dtype_after_float}")
        
        # 测试3: double() 方法
        module.double()
        weight_dtype_after_double = module.linear.weight.dtype
        passed = weight_dtype_after_double == np.float64
        stats.add_result("double()转换", passed, f"权重类型: {weight_dtype_after_double}")
        
        # 测试4: half() 方法 (如果支持)
        try:
            module.half()
            weight_dtype_after_half = module.linear.weight.dtype
            passed = weight_dtype_after_half == np.float16
            stats.add_result("half()转换", passed, f"权重类型: {weight_dtype_after_half}")
        except Exception as e:
            stats.add_result("half()转换", False, f"不支持float16: {e}")
        
    except Exception as e:
        print(f"类型转换测试出现异常: {e}")
        stats.add_result("类型转换异常", False, str(e))
    
    finally:
        stats.end_function()
        stats.raise_if_failed()

# ==================== 函数应用测试 ====================
def test_apply_function():
    """测试apply()函数"""
    stats.start_function("函数应用")
    
    try:
        # 测试1: apply() 基本功能
        nested = NestedModule()
        
        module_count = 0
        def count_modules(m):
            nonlocal module_count
            module_count += 1
        
        nested.apply(count_modules)
        passed = module_count > 0
        stats.add_result("apply()递归应用", passed, f"统计到{module_count}个模块")
        
        # 测试2: apply() 链式调用
        
        def set_attr(m):
            setattr(m, 'test_attr', True)
        
        def check_attr(m):
            return hasattr(m, 'test_attr')
        
        result = nested.apply(set_attr)
        
        # 检查所有模块都有test_attr
        all_have_attr = all(check_attr(m) for m in nested.modules())
        passed = result is nested and all_have_attr
        stats.add_result("apply()链式调用", passed, f"返回自身: {result is nested}, 所有模块有属性: {all_have_attr}")
        
        # 测试3: apply() 与自定义函数
        
        custom_count = 0
        def count_custom(m):
            nonlocal custom_count
            if isinstance(m, CustomModule):
                custom_count += 1
        
        nested.apply(count_custom)
        passed = custom_count > 0
        stats.add_result("apply()类型检测", passed, f"统计到{custom_count}个CustomModule")
        
    except Exception as e:
        print(f"函数应用测试出现异常: {e}")
        stats.add_result("函数应用异常", False, str(e))
    
    finally:
        stats.end_function()
        stats.raise_if_failed()

# ==================== 字符串表示测试 ====================
def test_string_representation():
    """测试字符串表示相关函数"""
    stats.start_function("字符串表示")
    
    try:
        # 测试1: extra_repr() 基本功能
        module = CustomModule(10, 5)
        extra_repr = module.extra_repr()
        
        # CustomModule没有实现extra_repr，所以应该返回空字符串
        passed = extra_repr == ''
        stats.add_result("extra_repr()内容", passed, f"extra_repr: '{extra_repr}'")
        
        # 测试2: __repr__() 基本功能
        repr_str = repr(module)
        
        contains_class_name = 'CustomModule' in repr_str
        contains_extra_info = extra_repr in repr_str
        passed = contains_class_name and contains_extra_info
        stats.add_result("__repr__()基本格式", passed, f"包含类名: {contains_class_name}, 包含额外信息: {contains_extra_info}")
        
        # 测试3: __repr__() 嵌套模块
        nested = NestedModule()
        nested_repr = repr(nested)
        
        contains_nested = 'layer1' in nested_repr and 'layer2' in nested_repr
        has_proper_indentation = '\n' in nested_repr and '    ' in nested_repr
        passed = contains_nested and has_proper_indentation
        stats.add_result("__repr__()嵌套格式", passed, f"包含子模块: {contains_nested}, 有缩进: {has_proper_indentation}")
        
        # 测试4: __repr__() 空模块
        empty_module = Module()
        empty_repr = repr(empty_module)
        
        passed = empty_repr == 'Module()'
        stats.add_result("__repr__()空模块", passed, f"空模块repr: '{empty_repr}'")
        
    except Exception as e:
        print(f"字符串表示测试出现异常: {e}")
        stats.add_result("字符串表示异常", False, str(e))
    
    finally:
        stats.end_function()
        stats.raise_if_failed()

# ==================== 模块复制测试 ====================
def test_module_copying():
    """测试模块复制相关函数"""
    stats.start_function("模块复制")
    
    try:
        # 测试1: copy() 浅拷贝
        module = CustomModule(10, 5)
        copied = module.copy()
        
        is_different_object = copied is not module
        shares_parameters = copied.linear.weight is module.linear.weight
        passed = is_different_object and shares_parameters
        stats.add_result("copy()浅拷贝", passed, f"不同对象: {is_different_object}, 共享参数: {shares_parameters}")
        
        # 测试2: deepcopy() 深拷贝
        deep_copied = module.deepcopy()
        
        is_different_object = deep_copied is not module
        separate_parameters = deep_copied.linear.weight is not module.linear.weight
        same_values = tensor_allclose(deep_copied.linear.weight, module.linear.weight)
        passed = is_different_object and separate_parameters and same_values
        stats.add_result("deepcopy()深拷贝", passed, 
                        f"不同对象: {is_different_object}, 独立参数: {separate_parameters}, 值相同: {same_values}")
        
        # 测试3: __copy__() 支持
        copy_copied = copy.copy(module)
        
        is_different_object = copy_copied is not module
        shares_parameters = copy_copied.linear.weight is module.linear.weight
        passed = is_different_object and shares_parameters
        stats.add_result("__copy__()支持", passed, f"不同对象: {is_different_object}, 共享参数: {shares_parameters}")
        
        # 测试4: __deepcopy__() 支持
        try:
            deepcopy_copied = copy.deepcopy(module)
            
            is_different_object = deepcopy_copied is not module
            separate_parameters = deepcopy_copied.linear.weight is not module.linear.weight
            same_values = tensor_allclose(deepcopy_copied.linear.weight, module.linear.weight)
            passed = is_different_object and separate_parameters and same_values
            stats.add_result("__deepcopy__()支持", passed, 
                            f"不同对象: {is_different_object}, 独立参数: {separate_parameters}, 值相同: {same_values}")
        except Exception as deep_copy_error:
            print(f"深拷贝测试失败: {deep_copy_error}")
            stats.add_result("__deepcopy__()支持", False, f"深拷贝异常: {deep_copy_error}")
        
    except Exception as e:
        print(f"模块复制测试出现异常: {e}")
        stats.add_result("模块复制异常", False, str(e))
    
    finally:
        stats.end_function()
        stats.raise_if_failed()

# ==================== 属性管理测试 ====================
def test_attribute_management():
    """测试属性管理相关函数"""
    stats.start_function("属性管理")
    
    try:
        # 测试1: __setattr__ 参数注册
        module = Module()
        
        # 设置Parameter应该自动注册
        module.test_param = Parameter(adnn.randn(3, 3))
        has_param = module.has_parameter('test_param')
        passed = has_param
        stats.add_result("__setattr__参数注册", passed, f"自动注册参数: {has_param}")
        
        # 测试2: __setattr__ 子模块注册
        module.test_module = CustomModule(5, 3)
        has_submodule = module.has_submodule('test_module')
        passed = has_submodule
        stats.add_result("__setattr__子模块注册", passed, f"自动注册子模块: {has_submodule}")
        
        # 测试3: __getattr__ 参数访问
        retrieved_param = module.test_param
        passed = retrieved_param is module._parameters['test_param']
        stats.add_result("__getattr__参数访问", passed, f"正确访问参数: {retrieved_param is module._parameters['test_param']}")
        
        # 测试4: __getattr__ 子模块访问
        retrieved_module = module.test_module
        passed = retrieved_module is module._modules['test_module']
        stats.add_result("__getattr__子模块访问", passed, f"正确访问子模块: {retrieved_module is module._modules['test_module']}")
        
        # 测试5: __delattr__ 参数删除
        del module.test_param
        has_param_after_del = module.has_parameter('test_param')
        passed = not has_param_after_del
        stats.add_result("__delattr__参数删除", passed, f"删除后不存在: {not has_param_after_del}")
        
        # 测试6: __delattr__ 子模块删除
        del module.test_module
        has_module_after_del = module.has_submodule('test_module')
        passed = not has_module_after_del
        stats.add_result("__delattr__子模块删除", passed, f"删除后不存在: {not has_module_after_del}")
        
    except Exception as e:
        print(f"属性管理测试出现异常: {e}")
        stats.add_result("属性管理异常", False, str(e))
    
    finally:
        stats.end_function()
        stats.raise_if_failed()

# ==================== 前向传播测试 ====================
def test_forward_propagation():
    """测试前向传播相关函数"""
    stats.start_function("前向传播")
    
    try:
        # 测试1: forward() 基本功能
        module = CustomModule(10, 5)
        input_data = adnn.randn(2, 10)
        
        output = module.forward(input_data)
        expected_shape = (2, 5)
        actual_shape = output.shape
        passed = actual_shape == expected_shape
        stats.add_result("forward()基本功能", passed, f"输出形状: 期望{expected_shape}, 实际{actual_shape}")
        
        # 测试2: __call__ 调用
        call_output = module(input_data)
        outputs_equal = tensor_allclose(output, call_output)
        passed = outputs_equal
        stats.add_result("__call__调用", passed, f"forward()和__call__输出一致: {outputs_equal}")
        
        # 测试3: Sequential 前向传播
        seq = Sequential(
            CustomModule(10, 8),
            CustomModule(8, 5),
            CustomModule(5, 1)
        )
        
        seq_input = adnn.randn(3, 10)
        seq_output = seq(seq_input)
        expected_seq_shape = (3, 1)
        actual_seq_shape = seq_output.shape
        passed = actual_seq_shape == expected_seq_shape
        stats.add_result("Sequential前向传播", passed, f"输出形状: 期望{expected_seq_shape}, 实际{actual_seq_shape}")
        
        # 测试4: 嵌套模块前向传播
        nested = NestedModule()
        nested_input = adnn.randn(4, 10)  # 修正输入维度
        nested_output = nested(nested_input)
        expected_nested_shape = (4, 3)  # 修正输出维度，因为最后是Linear(5, 3)
        actual_nested_shape = nested_output.shape
        passed = actual_nested_shape == expected_nested_shape
        stats.add_result("嵌套模块前向传播", passed, f"输出形状: 期望{expected_nested_shape}, 实际{actual_nested_shape}")
        
    except Exception as e:
        print(f"前向传播测试出现异常: {e}")
        stats.add_result("前向传播异常", False, str(e))
    
    finally:
        stats.end_function()

# ==================== to() 方法测试 ====================
def test_to_method():
    """测试Module的to()方法"""
    stats.start_function("to()方法测试")
    
    try:
        # 检查CUDA是否可用
        CUDA_AVAILABLE = adnn.cuda.CUPY_AVAILABLE
        print(f"CUDA可用状态: {CUDA_AVAILABLE}")
        
        # 测试1: 创建模型
        module = CustomModule(10, 5)
        input_data = adnn.randn(2, 10)
        
        # 测试2: 模型在CPU上的前向传播
        cpu_output = module(input_data)
        expected_shape = (2, 5)
        actual_shape = cpu_output.shape
        passed = actual_shape == expected_shape
        stats.add_result("CPU前向传播", passed, f"输出形状: 期望{expected_shape}, 实际{actual_shape}")
        
        # 测试3: 如果CUDA可用，测试模型移动到CUDA
        if CUDA_AVAILABLE:
            try:
                # 将模型移动到CUDA
                cuda_module = module.to('cuda')
                
                # 检查模型参数是否在CUDA上
                params_on_cuda = True
                for i, param in enumerate(cuda_module.parameters()):
                    if not param.is_cuda:
                        params_on_cuda = False
                        break
                    # 检查device属性的字符串表示是否包含'cuda'
                    device_str = str(param.device)
                    if 'cuda' not in device_str.lower():
                        params_on_cuda = False
                        break
                
                buffers_on_cuda = True
                for i, buffer in enumerate(cuda_module.buffers()):
                    if not buffer.is_cuda:
                        buffers_on_cuda = False
                        break
                    # 检查device属性的字符串表示是否包含'cuda'
                    device_str = str(buffer.device)
                    if 'cuda' not in device_str.lower():
                        buffers_on_cuda = False
                        break
                
                passed = params_on_cuda and buffers_on_cuda
                stats.add_result("模型移动到CUDA", passed, f"参数在CUDA: {params_on_cuda}, 缓冲区在CUDA: {buffers_on_cuda}")
                
                # 测试4: 模型在CUDA上的前向传播
                cuda_input = input_data.to('cuda')
                cuda_output = cuda_module(cuda_input)
                actual_shape = cuda_output.shape
                passed = actual_shape == expected_shape
                stats.add_result("CUDA前向传播", passed, f"输出形状: 期望{expected_shape}, 实际{actual_shape}")
                
                # 测试5: 模型从CUDA移动回CPU
                cpu_module_back = cuda_module.to('cpu')
                
                # 检查模型参数是否在CPU上
                params_on_cpu = True
                for param in cpu_module_back.parameters():
                    if param.is_cuda:
                        params_on_cpu = False
                        break
                
                buffers_on_cpu = True
                for buffer in cpu_module_back.buffers():
                    if buffer.is_cuda:
                        buffers_on_cpu = False
                        break
                
                passed = params_on_cpu and buffers_on_cpu
                stats.add_result("模型移动回CPU", passed, f"参数在CPU: {params_on_cpu}, 缓冲区在CPU: {buffers_on_cpu}")
                
                # 测试6: 模型在CPU上的前向传播（移动后）
                cpu_output_back = cpu_module_back(input_data)
                actual_shape = cpu_output_back.shape
                passed = actual_shape == expected_shape
                stats.add_result("CPU前向传播（移动后）", passed, f"输出形状: 期望{expected_shape}, 实际{actual_shape}")
                
            except Exception as e:
                print(f"CUDA测试出现异常: {e}")
                stats.add_result("CUDA测试异常", False, str(e))
        else:
            print("CUDA不可用，跳过CUDA相关测试")
            stats.add_result("CUDA不可用", True, "跳过CUDA相关测试")
        
        # 测试7: 测试to()方法的dtype参数
        try:
            # 将模型转换为float32
            float32_module = module.to(np.float32)
            
            # 检查模型参数是否为float32
            params_float32 = all(param.dtype == np.float32 for param in float32_module.parameters())
            buffers_float32 = all(buffer.dtype == np.float32 for buffer in float32_module.buffers())
            passed = params_float32 and buffers_float32
            stats.add_result("to()方法dtype转换", passed, f"参数为float32: {params_float32}, 缓冲区为float32: {buffers_float32}")
            
            # 测试8: 模型在float32上的前向传播
            float32_input = input_data.to(np.float32)
            float32_output = float32_module(float32_input)
            actual_shape = float32_output.shape
            passed = actual_shape == expected_shape
            stats.add_result("float32前向传播", passed, f"输出形状: 期望{expected_shape}, 实际{actual_shape}")
            
        except Exception as e:
            print(f"dtype转换测试出现异常: {e}")
            stats.add_result("dtype转换测试异常", False, str(e))
        
    except Exception as e:
        print(f"to()方法测试出现异常: {e}")
        stats.add_result("to()方法测试异常", False, str(e))
    
    finally:
        stats.end_function()
        stats.raise_if_failed()


# ==================== Linear 初始化测试 ====================
def test_linear_initialization():
    """Linear 权重和偏置应使用 PyTorch 对应的均匀分布及边界。"""
    stats.start_function("Linear初始化")
    try:
        np.random.seed(42)
        layer = Linear(64, 128)
        weight = layer.weight.detach().numpy()
        bias = layer.bias.detach().numpy()
        bound = 1.0 / (64 ** 0.5)

        checks = [
            ("权重均匀分布边界", np.all(np.abs(weight) <= bound + 1e-7)),
            ("偏置均匀分布边界", np.all(np.abs(bias) <= bound + 1e-7)),
            ("权重均匀分布方差", np.isclose(
                weight.var(), bound ** 2 / 3, rtol=0.06
            )),
            ("偏置均匀分布方差", np.isclose(
                bias.var(), bound ** 2 / 3, rtol=0.15
            )),
        ]
        for name, passed in checks:
            stats.add_result(name, bool(passed))
    finally:
        stats.end_function()
    stats.raise_if_failed()


# ==================== 测试运行入口 ====================
def run_all_tests():
    """运行所有测试"""
    print(f"{Colors.BOLD}adnn nn.Module 全功能测试套件{Colors.ENDC}")
    print("=" * 50)
    print(f"adnn版本: 可用")
    print("=" * 50)
    
    # 设置随机种子确保可重复性
    np.random.seed(42)
    
    # 运行所有测试
    test_functions = [
        test_parameters_management,
        test_buffers_management,
        test_submodules_management,
        test_state_dict,
        test_mode_control,
        test_gradient_management,
        test_type_conversion,
        test_apply_function,
        test_string_representation,
        test_module_copying,
        test_attribute_management,
        test_forward_propagation,
        test_to_method,
        test_linear_initialization,
    ]
    
    start_time = time.time()
    
    for test_func in test_functions:
        try:
            test_func()
        except Exception as e:
            print(f"{Colors.FAIL}测试函数 {test_func.__name__} 执行失败: {e}{Colors.ENDC}")
            stats.add_result(f"{test_func.__name__}失败", False, str(e))
    
    end_time = time.time()
    
    # 打印最终统计
    stats.print_summary()
    
    # 返回是否所有测试都通过
    all_passed = stats.passed_cases == stats.total_cases
    if all_passed:
        print(f"\n{Colors.OKGREEN}{Colors.BOLD}🎉 所有测试通过！{Colors.ENDC}")
    else:
        print(f"\n{Colors.FAIL}{Colors.BOLD}❌ 有 {stats.total_cases - stats.passed_cases} 个测试失败{Colors.ENDC}")
    
    print(f"总耗时: {end_time - start_time:.4f} 秒")
    return all_passed


if __name__ == "__main__":
    clear_screen()
    # 支持作为独立脚本运行
    success = run_all_tests()
    sys.exit(0 if success else 1)
