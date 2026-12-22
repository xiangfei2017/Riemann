import unittest
import numpy as np
import time
import sys, os


# 导入adnn模块
try:
    import adnn
    from adnn.nn import functional as F
    from adnn.nn import SwiGLU
    # 从rm.cuda获取cupy引用和CUDA可用性
    CUDA_AVAILABLE = adnn.cuda.CUPY_AVAILABLE
    cp = adnn.cuda.cp
except ImportError:
    print("无法导入adnn模块，请确保项目路径设置正确")
    sys.exit(1)

# 尝试导入PyTorch进行比较
try:
    import torch
    import torch.nn.functional as torch_F
    TORCH_AVAILABLE = True
except ImportError:
    print("警告: 无法导入PyTorch，将只测试adnn的激活函数")
    TORCH_AVAILABLE = False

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
        self.current_test_details = []  # 存储当前测试的详细信息
    
    def start_function(self, function_name):
        self.current_function = function_name
        self.current_function_start_time = time.time()
        self.current_test_details = []  # 重置详细信息列表
        
        if function_name not in self.function_stats:
            self.function_stats[function_name] = {"total": 0, "passed": 0, "time": 0.0}
    
    def add_result(self, case_name, passed, details=None):
        self.total_cases += 1
        if passed:
            self.passed_cases += 1
        
        if self.current_function:
            self.function_stats[self.current_function]["total"] += 1
            if passed:
                self.function_stats[self.current_function]["passed"] += 1
                
            # 记录测试详情
            status = "通过" if passed else "失败"
            status_color = Colors.OKGREEN if passed else Colors.FAIL
            self.current_test_details.append({
                "name": case_name,
                "status": status,
                "color": status_color,
                "details": details
            })
    
    def end_function(self):
        if self.current_function:
            elapsed = time.time() - self.current_function_start_time
            self.function_stats[self.current_function]["time"] += elapsed
            self.total_time += elapsed
    
    def _get_display_width(self, text):
        """计算字符串的显示宽度，中文字符算2个宽度，英文字符算1个宽度"""
        width = 0
        for char in text:
            # 判断是否为中文字符（CJK统一表意文字范围）
            if '\u4e00' <= char <= '\u9fff':
                width += 2
            else:
                width += 1
        return width
    
    def print_summary(self):
        # 定义各列的标题
        headers = ['激活函数', '通过/总数', '通过率', '耗时(秒)']
        
        # 计算各列标题的显示宽度
        header_widths = [self._get_display_width(h) for h in headers]
        
        # 计算数据行中各列的最大显示宽度
        max_func_name_width = header_widths[0]
        for func_name in self.function_stats.keys():
            max_func_name_width = max(max_func_name_width, self._get_display_width(func_name))
        
        # 为各列设置最终宽度，标题宽度和内容宽度的最大值，并留出适当间距
        col_widths = [
            max(max_func_name_width, header_widths[0]) + 2,  # 激活函数列
            header_widths[1] + 4,  # 通过/总数列
            header_widths[2] + 4,  # 通过率列
            header_widths[3] + 4   # 耗时列
        ]
        
        total_width = sum(col_widths)
        
        print("\n" + "="*total_width)
        print(f"{Colors.BOLD}激活函数测试统计摘要{Colors.ENDC}")
        print("="*total_width)
        print(f"总测试用例数: {self.total_cases}")
        print(f"通过测试用例数: {Colors.OKGREEN if self.passed_cases == self.total_cases else Colors.FAIL}{self.passed_cases}{Colors.ENDC}")
        print(f"测试通过率: {Colors.OKGREEN if self.passed_cases == self.total_cases else Colors.FAIL}{self.passed_cases/self.total_cases*100:.2f}%{Colors.ENDC}")
        print(f"总耗时: {self.total_time:.4f} 秒")
        print("\n各函数测试详情:")
        print("-"*total_width)
        
        # 打印表头
        header_line = ""
        for i, header in enumerate(headers):
            header_width = self._get_display_width(header)
            padding = col_widths[i] - header_width
            header_line += header + " " * padding
        print(header_line)
        print("-"*total_width)
        
        # 打印数据行
        for func_name, stats in self.function_stats.items():
            pass_rate = stats["passed"]/stats["total"]*100 if stats["total"] > 0 else 0
            status_color = Colors.OKGREEN if pass_rate == 100 else Colors.FAIL
            
            # 计算每个字段的显示宽度并添加适当的填充
            func_name_display = func_name
            func_name_width = self._get_display_width(func_name_display)
            func_name_padding = col_widths[0] - func_name_width
            
            pass_total_display = f"{stats['passed']}/{stats['total']}"
            pass_total_width = self._get_display_width(pass_total_display)
            pass_total_padding = col_widths[1] - pass_total_width
            
            # 通过率字段包含颜色代码，但显示宽度只计算实际文本
            pass_rate_display = f"{pass_rate:.2f}%"
            pass_rate_width = self._get_display_width(pass_rate_display)
            pass_rate_padding = col_widths[2] - pass_rate_width
            
            time_display = f"{stats['time']:.4f}"
            time_width = self._get_display_width(time_display)
            time_padding = col_widths[3] - time_width
            
            # 构建完整的行
            print(
                f"{func_name_display}{' ' * func_name_padding}" +
                f"{pass_total_display}{' ' * pass_total_padding}" +
                f"{status_color}{pass_rate_display}{' ' * pass_rate_padding}{Colors.ENDC}" +
                f"{time_display}{' ' * time_padding}"
            )
        
        print("="*total_width)

# 全局统计实例
stats = StatisticsCollector()
# 判断是否作为独立脚本运行
IS_RUNNING_AS_SCRIPT = False

# 比较值的函数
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
        for i, (r, t) in enumerate(zip(adnn_result, torch_result)):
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
        # 增加容差参数
        np.testing.assert_allclose(adnn_data, torch_data, rtol=rtol, atol=atol)
        return True
    except AssertionError:
        return False

# 生成测试数据的函数
def generate_test_data(case):
    """生成测试数据，处理不同格式的测试用例"""
    # 检查测试用例类型
    if 'shape' in case:
        # 根据shape生成随机数据
        shape = case['shape']
        # 对于标量输入([])，生成单个随机值并确保是NumPy数组
        if shape == []:
            return np.array(np.random.randn(), dtype=case.get('dtype', adnn.get_default_dtype()))
        else:
            return np.random.randn(*shape).astype(case.get('dtype', adnn.get_default_dtype()))
    elif 'values' in case:
        # 直接使用提供的值
        values = case['values']
        # 确保返回numpy数组格式
        return np.array(values).astype(case.get('dtype', adnn.get_default_dtype()))
    else:
        raise ValueError("测试用例必须包含'shape'或'values'键")

class TestActivationFunctions(unittest.TestCase):
    """测试激活函数"""
    
    def setUp(self):
        """每个测试方法执行前的设置"""
        # 设置随机种子以确保结果可复现
        np.random.seed(42)
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
        # 获取当前测试方法名
        self.current_test_name = self._testMethodName
        # 如果是独立脚本运行，则开始记录函数统计
        if IS_RUNNING_AS_SCRIPT:
            stats.start_function(self.current_test_name)
            print(f"\n{Colors.HEADER}开始测试: {self.current_test_name}{Colors.ENDC}")
                
    def tearDown(self):
        """每个测试方法执行后的清理"""
        # 如果是独立脚本运行，则结束函数统计
        if IS_RUNNING_AS_SCRIPT:
            stats.end_function()
            print(f"{Colors.OKBLUE}测试完成: {self.current_test_name}{Colors.ENDC}")
    
    def test_sigmoid(self):
        """测试sigmoid激活函数"""
        func_name = "sigmoid"
        # 测试不同的输入形状和值
        test_cases = [
            {"name": "标量输入", "shape": []},
            {"name": "一维张量", "shape": (10,)},
            {"name": "二维张量", "shape": (5, 6)},
            {"name": "三维张量", "shape": (3, 4, 5)},
            {"name": "大正值", "shape": (5,), "values": np.array([10.0, 20.0, 30.0, 40.0, 50.0])},
            {"name": "大负值", "shape": (5,), "values": np.array([-10.0, -20.0, -30.0, -40.0, -50.0])},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    # 使用generate_test_data函数生成测试数据
                    input_data = generate_test_data(case)
                    
                    # 1. 测试函数值
                    # adnn计算
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:  # cuda
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.sigmoid(adnn_input)
                    
                    # PyTorch计算
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:  # cuda
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.sigmoid(torch_input)
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    # 随机生成梯度输出，处理标量输入
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.float32(np.random.randn())
                    grad_output = grad_output.astype(adnn.get_default_dtype())
                    
                    # adnn反向传播
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:  # cuda
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    # PyTorch反向传播
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:  # cuda
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = True
                
                    # 判断测试是否通过
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    # 使用断言确保测试结果
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")
    
    def test_softmax(self):
        """测试softmax激活函数"""
        func_name = "softmax"
        # 测试不同的输入形状和维度
        test_cases = [
            {"name": "二维张量-维度0", "shape": (5, 6), "dim": 0},
            {"name": "二维张量-维度1", "shape": (5, 6), "dim": 1},
            {"name": "三维张量-维度0", "shape": (3, 4, 5), "dim": 0},
            {"name": "三维张量-维度1", "shape": (3, 4, 5), "dim": 1},
            {"name": "三维张量-维度2", "shape": (3, 4, 5), "dim": 2},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    # 使用generate_test_data函数生成测试数据
                    input_data = generate_test_data(case)
                    
                    # 1. 测试函数值
                    # adnn计算
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:  # cuda
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.softmax(adnn_input, dim=case["dim"])
                    
                    # PyTorch计算
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:  # cuda
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.softmax(torch_input, dim=case["dim"])
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    # 随机生成梯度输出
                    grad_output = np.random.randn(*input_data.shape).astype(adnn.get_default_dtype())
                    
                    # adnn反向传播
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:  # cuda
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    # PyTorch反向传播
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:  # cuda
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = True
                
                    # 判断测试是否通过
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    # 使用断言确保测试结果
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")
    
    def test_relu(self):
        """测试relu激活函数"""
        func_name = "relu"
        # 测试不同的输入形状和值
        test_cases = [
            {"name": "标量输入", "shape": []},
            {"name": "一维张量", "shape": (10,)},
            {"name": "二维张量", "shape": (5, 6)},
            {"name": "三维张量", "shape": (3, 4, 5)},
            {"name": "边界值", "shape": (5,), "values": np.array([-10.0, -5.0, 0.0, 5.0, 10.0])},
            {"name": "负值输入", "shape": (3, 3), "values": -np.random.rand(3, 3)},
            {"name": "正值输入", "shape": (3, 3), "values": np.random.rand(3, 3)},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    # 使用generate_test_data函数生成测试数据
                    input_data = generate_test_data(case)
                    
                    # 1. 测试函数值
                    # adnn计算
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:  # cuda
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.relu(adnn_input)
                    
                    # PyTorch计算
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:  # cuda
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch.relu(torch_input)
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    # 随机生成梯度输出，处理标量输入
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.random.randn()
                    # 将grad_output转换为numpy数组后再调用astype
                    grad_output = np.array(grad_output).astype(adnn.get_default_dtype())
                    
                    # adnn反向传播
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:  # cuda
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    # PyTorch反向传播
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:  # cuda
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = True
                
                    # 判断测试是否通过
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    # 使用断言确保测试结果
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_leaky_relu(self):
        """测试leaky_relu激活函数"""
        func_name = "leaky_relu"
        # 测试不同的输入形状和负斜率
        test_cases = [
            {"name": "默认负斜率(0.01)", "shape": (5, 6)},
            {"name": "负斜率0.1", "shape": (5, 6), "alpha": 0.1},
            {"name": "负斜率0.3", "shape": (5, 6), "alpha": 0.3},
            {"name": "一维张量", "shape": (10,)},
            {"name": "三维张量", "shape": (3, 4, 5)},
            {"name": "边界值", "shape": (5,), "values": np.array([-10.0, -5.0, 0.0, 5.0, 10.0])},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    # 使用generate_test_data函数生成测试数据
                    input_data = generate_test_data(case)
                    alpha = case.get("alpha", 0.01)
                    
                    # 1. 测试函数值
                    # adnn计算
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:  # cuda
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.leaky_relu(adnn_input, alpha=alpha)
                    
                    # PyTorch计算
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:  # cuda
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.leaky_relu(torch_input, negative_slope=alpha)
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    # 随机生成梯度输出
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.float32(np.random.randn())
                    grad_output = grad_output.astype(adnn.get_default_dtype())
                    
                    # adnn反向传播
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:  # cuda
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    # PyTorch反向传播
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:  # cuda
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = True
                
                    # 判断测试是否通过
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    # 使用断言确保测试结果
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_prelu(self):
        """测试prelu激活函数"""
        func_name = "prelu"
        # 测试不同的输入形状
        test_cases = [
            {"name": "一维张量", "shape": (10,)},
            {"name": "二维张量", "shape": (5, 6)},
            {"name": "三维张量", "shape": (3, 4, 5)},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    # 使用generate_test_data函数生成测试数据
                    input_data = generate_test_data(case)
                    # 随机生成参数并转换为TN张量
                    alpha_value = np.random.rand() * 0.5  # 生成0-0.5之间的随机值            
                    if device == "cpu":
                        alpha_tensor = adnn.tensor([alpha_value], requires_grad=True)
                    else:  # cuda
                        alpha_tensor = adnn.tensor([alpha_value], requires_grad=True, device=device)
                    
                    # 1. 测试函数值
                    # adnn计算
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:  # cuda
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.prelu(adnn_input, alpha=alpha_tensor)
                    
                    # PyTorch计算
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                            torch_alpha = torch.tensor([alpha_value], requires_grad=True)
                        else:  # cuda
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                            torch_alpha = torch.tensor([alpha_value], requires_grad=True, device=device)
                        torch_output = torch_F.prelu(torch_input, torch_alpha)
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    # 随机生成梯度输出
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.float32(np.random.randn())
                    grad_output = grad_output.astype(adnn.get_default_dtype())
                    
                    # adnn反向传播
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:  # cuda
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad_x = adnn_input.grad
                    adnn_grad_alpha = alpha_tensor.grad
                    
                    # PyTorch反向传播
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:  # cuda
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad_x = torch_input.grad
                        torch_grad_alpha = torch_alpha.grad
                        grad_x_match = compare_values(adnn_grad_x, torch_grad_x)
                        grad_alpha_match = compare_values(adnn_grad_alpha, torch_grad_alpha)
                    else:
                        grad_x_match = True
                        grad_alpha_match = True
                    
                    # 额外: 梯度dtype应与输入一致（不应被错误提升为float64）
                    dtype_ok = adnn_grad_x.dtype == adnn_input.dtype and adnn_grad_alpha.dtype == alpha_tensor.dtype
                
                    # 判断测试是否通过
                    passed = value_match and grad_x_match and grad_alpha_match and dtype_ok
                    details = (f"函数值匹配: {value_match}, "
                               f"x梯度匹配: {grad_x_match}, "
                               f"alpha梯度匹配: {grad_alpha_match}, "
                               f"dtype一致: {dtype_ok}")
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  x梯度匹配: {'通过' if grad_x_match else '失败'}")
                            print(f"  alpha梯度匹配: {'通过' if grad_alpha_match else '失败'}")
                            print(f"  dtype一致: {'是' if dtype_ok else '否'}")
                    
                    # 使用断言确保测试结果
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_rrelu(self):
        """测试rrelu激活函数"""
        func_name = "rrelu"
        # 测试不同的输入形状和参数
        test_cases = [
            {"name": "默认参数-training", "shape": (5, 6)},
            {"name": "自定义参数-低方差", "shape": (5, 6), "lower": 0.01, "upper": 0.03},
            {"name": "自定义参数-高方差", "shape": (5, 6), "lower": 0.1, "upper": 0.3},
            {"name": "一维张量", "shape": (10,)},
            {"name": "三维张量", "shape": (3, 4, 5)},
            # training=False确定性模式: alpha固定为(lower+upper)/2, 可精确对齐PyTorch梯度
            {"name": "training_false-二维", "shape": (5, 6), "training": False},
            {"name": "training_false-三维", "shape": (3, 4, 5), "training": False},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    # 使用generate_test_data函数生成测试数据
                    input_data = generate_test_data(case)
                    lower = case.get("lower", 1./8.)
                    upper = case.get("upper", 1./3.)
                    training = case.get("training", True)
                    
                    # 1. 测试函数值
                    # adnn计算
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:  # cuda
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.rrelu(adnn_input, lower=lower, upper=upper, training=training)
                    
                    # PyTorch计算
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:  # cuda
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.rrelu(torch_input, lower=lower, upper=upper, training=training)
                        if not training:
                            # training=False时alpha固定为(lower+upper)/2, 可精确比较
                            value_match = compare_values(adnn_output, torch_output)
                        else:
                            # training=True时有随机性, 只验证存在性
                            value_match = True
                    else:
                        value_match = True
                    
                    # 2. 测试梯度 (同样考虑随机性)
                    # 随机生成梯度输出
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.float32(np.random.randn())
                    grad_output = grad_output.astype(adnn.get_default_dtype())
                    
                    # adnn反向传播
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:  # cuda
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:  # cuda
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        if training:
                            # 随机模式下只验证梯度存在性和dtype一致
                            grad_match = adnn_grad is not None
                        else:
                            # training=False确定性模式: 精确对齐PyTorch梯度
                            grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = adnn_grad is not None
                    
                    # 梯度dtype应与输入一致
                    dtype_ok = adnn_grad.dtype == adnn_input.dtype
                
                    # 判断测试是否通过
                    passed = value_match and grad_match and dtype_ok
                    details = f"输出值匹配: {value_match}, 梯度匹配: {grad_match}, dtype一致: {dtype_ok}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  输出值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                            print(f"  dtype一致: {'是' if dtype_ok else '否'}")
                    
                    # 使用断言确保测试结果
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_gelu(self):
        """测试gelu激活函数"""
        func_name = "gelu"
        # 测试不同的输入形状和值
        test_cases = [
            {"name": "一维张量", "shape": (10,)},
            {"name": "二维张量", "shape": (5, 6)},
            {"name": "三维张量", "shape": (3, 4, 5)},
            {"name": "边界值", "shape": (5,), "values": np.array([-10.0, -5.0, 0.0, 5.0, 10.0])},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    # 使用generate_test_data函数生成测试数据
                    input_data = generate_test_data(case)
                    
                    # 1. 测试函数值
                    # adnn计算
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:  # cuda
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.gelu(adnn_input)
                    
                    # PyTorch计算
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:  # cuda
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.gelu(torch_input)
                        # 修改这里，传入更低的精度要求
                        value_match = compare_values(adnn_output, torch_output, atol=1e-3, rtol=1e-3)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    # 随机生成梯度输出
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.float32(np.random.randn())
                    grad_output = grad_output.astype(adnn.get_default_dtype())
                    
                    # adnn反向传播
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:  # cuda
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    # PyTorch反向传播
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:  # cuda
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        # 在test_gelu函数中，将梯度比较的精度进一步降低
                        grad_match = compare_values(adnn_grad, torch_grad, atol=1e-2, rtol=1e-2)
                    else:
                        grad_match = True
                
                    # 判断测试是否通过
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    # 使用断言确保测试结果
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_gelu_approximate_and_module(self):
        """GELU 模块应公开 approximate，并对齐两种前向和梯度。"""
        input_data = np.array([-5.0, -1.0, -0.1, 0.0, 0.2, 2.0, 6.0], dtype=np.float32)
        upstream = np.linspace(-0.7, 1.2, input_data.size).astype(np.float32)

        for approximate in ("none", "tanh"):
            case_name = f"GELU模块 - approximate={approximate}"
            start_time = time.time()
            try:
                adnn_input = adnn.tensor(input_data, requires_grad=True)
                torch_input = torch.tensor(input_data, requires_grad=True)
                adnn_module = adnn.nn.GELU(approximate=approximate)
                torch_module = torch.nn.GELU(approximate=approximate)

                adnn_output = adnn_module(adnn_input)
                torch_output = torch_module(torch_input)
                adnn_output.backward(adnn.tensor(upstream))
                torch_output.backward(torch.tensor(upstream))

                structure_match = adnn_module.approximate == approximate
                value_match = compare_values(
                    adnn_output, torch_output, atol=1e-5, rtol=1e-5
                )
                grad_match = compare_values(
                    adnn_input.grad, torch_input.grad, atol=1e-5, rtol=1e-5
                )
                passed = structure_match and value_match and grad_match
                stats.add_result(case_name, passed)
                if IS_RUNNING_AS_SCRIPT:
                    print(
                        f"测试用例: {case_name} - "
                        f"{Colors.OKGREEN if passed else Colors.FAIL}"
                        f"{'通过' if passed else '失败'}{Colors.ENDC} "
                        f"({time.time() - start_time:.4f}秒)"
                    )
                self.assertTrue(
                    passed,
                    f"{case_name}: 结构={structure_match}, 输出={value_match}, 梯度={grad_match}",
                )
            except Exception as exc:
                stats.add_result(f"{case_name}异常", False, str(exc))
                if IS_RUNNING_AS_SCRIPT:
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC}: {exc}")
                raise

    def test_log_softmax(self):
        """测试log_softmax激活函数"""
        func_name = "log_softmax"
        # 测试不同的输入形状和维度
        test_cases = [
            {"name": "二维张量-维度0", "shape": (5, 6), "dim": 0},
            {"name": "二维张量-维度1", "shape": (5, 6), "dim": 1},
            {"name": "三维张量-维度0", "shape": (3, 4, 5), "dim": 0},
            {"name": "三维张量-维度1", "shape": (3, 4, 5), "dim": 1},
            {"name": "三维张量-维度2", "shape": (3, 4, 5), "dim": 2},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    # 使用generate_test_data函数生成测试数据
                    input_data = generate_test_data(case)
                    
                    # 1. 测试函数值
                    # adnn计算
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:  # cuda
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.log_softmax(adnn_input, dim=case["dim"])
                    
                    # PyTorch计算
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:  # cuda
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.log_softmax(torch_input, dim=case["dim"])
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    # 随机生成梯度输出
                    grad_output = np.random.randn(*input_data.shape).astype(adnn.get_default_dtype())
                    
                    # adnn反向传播
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:  # cuda
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    # PyTorch反向传播
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:  # cuda
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = True
                
                    # 判断测试是否通过
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    # 使用断言确保测试结果
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_softplus(self):
        """测试softplus激活函数"""
        func_name = "softplus"
        # 测试不同的输入形状和值
        test_cases = [
            {"name": "标量输入", "shape": []},
            {"name": "一维张量", "shape": (10,)},
            {"name": "二维张量", "shape": (5, 6)},
            {"name": "三维张量", "shape": (3, 4, 5)},
            {"name": "边界值", "shape": (5,), "values": np.array([-10.0, -5.0, 0.0, 5.0, 10.0])},
            {"name": "大负值", "shape": (3, 3), "values": -100 * np.ones((3, 3))},
            {"name": "大正值", "shape": (3, 3), "values": 100 * np.ones((3, 3))},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    # 使用generate_test_data函数生成测试数据
                    input_data = generate_test_data(case)
                    
                    # 1. 测试函数值
                    # adnn计算
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:  # cuda
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.softplus(adnn_input)
                        
                    # PyTorch计算
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:  # cuda
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.softplus(torch_input)
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    # 随机生成梯度输出
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.float32(np.random.randn())
                    grad_output = grad_output.astype(adnn.get_default_dtype())
                    
                    # adnn反向传播
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:  # cuda
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    # PyTorch反向传播
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:  # cuda
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = True
                
                    # 判断测试是否通过
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    # 使用断言确保测试结果
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_tanh(self):
        """测试tanh激活函数"""
        func_name = "tanh"
        # 测试不同的输入形状和值
        test_cases = [
            {"name": "标量输入", "shape": []},
            {"name": "一维张量", "shape": (10,)},
            {"name": "二维张量", "shape": (5, 6)},
            {"name": "三维张量", "shape": (3, 4, 5)},
            {"name": "边界值", "shape": (5,), "values": np.array([-10.0, -5.0, 0.0, 5.0, 10.0])},
            {"name": "大正值", "shape": (3, 3), "values": 50 * np.ones((3, 3))},
            {"name": "大负值", "shape": (3, 3), "values": -50 * np.ones((3, 3))},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    # 使用generate_test_data函数生成测试数据
                    input_data = generate_test_data(case)
                    
                    # 1. 测试函数值
                    # adnn计算
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:  # cuda
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.tanh(adnn_input)
                    
                    # PyTorch计算
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:  # cuda
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.tanh(torch_input)
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    # 随机生成梯度输出
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.float32(np.random.randn())
                    grad_output = grad_output.astype(adnn.get_default_dtype())
                    
                    # adnn反向传播
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:  # cuda
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    # PyTorch反向传播
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:  # cuda
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = True
                
                    # 判断测试是否通过
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    # 使用断言确保测试结果
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_silu(self):
        """测试silu激活函数"""
        func_name = "silu"
        # 测试不同的输入形状和值
        test_cases = [
            {"name": "标量输入", "shape": []},
            {"name": "一维张量", "shape": (10,)},
            {"name": "二维张量", "shape": (5, 6)},
            {"name": "三维张量", "shape": (3, 4, 5)},
            {"name": "边界值", "shape": (5,), "values": np.array([-10.0, -5.0, 0.0, 5.0, 10.0])},
            {"name": "大正值", "shape": (3, 3), "values": 50 * np.ones((3, 3))},
            {"name": "大负值", "shape": (3, 3), "values": -50 * np.ones((3, 3))},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    # 使用generate_test_data函数生成测试数据
                    input_data = generate_test_data(case)
                    
                    # 1. 测试函数值
                    # adnn计算
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:  # cuda
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.silu(adnn_input)
                    
                    # PyTorch计算
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:  # cuda
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.silu(torch_input)
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    # 随机生成梯度输出
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.float32(np.random.randn())
                    grad_output = grad_output.astype(adnn.get_default_dtype())
                    
                    # adnn反向传播
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:  # cuda
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    # PyTorch反向传播
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:  # cuda
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = True
                
                    # 判断测试是否通过
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    # 使用断言确保测试结果
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_elu(self):
        """测试ELU激活函数"""
        func_name = "elu"
        test_cases = [
            {"name": "默认alpha(1.0)", "shape": (5, 6)},
            {"name": "alpha=0.5", "shape": (5, 6), "alpha": 0.5},
            {"name": "alpha=2.0", "shape": (5, 6), "alpha": 2.0},
            {"name": "一维张量", "shape": (10,)},
            {"name": "三维张量", "shape": (3, 4, 5)},
            {"name": "边界值", "shape": (5,), "values": np.array([-10.0, -5.0, 0.0, 5.0, 10.0])},
        ]
        
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    input_data = generate_test_data(case)
                    alpha = case.get("alpha", 1.0)
                    
                    # 1. 测试函数值
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.elu(adnn_input, alpha=alpha)
                    
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.elu(torch_input, alpha=alpha)
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.float32(np.random.randn())
                    grad_output = grad_output.astype(adnn.get_default_dtype())
                    
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = True
                
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_celu(self):
        """测试CELU激活函数"""
        func_name = "celu"
        test_cases = [
            {"name": "默认alpha(1.0)", "shape": (5, 6)},
            {"name": "alpha=0.5", "shape": (5, 6), "alpha": 0.5},
            {"name": "alpha=2.0", "shape": (5, 6), "alpha": 2.0},
            {"name": "一维张量", "shape": (10,)},
            {"name": "三维张量", "shape": (3, 4, 5)},
            {"name": "边界值", "shape": (5,), "values": np.array([-10.0, -5.0, 0.0, 5.0, 10.0])},
        ]
        
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    input_data = generate_test_data(case)
                    alpha = case.get("alpha", 1.0)
                    
                    # 1. 测试函数值
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.celu(adnn_input, alpha=alpha)
                    
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.celu(torch_input, alpha=alpha)
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.float32(np.random.randn())
                    grad_output = grad_output.astype(adnn.get_default_dtype())
                    
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = True
                
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_selu(self):
        """测试SELU激活函数(固定参数, self-normalizing)"""
        func_name = "selu"
        test_cases = [
            {"name": "一维张量", "shape": (10,)},
            {"name": "二维张量", "shape": (5, 6)},
            {"name": "三维张量", "shape": (3, 4, 5)},
            {"name": "边界值", "shape": (5,), "values": np.array([-10.0, -5.0, 0.0, 5.0, 10.0])},
        ]
        
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
            
        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()
                
                try:
                    input_data = generate_test_data(case)
                    
                    # 1. 测试函数值
                    if device == "cpu":
                        adnn_input = adnn.tensor(input_data, requires_grad=True)
                    else:
                        adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = F.selu(adnn_input)
                    
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_input = torch.tensor(input_data, requires_grad=True)
                        else:
                            torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_F.selu(torch_input)
                        value_match = compare_values(adnn_output, torch_output)
                    else:
                        value_match = True
                    
                    # 2. 测试梯度
                    if isinstance(input_data, np.ndarray) and input_data.ndim > 0:
                        grad_output = np.random.randn(*input_data.shape)
                    else:
                        grad_output = np.float32(np.random.randn())
                    grad_output = grad_output.astype(adnn.get_default_dtype())
                    
                    if device == "cpu":
                        adnn_output.backward(adnn.tensor(grad_output))
                    else:
                        adnn_output.backward(adnn.tensor(grad_output, device=device))
                    adnn_grad = adnn_input.grad
                    
                    if TORCH_AVAILABLE:
                        if device == "cpu":
                            torch_output.backward(torch.tensor(grad_output))
                        else:
                            torch_output.backward(torch.tensor(grad_output, device=device))
                        torch_grad = torch_input.grad
                        grad_match = compare_values(adnn_grad, torch_grad)
                    else:
                        grad_match = True
                
                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)
                    
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")
                    
                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_swiglu(self):
        """测试SwiGLU门控激活模块（手写torch参考实现对比）"""
        func_name = "swiglu"

        # torch 没有内置 SwiGLU，定义等价参考实现：
        #   gate_proj + up_proj 合并成一个 Linear(hidden*2)，按 hidden 切片
        #   silu(gate) * up
        if TORCH_AVAILABLE:
            import torch.nn as tnn

            class _TorchSwiGLU(tnn.Module):
                def __init__(self, in_features, hidden_features, bias=True):
                    super().__init__()
                    self.fc = tnn.Linear(in_features, hidden_features * 2, bias=bias)
                    self.hidden_features = hidden_features

                def forward(self, x):
                    x = self.fc(x)
                    gate = x[..., : self.hidden_features]
                    up = x[..., self.hidden_features :]
                    return tnn.functional.silu(gate) * up

        test_cases = [
            {"name": "默认hidden-bias=True", "shape": (4, 10), "hidden": 16, "bias": True},
            {"name": "bias=False", "shape": (4, 10), "hidden": 16, "bias": False},
            {"name": "hidden=None(默认=in)", "shape": (2, 10), "hidden": None, "bias": True},
            {"name": "三维输入", "shape": (2, 5, 10), "hidden": 16, "bias": True},
        ]

        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")

        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()

                try:
                    input_data = generate_test_data(case).astype(np.float32)
                    hidden = case["hidden"]
                    bias = case["bias"]

                    # adnn
                    adnn_swiglu = SwiGLU(
                        in_features=input_data.shape[-1],
                        hidden_features=hidden,
                        bias=bias,
                    )
                    if device != "cpu":
                        adnn_swiglu = adnn_swiglu.to(device)
                    adnn_input = adnn.tensor(input_data, requires_grad=True, device=device)
                    adnn_output = adnn_swiglu(adnn_input)

                    value_match = True
                    grad_match = True

                    if TORCH_AVAILABLE:
                        torch_swiglu = _TorchSwiGLU(
                            in_features=input_data.shape[-1],
                            hidden_features=(
                                hidden if hidden is not None else input_data.shape[-1]
                            ),
                            bias=bias,
                        )
                        # 复制权重，确保参数完全一致
                        # 注意：CUDA张量的data是CuPy数组，不允许np.array隐式转换，
                        # 须先.cpu()搬到主机内存再取NumPy数组
                        torch_swiglu.fc.weight = torch.nn.Parameter(torch.tensor(
                            adnn_swiglu.fc.weight.cpu().detach().numpy()
                        ))
                        if bias:
                            torch_swiglu.fc.bias = torch.nn.Parameter(torch.tensor(
                                adnn_swiglu.fc.bias.cpu().detach().numpy()
                            ))
                        if device != "cpu":
                            torch_swiglu = torch_swiglu.to(device)

                        torch_input = torch.tensor(input_data, requires_grad=True, device=device)
                        torch_output = torch_swiglu(torch_input)

                        value_match = compare_values(adnn_output, torch_output)

                        # 反向传播：用全1梯度
                        grad_np = np.ones_like(input_data)
                        grad_np = grad_np.astype(adnn.get_default_dtype())

                        adnn_output.backward(adnn.ones_like(adnn_output))
                        torch_output.backward(torch.ones_like(torch_output))

                        # 比较输入梯度
                        grad_close_input = compare_values(adnn_input.grad, torch_input.grad)

                        # 比较 fc.weight / fc.bias 梯度（当 bias=True）
                        grad_close_weight = compare_values(
                            adnn_swiglu.fc.weight.grad, torch_swiglu.fc.weight.grad
                        )
                        grad_close_bias = True
                        if bias and adnn_swiglu.fc.bias is not None:
                            grad_close_bias = compare_values(
                                adnn_swiglu.fc.bias.grad, torch_swiglu.fc.bias.grad
                            )

                        grad_match = (
                            grad_close_input and grad_close_weight and grad_close_bias
                        )

                    passed = value_match and grad_match
                    details = f"函数值匹配: {value_match}, 梯度匹配: {grad_match}"
                    stats.add_result(case_name, passed, details)

                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  函数值匹配: {'通过' if value_match else '失败'}")
                            print(f"  梯度匹配: {'通过' if grad_match else '失败'}")

                    self.assertTrue(passed, f"{case_name} 测试失败: {details}")

                except Exception as e:
                    time_taken = time.time() - start_time
                    stats.add_result(case_name, False, f"执行出错: {str(e)}")
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

    def test_prelu_alpha_grad(self):
        """测试prelu对alpha的梯度：归约维度与形状须与torch一致"""
        func_name = "prelu-alpha-grad"
        # alpha 取 (1,) 与 (末维,)：前向按 numpy 广播把 alpha 对齐到尾部维度，
        # 二维输入下这两种形状与 torch 的通道语义一致
        test_cases = [
            {"name": "alpha(1,) x(3,4)", "shape": (3, 4), "num_parameters": 1},
            {"name": "alpha(4,) x(3,4)", "shape": (3, 4), "num_parameters": 4},
        ]

        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")

        for device in devices:
            for case in test_cases:
                case_name = f"{func_name}: {case['name']} - {device}"
                start_time = time.time()

                try:
                    np.random.seed(0)
                    input_data = np.random.randn(*case["shape"]).astype(np.float64)
                    alpha_data = np.full((case["num_parameters"],), 0.25)

                    adnn_input = adnn.tensor(input_data, requires_grad=True,
                                             dtype=adnn.float64, device=device)
                    adnn_alpha = adnn.tensor(alpha_data, requires_grad=True,
                                             dtype=adnn.float64, device=device)
                    adnn_output = F.prelu(adnn_input, adnn_alpha)
                    adnn_grad_x, adnn_grad_alpha = adnn.autograd.grad(
                        adnn_output.sum(), [adnn_input, adnn_alpha])

                    value_match = True
                    grad_match = True
                    if TORCH_AVAILABLE:
                        torch_input = torch.tensor(input_data, dtype=torch.float64,
                                                   requires_grad=True, device=device)
                        torch_alpha = torch.tensor(alpha_data, dtype=torch.float64,
                                                   requires_grad=True, device=device)
                        torch_output = torch_F.prelu(torch_input, torch_alpha)
                        torch_grad_x, torch_grad_alpha = torch.autograd.grad(
                            torch_output.sum(), [torch_input, torch_alpha])

                        value_match = compare_values(adnn_output, torch_output, atol=1e-12, rtol=1e-12)
                        # 形状必须与 torch 完全一致（历史实现会归约成标量）
                        grad_match = (
                            tuple(adnn_grad_alpha.shape) == tuple(torch_grad_alpha.shape)
                            and compare_values(adnn_grad_x, torch_grad_x, atol=1e-12, rtol=1e-12)
                            and compare_values(adnn_grad_alpha, torch_grad_alpha, atol=1e-12, rtol=1e-12)
                        )

                    passed = value_match and grad_match
                    stats.add_result(case_name, passed)

                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time.time() - start_time:.4f}秒)")

                    self.assertTrue(passed, f"{case_name} 测试失败: alpha梯度形状或数值与torch不一致")

                except Exception as e:
                    stats.add_result(case_name, False, [str(e)])
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    self.fail(f"{case_name} 执行出错: {str(e)}")

# 如果作为独立脚本运行
if __name__ == "__main__":
    IS_RUNNING_AS_SCRIPT = True

    # adnn.set_default_dtype(adnn.float64)
    # torch.set_default_dtype(torch.float64)

    clear_screen()
    print(f"{Colors.BOLD}{Colors.HEADER}===== 开始测试激活函数 ====={Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}{Colors.ENDC}")
    print(f"{Colors.OKBLUE}PyTorch 可用: {TORCH_AVAILABLE}{Colors.ENDC}")
    print()
    
    # 创建测试套件
    suite = unittest.TestLoader().loadTestsFromTestCase(TestActivationFunctions)
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=0)  # 0表示不输出详细信息
    result = runner.run(suite)
    
    # 打印统计摘要
    stats.print_summary()
    
    # 设置退出码
    sys.exit(0 if result.wasSuccessful() else 1)
