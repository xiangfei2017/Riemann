import unittest
import warnings
from functools import wraps
import numpy as np
import time
import sys, os


# 导入adnn模块
try:
    import adnn
    # 从rm.cuda获取cupy引用和CUDA可用性
    CUDA_AVAILABLE = adnn.cuda.CUPY_AVAILABLE
    cp = adnn.cuda.cp
except ImportError as e:
    print(f"无法导入adnn模块: {e}")
    print("请确保项目路径设置正确")
    sys.exit(1)

# 尝试导入PyTorch进行比较
try:
    import torch
    TORCH_AVAILABLE = True

    # 在模块级别进行PyTorch预热，避免在测试计时中包含初始化开销
    print("预热PyTorch系统...")
    warmup_start = time.time()
    
    # 执行简单的PyTorch操作以触发初始化
    warmup_input = torch.tensor([[0.0]], requires_grad=True)
    warmup_output = warmup_input.sum()
    warmup_output.backward()
    
    # 清理资源
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    print(f"PyTorch预热完成，耗时: {time.time() - warmup_start:.4f}秒")
    
except ImportError:
    print("警告: 无法导入PyTorch，将只测试adnn的embedding函数")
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
        headers = ['用例名', '通过/总数', '通过率', '耗时(秒)']
        
        # 计算各列标题的显示宽度
        header_widths = [self._get_display_width(h) for h in headers]
        
        # 计算数据行中各列的最大显示宽度
        max_func_name_width = header_widths[0]
        for func_name in self.function_stats.keys():
            max_func_name_width = max(max_func_name_width, self._get_display_width(func_name))
        
        # 为各列设置最终宽度，标题宽度和内容宽度的最大值，并留出适当间距
        col_widths = [
            max(max_func_name_width, header_widths[0]) + 2,  # 用例名列
            header_widths[1] + 4,  # 通过/总数列
            header_widths[2] + 4,  # 通过率列
            header_widths[3] + 4   # 耗时列
        ]
        
        total_width = sum(col_widths)
        
        print("\n" + "="*total_width)
        print(f"{Colors.BOLD}测试统计摘要{Colors.ENDC}")
        print("="*total_width)
        print(f"总测试用例数: {self.total_cases}")
        print(f"通过测试用例数: {Colors.OKGREEN if self.passed_cases == self.total_cases else Colors.FAIL}{self.passed_cases}{Colors.ENDC}")
        print(f"测试通过率: {Colors.OKGREEN if self.passed_cases == self.total_cases else Colors.FAIL}{self.passed_cases/self.total_cases*100:.2f}%{Colors.ENDC}")
        print(f"总耗时: {self.total_time:.4f} 秒")
        print("\n各用例测试详情:")
        print("-"*total_width)
        
        # 打印表头 - 精确计算每个标题的填充
        header_line = ""
        for i, header in enumerate(headers):
            header_width = self._get_display_width(header)
            padding = col_widths[i] - header_width
            header_line += header + " " * padding
        print(header_line)
        print("-"*total_width)
        
        # 打印数据行 - 精确计算每个值的填充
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
            pass_rate_display = f"{pass_rate:.2f}"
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


def _record_script_result(func):
    """让直接断言的测试也接入独立脚本的统计和状态输出。"""
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if not IS_RUNNING_AS_SCRIPT:
            return func(self, *args, **kwargs)
        start_time = time.time()
        try:
            result = func(self, *args, **kwargs)
        except Exception as exc:
            stats.add_result(func.__name__, False, [str(exc)])
            elapsed = time.time() - start_time
            print(f"测试用例: {func.__name__} - {Colors.FAIL}失败{Colors.ENDC} ({elapsed:.4f}秒) - {exc}")
            raise
        stats.add_result(func.__name__, True)
        elapsed = time.time() - start_time
        print(f"测试用例: {func.__name__} - {Colors.OKGREEN}通过{Colors.ENDC} ({elapsed:.4f}秒)")
        return result
    return wrapper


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

# 测试embedding类
class TestEmbedding(unittest.TestCase):
    def setUp(self):
        # 设置随机种子以确保结果可重复
        np.random.seed(42)
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch.set_default_dtype(torch.float32)
        # 获取当前测试方法名
        self.current_test_name = self._testMethodName
        # 如果是独立脚本运行，则开始记录函数统计
        if IS_RUNNING_AS_SCRIPT:
            stats.start_function(self.current_test_name)
            print(f"\n{Colors.HEADER}开始测试: {self.current_test_name}{Colors.ENDC}")
                
    def tearDown(self):
        # 如果是独立脚本运行，则结束函数统计
        if IS_RUNNING_AS_SCRIPT:
            stats.end_function()
            print(f"{Colors.OKBLUE}测试完成: {self.current_test_name}{Colors.ENDC}")
    
    def test_basic_embedding(self):
        """测试基本embedding功能"""
        test_cases = [
            {"name": "基本嵌入功能", "input_shape": (4,), "weight_shape": (10, 3)},
            {"name": "多维输入形状", "input_shape": (3, 3), "weight_shape": (10, 3)},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
        
        for device in devices:
            for case in test_cases:
                case_name = f"embedding - {case['name']} - {device}"
                start_time = time.time()
                try:
                    # 创建测试数据
                    weight_data = np.random.randn(*case["weight_shape"])
                    input_data = np.random.randint(0, case["weight_shape"][0], size=case["input_shape"])
                    
                    # 根据设备创建张量
                    if device == "cpu":
                        adnn_weight = adnn.tensor(weight_data, requires_grad=True)
                        adnn_input = adnn.tensor(input_data, dtype='int32')
                        if TORCH_AVAILABLE:
                            torch_weight = torch.tensor(weight_data, requires_grad=True)
                            torch_input = torch.tensor(input_data, dtype=torch.long)
                        else:
                            torch_weight = None
                            torch_input = None
                    else:  # cuda
                        adnn_weight = adnn.tensor(weight_data, requires_grad=True, device=device)
                        adnn_input = adnn.tensor(input_data, dtype='int32', device=device)
                        if TORCH_AVAILABLE:
                            torch_weight = torch.tensor(weight_data, requires_grad=True, device=device)
                            torch_input = torch.tensor(input_data, dtype=torch.long, device=device)
                        else:
                            torch_weight = None
                            torch_input = None
                    
                    # 前向传播测试
                    adnn_output = adnn.nn.functional.embedding(adnn_input, adnn_weight)
                    torch_output = None
                    if TORCH_AVAILABLE:
                        torch_output = torch.nn.functional.embedding(torch_input, torch_weight)
                    
                    # 比较前向传播结果
                    forward_passed = compare_values(adnn_output, torch_output)
                    
                    # 反向传播测试
                    backward_passed = True
                    if TORCH_AVAILABLE:
                        # 计算损失
                        adnn_loss = adnn_output.sum()
                        torch_loss = torch_output.sum()
                        
                        # 反向传播
                        adnn_loss.backward()
                        torch_loss.backward()
                        
                        # 比较梯度
                        backward_passed = compare_values(adnn_weight.grad, torch_weight.grad)
                    
                    passed = forward_passed and backward_passed
                    
                    time_taken = time.time() - start_time
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, passed)
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  前向传播比较: {'通过' if forward_passed else '失败'}")
                            print(f"  反向传播比较: {'通过' if backward_passed else '失败'}")
                    
                    # 断言确保测试通过
                    self.assertTrue(passed, f"embedding测试失败: {case_name}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, False, [str(e)])
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    raise
    
    def test_padding_idx(self):
        """测试padding_idx参数"""
        test_cases = [
            {"name": "padding_idx=0的处理", "padding_idx": 0},
            {"name": "padding_idx为负数的情况", "padding_idx": -1},
            {"name": "padding_idx=-1与scale_grad_by_freq结合", "padding_idx": -1, "scale_grad_by_freq": True},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
        
        for device in devices:
            for case in test_cases:
                case_name = f"embedding - {case['name']} - {device}"
                start_time = time.time()
                try:
                    # 创建测试数据
                    weight_shape = (10, 3)
                    weight_data = np.random.randn(*weight_shape)
                    input_data = np.array([0, 2, 0, 4]) if case["padding_idx"] == 0 else np.array([0, 2, 8, 9])
                    
                    # 根据设备创建张量
                    if device == "cpu":
                        adnn_weight = adnn.tensor(weight_data, requires_grad=True)
                        adnn_input = adnn.tensor(input_data, dtype='int32')
                        if TORCH_AVAILABLE:
                            torch_weight = torch.tensor(weight_data, requires_grad=True)
                            torch_input = torch.tensor(input_data, dtype=torch.long)
                        else:
                            torch_weight = None
                            torch_input = None
                    else:  # cuda
                        adnn_weight = adnn.tensor(weight_data, requires_grad=True, device=device)
                        adnn_input = adnn.tensor(input_data, dtype='int32', device=device)
                        if TORCH_AVAILABLE:
                            torch_weight = torch.tensor(weight_data, requires_grad=True, device=device)
                            torch_input = torch.tensor(input_data, dtype=torch.long, device=device)
                        else:
                            torch_weight = None
                            torch_input = None
                    
                    # 前向传播测试
                    scale_grad_by_freq = case.get("scale_grad_by_freq", False)
                    adnn_output = adnn.nn.functional.embedding(adnn_input, adnn_weight, padding_idx=case["padding_idx"], scale_grad_by_freq=scale_grad_by_freq)
                    torch_output = None
                    if TORCH_AVAILABLE:
                        torch_output = torch.nn.functional.embedding(torch_input, torch_weight, padding_idx=case["padding_idx"], scale_grad_by_freq=scale_grad_by_freq)
                    
                    # 比较前向传播结果
                    forward_passed = compare_values(adnn_output, torch_output)
                    
                    # 反向传播测试
                    backward_passed = True
                    if TORCH_AVAILABLE:
                        # 计算损失
                        adnn_loss = adnn_output.sum()
                        torch_loss = torch_output.sum()
                        
                        # 反向传播
                        adnn_loss.backward()
                        torch_loss.backward()
                        
                        # 比较梯度
                        backward_passed = compare_values(adnn_weight.grad, torch_weight.grad)
                    
                    # 检查padding_idx的梯度是否为0
                    padding_idx_grad_passed = True
                    actual_padding_idx = case["padding_idx"]
                    if actual_padding_idx < 0:
                        actual_padding_idx = weight_shape[0] + actual_padding_idx
                    if not all(adnn_weight.grad[actual_padding_idx] == 0):
                        padding_idx_grad_passed = False
                        print(f"  padding_idx={case['padding_idx']}的梯度不为0")
                    
                    passed = forward_passed and backward_passed and padding_idx_grad_passed
                    
                    time_taken = time.time() - start_time
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, passed)
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  前向传播比较: {'通过' if forward_passed else '失败'}")
                            print(f"  反向传播比较: {'通过' if backward_passed else '失败'}")
                            print(f"  padding_idx梯度检查: {'通过' if padding_idx_grad_passed else '失败'}")
                    
                    # 断言确保测试通过
                    self.assertTrue(passed, f"embedding测试失败: {case_name}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, False, [str(e)])
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    raise
    
    def test_max_norm(self):
        """测试max_norm参数"""
        test_cases = [
            {"name": "max_norm参数", "max_norm": 2.0, "padding_idx": None},
            {"name": "max_norm与padding_idx结合的情况", "max_norm": 2.0, "padding_idx": 0},
            {"name": "max_norm与scale_grad_by_freq结合无padding_idx", "max_norm": 2.0, "padding_idx": None, "scale_grad_by_freq": True},
            {"name": "max_norm与padding_idx=-1结合", "max_norm": 2.0, "padding_idx": -1},
            {"name": "不同max_norm值 - max_norm=1.0", "max_norm": 1.0, "padding_idx": None},
            {"name": "不同max_norm值 - max_norm=3.0", "max_norm": 3.0, "padding_idx": None},
            {"name": "不同norm_type值 - norm_type=1.0(L1范数)", "max_norm": 2.0, "padding_idx": None, "norm_type": 1.0},
            {"name": "不同norm_type值 - norm_type=3.0(L3范数)", "max_norm": 2.0, "padding_idx": None, "norm_type": 3.0},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
        
        for device in devices:
            for case in test_cases:
                case_name = f"embedding - {case['name']} - {device}"
                start_time = time.time()
                try:
                    # 创建嵌入矩阵，其中有些向量的范数较大
                    weight_data = np.array([
                        [3.0, 0.0, 0.0],  # 范数3
                        [0.0, 2.0, 0.0],  # 范数2
                        [1.0, 1.0, 1.0],  # 范数≈1.732
                        [0.0, 0.0, 4.0],  # 范数4
                        [2.0, 2.0, 2.0],  # 范数≈3.464
                    ])
                    
                    # 对于scale_grad_by_freq=True的情况，使用包含重复索引的输入数据
                    if case.get("scale_grad_by_freq", False):
                        input_data = np.array([0, 1, 0, 2, 1, 3, 4, 1])  # 包含重复索引
                    else:
                        if case["padding_idx"] == 0:
                            input_data = np.array([0, 1, 0, 3, 4])
                        elif case["padding_idx"] == -1:
                            input_data = np.array([0, 1, 4, 3, 4])  # 包含padding_idx=-1（对应索引4）
                        else:
                            input_data = np.array([0, 1, 2, 3, 4])
                    
                    # 根据设备创建张量
                    if device == "cpu":
                        adnn_weight = adnn.tensor(weight_data, requires_grad=True)
                        adnn_input = adnn.tensor(input_data, dtype='int32')
                        if TORCH_AVAILABLE:
                            torch_weight = torch.tensor(weight_data, requires_grad=True)
                            torch_input = torch.tensor(input_data, dtype=torch.long)
                        else:
                            torch_weight = None
                            torch_input = None
                    else:  # cuda
                        adnn_weight = adnn.tensor(weight_data, requires_grad=True, device=device)
                        adnn_input = adnn.tensor(input_data, dtype='int32', device=device)
                        if TORCH_AVAILABLE:
                            torch_weight = torch.tensor(weight_data, requires_grad=True, device=device)
                            torch_input = torch.tensor(input_data, dtype=torch.long, device=device)
                        else:
                            torch_weight = None
                            torch_input = None
                    
                    # 前向传播测试
                    scale_grad_by_freq = case.get("scale_grad_by_freq", False)
                    norm_type = case.get("norm_type", 2.0)
                    adnn_output = adnn.nn.functional.embedding(adnn_input, adnn_weight, max_norm=case["max_norm"], padding_idx=case["padding_idx"], scale_grad_by_freq=scale_grad_by_freq, norm_type=norm_type)
                    torch_output = None
                    if TORCH_AVAILABLE:
                        torch_output = torch.nn.functional.embedding(torch_input, torch_weight, max_norm=case["max_norm"], padding_idx=case["padding_idx"], scale_grad_by_freq=scale_grad_by_freq, norm_type=norm_type)
                    
                    # 比较前向传播结果
                    forward_passed = compare_values(adnn_output, torch_output)
                    
                    # 反向传播测试
                    backward_passed = True
                    if TORCH_AVAILABLE:
                        # 计算损失
                        adnn_loss = adnn_output.sum()
                        torch_loss = torch_output.sum()
                        
                        # 反向传播
                        adnn_loss.backward()
                        torch_loss.backward()
                        
                        # 比较梯度
                        backward_passed = compare_values(adnn_weight.grad, torch_weight.grad)
                    
                    passed = forward_passed and backward_passed
                    
                    time_taken = time.time() - start_time
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, passed)
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  前向传播比较: {'通过' if forward_passed else '失败'}")
                            print(f"  反向传播比较: {'通过' if backward_passed else '失败'}")
                    
                    # 断言确保测试通过
                    self.assertTrue(passed, f"embedding测试失败: {case_name}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, False, [str(e)])
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    raise
    
    def test_scale_grad_by_freq(self):
        """测试scale_grad_by_freq参数"""
        test_cases = [
            {"name": "scale_grad_by_freq参数", "padding_idx": None, "scale_grad_by_freq": True},
            {"name": "scale_grad_by_freq与padding_idx=0结合", "padding_idx": 0, "scale_grad_by_freq": True},
            {"name": "scale_grad_by_freq与padding_idx=-1结合", "padding_idx": -1, "scale_grad_by_freq": True},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
        
        for device in devices:
            for case in test_cases:
                case_name = f"embedding - {case['name']} - {device}"
                start_time = time.time()
                try:
                    # 创建测试数据
                    weight_shape = (5, 3)
                    weight_data = np.random.randn(*weight_shape)
                    
                    # 根据padding_idx调整输入数据
                    if case["padding_idx"] == 0:
                        input_data = np.array([0, 1, 0, 2, 1, 1])  # 0出现2次（作为padding），1出现3次，2出现1次
                    elif case["padding_idx"] == -1:
                        input_data = np.array([0, 1, 4, 2, 1, 4])  # 4出现2次（作为padding_idx=-1），0出现1次，1出现2次，2出现1次
                    else:
                        input_data = np.array([0, 1, 0, 2, 1, 1])  # 0出现2次，1出现3次，2出现1次
                    
                    # 根据设备创建张量
                    if device == "cpu":
                        adnn_weight = adnn.tensor(weight_data, requires_grad=True)
                        adnn_input = adnn.tensor(input_data, dtype='int32')
                        if TORCH_AVAILABLE:
                            torch_weight = torch.tensor(weight_data, requires_grad=True)
                            torch_input = torch.tensor(input_data, dtype=torch.long)
                        else:
                            torch_weight = None
                            torch_input = None
                    else:  # cuda
                        adnn_weight = adnn.tensor(weight_data, requires_grad=True, device=device)
                        adnn_input = adnn.tensor(input_data, dtype='int32', device=device)
                        if TORCH_AVAILABLE:
                            torch_weight = torch.tensor(weight_data, requires_grad=True, device=device)
                            torch_input = torch.tensor(input_data, dtype=torch.long, device=device)
                        else:
                            torch_weight = None
                            torch_input = None
                    
                    # 前向传播测试
                    adnn_output = adnn.nn.functional.embedding(adnn_input, adnn_weight, padding_idx=case["padding_idx"], scale_grad_by_freq=case["scale_grad_by_freq"])
                    torch_output = None
                    if TORCH_AVAILABLE:
                        torch_output = torch.nn.functional.embedding(torch_input, torch_weight, padding_idx=case["padding_idx"], scale_grad_by_freq=case["scale_grad_by_freq"])
                    
                    # 比较前向传播结果
                    forward_passed = compare_values(adnn_output, torch_output)
                    
                    # 反向传播测试
                    backward_passed = True
                    if TORCH_AVAILABLE:
                        # 计算损失
                        adnn_loss = adnn_output.sum()
                        torch_loss = torch_output.sum()
                        
                        # 反向传播
                        adnn_loss.backward()
                        torch_loss.backward()
                        
                        # 比较梯度
                        backward_passed = compare_values(adnn_weight.grad, torch_weight.grad)
                    
                    passed = forward_passed and backward_passed
                    
                    time_taken = time.time() - start_time
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, passed)
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed and TORCH_AVAILABLE:
                            print(f"  前向传播比较: {'通过' if forward_passed else '失败'}")
                            print(f"  反向传播比较: {'通过' if backward_passed else '失败'}")
                    
                    # 断言确保测试通过
                    self.assertTrue(passed, f"embedding测试失败: {case_name}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, False, [str(e)])
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    raise
    
    def test_comprehensive_comparison(self):
        """与PyTorch进行全面比较"""
        if not TORCH_AVAILABLE:
            return
        
        test_cases = [
            {"name": "无padding_idx", "input_data": [0, 1, 2, 3, 4], "padding_idx": None, "max_norm": None, "scale_grad_by_freq": False},
            {"name": "padding_idx=0", "input_data": [0, 2, 0, 4], "padding_idx": 0, "max_norm": None, "scale_grad_by_freq": False},
            {"name": "scale_grad_by_freq=True", "input_data": [0, 1, 0, 2, 1, 1], "padding_idx": None, "max_norm": None, "scale_grad_by_freq": True},
            {"name": "max_norm=2.0", "input_data": [0, 1, 2, 3, 4], "padding_idx": None, "max_norm": 2.0, "scale_grad_by_freq": False},
            {"name": "所有参数结合", "input_data": [0, 1, 0, 3, 4], "padding_idx": 0, "max_norm": 2.0, "scale_grad_by_freq": True},
            {"name": "负数padding_idx与所有参数结合", "input_data": [0, 1, 4, 3, 4], "padding_idx": -1, "max_norm": 2.0, "scale_grad_by_freq": True},
            {"name": "max_norm=2.0与norm_type=1.0(L1范数)", "input_data": [0, 1, 2, 3, 4], "padding_idx": None, "max_norm": 2.0, "norm_type": 1.0, "scale_grad_by_freq": False},
        ]
        
        # 定义要测试的设备列表
        devices = ["cpu"]
        if CUDA_AVAILABLE:
            devices.append("cuda")
        
        for device in devices:
            for case in test_cases:
                case_name = f"embedding - 与PyTorch比较 - {case['name']} - {device}"
                start_time = time.time()
                try:
                    # 创建测试数据
                    weight_shape = (5, 3)
                    weight_data = np.random.randn(*weight_shape)
                    input_data = np.array(case["input_data"])
                    
                    # 根据设备创建张量
                    if device == "cpu":
                        adnn_weight = adnn.tensor(weight_data, requires_grad=True)
                        adnn_input = adnn.tensor(input_data, dtype='int32')
                        torch_weight = torch.tensor(weight_data, requires_grad=True)
                        torch_input = torch.tensor(input_data, dtype=torch.long)
                    else:  # cuda
                        adnn_weight = adnn.tensor(weight_data, requires_grad=True, device=device)
                        adnn_input = adnn.tensor(input_data, dtype='int32', device=device)
                        torch_weight = torch.tensor(weight_data, requires_grad=True, device=device)
                        torch_input = torch.tensor(input_data, dtype=torch.long, device=device)
                    
                    # 前向传播测试
                    norm_type = case.get("norm_type", 2.0)
                    adnn_output = adnn.nn.functional.embedding(
                        adnn_input, adnn_weight, 
                        padding_idx=case["padding_idx"], 
                        max_norm=case["max_norm"], 
                        norm_type=norm_type,
                        scale_grad_by_freq=case["scale_grad_by_freq"]
                    )
                    torch_output = torch.nn.functional.embedding(
                        torch_input, torch_weight, 
                        padding_idx=case["padding_idx"], 
                        max_norm=case["max_norm"], 
                        norm_type=norm_type,
                        scale_grad_by_freq=case["scale_grad_by_freq"]
                    )
                    
                    # 比较前向传播结果
                    forward_passed = compare_values(adnn_output, torch_output)
                    
                    # 反向传播测试
                    # 计算损失
                    adnn_loss = adnn_output.sum()
                    torch_loss = torch_output.sum()
                    
                    # 反向传播
                    adnn_loss.backward()
                    torch_loss.backward()
                    
                    # 比较梯度
                    backward_passed = compare_values(adnn_weight.grad, torch_weight.grad)
                    
                    passed = forward_passed and backward_passed
                    
                    time_taken = time.time() - start_time
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, passed)
                        status = "通过" if passed else "失败"
                        print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                        if not passed:
                            print(f"  前向传播比较: {'通过' if forward_passed else '失败'}")
                            print(f"  反向传播比较: {'通过' if backward_passed else '失败'}")
                    
                    # 断言确保测试通过
                    self.assertTrue(passed, f"embedding测试失败: {case_name}")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, False, [str(e)])
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    raise
    
    @_record_script_result
    def test_max_norm_in_place_selected_rows(self):
        """max_norm 仅原地更新输入中出现的唯一索引。"""
        weight_data = np.array([
            [3.0, 0.0], [0.0, 4.0], [5.0, 0.0], [0.0, 6.0]
        ])
        input_data = np.array([0, 2, 0])
        adnn_weight = adnn.tensor(weight_data, requires_grad=True)
        torch_weight = torch.tensor(weight_data, requires_grad=True)
        adnn_output = adnn.nn.functional.embedding(
            adnn.tensor(input_data, dtype=adnn.int32), adnn_weight, max_norm=1.0
        )
        torch_output = torch.nn.functional.embedding(
            torch.tensor(input_data, dtype=torch.int32), torch_weight, max_norm=1.0
        )
        self.assertTrue(compare_values(adnn_output, torch_output))
        self.assertTrue(compare_values(adnn_weight, torch_weight))
        np.testing.assert_array_equal(
            adnn_weight.detach().numpy()[[1, 3]], weight_data[[1, 3]]
        )

        grad_data = np.arange(adnn_output.numel(), dtype=np.float64).reshape(adnn_output.shape)
        (adnn_output * adnn.tensor(grad_data)).sum().backward()
        (torch_output * torch.tensor(grad_data)).sum().backward()
        self.assertTrue(compare_values(adnn_weight.grad, torch_weight.grad))

        tangent_data = np.arange(adnn_weight.numel(), dtype=np.float64).reshape(weight_data.shape)
        adnn_primal, adnn_tangent = adnn.func.jvp(
            lambda weight: adnn.nn.functional.embedding(
                adnn.tensor(input_data, dtype=adnn.int32), weight, max_norm=1.0
            ),
            (adnn.tensor(weight_data),), (adnn.tensor(tangent_data),),
        )
        torch_primal, torch_tangent = torch.autograd.functional.jvp(
            lambda weight: torch.nn.functional.embedding(
                torch.tensor(input_data, dtype=torch.int32), weight, max_norm=1.0
            ),
            (torch.tensor(weight_data),), (torch.tensor(tangent_data),),
        )
        self.assertTrue(compare_values(adnn_primal, torch_primal))
        self.assertTrue(compare_values(adnn_tangent, torch_tangent))

    @_record_script_result
    def test_max_norm_zero_row_has_no_warning(self):
        """零范数行不触发除零告警。"""
        weight_data = np.array([[0.0, 0.0], [3.0, 4.0]])
        input_data = np.array([0, 1])
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            adnn_output = adnn.nn.functional.embedding(
                adnn.tensor(input_data), adnn.tensor(weight_data), max_norm=1.0
            )
        torch_output = torch.nn.functional.embedding(
            torch.tensor(input_data), torch.tensor(weight_data), max_norm=1.0
        )
        self.assertTrue(compare_values(adnn_output, torch_output))

    @_record_script_result
    def test_embedding_rejects_invalid_indices_and_dtypes(self):
        """负索引、越界索引及非 int32/int64 索引均明确报错。"""
        weight = np.arange(12, dtype=np.float64).reshape(4, 3)
        for index in (-1, 4):
            with self.subTest(index=index):
                with self.assertRaises(IndexError):
                    adnn.nn.functional.embedding(
                        adnn.tensor(np.array([index]), dtype=adnn.int64), adnn.tensor(weight)
                    )
                with self.assertRaises(IndexError):
                    torch.nn.functional.embedding(
                        torch.tensor([index], dtype=torch.int64), torch.tensor(weight)
                    )

        for dtype in (np.int8, np.int16, np.uint64, np.float32):
            with self.subTest(dtype=dtype):
                input_data = np.array([1], dtype=dtype)
                with self.assertRaises(RuntimeError):
                    adnn.nn.functional.embedding(adnn.tensor(input_data), adnn.tensor(weight))
                torch_dtype = getattr(torch, np.dtype(dtype).name)
                with self.assertRaises(RuntimeError):
                    torch.nn.functional.embedding(
                        torch.tensor(input_data, dtype=torch_dtype), torch.tensor(weight)
                    )

        for dtype, torch_dtype in ((np.int32, torch.int32), (np.int64, torch.int64)):
            input_data = np.array([1, 2], dtype=dtype)
            adnn_output = adnn.nn.functional.embedding(
                adnn.tensor(input_data), adnn.tensor(weight)
            )
            torch_output = torch.nn.functional.embedding(
                torch.tensor(input_data, dtype=torch_dtype), torch.tensor(weight)
            )
            self.assertTrue(compare_values(adnn_output, torch_output))

    @_record_script_result
    def test_embedding_sparse_explicitly_not_implemented(self):
        """未支持稀疏梯度时明确报错，不再静默返回稠密梯度。"""
        input_data = adnn.tensor(np.array([0, 1]), dtype=adnn.int32)
        weight = adnn.tensor(np.ones((3, 2)), requires_grad=True)
        with self.assertRaisesRegex(NotImplementedError, 'sparse=True'):
            adnn.nn.functional.embedding(input_data, weight, sparse=True)
        module = adnn.nn.Embedding(3, 2, sparse=True)
        with self.assertRaisesRegex(NotImplementedError, 'sparse=True'):
            module(input_data)

    def test_embedding_class(self):
        """测试Embedding类的特有功能"""
        start_time = time.time()
        try:
            # 创建Embedding类实例
            num_embeddings = 10
            embedding_dim = 3
            padding_idx = 0
            
            # 定义要测试的设备列表
            devices = ["cpu"]
            if CUDA_AVAILABLE:
                devices.append("cuda")
            
            for device in devices:
                case_name = f"Embedding类测试 - {device}"
                
                # 测试1: 类的基本使用
                adnn_embedding = adnn.nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx, device=device)
                self.assertIsInstance(adnn_embedding, adnn.nn.Module)
                self.assertEqual(adnn_embedding.num_embeddings, num_embeddings)
                self.assertEqual(adnn_embedding.embedding_dim, embedding_dim)
                self.assertEqual(adnn_embedding.padding_idx, padding_idx)
                
                # 测试2: 参数管理（权重注册）
                self.assertIn('weight', adnn_embedding._parameters)
                self.assertIsInstance(adnn_embedding.weight, adnn.nn.Parameter)
                self.assertEqual(adnn_embedding.weight.shape, (num_embeddings, embedding_dim))
                # 只比较设备类型，不比较设备索引
                self.assertTrue(device in str(adnn_embedding.weight.device))
                
                # 测试3: padding_idx的权重初始化
                self.assertTrue(np.allclose(adnn_embedding.weight.detach().cpu().numpy()[padding_idx], 0.0))
                
                # 测试4: 前向传播
                input_data = np.array([0, 1, 2, 0, 3])
                adnn_input = adnn.tensor(input_data, dtype='int32', device=device)
                adnn_output = adnn_embedding(adnn_input)
                self.assertEqual(adnn_output.shape, (len(input_data), embedding_dim))
                # 只比较设备类型，不比较设备索引
                self.assertTrue(device in str(adnn_output.device))
                
                # 测试5: 与PyTorch的兼容性
                if TORCH_AVAILABLE:
                    torch_embedding = torch.nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx, device=device)
                    with torch.no_grad():
                        torch_embedding.weight.copy_(torch.from_dlpack(adnn_embedding.weight.detach()))
                    
                    torch_input = torch.tensor(input_data, dtype=torch.long, device=device)
                    torch_output = torch_embedding(torch_input)
                    
                    self.assertTrue(compare_values(adnn_output, torch_output))
                    
                    # 反向传播测试
                    adnn_loss = adnn_output.sum()
                    torch_loss = torch_output.sum()
                    
                    adnn_loss.backward()
                    torch_loss.backward()
                    
                    self.assertTrue(compare_values(adnn_embedding.weight.grad, torch_embedding.weight.grad))
                
                # 测试6: 类的额外表示信息
                repr_str = adnn_embedding.extra_repr()
                self.assertIn(f"{num_embeddings}, {embedding_dim}", repr_str)
                self.assertIn(f"padding_idx={padding_idx}", repr_str)
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, True)
                    status = "通过"
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}{status}{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            case_name = "Embedding类测试"
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise

if __name__ == '__main__':
    # 设置为独立脚本运行模式
    IS_RUNNING_AS_SCRIPT = True
    
    # 清屏
    clear_screen()
    
    print(f"{Colors.HEADER}{Colors.BOLD}===== 开始运行embedding函数测试 ====={Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}{Colors.ENDC}")
    print(f"{Colors.OKBLUE}PyTorch 可用: {TORCH_AVAILABLE}{Colors.ENDC}")
    print()
    
    # 创建测试套件
    suite = unittest.TestLoader().loadTestsFromTestCase(TestEmbedding)
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=0)  # 禁用默认输出，使用自定义输出
    result = runner.run(suite)
    
    # 打印统计信息
    stats.print_summary()
    
    # 根据测试结果设置退出码
    sys.exit(0 if result.wasSuccessful() else 1)
