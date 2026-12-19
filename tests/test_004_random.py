import unittest
import numpy as np
import time
import sys, os


# 导入adnn模块
try:
    import adnn
except ImportError:
    print("无法导入adnn模块，请确保项目路径设置正确")
    sys.exit(1)

# 尝试导入PyTorch进行比较
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    print("警告: 无法导入PyTorch，将只测试adnn的随机函数")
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

# 定义设备列表：始终包含CPU，CUDA可用时添加CUDA
device_list = [None, "cpu"]
if adnn.cuda.CUPY_AVAILABLE:
    device_list.extend(["cuda", "cuda:0"])  # 添加cuda和cuda:0

# 辅助函数：获取设备名称
def get_device_name(device):
    return device if device is not None else "默认设备"

# 辅助函数：检查张量设备是否匹配
def check_device_match(adnn_tensor, expected_device):
    """检查张量设备是否与期望设备匹配"""
    if not expected_device:
        return True
    
    actual_device = str(adnn_tensor.device)
    expected_device_str = expected_device if isinstance(expected_device, str) else str(expected_device)
    
    # 处理cuda和cuda:0的情况
    if expected_device_str == "cuda" and actual_device.startswith("cuda:"):
        return True
    
    return actual_device == expected_device_str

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

class TestRandomFunctions(unittest.TestCase):
    def setUp(self):
        # 设置随机种子以确保结果可重复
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
        # 如果是独立脚本运行，则结束函数统计
        if IS_RUNNING_AS_SCRIPT:
            stats.end_function()
            print(f"{Colors.OKBLUE}测试完成: {self.current_test_name}{Colors.ENDC}")
    
    @staticmethod
    def _to_np(tensor):
        """统一张量转 numpy 数组（adnn 和 torch 都用 .cpu().numpy()，
        因为两边 .cpu() 对 CPU tensor 都是 self-return，无脑调用安全）。"""
        return tensor.detach().cpu().numpy()

    def compare_tensor_shapes_and_dtypes(self, adnn_tensor, torch_tensor):
        """比较两个张量的形状和数据类型"""
        try:
            # 比较形状
            adnn_shape = adnn_tensor.shape
            torch_shape = torch_tensor.shape
            if adnn_shape != torch_shape:
                return False, f"形状不匹配: adnn={adnn_shape}, PyTorch={torch_shape}"
            
            # 比较数据类型：adnn 用 numpy dtype，torch 用 torch.dtype，
            # 两边都转到字符串比较（float32 == float32）
            adnn_dtype_str = str(adnn_tensor.dtype).replace('torch.', '')
            torch_dtype_str = str(torch_tensor.dtype).replace('torch.', '')
            if adnn_dtype_str != torch_dtype_str:
                return False, f"数据类型不匹配: adnn={adnn_tensor.dtype}, PyTorch={torch_tensor.dtype}"
            
            return True, None
        except Exception as e:
            return False, f"比较时出错: {str(e)}"
    
    def check_rand_range(self, adnn_tensor):
        """检查rand函数生成的随机数是否在[0,1)范围内"""
        try:
            data = self._to_np(adnn_tensor)
            min_val, max_val = np.min(data), np.max(data)
            if min_val < 0 or max_val >= 1:
                return False, f"随机数范围超出[0,1): [{min_val}, {max_val}]"
            return True, None
        except Exception as e:
            return False, f"检查范围时出错: {str(e)}"
    
    def check_randint_range(self, adnn_tensor, low, high):
        """检查randint函数生成的随机数是否在指定范围内"""
        try:
            data = self._to_np(adnn_tensor)
            min_val, max_val = np.min(data), np.max(data)
            if min_val < low or max_val >= high:
                return False, f"随机数范围不在[{low}, {high})内: [{min_val}, {max_val}]"
            return True, None
        except Exception as e:
            return False, f"检查范围时出错: {str(e)}"
    
    def check_normal_stats(self, adnn_tensor, mean, std, tolerance=0.5):
        """检查normal函数生成的随机数的统计特性是否接近预期"""
        try:
            data = self._to_np(adnn_tensor)
            actual_mean, actual_std = np.mean(data), np.std(data)
            
            # 由于是随机样本，允许一定的误差
            if abs(actual_mean - mean) > tolerance or abs(actual_std - std) > tolerance:
                return False, f"统计特性不符合预期: 均值={actual_mean:.4f} vs {mean}, 标准差={actual_std:.4f} vs {std}"
            return True, None
        except Exception as e:
            return False, f"检查统计特性时出错: {str(e)}"
    
    def check_permutation(self, adnn_tensor, n):
        """检查randperm函数生成的是否为有效的排列"""
        try:
            data = self._to_np(adnn_tensor)
            sorted_data = sorted(data)
            expected = list(range(n))
            if sorted_data != expected:
                return False, f"不是有效排列: {sorted_data} vs {expected}"
            return True, None
        except Exception as e:
            return False, f"检查排列时出错: {str(e)}"
    
    def test_rand(self):
        """测试rand函数 - 生成[0,1)均匀分布的随机数"""
        # 测试不同形状参数
        shapes = [(2, 3), (4,), (1, 5, 3)]
        dtypes = [np.float32, np.float64]
        
        for shape in shapes:
            for dtype in dtypes:
                for device in device_list:
                    device_name = get_device_name(device)
                    case_name = f"rand({shape}, {dtype}) - 设备:{device_name}"
                    start_time = time.time()
                    try:
                        # 创建adnn张量
                        adnn_result = adnn.rand(*shape, dtype=dtype, device=device)
                        # 创建PyTorch张量作为参考（仅用于形状和类型比较）
                        if TORCH_AVAILABLE:
                            torch_dtype = torch.float32 if dtype == np.float32 else torch.float64
                            torch_result = torch.rand(shape, dtype=torch_dtype)
                        else:
                            torch_result = None
                        
                        # 比较形状和数据类型
                        if TORCH_AVAILABLE:
                            shape_dtype_passed, shape_dtype_details = self.compare_tensor_shapes_and_dtypes(adnn_result, torch_result)
                            self.assertTrue(shape_dtype_passed, f"{case_name} 形状/类型: {shape_dtype_details}")
                        
                        # 检查adnn随机数范围
                        range_passed, range_details = self.check_rand_range(adnn_result)
                        self.assertTrue(range_passed, f"{case_name} 范围: {range_details}")
                        
                        # 检查设备是否匹配
                        device_passed = check_device_match(adnn_result, device)
                        self.assertTrue(device_passed, f"{case_name} 设备不匹配: 期望{device}, 实际{adnn_result.device}")
                        
                        # 检查requires_grad参数
                        adnn_result_grad = adnn.rand(*shape, requires_grad=True, device=device)
                        self.assertTrue(adnn_result_grad.requires_grad, 
                                       f"{case_name} requires_grad: requires_grad参数未正确设置")
                        
                        passed = True
                        time_taken = time.time() - start_time
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, passed)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
                        
                    except Exception as e:
                        time_taken = time.time() - start_time
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                        raise
    
    def test_randn(self):
        """测试randn函数 - 生成标准正态分布的随机数"""
        # 测试不同形状参数
        shapes = [(2, 3), (4,), (1, 5, 3)]
        dtypes = [np.float32, np.float64]
        
        for shape in shapes:
            for dtype in dtypes:
                for device in device_list:
                    device_name = get_device_name(device)
                    case_name = f"randn({shape}, {dtype}) - 设备:{device_name}"
                    start_time = time.time()
                    try:
                        # 创建adnn张量
                        adnn_result = adnn.randn(*shape, dtype=dtype, device=device)
                        # 创建PyTorch张量作为参考（仅用于形状和类型比较）
                        if TORCH_AVAILABLE:
                            torch_dtype = torch.float32 if dtype == np.float32 else torch.float64
                            torch_result = torch.randn(shape, dtype=torch_dtype)
                        else:
                            torch_result = None
                        
                        # 比较形状和数据类型
                        if TORCH_AVAILABLE:
                            shape_dtype_passed, shape_dtype_details = self.compare_tensor_shapes_and_dtypes(adnn_result, torch_result)
                            self.assertTrue(shape_dtype_passed, f"{case_name} 形状/类型: {shape_dtype_details}")
                        
                        # 检查设备是否匹配
                        device_passed = check_device_match(adnn_result, device)
                        self.assertTrue(device_passed, f"{case_name} 设备不匹配: 期望{device}, 实际{adnn_result.device}")
                        
                        # 检查requires_grad参数
                        adnn_result_grad = adnn.randn(*shape, requires_grad=True, device=device)
                        self.assertTrue(adnn_result_grad.requires_grad, 
                                       f"{case_name} requires_grad: requires_grad参数未正确设置")
                        
                        passed = True
                        time_taken = time.time() - start_time
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, passed)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
                        
                    except Exception as e:
                        time_taken = time.time() - start_time
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                        raise
    
    def test_randint(self):
        """测试randint函数 - 生成整数随机数"""
        # 测试不同参数组合
        test_cases = [
            ((2, 3), 0, 10, np.int32),
            ((4,), 5, 15, np.int64),
            ((1, 5, 3), -10, 0, np.int32)
        ]
        
        for shape, low, high, dtype in test_cases:
            for device in device_list:
                device_name = get_device_name(device)
                case_name = f"randint({low}, {high}, {shape}, {dtype}) - 设备:{device_name}"
                start_time = time.time()
                try:
                    # 创建adnn张量 - 注意接口差异：adnn的size是显式参数
                    adnn_result = adnn.randint(low, high, size=shape, dtype=dtype, device=device)
                    # 创建PyTorch张量作为参考（仅用于形状和类型比较）
                    if TORCH_AVAILABLE:
                        torch_dtype = torch.int32 if dtype == np.int32 else torch.int64
                        torch_result = torch.randint(low, high, shape, dtype=torch_dtype)
                    else:
                        torch_result = None
                    
                    # 比较形状和数据类型
                    if TORCH_AVAILABLE:
                        shape_dtype_passed, shape_dtype_details = self.compare_tensor_shapes_and_dtypes(adnn_result, torch_result)
                        self.assertTrue(shape_dtype_passed, f"{case_name} 形状/类型: {shape_dtype_details}")
                    
                    # 检查随机数范围
                    range_passed, range_details = self.check_randint_range(adnn_result, low, high)
                    self.assertTrue(range_passed, f"{case_name} 范围: {range_details}")
                    
                    # 检查设备是否匹配
                    device_passed = check_device_match(adnn_result, device)
                    self.assertTrue(device_passed, f"{case_name} 设备不匹配: 期望{device}, 实际{adnn_result.device}")
                    
                    passed = True
                    time_taken = time.time() - start_time
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, passed)
                        print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, False, [str(e)])
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    raise
        
        # 添加PyTorch风格测试 - randint(high, size)
        for device in device_list:
            device_name = get_device_name(device)
            case_name = f"PyTorch style: randint(high, size) - 设备:{device_name}"
            start_time = time.time()
            try:
                adnn_result = adnn.randint(10, (3, 4), device=device)
                if TORCH_AVAILABLE:
                    torch_result = torch.randint(10, (3, 4))
                    shape_dtype_passed, shape_dtype_details = self.compare_tensor_shapes_and_dtypes(adnn_result, torch_result)
                    self.assertTrue(shape_dtype_passed, f"{case_name} 形状/类型: {shape_dtype_details}")
                range_passed, range_details = self.check_randint_range(adnn_result, 0, 10)
                self.assertTrue(range_passed, f"{case_name} 范围: {range_details}")
                
                # 检查设备是否匹配
                device_passed = check_device_match(adnn_result, device)
                self.assertTrue(device_passed, f"{case_name} 设备不匹配: 期望{device}, 实际{adnn_result.device}")
                
                passed = True
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
        
        # 添加一维张量测试 - randint(high, size)（整数size）
        for device in device_list:
            device_name = get_device_name(device)
            case_name = f"1D tensor with integer size: randint(high, size) - 设备:{device_name}"
            start_time = time.time()
            try:
                adnn_result = adnn.randint(10, 6, device=device)
                expected_shape = (6,)
                self.assertEqual(adnn_result.shape, expected_shape, f"{case_name} 形状不匹配: {adnn_result.shape} vs {expected_shape}")
                range_passed, range_details = self.check_randint_range(adnn_result, 0, 10)
                self.assertTrue(range_passed, f"{case_name} 范围: {range_details}")
                
                # 检查设备是否匹配
                device_passed = check_device_match(adnn_result, device)
                self.assertTrue(device_passed, f"{case_name} 设备不匹配: 期望{device}, 实际{adnn_result.device}")
                
                passed = True
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
        
        # 添加关键字参数测试
        for device in device_list:
            device_name = get_device_name(device)
            case_name = f"Keyword arguments: randint(low=5, high=15, size=(3, 4)) - 设备:{device_name}"
            start_time = time.time()
            try:
                adnn_result = adnn.randint(low=5, high=15, size=(3, 4), device=device)
                range_passed, range_details = self.check_randint_range(adnn_result, 5, 15)
                self.assertTrue(range_passed, f"{case_name} 范围: {range_details}")
                
                # 检查设备是否匹配
                device_passed = check_device_match(adnn_result, device)
                self.assertTrue(device_passed, f"{case_name} 设备不匹配: 期望{device}, 实际{adnn_result.device}")
                
                passed = True
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
        
        # 添加PyTorch混合风格测试 - randint(high, size=size)
        for device in device_list:
            device_name = get_device_name(device)
            case_name = f"PyTorch hybrid style: randint(high, size=size) - 设备:{device_name}"
            start_time = time.time()
            try:
                adnn_result = adnn.randint(10, size=(3, 4), device=device)
                if TORCH_AVAILABLE:
                    torch_result = torch.randint(10, (3, 4))
                    shape_dtype_passed, shape_dtype_details = self.compare_tensor_shapes_and_dtypes(adnn_result, torch_result)
                    self.assertTrue(shape_dtype_passed, f"{case_name} 形状/类型: {shape_dtype_details}")
                range_passed, range_details = self.check_randint_range(adnn_result, 0, 10)
                self.assertTrue(range_passed, f"{case_name} 范围: {range_details}")
                
                # 检查设备是否匹配
                device_passed = check_device_match(adnn_result, device)
                self.assertTrue(device_passed, f"{case_name} 设备不匹配: 期望{device}, 实际{adnn_result.device}")
                
                passed = True
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
    
    def test_randperm(self):
        """测试randperm函数 - 生成随机排列"""
        # 测试不同大小
        test_sizes = [5, 10, 15]
        dtypes = [np.int32, np.int64]
        
        for n in test_sizes:
            for dtype in dtypes:
                for device in device_list:
                    device_name = get_device_name(device)
                    case_name = f"randperm({n}, {dtype}) - 设备:{device_name}"
                    start_time = time.time()
                    try:
                        # 创建adnn张量
                        adnn_result = adnn.randperm(n, dtype=dtype, device=device)
                        # 创建PyTorch张量作为参考（仅用于形状比较）
                        if TORCH_AVAILABLE:
                            torch_dtype = torch.int32 if dtype == np.int32 else torch.int64
                            torch_result = torch.randperm(n, dtype=torch_dtype)
                        else:
                            torch_result = None
                        
                        # 比较形状
                        adnn_shape = adnn_result.shape
                        
                        if TORCH_AVAILABLE:
                            torch_shape = torch_result.shape
                            self.assertEqual(adnn_shape, torch_shape, 
                                            f"{case_name} 形状不匹配: adnn={adnn_shape}, PyTorch={torch_shape}")
                        
                        # 检查是否为有效排列
                        perm_passed, perm_details = self.check_permutation(adnn_result, n)
                        self.assertTrue(perm_passed, f"{case_name} 排列: {perm_details}")
                        
                        # 检查设备是否匹配
                        device_passed = check_device_match(adnn_result, device)
                        self.assertTrue(device_passed, f"{case_name} 设备不匹配: 期望{device}, 实际{adnn_result.device}")
                        
                        passed = True
                        time_taken = time.time() - start_time
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, passed)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
                        
                    except Exception as e:
                        time_taken = time.time() - start_time
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                        raise
    
    def test_normal(self):
        """测试normal函数 - 生成指定均值和标准差的正态分布随机数"""
        # 测试不同参数组合
        test_cases = [
            ((2, 3), 0.0, 1.0, np.float32),   # 标准正态分布
            ((4,), 5.0, 2.0, np.float64),      # 均值5，标准差2
            ((1, 5, 3), -2.0, 0.5, np.float32) # 均值-2，标准差0.5
        ]
        
        for shape, mean, std, dtype in test_cases:
            for device in device_list:
                device_name = get_device_name(device)
                case_name = f"normal({mean}, {std}, {shape}, {dtype}) - 设备:{device_name}"
                start_time = time.time()
                try:
                    # 创建adnn张量 - 注意接口差异：adnn的参数顺序是mean, std, size
                    adnn_result = adnn.normal(mean, std, size=shape, dtype=dtype, device=device)
                    # 创建PyTorch张量作为参考（仅用于形状和类型比较）
                    if TORCH_AVAILABLE:
                        torch_dtype = torch.float32 if dtype == np.float32 else torch.float64
                        # 使用正确的参数形式：float mean, float std, tuple size
                        torch_result = torch.normal(mean, std, shape, dtype=torch_dtype)
                    else:
                        torch_result = None
                    
                    # 比较形状和数据类型
                    if TORCH_AVAILABLE:
                        shape_dtype_passed, shape_dtype_details = self.compare_tensor_shapes_and_dtypes(adnn_result, torch_result)
                        self.assertTrue(shape_dtype_passed, f"{case_name} 形状/类型: {shape_dtype_details}")
                    
                    # 检查统计特性（对于较大的张量，结果更接近预期）
                    if np.prod(shape) > 10:  # 只对足够大的张量进行统计检查
                        stats_passed, stats_details = self.check_normal_stats(adnn_result, mean, std)
                        self.assertTrue(stats_passed, f"{case_name} 统计: {stats_details}")
                    
                    # 检查设备是否匹配
                    device_passed = check_device_match(adnn_result, device)
                    self.assertTrue(device_passed, f"{case_name} 设备不匹配: 期望{device}, 实际{adnn_result.device}")
                    
                    passed = True
                    time_taken = time.time() - start_time
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, passed)
                        print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
                    
                except Exception as e:
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, False, [str(e)])
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    raise

    def test_topk(self):
        """测试topk函数 - 沿指定维度返回k个最大/最小元素"""
        rng = np.random.RandomState(123)
        x1d = rng.randn(7)
        x2d = rng.randn(4, 6)
        x3d = rng.randn(2, 3, 5)
        # (tag, input, dim_list)
        topk_inputs = [
            ('1d', x1d, [-1]),
            ('2d', x2d, [0, -1]),
            ('3d', x3d, [0, -1]),
        ]

        for tag, xnp, dim_list in topk_inputs:
            ndim = xnp.ndim
            for dim in dim_list:
                norm_dim = dim % ndim
                dim_len = xnp.shape[dim]
                ks = sorted({1, min(3, dim_len), dim_len})
                for k in ks:
                    for largest in (True, False):
                        for device in device_list:
                            device_name = get_device_name(device)
                            case_name = f"topk({tag}, dim={dim}, k={k}, largest={largest}) - 设备:{device_name}"
                            start_time = time.time()
                            try:
                                x = adnn.tensor(xnp, device=device)
                                vals, idx = adnn.topk(x, k, dim=dim, largest=largest)
                                vals_np = self._to_np(vals)
                                idx_np = self._to_np(idx)
                                # 设备匹配
                                device_passed = check_device_match(vals, device) and check_device_match(idx, device)
                                self.assertTrue(device_passed, f"{case_name} 设备不匹配")
                                # 索引 dtype 为 int64
                                self.assertEqual(idx.dtype, np.dtype('int64'),
                                                 f"{case_name} 索引 dtype: {idx.dtype}")
                                # 计算期望值
                                sorted_x = np.sort(xnp, axis=dim)
                                if largest:
                                    sl = [slice(None)] * ndim
                                    sl[norm_dim] = slice(dim_len - k, dim_len)
                                    rev = [slice(None, None, -1) if d == norm_dim else slice(None)
                                           for d in range(ndim)]
                                    expected_vals = sorted_x[tuple(sl)][tuple(rev)]
                                else:
                                    sl = [slice(None)] * ndim
                                    sl[dim] = slice(0, k)
                                    expected_vals = sorted_x[tuple(sl)]
                                # 数值匹配
                                self.assertTrue(np.allclose(vals_np, expected_vals),
                                                f"{case_name} 数值不匹配")
                                # 索引确实指向输入中的对应值
                                gathered = np.take_along_axis(xnp, idx_np, axis=dim)
                                self.assertTrue(np.allclose(gathered, vals_np),
                                                f"{case_name} 索引与数值不一致")
                                # 与 PyTorch 对比（若可用）
                                if TORCH_AVAILABLE:
                                    tv, ti = torch.topk(torch.tensor(xnp), k, dim=dim, largest=largest)
                                    self.assertTrue(np.allclose(vals_np, self._to_np(tv)),
                                                    f"{case_name} 与PyTorch数值不一致")
                                    self.assertTrue(np.array_equal(idx_np, self._to_np(ti)),
                                                    f"{case_name} 与PyTorch索引不一致")
                                passed = True
                                time_taken = time.time() - start_time
                                if IS_RUNNING_AS_SCRIPT:
                                    stats.add_result(case_name, passed)
                                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
                            except Exception as e:
                                time_taken = time.time() - start_time
                                if IS_RUNNING_AS_SCRIPT:
                                    stats.add_result(case_name, False, [str(e)])
                                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                                raise

        # k=0 空结果子用例
        for device in device_list:
            device_name = get_device_name(device)
            case_name = f"topk(k=0) - 设备:{device_name}"
            start_time = time.time()
            try:
                x = adnn.tensor(x1d, device=device)
                v0, i0 = adnn.topk(x, 0)
                self.assertEqual(v0.shape, (0,))
                self.assertEqual(i0.shape, (0,))
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise

        # sorted=False 成员集合子用例
        for device in device_list:
            device_name = get_device_name(device)
            case_name = f"topk(sorted=False) - 设备:{device_name}"
            start_time = time.time()
            try:
                x = adnn.tensor(x2d, device=device)
                v_us, i_us = adnn.topk(x, 3, sorted=False)
                v_np = self._to_np(v_us)
                expected = np.sort(x2d, axis=-1)[:, -3:]
                self.assertTrue(np.allclose(np.sort(v_np, axis=-1), expected),
                                f"{case_name} sorted=False 成员集合不正确")
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise

        # 错误检查子用例
        error_cases = [
            ("k too large raises", lambda: adnn.topk(adnn.tensor(x1d), 100), RuntimeError),
            ("scalar raises", lambda: adnn.topk(adnn.tensor(3.0), 1), RuntimeError),
            ("bad dim raises", lambda: adnn.topk(adnn.tensor(x1d), 1, dim=5), IndexError),
            ("non-int dim raises", lambda: adnn.topk(adnn.tensor(x1d), 1, dim=None), TypeError),
        ]
        for sub_name, fn, exc_type in error_cases:
            case_name = f"topk({sub_name})"
            start_time = time.time()
            try:
                with self.assertRaises(exc_type):
                    fn()
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise

        # 反向传播子用例
        for device in device_list:
            device_name = get_device_name(device)
            # 1D 梯度
            case_name = f"topk 1d grad - 设备:{device_name}"
            start_time = time.time()
            try:
                xg = adnn.tensor(x1d, requires_grad=True, device=device)
                vg, ig = adnn.topk(xg, 3)
                vg.sum().backward()
                expected_grad = np.zeros(7)
                expected_grad[np.argsort(x1d)[-3:]] = 1.0
                grad_np = self._to_np(xg.grad)
                self.assertTrue(np.allclose(grad_np, expected_grad), f"{case_name} 梯度不匹配")
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
            # 2D dim=0 largest=False 梯度
            case_name = f"topk 2d dim=0 grad - 设备:{device_name}"
            start_time = time.time()
            try:
                xg2 = adnn.tensor(x2d, requires_grad=True, device=device)
                vg2, ig2 = adnn.topk(xg2, 2, dim=0, largest=False)
                vg2.sum().backward()
                eg = np.zeros_like(x2d)
                cols = np.argpartition(x2d, kth=1, axis=0)[:2]
                np.put_along_axis(eg, cols, 1.0, axis=0)
                grad_np = self._to_np(xg2.grad)
                self.assertTrue(np.allclose(grad_np, eg), f"{case_name} 梯度不匹配")
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
            # 与 PyTorch 梯度对比
            if TORCH_AVAILABLE:
                case_name = f"topk torch grad match - 设备:{device_name}"
                start_time = time.time()
                try:
                    xt = torch.tensor(x2d, requires_grad=True)
                    xr = adnn.tensor(x2d, requires_grad=True, device=device)
                    torch.topk(xt, 3, dim=-1).values.sum().backward()
                    adnn.topk(xr, 3, dim=-1)[0].sum().backward()
                    xr_grad = self._to_np(xr.grad)
                    self.assertTrue(np.allclose(self._to_np(xt.grad), xr_grad), f"{case_name} 梯度不匹配")
                    passed = True
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, passed)
                        print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
                except Exception as e:
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, False, [str(e)])
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    raise

        # TN.topk 方法形式子用例
        for device in device_list:
            device_name = get_device_name(device)
            case_name = f"TN.topk method - 设备:{device_name}"
            start_time = time.time()
            try:
                vm, im = adnn.tensor(x1d, device=device).topk(2)
                self.assertEqual(vm.shape, (2,))
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise

        # JVP / out / NaN / 高阶梯度子用例
        for device in device_list:
            device_name = get_device_name(device)
            # JVP：values 的切向等于输入切向在选中位置的取值
            if TORCH_AVAILABLE:
                case_name = f"topk jvp match - 设备:{device_name}"
                start_time = time.time()
                try:
                    from adnn.func import jvp
                    tangent = rng.randn(*x2d.shape)
                    _, a_tan = jvp(lambda z: adnn.topk(z, 3)[0],
                                   (adnn.tensor(x2d, device=device),),
                                   (adnn.tensor(tangent, device=device),))
                    _, t_tan = torch.func.jvp(lambda z: torch.topk(z, 3)[0],
                                              (torch.tensor(x2d),), (torch.tensor(tangent),))
                    self.assertTrue(np.allclose(self._to_np(a_tan), t_tan.numpy()),
                                    f"{case_name} 切向不匹配")
                    passed = True
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, passed)
                        print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
                except Exception as e:
                    time_taken = time.time() - start_time
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case_name, False, [str(e)])
                        print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                    raise
            # out 参数：写入外部缓冲区且结果与返回值一致
            case_name = f"topk out - 设备:{device_name}"
            start_time = time.time()
            try:
                out_vals = adnn.zeros((x2d.shape[0], 3), device=device, dtype=x2d.dtype)
                out_idx = adnn.zeros((x2d.shape[0], 3), device=device, dtype=np.int64)
                rv, ri = adnn.topk(adnn.tensor(x2d, device=device), 3, out=(out_vals, out_idx))
                expected_vals = np.sort(x2d, axis=-1)[:, -3:][:, ::-1]
                self.assertTrue(np.allclose(self._to_np(out_vals), expected_vals),
                                f"{case_name} 值未写入 out")
                self.assertTrue(np.array_equal(self._to_np(out_idx), self._to_np(ri)),
                                f"{case_name} 索引未写入 out")
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
            # NaN 语义：largest=True 视为最大，largest=False 排除
            case_name = f"topk nan - 设备:{device_name}"
            start_time = time.time()
            try:
                xnan = adnn.tensor(np.array([1.0, np.nan, 3.0, 2.0]), device=device)
                vn, _ = adnn.topk(xnan, 2)
                self.assertTrue(np.isnan(self._to_np(vn)[0]), f"{case_name} NaN 未作为最大值")
                vs, _ = adnn.topk(xnan, 2, largest=False)
                self.assertFalse(np.any(np.isnan(self._to_np(vs))), f"{case_name} 最小值不应包含 NaN")
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
            # create_graph=True 时梯度对 values 梯度仍可微（setat 保留连接）
            case_name = f"topk create_graph grad - 设备:{device_name}"
            start_time = time.time()
            try:
                xg3 = adnn.tensor(x2d, device=device, requires_grad=True)
                wg = adnn.tensor(np.ones((x2d.shape[0], 3)), device=device, requires_grad=True)
                vg3 = adnn.topk(xg3, 3)[0]
                (vg3 * wg).sum().backward(create_graph=True)
                (xg3.grad * 2.0).sum().backward()
                # wg.grad 两次反向累积：第一次为 values，第二次为 2
                expected = 2.0 + self._to_np(vg3)
                self.assertTrue(np.allclose(self._to_np(wg.grad), expected), f"{case_name} 高阶梯度不匹配")
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise

    def test_multinomial(self):
        """测试multinomial函数 - 按多项分布权重抽样"""
        rng = np.random.RandomState(123)
        w1 = np.array([0.0, 10.0, 3.0, 0.0, 7.0])
        w2 = np.abs(rng.randn(5, 8))

        for device in device_list:
            device_name = get_device_name(device)
            # 1-D 有放回：形状/dtype/支撑集/频率比
            case_name = f"multinomial 1d replacement=True - 设备:{device_name}"
            start_time = time.time()
            try:
                t = adnn.tensor(w1, device=device)
                s = adnn.multinomial(t, 5000, replacement=True)
                s_np = self._to_np(s)
                self.assertEqual(s.shape, (5000,))
                self.assertEqual(s.dtype, np.dtype('int64'))
                self.assertTrue(set(np.unique(s_np)).issubset({1, 2, 4}))
                freq = np.bincount(s_np, minlength=5)[[2, 4]] / 5000
                ratio = freq[0] / freq[1]
                self.assertTrue(abs(ratio - (3.0 / 7.0)) < 0.08, f"频率比 {ratio} 偏离 3/7")
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
            # 1-D 无放回：唯一且数量正确
            case_name = f"multinomial 1d without replacement - 设备:{device_name}"
            start_time = time.time()
            try:
                t = adnn.tensor(w1, device=device)
                s2 = adnn.multinomial(t, 3, replacement=False)
                s2_np = self._to_np(s2)
                self.assertEqual(len(np.unique(s2_np)), 3)
                self.assertTrue(set(s2_np).issubset({1, 2, 4}))
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
            # 2-D 有放回：形状与取值范围
            case_name = f"multinomial 2d replacement=True - 设备:{device_name}"
            start_time = time.time()
            try:
                t2 = adnn.tensor(w2, device=device)
                s3 = adnn.multinomial(t2, 4, replacement=True)
                s3_np = self._to_np(s3)
                self.assertEqual(s3_np.shape, (5, 4))
                self.assertTrue(s3_np.min() >= 0 and s3_np.max() <= 7)
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
            # 2-D 无放回：每行唯一
            case_name = f"multinomial 2d without replacement - 设备:{device_name}"
            start_time = time.time()
            try:
                t2 = adnn.tensor(w2, device=device)
                s4 = adnn.multinomial(t2, 8, replacement=False)
                s4_np = self._to_np(s4)
                self.assertTrue(all(len(np.unique(row)) == 8 for row in s4_np))
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
            # 无放回：正权重不足时，正权重抽完后允许抽取零权重类别
            case_name = f"multinomial insufficient positive weights - 设备:{device_name}"
            start_time = time.time()
            try:
                sw = adnn.multinomial(adnn.tensor([1.0, 0.0, 0.0, 0.0], device=device),
                                      4, replacement=False)
                sw_np = self._to_np(sw)
                self.assertEqual(sw.shape, (4,))
                self.assertEqual(len(np.unique(sw_np)), 4)
                self.assertEqual(sw_np[0], 0)
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
            # 有限float32权重直接求和会溢出，缩放归一化后仍可抽样
            case_name = f"multinomial sum overflow - 设备:{device_name}"
            start_time = time.time()
            try:
                w_overflow = np.full(4, np.finfo(np.float32).max, dtype=np.float32)
                so = adnn.multinomial(adnn.tensor(w_overflow, device=device), 100, replacement=True)
                so_np = self._to_np(so)
                self.assertEqual(so.shape, (100,))
                self.assertTrue(set(np.unique(so_np)).issubset({0, 1, 2, 3}))
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
            # 全零行：有放回和无放回均与PyTorch一致地拒绝
            case_name = f"multinomial all-zero raises - 设备:{device_name}"
            start_time = time.time()
            try:
                zeros = adnn.tensor([0.0, 0.0, 0.0, 0.0], device=device)
                with self.assertRaises(RuntimeError):
                    adnn.multinomial(zeros, 2, replacement=True)
                with self.assertRaises(RuntimeError):
                    adnn.multinomial(zeros, 2, replacement=False)
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
            # num_samples=0 边界
            case_name = f"multinomial num_samples=0 - 设备:{device_name}"
            start_time = time.time()
            try:
                s0 = adnn.multinomial(adnn.tensor([1.0, 2.0, 3.0], device=device), 0, replacement=True)
                self.assertEqual(s0.shape, (0,))
                self.assertEqual(s0.dtype, np.dtype('int64'))
                s0f = adnn.multinomial(adnn.tensor([1.0, 2.0, 3.0], device=device), 0, replacement=False)
                self.assertEqual(s0f.shape, (0,))
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise

        # 错误检查子用例
        error_cases = [
            ("negative raises", lambda: adnn.multinomial(adnn.tensor([1.0, -1.0]), 2), RuntimeError),
            ("int weights raises", lambda: adnn.multinomial(adnn.tensor([1, 0, 1]), 1), RuntimeError),
            ("complex weights raises",
             lambda: adnn.multinomial(adnn.tensor(np.array([1 + 0j, 2 + 0j])), 1), RuntimeError),
            ("3d raises", lambda: adnn.multinomial(adnn.tensor(np.zeros((2, 2, 2))), 1), RuntimeError),
            ("too many without replacement raises",
             lambda: adnn.multinomial(adnn.tensor([1.0, 2.0, 3.0]), 5, replacement=False), RuntimeError),
        ]
        for sub_name, fn, exc_type in error_cases:
            case_name = f"multinomial({sub_name})"
            start_time = time.time()
            try:
                with self.assertRaises(exc_type):
                    fn()
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise

        # TN.multinomial 方法形式子用例
        for device in device_list:
            device_name = get_device_name(device)
            case_name = f"TN.multinomial method - 设备:{device_name}"
            start_time = time.time()
            try:
                sm = adnn.tensor(w1, device=device).multinomial(2, replacement=True)
                self.assertEqual(sm.shape, (2,))
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, False, [str(e)])
                    print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise

        # out 参数子用例
        for device in device_list:
            device_name = get_device_name(device)
            case_name = f"multinomial out - 设备:{device_name}"
            start_time = time.time()
            try:
                out_t = adnn.zeros(3, dtype=adnn.int64, device=device)
                ret = adnn.multinomial(adnn.tensor([1.0, 1.0, 1.0], device=device),
                                     3, replacement=True, out=out_t)
                self.assertIs(ret, out_t)
                self.assertEqual(out_t.shape, (3,))
                passed = True
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case_name, passed)
                    print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time_taken:.4f}秒)")
            except Exception as e:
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
    
    print(f"{Colors.HEADER}{Colors.BOLD}===== 开始运行随机函数测试 ====={Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}{Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试框架: adnn vs PyTorch{Colors.ENDC}")
    print()
    
    # 创建测试套件
    test_suite = unittest.TestLoader().loadTestsFromTestCase(TestRandomFunctions)
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=0)  # 禁用默认输出，使用自定义输出
    result = runner.run(test_suite)
    
    # 打印测试统计摘要
    stats.print_summary()
    
    # 根据测试结果设置退出码
    sys.exit(0 if result.wasSuccessful() else 1)
