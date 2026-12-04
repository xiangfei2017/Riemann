import sys
import time
import numpy as np
import unittest
import adnn
import adnn.cuda as cuda

# 检查CUDA是否可用，如果不可用则设置标志
CUDA_AVAILABLE = cuda.is_available()

# 定义色彩常量
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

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

def clear_screen():
    """清屏函数，兼容Windows和Unix系统"""
    import os
    os.system('cls' if os.name == 'nt' else 'clear')

# 全局统计实例
stats = StatisticsCollector()

# 判断是否作为独立脚本运行
IS_RUNNING_AS_SCRIPT = __name__ == "__main__"


class TestCUDAUnit(unittest.TestCase):
    """使用 unittest 框架的 CUDA 测试类（Test 前缀以便 pytest 发现）"""
    
    def setUp(self):
        """测试前的准备工作"""
        if not CUDA_AVAILABLE:
            self.skipTest("CUDA is not available")
        # 获取当前测试方法名
        self.current_test_name = self._testMethodName
        # 如果是独立脚本运行，则开始记录函数统计
        if IS_RUNNING_AS_SCRIPT:
            stats.start_function(self.current_test_name)
            print(f"\n{Colors.HEADER}开始测试: {self.current_test_name}{Colors.ENDC}")
    
    def tearDown(self):
        """测试后的清理工作"""
        # 如果是独立脚本运行，则结束函数统计
        if IS_RUNNING_AS_SCRIPT:
            stats.end_function()
            print(f"{Colors.OKBLUE}测试完成: {self.current_test_name}{Colors.ENDC}")
    
    def test_context_management(self):
        """测试上下文管理功能"""
        try:
            # 定义上下文管理的子用例
            context_test_cases = [
                {
                    "name": "test_nested_context",
                    "description": "测试嵌套上下文管理",
                    "test_func": lambda: self._test_nested_context()
                },
                {
                    "name": "test_multi_device_context",
                    "description": "测试多设备上下文管理",
                    "test_func": lambda: self._test_multi_device_context()
                },
                {
                    "name": "test_context_exception_handling",
                    "description": "测试上下文异常处理",
                    "test_func": lambda: self._test_context_exception_handling()
                },
                {
                    "name": "test_context_device_priority",
                    "description": "测试上下文优先级高于默认设备设置",
                    "test_func": lambda: self._test_context_device_priority()
                },
                {
                    "name": "test_context_overrides_default_device",
                    "description": "测试上下文覆盖与全局默认设备的双向优先级（含CPU上下文覆盖CUDA默认）",
                    "test_func": lambda: self._test_context_overrides_default_device()
                },
                {
                    "name": "test_context_cupy_device_switch",
                    "description": "测试上下文对CuPy当前设备的切换与恢复（含异常退出与无索引解析）",
                    "test_func": lambda: self._test_context_cupy_device_switch()
                }
            ]
            
            # 运行所有上下文管理子用例
            for case in context_test_cases:
                start_time = time.time()
                try:
                    case["test_func"]()
                    passed = True
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case["name"], passed)
                        print(f"测试用例: {case['description']} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                except Exception as e:
                    passed = False
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case["name"], passed, [str(e)])
                        print(f"测试用例: {case['description']} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    raise
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("test_context_management", True)
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("test_context_management", False, [str(e)])
            raise
    
    def _test_nested_context(self):
        """测试嵌套上下文管理（子用例）"""
        with cuda.Device('cuda:0'):
            self.assertEqual(cuda.get_default_device(), 'cuda:0')
            
            with cuda.Device('cpu'):
                self.assertEqual(cuda.get_default_device(), 'cpu')
            
            self.assertEqual(cuda.get_default_device(), 'cuda:0')
    
    def _test_multi_device_context(self):
        """测试多设备上下文管理（子用例）"""
        num_devices = cuda.device_count()
        if num_devices >= 2:
            with cuda.Device('cuda', 0):
                tensor0 = adnn.tensor([1, 2, 3])
                self.assertEqual(tensor0.device.index, 0)

            with cuda.Device('cuda', 1):
                tensor1 = adnn.tensor([4, 5, 6])
                self.assertEqual(tensor1.device.index, 1)
    
    def _test_context_exception_handling(self):
        """测试上下文异常处理（子用例）"""
        original_default_device = cuda.get_default_device()
        
        try:
            with cuda.Device('cuda:0'):
                raise ValueError("测试异常")
        except:
            pass
        
        self.assertEqual(cuda.get_default_device(), original_default_device)
    
    def _test_large_tensor_creation(self):
        """测试大规模张量创建（子用例）"""
        with cuda.Device('cuda:0'):
            tensor = adnn.tensor(np.random.randn(1000, 1000))
            self.assertEqual(tensor.shape, (1000, 1000))
            self.assertEqual(tensor.device.type, 'cuda')

    def test_tensor_to_functions(self):
        """测试张量 to() 函数功能"""
        try:
            # 定义 to() 函数的子用例
            to_test_cases = [
                {
                    "name": "test_tensor_to_device_migration",
                    "description": "测试 TN 张量 to() 函数在 CPU 和 CUDA 之间的迁移",
                    "test_func": lambda: self._test_tensor_to_device_migration()
                },
                {
                    "name": "test_tensor_to_grad_tracking",
                    "description": "测试 TN 张量 to() 迁移后的梯度跟踪功能",
                    "test_func": lambda: self._test_tensor_to_grad_tracking()
                },
                {
                    "name": "test_tensor_to_complex_migration",
                    "description": "测试复数张量的 to() 迁移功能",
                    "test_func": lambda: self._test_tensor_to_complex_migration()
                },
                {
                    "name": "test_tensor_to_parameter_combinations",
                    "description": "测试 TN 张量 to() 函数中 device 参数和 dtype 的各种取值、各种顺序组合",
                    "test_func": lambda: self._test_tensor_to_parameter_combinations()
                },
                {
                    "name": "test_tensor_cpu_function",
                    "description": "测试 TN 张量 cpu() 函数功能",
                    "test_func": lambda: self._test_tensor_cpu_function()
                },
                {
                    "name": "test_tensor_cuda_function",
                    "description": "测试 TN 张量 cuda() 函数功能及不同参数取值",
                    "test_func": lambda: self._test_tensor_cuda_function()
                },
                {
                    "name": "test_tensor_to_non_blocking",
                    "description": "测试 TN 张量 to() 函数 non_blocking 参数的各种取值",
                    "test_func": lambda: self._test_tensor_to_non_blocking()
                },
                {
                    "name": "test_tensor_to_copy",
                    "description": "测试 TN 张量 to() 函数 copy 参数的各种取值",
                    "test_func": lambda: self._test_tensor_to_copy()
                },
                {
                    "name": "test_tensor_to_combined_params",
                    "description": "测试 TN 张量 to() 函数 non_blocking 和 copy 参数组合使用",
                    "test_func": lambda: self._test_tensor_to_combined_params()
                },
                {
                    "name": "test_tensor_to_non_blocking_semantics",
                    "description": "测试 TN 张量 to() 的阻塞/异步语义及跨设备数据一致性",
                    "test_func": lambda: self._test_tensor_to_non_blocking_semantics()
                },
                {
                    "name": "test_tensor_to_argument_edge_cases",
                    "description": "测试 TN 张量 to() 参数解析的边界情况与错误处理",
                    "test_func": lambda: self._test_tensor_to_argument_edge_cases()
                }
            ]
            
            # 运行所有 to() 函数子用例
            for case in to_test_cases:
                start_time = time.time()
                try:
                    case["test_func"]()
                    passed = True
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case["name"], passed)
                        print(f"测试用例: {case['description']} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                except Exception as e:
                    passed = False
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case["name"], passed, [str(e)])
                        print(f"测试用例: {case['description']} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    raise
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("test_tensor_to_functions", True)
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("test_tensor_to_functions", False, [str(e)])
            raise
    
    def _test_tensor_to_device_migration(self):
        """测试 TN 张量 to() 函数在 CPU 和 CUDA 之间的迁移（子用例）"""
        # CPU -> CUDA 迁移测试
        cpu_tensor = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
        cuda_tensor = cpu_tensor.to('cuda:0')
        
        self.assertEqual(cuda_tensor.shape, cpu_tensor.shape)
        self.assertEqual(cuda_tensor.dtype, cpu_tensor.dtype)
        self.assertEqual(cuda_tensor.device.type, 'cuda')
        self.assertEqual(cuda_tensor.device.index, 0)
        self.assertEqual(cuda_tensor.requires_grad, cpu_tensor.requires_grad)
        # is_leaf 属性可能在迁移后变化，因为 to() 会创建新张量
        # self.assertEqual(cuda_tensor.is_leaf, cpu_tensor.is_leaf)
        self.assertTrue(np.allclose(cpu_tensor.detach().array(), cuda_tensor.detach().array()))
        
        # CUDA -> CPU 迁移测试
        with cuda.Device('cuda:0'):
            cuda_tensor = adnn.tensor([4.0, 5.0, 6.0], requires_grad=True)
        cpu_tensor = cuda_tensor.to('cpu')
        
        self.assertEqual(cpu_tensor.shape, cuda_tensor.shape)
        self.assertEqual(cpu_tensor.dtype, cuda_tensor.dtype)
        self.assertEqual(cpu_tensor.device.type, 'cpu')
        self.assertEqual(cpu_tensor.requires_grad, cuda_tensor.requires_grad)
        # self.assertEqual(cpu_tensor.is_leaf, cuda_tensor.is_leaf)
        self.assertTrue(np.allclose(cpu_tensor.detach().array(), cuda_tensor.detach().array()))
    
    def _test_tensor_to_grad_tracking(self):
        """测试 TN 张量 to() 迁移后的梯度跟踪功能（子用例）"""
        # 浮点张量梯度跟踪
        cpu_tensor = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
        cuda_tensor = cpu_tensor.to('cuda:0')
        
        result = cuda_tensor.sum()
        result.backward()
        
        self.assertIsNotNone(cpu_tensor.grad)
        self.assertTrue(np.allclose(cpu_tensor.grad, [1.0, 1.0, 1.0]))
        
        # 复数张量梯度跟踪 - 需要显式提供梯度
        with cuda.Device('cuda:0'):
            cuda_complex = adnn.tensor([1+2j, 3+4j, 5+6j], requires_grad=True)
        cpu_complex = cuda_complex.to('cpu')
        
        result = cpu_complex.sum()
        result.backward(gradient=adnn.tensor(1.0 + 0j))  # 为复数结果提供复梯度
        
        self.assertIsNotNone(cuda_complex.grad)
    
    def _test_tensor_to_complex_migration(self):
        """测试复数张量的 to() 迁移功能（子用例）"""
        # 复数张量 CPU -> CUDA 迁移
        cpu_complex = adnn.tensor([1+2j, 3+4j, 5+6j], dtype=adnn.complex128, requires_grad=True)
        cuda_complex = cpu_complex.to('cuda:0')
        
        self.assertEqual(cuda_complex.device.type, 'cuda')
        self.assertEqual(cuda_complex.dtype, adnn.complex128)
        self.assertTrue(np.allclose(cpu_complex.detach().array(), cuda_complex.detach().array()))
    
    def _test_tensor_to_parameter_combinations(self):
        """测试 TN 张量 to() 函数中 device 参数和 dtype 的各种取值、各种顺序组合（子用例）"""
        # 创建初始张量
        cpu_tensor = adnn.tensor([1.0, 2.0, 3.0], dtype=adnn.float32, device='cpu')
        
        # 测试1: 位置参数 - device在前，dtype在后
        # 1.1 device为字符串
        result1 = cpu_tensor.to('cuda:0', adnn.float64)
        self.assertEqual(result1.device.type, 'cuda')
        self.assertEqual(result1.device.index, 0)
        self.assertEqual(result1.dtype, adnn.float64)
        
        # 1.2 device为整数
        result2 = cpu_tensor.to(0, adnn.int32)
        self.assertEqual(result2.device.type, 'cuda')
        self.assertEqual(result2.device.index, 0)
        self.assertEqual(result2.dtype, adnn.int32)
        
        # 1.3 device为Device对象
        result3 = cpu_tensor.to(adnn.cuda.Device('cuda:0'), adnn.float16)
        self.assertEqual(result3.device.type, 'cuda')
        self.assertEqual(result3.device.index, 0)
        self.assertEqual(result3.dtype, adnn.float16)
        
        # 测试2: 位置参数 - dtype在前，device在后
        # 2.1 device为字符串
        result4 = cpu_tensor.to(adnn.float64, 'cuda:0')
        self.assertEqual(result4.device.type, 'cuda')
        self.assertEqual(result4.device.index, 0)
        self.assertEqual(result4.dtype, adnn.float64)
        
        # 2.2 device为整数
        result5 = cpu_tensor.to(adnn.int32, 0)
        self.assertEqual(result5.device.type, 'cuda')
        self.assertEqual(result5.device.index, 0)
        self.assertEqual(result5.dtype, adnn.int32)
        
        # 2.3 device为Device对象
        result6 = cpu_tensor.to(adnn.float16, adnn.cuda.Device('cuda:0'))
        self.assertEqual(result6.device.type, 'cuda')
        self.assertEqual(result6.device.index, 0)
        self.assertEqual(result6.dtype, adnn.float16)
        
        # 测试3: 关键字参数
        # 3.1 只传device
        result7 = cpu_tensor.to(device='cuda:0')
        self.assertEqual(result7.device.type, 'cuda')
        self.assertEqual(result7.device.index, 0)
        self.assertEqual(result7.dtype, cpu_tensor.dtype)  # 保持原dtype
        
        # 3.2 只传dtype
        result8 = cpu_tensor.to(dtype=adnn.float64)
        self.assertEqual(result8.device, cpu_tensor.device)  # 保持原device
        self.assertEqual(result8.dtype, adnn.float64)
        
        # 3.3 同时传device和dtype，顺序1
        result9 = cpu_tensor.to(device='cuda:0', dtype=adnn.float64)
        self.assertEqual(result9.device.type, 'cuda')
        self.assertEqual(result9.device.index, 0)
        self.assertEqual(result9.dtype, adnn.float64)
        
        # 3.4 同时传device和dtype，顺序2
        result10 = cpu_tensor.to(dtype=adnn.float64, device='cuda:0')
        self.assertEqual(result10.device.type, 'cuda')
        self.assertEqual(result10.device.index, 0)
        self.assertEqual(result10.dtype, adnn.float64)
        
        # 测试4: 从另一个张量复制
        cuda_tensor = adnn.tensor([4.0, 5.0, 6.0], dtype=adnn.float64, device='cuda:0')
        result11 = cpu_tensor.to(cuda_tensor)
        self.assertEqual(result11.device.type, 'cuda')
        self.assertEqual(result11.device.index, 0)
        self.assertEqual(result11.dtype, adnn.float64)
        
        # 测试5: 字符串dtype和字符串device的组合
        result12 = cpu_tensor.to('float64', 'cuda:0')
        self.assertEqual(result12.device.type, 'cuda')
        self.assertEqual(result12.device.index, 0)
        self.assertEqual(result12.dtype, adnn.float64)
    
    def _test_tensor_cpu_function(self):
        """测试 TN 张量 cpu() 函数功能（子用例）"""
        # CUDA -> CPU 迁移测试
        with adnn.cuda.Device('cuda:0'):
            cuda_tensor = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
        
        cpu_tensor = cuda_tensor.cpu()
        
        self.assertEqual(cpu_tensor.shape, cuda_tensor.shape)
        self.assertEqual(cpu_tensor.dtype, cuda_tensor.dtype)
        self.assertEqual(cpu_tensor.device.type, 'cpu')
        self.assertEqual(cpu_tensor.requires_grad, cuda_tensor.requires_grad)
        self.assertTrue(np.allclose(cpu_tensor.detach().array(), cuda_tensor.detach().array()))
        
        # CPU -> CPU 迁移测试（应该返回自身或相同数据的张量）
        cpu_tensor2 = cpu_tensor.cpu()
        self.assertEqual(cpu_tensor2.device.type, 'cpu')
        self.assertTrue(np.allclose(cpu_tensor2.detach().numpy(), cpu_tensor.detach().numpy()))
        
        # 复数张量 CUDA -> CPU 迁移
        with adnn.cuda.Device('cuda:0'):
            cuda_complex = adnn.tensor([1+2j, 3+4j, 5+6j], dtype=adnn.complex128, requires_grad=True)
        
        cpu_complex = cuda_complex.cpu()
        self.assertEqual(cpu_complex.device.type, 'cpu')
        self.assertEqual(cpu_complex.dtype, adnn.complex128)
        self.assertTrue(np.allclose(cpu_complex.detach().array(), cuda_complex.detach().array()))
    
    def _test_tensor_cuda_function(self):
        """测试 TN 张量 cuda() 函数功能及不同参数取值（子用例）"""
        # 创建CPU张量
        cpu_tensor = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
        
        # 测试1: 默认参数（无参数，使用当前设备）
        cuda_tensor1 = cpu_tensor.cuda()
        self.assertEqual(cuda_tensor1.device.type, 'cuda')
        self.assertEqual(cuda_tensor1.shape, cpu_tensor.shape)
        self.assertEqual(cuda_tensor1.dtype, cpu_tensor.dtype)
        self.assertEqual(cuda_tensor1.requires_grad, cpu_tensor.requires_grad)
        self.assertTrue(np.allclose(cuda_tensor1.detach().array(), cpu_tensor.detach().array()))
        
        # 测试2: 整数设备ID参数
        cuda_tensor2 = cpu_tensor.cuda(0)
        self.assertEqual(cuda_tensor2.device.type, 'cuda')
        self.assertEqual(cuda_tensor2.device.index, 0)
        self.assertTrue(np.allclose(cuda_tensor2.detach().array(), cpu_tensor.detach().array()))
        
        # 测试3: 字符串设备名称参数
        cuda_tensor3 = cpu_tensor.cuda('cuda:0')
        self.assertEqual(cuda_tensor3.device.type, 'cuda')
        self.assertEqual(cuda_tensor3.device.index, 0)
        self.assertTrue(np.allclose(cuda_tensor3.detach().array(), cpu_tensor.detach().array()))
        
        # 测试4: 上下文管理器中使用cuda()
        with adnn.cuda.Device('cuda:0'):
            cuda_tensor4 = cpu_tensor.cuda()
            self.assertEqual(cuda_tensor4.device.type, 'cuda')
            self.assertEqual(cuda_tensor4.device.index, 0)  # 应该使用上下文指定的设备
            self.assertTrue(np.allclose(cuda_tensor4.detach().array(), cpu_tensor.detach().array()))
        
        # 测试5: CUDA -> CUDA 迁移（设备相同）
        cuda_tensor5 = cuda_tensor1.cuda()
        self.assertEqual(cuda_tensor5.device.type, 'cuda')
        self.assertEqual(cuda_tensor5.device.index, cuda_tensor1.device.index)
        self.assertTrue(np.allclose(cuda_tensor5.detach().array(), cuda_tensor1.detach().array()))
        
        # 测试6: 复数张量 CPU -> CUDA 迁移
        cpu_complex = adnn.tensor([1+2j, 3+4j, 5+6j], dtype=adnn.complex128, requires_grad=True)
        cuda_complex = cpu_complex.cuda()
        self.assertEqual(cuda_complex.device.type, 'cuda')
        self.assertEqual(cuda_complex.dtype, adnn.complex128)
        self.assertTrue(np.allclose(cuda_complex.detach().array(), cpu_complex.detach().array()))
        
        # 测试7: 带有梯度的运算测试
        with adnn.cuda.Device('cuda:0'):
            x = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True).cuda()
            y = x * 2.
            z = y.sum()
            z.backward()
            self.assertIsNotNone(x.grad)
            # 检查梯度数据，确保可以被numpy处理
            grad_data = x.grad.detach().array()
            self.assertTrue(np.allclose(grad_data, [2.0, 2.0, 2.0]))
        
        # 测试8: 多设备情况下的行为（如果有多个GPU可用）
        if adnn.cuda.device_count() > 1:
            # 测试设备1
            with adnn.cuda.Device('cuda:1'):
                cuda_tensor6 = cpu_tensor.cuda()
                self.assertEqual(cuda_tensor6.device.type, 'cuda')
                self.assertEqual(cuda_tensor6.device.index, 1)
                self.assertTrue(np.allclose(cuda_tensor6.detach().numpy(), cpu_tensor.detach().numpy()))
                
            # 测试显式指定设备1
            cuda_tensor7 = cpu_tensor.cuda(1)
            self.assertEqual(cuda_tensor7.device.type, 'cuda')
            self.assertEqual(cuda_tensor7.device.index, 1)
            self.assertTrue(np.allclose(cuda_tensor7.detach().numpy(), cpu_tensor.detach().numpy()))
    
    def _test_tensor_to_non_blocking(self):
        """测试 TN 张量 to() 函数 non_blocking 参数的各种取值（子用例）"""
        # 创建CPU张量
        cpu_tensor = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
        
        # 测试1: non_blocking=False (默认，同步传输)
        cuda_tensor1 = cpu_tensor.to('cuda', non_blocking=False)
        self.assertEqual(cuda_tensor1.device.type, 'cuda')
        self.assertTrue(np.allclose(cuda_tensor1.detach().array(), cpu_tensor.detach().array()))
        # 同步传输完成后数据已就绪，无需额外同步
        
        # 测试2: non_blocking=True (异步传输)
        cuda_tensor2 = cpu_tensor.to('cuda', non_blocking=True)
        self.assertEqual(cuda_tensor2.device.type, 'cuda')
        # 异步传输后立即同步确保数据就绪
        adnn.cuda.Device('cuda:0').synchronize()
        self.assertTrue(np.allclose(cuda_tensor2.detach().array(), cpu_tensor.detach().array()))
        
        # 测试3: 异步传输 + 数据类型转换
        cpu_tensor_float32 = adnn.tensor([1.0, 2.0, 3.0], dtype=adnn.float32)
        cuda_tensor3 = cpu_tensor_float32.to('cuda', dtype=adnn.float64, non_blocking=True)
        self.assertEqual(cuda_tensor3.device.type, 'cuda')
        self.assertEqual(cuda_tensor3.dtype, adnn.float64)
        adnn.cuda.Device('cuda:0').synchronize()
        self.assertTrue(np.allclose(cuda_tensor3.detach().array(), [1.0, 2.0, 3.0]))
        
        # 测试4: 异步传输功能验证（不严格测试性能，因为小数据量下创建Stream有开销）
        import time
        large_cpu_tensor = adnn.randn(1000, 1000)
        
        # 验证异步传输能正常工作（不抛出异常，数据正确）
        async_result = large_cpu_tensor.to('cuda', non_blocking=True)
        self.assertEqual(async_result.device.type, 'cuda')
        # 同步确保数据就绪后验证数据正确性
        adnn.cuda.Device('cuda:0').synchronize()
        self.assertTrue(np.allclose(async_result.detach().array(), large_cpu_tensor.detach().array()))
        
        # 验证同步传输也能正常工作
        sync_result = large_cpu_tensor.to('cuda', non_blocking=False)
        self.assertEqual(sync_result.device.type, 'cuda')
        self.assertTrue(np.allclose(sync_result.detach().array(), large_cpu_tensor.detach().array()))
    
    def _test_tensor_to_copy(self):
        """测试 TN 张量 to() 函数 copy 参数的各种取值（子用例）"""
        # 创建CPU张量
        cpu_tensor = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
        original_data_ptr = cpu_tensor.detach().numpy().ctypes.data
        
        # 测试1: copy=False (默认，设备和类型相同时返回原张量)
        same_tensor = cpu_tensor.to('cpu', copy=False)
        self.assertIs(same_tensor, cpu_tensor, "copy=False 时应该返回原张量")
        
        # 测试2: copy=True (设备和类型相同时也强制复制)
        copied_tensor = cpu_tensor.to('cpu', copy=True)
        self.assertIsNot(copied_tensor, cpu_tensor, "copy=True 时应该返回新张量")
        self.assertTrue(np.allclose(copied_tensor.detach().numpy(), cpu_tensor.detach().numpy()))
        self.assertNotEqual(copied_tensor.detach().numpy().ctypes.data, original_data_ptr,
                           "copy=True 时数据应该有不同的内存地址")
        
        # 测试3: 类型转换时 copy=True (应该创建新张量)
        dtype_converted = cpu_tensor.to('float64', copy=True)
        self.assertEqual(dtype_converted.dtype, adnn.float64)
        self.assertTrue(np.allclose(dtype_converted.detach().numpy(), cpu_tensor.detach().numpy()))
        
        # 测试4: 设备迁移时 copy 参数的行为
        # 设备迁移总是会创建新张量，copy 参数不影响
        cuda_tensor = cpu_tensor.to('cuda', copy=False)
        self.assertIsNot(cuda_tensor, cpu_tensor)
        self.assertEqual(cuda_tensor.device.type, 'cuda')
        
        # 测试5: 从另一个张量复制 + copy=True
        other = adnn.randn(3, 3, dtype='float64', device='cpu')
        copied_from_other = cpu_tensor.to(other, copy=True)
        self.assertEqual(copied_from_other.dtype, adnn.float64)
        self.assertIsNot(copied_from_other, cpu_tensor)
    
    def _test_tensor_to_combined_params(self):
        """测试 TN 张量 to() 函数 non_blocking 和 copy 参数组合使用（子用例）"""
        # 创建CPU张量
        cpu_tensor = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
        
        # 测试1: non_blocking=True, copy=False (默认copy)
        # 设备迁移，copy参数不影响（总是会创建新张量）
        cuda_tensor1 = cpu_tensor.to('cuda', non_blocking=True, copy=False)
        self.assertEqual(cuda_tensor1.device.type, 'cuda')
        adnn.cuda.Device('cuda:0').synchronize()
        self.assertTrue(np.allclose(cuda_tensor1.detach().array(), cpu_tensor.detach().array()))
        
        # 测试2: non_blocking=True, copy=True
        cuda_tensor2 = cpu_tensor.to('cuda', non_blocking=True, copy=True)
        self.assertEqual(cuda_tensor2.device.type, 'cuda')
        adnn.cuda.Device('cuda:0').synchronize()
        self.assertTrue(np.allclose(cuda_tensor2.detach().array(), cpu_tensor.detach().array()))
        
        # 测试3: 同设备 + copy=True + non_blocking (non_blocking在此无实际作用)
        same_device_copy = cpu_tensor.to('cpu', non_blocking=True, copy=True)
        self.assertIsNot(same_device_copy, cpu_tensor)
        self.assertTrue(np.allclose(same_device_copy.detach().numpy(), cpu_tensor.detach().numpy()))
        
        # 测试4: 复杂场景 - 类型转换 + 设备迁移 + 异步 + 复制
        complex_tensor = adnn.tensor([1+2j, 3+4j], dtype=adnn.complex64)
        result = complex_tensor.to('cuda', dtype=adnn.complex128, non_blocking=True, copy=True)
        self.assertEqual(result.device.type, 'cuda')
        self.assertEqual(result.dtype, adnn.complex128)
        adnn.cuda.Device('cuda:0').synchronize()
        self.assertTrue(np.allclose(result.detach().array(), [1+2j, 3+4j]))
        
        # 测试5: 确保梯度跟踪在参数组合下正常工作
        grad_tensor = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
        cuda_grad = grad_tensor.to('cuda', non_blocking=False, copy=False)
        self.assertTrue(cuda_grad.requires_grad)
        # 测试反向传播
        s = cuda_grad.sum()
        s.backward()
        self.assertIsNotNone(grad_tensor.grad)

    def _test_tensor_to_non_blocking_semantics(self):
        """测试 to() 的阻塞/异步语义及跨设备数据一致性（子用例）"""
        cpu_tensor = adnn.tensor(np.arange(256.0, dtype=np.float32), requires_grad=True)
        expected = cpu_tensor.detach().numpy()

        # non_blocking=False（默认）：返回时拷贝已完成，可直接读取
        blocked = cpu_tensor.to('cuda:0', non_blocking=False)
        self.assertTrue(np.allclose(blocked.detach().array(), expected))

        # non_blocking=True：值正确性由当前流有序性保证，显式同步后校验
        async_tensor = cpu_tensor.to('cuda:0', non_blocking=True)
        cuda.Device('cuda:0').synchronize()
        self.assertTrue(np.allclose(async_tensor.detach().array(), expected))

        # 异步 + dtype 转换 + copy=True
        async_cast = cpu_tensor.to('cuda:0', dtype=adnn.float64, copy=True, non_blocking=True)
        cuda.Device('cuda:0').synchronize()
        self.assertEqual(async_cast.dtype, adnn.float64)
        self.assertTrue(np.allclose(async_cast.detach().array(), expected))

        # 同设备 dtype 转换时 non_blocking 不影响结果
        same_dev = async_cast.to('cuda:0', dtype=adnn.float32, non_blocking=True)
        self.assertEqual(same_dev.device.type, 'cuda')
        self.assertEqual(same_dev.dtype, adnn.float32)
        self.assertTrue(np.allclose(same_dev.detach().array(), expected))

        # 复数 -> 实数 + 跨设备（先取实部再传输）
        cplx = adnn.tensor([1+2j, 3+4j], dtype=adnn.complex128)
        cplx_real = cplx.to('cuda:0', dtype=adnn.float64, non_blocking=False)
        self.assertEqual(cplx_real.dtype, adnn.float64)
        self.assertTrue(np.allclose(cplx_real.detach().array(), [1.0, 3.0]))

        # GPU -> CPU 恒为同步，non_blocking 不生效
        back = blocked.to('cpu', non_blocking=True)
        self.assertEqual(back.device.type, 'cpu')
        self.assertTrue(np.allclose(back.detach().numpy(), expected))

        # 阻塞迁移后可直接反向传播
        blocked.sum().backward()
        self.assertIsNotNone(cpu_tensor.grad)

    def _test_tensor_to_argument_edge_cases(self):
        """测试 to() 参数解析的边界情况与错误处理（子用例）"""
        cpu_tensor = adnn.tensor([1.0, 2.0, 3.0], dtype=adnn.float32)

        # 无参数 / None：保持原 dtype 与 device，直接返回自身
        self.assertIs(cpu_tensor.to(), cpu_tensor)
        self.assertIs(cpu_tensor.to(None), cpu_tensor)

        # dtype 支持字符串、Python 类型和 NumPy dtype
        self.assertEqual(cpu_tensor.to('float64').dtype, adnn.float64)
        self.assertEqual(cpu_tensor.to(np.float64).dtype, adnn.float64)
        self.assertEqual(cpu_tensor.to(np.dtype('int32')).dtype, adnn.int32)

        # device 支持整数索引和 Device 对象
        self.assertEqual(cpu_tensor.to(0).device.index, 0)
        self.assertEqual(cpu_tensor.to(adnn.cuda.Device('cuda:0')).device.index, 0)

        # 位置参数（另一个张量）优先于关键字参数
        other = adnn.tensor([1.0, 2.0], dtype=adnn.float64, device='cuda:0')
        merged = cpu_tensor.to(other, dtype=adnn.int32, device='cpu')
        self.assertEqual(merged.dtype, adnn.float64)
        self.assertEqual(merged.device.type, 'cuda')

        # dtype 与 device 均匹配时返回自身；copy=True 时返回内容相同的副本
        self.assertIs(cpu_tensor.to('cpu', adnn.float32), cpu_tensor)
        copied = cpu_tensor.to('cpu', adnn.float32, copy=True)
        self.assertIsNot(copied, cpu_tensor)
        self.assertTrue(np.allclose(copied.detach().numpy(), cpu_tensor.detach().numpy()))

        # 超过两个位置参数报 TypeError
        with self.assertRaises(TypeError):
            cpu_tensor.to('cpu', adnn.float64, 'cuda:0')

        # type() 复用 to() 的 dtype 分支并保持设备
        typed = cpu_tensor.type(adnn.float64)
        self.assertEqual(typed.dtype, adnn.float64)
        self.assertEqual(typed.device, cpu_tensor.device)
    
    def test_tensor_creation_device_resolution(self):
        """测试张量创建函数在上下文/默认设备下的设备解析"""
        try:
            # 定义设备解析的子用例（与上下文无关的源数据解析用例在test_000_tensor_creation.py中）
            creation_test_cases = [
                {
                    "name": "test_source_device_beats_context",
                    "description": "测试有源数据沿用源设备、不受Device上下文影响",
                    "test_func": lambda: self._test_source_device_beats_context()
                },
                {
                    "name": "test_default_device_for_sourceless_data",
                    "description": "测试无源数据（列表/标量/numpy数组）使用默认设备",
                    "test_func": lambda: self._test_default_device_for_sourceless_data()
                },
                {
                    "name": "test_sumall_device_resolution",
                    "description": "测试sumall无张量参数时使用默认设备",
                    "test_func": lambda: self._test_sumall_device_resolution()
                }
            ]
            
            # 运行所有设备解析子用例
            for case in creation_test_cases:
                start_time = time.time()
                try:
                    case["test_func"]()
                    passed = True
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case["name"], passed)
                        print(f"测试用例: {case['description']} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                except Exception as e:
                    passed = False
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case["name"], passed, [str(e)])
                        print(f"测试用例: {case['description']} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    raise
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("test_tensor_creation_device_resolution", True)
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("test_tensor_creation_device_resolution", False, [str(e)])
            raise
    
    def test_basic_cuda_features(self):
        """测试基本 CUDA 功能"""
        try:
            # 定义基本 CUDA 功能的子用例
            basic_cuda_test_cases = [
                {
                    "name": "test_basic_cuda_functions",
                    "description": "测试基本 CUDA 功能函数",
                    "test_func": lambda: self._test_basic_cuda_functions()
                },
                {
                    "name": "test_default_device_setting",
                    "description": "测试默认设备设置",
                    "test_func": lambda: self._test_default_device_setting()
                },
                {
                    "name": "test_device_class",
                    "description": "测试 Device 类基本功能",
                    "test_func": lambda: self._test_device_class()
                },
                {
                    "name": "test_large_tensor_creation",
                    "description": "测试大规模张量创建",
                    "test_func": lambda: self._test_large_tensor_creation()
                }
            ]
            
            # 运行所有基本 CUDA 功能子用例
            for case in basic_cuda_test_cases:
                start_time = time.time()
                try:
                    case["test_func"]()
                    passed = True
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case["name"], passed)
                        print(f"测试用例: {case['description']} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                except Exception as e:
                    passed = False
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(case["name"], passed, [str(e)])
                        print(f"测试用例: {case['description']} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    raise
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("test_basic_cuda_features", True)
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("test_basic_cuda_features", False, [str(e)])
            raise
    
    def _test_basic_cuda_functions(self):
        """测试基本 CUDA 功能函数（子用例）"""
        # CUDA 可用检查
        self.assertTrue(cuda.is_available(), "CUDA 应该可用")
        
        # 可用设备数量检查
        self.assertGreaterEqual(cuda.device_count(), 1, "至少有一个 CUDA 设备")
        
        # 设备名称检查
        for i in range(cuda.device_count()):
            device_name = cuda.get_device_name(i)
            self.assertGreater(len(device_name), 0, f"设备 {i} 名称不应为空")
        
        # 内存分配和缓存清理检查
        mem_before = cuda.memory_allocated()
        
        # 分配一些内存
        temp_array = np.random.rand(1000, 1000).astype('float32')
        import cupy as cp
        temp_cupy_array = cp.asarray(temp_array)
        mem_after = cuda.memory_allocated()
        
        # 验证内存已分配
        self.assertGreater(mem_after, mem_before, "内存分配失败")
        
        # 清理缓存
        cuda.empty_cache()
        mem_after_clean = cuda.memory_allocated()
    
    def _test_default_device_setting(self):
        """测试默认设备设置（子用例）"""
        # 保存当前默认设备
        original_default = cuda.get_default_device()
        
        try:
            # 设置为 CPU
            cuda.set_default_device('cpu')
            current_default = cuda.get_default_device()
            self.assertEqual(current_default.type, 'cpu', "默认设备应已设置为 CPU")
            
            # 测试默认设备下创建的张量
            cpu_tensor = adnn.tensor([1, 2, 3])
            self.assertEqual(cpu_tensor.device.type, 'cpu', "张量应创建在 CPU 上")
            
            # 设置为 CUDA
            cuda.set_default_device('cuda:0')
            current_default = cuda.get_default_device()
            self.assertEqual(current_default.type, 'cuda', "默认设备应已设置为 CUDA")
            
            # 测试默认设备下创建的张量
            cuda_tensor = adnn.tensor([1, 2, 3])
            self.assertEqual(cuda_tensor.device.type, 'cuda', "张量应创建在 CUDA 上")
            self.assertEqual(cuda_tensor.device.index, 0, "张量应创建在 CUDA:0 上")
        finally:
            # 恢复原始默认设备
            cuda.set_default_device(original_default)
    
    def _test_device_class(self):
        """测试 Device 类基本功能（子用例）"""
        # 创建 CPU 设备对象
        cpu_device = cuda.Device('cpu')
        self.assertEqual(cpu_device.type, 'cpu', "CPU 设备类型不正确")

        # 创建 CUDA 设备对象（使用type和index参数）
        cuda_device = cuda.Device('cuda', 0)
        self.assertEqual(cuda_device.type, 'cuda', "CUDA 设备类型不正确")
        self.assertEqual(cuda_device.index, 0, "CUDA 设备索引不正确")
        
        # 创建 CUDA 设备对象（使用字符串）
        cuda_device2 = cuda.Device('cuda:0')
        self.assertEqual(cuda_device, cuda_device2, "不同方式创建的 CUDA 设备应相同")
        
        # CPU设备的index为None
        self.assertIsNone(cpu_device.index, "CPU设备的index应为None")
        
        # 未指定索引的Device('cuda')应解析为当前真实的CUDA设备
        cuda_device3 = cuda.Device('cuda')
        self.assertEqual(cuda_device3.index, cuda.current_device(),
                         "未指定索引时应使用当前CUDA设备")
        
        # 设备与字符串/整数比较
        self.assertEqual(cuda_device, 'cuda:0')
        self.assertEqual(cuda_device, 0)
        self.assertNotEqual(cuda_device, 'cpu')

    def _test_context_device_priority(self):
        """测试上下文优先级高于默认设备设置（子用例）"""
        # 保存当前默认设备
        original_default = cuda.get_default_device()
        
        try:
            with cuda.Device('cuda:0'):
                # 在 CUDA 上下文中，默认设备应该为 CUDA
                tensor = adnn.tensor([1, 2, 3])
                self.assertEqual(tensor.device.type, 'cuda', "CUDA 上下文中创建的张量应在 CUDA 上")
                
                # 测试上下文优先级高于默认设备设置
                cuda.set_default_device('cpu')
                tensor2 = adnn.tensor([4, 5, 6])
                self.assertEqual(tensor2.device.type, 'cuda', "上下文优先级应高于默认设备设置")
        finally:
            # 恢复原始默认设备
            cuda.set_default_device(original_default)
    
    def _test_context_overrides_default_device(self):
        """测试上下文覆盖与全局默认设备的双向优先级（子用例）"""
        # 保存当前默认设备
        original_default = cuda.get_default_device()
        
        try:
            # 场景1: CUDA上下文优先于全局默认CPU（正向）
            cuda.set_default_device('cpu')
            with cuda.Device('cuda:0'):
                self.assertEqual(str(cuda.get_default_device()), 'cuda:0')
                t1 = adnn.tensor([1, 2, 3])
                self.assertEqual(t1.device.type, 'cuda', "CUDA上下文应覆盖全局默认CPU")
            
            # 场景2: CPU上下文优先于全局默认CUDA（反向，与torch对齐）
            cuda.set_default_device('cuda:0')
            with cuda.Device('cpu'):
                self.assertEqual(str(cuda.get_default_device()), 'cpu')
                t2 = adnn.tensor([1, 2, 3])
                self.assertEqual(t2.device.type, 'cpu', "CPU上下文应覆盖全局默认CUDA")
                t3 = adnn.zeros(3)
                self.assertEqual(t3.device.type, 'cpu', "上下文内无源创建函数应使用上下文设备")
            
            # 退出上下文后恢复全局默认
            self.assertEqual(cuda.get_default_device().type, 'cuda')
            
            # 场景3: 上下文内修改全局默认不影响当前上下文覆盖
            cuda.set_default_device('cpu')
            with cuda.Device('cuda:0'):
                cuda.set_default_device('cpu')
                self.assertEqual(str(cuda.get_default_device()), 'cuda:0',
                                 "上下文覆盖不应被上下文内的set_default_device修改")
            # 退出后返回上下文内修改过的全局默认
            self.assertEqual(cuda.get_default_device().type, 'cpu')
        finally:
            cuda.set_default_device(original_default)
    
    def _test_context_cupy_device_switch(self):
        """测试上下文对CuPy当前设备的切换与恢复（子用例）"""
        original_cupy_device = cuda.current_device()
        
        try:
            # 进入上下文后CuPy当前设备被切换
            with cuda.Device('cuda:0'):
                self.assertEqual(cuda.current_device(), 0, "进入CUDA上下文后CuPy当前设备应切换")
                
                # 无索引的Device('cuda')应解析为当前真实的CUDA设备
                dev = cuda.Device('cuda')
                self.assertEqual(dev.index, 0, "未指定索引的Device('cuda')应使用当前CUDA设备")
            
            # 正常退出后恢复
            self.assertEqual(cuda.current_device(), original_cupy_device,
                             "退出上下文后CuPy当前设备应恢复")
            
            # 异常退出后同样恢复
            try:
                with cuda.Device('cuda:0'):
                    raise ValueError("测试异常")
            except ValueError:
                pass
            self.assertEqual(cuda.current_device(), original_cupy_device,
                             "异常退出后CuPy当前设备应恢复")
        finally:
            cuda.set_device(original_cupy_device)
    
    def _test_source_device_beats_context(self):
        """测试有源数据沿用源设备、不受Device上下文影响（子用例）"""
        import cupy as cp
        
        with cuda.Device('cuda:0'):
            src = adnn.tensor([1.0, 2.0], dtype=adnn.float32)
        
        # CPU上下文内的GPU张量输入仍沿用源设备（与torch对齐）
        with cuda.Device('cpu'):
            t1 = adnn.tensor(src)
            self.assertEqual(t1.device.type, 'cuda', "tensor(TN) 应沿用源设备，不受上下文影响")
            t2 = adnn.as_tensor(src)
            self.assertEqual(t2.device.type, 'cuda', "as_tensor(TN) 应沿用源设备，不受上下文影响")
            
            # cupy数组同理
            arr = cp.array([3.0, 4.0], dtype=cp.float32)
            t3 = adnn.tensor(arr)
            self.assertEqual(t3.device.type, 'cuda', "tensor(cupy数组) 应沿用其所在设备，不受上下文影响")
    
    def _test_default_device_for_sourceless_data(self):
        """测试无源数据（列表/标量/numpy数组）使用默认设备（子用例）"""
        original_default = cuda.get_default_device()
        
        try:
            cuda.set_default_device('cuda:0')
            
            # 列表、numpy数组等无源数据走默认设备
            t1 = adnn.tensor([1, 2, 3])
            self.assertEqual(t1.device.type, 'cuda', "列表数据应创建在默认设备上")
            t2 = adnn.tensor(np.array([1.0, 2.0]))
            self.assertEqual(t2.device.type, 'cuda', "numpy数组应迁移到默认设备")
            t3 = adnn.zeros(3)
            self.assertEqual(t3.device.type, 'cuda', "zeros应创建在默认设备上")
            
            # 上下文覆盖全局默认
            with cuda.Device('cpu'):
                t4 = adnn.tensor([1, 2, 3])
                self.assertEqual(t4.device.type, 'cpu', "上下文内的无源数据应使用上下文设备")
        finally:
            cuda.set_default_device(original_default)
    
    def _test_sumall_device_resolution(self):
        """测试sumall无张量参数时使用默认设备（子用例）"""
        original_default = cuda.get_default_device()
        
        try:
            cuda.set_default_device('cuda:0')
            
            # 无张量参数：使用默认设备
            s = adnn.sumall(1, 2, 3)
            self.assertEqual(s.device.type, 'cuda', "sumall无张量参数时应使用默认设备")
            
            # 上下文覆盖默认设备
            with cuda.Device('cpu'):
                s2 = adnn.sumall(1.0, 2.0)
                self.assertEqual(s2.device.type, 'cpu', "上下文内sumall应使用上下文设备")
            
            # 有张量参数：使用第一个张量的设备
            t = adnn.tensor([1.0, 2.0], device='cpu')
            s3 = adnn.sumall(t, 1)
            self.assertEqual(s3.device.type, 'cpu', "sumall有张量参数时应使用张量的设备")
        finally:
            cuda.set_default_device(original_default)

if __name__ == "__main__":
    # 清屏
    clear_screen()
    
    # 检查CUDA是否可用
    if not CUDA_AVAILABLE:
        print(f"{Colors.WARNING}警告: CUDA 不可用，无法运行 CUDA 测试{Colors.ENDC}")
        sys.exit(0)
    
    # 设置为独立脚本运行模式
    IS_RUNNING_AS_SCRIPT = True
    
    print(f"{Colors.HEADER}{Colors.BOLD}===== 开始运行 CUDA 功能测试 ====={Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}{Colors.ENDC}")
    print()
    
    # 创建测试套件
    test_suite = unittest.TestLoader().loadTestsFromTestCase(TestCUDAUnit)
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=0)  # 禁用默认输出，使用自定义输出
    result = runner.run(test_suite)
    
    # 打印测试统计摘要
    stats.print_summary()
    
    # 根据测试结果设置退出码
    sys.exit(0 if result.wasSuccessful() else 1)
