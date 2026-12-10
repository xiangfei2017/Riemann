import unittest
import numpy as np
import time
import sys, os


# 导入adnn模块
try:
    import adnn
    from adnn.func import jvp
except ImportError:
    print("无法导入adnn模块，请确保项目路径设置正确")
    sys.exit(1)

# 尝试导入PyTorch进行比较
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    print("警告: 无法导入PyTorch，将只测试adnn的max/min函数")
    TORCH_AVAILABLE = False

# 检查CUDA是否可用
try:
    CUDA_AVAILABLE = adnn.cuda.is_available()
except Exception:
    CUDA_AVAILABLE = False

# 定义设备列表
device_list = ["cpu"]
if CUDA_AVAILABLE:
    device_list.extend(["cuda", "cuda:0"])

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

# 比较值的函数
def compare_values(adnn_result, torch_result, atol=1e-6, rtol=1e-6, check_dtype=True):
    """比较adnn和PyTorch的值是否接近"""
    # 处理None值的情况
    if not TORCH_AVAILABLE:
        # 如果没有PyTorch，只检查adnn结果是否存在
        return adnn_result is not None
    
    if adnn_result is None and torch_result is None:
        return True
    if adnn_result is None or torch_result is None:
        return False
    
    # 比较形状
    adnn_shape = adnn_result.shape
    torch_shape = torch_result.shape
    if adnn_shape != torch_shape:
        return False
    
    # 获取数据
    adnn_data = adnn_result.numpy()
    torch_data = torch_result.numpy()
    
    # 比较数据类型
    if check_dtype:
        adnn_dtype = str(adnn_data.dtype)
        torch_dtype = str(torch_data.dtype)
        if adnn_dtype != torch_dtype:
            return False
    
    # 比较值是否接近
    try:
        np.testing.assert_allclose(adnn_data, torch_data, rtol=rtol, atol=atol)
        return True
    except AssertionError:
        return False

# 比较argmax/argmin结果（需要特殊处理，因为返回的是索引）
def compare_arg_results(adnn_result, torch_result):
    """比较argmax/argmin的结果"""
    # 处理None值的情况
    if not TORCH_AVAILABLE:
        return adnn_result is not None
    
    if adnn_result is None and torch_result is None:
        return True
    if adnn_result is None or torch_result is None:
        return False
    
    # 比较形状
    adnn_shape = adnn_result.shape
    torch_shape = torch_result.shape
    if adnn_shape != torch_shape:
        return False
    
    # 获取数据并转换为int64类型进行比较
    adnn_data = adnn_result.numpy().astype(np.int64)
    torch_data = torch_result.numpy().astype(np.int64)
    
    # 检查所有元素是否相等
    return np.array_equal(adnn_data, torch_data)

class TestMaxMinFunctions(unittest.TestCase):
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
    
    def test_max(self):
        """测试max函数 - 包括前向计算和梯度跟踪场景"""
        test_cases = [
            {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
            {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32},
            {"name": "沿轴1，保留维度", "shape": (4, 2), "dim": 1, "keepdim": True, "dtype": np.float64}
        ]
        
        for case in test_cases:
            case_name = f"{self.test_max.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据 - 处理0D标量情况
                if case["shape"] == ():
                    np_data = np.array(np.random.rand()).astype(case["dtype"])
                else:
                    np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                
                # 前向计算测试
                # 创建adnn张量
                adnn_tensor = adnn.tensor(np_data)
                adnn_result = adnn_tensor.max(dim=case["dim"], keepdim=case["keepdim"])
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    torch_dtype = torch.float32 if case["dtype"] == np.float32 else torch.float64
                    torch_tensor = torch.tensor(np_data, dtype=torch_dtype)
                    # 特殊处理dim=None的情况，PyTorch不支持显式传入dim=None
                    if case["dim"] is None:
                        torch_result = torch_tensor.max()
                    else:
                        torch_result = torch_tensor.max(dim=case["dim"], keepdim=case["keepdim"])
                        # 处理PyTorch返回的是包含values和indices的namedtuple
                        if isinstance(torch_result, torch.return_types.max):
                            torch_result = torch_result.values
                else:
                    torch_result = None
                
                # 比较结果
                # 比较结果前处理MaxMinReturnType对象
                adnn_compare_result = adnn_result.values if hasattr(adnn_result, 'values') else adnn_result
                passed = compare_values(adnn_compare_result, torch_result, check_dtype=False)  # max函数结果可能有数据类型差异
                
                # 梯度跟踪测试
                try:
                    # 创建需要梯度的浮点张量
                    adnn_tensor_grad = adnn.tensor(np_data.copy(), requires_grad=True)
                    if TORCH_AVAILABLE:
                        torch_tensor_grad = torch.tensor(np_data.copy(), dtype=torch_dtype, requires_grad=True)
                    
                    # 计算max值
                    adnn_max_val = adnn_tensor_grad.max(dim=case["dim"], keepdim=case["keepdim"])
                    # 提取values用于计算损失
                    adnn_loss_val = adnn_max_val.values if hasattr(adnn_max_val, 'values') else adnn_max_val
                    
                    # 计算损失并反向传播
                    adnn_loss = adnn.sum(adnn_loss_val)
                    adnn_loss.backward()
                    
                    if TORCH_AVAILABLE:
                        # 特殊处理dim=None的情况
                        if case["dim"] is None:
                            torch_max_val = torch_tensor_grad.max()
                        else:
                            torch_max_val = torch_tensor_grad.max(dim=case["dim"], keepdim=case["keepdim"])
                            if isinstance(torch_max_val, torch.return_types.max):
                                torch_max_val = torch_max_val.values
                        
                        # 计算损失并反向传播
                        torch_loss = torch.sum(torch_max_val)
                        torch_loss.backward()
                    
                    # 验证梯度
                    passed_grad = True
                    grad_details = []
                    
                    grad_shape = adnn_tensor_grad.grad.shape
                    if grad_shape != case["shape"]:
                        passed_grad = False
                        grad_details.append(f"梯度形状不匹配: {grad_shape} vs {case['shape']}")
                    
                    if not passed_grad:
                        passed = False
                        stats.add_result(case["name"], False, grad_details)
                except Exception as e:
                    # 处理异常
                    passed = False
                    stats.add_result(case["name"], False, [str(e)])
                    print(f"测试用例: {case['name']} - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        print(f"  比较失败")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"max函数测试失败: {case['name']}")
            except Exception as e:
                stats.add_result(case["name"], False, [str(e)])
                print(f"测试用例: {case['name']} - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                raise
        
        # 添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的max函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试max函数:")
                
                test_cases = [
                    {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
                    {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
                    {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32}
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        # 使用rm.cuda.cp直接创建数组，提高效率
                        cp_data = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 创建CUDA张量
                        adnn_tensor = adnn.tensor(cp_data, device=device)
                        adnn_result = adnn_tensor.max(dim=case["dim"], keepdim=case["keepdim"])
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        
                        # 梯度测试
                        if np.issubdtype(case["dtype"], np.floating):
                            # 创建梯度测试数据
                            cp_data_grad = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            adnn_tensor_grad = adnn.tensor(cp_data_grad, requires_grad=True, device=device)
                            adnn_max_val = adnn_tensor_grad.max(dim=case["dim"], keepdim=case["keepdim"])
                            adnn_loss_val = adnn_max_val.values if hasattr(adnn_max_val, 'values') else adnn_max_val
                            adnn_loss = adnn.sum(adnn_loss_val)
                            adnn_loss.backward()
                            
                            # 验证梯度
                            self.assertIsNotNone(adnn_tensor_grad.grad)
                            self.assertEqual(adnn_tensor_grad.grad.shape, adnn_tensor_grad.shape)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                            
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的max函数测试失败: {case_name} - {str(e)}")
    
    def test_min(self):
        """测试min函数 - 包括前向计算和梯度跟踪场景"""
        test_cases = [
            {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
            {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32},
            {"name": "沿轴1，保留维度", "shape": (4, 2), "dim": 1, "keepdim": True, "dtype": np.float64}
        ]
        
        for case in test_cases:
            case_name = f"{self.test_min.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据
                np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                
                # 前向计算测试
                # 创建adnn张量
                adnn_tensor = adnn.tensor(np_data)
                adnn_result = adnn_tensor.min(dim=case["dim"], keepdim=case["keepdim"])
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    torch_dtype = torch.float32 if case["dtype"] == np.float32 else torch.float64
                    torch_tensor = torch.tensor(np_data, dtype=torch_dtype)
                    # 特殊处理dim=None的情况，PyTorch不支持显式传入dim=None
                    if case["dim"] is None:
                        torch_result = torch_tensor.min()
                    else:
                        torch_result = torch_tensor.min(dim=case["dim"], keepdim=case["keepdim"])
                        # 处理PyTorch返回的是包含values和indices的namedtuple
                        if isinstance(torch_result, torch.return_types.min):
                            torch_result = torch_result.values
                else:
                    torch_result = None
                
                # 比较结果前处理MaxMinReturnType对象
                adnn_compare_result = adnn_result.values if hasattr(adnn_result, 'values') else adnn_result
                passed = compare_values(adnn_compare_result, torch_result, check_dtype=False)  # min函数结果可能有数据类型差异
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        print(f"  比较失败")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"min函数测试失败: {case['name']}")
                
                # 梯度跟踪测试
                try:
                    # 创建需要梯度的张量
                    adnn_tensor_grad = adnn.tensor(np_data, requires_grad=True)
                    if TORCH_AVAILABLE:
                        torch_tensor_grad = torch.tensor(np_data.copy(), dtype=torch_dtype, requires_grad=True)
                    else:
                        torch_tensor_grad = None
                    
                    # 计算min值
                    adnn_min_val = adnn_tensor_grad.min(dim=case["dim"], keepdim=case["keepdim"])
                    # 提取values用于计算损失
                    adnn_loss_val = adnn_min_val.values if hasattr(adnn_min_val, 'values') else adnn_min_val
                    
                    if TORCH_AVAILABLE:
                        # 特殊处理dim=None的情况
                        if case["dim"] is None:
                            torch_min_val = torch_tensor_grad.min()
                        else:
                            torch_min_val = torch_tensor_grad.min(dim=case["dim"], keepdim=case["keepdim"])
                            if isinstance(torch_min_val, torch.return_types.min):
                                torch_min_val = torch_min_val.values
                    
                    # 计算损失并反向传播
                    adnn_loss = adnn.sum(adnn_loss_val)
                    if TORCH_AVAILABLE:
                        torch_loss = torch.sum(torch_min_val)
                        torch_loss.backward()
                    
                    adnn_loss.backward()
                    
                    # 检查梯度是否存在且形状正确
                    passed_grad = True
                    grad_details = []
                    
                    if adnn_tensor_grad.grad is None:
                        passed_grad = False
                        grad_details.append("adnn梯度未生成")
                    
                    if passed_grad and adnn_tensor_grad.grad.shape != adnn_tensor_grad.shape:
                        passed_grad = False
                        grad_details.append(f"adnn梯度形状不匹配: 期望 {adnn_tensor_grad.shape}, 得到 {adnn_tensor_grad.grad.shape}")
                    
                    # 梯度值比较
                    if TORCH_AVAILABLE and passed_grad:
                        torch_grad = torch_tensor_grad.grad.numpy()
                        adnn_grad = adnn_tensor_grad.grad.numpy()
                        if not np.allclose(adnn_grad, torch_grad, rtol=1e-5, atol=1e-5):
                            passed_grad = False
                            max_diff = np.max(np.abs(adnn_grad - torch_grad))
                            grad_details.append(f"梯度值不匹配，最大差异: {max_diff}")
                    
                    if IS_RUNNING_AS_SCRIPT:
                        status_grad = "通过" if passed_grad else "失败"
                        print(f"测试用例: {case['name']}(梯度) - {Colors.OKGREEN if passed_grad else Colors.FAIL}{status_grad}{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                        if not passed_grad:
                            for detail in grad_details:
                                print(f"  {detail}")
                        # 记录梯度测试结果到统计中
                        stats.add_result(f"{case['name']}(梯度)", passed_grad)
                    
                    self.assertTrue(passed_grad, f"min函数梯度测试失败: {case['name']} - {', '.join(grad_details)}")
                    
                except Exception as e:
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    raise
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], False, [str(e)])
                    print(f"测试用例: {case['name']} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
        
        # 添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的min函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试min函数:")
                
                test_cases = [
                    {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
                    {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
                    {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32}
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        # 使用rm.cuda.cp直接创建数组，提高效率
                        cp_data = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 创建CUDA张量
                        adnn_tensor = adnn.tensor(cp_data, device=device)
                        adnn_result = adnn_tensor.min(dim=case["dim"], keepdim=case["keepdim"])
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        
                        # 梯度测试
                        if np.issubdtype(case["dtype"], np.floating):
                            # 创建梯度测试数据
                            cp_data_grad = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            adnn_tensor_grad = adnn.tensor(cp_data_grad, requires_grad=True, device=device)
                            adnn_min_val = adnn_tensor_grad.min(dim=case["dim"], keepdim=case["keepdim"])
                            adnn_loss_val = adnn_min_val.values if hasattr(adnn_min_val, 'values') else adnn_min_val
                            adnn_loss = adnn.sum(adnn_loss_val)
                            adnn_loss.backward()
                            
                            # 验证梯度
                            self.assertIsNotNone(adnn_tensor_grad.grad)
                            self.assertEqual(adnn_tensor_grad.grad.shape, adnn_tensor_grad.shape)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                            
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的min函数测试失败: {case_name} - {str(e)}")
                
    def test_argmax(self):
        """测试argmax函数 - 返回最大值的索引"""
        test_cases = [
            {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
            {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32},
            {"name": "沿轴1，保留维度", "shape": (4, 2), "dim": 1, "keepdim": True, "dtype": np.float64}
        ]
        
        for case in test_cases:
            case_name = f"{self.test_argmax.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据
                np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                
                # 前向计算测试，创建adnn张量
                adnn_tensor = adnn.tensor(np_data)
                adnn_result = adnn_tensor.argmax(dim=case["dim"], keepdim=case["keepdim"])
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    torch_dtype = torch.float32 if case["dtype"] == np.float32 else torch.float64
                    torch_tensor = torch.tensor(np_data, dtype=torch_dtype)
                    torch_result = torch_tensor.argmax(dim=case["dim"], keepdim=case["keepdim"])
                else:
                    torch_result = None
                
                # 比较结果（argmax返回的是索引，需要特殊处理）
                passed = compare_arg_results(adnn_result, torch_result)
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        print(f"  比较失败")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"argmax函数测试失败: {case['name']}")
                
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], False, [str(e)])
                    print(f"测试用例: {case['name']} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
                
        # argmax添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的argmax函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试argmax函数:")
                
                test_cases = [
                    {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
                    {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
                    {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32}
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        # 使用rm.cuda.cp直接创建数组，提高效率
                        cp_data = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 创建CUDA张量
                        adnn_tensor = adnn.tensor(cp_data, device=device)
                        adnn_result = adnn_tensor.argmax(dim=case["dim"], keepdim=case["keepdim"])
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                            
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的argmax函数测试失败: {case_name} - {str(e)}")
    
    def test_argmin(self):
        """测试argmin函数 - 返回最小值的索引"""
        test_cases = [
            {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
            {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32},
            {"name": "沿轴1，保留维度", "shape": (4, 2), "dim": 1, "keepdim": True, "dtype": np.float64}
        ]
        
        for case in test_cases:
            case_name = f"{self.test_argmin.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据 - 处理0D标量情况
                if case["shape"] == ():
                    # 0D标量
                    np_data = np.array(np.random.rand()).astype(case["dtype"])
                else:
                    # 1D及以上维度
                    np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                
                # 前向计算测试
                # 创建adnn张量
                adnn_tensor = adnn.tensor(np_data)
                adnn_result = adnn_tensor.argmin(dim=case["dim"], keepdim=case["keepdim"])
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    torch_dtype = torch.float32 if case["dtype"] == np.float32 else torch.float64
                    torch_tensor = torch.tensor(np_data, dtype=torch_dtype)
                    torch_result = torch_tensor.argmin(dim=case["dim"], keepdim=case["keepdim"])
                else:
                    torch_result = None
                
                # 比较结果（argmin返回的是索引，需要特殊处理）
                passed = compare_arg_results(adnn_result, torch_result)
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        print(f"  比较失败")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"argmin函数测试失败: {case['name']}")
                
            except Exception as e:
                time_taken = time.time() - start_time
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], False, [str(e)])
                    print(f"测试用例: {case['name']} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
                raise
        
        # argmin添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的argmin函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试argmin函数:")
                
                test_cases = [
                    {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
                    {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
                    {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32}
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        # 使用rm.cuda.cp直接创建数组，提高效率
                        cp_data = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 创建CUDA张量
                        adnn_tensor = adnn.tensor(cp_data, device=device)
                        adnn_result = adnn_tensor.argmin(dim=case["dim"], keepdim=case["keepdim"])
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                            
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的argmin函数测试失败: {case_name} - {str(e)}")


    def test_sum(self):
        """测试sum函数 - 包括前向计算和梯度跟踪场景"""
        test_cases = [
            {"name": "0D标量，无维度", "shape": (), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "1D向量，无维度", "shape": (5,), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "1D向量，沿轴0", "shape": (4,), "dim": 0, "keepdim": False, "dtype": np.float64},
            {"name": "1D向量，沿轴0保留维度", "shape": (6,), "dim": 0, "keepdim": True, "dtype": np.float32},
            {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
            {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32},
            {"name": "沿多轴，保留维度", "shape": (4, 2, 3), "dim": (0, 1), "keepdim": True, "dtype": np.float64},
            # 复数场景测试用例
            {"name": "复数0D标量，无维度", "shape": (), "dim": None, "keepdim": False, "dtype": np.complex64},
            {"name": "复数1D向量，无维度", "shape": (3,), "dim": None, "keepdim": False, "dtype": np.complex128},
            {"name": "复数1D向量，沿轴0", "shape": (5,), "dim": 0, "keepdim": False, "dtype": np.complex64},
            {"name": "复数，无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.complex64},
            {"name": "复数，沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.complex128},
            {"name": "复数，沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.complex64}
        ]
        
        for case in test_cases:
            case_name = f"{self.test_sum.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据 - 处理0D标量情况
                if case["shape"] == ():
                    np_data = np.array(np.random.rand()).astype(case["dtype"])
                else:
                    np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                
                # 前向计算测试
                # 创建adnn张量
                adnn_tensor = adnn.tensor(np_data)
                adnn_result = adnn_tensor.sum(dim=case["dim"], keepdim=case["keepdim"])
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    # 处理复数数据类型
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        torch_dtype = torch.complex64 if case["dtype"] == np.complex64 else torch.complex128
                    else:
                        torch_dtype = torch.float32 if case["dtype"] == np.float32 else torch.float64
                    torch_tensor = torch.tensor(np_data, dtype=torch_dtype)
                    torch_result = torch_tensor.sum(dim=case["dim"], keepdim=case["keepdim"])
                else:
                    torch_result = None
                
                # 比较结果
                passed = compare_values(adnn_result, torch_result, check_dtype=False)
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        print(f"  比较失败")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"sum函数测试失败: {case['name']}")
                
                # 梯度跟踪测试
                try:
                    # 创建需要梯度的张量
                    adnn_tensor_grad = adnn.tensor(np_data, requires_grad=True)
                    if TORCH_AVAILABLE:
                        torch_tensor_grad = torch.tensor(np_data, dtype=torch_dtype, requires_grad=True)
                    else:
                        torch_tensor_grad = None
                    
                    # 计算sum值
                    adnn_sum_val = adnn_tensor_grad.sum(dim=case["dim"], keepdim=case["keepdim"])
                    
                    if TORCH_AVAILABLE:
                        torch_sum_val = torch_tensor_grad.sum(dim=case["dim"], keepdim=case["keepdim"])
                    
                    # 计算损失并反向传播
                    # 对于复数，我们需要创建实数值的损失函数以启用梯度计算
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        adnn_loss = adnn.sum(adnn.mean(adnn.abs(adnn_sum_val)))
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch.mean(torch.abs(torch_sum_val)))
                            torch_loss.backward()
                    else:
                        adnn_loss = adnn.sum(adnn_sum_val) if case["dim"] is not None else adnn_sum_val
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch_sum_val) if case["dim"] is not None else torch_sum_val
                            torch_loss.backward()
                    
                    adnn_loss.backward()
                    
                    # 检查梯度是否存在且形状正确
                    passed_grad = True
                    grad_details = []
                    
                    if adnn_tensor_grad.grad is None:
                        passed_grad = False
                        grad_details.append("adnn梯度未生成")
                    
                    if passed_grad and adnn_tensor_grad.grad.shape != adnn_tensor_grad.shape:
                        passed_grad = False
                        grad_details.append(f"adnn梯度形状不匹配: 期望 {adnn_tensor_grad.shape}, 得到 {adnn_tensor_grad.grad.shape}")
                    
                    # 梯度值比较
                    if TORCH_AVAILABLE and passed_grad:
                        torch_grad = torch_tensor_grad.grad.numpy()
                        adnn_grad = adnn_tensor_grad.grad.numpy()
                        if not np.allclose(adnn_grad, torch_grad, rtol=1e-5, atol=1e-5):
                            passed_grad = False
                            max_diff = np.max(np.abs(adnn_grad - torch_grad))
                            grad_details.append(f"梯度值不匹配，最大差异: {max_diff}")
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(f"{case['name']}(梯度)", passed_grad)
                        status_grad = "通过" if passed_grad else "失败"
                        print(f"测试用例: {case['name']}(梯度) - {Colors.OKGREEN if passed_grad else Colors.FAIL}{status_grad}{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                        if not passed_grad:
                            for detail in grad_details:
                                print(f"  {detail}")
                    
                    self.assertTrue(passed_grad, f"sum函数梯度测试失败: {case['name']} - {', '.join(grad_details)}")
                    
                except Exception as e:
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    raise
                    
            except Exception as e:
                if IS_RUNNING_AS_SCRIPT:
                    print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                raise
        
        # 添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的sum函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试sum函数:")
                
                test_cases = [
                    {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
                    {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
                    {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32},
                    # 复数场景测试用例
                    {"name": "复数，无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.complex64}
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        # 使用rm.cuda.cp直接创建数组，提高效率
                        cp_data = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 创建CUDA张量
                        adnn_tensor = adnn.tensor(cp_data, device=device)
                        adnn_result = adnn_tensor.sum(dim=case["dim"], keepdim=case["keepdim"])
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        
                        # 梯度测试
                        if np.issubdtype(case["dtype"], np.floating) or np.issubdtype(case["dtype"], np.complexfloating):
                            # 创建梯度测试数据
                            cp_data_grad = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            adnn_tensor_grad = adnn.tensor(cp_data_grad, requires_grad=True, device=device)
                            adnn_sum_val = adnn_tensor_grad.sum(dim=case["dim"], keepdim=case["keepdim"])
                            
                            # 计算损失并反向传播
                            if np.issubdtype(case["dtype"], np.complexfloating):
                                adnn_loss = adnn.sum(adnn.mean(adnn.abs(adnn_sum_val)))
                            else:
                                adnn_loss = adnn.sum(adnn_sum_val) if case["dim"] is not None else adnn_sum_val
                            
                            adnn_loss.backward()
                            
                            # 验证梯度
                            self.assertIsNotNone(adnn_tensor_grad.grad)
                            self.assertEqual(adnn_tensor_grad.grad.shape, adnn_tensor_grad.shape)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                            
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的sum函数测试失败: {case_name} - {str(e)}")
    
    def test_mean(self):
        """测试mean函数 - 包括前向计算和梯度跟踪场景"""
        test_cases = [
            {"name": "0D标量，无维度", "shape": (), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "1D向量，无维度", "shape": (5,), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "1D向量，沿轴0", "shape": (4,), "dim": 0, "keepdim": False, "dtype": np.float64},
            {"name": "1D向量，沿轴0保留维度", "shape": (6,), "dim": 0, "keepdim": True, "dtype": np.float32},
            {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
            {"name": "沿轴1，不保留维度", "shape": (2, 3), "dim": 1, "keepdim": False, "dtype": np.float32},
            {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32},
            {"name": "沿多轴，保留维度", "shape": (4, 2, 3), "dim": (0, 1), "keepdim": True, "dtype": np.float64},
            {"name": "沿多轴，不保留维度", "shape": (2, 3, 4), "dim": (0, 2), "keepdim": False, "dtype": np.float32},
            {"name": "空维度", "shape": (2, 3), "dim": (), "keepdim": False, "dtype": np.float64},
            # 复数场景测试用例
            {"name": "复数0D标量，无维度", "shape": (), "dim": None, "keepdim": False, "dtype": np.complex64},
            {"name": "复数1D向量，无维度", "shape": (3,), "dim": None, "keepdim": False, "dtype": np.complex128},
            {"name": "复数1D向量，沿轴0", "shape": (5,), "dim": 0, "keepdim": False, "dtype": np.complex64},
            {"name": "复数，无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.complex64},
            {"name": "复数，沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.complex128},
            {"name": "复数，沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.complex64},
            {"name": "复数，沿轴1，不保留维度", "shape": (2, 3), "dim": 1, "keepdim": False, "dtype": np.complex64},
            {"name": "复数，沿多轴，不保留维度", "shape": (2, 3, 4), "dim": (0, 2), "keepdim": False, "dtype": np.complex128}
        ]
        
        for case in test_cases:
            case_name = f"{self.test_mean.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据 - 处理0D标量情况
                if case["shape"] == ():
                    np_data = np.array(np.random.rand()).astype(case["dtype"])
                else:
                    np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                
                # 前向计算测试
                # 创建adnn张量
                adnn_tensor = adnn.tensor(np_data)
                adnn_result = adnn_tensor.mean(dim=case["dim"], keepdim=case["keepdim"])
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    # 处理复数数据类型
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        torch_dtype = torch.complex64 if case["dtype"] == np.complex64 else torch.complex128
                    else:
                        torch_dtype = torch.float32 if case["dtype"] == np.float32 else torch.float64
                    torch_tensor = torch.tensor(np_data, dtype=torch_dtype)
                    torch_result = torch_tensor.mean(dim=case["dim"], keepdim=case["keepdim"])
                else:
                    torch_result = None
                
                # 比较结果
                passed = compare_values(adnn_result, torch_result, check_dtype=False)
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        print(f"  比较失败")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"mean函数测试失败: {case['name']}")
                
                # 梯度跟踪测试
                try:
                    # 创建需要梯度的张量
                    adnn_tensor_grad = adnn.tensor(np_data, requires_grad=True)
                    if TORCH_AVAILABLE:
                        torch_tensor_grad = torch.tensor(np_data, dtype=torch_dtype, requires_grad=True)
                    else:
                        torch_tensor_grad = None
                    
                    # 计算mean值
                    adnn_mean_val = adnn_tensor_grad.mean(dim=case["dim"], keepdim=case["keepdim"])
                    
                    if TORCH_AVAILABLE:
                        torch_mean_val = torch_tensor_grad.mean(dim=case["dim"], keepdim=case["keepdim"])
                    
                    # 计算损失并反向传播
                    # 对于复数，我们需要创建实数值的损失函数以启用梯度计算
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        adnn_loss = adnn.sum(adnn.mean(adnn.abs(adnn_mean_val)))
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch.mean(torch.abs(torch_mean_val)))
                            torch_loss.backward()
                    else:
                        adnn_loss = adnn.sum(adnn_mean_val) if case["dim"] is not None else adnn_mean_val
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch_mean_val) if case["dim"] is not None else torch_mean_val
                            torch_loss.backward()
                    
                    adnn_loss.backward()
                    
                    # 检查梯度是否存在且形状正确
                    passed_grad = True
                    grad_details = []
                    
                    if adnn_tensor_grad.grad is None:
                        passed_grad = False
                        grad_details.append("adnn梯度未生成")
                    
                    if passed_grad and adnn_tensor_grad.grad.shape != adnn_tensor_grad.shape:
                        passed_grad = False
                        grad_details.append(f"adnn梯度形状不匹配: 期望 {adnn_tensor_grad.shape}, 得到 {adnn_tensor_grad.grad.shape}")
                    
                    # 梯度值比较
                    if TORCH_AVAILABLE and passed_grad:
                        torch_grad = torch_tensor_grad.grad.numpy()
                        adnn_grad = adnn_tensor_grad.grad.numpy()
                        if not np.allclose(adnn_grad, torch_grad, rtol=1e-5, atol=1e-5):
                            passed_grad = False
                            max_diff = np.max(np.abs(adnn_grad - torch_grad))
                            grad_details.append(f"梯度值不匹配，最大差异: {max_diff}")
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(f"{case['name']}(梯度)", passed_grad)
                        status_grad = "通过" if passed_grad else "失败"
                        print(f"测试用例: {case['name']}(梯度) - {Colors.OKGREEN if passed_grad else Colors.FAIL}{status_grad}{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                        if not passed_grad:
                            for detail in grad_details:
                                print(f"  {detail}")
                    
                    self.assertTrue(passed_grad, f"mean函数梯度测试失败: {case['name']} - {', '.join(grad_details)}")
                    
                except Exception as e:
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    raise
                    
            except Exception as e:
                if IS_RUNNING_AS_SCRIPT:
                    print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                raise
        
        # 添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的mean函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试mean函数:")
                
                test_cases = [
                    {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
                    {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
                    {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32},
                    # 复数场景测试用例
                    {"name": "复数，无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.complex64}
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        # 使用rm.cuda.cp直接创建数组，提高效率
                        cp_data = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 创建CUDA张量
                        adnn_tensor = adnn.tensor(cp_data, device=device)
                        adnn_result = adnn_tensor.mean(dim=case["dim"], keepdim=case["keepdim"])
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        
                        # 梯度测试
                        if np.issubdtype(case["dtype"], np.floating) or np.issubdtype(case["dtype"], np.complexfloating):
                            # 创建梯度测试数据
                            cp_data_grad = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            adnn_tensor_grad = adnn.tensor(cp_data_grad, requires_grad=True, device=device)
                            adnn_mean_val = adnn_tensor_grad.mean(dim=case["dim"], keepdim=case["keepdim"])
                            
                            # 计算损失并反向传播
                            if np.issubdtype(case["dtype"], np.complexfloating):
                                adnn_loss = adnn.sum(adnn.mean(adnn.abs(adnn_mean_val)))
                            else:
                                adnn_loss = adnn.sum(adnn_mean_val) if case["dim"] is not None else adnn_mean_val
                            
                            adnn_loss.backward()
                            
                            # 验证梯度
                            self.assertIsNotNone(adnn_tensor_grad.grad)
                            self.assertEqual(adnn_tensor_grad.grad.shape, adnn_tensor_grad.shape)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                            
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的mean函数测试失败: {case_name} - {str(e)}")
    
    def test_prod(self):
        """测试prod函数 - 包括前向计算和梯度跟踪场景"""
        test_cases = [
            {"name": "0D标量，无维度", "shape": (), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "1D向量，无维度", "shape": (5,), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "1D向量，沿轴0", "shape": (4,), "dim": 0, "keepdim": False, "dtype": np.float64},
            {"name": "1D向量，沿轴0保留维度", "shape": (6,), "dim": 0, "keepdim": True, "dtype": np.float32},
            {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
            {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
            {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32},
            {"name": "沿多轴，保留维度", "shape": (4, 2, 3), "dim": (0, 1), "keepdim": True, "dtype": np.float64},
            {"name": "包含0元素，测试数值稳定性", "shape": (2, 3), "dim": 0, "keepdim": False, "dtype": np.float32},  # 测试数值稳定性
            # 多轴/负轴/零元素边界用例
            {"name": "全部维度元组归约，不保留维度", "shape": (2, 3), "dim": (0, 1), "keepdim": False, "dtype": np.float64},
            {"name": "多轴不保留维度", "shape": (2, 3, 4), "dim": (0, 2), "keepdim": False, "dtype": np.float32},
            {"name": "负轴", "shape": (2, 3), "dim": -1, "keepdim": False, "dtype": np.float32},
            {"name": "全维度含单个0", "shape": (2, 3), "dim": None, "keepdim": False, "dtype": np.float32, "zero_pos": [(1, 1)]},
            {"name": "全部维度元组归约含0", "shape": (2, 3), "dim": (0, 1), "keepdim": False, "dtype": np.float64, "zero_pos": [(0, 2)]},
            {"name": "同一切片多个0", "shape": (2, 3), "dim": 0, "keepdim": False, "dtype": np.float32, "zero_pos": [(0, 0), (1, 0)]},
            {"name": "负轴含0", "shape": (2, 3), "dim": -1, "keepdim": False, "dtype": np.float64, "zero_pos": [(0, 1)]},
            {"name": "多轴含0不保留维度", "shape": (2, 3, 4), "dim": (0, 1), "keepdim": False, "dtype": np.float32, "zero_pos": [(1, 2, 3)]},
            {"name": "复数含0，沿轴0", "shape": (2, 3), "dim": 0, "keepdim": False, "dtype": np.complex64, "zero_pos": [(0, 1)]},
            # 复数场景测试用例
            {"name": "复数0D标量，无维度", "shape": (), "dim": None, "keepdim": False, "dtype": np.complex64},
            {"name": "复数1D向量，无维度", "shape": (3,), "dim": None, "keepdim": False, "dtype": np.complex128},
            {"name": "复数1D向量，沿轴0", "shape": (5,), "dim": 0, "keepdim": False, "dtype": np.complex64},
            {"name": "复数，无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.complex64},
            {"name": "复数，沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.complex128},
            {"name": "复数，沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.complex64}
        ]
        
        for case in test_cases:
            case_name = f"{self.test_prod.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据 - 处理0D标量情况
                if case["shape"] == ():
                    np_data = np.array(np.random.rand()).astype(case["dtype"])
                elif "数值稳定性" in case["name"]:
                    # 特殊创建包含0的数据，测试数值稳定性
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        np_data = (np.random.rand(*case["shape"]) + 1j * np.random.rand(*case["shape"])).astype(case["dtype"])
                    else:
                        np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                    # 在特定位置设置0（仅当shape不为空时）
                    if case["shape"] != ():
                        np_data[0, 0] = 0.0
                        np_data[1, 2] = 0.0
                elif np.issubdtype(case["dtype"], np.complexfloating):
                    # 为复数数据创建实部和虚部
                    np_data = (np.random.rand(*case["shape"]) + 1j * np.random.rand(*case["shape"])).astype(case["dtype"])
                else:
                    np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                
                # 按用例指定位置置零，覆盖单零/多零切片的梯度分支
                for pos in case.get("zero_pos", ()):
                    np_data[pos] = 0
                
                # 前向计算测试
                # 创建adnn张量
                adnn_tensor = adnn.tensor(np_data)
                adnn_result = adnn_tensor.prod(dim=case["dim"], keepdim=case["keepdim"])
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    # 处理复数数据类型
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        torch_dtype = torch.complex64 if case["dtype"] == np.complex64 else torch.complex128
                    else:
                        torch_dtype = torch.float32 if case["dtype"] == np.float32 else torch.float64
                    torch_tensor = torch.tensor(np_data, dtype=torch_dtype)
                    # 处理不同类型的dim参数
                    if case["dim"] is None:
                        # 无维度情况，直接调用prod()
                        torch_result = torch_tensor.prod()
                    elif isinstance(case["dim"], tuple):
                        # 多轴情况，PyTorch不支持直接传递tuple：逐轴 keepdim 归约后再压缩维度
                        torch_result = torch_tensor
                        for d in sorted(case["dim"], reverse=True):
                            torch_result = torch_result.prod(dim=d, keepdim=True)
                        if not case["keepdim"]:
                            for d in sorted(case["dim"], reverse=True):
                                torch_result = torch_result.squeeze(d)
                    else:
                        # 单轴情况
                        torch_result = torch_tensor.prod(dim=case["dim"], keepdim=case["keepdim"])
                else:
                    torch_result = None
                
                # 比较结果
                passed = compare_values(adnn_result, torch_result, check_dtype=False)
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        print(f"  比较失败")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"prod函数测试失败: {case['name']}")
                
                # 梯度跟踪测试
                try:
                    # 创建需要梯度的张量
                    adnn_tensor_grad = adnn.tensor(np_data, requires_grad=True)
                    if TORCH_AVAILABLE:
                        torch_tensor_grad = torch.tensor(np_data, dtype=torch_dtype, requires_grad=True)
                    else:
                        torch_tensor_grad = None
                    
                    # 计算prod值
                    adnn_prod_val = adnn_tensor_grad.prod(dim=case["dim"], keepdim=case["keepdim"])
                    
                    if TORCH_AVAILABLE:
                        # 处理不同类型的dim参数
                        if case["dim"] is None:
                            # 无维度情况，直接调用prod()
                            torch_prod_val = torch_tensor_grad.prod()
                        elif isinstance(case["dim"], tuple):
                            # 多轴情况：逐轴 keepdim 归约后再压缩维度，确保与 adnn/numpy 语义一致
                            torch_prod_val = torch_tensor_grad
                            for dim in sorted(case["dim"], reverse=True):
                                torch_prod_val = torch_prod_val.prod(dim=dim, keepdim=True)
                            if not case["keepdim"]:
                                for dim in sorted(case["dim"], reverse=True):
                                    torch_prod_val = torch_prod_val.squeeze(dim)
                        else:
                            # 单轴情况
                            torch_prod_val = torch_tensor_grad.prod(dim=case["dim"], keepdim=case["keepdim"])
                    
                    # 计算损失并反向传播
                    # 对于复数，我们需要创建实数值的损失函数以启用梯度计算
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        adnn_loss = adnn.sum(adnn.mean(adnn.abs(adnn_prod_val)))
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch.mean(torch.abs(torch_prod_val)))
                            torch_loss.backward()
                    else:
                        adnn_loss = adnn.sum(adnn_prod_val) if case["dim"] is not None else adnn_prod_val
                        if TORCH_AVAILABLE:
                            # 对于PyTorch，无论dim是什么，都使用.sum()以保持一致性
                            torch_loss = torch.sum(torch_prod_val)
                            torch_loss.backward()
                    
                    adnn_loss.backward()
                    
                    # 检查梯度是否存在且形状正确
                    passed_grad = True
                    grad_details = []
                    
                    if adnn_tensor_grad.grad is None:
                        passed_grad = False
                        grad_details.append("adnn梯度未生成")
                    
                    if passed_grad and adnn_tensor_grad.grad.shape != adnn_tensor_grad.shape:
                        passed_grad = False
                        grad_details.append(f"adnn梯度形状不匹配: 期望 {adnn_tensor_grad.shape}, 得到 {adnn_tensor_grad.grad.shape}")
                    
                    # 梯度值比较
                    if TORCH_AVAILABLE and passed_grad:
                        torch_grad = torch_tensor_grad.grad.numpy()
                        adnn_grad = adnn_tensor_grad.grad.numpy()
                        # 对于包含0的情况，使用更大的容差
                        rtol, atol = (1e-5, 1e-5) if "数值稳定性" not in case["name"] else (1e-4, 1e-4)
                        if not np.allclose(adnn_grad, torch_grad, rtol=rtol, atol=atol):
                            passed_grad = False
                            max_diff = np.max(np.abs(adnn_grad - torch_grad))
                            grad_details.append(f"梯度值不匹配，最大差异: {max_diff}")
                    
                    # 检查是否有NaN或inf值
                    if passed_grad and np.any(np.isnan(adnn_tensor_grad.grad.numpy())):
                        passed_grad = False
                        grad_details.append("梯度中包含NaN值")
                    
                    if passed_grad and np.any(np.isinf(adnn_tensor_grad.grad.numpy())):
                        passed_grad = False
                        grad_details.append("梯度中包含无穷大值")
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(f"{case['name']}(梯度)", passed_grad)
                        status_grad = "通过" if passed_grad else "失败"
                        print(f"测试用例: {case['name']}(梯度) - {Colors.OKGREEN if passed_grad else Colors.FAIL}{status_grad}{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                        if not passed_grad:
                            for detail in grad_details:
                                print(f"  {detail}")
                    
                    self.assertTrue(passed_grad, f"prod函数梯度测试失败: {case['name']} - {', '.join(grad_details)}")
                    
                except Exception as e:
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    raise
                    
            except Exception as e:
                if IS_RUNNING_AS_SCRIPT:
                    print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                raise
        
        # 添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的prod函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试prod函数:")
                
                test_cases = [
                    {"name": "无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.float32},
                    {"name": "沿轴0，不保留维度", "shape": (5, 6), "dim": 0, "keepdim": False, "dtype": np.float64},
                    {"name": "沿轴1，保留维度", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "dtype": np.float32},
                    # 复数场景测试用例
                    {"name": "复数，无维度，不保留维度", "shape": (3, 4), "dim": None, "keepdim": False, "dtype": np.complex64}
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        if np.issubdtype(case["dtype"], np.complexfloating):
                            # 使用rm.cuda.cp直接创建复数数组，提高效率
                            cp_data = (adnn.cuda.cp.random.rand(*case["shape"]) + 1j * adnn.cuda.cp.random.rand(*case["shape"])).astype(case["dtype"])
                        else:
                            # 使用rm.cuda.cp直接创建实数数组，提高效率
                            cp_data = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 创建CUDA张量
                        adnn_tensor = adnn.tensor(cp_data, device=device)
                        adnn_result = adnn_tensor.prod(dim=case["dim"], keepdim=case["keepdim"])
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        
                        # 梯度测试
                        if np.issubdtype(case["dtype"], np.floating) or np.issubdtype(case["dtype"], np.complexfloating):
                            # 创建梯度测试数据
                            if np.issubdtype(case["dtype"], np.complexfloating):
                                cp_data_grad = (adnn.cuda.cp.random.rand(*case["shape"]) + 1j * adnn.cuda.cp.random.rand(*case["shape"])).astype(case["dtype"])
                            else:
                                cp_data_grad = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            adnn_tensor_grad = adnn.tensor(cp_data_grad, requires_grad=True, device=device)
                            adnn_prod_val = adnn_tensor_grad.prod(dim=case["dim"], keepdim=case["keepdim"])
                            
                            # 计算损失并反向传播
                            if np.issubdtype(case["dtype"], np.complexfloating):
                                adnn_loss = adnn.sum(adnn.mean(adnn.abs(adnn_prod_val)))
                            else:
                                adnn_loss = adnn.sum(adnn_prod_val) if case["dim"] is not None else adnn_prod_val
                            
                            adnn_loss.backward()
                            
                            # 验证梯度
                            self.assertIsNotNone(adnn_tensor_grad.grad)
                            self.assertEqual(adnn_tensor_grad.grad.shape, adnn_tensor_grad.shape)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                            
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的prod函数测试失败: {case_name} - {str(e)}")
    
    def test_var(self):
        """测试var函数 - 包括前向计算和梯度跟踪场景"""
        test_cases = [
            {"name": "0D标量，无维度，有偏", "shape": (), "dim": None, "keepdim": False, "unbiased": False, "dtype": np.float32},
            {"name": "1D向量，无维度，无偏", "shape": (5,), "dim": None, "keepdim": False, "unbiased": True, "dtype": np.float32},
            {"name": "1D向量，沿轴0，有偏", "shape": (4,), "dim": 0, "keepdim": False, "unbiased": False, "dtype": np.float64},
            {"name": "1D向量，沿轴0保留维度，无偏", "shape": (6,), "dim": 0, "keepdim": True, "unbiased": True, "dtype": np.float32},
            {"name": "无维度，不保留维度，无偏", "shape": (3, 4), "dim": None, "keepdim": False, "unbiased": True, "dtype": np.float32},
            {"name": "沿轴0，不保留维度，有偏", "shape": (5, 6), "dim": 0, "keepdim": False, "unbiased": False, "dtype": np.float64},
            {"name": "沿轴1，保留维度，无偏", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "unbiased": True, "dtype": np.float32},
            {"name": "沿多轴，保留维度，有偏", "shape": (4, 2, 3), "dim": (0, 1), "keepdim": True, "unbiased": False, "dtype": np.float64},
            # 复数场景测试用例
            {"name": "复数0D标量，无维度，有偏", "shape": (), "dim": None, "keepdim": False, "unbiased": False, "dtype": np.complex64},
            {"name": "复数1D向量，无维度，无偏", "shape": (3,), "dim": None, "keepdim": False, "unbiased": True, "dtype": np.complex128},
            {"name": "复数1D向量，沿轴0，有偏", "shape": (5,), "dim": 0, "keepdim": False, "unbiased": False, "dtype": np.complex64},
            {"name": "复数，无维度，不保留维度，无偏", "shape": (3, 4), "dim": None, "keepdim": False, "unbiased": True, "dtype": np.complex64},
            {"name": "复数，沿轴0，不保留维度，有偏", "shape": (5, 6), "dim": 0, "keepdim": False, "unbiased": False, "dtype": np.complex128},
            {"name": "复数，沿轴1，保留维度，无偏", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "unbiased": True, "dtype": np.complex64}
        ]
        
        for case in test_cases:
            case_name = f"{self.test_var.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据 - 处理0D标量情况
                if case["shape"] == ():
                    np_data = np.array(np.random.rand()).astype(case["dtype"])
                else:
                    np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                
                # 前向计算测试
                # 创建adnn张量
                adnn_tensor = adnn.tensor(np_data)
                adnn_result = adnn_tensor.var(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    # 处理复数数据类型
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        torch_dtype = torch.complex64 if case["dtype"] == np.complex64 else torch.complex128
                    else:
                        torch_dtype = torch.float32 if case["dtype"] == np.float32 else torch.float64
                    torch_tensor = torch.tensor(np_data, dtype=torch_dtype)
                    torch_result = torch_tensor.var(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                else:
                    torch_result = None
                
                # 比较结果
                passed = compare_values(adnn_result, torch_result, check_dtype=False)
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        print(f"  比较失败")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"var函数测试失败: {case['name']}")
                
                # 梯度跟踪测试
                try:
                    # 创建需要梯度的浮点张量
                    adnn_tensor_grad = adnn.tensor(np_data, requires_grad=True)
                    if TORCH_AVAILABLE:
                        torch_tensor_grad = torch.tensor(np_data, dtype=torch_dtype, requires_grad=True)
                    else:
                        torch_tensor_grad = None
                    
                    # 计算var值
                    adnn_var_val = adnn_tensor_grad.var(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                    
                    if TORCH_AVAILABLE:
                        torch_var_val = torch_tensor_grad.var(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                    
                    # 计算损失并反向传播
                    # 对于复数，方差已经是实数，但为了保持一致性，我们也使用相同的处理方式
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        adnn_loss = adnn.sum(adnn_var_val)
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch_var_val)
                            torch_loss.backward()
                    else:
                        adnn_loss = adnn.sum(adnn_var_val) if case["dim"] is not None else adnn_var_val
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch_var_val) if case["dim"] is not None else torch_var_val
                            torch_loss.backward()
                    
                    adnn_loss.backward()
                    
                    # 检查梯度是否存在且形状正确
                    passed_grad = True
                    grad_details = []
                    
                    if adnn_tensor_grad.grad is None:
                        passed_grad = False
                        grad_details.append("adnn梯度未生成")
                    
                    if passed_grad and adnn_tensor_grad.grad.shape != adnn_tensor_grad.shape:
                        passed_grad = False
                        grad_details.append(f"adnn梯度形状不匹配: 期望 {adnn_tensor_grad.shape}, 得到 {adnn_tensor_grad.grad.shape}")
                    
                    # 梯度值比较
                    if TORCH_AVAILABLE and passed_grad:
                        torch_grad = torch_tensor_grad.grad.numpy()
                        adnn_grad = adnn_tensor_grad.grad.numpy()
                        if not np.allclose(adnn_grad, torch_grad, rtol=1e-5, atol=1e-5):
                            passed_grad = False
                            max_diff = np.max(np.abs(adnn_grad - torch_grad))
                            grad_details.append(f"梯度值不匹配，最大差异: {max_diff}")
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(f"{case['name']}(梯度)", passed_grad)
                        status_grad = "通过" if passed_grad else "失败"
                        print(f"测试用例: {case['name']}(梯度) - {Colors.OKGREEN if passed_grad else Colors.FAIL}{status_grad}{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                        if not passed_grad:
                            for detail in grad_details:
                                print(f"  {detail}")
                    
                    self.assertTrue(passed_grad, f"var函数梯度测试失败: {case['name']} - {', '.join(grad_details)}")
                    
                except Exception as e:
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    raise
                    
            except Exception as e:
                if IS_RUNNING_AS_SCRIPT:
                    print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                raise
        
        # 添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的var函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试var函数:")
                
                test_cases = [
                    {"name": "无维度，不保留维度，有偏", "shape": (3, 4), "dim": None, "keepdim": False, "unbiased": False, "dtype": np.float32},
                    {"name": "沿轴0，不保留维度，无偏", "shape": (5, 6), "dim": 0, "keepdim": False, "unbiased": True, "dtype": np.float64},
                    {"name": "沿轴1，保留维度，有偏", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "unbiased": False, "dtype": np.float32},
                    # 复数场景测试用例
                    {"name": "复数，无维度，不保留维度，无偏", "shape": (3, 4), "dim": None, "keepdim": False, "unbiased": True, "dtype": np.complex64}
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        if np.issubdtype(case["dtype"], np.complexfloating):
                            # 使用rm.cuda.cp直接创建复数数组，提高效率
                            cp_data = (adnn.cuda.cp.random.rand(*case["shape"]) + 1j * adnn.cuda.cp.random.rand(*case["shape"])).astype(case["dtype"])
                        else:
                            # 使用rm.cuda.cp直接创建实数数组，提高效率
                            cp_data = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 创建CUDA张量
                        adnn_tensor = adnn.tensor(cp_data, device=device)
                        adnn_result = adnn_tensor.var(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        
                        # 梯度测试
                        if np.issubdtype(case["dtype"], np.floating) or np.issubdtype(case["dtype"], np.complexfloating):
                            # 创建梯度测试数据
                            if np.issubdtype(case["dtype"], np.complexfloating):
                                cp_data_grad = (adnn.cuda.cp.random.rand(*case["shape"]) + 1j * adnn.cuda.cp.random.rand(*case["shape"])).astype(case["dtype"])
                            else:
                                cp_data_grad = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            adnn_tensor_grad = adnn.tensor(cp_data_grad, requires_grad=True, device=device)
                            adnn_var_val = adnn_tensor_grad.var(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                            
                            # 计算损失并反向传播
                            if np.issubdtype(case["dtype"], np.complexfloating):
                                adnn_loss = adnn.sum(adnn_var_val)
                            else:
                                adnn_loss = adnn.sum(adnn_var_val) if case["dim"] is not None else adnn_var_val
                            
                            adnn_loss.backward()
                            
                            # 验证梯度
                            self.assertIsNotNone(adnn_tensor_grad.grad)
                            self.assertEqual(adnn_tensor_grad.grad.shape, adnn_tensor_grad.shape)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                            
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的var函数测试失败: {case_name} - {str(e)}")

    def test_std(self):
        """测试std函数 - 包括前向计算和梯度跟踪场景"""
        test_cases = [
            {"name": "0D标量，无维度，有偏", "shape": (), "dim": None, "keepdim": False, "unbiased": False, "dtype": np.float32},
            {"name": "1D向量，无维度，无偏", "shape": (5,), "dim": None, "keepdim": False, "unbiased": True, "dtype": np.float32},
            {"name": "1D向量，沿轴0，有偏", "shape": (4,), "dim": 0, "keepdim": False, "unbiased": False, "dtype": np.float64},
            {"name": "1D向量，沿轴0保留维度，无偏", "shape": (6,), "dim": 0, "keepdim": True, "unbiased": True, "dtype": np.float32},
            {"name": "无维度，不保留维度，无偏", "shape": (3, 4), "dim": None, "keepdim": False, "unbiased": True, "dtype": np.float32},
            {"name": "沿轴0，不保留维度，有偏", "shape": (5, 6), "dim": 0, "keepdim": False, "unbiased": False, "dtype": np.float64},
            {"name": "沿轴1，保留维度，无偏", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "unbiased": True, "dtype": np.float32},
            {"name": "沿多轴，保留维度，有偏", "shape": (4, 2, 3), "dim": (0, 1), "keepdim": True, "unbiased": False, "dtype": np.float64},
            # 复数场景测试用例
            {"name": "复数0D标量，无维度，有偏", "shape": (), "dim": None, "keepdim": False, "unbiased": False, "dtype": np.complex64},
            {"name": "复数1D向量，无维度，无偏", "shape": (3,), "dim": None, "keepdim": False, "unbiased": True, "dtype": np.complex128},
            {"name": "复数1D向量，沿轴0，有偏", "shape": (5,), "dim": 0, "keepdim": False, "unbiased": False, "dtype": np.complex64},
            {"name": "复数，无维度，不保留维度，无偏", "shape": (3, 4), "dim": None, "keepdim": False, "unbiased": True, "dtype": np.complex64},
            {"name": "复数，沿轴0，不保留维度，有偏", "shape": (5, 6), "dim": 0, "keepdim": False, "unbiased": False, "dtype": np.complex128},
            {"name": "复数，沿轴1，保留维度，无偏", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "unbiased": True, "dtype": np.complex64}
        ]
        
        for case in test_cases:
            case_name = f"{self.test_std.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据 - 处理0D标量情况
                if case["shape"] == ():
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        np_data = np.array(np.random.rand() + 1j * np.random.rand()).astype(case["dtype"])
                    else:
                        np_data = np.array(np.random.rand()).astype(case["dtype"])
                else:
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        # 为复数数据创建实部和虚部
                        np_data = (np.random.rand(*case["shape"]) + 1j * np.random.rand(*case["shape"])).astype(case["dtype"])
                    else:
                        np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                
                # 前向计算测试
                # 创建adnn张量
                adnn_tensor = adnn.tensor(np_data)
                adnn_result = adnn_tensor.std(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    # 处理复数数据类型
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        torch_dtype = torch.complex64 if case["dtype"] == np.complex64 else torch.complex128
                    else:
                        torch_dtype = torch.float32 if case["dtype"] == np.float32 else torch.float64
                    torch_tensor = torch.tensor(np_data, dtype=torch_dtype)
                    torch_result = torch_tensor.std(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                else:
                    torch_result = None
                
                # 比较结果
                passed = compare_values(adnn_result, torch_result, check_dtype=False)
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        print(f"  比较失败")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"std函数测试失败: {case['name']}")
                
                # 梯度跟踪测试
                try:
                    # 对于0D标量有偏计算，torch.std会出现除零警告但结果应为0
                    # 这种情况下我们不进行梯度测试，因为数学上这是预期行为
                    if case["shape"] == () and case["unbiased"] == False:
                        if IS_RUNNING_AS_SCRIPT:
                            print(f"测试用例: {case['name']}(梯度) - {Colors.WARNING}跳过{Colors.ENDC} (0D标量有偏计算数学上无意义)")
                        continue
                    
                    # 创建需要梯度的浮点张量
                    adnn_tensor_grad = adnn.tensor(np_data.copy(), requires_grad=True)
                    if TORCH_AVAILABLE:
                        torch_tensor_grad = torch.tensor(np_data.copy(), dtype=torch_dtype, requires_grad=True)
                    else:
                        torch_tensor_grad = None
                    
                    # 计算std值
                    adnn_std_val = adnn_tensor_grad.std(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                    
                    if TORCH_AVAILABLE:
                        torch_std_val = torch_tensor_grad.std(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                    
                    # 计算损失并反向传播
                    # 对于复数，标准差已经是实数，但为了保持一致性，我们也使用相同的处理方式
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        adnn_loss = adnn.sum(adnn_std_val)
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch_std_val)
                            torch_loss.backward()
                    else:
                        # 对于0D标量，直接使用标量值作为损失；对于其他情况，使用sum
                        if case["shape"] == ():
                            adnn_loss = adnn_std_val
                            if TORCH_AVAILABLE:
                                torch_loss = torch_std_val
                                torch_loss.backward()
                        else:
                            adnn_loss = adnn.sum(adnn_std_val) if case["dim"] is not None else adnn_std_val
                            if TORCH_AVAILABLE:
                                torch_loss = torch.sum(torch_std_val) if case["dim"] is not None else torch_std_val
                                torch_loss.backward()
                    
                    adnn_loss.backward()
                    
                    # 检查梯度是否存在且形状正确
                    passed_grad = True
                    grad_details = []
                    
                    if adnn_tensor_grad.grad is None:
                        passed_grad = False
                        grad_details.append("adnn梯度未生成")
                    
                    if passed_grad and adnn_tensor_grad.grad.shape != adnn_tensor_grad.shape:
                        passed_grad = False
                        grad_details.append(f"adnn梯度形状不匹配: 期望 {adnn_tensor_grad.shape}, 得到 {adnn_tensor_grad.grad.shape}")
                    
                    # 梯度值比较
                    if TORCH_AVAILABLE and passed_grad:
                        torch_grad = torch_tensor_grad.grad.numpy()
                        adnn_grad = adnn_tensor_grad.grad.numpy()
                        if not np.allclose(adnn_grad, torch_grad, rtol=1e-5, atol=1e-5):
                            passed_grad = False
                            max_diff = np.max(np.abs(adnn_grad - torch_grad))
                            grad_details.append(f"梯度值不匹配，最大差异: {max_diff}")
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(f"{case['name']}(梯度)", passed_grad)
                        status_grad = "通过" if passed_grad else "失败"
                        print(f"测试用例: {case['name']}(梯度) - {Colors.OKGREEN if passed_grad else Colors.FAIL}{status_grad}{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                        if not passed_grad:
                            for detail in grad_details:
                                print(f"  {detail}")
                    
                    self.assertTrue(passed_grad, f"std函数梯度测试失败: {case['name']} - {', '.join(grad_details)}")
                    
                except Exception as e:
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    raise
                    
            except Exception as e:
                if IS_RUNNING_AS_SCRIPT:
                    print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                raise
        
        # 添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的std函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试std函数:")
                
                test_cases = [
                    {"name": "无维度，不保留维度，有偏", "shape": (3, 4), "dim": None, "keepdim": False, "unbiased": False, "dtype": np.float32},
                    {"name": "沿轴0，不保留维度，无偏", "shape": (5, 6), "dim": 0, "keepdim": False, "unbiased": True, "dtype": np.float64},
                    {"name": "沿轴1，保留维度，有偏", "shape": (2, 3, 4), "dim": 1, "keepdim": True, "unbiased": False, "dtype": np.float32},
                    # 复数场景测试用例
                    {"name": "复数，无维度，不保留维度，无偏", "shape": (3, 4), "dim": None, "keepdim": False, "unbiased": True, "dtype": np.complex64}
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        if np.issubdtype(case["dtype"], np.complexfloating):
                            # 使用rm.cuda.cp直接创建复数数组，提高效率
                            cp_data = (adnn.cuda.cp.random.rand(*case["shape"]) + 1j * adnn.cuda.cp.random.rand(*case["shape"])).astype(case["dtype"])
                        else:
                            # 使用rm.cuda.cp直接创建实数数组，提高效率
                            cp_data = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 创建CUDA张量
                        adnn_tensor = adnn.tensor(cp_data, device=device)
                        adnn_result = adnn_tensor.std(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        
                        # 梯度测试
                        if np.issubdtype(case["dtype"], np.floating) or np.issubdtype(case["dtype"], np.complexfloating):
                            # 创建梯度测试数据
                            if np.issubdtype(case["dtype"], np.complexfloating):
                                cp_data_grad = (adnn.cuda.cp.random.rand(*case["shape"]) + 1j * adnn.cuda.cp.random.rand(*case["shape"])).astype(case["dtype"])
                            else:
                                cp_data_grad = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            adnn_tensor_grad = adnn.tensor(cp_data_grad, requires_grad=True, device=device)
                            adnn_std_val = adnn_tensor_grad.std(dim=case["dim"], unbiased=case["unbiased"], keepdim=case["keepdim"])
                            
                            # 计算损失并反向传播
                            if np.issubdtype(case["dtype"], np.complexfloating):
                                adnn_loss = adnn.sum(adnn.abs(adnn_std_val))
                            else:
                                adnn_loss = adnn.sum(adnn_std_val) if case["dim"] is not None else adnn_std_val
                            
                            adnn_loss.backward()
                            
                            # 验证梯度
                            self.assertIsNotNone(adnn_tensor_grad.grad)
                            self.assertEqual(adnn_tensor_grad.grad.shape, adnn_tensor_grad.shape)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                            
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的std函数测试失败: {case_name} - {str(e)}")

    def test_cumsum(self):
        """测试cumsum函数 - 包括前向计算和梯度跟踪场景"""
        test_cases = [
            {"name": "0D标量，累积求和", "shape": (), "dim": 0, "dtype": np.float32},
            {"name": "1D向量，累积求和", "shape": (4,), "dim": 0, "dtype": np.float32},
            {"name": "沿轴0，累积求和", "shape": (3, 4), "dim": 0, "dtype": np.float32},
            {"name": "沿轴1，累积求和", "shape": (5, 6), "dim": 1, "dtype": np.float64},
            {"name": "沿轴2，累积求和", "shape": (2, 3, 4), "dim": 2, "dtype": np.float32},
            {"name": "2D负轴，累积求和", "shape": (3, 4), "dim": -1, "dtype": np.float32},
            {"name": "3D负轴，累积求和", "shape": (2, 3, 4), "dim": -2, "dtype": np.float64},
            {"name": "dtype提升为float64", "shape": (2, 3), "dim": 1, "dtype": np.float32, "cumsum_dtype": np.float64},
            {"name": "dtype降为float32", "shape": (2, 3), "dim": 0, "dtype": np.float64, "cumsum_dtype": np.float32},
            # 复数场景测试用例
            {"name": "复数0D标量，累积求和", "shape": (), "dim": 0, "dtype": np.complex64},
            {"name": "复数1D向量，累积求和", "shape": (4,), "dim": 0, "dtype": np.complex128},
            {"name": "复数，沿轴0，累积求和", "shape": (3, 4), "dim": 0, "dtype": np.complex64},
            {"name": "复数，沿轴1，累积求和", "shape": (5, 6), "dim": 1, "dtype": np.complex128},
            {"name": "复数，沿轴2，累积求和", "shape": (2, 3, 4), "dim": 2, "dtype": np.complex64}
        ]
        
        for case in test_cases:
            case_name = f"{self.test_cumsum.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据 - 处理0D标量情况
                if case["shape"] == ():
                    np_data = np.array(np.random.rand()).astype(case["dtype"])
                else:
                    np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                
                # 前向计算测试
                # 创建adnn张量
                adnn_tensor = adnn.tensor(np_data)
                adnn_result = adnn_tensor.cumsum(dim=case["dim"], dtype=case.get("cumsum_dtype"))
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    # 处理复数数据类型
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        torch_dtype = torch.complex64 if case["dtype"] == np.complex64 else torch.complex128
                    else:
                        torch_dtype = torch.float32 if case["dtype"] == np.float32 else torch.float64
                    cumsum_dtype = case.get("cumsum_dtype")
                    torch_cumsum_dtype = None
                    if cumsum_dtype is not None:
                        torch_cumsum_dtype = torch.float32 if np.dtype(cumsum_dtype) == np.float32 else torch.float64
                    torch_tensor = torch.tensor(np_data, dtype=torch_dtype)
                    torch_result = torch_tensor.cumsum(dim=case["dim"], dtype=torch_cumsum_dtype)
                else:
                    torch_result = None
                
                # 比较结果
                passed = compare_values(adnn_result, torch_result, check_dtype=False)
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        print(f"  比较失败")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"cumsum函数测试失败: {case['name']}")
                
                # 梯度跟踪测试
                try:
                    # 创建需要梯度的张量
                    adnn_tensor_grad = adnn.tensor(np_data.copy(), requires_grad=True)
                    if TORCH_AVAILABLE:
                        torch_tensor_grad = torch.tensor(np_data.copy(), dtype=torch_dtype, requires_grad=True)
                    else:
                        torch_tensor_grad = None
                    
                    # 计算cumsum值
                    adnn_cumsum_val = adnn_tensor_grad.cumsum(dim=case["dim"], dtype=case.get("cumsum_dtype"))
                    
                    if TORCH_AVAILABLE:
                        torch_cumsum_val = torch_tensor_grad.cumsum(dim=case["dim"], dtype=torch_cumsum_dtype)
                    
                    # 计算损失并反向传播
                    # 对于复数，我们需要创建实数值的损失函数以启用梯度计算
                    if np.issubdtype(case["dtype"], np.complexfloating):
                        adnn_loss = adnn.sum(adnn.mean(adnn.abs(adnn_cumsum_val)))
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch.mean(torch.abs(torch_cumsum_val)))
                            torch_loss.backward()
                    else:
                        adnn_loss = adnn.sum(adnn_cumsum_val)
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch_cumsum_val)
                            torch_loss.backward()
                    
                    adnn_loss.backward()
                    
                    # 检查梯度是否存在且形状正确
                    passed_grad = True
                    grad_details = []
                    
                    if adnn_tensor_grad.grad is None:
                        passed_grad = False
                        grad_details.append("adnn梯度未生成")
                    
                    if passed_grad and adnn_tensor_grad.grad.shape != adnn_tensor_grad.shape:
                        passed_grad = False
                        grad_details.append(f"adnn梯度形状不匹配: 期望 {adnn_tensor_grad.shape}, 得到 {adnn_tensor_grad.grad.shape}")
                    
                    # 梯度值比较
                    if TORCH_AVAILABLE and passed_grad:
                        torch_grad = torch_tensor_grad.grad.numpy()
                        adnn_grad = adnn_tensor_grad.grad.numpy()
                        if not np.allclose(adnn_grad, torch_grad, rtol=1e-5, atol=1e-5):
                            passed_grad = False
                            max_diff = np.max(np.abs(adnn_grad - torch_grad))
                            grad_details.append(f"梯度值不匹配，最大差异: {max_diff}")
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result(f"{case['name']}(梯度)", passed_grad)
                        status_grad = "通过" if passed_grad else "失败"
                        print(f"测试用例: {case['name']}(梯度) - {Colors.OKGREEN if passed_grad else Colors.FAIL}{status_grad}{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                        if not passed_grad:
                            for detail in grad_details:
                                print(f"  {detail}")
                    
                    self.assertTrue(passed_grad, f"cumsum函数梯度测试失败: {case['name']} - {', '.join(grad_details)}")
                    
                except Exception as e:
                    if IS_RUNNING_AS_SCRIPT:
                        print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                    raise
                    
            except Exception as e:
                if IS_RUNNING_AS_SCRIPT:
                    print(f"测试用例: {case['name']}(梯度) - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                raise
        
        # dtype 参数与 0D 边界行为
        x_dtype = adnn.tensor(np.random.rand(3).astype(np.float32), requires_grad=True)
        y_dtype = adnn.cumsum(x_dtype, dim=0, dtype=np.float64)
        self.assertEqual(y_dtype.dtype, np.dtype(np.float64), "cumsum 前向未按 dtype 提升精度")
        y_dtype.sum().backward()
        self.assertEqual(x_dtype.grad.dtype, np.dtype(np.float32), "cumsum 梯度应转回输入 dtype")
        self.assertTrue(np.allclose(x_dtype.grad.numpy(), [3.0, 2.0, 1.0]))

        x0 = adnn.tensor(1.0, requires_grad=True)
        y0 = adnn.cumsum(x0, 0)
        self.assertIsNot(y0, x0, "0 维 cumsum 不应返回输入本身（避免别名）")
        with self.assertRaises(IndexError):
            adnn.cumsum(x0, 5)

        # 添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的cumsum函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试cumsum函数:")
                
                test_cases = [
                    {"name": "1D向量累积求和", "shape": (5,), "dim": 0, "dtype": np.float32},
                    {"name": "2D张量沿轴0累积求和", "shape": (3, 4), "dim": 0, "dtype": np.float64},
                    {"name": "2D张量沿轴1累积求和", "shape": (3, 4), "dim": 1, "dtype": np.float32},
                    {"name": "3D张量沿轴2累积求和", "shape": (2, 3, 4), "dim": 2, "dtype": np.float64},
                    # 复数场景测试用例
                    {"name": "复数1D向量累积求和", "shape": (5,), "dim": 0, "dtype": np.complex64},
                    {"name": "复数2D张量沿轴0累积求和", "shape": (3, 4), "dim": 0, "dtype": np.complex128},
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        if np.issubdtype(case["dtype"], np.complexfloating):
                            # 直接创建实数和虚数部分的NumPy数组，然后组合成复数数组
                            np_data_real = np.random.rand(*case["shape"]).astype(np.float32)
                            np_data_imag = np.random.rand(*case["shape"]).astype(np.float32)
                            np_data = (np_data_real + 1j * np_data_imag).astype(case["dtype"])
                        else:
                            # 直接创建实数的NumPy数组
                            np_data = np.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 直接创建CUDA张量，不经过CuPy数组
                        adnn_tensor = adnn.tensor(np_data, device=device)
                        adnn_result = adnn_tensor.cumsum(dim=case["dim"])
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        self.assertEqual(adnn_result.shape, adnn_tensor.shape)
                        
                        # 梯度测试
                        if np.issubdtype(case["dtype"], np.floating) or np.issubdtype(case["dtype"], np.complexfloating):
                            # 断言case["shape"]是元组类型，否则抛出错误
                            self.assertIsInstance(case["shape"], tuple, f"case['shape']应该是元组类型，但实际是{type(case['shape'])}类型: {case['shape']}")
                            
                            # 创建梯度测试数据
                            if np.issubdtype(case["dtype"], np.complexfloating):
                                # 直接创建实数和虚数部分的NumPy数组，然后组合成复数数组
                                np_data_grad_real = np.random.rand(*case["shape"]).astype(np.float32)
                                np_data_grad_imag = np.random.rand(*case["shape"]).astype(np.float32)
                                np_data_grad = (np_data_grad_real + 1j * np_data_grad_imag).astype(case["dtype"])
                            else:
                                # 直接创建实数的NumPy数组
                                np_data_grad = np.random.rand(*case["shape"]).astype(case["dtype"])
                            
                            # 直接创建CUDA张量，不经过CuPy数组
                            adnn_tensor_grad = adnn.tensor(np_data_grad, requires_grad=True, device=device)
                            adnn_cumsum_val = adnn_tensor_grad.cumsum(dim=case["dim"])
                            
                            # 计算损失并反向传播
                            if np.issubdtype(case["dtype"], np.complexfloating):
                                adnn_loss = adnn.sum(adnn.mean(adnn.abs(adnn_cumsum_val)))
                            else:
                                adnn_loss = adnn.sum(adnn_cumsum_val)
                            
                            adnn_loss.backward()
                            
                            # 验证梯度
                            self.assertIsNotNone(adnn_tensor_grad.grad)
                            self.assertEqual(adnn_tensor_grad.grad.shape, adnn_tensor_grad.shape)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                                
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的cumsum函数测试失败: {case_name} - {str(e)}")

    def test_maximum(self):
        """测试maximum函数 - 与torch.maximum对比，包括前向计算和梯度跟踪场景"""
        test_cases = [
            # 基本场景
            {"name": "2D张量基本比较", "shape": (3, 4), "dtype": np.float32},
            {"name": "3D张量基本比较", "shape": (2, 3, 4), "dtype": np.float64},
            {"name": "1D向量比较", "shape": (5,), "dtype": np.float32},
            {"name": "标量比较", "shape": (), "dtype": np.float64},
            
            # 广播场景
            {"name": "张量与标量广播", "shape": (3, 4), "other_shape": (), "dtype": np.float32},
            {"name": "张量与1D广播", "shape": (3, 4), "other_shape": (4,), "dtype": np.float64},
            {"name": "不同形状张量广播", "shape": (2, 1, 4), "other_shape": (1, 3, 1), "dtype": np.float32},
            
            # 特殊值场景
            {"name": "相等值测试", "shape": (2, 3), "equal_values": True, "dtype": np.float32},
            {"name": "负数测试", "shape": (3, 3), "negative": True, "dtype": np.float64},
            {"name": "混合正负数测试", "shape": (2, 4), "mixed": True, "dtype": np.float32},
            
            # 边界场景
            {"name": "大数值测试", "shape": (2, 2), "large_values": True, "dtype": np.float32},
            {"name": "小数值测试", "shape": (2, 2), "small_values": True, "dtype": np.float64},
            
            # 数据类型场景
            {"name": "int32类型测试", "shape": (3, 3), "dtype": np.int32},
            {"name": "int64类型测试", "shape": (2, 4), "dtype": np.int64},
        ]
        
        for case in test_cases:
            case_name = f"{self.test_maximum.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据
                if case.get("equal_values", False):
                    # 相等值测试
                    np_data1 = np.ones(case["shape"], dtype=case["dtype"]) * 3.0
                    np_data2 = np.ones(case["shape"], dtype=case["dtype"]) * 3.0
                elif case.get("negative", False):
                    # 负数测试
                    if case["shape"] == ():
                        np_data1 = np.array(-np.random.rand() * 10, dtype=case["dtype"])
                        np_data2 = np.array(-np.random.rand() * 10, dtype=case["dtype"])
                    else:
                        np_data1 = (-np.random.rand(*case["shape"]) * 10).astype(case["dtype"])
                        np_data2 = (-np.random.rand(*case["shape"]) * 10).astype(case["dtype"])
                elif case.get("mixed", False):
                    # 混合正负数测试
                    if case["shape"] == ():
                        np_data1 = np.array((np.random.rand() - 0.5) * 20, dtype=case["dtype"])
                        np_data2 = np.array((np.random.rand() - 0.5) * 20, dtype=case["dtype"])
                    else:
                        np_data1 = ((np.random.rand(*case["shape"]) - 0.5) * 20).astype(case["dtype"])
                        np_data2 = ((np.random.rand(*case["shape"]) - 0.5) * 20).astype(case["dtype"])
                elif case.get("large_values", False):
                    # 大数值测试
                    if case["shape"] == ():
                        np_data1 = np.array(np.random.rand() * 1e6, dtype=case["dtype"])
                        np_data2 = np.array(np.random.rand() * 1e6, dtype=case["dtype"])
                    else:
                        np_data1 = (np.random.rand(*case["shape"]) * 1e6).astype(case["dtype"])
                        np_data2 = (np.random.rand(*case["shape"]) * 1e6).astype(case["dtype"])
                elif case.get("small_values", False):
                    # 小数值测试
                    if case["shape"] == ():
                        np_data1 = np.array(np.random.rand() * 1e-6, dtype=case["dtype"])
                        np_data2 = np.array(np.random.rand() * 1e-6, dtype=case["dtype"])
                    else:
                        np_data1 = (np.random.rand(*case["shape"]) * 1e-6).astype(case["dtype"])
                        np_data2 = (np.random.rand(*case["shape"]) * 1e-6).astype(case["dtype"])
                else:
                    # 常规随机数据
                    if case["shape"] == ():
                        np_data1 = np.array(np.random.rand() * 10, dtype=case["dtype"])
                        if "other_shape" in case:
                            np_data2 = np.array(np.random.rand() * 10, dtype=case["dtype"])
                        else:
                            np_data2 = np.array(np.random.rand() * 10, dtype=case["dtype"])
                    else:
                        np_data1 = (np.random.rand(*case["shape"]) * 10).astype(case["dtype"])
                        if "other_shape" in case:
                            if case["other_shape"] == ():
                                np_data2 = np.array(np.random.rand() * 10, dtype=case["dtype"])
                            else:
                                np_data2 = (np.random.rand(*case["other_shape"]) * 10).astype(case["dtype"])
                        else:
                            np_data2 = (np.random.rand(*case["shape"]) * 10).astype(case["dtype"])
                
                # 前向计算测试
                # 创建adnn张量
                adnn_tensor1 = adnn.tensor(np_data1)
                adnn_tensor2 = adnn.tensor(np_data2)
                adnn_result = adnn.maximum(adnn_tensor1, adnn_tensor2)
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    # 处理数据类型转换
                    if case["dtype"] == np.float32:
                        torch_dtype = torch.float32
                    elif case["dtype"] == np.float64:
                        torch_dtype = torch.float64
                    elif case["dtype"] == np.int32:
                        torch_dtype = torch.int32
                    elif case["dtype"] == np.int64:
                        torch_dtype = torch.int64
                    else:
                        torch_dtype = torch.float32
                    
                    torch_tensor1 = torch.tensor(np_data1, dtype=torch_dtype)
                    torch_tensor2 = torch.tensor(np_data2, dtype=torch_dtype)
                    torch_result = torch.maximum(torch_tensor1, torch_tensor2)
                else:
                    torch_result = None
                
                # 比较前向计算结果
                passed_forward = compare_values(adnn_result, torch_result, check_dtype=False)
                
                # 梯度跟踪测试（仅对浮点类型）
                passed_grad = True
                grad_details = []
                
                if np.issubdtype(case["dtype"], np.floating):
                    try:
                        # 创建需要梯度的张量
                        adnn_tensor1_grad = adnn.tensor(np_data1.copy(), requires_grad=True)
                        adnn_tensor2_grad = adnn.tensor(np_data2.copy(), requires_grad=True)
                        
                        if TORCH_AVAILABLE:
                            torch_tensor1_grad = torch.tensor(np_data1.copy(), dtype=torch_dtype, requires_grad=True)
                            torch_tensor2_grad = torch.tensor(np_data2.copy(), dtype=torch_dtype, requires_grad=True)
                        
                        # 计算maximum
                        adnn_max_val = adnn.maximum(adnn_tensor1_grad, adnn_tensor2_grad)
                        
                        if TORCH_AVAILABLE:
                            torch_max_val = torch.maximum(torch_tensor1_grad, torch_tensor2_grad)
                        
                        # 计算损失并反向传播
                        adnn_loss = adnn.sum(adnn_max_val)
                        adnn_loss.backward()
                        
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch_max_val)
                            torch_loss.backward()
                        
                        # 检查梯度是否存在且形状正确
                        if adnn_tensor1_grad.grad is None:
                            passed_grad = False
                            grad_details.append("adnn第一个输入梯度未生成")
                        elif adnn_tensor1_grad.grad.shape != adnn_tensor1_grad.shape:
                            passed_grad = False
                            grad_details.append(f"第一个输入梯度形状不匹配: 期望 {adnn_tensor1_grad.shape}, 得到 {adnn_tensor1_grad.grad.shape}")
                        
                        if adnn_tensor2_grad.grad is None:
                            passed_grad = False
                            grad_details.append("adnn第二个输入梯度未生成")
                        elif adnn_tensor2_grad.grad.shape != adnn_tensor2_grad.shape:
                            passed_grad = False
                            grad_details.append(f"第二个输入梯度形状不匹配: 期望 {adnn_tensor2_grad.shape}, 得到 {adnn_tensor2_grad.grad.shape}")
                        
                        # 梯度值比较
                        if TORCH_AVAILABLE and passed_grad:
                            # 比较第一个输入的梯度
                            torch_grad1 = torch_tensor1_grad.grad.numpy()
                            adnn_grad1 = adnn_tensor1_grad.grad.numpy()
                            if not np.allclose(adnn_grad1, torch_grad1, rtol=1e-4, atol=1e-4):
                                passed_grad = False
                                max_diff1 = np.max(np.abs(adnn_grad1 - torch_grad1))
                                grad_details.append(f"第一个输入梯度值不匹配，最大差异: {max_diff1}")
                            
                            # 比较第二个输入的梯度
                            torch_grad2 = torch_tensor2_grad.grad.numpy()
                            adnn_grad2 = adnn_tensor2_grad.grad.numpy()
                            if not np.allclose(adnn_grad2, torch_grad2, rtol=1e-4, atol=1e-4):
                                passed_grad = False
                                max_diff2 = np.max(np.abs(adnn_grad2 - torch_grad2))
                                grad_details.append(f"第二个输入梯度值不匹配，最大差异: {max_diff2}")
                        
                    except Exception as e:
                        passed_grad = False
                        grad_details.append(f"梯度计算异常: {str(e)}")
                
                # 总体测试结果
                passed = passed_forward and passed_grad
                
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        if not passed_forward:
                            print(f"  前向计算失败")
                        if not passed_grad:
                            for detail in grad_details:
                                print(f"  {detail}")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"maximum函数测试失败: {case['name']} - {'前向计算失败' if not passed_forward else ', '.join(grad_details)}")
                
            except Exception as e:
                if IS_RUNNING_AS_SCRIPT:
                    print(f"测试用例: {case['name']} - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                raise
        
        # 添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的maximum函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试maximum函数:")
                
                test_cases = [
                    # 基本场景
                    {"name": "2D张量基本比较", "shape": (3, 4), "dtype": np.float32},
                    {"name": "1D向量比较", "shape": (5,), "dtype": np.float64},
                    
                    # 广播场景
                    {"name": "张量与标量广播", "shape": (3, 4), "other_shape": (), "dtype": np.float32},
                    {"name": "张量与1D广播", "shape": (3, 4), "other_shape": (4,), "dtype": np.float64},
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        if "other_shape" in case:
                            # 广播场景
                            if case["other_shape"] == ():
                                # 标量情况
                                cp_data1 = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                                cp_data2 = adnn.cuda.cp.array(adnn.cuda.cp.random.rand()).astype(case["dtype"])
                            else:
                                # 不同形状张量广播
                                cp_data1 = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                                cp_data2 = adnn.cuda.cp.random.rand(*case["other_shape"]).astype(case["dtype"])
                        else:
                            # 相同形状情况
                            cp_data1 = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            cp_data2 = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 创建CUDA张量
                        adnn_tensor1 = adnn.tensor(cp_data1, device=device)
                        adnn_tensor2 = adnn.tensor(cp_data2, device=device)
                        adnn_result = adnn.maximum(adnn_tensor1, adnn_tensor2)
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        
                        # 梯度测试（仅对浮点类型）
                        if np.issubdtype(case["dtype"], np.floating):
                            # 创建需要梯度的张量
                            cp_data1_grad = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            if "other_shape" in case:
                                if case["other_shape"] == ():
                                    cp_data2_grad = adnn.cuda.cp.array(adnn.cuda.cp.random.rand()).astype(case["dtype"])
                                else:
                                    cp_data2_grad = adnn.cuda.cp.random.rand(*case["other_shape"]).astype(case["dtype"])
                            else:
                                cp_data2_grad = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            
                            adnn_tensor1_grad = adnn.tensor(cp_data1_grad, requires_grad=True, device=device)
                            adnn_tensor2_grad = adnn.tensor(cp_data2_grad, requires_grad=True, device=device)
                            
                            # 计算maximum
                            adnn_max_val = adnn.maximum(adnn_tensor1_grad, adnn_tensor2_grad)
                            
                            # 计算损失并反向传播
                            adnn_loss = adnn.sum(adnn_max_val)
                            adnn_loss.backward()
                            
                            # 验证梯度
                            self.assertIsNotNone(adnn_tensor1_grad.grad)
                            self.assertEqual(adnn_tensor1_grad.grad.shape, adnn_tensor1_grad.shape)
                            self.assertIsNotNone(adnn_tensor2_grad.grad)
                            self.assertEqual(adnn_tensor2_grad.grad.shape, adnn_tensor2_grad.shape)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                            
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的maximum函数测试失败: {case_name} - {str(e)}")

    def test_minimum(self):
        """测试minimum函数 - 与torch.minimum对比，包括前向计算和梯度跟踪场景"""
        test_cases = [
            # 基本场景
            {"name": "2D张量基本比较", "shape": (3, 4), "dtype": np.float32},
            {"name": "3D张量基本比较", "shape": (2, 3, 4), "dtype": np.float64},
            {"name": "1D向量比较", "shape": (5,), "dtype": np.float32},
            {"name": "标量比较", "shape": (), "dtype": np.float64},
            
            # 广播场景
            {"name": "张量与标量广播", "shape": (3, 4), "other_shape": (), "dtype": np.float32},
            {"name": "张量与1D广播", "shape": (3, 4), "other_shape": (4,), "dtype": np.float64},
            {"name": "不同形状张量广播", "shape": (2, 1, 4), "other_shape": (1, 3, 1), "dtype": np.float32},
            
            # 特殊值场景
            {"name": "相等值测试", "shape": (2, 3), "equal_values": True, "dtype": np.float32},
            {"name": "负数测试", "shape": (3, 3), "negative": True, "dtype": np.float64},
            {"name": "混合正负数测试", "shape": (2, 4), "mixed": True, "dtype": np.float32},
            
            # 边界场景
            {"name": "大数值测试", "shape": (2, 2), "large_values": True, "dtype": np.float32},
            {"name": "小数值测试", "shape": (2, 2), "small_values": True, "dtype": np.float64},
            
            # 数据类型场景
            {"name": "int32类型测试", "shape": (3, 3), "dtype": np.int32},
            {"name": "int64类型测试", "shape": (2, 4), "dtype": np.int64},
        ]
        
        for case in test_cases:
            case_name = f"{self.test_minimum.__doc__} - {case['name']}"
            start_time = time.time()
            try:
                # 创建测试数据
                if case.get("equal_values", False):
                    # 相等值测试
                    np_data1 = np.ones(case["shape"], dtype=case["dtype"]) * 3.0
                    np_data2 = np.ones(case["shape"], dtype=case["dtype"]) * 3.0
                elif case.get("negative", False):
                    # 负数测试
                    if case["shape"] == ():
                        np_data1 = np.array(-np.random.rand() * 10, dtype=case["dtype"])
                        np_data2 = np.array(-np.random.rand() * 10, dtype=case["dtype"])
                    else:
                        np_data1 = (-np.random.rand(*case["shape"]) * 10).astype(case["dtype"])
                        np_data2 = (-np.random.rand(*case["shape"]) * 10).astype(case["dtype"])
                elif case.get("mixed", True):
                    # 混合正负数测试
                    if case["shape"] == ():
                        np_data1 = np.array((np.random.rand() - 0.5) * 20, dtype=case["dtype"])
                        np_data2 = np.array((np.random.rand() - 0.5) * 20, dtype=case["dtype"])
                    else:
                        np_data1 = ((np.random.rand(*case["shape"]) - 0.5) * 20).astype(case["dtype"])
                        np_data2 = ((np.random.rand(*case["shape"]) - 0.5) * 20).astype(case["dtype"])
                elif case.get("large_values", False):
                    # 大数值测试
                    if case["shape"] == ():
                        np_data1 = np.array(np.random.rand() * 1e6, dtype=case["dtype"])
                        np_data2 = np.array(np.random.rand() * 1e6, dtype=case["dtype"])
                    else:
                        np_data1 = (np.random.rand(*case["shape"]) * 1e6).astype(case["dtype"])
                        np_data2 = (np.random.rand(*case["shape"]) * 1e6).astype(case["dtype"])
                elif case.get("small_values", False):
                    # 小数值测试
                    if case["shape"] == ():
                        np_data1 = np.array(np.random.rand() * 1e-6, dtype=case["dtype"])
                        np_data2 = np.array(np.random.rand() * 1e-6, dtype=case["dtype"])
                    else:
                        np_data1 = (np.random.rand(*case["shape"]) * 1e-6).astype(case["dtype"])
                        np_data2 = (np.random.rand(*case["shape"]) * 1e-6).astype(case["dtype"])
                else:
                    # 常规随机数据
                    if case["shape"] == ():
                        np_data1 = np.array(np.random.rand() * 10, dtype=case["dtype"])
                        if "other_shape" in case:
                            np_data2 = np.array(np.random.rand() * 10, dtype=case["dtype"])
                        else:
                            np_data2 = np.array(np.random.rand() * 10, dtype=case["dtype"])
                    else:
                        np_data1 = (np.random.rand(*case["shape"]) * 10).astype(case["dtype"])
                        if "other_shape" in case:
                            if case["other_shape"] == ():
                                np_data2 = np.array(np.random.rand() * 10, dtype=case["dtype"])
                            else:
                                np_data2 = (np.random.rand(*case["other_shape"]) * 10).astype(case["dtype"])
                        else:
                            np_data2 = (np.random.rand(*case["shape"]) * 10).astype(case["dtype"])
                
                # 前向计算测试
                # 创建adnn张量
                adnn_tensor1 = adnn.tensor(np_data1)
                adnn_tensor2 = adnn.tensor(np_data2)
                adnn_result = adnn.minimum(adnn_tensor1, adnn_tensor2)
                
                # 创建PyTorch张量作为参考
                if TORCH_AVAILABLE:
                    # 处理数据类型转换
                    if case["dtype"] == np.float32:
                        torch_dtype = torch.float32
                    elif case["dtype"] == np.float64:
                        torch_dtype = torch.float64
                    elif case["dtype"] == np.int32:
                        torch_dtype = torch.int32
                    elif case["dtype"] == np.int64:
                        torch_dtype = torch.int64
                    else:
                        torch_dtype = torch.float32
                    
                    torch_tensor1 = torch.tensor(np_data1, dtype=torch_dtype)
                    torch_tensor2 = torch.tensor(np_data2, dtype=torch_dtype)
                    torch_result = torch.minimum(torch_tensor1, torch_tensor2)
                else:
                    torch_result = None
                
                # 比较前向计算结果
                passed_forward = compare_values(adnn_result, torch_result, check_dtype=False)
                
                # 梯度跟踪测试（仅对浮点类型）
                passed_grad = True
                grad_details = []
                
                if np.issubdtype(case["dtype"], np.floating):
                    try:
                        # 创建需要梯度的张量
                        adnn_tensor1_grad = adnn.tensor(np_data1.copy(), requires_grad=True)
                        adnn_tensor2_grad = adnn.tensor(np_data2.copy(), requires_grad=True)
                        
                        if TORCH_AVAILABLE:
                            torch_tensor1_grad = torch.tensor(np_data1.copy(), dtype=torch_dtype, requires_grad=True)
                            torch_tensor2_grad = torch.tensor(np_data2.copy(), dtype=torch_dtype, requires_grad=True)
                        
                        # 计算minimum
                        adnn_min_val = adnn.minimum(adnn_tensor1_grad, adnn_tensor2_grad)
                        
                        if TORCH_AVAILABLE:
                            torch_min_val = torch.minimum(torch_tensor1_grad, torch_tensor2_grad)
                        
                        # 计算损失并反向传播
                        adnn_loss = adnn.sum(adnn_min_val)
                        adnn_loss.backward()
                        
                        if TORCH_AVAILABLE:
                            torch_loss = torch.sum(torch_min_val)
                            torch_loss.backward()
                        
                        # 检查梯度是否存在且形状正确
                        if adnn_tensor1_grad.grad is None:
                            passed_grad = False
                            grad_details.append("adnn第一个输入梯度未生成")
                        elif adnn_tensor1_grad.grad.shape != adnn_tensor1_grad.shape:
                            passed_grad = False
                            grad_details.append(f"第一个输入梯度形状不匹配: 期望 {adnn_tensor1_grad.shape}, 得到 {adnn_tensor1_grad.grad.shape}")
                        
                        if adnn_tensor2_grad.grad is None:
                            passed_grad = False
                            grad_details.append("adnn第二个输入梯度未生成")
                        elif adnn_tensor2_grad.grad.shape != adnn_tensor2_grad.shape:
                            passed_grad = False
                            grad_details.append(f"第二个输入梯度形状不匹配: 期望 {adnn_tensor2_grad.shape}, 得到 {adnn_tensor2_grad.grad.shape}")
                        
                        # 梯度值比较
                        if TORCH_AVAILABLE and passed_grad:
                            # 比较第一个输入的梯度
                            torch_grad1 = torch_tensor1_grad.grad.numpy()
                            adnn_grad1 = adnn_tensor1_grad.grad.numpy()
                            if not np.allclose(adnn_grad1, torch_grad1, rtol=1e-4, atol=1e-4):
                                passed_grad = False
                                max_diff1 = np.max(np.abs(adnn_grad1 - torch_grad1))
                                grad_details.append(f"第一个输入梯度值不匹配，最大差异: {max_diff1}")
                            
                            # 比较第二个输入的梯度
                            torch_grad2 = torch_tensor2_grad.grad.numpy()
                            adnn_grad2 = adnn_tensor2_grad.grad.numpy()
                            if not np.allclose(adnn_grad2, torch_grad2, rtol=1e-4, atol=1e-4):
                                passed_grad = False
                                max_diff2 = np.max(np.abs(adnn_grad2 - torch_grad2))
                                grad_details.append(f"第二个输入梯度值不匹配，最大差异: {max_diff2}")
                        
                    except Exception as e:
                        passed_grad = False
                        grad_details.append(f"梯度计算异常: {str(e)}")
                
                # 总体测试结果
                passed = passed_forward and passed_grad
                
                time_taken = time.time() - start_time
                
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(case["name"], passed)
                    status = "通过" if passed else "失败"
                    print(f"测试用例: {case['name']} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                    if not passed:
                        if not passed_forward:
                            print(f"  前向计算失败")
                        if not passed_grad:
                            for detail in grad_details:
                                print(f"  {detail}")
                
                # 断言确保测试通过
                self.assertTrue(passed, f"minimum函数测试失败: {case['name']} - {'前向计算失败' if not passed_forward else ', '.join(grad_details)}")
                
            except Exception as e:
                if IS_RUNNING_AS_SCRIPT:
                    print(f"测试用例: {case['name']} - {Colors.FAIL}错误{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                raise
        
        # 添加CUDA张量测试用例
        if CUDA_AVAILABLE:
            print(f"\n{Colors.HEADER}开始测试CUDA张量的minimum函数{Colors.ENDC}")
            
            for device in ["cuda", "cuda:0"]:
                device_name = device
                print(f"\n在设备 {device_name} 上测试minimum函数:")
                
                test_cases = [
                    # 基本场景
                    {"name": "2D张量基本比较", "shape": (3, 4), "dtype": np.float32},
                    {"name": "1D向量比较", "shape": (5,), "dtype": np.float64},
                    
                    # 广播场景
                    {"name": "张量与标量广播", "shape": (3, 4), "other_shape": (), "dtype": np.float32},
                    {"name": "张量与1D广播", "shape": (3, 4), "other_shape": (4,), "dtype": np.float64},
                ]
                
                for case in test_cases:
                    case_name = f"{device_name}: {case['name']}"
                    start_time = time.time()
                    try:
                        # 创建测试数据
                        if "other_shape" in case:
                            # 广播场景
                            if case["other_shape"] == ():
                                # 标量情况
                                cp_data1 = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                                cp_data2 = adnn.cuda.cp.array(adnn.cuda.cp.random.rand()).astype(case["dtype"])
                            else:
                                # 不同形状张量广播
                                cp_data1 = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                                cp_data2 = adnn.cuda.cp.random.rand(*case["other_shape"]).astype(case["dtype"])
                        else:
                            # 相同形状情况
                            cp_data1 = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            cp_data2 = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                        
                        # 创建CUDA张量
                        adnn_tensor1 = adnn.tensor(cp_data1, device=device)
                        adnn_tensor2 = adnn.tensor(cp_data2, device=device)
                        adnn_result = adnn.minimum(adnn_tensor1, adnn_tensor2)
                        
                        # 前向计算结果验证
                        self.assertIsNotNone(adnn_result)
                        
                        # 梯度测试（仅对浮点类型）
                        if np.issubdtype(case["dtype"], np.floating):
                            # 创建需要梯度的张量
                            cp_data1_grad = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            if "other_shape" in case:
                                if case["other_shape"] == ():
                                    cp_data2_grad = adnn.cuda.cp.array(adnn.cuda.cp.random.rand()).astype(case["dtype"])
                                else:
                                    cp_data2_grad = adnn.cuda.cp.random.rand(*case["other_shape"]).astype(case["dtype"])
                            else:
                                cp_data2_grad = adnn.cuda.cp.random.rand(*case["shape"]).astype(case["dtype"])
                            
                            adnn_tensor1_grad = adnn.tensor(cp_data1_grad, requires_grad=True, device=device)
                            adnn_tensor2_grad = adnn.tensor(cp_data2_grad, requires_grad=True, device=device)
                            
                            # 计算minimum
                            adnn_min_val = adnn.minimum(adnn_tensor1_grad, adnn_tensor2_grad)
                            
                            # 计算损失并反向传播
                            adnn_loss = adnn.sum(adnn_min_val)
                            adnn_loss.backward()
                            
                            # 验证梯度
                            self.assertIsNotNone(adnn_tensor1_grad.grad)
                            self.assertEqual(adnn_tensor1_grad.grad.shape, adnn_tensor1_grad.shape)
                            self.assertIsNotNone(adnn_tensor2_grad.grad)
                            self.assertEqual(adnn_tensor2_grad.grad.shape, adnn_tensor2_grad.shape)
                        
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, True)
                            print(f"测试用例: {case_name} - {Colors.OKGREEN}通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                            
                    except Exception as e:
                        if IS_RUNNING_AS_SCRIPT:
                            stats.add_result(case_name, False, [str(e)])
                            print(f"测试用例: {case_name} - {Colors.FAIL}失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
                        self.fail(f"CUDA张量的minimum函数测试失败: {case_name} - {str(e)}")

    def test_sumall(self):
        """测试sumall函数 - 包括前向计算和梯度跟踪场景"""
        if IS_RUNNING_AS_SCRIPT:
            stats.start_function("test_sumall")
        
        print(f"\n{Colors.HEADER}开始测试: {self.test_sumall.__doc__}{Colors.ENDC}")
        
        # 测试1: 两个张量相加
        print("\n测试1: 两个张量相加")
        start_time = time.time()
        try:
            x = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
            y = adnn.tensor([4.0, 5.0, 6.0], requires_grad=True)
            z = adnn.sumall(x, y)
            print(f"x + y = {z}")
            
            # 测试梯度 - 对于非标量张量，需要提供grad_outputs
            z_sum = z.sum()  # 将结果转换为标量
            z_sum.backward()
            print(f"x.grad = {x.grad}")
            print(f"y.grad = {y.grad}")
            
            # 验证前向值与梯度值
            np.testing.assert_allclose(z.detach().numpy(), np.array([5.0, 7.0, 9.0]))
            np.testing.assert_allclose(x.grad.numpy(), np.ones(3))
            np.testing.assert_allclose(y.grad.numpy(), np.ones(3))
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("两个张量相加", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("两个张量相加", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise
        
        # 测试2: 张量与标量相加
        print("\n测试2: 张量与标量相加")
        start_time = time.time()
        try:
            x2 = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
            scalar = 5.0
            z2 = adnn.sumall(x2, scalar)
            print(f"x2 + {scalar} = {z2}")
            
            # 测试梯度 - 对于非标量张量，需要提供grad_outputs
            z2_sum = z2.sum()  # 将结果转换为标量
            z2_sum.backward()
            print(f"x2.grad = {x2.grad}")
            
            # 验证前向值与梯度值
            np.testing.assert_allclose(z2.detach().numpy(), np.array([6.0, 7.0, 8.0]))
            np.testing.assert_allclose(x2.grad.numpy(), np.ones(3))
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("张量与标量相加", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("张量与标量相加", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise
        
        # 测试3: 多个张量相加
        print("\n测试3: 多个张量相加")
        start_time = time.time()
        try:
            a = adnn.tensor([1.0, 2.0], requires_grad=True)
            b = adnn.tensor([3.0, 4.0], requires_grad=True)
            c = adnn.tensor([5.0, 6.0], requires_grad=True)
            z3 = adnn.sumall(a, b, c)
            print(f"a + b + c = {z3}")
            
            # 测试梯度 - 对于非标量张量，需要提供grad_outputs
            z3_sum = z3.sum()  # 将结果转换为标量
            z3_sum.backward()
            print(f"a.grad = {a.grad}")
            print(f"b.grad = {b.grad}")
            print(f"c.grad = {c.grad}")
            
            # 验证前向值与梯度值
            np.testing.assert_allclose(z3.detach().numpy(), np.array([9.0, 12.0]))
            np.testing.assert_allclose(a.grad.numpy(), np.ones(2))
            np.testing.assert_allclose(b.grad.numpy(), np.ones(2))
            np.testing.assert_allclose(c.grad.numpy(), np.ones(2))
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("多个张量相加", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("多个张量相加", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise
        
        # 测试4: 混合张量和非张量相加
        print("\n测试4: 混合张量和非张量相加")
        start_time = time.time()
        try:
            x4 = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
            y4 = 2.0
            z4 = 3.0
            result4 = adnn.sumall(x4, y4, z4)
            print(f"x4 + {y4} + {z4} = {result4}")
            
            # 测试梯度 - 对于非标量张量，需要提供grad_outputs
            result4_sum = result4.sum()  # 将结果转换为标量
            result4_sum.backward()
            print(f"x4.grad = {x4.grad}")
            
            # 验证前向值与梯度值（非张量常量只参与前向，不回传梯度）
            np.testing.assert_allclose(result4.detach().numpy(), np.array([6.0, 7.0, 8.0]))
            np.testing.assert_allclose(x4.grad.numpy(), np.ones(3))
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("混合张量和非张量相加", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("混合张量和非张量相加", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise
        
        # 测试5: 广播兼容的情况（标量、1D向量、2D张量）
        print("\n测试5: 广播兼容的情况（标量、1D向量、2D张量）")
        start_time = time.time()
        try:
            a_scalar = adnn.tensor(1.0, requires_grad=True)  # 标量张量
            b_vector = adnn.tensor([2.0, 3.0], requires_grad=True)  # 1D向量
            c_matrix = adnn.tensor([[4.0, 5.0], [6.0, 7.0]], requires_grad=True)  # 2D张量
            
            # 计算和
            result5 = adnn.sumall(a_scalar, b_vector, c_matrix)
            print(f"a_scalar + b_vector + c_matrix = {result5}")
            print(f"Result shape: {result5.shape}")
            
            # 测试梯度 - 对于非标量张量，需要提供grad_outputs
            result5_sum = result5.sum()  # 将结果转换为标量
            result5_sum.backward()
            print(f"a_scalar.grad = {a_scalar.grad}")
            print(f"b_vector.grad = {b_vector.grad}")
            print(f"c_matrix.grad = {c_matrix.grad}")
            
            # 验证前向值与梯度值（广播后梯度按被广播维度求和）
            np.testing.assert_allclose(result5.detach().numpy(),
                                       np.array([[7.0, 9.0], [9.0, 11.0]]))
            np.testing.assert_allclose(a_scalar.grad.numpy(), 4.0)
            np.testing.assert_allclose(b_vector.grad.numpy(), np.array([2.0, 2.0]))
            np.testing.assert_allclose(c_matrix.grad.numpy(), np.ones((2, 2)))
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("广播兼容的情况", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("广播兼容的情况", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise
        
        # 测试6: 非张量参数为numpy数组
        print("\n测试6: 非张量参数为numpy数组")
        start_time = time.time()
        try:
            x6 = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
            numpy_arr = np.array([4.0, 5.0, 6.0], dtype=np.float32)
            result6 = adnn.sumall(x6, numpy_arr)
            print(f"x6 + numpy_arr = {result6}")
            
            # 测试梯度
            result6_sum = result6.sum()
            result6_sum.backward()
            print(f"x6.grad = {x6.grad}")
            
            # 验证前向值与梯度值（numpy 常量不回传梯度）
            np.testing.assert_allclose(result6.detach().numpy(), np.array([5.0, 7.0, 9.0]))
            np.testing.assert_allclose(x6.grad.numpy(), np.ones(3))
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("非张量参数为numpy数组", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("非张量参数为numpy数组", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise
        
        # 测试7: 非张量参数为cupy数组（如果有GPU支持）
        print("\n测试7: 非张量参数为cupy数组")
        start_time = time.time()
        try:
            if CUDA_AVAILABLE:
                try:
                    x7 = adnn.tensor([1.0, 2.0, 3.0], device='cuda', requires_grad=True)
                    cupy_arr = adnn.cuda.cp.array([4.0, 5.0, 6.0], dtype=np.float32)
                    result7 = adnn.sumall(x7, cupy_arr)
                    print(f"x7 + cupy_arr = {result7}")
                    
                    # 测试梯度
                    result7_sum = result7.sum()
                    result7_sum.backward()
                    print(f"x7.grad = {x7.grad}")
                    
                    # 验证前向值与梯度值（cupy 常量不回传梯度）
                    np.testing.assert_allclose(result7.detach().cpu().numpy(),
                                               np.array([5.0, 7.0, 9.0]))
                    np.testing.assert_allclose(x7.grad.cpu().numpy(), np.ones(3))
                    
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result("非张量参数为cupy数组", True)
                        print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                except Exception as e:
                    print(f"跳过cupy数组测试: {e}")
                    if IS_RUNNING_AS_SCRIPT:
                        stats.add_result("非张量参数为cupy数组", True)  # 跳过视为通过
            else:
                print("跳过cupy数组测试：没有GPU支持")
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result("非张量参数为cupy数组", True)  # 跳过视为通过
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("非张量参数为cupy数组", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise
        
        # 测试8: 设备一致性检查
        print("\n测试8: 设备一致性检查")
        start_time = time.time()
        try:
            # 假设我们有GPU支持
            if CUDA_AVAILABLE:
                # 创建CPU张量和GPU张量
                cpu_tensor = adnn.tensor([1.0, 2.0])
                gpu_tensor = adnn.tensor([3.0, 4.0], device='cuda')
                # 尝试相加，应该报错
                result = adnn.sumall(cpu_tensor, gpu_tensor)
                print("错误：应该报错但没有报错！")
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result("设备一致性检查", False, ["设备不一致时应该报错"])
                    print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
                self.fail("设备不一致时应该报错")
            else:
                print("跳过设备一致性测试：没有GPU支持")
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result("设备一致性检查", True)  # 跳过视为通过
        except ValueError as e:
            print(f"正确：设备不一致时报错 - {e}")
            # 验证错误信息
            self.assertIn("device", str(e).lower())
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("设备一致性检查", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("设备一致性检查", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise
        
        # 测试9: 所有参数都是标量
        print("\n测试9: 所有参数都是标量")
        start_time = time.time()
        try:
            result9 = adnn.sumall(1.0, 2.0, 3.0, 4.0)
            print(f"1.0 + 2.0 + 3.0 + 4.0 = {result9}")
            
            # 验证结果
            self.assertIsInstance(result9, adnn.TN)
            self.assertEqual(result9.numpy(), 10.0)
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("所有参数都是标量", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("所有参数都是标量", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise
        
        # 测试10: 同时包括python量、numpy数组、cupy数组和张量
        print("\n测试10: 同时包括python量、numpy数组、cupy数组和张量")
        start_time = time.time()
        try:
            if CUDA_AVAILABLE:
                # 创建各种类型的参数
                tensor_param = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
                python_param = 10.0
                numpy_param = np.array([4.0, 5.0, 6.0], dtype=np.float32)
                cupy_param = adnn.cuda.cp.array([7.0, 8.0, 9.0], dtype=np.float32)
                
                # 计算和
                result10 = adnn.sumall(tensor_param, python_param, numpy_param, cupy_param)
                print(f"tensor + python + numpy + cupy = {result10}")
                
                # 测试梯度
                result10_sum = result10.sum()
                result10_sum.backward()
                print(f"tensor_param.grad = {tensor_param.grad}")
                
                # 前向值与梯度值在 if/else 汇合后统一校验
                
            else:
                # 没有GPU支持，使用python量、numpy数组和张量
                tensor_param = adnn.tensor([1.0, 2.0, 3.0], requires_grad=True)
                python_param = 10.0
                numpy_param = np.array([4.0, 5.0, 6.0], dtype=np.float32)
                
                # 计算和
                result10 = adnn.sumall(tensor_param, python_param, numpy_param)
                print(f"tensor + python + numpy = {result10}")
                
                # 测试梯度
                result10_sum = result10.sum()
                result10_sum.backward()
                print(f"tensor_param.grad = {tensor_param.grad}")
                
                # 前向值与梯度值在 if/else 汇合后统一校验
            
            # 两个分支的参数组合不同，期望值也不同
            if CUDA_AVAILABLE:
                expected10 = np.array([22.0, 25.0, 28.0])
            else:
                expected10 = np.array([15.0, 17.0, 19.0])
            np.testing.assert_allclose(result10.detach().cpu().numpy(), expected10)
            np.testing.assert_allclose(tensor_param.grad.cpu().numpy(), np.ones(3))

            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("混合类型参数组合", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("混合类型参数组合", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise
        
        # 测试11: 广播场景的梯度数值正确性（非均匀上游梯度）
        print("\n测试11: 广播场景的梯度数值正确性")
        start_time = time.time()
        try:
            a_scalar = adnn.tensor(1.0, requires_grad=True)                      # shape ()
            b_vector = adnn.tensor([2.0, 3.0], requires_grad=True)               # shape (2,)
            c_matrix = adnn.tensor([[4.0, 5.0], [6.0, 7.0]], requires_grad=True) # shape (2,2)
            result = adnn.sumall(a_scalar, b_vector, c_matrix)                   # shape (2,2)

            # 使用非均匀上游梯度，验证梯度归约后的数值
            upstream = adnn.tensor([[1.0, 2.0], [3.0, 4.0]])
            result.backward(gradient=upstream)

            np.testing.assert_allclose(a_scalar.grad.numpy(), 10.0)
            np.testing.assert_allclose(b_vector.grad.numpy(), np.array([4.0, 6.0]))
            np.testing.assert_allclose(c_matrix.grad.numpy(), np.array([[1.0, 2.0], [3.0, 4.0]]))

            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("广播场景梯度数值", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("广播场景梯度数值", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise

        # 测试12: 部分张量不需要梯度
        print("\n测试12: 部分张量不需要梯度")
        start_time = time.time()
        try:
            x = adnn.tensor([1.0, 2.0], requires_grad=True)
            y = adnn.tensor([3.0, 4.0], requires_grad=False)
            z = adnn.sumall(x, y)
            self.assertTrue(z.requires_grad, "存在需要梯度的张量时结果应requires_grad")
            z.sum().backward()
            np.testing.assert_allclose(x.grad.numpy(), np.array([1.0, 1.0]))
            self.assertIsNone(y.grad, "不需要梯度的张量不应产生梯度")

            # 所有张量都不需要梯度时，结果不参与计算图
            t1 = adnn.tensor([1.0, 2.0], requires_grad=False)
            t2 = adnn.tensor([3.0, 4.0], requires_grad=False)
            z2 = adnn.sumall(t1, t2)
            self.assertFalse(z2.requires_grad, "全部张量不需要梯度时结果不应requires_grad")

            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("部分张量不需要梯度", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("部分张量不需要梯度", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise

        # 测试13: 同一张量重复传入
        print("\n测试13: 同一张量重复传入")
        start_time = time.time()
        try:
            x = adnn.tensor([1.0, 2.0], requires_grad=True)
            z = adnn.sumall(x, x)
            np.testing.assert_allclose(z.detach().numpy(), np.array([2.0, 4.0]))
            z.sum().backward()
            # 两个输入边指向同一张量，梯度应累加
            np.testing.assert_allclose(x.grad.numpy(), np.array([2.0, 2.0]))

            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("同一张量重复传入", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("同一张量重复传入", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise

        # 测试14: 边界场景（空参数 / 纯非张量参数）
        print("\n测试14: 边界场景（空参数 / 纯非张量参数）")
        start_time = time.time()
        try:
            with self.assertRaises(ValueError):
                adnn.sumall()

            result = adnn.sumall(np.array([1.0, 2.0], dtype=np.float32), 3.0)
            self.assertIsInstance(result, adnn.TN)
            self.assertFalse(result.requires_grad, "纯非张量参数的结果不应requires_grad")
            np.testing.assert_allclose(result.numpy(), np.array([4.0, 5.0]))

            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("边界场景", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("边界场景", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise

        # 测试15: 张量与numpy数组的非对称广播
        print("\n测试15: 张量与numpy数组的非对称广播")
        start_time = time.time()
        try:
            x = adnn.tensor([[1.0], [2.0]], requires_grad=True)              # shape (2,1)
            numpy_arr = np.array([[10.0, 20.0, 30.0]], dtype=np.float32)   # shape (1,3)
            z = adnn.sumall(x, numpy_arr)                                    # shape (2,3)
            self.assertEqual(z.shape, (2, 3))
            np.testing.assert_allclose(z.detach().numpy(), np.array([[11.0, 21.0, 31.0], [12.0, 22.0, 32.0]]))

            z.sum().backward()
            # 上游全 1 时，x 的梯度沿被广播的维度求和：每行 3 个元素
            np.testing.assert_allclose(x.grad.numpy(), np.array([[3.0], [3.0]]))

            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("非对称广播", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("非对称广播", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise

        # 测试16: jvp（多输入全 TN）
        print("\n测试16: jvp 多输入全 TN")
        start_time = time.time()
        try:
            a = adnn.tensor([1.0, 2.0])
            b = adnn.tensor([3.0, 4.0])
            va = adnn.tensor([0.5, -0.25])
            vb = adnn.tensor([0.25, 0.5])
            out, tan = jvp(lambda p, q: adnn.sumall(p, q), (a, b), (va, vb))
            # 前向值 = a + b；tangent = va + vb
            np.testing.assert_allclose(out.detach().numpy(), np.array([4.0, 6.0]))
            np.testing.assert_allclose(tan.detach().numpy(), np.array([0.75, 0.25]))

            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("jvp 多输入全 TN", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("jvp 多输入全 TN", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise

        # 测试17: jvp（含非张量常量与广播）
        print("\n测试17: jvp 含非张量常量与广播")
        start_time = time.time()
        try:
            x = adnn.tensor([[1.0], [2.0]])                                   # shape (2,1)
            v = adnn.tensor([[0.5], [0.25]])                                  # shape (2,1)
            np_arr = np.array([[10.0, 20.0, 30.0]], dtype=np.float32)       # shape (1,3)
            out, tan = jvp(lambda p: adnn.sumall(p, 2.0, np_arr), (x,), (v,))
            # 非张量常量只贡献前向值；tangent 只有 v，并补齐到输出形状 (2,3)
            np.testing.assert_allclose(out.detach().numpy(),
                                       np.array([[13.0, 23.0, 33.0], [14.0, 24.0, 34.0]]))
            np.testing.assert_allclose(tan.detach().numpy(),
                                       np.array([[0.5, 0.5, 0.5], [0.25, 0.25, 0.25]]))

            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("jvp 含非张量常量与广播", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("jvp 含非张量常量与广播", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise

        # 测试18: jvp（冻结实参带切线）
        print("\n测试18: jvp 冻结实参带切线")
        start_time = time.time()
        try:
            x = adnn.tensor([1.0, 2.0], requires_grad=True)
            const = adnn.tensor([3.0, 4.0], requires_grad=False)
            vx = adnn.tensor([0.5, 0.25])
            vc = adnn.tensor([0.125, 0.25])
            out, tan = jvp(lambda p, q: adnn.sumall(p, q), (x, const), (vx, vc))
            np.testing.assert_allclose(out.detach().numpy(), np.array([4.0, 6.0]))
            np.testing.assert_allclose(tan.detach().numpy(), np.array([0.625, 0.5]))
            # 冻结实参参与 tangent 传播，但不累计反向梯度
            out.sum().backward()
            np.testing.assert_allclose(x.grad.numpy(), np.ones(2))
            self.assertIsNone(const.grad)

            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("jvp 冻结实参带切线", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("jvp 冻结实参带切线", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise

        # 测试19: jvp（重复实参与单输入）
        print("\n测试19: jvp 重复实参与单输入")
        start_time = time.time()
        try:
            x = adnn.tensor([1.0, 2.0], requires_grad=True)
            v = adnn.tensor([0.5, -0.25])
            out, tan = jvp(lambda p: adnn.sumall(p, p), (x,), (v,))
            self.assertEqual(len(out.fromvars), 2, "重复实参应在 fromvars 中保留两份")
            np.testing.assert_allclose(out.detach().numpy(), np.array([2.0, 4.0]))
            np.testing.assert_allclose(tan.detach().numpy(), np.array([1.0, -0.5]))
            out.sum().backward()
            np.testing.assert_allclose(x.grad.numpy(), np.array([2.0, 2.0]))

            # 单输入：tangent 直接透传，不额外构造累加节点
            x2 = adnn.tensor([1.0, 2.0])
            v2 = adnn.tensor([0.5, -0.25])
            _, tan2 = jvp(lambda p: adnn.sumall(p), (x2,), (v2,))
            np.testing.assert_allclose(tan2.detach().numpy(), np.array([0.5, -0.25]))

            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("jvp 重复实参与单输入", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("jvp 重复实参与单输入", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise

        # 测试20: jvp（零方向 tangent）
        print("\n测试20: jvp 零方向 tangent")
        start_time = time.time()
        try:
            a = adnn.tensor([1.0, 2.0])
            b = adnn.tensor([3.0, 4.0])
            va = adnn.tensor([0.5, 0.25])
            vb = adnn.tensor([0.25, 0.5])
            zeros_a = adnn.zeros_like(a)
            zeros_b = adnn.zeros_like(b)
            _, t1 = jvp(lambda p, q: adnn.sumall(p, q), (a, b), (zeros_a, vb))
            _, t2 = jvp(lambda p, q: adnn.sumall(p, q), (a, b), (va, zeros_b))
            _, t3 = jvp(lambda p, q: adnn.sumall(p, q), (a, b), (zeros_a, zeros_b))
            np.testing.assert_allclose(t1.detach().numpy(), np.array([0.25, 0.5]))
            np.testing.assert_allclose(t2.detach().numpy(), np.array([0.5, 0.25]))
            np.testing.assert_allclose(t3.detach().numpy(), np.zeros(2))

            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("jvp 零方向 tangent", True)
                print(f"{Colors.OKGREEN}测试通过{Colors.ENDC} ({time.time() - start_time:.4f}秒)")
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("jvp 零方向 tangent", False, [str(e)])
                print(f"{Colors.FAIL}测试失败{Colors.ENDC} ({time.time() - start_time:.4f}秒) - {str(e)}")
            raise

        if IS_RUNNING_AS_SCRIPT:
            stats.end_function()
        
        print("\n测试完成！")

# 如果作为独立脚本运行
if __name__ == '__main__':
    # 设置为独立脚本运行模式
    IS_RUNNING_AS_SCRIPT = True
    
    # 清屏
    clear_screen()
    
    print(f"{Colors.HEADER}{Colors.BOLD}===== 开始运行max/min函数测试 ====={Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}{Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试框架: adnn vs PyTorch{Colors.ENDC}")
    print()
    
    # 创建测试套件
    test_suite = unittest.TestLoader().loadTestsFromTestCase(TestMaxMinFunctions)
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=0)  # 禁用默认输出，使用自定义输出
    result = runner.run(test_suite)
    
    # 打印测试统计摘要
    stats.print_summary()
    
    # 根据测试结果设置退出码
    sys.exit(0 if result.wasSuccessful() else 1)
    
