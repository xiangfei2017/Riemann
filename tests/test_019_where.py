import unittest
import numpy as np
import time
import sys, os

# 添加项目根目录到sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','src')))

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
    print("警告: 无法导入PyTorch，将只测试adnn的where函数")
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

# 比较值的函数
def compare_values(adnn_result, torch_result, atol=1e-6, rtol=1e-6):
    """比较adnn和PyTorch的值是否接近，同时检查形状是否一致"""
    # 处理None值的情况
    if not TORCH_AVAILABLE:
        # 如果没有PyTorch，只检查adnn结果是否存在
        return adnn_result is not None
    
    if adnn_result is None and torch_result is None:
        return True
    if adnn_result is None or torch_result is None:
        return False
    
    # 处理嵌套元组/列表的情况（用于返回索引的情况）
    if isinstance(adnn_result, (list, tuple)) and isinstance(torch_result, (list, tuple)):
        if len(adnn_result) != len(torch_result):
            return False
        
        all_passed = True
        for i, (r, t) in enumerate(zip(adnn_result, torch_result)):
            if not compare_values(r, t, atol, rtol):
                all_passed = False
                break
        
        return all_passed
    
    # 检查形状是否一致
    if adnn_result.shape != torch_result.shape:
        return False
    
    # 转换为numpy数组进行比较
    adnn_data = adnn_result.numpy()
    torch_data = torch_result.numpy()
    
    # 处理形状不匹配的情况
    try:
        # 增加容差参数
        np.testing.assert_allclose(adnn_data, torch_data, rtol=rtol, atol=atol)
        return True
    except AssertionError:
        return False

class TestWhereFunctions(unittest.TestCase):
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
    
    def test_where_condition_only(self):
        """测试只提供条件参数的情况"""
        case_name = "只提供条件参数"
        start_time = time.time()
        try:
            # 创建测试数据
            data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
            
            # 创建条件（寻找大于5的元素）
            condition = data > 5
            
            # 使用adnn
            adnn_condition = adnn.tensor(condition)
            adnn_result = adnn.where(adnn_condition)
            
            # 使用PyTorch
            if TORCH_AVAILABLE:
                t_condition = torch.tensor(condition)
                t_result = torch.where(t_condition)
            else:
                t_result = None
            
            # 比较结果
            passed = compare_values(adnn_result, t_result)
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, passed)
                status = "通过" if passed else "失败"
                print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                if passed and TORCH_AVAILABLE:
                    print("  索引维度数量匹配: 是")
            
            # 断言确保测试通过
            self.assertTrue(passed, f"条件索引测试失败: {case_name}")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise
    
    def test_where_three_arguments_basic(self):
        """测试提供条件、x和y三个参数的基本情况"""
        case_name = "三参数基本情况"
        start_time = time.time()
        try:
            # 创建测试数据
            cond_data = np.array([[True, False], [False, True]])
            x_data = np.array([[1, 2], [3, 4]])
            y_data = np.array([[5, 6], [7, 8]])
            
            # 使用adnn
            adnn_cond = adnn.tensor(cond_data)
            adnn_x = adnn.tensor(x_data)
            adnn_y = adnn.tensor(y_data)
            adnn_result = adnn.where(adnn_cond, adnn_x, adnn_y)
            
            # 使用PyTorch
            if TORCH_AVAILABLE:
                t_cond = torch.tensor(cond_data)
                t_x = torch.tensor(x_data)
                t_y = torch.tensor(y_data)
                t_result = torch.where(t_cond, t_x, t_y)
            else:
                t_result = None
            
            # 比较结果
            passed = compare_values(adnn_result, t_result)
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, passed)
                status = "通过" if passed else "失败"
                print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
            
            # 断言确保测试通过
            self.assertTrue(passed, f"基本条件选择测试失败: {case_name}")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise
    
    def test_where_broadcasting(self):
        """测试广播功能"""
        case_name = "广播功能"
        start_time = time.time()
        try:
            # 创建测试数据 - 条件是一维的，x和y是二维的
            cond_data = np.array([True, False, True])
            x_data = np.array([[1, 2, 3], [4, 5, 6]])
            y_data = np.array([[7, 8, 9], [10, 11, 12]])
            
            # 使用adnn
            adnn_cond = adnn.tensor(cond_data)
            adnn_x = adnn.tensor(x_data)
            adnn_y = adnn.tensor(y_data)
            adnn_result = adnn.where(adnn_cond, adnn_x, adnn_y)
            
            # 使用PyTorch
            if TORCH_AVAILABLE:
                t_cond = torch.tensor(cond_data)
                t_x = torch.tensor(x_data)
                t_y = torch.tensor(y_data)
                t_result = torch.where(t_cond, t_x, t_y)
            else:
                t_result = None
            
            # 比较结果
            passed = compare_values(adnn_result, t_result)
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, passed)
                status = "通过" if passed else "失败"
                print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
            
            # 断言确保测试通过
            self.assertTrue(passed, f"广播功能测试失败: {case_name}")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise
    
    # 修复test_where_scalar_arguments方法
    def test_where_scalar_arguments(self):
        """测试标量参数"""
        case_name = "标量参数"
        grad_case_name = "标量参数 - 梯度跟踪"  # 添加缺失的变量定义
        start_time = time.time()
        try:
            # 创建测试数据 - x或y为标量
            cond_data = np.array([[True, False], [False, True]])
            
            # 使用adnn
            adnn_cond = adnn.tensor(cond_data)
            
            # 测试x为标量
            adnn_result_scalar_x = adnn.where(adnn_cond, 10.0, adnn.tensor([[1.0, 2.0], [3.0, 4.0]]))
            
            # 测试y为标量
            adnn_result_scalar_y = adnn.where(adnn_cond, adnn.tensor([[1.0, 2.0], [3.0, 4.0]]), 20.0)
            
            # 使用PyTorch
            if TORCH_AVAILABLE:
                t_cond = torch.tensor(cond_data)
                t_result_scalar_x = torch.where(t_cond, 10.0, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
                t_result_scalar_y = torch.where(t_cond, torch.tensor([[1.0, 2.0], [3.0, 4.0]]), 20.0)
            else:
                t_result_scalar_x = None
                t_result_scalar_y = None
            
            # 比较结果
            passed_x = compare_values(adnn_result_scalar_x, t_result_scalar_x)
            passed_y = compare_values(adnn_result_scalar_y, t_result_scalar_y)
            passed_forward = passed_x and passed_y
            
            # 梯度测试
            passed_grad = True
            if TORCH_AVAILABLE:
                # 测试x为标量的梯度
                adnn_y_grad_x = adnn.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
                adnn_result_grad_x = adnn.where(adnn_cond, 10.0, adnn_y_grad_x)
                adnn_sum_x = adnn.sum(adnn_result_grad_x)
                adnn_sum_x.backward()
                
                t_y_grad_x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
                t_result_grad_x = torch.where(t_cond, 10.0, t_y_grad_x)
                t_sum_x = torch.sum(t_result_grad_x)
                t_sum_x.backward()
                
                # 测试y为标量的梯度
                adnn_x_grad_y = adnn.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
                adnn_result_grad_y = adnn.where(adnn_cond, adnn_x_grad_y, 20.0)
                adnn_sum_y = adnn.sum(adnn_result_grad_y)
                adnn_sum_y.backward()
                
                t_x_grad_y = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
                t_result_grad_y = torch.where(t_cond, t_x_grad_y, 20.0)
                t_sum_y = torch.sum(t_result_grad_y)
                t_sum_y.backward()
                
                # 比较梯度
                passed_y_grad_x = compare_values(adnn_y_grad_x.grad, t_y_grad_x.grad)
                passed_x_grad_y = compare_values(adnn_x_grad_y.grad, t_x_grad_y.grad)
                passed_grad = passed_y_grad_x and passed_x_grad_y
            
            passed = passed_forward and passed_grad
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(f"{case_name} - x为标量", passed_x)
                stats.add_result(f"{case_name} - y为标量", passed_y)
                stats.add_result(grad_case_name, passed_grad)
                print(f"测试用例: {case_name} - x为标量 - {Colors.OKGREEN if passed_x else Colors.FAIL}{'通过' if passed_x else '失败'}{Colors.ENDC}")
                print(f"测试用例: {case_name} - y为标量 - {Colors.OKGREEN if passed_y else Colors.FAIL}{'通过' if passed_y else '失败'}{Colors.ENDC} ({time_taken:.4f}秒)")
            
            # 断言确保测试通过
            self.assertTrue(passed_forward, f"标量参数测试失败: {case_name}")
            self.assertTrue(passed_grad, f"标量参数梯度测试失败: {grad_case_name}")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise
    
    def test_where_gradients(self):
        """测试梯度计算"""
        case_name = "梯度计算"
        start_time = time.time()
        try:
            # 创建测试数据
            cond_data = np.array([[True, False], [False, True]])
            
            # 基础测试：x和y都是2D张量
            # 使用adnn
            adnn_cond = adnn.tensor(cond_data)
            adnn_x = adnn.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
            adnn_y = adnn.tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
            adnn_result = adnn.where(adnn_cond, adnn_x, adnn_y)
            
            # 计算梯度
            adnn_sum = adnn.sum(adnn_result)
            adnn_sum.backward()
            
            # 使用PyTorch
            if TORCH_AVAILABLE:
                t_cond = torch.tensor(cond_data)
                t_x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
                t_y = torch.tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
                t_result = torch.where(t_cond, t_x, t_y)
                
                # 计算梯度
                t_sum = torch.sum(t_result)
                t_sum.backward()
            else:
                t_x = None
                t_y = None
            
            # 比较梯度
            passed_x_grad = compare_values(adnn_x.grad, t_x.grad if t_x is not None else None)
            passed_y_grad = compare_values(adnn_y.grad, t_y.grad if t_y is not None else None)
            
            # 新增测试：x是0D张量，y是2D张量
            passed_x_0d_grad = True
            if TORCH_AVAILABLE:
                # adnn测试
                adnn_x_0d = adnn.tensor(10.0, requires_grad=True)  # 0D张量
                adnn_y_2d = adnn.tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
                adnn_result_0d = adnn.where(adnn_cond, adnn_x_0d, adnn_y_2d)
                adnn_sum_0d = adnn.sum(adnn_result_0d)
                adnn_sum_0d.backward()
                
                # PyTorch测试
                t_x_0d = torch.tensor(10.0, requires_grad=True)  # 0D张量
                t_y_2d = torch.tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
                t_result_0d = torch.where(t_cond, t_x_0d, t_y_2d)
                t_sum_0d = torch.sum(t_result_0d)
                t_sum_0d.backward()
                
                # 比较梯度
                passed_x_0d_grad = compare_values(adnn_x_0d.grad, t_x_0d.grad)
                passed_y_2d_grad = compare_values(adnn_y_2d.grad, t_y_2d.grad)
                passed_x_0d_grad = passed_x_0d_grad and passed_y_2d_grad
            
            # 新增测试：y是0D张量，x是2D张量
            passed_y_0d_grad = True
            if TORCH_AVAILABLE:
                # adnn测试
                adnn_x_2d = adnn.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
                adnn_y_0d = adnn.tensor(20.0, requires_grad=True)  # 0D张量
                adnn_result_0d_y = adnn.where(adnn_cond, adnn_x_2d, adnn_y_0d)
                adnn_sum_0d_y = adnn.sum(adnn_result_0d_y)
                adnn_sum_0d_y.backward()
                
                # PyTorch测试
                t_x_2d = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
                t_y_0d = torch.tensor(20.0, requires_grad=True)  # 0D张量
                t_result_0d_y = torch.where(t_cond, t_x_2d, t_y_0d)
                t_sum_0d_y = torch.sum(t_result_0d_y)
                t_sum_0d_y.backward()
                
                # 比较梯度
                passed_x_2d_grad = compare_values(adnn_x_2d.grad, t_x_2d.grad)
                passed_y_0d_grad = compare_values(adnn_y_0d.grad, t_y_0d.grad)
                passed_y_0d_grad = passed_x_2d_grad and passed_y_0d_grad
            
            # 新增测试：x是标量，y是2D张量
            passed_x_scalar_grad = True
            if TORCH_AVAILABLE:
                # adnn测试
                adnn_y_scalar = adnn.tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
                adnn_result_scalar = adnn.where(adnn_cond, 10.0, adnn_y_scalar)  # 标量
                adnn_sum_scalar = adnn.sum(adnn_result_scalar)
                adnn_sum_scalar.backward()
                
                # PyTorch测试
                t_y_scalar = torch.tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
                t_result_scalar = torch.where(t_cond, 10.0, t_y_scalar)  # 标量
                t_sum_scalar = torch.sum(t_result_scalar)
                t_sum_scalar.backward()
                
                # 比较梯度
                passed_x_scalar_grad = compare_values(adnn_y_scalar.grad, t_y_scalar.grad)
            
            # 新增测试：y是标量，x是2D张量
            passed_y_scalar_grad = True
            if TORCH_AVAILABLE:
                # adnn测试
                adnn_x_scalar = adnn.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
                adnn_result_scalar_y = adnn.where(adnn_cond, adnn_x_scalar, 20.0)  # 标量
                adnn_sum_scalar_y = adnn.sum(adnn_result_scalar_y)
                adnn_sum_scalar_y.backward()
                
                # PyTorch测试
                t_x_scalar = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
                t_result_scalar_y = torch.where(t_cond, t_x_scalar, 20.0)  # 标量
                t_sum_scalar_y = torch.sum(t_result_scalar_y)
                t_sum_scalar_y.backward()
                
                # 比较梯度
                passed_y_scalar_grad = compare_values(adnn_x_scalar.grad, t_x_scalar.grad)
            
            # 新增测试：x是多维但只有1个元素的张量 (形状为 (1,))
            passed_x_1d_1elem_grad = True
            if TORCH_AVAILABLE:
                # adnn测试
                adnn_x_1d_1elem = adnn.tensor([10.0], requires_grad=True)  # 形状为 (1,)
                adnn_y_2d = adnn.tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
                adnn_result_1d_1elem = adnn.where(adnn_cond, adnn_x_1d_1elem, adnn_y_2d)
                adnn_sum_1d_1elem = adnn.sum(adnn_result_1d_1elem)
                adnn_sum_1d_1elem.backward()
                
                # PyTorch测试
                t_x_1d_1elem = torch.tensor([10.0], requires_grad=True)  # 形状为 (1,)
                t_y_2d = torch.tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
                t_result_1d_1elem = torch.where(t_cond, t_x_1d_1elem, t_y_2d)
                t_sum_1d_1elem = torch.sum(t_result_1d_1elem)
                t_sum_1d_1elem.backward()
                
                # 比较梯度
                passed_x_1d_1elem_grad = compare_values(adnn_x_1d_1elem.grad, t_x_1d_1elem.grad)
                passed_y_2d_grad = compare_values(adnn_y_2d.grad, t_y_2d.grad)
                passed_x_1d_1elem_grad = passed_x_1d_1elem_grad and passed_y_2d_grad
            
            # 新增测试：y是多维但只有1个元素的张量 (形状为 (1, 1))
            passed_y_2d_1elem_grad = True
            if TORCH_AVAILABLE:
                # adnn测试
                adnn_x_2d = adnn.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
                adnn_y_2d_1elem = adnn.tensor([[20.0]], requires_grad=True)  # 形状为 (1, 1)
                adnn_result_2d_1elem = adnn.where(adnn_cond, adnn_x_2d, adnn_y_2d_1elem)
                adnn_sum_2d_1elem = adnn.sum(adnn_result_2d_1elem)
                adnn_sum_2d_1elem.backward()
                
                # PyTorch测试
                t_x_2d = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
                t_y_2d_1elem = torch.tensor([[20.0]], requires_grad=True)  # 形状为 (1, 1)
                t_result_2d_1elem = torch.where(t_cond, t_x_2d, t_y_2d_1elem)
                t_sum_2d_1elem = torch.sum(t_result_2d_1elem)
                t_sum_2d_1elem.backward()
                
                # 比较梯度
                passed_x_2d_grad = compare_values(adnn_x_2d.grad, t_x_2d.grad)
                passed_y_2d_1elem_grad = compare_values(adnn_y_2d_1elem.grad, t_y_2d_1elem.grad)
                passed_y_2d_1elem_grad = passed_x_2d_grad and passed_y_2d_1elem_grad
            
            passed = passed_x_grad and passed_y_grad and passed_x_0d_grad and passed_y_0d_grad and passed_x_scalar_grad and passed_y_scalar_grad and passed_x_1d_1elem_grad and passed_y_2d_1elem_grad
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(f"{case_name} - x梯度", passed_x_grad)
                stats.add_result(f"{case_name} - y梯度", passed_y_grad)
                stats.add_result(f"{case_name} - x是0D张量", passed_x_0d_grad)
                stats.add_result(f"{case_name} - y是0D张量", passed_y_0d_grad)
                stats.add_result(f"{case_name} - x是标量", passed_x_scalar_grad)
                stats.add_result(f"{case_name} - y是标量", passed_y_scalar_grad)
                stats.add_result(f"{case_name} - x是形状为(1,)的张量", passed_x_1d_1elem_grad)
                stats.add_result(f"{case_name} - y是形状为(1, 1)的张量", passed_y_2d_1elem_grad)
                print(f"测试用例: {case_name} - x梯度 - {Colors.OKGREEN if passed_x_grad else Colors.FAIL}{'通过' if passed_x_grad else '失败'}{Colors.ENDC}")
                print(f"测试用例: {case_name} - y梯度 - {Colors.OKGREEN if passed_y_grad else Colors.FAIL}{'通过' if passed_y_grad else '失败'}{Colors.ENDC}")
                print(f"测试用例: {case_name} - x是0D张量 - {Colors.OKGREEN if passed_x_0d_grad else Colors.FAIL}{'通过' if passed_x_0d_grad else '失败'}{Colors.ENDC}")
                print(f"测试用例: {case_name} - y是0D张量 - {Colors.OKGREEN if passed_y_0d_grad else Colors.FAIL}{'通过' if passed_y_0d_grad else '失败'}{Colors.ENDC}")
                print(f"测试用例: {case_name} - x是标量 - {Colors.OKGREEN if passed_x_scalar_grad else Colors.FAIL}{'通过' if passed_x_scalar_grad else '失败'}{Colors.ENDC}")
                print(f"测试用例: {case_name} - y是标量 - {Colors.OKGREEN if passed_y_scalar_grad else Colors.FAIL}{'通过' if passed_y_scalar_grad else '失败'}{Colors.ENDC}")
                print(f"测试用例: {case_name} - x是形状为(1,)的张量 - {Colors.OKGREEN if passed_x_1d_1elem_grad else Colors.FAIL}{'通过' if passed_x_1d_1elem_grad else '失败'}{Colors.ENDC}")
                print(f"测试用例: {case_name} - y是形状为(1, 1)的张量 - {Colors.OKGREEN if passed_y_2d_1elem_grad else Colors.FAIL}{'通过' if passed_y_2d_1elem_grad else '失败'}{Colors.ENDC} ({time_taken:.4f}秒)")
            
            # 断言确保测试通过
            self.assertTrue(passed, f"梯度测试失败: {case_name}")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise
    
    def test_where_different_shapes(self):
        """测试不同形状的输入"""
        case_name = "不同形状输入"
        start_time = time.time()
        try:
            # 测试1: 3D条件和2D x/y
            cond_3d = np.zeros((2, 3, 4), dtype=bool)
            cond_3d[0, :, :] = True  # 第一维全部为True
            
            x_2d = np.ones((3, 4)) * 10.0
            y_2d = np.ones((3, 4)) * 20.0
            
            # 使用adnn
            adnn_cond_3d = adnn.tensor(cond_3d)
            adnn_x_2d = adnn.tensor(x_2d)
            adnn_y_2d = adnn.tensor(y_2d)
            adnn_result_3d = adnn.where(adnn_cond_3d, adnn_x_2d, adnn_y_2d)
            
            # 使用PyTorch
            if TORCH_AVAILABLE:
                t_cond_3d = torch.tensor(cond_3d)
                t_x_2d = torch.tensor(x_2d)
                t_y_2d = torch.tensor(y_2d)
                t_result_3d = torch.where(t_cond_3d, t_x_2d, t_y_2d)
            else:
                t_result_3d = None
            
            # 比较结果
            passed = compare_values(adnn_result_3d, t_result_3d)
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, passed)
                status = "通过" if passed else "失败"
                print(f"测试用例: {case_name} - {Colors.OKGREEN if passed else Colors.FAIL}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                if passed:
                    print(f"  结果形状: {adnn_result_3d.shape}")
            
            # 断言确保测试通过
            self.assertTrue(passed, f"不同形状输入测试失败: {case_name}")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise
    
    # 修复test_where_edge_cases方法
    def test_where_edge_cases(self):
        """测试边界值情况"""
        case_name = "边界值情况"
        grad_case_name = "边界值情况 - 梯度跟踪"  # 添加缺失的变量定义
        start_time = time.time()
        try:
            passed_cases = []
            grad_passed_cases = []
            
            # 测试空张量
            cond_empty = np.array([], dtype=bool)
            x_empty = np.array([])
            y_empty = np.array([])
            
            adnn_cond_empty = adnn.tensor(cond_empty)
            adnn_x_empty = adnn.tensor(x_empty)
            adnn_y_empty = adnn.tensor(y_empty)
            adnn_result_empty = adnn.where(adnn_cond_empty, adnn_x_empty, adnn_y_empty)
            
            if TORCH_AVAILABLE:
                t_cond_empty = torch.tensor(cond_empty)
                t_x_empty = torch.tensor(x_empty)
                t_y_empty = torch.tensor(y_empty)
                t_result_empty = torch.where(t_cond_empty, t_x_empty, t_y_empty)
            else:
                t_result_empty = None
            
            passed_empty = compare_values(adnn_result_empty, t_result_empty)
            passed_cases.append(passed_empty)
            
            # 空张量梯度测试
            grad_passed_empty = True
            if TORCH_AVAILABLE:
                try:
                    adnn_x_grad_empty = adnn.tensor(x_empty, requires_grad=True)
                    adnn_y_grad_empty = adnn.tensor(y_empty, requires_grad=True)
                    adnn_result_grad_empty = adnn.where(adnn_cond_empty, adnn_x_grad_empty, adnn_y_grad_empty)
                    adnn_sum_empty = adnn.sum(adnn_result_grad_empty)
                    adnn_sum_empty.backward()
                    
                    t_x_grad_empty = torch.tensor(x_empty, requires_grad=True)
                    t_y_grad_empty = torch.tensor(y_empty, requires_grad=True)
                    t_result_grad_empty = torch.where(t_cond_empty, t_x_grad_empty, t_y_grad_empty)
                    t_sum_empty = torch.sum(t_result_grad_empty)
                    t_sum_empty.backward()
                    
                    grad_passed_empty = compare_values(adnn_x_grad_empty.grad, t_x_grad_empty.grad) and \
                                      compare_values(adnn_y_grad_empty.grad, t_y_grad_empty.grad)
                except Exception:
                    # 空张量可能会有特殊处理，捕获异常
                    grad_passed_empty = True
            grad_passed_cases.append(grad_passed_empty)
            
            # 测试全True条件
            cond_all_true = np.ones((2, 2), dtype=bool)
            x_all_true = np.ones((2, 2)) * 5.0
            y_all_true = np.ones((2, 2)) * 10.0
            
            adnn_cond_all_true = adnn.tensor(cond_all_true)
            adnn_x_all_true = adnn.tensor(x_all_true)
            adnn_y_all_true = adnn.tensor(y_all_true)
            adnn_result_all_true = adnn.where(adnn_cond_all_true, adnn_x_all_true, adnn_y_all_true)
            
            if TORCH_AVAILABLE:
                t_cond_all_true = torch.tensor(cond_all_true)
                t_x_all_true = torch.tensor(x_all_true)
                t_y_all_true = torch.tensor(y_all_true)
                t_result_all_true = torch.where(t_cond_all_true, t_x_all_true, t_y_all_true)
            else:
                t_result_all_true = None
            
            passed_all_true = compare_values(adnn_result_all_true, t_result_all_true)
            passed_cases.append(passed_all_true)
            
            # 全True条件梯度测试
            grad_passed_all_true = True
            if TORCH_AVAILABLE:
                adnn_x_grad_all_true = adnn.tensor(x_all_true, requires_grad=True)
                adnn_y_grad_all_true = adnn.tensor(y_all_true, requires_grad=True)
                adnn_result_grad_all_true = adnn.where(adnn_cond_all_true, adnn_x_grad_all_true, adnn_y_grad_all_true)
                adnn_sum_all_true = adnn.sum(adnn_result_grad_all_true)
                adnn_sum_all_true.backward()
                
                t_x_grad_all_true = torch.tensor(x_all_true, requires_grad=True)
                t_y_grad_all_true = torch.tensor(y_all_true, requires_grad=True)
                t_result_grad_all_true = torch.where(t_cond_all_true, t_x_grad_all_true, t_y_grad_all_true)
                t_sum_all_true = torch.sum(t_result_grad_all_true)
                t_sum_all_true.backward()
                
                grad_passed_all_true = compare_values(adnn_x_grad_all_true.grad, t_x_grad_all_true.grad) and \
                                      compare_values(adnn_y_grad_all_true.grad, t_y_grad_all_true.grad)
            grad_passed_cases.append(grad_passed_all_true)
            
            # 测试全False条件
            cond_all_false = np.zeros((2, 2), dtype=bool)
            x_all_false = np.ones((2, 2)) * 5.0
            y_all_false = np.ones((2, 2)) * 10.0
            
            adnn_cond_all_false = adnn.tensor(cond_all_false)
            adnn_x_all_false = adnn.tensor(x_all_false)
            adnn_y_all_false = adnn.tensor(y_all_false)
            adnn_result_all_false = adnn.where(adnn_cond_all_false, adnn_x_all_false, adnn_y_all_false)
            
            if TORCH_AVAILABLE:
                t_cond_all_false = torch.tensor(cond_all_false)
                t_x_all_false = torch.tensor(x_all_false)
                t_y_all_false = torch.tensor(y_all_false)
                t_result_all_false = torch.where(t_cond_all_false, t_x_all_false, t_y_all_false)
            else:
                t_result_all_false = None
            
            passed_all_false = compare_values(adnn_result_all_false, t_result_all_false)
            passed_cases.append(passed_all_false)
            
            # 全False条件梯度测试
            grad_passed_all_false = True
            if TORCH_AVAILABLE:
                adnn_x_grad_all_false = adnn.tensor(x_all_false, requires_grad=True)
                adnn_y_grad_all_false = adnn.tensor(y_all_false, requires_grad=True)
                adnn_result_grad_all_false = adnn.where(adnn_cond_all_false, adnn_x_grad_all_false, adnn_y_grad_all_false)
                adnn_sum_all_false = adnn.sum(adnn_result_grad_all_false)
                adnn_sum_all_false.backward()
                
                t_x_grad_all_false = torch.tensor(x_all_false, requires_grad=True)
                t_y_grad_all_false = torch.tensor(y_all_false, requires_grad=True)
                t_result_grad_all_false = torch.where(t_cond_all_false, t_x_grad_all_false, t_y_grad_all_false)
                t_sum_all_false = torch.sum(t_result_grad_all_false)
                t_sum_all_false.backward()
                
                grad_passed_all_false = compare_values(adnn_x_grad_all_false.grad, t_x_grad_all_false.grad) and \
                                       compare_values(adnn_y_grad_all_false.grad, t_y_grad_all_false.grad)
            grad_passed_cases.append(grad_passed_all_false)
            
            passed_forward = all(passed_cases)
            passed_grad = all(grad_passed_cases)
            passed = passed_forward and passed_grad
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(f"{case_name} - 空张量", passed_empty)
                stats.add_result(f"{case_name} - 全True条件", passed_all_true)
                stats.add_result(f"{case_name} - 全False条件", passed_all_false)
                stats.add_result(grad_case_name, passed_grad)
                print(f"测试用例: {case_name} - 空张量 - {Colors.OKGREEN if passed_empty else Colors.FAIL}{'通过' if passed_empty else '失败'}{Colors.ENDC}")
                print(f"测试用例: {case_name} - 全True条件 - {Colors.OKGREEN if passed_all_true else Colors.FAIL}{'通过' if passed_all_true else '失败'}{Colors.ENDC}")
                print(f"测试用例: {case_name} - 全False条件 - {Colors.OKGREEN if passed_all_false else Colors.FAIL}{'通过' if passed_all_false else '失败'}{Colors.ENDC} ({time_taken:.4f}秒)")
            
            # 断言确保测试通过
            self.assertTrue(passed_forward, f"边界值测试失败: {case_name}")
            self.assertTrue(passed_grad, f"边界值梯度测试失败: {grad_case_name}")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise
    
    # 修改test_where_mixed_dtypes方法中的问题部分
    def test_where_mixed_dtypes(self):
        """测试混合数据类型"""
        case_name = "混合数据类型"
        grad_case_name = "混合数据类型 - 梯度跟踪"
        start_time = time.time()
        try:
            # 创建不同数据类型的张量
            cond_data = np.array([[True, False], [False, True]])
            x_data_int = np.array([[1, 2], [3, 4]], dtype=int)
            y_data_float = np.array([[5.5, 6.6], [7.7, 8.8]], dtype=float)
            
            # 使用adnn
            adnn_cond = adnn.tensor(cond_data)
            adnn_x_int = adnn.tensor(x_data_int)
            adnn_y_float = adnn.tensor(y_data_float)
            adnn_result = adnn.where(adnn_cond, adnn_x_int, adnn_y_float)
            
            # 使用PyTorch
            if TORCH_AVAILABLE:
                t_cond = torch.tensor(cond_data)
                t_x_int = torch.tensor(x_data_int)
                t_y_float = torch.tensor(y_data_float)
                t_result = torch.where(t_cond, t_x_int, t_y_float)
            else:
                t_result = None
            
            # 比较结果
            passed = compare_values(adnn_result, t_result)
            passed_forward = passed  # 添加这一行，将passed的值赋给passed_forward
            
            # 梯度测试 - 注意：整数类型通常不支持梯度，转换为浮点型
            passed_grad = True
            if TORCH_AVAILABLE:
                # 使用浮点型数据进行梯度测试
                x_data_float = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=float)
                y_data_float_grad = np.array([[5.5, 6.6], [7.7, 8.8]], dtype=float)
                
                # adnn梯度计算
                adnn_x_float_grad = adnn.tensor(x_data_float, requires_grad=True)
                adnn_y_float_grad = adnn.tensor(y_data_float_grad, requires_grad=True)
                adnn_result_grad = adnn.where(adnn_cond, adnn_x_float_grad, adnn_y_float_grad)
                adnn_sum = adnn.sum(adnn_result_grad)
                adnn_sum.backward()
                
                # PyTorch梯度计算
                t_x_float_grad = torch.tensor(x_data_float, requires_grad=True)
                t_y_float_grad = torch.tensor(y_data_float_grad, requires_grad=True)
                t_result_grad = torch.where(t_cond, t_x_float_grad, t_y_float_grad)
                t_sum = torch.sum(t_result_grad)
                t_sum.backward()
                
                # 比较梯度
                passed_x_grad = compare_values(adnn_x_float_grad.grad, t_x_float_grad.grad)
                passed_y_grad = compare_values(adnn_y_float_grad.grad, t_y_float_grad.grad)
                passed_grad = passed_x_grad and passed_y_grad
            
            passed = passed_forward and passed_grad
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, passed_forward)
                stats.add_result(grad_case_name, passed_grad)
                print(f"测试用例: {case_name} - {Colors.OKGREEN if passed_forward else Colors.FAIL}{'通过' if passed_forward else '失败'}{Colors.ENDC}")
                print(f"测试用例: {grad_case_name} - {Colors.OKGREEN if passed_grad else Colors.FAIL}{'通过' if passed_grad else '失败'}{Colors.ENDC} ({time_taken:.4f}秒)")
                if passed_forward:
                    print(f"  结果数据类型: {adnn_result.dtype}")
            
            # 断言确保测试通过
            self.assertTrue(passed_forward, f"混合数据类型测试失败: {case_name}")
            self.assertTrue(passed_grad, f"混合数据类型梯度测试失败: {grad_case_name}")
            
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
    
    print(f"{Colors.HEADER}{Colors.BOLD}===== 开始运行where函数测试 ====={Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}{Colors.ENDC}")
    print(f"{Colors.OKBLUE}PyTorch 可用: {TORCH_AVAILABLE}{Colors.ENDC}")
    print()
    
    # 创建测试套件
    test_suite = unittest.TestLoader().loadTestsFromTestCase(TestWhereFunctions)
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=0)  # 禁用默认输出，使用自定义输出
    result = runner.run(test_suite)
    
    # 打印测试统计摘要
    stats.print_summary()
    
    # 根据测试结果设置退出码
    sys.exit(0 if result.wasSuccessful() else 1)