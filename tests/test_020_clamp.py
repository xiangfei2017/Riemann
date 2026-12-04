import unittest
import numpy as np
import time
import sys, os

# 添加项目根目录到sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','src')))

# 导入adnn模块
try:
    import adnn
    from adnn.core import clamp
except ImportError:
    print("无法导入adnn模块，请确保项目路径设置正确")
    sys.exit(1)

# 尝试导入PyTorch进行比较
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    print("警告: 无法导入PyTorch，将只测试adnn的clamp函数")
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
    """比较adnn和PyTorch的值是否接近"""
    # 处理None值的情况
    if not TORCH_AVAILABLE:
        # 如果没有PyTorch，只检查adnn结果是否存在
        return adnn_result is not None
    
    if adnn_result is None and torch_result is None:
        return True
    if adnn_result is None or torch_result is None:
        return False
    
    if adnn_result.shape != torch_result.shape:
        return False

    adnn_data = adnn_result.detach().cpu().numpy()
    torch_data = torch_result.detach().numpy()

    try:
        # 增加容差参数
        np.testing.assert_allclose(adnn_data, torch_data, rtol=rtol, atol=atol)
        return True
    except AssertionError:
        return False

class TestClampFunctions(unittest.TestCase):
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
    
    def run_clamp_test(self, test_case, is_inplace=False):
        """运行单个clamp测试用例"""
        name = test_case['name']
        x_data = test_case['x_data']
        min_val = test_case.get('min', None)
        max_val = test_case.get('max', None)
        
        try:
            # 准备输入数据
            adnn_x = adnn.tensor(x_data)
            
            # 处理min和max是张量的情况
            adnn_min = None
            adnn_max = None
            if isinstance(min_val, dict) and 'data' in min_val:
                # min是张量数据
                adnn_min = adnn.tensor(min_val['data'], requires_grad=min_val.get('requires_grad', False))
                min_val = adnn_min
            if isinstance(max_val, dict) and 'data' in max_val:
                # max是张量数据
                adnn_max = adnn.tensor(max_val['data'], requires_grad=max_val.get('requires_grad', False))
                max_val = adnn_max
            
            # 执行clamp操作
            if is_inplace:
                # 执行原地操作
                adnn_result = adnn_x.clamp_(min_val, max_val) if min_val is not None and max_val is not None else \
                           adnn_x.clamp_(min=min_val) if min_val is not None else \
                           adnn_x.clamp_(max=max_val)
                # 对于原地操作，结果就是输入张量
                adnn_result_data = adnn_x
            else:
                # 处理out参数
                if 'out' in test_case:
                    out_shape = x_data.shape
                    adnn_out = adnn.zeros(out_shape)
                    
                    # 处理min和max是张量的情况
                    # 对于out参数的情况，需要使用标量
                    scalar_min = min_val.item() if hasattr(min_val, 'item') else min_val
                    scalar_max = max_val.item() if hasattr(max_val, 'item') else max_val
                    
                    # 非原地操作支持标量作为参数
                    adnn_result = adnn.clamp(adnn_x, scalar_min, scalar_max, out=adnn_out)
                    adnn_result_data = adnn_out
                else:
                    # 非原地操作支持张量作为位置参数
                    adnn_result = adnn_x.clamp(min_val, max_val)
                    adnn_result_data = adnn_result
            
            # 使用PyTorch进行比较
            if TORCH_AVAILABLE:
                t_x = torch.tensor(x_data)
                
                # 处理min和max是张量的情况
                t_min = None
                t_max = None
                t_min_val = test_case.get('min', None)
                t_max_val = test_case.get('max', None)
                if isinstance(t_min_val, dict) and 'data' in t_min_val:
                    # min是张量数据
                    t_min = torch.tensor(t_min_val['data'], requires_grad=t_min_val.get('requires_grad', False))
                    t_min_val = t_min
                if isinstance(t_max_val, dict) and 'data' in t_max_val:
                    # max是张量数据
                    t_max = torch.tensor(t_max_val['data'], requires_grad=t_max_val.get('requires_grad', False))
                    t_max_val = t_max
                
                if is_inplace:
                    # 执行原地操作
                    t_result = t_x.clamp_(t_min_val, t_max_val) if t_min_val is not None and t_max_val is not None else \
                               t_x.clamp_(min=t_min_val) if t_min_val is not None else \
                               t_x.clamp_(max=t_max_val)
                    t_result_data = t_x
                else:
                    if 'out' in test_case:
                        out_shape = x_data.shape
                        t_out = torch.zeros(out_shape)
                        t_result = torch.clamp(t_x, t_min_val, t_max_val, out=t_out)
                        t_result_data = t_out
                    else:
                        t_result = torch.clamp(t_x, t_min_val, t_max_val)
                        t_result_data = t_result
            else:
                t_result_data = None
            
            # 比较结果
            passed = compare_values(adnn_result_data, t_result_data)
            
            # 梯度测试
            grad_passed = True
            if TORCH_AVAILABLE and test_case.get('grad_test', True):
                # 确保数据类型是浮点型
                if x_data.dtype not in [np.float32, np.float64]:
                    x_data_float = x_data.astype(np.float32)
                else:
                    x_data_float = x_data
                
                # adnn梯度计算
                if is_inplace:
                    # 原地操作不能对需要梯度的叶子节点张量执行
                    adnn_x_leaf = adnn.tensor(x_data_float, requires_grad=True)
                    adnn_x_non_leaf = adnn_x_leaf * 1.0  # 生成非叶子节点张量
                    
                    # 处理min和max是张量的情况
                    adnn_min_grad = None
                    adnn_max_grad = None
                    if isinstance(test_case.get('min'), dict) and 'data' in test_case.get('min'):
                        # min是张量数据，取第一个元素作为标量
                        min_val_grad = test_case['min']['data'].flatten()[0]
                    else:
                        min_val_grad = test_case.get('min')
                    if isinstance(test_case.get('max'), dict) and 'data' in test_case.get('max'):
                        # max是张量数据，取第一个元素作为标量
                        max_val_grad = test_case['max']['data'].flatten()[0]
                    else:
                        max_val_grad = test_case.get('max')
                    
                    if min_val_grad is not None and max_val_grad is not None:
                        adnn_x_non_leaf.clamp_(min_val_grad, max_val_grad)
                    elif min_val_grad is not None:
                        adnn_x_non_leaf.clamp_(min=min_val_grad)
                    else:
                        adnn_x_non_leaf.clamp_(max=max_val_grad)
                    adnn_sum = adnn.sum(adnn_x_non_leaf)
                    adnn_sum.backward()
                    adnn_grad = adnn_x_leaf.grad
                else:
                    adnn_x_grad = adnn.tensor(x_data_float, requires_grad=True)
                    
                    # 处理min和max是张量的情况
                    adnn_min_grad = None
                    adnn_max_grad = None
                    if isinstance(test_case.get('min'), dict) and 'data' in test_case.get('min'):
                        # min是张量数据
                        adnn_min_grad = adnn.tensor(test_case['min']['data'], requires_grad=test_case['min'].get('requires_grad', False))
                    else:
                        adnn_min_grad = test_case.get('min')
                    if isinstance(test_case.get('max'), dict) and 'data' in test_case.get('max'):
                        # max是张量数据
                        adnn_max_grad = adnn.tensor(test_case['max']['data'], requires_grad=test_case['max'].get('requires_grad', False))
                    else:
                        adnn_max_grad = test_case.get('max')
                    
                    # 非原地操作支持张量作为位置参数
                    adnn_result_grad = adnn_x_grad.clamp(adnn_min_grad, adnn_max_grad)
                    adnn_sum = adnn.sum(adnn_result_grad)
                    adnn_sum.backward()
                    adnn_grad = adnn_x_grad.grad
                
                # PyTorch梯度计算
                if is_inplace:
                    t_x_leaf = torch.tensor(x_data_float, requires_grad=True)
                    t_x_non_leaf = t_x_leaf * 1.0  # 生成非叶子节点张量
                    
                    # 处理min和max是张量的情况
                    t_min_grad = None
                    t_max_grad = None
                    if isinstance(test_case.get('min'), dict) and 'data' in test_case.get('min'):
                        # min是张量数据，取第一个元素作为标量
                        min_val_grad = test_case['min']['data'].flatten()[0]
                    else:
                        min_val_grad = test_case.get('min')
                    if isinstance(test_case.get('max'), dict) and 'data' in test_case.get('max'):
                        # max是张量数据，取第一个元素作为标量
                        max_val_grad = test_case['max']['data'].flatten()[0]
                    else:
                        max_val_grad = test_case.get('max')
                    
                    if min_val_grad is not None and max_val_grad is not None:
                        t_x_non_leaf.clamp_(min_val_grad, max_val_grad)
                    elif min_val_grad is not None:
                        t_x_non_leaf.clamp_(min=min_val_grad)
                    else:
                        t_x_non_leaf.clamp_(max=max_val_grad)
                    t_sum = torch.sum(t_x_non_leaf)
                    t_sum.backward()
                    t_grad = t_x_leaf.grad
                else:
                    t_x_grad = torch.tensor(x_data_float, requires_grad=True)
                    
                    # 处理min和max是张量的情况
                    t_min_grad = None
                    t_max_grad = None
                    if isinstance(test_case.get('min'), dict) and 'data' in test_case.get('min'):
                        # min是张量数据
                        t_min_grad = torch.tensor(test_case['min']['data'], requires_grad=test_case['min'].get('requires_grad', False))
                    else:
                        t_min_grad = test_case.get('min')
                    if isinstance(test_case.get('max'), dict) and 'data' in test_case.get('max'):
                        # max是张量数据
                        t_max_grad = torch.tensor(test_case['max']['data'], requires_grad=test_case['max'].get('requires_grad', False))
                    else:
                        t_max_grad = test_case.get('max')
                    
                    # 非原地操作支持张量作为位置参数
                    t_result_grad = torch.clamp(t_x_grad, t_min_grad, t_max_grad)
                    t_sum = torch.sum(t_result_grad)
                    t_sum.backward()
                    t_grad = t_x_grad.grad
                
                grad_passed = compare_values(adnn_grad, t_grad)
            
            # 特殊测试：out参数返回值验证
            if not is_inplace and 'out' in test_case:
                out_passed = (adnn_result is adnn_out)
                if IS_RUNNING_AS_SCRIPT:
                    print(f"  子用例: {name} - out返回值验证 - {Colors.OKGREEN if out_passed else Colors.FAIL}{'通过' if out_passed else '失败'}{Colors.ENDC}")
                return passed and out_passed, grad_passed
            
            # 特殊测试：原地操作返回值验证
            if is_inplace:
                return_passed = (adnn_result is adnn_x)
                if IS_RUNNING_AS_SCRIPT:
                    print(f"  子用例: {name} - 原地返回 - {Colors.OKGREEN if return_passed else Colors.FAIL}{'通过' if return_passed else '失败'}{Colors.ENDC}")
                return passed and return_passed, grad_passed
            
            return passed, grad_passed
            
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                print(f"  子用例: {name} - {Colors.FAIL}错误{Colors.ENDC} - {str(e)}")
            return False, False

    def test_clamp_non_inplace(self):
        """测试非原地函数clamp()的所有场景"""
        case_name = "clamp非原地函数测试组"
        start_time = time.time()
        try:
            # 定义测试用例列表
            test_cases = [
                {
                    "name": "基本clamp功能",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "min": 2.0,
                    "max": 8.0
                },
                {
                    "name": "只设置min参数",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "min": 2.0
                },
                {
                    "name": "只设置max参数",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "max": 6.0
                },
                {
                    "name": "边界值情况 - 所有值在范围内",
                    "x_data": np.array([[3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
                    "min": 2.0,
                    "max": 7.0
                },
                {
                    "name": "边界值情况 - 所有值小于min",
                    "x_data": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                    "min": 5.0
                },
                {
                    "name": "边界值情况 - 所有值大于max",
                    "x_data": np.array([[8.0, 9.0], [10.0, 11.0]], dtype=np.float32),
                    "max": 7.0
                },
                {
                    "name": "标量输入",
                    "x_data": np.array(5.0, dtype=np.float32),
                    "min": 2.0,
                    "max": 8.0
                },
                {
                    "name": "不同形状输入",
                    "x_data": np.random.randn(2, 3, 4).astype(np.float32),
                    "min": -1.0,
                    "max": 1.0
                },
                {
                    "name": "out参数测试",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "min": 2.0,
                    "max": 8.0,
                    "out": True
                },
                {
                    "name": "混合数据类型",
                    "x_data": np.array([[-3, 0, 3], [5, 7, 9]], dtype=np.int32),
                    "min": 2,
                    "max": 8,
                    "grad_test": False  # 整数类型不支持梯度测试
                },
                {
                    "name": "min是可广播张量 (形状为(1,))",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "min": {"data": np.array([2.0], dtype=np.float32), "requires_grad": True}
                },
                {
                    "name": "max是可广播张量 (形状为(1, 1))",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "max": {"data": np.array([[6.0]], dtype=np.float32), "requires_grad": True}
                },
                {
                    "name": "min和max都是可广播张量",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "min": {"data": np.array([2.0], dtype=np.float32), "requires_grad": True},
                    "max": {"data": np.array([[8.0]], dtype=np.float32), "requires_grad": True}
                }
            ]
            
            passed_cases = []
            grad_passed_cases = []
            
            # 执行所有测试用例
            for test_case in test_cases:
                passed, grad_passed = self.run_clamp_test(test_case, is_inplace=False)
                passed_cases.append(passed)
                if grad_passed is not None:
                    grad_passed_cases.append(grad_passed)
                
                # 记录测试结果
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(test_case['name'], passed)
                    if TORCH_AVAILABLE and test_case.get('grad_test', True):
                        stats.add_result(f"{test_case['name']} - 梯度跟踪", grad_passed)
                    print(f"  子用例: {test_case['name']} - 函数值 - {Colors.OKGREEN if passed else Colors.FAIL}{'通过' if passed else '失败'}{Colors.ENDC}")
                    if TORCH_AVAILABLE and test_case.get('grad_test', True):
                        print(f"  子用例: {test_case['name']} - 梯度跟踪 - {Colors.OKGREEN if grad_passed else Colors.FAIL}{'通过' if grad_passed else '失败'}{Colors.ENDC}")
            
            # 计算总结果
            passed_forward = all(passed_cases)
            passed_grad = all(grad_passed_cases) if grad_passed_cases else True
            passed = passed_forward and passed_grad
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                print(f"测试用例组: {case_name} - {Colors.OKGREEN if passed_forward else Colors.FAIL}{'通过' if passed_forward else '失败'}{Colors.ENDC}")
                if TORCH_AVAILABLE:
                    print(f"梯度测试 - {Colors.OKGREEN if passed_grad else Colors.FAIL}{'通过' if passed_grad else '失败'}{Colors.ENDC}")
                print(f" ({time_taken:.4f}秒)")
            
            # 断言确保测试通过
            self.assertTrue(passed_forward, f"clamp非原地函数测试组失败")
            self.assertTrue(passed_grad, f"clamp非原地函数梯度测试失败")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例组: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise

    def test_clamp_inplace(self):
        """测试原地修剪函数clamp_()"""
        case_name = "clamp原地函数测试组"
        start_time = time.time()
        try:
            # 定义测试用例列表
            test_cases = [
                {
                    "name": "基本clamp_功能",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "min": 2.0,
                    "max": 8.0
                },
                {
                    "name": "只设置min参数",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "min": 2.0
                },
                {
                    "name": "只设置max参数",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "max": 6.0
                },
                {
                    "name": "边界值情况 - 所有值在范围内",
                    "x_data": np.array([[3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
                    "min": 2.0,
                    "max": 7.0
                },
                {
                    "name": "边界值情况 - 所有值小于min",
                    "x_data": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                    "min": 5.0
                },
                {
                    "name": "边界值情况 - 所有值大于max",
                    "x_data": np.array([[8.0, 9.0], [10.0, 11.0]], dtype=np.float32),
                    "max": 7.0
                },
                {
                    "name": "min是0D张量",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "min": {"data": np.array(2.0), "requires_grad": True}
                },
                {
                    "name": "max是0D张量",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "max": {"data": np.array(6.0), "requires_grad": True}
                },
                {
                    "name": "min和max都是0D张量",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "min": {"data": np.array(2.0), "requires_grad": True},
                    "max": {"data": np.array(8.0), "requires_grad": True}
                },
                {
                    "name": "min是可广播张量 (形状为(1,))",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "min": {"data": np.array([2.0], dtype=np.float32), "requires_grad": True}
                },
                {
                    "name": "max是可广播张量 (形状为(1, 1))",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "max": {"data": np.array([[6.0]], dtype=np.float32), "requires_grad": True}
                },
                {
                    "name": "min和max都是可广播张量",
                    "x_data": np.array([[-3.0, 0.0, 3.0], [5.0, 7.0, 9.0]], dtype=np.float32),
                    "min": {"data": np.array([2.0], dtype=np.float32), "requires_grad": True},
                    "max": {"data": np.array([[8.0]], dtype=np.float32), "requires_grad": True}
                }
            ]
            
            passed_cases = []
            grad_passed_cases = []
            
            # 执行所有测试用例
            for test_case in test_cases:
                passed, grad_passed = self.run_clamp_test(test_case, is_inplace=True)
                passed_cases.append(passed)
                if grad_passed is not None:
                    grad_passed_cases.append(grad_passed)
                
                # 记录测试结果
                if IS_RUNNING_AS_SCRIPT:
                    stats.add_result(test_case['name'], passed)
                    if TORCH_AVAILABLE and test_case.get('grad_test', True):
                        stats.add_result(f"{test_case['name']} - 梯度跟踪", grad_passed)
                    print(f"  子用例: {test_case['name']} - 函数值 - {Colors.OKGREEN if passed else Colors.FAIL}{'通过' if passed else '失败'}{Colors.ENDC}")
                    if TORCH_AVAILABLE and test_case.get('grad_test', True):
                        print(f"  子用例: {test_case['name']} - 梯度跟踪 - {Colors.OKGREEN if grad_passed else Colors.FAIL}{'通过' if grad_passed else '失败'}{Colors.ENDC}")
            
            # 计算总结果
            passed_forward = all(passed_cases)
            passed_grad = all(grad_passed_cases) if grad_passed_cases else True
            passed = passed_forward and passed_grad
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                print(f"测试用例组: {case_name} - {Colors.OKGREEN if passed_forward else Colors.FAIL}{'通过' if passed_forward else '失败'}{Colors.ENDC}")
                if TORCH_AVAILABLE:
                    print(f"梯度测试 - {Colors.OKGREEN if passed_grad else Colors.FAIL}{'通过' if passed_grad else '失败'}{Colors.ENDC}")
                print(f" ({time_taken:.4f}秒)")
            
            # 断言确保测试通过
            self.assertTrue(passed_forward, f"clamp原地函数测试组失败")
            self.assertTrue(passed_grad, f"clamp原地函数梯度测试失败")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例组: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise

if __name__ == '__main__':
    # 设置为独立脚本运行模式
    IS_RUNNING_AS_SCRIPT = True
    
    # 清屏
    clear_screen()
    
    print(f"{Colors.HEADER}{Colors.BOLD}===== 开始运行clamp函数测试 ====={Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}{Colors.ENDC}")
    print(f"{Colors.OKBLUE}PyTorch 可用: {TORCH_AVAILABLE}{Colors.ENDC}")
    print()
    
    # 创建测试套件
    test_suite = unittest.TestLoader().loadTestsFromTestCase(TestClampFunctions)
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=0)  # 禁用默认输出，使用自定义输出
    result = runner.run(test_suite)
    
    # 打印测试统计摘要
    stats.print_summary()
    
    # 根据测试结果设置退出码
    sys.exit(0 if result.wasSuccessful() else 1)
