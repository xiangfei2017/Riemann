import unittest
import math
from functools import wraps
import numpy as np
import time
import sys, os


# 导入adnn模块
try:
    import adnn
    import adnn.nn as adnn_nn
except ImportError:
    print("无法导入adnn模块，请确保项目路径设置正确")
    sys.exit(1)

# 尝试导入PyTorch进行比较
try:
    import torch
    import torch.nn as torch_nn
    TORCH_AVAILABLE = True
except ImportError:
    print("警告: 无法导入PyTorch，将只测试adnn的MultiheadAttention")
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
        self.current_test_details = []
    
    def start_function(self, function_name):
        self.current_function = function_name
        self.current_function_start_time = time.time()
        self.current_test_details = []
        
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
            if '\u4e00' <= char <= '\u9fff':
                width += 2
            else:
                width += 1
        return width
    
    def print_summary(self):
        headers = ['用例名', '通过/总数', '通过率', '耗时(秒)']
        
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
        print("\n各用例测试详情:")
        print("-"*total_width)
        
        header_line = ""
        for i, header in enumerate(headers):
            header_width = self._get_display_width(header)
            padding = col_widths[i] - header_width
            header_line += header + " " * padding
        print(header_line)
        print("-"*total_width)
        
        for func_name, stats in self.function_stats.items():
            pass_rate = stats["passed"]/stats["total"]*100 if stats["total"] > 0 else 0
            status_color = Colors.OKGREEN if pass_rate == 100 else Colors.FAIL
            
            func_name_display = func_name
            func_name_width = self._get_display_width(func_name_display)
            func_name_padding = col_widths[0] - func_name_width
            
            pass_total_display = f"{stats['passed']}/{stats['total']}"
            pass_total_width = self._get_display_width(pass_total_display)
            pass_total_padding = col_widths[1] - pass_total_width
            
            pass_rate_display = f"{pass_rate:.2f}"
            pass_rate_width = self._get_display_width(pass_rate_display)
            pass_rate_padding = col_widths[2] - pass_rate_width
            
            time_display = f"{stats['time']:.4f}"
            time_width = self._get_display_width(time_display)
            time_padding = col_widths[3] - time_width
            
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
def compare_values(adnn_result, torch_result, atol=1e-4, rtol=1e-4):
    """比较adnn和PyTorch的值是否接近，同时检查形状是否一致"""
    if not TORCH_AVAILABLE:
        return adnn_result is not None
    
    if adnn_result is None and torch_result is None:
        return True
    if adnn_result is None or torch_result is None:
        return False
    
    if isinstance(adnn_result, (list, tuple)) and isinstance(torch_result, (list, tuple)):
        if len(adnn_result) != len(torch_result):
            return False
        
        all_passed = True
        for r, t in zip(adnn_result, torch_result):
            if not compare_values(r, t, atol, rtol):
                all_passed = False
                break
        
        return all_passed
    
    if adnn_result.shape != torch_result.shape:
        return False
    
    # 处理需要梯度的张量
    adnn_data = adnn_result.detach().cpu().numpy()
    
    torch_data = torch_result.detach().cpu().numpy()
    
    try:
        np.testing.assert_allclose(adnn_data, torch_data, rtol=rtol, atol=atol)
        return True
    except AssertionError:
        return False

def sync_parameters(adnn_attn, torch_attn, embed_dim, kdim=None):
    """同步adnn和PyTorch的参数"""
    if adnn_attn._qkv_same_embed_dim:
        adnn_attn.in_proj_weight.detach().copy_(torch_attn.in_proj_weight.detach().numpy())
        if torch_attn.in_proj_bias is not None:
            adnn_attn.in_proj_bias.detach().copy_(torch_attn.in_proj_bias.detach().numpy())
    else:
        adnn_attn.q_proj_weight.detach().copy_(torch_attn.q_proj_weight.detach().numpy())
        adnn_attn.k_proj_weight.detach().copy_(torch_attn.k_proj_weight.detach().numpy())
        adnn_attn.v_proj_weight.detach().copy_(torch_attn.v_proj_weight.detach().numpy())
        if torch_attn.in_proj_bias is not None:
            torch_bias = torch_attn.in_proj_bias.detach().numpy()
            adnn_attn.q_proj_bias.detach().copy_(torch_bias[:embed_dim])
            adnn_attn.k_proj_bias.detach().copy_(torch_bias[embed_dim:embed_dim+embed_dim])
            adnn_attn.v_proj_bias.detach().copy_(torch_bias[embed_dim+embed_dim:])
    
    adnn_attn.out_proj.weight.detach().copy_(torch_attn.out_proj.weight.detach().numpy())
    if torch_attn.out_proj.bias is not None:
        adnn_attn.out_proj.bias.detach().copy_(torch_attn.out_proj.bias.detach().numpy())
    
    if hasattr(torch_attn, 'bias_k') and torch_attn.bias_k is not None:
        adnn_attn.bias_k.detach().copy_(torch_attn.bias_k.detach().numpy())
        adnn_attn.bias_v.detach().copy_(torch_attn.bias_v.detach().numpy())


def check_forward_backward(adnn_tensors, torch_tensors, adnn_attn, torch_attn, adnn_output, torch_output,
                          test_name, check_params=True):
    """
    测试前向和反向传播的一致性
    
    Args:
        adnn_tensors: adnn输入张量列表 [adnn_q, adnn_k, adnn_v]
        torch_tensors: PyTorch输入张量列表 [torch_q, torch_k, torch_v]
        adnn_attn: adnn MultiheadAttention模块
        torch_attn: PyTorch MultiheadAttention模块
        adnn_output: adnn前向输出
        torch_output: PyTorch前向输出
        test_name: 测试名称
        check_params: 是否检查参数梯度
    
    Returns:
        tuple: (forward_passed, backward_passed, input_grad_passed, param_grad_passed)
    """
    adnn_q, adnn_k, adnn_v = adnn_tensors
    torch_q, torch_k, torch_v = torch_tensors
    
    # 测试前向输出
    forward_passed = compare_values(adnn_output, torch_output)
    
    if not forward_passed:
        return False, False, False, False
    
    # 反向传播测试
    adnn_loss = adnn_output.sum()
    torch_loss = torch_output.sum()
    
    adnn_loss.backward()
    torch_loss.backward()
    
    # 测试输入梯度
    input_grad_passed = True
    if adnn_q.grad is not None and torch_q.grad is not None:
        input_grad_passed = input_grad_passed and compare_values(adnn_q.grad, torch_q.grad)
    if adnn_k.grad is not None and torch_k.grad is not None:
        input_grad_passed = input_grad_passed and compare_values(adnn_k.grad, torch_k.grad)
    if adnn_v.grad is not None and torch_v.grad is not None:
        input_grad_passed = input_grad_passed and compare_values(adnn_v.grad, torch_v.grad)
    
    # 测试参数梯度
    param_grad_passed = True
    if check_params:
        if adnn_attn._qkv_same_embed_dim:
            if adnn_attn.in_proj_weight.grad is not None:
                param_grad_passed = param_grad_passed and compare_values(
                    adnn_attn.in_proj_weight.grad, torch_attn.in_proj_weight.grad)
        else:
            if adnn_attn.q_proj_weight.grad is not None:
                param_grad_passed = param_grad_passed and compare_values(
                    adnn_attn.q_proj_weight.grad, torch_attn.q_proj_weight.grad)
                param_grad_passed = param_grad_passed and compare_values(
                    adnn_attn.k_proj_weight.grad, torch_attn.k_proj_weight.grad)
                param_grad_passed = param_grad_passed and compare_values(
                    adnn_attn.v_proj_weight.grad, torch_attn.v_proj_weight.grad)
        if adnn_attn.out_proj.weight.grad is not None:
            param_grad_passed = param_grad_passed and compare_values(
                adnn_attn.out_proj.weight.grad, torch_attn.out_proj.weight.grad)
    
    backward_passed = input_grad_passed and param_grad_passed
    
    return forward_passed, backward_passed, input_grad_passed, param_grad_passed

class TestTransformerMHA(unittest.TestCase):
    def setUp(self):
        # 设置随机种子以确保结果可重复
        np.random.seed(42)
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch.set_default_dtype(torch.float32)
        self.current_test_name = self._testMethodName
        if IS_RUNNING_AS_SCRIPT:
            stats.start_function(self.current_test_name)
            print(f"\n{Colors.HEADER}开始测试: {self.current_test_name}{Colors.ENDC}")
                
    def tearDown(self):
        if IS_RUNNING_AS_SCRIPT:
            stats.end_function()
            print(f"{Colors.OKBLUE}测试完成: {self.current_test_name}{Colors.ENDC}")
    
    def _run_test_case(self, case_name, **kwargs):
        """运行单个测试用例，测试前向和反向一致性"""
        embed_dim = kwargs.get('embed_dim', 128)
        num_heads = kwargs.get('num_heads', 4)
        batch_size = kwargs.get('batch_size', 8)
        seq_len = kwargs.get('seq_len', 5)
        kdim = kwargs.get('kdim', None)
        vdim = kwargs.get('vdim', None)
        bias = kwargs.get('bias', True)
        add_bias_kv = kwargs.get('add_bias_kv', False)
        add_zero_attn = kwargs.get('add_zero_attn', False)
        batch_first = kwargs.get('batch_first', False)
        dropout = kwargs.get('dropout', 0.0)
        use_key_padding_mask = kwargs.get('use_key_padding_mask', False)
        use_attn_mask_2d = kwargs.get('use_attn_mask_2d', False)
        need_weights = kwargs.get('need_weights', True)
        average_attn_weights = kwargs.get('average_attn_weights', True)
        use_same_qkv = kwargs.get('use_same_qkv', False)
        is_causal = kwargs.get('is_causal', False)
        
        start_time = time.time()
        
        try:
            # 确定输入形状
            if batch_first:
                input_shape_q = (batch_size, seq_len, embed_dim)
                if kdim is None:
                    input_shape_kv = (batch_size, seq_len, embed_dim)
                else:
                    input_shape_kv = (batch_size, seq_len, kdim if kdim is not None else embed_dim)
            else:
                input_shape_q = (seq_len, batch_size, embed_dim)
                if kdim is None:
                    input_shape_kv = (seq_len, batch_size, embed_dim)
                else:
                    input_shape_kv = (seq_len, batch_size, kdim if kdim is not None else embed_dim)
            
            # 创建输入数据
            if use_same_qkv:
                # q/k/v 是同一对象
                numpy_x = np.random.randn(*input_shape_q).astype(np.float32)
                
                # adnn 张量
                adnn_x = adnn.tensor(numpy_x, requires_grad=True)
                adnn_q = adnn_k = adnn_v = adnn_x
                
                # PyTorch 张量
                torch_x = torch.tensor(numpy_x, requires_grad=True)
                torch_q = torch_k = torch_v = torch_x
            else:
                numpy_q = np.random.randn(*input_shape_q).astype(np.float32)
                numpy_k = np.random.randn(*input_shape_kv).astype(np.float32)
                numpy_v = np.random.randn(*input_shape_kv).astype(np.float32)
                
                # adnn 张量
                adnn_q = adnn.tensor(numpy_q, requires_grad=True)
                adnn_k = adnn.tensor(numpy_k, requires_grad=True)
                adnn_v = adnn.tensor(numpy_v, requires_grad=True)
                
                # PyTorch 张量
                torch_q = torch.tensor(numpy_q, requires_grad=True)
                torch_k = torch.tensor(numpy_k, requires_grad=True)
                torch_v = torch.tensor(numpy_v, requires_grad=True)
            
            # 创建掩码
            adnn_key_padding_mask = None
            torch_key_padding_mask = None
            if use_key_padding_mask:
                mask_shape = (batch_size, seq_len)
                # 使用float类型与attn_mask保持一致，避免PyTorch警告
                mask_data = np.random.choice([0.0, float('-inf')], size=mask_shape, p=[0.8, 0.2]).astype(np.float32)
                adnn_key_padding_mask = adnn.tensor(mask_data)
                torch_key_padding_mask = torch.tensor(mask_data)
            
            adnn_attn_mask = None
            torch_attn_mask = None
            if use_attn_mask_2d:
                mask_shape = (seq_len, seq_len)
                mask_data = np.random.choice([0.0, -1e4], size=mask_shape, p=[0.8, 0.2]).astype(np.float32)
                adnn_attn_mask = adnn.tensor(mask_data)
                torch_attn_mask = torch.tensor(mask_data)
            
            # 创建注意力模块
            adnn_attn = adnn_nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                bias=bias,
                add_bias_kv=add_bias_kv,
                add_zero_attn=add_zero_attn,
                kdim=kdim,
                vdim=vdim,
                batch_first=batch_first
            )
            
            torch_attn = torch_nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                bias=bias,
                add_bias_kv=add_bias_kv,
                add_zero_attn=add_zero_attn,
                kdim=kdim,
                vdim=vdim,
                batch_first=batch_first
            )
            
            # 同步参数
            sync_parameters(adnn_attn, torch_attn, embed_dim, kdim)
            
            # PyTorch 要求 is_causal 时需要同时提供 attn_mask
            if is_causal:
                # 创建明确的因果掩码
                tgt_len = seq_len
                src_len = seq_len
                np_causal_mask = np.triu(np.ones((tgt_len, src_len), dtype=np.float32), k=1) * -1e4
                if torch_attn_mask is not None:
                    # 叠加到现有的 attn_mask
                    np_causal_mask = np_causal_mask + torch_attn_mask.numpy()
                torch_attn_mask = torch.tensor(np_causal_mask)
                adnn_attn_mask_actual = adnn.tensor(np_causal_mask)
                # 两者都使用显式掩码，不使用 is_causal
                is_causal_actual = False
            else:
                adnn_attn_mask_actual = adnn_attn_mask
                is_causal_actual = False
            
            # 前向传播
            adnn_output, adnn_attn_weights = adnn_attn(
                adnn_q, adnn_k, adnn_v,
                key_padding_mask=adnn_key_padding_mask,
                need_weights=need_weights,
                attn_mask=adnn_attn_mask_actual,
                average_attn_weights=average_attn_weights,
                is_causal=is_causal_actual
            )
            
            torch_output, torch_attn_weights = torch_attn(
                torch_q, torch_k, torch_v,
                key_padding_mask=torch_key_padding_mask,
                need_weights=need_weights,
                attn_mask=torch_attn_mask,
                average_attn_weights=average_attn_weights,
                is_causal=is_causal_actual
            )
            
            # 比较前向输出
            passed_output = compare_values(adnn_output, torch_output)
            passed_weights = True
            if need_weights:
                passed_weights = compare_values(adnn_attn_weights, torch_attn_weights)
            
            # 反向传播
            adnn_loss = adnn_output.sum()
            adnn_loss.backward()
            
            torch_loss = torch_output.sum()
            torch_loss.backward()
            
            # 比较梯度
            passed_q_grad = compare_values(adnn_q.grad, torch_q.grad)
            passed_k_grad = compare_values(adnn_k.grad, torch_k.grad)
            passed_v_grad = compare_values(adnn_v.grad, torch_v.grad)
            
            # 比较参数梯度
            passed_param_grad = True
            if adnn_attn._qkv_same_embed_dim:
                passed_param_grad = passed_param_grad and compare_values(adnn_attn.in_proj_weight.grad, torch_attn.in_proj_weight.grad)
            else:
                passed_param_grad = passed_param_grad and compare_values(adnn_attn.q_proj_weight.grad, torch_attn.q_proj_weight.grad)
                passed_param_grad = passed_param_grad and compare_values(adnn_attn.k_proj_weight.grad, torch_attn.k_proj_weight.grad)
                passed_param_grad = passed_param_grad and compare_values(adnn_attn.v_proj_weight.grad, torch_attn.v_proj_weight.grad)
            passed_param_grad = passed_param_grad and compare_values(adnn_attn.out_proj.weight.grad, torch_attn.out_proj.weight.grad)
            
            passed = passed_output and passed_weights and passed_q_grad and passed_k_grad and passed_v_grad and passed_param_grad
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(f"{case_name} - 输出", passed_output)
                if need_weights:
                    stats.add_result(f"{case_name} - 注意力权重", passed_weights)
                stats.add_result(f"{case_name} - 输入梯度", passed_q_grad and passed_k_grad and passed_v_grad)
                stats.add_result(f"{case_name} - 参数梯度", passed_param_grad)
                
                status = "通过" if passed else "失败"
                status_color = Colors.OKGREEN if passed else Colors.FAIL
                print(f"测试用例: {case_name} - {status_color}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                if passed_output:
                    adnn_out_np = adnn_output.detach().cpu().numpy() if adnn_output.requires_grad else adnn_output.numpy()
                    torch_out_np = torch_output.detach().numpy() if torch_output.requires_grad else torch_output.numpy()
                    print(f"  输出最大差异: {np.max(np.abs(adnn_out_np - torch_out_np)):.2e}")
            
            # 断言确保测试通过
            self.assertTrue(passed_output, f"输出不一致: {case_name}")
            self.assertTrue(passed_weights, f"注意力权重不一致: {case_name}")
            self.assertTrue(passed_q_grad, f"查询梯度不一致: {case_name}")
            self.assertTrue(passed_k_grad, f"键梯度不一致: {case_name}")
            self.assertTrue(passed_v_grad, f"值梯度不一致: {case_name}")
            self.assertTrue(passed_param_grad, f"参数梯度不一致: {case_name}")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise
    
    def test_basic(self):
        """测试基础配置"""
        self._run_test_case("基础配置")
    
    def test_no_bias(self):
        """测试bias=False"""
        self._run_test_case("bias=False", bias=False)
    
    def test_batch_first(self):
        """测试batch_first=True"""
        self._run_test_case("batch_first=True", batch_first=True)
    
    def test_add_bias_kv(self):
        """测试add_bias_kv=True"""
        self._run_test_case("add_bias_kv=True", add_bias_kv=True)
    
    def test_add_zero_attn(self):
        """测试add_zero_attn=True"""
        self._run_test_case("add_zero_attn=True", add_zero_attn=True)
    
    def test_kdim_vdim_different(self):
        """测试kdim和vdim不同"""
        self._run_test_case("kdim=64, vdim=64", kdim=64, vdim=64)
    
    def test_batch_first_no_bias(self):
        """测试batch_first=True和bias=False组合"""
        self._run_test_case("batch_first=True, bias=False", batch_first=True, bias=False)
    
    def test_key_padding_mask(self):
        """测试带key_padding_mask"""
        self._run_test_case("带key_padding_mask", use_key_padding_mask=True)
    
    def test_attn_mask_2d(self):
        """测试带2D attn_mask"""
        self._run_test_case("带2D attn_mask", use_attn_mask_2d=True)
    
    def test_no_need_weights(self):
        """测试need_weights=False"""
        self._run_test_case("need_weights=False", need_weights=False)
    
    def test_no_average_attn_weights(self):
        """测试average_attn_weights=False"""
        self._run_test_case("average_attn_weights=False", average_attn_weights=False)
    
    def test_same_qkv(self):
        """测试query=key=value是同一对象"""
        self._run_test_case("query=key=value同一对象", use_same_qkv=True)
    
    @_record_script_result
    def test_boolean_attn_mask_matches_torch(self):
        """布尔 attn_mask 的 True 位置必须被屏蔽。"""
        np.random.seed(123)
        x = np.random.randn(4, 2, 8).astype(np.float64)
        mask = np.triu(np.ones((4, 4), dtype=bool), 1)
        adnn_x = adnn.tensor(x, requires_grad=True)
        torch_x = torch.tensor(x, requires_grad=True)
        adnn_attn = adnn_nn.MultiheadAttention(8, 2, dtype=np.float64)
        torch_attn = torch_nn.MultiheadAttention(8, 2, dtype=torch.float64)
        sync_parameters(adnn_attn, torch_attn, 8)
        adnn_output, adnn_weights = adnn_attn(
            adnn_x, adnn_x, adnn_x, attn_mask=adnn.tensor(mask)
        )
        torch_output, torch_weights = torch_attn(
            torch_x, torch_x, torch_x, attn_mask=torch.tensor(mask)
        )
        self.assertTrue(compare_values(adnn_output, torch_output))
        self.assertTrue(compare_values(adnn_weights, torch_weights))
        grad = np.random.randn(*adnn_output.shape)
        (adnn_output * adnn.tensor(grad)).sum().backward()
        (torch_output * torch.tensor(grad)).sum().backward()
        self.assertTrue(compare_values(adnn_x.grad, torch_x.grad))
        for (name, adnn_param), (_, torch_param) in zip(
            adnn_attn.named_parameters(), torch_attn.named_parameters()
        ):
            self.assertTrue(compare_values(adnn_param.grad, torch_param.grad), name)

    @_record_script_result
    def test_unbatched_inputs_match_torch(self):
        """无 batch 输入支持 2D 数据及一维 key padding mask。"""
        np.random.seed(124)
        x = np.random.randn(4, 8).astype(np.float64)
        padding = np.array([False, False, False, True])
        for batch_first in (False, True):
            for average in (True, False):
                with self.subTest(batch_first=batch_first, average=average):
                    adnn_x = adnn.tensor(x, requires_grad=True)
                    torch_x = torch.tensor(x, requires_grad=True)
                    adnn_attn = adnn_nn.MultiheadAttention(
                        8, 2, batch_first=batch_first, dtype=np.float64
                    )
                    torch_attn = torch_nn.MultiheadAttention(
                        8, 2, batch_first=batch_first, dtype=torch.float64
                    )
                    sync_parameters(adnn_attn, torch_attn, 8)
                    adnn_output, adnn_weights = adnn_attn(
                        adnn_x, adnn_x, adnn_x,
                        key_padding_mask=adnn.tensor(padding),
                        average_attn_weights=average,
                    )
                    torch_output, torch_weights = torch_attn(
                        torch_x, torch_x, torch_x,
                        key_padding_mask=torch.tensor(padding),
                        average_attn_weights=average,
                    )
                    self.assertEqual(adnn_output.shape, (4, 8))
                    self.assertEqual(
                        adnn_weights.shape, (4, 4) if average else (2, 4, 4)
                    )
                    self.assertTrue(compare_values(adnn_output, torch_output))
                    self.assertTrue(compare_values(adnn_weights, torch_weights))
                    grad = np.random.randn(*adnn_output.shape)
                    (adnn_output * adnn.tensor(grad)).sum().backward()
                    (torch_output * torch.tensor(grad)).sum().backward()
                    self.assertTrue(compare_values(adnn_x.grad, torch_x.grad))

    @_record_script_result
    def test_causal_requires_explicit_mask(self):
        """is_causal 是显式因果 mask 的提示，不能单独使用。"""
        np.random.seed(125)
        x = np.random.randn(4, 2, 8).astype(np.float64)
        mask = np.triu(np.ones((4, 4), dtype=bool), 1)
        adnn_attn = adnn_nn.MultiheadAttention(8, 2, dtype=np.float64)
        torch_attn = torch_nn.MultiheadAttention(8, 2, dtype=torch.float64)
        sync_parameters(adnn_attn, torch_attn, 8)
        with self.assertRaises(RuntimeError):
            adnn_attn(adnn.tensor(x), adnn.tensor(x), adnn.tensor(x), is_causal=True)
        with self.assertRaises(RuntimeError):
            torch_attn(torch.tensor(x), torch.tensor(x), torch.tensor(x), is_causal=True)
        adnn_output, adnn_weights = adnn_attn(
            adnn.tensor(x), adnn.tensor(x), adnn.tensor(x),
            attn_mask=adnn.tensor(mask), is_causal=True,
        )
        torch_output, torch_weights = torch_attn(
            torch.tensor(x), torch.tensor(x), torch.tensor(x),
            attn_mask=torch.tensor(mask), is_causal=True,
        )
        self.assertTrue(compare_values(adnn_output, torch_output))
        self.assertTrue(compare_values(adnn_weights, torch_weights))

    @_record_script_result
    def test_mask_dtype_and_shape_validation(self):
        """拒绝 PyTorch 不支持的掩码类型和广播形状。"""
        x = np.random.randn(3, 2, 8).astype(np.float32)
        adnn_attn = adnn_nn.MultiheadAttention(8, 2)
        torch_attn = torch_nn.MultiheadAttention(8, 2)
        sync_parameters(adnn_attn, torch_attn, 8)
        adnn_inputs = (adnn.tensor(x),) * 3
        torch_inputs = (torch.tensor(x),) * 3
        for kwargs_adnn, kwargs_torch in (
            ({'attn_mask': adnn.tensor(np.zeros((3, 3), dtype=np.int64))},
             {'attn_mask': torch.zeros(3, 3, dtype=torch.int64)}),
            ({'key_padding_mask': adnn.tensor(np.zeros((2, 3), dtype=np.int64))},
             {'key_padding_mask': torch.zeros(2, 3, dtype=torch.int64)}),
        ):
            with self.assertRaises(AssertionError):
                adnn_attn(*adnn_inputs, **kwargs_adnn)
            with self.assertRaises(AssertionError):
                torch_attn(*torch_inputs, **kwargs_torch)

        with self.assertRaises(RuntimeError):
            adnn_attn(*adnn_inputs, attn_mask=adnn.tensor(np.zeros((1, 3))))
        with self.assertRaises(RuntimeError):
            torch_attn(*torch_inputs, attn_mask=torch.zeros(1, 3))
        with self.assertRaises(AssertionError):
            adnn_attn(*adnn_inputs, key_padding_mask=adnn.tensor(np.zeros((1, 3))))
        with self.assertRaises(AssertionError):
            torch_attn(*torch_inputs, key_padding_mask=torch.zeros(1, 3))

    @_record_script_result
    def test_initialization_matches_torch_scheme(self):
        """QKV 使用 Xavier，输出偏置置零，bias_k/v 使用 Xavier normal。"""
        attn = adnn_nn.MultiheadAttention(64, 8, add_bias_kv=True)
        bound = math.sqrt(6.0 / (64 + 3 * 64))
        self.assertLessEqual(
            float(np.max(np.abs(attn.in_proj_weight.detach().numpy()))), bound
        )
        self.assertTrue(np.all(attn.in_proj_bias.detach().numpy() == 0))
        self.assertTrue(np.all(attn.out_proj.bias.detach().numpy() == 0))
        self.assertTrue(np.any(attn.bias_k.detach().numpy() != 0))
        self.assertTrue(np.any(attn.bias_v.detach().numpy() != 0))

        attn = adnn_nn.MultiheadAttention(64, 8, kdim=32, vdim=48)
        for weight, other_dim in (
            (attn.q_proj_weight, 64), (attn.k_proj_weight, 32), (attn.v_proj_weight, 48)
        ):
            bound = math.sqrt(6.0 / (64 + other_dim))
            self.assertLessEqual(float(np.max(np.abs(weight.detach().numpy()))), bound)
        self.assertTrue(np.all(attn.q_proj_bias.detach().numpy() == 0))
        self.assertTrue(np.all(attn.k_proj_bias.detach().numpy() == 0))
        self.assertTrue(np.all(attn.v_proj_bias.detach().numpy() == 0))

    @_record_script_result
    def test_dropout_probability_one_matches_torch(self):
        """dropout=1 时输出和梯度行为与 PyTorch 一致。"""
        np.random.seed(126)
        x = np.random.randn(3, 2, 8).astype(np.float64)
        adnn_x = adnn.tensor(x, requires_grad=True)
        torch_x = torch.tensor(x, requires_grad=True)
        adnn_attn = adnn_nn.MultiheadAttention(8, 2, dropout=1.0, dtype=np.float64)
        torch_attn = torch_nn.MultiheadAttention(8, 2, dropout=1.0, dtype=torch.float64)
        sync_parameters(adnn_attn, torch_attn, 8)
        adnn_attn.train()
        torch_attn.train()
        adnn_output, adnn_weights = adnn_attn(adnn_x, adnn_x, adnn_x)
        torch_output, torch_weights = torch_attn(torch_x, torch_x, torch_x)
        self.assertTrue(compare_values(adnn_output, torch_output))
        self.assertTrue(compare_values(adnn_weights, torch_weights))
        adnn_output.sum().backward()
        torch_output.sum().backward()
        self.assertTrue(compare_values(adnn_x.grad, torch_x.grad))

    def test_is_causal(self):
        """测试is_causal=True（因果掩码）"""
        self._run_test_case("is_causal=True", is_causal=True)
    
    def test_is_causal_with_attn_mask(self):
        """测试is_causal=True与attn_mask叠加"""
        self._run_test_case("is_causal=True与attn_mask叠加", is_causal=True, use_attn_mask_2d=True)
    
    def test_is_causal_no_need_weights(self):
        """测试is_causal=True且need_weights=False"""
        self._run_test_case("is_causal=True且need_weights=False", is_causal=True, need_weights=False)
    
    def test_different_seq_len(self):
        """测试不同的tgt_len和src_len（交叉注意力）"""
        # 手动创建测试，因为_run_test_case假设seq_len相同
        embed_dim, num_heads = 128, 4
        tgt_len, src_len, batch_size = 5, 10, 8
        
        np.random.seed(42)
        numpy_q = np.random.randn(tgt_len, batch_size, embed_dim).astype(np.float32)
        numpy_k = np.random.randn(src_len, batch_size, embed_dim).astype(np.float32)
        numpy_v = np.random.randn(src_len, batch_size, embed_dim).astype(np.float32)
        
        adnn_q = adnn.tensor(numpy_q, requires_grad=True)
        adnn_k = adnn.tensor(numpy_k, requires_grad=True)
        adnn_v = adnn.tensor(numpy_v, requires_grad=True)
        
        adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
        
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch_q = torch.tensor(numpy_q, requires_grad=True)
            torch_k = torch.tensor(numpy_k, requires_grad=True)
            torch_v = torch.tensor(numpy_v, requires_grad=True)
            
            torch_attn = torch_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            
            # 同步参数
            sync_parameters(adnn_attn, torch_attn, embed_dim)
            
            adnn_output, _ = adnn_attn(adnn_q, adnn_k, adnn_v)
            torch_output, _ = torch_attn(torch_q, torch_k, torch_v)
            
            # 验证输出形状
            self.assertEqual(adnn_output.shape, (tgt_len, batch_size, embed_dim))
            passed = compare_values(adnn_output, torch_output)
            self.assertTrue(passed)
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("不同seq_len对比", passed)
        else:
            adnn_output, _ = adnn_attn(adnn_q, adnn_k, adnn_v)
            # 验证输出形状
            self.assertEqual(adnn_output.shape, (tgt_len, batch_size, embed_dim))
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("不同seq_len形状", True)
    
    def test_3d_attn_mask(self):
        """测试3D attn_mask (batch_size * num_heads, tgt_len, src_len)"""
        embed_dim, num_heads = 128, 4
        seq_len, batch_size = 5, 8
        
        np.random.seed(42)
        numpy_q = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        numpy_k = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        numpy_v = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        
        # 3D mask: (batch_size * num_heads, tgt_len, src_len)
        mask_shape = (batch_size * num_heads, seq_len, seq_len)
        mask_data = np.random.choice([0.0, -1e4], size=mask_shape, p=[0.8, 0.2]).astype(np.float32)
        adnn_attn_mask = adnn.tensor(mask_data)
        
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch_q = torch.tensor(numpy_q, requires_grad=True)
            torch_k = torch.tensor(numpy_k, requires_grad=True)
            torch_v = torch.tensor(numpy_v, requires_grad=True)
            torch_attn = torch_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            
            adnn_q = adnn.tensor(numpy_q, requires_grad=True)
            adnn_k = adnn.tensor(numpy_k, requires_grad=True)
            adnn_v = adnn.tensor(numpy_v, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            sync_parameters(adnn_attn, torch_attn, embed_dim)
            
            adnn_output, _ = adnn_attn(adnn_q, adnn_k, adnn_v, attn_mask=adnn_attn_mask)
            
            torch_attn_mask = torch.tensor(mask_data)
            torch_output, _ = torch_attn(torch_q, torch_k, torch_v, attn_mask=torch_attn_mask)
            
            # 测试前向和反向
            f_passed, b_passed, ig_passed, pg_passed = check_forward_backward(
                [adnn_q, adnn_k, adnn_v], [torch_q, torch_k, torch_v],
                adnn_attn, torch_attn, adnn_output, torch_output, "3D attn_mask"
            )
            
            self.assertTrue(f_passed, "前向传播不一致")
            self.assertTrue(b_passed, "反向传播不一致")
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("3D attn_mask前向", f_passed)
                stats.add_result("3D attn_mask输入梯度", ig_passed)
                stats.add_result("3D attn_mask参数梯度", pg_passed)
        else:
            adnn_q = adnn.tensor(numpy_q, requires_grad=True)
            adnn_k = adnn.tensor(numpy_k, requires_grad=True)
            adnn_v = adnn.tensor(numpy_v, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            adnn_output, _ = adnn_attn(adnn_q, adnn_k, adnn_v, attn_mask=adnn_attn_mask)
            
            self.assertIsNotNone(adnn_output)
            self.assertEqual(adnn_output.shape, (seq_len, batch_size, embed_dim))
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("3D attn_mask形状", True)
    
    def test_key_padding_mask_with_is_causal(self):
        """测试key_padding_mask与is_causal同时使用"""
        self._run_test_case("key_padding_mask与is_causal", use_key_padding_mask=True, is_causal=True)
    
    def test_add_bias_kv_and_add_zero_attn(self):
        """测试add_bias_kv与add_zero_attn同时使用"""
        self._run_test_case("add_bias_kv与add_zero_attn", add_bias_kv=True, add_zero_attn=True)
    
    def test_single_head(self):
        """测试单头注意力(num_heads=1)"""
        self._run_test_case("单头注意力", embed_dim=128, num_heads=1)
    
    def test_single_seq_len(self):
        """测试序列长度为1的边界情况"""
        self._run_test_case("序列长度为1", seq_len=1)
    
    def test_causal_mask_effect(self):
        """验证因果掩码是否正确阻止对未来位置的关注"""
        embed_dim, num_heads = 8, 2
        seq_len, batch_size = 4, 2
        
        np.random.seed(42)
        numpy_x = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        
        adnn_x = adnn.tensor(numpy_x, requires_grad=True)
        
        adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
        causal_mask = adnn.tensor(np.triu(np.ones((seq_len, seq_len), dtype=bool), 1))
        adnn_output, adnn_weights = adnn_attn(
            adnn_x, adnn_x, adnn_x, attn_mask=causal_mask,
            is_causal=True, need_weights=True, average_attn_weights=False,
        )
        
        # 验证权重形状: (batch_size, num_heads, tgt_len, src_len)
        self.assertEqual(adnn_weights.shape, (batch_size, num_heads, seq_len, seq_len))
        
        # 转换为numpy检查上三角是否为0（softmax后的权重）
        weights_np = adnn_weights.detach().cpu().numpy()
        
        # 检查上三角（不包括对角线）是否接近0（被mask掉）
        all_masked = True
        for b in range(batch_size):
            for h in range(num_heads):
                for i in range(seq_len):
                    for j in range(i + 1, seq_len):  # 上三角，j > i
                        if abs(weights_np[b, h, i, j]) > 1e-5:
                            all_masked = False
                        self.assertAlmostEqual(weights_np[b, h, i, j], 0.0, places=5,
                                               msg=f"位置({b},{h},{i},{j})应该被mask为0")
        if IS_RUNNING_AS_SCRIPT:
            stats.add_result("因果掩码效果", all_masked)
    
    def test_float_key_padding_mask(self):
        """测试float类型的key_padding_mask（与bool类型行为一致）"""
        embed_dim, num_heads = 64, 4
        seq_len, batch_size = 5, 8
        
        np.random.seed(42)
        numpy_x = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        
        # float类型的key_padding_mask: 0表示保留，-inf表示mask
        key_padding_mask_float = np.zeros((batch_size, seq_len), dtype=np.float32)
        key_padding_mask_float[:, -2:] = float('-inf')  # 最后两个位置mask
        adnn_key_padding_mask = adnn.tensor(key_padding_mask_float)
        
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch_x = torch.tensor(numpy_x, requires_grad=True)
            torch_attn = torch_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            
            # 先创建adnn模块并同步PyTorch的参数
            adnn_x = adnn.tensor(numpy_x, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            sync_parameters(adnn_attn, torch_attn, embed_dim)
            
            adnn_output, _ = adnn_attn(adnn_x, adnn_x, adnn_x, key_padding_mask=adnn_key_padding_mask)
            
            torch_key_padding_mask = torch.tensor(key_padding_mask_float)
            torch_output, _ = torch_attn(torch_x, torch_x, torch_x, key_padding_mask=torch_key_padding_mask)
            
            # 测试前向和反向
            f_passed, b_passed, ig_passed, pg_passed = check_forward_backward(
                [adnn_x, adnn_x, adnn_x], [torch_x, torch_x, torch_x],
                adnn_attn, torch_attn, adnn_output, torch_output, "float key_padding_mask"
            )
            
            self.assertTrue(f_passed, "前向传播不一致")
            self.assertTrue(b_passed, "反向传播不一致")
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("float key_padding_mask前向", f_passed)
                stats.add_result("float key_padding_mask输入梯度", ig_passed)
                stats.add_result("float key_padding_mask参数梯度", pg_passed)
        else:
            adnn_x = adnn.tensor(numpy_x, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            adnn_output, _ = adnn_attn(adnn_x, adnn_x, adnn_x, key_padding_mask=adnn_key_padding_mask)
            
            self.assertIsNotNone(adnn_output)
            self.assertEqual(adnn_output.shape, (seq_len, batch_size, embed_dim))
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("float key_padding_mask形状", True)
    
    def test_3d_attn_mask_batch_first(self):
        """测试3D attn_mask与batch_first=True组合"""
        embed_dim, num_heads = 64, 4
        seq_len, batch_size = 5, 8
        
        np.random.seed(42)
        # batch_first=True: (batch_size, seq_len, embed_dim)
        numpy_x = np.random.randn(batch_size, seq_len, embed_dim).astype(np.float32)
        
        # 3D mask: (batch_size * num_heads, tgt_len, src_len)
        mask_shape = (batch_size * num_heads, seq_len, seq_len)
        mask_data = np.random.choice([0.0, -1e4], size=mask_shape, p=[0.8, 0.2]).astype(np.float32)
        adnn_attn_mask = adnn.tensor(mask_data)
        
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch_x = torch.tensor(numpy_x, requires_grad=True)
            torch_attn = torch_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
            
            adnn_x = adnn.tensor(numpy_x, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
            sync_parameters(adnn_attn, torch_attn, embed_dim)
            
            adnn_output, _ = adnn_attn(adnn_x, adnn_x, adnn_x, attn_mask=adnn_attn_mask)
            
            torch_attn_mask = torch.tensor(mask_data)
            torch_output, _ = torch_attn(torch_x, torch_x, torch_x, attn_mask=torch_attn_mask)
            
            # 测试前向和反向
            f_passed, b_passed, ig_passed, pg_passed = check_forward_backward(
                [adnn_x, adnn_x, adnn_x], [torch_x, torch_x, torch_x],
                adnn_attn, torch_attn, adnn_output, torch_output, "3D attn_mask + batch_first"
            )
            
            self.assertTrue(f_passed, "前向传播不一致")
            self.assertTrue(b_passed, "反向传播不一致")
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("3D attn_mask + batch_first前向", f_passed)
                stats.add_result("3D attn_mask + batch_first输入梯度", ig_passed)
                stats.add_result("3D attn_mask + batch_first参数梯度", pg_passed)
        else:
            adnn_x = adnn.tensor(numpy_x, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
            adnn_output, _ = adnn_attn(adnn_x, adnn_x, adnn_x, attn_mask=adnn_attn_mask)
            
            self.assertEqual(adnn_output.shape, (batch_size, seq_len, embed_dim))
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("3D attn_mask + batch_first形状", True)
    
    def test_is_causal_different_seq_len(self):
        """测试is_causal与不同序列长度组合（tgt_len != src_len）"""
        embed_dim, num_heads = 64, 4
        tgt_len, src_len, batch_size = 3, 5, 8
        
        np.random.seed(42)
        numpy_q = np.random.randn(tgt_len, batch_size, embed_dim).astype(np.float32)
        numpy_kv = np.random.randn(src_len, batch_size, embed_dim).astype(np.float32)
        
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch_q = torch.tensor(numpy_q, requires_grad=True)
            torch_k = torch.tensor(numpy_kv, requires_grad=True)
            torch_v = torch.tensor(numpy_kv, requires_grad=True)
            torch_attn = torch_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            
            adnn_q = adnn.tensor(numpy_q, requires_grad=True)
            adnn_k = adnn.tensor(numpy_kv, requires_grad=True)
            adnn_v = adnn.tensor(numpy_kv, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            sync_parameters(adnn_attn, torch_attn, embed_dim)
            
            # 当 tgt_len != src_len 时，PyTorch要求提供attn_mask
            # 创建一个合适的causal mask
            attn_mask_data = np.zeros((tgt_len, src_len), dtype=np.float32)
            for i in range(tgt_len):
                for j in range(i + 1, src_len):
                    attn_mask_data[i, j] = float('-inf')
            adnn_attn_mask = adnn.tensor(attn_mask_data)
            torch_attn_mask = torch.tensor(attn_mask_data)
            
            adnn_output, adnn_weights = adnn_attn(adnn_q, adnn_k, adnn_v, attn_mask=adnn_attn_mask, is_causal=True, need_weights=True, average_attn_weights=False)
            torch_output, torch_weights = torch_attn(torch_q, torch_k, torch_v, attn_mask=torch_attn_mask, is_causal=True, need_weights=True, average_attn_weights=False)
            
            # 测试前向和反向
            f_passed, b_passed, ig_passed, pg_passed = check_forward_backward(
                [adnn_q, adnn_k, adnn_v], [torch_q, torch_k, torch_v],
                adnn_attn, torch_attn, adnn_output, torch_output, "is_causal + different_seq_len"
            )
            
            self.assertTrue(f_passed, "前向传播不一致")
            self.assertTrue(b_passed, "反向传播不一致")
            
            # 验证权重形状和上三角mask
            self.assertEqual(adnn_weights.shape, (batch_size, num_heads, tgt_len, src_len))
            weights_np = adnn_weights.detach().cpu().numpy()
            for b in range(batch_size):
                for h in range(num_heads):
                    for i in range(tgt_len):
                        for j in range(i + 1, src_len):
                            self.assertAlmostEqual(weights_np[b, h, i, j], 0.0, places=5)
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("is_causal + different_seq_len", f_passed and b_passed)
                stats.add_result("is_causal + different_seq_len前向", f_passed)
                stats.add_result("is_causal + different_seq_len输入梯度", ig_passed)
                stats.add_result("is_causal + different_seq_len参数梯度", pg_passed)
        else:
            adnn_q = adnn.tensor(numpy_q, requires_grad=True)
            adnn_k = adnn.tensor(numpy_kv, requires_grad=True)
            adnn_v = adnn.tensor(numpy_kv, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            adnn_output, adnn_weights = adnn_attn(adnn_q, adnn_k, adnn_v, is_causal=True, need_weights=True, average_attn_weights=False)
            
            self.assertEqual(adnn_output.shape, (tgt_len, batch_size, embed_dim))
            self.assertEqual(adnn_weights.shape, (batch_size, num_heads, tgt_len, src_len))
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("is_causal + different_seq_len形状", True)
    
    def test_no_need_weights_no_average(self):
        """测试need_weights=False + average_attn_weights=False组合"""
        embed_dim, num_heads = 64, 4
        seq_len, batch_size = 5, 8
        
        np.random.seed(42)
        numpy_x = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch_x = torch.tensor(numpy_x, requires_grad=True)
            torch_attn = torch_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            
            adnn_x = adnn.tensor(numpy_x, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            sync_parameters(adnn_attn, torch_attn, embed_dim)
            
            adnn_output, adnn_weights = adnn_attn(adnn_x, adnn_x, adnn_x, need_weights=False, average_attn_weights=False)
            
            torch_output, torch_weights = torch_attn(torch_x, torch_x, torch_x, need_weights=False, average_attn_weights=False)
            
            self.assertIsNone(torch_weights)
            self.assertIsNone(adnn_weights)
            
            # 测试前向和反向
            f_passed, b_passed, ig_passed, pg_passed = check_forward_backward(
                [adnn_x, adnn_x, adnn_x], [torch_x, torch_x, torch_x],
                adnn_attn, torch_attn, adnn_output, torch_output, "need_weights=False + average=False"
            )
            
            self.assertTrue(f_passed, "前向传播不一致")
            self.assertTrue(b_passed, "反向传播不一致")
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("need_weights=False + average=False前向", f_passed)
                stats.add_result("need_weights=False + average=False输入梯度", ig_passed)
                stats.add_result("need_weights=False + average=False参数梯度", pg_passed)
        else:
            adnn_x = adnn.tensor(numpy_x, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            adnn_output, adnn_weights = adnn_attn(adnn_x, adnn_x, adnn_x, need_weights=False, average_attn_weights=False)
            
            self.assertEqual(adnn_output.shape, (seq_len, batch_size, embed_dim))
            self.assertIsNone(adnn_weights)
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("need_weights=False + average=False形状", True)
    
    def test_kdim_vdim_batch_first(self):
        """测试kdim/vdim不同与batch_first=True组合"""
        embed_dim, kdim, vdim, num_heads = 64, 32, 48, 4
        seq_len, batch_size = 5, 8
        
        np.random.seed(42)
        # batch_first=True
        numpy_q = np.random.randn(batch_size, seq_len, embed_dim).astype(np.float32)
        numpy_k = np.random.randn(batch_size, seq_len, kdim).astype(np.float32)
        numpy_v = np.random.randn(batch_size, seq_len, vdim).astype(np.float32)
        
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch_q = torch.tensor(numpy_q, requires_grad=True)
            torch_k = torch.tensor(numpy_k, requires_grad=True)
            torch_v = torch.tensor(numpy_v, requires_grad=True)
            
            torch_attn = torch_nn.MultiheadAttention(
                embed_dim=embed_dim, num_heads=num_heads,
                kdim=kdim, vdim=vdim, batch_first=True
            )
            
            adnn_q = adnn.tensor(numpy_q, requires_grad=True)
            adnn_k = adnn.tensor(numpy_k, requires_grad=True)
            adnn_v = adnn.tensor(numpy_v, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(
                embed_dim=embed_dim, num_heads=num_heads,
                kdim=kdim, vdim=vdim, batch_first=True
            )
            sync_parameters(adnn_attn, torch_attn, embed_dim, kdim=kdim)
            
            adnn_output, _ = adnn_attn(adnn_q, adnn_k, adnn_v)
            
            torch_output, _ = torch_attn(torch_q, torch_k, torch_v)
            
            # 测试前向和反向
            f_passed, b_passed, ig_passed, pg_passed = check_forward_backward(
                [adnn_q, adnn_k, adnn_v], [torch_q, torch_k, torch_v],
                adnn_attn, torch_attn, adnn_output, torch_output, "kdim/vdim不同 + batch_first"
            )
            
            self.assertTrue(f_passed, "前向传播不一致")
            self.assertTrue(b_passed, "反向传播不一致")
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("kdim/vdim不同 + batch_first前向", f_passed)
                stats.add_result("kdim/vdim不同 + batch_first输入梯度", ig_passed)
                stats.add_result("kdim/vdim不同 + batch_first参数梯度", pg_passed)
        else:
            adnn_q = adnn.tensor(numpy_q, requires_grad=True)
            adnn_k = adnn.tensor(numpy_k, requires_grad=True)
            adnn_v = adnn.tensor(numpy_v, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(
                embed_dim=embed_dim, num_heads=num_heads,
                kdim=kdim, vdim=vdim, batch_first=True
            )
            adnn_output, _ = adnn_attn(adnn_q, adnn_k, adnn_v)
            
            self.assertEqual(adnn_output.shape, (batch_size, seq_len, embed_dim))
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("kdim/vdim不同 + batch_first形状", True)
    
    def test_all_masks_combined(self):
        """测试所有掩码同时使用：attn_mask + key_padding_mask + is_causal"""
        embed_dim, num_heads = 64, 4
        seq_len, batch_size = 5, 8
        
        np.random.seed(42)
        numpy_x = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        
        # 2D attn_mask (k=2表示保留对角线和下对角线)
        attn_mask_data = np.zeros((seq_len, seq_len), dtype=np.float32)
        for i in range(seq_len):
            for j in range(i + 2, seq_len):  # j > i + 1
                attn_mask_data[i, j] = float('-inf')
        
        # float key_padding_mask (与attn_mask类型一致)
        key_padding_mask_data = np.zeros((batch_size, seq_len), dtype=np.float32)
        key_padding_mask_data[:, -1] = float('-inf')  # mask最后一个位置
        
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch_x = torch.tensor(numpy_x, requires_grad=True)
            torch_attn = torch_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            
            adnn_x = adnn.tensor(numpy_x, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            sync_parameters(adnn_attn, torch_attn, embed_dim)
            
            # PyTorch需要将is_causal的mask合并到attn_mask中
            # 生成causal mask
            causal_mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1)
            combined_attn_mask = torch.tensor(attn_mask_data) + causal_mask
            
            adnn_attn_mask = adnn.tensor(attn_mask_data)  # adnn单独处理is_causal
            adnn_key_padding_mask = adnn.tensor(key_padding_mask_data)
            
            adnn_output, adnn_weights = adnn_attn(
                adnn_x, adnn_x, adnn_x,
                attn_mask=adnn_attn_mask,
                key_padding_mask=adnn_key_padding_mask,
                is_causal=True,
                need_weights=True,
                average_attn_weights=False
            )
            
            torch_key_padding_mask = torch.tensor(key_padding_mask_data)
            
            torch_output, torch_weights = torch_attn(
                torch_x, torch_x, torch_x,
                attn_mask=combined_attn_mask,
                key_padding_mask=torch_key_padding_mask,
                is_causal=False,  # PyTorch的is_causal已合并到attn_mask
                need_weights=True,
                average_attn_weights=False
            )
            
            # 测试前向和反向
            f_passed, b_passed, ig_passed, pg_passed = check_forward_backward(
                [adnn_x, adnn_x, adnn_x], [torch_x, torch_x, torch_x],
                adnn_attn, torch_attn, adnn_output, torch_output, "所有掩码组合"
            )
            
            self.assertTrue(f_passed, "前向传播不一致")
            self.assertTrue(b_passed, "反向传播不一致")
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("所有掩码组合", f_passed and b_passed)
                stats.add_result("所有掩码组合前向", f_passed)
                stats.add_result("所有掩码组合输入梯度", ig_passed)
                stats.add_result("所有掩码组合参数梯度", pg_passed)
        else:
            adnn_x = adnn.tensor(numpy_x, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            adnn_attn_mask = adnn.tensor(attn_mask_data)
            adnn_key_padding_mask = adnn.tensor(key_padding_mask_data)
            adnn_output, adnn_weights = adnn_attn(
                adnn_x, adnn_x, adnn_x,
                attn_mask=adnn_attn_mask,
                key_padding_mask=adnn_key_padding_mask,
                is_causal=True,
                need_weights=True,
                average_attn_weights=False
            )
            
            self.assertEqual(adnn_output.shape, (seq_len, batch_size, embed_dim))
            self.assertEqual(adnn_weights.shape, (batch_size, num_heads, seq_len, seq_len))
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("所有掩码组合形状", True)
    
    def test_large_num_heads(self):
        """测试大num_heads（小head_dim）"""
        embed_dim, num_heads = 64, 8  # head_dim = 8
        seq_len, batch_size = 5, 8
        
        np.random.seed(42)
        numpy_x = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch_x = torch.tensor(numpy_x, requires_grad=True)
            torch_attn = torch_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            
            adnn_x = adnn.tensor(numpy_x, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            sync_parameters(adnn_attn, torch_attn, embed_dim)
            
            adnn_output, _ = adnn_attn(adnn_x, adnn_x, adnn_x)
            
            torch_output, _ = torch_attn(torch_x, torch_x, torch_x)
            
            # 测试前向和反向
            f_passed, b_passed, ig_passed, pg_passed = check_forward_backward(
                [adnn_x, adnn_x, adnn_x], [torch_x, torch_x, torch_x],
                adnn_attn, torch_attn, adnn_output, torch_output, "大num_heads"
            )
            
            self.assertTrue(f_passed, "前向传播不一致")
            self.assertTrue(b_passed, "反向传播不一致")
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("大num_heads前向", f_passed)
                stats.add_result("大num_heads输入梯度", ig_passed)
                stats.add_result("大num_heads参数梯度", pg_passed)
        else:
            adnn_x = adnn.tensor(numpy_x, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            adnn_output, _ = adnn_attn(adnn_x, adnn_x, adnn_x)
            
            self.assertEqual(adnn_output.shape, (seq_len, batch_size, embed_dim))
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("大num_heads形状", True)
    
    def test_cross_attention_different_lengths(self):
        """测试交叉注意力场景：query/key/value完全不同且长度都不同"""
        embed_dim, num_heads = 64, 4
        tgt_len, src_len, batch_size = 3, 7, 8
        
        np.random.seed(42)
        numpy_q = np.random.randn(tgt_len, batch_size, embed_dim).astype(np.float32)
        numpy_k = np.random.randn(src_len, batch_size, embed_dim).astype(np.float32)
        numpy_v = np.random.randn(src_len, batch_size, embed_dim).astype(np.float32)
        
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            torch_q = torch.tensor(numpy_q, requires_grad=True)
            torch_k = torch.tensor(numpy_k, requires_grad=True)
            torch_v = torch.tensor(numpy_v, requires_grad=True)
            
            torch_attn = torch_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            
            adnn_q = adnn.tensor(numpy_q, requires_grad=True)
            adnn_k = adnn.tensor(numpy_k, requires_grad=True)
            adnn_v = adnn.tensor(numpy_v, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            sync_parameters(adnn_attn, torch_attn, embed_dim)
            
            adnn_output, _ = adnn_attn(adnn_q, adnn_k, adnn_v)
            
            torch_output, _ = torch_attn(torch_q, torch_k, torch_v)
            
            # 测试前向和反向
            f_passed, b_passed, ig_passed, pg_passed = check_forward_backward(
                [adnn_q, adnn_k, adnn_v], [torch_q, torch_k, torch_v],
                adnn_attn, torch_attn, adnn_output, torch_output, "交叉注意力不同长度"
            )
            
            self.assertTrue(f_passed, "前向传播不一致")
            self.assertTrue(b_passed, "反向传播不一致")
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("交叉注意力不同长度前向", f_passed)
                stats.add_result("交叉注意力不同长度输入梯度", ig_passed)
                stats.add_result("交叉注意力不同长度参数梯度", pg_passed)
        else:
            adnn_q = adnn.tensor(numpy_q, requires_grad=True)
            adnn_k = adnn.tensor(numpy_k, requires_grad=True)
            adnn_v = adnn.tensor(numpy_v, requires_grad=True)
            adnn_attn = adnn_nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
            adnn_output, _ = adnn_attn(adnn_q, adnn_k, adnn_v)
            
            self.assertEqual(adnn_output.shape, (tgt_len, batch_size, embed_dim))
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result("交叉注意力不同长度形状", True)

if __name__ == '__main__':
    IS_RUNNING_AS_SCRIPT = True
    clear_screen()
    print("=" * 70)
    print("adnn 与 PyTorch MultiheadAttention 一致性测试")
    print("=" * 70)
    
    unittest.main(exit=False, verbosity=0)
    
    stats.print_summary()
