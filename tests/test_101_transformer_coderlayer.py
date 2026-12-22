import unittest
import numpy as np
import time
import sys, os
from functools import wraps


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
    print("警告: 无法导入PyTorch，将只测试adnn的Transformer层")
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
            print(f"测试用例: {func.__name__} - {Colors.FAIL}失败{Colors.ENDC} - {exc}")
            raise
        stats.add_result(func.__name__, True)
        print(
            f"测试用例: {func.__name__} - {Colors.OKGREEN}通过{Colors.ENDC} "
            f"({time.time() - start_time:.4f}秒)"
        )
        return result
    return wrapper


# 比较值的函数
def compare_values(adnn_result, torch_result, atol=5e-4, rtol=2e-3):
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
    
    adnn_data = adnn_result.detach().cpu().numpy()    
    torch_data = torch_result.detach().cpu().numpy()
    
    try:
        np.testing.assert_allclose(adnn_data, torch_data, rtol=rtol, atol=atol)
        return True
    except AssertionError:
        return False

def sync_encoder_params(adnn_layer, torch_layer):
    """同步Encoder Layer的参数"""
    # 自注意力
    adnn_layer.self_attn.in_proj_weight.detach().copy_(torch_layer.self_attn.in_proj_weight.detach().numpy())
    if torch_layer.self_attn.in_proj_bias is not None:
        adnn_layer.self_attn.in_proj_bias.detach().copy_(torch_layer.self_attn.in_proj_bias.detach().numpy())
    adnn_layer.self_attn.out_proj.weight.detach().copy_(torch_layer.self_attn.out_proj.weight.detach().numpy())
    if torch_layer.self_attn.out_proj.bias is not None:
        adnn_layer.self_attn.out_proj.bias.detach().copy_(torch_layer.self_attn.out_proj.bias.detach().numpy())
    
    # FFN
    adnn_layer.linear1.weight.detach().copy_(torch_layer.linear1.weight.detach().numpy())
    if torch_layer.linear1.bias is not None:
        adnn_layer.linear1.bias.detach().copy_(torch_layer.linear1.bias.detach().numpy())
    adnn_layer.linear2.weight.detach().copy_(torch_layer.linear2.weight.detach().numpy())
    if torch_layer.linear2.bias is not None:
        adnn_layer.linear2.bias.detach().copy_(torch_layer.linear2.bias.detach().numpy())
    
    # LayerNorm
    adnn_layer.norm1.weight.detach().copy_(torch_layer.norm1.weight.detach().numpy())
    adnn_layer.norm1.bias.detach().copy_(torch_layer.norm1.bias.detach().numpy())
    adnn_layer.norm2.weight.detach().copy_(torch_layer.norm2.weight.detach().numpy())
    adnn_layer.norm2.bias.detach().copy_(torch_layer.norm2.bias.detach().numpy())

def sync_decoder_params(adnn_layer, torch_layer):
    """同步Decoder Layer的参数"""
    # 自注意力
    adnn_layer.self_attn.in_proj_weight.detach().copy_(torch_layer.self_attn.in_proj_weight.detach().numpy())
    if torch_layer.self_attn.in_proj_bias is not None:
        adnn_layer.self_attn.in_proj_bias.detach().copy_(torch_layer.self_attn.in_proj_bias.detach().numpy())
    adnn_layer.self_attn.out_proj.weight.detach().copy_(torch_layer.self_attn.out_proj.weight.detach().numpy())
    if torch_layer.self_attn.out_proj.bias is not None:
        adnn_layer.self_attn.out_proj.bias.detach().copy_(torch_layer.self_attn.out_proj.bias.detach().numpy())
    
    # 交叉注意力
    adnn_layer.multihead_attn.in_proj_weight.detach().copy_(torch_layer.multihead_attn.in_proj_weight.detach().numpy())
    if torch_layer.multihead_attn.in_proj_bias is not None:
        adnn_layer.multihead_attn.in_proj_bias.detach().copy_(torch_layer.multihead_attn.in_proj_bias.detach().numpy())
    adnn_layer.multihead_attn.out_proj.weight.detach().copy_(torch_layer.multihead_attn.out_proj.weight.detach().numpy())
    if torch_layer.multihead_attn.out_proj.bias is not None:
        adnn_layer.multihead_attn.out_proj.bias.detach().copy_(torch_layer.multihead_attn.out_proj.bias.detach().numpy())
    
    # FFN
    adnn_layer.linear1.weight.detach().copy_(torch_layer.linear1.weight.detach().numpy())
    if torch_layer.linear1.bias is not None:
        adnn_layer.linear1.bias.detach().copy_(torch_layer.linear1.bias.detach().numpy())
    adnn_layer.linear2.weight.detach().copy_(torch_layer.linear2.weight.detach().numpy())
    if torch_layer.linear2.bias is not None:
        adnn_layer.linear2.bias.detach().copy_(torch_layer.linear2.bias.detach().numpy())
    
    # LayerNorm
    adnn_layer.norm1.weight.detach().copy_(torch_layer.norm1.weight.detach().numpy())
    adnn_layer.norm1.bias.detach().copy_(torch_layer.norm1.bias.detach().numpy())
    adnn_layer.norm2.weight.detach().copy_(torch_layer.norm2.weight.detach().numpy())
    adnn_layer.norm2.bias.detach().copy_(torch_layer.norm2.bias.detach().numpy())
    adnn_layer.norm3.weight.detach().copy_(torch_layer.norm3.weight.detach().numpy())
    adnn_layer.norm3.bias.detach().copy_(torch_layer.norm3.bias.detach().numpy())

class TestTransformerCoderLayer(unittest.TestCase):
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
    
    def _run_encoder_test_case(self, case_name, **kwargs):
        """运行Encoder Layer的单个测试用例"""
        d_model = kwargs.get('d_model', 128)
        nhead = kwargs.get('nhead', 4)
        dim_feedforward = kwargs.get('dim_feedforward', 512)
        activation = kwargs.get('activation', 'relu')
        norm_first = kwargs.get('norm_first', False)
        batch_first = kwargs.get('batch_first', False)
        batch_size = kwargs.get('batch_size', 4)
        seq_len = kwargs.get('seq_len', 5)
        use_src_mask = kwargs.get('use_src_mask', False)
        use_src_key_padding_mask = kwargs.get('use_src_key_padding_mask', False)
        is_causal = kwargs.get('is_causal', False)
        
        start_time = time.time()
        
        try:
            # 确定输入形状
            if batch_first:
                src_shape = (batch_size, seq_len, d_model)
            else:
                src_shape = (seq_len, batch_size, d_model)
            
            # 创建输入数据
            numpy_src = np.random.randn(*src_shape).astype(np.float32)
            
            # adnn 张量
            adnn_src = adnn.tensor(numpy_src, requires_grad=True)
            
            # PyTorch 张量
            torch_src = torch.tensor(numpy_src, requires_grad=True)
            
            # 创建掩码
            adnn_src_mask = None
            torch_src_mask = None
            if use_src_mask:
                mask_shape = (seq_len, seq_len)
                mask_data = np.random.choice([0.0, -1e4], size=mask_shape, p=[0.8, 0.2]).astype(np.float32)
                adnn_src_mask = adnn.tensor(mask_data)
                torch_src_mask = torch.tensor(mask_data)
            
            adnn_src_key_padding_mask = None
            torch_src_key_padding_mask = None
            if use_src_key_padding_mask:
                mask_shape = (batch_size, seq_len)
                mask_data = np.random.choice([False, True], size=mask_shape, p=[0.8, 0.2])
                adnn_src_key_padding_mask = adnn.tensor(mask_data)
                torch_src_key_padding_mask = torch.tensor(mask_data)
            
            # 创建模块（注意dropout设置为0.0，避免随机性）
            adnn_encoder = adnn_nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=0.0, activation=activation,
                norm_first=norm_first, batch_first=batch_first
            )
            
            torch_encoder = torch_nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=0.0, activation=activation,
                norm_first=norm_first, batch_first=batch_first
            )
            
            # 同步参数
            sync_encoder_params(adnn_encoder, torch_encoder)
            
            # causal hint 需要显式 mask，双方在首次调用前使用相同配置。
            if is_causal and torch_src_mask is None:
                np_causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=np.float32), k=1) * -1e4
                torch_src_mask = torch.tensor(np_causal_mask)
                adnn_src_mask = adnn.tensor(np_causal_mask)

            adnn_output = adnn_encoder(
                adnn_src, src_mask=adnn_src_mask,
                src_key_padding_mask=adnn_src_key_padding_mask,
                is_causal=is_causal
            )
            torch_output = torch_encoder(
                torch_src, src_mask=torch_src_mask,
                src_key_padding_mask=torch_src_key_padding_mask,
                is_causal=is_causal
            )
            
            # 比较前向输出
            passed_output = compare_values(adnn_output, torch_output)
            
            # 反向传播
            adnn_loss = adnn_output.sum()
            adnn_loss.backward()
            
            torch_loss = torch_output.sum()
            torch_loss.backward()
            
            # 比较输入梯度
            passed_input_grad = compare_values(adnn_src.grad, torch_src.grad)
            
            # 比较参数梯度
            passed_param_grad = True
            passed_param_grad = passed_param_grad and compare_values(adnn_encoder.self_attn.in_proj_weight.grad, torch_encoder.self_attn.in_proj_weight.grad)
            passed_param_grad = passed_param_grad and compare_values(adnn_encoder.self_attn.out_proj.weight.grad, torch_encoder.self_attn.out_proj.weight.grad)
            passed_param_grad = passed_param_grad and compare_values(adnn_encoder.linear1.weight.grad, torch_encoder.linear1.weight.grad)
            passed_param_grad = passed_param_grad and compare_values(adnn_encoder.linear2.weight.grad, torch_encoder.linear2.weight.grad)
            
            passed = passed_output and passed_input_grad and passed_param_grad
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(f"{case_name} - 输出", passed_output)
                stats.add_result(f"{case_name} - 输入梯度", passed_input_grad)
                stats.add_result(f"{case_name} - 参数梯度", passed_param_grad)
                
                status = "通过" if passed else "失败"
                status_color = Colors.OKGREEN if passed else Colors.FAIL
                print(f"测试用例: {case_name} - {status_color}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                if passed_output:
                    adnn_out_np = adnn_output.detach().cpu().numpy() if adnn_output.requires_grad else adnn_output.numpy()
                    torch_out_np = torch_output.detach().numpy() if torch_output.requires_grad else torch_output.numpy()
                    print(f"  输出最大差异: {np.max(np.abs(adnn_out_np - torch_out_np)):.2e}")
            
            self.assertTrue(passed_output, f"输出不一致: {case_name}")
            self.assertTrue(passed_input_grad, f"输入梯度不一致: {case_name}")
            self.assertTrue(passed_param_grad, f"参数梯度不一致: {case_name}")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise
    
    def _run_decoder_test_case(self, case_name, **kwargs):
        """运行Decoder Layer的单个测试用例"""
        d_model = kwargs.get('d_model', 128)
        nhead = kwargs.get('nhead', 4)
        dim_feedforward = kwargs.get('dim_feedforward', 512)
        activation = kwargs.get('activation', 'relu')
        norm_first = kwargs.get('norm_first', False)
        batch_first = kwargs.get('batch_first', False)
        batch_size = kwargs.get('batch_size', 4)
        tgt_len = kwargs.get('tgt_len', 5)
        src_len = kwargs.get('src_len', 7)
        use_tgt_mask = kwargs.get('use_tgt_mask', False)
        use_tgt_key_padding_mask = kwargs.get('use_tgt_key_padding_mask', False)
        use_memory_key_padding_mask = kwargs.get('use_memory_key_padding_mask', False)
        tgt_is_causal = kwargs.get('tgt_is_causal', False)
        memory_is_causal = kwargs.get('memory_is_causal', False)
        
        start_time = time.time()
        
        try:
            # 确定输入形状
            if batch_first:
                tgt_shape = (batch_size, tgt_len, d_model)
                memory_shape = (batch_size, src_len, d_model)
            else:
                tgt_shape = (tgt_len, batch_size, d_model)
                memory_shape = (src_len, batch_size, d_model)
            
            # 创建输入数据
            numpy_tgt = np.random.randn(*tgt_shape).astype(np.float32)
            numpy_memory = np.random.randn(*memory_shape).astype(np.float32)
            
            # adnn 张量
            adnn_tgt = adnn.tensor(numpy_tgt, requires_grad=True)
            adnn_memory = adnn.tensor(numpy_memory, requires_grad=True)
            
            # PyTorch 张量
            torch_tgt = torch.tensor(numpy_tgt, requires_grad=True)
            torch_memory = torch.tensor(numpy_memory, requires_grad=True)
            
            # 创建掩码
            adnn_tgt_mask = None
            torch_tgt_mask = None
            adnn_memory_mask = None
            torch_memory_mask = None
            if use_tgt_mask:
                mask_shape = (tgt_len, tgt_len)
                mask_data = np.random.choice([0.0, -1e4], size=mask_shape, p=[0.8, 0.2]).astype(np.float32)
                adnn_tgt_mask = adnn.tensor(mask_data)
                torch_tgt_mask = torch.tensor(mask_data)
            
            adnn_tgt_key_padding_mask = None
            torch_tgt_key_padding_mask = None
            if use_tgt_key_padding_mask:
                mask_shape = (batch_size, tgt_len)
                mask_data = np.random.choice([False, True], size=mask_shape, p=[0.8, 0.2])
                adnn_tgt_key_padding_mask = adnn.tensor(mask_data)
                torch_tgt_key_padding_mask = torch.tensor(mask_data)
            
            adnn_memory_key_padding_mask = None
            torch_memory_key_padding_mask = None
            if use_memory_key_padding_mask:
                mask_shape = (batch_size, src_len)
                mask_data = np.random.choice([False, True], size=mask_shape, p=[0.8, 0.2])
                adnn_memory_key_padding_mask = adnn.tensor(mask_data)
                torch_memory_key_padding_mask = torch.tensor(mask_data)
            
            # 创建模块（注意dropout设置为0.0，避免随机性）
            adnn_decoder = adnn_nn.TransformerDecoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=0.0, activation=activation,
                norm_first=norm_first, batch_first=batch_first
            )
            
            torch_decoder = torch_nn.TransformerDecoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=0.0, activation=activation,
                norm_first=norm_first, batch_first=batch_first
            )
            
            # 同步参数
            sync_decoder_params(adnn_decoder, torch_decoder)
            
            # causal hint 需要显式 mask，双方在首次调用前使用相同配置。
            if tgt_is_causal and torch_tgt_mask is None:
                np_causal_mask = np.triu(np.ones((tgt_len, tgt_len), dtype=np.float32), k=1) * -1e4
                torch_tgt_mask = torch.tensor(np_causal_mask)
                adnn_tgt_mask = adnn.tensor(np_causal_mask)
            if memory_is_causal and torch_memory_mask is None:
                np_causal_mask = np.triu(np.ones((tgt_len, src_len), dtype=np.float32), k=1) * -1e4
                torch_memory_mask = torch.tensor(np_causal_mask)
                adnn_memory_mask = adnn.tensor(np_causal_mask)

            adnn_output = adnn_decoder(
                adnn_tgt, adnn_memory,
                tgt_mask=adnn_tgt_mask, memory_mask=adnn_memory_mask,
                tgt_key_padding_mask=adnn_tgt_key_padding_mask,
                memory_key_padding_mask=adnn_memory_key_padding_mask,
                tgt_is_causal=tgt_is_causal,
                memory_is_causal=memory_is_causal
            )
            torch_output = torch_decoder(
                torch_tgt, torch_memory,
                tgt_mask=torch_tgt_mask, memory_mask=torch_memory_mask,
                tgt_key_padding_mask=torch_tgt_key_padding_mask,
                memory_key_padding_mask=torch_memory_key_padding_mask,
                tgt_is_causal=tgt_is_causal,
                memory_is_causal=memory_is_causal
            )
            
            # 比较前向输出
            passed_output = compare_values(adnn_output, torch_output)
            
            # 反向传播
            adnn_loss = adnn_output.sum()
            adnn_loss.backward()
            
            torch_loss = torch_output.sum()
            torch_loss.backward()
            
            # 比较输入梯度
            passed_tgt_grad = compare_values(adnn_tgt.grad, torch_tgt.grad)
            passed_memory_grad = compare_values(adnn_memory.grad, torch_memory.grad)
            
            # 比较参数梯度
            passed_param_grad = True
            passed_param_grad = passed_param_grad and compare_values(adnn_decoder.self_attn.in_proj_weight.grad, torch_decoder.self_attn.in_proj_weight.grad)
            passed_param_grad = passed_param_grad and compare_values(adnn_decoder.multihead_attn.in_proj_weight.grad, torch_decoder.multihead_attn.in_proj_weight.grad)
            passed_param_grad = passed_param_grad and compare_values(adnn_decoder.linear1.weight.grad, torch_decoder.linear1.weight.grad)
            passed_param_grad = passed_param_grad and compare_values(adnn_decoder.linear2.weight.grad, torch_decoder.linear2.weight.grad)
            
            passed = passed_output and passed_tgt_grad and passed_memory_grad and passed_param_grad
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(f"{case_name} - 输出", passed_output)
                stats.add_result(f"{case_name} - tgt梯度", passed_tgt_grad)
                stats.add_result(f"{case_name} - memory梯度", passed_memory_grad)
                stats.add_result(f"{case_name} - 参数梯度", passed_param_grad)
                
                status = "通过" if passed else "失败"
                status_color = Colors.OKGREEN if passed else Colors.FAIL
                print(f"测试用例: {case_name} - {status_color}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                if passed_output:
                    adnn_out_np = adnn_output.detach().cpu().numpy() if adnn_output.requires_grad else adnn_output.numpy()
                    torch_out_np = torch_output.detach().numpy() if torch_output.requires_grad else torch_output.numpy()
                    print(f"  输出最大差异: {np.max(np.abs(adnn_out_np - torch_out_np)):.2e}")
            
            self.assertTrue(passed_output, f"输出不一致: {case_name}")
            self.assertTrue(passed_tgt_grad, f"tgt梯度不一致: {case_name}")
            self.assertTrue(passed_memory_grad, f"memory梯度不一致: {case_name}")
            self.assertTrue(passed_param_grad, f"参数梯度不一致: {case_name}")
            
        except Exception as e:
            time_taken = time.time() - start_time
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(case_name, False, [str(e)])
                print(f"测试用例: {case_name} - {Colors.FAIL}错误{Colors.ENDC} ({time_taken:.4f}秒) - {str(e)}")
            raise
    
    # ==============================
    # TransformerEncoderLayer 测试
    # ==============================
    def test_encoder_basic(self):
        """Encoder Layer - 基础配置"""
        self._run_encoder_test_case("基础配置")
    
    def test_encoder_norm_first(self):
        """Encoder Layer - norm_first=True"""
        self._run_encoder_test_case("norm_first=True", norm_first=True)
    
    def test_encoder_batch_first(self):
        """Encoder Layer - batch_first=True"""
        self._run_encoder_test_case("batch_first=True", batch_first=True)
    
    def test_encoder_gelu(self):
        """Encoder Layer - activation='gelu'"""
        self._run_encoder_test_case("activation=gelu", activation='gelu')
    
    def test_encoder_large_dim(self):
        """Encoder Layer - 大维度"""
        self._run_encoder_test_case("大维度", d_model=256, nhead=8, dim_feedforward=1024)
    
    def test_encoder_src_mask(self):
        """Encoder Layer - 带src_mask"""
        self._run_encoder_test_case("带src_mask", use_src_mask=True)
    
    def test_encoder_src_key_padding_mask(self):
        """Encoder Layer - 带src_key_padding_mask"""
        self._run_encoder_test_case("带src_key_padding_mask", use_src_key_padding_mask=True)
    
    def test_encoder_is_causal(self):
        """Encoder Layer - is_causal=True"""
        self._run_encoder_test_case("is_causal=True", is_causal=True)
    
    # ==============================
    # TransformerDecoderLayer 测试
    # ==============================
    def test_decoder_basic(self):
        """Decoder Layer - 基础配置"""
        self._run_decoder_test_case("基础配置")
    
    def test_decoder_norm_first(self):
        """Decoder Layer - norm_first=True"""
        self._run_decoder_test_case("norm_first=True", norm_first=True)
    
    def test_decoder_batch_first(self):
        """Decoder Layer - batch_first=True"""
        self._run_decoder_test_case("batch_first=True", batch_first=True)
    
    def test_decoder_gelu(self):
        """Decoder Layer - activation='gelu'"""
        self._run_decoder_test_case("activation=gelu", activation='gelu')
    
    def test_decoder_large_dim(self):
        """Decoder Layer - 大维度"""
        self._run_decoder_test_case("大维度", d_model=256, nhead=8, dim_feedforward=1024)
    
    def test_decoder_tgt_mask(self):
        """Decoder Layer - 带tgt_mask"""
        self._run_decoder_test_case("带tgt_mask", use_tgt_mask=True)
    
    def test_decoder_tgt_key_padding_mask(self):
        """Decoder Layer - 带tgt_key_padding_mask"""
        self._run_decoder_test_case("带tgt_key_padding_mask", use_tgt_key_padding_mask=True)
    
    def test_decoder_memory_key_padding_mask(self):
        """Decoder Layer - 带memory_key_padding_mask"""
        self._run_decoder_test_case("带memory_key_padding_mask", use_memory_key_padding_mask=True)
    
    def test_decoder_is_causal(self):
        """Decoder Layer - tgt_is_causal=True"""
        self._run_decoder_test_case("tgt_is_causal=True", tgt_is_causal=True)

    def test_encoder_callable_activation(self):
        """Encoder Layer 支持自定义一元 callable。"""
        self._run_encoder_test_case(
            "自定义平方激活", d_model=32, nhead=4, dim_feedforward=64,
            batch_size=2, seq_len=4, activation=lambda x: x * x
        )

    def test_decoder_callable_activation(self):
        """Decoder Layer 支持自定义一元 callable。"""
        self._run_decoder_test_case(
            "自定义平方激活", d_model=32, nhead=4, dim_feedforward=64,
            batch_size=2, tgt_len=4, src_len=4, activation=lambda x: x * x
        )

    def test_decoder_memory_is_causal(self):
        """memory_is_causal 应传入 Post-LN 和 Pre-LN 的交叉注意力。"""
        for norm_first in (False, True):
            self._run_decoder_test_case(
                f"memory_is_causal=True, norm_first={norm_first}",
                d_model=32, nhead=4, dim_feedforward=64,
                batch_size=2, tgt_len=4, src_len=4,
                norm_first=norm_first, memory_is_causal=True
            )

    @_record_script_result
    def test_public_structure_and_bias_false(self):
        """公开 activation/dropout 结构及 bias=False 应与 PyTorch 对齐。"""
        default_encoder = adnn_nn.TransformerEncoderLayer(8, 2, dim_feedforward=16)
        self.assertEqual(default_encoder.activation_relu_or_gelu, 1)
        self.assertIs(default_encoder.activation, adnn.nn.functional.relu)

        encoder = adnn_nn.TransformerEncoderLayer(
            8, 2, dim_feedforward=16, dropout=0.25,
            activation=adnn_nn.GELU(), bias=False
        )
        self.assertIsInstance(encoder.activation, adnn_nn.GELU)
        self.assertEqual(encoder.activation_relu_or_gelu, 2)
        self.assertFalse(hasattr(encoder, "dropout3"))
        for dropout_module in (encoder.dropout, encoder.dropout1, encoder.dropout2):
            self.assertIsInstance(dropout_module, adnn_nn.Dropout)
            self.assertEqual(dropout_module.p, 0.25)
        for linear_module in (encoder.linear1, encoder.linear2, encoder.self_attn.out_proj):
            self.assertIsNone(linear_module.bias)
        self.assertIsNone(encoder.self_attn.in_proj_bias)
        for norm_module in (encoder.norm1, encoder.norm2):
            self.assertIsNotNone(norm_module.weight)
            self.assertIsNone(norm_module.bias)

        custom_activation = lambda x: x * x
        custom_encoder = adnn_nn.TransformerEncoderLayer(
            8, 2, dim_feedforward=16, activation=custom_activation
        )
        self.assertIs(custom_encoder.activation, custom_activation)
        self.assertEqual(custom_encoder.activation_relu_or_gelu, 0)

        decoder = adnn_nn.TransformerDecoderLayer(
            8, 2, dim_feedforward=16, dropout=0.25, bias=False
        )
        self.assertFalse(hasattr(decoder, "dropout4"))
        for dropout_module in (
            decoder.dropout, decoder.dropout1, decoder.dropout2, decoder.dropout3
        ):
            self.assertIsInstance(dropout_module, adnn_nn.Dropout)
            self.assertEqual(dropout_module.p, 0.25)
        for linear_module in (
            decoder.linear1, decoder.linear2,
            decoder.self_attn.out_proj, decoder.multihead_attn.out_proj,
        ):
            self.assertIsNone(linear_module.bias)
        self.assertIsNone(decoder.self_attn.in_proj_bias)
        self.assertIsNone(decoder.multihead_attn.in_proj_bias)
        for norm_module in (decoder.norm1, decoder.norm2, decoder.norm3):
            self.assertIsNotNone(norm_module.weight)
            self.assertIsNone(norm_module.bias)

        with self.assertRaisesRegex(RuntimeError, "activation should be relu/gelu"):
            adnn_nn.TransformerEncoderLayer(8, 2, activation="swish")

        invalid = adnn_nn.TransformerEncoderLayer(8, 2, activation=1, dropout=0.0)
        with self.assertRaises(TypeError):
            invalid(adnn.zeros((2, 1, 8)))

if __name__ == '__main__':
    IS_RUNNING_AS_SCRIPT = True
    clear_screen()
    print("=" * 70)
    print("adnn 与 PyTorch Transformer层一致性测试")
    print("=" * 70)
    
    unittest.main(exit=False, verbosity=0)
    
    stats.print_summary()

