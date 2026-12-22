import unittest
import numpy as np
import time
import sys, os
import warnings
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
    print("警告: 无法导入PyTorch，将只测试adnn的Transformer")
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
    
    return np.allclose(adnn_data, torch_data, atol=atol, rtol=rtol)

def sync_transformer(adnn_transformer, torch_transformer, num_encoder_layers, num_decoder_layers):
    """同步Transformer的所有层参数"""
    
    # 同步Encoder
    adnn_encoder = adnn_transformer.encoder
    torch_encoder = torch_transformer.encoder
    
    for i in range(num_encoder_layers):
        adnn_layer = adnn_encoder.layers[i]
        torch_layer = torch_encoder.layers[i]
        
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
    
    # Encoder最后的norm
    if adnn_encoder.norm is not None and torch_encoder.norm is not None:
        adnn_encoder.norm.weight.detach().copy_(torch_encoder.norm.weight.detach().cpu().numpy())
        adnn_encoder.norm.bias.detach().copy_(torch_encoder.norm.bias.detach().cpu().numpy())
    
    # 同步Decoder
    adnn_decoder = adnn_transformer.decoder
    torch_decoder = torch_transformer.decoder
    
    for i in range(num_decoder_layers):
        adnn_layer = adnn_decoder.layers[i]
        torch_layer = torch_decoder.layers[i]
        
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
    
    # Decoder最后的norm
    if adnn_decoder.norm is not None and torch_decoder.norm is not None:
        adnn_decoder.norm.weight.detach().copy_(torch_decoder.norm.weight.detach().cpu().numpy())
        adnn_decoder.norm.bias.detach().copy_(torch_decoder.norm.bias.detach().cpu().numpy())

class TestTransformer(unittest.TestCase):
    def setUp(self):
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
        """运行Transformer的单个测试用例"""
        d_model = kwargs.get('d_model', 128)
        nhead = kwargs.get('nhead', 2)
        num_encoder_layers = kwargs.get('num_encoder_layers', 2)
        num_decoder_layers = kwargs.get('num_decoder_layers', 2)
        dim_feedforward = kwargs.get('dim_feedforward', 512)
        activation = kwargs.get('activation', 'relu')
        norm_first = kwargs.get('norm_first', False)
        batch_first = kwargs.get('batch_first', False)
        batch_size = kwargs.get('batch_size', 2)
        src_len = kwargs.get('src_len', 10)
        tgt_len = kwargs.get('tgt_len', 8)
        use_tgt_mask = kwargs.get('use_tgt_mask', False)
        
        start_time = time.time()
        
        try:
            if batch_first:
                src_np = np.random.randn(batch_size, src_len, d_model).astype(np.float32)
                tgt_np = np.random.randn(batch_size, tgt_len, d_model).astype(np.float32)
            else:
                src_np = np.random.randn(src_len, batch_size, d_model).astype(np.float32)
                tgt_np = np.random.randn(tgt_len, batch_size, d_model).astype(np.float32)
            
            adnn_src = adnn.tensor(src_np)
            adnn_tgt = adnn.tensor(tgt_np)
            adnn_src.requires_grad = True
            adnn_tgt.requires_grad = True
            
            adnn_transformer = adnn_nn.Transformer(
                d_model=d_model,
                nhead=nhead,
                num_encoder_layers=num_encoder_layers,
                num_decoder_layers=num_decoder_layers,
                dim_feedforward=dim_feedforward,
                dropout=0.0,
                activation=activation,
                layer_norm_eps=1e-05,
                batch_first=batch_first,
                norm_first=norm_first
            )
            
            adnn_tgt_mask = None
            if use_tgt_mask:
                tgt_mask_np = np.where(
                    np.triu(np.ones((tgt_len, tgt_len), dtype=np.float32), k=1) == 1, -np.inf, 0.0
                ).astype(np.float32)
                adnn_tgt_mask = adnn.tensor(tgt_mask_np)
            
            if TORCH_AVAILABLE:
                torch_src = torch.tensor(src_np, requires_grad=True)
                torch_tgt = torch.tensor(tgt_np, requires_grad=True)
                
                # 手动构造 Transformer 的组件，避免警告
                # 1. 构造编码器层
                encoder_layer = torch_nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    activation=activation,
                    layer_norm_eps=1e-05,
                    batch_first=batch_first,
                    norm_first=norm_first
                )
                
                # 2. 构造编码器，设置 enable_nested_tensor=False
                encoder_norm = torch_nn.LayerNorm(d_model, eps=1e-05)
                encoder = torch_nn.TransformerEncoder(
                    encoder_layer,
                    num_encoder_layers,
                    encoder_norm,
                    enable_nested_tensor=False
                )
                
                # 3. 构造解码器层
                decoder_layer = torch_nn.TransformerDecoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    activation=activation,
                    layer_norm_eps=1e-05,
                    batch_first=batch_first,
                    norm_first=norm_first
                )
                
                # 4. 构造解码器
                decoder_norm = torch_nn.LayerNorm(d_model, eps=1e-05)
                decoder = torch_nn.TransformerDecoder(
                    decoder_layer,
                    num_decoder_layers,
                    decoder_norm
                )
                
                # 5. 构造最终的 Transformer，使用自定义 encoder/decoder
                torch_transformer = torch_nn.Transformer(
                    d_model=d_model,
                    nhead=nhead,
                    num_encoder_layers=num_encoder_layers,
                    num_decoder_layers=num_decoder_layers,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    activation=activation,
                    layer_norm_eps=1e-05,
                    batch_first=batch_first,
                    norm_first=norm_first,
                    custom_encoder=encoder,
                    custom_decoder=decoder
                )
                
                sync_transformer(adnn_transformer, torch_transformer, num_encoder_layers, num_decoder_layers)
                
                adnn_transformer.eval()
                torch_transformer.eval()
                
                with torch.no_grad():
                    torch_tgt_mask = None
                    if use_tgt_mask:
                        torch_tgt_mask = torch.tensor(tgt_mask_np)
                    
                    torch_output = torch_transformer(
                        torch_src, torch_tgt,
                        tgt_mask=torch_tgt_mask
                    )
                
                adnn_output = adnn_transformer(
                    adnn_src, adnn_tgt,
                    tgt_mask=adnn_tgt_mask
                )
                
                passed_output = compare_values(adnn_output, torch_output)
                
                adnn_src.grad = None
                adnn_tgt.grad = None
                torch_src.grad = None
                torch_tgt.grad = None
                
                adnn_transformer.train()
                torch_transformer.train()
                
                adnn_output_train = adnn_transformer(
                    adnn_src, adnn_tgt,
                    tgt_mask=adnn_tgt_mask
                )
                
                torch_output_train = torch_transformer(
                    torch_src, torch_tgt,
                    tgt_mask=torch_tgt_mask
                )
                
                adnn_loss = adnn_output_train.sum()
                adnn_loss.backward()
                
                torch_loss = torch_output_train.sum()
                torch_loss.backward()
                
                passed_input_grad_src = compare_values(adnn_src.grad, torch_src.grad)
                passed_input_grad_tgt = compare_values(adnn_tgt.grad, torch_tgt.grad)
                
                passed = passed_output and passed_input_grad_src and passed_input_grad_tgt
            else:
                adnn_output = adnn_transformer(
                    adnn_src, adnn_tgt,
                    tgt_mask=adnn_tgt_mask
                )
                
                adnn_loss = adnn_output.sum()
                adnn_loss.backward()
                
                passed_output = adnn_output is not None
                passed_input_grad_src = adnn_src.grad is not None
                passed_input_grad_tgt = adnn_tgt.grad is not None
                
                passed = passed_output and passed_input_grad_src and passed_input_grad_tgt
            
            time_taken = time.time() - start_time
            
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(f"{case_name}", passed)
                
                status = "通过" if passed else "失败"
                status_color = Colors.OKGREEN if passed else Colors.FAIL
                print(f"测试用例: {case_name} - {status_color}{status}{Colors.ENDC} ({time_taken:.4f}秒)")
                
                if TORCH_AVAILABLE and passed_output:
                    adnn_out_np = adnn_output.detach().cpu().numpy() if adnn_output.requires_grad else adnn_output.numpy()
                    torch_out_np = torch_output.detach().numpy() if torch_output.requires_grad else torch_output.numpy()
                    print(f"  输出最大差异: {np.max(np.abs(adnn_out_np - torch_out_np)):.2e}")
            
            self.assertTrue(passed, f"测试失败: {case_name}")
            
        except Exception as e:
            if IS_RUNNING_AS_SCRIPT:
                stats.add_result(f"{case_name}", False)
                print(f"{Colors.FAIL}测试用例: {case_name} - 异常: {e}{Colors.ENDC}")
            raise
    
    def test_basic(self):
        self._run_test_case(
            "基本配置",
            d_model=128,
            nhead=2,
            num_encoder_layers=2,
            num_decoder_layers=2,
            dim_feedforward=256,
            src_len=10,
            tgt_len=8,
            batch_size=2
        )
    
    def test_batch_first(self):
        self._run_test_case(
            "batch_first=True",
            d_model=128,
            nhead=2,
            num_encoder_layers=2,
            num_decoder_layers=2,
            dim_feedforward=256,
            batch_first=True,
            src_len=10,
            tgt_len=8,
            batch_size=4
        )
    
    def test_norm_first(self):
        self._run_test_case(
            "norm_first=True",
            d_model=128,
            nhead=2,
            num_encoder_layers=2,
            num_decoder_layers=2,
            dim_feedforward=256,
            norm_first=True,
            src_len=8,
            tgt_len=6,
            batch_size=2
        )
    
    def test_gelu_activation(self):
        self._run_test_case(
            "GELU激活",
            d_model=128,
            nhead=2,
            num_encoder_layers=2,
            num_decoder_layers=2,
            dim_feedforward=256,
            activation="gelu",
            src_len=12,
            tgt_len=10,
            batch_size=2
        )
    
    def test_with_tgt_mask(self):
        self._run_test_case(
            "带tgt_mask",
            d_model=128,
            nhead=2,
            num_encoder_layers=2,
            num_decoder_layers=2,
            dim_feedforward=256,
            use_tgt_mask=True,
            src_len=10,
            tgt_len=8,
            batch_size=2
        )
    
    def test_small_model(self):
        self._run_test_case(
            "小模型",
            d_model=64,
            nhead=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=128,
            src_len=5,
            tgt_len=5,
            batch_size=1
        )

    def test_callable_activation(self):
        self._run_test_case(
            "自定义平方激活", d_model=32, nhead=2,
            num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=64, src_len=4, tgt_len=4, batch_size=2,
            activation=lambda x: x * x
        )

    @_record_script_result
    def test_xavier_reset(self):
        """构造结束后，自定义分支的二维参数也应执行 Xavier 重置。"""
        class CustomBranch(adnn_nn.Module):
            def __init__(self):
                super().__init__()
                self.matrix = adnn_nn.Parameter(adnn.full((2, 3), fill_value=10.0))
                self.vector = adnn_nn.Parameter(adnn.full((2,), fill_value=10.0))

        model = adnn_nn.Transformer(
            d_model=4, nhead=2,
            custom_encoder=CustomBranch(), custom_decoder=CustomBranch()
        )
        parameters = dict(model.named_parameters())
        self.assertEqual(len(parameters), 4)
        bound = (6.0 / 5) ** 0.5
        for branch_name in ("encoder", "decoder"):
            matrix = parameters[f"{branch_name}.matrix"].detach().numpy()
            vector = parameters[f"{branch_name}.vector"].detach().numpy()
            self.assertTrue(np.all(np.abs(matrix) <= bound + 1e-7))
            self.assertFalse(np.all(matrix == 10.0))
            self.assertTrue(np.all(vector == 10.0))

    @_record_script_result
    def test_bias_false_and_input_validation(self):
        """顶层应关闭所有 Linear/LayerNorm bias，并先校验批次和特征。"""
        model = adnn_nn.Transformer(
            d_model=8, nhead=2, num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=16, bias=False
        )
        for module in model.modules():
            if isinstance(module, (adnn_nn.Linear, adnn_nn.LayerNorm)):
                self.assertIsNone(module.bias)
        encoder_layer = model.encoder.layers[0]
        decoder_layer = model.decoder.layers[0]
        self.assertIsNone(encoder_layer.self_attn.in_proj_bias)
        self.assertIsNone(decoder_layer.self_attn.in_proj_bias)
        self.assertIsNone(decoder_layer.multihead_attn.in_proj_bias)

        with self.assertRaisesRegex(RuntimeError, "the batch number of src and tgt must be equal"):
            model(adnn.zeros((3, 2, 8)), adnn.zeros((2, 3, 8)))
        with self.assertRaisesRegex(RuntimeError, "the feature number of src and tgt must be equal"):
            model(adnn.zeros((3, 2, 8)), adnn.zeros((2, 2, 4)))

        batch_first_model = adnn_nn.Transformer(
            d_model=8, nhead=2, num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=16, batch_first=True
        )
        with self.assertRaisesRegex(RuntimeError, "the batch number of src and tgt must be equal"):
            batch_first_model(adnn.zeros((2, 3, 8)), adnn.zeros((3, 2, 8)))


def test_generate_square_subsequent_mask():
    """测试掩码形状、数值以及 device/dtype 参数。"""
    print("\n" + "="*80)
    print(f"{Colors.HEADER}{Colors.BOLD}测试generate_square_subsequent_mask方法{Colors.ENDC}")
    print("="*80)
    stats.start_function("generate_square_subsequent_mask测试")

    dtype_cases = [(None, None), (np.float64, torch.float64), (np.bool_, torch.bool)]
    try:
        for sz in (3, 5, 10):
            for adnn_dtype, torch_dtype in dtype_cases:
                case_name = f"sz={sz}, dtype={adnn_dtype}"
                adnn_mask = adnn_nn.Transformer.generate_square_subsequent_mask(
                    sz, device="cpu", dtype=adnn_dtype
                )
                passed = (
                    adnn_mask.shape == (sz, sz)
                    and adnn_mask.device.type == "cpu"
                    and (adnn_dtype is None or adnn_mask.dtype == adnn_dtype)
                )
                if TORCH_AVAILABLE:
                    torch_mask = torch_nn.Transformer.generate_square_subsequent_mask(
                        sz, device="cpu", dtype=torch_dtype
                    )
                    passed = passed and compare_values(
                        adnn_mask, torch_mask, atol=1e-10, rtol=1e-10
                    )
                stats.add_result(case_name, passed)
                print(f"    {case_name}: {Colors.OKGREEN if passed else Colors.FAIL}{'通过' if passed else '失败'}{Colors.ENDC}")
                assert passed, case_name
    finally:
        stats.end_function()

# 主测试函数
def main():
    global IS_RUNNING_AS_SCRIPT
    IS_RUNNING_AS_SCRIPT = True
    
    clear_screen()
    
    print(f"{Colors.HEADER}{Colors.BOLD}")
    print("="*80)
    print("adnn Transformer 测试套件")
    print("="*80)
    print(f"{Colors.ENDC}")
    
    if TORCH_AVAILABLE:
        print(f"{Colors.OKBLUE}PyTorch已加载，将进行数值一致性对比{Colors.ENDC}")
    else:
        print(f"{Colors.WARNING}PyTorch未加载，仅测试adnn的基本功能{Colors.ENDC}")
    
    # 运行所有unittest测试
    test_cases = [
        ("test_basic", TestTransformer("test_basic")),
        ("test_batch_first", TestTransformer("test_batch_first")),
        ("test_norm_first", TestTransformer("test_norm_first")),
        ("test_gelu_activation", TestTransformer("test_gelu_activation")),
        ("test_with_tgt_mask", TestTransformer("test_with_tgt_mask")),
        ("test_small_model", TestTransformer("test_small_model")),
        ("test_callable_activation", TestTransformer("test_callable_activation")),
    ]
    
    for name, test in test_cases:
        stats.start_function(name)
        try:
            test.setUp()
            test._testMethodName = name
            test._run_test_case(
                name,
                **{
                    "test_basic": {"d_model":128,"nhead":2,"num_encoder_layers":2,"num_decoder_layers":2,"dim_feedforward":256},
                    "test_batch_first": {"d_model":128,"nhead":2,"num_encoder_layers":2,"num_decoder_layers":2,"dim_feedforward":256,"batch_first":True},
                    "test_norm_first": {"d_model":128,"nhead":2,"num_encoder_layers":2,"num_decoder_layers":2,"dim_feedforward":256,"norm_first":True},
                    "test_gelu_activation": {"d_model":128,"nhead":2,"num_encoder_layers":2,"num_decoder_layers":2,"dim_feedforward":256,"activation":"gelu"},
                    "test_with_tgt_mask": {"d_model":128,"nhead":2,"num_encoder_layers":2,"num_decoder_layers":2,"dim_feedforward":256,"use_tgt_mask":True},
                    "test_small_model": {"d_model":64,"nhead":2,"num_encoder_layers":1,"num_decoder_layers":1,"dim_feedforward":128},
                    "test_callable_activation": {"d_model":32,"nhead":2,"num_encoder_layers":1,"num_decoder_layers":1,"dim_feedforward":64,"src_len":4,"tgt_len":4,"batch_size":2,"activation":lambda x: x * x},
                }[name]
            )
        except Exception as e:
            print(f"{Colors.FAIL}测试 {name} 异常: {e}{Colors.ENDC}")
        finally:
            test.tearDown()
    
    for name in ("test_xavier_reset", "test_bias_false_and_input_validation"):
        test = TestTransformer(name)
        try:
            test.setUp()
            getattr(test, name)()
        except Exception as e:
            print(f"{Colors.FAIL}测试 {name} 异常: {e}{Colors.ENDC}")
        finally:
            test.tearDown()

    # 测试generate_square_subsequent_mask
    test_generate_square_subsequent_mask()
    
    # 打印统计摘要
    stats.print_summary()
    
    # 返回退出码
    return 0 if stats.passed_cases == stats.total_cases else 1

# 当作为脚本运行时执行main
if __name__ == "__main__":
    sys.exit(main())
