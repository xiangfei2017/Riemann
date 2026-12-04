import unittest
import os
import sys
import time
import numpy as np

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

# 导入adnn库
import adnn
from adnn import tensor
# 尝试导入PyTorch
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# 判断是否作为独立脚本运行
IS_RUNNING_AS_SCRIPT = __name__ == "__main__"

# 清屏函数
def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

# 颜色类，用于美化输出
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

# 如果环境不支持颜色，将颜色代码替换为空字符串
try:
    if not sys.stdout.isatty():
        for attr in dir(Colors):
            if not attr.startswith('__'):
                setattr(Colors, attr, '')
except:
    for attr in dir(Colors):
        if not attr.startswith('__'):
            setattr(Colors, attr, '')

# 统计收集器，用于收集测试结果
class StatisticsCollector:
    def __init__(self):
        self.total_cases = 0
        self.passed_cases = 0
        self.total_time = 0.0
        self.function_stats = {}
        self.current_function = None
        self.current_function_start_time = 0
    
    def start_function(self, function_name):
        self.current_function = function_name
        self.current_function_start_time = time.time()
        if function_name not in self.function_stats:
            self.function_stats[function_name] = {"total": 0, "passed": 0, "time": 0.0}
    
    def add_result(self, test_name, passed, errors=None):
        self.total_cases += 1
        if passed:
            self.passed_cases += 1
        
        if self.current_function:
            self.function_stats[self.current_function]["total"] += 1
            if passed:
                self.function_stats[self.current_function]["passed"] += 1
    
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

# 创建统计收集器实例
stats = StatisticsCollector()

# ---------------------------------------------------------------------------
# 数据驱动用例：所有形状/数值/梯度/JVP 场景集中在下面的表中，测试方法只负责遍历
# ---------------------------------------------------------------------------

def _np(x):
    """把张量（adnn 或 numpy）转为 numpy 数组。"""
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _torch_np(x):
    """把 torch 张量转为 numpy 数组（处理复数共轭位）。"""
    if isinstance(x, torch.Tensor):
        return x.detach().resolve_conj().cpu().numpy()
    return np.asarray(x)


def _rel(lhs, rhs):
    """相对残差。"""
    return np.abs(lhs - rhs).max() / max(np.abs(rhs).max(), 1e-30)


def _lhs_left(A, X, vec):
    """AX 的参考计算；vec=True 表示 B 是向量（或批量向量）。"""
    if vec:
        return np.einsum('...ij,...j->...i', A, X)
    return np.einsum('...ij,...jk->...ik', A, X)


def _lhs_right(A, X, kind):
    """XA 的参考计算；kind 区分 1D 行向量 / 批量行向量 / 矩阵。"""
    if kind == 'row1d':
        return np.einsum('j,ji->i', X, A)
    if kind == 'batchrow':
        return np.einsum('...j,...ji->...i', X, A)
    return np.einsum('...ij,...jk->...ik', X, A)


def _forward_cases():
    """前向场景：left=True/False × 向量/矩阵/批量/广播/复数。"""
    rng = np.random.default_rng(0)
    cases = []

    def add(name, A, B, left=True, vec=False, kind='matrix',
            adnn_only=False):
        cases.append(dict(name=name, A=A, B=B, left=left, vec=vec,
                          kind=kind, adnn_only=adnn_only))

    A2 = np.array([[2.0, 1.0], [1.0, 3.0]])
    Ab = np.array([[[2.0, 1.0], [1.0, 3.0]], [[1.0, 2.0], [3.0, 4.0]]])
    A4 = rng.normal(size=(4, 4)) + np.eye(4) * 5.0
    A4b = rng.normal(size=(2, 4, 4)) + np.eye(4) * 5.0
    A4bc = rng.normal(size=(2, 1, 4, 4)) + np.eye(4) * 5.0
    Ac = (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) + np.eye(4) * 5.0

    # left=True：向量 / 列向量 / 批量向量 / 矩阵右端项 / 广播 / 复数
    add('left B(n,)', A2, np.array([5.0, 10.0]), vec=True)
    add('left B(n,1)', A2, np.array([[5.0], [10.0]]))
    add('left batch B(b,n,1)', Ab, np.array([[[5.0], [10.0]], [[7.0], [15.0]]]))
    add('left batch B(b,n)', Ab, np.array([[5.0, 10.0], [7.0, 15.0]]), vec=True)
    add('left B(n,2)', A4, rng.normal(size=(4, 2)))
    add('left B(n,n)', A4, rng.normal(size=(4, 4)))
    add('left batch B(b,n,3)', A4b, rng.normal(size=(2, 4, 3)))
    add('left broadcast A(b,1,n,n) B(c,n,k)', A4bc, rng.normal(size=(3, 4, 2)))
    add('left broadcast A(b,n,n) B(n,)', A4b, rng.normal(size=(4,)), vec=True)
    add('left complex B(n,2)', Ac,
        rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2)))

    # left=False：1D/2D 行向量、批量行向量、矩阵右端项、广播、复数
    add('right B(n,)', A2, np.array([1.0, 3.0]), left=False,
        kind='row1d', adnn_only=True)
    add('right B(1,n)', A2, np.array([[1.0, 3.0]]), left=False, kind='rowvec')
    add('right batch B(b,1,n)', Ab, np.array([[[5.0, 10.0]], [[7.0, 15.0]]]),
        left=False, kind='rowvec')
    add('right batch B(b,n)', Ab, np.array([[1.0, 3.0], [5.0, 7.0]]),
        left=False, kind='batchrow', adnn_only=True)
    add('right B(m,n)', A4, rng.normal(size=(2, 4)), left=False)
    add('right B(n,n)', A4, rng.normal(size=(4, 4)), left=False)
    add('right batch B(b,n,n)', A4b, rng.normal(size=(2, 4, 4)), left=False)
    add('right broadcast B(c,n,n)', A4bc, rng.normal(size=(3, 4, 4)),
        left=False)
    add('right complex B(m,n)', Ac,
        rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4)), left=False)
    return cases


def _gradient_cases():
    """梯度场景：覆盖向量/列向量/批量/矩阵/广播/复数与 left=False。"""
    rng = np.random.default_rng(1)
    cases = []

    def add(name, A, B, left=True, complex_=False, seed=0):
        cases.append(dict(name=name, A=A, B=B, left=left,
                          complex=complex_, seed=seed))

    A2 = np.array([[2.0, 1.0], [1.0, 3.0]])
    Ab = np.array([[[2.0, 1.0], [1.0, 3.0]], [[1.0, 2.0], [3.0, 4.0]]])
    A4 = rng.normal(size=(4, 4)) + np.eye(4) * 5.0
    A4b = rng.normal(size=(2, 4, 4)) + np.eye(4) * 5.0
    A4bc = rng.normal(size=(2, 1, 4, 4)) + np.eye(4) * 5.0
    Ac = (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) + np.eye(4) * 5.0

    add('left B(n,)', A2, np.array([5.0, 10.0]), seed=1)
    add('left B(n,1)', A2, np.array([[5.0], [10.0]]), seed=2)
    add('left batch B(b,n,1)', Ab, np.array([[[5.0], [10.0]], [[7.0], [15.0]]]),
        seed=3)
    add('left batch B(b,n)', Ab, np.array([[5.0, 10.0], [7.0, 15.0]]), seed=4)
    add('left B(n,2)', A4, rng.normal(size=(4, 2)), seed=5)
    add('left broadcast A(b,1,n,n) B(c,n,k)', A4bc, rng.normal(size=(3, 4, 2)),
        seed=6)
    add('left broadcast A(b,n,n) B(n,)', A4b, rng.normal(size=(4,)), seed=7)
    add('left complex B(n,2)', Ac,
        rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2)),
        complex_=True, seed=8)
    add('right B(1,n)', A2, np.array([[1.0, 3.0]]), left=False, seed=9)
    add('right batch B(b,1,n)', Ab, np.array([[[5.0, 10.0]], [[7.0, 15.0]]]),
        left=False, seed=10)
    add('right B(m,n)', A4, rng.normal(size=(2, 4)), left=False, seed=11)
    add('right batch B(b,n,n)', A4b, rng.normal(size=(2, 4, 4)), left=False,
        seed=12)
    add('right complex B(m,n)', Ac,
        rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4)),
        left=False, complex_=True, seed=13)
    return cases


def _jvp_cases():
    """JVP 场景：双切线、仅 A 切线、仅 B 切线、向量右端项、left=False。"""
    rng = np.random.default_rng(2)
    A2 = np.array([[2.0, 1.0], [1.0, 3.0]])
    A4 = rng.normal(size=(4, 4)) + np.eye(4) * 5.0
    return [
        dict(name='left 双切线 B(n,2)', A=A4, B=rng.normal(size=(4, 2)),
             left=True, mode='both', seed=1),
        dict(name='left 仅 dA', A=A4, B=rng.normal(size=(4, 2)),
             left=True, mode='only_a', seed=2),
        dict(name='left 仅 dB', A=A4, B=rng.normal(size=(4, 2)),
             left=True, mode='only_b', seed=3),
        dict(name='left 向量 B(n,)', A=A2, B=np.array([5.0, 10.0]),
             left=True, mode='both', seed=4),
        dict(name='right 矩阵 双切线', A=A4, B=rng.normal(size=(2, 4)),
             left=False, mode='both', seed=5),
        dict(name='right 矩阵 仅 dA', A=A4, B=rng.normal(size=(2, 4)),
             left=False, mode='only_a', seed=6),
    ]


def _out_cases():
    rng = np.random.default_rng(3)
    A2 = np.array([[2.0, 1.0], [1.0, 3.0]])
    A4 = rng.normal(size=(4, 4)) + np.eye(4) * 5.0
    A4b = rng.normal(size=(2, 4, 4)) + np.eye(4) * 5.0
    return [
        dict(name='left B(n,2)', A=A4, B=rng.normal(size=(4, 2)),
             left=True, vec=False, kind='matrix'),
        dict(name='left B(n,)', A=A2, B=np.array([5.0, 10.0]),
             left=True, vec=True, kind='vec'),
        dict(name='left batch B(b,n,2)', A=A4b, B=rng.normal(size=(2, 4, 2)),
             left=True, vec=False, kind='matrix'),
        dict(name='right B(m,n)', A=A4, B=rng.normal(size=(2, 4)),
             left=False, vec=False, kind='matrix'),
    ]


_INVALID_CASES = [
    ('奇异矩阵', np.array([[1.0, 2.0], [2.0, 4.0]]), np.array([5.0, 10.0]),
     RuntimeError),
    ('向量长度不匹配', np.array([[2.0, 1.0], [1.0, 3.0]]),
     np.array([5.0, 10.0, 15.0]), ValueError),
    ('A 非方阵', np.ones((3, 4)), np.ones(4), ValueError),
    ('dtype 不一致', np.eye(3, dtype=np.float32), np.ones((3, 1)), RuntimeError),
]


class _SolveMixin:
    """脚本模式的统计与数据驱动遍历的公共逻辑。"""

    def setUp(self):
        np.random.seed(42)
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
        self.current_test_name = self._testMethodName
        if IS_RUNNING_AS_SCRIPT:
            stats.start_function(self.current_test_name)
            print(f"\n{Colors.HEADER}开始测试: {self.current_test_name}{Colors.ENDC}")
            print(f"测试描述: {self._testMethodDoc}")

    def tearDown(self):
        if IS_RUNNING_AS_SCRIPT:
            name = self.current_test_name
            rec = stats.function_stats.get(name)
            # 未在用例内显式 add_result 时，按 unittest 结果自动补记一次
            if rec is None or rec["total"] == 0:
                outcome = getattr(self, '_outcome', None)
                result = getattr(outcome, 'result', None)
                failed = bool(result) and any(
                    case is self for case, _ in result.failures + result.errors)
                stats.add_result(name, not failed)
            stats.end_function()
            print(f"{Colors.OKBLUE}测试完成: {self.current_test_name}{Colors.ENDC}")

    def _record(self, name, passed):
        if IS_RUNNING_AS_SCRIPT:
            stats.add_result(name, passed)

    def _run_cases(self, cases, checker):
        """遍历用例：失败用 subTest 记录并继续，脚本模式下逐条打印并记入统计。"""
        for case in cases:
            ok = True
            start = time.time()
            with self.subTest(case['name']):
                try:
                    checker(case)
                except Exception:
                    ok = False
                    raise
                finally:
                    self._record(case['name'], ok)
                    if IS_RUNNING_AS_SCRIPT:
                        status = "通过" if ok else "失败"
                        color = Colors.OKGREEN if ok else Colors.FAIL
                        print(f"测试用例: {case['name']} - {color}{status}"
                              f"{Colors.ENDC} ({time.time() - start:.4f}秒)")


class TestLinalgSolveForward(_SolveMixin, unittest.TestCase):
    """前向：形状、数值与 torch 对拍（数据驱动）"""

    def test_forward_cases(self):
        """前向：形状/数值/广播/复数与 torch 对拍"""
        self._run_cases(_forward_cases(), self._check)

    def _check(self, case):
        A, B, left = case['A'], case['B'], case['left']
        X = adnn.linalg.solve(tensor(A), tensor(B), left=left)
        X_np = _np(X)
        lhs = (_lhs_left(A, X_np, case['vec']) if left
               else _lhs_right(A, X_np, case['kind']))
        self.assertLess(_rel(lhs, B), 1e-5, case['name'])
        if TORCH_AVAILABLE and not case['adnn_only']:
            Xt = torch.linalg.solve(torch.tensor(A), torch.tensor(B), left=left)
            self.assertEqual(tuple(X.shape), tuple(Xt.shape))
            self.assertTrue(np.allclose(X_np, _torch_np(Xt),
                                        rtol=1e-6, atol=1e-6))


class TestLinalgSolveGradients(_SolveMixin, unittest.TestCase):
    """反向：A/B 梯度与 torch autograd 对拍（数据驱动）"""

    def test_gradient_cases(self):
        """反向：A/B 梯度与 torch autograd 对拍"""
        self._run_cases(_gradient_cases(), self._check)

    def _check(self, case):
        A, B, left = case['A'], case['B'], case['left']
        A_rm = tensor(A, requires_grad=True)
        B_rm = tensor(B, requires_grad=True)
        X = adnn.linalg.solve(A_rm, B_rm, left=left)
        rng = np.random.default_rng(case['seed'])
        G = rng.normal(size=X.shape)
        if case['complex']:
            G = G + 1j * rng.normal(size=X.shape)
        loss = (X * tensor(G)).sum()
        loss = loss.real if case['complex'] else loss
        loss.backward()
        self.assertIsNotNone(A_rm.grad)
        self.assertIsNotNone(B_rm.grad)
        if TORCH_AVAILABLE:
            A_t = torch.tensor(A, requires_grad=True)
            B_t = torch.tensor(B, requires_grad=True)
            Xt = torch.linalg.solve(A_t, B_t, left=left)
            loss_t = (Xt * torch.tensor(G)).sum()
            loss_t = loss_t.real if case['complex'] else loss_t
            loss_t.backward()
            self.assertTrue(np.allclose(_np(A_rm.grad), _torch_np(A_t.grad),
                                        rtol=1e-6, atol=1e-6))
            self.assertTrue(np.allclose(_np(B_rm.grad), _torch_np(B_t.grad),
                                        rtol=1e-6, atol=1e-6))


class TestLinalgSolveJVP(_SolveMixin, unittest.TestCase):
    """JVP：双切线/单切线/left=False 与 torch.func.jvp 对拍（数据驱动）"""

    def test_jvp_cases(self):
        """JVP：双切线/单切线/left=False 与 torch.func.jvp 对拍"""
        self._run_cases(_jvp_cases(), self._check)

    def _check(self, case):
        A, B = case['A'], case['B']
        left, mode = case['left'], case['mode']
        rng = np.random.default_rng(case['seed'])
        dA = rng.normal(size=A.shape)
        dB = rng.normal(size=B.shape)
        if mode == 'both':
            _, j = adnn.func.jvp(
                lambda a, b: adnn.linalg.solve(a, b, left=left),
                (tensor(A), tensor(B)), (tensor(dA), tensor(dB)))
        elif mode == 'only_a':
            _, j = adnn.func.jvp(
                lambda a: adnn.linalg.solve(a, tensor(B), left=left),
                (tensor(A),), (tensor(dA),))
        else:
            _, j = adnn.func.jvp(
                lambda b: adnn.linalg.solve(tensor(A), b, left=left),
                (tensor(B),), (tensor(dB),))
        if not TORCH_AVAILABLE:
            return
        if mode == 'both':
            _, tj = torch.func.jvp(
                lambda a, b: torch.linalg.solve(a, b, left=left),
                (torch.tensor(A), torch.tensor(B)),
                (torch.tensor(dA), torch.tensor(dB)))
        elif mode == 'only_a':
            _, tj = torch.func.jvp(
                lambda a: torch.linalg.solve(a, torch.tensor(B), left=left),
                (torch.tensor(A),), (torch.tensor(dA),))
        else:
            _, tj = torch.func.jvp(
                lambda b: torch.linalg.solve(torch.tensor(A), b, left=left),
                (torch.tensor(B),), (torch.tensor(dB),))
        self.assertTrue(np.allclose(_np(j), _torch_np(tj),
                                    rtol=1e-6, atol=1e-6))


class TestLinalgSolveMisc(_SolveMixin, unittest.TestCase):
    """out 参数与非法输入的异常场景（数据驱动）"""

    def test_out_parameter(self):
        """out 参数：写入并返回 out，且结果正确"""
        self._run_cases(_out_cases(), self._check_out)

    def _check_out(self, case):
        A, B, left = case['A'], case['B'], case['left']
        X_ref = adnn.linalg.solve(tensor(A), tensor(B), left=left)
        out = tensor(np.zeros(X_ref.shape))
        X = adnn.linalg.solve(tensor(A), tensor(B), left=left, out=out)
        self.assertIs(X, out)
        self.assertFalse(X.requires_grad)
        lhs = (_lhs_left(A, _np(out), case['vec']) if left
               else _lhs_right(A, _np(out), case['kind']))
        self.assertLess(_rel(lhs, B), 1e-5)

    def test_right_row_vector_extension(self):
        """left=False 的 1D 行向量扩展：应支持梯度跟踪"""
        A = np.array([[2.0, 1.0], [1.0, 3.0]])
        b = np.array([1.0, 3.0])
        A_rm = tensor(A, requires_grad=True)
        b_rm = tensor(b, requires_grad=True)
        X = adnn.linalg.solve(A_rm, b_rm, left=False)
        self.assertTrue(X.requires_grad)
        X.sum().backward()
        self.assertIsNotNone(A_rm.grad)
        self.assertIsNotNone(b_rm.grad)

    def test_invalid_inputs(self):
        """非法输入：奇异/形状不匹配/非方阵/dtype 不一致"""
        self._run_cases(
            [dict(name=n, A=A, B=B, exc=e) for n, A, B, e in _INVALID_CASES],
            self._check_invalid)

    def _check_invalid(self, case):
        with self.assertRaises(case['exc']):
            adnn.linalg.solve(tensor(case['A']), tensor(case['B']))


if __name__ == '__main__':
    IS_RUNNING_AS_SCRIPT = True
    clear_screen()
    print(f"{Colors.HEADER}{Colors.BOLD}===== 开始运行线性代数求解函数测试 ====={Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}{Colors.ENDC}")
    print(f"{Colors.OKBLUE}PyTorch 可用: {TORCH_AVAILABLE}{Colors.ENDC}")
    print()
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    stats.print_summary()
    sys.exit(0 if result.wasSuccessful() else 1)
