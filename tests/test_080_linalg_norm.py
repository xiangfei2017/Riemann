import unittest
import numpy as np
import torch
import sys, os
import time

# 添加项目根目录到sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from riemann.linalg import norm
from riemann.core import tensor
import riemann as rm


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


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


class StatisticsCollector:
    """脚本模式下按测试函数汇总用例结果"""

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
        self.function_stats.setdefault(function_name, {"total": 0, "passed": 0, "time": 0.0})

    def add_result(self, case_name, passed, details=None):
        self.total_cases += 1
        self.passed_cases += int(bool(passed))
        if self.current_function:
            stat = self.function_stats[self.current_function]
            stat["total"] += 1
            stat["passed"] += int(bool(passed))
            self.current_test_details.append({
                "name": case_name,
                "status": "通过" if passed else "失败",
                "color": Colors.OKGREEN if passed else Colors.FAIL,
                "details": details,
            })

    def end_function(self):
        if self.current_function:
            elapsed = time.time() - self.current_function_start_time
            self.function_stats[self.current_function]["time"] += elapsed
            self.total_time += elapsed

    def print_summary(self):
        print("\n" + "=" * 73)
        print(f"{Colors.BOLD}测试统计摘要{Colors.ENDC}")
        print("=" * 73)
        print(f"总测试用例数: {self.total_cases}")
        print(f"通过测试用例数: {Colors.OKGREEN if self.passed_cases == self.total_cases else Colors.FAIL}{self.passed_cases}{Colors.ENDC}")
        print(f"测试通过率: {Colors.OKGREEN if self.passed_cases == self.total_cases else Colors.FAIL}{self.passed_cases / self.total_cases * 100:.2f}%{Colors.ENDC}")
        print(f"总耗时: {self.total_time:.4f} 秒")
        print("\n各用例测试详情:")
        print("-" * 73)
        print(f"{'用例名':<30}{'通过/总数':<15}{'通过率':<10}{'耗时(秒)':<10}")
        print("-" * 73)
        for func_name, stat in self.function_stats.items():
            pass_rate = stat["passed"] / stat["total"] * 100 if stat["total"] > 0 else 0
            status_color = Colors.OKGREEN if pass_rate == 100 else Colors.FAIL
            print(f"{func_name:<33}{str(stat['passed']) + '/' + str(stat['total']):<19}{status_color}{pass_rate:<13.2f}{Colors.ENDC}{stat['time']:.4f}")
        print("=" * 73)

    def has_failures(self):
        return self.passed_cases < self.total_cases

    def get_failed_functions(self):
        return [name for name, stat in self.function_stats.items() if stat['passed'] < stat['total']]


stats = StatisticsCollector()
IS_RUNNING_AS_SCRIPT = False

# 用例参数表：向量范数阶数 / 矩阵范数阶数
VEC_ORDS = [None, 0, 1, -1, 2, -2, 3, np.inf, -np.inf]
MAT_ORDS = [None, 'fro', 'nuc', 1, -1, 2, -2, np.inf, -np.inf]


def _case(label, ord_, dim, keepdim):
    return f"{label} ord={ord_} dim={dim} keep={keepdim}"


class TestLinalgNorm(unittest.TestCase):
    def setUp(self):
        # 设置随机种子以确保结果可重复
        np.random.seed(42)
        torch.manual_seed(42)
        self.current_test_name = self._testMethodName
        if IS_RUNNING_AS_SCRIPT:
            stats.start_function(self.current_test_name)
            print(f"\n{Colors.HEADER}开始测试: {self.current_test_name}{Colors.ENDC}")
            print(f"测试描述: {self._testMethodDoc}")

    def tearDown(self):
        if IS_RUNNING_AS_SCRIPT:
            stats.end_function()
            print(f"{Colors.OKBLUE}测试完成: {self.current_test_name}{Colors.ENDC}")

    # ------------------------------------------------------------------
    # 数据驱动公共工具
    # ------------------------------------------------------------------
    def _report(self, case, ok, detail=None):
        if IS_RUNNING_AS_SCRIPT:
            mark = f"{Colors.OKGREEN}✓{Colors.ENDC}" if ok else f"{Colors.FAIL}✗{Colors.ENDC}"
            print(f"    {mark} {case}")
            stats.add_result(case, ok, None if ok else [detail])

    def _forward(self, data, ord_, dim, keepdim, label, rtol=1e-6, atol=1e-8):
        """运行单个前向用例并与 torch 对比，返回失败描述或 None"""
        case = _case(label, ord_, dim, keepdim)
        try:
            r = norm(tensor(data), ord=ord_, dim=dim, keepdim=keepdim)
            t = torch.linalg.norm(torch.tensor(data), ord=ord_, dim=dim, keepdim=keepdim)
            self.assertEqual(tuple(r.shape), tuple(t.shape), "shape mismatch")
            np.testing.assert_allclose(
                r.detach().cpu().numpy(), t.numpy(), rtol=rtol, atol=atol)
        except AssertionError as e:
            detail = f"{case}: {e}"
            self._report(case, False, detail)
            return detail
        self._report(case, True)
        return None

    def _sweep(self, data, ords, dim_keep, label, **kw):
        """按 (dim, keepdim) 与 ord 的组合批量运行前向用例"""
        fails = []
        for dim, keeps in dim_keep:
            for keepdim in keeps:
                for ord_ in ords:
                    fail = self._forward(data, ord_, dim, keepdim, label, **kw)
                    if fail:
                        fails.append(fail)
        return fails

    def _grad(self, data, ord_, dim, keepdim, label, rtol=1e-6, atol=1e-8):
        """运行单个梯度用例并与 torch 对比，返回失败描述或 None"""
        case = _case(label, ord_, dim, keepdim)
        try:
            riemann_tensor = tensor(data, requires_grad=True)
            riemann_result = norm(riemann_tensor, ord=ord_, dim=dim, keepdim=keepdim)
            if riemann_result.ndim:
                riemann_result = riemann_result.sum()
            riemann_result.backward()

            torch_tensor = torch.tensor(data, requires_grad=True)
            torch_result = torch.linalg.norm(torch_tensor, ord=ord_, dim=dim, keepdim=keepdim)
            if torch_result.ndim:
                torch_result = torch_result.sum()
            torch_result.backward()

            np.testing.assert_allclose(
                riemann_tensor.grad.detach().cpu().numpy(),
                torch_tensor.grad.numpy(), rtol=rtol, atol=atol)
        except AssertionError as e:
            detail = f"{case}: {e}"
            self._report(case, False, detail)
            return detail
        self._report(case, True)
        return None

    def _assert_fails(self, fails, message):
        fails = [f for f in fails if f]
        self.assertFalse(fails, message + "\n" + "\n".join(fails))

    # ------------------------------------------------------------------
    # 前向：向量
    # ------------------------------------------------------------------
    def test_vector_norm(self):
        """向量范数：1D 全 ord，以及 3D 单轴 dim/keepdim"""
        dtype = rm.get_default_dtype()
        rng = np.random.default_rng(0)
        fails = []
        fails += self._sweep(
            rng.normal(size=5).astype(dtype), VEC_ORDS,
            [(None, [False, True]), ([0], [False]), ((0,), [False, True])], "vec1d")
        fails += self._sweep(
            rng.normal(size=(2, 3, 4)).astype(dtype), VEC_ORDS,
            [(0, [False, True]), (1, [False, True]),
             (2, [False, True]), (-1, [False, True]),
             ([-1], [False]), ((-1,), [False, True])], "vec3d")
        self._assert_fails(fails, "向量范数测试失败")

    # ------------------------------------------------------------------
    # 前向：矩阵
    # ------------------------------------------------------------------
    def test_matrix_norm(self):
        """矩阵范数：2D/4D、dim 顺序、keepdim 与全局 Frobenius"""
        dtype = rm.get_default_dtype()
        rng = np.random.default_rng(1)
        fails = []
        data2d = rng.normal(size=(3, 4)).astype(dtype)
        fails += self._sweep(
            data2d, MAT_ORDS,
            [(None, [False, True]), ((0, 1), [False, True]),
             ((1, 0), [False, True]), ([1, 0], [False])], "mat2d")
        data4d = rng.normal(size=(2, 3, 4, 5)).astype(dtype)
        fails += self._sweep(
            data4d, MAT_ORDS,
            [((0, 1), [False, True]), ((1, 0), [False, True]),
             ((2, 3), [False, True]), ((1, 2), [False, True]),
             ([2, 3], [False])], "mat4d")
        # dim=None 时是对全部元素求 Frobenius 范数
        fails += self._sweep(data4d, [None], [(None, [False, True])], "mat4d_global")

        # 2D 且 keepdim=False 时必须返回标量（历史上与 backward 相关）
        for dim in (None, (0, 1)):
            self.assertEqual(norm(tensor(data2d), ord=2, dim=dim).ndim, 0,
                             f"2D 谱范数应返回标量，dim={dim}")
        self._assert_fails(fails, "矩阵范数测试失败")

    def test_norm_batch_negdim(self):
        """批量矩阵范数：dim=(-2,-1) 与单元素批量维"""
        dtype = rm.get_default_dtype()
        rng = np.random.default_rng(2)
        fails = []
        fails += self._sweep(rng.normal(size=(2, 3, 4)).astype(dtype), MAT_ORDS,
                             [((-2, -1), [False, True])], "batch")
        fails += self._sweep(rng.normal(size=(1, 3, 4)).astype(dtype), MAT_ORDS,
                             [((-2, -1), [False, True])], "batch1")
        self._assert_fails(fails, "批量矩阵范数负 dim 测试失败")

    def test_norm_nuc_dims(self):
        """核范数：批量与任意 dim 对（含复数）"""
        dtype = rm.get_default_dtype()
        rng = np.random.default_rng(3)
        fails = self._sweep(
            rng.normal(size=(2, 3, 4)).astype(dtype), ['nuc'],
            [((0, 2), [False, True]), ((2, 0), [False, True]),
             ((1, 2), [False, True])], "nuc")
        complex_mat = (rng.normal(size=(2, 3, 3)).astype(dtype)
                       + 1j * rng.normal(size=(2, 3, 3)).astype(dtype))
        fails += self._sweep(complex_mat, ['nuc'], [((-2, -1), [False])], "nuc_complex")
        self._assert_fails(fails, "核范数批量/多轴测试失败")

    # ------------------------------------------------------------------
    # 前向：特殊值
    # ------------------------------------------------------------------
    def test_special_values(self):
        """特殊值：全零向量/矩阵与单位矩阵"""
        dtype = rm.get_default_dtype()
        fails = []
        fails += self._sweep(
            np.zeros(5, dtype=dtype), VEC_ORDS,
            [(None, [False]), (0, [False, True])], "zero_vec")
        fails += self._sweep(
            np.zeros((3, 4), dtype=dtype), MAT_ORDS,
            [(None, [False]), ((0, 1), [False, True])], "zero_mat")
        fails += self._sweep(
            np.eye(3, dtype=dtype), MAT_ORDS,
            [(None, [False]), ((0, 1), [False, True])], "eye")
        self._assert_fails(fails, "特殊值范数测试失败")

    # ------------------------------------------------------------------
    # 前向：多轴通用 p-范数（torch 不支持非整数 p，用 NumPy 参考）
    # ------------------------------------------------------------------
    def test_multi_axis_p_norm(self):
        """多轴通用 p-范数（非整数 p）"""
        dtype = rm.get_default_dtype()
        rng = np.random.default_rng(4)
        data = rng.normal(size=(2, 3, 4, 5)).astype(dtype)
        data_abs = np.abs(data)
        cases = [
            ((0, 1), 1.5, data),
            ((2, 3), 2.5, data),
            ((0, 1), 0.5, data_abs),  # p<1 需非负输入
            ((2, 3), 0.5, data_abs),
        ]
        fails = []
        for dim, p, x in cases:
            for keepdim in (False, True):
                case = _case("multi_p", p, dim, keepdim)
                try:
                    r = norm(tensor(x), ord=p, dim=dim, keepdim=keepdim)
                    ref = np.abs(x) ** p
                    for d in sorted(dim, reverse=True):
                        ref = ref.sum(axis=d, keepdims=keepdim)
                    np.testing.assert_allclose(
                        r.detach().cpu().numpy(), ref ** (1 / p),
                        rtol=1e-5, atol=1e-7)
                except AssertionError as e:
                    detail = f"{case}: {e}"
                    self._report(case, False, detail)
                    fails.append(detail)
                    continue
                self._report(case, True)
        self._assert_fails(fails, "多轴通用 p-范数测试失败")

    # ------------------------------------------------------------------
    # 复数
    # ------------------------------------------------------------------
    def test_complex_norm(self):
        """复数张量：前向全 ord 与典型梯度"""
        dtype = rm.get_default_dtype()
        rng = np.random.default_rng(5)
        cvec = rng.normal(size=5).astype(dtype) + 1j * rng.normal(size=5).astype(dtype)
        cmat = (rng.normal(size=(3, 4)).astype(dtype)
                + 1j * rng.normal(size=(3, 4)).astype(dtype))
        fails = []
        fails += self._sweep(cvec, VEC_ORDS,
                             [(None, [False]), (0, [False, True])], "cvec")
        fails += self._sweep(cmat, MAT_ORDS,
                             [(None, [False]), ((0, 1), [False, True])], "cmat")
        self._assert_fails(fails, "复数范数前向测试失败")

        fails = [
            self._grad(cvec, 2, None, False, "cvec"),
            self._grad(cmat, 'fro', None, False, "cmat"),
            self._grad(cmat, 2, 0, False, "cmat_dim0"),
        ]
        self._assert_fails(fails, "复数范数梯度测试失败")

    # ------------------------------------------------------------------
    # 梯度
    # ------------------------------------------------------------------
    def test_norm_grad(self):
        """梯度：向量、2D 矩阵、批量矩阵与多轴矩阵范数"""
        dtype = rm.get_default_dtype()
        rng = np.random.default_rng(6)
        fails = []
        vec = rng.normal(size=5).astype(dtype)
        for ord_ in (1, 2, 3, np.inf):
            fails.append(self._grad(vec, ord_, None, False, "vec"))
        # dim=None + keepdim=True 的梯度路径
        fails.append(self._grad(vec, 2, None, True, "vec_keep"))

        mat = rng.normal(size=(3, 4)).astype(dtype)
        for ord_ in ('fro', 1, -1, 2, -2, np.inf, -np.inf, 'nuc'):
            tol = dict(rtol=1e-5, atol=1e-7) if ord_ in (2, -2, 'nuc') else {}
            fails.append(self._grad(mat, ord_, None, False, "mat", **tol))

        batch = rng.normal(size=(2, 3, 4)).astype(dtype)
        for ord_ in ('fro', 2, 1):
            fails.append(self._grad(batch, ord_, (-2, -1), False, "batch",
                                    rtol=1e-4, atol=1e-6))

        multi = rng.normal(size=(2, 3, 4, 5)).astype(dtype)
        for ord_ in ('fro', 2):
            fails.append(self._grad(multi, ord_, (1, 2), False, "multi",
                                    rtol=1e-4, atol=1e-6))
        self._assert_fails(fails, "范数梯度测试失败")

    # ------------------------------------------------------------------
    # dtype / out
    # ------------------------------------------------------------------
    def test_norm_dtype(self):
        """dtype 参数：输出数值与类型跟随指定精度"""
        rng = np.random.default_rng(7)
        data = rng.normal(size=5)
        fails = []
        for np_dtype, torch_dtype in ((np.float64, torch.float64),
                                      (np.float32, torch.float32)):
            case = f"dtype={np_dtype.__name__}"
            try:
                riemann_result = norm(
                    tensor(data.astype(np_dtype), requires_grad=True),
                    ord=2, dtype=np_dtype)
                torch_result = torch.linalg.norm(
                    torch.tensor(data, dtype=torch_dtype), ord=2)
                np.testing.assert_allclose(
                    riemann_result.detach().cpu().numpy(),
                    torch_result.numpy(), rtol=1e-6, atol=1e-8)
                self.assertEqual(riemann_result.dtype, np_dtype)
            except AssertionError as e:
                detail = f"{case}: {e}"
                self._report(case, False, detail)
                fails.append(detail)
                continue
            self._report(case, True)
        self._assert_fails(fails, "dtype 参数测试失败")

    def test_norm_out(self):
        """out 参数：写入指定张量并返回同一对象"""
        dtype = rm.get_default_dtype()
        rng = np.random.default_rng(8)
        data = rng.normal(size=5).astype(dtype)
        riemann_out = tensor(np.zeros((), dtype=dtype))
        torch_out = torch.zeros((), dtype=torch.tensor(data).dtype)
        try:
            riemann_result = norm(tensor(data), ord=2, out=riemann_out)
            torch_result = torch.linalg.norm(torch.tensor(data), ord=2, out=torch_out)
            np.testing.assert_allclose(
                riemann_result.detach().cpu().numpy(),
                torch_result.numpy(), rtol=1e-6, atol=1e-8)
            self.assertIs(riemann_result, riemann_out)
        except AssertionError as e:
            self._report("out", False, str(e))
            raise
        self._report("out", True)

    # ------------------------------------------------------------------
    # 异常
    # ------------------------------------------------------------------
    def _test_error_case(self, test_func, expected_exception, case_name, description):
        try:
            with self.assertRaises(expected_exception):
                test_func()
        except AssertionError as e:
            self._report(case_name, False, str(e))
            raise
        self._report(case_name, True, description)

    def test_error_handling(self):
        """异常处理：非法输入、ord、dim 与 dtype"""
        cases = [
            (lambda: norm([1, 2, 3]), TypeError,
             "error_non_tn", "非 TN 类型输入"),
            (lambda: norm(tensor([1, 2, 3])), RuntimeError,
             "error_int_dtype", "整数 dtype 输入"),
            (lambda: norm(tensor([1., 2., 3.]), ord=-3), ValueError,
             "error_invalid_ord", "不支持的 ord"),
            (lambda: norm(tensor([1., 2., 3.]), dim=(0, 1)), ValueError,
             "error_invalid_dim", "向量上的二维 dim"),
            (lambda: norm(tensor([1., 2., 3.]), ord='fro'), ValueError,
             "error_fro_for_vector", "向量使用 Frobenius 范数"),
            (lambda: norm(tensor([[1., 2.], [3., 4.]]), ord=0), ValueError,
             "error_l0_for_matrix", "矩阵使用 L0 范数"),
            (lambda: norm(tensor(np.random.randn(2, 3, 4)), ord=2), ValueError,
             "error_high_dim_ord", "dim=None 且 ord!=None 的高维输入"),
            (lambda: norm(tensor([1., 2., 3.]), dim=()), RuntimeError,
             "error_empty_dim", "空 tuple dim"),
            (lambda: norm(tensor([1., 2., 3.]), dim=[]), RuntimeError,
             "error_empty_dim_list", "空 list dim"),
            (lambda: norm(tensor([[1., 2.], [3., 4.]]), dim=[0, 1, 2]), RuntimeError,
             "error_long_dim_list", "长度大于 2 的 list dim"),
        ]
        for fn, exc, name, desc in cases:
            self._test_error_case(fn, exc, name, desc)


if __name__ == '__main__':
    # 设置为独立脚本运行模式
    IS_RUNNING_AS_SCRIPT = True

    clear_screen()
    print(f"{Colors.HEADER}{Colors.BOLD}===== 开始运行矩阵范数测试 ====={Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}{Colors.ENDC}")
    print(f"{Colors.OKBLUE}测试框架: Riemann vs PyTorch{Colors.ENDC}\n")

    test_suite = unittest.TestLoader().loadTestsFromTestCase(TestLinalgNorm)
    runner = unittest.TextTestRunner(verbosity=0)
    result = runner.run(test_suite)

    stats.print_summary()

    if stats.has_failures():
        print(f"\n{Colors.FAIL}失败的测试函数: {', '.join(stats.get_failed_functions())}{Colors.ENDC}")

    sys.exit(0 if result.wasSuccessful() else 1)
