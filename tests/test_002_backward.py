"""
tests/test_002_backward.py
==========================
adnn 反向传播接口测试：autograd.backward 与 TN.backward（含快捷路径）。

用例组（每个 test_xxx 方法 = 一个用例组）:
    single_output  单输出基础场景（隐式/显式种子、叶子、累加、多路径、retain_grad）
    multi_output   多输出（多根）场景（重复根、根间依赖、共享叶子、逐根余切）
    multi_input    多输入场景（多叶子、inputs 过滤、中间节点累加）
    create_graph   create_graph 对梯度计算图的影响（retain_graph 仅为兼容保留，
                   可忽略：adnn 始终支持重复反向）
    shortcut       TN.backward 快捷路径（标量单根 + 省略 gradient/inputs），
                   以及各类回退到通用路径的情形

风格与 test_008_autograd.py 一致：
    - 数据驱动：每个用例组由模块级用例表描述（name / action / expect_error）
    - 独立脚本运行 → 逐用例打印 + 按用例组汇总统计表
    - pytest 运行 → 仅断言，无噪声

快捷路径验证方式：用 unittest.mock 包裹 tensordef._backward，统计通用实现的
调用次数。命中快捷路径时次数为 0，回退到通用路径时为 1。
"""

import unittest
from unittest import mock
import numpy as np
import time
import sys
import os


try:
    import adnn
    from adnn import tensor
    from adnn.autograd.grad import backward as adnn_backward, grad as adnn_grad
    from adnn.core import tensordef as _tensordef
except ImportError as e:
    print(f"无法导入 adnn 模块: {e}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Colors / StatisticsCollector / IS_RUNNING_AS_SCRIPT（与 test_008 一致）
# ---------------------------------------------------------------------------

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

    def add_result(self, case_name, passed):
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

    @staticmethod
    def _display_width(text):
        w = 0
        for c in text:
            if '\u4e00' <= c <= '\u9fff':
                w += 2
            else:
                w += 1
        return w

    def print_summary(self):
        headers = ['用例组', '通过/总数', '通过率', '耗时(秒)']
        hw = [self._display_width(h) for h in headers]

        max_name_w = hw[0]
        for fn in self.function_stats.keys():
            max_name_w = max(max_name_w, self._display_width(fn))

        cw = [
            max(max_name_w, hw[0]) + 2,
            hw[1] + 4,
            hw[2] + 4,
            hw[3] + 4,
        ]
        tw = sum(cw)

        print("\n" + "=" * tw)
        print(f"{Colors.BOLD}测试统计摘要{Colors.ENDC}")
        print("=" * tw)
        print(f"总测试用例数: {self.total_cases}")
        c_ok = Colors.OKGREEN if self.passed_cases == self.total_cases else Colors.FAIL
        print(f"通过测试用例数: {c_ok}{self.passed_cases}{Colors.ENDC}")
        rate = self.passed_cases / self.total_cases * 100 if self.total_cases else 0
        print(f"测试通过率: {c_ok}{rate:.2f}%{Colors.ENDC}")
        print(f"总耗时: {self.total_time:.4f} 秒")
        print("\n各用例组测试详情:")
        print("-" * tw)

        hl = ""
        for i, h in enumerate(headers):
            hl += h + " " * (cw[i] - hw[i])
        print(hl)
        print("-" * tw)

        for fn, st in self.function_stats.items():
            pr = st["passed"] / st["total"] * 100 if st["total"] else 0
            sc = Colors.OKGREEN if pr == 100 else Colors.FAIL

            fn_w = self._display_width(fn)
            fn_pad = cw[0] - fn_w
            pt = f"{st['passed']}/{st['total']}"
            pt_w = self._display_width(pt)
            pt_pad = cw[1] - pt_w
            pr_s = f"{pr:.2f}"
            pr_w = self._display_width(pr_s)
            pr_pad = cw[2] - pr_w
            ti = f"{st['time']:.4f}"
            ti_w = self._display_width(ti)
            ti_pad = cw[3] - ti_w

            print(
                f"{fn}{' ' * fn_pad}"
                f"{pt}{' ' * pt_pad}"
                f"{sc}{pr_s}{' ' * pr_pad}{Colors.ENDC}"
                f"{ti}{' ' * ti_pad}"
            )

        print("=" * tw)


stats = StatisticsCollector()
IS_RUNNING_AS_SCRIPT = False


# ---------------------------------------------------------------------------
# 通用辅助（张量构造 / 结果比较 / 用例执行）
# ---------------------------------------------------------------------------

def _t(value, requires_grad=True):
    """由 list / float / ndarray 构造 float64 的 TN 张量。"""
    return tensor(np.asarray(value, dtype=np.float64), requires_grad=requires_grad)


def _seed(value):
    """构造不参与求导的余切（gradient / grad_tensors 的单个元素）。"""
    return _t(value, requires_grad=False)


def _np(value):
    """TN / ndarray / 标量 → numpy 数组。"""
    return np.asarray(value._array if hasattr(value, '_array') else value)


def _assert_tree(actual, expected, name):
    """递归比较嵌套结果（tuple / None / 张量）与期望值的结构与数值。"""
    if expected is None:
        assert actual is None, f"{name}: 期望 None，实际 {type(actual).__name__}"
        return
    if isinstance(expected, tuple):
        assert isinstance(actual, (tuple, list)), \
            f"{name}: 期望 tuple，实际 {type(actual).__name__}"
        assert len(actual) == len(expected), \
            f"{name}: 长度 {len(actual)} != {len(expected)}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            _assert_tree(a, e, f"{name}[{i}]")
        return
    a = _np(actual)
    e = np.asarray(expected, dtype=np.float64)
    assert a.shape == e.shape, f"{name}: 形状 {a.shape} != {e.shape}"
    np.testing.assert_allclose(a, e, atol=1e-8, rtol=1e-8, err_msg=name)


def _has_graph(value):
    """梯度是否保留计算图：requires_grad 且登记了梯度规则。"""
    return value.requires_grad and value._grad_rule is not None


def _count_generic_backward(fn):
    """执行 fn，返回 TN.backward 内部调用通用实现 tensordef._backward 的次数。

    快捷路径（标量单根、隐式种子、不限制 inputs）不会触碰 _backward，
    因此次数 0 即证明命中快捷路径；次数 1 表示回退到通用路径。
    """
    with mock.patch.object(_tensordef, '_backward',
                           wraps=_tensordef._backward) as patched:
        fn()
    return patched.call_count


def _assert_shortcut(fn, name):
    """断言 fn 命中了 TN.backward 的快捷路径（未调用通用 _backward）。"""
    calls = _count_generic_backward(fn)
    assert calls == 0, f"{name}: 期望命中快捷路径，实际回退通用路径 {calls} 次"


def _assert_generic(fn, name):
    """断言 fn 回退到了 TN.backward 的通用路径（调用 _backward 一次）。"""
    calls = _count_generic_backward(fn)
    assert calls == 1, f"{name}: 期望回退通用路径，实际调用 {calls} 次"


def _start_group(name):
    """开始一个用例组的统计；独立脚本模式下打印组标题。"""
    stats.start_function(name)
    if IS_RUNNING_AS_SCRIPT:
        print(f"\n{Colors.OKBLUE}{Colors.BOLD}【{name}】{Colors.ENDC}")


def _end_group():
    """结束当前用例组统计。"""
    stats.end_function()


def _run_case(case_name, fn, expect_error=False, match=None):
    """执行单个子用例并记录统计；独立脚本模式下打印状态。"""
    t0 = time.time()
    err = None
    try:
        fn()
        passed = not expect_error
        if expect_error:
            err = f"未抛出预期异常（期望包含 '{match}'）"
    except Exception as e:
        if expect_error and (match is None or match in str(e)):
            passed = True
        else:
            passed = False
            err = f"{type(e).__name__}: {e}"

    stats.add_result(case_name, passed)

    if IS_RUNNING_AS_SCRIPT:
        used = time.time() - t0
        if passed:
            print(f"  {Colors.OKGREEN}通过{Colors.ENDC}  {case_name}  ({used:.4f}s)")
        else:
            print(f"  {Colors.FAIL}失败{Colors.ENDC}  {case_name}  ({used:.4f}s)  — {err}")

    if not passed:
        raise AssertionError(f"子用例 '{case_name}' 失败: {err}")


# ---------------------------------------------------------------------------
# 用例组：single_output（单输出基础场景）
# ---------------------------------------------------------------------------

def _bw_scalar_implicit():
    """标量根省略 gradient，隐式使用 1.0。"""
    x = _t(2.0)
    (x ** 2).backward()
    _assert_tree(x.grad, 4.0, 'single_output.scalar_implicit')


def _bw_tensor_explicit():
    """非标量根必须显式提供同形状余切。"""
    x = _t([1.0, 2.0, 3.0])
    (x ** 2).backward(gradient=_seed([1.0, 1.0, 1.0]))
    _assert_tree(x.grad, [2.0, 4.0, 6.0], 'single_output.tensor_explicit')


def _bw_positional_seed():
    """autograd.backward 的位置参数形式：backward(tensor, grad_tensors)。"""
    x = _t([1.0, 2.0])
    adnn_backward(x ** 2, _seed([1.0, 1.0]))
    _assert_tree(x.grad, [2.0, 4.0], 'single_output.positional_seed')


def _bw_weighted_seed():
    """标量根也可以给非 1.0 的余切，梯度按余切线性缩放。"""
    x = _t([1.0, 2.0])
    (x ** 2).sum().backward(gradient=_seed(2.0))
    _assert_tree(x.grad, [4.0, 8.0], 'single_output.weighted_seed')


def _bw_leaf_scalar():
    """根自身就是叶子：梯度为隐式种子 1.0。"""
    x = _t(3.0)
    x.backward()
    _assert_tree(x.grad, 1.0, 'single_output.leaf_scalar')


def _bw_retain_grad_intermediate():
    """retains_grad 的中间节点同样保存 .grad。"""
    x = _t([1.0, 2.0])
    y = x ** 2
    y.retain_grad()
    y.sum().backward()
    _assert_tree(x.grad, [2.0, 4.0], 'single_output.retain_grad.x')
    _assert_tree(y.grad, [1.0, 1.0], 'single_output.retain_grad.y')


def _bw_accumulate_two_calls():
    """两次独立调用反向传播，.grad 累加。"""
    x = _t([1.0, 2.0])
    (x ** 2).sum().backward()
    (3 * x).sum().backward()
    _assert_tree(x.grad, [5.0, 7.0], 'single_output.accumulate')


def _bw_two_paths():
    """同一次反向传播内两条路径汇合到同一叶子，梯度相加。"""
    x = _t([1.0, 2.0])
    ((x ** 2).sum() + (3 * x).sum()).backward()
    _assert_tree(x.grad, [5.0, 7.0], 'single_output.two_paths')


def _bw_nonlinear():
    """非线性算子参与（sin）验证反向规则。"""
    x = _t([0.5, 1.0])
    adnn.sin(x).sum().backward()
    _assert_tree(x.grad, np.cos([0.5, 1.0]), 'single_output.nonlinear')


def _err_implicit_non_scalar():
    """非标量根省略余切应报错。"""
    x = _t([1.0, 2.0])
    (x ** 2).backward()


def _err_grad_shape():
    """显式余切形状与根不一致应报错。"""
    x = _t([1.0, 2.0])
    (x ** 2).backward(gradient=_seed([1.0]))


def _err_grad_type():
    """余切既不是 TN 也不是 None 时应报错。"""
    x = _t([1.0, 2.0])
    adnn_backward(x ** 2, grad_tensors=[np.ones(2)])


def _err_root_no_grad():
    """根不要求梯度应报错。"""
    adnn_backward(_t([1.0, 2.0], requires_grad=False) ** 2)


def _err_empty_roots():
    """空根序列应报错。"""
    adnn_backward([])


def _err_non_tensor_root():
    """根不是 TN 应报错。"""
    adnn_backward(2.0)


SINGLE_OUTPUT_CASES = [
    dict(name='scalar_implicit', action=_bw_scalar_implicit),
    dict(name='tensor_explicit', action=_bw_tensor_explicit),
    dict(name='positional_seed', action=_bw_positional_seed),
    dict(name='weighted_seed', action=_bw_weighted_seed),
    dict(name='leaf_scalar', action=_bw_leaf_scalar),
    dict(name='retain_grad_intermediate', action=_bw_retain_grad_intermediate),
    dict(name='accumulate_two_calls', action=_bw_accumulate_two_calls),
    dict(name='two_paths', action=_bw_two_paths),
    dict(name='nonlinear', action=_bw_nonlinear),
    dict(name='err_implicit_non_scalar', action=_err_implicit_non_scalar,
         expect_error=True, match='implicitly created only for scalar outputs'),
    dict(name='err_grad_shape', action=_err_grad_shape,
         expect_error=True, match='expected shape'),
    dict(name='err_grad_type', action=_err_grad_type,
         expect_error=True, match='must be a TN or None'),
    dict(name='err_root_no_grad', action=_err_root_no_grad,
         expect_error=True, match='must be TN and require grad'),
    dict(name='err_empty_roots', action=_err_empty_roots,
         expect_error=True, match='at least one tensor'),
    dict(name='err_non_tensor_root', action=_err_non_tensor_root,
         expect_error=True, match='must be TN and require grad'),
]


# ---------------------------------------------------------------------------
# 用例组：multi_output（多输出 / 多根）
# ---------------------------------------------------------------------------

def _bw_two_roots():
    """两个标量根：梯度为两份贡献之和。"""
    x = _t([1.0, 2.0])
    adnn_backward([x.sum(), (x ** 2).sum()])
    _assert_tree(x.grad, [3.0, 5.0], 'multi_output.two_roots')


def _bw_tuple_roots():
    """tuple 形式的根序列与 list 等价。"""
    x = _t([1.0, 2.0])
    adnn_backward((x.sum(), (x ** 2).sum()))
    _assert_tree(x.grad, [3.0, 5.0], 'multi_output.tuple_roots')


def _bw_duplicate_root():
    """同一个根出现两次，余切合并为 2。"""
    x = _t([1.0, 2.0])
    y = x.sum()
    adnn_backward([y, y])
    _assert_tree(x.grad, [2.0, 2.0], 'multi_output.duplicate_root')


def _bw_dependent_roots():
    """根之间依赖（b = 3a）：a 需等 b 的梯度到达后再处理。"""
    x = _t([1.0, 2.0])
    a = (2 * x).sum()
    b = 3 * a
    adnn_backward([a, b])
    _assert_tree(x.grad, [8.0, 8.0], 'multi_output.dependent_roots')


def _bw_same_leaf_roots():
    """两个根各自连到同一叶子，梯度累加到该叶子。"""
    x = _t([1.0, 2.0])
    adnn_backward([(2 * x).sum(), (3 * x).sum()])
    _assert_tree(x.grad, [5.0, 5.0], 'multi_output.same_leaf_roots')


def _bw_weighted_roots():
    """逐个根给出不同余切，梯度按余切线性组合。"""
    x = _t([1.0, 2.0])
    adnn_backward([x.sum(), (x ** 2).sum()],
                  grad_tensors=[_seed(2.0), _seed(0.5)])
    _assert_tree(x.grad, [3.0, 4.0], 'multi_output.weighted_roots')


def _bw_none_mixed_scalar():
    """序列中的 None 只省略标量根的余切，非标量根显式给出余切。"""
    x = _t([1.0, 2.0])
    adnn_backward([x.sum(), x ** 2],
                  grad_tensors=[None, _seed([1.0, 1.0])])
    _assert_tree(x.grad, [3.0, 5.0], 'multi_output.none_mixed_scalar')


def _bw_none_all_scalar():
    """多个标量根的余切可以全部省略。"""
    x = _t([1.0, 2.0])
    adnn_backward([x.sum(), (2 * x).sum()], grad_tensors=[None, None])
    _assert_tree(x.grad, [3.0, 3.0], 'multi_output.none_all_scalar')


def _bw_non_scalar_roots():
    """多根且根均为非标量：逐根给出同形状余切。"""
    x = _t([1.0, 2.0])
    adnn_backward([x ** 2, x ** 3],
                  grad_tensors=[_seed([1.0, 1.0]), _seed([1.0, 1.0])])
    _assert_tree(x.grad, [5.0, 16.0], 'multi_output.non_scalar_roots')


def _err_none_non_scalar():
    """非标量根使用 None 余切应报错。"""
    x = _t([1.0, 2.0])
    adnn_backward([x.sum(), x ** 2], grad_tensors=[_seed(1.0), None])


def _err_seed_length():
    """grad_tensors 长度与根数量不一致应报错。"""
    x = _t([1.0, 2.0])
    adnn_backward([x.sum(), (x ** 2).sum()], grad_tensors=[_seed(1.0)])


def _err_single_seed_multi_roots():
    """多根时只传单个 TN 余切应报错。"""
    x = _t([1.0, 2.0])
    adnn_backward([x.sum(), (x ** 2).sum()], grad_tensors=_seed(1.0))


MULTI_OUTPUT_CASES = [
    dict(name='two_roots', action=_bw_two_roots),
    dict(name='tuple_roots', action=_bw_tuple_roots),
    dict(name='duplicate_root', action=_bw_duplicate_root),
    dict(name='dependent_roots', action=_bw_dependent_roots),
    dict(name='same_leaf_roots', action=_bw_same_leaf_roots),
    dict(name='weighted_roots', action=_bw_weighted_roots),
    dict(name='none_mixed_scalar', action=_bw_none_mixed_scalar),
    dict(name='none_all_scalar', action=_bw_none_all_scalar),
    dict(name='non_scalar_roots', action=_bw_non_scalar_roots),
    dict(name='err_none_non_scalar', action=_err_none_non_scalar,
         expect_error=True, match='implicitly created only for scalar outputs'),
    dict(name='err_seed_length', action=_err_seed_length,
         expect_error=True, match='must have length'),
    dict(name='err_single_seed_multi_roots', action=_err_single_seed_multi_roots,
         expect_error=True, match='must have length'),
]


# ---------------------------------------------------------------------------
# 用例组：multi_input（多输入 / inputs 过滤）
# ---------------------------------------------------------------------------

def _bw_two_leaves():
    """计算图含两个叶子，两者都接收梯度。"""
    x = _t([1.0, 2.0])
    y = _t([3.0, 4.0])
    (x * y).sum().backward()
    _assert_tree(x.grad, [3.0, 4.0], 'multi_input.two_leaves.x')
    _assert_tree(y.grad, [1.0, 2.0], 'multi_input.two_leaves.y')


def _bw_shared_leaf():
    """同一叶子在一次前向中出现两次，梯度累加为 2x。"""
    x = _t([1.0, 2.0])
    (x * x).sum().backward()
    _assert_tree(x.grad, [2.0, 4.0], 'multi_input.shared_leaf')


def _bw_three_leaves():
    """三个叶子（含标量叶子）同时接收梯度。"""
    x = _t([1.0, 2.0])
    y = _t([3.0, 4.0])
    w = _t(2.0)
    ((x * y).sum() + w ** 3).backward()
    _assert_tree(x.grad, [3.0, 4.0], 'multi_input.three_leaves.x')
    _assert_tree(y.grad, [1.0, 2.0], 'multi_input.three_leaves.y')
    _assert_tree(w.grad, 12.0, 'multi_input.three_leaves.w')


def _bw_inputs_single_tn():
    """inputs 传单个 TN：只向该张量累积 .grad。"""
    x = _t([1.0, 2.0])
    y = _t([3.0, 4.0])
    adnn_backward((x * y).sum(), inputs=x)
    _assert_tree(x.grad, [3.0, 4.0], 'multi_input.inputs_single_tn.x')
    assert y.grad is None, 'multi_input.inputs_single_tn: 未列入 inputs 的叶子不应有梯度'


def _bw_inputs_tuple():
    """inputs 传序列：列出的张量都累积 .grad。"""
    x = _t([1.0, 2.0])
    y = _t([3.0, 4.0])
    adnn_backward((x * y).sum(), inputs=(x, y))
    _assert_tree(x.grad, [3.0, 4.0], 'multi_input.inputs_tuple.x')
    _assert_tree(y.grad, [1.0, 2.0], 'multi_input.inputs_tuple.y')


def _bw_inputs_intermediate():
    """inputs 可以指定中间节点：梯度停在该节点，不再回传叶子。"""
    x = _t([1.0, 2.0])
    y = x ** 2
    adnn_backward(y.sum(), inputs=[y])
    _assert_tree(y.grad, [1.0, 1.0], 'multi_input.inputs_intermediate.y')
    assert x.grad is None, 'multi_input.inputs_intermediate: 叶子不应有梯度'


def _bw_disjoint_roots():
    """两个根分别连到不同叶子，各自独立累积。"""
    x = _t([1.0, 2.0])
    y = _t([3.0, 4.0])
    adnn_backward([x.sum(), y.sum()])
    _assert_tree(x.grad, [1.0, 1.0], 'multi_input.disjoint_roots.x')
    _assert_tree(y.grad, [1.0, 1.0], 'multi_input.disjoint_roots.y')


def _err_inputs_no_grad():
    """inputs 中含不要求梯度的张量应报错。"""
    x = _t([1.0, 2.0])
    adnn_backward((x ** 2).sum(),
                  inputs=[x, _t([1.0, 1.0], requires_grad=False)])


def _err_inputs_non_tensor():
    """inputs 中含非 TN 元素应报错。"""
    x = _t([1.0, 2.0])
    adnn_backward((x ** 2).sum(), inputs=[x, np.ones(2)])


MULTI_INPUT_CASES = [
    dict(name='two_leaves', action=_bw_two_leaves),
    dict(name='shared_leaf', action=_bw_shared_leaf),
    dict(name='three_leaves', action=_bw_three_leaves),
    dict(name='inputs_single_tn', action=_bw_inputs_single_tn),
    dict(name='inputs_tuple', action=_bw_inputs_tuple),
    dict(name='inputs_intermediate', action=_bw_inputs_intermediate),
    dict(name='disjoint_roots', action=_bw_disjoint_roots),
    dict(name='err_inputs_no_grad', action=_err_inputs_no_grad,
         expect_error=True, match='must be a tensor that requires grad'),
    dict(name='err_inputs_non_tensor', action=_err_inputs_non_tensor,
         expect_error=True, match='must contain only TN'),
]


# ---------------------------------------------------------------------------
# 用例组：create_graph（梯度计算图 / retain_graph 无意义）
# ---------------------------------------------------------------------------

def _bw_create_graph_false():
    """create_graph=False：梯度是普通叶子，不保留计算图。"""
    x = _t(2.0)
    y = x ** 3
    adnn_backward(y)
    g = x.grad
    _assert_tree(g, 12.0, 'create_graph.false.value')
    assert not g.requires_grad, 'create_graph.false: 梯度不应 requires_grad'
    assert g._grad_rule is None, 'create_graph.false: 梯度不应登记梯度规则'
    assert g.is_leaf, 'create_graph.false: 梯度应是叶子'


def _bw_create_graph_true():
    """create_graph=True：梯度保留计算图，可在其上继续求二阶导。"""
    x = _t(2.0)
    y = x ** 3
    adnn_backward(y, create_graph=True)
    g = x.grad
    _assert_tree(g, 12.0, 'create_graph.true.value')
    assert _has_graph(g), 'create_graph.true: 梯度应保留计算图'
    assert not g.is_leaf, 'create_graph.true: 梯度不应是叶子'
    _assert_tree(adnn_grad(g, x), (12.0,), 'create_graph.true.second_order')


def _bw_create_graph_multi_root():
    """多根 + create_graph：余切相加后整体仍保留计算图。"""
    x = _t([1.0, 2.0])
    adnn_backward([x.sum(), (x ** 2).sum()], create_graph=True)
    g = x.grad
    _assert_tree(g, [3.0, 5.0], 'create_graph.multi_root.value')
    assert _has_graph(g), 'create_graph.multi_root: 梯度应保留计算图'
    _assert_tree(adnn_grad(g.sum(), x), ([2.0, 2.0],),
                 'create_graph.multi_root.second_order')


def _bw_create_graph_tensor():
    """张量根 + create_graph：二阶导为 6x。"""
    x = _t([1.0, 2.0])
    (x ** 3).sum().backward(create_graph=True)
    g = x.grad
    _assert_tree(g, [3.0, 12.0], 'create_graph.tensor.value')
    assert _has_graph(g), 'create_graph.tensor: 梯度应保留计算图'
    _assert_tree(adnn_grad(g.sum(), x), ([6.0, 12.0],),
                 'create_graph.tensor.second_order')


def _bw_second_order_via_backward():
    """对一阶梯度再调用 backward()，得到二阶导。"""
    x = _t(2.0)
    (x ** 3).backward(create_graph=True)
    first = x.grad
    _assert_tree(first, 12.0, 'create_graph.second_order.first')
    x.grad = None
    first.backward()
    _assert_tree(x.grad, 12.0, 'create_graph.second_order.second')


def _bw_retain_graph_true():
    """retain_graph=True 仅作兼容：同一计算图可再次反向。"""
    x = _t(2.0)
    y = x ** 3
    y.backward(retain_graph=True)
    y.backward(retain_graph=True)
    _assert_tree(x.grad, 24.0, 'create_graph.retain_graph_true')


def _bw_retain_graph_false():
    """retain_graph=False 也不影响重复反向（adnn 始终支持）。"""
    x = _t(2.0)
    y = x ** 3
    y.backward(retain_graph=False)
    y.backward(retain_graph=False)
    _assert_tree(x.grad, 24.0, 'create_graph.retain_graph_false')


CREATE_GRAPH_CASES = [
    dict(name='false_no_graph', action=_bw_create_graph_false),
    dict(name='true_has_graph', action=_bw_create_graph_true),
    dict(name='true_multi_root', action=_bw_create_graph_multi_root),
    dict(name='true_tensor_root', action=_bw_create_graph_tensor),
    dict(name='second_order_via_backward', action=_bw_second_order_via_backward),
    dict(name='retain_graph_true', action=_bw_retain_graph_true),
    dict(name='retain_graph_false', action=_bw_retain_graph_false),
]


# ---------------------------------------------------------------------------
# 用例组：shortcut（TN.backward 快捷路径）
# 快捷路径条件：gradient is None、inputs is None、根 requires_grad、
#              根为实标量；其余情形回退到通用 _backward。
# ---------------------------------------------------------------------------

def _sc_scalar_default():
    """标量根 + 默认参数：命中快捷路径。"""
    x = _t(2.0)
    y = x ** 2
    _assert_shortcut(y.backward, 'shortcut.scalar_default')
    _assert_tree(x.grad, 4.0, 'shortcut.scalar_default')


def _sc_scalar_leaf():
    """根自身是标量叶子：命中快捷路径，梯度为 1.0。"""
    x = _t(3.0)
    _assert_shortcut(x.backward, 'shortcut.scalar_leaf')
    _assert_tree(x.grad, 1.0, 'shortcut.scalar_leaf')


def _sc_scalar_chain():
    """较长的标量计算图：命中快捷路径。"""
    x = _t(2.0)
    y = 4 * x ** 2
    _assert_shortcut(y.backward, 'shortcut.scalar_chain')
    _assert_tree(x.grad, 16.0, 'shortcut.scalar_chain')


def _sc_root_not_saved():
    """未 retain_grad 的中间根不保存 .grad（快捷路径语义与通用路径一致）。"""
    x = _t(2.0)
    y = x ** 2
    _assert_shortcut(y.backward, 'shortcut.root_not_saved')
    assert y.grad is None, 'shortcut.root_not_saved: 中间根不应保存梯度'
    _assert_tree(x.grad, 4.0, 'shortcut.root_not_saved')


def _sc_retain_grad_root():
    """根设置 retain_grad 后，快捷路径同样保存根的梯度。"""
    x = _t(2.0)
    y = x ** 2
    y.retain_grad()
    _assert_shortcut(y.backward, 'shortcut.retain_grad_root')
    _assert_tree(y.grad, 1.0, 'shortcut.retain_grad_root.self')
    _assert_tree(x.grad, 4.0, 'shortcut.retain_grad_root.x')


def _sc_create_graph():
    """快捷路径 + create_graph：梯度保留计算图，可求二阶导。"""
    x = _t(2.0)
    y = x ** 3
    _assert_shortcut(lambda: y.backward(create_graph=True),
                     'shortcut.create_graph')
    assert _has_graph(x.grad), 'shortcut.create_graph: 梯度应保留计算图'
    _assert_tree(adnn_grad(x.grad, x), (12.0,),
                 'shortcut.create_graph.second_order')


def _sc_retain_graph_param():
    """retain_graph 不影响路径选择：仍命中快捷路径。"""
    x = _t(2.0)
    y = x ** 2
    _assert_shortcut(lambda: y.backward(retain_graph=True),
                     'shortcut.retain_graph_param')
    _assert_tree(x.grad, 4.0, 'shortcut.retain_graph_param')


def _sc_gradient_root_backward():
    """对一阶梯度张量（标量）调用 backward：同样命中快捷路径。"""
    x = _t(2.0)
    (x ** 3).backward(create_graph=True)
    first = x.grad
    x.grad = None
    _assert_shortcut(first.backward, 'shortcut.gradient_root_backward')
    _assert_tree(x.grad, 12.0, 'shortcut.gradient_root_backward')


def _sc_fallback_gradient():
    """显式给出 gradient：回退通用路径。"""
    x = _t(2.0)
    y = x ** 2
    _assert_generic(lambda: y.backward(gradient=_seed(3.0)),
                    'shortcut.fallback_gradient')
    _assert_tree(x.grad, 12.0, 'shortcut.fallback_gradient')


def _sc_fallback_inputs():
    """指定 inputs：回退通用路径。"""
    x = _t(2.0)
    y = x ** 2
    _assert_generic(lambda: y.backward(inputs=[x]), 'shortcut.fallback_inputs')
    _assert_tree(x.grad, 4.0, 'shortcut.fallback_inputs')


def _sc_fallback_non_scalar():
    """非标量根：回退通用路径。"""
    x = _t([1.0, 2.0])
    y = x ** 2
    _assert_generic(lambda: y.backward(gradient=_seed([1.0, 1.0])),
                    'shortcut.fallback_non_scalar')
    _assert_tree(x.grad, [2.0, 4.0], 'shortcut.fallback_non_scalar')


def _sc_equivalent_to_generic():
    """快捷路径与通用路径（显式 1.0 余切）结果一致。"""
    x1 = _t(2.0)
    (x1 ** 3).backward()
    x2 = _t(2.0)
    (x2 ** 3).backward(gradient=_seed(1.0))
    _assert_tree(x1.grad, _np(x2.grad), 'shortcut.equivalent')
    _assert_tree(x1.grad, 12.0, 'shortcut.equivalent.value')


def _err_sc_no_requires_grad():
    """根不要求梯度：快捷路径条件不满足，回退通用路径并报错。"""
    x = _t(2.0, requires_grad=False)
    (x ** 2).backward()


def _err_sc_complex_scalar():
    """复数标量根：快捷路径显式排除，回退通用路径并报错。"""
    x = tensor(np.asarray(1.0 + 2.0j), requires_grad=True)
    (x ** 2).backward()


SHORTCUT_CASES = [
    dict(name='scalar_default', action=_sc_scalar_default),
    dict(name='scalar_leaf', action=_sc_scalar_leaf),
    dict(name='scalar_chain', action=_sc_scalar_chain),
    dict(name='root_not_saved', action=_sc_root_not_saved),
    dict(name='retain_grad_root', action=_sc_retain_grad_root),
    dict(name='create_graph', action=_sc_create_graph),
    dict(name='retain_graph_param', action=_sc_retain_graph_param),
    dict(name='gradient_root_backward', action=_sc_gradient_root_backward),
    dict(name='fallback_gradient', action=_sc_fallback_gradient),
    dict(name='fallback_inputs', action=_sc_fallback_inputs),
    dict(name='fallback_non_scalar', action=_sc_fallback_non_scalar),
    dict(name='equivalent_to_generic', action=_sc_equivalent_to_generic),
    dict(name='err_no_requires_grad', action=_err_sc_no_requires_grad,
         expect_error=True, match='must be TN and require grad'),
    dict(name='err_complex_scalar', action=_err_sc_complex_scalar,
         expect_error=True, match='real scalar outputs'),
]


# ---------------------------------------------------------------------------
# 用例执行器
# ---------------------------------------------------------------------------

def _run_cases(cases):
    """按用例表顺序执行，错误用例走 expect_error 校验。"""
    for case in cases:
        _run_case(case['name'], case['action'],
                  case.get('expect_error', False), case.get('match'))


# ---------------------------------------------------------------------------
# 测试类：每个 test_xxx 方法 = 一个用例组
# ---------------------------------------------------------------------------

class TestBackward(unittest.TestCase):

    # ---------------- 单输出 ----------------
    def test_single_output(self):
        _start_group('single_output')
        _run_cases(SINGLE_OUTPUT_CASES)
        _end_group()

    # ---------------- 多输出 ----------------
    def test_multi_output(self):
        _start_group('multi_output')
        _run_cases(MULTI_OUTPUT_CASES)
        _end_group()

    # ---------------- 多输入 ----------------
    def test_multi_input(self):
        _start_group('multi_input')
        _run_cases(MULTI_INPUT_CASES)
        _end_group()

    # ---------------- create_graph ----------------
    def test_create_graph(self):
        _start_group('create_graph')
        _run_cases(CREATE_GRAPH_CASES)
        _end_group()

    # ---------------- TN.backward 快捷路径 ----------------
    def test_shortcut(self):
        _start_group('shortcut')
        _run_cases(SHORTCUT_CASES)
        _end_group()


# ---------------------------------------------------------------------------
# 脚本入口
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    IS_RUNNING_AS_SCRIPT = True
    clear_screen()
    print(f"{Colors.HEADER}{Colors.BOLD}===== test_002_backward.py ====={Colors.ENDC}")
    print(f"{Colors.OKBLUE}时间: {time.strftime('%Y-%m-%d %H:%M:%S')}{Colors.ENDC}\n")

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestBackward))

    result = unittest.TextTestRunner(verbosity=0).run(suite)
    stats.print_summary()
    sys.exit(0 if result.wasSuccessful() else 1)
