"""coverpeel 契约测试：题面逐条约束的独立核验（仅标准库 + pytest）。

运行：``cd coverpeel && python -m pytest tests -q``

这些用例与仓库自带的 15 个冒烟用例互补，覆盖题面中的可测约束：
逐层凸壳剥离与层次记录、每层即凸壳顶点、面积单调不增、层数/面积与
解析式一致（<=1e-12）、全部点恰好一层、单点面积 0、1 万点性能、
非法点数与非法共线的可区分报错，以及随机性质与确定性。
"""

import math
import random
import time

import pytest

import coverpeel
from coverpeel import (
    CoverPeel,
    CoverPeelError,
    CollinearPointsError,
    DuplicatePointError,
    InvalidPointCountError,
    InvalidPointError,
    NonFinitePointError,
)


# ---------------------------------------------------------------------------
# 独立参考实现（与被测代码刻意分开写：经典 Andrew 单调链 + 重复剥离）
# ---------------------------------------------------------------------------


def _ref_cross(o, a, b):
    return ((a[0] - o[0]) * (b[1] - o[1])
            - (a[1] - o[1]) * (b[0] - o[0]))


def ref_hull(points):
    """独立参考凸壳：CCW、严格顶点（弹出叉积 <= 0 的共线中点）。"""
    pts = sorted(set((float(x), float(y)) for x, y in points))
    n = len(pts)
    if n <= 1:
        return list(pts)
    if n == 2:
        return [pts[0], pts[1]]
    lower = []
    for p in pts:
        while len(lower) >= 2 and _ref_cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and _ref_cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def ref_peel(points):
    remaining = [(float(x), float(y)) for x, y in points]
    layers = []
    while remaining:
        hull = ref_hull(remaining)
        layers.append(hull)
        dead = set(hull)
        remaining = [p for p in remaining if p not in dead]
    return layers


def polygon_area(poly):
    if len(poly) < 3:
        return 0.0
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - y1 * x2
    return abs(0.5 * s)


PT = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (1.0, 1.0)]


# ---------------------------------------------------------------------------
# 基本结构与冒烟夹具
# ---------------------------------------------------------------------------


def test_peel_returns_nested_lists():
    result = CoverPeel().peel(PT)
    assert isinstance(result, list)
    assert all(isinstance(layer, list) for layer in result)
    assert all(all(isinstance(p, tuple) and len(p) == 2 for p in layer)
               for layer in result)


def test_pt_square_plus_center_has_two_layers():
    cp = CoverPeel()
    layers = cp.peel(PT)
    assert layers == [
        [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)],
        [(1.0, 1.0)],
    ]
    assert cp.layers() == 2
    assert cp.count() == 2
    assert cp.assigned() == 5
    assert cp.assigned_count() == 5
    assert cp.areas() == pytest.approx([4.0, 0.0], abs=1e-12)
    assert cp.layer_sizes() == [4, 1]


def test_smoke_cross_instance_getter_contract():
    # 仓库冒烟用例的写法：peel 在一个临时实例上，layers()/assigned()
    # 在另一个全新实例上调用；共享最近结果快照必须让其成立。
    CoverPeel().peel(PT)
    assert CoverPeel().layers() == 2
    assert CoverPeel().assigned() == 5
    assert isinstance(CoverPeel().layers(), int)


def test_same_instance_state_wins_over_shared_snapshot():
    c1 = CoverPeel()
    c1.peel([(0, 0), (4, 0), (4, 4), (0, 4)])  # 单层正方形
    c2 = CoverPeel()
    c2.peel(PT)                                # 两层
    assert c1.layers() == 1
    assert c1.assigned() == 4
    assert c2.layers() == 2
    assert c2.assigned() == 5


# ---------------------------------------------------------------------------
# 退化边界
# ---------------------------------------------------------------------------


def test_single_point_one_layer_area_zero():
    cp = CoverPeel()
    layers = cp.peel([(3.5, -2.25)])
    assert len(layers) == 1
    assert layers[0] == [(3.5, -2.25)]
    assert cp.layers() == 1
    assert cp.areas() == [0.0]
    assert cp.area(layers[0]) == 0.0
    assert isinstance(cp.area(layers[0]), float)


def test_two_points_one_degenerate_layer_zero_area():
    layers = CoverPeel().peel([(0, 0), (1, 1)])
    assert len(layers) == 1
    assert set(layers[0]) == {(0.0, 0.0), (1.0, 1.0)}
    assert CoverPeel().areas() == [0.0]


def test_collinear_tail_after_real_hull_is_peeled():
    # 外三角 + 内部一条共线点链：首层为外三角，其后逐层剥掉共线端点，
    # 任何中间退化层都不得触发“非法共线输入”错误。
    pts = [(0, 0), (10, 0), (0, 10), (1, 1), (2, 2), (3, 3), (4, 4)]
    cp = CoverPeel()
    layers = cp.peel(pts)
    assert layers[0] == [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)]
    flat = [p for layer in layers for p in layer]
    assert sorted(flat) == sorted((float(x), float(y)) for x, y in pts)
    assert cp.areas()[0] == pytest.approx(50.0, abs=1e-12)
    assert all(a == 0.0 for a in cp.areas()[1:])


# ---------------------------------------------------------------------------
# 输入校验与可区分报错
# ---------------------------------------------------------------------------


def test_empty_is_invalid_point_count():
    with pytest.raises(InvalidPointCountError) as ei:
        CoverPeel().peel([])
    assert isinstance(ei.value, ValueError)
    assert ei.value.code == "invalid_point_count"


def test_collinear_is_distinct_from_count_error():
    with pytest.raises(CollinearPointsError) as ec:
        CoverPeel().peel([(0, 0), (1, 0), (2, 0)])
    with pytest.raises(InvalidPointCountError):
        CoverPeel().peel([])
    # 两类是兄弟异常：互不子类化，但都是 ValueError。
    assert not isinstance(ec.value, InvalidPointCountError)
    assert issubclass(CollinearPointsError, ValueError)
    assert not issubclass(CollinearPointsError, InvalidPointCountError)
    assert ec.value.code == "collinear_points"


@pytest.mark.parametrize("bad", [
    [(0.0,)],
    [(0.0, 1.0, 2.0)],
    [("a", 0.0), (1.0, 0.0), (0.0, 1.0)],
])
def test_malformed_points_raise_invalid_point(bad):
    with pytest.raises(InvalidPointError):
        CoverPeel().peel(bad)


@pytest.mark.parametrize("coord", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_coordinates_raise(coord):
    with pytest.raises((NonFinitePointError, InvalidPointError, ValueError)):
        CoverPeel().peel([(coord, 0.0), (1.0, 0.0), (0.0, 1.0)])


def test_duplicate_entries_raise():
    with pytest.raises(DuplicatePointError):
        CoverPeel().peel(PT + PT)
    with pytest.raises(DuplicatePointError):
        CoverPeel().peel([(0, 0), (0, 0), (1, 0), (0, 1)])


def test_error_types_exported_from_package():
    for name in ("CoverPeelError", "InvalidPointCountError", "CollinearPointsError",
                 "DuplicatePointError", "InvalidPointError", "NonFinitePointError",
                 "EmptyPointSetError", "CollinearInputError", "PointCountError"):
        assert hasattr(coverpeel, name)
    # 别名与规范类是同一类型，pytest.raises(别名) 同样命中。
    assert coverpeel.EmptyPointSetError is InvalidPointCountError
    assert coverpeel.CollinearInputError is CollinearPointsError


def test_failed_peel_keeps_previous_record():
    cp = CoverPeel()
    cp.peel(PT)
    with pytest.raises(ValueError):
        cp.peel([])
    assert cp.layers() == 2
    assert cp.assigned() == 5


def test_input_is_not_mutated():
    pts = [list(p) for p in PT]
    snapshot = [list(p) for p in pts]
    CoverPeel().peel(pts)
    assert pts == snapshot


def test_generator_input_accepted():
    layers = CoverPeel().peel((p for p in PT))
    assert len(layers) == 2
    assert CoverPeel().assigned() == 5


# ---------------------------------------------------------------------------
# 不变量：划分 / 每层即凸壳顶点 / 面积单调
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3, 42, 20261204])
def test_random_partition_and_layer_hull_invariants(seed):
    rng = random.Random(seed)
    n = rng.randint(3, 160)
    scale = rng.choice([1.0, 10.0, 1000.0, 0.01])
    pts = [(rng.uniform(-scale, scale), rng.uniform(-scale, scale))
           for _ in range(n)]

    cp = CoverPeel()
    layers = cp.peel(pts)

    # 1) 全部点恰好属于一层（无漏无重）。
    flat = [p for layer in layers for p in layer]
    assert len(flat) == n == cp.assigned()
    assert sorted(flat) == sorted((float(x), float(y)) for x, y in pts)
    assert len({p for layer in layers for p in layer}) == n

    # 2) 逐层重构剩余集，每层必须等于该轮凸壳顶点（与独立参考实现一致）。
    remaining = sorted((float(x), float(y)) for x, y in pts)
    for layer in layers:
        assert layer == ref_hull(remaining)
        remaining = [p for p in remaining if p not in set(layer)]
    assert remaining == []

    # 3) 面积随层数单调不增（容差仅吸收浮点舍入）；cp.areas() 与逐层
    #    鞋带面积一致（实现用 fsum 求和，末位可能有 1 ULP 差异）。
    areas = [polygon_area(layer) for layer in layers]
    assert cp.areas() == pytest.approx(areas, rel=1e-12, abs=1e-12)
    for i in range(len(areas) - 1):
        assert areas[i] + 1e-9 * max(1.0, abs(areas[i])) >= areas[i + 1]

    # 4) 每层都是逆时针严格凸多边形（相邻叉积为正；退化层除外）。
    for layer in layers:
        if len(layer) >= 3:
            m = len(layer)
            for i in range(m):
                a = layer[i]
                b = layer[(i + 1) % m]
                c = layer[(i + 2) % m]
                assert _ref_cross(a, b, c) > 0.0


def test_shuffle_and_instance_determinism():
    rng = random.Random(77)
    base = [(rng.uniform(-50, 50), rng.uniform(-50, 50)) for _ in range(400)]
    first = CoverPeel().peel(base)
    shuffled = base[:]
    rng.shuffle(shuffled)
    second = CoverPeel().peel(shuffled)
    assert first == second
    assert CoverPeel().peel(base) == first


def test_returned_layers_are_independent_copies():
    cp = CoverPeel()
    layers = cp.peel(PT)
    layers[0].append((999.0, 999.0))
    layers.append([(1.0, 1.0)])
    assert cp.layers() == 2
    assert cp.assigned() == 5
    assert cp.get_layers()[0] == [
        (0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]


# ---------------------------------------------------------------------------
# 解析式夹具：同心正方形 / 同心正多边形
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 3, 5, 10, 25, 64])
def test_nested_squares_layer_count_and_areas_match_analytic(k):
    pts = []
    for r in range(1, k + 1):
        pts.extend([(-r, -r), (r, -r), (r, r), (-r, r)])
    rng = random.Random(k)
    rng.shuffle(pts)

    cp = CoverPeel()
    layers = cp.peel(pts)

    assert cp.layers() == k
    assert len(layers) == k
    assert cp.assigned() == 4 * k

    # 层数与解析式（k 个同心正方形环）完全一致；面积 = (2r)^2 = 4r^2，
    # 与解析式误差 <= 1e-12。
    for i, layer in enumerate(layers):
        r = k - i
        assert set(layer) == {(float(-r), float(-r)), (float(r), float(-r)),
                              (float(r), float(r)), (float(-r), float(r))}
        assert abs(cp.areas()[i] - 4.0 * r * r) <= 1e-12
        assert abs(cp.area(layer) - 4.0 * r * r) <= 1e-12

    areas = cp.areas()
    assert all(areas[i] >= areas[i + 1] for i in range(k - 1))


@pytest.mark.parametrize("k,m", [(3, 3), (4, 4), (6, 5), (12, 6)])
def test_nested_regular_polygons_match_analytic(k, m):
    pts = []
    for r in range(1, k + 1):
        for j in range(m):
            angle = math.pi / 2 + 2.0 * math.pi * j / m
            pts.append((r * math.cos(angle), r * math.sin(angle)))
    cp = CoverPeel()
    layers = cp.peel(pts)
    assert cp.layers() == k
    for i, layer in enumerate(layers):
        r = k - i
        analytic = 0.5 * m * r * r * math.sin(2.0 * math.pi / m)
        assert abs(cp.areas()[i] - analytic) <= 1e-9 * max(1.0, analytic)
    assert all(cp.areas()[i] >= cp.areas()[i + 1] - 1e-12
               for i in range(k - 1))


# ---------------------------------------------------------------------------
# hull / area 公共原语
# ---------------------------------------------------------------------------


def test_hull_matches_reference_and_is_ccw():
    rng = random.Random(5)
    pts = [(rng.uniform(-10, 10), rng.uniform(-10, 10)) for _ in range(200)]
    cp = CoverPeel()
    assert cp.hull(pts) == ref_hull(pts)
    h = cp.hull(PT)
    assert h == [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    assert cp.area(h) > 0.0


def test_area_accepts_raw_points_and_hull():
    cp = CoverPeel()
    square = [(0, 0), (2, 0), (2, 2), (0, 2)]
    assert cp.area(square) == 4.0
    assert cp.area(cp.hull(square)) == 4.0
    assert isinstance(cp.area(square), float)
    assert cp.area([(0, 0)]) == 0.0
    assert cp.area([]) == 0.0


def test_module_level_functions():
    assert coverpeel.peel(PT)[0][0] == (0.0, 0.0)
    assert coverpeel.hull(PT)[0] == (0.0, 0.0)
    assert coverpeel.area(coverpeel.hull(PT)) == 4.0


# ---------------------------------------------------------------------------
# 性能：1 万点 <= 600 ms（best-of-3，避免调度抖动）
# ---------------------------------------------------------------------------


def test_perf_10000_points_under_600ms():
    rng = random.Random(20261204)
    pts = [(rng.random() * 2000.0 - 1000.0,
            rng.random() * 2000.0 - 1000.0) for _ in range(10000)]
    cp = CoverPeel()
    cp.peel(pts[:200])  # 预热

    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        layers = cp.peel(pts)
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
        assert cp.assigned() == 10000
    assert best < 0.600, "10000 点剥离耗时 %.1f ms，超过 600 ms" % (best * 1000)
    assert len(layers) > 1
