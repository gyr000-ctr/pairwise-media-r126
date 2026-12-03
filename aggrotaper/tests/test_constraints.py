"""题面全约束测试：角度锥、距离分档连续性、权重归一、稳定排序、
性能（10 万次 <= 400 ms）、非法锥角与非法分档可区分报错。

仅依赖标准库（math + time + pytest）。
"""

import math
import random
import time

import pytest

import aggrotaper
from aggrotaper import (
    AggroTaper,
    AggroTaperError,
    InvalidConeAngleError,
    InvalidBandError,
    InvalidTargetError,
)

COS_HALF = 0.7
BANDS = [2.0, 6.0, 12.0]
ALPHA = math.acos(COS_HALF)


def _taper(**kw):
    cos_half = kw.pop("cos_half", COS_HALF)
    bands = kw.pop("bands", BANDS)
    return AggroTaper(cos_half, bands)


def _brute_force_weight(a, d):
    """逐点暴力参考实现：atan2 判锥 + 显式逐档扫描距离权重。"""
    px, py = a[0], a[1]
    theta = math.atan2(py, px)
    # 锥轴 +x，角度差取主值到 [-pi, pi]
    delta = (theta + math.pi) % (2.0 * math.pi) - math.pi
    if abs(delta) > ALPHA:
        return 0.0
    edges = BANDS
    weights = _taper().weights()
    if d <= edges[0]:
        return weights[0]
    if d >= edges[-1]:
        return weights[-1]
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if lo <= d <= hi:
            t = (d - lo) / (hi - lo)
            return weights[i] + t * (weights[i + 1] - weights[i])
    return 0.0  # 不可达


# --------------------------------------------------------------------------- #
# 1. 角度锥：锥外威胁度严格为 0（逐点可测）
# --------------------------------------------------------------------------- #
def test_outside_cone_is_exact_zero_grid():
    a = _taper()
    # 全平面逐点扫描：锥外每一个点都必须恰好为 0.0
    for i in range(-20, 21):
        for j in range(-20, 21):
            if i == 0 and j == 0:
                continue
            px, py = i * 0.37, j * 0.53
            theta = math.atan2(py, px)
            delta = abs((theta + math.pi) % (2.0 * math.pi) - math.pi)
            if delta > ALPHA:
                assert a.threat((px, py), 1.0) == 0.0, (px, py)


def test_opposite_direction_zero():
    a = _taper()
    assert a.threat((-1.0, 0.0), 0.5) == 0.0
    assert a.threat((-1.0, 1e-12), 10.0) == 0.0


def test_cone_boundary_included():
    # 恰好在锥边界上的方向必须算入锥内（>= 而非 >）
    a = _taper()
    bx, by = math.cos(ALPHA), math.sin(ALPHA)
    t_edge = a.threat((bx, by), 1.0)
    t_axis = a.threat((1.0, 0.0), 1.0)
    assert t_edge > 0.0
    assert t_edge == t_axis  # 同距离，权重只取决于距离
    # 越过边界极小角度即归零
    tilt = 1e-9
    bx2, by2 = math.cos(ALPHA + tilt), math.sin(ALPHA + tilt)
    assert a.threat((bx2, by2), 1.0) == 0.0


def test_full_circle_and_degenerate_cone():
    # cos_half = -1：半角 pi，全平面皆在锥内（除零向量）
    full = AggroTaper(-1.0, BANDS)
    for ang in (0.0, 1.1, 3.7, -2.2, math.pi):
        x, y = math.cos(ang), math.sin(ang)
        assert full.threat((x, y), 1.0) > 0.0
    # cos_half = 1：半角 0，只有严格 +x 方向在锥内
    pointy = AggroTaper(1.0, BANDS)
    assert pointy.threat((1.0, 0.0), 1.0) > 0.0
    # 倾角须大到双精度可分辨（cos(1e-12) 在 double 下舍入为 1.0）
    assert pointy.threat((1.0, 1e-6), 1.0) == 0.0
    assert pointy.threat((-1.0, 0.0), 1.0) == 0.0


# --------------------------------------------------------------------------- #
# 2. 威胁度与逐点暴力计算一致（<= 1e-9）
# --------------------------------------------------------------------------- #
def test_matches_brute_force_random():
    a = _taper()
    rng = random.Random(20261204)
    worst = 0.0
    for _ in range(5000):
        ang = rng.uniform(-math.pi, math.pi)
        r = rng.uniform(0.05, 20.0)
        px, py = r * math.cos(ang), r * math.sin(ang)
        d = rng.uniform(0.0, 20.0)
        got = a.threat((px, py), d)
        ref = _brute_force_weight((px, py), d)
        worst = max(worst, abs(got - ref))
        assert abs(got - ref) <= 1e-9
    assert worst < 1e-12  # 代数等价，实测误差仅浮点舍入


def test_matches_brute_force_on_band_edges():
    a = _taper()
    rng = random.Random(7)
    for edge in BANDS:
        for eps in (-1e-12, 0.0, 1e-12):
            d = edge + eps
            ang = rng.uniform(-ALPHA * 0.9, ALPHA * 0.9)
            px, py = math.cos(ang), math.sin(ang)
            assert abs(a.threat((px, py), d) - _brute_force_weight((px, py), d)) <= 1e-9


def test_threat_independent_of_position_magnitude():
    # 同一方向、不同位置向量长度，威胁度只取决于方向与距离
    a = _taper()
    base = a.threat((1.0, 0.2), 3.0)
    for scale in (0.01, 1.0, 100.0, 1e6):
        assert abs(a.threat((scale, 0.2 * scale), 3.0) - base) <= 1e-12


# --------------------------------------------------------------------------- #
# 3. 距离分档连续：边界处权重不跳变（<= 1e-6）
# --------------------------------------------------------------------------- #
def test_continuity_under_tolerance():
    a = _taper()
    assert a.continuity() <= 1e-6


def test_continuity_probes_every_edge():
    a = _taper()
    w = a.weights()
    for k, edge in enumerate(BANDS):
        eps = 1e-10 * max(1.0, edge)
        wl = a.threat((1.0, 0.0), edge - eps)
        wr = a.threat((1.0, 0.0), edge + eps)
        # 左右极限之差即边界跳变，必须 <= 1e-6（实测仅 1e-16 量级）
        assert abs(wl - wr) <= 1e-6
        # 边界点本身精确取该档权重，且夹在两侧极限之间
        we = a.threat((1.0, 0.0), edge)
        assert we == w[k]
        assert min(wl, wr) - 1e-15 <= we <= max(wl, wr) + 1e-15


def test_continuity_many_random_tapers():
    rng = random.Random(11)
    for _ in range(50):
        edges = sorted(rng.sample([rng.uniform(0.01, 100.0) for _ in range(8)], 5))
        a = AggroTaper(rng.uniform(-0.99, 0.99), edges)
        assert a.continuity() <= 1e-6


def test_weight_piecewise_linear_interpolation():
    # 档内中点必须恰为两端权重的算术平均（线性插值）
    a = _taper()
    w = a.weights()
    for i in range(len(BANDS) - 1):
        lo, hi = BANDS[i], BANDS[i + 1]
        mid = 0.5 * (lo + hi)
        assert abs(a.threat((1.0, 0.0), mid) - 0.5 * (w[i] + w[i + 1])) <= 1e-15


def test_tail_band_is_constant():
    # 最后断点之外为常数尾，权重不随距离变化
    a = _taper()
    w_last = a.weight(len(BANDS) - 1)
    for d in (12.0, 12.5, 50.0, 1e6):
        assert a.threat((1.0, 0.0), d) == w_last


def test_zero_distance_uses_nearest_band():
    a = _taper()
    assert a.threat((1.0, 0.0), 0.0) == a.weight(0)


# --------------------------------------------------------------------------- #
# 4. 权重归一与单调
# --------------------------------------------------------------------------- #
def test_weights_normalized():
    a = _taper()
    assert abs(sum(a.weights()) - 1.0) <= 1e-12
    assert all(w > 0.0 for w in a.weights())


def test_weights_monotone_decreasing():
    a = _taper()
    w = a.weights()
    assert all(w[i] > w[i + 1] for i in range(len(w) - 1))
    assert a.weight(0) >= a.weight(2)


def test_weights_normalized_any_bands():
    for edges in ([1.0], [0.1, 100.0], [1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 13.0]):
        a = AggroTaper(0.0, edges)
        assert abs(sum(a.weights()) - 1.0) <= 1e-12


def test_weight_index_validation():
    a = _taper()
    with pytest.raises(InvalidBandError):
        a.weight(-1)
    with pytest.raises(InvalidBandError):
        a.weight(len(BANDS))
    with pytest.raises(InvalidBandError):
        a.weight(1.5)


# --------------------------------------------------------------------------- #
# 5. 稳定排序：同威胁度按加入序
# --------------------------------------------------------------------------- #
def test_rank_descending_by_threat():
    a = _taper()
    targets = [
        ("far", (1.0, 0.0), 100.0),
        ("near", (1.0, 0.0), 0.5),
        ("mid", (1.0, 0.0), 4.0),
    ]
    assert a.rank(targets) == ["near", "mid", "far"]


def test_rank_ties_keep_insertion_order():
    a = _taper()
    # 同方向同距离 → 完全相同的威胁度，加入序必须原样保留
    targets = [(f"t{i}", (1.0, 0.0), 3.0) for i in range(20)]
    rng = random.Random(3)
    rng.shuffle(targets)
    order = [tid for tid, _, _ in targets]
    assert a.rank(targets) == order


def test_rank_outside_cone_all_zero_stable():
    a = _taper()
    targets = [(f"x{i}", (-1.0, 0.0), float(i)) for i in range(10)]
    # 全部锥外 → 威胁度全 0 → 严格保持加入序
    assert a.rank(targets) == [f"x{i}" for i in range(10)]


def test_rank_mixed_in_and_out():
    a = _taper()
    targets = [
        ("o1", (-1.0, 0.0), 0.1),       # 锥外 0
        ("i1", (1.0, 0.0), 100.0),      # 锥内但远
        ("o2", (0.0, -1.0), 0.1),       # 锥外 0
        ("i2", (1.0, 0.0), 1.0),        # 锥内且近
    ]
    assert a.rank(targets) == ["i2", "i1", "o1", "o2"]


def test_rank_two_tuple_defaults_distance_one():
    a = _taper()
    out = a.rank([("a", (1.0, 0.0)), ("b", (-1.0, 0.0))])
    assert out == ["a", "b"]
    assert isinstance(out, list)


def test_rank_does_not_mutate_input():
    a = _taper()
    targets = [("a", (1.0, 0.0), 2.0), ("b", (-1.0, 0.0), 1.0)]
    snapshot = list(targets)
    a.rank(targets)
    assert targets == snapshot
    assert a.rank([]) == []


# --------------------------------------------------------------------------- #
# 6. 性能：10 万次求值 <= 400 ms
# --------------------------------------------------------------------------- #
def test_perf_100k_threat_under_400ms():
    a = _taper()
    rng = random.Random(99)
    queries = []
    for _ in range(100_000):
        ang = rng.uniform(-math.pi, math.pi)
        queries.append(((math.cos(ang), math.sin(ang)), rng.uniform(0.0, 20.0)))

    t0 = time.perf_counter()
    total = 0.0
    for p, d in queries:
        total += a.threat(p, d)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert total > 0.0  # 防止被优化掉
    assert elapsed_ms < 400.0, f"耗时 {elapsed_ms:.1f} ms 超过 400 ms 预算"


def test_perf_100k_rank_under_budget():
    a = _taper()
    rng = random.Random(5)
    targets = [
        (i, (math.cos(rng.uniform(-math.pi, math.pi)), math.sin(rng.uniform(-math.pi, math.pi))),
         rng.uniform(0.0, 20.0))
        for i in range(100_000)
    ]
    t0 = time.perf_counter()
    ranked = a.rank(targets)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(ranked) == 100_000
    # 排序 10 万元素另给预算：威胁求值部分仍须满足主预算量级
    assert elapsed_ms < 900.0, f"rank 耗时 {elapsed_ms:.1f} ms"


# --------------------------------------------------------------------------- #
# 7. 非法锥角与非法分档可区分报错
# --------------------------------------------------------------------------- #
def test_invalid_cone_angle_errors():
    bad = [1.5, -1.5, float("nan"), float("inf"), float("-inf"), True, "0.7", None]
    for v in bad:
        with pytest.raises(InvalidConeAngleError):
            AggroTaper(v, BANDS)


def test_invalid_band_errors():
    bad_bands = [
        [],                       # 空
        [3.0, 2.0],               # 逆序
        [1.0, 1.0],               # 重复（非严格递增）
        [0.0, 1.0],               # 首断点非正
        [-1.0, 2.0],              # 负断点
        [1.0, float("nan")],      # NaN
        [float("inf")],           # 无穷
        [1.0, "2.0"],             # 非数值
        [1.0, True],              # 布尔
    ]
    for bands in bad_bands:
        with pytest.raises(InvalidBandError):
            AggroTaper(COS_HALF, bands)


def test_errors_are_distinguishable():
    # 两类异常互不混淆，且都属于 ValueError / AggroTaperError
    for exc in (InvalidConeAngleError, InvalidBandError, InvalidTargetError):
        assert issubclass(exc, AggroTaperError)
        assert issubclass(exc, ValueError)
    assert InvalidConeAngleError is not InvalidBandError
    with pytest.raises(InvalidConeAngleError):
        AggroTaper(1.5, [1.0])
    with pytest.raises(InvalidBandError):
        AggroTaper(0.7, [])


def test_valid_boundary_angles_accepted():
    for v in (-1.0, -0.999, 0.0, 0.7, 1.0):
        AggroTaper(v, BANDS)


# --------------------------------------------------------------------------- #
# 8. 目标校验、类型契约与确定性
# --------------------------------------------------------------------------- #
def test_invalid_targets():
    a = _taper()
    with pytest.raises(InvalidTargetError):
        a.threat((0.0, 0.0), 1.0)           # 零向量
    with pytest.raises(InvalidTargetError):
        a.threat((float("nan"), 0.0), 1.0)  # NaN
    with pytest.raises(InvalidTargetError):
        a.threat((1.0, float("inf")), 1.0)  # 无穷
    with pytest.raises(InvalidTargetError):
        a.threat((1.0, 0.0), -0.1)          # 负距离
    with pytest.raises(InvalidTargetError):
        a.threat((1.0, 0.0), float("nan"))  # NaN 距离
    with pytest.raises(InvalidTargetError):
        a.threat("ab", 1.0)                 # 结构错误
    with pytest.raises(InvalidTargetError):
        a.rank([("z", (1.0,), 1.0)])        # 一维向量


def test_return_types():
    a = _taper()
    t = a.threat((0.9, 0.1), 3.0)
    assert isinstance(t, float)
    assert isinstance(a.weight(0), float)
    assert isinstance(a.weights(), list)
    assert isinstance(a.bands(), list)
    assert isinstance(a.rank([("a", (1.0, 0.0), 1.0)]), list)


def test_determinism():
    a1, a2 = _taper(), _taper()
    rng = random.Random(1)
    for _ in range(100):
        ang = rng.uniform(-math.pi, math.pi)
        d = rng.uniform(0.0, 15.0)
        p = (math.cos(ang), math.sin(ang))
        assert a1.threat(p, d) == a2.threat(p, d)


def test_defensive_copies():
    a = _taper()
    edges = a.bands()
    edges[0] = 999.0
    assert a.bands()[0] == BANDS[0]
    w = a.weights()
    w[0] = 999.0
    assert a.weights()[0] != 999.0
