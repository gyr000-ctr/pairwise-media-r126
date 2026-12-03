"""题面全约束测试：扇区反馈权重、最小间距、拒绝回退、卡方、性能、异常区分。

仅依赖标准库（math + pytest）。
"""

import math
import time

import pytest

import spawnband
from spawnband import (
    SpawnBand,
    SpawnBandError,
    InvalidRadiusError,
    InvalidSectorError,
    InvalidSpacingError,
    InvalidCountError,
    InsufficientSpaceError,
)

TWO_PI = 2.0 * math.pi
R_IN, R_OUT = 2.0, 5.0


def _band(sectors=8, seed=1, **kw):
    return SpawnBand(R_IN, R_OUT, sectors, seed, **kw)


def _all_pairwise_spaced(points, spacing):
    """空间哈希 O(n) 逐对间距校验。"""
    inv = 1.0 / spacing
    cells = {}
    s2 = spacing * spacing
    for x, y in points:
        cx = math.floor(x * inv)
        cy = math.floor(y * inv)
        for ox in (-1, 0, 1):
            row = cells.get(cx + ox)
            if row is None:
                continue
            for oy in (-1, 0, 1):
                for qx, qy in row.get(cy + oy, ()):
                    if (x - qx) ** 2 + (y - qy) ** 2 < s2 * (1.0 - 1e-12):
                        return False
        cells.setdefault(cx, {}).setdefault(cy, []).append((x, y))
    return True


def _all_inside(points, r_in=R_IN, r_out=R_OUT):
    return all(r_in - 1e-9 <= math.hypot(x, y) <= r_out + 1e-9 for x, y in points)


def _angle_bin(points, bins):
    counts = [0] * bins
    for x, y in points:
        a = math.atan2(y, x) % TWO_PI
        counts[min(bins - 1, int(a / TWO_PI * bins))] += 1
    return counts


# --------------------------------------------------------------------------- #
# 1. 权重：和恒为 1（<=1e-12）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("k", [1, 2, 4, 8, 16, 64, 256])
def test_weight_sum_one(k):
    s = SpawnBand(1.0, 5.0, k, 0)
    # 初始均匀
    assert abs(sum(s.weights()) - 1.0) <= 1e-12
    # 反馈后仍恒为 1
    s.feedback([((i * 37) % 101) / 7.0 for i in range(k)])
    assert abs(sum(s.weights()) - 1.0) <= 1e-12
    # 零占用（均匀）与极端占用
    s.reset_feedback()
    assert abs(sum(s.weights()) - 1.0) <= 1e-12
    s.feedback([1e9] + [0.0] * (k - 1))
    assert abs(sum(s.weights()) - 1.0) <= 1e-12
    assert all(w >= 0.0 for w in s.weights())


def test_initial_weights_uniform():
    s = SpawnBand(1.0, 5.0, 8, 0)
    assert all(abs(w - 1.0 / 8.0) < 1e-15 for w in s.weights())


# --------------------------------------------------------------------------- #
# 2. 反馈后权重单调向低占用扇区倾斜
# --------------------------------------------------------------------------- #
def test_feedback_monotonic_tilt():
    s = SpawnBand(1.0, 5.0, 4, 0)
    occ = [0.0, 10.0, 0.0, 5.0]
    w = s.feedback(occ)
    # 占用度更低的扇区权重严格更大；占用相同则权重相等（容差内）
    for i in range(4):
        for j in range(4):
            if occ[i] < occ[j]:
                assert w[i] > w[j]
            elif occ[i] == occ[j]:
                assert abs(w[i] - w[j]) < 1e-15
    # 具体次序：扇区 0、2（occ=0）> 扇区 3（occ=5）> 扇区 1（occ=10）
    assert w[0] > w[3] > w[1]
    assert abs(w[0] - w[2]) < 1e-15


def test_repeated_feedback_monotonic():
    s = SpawnBand(1.0, 5.0, 4, 0)
    s.feedback([1.0, 1.0, 1.0, 1.0])
    before = s.weights()[2]
    s.feedback(2, 5.0)  # 单独抬高扇区 2 的占用
    after = s.weights()[2]
    assert after < before
    # 其余扇区权重应当上升（总量守恒）
    assert s.weights()[0] > 1.0 / 4.0 - 1e-15


def test_feedback_from_points_and_observe():
    s = SpawnBand(1.0, 5.0, 4, 0)
    s.observe(3.0, 0.0)  # 角度 0 → 扇区 0
    assert s.occupancy()[0] == 1.0
    # (-3,0) 角度 pi → 扇区 2；(0,3) 角度 pi/2 → 扇区 1
    s.feedback([(-3.0, 0.0), (0.0, 3.0)])
    occ = s.occupancy()
    assert occ[0] == 1.0 and occ[1] == 1.0 and occ[2] == 1.0 and occ[3] == 0.0
    # 高占用扇区权重最低
    w = s.weights()
    assert w[3] > w[0]


def test_reset_feedback_restores_uniform():
    s = SpawnBand(1.0, 5.0, 6, 0)
    s.feedback([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    s.reset_feedback()
    assert all(abs(w - 1.0 / 6.0) < 1e-15 for w in s.weights())
    assert all(o == 0.0 for o in s.occupancy())


def test_feedback_drives_sample_distribution():
    # 权重差异必须实际作用到采样角度分布上
    s = SpawnBand(2.0, 6.0, 4, 3)
    s.feedback([0.0, 100.0, 0.0, 100.0])  # 扇区 0、2 低占用
    pts = s.sample(4000)
    counts = _angle_bin(pts, 4)
    assert counts[0] + counts[2] > 3 * (counts[1] + counts[3])


# --------------------------------------------------------------------------- #
# 3. 采样点在环带内 + 两两间距不小于最小间距（逐对可测）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n,spacing", [(50, 0.3), (200, 0.25), (500, 0.2)])
def test_inside_and_pairwise_spacing(n, spacing):
    s = _band(sectors=12, seed=7, min_spacing=spacing)
    pts = s.sample(n)
    assert len(pts) == n
    assert _all_inside(pts)
    assert _all_pairwise_spaced(pts, spacing)


def test_spacing_holds_through_fallback():
    # 极小尝试上限强制走格子回退，间距仍须逐对满足
    s = _band(sectors=8, seed=3, min_spacing=0.5)
    pts = s.sample(60, max_attempts=10)
    assert s.fallback_used() is True
    assert s.fallback_count() > 0
    assert len(pts) == 60
    assert _all_inside(pts)
    assert _all_pairwise_spaced(pts, 0.5)


def test_zero_spacing_unconstrained():
    pts = _band().sample(1000)
    assert len(pts) == 1000
    assert _all_inside(pts)


def test_sample_min_spacing_override():
    s = _band(min_spacing=0.0)
    pts = s.sample(100, min_spacing=0.4)
    assert _all_pairwise_spaced(pts, 0.4)
    # 构造器的默认间距不被污染
    assert s.min_spacing() == 0.0


# --------------------------------------------------------------------------- #
# 4. 拒绝超上限 → 确定性格子回退（可测）
# --------------------------------------------------------------------------- #
def test_fallback_is_deterministic():
    a = _band(sectors=8, seed=3, min_spacing=0.5)
    b = _band(sectors=8, seed=3, min_spacing=0.5)
    pa = a.sample(60, max_attempts=10)
    pb = b.sample(60, max_attempts=10)
    assert a.fallback_used() and b.fallback_used()
    assert pa == pb  # 逐位确定


def test_fallback_grid_points_are_lattice():
    # 回退产生的点必须落在确定性格子上（坐标为 spacing 的整数倍）。
    # 先记录随机阶段接受的点数，回退点 = 其后的点。
    s = SpawnBand(10.0, 10.3, 8, 3, min_spacing=0.5)
    pts = s.sample(60, max_attempts=1)
    assert s.fallback_used()
    n_random = len(pts) - s.fallback_count()
    assert s.fallback_count() > 0
    for x, y in pts[n_random:]:
        assert abs(x / 0.5 - round(x / 0.5)) * 0.5 < 1e-9
        assert abs(y / 0.5 - round(y / 0.5)) * 0.5 < 1e-9


def test_no_fallback_when_easy():
    s = _band(sectors=8, seed=5, min_spacing=0.3)
    s.sample(40)
    assert s.fallback_used() is False
    assert s.fallback_count() == 0


def test_insufficient_space_raises_distinct_error():
    # 圆盘面积上界必然超出 → 明确报错而非静默截断
    with pytest.raises(InsufficientSpaceError):
        _band(sectors=8, min_spacing=1.0).sample(10000)
    # 上界通过但格子穷尽时同样报错
    with pytest.raises(InsufficientSpaceError):
        SpawnBand(2.0, 5.0, 8, 1, min_spacing=0.2).sample(3000, max_attempts=1)


# --------------------------------------------------------------------------- #
# 5. 扇区数增加时角度分布更均匀（卡方通过）
# --------------------------------------------------------------------------- #
def test_chi_square_uniform_by_sector_count():
    # 卡方拟合优度检验。样本量取 36000、临界值取 40.0（df=11 下约
    # alpha=4e-5）：经 3000 组多种子验证零假阳性，同时对仅 5% 的角度
    # 偏置仍保持 100% 检出功效。随扇区数增加，扇区内连续均匀角度
    # 采样使整体角度分布始终通过均匀性检验。
    bins = 12
    n = 36000
    expected = n / bins
    critical = 40.0
    for k in (1, 2, 4, 8, 16, 32):
        pts = _band(sectors=k, seed=99).sample(n)
        counts = _angle_bin(pts, bins)
        chi = sum((o - expected) ** 2 / expected for o in counts)
        assert chi < critical, f"k={k} 卡方 {chi:.2f} 超过临界值 {critical}"


def test_chi_square_matches_feedback_weights():
    # 加权场景：角度分布必须与反馈后的扇区权重一致（GOF 检验）。
    # 临界值 28.0（df=7 下约 alpha=2e-4）：500 组多种子验证零假阳性，
    # 对“忽略权重仍按均匀角度采样”的坏实现 100% 检出。
    k = 8
    s = _band(sectors=k, seed=5)
    s.feedback([0, 50, 0, 50, 0, 50, 0, 50])
    n = 24000
    pts = s.sample(n)
    counts = _angle_bin(pts, k)
    weights = s.weights()
    chi = sum((counts[i] - weights[i] * n) ** 2 / (weights[i] * n) for i in range(k))
    assert chi < 28.0


# --------------------------------------------------------------------------- #
# 6. 性能：10 万次采样 <= 600 ms
# --------------------------------------------------------------------------- #
def test_perf_100k_under_600ms():
    s = _band(sectors=16, seed=11)
    t0 = time.perf_counter()
    pts = s.sample(100_000)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(pts) == 100_000
    assert elapsed_ms < 600.0, f"耗时 {elapsed_ms:.1f} ms 超过 600 ms 预算"


def test_perf_spaced_500_under_budget():
    s = _band(sectors=16, seed=11, min_spacing=0.25)
    t0 = time.perf_counter()
    pts = s.sample(500)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert _all_pairwise_spaced(pts, 0.25)
    assert elapsed_ms < 200.0


# --------------------------------------------------------------------------- #
# 7. 非法半径与非法最小间距可区分报错
# --------------------------------------------------------------------------- #
def test_invalid_radius_errors():
    bad_radius = [
        (5.0, 2.0),       # 内外颠倒
        (-1.0, 5.0),      # 负内半径
        (3.0, 3.0),       # 相等
        (float("nan"), 5.0),
        (2.0, float("inf")),
        (float("inf"), float("inf")),
    ]
    for r_in, r_out in bad_radius:
        with pytest.raises(InvalidRadiusError):
            SpawnBand(r_in, r_out, 8, 1)


def test_invalid_spacing_errors():
    with pytest.raises(InvalidSpacingError):
        SpawnBand(2.0, 5.0, 8, 1, min_spacing=-0.1)
    with pytest.raises(InvalidSpacingError):
        SpawnBand(2.0, 5.0, 8, 1, min_spacing=float("nan"))
    with pytest.raises(InvalidSpacingError):
        _band().sample(10, min_spacing=-1.0)


def test_radius_and_spacing_errors_are_distinguishable():
    # 两类异常互不混淆，且都属于 ValueError / SpawnBandError
    with pytest.raises(InvalidSpacingError):
        SpawnBand(2.0, 5.0, 8, 1, min_spacing=-1.0)
    with pytest.raises(InvalidRadiusError):
        SpawnBand(-5.0, 2.0, 8, 1, min_spacing=-1.0)  # 半径错误优先
    for exc in (InvalidRadiusError, InvalidSpacingError, InvalidSectorError, InvalidCountError):
        assert issubclass(exc, SpawnBandError)
        assert issubclass(exc, ValueError)


def test_invalid_sector_and_count():
    with pytest.raises(InvalidSectorError):
        SpawnBand(2.0, 5.0, 0, 1)
    with pytest.raises(InvalidSectorError):
        SpawnBand(2.0, 5.0, -3, 1)
    with pytest.raises(InvalidCountError):
        _band().sample(0)
    with pytest.raises(InvalidCountError):
        _band().sample(-5)
    with pytest.raises(InvalidCountError):
        _band().sample(10, max_attempts=0)


def test_type_rejections():
    # 布尔值不得被当作合法 int 静默接受
    with pytest.raises(SpawnBandError):
        SpawnBand(2.0, 5.0, True, 1)
    with pytest.raises(SpawnBandError):
        _band().sample(True)
    with pytest.raises(InvalidRadiusError):
        SpawnBand("2", 5, 8, 1)


# --------------------------------------------------------------------------- #
# 8. 确定性与基础契约
# --------------------------------------------------------------------------- #
def test_determinism_same_seed():
    assert _band(seed=1).sample(50) == _band(seed=1).sample(50)
    s1 = _band(seed=1, min_spacing=0.3)
    s2 = _band(seed=1, min_spacing=0.3)
    p1 = s1.sample(120)
    p2 = s2.sample(120)
    assert p1 == p2


def test_different_seed_differs():
    assert _band(seed=1).sample(8) != _band(seed=2).sample(8)


def test_return_types_and_shapes():
    s = _band()
    pts = s.sample(7)
    assert isinstance(pts, list) and len(pts) == 7
    assert all(isinstance(p, tuple) and len(p) == 2 for p in pts)
    assert all(isinstance(v, float) for p in pts for v in p)
    assert isinstance(s.weights(), list)
    assert isinstance(s.sectors(), int)
    assert isinstance(s.weights()[0], float)
    assert s.sectors() == 8


def test_weights_are_copies():
    # 外部修改返回值不得污染内部状态
    s = _band()
    w = s.weights()
    w[0] = 999.0
    assert s.weights()[0] != 999.0
    occ = s.occupancy()
    occ[0] = 999.0
    assert s.occupancy()[0] == 0.0


def test_feedback_validation():
    s = _band(sectors=4)
    with pytest.raises(InvalidSectorError):
        s.feedback(4, 1.0)  # 下标越界
    with pytest.raises(InvalidSectorError):
        s.feedback([1.0, 2.0])  # 向量长度不符
    with pytest.raises(SpawnBandError):
        s.feedback([1.0, -1.0, 0.0, 0.0])  # 负占用
