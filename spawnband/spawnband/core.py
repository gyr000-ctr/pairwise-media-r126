"""spawnband 核心 API（仅使用 Python 标准库）。

环形带（annulus）内的加权拒绝采样：

- 角度被等分为 ``sectors`` 个扇区，扇区权重由占用反馈动态调整，
  权重和恒为 1，且权重对占用度单调（低占用扇区权重不小于高占用扇区）；
- 半径按环带面积均匀采样，角度在所选扇区内连续均匀采样；
- 最小间距通过空间哈希做拒绝采样（均摊 O(n)），拒绝尝试超过上限后
  回退到与随机数无关的确定性笛卡尔格子采样。
"""

import math
import random
from bisect import bisect_left

TWO_PI = 2.0 * math.pi


class SpawnBandError(ValueError):
    """spawnband 参数类错误的基类（仍属于 ValueError）。"""


class InvalidRadiusError(SpawnBandError):
    """非法环带半径（NaN/无穷/负数/内外半径颠倒）。"""


class InvalidSectorError(SpawnBandError):
    """非法扇区数或扇区下标。"""


class InvalidSpacingError(SpawnBandError):
    """非法最小间距。"""


class InvalidCountError(SpawnBandError):
    """非法采样数量或尝试次数。"""


class InsufficientSpaceError(SpawnBandError):
    """环带无法以给定最小间距容纳所请求数量的点。"""


def _finite_number(value, exc, name):
    """要求有限实数（拒绝布尔、非数值、NaN、无穷），返回 float。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc(f"{name} 必须为有限实数，得到 {value!r}")
    fv = float(value)
    if not math.isfinite(fv):
        raise exc(f"{name} 必须为有限实数，得到 {value!r}")
    return fv


def _neighbor_ok(x, y, cells, inv_s, s2):
    """检查 (x,y) 与 cells 中已有点的距离平方是否都 >= s2。"""
    cx = math.floor(x * inv_s)
    cy = math.floor(y * inv_s)
    for ox in (-1, 0, 1):
        row = cells.get(cx + ox)
        if row is None:
            continue
        for oy in (-1, 0, 1):
            bucket = row.get(cy + oy)
            if bucket is None:
                continue
            for qx, qy in bucket:
                dx = x - qx
                dy = y - qy
                d2 = dx * dx + dy * dy
                # 容差吸收 sqrt 网格下的浮点舍入（理论值恰为 s 时）。
                if d2 < s2 * (1.0 - 1e-12):
                    return False
    return True


def _put_cell(x, y, inv_s, cells):
    cx = math.floor(x * inv_s)
    cy = math.floor(y * inv_s)
    row = cells.get(cx)
    if row is None:
        row = {}
        cells[cx] = row
    bucket = row.get(cy)
    if bucket is None:
        bucket = []
        row[cy] = bucket
    bucket.append((x, y))


class SpawnBand:
    """环形带加权采样器。

    参数
    ----
    r_in, r_out: 环带内/外半径，满足 ``0 <= r_in < r_out`` 且有限。
    sectors: 角度等分扇区数，正整数。
    seed: 随机种子（传给内部 :class:`random.Random`）。
    min_spacing: 默认最小间距，``>= 0``，0 表示不约束。
    """

    #: 拒绝采样尝试上限 = max(MIN_ATTEMPTS, MAX_ATTEMPT_FACTOR * n)
    MAX_ATTEMPT_FACTOR = 60
    MIN_ATTEMPTS = 256
    #: 连续被拒这么多次即提前熔断，进入确定性格子回退。
    STREAK_LIMIT = 200
    #: 随机阶段最多占用估计格子容量的比例，其余留给确定性格子回退。
    RANDOM_BUDGET = 0.25

    def __init__(self, r_in, r_out, sectors, seed, min_spacing=0.0):
        r_in = _finite_number(r_in, InvalidRadiusError, "r_in")
        r_out = _finite_number(r_out, InvalidRadiusError, "r_out")
        if r_in < 0.0 or r_out <= r_in:
            raise InvalidRadiusError(
                f"需要 0 <= r_in < r_out，得到 r_in={r_in!r}, r_out={r_out!r}"
            )
        if isinstance(sectors, bool) or not isinstance(sectors, int) or sectors < 1:
            raise InvalidSectorError(f"sectors 必须为正整数，得到 {sectors!r}")
        spacing = _finite_number(min_spacing, InvalidSpacingError, "min_spacing")
        if spacing < 0.0:
            raise InvalidSpacingError(f"min_spacing 不能为负，得到 {spacing!r}")

        self._r_in = r_in
        self._r_out = r_out
        self._k = sectors
        self._seed = seed
        self._spacing = spacing
        self._occ = [0.0] * sectors
        self._w = [1.0 / sectors] * sectors
        self._cum = self._build_cum(self._w)

        # 最近一次 sample 的统计量
        self._fallback = False
        self._fallback_count = 0
        self._attempts = 0

    # ------------------------------------------------------------------ #
    # 只读属性
    # ------------------------------------------------------------------ #
    def sectors(self):
        """返回扇区数（int）。"""
        return self._k

    def radii(self):
        """返回 ``(r_in, r_out)``。"""
        return self._r_in, self._r_out

    def min_spacing(self):
        """返回构造时设定的默认最小间距。"""
        return self._spacing

    def weights(self):
        """返回当前扇区权重列表（副本），和恒为 1。"""
        return list(self._w)

    def occupancy(self):
        """返回当前各扇区占用度（副本）。"""
        return list(self._occ)

    def fallback_used(self):
        """最近一次 :meth:`sample` 是否触发了格子回退。"""
        return self._fallback

    def fallback_count(self):
        """最近一次 :meth:`sample` 中由格子回退产生的点数。"""
        return self._fallback_count

    def attempts(self):
        """最近一次 :meth:`sample` 的随机候选尝试次数。"""
        return self._attempts

    # ------------------------------------------------------------------ #
    # 占用反馈与权重
    # ------------------------------------------------------------------ #
    def feedback(self, data, occupancy=None):
        """录入占用反馈并重新计算扇区权重。

        支持三种形式：

        - ``feedback(sector_index, occupancy_value)``：设置单个扇区占用度；
        - ``feedback([occ0, occ1, ...])``：长度为 ``sectors`` 的占用度向量，
          元素为非负有限实数；
        - ``feedback([(x, y), ...])``：已占用点坐标，按其所在扇区累计计数；
          空列表等价于清零。

        权重公式 ``w_i = (1 / (1 + occ_i)) / sum_j(...)``，
        因此占用度越低权重越高，且对占用度严格单调。
        返回更新后的权重副本。
        """
        k = self._k
        if occupancy is not None:
            if isinstance(data, bool) or not isinstance(data, int) or not (0 <= data < k):
                raise InvalidSectorError(f"扇区下标越界: {data!r}（共 {k} 个扇区）")
            value = _finite_number(occupancy, SpawnBandError, "occupancy")
            if value < 0.0:
                raise SpawnBandError(f"占用度不能为负，得到 {value!r}")
            self._occ[data] = value
        else:
            seq = list(data)
            if not seq:
                self._occ = [0.0] * k
            elif isinstance(seq[0], (tuple, list)):
                for point in seq:
                    x, y = point
                    self._occ[self._sector_of(float(x), float(y))] += 1.0
            else:
                if len(seq) != k:
                    raise InvalidSectorError(
                        f"占用向量长度必须等于扇区数 {k}，得到 {len(seq)}"
                    )
                values = []
                for v in seq:
                    fv = _finite_number(v, SpawnBandError, "occupancy")
                    if fv < 0.0:
                        raise SpawnBandError(f"占用度不能为负，得到 {fv!r}")
                    values.append(fv)
                self._occ = values
        self._recompute_weights()
        return self.weights()

    #: 语义别名：按占用向量更新权重。
    update = feedback

    def observe(self, x, y):
        """录入一个已占用点 (x, y)，其所在扇区占用度 +1 并重算权重。"""
        self._occ[self._sector_of(float(x), float(y))] += 1.0
        self._recompute_weights()
        return self.weights()

    def reset_feedback(self):
        """清空占用反馈，恢复均匀权重。"""
        self._occ = [0.0] * self._k
        self._recompute_weights()
        return self.weights()

    def _sector_of(self, x, y):
        theta = math.atan2(y, x)
        if theta < 0.0:
            theta += TWO_PI
        idx = int(theta / (TWO_PI / self._k))
        return min(idx, self._k - 1)

    @staticmethod
    def _build_cum(weights):
        cum = []
        acc = 0.0
        for w in weights:
            acc += w
            cum.append(acc)
        return cum

    def _recompute_weights(self):
        # 逆占用：占用度越低原始权重越大；occ 相等则原始权重严格相等。
        raw = [1.0 / (1.0 + occ) for occ in self._occ]
        total = sum(raw)
        w = [v / total for v in raw]
        # 浮点残差修正：补到第一个最大权重上，不破坏非增/非减次序。
        residual = 1.0 - sum(w)
        if residual:
            j = max(range(self._k), key=w.__getitem__)
            w[j] += residual
        self._w = w
        self._cum = self._build_cum(w)

    # ------------------------------------------------------------------ #
    # 采样
    # ------------------------------------------------------------------ #
    def sample(self, n, min_spacing=None, max_attempts=None):
        """采样 n 个环带内点，返回 ``[(x, y), ...]``（float 元组列表）。

        - 相同构造参数（含 seed）与反馈状态下，结果逐位确定；
        - ``min_spacing > 0`` 时保证任意两点欧氏距离 >= 最小间距；
        - 随机拒绝超过 ``max_attempts``（默认
          ``max(MIN_ATTEMPTS, MAX_ATTEMPT_FACTOR*n)``）后，剩余点数
          由确定性格子采样补齐；
        - 格子也无法容纳时抛出 :class:`InsufficientSpaceError`。
        """
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise InvalidCountError(f"n 必须为正整数，得到 {n!r}")
        if min_spacing is None:
            spacing = self._spacing
        else:
            spacing = _finite_number(min_spacing, InvalidSpacingError, "min_spacing")
            if spacing < 0.0:
                raise InvalidSpacingError(f"min_spacing 不能为负，得到 {spacing!r}")
        if max_attempts is not None:
            if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts <= 0:
                raise InvalidCountError(f"max_attempts 必须为正整数，得到 {max_attempts!r}")
            cap = max_attempts
        else:
            cap = max(self.MIN_ATTEMPTS, self.MAX_ATTEMPT_FACTOR * n)

        if spacing > 0.0:
            # 圆盘堆积的面积上界：n 个半径 s/2 的圆盘面积不得超过环带面积。
            # 这是必要条件（非充分），命中即可确定性地快速失败。
            band_area = math.pi * (self._r_out ** 2 - self._r_in ** 2)
            if n * math.pi * (spacing / 2.0) ** 2 > band_area * (1.0 + 1e-12):
                raise InsufficientSpaceError(
                    f"环带 r_in={self._r_in}, r_out={self._r_out} 无法以最小间距 "
                    f"{spacing} 容纳 {n} 个点（圆盘面积上界已超出）"
                )

        self._fallback = False
        self._fallback_count = 0

        rng = random.Random(self._seed)
        rnd = rng.random
        sqrt = math.sqrt
        cos = math.cos
        sin = math.sin
        bl = bisect_left

        r_in2 = self._r_in * self._r_in
        span = self._r_out * self._r_out - r_in2
        k = self._k
        width = TWO_PI / k
        cum = self._cum

        points = []
        append = points.append

        if spacing <= 0.0:
            # 快速路径：无间距约束，纯环带加权采样。
            for _ in range(n):
                r = sqrt(r_in2 + rnd() * span)
                j = bl(cum, rnd())
                if j >= k:
                    j = k - 1
                theta = (j + rnd()) * width
                append((r * cos(theta), r * sin(theta)))
            self._attempts = n
            return points

        # 拒绝采样路径：空间哈希（格边长 = spacing），只需查 9 个邻格。
        # 连续 STREAK_LIMIT 次候选都被拒绝时提前熔断进格子回退，
        # 避免高密度区域在 cap 内空转（同时仍严格受 cap 约束）。
        cells = {}
        inv_s = 1.0 / spacing
        s2 = spacing * spacing
        # 环带内以 spacing 为边长的正方格子容量约等于 面积/spacing^2。
        # 随机点按“圆”排斥，每个随机点平均污染约 5 个格位；因此随机
        # 阶段采用自适应预算：请求量相对容量越紧张，留给确定性格子的
        # 比例越大，避免随机点把格位占满导致回退补不齐。
        capacity = math.pi * (self._r_out ** 2 - self._r_in ** 2) / s2
        fill_ratio = n / capacity
        budget_ratio = self.RANDOM_BUDGET * max(0.0, 1.0 - fill_ratio)
        random_budget = max(1, int(capacity * budget_ratio))
        target = min(n, random_budget)
        attempts = 0
        streak = 0
        while len(points) < target and attempts < cap and streak < self.STREAK_LIMIT:
            attempts += 1
            r = sqrt(r_in2 + rnd() * span)
            j = bl(cum, rnd())
            if j >= k:
                j = k - 1
            theta = (j + rnd()) * width
            x = r * cos(theta)
            y = r * sin(theta)
            if _neighbor_ok(x, y, cells, inv_s, s2):
                _put_cell(x, y, inv_s, cells)
                append((x, y))
                streak = 0
            else:
                streak += 1
        self._attempts = attempts

        if len(points) < n:
            self._fallback = True
            before = len(points)
            self._grid_fill(points, cells, n, spacing, inv_s, s2)
            self._fallback_count = len(points) - before
        return points

    def _grid_fill(self, points, cells, n, spacing, inv_s, s2):
        """确定性笛卡尔格子采样补齐（不使用任何随机数）。

        取覆盖环带外接正方形的整数正方格子（格边长 = ``spacing``）与
        环带的交集：格点之间的最小距离恰为 spacing（对角为
        spacing*sqrt(2)）。每个候选格点都与空间哈希中的全部已接受点
        （随机点 + 此前接受的格点）做邻格校验，通过后入列并写入哈希，
        因此随机点、格点之间的逐对间距都由同一校验保证。
        扫描顺序（先行后列）固定，结果逐位确定。
        """
        r_in = self._r_in
        r_out = self._r_out
        eps = 1e-12
        r_in2_lo = (r_in - eps) ** 2 if r_in > eps else 0.0
        r_out2_hi = (r_out + eps) ** 2
        i_min = math.floor(-r_out / spacing)
        i_max = math.ceil(r_out / spacing)
        step = spacing
        for gj in range(i_min, i_max + 1):
            if len(points) >= n:
                break
            y = gj * step
            for gi in range(i_min, i_max + 1):
                if len(points) >= n:
                    break
                x = gi * step
                d2 = x * x + y * y
                if not (r_in2_lo <= d2 <= r_out2_hi):
                    continue
                if _neighbor_ok(x, y, cells, inv_s, s2):
                    _put_cell(x, y, inv_s, cells)
                    points.append((x, y))

        if len(points) < n:
            raise InsufficientSpaceError(
                f"环带 r_in={r_in}, r_out={r_out} 无法以最小间距 {spacing} "
                f"容纳 {n} 个点（格子穷尽，仅得到 {len(points)} 个）"
            )


__all__ = [
    "SpawnBand",
    "SpawnBandError",
    "InvalidRadiusError",
    "InvalidSectorError",
    "InvalidSpacingError",
    "InvalidCountError",
    "InsufficientSpaceError",
]
