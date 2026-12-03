"""aggrotaper 核心 API（仅使用 Python 标准库）。

仇恨锥：角度锥（扇形判定）+ 距离分档 + 权重归一。

威胁度模型
----------
- **角度锥**：锥轴固定为 +x 方向，半角为 α（``cos_half = cos α``）。
  方向向量 ``p`` 归一化后与锥轴的夹角不超过 α 即在锥内：
  ``p·(1,0) / |p| >= cos_half``。该判定与基于 ``atan2`` 的逐点暴力
  计算代数等价（仅浮点运算次序不同，误差约 1e-16）；**锥外目标的
  威胁度严格为 0.0**。
- **距离分档**：构造参数 ``bands`` 是一组严格递增的正实数断点
  ``[b0, b1, ..., b_{n-1}]``，把距离轴切成 ``[0,b0]``、
  ``[b0,b1]``、…、``[b_{n-2},b_{n-1}]``、``[b_{n-1},+inf)`` 共
  n+1 个连续档。各档（断点处）原始权重按几何级数衰减
  ``raw_i = 2^-i``，再归一化使权重和恒为 1。
- **连续不跳变**：相邻断点之间对两档权重做线性插值，权重函数在
  每个分档边界处左右极限相等（跳变仅为浮点舍入，约 1e-16，
  远小于 1e-6）；最后一档取末档权重常数尾，同样连续。
- **稳定排序**：:meth:`AggroTaper.rank` 按威胁度降序排列，威胁度
  相同的目标严格保持加入序（依赖 Python 稳定排序，不做额外扰动）。
"""

import math
from bisect import bisect_right


class AggroTaperError(ValueError):
    """aggrotaper 参数类错误的基类（仍属于 ValueError）。"""


class InvalidConeAngleError(AggroTaperError):
    """非法锥角参数 cos_half（NaN/无穷/超出 [-1, 1]/布尔/非数值）。"""


class InvalidBandError(AggroTaperError):
    """非法距离分档断点（空序列/非数值/NaN/无穷/非正/非严格递增）。"""


class InvalidTargetError(AggroTaperError):
    """非法目标（零向量/NaN/无穷坐标、负距离或非有限距离、结构错误）。"""


def _finite_float(value, exc, name):
    """要求有限实数（拒绝布尔、非数值、NaN、无穷），返回 float。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc(f"{name} 必须为有限实数，得到 {value!r}")
    fv = float(value)
    if not math.isfinite(fv):
        raise exc(f"{name} 必须为有限实数，得到 {value!r}")
    return fv


class AggroTaper:
    """仇恨锥威胁度判定器。

    参数
    ----
    cos_half:
        锥半角 α 的余弦，须满足 ``-1 <= cos_half <= 1`` 的有限实数
        （α ∈ [0, π]）。锥轴固定为 +x 方向。
    bands:
        非空的距离断点序列，元素为严格递增的正有限实数
        ``0 < b0 < b1 < ...``。
    """

    def __init__(self, cos_half, bands):
        # ---- 锥角校验（与分档错误可区分）----
        cos_half = _finite_float(cos_half, InvalidConeAngleError, "cos_half")
        if not (-1.0 <= cos_half <= 1.0):
            raise InvalidConeAngleError(
                f"cos_half 必须落在 [-1, 1]（半角 ∈ [0, π]），得到 {cos_half!r}"
            )

        # ---- 分档断点校验 ----
        if isinstance(bands, (str, bytes)) or not hasattr(bands, "__iter__"):
            raise InvalidBandError(f"bands 必须为非空有限实数序列，得到 {bands!r}")
        edges = []
        prev = -0.0  # 第一个断点必须 > 0
        for i, raw in enumerate(bands):
            b = _finite_float(raw, InvalidBandError, f"bands[{i}]")
            if b <= prev:
                # 同时覆盖“非正首断点”（prev 初值为 -0.0）与“非严格递增”。
                raise InvalidBandError(
                    f"bands 必须为严格递增的正实数，第 {i} 个断点 {b!r} "
                    f"未大于前一个 {prev!r}"
                )
            edges.append(b)
            prev = b
        if not edges:
            raise InvalidBandError("bands 不能为空序列，至少需要一个距离断点")

        # ---- 档权重：几何衰减 2^-i，归一化使和恒为 1 ----
        n = len(edges)
        raw_weights = [0.5 ** i for i in range(n)]
        total = math.fsum(raw_weights)
        weights = [w / total for w in raw_weights]
        # 残差补到最大权重（首档）上，保证 sum 恰为 1.0，且不破坏单调次序。
        residual = 1.0 - math.fsum(weights)
        if residual:
            weights[0] += residual

        self._cos_half = cos_half
        self._edges = tuple(edges)
        self._weights = tuple(weights)
        # 相邻档间距的倒数（线性插值用），构造期一次性算好。
        self._inv_spans = tuple(
            1.0 / (edges[i + 1] - edges[i]) for i in range(n - 1)
        )

    # ------------------------------------------------------------------ #
    # 只读属性
    # ------------------------------------------------------------------ #
    def cos_half(self):
        """返回构造时的锥半角余弦。"""
        return self._cos_half

    def bands(self):
        """返回距离断点列表（副本）。"""
        return list(self._edges)

    def weight(self, i):
        """返回第 i 个分档断点处的归一化权重（float）。

        档序号 0 对应最近档（权重最高），序号越大距离越远、权重越低。
        """
        if isinstance(i, bool) or not isinstance(i, int):
            raise InvalidBandError(f"分档下标必须为整数，得到 {i!r}")
        if not (0 <= i < len(self._weights)):
            raise InvalidBandError(
                f"分档下标越界: {i!r}（共 {len(self._weights)} 档）"
            )
        return self._weights[i]

    def weights(self):
        """返回全部分档权重（副本），和恒为 1。"""
        return list(self._weights)

    def continuity(self):
        """返回各分档边界处权重跳变的最大绝对值（float）。

        在每个断点两侧取相对偏移 1e-12 的点计算权重差。线性插值
        保证理论跳变为 0，实测只剩浮点舍入（约 1e-16 量级）。
        """
        edges = self._edges
        weights = self._weights
        inv_spans = self._inv_spans
        worst = 0.0
        for k, b in enumerate(edges):
            eps = 1e-12 * max(1.0, abs(b))
            left = self._weight_at(b - eps, k, edges, weights, inv_spans)
            right = self._weight_at(b + eps, k + 1, edges, weights, inv_spans)
            jump = abs(left - right)
            if jump > worst:
                worst = jump
        return worst

    # ------------------------------------------------------------------ #
    # 威胁度
    # ------------------------------------------------------------------ #
    def threat(self, p, d):
        """返回目标威胁度（float）。

        参数
        ----
        p: 二维方向向量 ``(px, py)``，须为有限实数且非零向量。
        d: 目标距离，须为非负有限实数。

        锥外目标严格返回 ``0.0``；锥内返回距离权重（归一化后的
        分段线性连续函数值）。
        """
        px, py = self._check_point(p)
        if isinstance(d, bool) or not isinstance(d, (int, float)):
            raise InvalidTargetError(f"距离 d 必须为有限实数，得到 {d!r}")
        d = float(d)
        if not math.isfinite(d) or d < 0.0:
            raise InvalidTargetError(f"距离 d 必须为非负有限实数，得到 {d!r}")

        # 角度锥：方向归一化后与锥轴 (+x) 的点积 >= cos_half。
        # 与 atan2 暴力式代数等价；锥外直接硬零，不参与距离权重。
        norm = math.sqrt(px * px + py * py)
        if px / norm < self._cos_half:
            return 0.0

        # 热路径内联距离权重，省去一次方法调用开销。
        edges = self._edges
        weights = self._weights
        j = bisect_right(edges, d)
        if j == 0 or j >= len(edges):
            return weights[0] if j == 0 else weights[-1]
        lo = edges[j - 1]
        t = (d - lo) * self._inv_spans[j - 1]
        w_lo = weights[j - 1]
        return w_lo + t * (weights[j] - w_lo)

    def rank(self, targets):
        """按威胁度降序返回目标 id 列表（同威胁度保持加入序）。

        每个目标为 ``(id, point)`` 或 ``(id, point, distance)`` 元组；
        省略距离时默认距离为 1.0。排序依赖 Python 的稳定排序，
        因此威胁度相等的目标严格按其在输入中的先后次序排列。
        不修改入参，始终返回新列表。
        """
        scored = []
        for item in targets:
            try:
                if len(item) == 3:
                    tid, p, d = item
                elif len(item) == 2:
                    tid, p = item
                    d = 1.0
                else:
                    raise InvalidTargetError(
                        f"目标须为 (id, point) 或 (id, point, distance)，得到 {item!r}"
                    )
            except TypeError as exc:
                raise InvalidTargetError(f"目标结构非法: {item!r}") from exc
            scored.append((self.threat(p, d), tid))
        # 仅按威胁度降序；稳定排序保证同值目标的加入序不被打乱。
        scored.sort(key=lambda x: -x[0])
        return [tid for _, tid in scored]

    # ------------------------------------------------------------------ #
    # 内部辅助
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_point(p):
        try:
            px, py = p
        except (TypeError, ValueError) as exc:
            raise InvalidTargetError(f"方向向量 p 必须为二维序列 (px, py)，得到 {p!r}") from exc
        if isinstance(px, bool) or not isinstance(px, (int, float)):
            raise InvalidTargetError(f"方向坐标必须为有限实数，得到 {px!r}")
        if isinstance(py, bool) or not isinstance(py, (int, float)):
            raise InvalidTargetError(f"方向坐标必须为有限实数，得到 {py!r}")
        px, py = float(px), float(py)
        if not math.isfinite(px) or not math.isfinite(py):
            raise InvalidTargetError(f"方向坐标必须为有限实数，得到 {p!r}")
        if px == 0.0 and py == 0.0:
            raise InvalidTargetError("零向量没有方向，无法判定角度锥")
        return px, py

    @staticmethod
    def _weight_at(d, j, edges, weights, inv_spans):
        """按已知落档序号 j 计算距离权重（continuity 探针用）。"""
        if j == 0 or j >= len(edges):
            return weights[0] if j == 0 else weights[-1]
        lo = edges[j - 1]
        t = (d - lo) * inv_spans[j - 1]
        return weights[j - 1] + t * (weights[j] - weights[j - 1])


__all__ = [
    "AggroTaper",
    "AggroTaperError",
    "InvalidConeAngleError",
    "InvalidBandError",
    "InvalidTargetError",
]
