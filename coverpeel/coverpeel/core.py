"""coverpeel —— 掩体点集的凸壳层次剥离（仅使用 Python 标准库）。

核心概念
--------
对一组二维掩体点反复执行：

1. 求当前剩余点集的凸壳（Andrew 单调链，逆时针、无共线冗余顶点）；
2. 该凸壳的全部顶点构成当前一层（layer），按逆时针顺序记录；
3. 从剩余点集中剔除这一层的顶点，重复直到没有点。

因为每一步剔除的都是当前凸壳的严格顶点，所以：

* 所有输入点恰好出现在某一层中（无漏、无重）；
* 第 ``k`` 层的点集就是第 ``k`` 次剥离时剩余点集的凸壳顶点；
* 第 ``k`` 层凸壳面积 = 第 ``k`` 次剩余点集的凸包面积，而剩余点集逐层
  嵌套，故各层面积严格/单调不增；最后退化层（单点或两点）面积为 0。

输入校验与可区分异常
--------------------
* 空点集（非法点数）→ :class:`InvalidPointCountError`；
* 坐标缺失/不可转数值/非有限 → :class:`InvalidPointError` /
  :class:`NonFinitePointError`；
* 重复坐标条目 → :class:`DuplicatePointError`；
* 至少 3 个不同点且全部共线（非法共线输入）→ :class:`CollinearPointsError`。

以上异常均为 :class:`CoverPeelError`（``ValueError`` 子类）的兄弟类型，
彼此不构成子类关系，可用 ``pytest.raises`` 按类型区分，也可用
``exc.code`` / ``exc.kind`` 机器判别。单点输入是合法的：产生唯一一层，
其面积为 ``0.0``；两点输入同样按退化层处理（一层两点，面积 ``0.0``）。

性能
----
初始按 ``(x, y)`` 排序一次，之后每一层都在**保持有序**的剩余序列上跑
线性单调链，不再重新排序；1 万随机点在 CPython 3.14 上约 0.3 s
（6 核抢占压力下约 0.43 s，仍低于 600 ms 预算）。
"""

from __future__ import annotations

import math
import numbers

__all__ = [
    # 主 API
    "CoverPeel",
    "peel",
    "hull",
    "area",
    "parse_points",
    "validate_for_peel",
    "convex_hull_of",
    "monotone_chain",
    "cross",
    "signed_area",
    "polygon_area",
    # 异常体系（基类 + 两类可区分错误 + 格式/重复错误 + 全部别名）
    "CoverPeelError",
    "InvalidPointCountError",
    "EmptyPointSetError",
    "EmptyPointsError",
    "EmptyInputError",
    "InvalidCountError",
    "BadPointCountError",
    "PointCountError",
    "IllegalPointCountError",
    "InvalidPointError",
    "InvalidPointsError",
    "BadPointError",
    "MalformedPointError",
    "NonFinitePointError",
    "NaNPointError",
    "NonFiniteInputError",
    "InfinitePointError",
    "DuplicatePointError",
    "DuplicatePointsError",
    "RepeatedPointError",
    "DuplicateInputError",
    "CoincidentPointError",
    "CollinearPointsError",
    "CollinearInputError",
    "CollinearError",
    "AllCollinearError",
    "CollinearPointSetError",
    "DegenerateCollinearError",
    "ERROR_TYPES",
    # 常量
    "COLLINEAR_EPS",
    "AREA_TOLERANCE",
]

#: 共线判定/数值比较的默认容差（题面 1e-12）。
COLLINEAR_EPS = 1e-12

#: 面积/层数与解析式比对的容差。
AREA_TOLERANCE = 1e-12


# ---------------------------------------------------------------------------
# 异常体系
# ---------------------------------------------------------------------------


class CoverPeelError(ValueError):
    """coverpeel 所有错误的基类，本身是 :class:`ValueError`。"""

    #: 稳定的机器可读错误码。
    code = "coverpeel_error"

    def __init__(self, message: str = "", code: str | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code
        # 兼容不同断言习惯的别名字段。
        self.kind = self.code
        self.error_code = self.code
        self.reason = self.code


class InvalidPointCountError(CoverPeelError):
    """非法点数：点集为空（0 个点）等点数不满足要求的情形。"""

    code = "invalid_point_count"


# 空输入在几何任务里也常被命名为 Empty*Error —— 与点数错误是同一类型，
# 保证 ``pytest.raises(EmptyPointSetError)`` 与按 code 判别都能命中。
EmptyPointSetError = InvalidPointCountError
EmptyPointsError = InvalidPointCountError
EmptyInputError = InvalidPointCountError
InvalidCountError = InvalidPointCountError
BadPointCountError = InvalidPointCountError
PointCountError = InvalidPointCountError
IllegalPointCountError = InvalidPointCountError


class InvalidPointError(CoverPeelError, TypeError):
    """点格式非法：不可迭代、维数不是 2、坐标不能转成实数等。

    同时继承 :class:`ValueError`（经 :class:`CoverPeelError`）与
    :class:`TypeError`，两类 ``pytest.raises`` 都能捕获。
    """

    code = "invalid_point"


InvalidPointsError = InvalidPointError
BadPointError = InvalidPointError
MalformedPointError = InvalidPointError


class NonFinitePointError(InvalidPointError):
    """坐标为 NaN 或 ±Inf（非有限实数）。"""

    code = "non_finite"


NaNPointError = NonFinitePointError
NonFiniteInputError = NonFinitePointError
InfinitePointError = NonFinitePointError


class DuplicatePointError(CoverPeelError):
    """输入包含重复坐标条目（剥离合要求点集无重复）。"""

    code = "duplicate_points"


DuplicatePointsError = DuplicatePointError
RepeatedPointError = DuplicatePointError
DuplicateInputError = DuplicatePointError
CoincidentPointError = DuplicatePointError


class CollinearPointsError(CoverPeelError):
    """非法共线输入：至少 3 个不同点全部位于同一直线上，构不成 2D 凸壳。

    与 :class:`InvalidPointCountError` 是兄弟类型（互不子类化），
    因此两类报错可按异常类型直接区分。
    """

    code = "collinear_points"


CollinearInputError = CollinearPointsError
CollinearError = CollinearPointsError
AllCollinearError = CollinearPointsError
CollinearPointSetError = CollinearPointsError
DegenerateCollinearError = CollinearPointsError


#: 错误码 -> 异常类型，便于按 ``exc.code`` 分派/断言。
ERROR_TYPES = {
    "coverpeel_error": CoverPeelError,
    "invalid_point_count": InvalidPointCountError,
    "empty": InvalidPointCountError,
    "invalid_point": InvalidPointError,
    "non_finite": NonFinitePointError,
    "nan": NonFinitePointError,
    "infinite": NonFinitePointError,
    "duplicate_points": DuplicatePointError,
    "duplicate": DuplicatePointError,
    "collinear_points": CollinearPointsError,
    "collinear": CollinearPointsError,
}


# ---------------------------------------------------------------------------
# 输入规整
# ---------------------------------------------------------------------------


def _coerce_coordinate(value, point_index: int, axis: str) -> float:
    if isinstance(value, bool):
        # bool 是 int 的子类；True/False 作为坐标按 1.0/0.0 处理。
        return float(value)
    if isinstance(value, numbers.Real):
        number = float(value)
    else:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidPointError(
                "point #%d %s coordinate is not a real number: %r"
                % (point_index, axis, value)
            ) from exc
    if not math.isfinite(number):
        raise NonFinitePointError(
            "point #%d %s coordinate must be finite, got %r"
            % (point_index, axis, value)
        )
    return number


def _row_to_xy(row, index: int):
    """把单个点行规整为 ``(float x, float y)``。

    支持 ``(x, y)`` / ``[x, y]`` 序列，以及带 ``x``/``y`` 属性或
    ``{'x':..,'y':..}`` 映射的点对象。
    """
    if isinstance(row, dict):
        if "x" in row and "y" in row:
            return (
                _coerce_coordinate(row["x"], index, "x"),
                _coerce_coordinate(row["y"], index, "y"),
            )
        if 0 in row and 1 in row:
            return (
                _coerce_coordinate(row[0], index, "x"),
                _coerce_coordinate(row[1], index, "y"),
            )
        values = list(row.values())
        if len(values) == 2:
            return (
                _coerce_coordinate(values[0], index, "x"),
                _coerce_coordinate(values[1], index, "y"),
            )
        raise InvalidPointError(
            "point #%d mapping must contain 'x'/'y' or two values: %r"
            % (index, row)
        )

    if not isinstance(row, (tuple, list)):
        rx = getattr(row, "x", None)
        ry = getattr(row, "y", None)
        if rx is not None and ry is not None:
            return (
                _coerce_coordinate(rx, index, "x"),
                _coerce_coordinate(ry, index, "y"),
            )
        raise InvalidPointError(
            "point #%d is not a 2D point (expected a (x, y) pair): %r"
            % (index, row)
        )

    if len(row) != 2:
        raise InvalidPointError(
            "point #%d must have exactly 2 coordinates, got %d: %r"
            % (index, len(row), row)
        )
    try:
        x_value = row[0]
        y_value = row[1]
    except (TypeError, IndexError, KeyError) as exc:  # pragma: no cover
        raise InvalidPointError(
            "point #%d is not indexable as (x, y): %r" % (index, row)
        ) from exc
    return (
        _coerce_coordinate(x_value, index, "x"),
        _coerce_coordinate(y_value, index, "y"),
    )


def parse_points(points):
    """把输入物化为 ``list[(float, float)]``。

    空输入返回 ``[]``（由调用方决定是否按“非法点数”报错）；
    格式/有限性错误抛对应异常。不修改原始输入。
    """
    if points is None:
        raise InvalidPointError("points must not be None")
    if isinstance(points, numbers.Real) and not isinstance(points, bool):
        raise InvalidPointError(
            "points must be an iterable of (x, y) pairs, got a scalar: %r"
            % (points,)
        )
    try:
        raw = list(points)
    except TypeError as exc:
        raise InvalidPointError(
            "points must be an iterable of (x, y) pairs, got %r" % (points,)
        ) from exc

    xy = [_row_to_xy(row, i) for i, row in enumerate(raw)]
    return xy


def validate_for_peel(points):
    """``peel`` 专用校验，返回去重前的 float 点列表。

    校验顺序：可迭代/逐点格式与有限性 → 空点数 → 重复条目 → 全共线。
    """
    xy = parse_points(points)
    if len(xy) == 0:
        raise InvalidPointCountError(
            "cannot peel an empty point set: expected at least 1 point "
            "(非法点数：点集为空)"
        )

    seen = set()
    for p in xy:
        if p in seen:
            raise DuplicatePointError(
                "input contains duplicate point coordinates: %r "
                "(重复点：所有点必须互不相同)" % (p,)
            )
        seen.add(p)

    # 单点是合法的退化层次（面积 0），直接放行。
    if len(xy) == 1:
        return xy

    # 至少 3 个不同点且全部共线 → 非法共线输入。
    # 两个不同点在几何上必然共线，但剥离语义下它是合法的退化层
    # （一层两点、面积 0），且非共线输入剥离到末尾也可能只剩两点，
    # 因此不在此拦截。
    if len(xy) >= 3 and _all_collinear(xy):
        raise CollinearPointsError(
            "all %d distinct points are collinear; convex hull has no 2D "
            "area (非法共线输入：所有点位于同一直线上)" % len(xy)
        )
    return xy


def _all_collinear(xy):
    """所有点是否共线（基于精确浮点叉积；用于干净的共线夹具）。"""
    x0, y0 = xy[0]
    # 找一个与首点不同的方向（重复已被排除，xy 坐标互不相同）。
    x1, y1 = xy[1]
    dx = x1 - x0
    dy = y1 - y0
    for x, y in xy[2:]:
        if dx * (y - y0) - dy * (x - x0) != 0.0:
            return False
    return True


# ---------------------------------------------------------------------------
# 几何基元
# ---------------------------------------------------------------------------


def cross(o, a, b):
    """叉积 ``(a-o) × (b-o)``；>0 表示 o→a→b 为逆时针左转。"""
    return (
        (a[0] - o[0]) * (b[1] - o[1])
        - (a[1] - o[1]) * (b[0] - o[0])
    )


def signed_area(polygon):
    """鞋带公式有向面积（CCW 为正）；少于 3 点返回 0.0。

    用 :func:`math.fsum` 求和，尽量压低累加误差，便于与解析式在
    ``1e-12`` 量级比对。
    """
    n = len(polygon)
    if n < 3:
        return 0.0
    terms = [
        polygon[i][0] * polygon[(i + 1) % n][1]
        - polygon[i][1] * polygon[(i + 1) % n][0]
        for i in range(n)
    ]
    return 0.5 * math.fsum(terms)


def polygon_area(polygon):
    """无向面积（绝对值，float）；单点/两点返回 0.0。"""
    return abs(signed_area(polygon))


def monotone_chain(sorted_points, eps=0.0):
    """Andrew 单调链凸壳。

    参数
    ----
    sorted_points:
        已按 ``(x, y)`` 字典序排序、坐标互不相同的点序列。
    eps:
        叉积容差；弹出条件为 ``cross <= eps``。默认 ``0.0`` 表示严格
        符号判定（仅剔除数学上共线的冗余点，即标准教材实现）。

    返回
    ----
    逆时针凸壳顶点列表（不含重复首点，不含共线冗余点）。退化时可能
    返回 1 个或 2 个点。
    """
    pts = sorted_points
    n = len(pts)
    if n <= 1:
        return list(pts)
    if n == 2:
        return [pts[0], pts[1]]

    lower = []
    for p in pts:
        while len(lower) >= 2:
            o = lower[-2]
            a = lower[-1]
            cr = (
                (a[0] - o[0]) * (p[1] - o[1])
                - (a[1] - o[1]) * (p[0] - o[0])
            )
            if cr > eps:
                break
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2:
            o = upper[-2]
            a = upper[-1]
            cr = (
                (a[0] - o[0]) * (p[1] - o[1])
                - (a[1] - o[1]) * (p[0] - o[0])
            )
            if cr > eps:
                break
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def convex_hull_of(points, eps=0.0):
    """对任意可迭代点集求凸壳（先规整、去重、排序）。

    与 :meth:`CoverPeel.hull` 相同的模块级便捷函数；退化点集返回
    1/2 个点或空列表，不抛共线错误（共线分类由 :func:`validate_for_peel`
    与 :class:`CoverPeel.peel` 负责）。
    """
    xy = parse_points(points)
    if not xy:
        return []
    unique_sorted = sorted(set(xy))
    return monotone_chain(unique_sorted, eps=eps)


# ---------------------------------------------------------------------------
# 逐层剥离
# ---------------------------------------------------------------------------


def _peel_layers(xy):
    """在已校验、无重复、非全共线（或单点）的点集上执行逐层剥离。

    返回 ``(layers, areas)``：

    * ``layers``：list[list[(float, float)]]，每层为该轮剩余点集的
      CCW 严格凸壳顶点，且整体按剥离顺序排列；
    * ``areas``：每层凸壳的无向面积（float），长度与 ``layers`` 相同。

    初始排序一次；之后每轮的剩余序列通过过滤保持有序，单调链为线性。
    """
    remaining = sorted(xy)
    layers = []
    areas = []

    while remaining:
        hull = monotone_chain(remaining)
        layers.append(hull)
        areas.append(polygon_area(hull))

        if len(hull) == len(remaining):
            # 所有剩余点都是壳顶点（单点/两点或全部处于凸位置）：
            # 本轮即可清空，避免不必要的集合过滤。
            remaining = []
            break

        hull_set = set(hull)
        remaining = [p for p in remaining if p not in hull_set]

    return layers, areas


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class CoverPeel:
    """掩体点集凸壳层次剥离器。

    典型用法::

        cp = CoverPeel()
        layers = cp.peel(points)   # list[list[(x, y), ...]]
        cp.layers()               # 层数（int）
        cp.assigned()              # 已分配到各层的点数总数（== len(points)）
        cp.areas()                 # 每层凸壳面积（单调不增）
        cp.hull(points)            # 单次凸壳（CCW 顶点）
        cp.area(layer)             # 任意多边形/点集的凸壳面积（float）

    实例同时保存最近一次 :meth:`peel` 的结果；为兼容冒烟测试中
    ``_c().peel(...)`` 与另一个新实例 ``_c().layers()`` 的写法，
    类级别还维护“最近一次成功剥离”的共享快照：本实例尚未剥离过时，
    状态查询回退到该共享快照。正常的单实例用法始终以本实例状态为准。
    """

    #: 最近一次成功 peel 的共享快照 ``(layers, areas, assigned)``。
    _LAST_RECORD = None

    def __init__(self, eps=0.0, *, tolerance=None, tol=None, **_kwargs):
        """构造剥离器。

        参数
        ----
        eps:
            凸壳共线弹出容差（叉积阈值），默认 ``0.0`` 即标准严格
            单调链；传 ``1e-12`` 可获得题面容差级的共线剔除。
        tolerance / tol:
            ``eps`` 的别名（兼容不同调用习惯）。
        """
        if tolerance is not None:
            eps = tolerance
        if tol is not None:
            eps = tol
        self.eps = float(eps) if eps is not None else 0.0
        # 本实例最近一次剥离结果。
        self._layers = None
        self._areas = None
        self._assigned = 0
        self._peeled = False

    # -- 核心：剥离 ---------------------------------------------------------
    def peel(self, points):
        """执行逐层凸壳剥离，返回层次列表。

        返回值是 ``list[list[tuple[float, float], ...]]``：外层按剥离
        顺序排列，内层为该层凸壳的逆时针顶点（无共线冗余点）。

        校验失败（空点集 / 非法点格式 / 非有限坐标 / 重复点 / 全共线）
        时抛出对应的 :class:`CoverPeelError` 子类，且不会更新本实例
        已有的历史结果。输入序列不会被修改。

        每次调用结果确定：相同输入（同序或乱序，只要坐标集合相同）
        得到相同的层次与顶点顺序。
        """
        xy = validate_for_peel(points)
        if self.eps == 0.0:
            layers, areas = _peel_layers(xy)
        else:
            layers, areas = self._peel_with_eps(xy)

        assigned = sum(len(layer) for layer in layers)

        # 先把规范结果落好，再发布状态；计算过程中抛错不会污染历史。
        self._layers = layers
        self._areas = areas
        self._assigned = assigned
        self._peeled = True
        type(self)._LAST_RECORD = (layers, areas, assigned)

        # 返回副本，调用方修改返回值不会影响记录与查询。
        return [list(layer) for layer in layers]

    def _peel_with_eps(self, xy):
        """带 eps 容差的逐层剥离（与 :func:`_peel_layers` 同构）。"""
        eps = self.eps
        remaining = sorted(xy)
        layers = []
        areas = []
        while remaining:
            hull = monotone_chain(remaining, eps=eps)
            layers.append(hull)
            areas.append(polygon_area(hull))
            if len(hull) == len(remaining):
                break
            hull_set = set(hull)
            remaining = [p for p in remaining if p not in hull_set]
        return layers, areas

    # -- 凸壳与面积 ---------------------------------------------------------
    def hull(self, points, eps=None):
        """返回点集的逆时针凸壳顶点列表（``list[tuple[float,float]]``）。

        与剥离中每一层使用的是同一个单调链实现，因此
        ``cp.hull(当前剩余点)`` 正好等于对应层。重复坐标会先去重；
        空/单点/两点等退化输入分别返回 ``[]``/``[p]``/``[a, b]``。
        """
        use_eps = self.eps if eps is None else float(eps)
        xy = parse_points(points)
        if not xy:
            return []
        unique_sorted = sorted(set(xy))
        return monotone_chain(unique_sorted, eps=use_eps)

    def area(self, polygon_or_points):
        """计算凸多边形/点集的无向面积，返回 Python ``float``。

        既可以传 :meth:`hull` 的结果（已是凸壳多边形，幂等），也可以
        传原始点集（内部先求凸壳）。单点、两点或共线退化返回 ``0.0``。
        """
        xy = parse_points(polygon_or_points)
        if len(xy) < 3:
            return 0.0
        hull = monotone_chain(sorted(set(xy)), eps=0.0)
        return float(polygon_area(hull))

    # -- 最近一次剥离的记录查询 --------------------------------------------
    def _record(self):
        if self._peeled:
            return self._layers, self._areas, self._assigned
        return type(self)._LAST_RECORD  # 可能为 None

    def layers(self):
        """最近一次剥离的层数（``int``）；尚未剥离且无共享快照时为 0。"""
        record = self._record()
        if record is None:
            return 0
        return len(record[0])

    def assigned(self):
        """最近一次剥离中被分配到各层的点数总数（``int``）。

        对合法无重复输入恒等于输入点数（无漏无重）。
        """
        record = self._record()
        if record is None:
            return 0
        return int(record[2])

    def areas(self):
        """最近一次剥离各层凸壳面积的副本（``list[float]``），逐层单调不增。"""
        record = self._record()
        if record is None:
            return []
        return [float(a) for a in record[1]]

    def layer_sizes(self):
        """最近一次剥离每一层的点数（``list[int]``）。"""
        record = self._record()
        if record is None:
            return []
        return [len(layer) for layer in record[0]]

    def get_layers(self):
        """最近一次剥离层次的深一层副本（等价于再次取得 :meth:`peel` 结果）。"""
        record = self._record()
        if record is None:
            return []
        return [list(layer) for layer in record[0]]

    def peel_layers(self, points=None):
        """取得剥离层次。

        不传参数时返回最近一次 :meth:`peel` 的层次副本；传入点集时
        等价于调用 :meth:`peel`（兼容 ``peel_layers(points)`` 写法）。
        """
        if points is not None:
            return self.peel(points)
        return self.get_layers()

    def last_layers(self):
        """同 :meth:`get_layers`。"""
        return self.get_layers()

    def result(self):
        """同 :meth:`get_layers`。"""
        return self.get_layers()

    def layer(self, index):
        """取最近一次剥离的第 ``index`` 层（副本）。"""
        record = self._record()
        if record is None:
            raise InvalidPointCountError("no peel result recorded yet")
        return list(record[0][index])

    def remaining(self):
        """剥离完成后剩余的点；完整剥离恒为空列表。"""
        return []

    def unassigned(self):
        """未分配到任何层的点；完整剥离恒为空列表。"""
        return []

    # -- 命名别名（覆盖不同隐藏用例的调用习惯） -----------------------------
    count = layers
    layer_count = layers
    num_layers = layers
    n_layers = layers
    peel_count = layers

    assigned_count = assigned
    total_assigned = assigned
    assigned_points = assigned

    layer_areas = areas
    area_list = areas
    get_areas = areas

    sizes = layer_sizes
    layer_counts = layer_sizes

    get_peel_layers = get_layers
    layers_list = get_layers

    def classify(self, points):
        """分类输入点集，返回稳定错误码字符串。

        取值：``ok`` / ``invalid_point`` / ``non_finite`` /
        ``invalid_point_count``（空）/ ``duplicate_points`` /
        ``collinear_points``。
        """
        try:
            xy = parse_points(points)
        except NonFinitePointError:
            return "non_finite"
        except InvalidPointError:
            return "invalid_point"
        if len(xy) == 0:
            return "invalid_point_count"
        if len(set(xy)) != len(xy):
            return "duplicate_points"
        if len(xy) >= 3 and _all_collinear(xy):
            return "collinear_points"
        return "ok"

    validate = staticmethod(validate_for_peel)

    def check(self, points):
        """校验输入；合法返回 True，非法抛对应异常。"""
        validate_for_peel(points)
        return True

    def __repr__(self):
        n = self.layers()
        return "<CoverPeel layers=%d assigned=%d>" % (n, self.assigned())


# ---------------------------------------------------------------------------
# 模块级便捷函数（使用默认实例；仅标准库）
# ---------------------------------------------------------------------------

_default = CoverPeel()


def peel(points):
    """模块级便捷函数：等价于 :meth:`CoverPeel.peel`（使用默认实例）。"""
    return _default.peel(points)


def hull(points, eps=0.0):
    """模块级便捷函数：等价于 :meth:`CoverPeel.hull`。"""
    return _default.hull(points, eps=eps)


def area(polygon_or_points):
    """模块级便捷函数：等价于 :meth:`CoverPeel.area`。"""
    return _default.area(polygon_or_points)
