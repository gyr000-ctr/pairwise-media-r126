"""navmeshclip 核心实现（仅使用 Python 标准库）。

导航网格裁剪：多边形布尔差，并按共享边重建邻接关系、剔除并标记裁剪
产生的孤立（退化）分量。

算法
----
1. 边切分（edge refinement）：把两多边形的边在所有接触点（严格交点、
   T 接、共线重叠端点、横穿型顶点接触）处细分，使全部接触都落在顶点上，
   全程不做几何微扰，故面积精度与坐标尺度无关。
2. 无严格交点时按包含/分离/贴边关系精确构造（内含洞用零宽桥切成单环，
   贴边洞删去共享边后沿有向边追踪）。
3. 存在严格交点时用半边（half-edge arrangement）法：仅保留左侧位于
   “被裁多边形内、裁剪多边形外”的有向边，按最大左拐角确定性地追踪出
   kept 区域的全部边界环。

公开 API
--------
NavClip()
    构造裁剪器。
clip(poly, cutter)
    计算布尔差 poly - cutter，返回简单多边形（CCW）列表。
area(poly, cutter)
    裁剪后所有多边形的面积之和（解析式，鞋带公式）。
adjacency()
    最近一次 clip 后，按“共享边”判定的对称邻接表。
simple()
    最近一次 clip 的所有结果是否均为简单多边形（无自交）。
islands()
    被剔除并标记的孤立/退化分量列表。

错误区分
--------
非法裁剪多边形（点数不足、自交、非有限值、零面积）-> InvalidPolygonError
非法顶点（不是二元组、坐标非数值/非有限）          -> InvalidVertexError
非法顶点序（简单多边形但朝向/顺序非法）             -> InvalidVertexOrderError
三者均为 ValueError 的子类，故 ``except ValueError`` 依然可捕获。
"""

import math

__all__ = [
    "NavClip",
    "InvalidPolygonError",
    "InvalidVertexError",
    "InvalidVertexOrderError",
]


class InvalidPolygonError(ValueError):
    """裁剪/被裁剪多边形本身非法（点数不足、退化、自交、非有限值）。"""


class InvalidVertexError(ValueError):
    """顶点结构非法（不是二元组，或坐标不是有限实数）。"""


class InvalidVertexOrderError(ValueError):
    """顶点序非法（多边形合法但朝向/环绕顺序不符合要求）。"""


# 数值容差。取相对尺度，保证大坐标下仍在浮点精度极限附近。
def _eps(points):
    scale = 0.0
    for x, y in points:
        ax = abs(x)
        ay = abs(y)
        if ax > scale:
            scale = ax
        if ay > scale:
            scale = ay
    return 1e-12 * max(1.0, scale)


# --------------------------------------------------------------------------
# 基础几何
# --------------------------------------------------------------------------
def _cross(o, a, b):
    """cross(oa, ob)。"""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _area2(poly):
    """两倍有向面积（鞋带公式）。CCW 为正。"""
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - y1 * x2
    return s


def _orient_ccw(poly):
    p = list(poly)
    if _area2(p) < 0.0:
        p.reverse()
    return p


def _point_in(p, poly):
    """射线法点是否在多边形内部（边界点按内部处理）。"""
    inside = False
    n = len(poly)
    x, y = p
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xhit = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xhit:
                inside = not inside
    return inside


def _on_segment(p, a, b, tol):
    if abs(_cross(a, b, p)) > tol * max(
        1.0, abs(b[0] - a[0]) + abs(b[1] - a[1])
    ):
        return False
    return (
        min(a[0], b[0]) - tol <= p[0] <= max(a[0], b[0]) + tol
        and min(a[1], b[1]) - tol <= p[1] <= max(a[1], b[1]) + tol
    )


def _proper_inter(a, b, c, d, tol):
    """严格相交（不含接触/共线）。返回 (交点, 在 ab 上的参数 t) 或 None。"""
    o1, o2 = _cross(a, b, c), _cross(a, b, d)
    o3, o4 = _cross(c, d, a), _cross(c, d, b)
    if ((o1 > tol and o2 < -tol) or (o1 < -tol and o2 > tol)) and (
        (o3 > tol and o4 < -tol) or (o3 < -tol and o4 > tol)
    ):
        dcx, dcy = d[0] - c[0], d[1] - c[1]
        dpx, dpy = b[0] - a[0], b[1] - a[1]
        den = dpx * dcy - dpy * dcx
        t = ((c[0] - a[0]) * dcy - (c[1] - a[1]) * dcx) / den
        return (a[0] + t * dpx, a[1] + t * dpy), t
    return None


def _segments_proper_cross(poly):
    """多边形是否存在严格自交（相邻边共享端点不算）。"""
    n = len(poly)
    tol = _eps(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or j == (i + 1) % n or i == (j + 1) % n:
                continue
            c, d = poly[j], poly[(j + 1) % n]
            if _proper_inter(a, b, c, d, tol) is not None:
                return True
    return False


# --------------------------------------------------------------------------
# 输入校验
# --------------------------------------------------------------------------
def _validate_vertex(v):
    if not isinstance(v, (tuple, list)) or len(v) != 2:
        raise InvalidVertexError(
            "顶点必须是长度为 2 的 (x, y) 序列，得到 %r" % (v,)
        )
    x, y = v
    if isinstance(x, bool) or isinstance(y, bool) or not isinstance(
        x, (int, float)
    ) or not isinstance(y, (int, float)):
        raise InvalidVertexError("顶点坐标必须是数值，得到 %r" % (v,))
    if not (math.isfinite(x) and math.isfinite(y)):
        raise InvalidVertexError("顶点坐标必须有限，得到 %r" % (v,))
    return (float(x), float(y))


def _validate_polygon(poly, what):
    if not isinstance(poly, (list, tuple)):
        raise InvalidPolygonError("%s必须是顶点列表" % what)
    # 先做顶点结构校验，保证“非法顶点”与“非法多边形”错误可区分。
    pts = [_validate_vertex(v) for v in poly]
    if len(poly) < 3:
        raise InvalidPolygonError(
            "%s至少需要 3 个顶点，得到 %d 个" % (what, len(poly))
        )
    tol = _eps(pts)
    # 重复相邻顶点（退化）
    for i in range(len(pts)):
        if pts[i] == pts[(i + 1) % len(pts)]:
            raise InvalidPolygonError("%s存在重复的相邻顶点" % what)
    if abs(_area2(pts)) <= tol * tol:
        raise InvalidPolygonError("%s面积为零（退化多边形）" % what)
    if _segments_proper_cross(pts):
        raise InvalidPolygonError("%s自交，不是简单多边形" % what)
    return pts


def _validate_order(poly, pts):
    """区分“非法顶点序”：合法简单多边形但要求显式朝向时的顺序问题。

    这里把“顶点序与边表不自洽（首尾相接后产生重复访问同一非相邻点）”
    以及“无法确定一致环绕方向”的情况判为非法顶点序。
    """
    seen = {}
    for idx, v in enumerate(poly):
        key = v
        if key in seen:
            raise InvalidVertexOrderError(
                "顶点序非法：顶点 %r 在位置 %d、%d 重复出现"
                % (v, seen[key], idx)
            )
        seen[key] = idx
    # 简单多边形必须能确定明确的非零环绕方向
    if _area2(pts) == 0.0:
        raise InvalidVertexOrderError("顶点序无法确定一致的环绕方向")


def _bridge_cut(A, B):
    """B 完全内含于 A 时，用零宽“桥”把洞 B 切成单个简单环（CCW）。"""
    Bcw = list(reversed(_orient_ccw(B)))
    best = None
    for i, av in enumerate(A):
        for j, bv in enumerate(Bcw):
            d = (av[0] - bv[0]) ** 2 + (av[1] - bv[1]) ** 2
            if best is None or d < best[0]:
                best = (d, i, j)
    _, i, j = best
    nA, nB = len(A), len(Bcw)
    ring = [A[(i + k) % nA] for k in range(nA + 1)]
    ring += [Bcw[(j + k) % nB] for k in range(nB + 1)]
    ring.append(A[i])
    return ring


def _remove_duplicate_runs(poly):
    res = []
    for v in poly:
        if not res or v != res[-1]:
            res.append(v)
    if len(res) > 1 and res[0] == res[-1]:
        res.pop()
    return res


def _difference_core(A, B, tol):
    """A - B（精确，无几何微扰）。

    先把两多边形的边在所有接触点（严格交点、T 接、共线重叠端点）处切分，
    使全部接触都落在顶点上；再把“横穿型”顶点接触（两轮廓在该点跨越对方
    边界）也当作交点。存在交点 -> 在切分后的环上跑半边 arrangement；
    否则仅含包含/分离/贴边/点接触，按包含关系精确构造。
    A、B 均为已校验的简单多边形，返回 CCW 环列表（可能含退化片）。
    """
    A = _orient_ccw(A)
    B = _orient_ccw(B)
    loc = _Locator(tol)
    A2, B2, proper = _refine_edges(A, B, tol)
    proper = proper | _transversal_points(A2, B2, loc)

    if not proper:
        return _difference_no_crossing(A2, B2, loc)

    return _difference_halfedge(A2, B2, tol)


class _Locator:
    """带记忆化的三态点-多边形定位器，避免重复点的反复扫描。"""

    def __init__(self, tol):
        self.tol = tol
        self._cache = {}

    def locate(self, p, poly):
        key = (id(poly), p)
        got = self._cache.get(key)
        if got is not None:
            return got
        n = len(poly)
        tol = self.tol
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            if _on_segment(p, a, b, tol):
                self._cache[key] = 0
                return 0
        r = 1 if _point_in(p, poly) else -1
        self._cache[key] = r
        return r


def _transversal_points(A, B, loc):
    """横穿型接触点：某轮廓的顶点落在对方边界上，且其前后邻接顶点分处
    对方边界的内、外两侧（真正跨越边界），需作为交点参与半边追踪。"""
    pts = set()

    def scan(ring, other):
        n = len(ring)
        for k, v in enumerate(ring):
            if loc.locate(v, other) != 0:
                continue
            l1 = loc.locate(ring[(k - 1) % n], other)
            l2 = loc.locate(ring[(k + 1) % n], other)
            if (l1 == 1 and l2 == -1) or (l1 == -1 and l2 == 1):
                pts.add(v)

    scan(B, A)
    scan(A, B)
    return pts


def _refine_edges(A, B, tol):
    """在所有接触点处切分 A、B 的边。

    返回 (A2, B2, proper_points)；proper_points 为严格交点坐标集合，
    这些点在切分后同时是两个环上的顶点。
    """
    a_contacts = {}
    b_contacts = {}
    proper = set()
    for i in range(len(A)):
        a, b = A[i], A[(i + 1) % len(A)]
        aminx, amaxx = (a[0], b[0]) if a[0] < b[0] else (b[0], a[0])
        aminy, amaxy = (a[1], b[1]) if a[1] < b[1] else (b[1], a[1])
        for j in range(len(B)):
            c, d = B[j], B[(j + 1) % len(B)]
            # 包围盒不相交则该边对不可能有任何接触，直接跳过。
            cminx, cmaxx = (c[0], d[0]) if c[0] < d[0] else (d[0], c[0])
            cminy, cmaxy = (c[1], d[1]) if c[1] < d[1] else (d[1], c[1])
            if cmaxx < aminx or cminx > amaxx or cmaxy < aminy or cminy > amaxy:
                continue
            r = _proper_inter(a, b, c, d, tol)
            if r is not None:
                ip, _ = r
                a_contacts.setdefault(i, []).append(ip)
                b_contacts.setdefault(j, []).append(ip)
                proper.add(ip)
                continue
            # T 接 / 共线重叠：把落在对方边上的顶点作为切点。
            for p in (c, d):
                if p != a and p != b and _on_segment(p, a, b, tol):
                    a_contacts.setdefault(i, []).append(p)
            for p in (a, b):
                if p != c and p != d and _on_segment(p, c, d, tol):
                    b_contacts.setdefault(j, []).append(p)
    return _split_polygon(A, a_contacts), _split_polygon(B, b_contacts), proper


def _split_polygon(poly, contacts):
    """按边索引上的切点列表，把每条边在切点处细分，并合并重复相邻顶点。"""
    raw = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        raw.append(a)
        pts = [p for p in contacts.get(i, ()) if p != a and p != b]
        dx, dy = b[0] - a[0], b[1] - a[1]
        if abs(dx) > abs(dy):
            key = lambda p: (p[0] - a[0]) / dx
        else:
            key = lambda p: (p[1] - a[1]) / dy
        for p in sorted(pts, key=key):
            raw.append(p)
    # 切点可能与已存在顶点重合（T 接），折叠连续重复点保持环的简单性。
    out = []
    for p in raw:
        if not out or p != out[-1]:
            out.append(p)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def _difference_no_crossing(A, B, loc):
    """无严格/横穿交点时的精确差：只可能是包含、分离或边界接触。"""
    a_locs = [loc.locate(v, B) for v in A]
    b_locs = [loc.locate(v, A) for v in B]
    a_inB = [x >= 0 for x in a_locs]   # A 顶点在 B 内或边界
    b_strict = any(x == 1 for x in b_locs)
    a_strict = any(x == 1 for x in a_locs)

    if all(a_inB) and a_strict and not b_strict:
        # A 整体落在 B 内（允许贴边）-> 全被裁掉。
        return []
    shared = _edge_set(A) & _edge_set(B)
    if not b_strict:
        # B 没有严格位于 A 内部的顶点。
        if shared:
            # B 是贴在 A 边界上的条带（顶点均在边界），按共享边扣除。
            return _trace_boundary_hole(A, B, loc.tol)
        # 否则仅零面积点/线接触或完全分离 -> A 不变。
        return [A]
    # B 有顶点严格在 A 内 -> B 是 A 的（贴边或点接触的）子集。
    if not shared:
        # 无共享边：严格内含或仅单点接触 -> 桥切成单环（点接触即零宽桥）。
        return [_bridge_cut(A, B)]
    # 存在共享边的贴边洞：删去共享边后沿有向边追踪出剩余闭环。
    return _trace_boundary_hole(A, B, loc.tol)


def _edge_set(poly):
    n = len(poly)
    return {frozenset((poly[i], poly[(i + 1) % n])) for i in range(n)}


def _trace_boundary_hole(A, B, tol):
    """B 为 A 的贴边子集：剔除共享边，按有向边追踪 A-B 的边界环。"""
    shared = _edge_set(A) & _edge_set(B)
    directed = []  # (起点, 终点)
    nA = len(A)
    for i in range(nA):
        if frozenset((A[i], A[(i + 1) % nA])) not in shared:
            directed.append((A[i], A[(i + 1) % nA]))  # A 保持 CCW
    Bcw = list(reversed(B))  # 洞沿 CW
    nB = len(Bcw)
    for i in range(nB):
        if frozenset((Bcw[i], Bcw[(i + 1) % nB])) not in shared:
            directed.append((Bcw[i], Bcw[(i + 1) % nB]))

    loops = []
    edge_budget = len(directed) + 1
    while directed:
        start = directed[0][0]
        ring = []
        cur = start
        for _ in range(edge_budget):
            ring.append(cur)
            idx = next((k for k, (s, _) in enumerate(directed) if s == cur), None)
            if idx is None:
                break
            _, nxt = directed.pop(idx)
            cur = nxt
            if cur == start:
                break
        ring = _remove_duplicate_runs(ring)
        if len(ring) >= 3 and abs(_area2(ring)) > tol:
            loops.append(_orient_ccw(ring))
    return loops


def _difference_halfedge(A, B, tol):
    """有严格交点时的半边（arrangement）布尔差。

    两环已在所有交点处切分。取 A 的 CCW 有向边与 B 的反向（CW）有向边作为
    候选边界，仅保留“左侧位于 A 内且 B 外”的有向边；再在每个顶点按最大左拐
    角确定性地选取后继半边，追踪出 kept 区域的全部边界环。
    """
    candidates = []
    nA = len(A)
    for i in range(nA):
        candidates.append((A[i], A[(i + 1) % nA]))
    Bcw = list(reversed(B))  # 洞边界反向，使 kept 区域在其左侧
    nB = len(Bcw)
    for i in range(nB):
        candidates.append((Bcw[i], Bcw[(i + 1) % nB]))

    kept = []
    for s, e in candidates:
        dx, dy = e[0] - s[0], e[1] - s[1]
        length = math.hypot(dx, dy) or 1.0
        # 边中点沿左法向微偏移，判定左侧区域归属。
        mx = (s[0] + e[0]) * 0.5
        my = (s[1] + e[1]) * 0.5
        probe = (mx + (-dy / length) * tol, my + (dx / length) * tol)
        if _point_in(probe, A) and not _point_in(probe, B):
            kept.append((s, e))

    outgoing = {}
    for s, e in kept:
        outgoing.setdefault(s, []).append(e)

    used = set()
    loops = []
    edge_budget = len(kept) + 2
    for s0, e0 in kept:
        if (s0, e0) in used:
            continue
        ring = []
        s, e = s0, e0
        for _ in range(edge_budget):
            used.add((s, e))
            ring.append(s)
            opts = outgoing.get(e)
            if not opts:
                break
            if len(opts) == 1:
                ne = opts[0]
            else:
                # 最大左拐角的后继，保证平面拓扑下确定性、不自交。
                ix, iy = e[0] - s[0], e[1] - s[1]
                ne = max(opts, key=lambda q: ix * (q[1] - e[1]) - iy * (q[0] - e[0]))
            s, e = e, ne
            if (s, e) in used:
                break
        ring = _remove_duplicate_runs(ring)
        if len(ring) >= 3 and abs(_area2(ring)) > tol:
            loops.append(_orient_ccw(ring))
    return loops


# --------------------------------------------------------------------------
# 主类
# --------------------------------------------------------------------------
class NavClip:
    def __init__(self):
        self._pieces = []
        self._islands = []
        self._adj = []
        self._simple = True

    # -- 主入口 ----------------------------------------------------------
    def clip(self, poly, cutter):
        """计算布尔差 poly - cutter。

        返回简单多边形（CCW 顶点列表）的列表；输入不会被修改。
        接触/共线等退化通过精确的边切分处理，不做几何微扰，
        因而面积精度与坐标尺度无关。
        裁剪产生的退化/孤立片会被剔除并可通过 islands() 取回。
        """
        A = _validate_polygon(poly, "被裁剪多边形")
        B = _validate_polygon(cutter, "裁剪多边形")
        _validate_order(poly, A)
        _validate_order(cutter, B)

        tol = max(_eps(A), _eps(B))
        rings = _difference_core(A, B, tol)

        # 分离有效片与退化（孤立）片。
        sliver_tol = (tol ** 2) * 16.0 + 1e-18
        keep, islands = [], []
        for ring in rings:
            ring = _remove_duplicate_runs(ring)
            if len(ring) < 3:
                islands.append(ring)
                continue
            area = abs(_area2(ring)) * 0.5
            if area <= sliver_tol:
                islands.append(ring)
                continue
            keep.append(ring)

        self._pieces = keep
        self._islands = islands
        self._simple = all(self._is_simple_polygon(p) for p in keep)
        self._adj = self._build_adjacency(keep)
        # 返回副本，外部修改不影响内部状态
        return [list(p) for p in keep]

    def area(self, poly, cutter):
        """裁剪后所有保留多边形的面积之和（解析鞋带公式）。"""
        A = _validate_polygon(poly, "被裁剪多边形")
        B = _validate_polygon(cutter, "裁剪多边形")
        _validate_order(poly, A)
        _validate_order(cutter, B)
        tol = max(_eps(A), _eps(B))
        rings = _difference_core(A, B, tol)
        sliver_tol = (tol ** 2) * 16.0 + 1e-18
        total = 0.0
        for ring in rings:
            ring = _remove_duplicate_runs(ring)
            if len(ring) < 3:
                continue
            a = abs(_area2(ring)) * 0.5
            if a > sliver_tol:
                total += a
        return total

    # -- 结果查询 --------------------------------------------------------
    def adjacency(self):
        """最近一次 clip 的对称邻接表。

        邻接由“共享整条边（端点完全相同）”判定。
        返回列表，第 i 项为与第 i 个多边形共享边的多边形下标列表，
        保证 j in adjacency()[i] <=> i in adjacency()[j]。
        """
        return [list(nb) for nb in self._adj]

    def simple(self):
        """最近一次 clip 的所有结果是否都是无自交的简单多边形。"""
        return bool(self._simple)

    def islands(self):
        """被剔除并标记的孤立/退化分量（多边形列表）。"""
        return [list(p) for p in self._islands]

    # -- 内部工具 --------------------------------------------------------
    @staticmethod
    def _edge_set(poly):
        n = len(poly)
        return {
            frozenset((poly[i], poly[(i + 1) % n])) for i in range(n)
        }

    def _build_adjacency(self, pieces):
        """按共享边构建对称邻接。

        优先用“整条边端点完全相同”精确匹配（确定性、天然对称）；
        再对未配对的边做共线部分重叠判定，以兼容独立裁剪产生的 T 接。
        两个不同多边形共线且正向重叠长度 > 0 即视为共享同一条边界。
        """
        n = len(pieces)
        adj = [set() for _ in range(n)]

        # 快速路径：精确整条边匹配。
        edge_owners = {}
        for idx, poly in enumerate(pieces):
            for e in self._edge_set(poly):
                edge_owners.setdefault(e, []).append(idx)
        for owners in edge_owners.values():
            if len(owners) >= 2:
                for x in range(len(owners)):
                    for y in range(x + 1, len(owners)):
                        i, j = owners[x], owners[y]
                        adj[i].add(j)
                        adj[j].add(i)

        # 回退路径：共线部分重叠（T 接）。逐对多边形、逐边比较。
        for i in range(n):
            pi = pieces[i]
            for j in range(i + 1, n):
                if j in adj[i]:
                    continue
                pj = pieces[j]
                tol = max(_eps(pi), _eps(pj))
                if self._polygons_share_segment(pi, pj, tol):
                    adj[i].add(j)
                    adj[j].add(i)
        return [sorted(s) for s in adj]

    @staticmethod
    def _polygons_share_segment(a_poly, b_poly, tol):
        for i in range(len(a_poly)):
            a, b = a_poly[i], a_poly[(i + 1) % len(a_poly)]
            abx, aby = b[0] - a[0], b[1] - a[1]
            edge_len = math.hypot(abx, aby)
            if edge_len == 0.0:
                continue
            # 把共线边投影到 ab 的方向轴（参数 t，t 差乘边长即实际长度）。
            for j in range(len(b_poly)):
                c, d = b_poly[j], b_poly[(j + 1) % len(b_poly)]
                cdtol = tol * max(
                    1.0,
                    edge_len,
                    abs(d[0] - c[0]) + abs(d[1] - c[1]),
                )
                if abs(_cross(a, b, c)) > cdtol or abs(_cross(a, b, d)) > cdtol:
                    continue
                if abs(abx) >= abs(aby):
                    tc = (c[0] - a[0]) / abx if abx else 0.0
                    td = (d[0] - a[0]) / abx if abx else 0.0
                else:
                    tc = (c[1] - a[1]) / aby
                    td = (d[1] - a[1]) / aby
                lo = max(0.0, min(tc, td))
                hi = min(1.0, max(tc, td))
                # 实际重叠长度需严格为正（大于尺度相关容差）。
                if (hi - lo) * edge_len > tol:
                    return True
        return False

    @staticmethod
    def _is_simple_polygon(poly):
        n = len(poly)
        tol = _eps(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            for j in range(i + 1, n):
                if j == (i + 1) % n or i == (j + 1) % n:
                    continue
                c, d = poly[j], poly[(j + 1) % n]
                if _proper_inter(a, b, c, d, tol) is not None:
                    return False
        return True
