"""hitboxsweep 核心 API（扫掠/连续碰撞检测，仅标准库）。

运动圆形命中盒对一组静态圆形目标做扫掠（连续）碰撞检测：
- 解析求交（圆-圆扫掠，二次方程求根），命中时间精确；
- 命中按时间升序排序；
- 同一目标多次命中只保留最早一次（去重）；
- 起始已重叠的目标命中时间为 0；
- 每条命中带 within_window 标记，表示是否在时间窗 [0, t_max] 内；
- 非法速度（零向量）与非法时间窗使用可区分的异常类型报错。
"""

import math
from collections import namedtuple

__all__ = [
    "Hit",
    "HitboxSweep",
    "HitboxSweepError",
    "ZeroVelocityError",
    "InvalidTimeWindowError",
    "InvalidRadiusError",
    "InvalidGeometryError",
]

# 命中记录：目标下标、目标本身、命中时间、命中点（运动盒中心）、是否在时间窗内
Hit = namedtuple("Hit", ["index", "target", "time", "point", "within_window"])


class HitboxSweepError(ValueError):
    """所有参数非法错误的基类（本身是 ValueError）。"""


class ZeroVelocityError(HitboxSweepError):
    """速度为零向量（或含非有限分量）。"""


class InvalidTimeWindowError(HitboxSweepError):
    """时间窗非法（t_max 为负或非有限值）。"""


class InvalidRadiusError(HitboxSweepError):
    """半径非法（非正数或非有限值）。"""


class InvalidGeometryError(HitboxSweepError):
    """几何输入非法（坐标含 NaN/Inf 等）。"""


def _check_point(p, what):
    try:
        x, y = float(p[0]), float(p[1])
    except (TypeError, IndexError, ValueError) as exc:
        raise InvalidGeometryError("%s 必须是含两个数值的序列: %r" % (what, p)) from exc
    if not (math.isfinite(x) and math.isfinite(y)):
        raise InvalidGeometryError("%s 含非有限分量: %r" % (what, p))
    return x, y


def _check_radius(r, what):
    try:
        r = float(r)
    except (TypeError, ValueError) as exc:
        raise InvalidRadiusError("%s 必须是数值: %r" % (what, r)) from exc
    if not math.isfinite(r) or r <= 0.0:
        raise InvalidRadiusError("%s 必须为正的有限值: %r" % (what, r))
    return r


class HitboxSweep:
    """运动圆形命中盒的扫掠碰撞检测器。"""

    def __init__(self, box, radius):
        """box 为 (x, y) 初始中心，radius 为正的有限半径。"""
        self._box = _check_point(box, "box")
        self._radius = _check_radius(radius, "radius")
        self._hits = []

    def box(self):
        """返回初始中心 (x, y) 元组。"""
        return self._box

    def radius(self):
        """返回半径（float）。"""
        return self._radius

    def sweep(self, p0, v, t_max, targets):
        """从 p0 以速度 v 在 [0, t_max] 时间窗内扫掠，检测 targets。

        targets 为 ((cx, cy), radius) 序列。返回按命中时间升序的 Hit 列表，
        同一目标只保留最早一次命中，起始已重叠的目标命中时间为 0。
        结果同时可通过 hits() 获取。
        """
        px, py = _check_point(p0, "p0")
        vx, vy = _check_point(v, "v")
        if vx == 0.0 and vy == 0.0:
            raise ZeroVelocityError("速度为零向量，无法扫掠: %r" % (v,))
        try:
            t_max = float(t_max)
        except (TypeError, ValueError) as exc:
            raise InvalidTimeWindowError("t_max 必须是数值: %r" % (t_max,)) from exc
        if not math.isfinite(t_max) or t_max < 0.0:
            raise InvalidTimeWindowError("t_max 必须为非负有限值: %r" % (t_max,))

        a = vx * vx + vy * vy  # |v|^2 > 0

        best = {}  # 目标值 -> (time, index, target, point)，用于去重（保留最早）
        for index, target in enumerate(targets):
            try:
                center, tradius = target
            except (TypeError, ValueError) as exc:
                raise InvalidGeometryError("目标必须是 ((cx, cy), radius): %r" % (target,)) from exc
            cx, cy = _check_point(center, "target center")
            tradius = _check_radius(tradius, "target radius")

            big_r = self._radius + tradius
            dx = px - cx
            dy = py - cy
            c = dx * dx + dy * dy - big_r * big_r

            if c <= 0.0:
                # 起始已重叠（含恰好相切）：命中时间为 0
                t = 0.0
            else:
                b = 2.0 * (dx * vx + dy * vy)
                if b >= 0.0:
                    continue  # 正在远离，不会相交
                disc = b * b - 4.0 * a * c
                if disc < 0.0:
                    continue  # 轨迹不相交
                t = (-b - math.sqrt(disc)) / (2.0 * a)
                if t < 0.0:
                    t = 0.0

            within = t <= t_max
            if not within:
                continue  # 只报告时间窗内的命中

            key = (cx, cy, tradius)
            point = (px + vx * t, py + vy * t)
            prev = best.get(key)
            if prev is None or t < prev[0]:
                best[key] = (t, index, target, point)

        hits = [
            Hit(index=idx, target=tgt, time=t, point=pt, within_window=True)
            for (t, idx, tgt, pt) in sorted(best.values(), key=lambda e: (e[0], e[1]))
        ]
        self._hits = hits
        return list(hits)

    def hits(self):
        """返回最近一次 sweep 的命中列表（按命中时间升序）。"""
        return list(self._hits)
