"""hitboxsweep 核心 API（初始未实现，仅标准库）。"""


class HitboxSweep:
    def __init__(self, box, radius):
        """构造"""
        raise NotImplementedError

    def sweep(self, p0, v, t_max, targets):
        """扫掠"""
        raise NotImplementedError

    def hits(self):
        """命中列表"""
        raise NotImplementedError
