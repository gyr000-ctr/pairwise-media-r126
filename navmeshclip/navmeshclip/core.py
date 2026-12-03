"""navmeshclip 核心 API（初始未实现，仅标准库）。"""


class NavClip:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def clip(self, poly, cutter):
        """裁剪"""
        raise NotImplementedError

    def adjacency(self):
        """邻接"""
        raise NotImplementedError
