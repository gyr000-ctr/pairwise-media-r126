"""aggrotaper 核心 API（初始未实现，仅标准库）。"""


class AggroTaper:
    def __init__(self, cos_half, bands):
        """构造"""
        raise NotImplementedError

    def threat(self, p, d):
        """威胁度"""
        raise NotImplementedError

    def rank(self, targets):
        """排序"""
        raise NotImplementedError
