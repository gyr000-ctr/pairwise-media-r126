"""spawnband 核心 API（初始未实现，仅标准库）。"""


class SpawnBand:
    def __init__(self, r_in, r_out, sectors, seed):
        """构造"""
        raise NotImplementedError

    def weights(self):
        """扇区权重"""
        raise NotImplementedError

    def sample(self, n):
        """采样"""
        raise NotImplementedError
