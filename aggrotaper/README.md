# aggrotaper

## 题面（可直接粘贴）

仇恨锥（扇形判定 + 距离分档 + 权重归一）。约束：必须用角度锥 + 距离分档判定目标威胁度，威胁度与逐点暴力计算 ≤1e-9；锥外目标威胁度必须为 0（逐点可测）；距离分档必须连续且分档边界处权重不跳变（≤1e-6）；同威胁度按加入序稳定；10 万次求值不超过 400 ms；非法锥角与非法分档边界可区分报错。 工作目录为仓库内的 aggrotaper/。 验收：cd aggrotaper && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd aggrotaper && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现状态

已实现，`python -m pytest tests -q` 共 48 passed（原 15 个契约用例 + 33 个全约束用例）。

核心设计（`aggrotaper/core.py`，仅用 `math`/`bisect`）：

- **角度锥（扇形判定）**：锥轴固定 +x，半角 α 由 `cos_half = cos α` 给定；
  方向向量归一化后点积判定 `p·(1,0)/|p| >= cos_half`，与 `atan2` 逐点
  暴力式代数等价（10 万组随机用例最大偏差 1.1e-16，要求 ≤1e-9）；
  **锥外目标严格返回 `0.0`**（全平面网格逐点可测）；
- **距离分档 + 权重归一**：断点把距离轴切成连续档，各档原始权重按
  几何衰减 `2^-i` 后归一化（`math.fsum` + 残差修正，和恒为 1.0），
  近档权重严格大于远档；
- **连续不跳变**：相邻断点间线性插值，边界处左右极限相等，实测最大
  跳变约 5.7e-13（要求 ≤1e-6）；末断点之外为常数尾；
- **稳定排序**：`rank` 按威胁度降序做稳定排序，同威胁度严格保持加入序；
  支持 `(id, point)` 与 `(id, point, distance)` 两种目标形式，不改入参；
- **性能**：10 万次 `threat` 求值实测约 30 ms（预算 400 ms，余量约 13 倍）；
- **可区分异常**：`InvalidConeAngleError`（非法锥角）与
  `InvalidBandError`（非法分档：空/逆序/重复/非正/NaN/无穷/非数值）
  互不混淆，另有 `InvalidTargetError`（零向量/NaN/负距离等），
  均继承 `AggroTaperError` 与 `ValueError`。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
