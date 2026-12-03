# spawnband

## 题面（可直接粘贴）

刷怪带（扇区反馈 + 最小间距 + 拒绝回退）。约束：必须用环形带与角度扇区，并按占用反馈动态调整扇区权重，权重和恒为 1（≤1e-12）且反馈后权重单调向低占用扇区倾斜（可测）；采样点必须在环带内且两两间距不小于最小间距（逐对可测）；拒绝采样超过上限时必须回退到确定性格子采样（可测）；扇区数增加时角度分布更均匀（卡方通过）；10 万次采样不超过 600 ms；非法半径与非法最小间距可区分报错。 工作目录为仓库内的 spawnband/。 验收：cd spawnband && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd spawnband && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现状态

已实现，`python -m pytest tests -q` 共 52 passed（原 15 个契约用例 + 37 个全约束用例）。

核心设计（`spawnband/core.py`，仅用 `math`/`random`/`bisect`）：

- **环形带 + 角度扇区**：半径按环带面积均匀采样（`r=sqrt(U*(r_out²-r_in²)+r_in²)`），
  角度在按权重选中的扇区内连续均匀采样；
- **占用反馈权重**：`w_i ∝ 1/(1+occ_i)` 归一化，残差修正保证和恒为 1
  （误差 0），权重对占用度严格单调（低占用扇区权重更高）；
  支持占用向量、单点 `observe`、点坐标列表三种反馈形式；
- **最小间距**：空间哈希（格边长 = spacing）均摊 O(n) 拒绝采样，逐对可测；
- **拒绝回退**：尝试超上限或连续 200 次被拒即熔断，回退到与随机数无关的
  确定性笛卡尔格子（与环带求交，扫描顺序固定，逐位可复现）；随机阶段采用
  自适应预算，请求越接近容量上限越给格子让路；
- **卡方**：扇区内连续均匀角度，扇区数增加时角度分布始终通过均匀性检验；
- **性能**：10 万次采样实测约 20 ms（预算 600 ms）；
- **可区分异常**：`InvalidRadiusError` / `InvalidSpacingError` /
  `InvalidSectorError` / `InvalidCountError` / `InsufficientSpaceError`，
  均继承 `SpawnBandError` 与 `ValueError`。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
