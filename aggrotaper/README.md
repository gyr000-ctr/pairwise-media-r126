# aggrotaper

## 题面（可直接粘贴）

仇恨锥（扇形判定 + 距离分档 + 权重归一）。约束：必须用角度锥 + 距离分档判定目标威胁度，威胁度与逐点暴力计算 ≤1e-9；锥外目标威胁度必须为 0（逐点可测）；距离分档必须连续且分档边界处权重不跳变（≤1e-6）；同威胁度按加入序稳定；10 万次求值不超过 400 ms；非法锥角与非法分档边界可区分报错。 工作目录为仓库内的 aggrotaper/。 验收：cd aggrotaper && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd aggrotaper && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
