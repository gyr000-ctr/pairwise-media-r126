# coverpeel

## 题面（可直接粘贴）

掩体剥离（凸壳层次 + 逐层剔除）。约束：必须对掩体点集做逐层凸壳剥离并记录层次，每层点集必须是其凸壳顶点且面积随层数单调不增（可测）；剥离层数与解析式 ≤1e-12；全部点必须恰好属于一层（无漏无重，可测）；单点时该层面积为 0；1 万点不超过 600 ms；非法点数与非法共线输入可区分报错。 工作目录为仓库内的 coverpeel/。 验收：cd coverpeel && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd coverpeel && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
