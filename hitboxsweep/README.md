# hitboxsweep

## 题面（可直接粘贴）

扫掠命中盒（连续碰撞 + 时间排序 + 去重）。约束：必须做扫掠（连续）碰撞检测并按命中时间排序，命中时间与解析求交 ≤1e-9；同一目标多次命中必须只保留最早一次（去重，可测）；必须返回是否在时间窗内命中（可测）；起始已重叠必须命中时间为 0（可测）；1 万次扫掠不超过 600 ms；非法速度（零向量）与非法时间窗可区分报错。 工作目录为仓库内的 hitboxsweep/。 验收：cd hitboxsweep && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd hitboxsweep && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
