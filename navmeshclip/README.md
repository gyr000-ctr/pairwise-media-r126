# navmeshclip

## 题面（可直接粘贴）

导航网格裁剪（多边形布尔 + 连通性重建）。约束：必须用多边形裁剪做布尔差并按共享边重建邻接，裁剪后多边形面积之和与解析式 ≤1e-9；邻接必须由共享边判定且对称（逐对可测）；裁剪产生的孤立分量必须被剔除并标记（可测）；裁剪后必须仍为简单多边形（无自交，可测）；1 万多边形不超过 700 ms；非法裁剪多边形与非法顶点序可区分报错。 工作目录为仓库内的 navmeshclip/。 验收：cd navmeshclip && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd navmeshclip && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
