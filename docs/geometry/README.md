# 几何实例与 FDI

几何阶段把语义 mask 转为逐牙实例，并完成 FDI 编号。核心链路是牙龈缘测地距离场、受控播种、多源测地 Voronoi、飞地清理、牙弓弧长排序和邻接编号。

## 关键材料

| 文件 | 内容 |
| --- | --- |
| [report.md](report.md) | 主报告、公式、实验与失败归因 |
| [cut-tuning.md](cut-tuning.md) | 切分层调参和“当前不可解”结论 |
| [negative-results.md](negative-results.md) | 已排除算法路线 |
| [module-handover.md](module-handover.md) | 接口与已知限制 |
| [figures.md](figures.md) | 报告图说明 |
| `../provenance/legacy-geometry-overview.txt` | 原始交付包说明，保留作版本证据 |

## 阶段结果

在语义快路二分类 mask 上单独运行几何阶段：

- `dice_macro = 0.7108`
- `dice_micro = 0.9159`
- `hd95 = 2.889 mm`
- `233 / 311` 颗牙命中
- 几何算法段约 `0.06 s/例`

最终产品如果使用融合 mask，主结果见 [../results.md](../results.md)。
