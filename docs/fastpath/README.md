# 语义快路

语义快路负责判断“哪些顶点属于牙齿表面”。最终交付配置使用体素稀疏化、EdgeConv 局部点云网络、概率平滑和网格 MRF 精修，只输出 `{0, 1}`，不直接输出 FDI。

## 关键材料

| 文件 | 内容 |
| --- | --- |
| [design.md](design.md) | 稀疏化、网络、ROI、训练与实验设计 |
| [v3-results.md](v3-results.md) | 二分类最终结果 |
| [execution.md](execution.md) | 实现过程、验收与失败路线 |
| [module-handover.md](module-handover.md) | 接口、限制和复现说明 |
| [reproducibility.md](reproducibility.md) | 第二台机器复验记录 |
| `../provenance/legacy-fastpath-overview.txt` | 原始交付包说明，保留作版本证据 |

## 最终指标

- `dice_micro = 0.916193`
- 前景顶点召回 = `0.937875`
- `latency = 0.434819 s/例`
- 该阶段无 FDI 输出，牙位识别由几何阶段完成。
