# 系统架构

## 1. 产品边界

输入：单颌口内扫描三角网格，包含顶点、面片、逐顶点 FDI 标签和实例标签。

输出：

- `mask`：每个顶点是否属于牙齿；
- `instances`：逐顶点牙齿实例；
- `labels`：逐顶点 FDI 编号，0 表示牙龈；
- 每颗牙的顶点数、质心、弧长位置和置信信息；
- 与 GT 对齐的 Dice、HD95、牙位召回和错误类型。

系统不是自动诊断工具。它输出结构化牙位感知结果，供医生、专家和患者复核。

## 2. 两通路设计

### 语义快路

1. 从原始网格选取约 2560 个稀疏点；
2. 构建局部 EdgeConv 图；
3. 预测每个点属于牙齿或牙龈；
4. 上采样回原网格，执行概率平滑和 MRF 精修；
5. 输出语义 mask、ROI 和逐例耗时。

语义快路负责“哪些区域是牙”，不负责最终 FDI 身份。

### 几何慢路

1. 从 mask 边界识别牙龈缘；
2. 运行测地 Dijkstra，构建牙龈缘距离场 GDT；
3. 将牙冠展开到牙弓弧长坐标；
4. 按牙位先验生成播种带与存在性判断；
5. 多源测地 Voronoi 将牙面分成互不重叠的实例；
6. 清理飞地并合并碎片；
7. 按弧长、左右半弓和邻接关系分配 FDI；
8. 对第三磨牙使用上下文判据，避免远端整排错位。

几何慢路负责“同一颗牙的表面在哪里”和“它是哪一颗牙”。

## 3. 阶段输入与输出

| 阶段 | 输入 | 输出 |
| --- | --- | --- |
| 数据制备 | `data/raw` | `data/processed/<pid>.npz`、`data/splits/patient_split.json` |
| 语义推理 | 处理后网格与权重 | `results/fastpath/masks/<pid>_mask.npz`、`results/fastpath/roi/<pid>_roi.json` |
| 几何编号 | 语义 mask 与 GT 网格 | `results/geometry/mask_inst/<pid>_inst.npz`、`results/geometry/fdi/<pid>_fdi.json` |
| 统一评测 | 预测实例与 GT | `results/geometry/metrics_*.json` |

## 4. 关键设计选择

| 选择 | 原因 |
| --- | --- |
| 患者级 split | 同一患者上下颌高度相关，按样本划分会造成泄漏 |
| 先语义、后实例 | 快路适合大面积语义，几何阶段负责结构约束 |
| 测地距离而非欧氏距离 | 相邻牙冠中心可能比同一颗牙两端更近，需要跨牙缝保持高代价 |
| 每颗牙一个受控种子 | 比贪心地取 GDT 峰更稳定，避免一牙多种子 |
| seed 编号作为最终配置 | val 与 frozen 同向改善，替代易受噪声影响的间距规则 |
| 单一指标实现 | 防止不同成员各写一套定义 |

## 5. 模块接口

```python
from dualpath3d.geometry import pipeline

result = pipeline.segment_case("case_id")

result["pred_lab"]    # (N,) FDI，0 表示牙龈
result["pred_inst"]   # (N,) 实例，0 表示牙龈
result["v"]           # 顶点
result["lab"]         # GT FDI
result["ginst"]       # GT 实例
```

详细实现见：

- [fastpath/design.md](fastpath/design.md)
- [geometry/report.md](geometry/report.md)

## 6. E6研究链路（2026-12-11）

原第2节为旧版二分类mask与几何编号产品。新增研究链路直接消费语义牙位概率与原生MRF的FDI标签，在牙–牙接触窄带融合几何代价，不从二分类mask重新猜编号。入口 `fusion.chain.apply_chain()`；显式对齐颌别与标签空间。路由只看概率，但τ=0.84待val复核。详见 [chain-cut.md](chain-cut.md)。
