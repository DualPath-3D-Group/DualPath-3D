# DualPath-3D 阶段二 · 成员 C 交付包

> **公开仓库版边界**：本目录保留 C 的源码、配置、文档和聚合指标；病例
> `data/processed/*.npz`、B 的预测 mask、逐病例实例与 FDI 产物、模型权重及由
> 病例生成的图片不在公开仓库内。完整本地数据恢复方式见仓库根目录
> `docs/数据与模型边界.md`。
>
> **数字消歧**：本 README 的 `0.7108 / 233/311 / 2.889 mm` 是 C 在 B
> 二分类 mask 上单独运行几何阶段的成绩；最终交付配置是“D 融合 mask + seed
> 编号”，权威数字为 `0.7112 / 231/311 / 2.883 mm`。两行都成立，不能混用。

> **本包 vn（seed 版）取代此前 0.6015 版（y_rank 端到端），旧版数字作废。**
> 引用数字请以本 README 第 2 节为准；`number` 默认已是 `seed`（vn 版起），
> 解包不改任何配置跑出来的就是 `dice_macro 0.7108` 这一档，不是旧的 0.6983。

阶段一给出「哪些顶点是牙」，本交付包负责把它变成**一颗一颗带 FDI 编号的牙**：
连通域实例化 → 每颗牙一个块 → 质心沿牙弓弧长排序 → 上下颌/左右判定 →
几何规则分配 FDI（11–48）→ 邻接递增补第三磨牙。

- 输入：B 的阶段二产物 `第二阶段/DualPath3D__B/results/mask_fast_binary/<pid>_mask.npz`（顶点级 bool mask）
- 输出：每个病例一份 `labels`（FDI）+ `instances`（实例号）+ `fdi.json`（逐牙块几何信息）
- 约束：**纯几何、零训练、零 GPU**，只用 numpy + heapq，单例 0.06 s

## 1. 四项任务与交付物

文档（`第二阶段DualPath3D.docx` 表 3）给 C 的任务：**连通域实例化脚本 / 几何FDI编号+第三磨牙规则 / 传统区域生长对照baseline / 补图**。

| 任务 | 交付物 | 说明 |
| --- | --- | --- |
| ① 连通域实例化脚本 | [dp3d_c/graph.py](dp3d_c/graph.py)、[dp3d_c/instances.py](dp3d_c/instances.py)、[dp3d_c/pipeline.py](dp3d_c/pipeline.py)、[scripts/run_stage2.py](scripts/run_stage2.py) | 牙龈缘测地距离场 GDT → 每颗牙一个种子 → 测地 Voronoi 切块 → 飞地清理；每颗牙严格是一个连通块 |
| ② 几何FDI编号 + 第三磨牙规则 | [dp3d_c/fdi.py](dp3d_c/fdi.py)、[dp3d_c/arch.py](dp3d_c/arch.py) | 弧长排序 + 邻接递增（缺牙跳位）+ 上下文感知的第三磨牙判据 `sb` |
| ③ 传统区域生长 baseline | [dp3d_c/regiongrow.py](dp3d_c/regiongrow.py)、[scripts/evaluate.py](scripts/evaluate.py) | 法向 + 二面角门限的标记控制区域生长，种子与主流程完全相同（干净消融） |
| ④ 补图 | [scripts/make_figures.py](scripts/make_figures.py)、[docs/C_figures.md](docs/C_figures.md) | 8 张图：整块同色可视化、展开牙弓图、逐牙位编号正确率、消融、逐例对比、方法链路、失败类型、第三磨牙判据；公开仓库不附带病例派生图 |

## 2. 结果速览（官方指标，来自 A 的 `dp3d.eval.metrics`，未改写）

frozen_test = 24 例 / 311 颗 GT 牙；val = 12 例 / 155 颗 GT 牙。
**默认编号 = `seed`（vn 版起）**；`order` 是旧默认，保留作对照。

| 方法 | split | 牙齿召回 | dice_macro | dice_micro | hd95 (mm) | 单例耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| **C 主流程（seed 默认）** | frozen_test | **0.7492** (233/311) | **0.7108** | 0.9159 | **2.889** | 0.060 s |
| C 主流程（seed 默认） | val | 0.8000 (124/155) | 0.7360 | 0.9305 | 2.535 | 0.067 s |
| C 主流程（order，旧默认） | frozen_test | 0.7460 (232/311) | 0.6983 | 0.9159 | 3.008 | 0.060 s |
| C 主流程（order，旧默认） | val | 0.7935 (123/155) | 0.7304 | 0.9305 | 2.691 | 0.066 s |
| 区域生长（默认 45°/40°） | frozen_test | 0.6913 (215/311) | 0.6817 | 0.9159 | 3.071 | 0.08 s |
| 区域生长（val 调参 30°/20°） | frozen_test | 0.6849 (213/311) | 0.6830 | 0.9159 | 3.052 | 0.08 s |
| 区域生长（默认 45°/40°） | val | 0.7548 (117/155) | 0.6824 | 0.9305 | 3.192 | 0.09 s |
| 区域生长（val 调参 30°/20°） | val | 0.7677 (119/155) | 0.7042 | 0.9305 | 3.012 | 0.08 s |

seed 默认比 order 默认在 frozen_test 上 dice_macro **+0.0125**（0.6983 → 0.7108）、
hd95 −0.12 mm，且 `gap_f` 四个取值（1.45/1.55/1.70/1.85）结果逐位相同（A 侧已
实测），是无风险切换。主流程在 frozen_test 上比最好的 baseline 高 **+5.5 个召点**
（0.7492 vs 0.6913）。

**纯编号正确率**（只算「切对了的牙」里编号对不对，`scripts/fdi_accuracy.py`）：

| 方法 | frozen_test | val |
| --- | --- | --- |
| C 主流程（seed） | 233/265 = **0.8792** | 124/129 = **0.9612** |
| C 主流程（order） | 232/265 = 0.8755 | 123/129 = 0.9535 |
| 区域生长 baseline | 213/240 = 0.8875 | 119/125 = 0.9520 |

即：编号规则本身已经接近上限（85%+ 的目标在「切对了」的前提下达成），
剩下的差距全在**切**上。收尾分工卡 C-1 对切分层的调优已做完整对照，
结论是**切分层当前不可解**（欠切集中在磨牙区，根因是弧长坐标压窄磨牙），
详见 [docs/C_cut_tune.md](docs/C_cut_tune.md)。

## 3. 方法一句话

> 牙冠在牙龈缘以上「离边缘越远越靠近牙心」。在 mask 网格上从牙龈缘跑一次
> 测地 Dijkstra 得到高度场 GDT，牙心是峰、牙缝是鞍点；按牙位先验给每颗牙
> 播一个种子，多源 Dijkstra 让每个顶点归给测地最近的种子（测地 Voronoi），
> 单元边界天然落在牙缝上；最后按单元质心的弧长次序编 FDI。

## 4. 快速开始

```powershell
# 依赖：numpy（matplotlib 仅画图需要）
pip install -r requirements.txt

# 1) 单例推理（写出 labels / instances / fdi.json）
python scripts/run_stage2.py --split frozen_test

# 2) 评测（官方指标）
python scripts/evaluate.py --split frozen_test -v
python scripts/evaluate.py --split frozen_test --method regiongrow

# 3) 消融表
python scripts/ablation.py --split frozen_test --csv results/ablation_frozen_test.csv

# 4) 编号正确率 / 召回上界 / 失败案例 / 图
python scripts/fdi_accuracy.py --split frozen_test
python scripts/ceiling_analysis.py --split frozen_test
python scripts/failure_cases.py --split frozen_test
python scripts/make_figures.py
```

数据路径默认指向本最终交付包中的同级目录 `../B_fastpath`，可用环境变量
`DP3D_B_ROOT` 覆盖。公开仓库默认不附带上述数据与 mask。
所有命令都在本包根目录执行。

## 5. 目录结构

```
DualPath3D__C/
├── README.md                 本文件
├── 交接包说明.md              给 A/D 的接口说明与后续建议
├── 文件清单.txt               逐文件清单
├── requirements.txt
├── configs/stage2.json       最终配置（与 pipeline.DEFAULT 一致）
├── dp3d_c/                   算法库（import dp3d_c）
│   ├── io.py                 路径与数据读取（复用 B 的资产，不拷贝大数据）
│   ├── graph.py              CSR 邻接、GDT、测地 Voronoi、连通域清理
│   ├── arch.py               牙弓弧长坐标、牙位先验、存在性判据、有序 DP 匹配
│   ├── instances.py          种子选取、种子收敛、单元清理、碎块合并
│   ├── fdi.py                FDI 编号（三种）+ 第三磨牙规则
│   ├── regiongrow.py         传统区域生长 baseline
│   └── pipeline.py           主流程编排（唯一对外入口 segment_case）
├── scripts/                  命令行入口（评测、消融、画图、失败分析）
├── results/                  产物：mask_inst/ fdi/ 图/ 表/ 失败案例库
└── docs/                     计划、执行报告、交接、图说、负结果
```

## 6. 文档索引

| 文档 | 内容 |
| --- | --- |
| [docs/plan_taskC.md](docs/plan_taskC.md) | 任务拆解、验收标准、里程碑、风险 |
| [docs/C_execution.md](docs/C_execution.md) | **主报告**：方法、公式、全部实验表、失败归因 |
| [docs/C_cut_tune.md](docs/C_cut_tune.md) | **收尾 C-1**：切分层调优四旋钮对照 + 「当前不可解」结论 |
| [docs/C_handover.md](docs/C_handover.md) | 交接：接口契约、复现步骤、已知限制、后续 3 条建议 |
| [docs/C_figures.md](docs/C_figures.md) | 8 张图的读法与数据来源 |
| [docs/negative_results.md](docs/negative_results.md) | 试过但失败的做法及原因（watershed、边界吸附、纯连通域、dice_micro 收缩…） |

## 7. 诚实的结论边界

- 文档目标（召回 0.95 / dice_micro 0.93 / FDI 85%）**没有全部达成**：召回 0.749、
  dice_micro 0.9159（= B 的 mask 原样）。原因与量化上界见
  [docs/C_execution.md](docs/C_execution.md) 第 6 节，一句话：
  C 的输出是 B mask 的子集，mask 本身的 precision 只有 0.898、逐牙覆盖中位数 0.964，
  单靠几何切块无法凭空补回 B 漏掉的牙冠；编号正确率 0.8792 已不是瓶颈。
- 文档问题 #4（第三磨牙漏检）**没有真正解决**：val 里 0 颗、frozen_test 里 3 颗
  GT 第三磨牙，规则只开出 1 个第 8 位且 IoU 仍不足 0.5。见执行报告 §4.3.1。
- 收尾 C-1（切分层调优）**结论为「当前不可解」**：seed_cap / seed_mode / band_w /
  min_frac 四个旋钮都扫完，没有一个能在 frozen 上同时做到 dice_macro ≥0.7150 且
  碎片 ≤40。欠切集中在磨牙区，根因是弧长坐标压窄磨牙，需换坐标系（见
  [docs/C_cut_tune.md](docs/C_cut_tune.md)）。
- 收尾 C-2（seed 默认）是唯一稳定正收益：dice_macro frozen 0.6983 → 0.7108、
  val 0.7304 → 0.7360，且 gap_f 四取值逐位相同，零风险。
- 真正的强项：**同一份 mask 上，比传统区域生长多 5.5 个召回点**，而且参数在
  跨集时不抖（region growing 调参后反向掉点）。
- 视觉要求「每颗牙整块同色、边界干净」已满足（fig01/fig02），逐面着色、无杂点。
