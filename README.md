# DualPath-3D

**从口内扫描网格到逐顶点 FDI 牙位标签的一体化三维感知系统。**

产品覆盖数据制备、语义牙齿分割、几何实例化、FDI 编号、统一评测和多方共诊交互演示。

---

## 产品一眼看懂

DualPath-3D 不是把牙颌简单分成“牙/牙龈”，而是回答：

> **这个三维网格顶点属于哪一颗牙，编号是多少？**

系统由“语义快路 + 几何慢路”组成。语义快路快速定位牙齿表面，几何慢路在网格上利用牙龈缘测地距离、牙弓先验与牙位约束，把相互粘连的牙齿切成实例并分配 FDI 编号。

## 最终成绩

冻结测试集：**24 个单颌病例 / 311 颗 GT 牙**。最终交付配置为“融合 mask + seed 编号”。

| 指标 | 结果 | 说明 |
| --- | ---: | --- |
| Dice macro | **0.7112** | 逐牙 Dice 后平均，缺牙记 0 |
| Dice micro | **0.9159** | 牙齿顶点整体二分类 Dice |
| HD95 | **2.883 mm** | 逐牙表面距离 |
| 逐牙命中 | **231 / 311** | 同 FDI 且 IoU ≥ 0.5 |
| 算法段耗时 | **0.0565 s/例** | mask 已给定时的几何与编号 |
| 端到端耗时 | **1.2296 s/例** | 含读盘、推理、几何、融合与写盘 |

### 语义概率 + MRF + 窄带图割（E6，当前最好成绩）

`docs/chain-cut.md`。在语义 32 类概率上先跑项目原生 MRF（β=0.8），再在牙-牙窄带内做 α-expansion 图割：

| 指标 | MRF 基线 | **E6** | 变化 |
| --- | ---: | ---: | ---: |
| Dice macro | 0.744834 | **0.749536** | +0.0047 |
| Dice micro | 0.916289 | 0.915638 | −0.0007 |
| HD95 | 2.499 mm | **2.483 mm** | −0.016 |
| 逐牙命中 | 269 / 311 | **270 / 311** | +1 |
| 窄带外越权 | — | **0** | — |

```bash
pip install pymaxflow
python scripts/run_chain_cut.py --tau 0.84 --json results/final/metrics_chain_cut.json
```

`tau=0.84` 是病例级路由阈值（判据只用概率、不读 GT），须在 val 上复定后冻结；敏感性见 `docs/chain-cut.md §4`。

### 结果真正说明了什么

| 诊断 | 数值 | 产品含义 |
| --- | ---: | --- |
| 命中 | 231 颗 | 切对且编号正确 |
| 编号错位 | 31 颗 | 实例已经切出，但 FDI 错了 |
| 欠切 / 粘连 | 49 颗 | 当前主要瓶颈 |
| 溢牙龈 / 完全漏切 | 0 / 0 颗 | 不是粗粒度漏检问题 |
| 融合操作面 | 约 215 顶点 / 0.2% | 结果层融合增益很弱，仅 `+0.0061` |

核心结论：**剩余提升空间主要来自邻牙切分，而不是继续堆叠融合规则。**

## 部分实验结果

以下数字均来自冻结测试集，任务边界不同，因此分开列出：

| 实验流程 | 输入 / 输出 | Dice macro | Dice micro | HD95 | 牙位召回 | 耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 语义快路，交付配置 | 网格 → 牙/龈 mask | 不适用 | 0.916193 | 不适用 | 前景顶点召回 0.937875 | 0.434819 s |
| 语义快路，33 类研究态 | 网格 → 逐点 FDI | 0.744834 | 0.916289 | 2.499 mm | 0.822548（macro） | 0.305073 s |
| 几何阶段 | 语义 mask → 实例 + FDI | 0.7108 | 0.9159 | 2.889 mm | 233 / 311 | 0.060 s |
| **最终交付配置** | 融合 mask → 实例 + FDI | **0.7112** | **0.9159** | **2.883 mm** | **231 / 311** | **0.0565 s** |

最终端到端墙钟为 **1.2296 s/例**。语义快路的“前景顶点召回”不能与逐牙 FDI 召回直接比较。

### 结果解释

| 诊断项 | 结果 |
| --- | ---: |
| 命中：切对且编号正确 | 231 / 311 |
| 编号错位：切对但 FDI 错误 | 31 |
| 欠切 / 粘连 | 49 |
| 溢牙龈 | 0 |
| 完全漏切 | 0 |

主要瓶颈是邻牙切分，不是继续增加融合规则。

## 快速开始

### 立即体验演示

Windows 下双击仓库根目录的 `打开演示.cmd`，或直接打开：

```text
demo/index.html
```

页面是零依赖、离线可用的三方共诊产品原型，不需要安装 Python。

### 核验当前交付

```powershell
& .\scripts\verify_product.ps1
```

### 运行完整算法链路

数据和权重恢复后：

```powershell
python -m pip install -r requirements.txt
python scripts\check_env.py

# 1. 从原始数据生成统一网格与患者级 split
python scripts\prepare_data.py --config configs\data.yaml

# 2. 训练语义快路（已有正式权重时可跳过）
python scripts\train_fast.py --config configs\fastpath_binary.yaml

# 3~5. 一条命令完成推理、几何编号与评测
python scripts\run_pipeline.py --split frozen
```

单独运行各阶段：

```powershell
python scripts\infer_fast.py --config configs\fastpath_binary.yaml --split frozen
python scripts\run_geometry.py --split frozen_test
python scripts\evaluate_geometry.py --split frozen_test -v
```

> 公开仓库不包含 Teeth3DS 数据本体、病例预测 mask、模型权重和病例派生的 3D viewer 数据。原因与恢复步骤见 [数据与许可](docs/data-and-models.md)。

## 为什么它是一套完整产品

| 能力 | 实现 |
| --- | --- |
| 数据治理 | 患者级划分、泄漏检查、确定性数据制备、来源台账 |
| 语义感知 | 稀疏体素 + EdgeConv，输出牙齿/牙龈 mask |
| 几何结构化 | 牙龈缘 GDT、测地 Voronoi、飞地清理、牙弓坐标 |
| FDI 决策 | 播种带、存在性判据、弧长排序、邻接递增、第三磨牙规则 |
| 质量保障 | 唯一指标实现、消融、上界分析、失败案例、耗时口径 |
| 产品体验 | 离线交互演示、答辩脚本、数字来源统一 |

## 目录

```text
.
├── src/dualpath3d/          统一 Python 包
│   ├── data/                数据读取与 split
│   ├── eval/                全项目唯一指标实现
│   ├── fastpath/            语义快路
│   └── geometry/            几何实例化与 FDI
├── scripts/                 所有命令入口
├── configs/                 数据、快速推理、评测、几何配置
├── data/                    split 与数据来源台账
├── results/                 final / fastpath / geometry / evidence
├── docs/                    架构、结果、复现、限制、证据
├── demo/                    ConsultLink 交互原型
├── index.html               静态产品展示页
└── pyproject.toml           可安装的 Python 包
```

## 文档导航

| 想了解 | 阅读 |
| --- | --- |
| 系统如何工作 | [系统设计](docs/architecture.md) |
| 每个数字如何得到 | [结果与评测](docs/results.md) |
| 如何训练和部署 | [复现指南](docs/reproduction.md) |
| 系统边界在哪里 | [限制与后续](docs/limitations.md) |
| 原始 A/B/C/D 交付如何汇入 | [来源与版本](docs/provenance.md) |
| 全部文件入口 | [产品地图](docs/product-map.md) |

## 工程原则

- **单一指标实现**：所有评测走 `src/dualpath3d/eval/metrics.py`。
- **单一数字源**：最终结果只引用 `results/final/metrics_frozen_seed.json`。
- **算法与产品同名**：源码、配置、结果和演示均使用产品级命名。
- **失败也交付**：负结果、上界分析和错误结构均保留在 `docs/evidence/`。
- **许可优先**：代码与文档公开，第三方病例数据不随仓库分发。

## 数据与引用

数据来自 **Teeth3DS / 3DTeethSeg'22**。使用和引用请遵守官方许可；项目不再分发原始或处理后的患者病例文件。

## 版权与来源

本项目由四人课程小组共同完成。当前仓库已将原 A/B/C/D 四条工作线整合为一个产品，版本映射和原始交付边界保存在 [docs/provenance.md](docs/provenance.md)。
