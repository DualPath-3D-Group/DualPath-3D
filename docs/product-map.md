# 产品地图

## 首页体验

| 文件 | 用途 |
| --- | --- |
| `README.md` | GitHub 产品首页 |
| `index.html` | 可离线打开的视觉产品页 |
| `demo/index.html` | ConsultLink 三方共诊交互原型 |

## 算法

| 路径 | 内容 |
| --- | --- |
| `src/dualpath3d/data` | 网格读取、split、失败案例 |
| `src/dualpath3d/eval` | 唯一指标实现 |
| `src/dualpath3d/fastpath` | 稀疏化、EdgeConv、ROI 与 mask |
| `src/dualpath3d/fusion` | E6图割、标签适配与病例路由 |
| `src/dualpath3d/geometry` | GDT、Voronoi、实例化、FDI、区域生长 baseline |

## 命令入口

| 脚本 | 用途 |
| --- | --- |
| `scripts/check_env.py` | 环境自检 |
| `scripts/prepare_data.py` | 数据制备与患者级划分 |
| `scripts/train_fast.py` | 语义快路训练 |
| `scripts/infer_fast.py` | 语义快路推理 |
| `scripts/run_geometry.py` | 几何实例与 FDI |
| `scripts/evaluate_semantic.py` | 语义分割评测 |
| `scripts/evaluate_geometry.py` | 最终逐牙指标评测 |
| `scripts/run_chain_cut.py` | E6与MRF同源对照 |
| `scripts/run_pipeline.py` | 一键执行推理、几何与评测 |
| `scripts/verify_product.ps1` | 产品完整性与数字核验 |

## 结果

| 路径 | 内容 |
| --- | --- |
| `results/final/` | 最终冻结测试数字与逐例结果 |
| `results/fastpath/` | 语义快路指标、阈值扫描和耗时 |
| `results/geometry/` | 几何阶段指标、基线、消融和上界 |
| `results/evidence/` | 错误分类与编号修正逐例表 |

## 文档

| 路径 | 内容 |
| --- | --- |
| `docs/architecture.md` | 产品结构和数据流 |
| `docs/chain-cut.md` | E6结果与复现 |
| `research/e6_20261211/` | 原始分析脚本、结果与图表 |
| `docs/results.md` | 主结果与阶段结果 |
| `docs/reproduction.md` | 复现步骤 |
| `docs/limitations.md` | 限制与后续方向 |
| `docs/evidence/` | 原始结果证据 |
| `docs/fastpath/` | 快路专题材料 |
| `docs/geometry/` | 几何专题材料 |
| `docs/consultlink/` | 展示与答辩材料 |
