# 产品地图

## 首页与演示

| 路径 | 内容 |
| --- | --- |
| `README.md` | GitHub 产品首页 |
| `index.html` | 静态产品首页，内嵌演示视频、核心结果、平台入口与交付物链接 |
| `demo/DualPath-3D-Demo.mp4` | 91 秒原始演示视频，可直接播放与下载 |
| `demo/DualPath-3D-demo-poster.jpg` | 视频封面 |
| `platform/index.html` | 六页一体化离线平台 |
| `platform/launcher.py` | 本地 HTTP 服务启动器，支持会诊多席位同步 |
| `DualPath3D演示.exe` | Windows 演示启动器 |
| `打开演示.cmd` | Windows 快捷启动入口 |

## 报告与演示文稿

| 路径 | 内容 |
| --- | --- |
| `reports/DualPath-3D_Final_Report.pdf` | 最终报告 PDF |
| `reports/DualPath-3D_Final_Report.docx` | 最终报告 Word 版本 |
| `reports/DualPath-3D_Final_Report_v2.pdf` | 兼容旧文件名的报告副本 |
| `reports/DualPath-3D_Defense_Deck.pptx` | 项目汇报 PPT，内含演示视频 |

## 算法源码

| 路径 | 内容 |
| --- | --- |
| `src/dualpath3d/data` | 网格读取、患者级划分与失败案例 |
| `src/dualpath3d/eval` | 统一指标实现 |
| `src/dualpath3d/fastpath` | 稀疏化、EdgeConv、ROI 与语义 mask |
| `src/dualpath3d/fusion` | E6 图割、标签适配与病例路由 |
| `src/dualpath3d/geometry` | GDT、Voronoi、实例化、FDI 与区域生长基线 |

## 命令入口

| 脚本 | 用途 |
| --- | --- |
| `scripts/check_env.py` | 环境自检 |
| `scripts/prepare_data.py` | 数据制备与患者级划分 |
| `scripts/train_fast.py` | 语义快路训练 |
| `scripts/infer_fast.py` | 语义快路推理 |
| `scripts/run_geometry.py` | 几何实例与 FDI |
| `scripts/evaluate_semantic.py` | 语义分割评测 |
| `scripts/evaluate_geometry.py` | 逐牙指标评测 |
| `scripts/run_chain_cut.py` | E6 与 MRF 同源对照 |
| `scripts/run_pipeline.py` | 一键执行推理、几何与评测 |
| `scripts/verify_product.ps1` | 产品完整性与数字核验 |
| `tools/official_metrics.py` | 官方 TLA / TIR / TSA / TIP 口径复算 |
| `tools/qc_geometry.py` | ASD、边界 F1 与逐牙几何体检 |
| `tools/arch_gaps.py` | 牙弓顺序、邻牙间距与牙弓宽度 |
| `tools/clinical_findings.py` | 基于真值标注与网格计算牙位完整性及邻接状态 |
| `tools/new_case_to_platform.py` | 将新病例转换为平台可导入格式 |

## 数据、权重与结果

| 路径 | 内容 |
| --- | --- |
| `data/processed/` | 120 例处理后数据：84 训练、12 验证、24 冻结测试 |
| `data/splits/` | 患者级划分与冻结测试集清单 |
| `checkpoints/` | 语义快路二分类与 33 类研究态权重 |
| `results/final/` | 最终冻结测试指标与逐例结果 |
| `results/fastpath/` | 语义快路指标、阈值扫描与耗时 |
| `results/geometry/` | 几何阶段指标、基线、消融与上界 |
| `results/evidence/` | 错误分类与编号修正逐例表 |

## 文档

| 路径 | 内容 |
| --- | --- |
| `docs/architecture.md` | 产品结构和数据流 |
| `docs/chain-cut.md` | E6 方法、结果与复现 |
| `docs/results.md` | 最终结果与阶段结果 |
| `docs/reproduction.md` | 环境、数据、训练、推理与评测 |
| `docs/data-and-models.md` | 数据、权重与目录结构 |
| `docs/data-license.md` | 来源、引用与许可 |
| `docs/limitations.md` | 限制与后续方向 |
| `docs/evidence/` | 指标来源、错误分析、消融与实验记录 |
| `docs/fastpath/` | 语义快路专题材料 |
| `docs/geometry/` | 几何实例与 FDI 专题材料 |
| `docs/consultlink/` | 多方会诊设计与演示说明 |
| `research/e6_20261211/` | E6 分析脚本、结果与图表 |
| `reports/` | 最终报告与汇报演示文稿 |

## 平台页面

| 页面 | 内容 |
| --- | --- |
| 概览 | 最终指标、逐例 Dice、方案对照、难度分布与官方口径复算 |
| 病例 | 24 例逐例明细、逐牙指标、筛选排序与报告导出 |
| 会诊 | 五席位房间、事件流、视角同步、确认单与 JSON 合并 |
| 三维查看 | 24 例真实网格、预测/真值/差异、咬合间隙与网格导出 |
| 方法与迭代 | 六步流程、关键参数、失败案例与方案演进 |
| 口径与来源 | 指标定义、来源文件、依赖关系与已知限制 |
