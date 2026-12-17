# DualPath-3D

DualPath-3D 是面向口内扫描牙颌网格的逐顶点 FDI 牙位识别系统。系统输出每个顶点的牙齿实例与 FDI 编号，并提供离线结果浏览器、三维查看、多方会诊、完整评测和可复现的算法代码。

最终版本采用 **语义快路、MRF、几何实例、窄带图割与病例门控路由** 组成的双通路流程。

## 演示视频

[![DualPath-3D 演示视频](demo/DualPath-3D-demo-poster.jpg)](demo/DualPath-3D-Demo.mp4)

[播放或下载完整演示视频（MP4，约 91 秒）](demo/DualPath-3D-Demo.mp4)

视频为最终汇报 PPT 内嵌的原始演示视频，包含语义预览、误差复核、三维查看、指标结果和多角色会诊流程。

## 核心结果

冻结测试集包含 24 例、311 颗真值牙。最终交付链路为语义概率 → MRF → 牙–牙接触窄带图割 → 病例门控路由。

| 指标 | MRF 基线 | 最终链路 | 变化 |
| --- | ---: | ---: | ---: |
| Dice macro | 0.744834 | **0.749536** | +0.004702 |
| Dice micro | 0.916289 | 0.915638 | −0.000651 |
| HD95 | 2.499287 mm | **2.482843 mm** | −0.016444 mm |
| 同 FDI 且 IoU ≥ 0.5 命中 | 269 / 311 | **270 / 311** | +1 |

阈值 τ=0.84 属于探索性路由配置，仍需在验证集复核。各指标按实际结果分别报告。

## 一体化平台

最终平台是一个可离线运行的六页产品界面：

| 页面 | 内容 |
| --- | --- |
| 概览 | 最终指标、方案对照、牙列统计、难度分布和几何体检 |
| 病例 | 24 例逐例明细、排序筛选、报告导出和指标追溯 |
| 会诊 | 五席位会诊房间、真实事件流、视角同步、确认单和 JSON 合并 |
| 三维查看 | 24 例真实网格、预测/真值/差异/分区视图、咬合间隙、STL/PLY 导出 |
| 方法与迭代 | 六步算法流程、失败案例、方案演进和开源项目关系 |
| 口径与来源 | TIR、TSA、TLA、TIP、Dice、HD95、ASD 等指标的来源与定义 |

### 启动方式

Windows 可直接双击根目录的 `DualPath3D演示.exe`，或双击 `打开演示.cmd`。

使用 Python 启动本地服务：

```powershell
python platform\launcher.py
```

也可直接打开 `platform/index.html` 浏览离线页面。会诊多席位同步与部分在线状态使用 `launcher.py` 提供的本地 HTTP 地址。

静态产品首页为 `index.html`，包含演示视频、最终交付物和平台入口。

## 最终交付物

| 路径 | 内容 |
| --- | --- |
| `platform/` | 六页一体化离线平台 |
| `DualPath3D演示.exe` | Windows 演示启动器 |
| `reports/DualPath-3D_Final_Report.pdf` | 最终报告 PDF |
| `reports/DualPath-3D_Final_Report.docx` | 最终报告 Word 文档 |
| `reports/DualPath-3D_Final_Report_v2.pdf` | 兼容旧文件名的报告副本 |
| `reports/DualPath-3D_Defense_Deck.pptx` | 项目汇报 PPT，内含演示视频 |
| `demo/DualPath-3D-Demo.mp4` | 从最终汇报 PPT 提取的独立演示视频 |
| `data/processed/` | 120 例处理后数据，包含 84 训练、12 验证、24 冻结测试 |
| `checkpoints/` | 语义快路模型权重 |
| `tools/` | 新病例导入、官方口径复算、几何体检、牙弓间距与临床所见工具 |
| `results/` | 最终指标、逐例结果、消融与证据文件 |
| `src/dualpath3d/` | 数据、评测、快路、几何与融合算法包 |
| `scripts/` | 训练、推理、评测与结果复现入口 |

## 环境与复现

建议 Python 3.11。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts\check_env.py
```

运行最终 E6 链路：

```powershell
python scripts\run_chain_cut.py --no-cut --json results\reproduced\mrf_baseline.json
python scripts\run_chain_cut.py --tau 0.84 --json results\reproduced\chain_cut_tau084.json
```

运行完整推理、几何编号与评测：

```powershell
python scripts\run_pipeline.py --split frozen
```

更多细节见 [复现指南](docs/reproduction.md) 与 [E6 方法及证据](docs/chain-cut.md)。

## 文档索引

| 主题 | 文档 |
| --- | --- |
| 系统结构 | [docs/architecture.md](docs/architecture.md) |
| 最终与历史结果 | [docs/results.md](docs/results.md) |
| E6 方法与复现 | [docs/chain-cut.md](docs/chain-cut.md) |
| 数据、权重与目录 | [docs/data-and-models.md](docs/data-and-models.md) |
| 来源与许可 | [docs/data-license.md](docs/data-license.md) |
| 限制与后续 | [docs/limitations.md](docs/limitations.md) |
| 多方会诊 | [docs/consultlink/](docs/consultlink/) |
| 产品文件地图 | [docs/product-map.md](docs/product-map.md) |
| 结果证据 | [docs/evidence/](docs/evidence/) |

## 数据来源与引用

项目主数据为 **Teeth3DS / 3DTeethSeg'22**，原始数据集许可为 **CC BY-NC-ND 4.0**。本仓库公开提供项目代码、文档、模型权重、处理后病例数据、评测结果和演示产物，供产品展示、评测与复现使用。原始 Teeth3DS 数据集及大型中间文件不在仓库内。

引用数据集使用带版本号的文献：

> Teeth3Ds+: An Extended Benchmark for Intra-oral 3D Scans Analysis
>
> arXiv:2305.18277
>
> https://arxiv.org/pdf/2305.18277

第三方数据权利归原发布方所有，详细来源与使用说明见 [docs/data-license.md](docs/data-license.md)。

## 项目来源

项目由四人小组共同完成。数据与评测、语义快路、几何实例与 FDI 编号、融合与产品体验四条工作线已整合为统一产品，版本映射见 [docs/provenance.md](docs/provenance.md)。
