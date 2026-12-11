# E6：语义概率、MRF 与窄带图割

更新：2026-12-11。本次整合核验成员1交付的结果文件，未重新运行24例模型推理。

## 方法与状态

语义牙位概率 → 原生MRF（β=0.8）→ 牙–牙接触窄带α-expansion → 可选病例路由。

**τ=0.84仍是探索性结果，待val复核。** 路由判据只读概率、不读GT，但阈值敏感性已在frozen上查看，不能声称阈值已冻结并完成独立盲测。

- `scripts/run_chain_cut.py`：加载检查点、预测与MRF，再调用图割。
- `fusion.chain.apply_chain()`：消费网格、概率、初始FDI、颌别，不接收GT。
- `pipeline.py / graphcut.py / mesh.py`：接触带、几何二元代价、α-expansion与孤岛回滚。
- 图割参数按交付记录继承成员2的val选择：`band_mode=contact`、`band_rings=1`、`lam=12`、`sigma_n_deg=40`。完整值见 `DEFAULT_CUT`，本次未调参。

### 标签空间

交付说明的检查点为32类；`prob33`是33列兼容容器，不能用容器宽度代表检查点类别数。

`tooth_index`共用列：上颌11..18 / 下颌41..48 → 1..8；上颌21..28 / 下颌31..38 → 9..16。0是牙龈，17..32不用于该映射。**37与47并不同列**，解码必须带颌别，不能简单“下颌+20”。

主链按颌别选概率列，再转为本颌0..16的一一对应空间，图割后无损回推FDI。本次修复公开反向转换辅助函数；主链本地映射、图割参数和已交付结果文件保持原样。

### 保护与路由

图割只更新接触窄带，`fragment_guard`回滚新孤岛。交付24例的窄带外改动 `violations` 合计为0。

`bad_ratio`是在候选改动点中，新标签概率低于旧标签概率的比例；超过τ就整例退回MRF。`route_tau=None`不路由。“不读GT”与“阈值没有看过测试集”必须分别说明。

## 仓库口径：24例、311颗GT牙

| 指标 | MRF（不图割） | E6 + τ=0.84 | 差值 |
| --- | ---: | ---: | ---: |
| Dice macro | 0.744834 | 0.749536 | +0.004702 |
| 前景 Dice micro | 0.916289 | 0.915638 | −0.000651 |
| HD95（mm） | 2.499287 | 2.482843 | −0.016444 |
| 同FDI且IoU≥0.5命中 | 269 / 311 | 270 / 311 | +1 |
| 路由退回MRF | 0 | 12 / 24 | — |
| 窄带外改动 | 0 | 0 | 0 |

来源：[MRF JSON](../results/final/metrics_mrf_baseline.json)、[CSV](../results/final/metrics_mrf_baseline_per_case.csv)、[E6 JSON](../results/final/metrics_chain_cut.json)、[CSV](../results/final/metrics_chain_cut_per_case.csv)、[整合审计](../results/final/e6_import_audit.json)。

本结果支持macro、HD95与命中改善，同时micro下降。没有置信区间或显著性检验，不称其为“噪音级”或“所有指标都不输”。旧版231命中、49颗欠切等错误结构不能直接用于描述E6。

### 比例与耗时

- `band_ratio=0.199913`、`changed_ratio=0.023612`是逐病例比例的均值，不是按全体顶点加权。
- `changed_ratio`在病例路由前计算，包含后来退回MRF的候选修改；不是最终输出的全局改动比例。
- JSON整轮墙钟：MRF 7.14秒、E6 11.62秒；11.62/24≈0.484秒/例。
- 成员另报MRF约0.035秒、图割约0.136秒的阶段耗时。它们不能与本脚本完整墙钟、旧产品1.2296秒端到端耗时混用。

## 分析口径单独保留

| 口径 | MRF macro | E6 macro | 编号一致命中 |
| --- | ---: | ---: | --- |
| 仓库评测，τ=0.84 | 0.744834 | 0.749536 | 269→270 |
| 成员分析，不路由 | 0.757756 | 0.765313 | 251→249 |
| 成员分析，τ=0.84 | 0.757756 | 0.762375 | 251→252 |

成员正向说明曾把分析口径0.765313放在路由后E6旁；四方案汇总给出的路由后数值为0.762375。该分析口径的τ=0.84一行仅由汇总报告支持：归档 `chain_route.json` 只含τ=0.4至0.8，未包含该阈值分析结果的逐例证据。原分析脚本、图与JSON在 [研究存档](../research/e6_20261211/README.md)，不将其图表改标为仓库口径。

分析口径中再接DP的E7为macro 0.751322、编号一致命中241，低于无路由E6的0.765313/249，因此DP不作为默认环节。

## 复现

Python≥3.11，安装 `requirements.txt`。准备同一处理后数据与患者划分，以及语义牙位检查点 `checkpoints/fastpath/best.pt`，核对其类别清单；二分类 `fastpath_binary/best.pt` 不能替代。公开仓库不含数据和权重。

```bash
python -m pip install -r requirements.txt
# 新输出不覆盖交付证据，CSV自动与JSON同前缀
python scripts/run_chain_cut.py --no-cut --split frozen_test \
  --json results/reproduced/mrf_baseline.json
# 只复现探索性阈值结果，不等于新的独立验证
python scripts/run_chain_cut.py --split frozen_test --tau 0.84 \
  --json results/reproduced/chain_cut_tau084.json
```

`--no-cut`关闭图割与路由；`--tau`缺省仅图割；`--csv`可显式指定，否则从 `--json` 派生。交付基线JSON的旧 `method` 字段误含图割文字，原始文件未篡改；其所有改动比例为0，基线身份由交付命令与逐例数据确认，新脚本已修正方法标签。

下一步应在val复定阈值，记录检查点/配置/划分SHA256与完整命令。旧frozen曲线已被查看，后续报告必须继续说明，不能重新包装成未查看的测试集。
