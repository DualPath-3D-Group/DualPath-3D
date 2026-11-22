# 交接包说明（DualPath-3D 阶段二 · 成员 C）

> **本包 vn（seed 版）取代此前 0.6015 版（y_rank 端到端），旧版数字作废。**
> `number` 默认已是 `seed`，解包不改任何配置即可复现 0.7108 这一档。

## 这个包是什么

阶段一的 mask → 每一颗牙一个实例 + FDI 编号（11–48）。纯几何、无训练、无 GPU，
单例 0.06 s。四项任务（连通域实例化 / 几何FDI编号+第三磨牙 / 区域生长 baseline /
补图）都在包内，可直接复现。

## 三步跑通

```powershell
cd 第二阶段\DualPath3D__C
pip install -r requirements.txt

python scripts\run_stage2.py --split frozen_test    # 推理并落盘（约 1.5 s）
python scripts\evaluate.py --split frozen_test      # 官方指标
python scripts\make_figures.py                      # 8 张图（约 10 s）
```

期望输出（frozen_test，seed 默认）：牙齿召回 **233/311 = 0.7492**、
dice_macro **0.7108**、dice_micro 0.9159、hd95 2.889 mm、0.060 s/例。
（旧 order 默认：232/311 = 0.7460、dice_macro 0.6983、hd95 3.008 mm。）

## 包里有什么

| 目录 | 内容 | 谁会用 |
| --- | --- | --- |
| `dp3d_c/` | 算法库：`pipeline.segment_case(pid)` 是唯一入口 | 集成（D）、复现 |
| `scripts/` | 命令行：推理、评测、消融、编号正确率、失败案例、上界分析、画图 | 复现、审阅 |
| `results/mask_inst/` | 每个病例的 `labels`/`instances`/`vertices`/`mask`（npz） | 下游可视化 |
| `results/fdi/` | 每个病例的逐牙块几何信息（json） | 审阅、排错 |
| `results/baseline/` | 区域生长 baseline 的同类产物 | 对照 |
| `results/failure_cases/` | 失败案例库 + 分类索引 | 改进方向 |
| `results/figures/` | fig01–fig08 | 汇报 |
| `results/*.csv/*.json` | 消融表、编号正确率、召回上界、逐例指标、欠切逐例表 | 论文表格 |
| `docs/` | 计划、执行报告、切分调优、交接、图说、负结果 | 全部 |

## 数据依赖（重要）

包内**不拷贝**大数据，运行时读同级目录的 B 交付：

```
第二阶段/DualPath3D__B/data/processed/<pid>.npz
第二阶段/DualPath3D__B/results/mask_fast_binary/<pid>_mask.npz
第二阶段/DualPath3D__B/data/splits/patient_split.json
```

若 B 的目录换位置：

```powershell
$env:DP3D_B_ROOT = "D:\...\DualPath3D__B"
```

注意：B 的 mask 目前只有 val + frozen_test 共 36 例；train 的 84 例没有
`mask_fast_binary`，跑不了阶段二。需要全量时先让阶段一补跑 train。

## 给不同角色的入口

- **成员 A（评测）**：`results/metrics_*.json` 的 `per_case` 与
  `results/baseline/per_case_*.json` 可以直接比对；指标全部调用你的
  `dp3d.eval.metrics`，没有另写一份。
- **成员 D（集成/论文）**：用 `pipeline.segment_case(pid)` 或直接读
  `results/mask_inst/<pid>_inst.npz`；表格数字见 `docs/C_execution.md` §4；
  图见 `results/figures/`。
- **接手的同学**：先读 `docs/C_handover.md`（接口、限制、后续 3 条建议），
  再看 `docs/C_cut_tune.md`（切分层为什么当前不可解）与
  `docs/negative_results.md`（哪些路已经走死）。

## 一句话结论（不要被数字误导）

编号已经不是瓶颈（切对前提下 87.9% / 96.1%）；瓶颈是**把粘连的邻牙切开**。
frozen_test 上 233 命中、32 编号错、46 欠切、54 碎片。切分层的四个旋钮都试完，
**结论是当前不可解**（欠切集中在磨牙区，根因是弧长坐标压窄磨牙），见
`docs/C_cut_tune.md`。文档的 0.95 召回目标没有达成，原因与上界分析见
`docs/C_execution.md` §4.6、§5；第三磨牙（问题 #4）只有 3 颗 GT，规则没有被
验证，同样如实写在 §4.3.1。
