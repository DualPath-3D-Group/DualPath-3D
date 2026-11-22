# 任务 B（快通路）执行结果

> 计划见 `任务B_规划与验收方案.md`（同一份也已放进
> `DualPath3D_B\DualPath3D\docs\plan_taskB.md`）。
> 本文件只讲**跑完之后的实际结果**：哪些达标、哪些没达标、为什么、降级怎么落。
> 交付包：`DualPath3D_B\DualPath3D\`（在 A 的交接包基础上加 B 的模块）。

---

## 1. 一句话结论

快通路**做完了、能跑、能复现、所有约定交付物齐备**，
**单例耗时达标（0.29 s ≪ 2.0 s）**，但
**牙位召回 0.8225 没到验收线 0.95** —— 已按方案书 5.1 B 行预写的降级执行，
并把根因做成了可复核的量化证据（不是"再调调就好"）。

---

## 2. 交付物（对照方案书 5.1 的 B 行逐条落地）

| 方案书要求的产出 | 实际路径 | 状态 |
| --- | --- | --- |
| `dp3d/fastpath/model.py` | `dp3d/fastpath/{model,sparse,roi,dataset,predict}.py` | ✅ |
| `scripts/train_fast.py` | 同路径 | ✅ 实跑 |
| `scripts/infer_fast.py` | 同路径（另含 `--bench-sparse`、`--make-figure`） | ✅ 实跑 |
| `configs/fastpath.yaml` | 同路径 | ✅ |
| `checkpoints/fastpath/best.pt` | 同路径（+`last.pt`，登记进 `data/MANIFEST.md`） | ✅ |
| `results/roi/<pid>_roi.json` | 冻结集 24 例（另有 val 12 例） | ✅ |
| `results/metrics_fast.json` | 由 `scripts/evaluate.py` 产出（证据目录 `results/_fast_eval/`） | ✅ |
| `results/figures/fast_pr.png` | 稀疏点数–召回/耗时 + 置信度 PR | ✅ |
| （附加）粗掩膜 | `results/mask_fast/<pid>_mask.npz`（**不占** C 的 `results/mask/`） | ✅ |
| （附加）耗时日志 | `results/latency_fast.csv`（与 `latency.csv` 分开放） | ✅ |
| （附加）文档 | `docs/plan_taskB.md`、`docs/fastpath.md`、`docs/B_module_handover.md`、`docs/repro_on_B_machine.md` | ✅ |

---

## 3. 验收判据逐条打勾

| 编号 | 判据 | 目标 | 实测 | 结论 |
| --- | --- | --- | --- | --- |
| J1 | 推理能跑完 | 退出码 0 | 冻结集 24 例全部跑完，退出码 0 | ✅ |
| J2 | ROI 24 份且字段合法 | 24 | 24 份，四字段类型正确 | ✅ |
| J3 | **牙位召回** | **≥ 0.95** | **0.822548** | ❌ |
| J4 | **单例耗时** | **≤ 2.0 s** | **0.265–0.305 s**（四次干净重跑，最终一次 0.305073 s） | ✅ |
| J5 | 不占 C 的落点 | `results/mask/` 零改动 | 零改动 | ✅ |
| J6 | 可复现 | 同机重跑一致 | 召回逐位一致；耗时偏差 <10%（墙上时钟） | ✅ |
| J7 | 类别数不写死 | — | `classes` 由数据统计、随权重存盘 | ✅ |
| J8 | 写明实测机器 | — | T550 Laptop / Py3.11.8 / torch 2.7.1+cu126 | ✅ |

**E1（只走快通路）冻结集五项指标（n=24）**：

| 指标 | 均值 | 标准差 | 达标线 |
| --- | --- | --- | --- |
| `dice_macro` | 0.744834 | 0.178108 | — |
| `dice_micro` | 0.916289 | 0.012135 | — |
| `hd95_mm` | 2.499287 mm | 1.686521 | — |
| `recall` | **0.822548** | 0.239960 | 0.95 ❌ |
| `latency_s` | **0.305073 s/例** | 0.108812 | 2.0 ✅ |

---

## 4. 召回为什么卡在 0.82（有实测证据，不是感觉）

1. **本指标对随机错点极不敏感**：拿 GT 标签人为注入错误再走同一条评测链路，
   8% / 12% 随机错标召回仍是 1.000，20% 随机错标仍有 0.988。
2. **当前模型逐点准确率 0.94，召回却只有 0.82** —— 差的那 0.12 只可能来自
   **整颗牙的 FDI 判错**（错位），而不是边界毛糙。
3. 漏检明细证实这一点：多数漏检牙的 IoU 卡在 0.43–0.50（近失），
   少数是整段牙弓被平移一颗牙（如 `013NUWYR_lower`：4x 象限整体错位）。
4. 已实测并**排除**的方向（细节见 `docs/fastpath.md` §4.3）：
   强几何增强、左右镜像、极坐标、牙弓顺序 DP 重排、测试时增强、
   提高稀疏点数到 3072、多权重集成。
   其中**牙弓顺序 DP** 与**集成**是两条最有理论吸引力的路，实测分别掉 0.08 与 0.00。

**结论**：这不是调参能补上的差距。要把召回推上 0.95，需要换**问题形式**：
从「逐点分类」改成「**牙齿实例分割 + 逐实例 FDI 分类**」两阶段
（3DTeethSeg 官方任务本身就是这个形态，见方案书 P14），或把牙弓当一维序列做序列标注。
这两条都需要重训与新的数据划分，**超出本轮 B 的范围**，已写进交接文档的未闭合项。

---

## 5. 降级怎么落的（不是"没达标就算了"）

方案书 5.1 B 行的降级预案原文：
> 召回达不到 0.95 时退为「多候选区域列表」并把默认阈值下调，
> 用召回—耗时曲线在报告里说明取舍。

| 降级动作 | 落地位置 | 状态 |
| --- | --- | --- |
| 退为多候选区域列表 | `results/roi/<pid>_roi.json` 的 `rois` 字段（逐牙位 `fdi/center/radius/score/n_points`） | ✅ |
| 阈值可调 | `configs/fastpath.yaml` 的 `roi.score_threshold` + `infer_fast.py --score-threshold` | ✅ |
| 召回—耗时曲线 | `results/figures/fast_pr.png` 左图 + `results/fast_pr_rows.json` | ✅ |
| 阈值取舍依据 | `fast_pr.png` 右图：阈值 0.0–0.2 召回最高（0.82），≥0.5 后快速掉 | ✅ |
| 报告里如实写取舍 | `docs/B_module_handover.md` §6 第 1 条 | ✅ |

稀疏点数–召回曲线（冻结集，同一权重）：

| 稀疏点数 | 召回 | 单例耗时 |
| --- | --- | --- |
| 512 | 0.2425 | 0.183 s |
| 1024 | 0.6762 | 0.235 s |
| **2048（默认）** | **0.8225** | **0.345 s** |

---

## 6. 顺手补掉的 A 的未闭合项

A 交接文档 §8.3 写了「本机过了，但**没有在第二台机器上复验过**」。
B 这台就是第二台机器，开工前先复验：

```
[evaluate] 与金标准比对：results\_demo_real\metrics_frozen.golden.json
  dice_macro ✓ 0.880432   dice_micro ✓ 0.950691   hd95_mm ✓ 28.048906
  recall     ✓ 0.977877   latency_s  ✓ 偏差 0.00%
  结论：与金标准一致，可复现        退出码 0
```

**五项逐位一致（含最脆弱的 HD95）**，说明 A 担心的「装了 scipy 换掉 HD95 计算路径」
在本数据上实测没有产生差异。详见 `DualPath3D_B\DualPath3D\docs\repro_on_B_machine.md`。

---

## 7. 一处**向 A 报备的接口增量**（待确认）

`results/roi/<pid>_roi.json` 里：

- 冻结的四个字段 `pid / center_xyz / radius_mm / score` **原样保留、语义不变**
  （主 ROI = 牙列承载区），A 侧 `loaders.load_roi()` 直接可用；
- **新增 `rois` 字段**承载逐牙位候选列表 —— 一个牙列有 10–15 颗牙，
  四字段的单 ROI 语义放不下多候选，而方案书 4.2 原文写的也是「候选区域列表」。

这是**纯增量**（旧读取方不受影响），但按 kickoff §4「改接口先改本节」的纪律，
**没有悄悄改**，已列为待 A 确认项（`docs/B_module_handover.md` §6 第 5 条）。

---

## 8. 复现（照抄即可）

```powershell
cd DualPath3D_B\DualPath3D
$PY = "C:\Users\18474\AppData\Local\Programs\Python\Python311\python.exe"

& $PY scripts\check_env.py
& $PY scripts\evaluate.py --split frozen --verify-against results\_demo_real\metrics_frozen.golden.json
& $PY scripts\train_fast.py
& $PY scripts\infer_fast.py --ckpt checkpoints\fastpath\best.pt --split frozen
& $PY scripts\evaluate.py --split frozen --pred results\mask_fast --latency results\latency_fast.csv --out-dir results\_fast_eval
& $PY scripts\infer_fast.py --bench-sparse --bench-cases 6
& $PY scripts\infer_fast.py --make-figure --split frozen
```

> 两条纪律：① `train_fast.py` 打印的 `val_recall` 是**乐观值**
> （`train.splits = train,val`，val 已进训练），**报告里只能用冻结集的 0.8225**；
> ② B 刻意**不覆盖** `results/metrics_frozen.json`（那是 A 的冻结口径与 D 的级联口径），
> B 的指标写在 `results/metrics_fast.json`。
