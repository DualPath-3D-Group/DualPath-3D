# docs/B_module_handover.md —— B 模块交接说明（快通路）

> **归属**：`deliverables/04_分工与交付全流程.md` 表 5-1「B｜快通路」行；
> 方案书 5.1 的 B 行与 6.4 的双通路实现。
> **用途**：C / D 接手时，只看这一份就能（1）跑通快通路，（2）知道接口怎么对接，
> （3）知道**哪里还没达标**、降级预案是什么 —— 不用去猜。
> **状态**：本机实测口径，数字都是跑出来的，不是推算。

---

## 1. 边界（B 做什么、不做什么）

| | 内容 |
| --- | --- |
| **做** | 三维牙颌点云的稀疏化表征、两类稀疏基元（局部梯度 + 点密度）、轻量点云筛查网络、逐点 FDI 粗分类、牙位 ROI 聚合、单例推理提速、阈值与稀疏点数扫描 |
| **不做** | 精通路的逐顶点精分割与几何测量（C）、融合仲裁与打包统稿（D）、任何新的指标实现（一律走 A 的 `dp3d/eval/metrics.py`） |
| **对 PPT 只供素材** | P11 的 E1「只走快通路」一行与召回–耗时曲线；「实现方法与代码分析」一节里的稀疏化二选一与 MRF 精修 |

---

## 2. 交付物清单

| 交付物 | 路径 | 说明 |
| --- | --- | --- |
| 网络与算子 | `dp3d/fastpath/{sparse,model,roi,dataset,predict}.py` | 稀疏化 / 基元 / EdgeConv 网络 / ROI 聚合与 MRF 精修 / 数据装配 / 单例推理 |
| 训练入口 | `scripts/train_fast.py` | 十个人口脚本之一 |
| 推理入口 | `scripts/infer_fast.py` | `--bench-sparse` 与 `--make-figure` 也在这里 |
| 配置 | `configs/fastpath.yaml` | 路径与阈值唯一来源 |
| 权重 | `checkpoints/fastpath/best.pt`、`last.pt` | 含 `classes / in_dim / model / sparse / features / commit / config_hash` |
| ROI 输出 | `results/roi/<pid>_roi.json` | 冻结集 24 例（另有 val 12 例） |
| 粗掩膜 | `results/mask_fast/<pid>_mask.npz` | **不是** `results/mask/`（那是 C 的落点） |
| 耗时日志 | `results/latency_fast.csv` | 与本仓库既有的 `latency.csv` 分开放，避免与 C 互相覆盖 |
| 指标 | `results/metrics_fast.json`（证据目录 `results/_fast_eval/`） | 由 `scripts/evaluate.py` 产出 |
| 图 | `results/figures/fast_pr.png` | 稀疏点数–召回/耗时 + 置信度 PR |
| 文档 | `docs/fastpath.md`、`docs/plan_taskB.md`、`docs/repro_on_B_machine.md`、本文 | 方法 / 计划 / 复现对账 / 交接 |

---

## 3. 接口（冻结项 + 一处待确认的增量）

| 项 | 约定 |
| --- | --- |
| 读取 | 只用 A 的 `dp3d.data.loaders.load_mesh(pid)`，不新增读取接口 |
| ROI JSON | `results/roi/<pid>_roi.json`：`pid / center_xyz / radius_mm / score` 四字段原样保留；**新增 `rois` 列表**（逐牙位候选）。详见 `docs/fastpath.md` §5.1，**已列为待 A 确认项** |
| 粗掩膜 | `results/mask_fast/<pid>_mask.npz`，键 `vertices / labels / instances`，文件名踩中 `evaluate.py` 的第 1 顺位 `<pid>_mask.npz` |
| 耗时 | `results/latency_fast.csv`（`pid, seconds, source`），用 `evaluate.py --latency` 读 |
| 指标 | 固定 7 字段，由 `evaluate.py` 产出；B 自己不算任何指标 |
| 退出码 | `train_fast` / `infer_fast`：0 成功 / 2 无可用病例；未知稀疏化方法直接抛错，不静默退化 |

---

## 4. 验收判据与实测

| 编号 | 判据 | 目标 | **实测** | 结论 |
| --- | --- | --- | --- | --- |
| J1 | `infer_fast.py --ckpt ... --pid/--split` 能跑完 | 退出码 0 | 冻结集 24 例全部跑完，退出码 0 | ✅ |
| J2 | `results/roi/` 文件数 == 冻结集例数，字段合法 | 24 | 24 份，四字段类型正确 | ✅ |
| J3 | **牙位召回**（`evaluate.py`，冻结集均值） | **≥ 0.95** | **0.822548** | ❌ **未达标**（见 §6） |
| J4 | **单例推理耗时**（含读网格→写盘） | **≤ 2.0 s** | **0.305073 s**（n=24；四次干净重跑落在 0.264947–0.305073 s，偏差 <15%，属墙上时钟噪声） | ✅ |
| J5 | 不占 C 的落点 | `results/mask/` 零改动 | 零改动 | ✅ |
| J6 | 可复现 | 同机重跑一致 | 连跑两次召回同为 0.822548（逐位一致），耗时 0.282/0.265 s（±7%，属墙上时钟噪声） | ✅ |
| J7 | 类别数不写死 | — | `classes` 由数据统计、随权重存盘；改 `label_space=split` 会得到不同的类数 | ✅ |
| J8 | 仪器写清 | — | 见 `docs/fastpath.md` §6（T550 / Py3.11 / torch 2.7.1+cu126） | ✅ |

**E1（只走快通路）五项指标（`--split frozen`，n=24，2026-10-16 实测）**

| 指标 | 单位 | 均值 | 标准差 | 达标线 |
| --- | --- | --- | --- | --- |
| `dice_macro` | ratio | 0.744834 | 0.178108 | — |
| `dice_micro` | ratio | 0.916289 | 0.012135 | — |
| `hd95_mm` | mm | 2.499287 | 1.686521 | — |
| `recall` | ratio | **0.822548** | 0.239960 | 0.95 ❌ |
| `latency_s` | s/case | **0.305073**（四次重跑 0.265–0.305） | 0.108812 | 2.0 ✅ |

> `latency_s` 是「读网格 → 稀疏化 → 基元 → 前向 → 概率平滑 → 网格 MRF 精修 →
> 写盘」的端到端墙上时钟，含 IO；**没有**只算前向那一段来把数字做好看。

---

## 5. 复现命令（照抄即可）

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

第 5 条产出 `results/_fast_eval/metrics_frozen.json`；把它复制成
`results/metrics_fast.json` 就是 B 的正式指标文件（B 刻意**不覆盖**
`results/metrics_frozen.json`，那是 A 的冻结口径与 D 的级联口径）。

---

## 6. 还没闭合的事（**不得当成已完成**）

1. **召回 0.8225 < 0.95，J3 未达标。** 这不是"差不多"：差 0.13。
   - **已启动方案书 5.1 里预写的降级**：「退为**多候选区域列表**并把默认阈值下调，
     用召回—耗时曲线在报告里说明取舍」——`rois` 列表已在 ROI JSON 里，
     召回–耗时曲线在 `results/figures/fast_pr.png`，阈值扫描数据在
     `results/fast_pr_rows.json`。
   - **根因有实测证据**（`docs/fastpath.md` §4.4）：本指标对**随机**错点极不敏感
     （20% 随机错标 → 召回仍有 0.988），而当前模型逐点准确率约 0.94，
     召回却只有 0.82 —— 说明误差是**整颗牙的 FDI 判错**，不是边界毛糙。
     已试并排除的方向（加强增强、极坐标、牙弓顺序 DP、TTA、提高分辨率到 4608、
     多权重集成）逐条记在 `docs/fastpath.md` §4.3，别重复踩。
   - **下一步建议**（留给 C / D 或后续）：把问题从「逐点分类」改成
     「牙齿实例分割 + 逐实例 FDI 分类」的两阶段（3DTeethSeg 官方任务本身就是这个
     形态，P14）；或把牙弓当一维序列做序列标注。这两条都需要训练量，
     不是调参能解决的。
2. **缺牙与第三磨牙**：训练集（84 例）里**没有**第三磨牙 28/38/48，冻结集里有
   3 例各 1 颗。本模块的标签空间按**整个数据集**定义（否则模型连输出位都没有），
   但这 3 颗牙实测仍全部漏检 —— 召回损失的固定部分。报告应**单列**第三磨牙与缺牙子集。
3. **`train.splits` 设为 `train,val`**：超参用 val 定完后，最终模型用 train+val
   一起训（frozen 从不参与）。因此 `train_fast.py` 打印的 `val_recall` 是**乐观值**
   （实测末轮 0.98），**不能**当泛化性能写进报告；报告里只能用冻结集的 0.8225。
4. **集成没帮上忙**：`checkpoints/fastpath/s20261013/` 是第二个种子训出来的权重，
   两模型概率平均后冻结集召回 0.8203（单模型 0.8225），**没有增益**，
   说明误差在不同种子间是同步的（数据驱动）。代码支持 `--ckpt a.pt,b.pt`，
   但默认不启用集成。
5. **接口增量未确认**：`rois` 字段是本模块加的，属 kickoff §4「改接口先改本节」
   的范围，**待 A 确认**；A 侧 `loaders.load_roi()` 直接返回 dict、不做字段校验，
   旧读取方不受影响。
6. **本轮未做**（与三周削深口径一致）：无第二条基线网络、无多策略稀疏化对照矩阵、
   无多套三维增强消融、无手机绕拍加分项。真实相机（Gemini2）到货后的 RGB-D 定性
   验证仍挂在 B 名下，**本轮没有相机，未做**。
