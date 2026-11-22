# 成员 C 交接说明

> 面向：接手的同学 / 成员 A（评测）/ 成员 D（集成与论文）。
> 读完这份 + `C_execution.md`，应当能独立跑通、改参数、并把结果接进下游。

---

## 1. 交付边界

| 提供 | 不提供 |
| --- | --- |
| 阶段二几何实例化 + FDI 编号（纯 CPU、无训练） | 阶段一的 mask 分割（B 的，只读复用） |
| 主流程 + 传统区域生长 baseline | 神经网络 / 训练脚本 |
| 官方指标下的评测、消融、失败案例、上界分析 | 新的指标定义（一律用 A 的实现） |
| 8 张汇报用图 | 牙齿表面重建、治疗方案输出 |

---

## 2. 环境与数据依赖

- Python 3.11；`numpy`（必需）、`matplotlib`（仅画图）
- **无 scipy / 无 torch / 无 GPU**
- 数据不拷贝，运行时读 B 的目录：

```
第二阶段/DualPath3D__B/data/processed/<pid>.npz
第二阶段/DualPath3D__B/results/mask_fast_binary/<pid>_mask.npz
第二阶段/DualPath3D__B/data/splits/patient_split.json
第二阶段/DualPath3D__B/dp3d/eval/metrics.py      ← 指标唯一实现
```

B 的目录换位置时，设环境变量：

```powershell
$env:DP3D_B_ROOT = "D:\somewhere\DualPath3D__B"
```

**没有 mask 的病例无法运行**：B 的 mask 目前只覆盖 val + frozen_test（36 例）。
train 的 84 例只有 GT，没有 `mask_fast_binary`。若要扩量，需要先让阶段一跑一遍 train。

---

## 3. 接口契约

### 3.1 输入

```python
from dp3d_c import io
g   = io.load_case("01328DDN_lower")   # dict(v, faces, labels, instances)
m   = io.load_mask("01328DDN_lower")   # bool (N,)，阶段一
jaw = "lower"                          # 文件名下划线后的 upper/lower
```

### 3.2 输出（`pipeline.segment_arrays` / `segment_case`）

```python
r = pipeline.segment_case(pid)
r["pred_lab"]    # (N,) int64   FDI 11–48，0 = 牙龈
r["pred_inst"]   # (N,) int64   实例号，0 = 牙龈，其余 1..K 连续
r["v"], r["lab"], r["ginst"]     # 网格与 GT，便于直接评测
# 中间量：D(GDT), Sg(单元), s(弧长), seed_pos, sides, cells, a/m/smax, tm_sb, presence
```

评测调用（与 A 的签名完全一致）：

```python
from dp3d_c import io
mm = io.metrics_module()
mm.per_case_metrics(r["v"], r["pred_lab"], r["pred_inst"], r["lab"], r["ginst"])
```

### 3.3 落盘格式（`scripts/run_stage2.py`）

`results/mask_inst/<pid>_inst.npz`

| 键 | dtype | 含义 |
| --- | --- | --- |
| `labels` | int32 (N,) | FDI，0 = 牙龈 |
| `instances` | int32 (N,) | 实例号，0 = 牙龈 |
| `vertices` | float32 (N,3) | 顶点坐标，与 `data/processed` 同拓扑 |
| `mask` | bool (N,) | 输入 mask（溯源用） |

`results/fdi/<pid>_fdi.json`：`a / m / smax / presence / tm_sb / n_teeth /
fdi_list / teeth[{fdi, n_vertices, centroid, arc_u}] / n_gt_teeth`。

### 3.4 与工具链的对齐

- 顶点顺序、面片索引与 B 的 `data/processed` 完全一致（直接复用，不重采样）
- 输出顶点标签可直接覆盖 B 的 mask 做可视化（`scripts/make_figures.py` 就是这样画的）
- 指标口径见 `C_execution.md` §2

---

## 4. 代码地图

```
pipeline.segment_case
 ├── io.load_case / load_mask
 └── pipeline.segment_arrays
      ├── arch.arch_s          θ, s, R
      ├── arch.jaw_priors      B/C 模板（含第三磨牙外推）
      ├── arch.prior_arch      a, m（由 smean 回归）
      ├── graph.gdist_rim      GDT
      ├── arch.presence        逐牙位 n/dmax/sb 三判据
      ├── arch.bands_from_positions  存在牙位 -> 播种带
      ├── instances.pick_seeds 每带一个种子（midc）
      ├── graph.geodesic_voronoi  多源 Dijkstra
      ├── instances.refine_seeds  种子挪到单元 GDT 峰（1 轮）
      ├── graph.clean_cells    飞地按邻接众数投票
      ├── instances.merge_slivers  碎块并邻居
      └── fdi.assign_by_seed   播种带位置即牙位（vn 版起默认；order 可用 number='order' 切回）
```

改单个开关只需传参（见 `pipeline.DEFAULT` 与 `configs/stage2.json`）：

```python
pipeline.segment_case(pid, seed_mode="max", presence=False, refine=0)
pipeline.segment_case(pid, number="order")          # 旧默认
pipeline.segment_case(pid, band_w={6:1.6,7:1.6,8:1.6})   # 磨牙带宽（实测无用，见 C_cut_tune.md）
```

---

## 5. 复现清单

```powershell
pip install -r requirements.txt

python scripts/run_stage2.py --split frozen_test      # ~1.5 s，写出 npz/json
python scripts/evaluate.py --split frozen_test -v     # 逐例指标
python scripts/ablation.py --split frozen_test        # 12 行消融
python scripts/fdi_accuracy.py --split frozen_test    # 编号正确率
python scripts/ceiling_analysis.py --split frozen_test
python scripts/failure_cases.py --split frozen_test
python scripts/make_figures.py                        # 8 张图（约 10 s）
```

对照 `C_execution.md` §4 的表核对，数字应完全一致（流程确定性，无随机数）。

---

## 6. 已知限制（按影响排序）

1. **召回 0.7460，距离 0.95 目标很远**。32 颗 `split_miss` + 33 颗因分块错误连带
   错号。瓶颈是「粘连邻牙切不开」，不是编号规则。
2. **dice_micro 完全由阶段一决定**（0.9159 = B 的 mask 的 Dice）。C 只能在 mask
   子集里做选择，尝试过的收缩/膨胀全部负收益。
3. **依赖牙位先验的存在性判据**。`sb` 作为「该位有没有牙」的通用判据在 frozen 上
   AUC 0.945（全部牙位口径），但第三磨牙只有 3 颗 GT（val 为 0），第 8 位的判定
   实际未被验证；极端牙列（先天缺牙多、牙弓极窄）会让 `a` 回归失真。
4. **中线附近的左右判定**：±10 的错号（左右判反）有 2 例，都出现在中线偏移
   `|m|` 很大的病例。当前只用 θ 的符号，没有用牙弓对称性做校验。
5. **没有 mask 的 train 集无法评测**，也无法做监督式的参数学习；目前所有参数
   都在 val（12 例）上手工标定，存在过拟合小验证集的风险（frozen 与 val 的
   排序一致，但绝对差 4.8 个点）。

---

## 7. 后续建议（按性价比排序）

### 7.1 边界细化：Voronoi 后接一次图割（预计 +5~10 个召回点）

现在的边界是测地等距线，在牙缝处会「穿过」牙冠表面。可以在 Voronoi 单元边界
±2 跳的窄带内做一次二值图割：

- 数据项：`log P(顶点属于单元 k)`，用 `−λ·D_k(顶点)` 近似（到种子 k 的测地距离）
- 平滑项：跨边权重 `exp(−曲率/σ)`，凹边（牙缝）权重大，凸边权重小
- 实现：窄带内顶点数只有几百，`scipy` 或手写 Dinic 都够快

注意 `snap_to_crevice` 的泛洪版本已经证明会泄漏（见 `negative_results.md` §3），
必须用带数据项的图割，不能只靠高度。

### 7.2 全局一致性：显式建模「一牙两种子 / 两牙一种子」

现流程是贪心：先定种子再切。建议把每侧的单元数 K 作为变量，用目标
`E(K) = 分块代价 + 编号代价` 在所有候选中选最优（K 只需在 6–9 之间枚举）。
`num_template` 的 DP 已经是这个方向的雏形（模板点可跳过），但没有把「多切」
的惩罚显式写进目标。

### 7.3 左右判定的对称性校验

中线附近用 `sign(θ)` 判左右在 2 例上出错。可以加一条：两侧的牙数差、牙弓
延伸差应满足 `|n_L − n_R| ≤ 1`、`|smax_L − smax_R| < 3 mm`；不满足时把中线
按 `m` 重新估计再判。成本极低。

---

## 8. 常见问题

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `FileNotFoundError: ..._mask.npz` | 该病例没有阶段一 mask（train 集） | 只跑 val / frozen_test，或先跑阶段一 |
| 指标与文档对不上 | 用了自己的评测器 | 一律 `io.metrics_module()` |
| 图里中文变方块 | 缺中文字体 | 已设 `Microsoft YaHei / SimHei`；换机器需装其一 |
| 第三磨牙编号为 7 而不是 8 | `sb` 未过阈值 | 看 `fdi.json` 的 `tm_sb`，阈值 `sb_min=1.0` |
| 一侧整排错一位 | 某处多切/少切一块 | 看 `failure_cases` 的 `delta=+1`，优先修分块 |
