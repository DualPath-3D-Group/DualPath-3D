# 快通路（B）方法与接口说明

> 归属：方案书表 5-1「B｜快通路」、阶段 6.4「双通路实现」的 B 一半。
> 代码：`dp3d/fastpath/`（库）+ `scripts/train_fast.py`、`scripts/infer_fast.py`（入口）。
> 配置：`configs/fastpath.yaml`（路径与阈值唯一来源）。

---

## 1. 一句话流程

```
data/processed/<pid>.npz
  → 稀疏化（体素降采样 / 最远点采样，二选一）
  → 两类稀疏基元（局部梯度幅值 + 局部点密度）
  → EdgeConv 轻量点云网络 → 逐点 FDI 概率
  → kNN 概率平滑 → 网格 Potts/MRF 精修
  → results/roi/<pid>_roi.json           （主 ROI + 逐牙位候选列表）
  → results/mask_fast/<pid>_mask.npz     （粗掩膜，供 scripts/evaluate.py 算召回）
  → results/latency_fast.csv             （逐例端到端耗时）
```

---

## 2. 数据流与实现要点

| 环节 | 实现 | 说明 |
| --- | --- | --- |
| 稀疏化 | `dp3d/fastpath/sparse.sample_indices` | `voxel`（体素降采样，取离体素质心最近的原始顶点）或 `fps`（最远点采样）。输出点数固定，顶点数不足时确定性重复补齐 |
| 基元 | `sparse.local_primitives_from_knn` | **只有两类**：局部梯度幅值（kNN 协方差最小特征值占比 = 表面变化量）、局部点密度（kNN 平均距离的倒数，按中位数归一化） |
| 坐标 | `sparse.build_features` | 坐标按病例质心平移、按最大半径归一化。这是点云网络的必要输入本身，不计入「两类基元」 |
| 颌别条件列 | `features.use_jaw` | 追加 1 列「上/下颌」指示（上=1、下=0、未知=0.5）。理由见 §4.1 |
| 网络 | `model.EdgeConvPointNet` | `max_j MLP([x_i, x_j − x_i])`（DGCNN 的 EdgeConv）× 3 层 → 逐层拼接 → 全局 max-pool → 逐点 FDI 头；**0.23 M 参数**。kNN 图由数据侧算好缓存，GPU 侧不建 O(M²) 距离矩阵 |
| 概率平滑 | `roi.smooth_probs` | 稀疏点 kNN 图上做一轮凸组合平均，抹掉孤立错点 |
| MRF 精修 | `roi.refine_labels_mrf` | 在**全分辨率网格**上做 Potts 先验的逐顶点精修：`E(c) = −log P(c) + β·(#邻域标签≠c)`，提示项是稀疏概率最近邻上采样 |
| ROI 聚合 | `roi.assemble_roi` | 主 ROI = 牙列承载区；`rois` = 逐牙位候选列表 |
| 粗掩膜 | `roi.upsample_labels` / MRF 输出 | 逐顶点 FDI 标签 + 实例；**写 `results/mask_fast/`**，不占 C 的 `results/mask/` |

**硬约束的落实**：

1. 稀疏化**只启用一条**（`configs/fastpath.yaml` 的 `sparse.method`），另一条留在代码里但默认不启用；
2. **类别数不写死**：训练脚本按标签空间统计出 `classes` 并随权重存盘，推理从权重读回；
3. **不另写指标**：召回一律由 `scripts/evaluate.py` 调 `dp3d/eval/metrics.py` 产出；
4. **不新增人口脚本名**：只用 `train_fast.py` 与 `infer_fast.py`。

---

## 3. 复现命令

```powershell
cd DualPath3D_B\DualPath3D
$PY = "C:\Users\18474\AppData\Local\Programs\Python\Python311\python.exe"

# 0) 环境自检（期望退出码 0）
& $PY scripts\check_env.py

# 1) 跑一次 A 的冻结链路，确认本机复现 A 的指标（见 docs/repro_on_B_machine.md）
& $PY scripts\evaluate.py --split frozen --verify-against results\_demo_real\metrics_frozen.golden.json

# 2) 训练快通路（默认配置：voxel 4608 点 + EdgeConv + MRF 精修）
& $PY scripts\train_fast.py

# 3) 冻结测试集推理：ROI JSON + 粗掩膜 + 耗时日志
& $PY scripts\infer_fast.py --ckpt checkpoints\fastpath\best.pt --split frozen

# 4) 统一评测（只走快通路的 E1 口径），产出 results/metrics_fast.json
& $PY scripts\evaluate.py --split frozen --pred results\mask_fast `
      --latency results\latency_fast.csv --out-dir results\_fast_eval

# 5) 稀疏化二选一的实测依据
& $PY scripts\infer_fast.py --bench-sparse --bench-cases 6

# 6) 出图：召回–耗时曲线 + 置信度 PR 曲线
& $PY scripts\infer_fast.py --make-figure --split frozen
```

---

## 4. 设计与实测记录（含**失败的方向**，不藏）

### 4.1 上/下颌条件列：不是技巧，是数据事实

实测（120 例统计）：**上颌与下颌扫描的 x 轴方向相反** —— 上颌 FDI 16（右上第一磨牙）
在归一化坐标 `x ≈ +0.45`，下颌 FDI 36（左下第一磨牙）也在 `x ≈ +0.45`。
也就是说同一个坐标 x 在上下颌指向的牙位象限不同。

不加颌别列时，模型在「上颌右侧 + 下颌左侧」学得不错、「上颌左侧 + 下颌右侧」很差
（对角型混淆），逐点准确率卡在 **0.71**；加上颌别列后升到 **0.90**。
临床流程里「这次扫的是上颌还是下颌」本来就是已知输入条件，因此它是**条件变量**而非标签泄漏；
它由病例号末段（`_upper` / `_lower`，A 的 `patient_splits.json` 键名即此）解析，
解析不到时退化为 0.5（未知）。

### 4.2 稀疏化二选一：按实测时延定

`scripts/infer_fast.py --bench-sparse` 在冻结集前 6 例上取最好一轮（单例，含读网格 / 稀疏化 / 基元）：

| 方法 | 读网格 | 稀疏化 | 基元 | 前向之前合计 | 输出点数 |
| --- | --- | --- | --- | --- | --- |
| fps | 0.003 s | 0.411 s | 0.030 s | **0.444 s** | 2048 |
| voxel | 0.004 s | 0.127 s | 0.023 s | **0.154 s** | 2048 |

**结论：voxel 更快（约 2.9×）**，因此 `configs/fastpath.yaml` 的默认稀疏化取 `voxel`。
同时 `voxel_size_mm` 调到 0.6 mm 让输出点数接近全分辨率（120 例平均 4585 点，
原始顶点 3121–4989），因为实测「点数越接近原始分辨率、边界越准」。
顶点数不足 `n_points` 的病例用**确定性重复**补齐（少数病例，重复点标签一致，无歧义）。

### 4.3 试过但**掉点**的方向（保留证据，避免后人重踩）

| 方向 | 做法 | 结果（验证集逐点准确率 / 牙位召回） | 结论 |
| --- | --- | --- | --- |
| 逐点 MLP（PointNet） | 逐点共享 MLP + 全局池化 | 0.904 / 0.906 | 可用，但相邻牙边界分不开（IoU 中位数恰好 0.50） |
| 局部偏移特征 | 追加 kNN 相对偏移（k=8） | 0.774 | 与 EdgeConv 功能重叠且更难优化，**不采用** |
| 强几何增强 | ±10° 旋转 + ±10% 缩放 + 左右镜像（象限交换） | 0.885 / 0.837 | 本数据集已是标准牙列坐标系；强增强反而掉点，**不采用** |
| 极坐标重参数化 | 追加 `(r, sinθ, cosθ)` | 0.895 / 0.863 | 与直接坐标相比无净收益，**默认关闭**（代码保留） |
| 牙弓顺序 DP 重排 | 按牙弓顺序 + 逐实例打分做严格递增分配 | 0.83 / 0.74（对纯逐点结果是**降**） | 顺序约束**单独**救不回系统性错位（错位不是纯置换）；**默认关闭**（`arch_refine.enabled=false`，代码保留备查） |
| 测试时增强（TTA） | 小旋转 / 小缩放上平均概率 | 未净增益 | 默认关闭（`tta.n=1`） |
| 提高稀疏点数 | voxel 1.0 mm + 3072 点重训（batch 3 / lr 1e-3） | 0.923 / **0.767**（冻结集） | 比 2048 点差，且单例涨到 1.9 s；**不采用**（把 2048 定回默认） |
| 多权重集成 | 两个种子各训一个 EdgeConv，softmax 平均 | 冻结集 **0.8203** vs 单模型 0.8225 | **无增益**：误差在不同种子间同步（数据驱动而非随机）；代码支持 `--ckpt a.pt,b.pt`，默认不启用 |
| MRF 网格精修 | Potts 先验逐顶点精修 | 0.868 / 0.805 | **唯一稳定为正的增益**，保留 |

### 4.4 一个重要的量化结论：本指标**容忍随机错点，不容忍整牙错位**

用 GT 标签人为注入错误再走同一条评测链路（冻结集 24 例）：

| 注入噪声 | 牙位召回 |
| --- | --- |
| 0%（完美预测） | 1.000 |
| 8% 随机点错标 | 1.000 |
| 12% 随机点错标 | 1.000 |
| 20% 随机点错标 | 0.988 |
| 20% 边界点错标为背景 | 0.903 |

而当前模型的逐点准确率约 0.89，召回却只有约 0.80 —— 说明**误差不是随机的**，
而是「整颗牙的 FDI 判断错位」。这条量化结论直接决定了 B 后续该往哪使劲：
不是把边界磨得更细，而是把**牙位身份**判对。报告里应把这个对照写出来。

---

## 5. 接口

### 5.1 `results/roi/<pid>_roi.json`

```json
{
  "pid": "01328DDN_lower",
  "center_xyz": [1.23, -4.56, 7.89],
  "radius_mm": 27.4,
  "score": 0.93,
  "rois": [
    {"fdi": 36, "center_xyz": [...], "radius_mm": 4.1, "score": 0.98, "n_points": 210}
  ]
}
```

- 前四个字段是 A 冻结的接口语义（单 ROI）；`center_xyz / radius_mm / score` 描述
  **牙列承载区**（所有被判为牙齿的点合成的球），语义是「慢通路该去哪一块找牙」。
- **`rois` 是本模块新增的纯增量字段**：逐牙位候选列表（`fdi / center_xyz / radius_mm /
  score / n_points`），供 C 裁剪单颗牙邻域、供 D 做仲裁。一个牙列有 10–15 颗牙，
  4 字段的单 ROI 语义放不下多候选，而方案书原文写的也是「候选区域列表」。
  A 侧 `loaders.load_roi()` 是直接返回 dict、不做字段校验，因此**旧读取方不受影响**。
- 待确认：这属于「改接口先改本节」的范围，**已列为待 A 确认项**，没有悄悄改。

### 5.2 `results/mask_fast/<pid>_mask.npz`

键 `vertices` / `labels`（逐顶点 FDI）/ `instances`。与 A 的
`loaders.load_mask` 读取口径一致，且是 `evaluate.py` 的**第 1 顺位**文件名
（`<pid>_mask.npz`），不会被 `_demo/` 兜底抢走。

### 5.3 `results/latency_fast.csv`

`pid, seconds, source`，与本仓库既有的 `results/latency.csv` 同格式，但**单独一份**，
避免 B 与 C 的耗时互相覆盖。

---

## 6. 实测机器

| 项 | 值 |
| --- | --- |
| CPU / GPU | Intel UHD + **NVIDIA T550 Laptop GPU（4 GB）** |
| Python | `C:\Users\18474\AppData\Local\Programs\Python\Python311\python.exe`（3.11.8） |
| torch | 2.7.1+cu126（`torch.cuda.is_available() = True`） |
| numpy | 2.2.6 |
| 其他 | matplotlib 3.8.4、scipy 1.14.1、PyYAML 6.0.2 **均已安装** |
| 磁盘 | C: 43.8 GB 可用 / D: 76.5 GB 可用 |

⚠ 本机与 A 的原始机器（Python 3.13 + RTX 4060）**不是同一台**。
A 的未闭合项「没有在第二台机器上复验过」由 B 在本机补上，逐项对账见
`docs/repro_on_B_machine.md`。
