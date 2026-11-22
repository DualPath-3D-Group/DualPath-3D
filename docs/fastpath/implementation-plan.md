# 任务 B（快通路）规划与验收方案

> 归属：方案书表 5-1「B｜快通路」；阶段 6.4「双通路实现」中 B 的那一半。
> 前置：A 已完成（数据与评测、环境与工程化）。本方案在 A 的冻结接口上开工。
> 交付形态：与 A 一致，产出一个可直接解包运行的交接包 `DualPath3D_B\DualPath3D\`。

---

## 0. 一句话

**快通路 = 在稀疏化的三维牙颌点云上，用一个轻量点云网络逐点预测 FDI 牙位，
再把逐点预测聚合成「候选牙位 ROI 列表」，同时产出一份粗分割掩膜供统一评测脚本
算召回。** 目标是**召回 ≥ 0.95、单例推理 ≤ 2.0 s**。

---

## 1. 先读懂的既定约束（计划不能改这些）

| 来源 | 约束 | 对本计划的影响 |
| --- | --- | --- |
| 方案书 4.2「快通路」 | 先在原始网格/点云上做低分辨率或稀疏化（体素降采样 **或** 最远点采样，**二选一**），在稀疏基元上跑轻量点云网络，输出**区域中心 / 影响半径 / 粗 FDI 编号 / 置信度** | 稀疏化只保留一条策略（按实测时延定）；网络不自研，用轻量现成结构 |
| 方案书 4.2「基元」 | 快通路只读五类基元里的**两类：局部梯度幅值 + 局部点密度**（慢通路读全部五类） | 特征工程里除坐标本身外，**只加这两类**人工基元 |
| 方案书 5.1 / kickoff §4 | 交付物字段固定：`results/roi/<pid>_roi.json`，字段 `pid / center_xyz / radius_mm / score` | 这四个字段**必须原样存在且类型正确**；多牙位候选的扩展见 §4.4（是本计划唯一要向 A 报备的接口增量） |
| 方案书 5.1「依赖与对外接口」 | 依赖 A 的 `load_mesh`；向 C 递交 ROI JSON；向 D 提供 ROI JSON 与逐例耗时日志 | 不新增读取接口，不新增指标实现 |
| kickoff §4 | `scripts/` 只放命令行入口，**十个人口脚本名是唯一许可清单，不得新增** | B 只能用 `train_fast.py` 与 `infer_fast.py`；绘图/评估工具放进 `dp3d/fastpath/` 库里，不新增脚本 |
| 方案书 5.1「完成判定」 | `infer_fast.py --ckpt checkpoints/fastpath/best.pt --pid <pid>` 能在冻结测试集跑完写出 ROI JSON；经 `scripts/evaluate.py` 算得**召回 ≥ 0.95**、单例 **≤ 2.0 s**，报告写明实测机器 | 验收必须跑真数，不许填估算值 |
| A 交接 §8.1 | `results/mask/` 是**精通路（C）**与最终级联（D）的正式落点 | B 的粗掩膜**不能**写进 `results/mask/`，改写 `results/mask_fast/`，避免抢 C 的位置 |
| A 交接 §8.3 | A 的冻结金标准是在「**没有 scipy / 没有 PyYAML**」的降级路径上验证的 | B 的机器有这两者，会换掉 HD95 的计算路径；见 §6 复现性纪律 |
| A 交接 §3.2 | `evaluate.py` 找预测的顺序：`<pred_dir>/<pid>_mask.npz` → `<pid>.npz` → 递归兜底 | B 的掩膜按第 1 顺位命名，避免被 `_demo` 抢 |

---

## 2. 已核实的现场事实（都是本机实测，不是推算）

| 事实 | 实测值 |
| --- | --- |
| 制备数据 | `data/processed/*.npz` 共 **120 例**（60 名患者 × 上下颌） |
| 每例规模 | 顶点 **3121–4989**，面片 **6358–10000**（`target_faces = 10000`） |
| 牙位类别数 | 每例 **10–15 个 FDI 牙位**（不固定，含缺牙） |
| FDI 码全集（数据里出现过） | 11–17、21–28、31–38、41–48（含第三磨牙 28 / 38 / 48） |
| 训练 / 验证 / 冻结 | 患者级划分 **84 / 12 / 24**，无泄漏 |
| **第三磨牙只在冻结集里出现** | 训练集 FDI 无 28 / 38 / 48；冻结集有，且各只有 1 例 → 这 3 颗牙大概率漏检，是召回的主要扣分点 |
| 本机算力 | CPU + **NVIDIA T550 Laptop GPU（4 GB）**，`torch.cuda.is_available() = True` |
| 本机解释器 | `C:\Users\18474\AppData\Local\Programs\Python\Python311\python.exe`，**torch 2.7.1+cu126 / numpy 2.2.6 / matplotlib / scipy / PyYAML 齐备** |
| 磁盘余量 | C: 43.8 GB、D: 76.5 GB |

> 注：本机与 A 记录的那台（`D:\DualPath3D`，Python 3.13 + RTX 4060）**不是同一台**。
> 这正好把 A §8.3「没有在第二台机器上复验过」这条未闭合项补上：B 在自己机器上重跑 A 的链路并逐项对账（见 §6）。

---

## 3. 方法设计（快通路到底怎么做）

### 3.1 数据流

```
data/processed/<pid>.npz (vertices N×3, faces, labels FDI, instances)
        │
        ├─(1) 稀疏化：体素降采样 或 最远点采样，取 n_sparse 个点（二选一，按实测时延定）
        │
        ├─(2) 稀疏基元：局部梯度幅值 + 局部点密度（快通路只读这两类）
        │
        ├─(3) 轻量点云网络 PointNet/PointMLP-lite → 逐点 FDI 分类（含背景 0）
        │
        ├─(4) 聚合 → results/roi/<pid>_roi.json（主 ROI + 逐牙位候选列表）
        │
        └─(5) 上采样回原始顶点 → results/mask_fast/<pid>_mask.npz（供统一评测算召回）
                                   + results/latency_fast.csv（逐例耗时）
```

### 3.2 稀疏化（二选一，按实测时延定）

- **体素降采样**：按 `voxel_size_mm` 网格化取每格质心，O(N)。
- **最远点采样（FPS）**：迭代取最远点，O(n_sparse·N)，但分布均匀、可复现。
- 计划：**两条都实现**（都不是「多策略对比实验」，而是同一个二选一决策所需的实测），
  在冻结集前 8 例上量单例时延，**把更快且召回不掉的那条写进 `configs/fastpath.yaml` 默认值**，
  另一条留在代码里但默认不启用，并在文档里写明取舍依据。

### 3.3 基元（严格按方案书：只加两类）

每个稀疏点 `p`（kNN k=16）：

| 特征 | 来源 | 属于哪类基元 |
| --- | --- | --- |
| `x, y, z` | 该点坐标，按病例质心平移、按全局尺度归一化 | **输入几何本身，不计入基元** |
| `grad` | 局部梯度幅值：kNN 邻域做局部平面拟合，取残差均值/半径（曲率代理） | ② 局部梯度幅值 |
| `dens` | 局部点密度：kNN 平均距离的倒数（归一化） | ④ 局部点密度 |

> 明确不喂给快通路：顶点法向、邻域曲率、形状矩、FDI 先验（那四类是慢通路的）。
> 坐标是任何点云网络的必要输入，不算「多读基元」——这句话要在报告里写明，否则会被反问。

### 3.4 网络（轻量，不自研）

`PointNet-lite`+ 残差 MLP：

- 逐点 MLP：`6 → 64 → 128`（BN + ReLU，两层残差块）
- 全局池化：max-pool → 128 维全局特征（把共享表征压成一只「牙列级」描述子）
- 逐点头：`(128+128) → 256 → 256 → K`，K = 类别数
- 参数量目标 **< 0.5 M**；单例前向（2048 点）在 T550 上应为毫秒级

**类别数不写死**：K 与 FDI→下标映射在**训练脚本里从 `data/processed` 的标签统计得到**，
并随 ckpt 一起存盘（`classes` 字段），推理时从 ckpt 读回。

### 3.5 训练策略

- 损失：加权交叉熵（对背景与稀有牙位加权），标签平滑 0.05
- 优化：Adam，lr 1e-3，余弦退火，weight_decay 1e-4
- 增强（**只做一套**，不做多套消融）：绕牙弓主轴随机旋转 ±15°、尺度抖动 ±5%、逐点随机丢弃 10%
- 选点：按**验证集的牙位召回**选 `best.pt`（与验收判据同向），同时存 `last.pt`
- 复现：固定 seed（20261012），记录 commit 与 config_hash

### 3.6 从逐点预测到 ROI

对每个预测出的 FDI 牙位 `c ≠ 0`：

- `center_xyz` = 该类预测点的坐标均值
- `radius_mm` = 该类预测点到中心的 **95 分位**距离（抗离群；不用最大值，避免单点爆半径）
- `score` = 该类预测点的平均 softmax 置信度
- 过滤：点数 < `min_points`（默认 4）的类丢弃

**主 ROI**（冻结接口的 4 字段）= 所有「预测为牙齿」的点合成的**牙列承载区**：
中心取全体牙齿点均值，半径取 95 分位距离，`score` 取平均置信度。语义是
「慢通路该去哪一块找牙」，是 4 字段单 ROI 语义下最有意义的解释。

### 3.7 从逐点预测到掩膜（只为算召回）

稀疏点本身就是从原始网格顶点里选出来的 → 用**最近邻**把稀疏点的 FDI 标签铺回全部顶点
（每个原始顶点取最近稀疏点的标签；稀疏点自身取自身标签）。落盘为
`results/mask_fast/<pid>_mask.npz`（`labels` + `vertices`，`instances` 由
`loaders.instances_from_labels` 现推，口径与 `metrics.py` 一致）。

这样 `evaluate.py --split frozen --pred results/mask_fast` 就能给出**召回**，
与「同 FDI 且 IoU ≥ 0.5 才算命中」的既有口径**完全一致，不另写指标**。

---

## 4. 交付物清单（对照方案书 5.1 的 B 行逐条落地）

| # | 方案书要求的产出 | 本计划落地路径 | 状态 |
| --- | --- | --- | --- |
| 1 | `dp3d/fastpath/model.py` | `dp3d/fastpath/model.py`（网络）+ `sparse.py`（采样与基元）+ `roi.py`（聚合与出图） | 待做 |
| 2 | `scripts/train_fast.py` | 同路径，训练入口 | 待做 |
| 3 | `scripts/infer_fast.py` | 同路径，推理入口（`--pid` / 全划分 / 阈值扫描） | 待做 |
| 4 | `configs/fastpath.yaml` | 同路径，全部阈值与路径（**不内联硬编码**） | 待做 |
| 5 | `checkpoints/fastpath/best.pt` + `last.pt` | 同路径，权重 + `classes` + 训练元信息 | 待做 |
| 6 | `results/roi/<pid>_roi.json` | 冻结测试集 24 例（另跑 val 12 例做阈值标定） | 待做 |
| 7 | `results/metrics_fast.json` | 由 `evaluate.py` 在冻结集上产出（E1 只走快通路） | 待做 |
| 8 | `results/figures/fast_pr.png` | 置信度阈值的 PR 曲线 + 「稀疏点数–召回/耗时」曲线 | 待做 |
| 9 | （附加）`docs/plan_taskB.md`、`docs/fastpath.md`、`docs/B_module_handover.md` | 计划 / 方法 / 交接说明 | 待做 |
| 10 | （附加）`results/latency_fast.csv` | 逐例耗时日志，供 `evaluate.py --latency` 读 | 待做 |

### 4.1 关于 `results/roi/<pid>_roi.json` 的一处接口增量（**需要 A 确认**）

冻结接口只定义了 **4 个字段**，是**单 ROI 语义**；但一个牙列有 10–15 颗牙，
「候选牙位 ROI」天然是**列表**（方案书 4.2 原文就是「候选区域列表」，降级预案也写
「退为多候选区域列表」）。本计划的处理：

- **4 个固定字段原样保留、类型不变**（主 ROI = 牙列承载区），A 侧
  `loaders.load_roi()` 可直接读、无需改动；
- **新增一个 `rois` 字段**承载逐牙位候选列表（`fdi / center_xyz / radius_mm / score / n_points`），
  供 C 裁剪单颗牙邻域、供 D 做仲裁；
- 这是**纯增量**（旧读取方不受影响），但按纪律（kickoff §4「改接口先改本节」）**列为待 A 确认项**，
  写进交接文档，不悄悄改。

---

## 5. 验收判据（逐条可复现，不许自证）

| 判据 | 阈值 | 用什么证明 |
| --- | --- | --- |
| J1 推理可跑 | 退出码 0 | `python scripts/infer_fast.py --ckpt checkpoints/fastpath/best.pt --pid <pid>` 在冻结集逐例跑完 |
| J2 ROI 落盘 | 24 份 | `results/roi/` 文件数 == 冻结集例数，且每个都过 4 字段 schema 校验 |
| J3 召回 | **≥ 0.95**（均值，冻结集） | `python scripts/evaluate.py --split frozen --pred results/mask_fast --latency results/latency_fast.csv` |
| J4 单例耗时 | **≤ 2.0 s**（均值） | 同一条评测命令里的 `latency_s` |
| J5 不抢 C 的位置 | — | `results/mask/` 零改动（B 只写 `results/mask_fast/`） |
| J6 可复现 | 同机器重跑一致 | 连跑两次 `infer_fast.py`，指标逐位一致（耗时允许 ±5%） |
| J7 不写死类别数 | — | 改 `configs/fastpath.yaml` 的类别来源后重训，K 随数据变；ckpt 里存 `classes` |
| J8 仪器 | — | 报告写明实测机器（本机 T550 / Python 3.11 / torch 2.7.1+cu126） |

**E1（只走快通路）** 就是 J3+J4 那一组数，写进报告时注明「单例耗时含读网格 + 稀疏化 + 前向 + 上采样 + 落盘」。

---

## 6. 复现性纪律（对 A 的未闭合项负责）

A §8.3 留了一条未闭合项：「没有在第二台机器上复验过」。B 的机器就是第二台，因此：

1. **先重跑 A 的链路再开工**：`evaluate.py --verify-against results/_demo_real/metrics_frozen.golden.json`。
2. **预期结果与处理口径**（提前写死，避免事后解释）：
   - `dice_macro / dice_micro / recall` 只依赖 numpy 与标签，**必须逐位一致**；
   - `hd95_mm` 在 A 的机器上走 numpy 分块路径、在本机走 `scipy.cKDTree` 路径（本机装了 scipy），
     **允许出现末位差**；一旦不一致，**不修改金标准**，而是把「两条路径的实测差」写成
     一份证据文件，并把 A 的 §8.3 从「未复验」推进为「已在本机复验，HD95 路径差异有实测数值」。
3. **绝不**为了让比对通过去重刷 A 的金标准（那是 A 的冻结产物）。

---

## 7. 执行顺序（本计划的落地步骤）

| 步 | 动作 | 产出 | 判据 |
| --- | --- | --- | --- |
| S0 | 建包：`DualPath3D_B\DualPath3D\` = A 包 + B 目录 | 目录就位 | 能跑通 A 的 `evaluate.py` |
| S1 | 先跑 A 的复现比对（§6） | `docs/repro_on_B_machine.md` | 三项逐位、HD95 差异有数 |
| S2 | 写 `dp3d/fastpath/{sparse,model,roi}.py` + `configs/fastpath.yaml` | 代码 + 配置 | 单元自检：前向形状对、采样可复现 |
| S3 | 写 `scripts/train_fast.py`，在 84 例上训练 | `checkpoints/fastpath/best.pt` | val 召回曲线收敛 |
| S4 | 稀疏化二选一决策（体素 vs FPS） | `docs/fastpath.md` 里的时延表 | 有实测秒数 |
| S5 | 写 `scripts/infer_fast.py`，冻结集 24 例推理 | `results/roi/*.json`、`results/mask_fast/*.npz`、`results/latency_fast.csv` | J2 通过 |
| S6 | 跑统一评测 | `results/metrics_fast.json` | **J3 召回 ≥ 0.95、J4 ≤ 2.0 s** |
| S7 | 阈值扫描出图 | `results/figures/fast_pr.png` | 图里数字与 JSON 对得上 |
| S8 | 文档与交接：`docs/plan_taskB.md`、`docs/fastpath.md`、`docs/B_module_handover.md`、更新 `docs/log.md`、`data/MANIFEST.md` 登记权重 | 文档齐 | 换个人照文档能重跑 |

---

## 8. 风险与降级（预写死，触发即用）

| 风险 | 触发信号 | 降级动作 | 报告怎么写 |
| --- | --- | --- | --- |
| 召回 < 0.95 | J3 不达标 | ① 先看是不是第三磨牙 28/38/48（训练集没有、只在冻结集出现）拖的；② 退为「多候选区域列表 + 下调默认置信度阈值」，用召回–耗时曲线说明取舍 | 如实写「第三磨牙子集召回单列」，不合并掩盖 |
| 过拟合（84 例偏少） | val 召回高、冻结低 | 加大增强强度 / 降参数量 / 早停 | 写清训练集规模与划分 |
| 显存或时延不够 | 单例 > 2.0 s | 降 `n_sparse`（2048 → 1024/512），用「稀疏点数–召回/耗时」曲线选点 | 写清所选工作点与代价 |
| 类别空间跨划分不一致 | 冻结集出现训练集没有的 FDI | 类别空间按**全数据集标签空间**定义（不是按训练划分），并在报告里明说这是标签空间而非划分泄漏 | 单列第三磨牙召回 |
| GPU 不可用 | CUDA 报错 | 切 CPU（`config.device: cpu`），网络足够小，时延仍在 2 s 内 | 报告写明 CPU/GPU 两套实测 |

---

## 9. 本计划明确**不做**的事（与三周削深口径一致）

- 不做第二条基线网络、不做多种稀疏化的对照矩阵（只做二选一决策）；
- 不做二维切片基线（B 的模块里不出现图像域）；
- 不做多套三维增强的消融；
- 不另写指标实现（一律走 `dp3d/eval/metrics.py` + `scripts/evaluate.py`）；
- 不新增人口脚本名（只用 `train_fast.py` / `infer_fast.py`）；
- 不把真实预测只丢在别的目录等兜底（掩膜写 `results/mask_fast/<pid>_mask.npz`，第 1 顺位）；
- 不修改 A 的 `data/`、`configs/data.yaml`、`configs/eval.yaml`、`dp3d/eval/metrics.py`、
  `results/metrics_frozen.json` 与两份金标准。
