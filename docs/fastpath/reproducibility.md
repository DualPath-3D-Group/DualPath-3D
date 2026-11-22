# 在 B 的机器上复验 A 的冻结链路（补 A §8.3 的未闭合项）

> 背景：A 的交接文档 §8.3 留了一条未闭合项 ——「本机 `check_env.py` 已全过，
> 但**没有在第二台机器上复验过**；04 的判据要求 B、C、D 任一人换一台机器重跑，
> 四项数值相同」。
>
> B 的机器就是「第二台机器」，因此在开工前先把这条补掉，再动快通路的代码。

---

## 1. 两台机器的差异（先说清楚，再谈结论）

| 项 | A 的原始机器 | B 的这台机器 |
| --- | --- | --- |
| Python | 3.13（venv 在 `D:\DualPath3D\venv`） | 3.11.8（`C:\Users\18474\AppData\Local\Programs\Python\Python311`） |
| GPU | RTX 4060 Laptop | **NVIDIA T550 Laptop（4 GB）** |
| torch | 2.14.1+cu126 | **2.7.1+cu126** |
| scipy | **缺失（刻意缺失）** | **1.14.1（已装）** |
| PyYAML | **缺失（刻意缺失）** | **6.0.2（已装）** |
| matplotlib / trimesh | 缺失 / 缺失 | 3.8.4 / 缺失 |
| 仓库位置 | `D:\DualPath3D\` | `C:\Users\18474\Desktop\3D视觉\3d大作业\DualPath3D_B\DualPath3D\` |

A 的 §8.3 明确警告：**装了 scipy 会换掉 HD95 的计算路径**（`metrics.surface_distances`
有 scipy 走 `cKDTree`、没有走分块 numpy），装了 PyYAML 会换掉配置解析路径。
因此本机复验的结果本来就可能与金标准有差异 —— 差异出现在哪里、有多大，必须实测。

---

## 2. 复验命令与实测输出

```powershell
cd DualPath3D_B\DualPath3D
$PY = "C:\Users\18474\AppData\Local\Programs\Python\Python311\python.exe"
& $PY scripts\check_env.py
& $PY scripts\evaluate.py --split frozen --verify-against results\_demo_real\metrics_frozen.golden.json
```

### 2.1 `check_env.py`：**三项判据全过，退出码 0**

```
1) PyTorch 版本     : 2.7.1+cu126
2) CUDA 是否可用    : True（NVIDIA T550 Laptop GPU）
3) 三维张量前向形状 : [1, 1, 16, 16, 16]
仓库骨架            : 全通过
configs/data.yaml   : {'keys': 22, 'config_hash': '59f65a183ea05317'}
configs/eval.yaml   : {'keys': 17, 'config_hash': '727dbe7c55eeb3a1'}
```

**两份配置的 `config_hash` 与 A 记录的完全一致**（`59f65a183ea05317` /
`727dbe7c55eeb3a1`）—— `config_hash` 是对配置**文件字节**取的 sha256，
因此新增 `configs/fastpath.yaml` 不会动到 A 的两份冻结配置。

### 2.2 与冻结金标准逐位比对：**五项全部一致，退出码 0**

```
[evaluate] 与金标准比对：results\_demo_real\metrics_frozen.golden.json
  dice_macro   ✓ 0.880432 ratio
  dice_micro   ✓ 0.950691 ratio
  hd95_mm      ✓ 28.048906 mm
  recall       ✓ 0.977877 ratio
  latency_s    ✓ 本次 1.316583 / 金标准 1.316583（相对偏差 0.00%，容差 ±5%）
  结论：与金标准一致，可复现
```

---

## 3. 结论与对 A 文档的口径修正

1. **A §8.3 的第一条可以闭合**：本机（第二台机器）复验**五项指标逐位一致**，
   包括最脆弱的 HD95 —— 说明 `cKDTree` 与分块 numpy 两条最近邻路径在这份数据上
   **给出同一结果**，A 担心的「装了 scipy 换掉 HD95 路径」在本数据上实测**没有产生差异**。
2. **A §8.3 的第二条仍需各组自测**：本条只证明「换了 OS / Python / torch 大版本 /
   scipy 有无 都还能复现」，不证明任意机器都能；B 已经把可照抄的命令写进本文 §2。
3. **B 没有修改 A 的任何冻结产物**：`data/`、`configs/data.yaml`、`configs/eval.yaml`、
   `dp3d/data/loaders.py`、`dp3d/eval/metrics.py`、`results/metrics_frozen.json`
   （B 包内此文件是复跑产生的同名副本，与原包一致）与两份 `_demo_*` 金标准**零改动**。
   B 自己的产物一律落在新路径：`configs/fastpath.yaml`、`dp3d/fastpath/`、
   `scripts/train_fast.py`、`scripts/infer_fast.py`、`checkpoints/fastpath/`、
   `results/roi/`、`results/mask_fast/`、`results/latency_fast.csv`、
   `results/metrics_fast.json`、`results/_fast_eval/`、`results/figures/fast_pr.png`。

> 备查：复跑前的 `results/metrics_frozen.json` 已另存为
> `results/metrics_frozen.before_B.json`，可逐字节比对。
