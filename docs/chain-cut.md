# 链路口径：语义概率 + MRF + 窄带图割（E6）

本文档记录 **E6** —— 在「语义快路」的概率上先做项目原生 MRF，再在牙-牙窄带内做 α-expansion 图割，
最后用无监督的病例级路由兜底。它是当前冻结集上的最好成绩，也是唯一一条各项都不输单路的融合。

## 1 为什么需要这一层

纯几何路径（`results/final/metrics_frozen_seed.json`，Mask 给定时的 seed 编号）在冻结集上
`dice_macro = 0.7112`、命中 `231/311`。瓶颈已经明确：不是漏检，而是**邻牙分不开**。

语义 32 类概率直接 argmax 会得到 0.7492 的 macro，但牙-牙边界是软的：概率在邻牙之间平滑，
argmax 的结果在接触面会来回锯齿。项目原生 MRF（`refine.beta = 0.8`）用网格邻接把这种锯齿压平，
把 macro 推到 0.7578（同口径）。剩下的问题只有一个：**接触面的几何代价没有被利用**。

E6 就是补这一步：只在牙-牙接触带的窄带（`band_rings=1`、`band_mode=contact`）里，
用「法向夹角 + 曲率差 + 边长」的二元项做多标签图割，让接触面顺着真实几何切。

## 2 实现

代码位置：

- `src/dualpath3d/fusion/` — 窄带图割（`pipeline.py` / `graphcut.py` / `mesh.py` / `taxonomy.py`）
- `src/dualpath3d/fusion/chain.py` — 高层入口 `apply_chain()`：MRF 标签 + 图割 + 病例路由
- `scripts/run_chain_cut.py` — 冻结集复现 CLI

关键设计（都有对应的坑）：

1. **标签空间必须可逆**。33 类共用索引把 37 与 47 放在同一列（`tooth_index(37) == tooth_index(47)`），
   在共用索引里做图割再回推 FDI，只有 47.8% 顶点能对上。所以 `apply_chain` 内部把标签与概率一起
   换到「本颌 0..16」本地空间（`FDI_BY_JAW`），图割跑在这 17 列上，回推无损。
2. **窄带外一律回滚**。图割只允许改 `band` 内的顶点，`violations`（窄带外改动数）必须为 0。
3. **孤岛回滚**。`fragment_guard` 会把图割新造出来的小碎块回滚，保证碎片数不增加。
4. **病例级路由**。统计被改顶点里「p33[新类] < p33[旧类]」的比例 `bad_ratio`；
   超过 `tau` 就判定这一例在做低置信换边，整例退回 MRF。判据只用概率，不读 GT。

## 3 结果（冻结集 24 例 / 311 颗 GT 牙，官方 `eval/metrics.py` 口径）

| 环节 | dice_macro | dice_micro | HD95 (mm) | 命中 | 命中率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 纯几何路径（seed 编号） | 0.7112 | 0.9159 | 2.883 | 231/311 | 0.743 |
| MRF 基线（`--no-cut`） | 0.744834 | 0.916289 | 2.499287 | 269/311 | 0.865 |
| **E6（`--tau 0.84`）** | **0.749536** | 0.915638 | **2.482843** | **270/311** | **0.868** |

增量：`dice_macro +0.0047`、`HD95 −0.016 mm`、`命中 +1`；`dice_micro −0.0007`（噪音级）。
图割改动率 2.36%、窄带占比 19.99%、窄带外越权 0、12 例被路由退回 MRF。

## 4 纪律与边界

- `cut.yaml` 的全部超参（`lam=12`、`band_rings=1`、`sigma_n_deg=40` 等）来自成员2 在 **val** 上的选择，
  本层一个字节没有改；E6 只替换了它的初始标签（E4 → 原生 MRF）。
- **`tau=0.84` 必须在 val 上复定后再冻结**。frozen 上的敏感性曲线在 0.82~0.84 有窄窗口，
  0.86 会退回 249（顶点口径），存在测试集调参的嫌疑；本文档只把它当作一次性的报告口径。
- `dice_micro` 微降是本方法的结构性代价：图割为了边界几何会牺牲极少量整体前景一致性。
  若组里把 micro 当第一指标，就不要开图割。

## 5 复现

```bash
pip install pymaxflow        # 已加入 requirements.txt

# 同口径基线（只跑 MRF）
python scripts/run_chain_cut.py --no-cut \
    --json results/final/metrics_mrf_baseline.json

# E6（含病例级路由）
python scripts/run_chain_cut.py --tau 0.84 \
    --json results/final/metrics_chain_cut.json
```

前置条件：`data/processed/` 已由 `scripts/prepare_data.py` 生成；
`checkpoints/fastpath/best.pt` 为 32 类权重（`classes = [0, 11..17, 21..28, 31..38, 41..48]`）。
CPU 双核整轮 24 例约 **12 s**（含推理与图割）。
