# 任务 B（快通路）交接包 —— 先看我

> **最终整合版说明**：本目录已放入统一交付包的 `B_fastpath/`。源码、配置、
> 聚合指标和文档已保留；Teeth3DS 原始/处理后数据、预测 mask、ROI 逐病例产物
> 和模型权重按数据许可及仓库纪律未上传 GitHub。数据恢复方式见仓库根目录
> `docs/数据与模型边界.md`。C 目录默认读取本目录。

## 当前推荐版本（2026-11-06，任务 B v3）

按项目最终版分工，任务 B 已改为**牙齿/牙龈二分类快通路**：

- 正式权重：`checkpoints/fastpath_binary/best.pt`
- 配置：`configs/fastpath_binary.yaml`
- 冻结集输出：`results/mask_fast_binary/`、`results/roi_binary/`
- 冻结集指标：`results/metrics_fast_binary.json`
- 结果与取舍：`任务B_v3_二分类结果.md`

该版本的快通路只输出 `0=牙龈、1=牙齿`，不再声称完成 FDI 编号。
逐牙实例化和 FDI 编号按分工交给任务 C。下面的旧 33 类说明保留作历史对照。

> 这个包**包含源码**。如果你打开只看得到 `.md` 和日志，说明拿错文件了
> （根目录那个 `任务B.zip` 只有 0.02 MB，是旧文档包，里面一个 `.py` 都没有）。

## 1. 这个包里有什么

```
configs/fastpath.yaml              快通路配置（路径与阈值唯一来源）
dp3d/fastpath/__init__.py          包说明
dp3d/fastpath/sparse.py            稀疏化 + 两类稀疏基元
dp3d/fastpath/model.py             EdgeConv 轻量点云网络
dp3d/fastpath/roi.py               ROI 聚合 / MRF 精修 / 出图
dp3d/fastpath/dataset.py           标签空间 / 稀疏样本缓存 / 增强
dp3d/fastpath/predict.py           单例推理（含集成与阈值）
scripts/train_fast.py              训练入口（十个人口脚本之一）
scripts/infer_fast.py              推理入口（含 --bench-sparse / --make-figure）
checkpoints/fastpath/best.pt       训好的权重（含 classes / config_hash）
checkpoints/fastpath/last.pt       最后一轮权重
results/roi/*.json                 冻结集 24 例的快通路输出（C 直接接这个）
results/metrics_fast.json          E1 只走快通路的五项指标
results/figures/fast_pr.png        召回–耗时曲线 + 置信度 PR 曲线
results/latency_fast.csv           逐例端到端耗时
docs/*.md                          计划 / 方法 / 交接 / 复现对账
任务B_规划与验收方案.md                开工前的计划
任务B_执行结果.md                    跑完之后的实际结果
```

## 2. 怎么用

这个包**保留了仓库相对路径**，直接解压覆盖到 A 的包根目录即可：

```
DualPath3D_A\DualPath3D\        ← A 的包
        ↑ 把本包内容覆盖进来
```

不会覆盖 A 的任何文件：B 的文件全部落在新路径上
（`dp3d/fastpath/`、`scripts/train_fast.py`、`scripts/infer_fast.py`、
`configs/fastpath.yaml`、`checkpoints/fastpath/`、`results/mask_fast/`、
`results/roi/`、`results/metrics_fast.json`）。

跑通一条：

```powershell
$PY = "C:\Users\18474\AppData\Local\Programs\Python\Python311\python.exe"
& $PY scripts\infer_fast.py --ckpt checkpoints\fastpath\best.pt --pid 01328DDN_lower
```

产出 `results\roi\01328DDN_lower_roi.json` 与
`results\mask_fast\01328DDN_lower_mask.npz`。

## 3. 关键数字（冻结集 24 例，只走快通路）

| 指标 | 实测 | 达标线 | |
| --- | --- | --- | --- |
| `recall` | **0.822548** | 0.95 | ❌ 未达标 |
| `latency_s` | **0.305073 s/例** | 2.0 | ✅ |
| `dice_macro` / `dice_micro` / `hd95_mm` | 0.744834 / 0.916289 / 2.499287 mm | — | 供 D 画帕累托图 |

召回未达标的原因与降级方案写在 `docs/B_module_handover.md` §6，**不要写成已达标**。

## 4. 接口（C 只需要看这一段）

`results/roi/<pid>_roi.json`：

```json
{
  "pid": "01328DDN_lower",
  "center_xyz": [x, y, z],
  "radius_mm": 31.0,
  "score": 0.73,
  "rois": [
    {"fdi": 43, "center_xyz": [x, y, z], "radius_mm": 4.45, "score": 0.87, "n_points": 71}
  ]
}
```

- 前四个字段是 A 冻结的接口，语义不变（主 ROI = 牙列承载区）
- `rois` 是本模块新增的逐牙位候选列表（待 A 确认）
- 坐标与 `data/processed/<pid>.npz` 的 `vertices` **同一坐标系**，单位 mm
- `radius_mm` 用 95 分位距离，不是包围球
- **召回只有 0.82，`rois` 会发生整颗牙 FDI 判错**：建议只用来裁剪定位，
  FDI 以 C 的逐顶点分割为准

用 `dp3d.data.loaders.load_roi(pid)` 直接读。
