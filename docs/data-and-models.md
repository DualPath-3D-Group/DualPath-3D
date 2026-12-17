# 数据、权重与公开边界

## 公开原则（2026-12 更新）

项目数据来自 Teeth3DS / 3DTeethSeg'22，许可为 **CC BY-NC-ND 4.0**。

收尾阶段为便于线下演示，仓库已改为**私有仓库**，并随仓库交付处理后病例、模型权重与 viewer 数据。但许可边界不变：

- 可内部交付：源码、配置、文档、聚合指标、处理后病例、模型权重、病例派生 viewer 数据；
- **不得对外公开**：以上任何由 Teeth3DS 派生的数据/权重（ND 条款禁止再分发衍生作品）。

一句话：**私有仓库内完整交付，对外只公开代码与文档。**

## 权重入 Git 的说明

模型权重由第三方病例训练得到，此前约定权重不入公开 Git。改为私有仓库后，权重随仓库交付以支撑本地复现与演示；对外发布前须移除。

## 本地恢复结构

将内部交付中的处理后数据恢复为：

```text
data/processed/<pid>.npz
```

将语义快路权重恢复为：

```text
checkpoints/fastpath_binary/best.pt
```

将 B 二分类推理产物恢复为：

```text
results/fastpath/masks/<pid>_mask.npz
results/fastpath/roi/<pid>_roi.json
```

## 环境变量

几何阶段支持重定位：

```powershell
$env:DP3D_DATA_ROOT = "D:\DualPath-3D\data"
$env:DP3D_RESULTS_ROOT = "D:\DualPath-3D\results"
```

## 引用与许可

使用本项目数据前，请查阅：

- [data-license.md](data-license.md)
- [data-acquisition.md](data-acquisition.md)
- [data/raw/SOURCES.md](../data/raw/SOURCES.md)

不得将患者病例、预测 mask 或由病例数据恢复出的内容重新发布。

## E6恢复补充

需要内部语义牙位检查点 `checkpoints/fastpath/best.pt`、`configs/fastpath_research.yaml` 与相同处理后数据/划分。二分类权重不能替代。记录实际类别清单与概率列；prob33宽度不代表模型有33个输出类别。
