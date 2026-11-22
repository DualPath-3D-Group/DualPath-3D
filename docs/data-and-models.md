# 数据、权重与公开边界

## 公开原则

项目数据来自 Teeth3DS / 3DTeethSeg'22，许可为 **CC BY-NC-ND 4.0**。
公开 GitHub 仓库遵循以下边界：

- 公开：源码、配置、文档、聚合指标和汇总统计；
- 不公开：原始网格、处理后病例、预测 mask、逐病例实例、模型权重及病例派生 viewer 数据。

## 为什么不上传权重

模型权重由第三方病例训练得到，且项目原始仓库约定权重不入 Git。需要完整本地运行时，从内部交付介质恢复。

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
