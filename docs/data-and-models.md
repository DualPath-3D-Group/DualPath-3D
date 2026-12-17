# 数据、权重与恢复

## 仓库内容

项目数据来自 Teeth3DS / 3DTeethSeg'22，原始数据集许可为 **CC BY-NC-ND 4.0**。

本仓库公开提供以下产品交付物：

- 源码、配置、脚本与产品文档；
- 聚合指标、评测结果、图表与实验记录；
- 处理后病例、患者级划分与预测结果；
- 语义快路模型权重；
- 病例派生的 3D 查看器数据与离线演示平台。

原始 Teeth3DS 数据集本体、下载压缩包与大型中间数据不在仓库内。数据的获取方式和来源记录见 [data-acquisition.md](data-acquisition.md)、[data-license.md](data-license.md) 与 [data/raw/SOURCES.md](../data/raw/SOURCES.md)。

## 文件结构

处理后病例位于：

```text
data/processed/<pid>.npz
```

语义快路权重位于：

```text
checkpoints/fastpath_binary/best.pt
```

二分类推理产物位于：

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

引用第三方数据集或再次使用其原始材料时，请查阅：

- [data-license.md](data-license.md)
- [data-acquisition.md](data-acquisition.md)
- [data/raw/SOURCES.md](../data/raw/SOURCES.md)

## E6 运行说明

E6 使用语义牙位检查点 `checkpoints/fastpath/best.pt`、`configs/fastpath_research.yaml` 与对应的处理后数据和划分。二分类权重仅用于二分类快路。运行时记录实际类别清单与概率列；`prob33` 的列宽不代表模型具有 33 个输出类别。
