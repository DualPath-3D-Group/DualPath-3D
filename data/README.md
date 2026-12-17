# 数据目录

本仓库已改为**私有仓库**，随仓库交付处理后的病例数据与患者级 split；原始 Teeth3DS 数据本体与中间数据仍不入库。

```text
data/
├── raw/                # 数据来源台账（README / SOURCES.json / SOURCES.md）
├── splits/             # 患者级划分（patient_split / frozen_testset / split_manifest）
├── processed/          # 处理后病例网格 <pid>.npz（vertices/faces/labels/instances）
├── MANIFEST.md         # 全量文件清单（文件名 / 体积 / sha256 / 来源链接）
└── README.md           # 本文件
```

## 许可边界（重要）

数据来自 **Teeth3DS / 3DTeethSeg'22**，许可为 **CC BY-NC-ND 4.0**。处理后病例、预测 mask 与模型权重属于该数据集的衍生作品，**仅限团队内部交付，不得对外公开或再分发**。仓库为私有仓库即出于此考虑。

- 引用数据集须使用带版本号的文献：`Teeth3Ds+: An Extended Benchmark for Intra-oral 3D Scans Analysis`（arXiv:2305.18277）。
- 完整许可与口径纪律见 [docs/data-license.md](../docs/data-license.md)。
