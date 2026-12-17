# 数据目录

本仓库公开提供处理后的病例数据与患者级 split，用于产品演示、评测与复现；原始 Teeth3DS 数据集与中间数据不在目录内。

```text
data/
├── raw/                # 数据来源台账（README / SOURCES.json / SOURCES.md）
├── splits/             # 患者级划分（patient_split / frozen_testset / split_manifest）
├── processed/          # 处理后病例网格 <pid>.npz（vertices/faces/labels/instances）
├── MANIFEST.md         # 全量文件清单（文件名 / 体积 / sha256 / 来源链接）
└── README.md           # 本文件
```

## 来源与许可

数据来自 **Teeth3DS / 3DTeethSeg'22**，原始数据集许可为 **CC BY-NC-ND 4.0**。本仓库公开提供项目使用的处理后病例、预测 mask、模型权重与离线演示数据，用于项目演示、评测与复现。第三方数据的原始条款与署名信息见 [docs/data-license.md](../docs/data-license.md)。

- 引用数据集须使用带版本号的文献：`Teeth3Ds+: An Extended Benchmark for Intra-oral 3D Scans Analysis`（arXiv:2305.18277）。
- 完整许可与口径纪律见 [docs/data-license.md](../docs/data-license.md)。
