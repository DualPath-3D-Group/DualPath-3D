# 数据目录

公开仓库只保存数据来源台账、患者级 split 和文件清单，不保存 Teeth3DS 病例本体。

```text
data/
├── raw/
│   ├── README.md
│   ├── SOURCES.json
│   └── SOURCES.md
├── splits/
│   ├── patient_split.json
│   ├── frozen_testset.csv
│   └── split_manifest.json
├── processed/        # 本地恢复，不入 Git
└── MANIFEST.md
```

数据许可见 [docs/data-license.md](../docs/data-license.md)。
