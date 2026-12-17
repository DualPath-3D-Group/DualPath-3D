# 模型权重

本仓库公开提供项目模型权重，用于产品演示、评测与复现。权重由 Teeth3DS 病例训练得到，第三方数据的原始许可与使用条件见 [docs/data-and-models.md](../docs/data-and-models.md)。

```text
checkpoints/
├── fastpath_binary/
│   └── best.pt        语义快路（二分类：牙/龈）交付权重，复现「融合 mask」入口
├── fastpath/
│   └── best.pt        语义快路研究态权重（33 类逐点 FDI），用于研究口径 / E6 恢复
└── README.md          本文件
```

## 恢复路径

- 语义快路（交付态）：`checkpoints/fastpath_binary/best.pt`
- 语义快路（研究态 33 类）：`checkpoints/fastpath/best.pt`（对应 `configs/fastpath_research.yaml`）

> 注意：二分类权重不能替代研究态权重；`prob33` 宽度不代表模型有 33 个输出类别。详见 [docs/data-and-models.md](../docs/data-and-models.md)。
