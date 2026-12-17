# 来源与版本

当前仓库已经按产品功能重组。原 A/B/C/D 四条工作线没有丢失，但不再作为一级目录。

## 最终采用版本

| 原始工作线 | 最终版本 / 保存时间 | 在统一产品中的位置 |
| --- | --- | --- |
| A：数据与评测 | 2026-11-13 定稿，2026-11-15 保存 | `src/dualpath3d/data`、`src/dualpath3d/eval`、`results/final`、`docs/evidence` |
| B：语义快路 | 2026-11-06，v3 二分类 | `src/dualpath3d/fastpath`、`configs/fastpath_binary.yaml`、`results/fastpath` |
| C：几何实例与编号 | 2026-11-15，seed 收尾版 | `src/dualpath3d/geometry`、`configs/geometry.json`、`results/geometry` |
| D：产品展示 | 2026-11-15 18:58，ConsultLink | `demo/`、`docs/consultlink` |

## 保留原则

- A 最终指标优先于 D 中的展示副本；重复副本已删除。
- C 阶段结果与最终融合配置分开记录，数字不混用。
- 研究态 33 类快路保留为对照，不作为最终产品接口。
- 旧 y_rank 结果明确作废。
- 负结果和切分调优证据继续保留，避免重复踩坑。

## 来源索引

- A 的数据、评测与结果证据：`src/dualpath3d/data`、`src/dualpath3d/eval`、`results/final`、`docs/evidence/`
- B 的来源和交接细节：`docs/fastpath/`
- C 的完整报告与负结果：`docs/geometry/`
- D 的协作体验设计与实现：`docs/consultlink/`
- 历史复现脚本：`scripts/evidence/`

原始任务排期、内部沟通稿和汇报话术不再作为产品文档公开。历史脚本保留用于审计，不承诺在当前统一产品接口下直接运行。
