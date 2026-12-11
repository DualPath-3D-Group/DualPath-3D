# 命令入口

| 命令 | 作用 |
| --- | --- |
| `python scripts/check_env.py` | 检查运行环境 |
| `python scripts/prepare_data.py --config configs/data.yaml` | 数据制备 |
| `python scripts/train_fast.py --config configs/fastpath_binary.yaml` | 训练语义快路 |
| `python scripts/infer_fast.py --config configs/fastpath_binary.yaml --split frozen` | 语义推理 |
| `python scripts/run_geometry.py --split frozen_test` | 实例化与 FDI |
| `python scripts/evaluate_geometry.py --split frozen_test -v` | 逐牙评测 |
| `python scripts/run_pipeline.py --split frozen` | 一键执行后三步 |

`scripts/evidence/` 保存原 A 方案的审计脚本，仅用于历史复现，不属于当前产品主入口。

## E6入口

`run_chain_cut.py`：`--no-cut`为MRF基线，缺省为不路由图割，`--tau`启用路由；CSV随JSON前缀。见 [方法与复现](../docs/chain-cut.md)。
