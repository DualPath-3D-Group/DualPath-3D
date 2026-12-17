# 复现指南

## 1. 环境

建议 Python 3.11。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

GPU 训练需要与驱动匹配的 PyTorch。纯几何阶段只依赖 NumPy、Matplotlib 等轻量组件。

## 2. 数据准备

仓库已经包含处理后的病例数据。需要从原始数据重新制备时，按官方入口获取 Teeth3DS 数据集，并放到：

```text
data/raw/teeth3ds_subset/
```

数据来源、许可和目录结构见 [data-and-models.md](data-and-models.md)。

## 3. 数据制备

```powershell
python scripts\prepare_data.py --config configs\data.yaml
```

预期得到：

```text
data/processed/<pid>.npz
data/splits/patient_split.json
data/splits/frozen_testset.csv
data/splits/split_manifest.json
```

划分按患者完成，train / val / frozen 为 84 / 12 / 24 个单颌样本。

## 4. 训练语义快路

```powershell
python scripts\train_fast.py --config configs\fastpath_binary.yaml
```

正式权重路径：

```text
checkpoints/fastpath_binary/best.pt
```

仓库已包含权重 `checkpoints/fastpath_binary/best.pt`。重新训练时可将新权重写回该路径。

## 5. 一键运行推理、几何和评测

```powershell
python scripts\run_pipeline.py --split frozen
```

流程会依次执行：

1. 语义快路推理；
2. 几何实例化与 FDI 编号；
3. 统一指标评测。

## 6. 分阶段运行

### 语义快路

```powershell
python scripts\infer_fast.py `
  --config configs\fastpath_binary.yaml `
  --ckpt checkpoints\fastpath_binary\best.pt `
  --split frozen
```

输出：

```text
results/fastpath/masks/<pid>_mask.npz
results/fastpath/roi/<pid>_roi.json
results/fastpath/latency_binary.csv
```

### 几何实例化

```powershell
python scripts\run_geometry.py --split frozen_test
```

输出：

```text
results/geometry/mask_inst/<pid>_inst.npz
results/geometry/fdi/<pid>_fdi.json
results/geometry/metrics_frozen_test.json
```

### 单独评测

```powershell
python scripts\evaluate_geometry.py --split frozen_test -v
```

## 7. 交付核验

```powershell
& .\scripts\verify_product.ps1
```

检查项包括 Python 包路径、最终指标、阶段指标、演示页面和公开数据边界。

## 8. 展示

```powershell
.\打开演示.cmd
```

或直接打开 `demo/index.html`。

## 9. E6语义概率与窄带图割

[完整复现步骤](chain-cut.md)。E6需要语义牙位检查点 `checkpoints/fastpath/best.pt`，不是二分类权重。`--no-cut`为同源MRF基线，缺省仅图割，显式 `--tau 0.84` 复现探索性路由；阈值待val复核。结果写入 `results/reproduced/`，CSV自动与JSON同前缀，避免覆盖原证据。

无需病例数据的核验：

```powershell
& .\scripts\verify_product.ps1
python -m unittest discover -s tests -v
```

测试包含标签转换、求解保护、路由与JSON/CSV汇总。实际图割测试需PyMaxflow，缺失时明确跳过。
