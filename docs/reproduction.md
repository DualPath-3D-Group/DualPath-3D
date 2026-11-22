# 复现指南

## 1. 环境

建议 Python 3.11。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

GPU 训练需要与驱动匹配的 PyTorch。纯几何阶段只依赖 NumPy、Matplotlib 等轻量组件。

## 2. 数据恢复

Teeth3DS 数据本体不随公开仓库分发。先按官方入口获取数据，并放到：

```text
data/raw/teeth3ds_subset/
```

数据来源、许可和本地恢复细节见 [data-and-models.md](data-and-models.md)。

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

公开仓库不包含权重。恢复已有的本地权重时，将原交付包中的
`fastpath_binary` 目录复制到 `checkpoints/`。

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
