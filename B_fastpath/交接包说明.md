# 交接包说明 · DualPath-3D（A 模块，2026-10-13）

> 这个包是 **A 的模块交接包**：数据与评测、环境与工程化、仓库规范与进度记录。
> 解包后请放在 **D 盘**（本项目所有内容都在 D 盘，C 盘不承载）。
> 解包路径建议：`D:\DualPath3D\`（与原始工程一致，脚本里的相对路径按这个布局）。
>
> **接手先读**：`docs\A_module_handover.md`（边界 / 接口冻结 / 验收判据与实测 / 复现命令 /
> 已修缺陷 / 未闭合项），再读 `deliverables\00_交付物索引.md`。

---

## 1. 包内有什么

| 位置 | 体量 | 内容 |
| --- | --- | --- |
| `README.md`、`requirements.txt`、`environment.yml`、`.gitignore` | <0.1 MB | 仓库入口、依赖分节、忽略规则 |
| `configs\` | <0.1 MB | `data.yaml`（`config_hash=59f65a183ea05317`）、`eval.yaml`（`727dbe7c55eeb3a1`） |
| `dp3d\` | <0.1 MB | 代码：`data/loaders.py`（读取与 FDI 校验）、`eval/metrics.py`（指标库） |
| `scripts\` | 0.1 MB | 三个 A 的入口脚本：`check_env.py`、`prepare_data.py`、`evaluate.py` |
| `data\processed\` | **23.2 MB** | **120 例真数据制备产物**（`.npz`）——B / C / D 直接开跑，不用重下 1.59 GiB 原始数据 |
| `data\splits\`、`data\MANIFEST.md` | <0.1 MB | 按患者的划分（84 / 12 / 24）、冻结测试集清单、数据与权重清单 |
| `data\raw\` | 0.11 MB | **只含三份台账**（`SOURCES.json` / `SOURCES.md` / `README.md`）：240 个原始文件的逐条直链、体积与 sha256 |
| `results\` | 2.1 MB | 指标 JSON、真网格口径金标准、自造样本口径金标准、失败案例库（25 例 + `index.csv`）、耗时日志、演示预测 |
| `docs\` | <0.1 MB | 8 份文档：交接说明、环境与排障、数据入口判定、许可口径、获取链路、开工清单、进度日志 |
| `deliverables\` | 0.5 MB | 00–09 号交付文档 + 两份数据表（`.xlsx` 权威版 / `.csv` 旧 14 列版）+ `_check_02.py` |
| `deliverables\ppt-export\export\` | 0.13 MB | 答辩 PPT 导出件（16 页，含讲稿备注） |
| `tools_data\` | 0.3 MB | **数据获取与核验工具链**：`fetch_subset.py`（增量下载）、`verify_sizes.py`（向服务端核体积 + `--fix`）、`scan_raw.py`（内容自洽性）、`make_raw_ledger.py`（生成台账）、`pick_targets.py`、`targets.txt`（240 个选定文件）、下载账本与两份源清单 |

**合计约 26.5 MB / 240 个文件**（其中 13 个是空目录的 `.gitkeep` 占位）。

> 包内每个空目录都放了 `.gitkeep` 占位文件。这不是装饰：**zip 不保存空目录**，
> 早期版本没放占位时，队友解包后 `check_env.py` 会报「缺少 11 个目录」并以**退出码 3** 结束——
> 一解包就过不了自检。占位文件也是仓库原本就该有的（`.gitignore` 里早就写了
> `!checkpoints/.gitkeep`、`!dist/.gitkeep`、`!results/**/.gitkeep` 这些放行规则，
> 但文件一直没建，等于规则落空）。

## 2. 故意没放什么（以及怎么补回来）

| 没放 | 原因 | 怎么补 |
| --- | --- | --- |
| `venv\`（4.0 GB / 16 500 文件） | 虚拟环境含绝对路径，复制过去必坏；且体积比包大 150 倍 | 见 §3 第 2 步，重建约 10 分钟 |
| `data\raw\teeth3ds_subset\`（**1.59 GiB / 240 文件**） | 太重；且同机队友本机已有 | 见 §4（三行命令，只补缺口） |
| `deliverables\ppt-export\` 的其余 229 个文件（13.5 MB） | PPT 构建工作区（中间 XML、脚本、逐版截图），不是交付物 | 不需要；成品是 `export\` 里那份 `.pptx` |
| 一批一次性探测脚本（`probe_*.py`、`dl_*.py`、`hf_tree.py`、`zip_remote.py` 等） | 探索过程的一次性产物，其中 `zip_remote.py` 从未跑通 | 不需要；要复现看 `tools_data\` 里那 5 个真正有用的 |

## 3. 收到包后的验收（约 30 分钟，做完就知道能不能用）

```powershell
# 0) 解包到 D 盘，假设得到 D:\DualPath3D\
cd D:\DualPath3D

# 1) 装包前必须先做这件事，否则会写爆 C 盘（真踩过：失败形式像"网络中断"，其实是磁盘）
$env:TMP = "D:\tmp"; $env:TEMP = "D:\tmp"
New-Item -ItemType Directory -Force D:\tmp, D:\pip-cache | Out-Null

# 2) 建虚拟环境（这一步替代没被打包的 venv\）
python -m venv venv
.\venv\Scripts\python.exe -m pip install numpy `
    --proxy http://127.0.0.1:7890 --cache-dir D:\pip-cache --no-warn-script-location
# torch 2.6 GB，建议先下到 D 盘再本地安装（国内镜像实测 1.33 MB/s）：
#   curl.exe -L -C - --retry 6 --retry-all-errors -o D:\pip-cache\torch.whl <cu126 轮子直链>
#   .\venv\Scripts\python.exe -m pip install D:\pip-cache\torch.whl --proxy http://127.0.0.1:7890

# 3) 环境自检：期望打印三项并退出码 0
.\venv\Scripts\python.exe scripts\check_env.py

# 4) 直接用包里的 data\processed + results 复核指标链路：期望"与金标准一致"、退出码 0
.\venv\Scripts\python.exe scripts\evaluate.py --split frozen `
    --verify-against results\_demo_real\metrics_frozen.golden.json

# 5) 若要自己从原始数据重跑到这一步（需要 §4 的原始数据）
.\venv\Scripts\python.exe scripts\prepare_data.py --config configs\data.yaml --emit-demo-pred
.\venv\Scripts\python.exe scripts\evaluate.py --split frozen --verify-against results\_demo_real\metrics_frozen.golden.json
```

**通过判据**：第 3 步退出码 `0`、第 4 步打印
`dice_macro / dice_micro / hd95_mm / recall` 四项逐位一致且耗时偏差在 ±5% 内、退出码 `0`。

> ⚠ **第 4 步的指标不是模型性能**：`results\mask\_demo\` 里的预测是**演示预测**
> （由真值故意退化而来）。它证明的是"指标链路在真实网格上可运行、可复现"。
> 真实模型预测落进 `results\mask\` 后必须重跑替换。

## 4. 要重建原始数据时（1.59 GiB，可断点续传）

脚本用**自身所在目录**找 `targets.txt`，所以把 `tools_data\` 放到 `D:\dp3d_scratch\` 再跑：

```powershell
New-Item -ItemType Directory -Force D:\dp3d_scratch | Out-Null
copy tools_data\* D:\dp3d_scratch\
cd D:\dp3d_scratch
$env:HTTPS_PROXY = "http://127.0.0.1:7890"     # Python 看不到系统代理，必须显式挂

python fetch_subset.py        # 按 targets.txt 增量下载；已存在且体积正确的直接跳过，可反复重跑
python verify_sizes.py --fix  # 向服务端要 Content-Length 逐个核对，不符的删掉重下
python scan_raw.py            # 内容自洽性：JSON 可解析、标签长度 == OBJ 顶点数、FDI 码合法
python make_raw_ledger.py     # 重新生成 data\raw\ 的三份台账
```

**为什么必须跑 `verify_sizes.py`**：下载脚本自称"体积不符不认账"，但当 `targets.txt`
里没有预期体积时那句形同虚设——**任何大小都算通过**。真数据里就这样混进过一个被截断的
JSON（本地 499 712 B，服务端真实 726 359 B），直到跑 `prepare_data.py` 才炸。
**体积判据必须向服务端要，不能只信本地账本。**

## 5. 许可（重要，别踩）

- 主选数据 **Teeth3DS / 3DTeethSeg'22 = CC BY-NC-ND 4.0**。该许可的 Section 2(a)(1)(b)
  **明确派生材料不可再分发**，因此：
  - 允许：开源**代码**、体重、文档；
  - **不允许**：公开分发**处理后的数据**（本包里的 `data\processed\` 与 `results\` 里的预测产物）
    ——它们只在**小队内**传，**不要上传公开仓库、公开网盘或课程公开区**。
- 引用请用 `https://arxiv.org/pdf/2305.18277`（v3 已更名 *Teeth3Ds+*），
  **不要引** `https://arxiv.org/abs/2210.06094`。
- 完整口径见 `docs\data_license.md`。

## 6. 接口冻结摘要（B / C / D 对接只看这一节就够）

| 项 | 约定 |
| --- | --- |
| 读取接口 | `dp3d.loaders.read_raw_mesh(mesh, labels, pid)` → 顶点、面片、逐顶点 FDI 标签、实例 |
| 预测落点 | **`results\mask\<pid>_mask.npz`**（第 1 顺位必胜）；不要把真实预测只丢在别处等兜底 |
| 指标 JSON | 固定 7 字段：`metric / value / unit / n / commit / config_hash / timestamp` |
| 允许写进报告的划分 | **只有 `--split frozen`** |
| 入口脚本 | 10 个文件名是唯一许可清单，不得新增；目前只有 A 的 3 个存在 |
| 退出码 | `prepare_data`：0 成功 / 2 无病例 / 3 泄漏检查未过 / 4 拒绝用自造样本覆盖真数据；`check_env`：0 全过 / 2 torch 问题 / 3 骨架或配置问题 |
| 类别数 | **不得写死**；FDI 合法码含 18 / 28 / 38 / 48（第三磨牙）与 0（牙龈） |

## 7. 还没闭合的事（不要当成已完成）

详见 `docs\A_module_handover.md` §8，四条最关键：

1. **指标仍是演示预测**，真实模型预测落盘后必须重跑替换，P11 主结果表才有数字可填。
2. **venv 刻意只装 numpy + torch**：金标准是在"scipy / PyYAML 缺失、代码走降级路径"下
   验证的；装了会换掉 HD95 计算路径、可能改变 `config_hash`，**装了必须重跑金标准比对**。
3. **没有在第二台机器上复验过**：04 的验收判据要求 B / C / D 换机器重跑数值相同。
4. **数据规模**：现 120 例，三周口径上限 300 例；**扩量会作废现有划分与金标准**，
   要扩就现在扩，别到 W3 再改。
