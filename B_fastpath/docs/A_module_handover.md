# docs/A_module_handover.md —— A 模块交接说明

> **归属**：`deliverables\04_分工与交付全流程.md` 第一部分第 1 行
> ——「A｜数据与评测；兼环境与工程化、仓库规范维护、进度接口人」
> **用途**：B / C / D 换一台机器接手时，只看这一份就能（1）跑通数据与评测，
> （2）知道接口怎么对接，（3）知道哪里还没闭环——不用去猜。
> **状态**：2026-10-13 实测口径，所有数字都是本机跑出来的，不是推算。

---

## 1. 边界（我做什么、不做什么）

| | 内容 |
| --- | --- |
| **做** | 公开三维数据的获取与核验、网格统一与重采样、按患者划分防泄漏、冻结测试集、统一指标库与评测脚本；本机环境、依赖分节与排障记录；仓库骨架与规范维护；进度日志 |
| **不做** | 快通路 / 慢通路模型（B / C）、融合仲裁（D）、打包与答辩 PPT 制作（D） |
| **对 PPT 只供素材** | P4 选题依据、P5 数据选型论证、P11 实验与评测、A1 答辩问答预判前 4 问（内容来源见本文 §7） |

---

## 2. 交付物清单（全部在 `D:\DualPath3D\`，C 盘不承载本项目任何内容）

| 交付物 | 体量 | 用途 | 04 是否列为 A 的产出 |
| --- | --- | --- | --- |
| `dp3d/data/loaders.py` | 24 KB | 原始网格/标注读取、FDI 合法性校验、OBJ 与 JSON 对齐 | ✅ |
| `dp3d/eval/metrics.py` | 12 KB | 指标库：Dice（macro/micro）、HD95、牙位召回 | ✅ |
| `scripts/prepare_data.py` | 54 KB | 数据制备入口：探测、读取、重采样、划分、MANIFEST、演示预测 | ✅ |
| `scripts/evaluate.py` | 18 KB | 评测入口：算指标、写 7 字段 JSON、失败案例库、金标准比对 | ✅ |
| `scripts/check_env.py` | 8 KB | 环境三项判据 + 仓库骨架 + 配置解析 | 环境支 |
| `data/MANIFEST.md` | 44 KB | 「手上这份数据和权重是不是同一份」的判定依据 | ✅ |
| `data/splits/patient_split.json` | 7.5 KB | 按患者的划分（防泄漏） | ✅ |
| `data/splits/frozen_testset.csv` | 3.0 KB | 冻结测试集清单 | ✅ |
| `results/failure_cases/` | 25 例 + `index.csv` | 失败案例库（含逐例牙位级明细） | ✅ |
| `docs/env_notes.md` | 15 KB | 环境实测、代理/磁盘排障、C 盘写满处置记录 | ✅ |
| `docs/go_nogo_data.md` | 7 KB | 数据入口实测判定（由 `prepare_data.py` 生成 + 人工结论回填） | ✅ |
| `docs/data_license.md` | 6.5 KB | 许可合规口径（CC BY-NC-ND 4.0 的可做与不可做） | ✅ |
| `requirements.txt` | 2.4 KB | 依赖分节（基础 / GPU / 打包） | ✅ |
| `docs/data_acquisition.md` | 13 KB | 下载链路、体量预算、补全命令 | 附加 |
| `docs/kickoff.md`、`docs/log.md` | 9.8 / 1.2 KB | 开工清单、进度日志（进度接口人职责） | 附加 |
| `docs/A_module_handover.md` | 本文 | 交接说明 | 附加 |
| `data/raw/SOURCES.json` `.md` `README.md` | 43 KB / 62 KB / 2.8 KB | 240 个原始文件的逐条来源、体积、sha256 与许可 | 附加 |

**尚未有产出的目录（属 B / C / D，不是缺口）**：
`checkpoints/`、`dist/`、`reports/`、`results/{roi,pred,measure,figures}/` 目前均为空；
`scripts/` 下**只有 A 的三个**入口脚本，其余七个（`train_baseline.py`、`train_fast.py`、
`infer_fast.py`、`train_slow.py`、`infer_slow.py`、`reconstruct.py`、`run_compare.py`、
`run_all.py`）待各自归属方创建。**入口脚本清单是唯一许可清单，不得新增。**

---

## 3. 接口冻结（B / C / D 对接用）

### 3.1 读取接口

```python
from dp3d import loaders
vertices, faces, labels, instances, warns = loaders.read_raw_mesh(mesh_path, label_path, pid)
# vertices: (N, 3) float 顶点坐标（OBJ 每行 6 个数 x y z r g b，颜色已剥离）
# faces   : (M, 3) int   面片索引
# labels  : (N,)  int    逐顶点 FDI 牙位标签，0 = 牙龈
# instances: 实例 id 数组
# warns   : list[str]    解析告警（非静默降级）
```

- **严禁写死类别数**：`loaders.FDI_VALID` 用象限公式生成
  `{10*q+t | q∈{1,2,3,4}, t∈1..8}`，合法码为
  `11–17, 21–28, 31–38, 41–48` 与牙龈 `0`。
  **18 / 28 / 38 / 48 是第三磨牙，合法**；实测每例出现在 GT 里的类别数**不固定**
  （有 14 类、有含第三磨牙 16 类）。
- `metrics.dice_macro` 按「GT 中实际出现的牙位」取均值，不按固定类数取。

### 3.2 预测落点（关键，会被 `_demo` 抢）

`evaluate.py` 找预测的解析顺序是：

1. `<pred_dir>/<pid>_mask.npz`
2. `<pred_dir>/<pid>.npz`
3. `<pred_dir>/**/<pid>*.npz`（**递归兜底，会命中 `_demo` 子目录**）

所以 **B / C / D 的真实预测请写成 `results/mask/<pid>_mask.npz`**（第 1 顺位必胜），
不要只丢在别处等兜底；也不要让 `results/mask/_demo/` 一直留在正式评测目录里
（它现在是**演示预测**，见 §4.3 的口径警告）。

### 3.3 指标 JSON 字段（固定 7 个，不得增删）

```json
{ "metric": "dice_macro", "value": 0.880432, "unit": "ratio",
  "n": 24, "commit": "no-git", "config_hash": "59f65a183ea05317", "timestamp": "…" }
```

- **只有 `--split frozen` 的结果允许写进报告**。
- 当前 `config_hash`：`configs/data.yaml` = `59f65a183ea05317`、
  `configs/eval.yaml` = `727dbe7c55eeb3a1`。

### 3.4 退出码约定

| 脚本 | 码 | 含义 |
| --- | --- | --- |
| `prepare_data.py` | 0 | 成功 |
| | 2 | 没有可用病例 |
| | 3 | 患者级泄漏检查未通过 |
| | 4 | **拒绝**用自造样本覆盖真数据口径（需显式 `--force`） |
| `check_env.py` | 0 | 三项判据全过 |
| | 2 | torch 缺失或前向失败 |
| | 3 | 仓库骨架或配置有问题 |

---

## 4. 验收判据与实测结果

### 4.1 04 原文的判据

> 在干净环境依次执行 `python scripts/prepare_data.py --config configs/data.yaml`
> 与 `python scripts/evaluate.py --split frozen --pred results/mask/`，
> 能复现 `results/metrics_frozen.json` 里的 Dice、HD95、召回、单例耗时四项数值
> （耗时允许 ±5%，其余须逐位一致）；B、C、D 任一人换一台机器重跑，四项数值相同

### 4.2 实测（2026-10-13）

| 检查项 | 实测 |
| --- | --- |
| 数据落盘 | **240 文件 / 60 名患者 / 120 例扫描 / 约 1.59 GiB** |
| 与服务端逐文件体积核对 | **240/240 一致**，0 个不符（判据向服务端要 `Content-Length`，不只信本地账本） |
| 内容自洽性 | 120 例逐对扫：JSON 全可解析、`labels`/`instances` 长度与 OBJ 顶点数**逐例相等**、FDI 码全部合法 → **问题 0 条**；合计 13 959 580 顶点 / 27 903 475 面 |
| 制备 | 120 例全部进数据集、0 例被剔除；train 84 / val 12 / frozen_test 24（按患者，泄漏检查通过） |
| 评测 | 24 例产出五项指标（见 §4.3） |
| **重跑可复现** | 与冻结金标准 **Dice / HD95 / 召回逐位一致**，耗时偏差 **0.00%**（容差 ±5%），**退出码 0** |
| 环境 | `check_env.py` **三项全过、退出码 0**：torch `2.14.1+cu126`、CUDA 可用（RTX 4060 Laptop）、三维张量前向形状 `[1, 1, 16, 16, 16]` |

### 4.3 当前指标（`--split frozen`，n = 24）与口径警告

| 指标 | 均值 | 标准差 |
| --- | --- | --- |
| `dice_macro` | 0.880432 | 0.029551 |
| `dice_micro` | 0.950691 | 0.019704 |
| `hd95_mm` | 28.048906 mm | 3.608857 |
| `recall` | 0.977877 | 0.034664 |
| `latency_s` | 1.316583 s/例 | 0.072610 |

> ⚠ **这不是模型性能**：`results/mask/_demo/` 里的预测是**演示预测**
> （由 GT 故意退化而来，不是任何模型输出）。它证明的是**指标链路在真实网格上可运行、可复现**。
> `hd95_mm ≈ 28 mm` 偏大正是"随机退化会产生离群面"的必然结果，**不得当作算法效果引用**。
> 金标准：`results\_demo_real\metrics_frozen.golden.json`。

---

## 5. 复现命令（换机器照抄）

```powershell
cd D:\DualPath3D

# 0) 环境（Python 3.13；本机 venv 在 D:\DualPath3D\venv）
D:\DualPath3D\venv\Scripts\python.exe scripts\check_env.py     # 期望退出码 0

# 1) 只做数据入口探测（必须带 -only，否则探测后会继续跑一遍制备并覆盖数据）
D:\DualPath3D\venv\Scripts\python.exe scripts\prepare_data.py --config configs\data.yaml --check-availability-only

# 2) 真数据制备与评测
D:\DualPath3D\venv\Scripts\python.exe scripts\prepare_data.py --config configs\data.yaml --emit-demo-pred
D:\DualPath3D\venv\Scripts\python.exe scripts\evaluate.py --split frozen

# 3) 复现性自检（金标准逐位比对，全一致退出码 0）
D:\DualPath3D\venv\Scripts\python.exe scripts\evaluate.py --split frozen `
    --verify-against results\_demo_real\metrics_frozen.golden.json
```

**装包前必读**：pip 的临时目录与缓存必须指到 D 盘，否则 2.6 GB 的
torch 轮子会写爆只剩个位数 GB 的 C 盘，失败形式是**连接反复中断**
（看起来像网络问题，实际是磁盘）：

```powershell
$env:TMP = "D:\tmp"; $env:TEMP = "D:\tmp"
```

国际站点给 Python / curl / pip 用时要**显式挂代理**（Python 看不到系统代理）：
`--proxy http://127.0.0.1:7890`。

---

## 6. 本轮修掉的真缺陷（答辩时"实现方法"一节可用）

真数据接进来的过程中暴露并修掉 6 个**会真出事**的问题，全部有实测复现与验证：

| # | 症状 | 根因 | 修法 | 验证 |
| --- | --- | --- | --- | --- |
| 1 | 一个 JSON 被截断，**整轮 120 例跑挂** | 单文件解析失败直接抛异常，无跳过与告警 | `loaders._read_label_json` 捕获 `JSONDecodeError / UnicodeDecodeError / OSError` → 返回全 0 标签 + **明确告警**（降级但绝不静默） | 真数据 120 例全跑通 |
| 2 | 全 0 标签的病例会**污染指标分母** | 落盘发生在 FDI 校验**之前** | 落盘移到校验之后；`n_fdi_classes < 2` 的病例落盘前**剔除**并写入 `skipped`（MANIFEST / `split_manifest.json` / 终端三处都记） | 本次 0 例被剔除；逻辑已生效 |
| 3 | 真 pid 上 `int(str(pid)[-4:])` 抛 `ValueError`（`'ower'`） | 该写法只对 `SYN0001` 这类纯数字 pid 成立 | 新增 `pid_seed()` 用 **crc32**（注释写明**不能**换成内置 `hash()`，它带随机盐会破坏可复现性） | 120 例制备成功、重跑逐位一致 |
| 4 | 手滑跑一次兜底，**真数据的清单与划分被静默换掉** | `--source synthetic` 写的是同一批出口文件（`data/MANIFEST.md`、`data/splits/*`） | 默认**拒绝**（退出码 4），必须显式 `--force` | 实测：拒绝、退出码 4、`data/processed` 与 `data/splits` **零改动** |
| 5 | 跑"数据入口实测"却**把整个制备又跑了一遍** | `--check-availability` 不含 `-only` 时会继续走完整流程 | 运行前打印明确告警说明会覆盖哪些文件；文档统一改用 `--check-availability-only` | 实测两次：带 `-only` 探测完即返回 0 |
| 6 | 数据其实已经下到本地了，判定文档还写"仍需人工确认整包能否下载" | 判定分支只在"网络探测到真 ZIP"时给强结论，忽略了**本地已有实测落盘数据**这一更强证据 | 新增「**GO（已实测落盘）**」分支（依据 `n_pairs ≥ 20` 且解析通过） | 判定已更新为「GO（已实测落盘）」 |

另有一条**方法**层面的修正：**体积核验必须向服务端要判据**。
HuggingFace 的 `siblings` 接口**不带 size**，只信本地账本就会把
「截断文件」当成"通过"——实测那份坏文件本地 499,712 B、服务端 726,359 B。
`D:\dp3d_scratch\verify_sizes.py` 用 6 并发 `curl -I` 取服务端 `Content-Length`
逐文件比，`--fix` 可删掉重下。

---

## 7. A 负责的答辩页素材在哪

| 页 | 内容 | 素材来源 |
| --- | --- | --- |
| P4 | 选题依据（为什么是三维任务而不是二维图像任务） | `deliverables\04` 第一部分第 1 行；课程四项提交物的硬约束 |
| P5 | 数据选型论证（主选 / 次选 / 兜底、判死颅面主线的依据、许可合规） | `deliverables\01_数据选型调研.md`（**先读文首「⚠ 口径更新（三周版）」**）、`docs\data_license.md`、`docs\go_nogo_data.md` |
| P11 | 实验与评测（评测口径与冻结测试集、主结果表、消融表） | 本文 §4 + `results\metrics_frozen.json`；**主结果表的数字目前只能写"待填入"**，因为 `_demo` 是演示预测 |
| A1 | 答辩问答预判前 4 问 | 本文 §8 的三条待确认项 + `deliverables\06_事实核验报告.md` |

---

## 8. 已知缺口与风险（**不得当成已完成**）

### 8.1 与数据 / 评测直接相关

- [ ] **指标口径**：`results/metrics_frozen.json` 目前是**演示预测**算出来的。
      B / C / D 的真实预测落进 `results/mask/` 后必须**重跑并替换**，
      P11 的主结果表才有数字可填。
- [ ] **数据规模**：现在 120 例，三周口径上限是 ≤300 例。
      扩量**会作废现有划分与冻结金标准**（要重跑全链路并重新冻结），
      所以要么现在就扩、要么写死 120 例，别在 W3 再改。
- [ ] **`docs/go_nogo_conclusion.txt`** 是**人工结论回填区**，
      重跑 `prepare_data.py` 不会冲掉它——如需更新结论请直接改该文件。

### 8.2 文档口径

- [ ] `deliverables\01_数据选型调研.md` 的**正文仍是四周口径的散文**
      （成稿于四周版）。已在文首加「⚠ 口径更新（三周版）」块与阅读规则，
      **但没有逐句改写**；引用其中"4 周内可行"的句子时必须成对引用该规则。
- [ ] 交付目录里 `02_数据集候选对比.xlsx`（**16 列权威版**）与
      `02_数据集候选对比.csv`（**旧 14 列版**）同名并存，容易打开错的一份。
      建议按 xlsx 重生成 CSV，或给旧件改名——**未获确认前不要动它**。
- [ ] 术语差异：xlsx 表尾总判断块写「融合门控」，文档与 PPT 统一用「融合仲裁」。

### 8.3 环境

- [ ] venv 里**故意只装 numpy + torch**，**不装 scipy / PyYAML**：
      当前冻结金标准就是在"两者缺失、走降级路径"的配置下验证的。
      装上 scipy 会换掉 HD95 的计算路径、装上 PyYAML 可能改变配置解析与
      `config_hash`——**装了就必须重跑一次金标准比对**，确认仍逐位一致再继续。
- [ ] 本机 `check_env.py` 已全过（退出码 0），但**没有在第二台机器上复验过**；
      04 的判据要求"B、C、D 任一人换一台机器重跑，四项数值相同"，
      这一步需要接手方在自己的机器上跑一次。

### 8.4 外部条件（非 A 能自行解决）

- [ ] **课程 DDL 未公布**：三周排期自 2026-10-12 起算，需按真实 DDL 整体平移。
- [ ] 实验室能否借到 Gemini2 相机与机械手（**非关键路径**）。
- [ ] Lab2 人体跟踪的插件付费授权 `0x50000e39 / 0x500010e9`，短期不可解（**非关键路径**）。
