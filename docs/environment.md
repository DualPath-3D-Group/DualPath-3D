# docs/env_notes.md —— 环境说明与排障记录（A 负责）

> 归属：04 第 2 阶段（环境与大作业脚手架，A 占 2 人日）。
> 纪律：本节结论要么是本机实测，要么明确标注「待确认」。不允许写「应该可以」。

---

## 1. 本机实测环境（2026-10-12 / 13）

| 项目 | 实测值 |
| --- | --- |
| 操作系统 | Windows 11（10.0.26200） |
| 内核壳 | PowerShell（本会话禁用 Bash） |
| Python | 3.13.13 |
| numpy | 2.5.4 |
| scipy | **缺失**（可选加速项） |
| PyYAML | **缺失**（可选，代码内有降级解析器） |
| torch | `D:\DualPath3D\venv` 内安装 `torch 2.14.1+cu126`（cp313 轮子 2602.8 MB）。cu121 索引**没有** py3.13 轮子，故只能 cu126。**安装方式必须把 pip 缓存与临时目录指到 D 盘**，根因见 §1.2 |
| trimesh / matplotlib | 缺失（可选） |
| C 盘可用空间 | **2.58 GB**（2026-10-13 清理缓存后；清理前一度为 **0**，连命令都跑不起来，处置记录见 §1.4） |
| D 盘可用空间 | **约 39 GB**（其中 `D:\pagefile.sys` 占 6 124.4 MB，是 Windows 页面文件，**不是本项目占用**） |
| 仓库根 | **`D:\DualPath3D\`**（2026-10-13 由 C 盘迁入，逐文件 sha256 校验一致） |
| `D:\Lab2` | 存在（Lab2 产物在册） |

### 1.1 由此确定的两条工程决策

1. **A 的代码按「无第三方依赖也能端到端跑通」写**：`dp3d` 只依赖 numpy；
   PyYAML 缺失时走内置极小子集解析器，scipy 缺失时 HD95 自动退到分块 numpy。
   本机已在此条件下跑通 `prepare_data.py` → `evaluate.py` 全链路。
2. **整个仓库都在 D 盘**：C 盘一度只剩 0.9 GB，连 torch（约 2.6 GB）都装不下。
   2026-10-13 已把仓库整体迁到 `D:\DualPath3D\`——**仓库根即共享根**：
   数据（`data/raw`、`data/processed`）、权重（`checkpoints`）、虚拟环境（`venv`）、
   交付文档（`deliverables\`）全在这一棵树里，C 盘不再承载本项目任何内容。
   另外 pip 的临时目录与缓存也一并指到 D 盘（`D:\tmp`、`D:\pip-cache`），
   否则装 2.6 GB 的轮子仍会写爆 C 盘。
   迁入后已从新位置重跑 `prepare_data.py` → `evaluate.py` 全链路：
   40 个文件 sha256 与源逐位一致、金标准比对 5/5 通过、退出码 0。

### 1.3 网络与代理（踩过的坑，直接决定能不能下到数据）

| 事实 | 说明 |
| --- | --- |
| 系统有本地代理 `127.0.0.1:7890`（`ProxyEnable=1`） | PowerShell / .NET 自动走它；**Python 的 `getproxies()` 看不到它** |
| 后果 | 同一个 URL，PowerShell 能通、Python 报 `WinError 10060 / 10054` |
| 对策 | 给 Python / curl 显式挂代理：`$env:HTTPS_PROXY="http://127.0.0.1:7890"`；curl 用 `-x http://127.0.0.1:7890` |
| 国际链路带宽 | 到 OSF 文件后端（`storage.googleapis.com`）与 `huggingface.co` 实测 **0.3 – 0.8 MB/s** 波动；同时刻 `download.pytorch.org` 有 4.8 MB/s ⇒ 瓶颈在国际链路，不是本机 |
| 已知死路（勿重复尝试） | `hf-mirror.com` → 308；HF `tree` API 带 `recursive=true` → 400；figshare 搜索 API → 403；Wayback `available` → 429 |

以上细节与数据下载预算见 `docs/data_acquisition.md` §4。

### 1.2 check_env.py 与三项判据

```powershell
python scripts/check_env.py          # 人读
python scripts/check_env.py --json   # 机读，便于流水线消费
```

04 第 2 阶段的三项判据（必须全过，缺一即不通过）：

| # | 判据 | 看什么 |
| --- | --- | --- |
| 1 | 能打印 PyTorch 版本 | 输出里的「1) PyTorch 版本」 |
| 2 | 能打印 CUDA 是否可用 | 输出里的「2) CUDA 是否可用」 |
| 3 | 能跑一次三维张量前向并打印输出形状 | 输出里的「3) 三维张量前向形状」，期望 `[1, 1, 16, 16, 16]` |

退出码：`0` 全过 / `2` torch 缺失或前向失败 / `3` 仓库骨架或配置有问题。

**本机当前状态：退出码 0，三项判据全过**（2026-10-13 实测）：

```
1) PyTorch 版本     : 2.14.1+cu126
2) CUDA 是否可用    : True（NVIDIA GeForce RTX 4060 Laptop GPU）
3) 三维张量前向形状 : [1, 1, 16, 16, 16]
```

依赖现状：`numpy 2.5.4` ✅、`torch 2.14.1+cu126` ✅；
`scipy` / `PyYAML` / `trimesh` / `matplotlib` **缺失且是刻意缺失**——
当前冻结金标准就是在"两者缺失、代码走降级路径"的配置下验证的，
装上会换掉 HD95 的计算路径、并可能改变配置解析与 `config_hash`，
**装了就必须重跑一次金标准比对**再继续。

#### 装不上的根因：不是网速，是 C 盘（2026-10-13 查明，同日已解决）

pip 的下载缓存与临时目录**默认都在 C 盘**，而 C 盘只剩 **0.9 GB**、
轮子本身有 **2.6 GB** —— 下到一半必然写不进去，于是表现为反复
`Connection interrupted` 并从 670 MB 处「续传」，看起来像网络抖动，其实是磁盘。

实测证据（三条互相印证）：

| 观察点 | 实测值 | 含义 |
| --- | --- | --- |
| `D:\DualPath3D\venv` 总大小 | 9.6 MB | 装成功过的东西一个也没进去 |
| `venv\Lib\site-packages\torch\version.py` | 不存在 | torch 从未落盘 |
| pip 缓存里 >200 MB 的分片 | 0 个 | 下载产物没有落地 |
| C 盘可用空间 | 0.9 GB | **2.6 GB 的轮子不可能下载成功** |

**对策：把缓存与临时目录一起指到 D 盘**（D 盘有约 39 GB）再装：

```powershell
New-Item -ItemType Directory -Force D:\pip-cache, D:\tmp | Out-Null
$env:TMP = "D:\tmp"; $env:TEMP = "D:\tmp"
D:\DualPath3D\venv\Scripts\python.exe -m pip install torch `
    --index-url https://download.pytorch.org/whl/cu126 `
    --proxy http://127.0.0.1:7890 `
    --cache-dir D:\pip-cache
python scripts\check_env.py
```

> `--proxy` 不能省：Python 看不到系统代理（§1.3）。
> 实测四个源的 20 MB 拉取速度：官方走代理 **1.95 MB/s** / 官方直连 1.59 MB/s /
> 交大镜像直连 1.82 MB/s / 清华 `pytorch-wheels` 路径 **404**。
> 2.6 GB ÷ 1.95 MB/s ≈ **23 分钟**，属可接受范围，不要因为「慢」就换 CPU 版。
>
> **串行纪律**：这条命令必须跟数据下载**串行**跑，不要并行。国际链路只有
> 0.3 – 0.8 MB/s（§1.3），两件事同时跑会互相拖到「双方都看不出进度」，
> 反而更难判断到底卡在哪。
>
> **索引选择**：cu121 索引没有 py3.13 轮子，只能用 cu126。
> 若某天要以 CPU 版应急（约 200 MB，快得多但**拿不到 GPU**，只适合临时验证代码），
> 用 `--index-url https://download.pytorch.org/whl/cpu`，
> 并在 `requirements.txt` 的 GPU 分节注明「本机为 CPU 应急口径」。

> 虚拟环境直接建在仓库根下（D 盘空间充足，不要建到 C 盘）：
> `python -m venv D:\DualPath3D\venv`。

### 1.4 C 盘写满导致「命令都跑不起来」的处置记录（2026-10-13）

**症状不是报错，是工具链直接失效**：所有命令返回
`create task output directory failed: There is not enough space on the disk`，
连一行命令都执行不了——因为输出目录本身建不出来。此时看不到任何进程报错，
很容易误判成「工具坏了」。

**处置**：只清**可再生缓存**，不碰任何用户文件。

| 清掉的东西 | 释放 |
| --- | --- |
| `%LOCALAPPDATA%\Temp` 下 1 天前的陈旧项（含此前中断的 pip 下载残留） | 1 985 MB |
| `%LOCALAPPDATA%\CrashDumps`（历史崩溃转储） | 186 MB |
| `AppData\Local\Doubao\...\sandbox_runtime\.cache\python\pip`（pip 下载缓存） | 423 MB |
| **合计** | **约 4.4 GB**（C 盘 0 MB → 2.58 GB） |

**教训**：C 盘只剩个位数 GB 时，任何「下载 / 装包 / 缓存」类操作都要先把
`TMP`/`TEMP`/`cache-dir` 指到 D 盘，否则失败形式不是「报磁盘满」，
而是**连接反复中断并从中间续传**（看起来像网络问题，实际是磁盘）——
本节 §1.2 与 `requirements.txt` 顶部都已写成硬性前置。

---

## 2. Orbbec SDK 与大作业脚手架（承接 `D:\Lab2`）

### 2.1 只走一条链，不要三条都重编

三套 SDK（**OrbbecSDK / OpenNI2 / ASTRA**）本机 ALL_BUILD 均编译通过，
但本项目只沿用 **OrbbecSDK** 一条链，**不重编 OpenNI2 与 ASTRA**——
本轮用不到它们，重编只会增加与 VS 版本相关的失败面。

### 2.2 三条排障结论（省下的时间都记在这里）

| 症状 | 结论 |
| --- | --- |
| 打开工程报版本不兼容 | **必须用 VS2019**。VS2026 与本课程三套 SDK 工程**全部不兼容** |
| 解决方案编译不出可执行 | `ALL_BUILD` **需右键生成**，直接按 F7/生成解决方案不一定能出全 |
| 报错 **C1356** | 把「最大并行项目生成数」设为 **1** 后重新生成 |

### 2.3 相机与授权的现状

- Lab2 那台电脑**至今未接过任何 Orbbec 相机**（只有笔记本内置摄像头）；
  驱动 `oem265.inf` / `obdrv4.inf`（Orbbec 4.3.0.20，WHCP 签名）装在
  `C:\Program Files\Orbbec\ASTRA\`。
- Lab2 人体跟踪（SimpleBodyViewer）验收第 4 项报授权错
  **`0x50000e39` / `0x500010e9`**，属**插件付费授权**，短期不可解。
- **这两条都不在关键路径上**：本项目主线用公开三维网格数据，不需要相机；
  相机只影响 04 里那条可选的「真实设备扩展实验」。实验室能否借到
  Gemini2 与机械手**仍是待确认项**，不阻塞 W1 任何任务。

### 2.4 Lab2 既有产物（复用，不重做）

| 文件 | 用途 |
| --- | --- |
| `D:\Lab2\环境配置报告.md` | 环境配置过程与结论 |
| `D:\Lab2\验收流程.md` | 验收步骤 |
| `D:\Lab2\运行程序.bat` | 一键运行 |
| `D:\Lab2\用VS2019打开解决方案.bat` | 绕开默认关联的 VS2026 |
| `D:\Lab2\_setup_tools\check_cam.ps1` | 相机连通性自检 |

---

## 3. 依赖分节（与 requirements.txt 对应）

| 分节 | 内容 | 谁需要 |
| --- | --- | --- |
| 基础（CPU 可跑） | numpy；可选 scipy / pyyaml | A 的全部产出只依赖这一节 |
| GPU 训练栈 | torch / torchvision / trimesh / scikit-learn / matplotlib / pandas / tqdm | B 快通路、C 精通路 |
| 打包 | pyinstaller | D（`dist/DualPath3D/`） |

装不上编译型依赖时的降级动作（04 已写死）：**改用 CPU 最小依赖集，并在
requirements.txt 分节标注**——已经这么做了，本文件与 requirements.txt 两处一致。

---

## 4. 复现步骤（换一台机器照着做）

```powershell
# 0) 进仓库并建虚拟环境（仓库已在 D:\DualPath3D\，环境也建在这棵树里）
cd D:\DualPath3D
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt          # 只跑数据与评测时，装「基础」一节即可

# 1) 环境自检：三项判据 + 仓库骨架 + 配置解析
python scripts\check_env.py

# 2) 数据入口实测（判断数据源还活着）；只探测不制备，必须带 -only
python scripts\prepare_data.py --config configs\data.yaml --check-availability-only

# 3) 真数据制备与评测（data/raw 已落盘 60 名患者 / 120 例）
python scripts\prepare_data.py --config configs\data.yaml --emit-demo-pred
python scripts\evaluate.py --split frozen

# 4) 复现性自检：与冻结金标准逐位比对
python scripts\evaluate.py --split frozen --verify-against results\_demo_real\metrics_frozen.golden.json
```

两种口径的差别：**真网格口径**（第 3 步，当前生效）产出可写进报告的指标；
**自造样本口径**（`--source synthetic --force`）只证明「一行数据都没有时代码也能跑」。
两者结果文件同名（`results/metrics_frozen.json`）。

⚠ 自造样本写的是同一批出口文件（`data/MANIFEST.md` 与 `data/splits/*`），
所以脚本**默认拒绝**在真数据之上覆盖（退出码 4），必须显式 `--force`；
跑完记得用第 3 步恢复真数据口径。

---

## 5. 本机已验证记录（2026-10-13）

| 动作 | 结果 |
| --- | --- |
| `python -m py_compile`（5 个模块 + 3 个入口脚本） | 通过 |
| `python scripts/check_env.py` | **退出码 0**（torch `2.14.1+cu126`、CUDA 可用、前向形状 `[1,1,16,16,16]`） |
| `python scripts/prepare_data.py --config configs/data.yaml --emit-demo-pred` | **退出码 0**，120 例全部进数据集、0 例被剔除（train 84 / val 12 / frozen_test 24） |
| `python scripts/evaluate.py --split frozen` | **退出码 0**，24 例产出五项指标 |
| 与真网格口径金标准逐位比对 | **退出码 0**：Dice/HD95/召回逐位一致、耗时偏差 0.00% |
| `python scripts/prepare_data.py --check-availability-only` | **退出码 0**，7 个入口全通（含下载入口返回真 ZIP） |
| **用 venv 解释器**重跑上述全部步骤 | 全部退出码 0，数值与上表完全相同（证明"干净环境可复现"） |
| 项目整体迁到 `D:\DualPath3D\` 后重跑全链路 | 40 个文件 sha256 逐位一致；金标准比对 5/5 通过，退出码 0 |
| 扫描硬编码 C 盘路径（`C:\Users`） | 代码与文档里 0 处命中 |

### 5.1 真数据落盘后的核验与跑通（2026-10-13，A 的模块交付判据）

| 动作 | 结果 |
| --- | --- |
| 原始数据体积核验（向服务端要 `Content-Length`，逐文件比） | **240/240 一致**，0 个不符；未见 `.part` 残留 |
| 原始数据内容自洽核验（120 例逐对扫） | JSON 全可解析、`labels`/`instances` 长度与 OBJ 顶点数**逐例相等**、FDI 码全部合法（含 18/28/38/48 第三磨牙与 0 牙龈）→ **问题 0 条**；合计 13 959 580 顶点 / 27 903 475 面 |
| 真数据制备 `prepare_data.py --emit-demo-pred` | 通过：**120 例**全部进数据集，0 例被剔除；train 84 / val 12 / frozen_test 24（按患者划分，泄漏检查通过） |
| 真数据评测 `evaluate.py --split frozen` | 通过：24 例产出五项指标（口径见 §5.2） |
| 真网格口径金标准冻结后**重跑比对** | **逐位一致**（Dice/HD95/召回逐位相同；耗时偏差 0.00%，容差 ±5%），退出码 0 |
| 兜底口径覆盖防护（手滑跑 `--source synthetic`） | **被拒绝**（退出码 4），`data/processed` 与 `data/splits` 零改动 |

### 5.2 真网格口径当前指标（及其口径边界）

| 指标 | 值 | 说明 |
| --- | --- | --- |
| `dice_macro` | 0.880432 | 逐 FDI 牙位 Dice，对 GT 中出现的牙位取均值 |
| `dice_micro` | 0.950691 | 全体顶点级 Dice |
| `hd95_mm` | 28.048906 | 95 分位表面距离（mm） |
| `recall` | 0.977877 | 牙位召回（同 FDI 且实例 IoU ≥ 0.5） |
| `latency_s` | 1.316583 | 单例耗时，验收线 2.0 s |

> ⚠ **这不是模型性能**：`results/mask/_demo/` 里的预测是**演示预测**（由 GT 故意退化而来），
> 用来证明「指标链路在真实网格上可运行、可复现」。B/C/D 的真实预测写进
> `results/mask/` 后，跑同一条命令即可覆盖本文件。
> `hd95_mm ≈ 28 mm` 偏大正是演示预测会产生离群面的必然结果，**不得当作算法效果引用**。

---

## 6. 待确认项（不得当成已完成）

- [x] `check_env.py` 三项判据**已全过**（退出码 0，2026-10-13）：torch `2.14.1+cu126`、
      CUDA 可用、前向形状 `[1,1,16,16,16]`。torch 轮子经 curl 从国内镜像
      （`mirror.sjtu.edu.cn`，实测 1.33 MB/s）下到 D 盘后本地安装，
      与服务端 `Content-Length` 核对一致（2 602 769 784 字节）
- [x] 仓库已整体迁到 `D:\DualPath3D\`（2026-10-13，逐文件 sha256 校验一致），C 盘不再承载本项目内容
- [x] 真数据已落盘并核验（240/240 体积一致 + 内容自洽 0 问题）——见 §5.1
- [ ] **没有在第二台机器上复验过**：04 的判据要求 B、C、D 换机器重跑数值相同，
      这一步要接手方在自己机器上跑一次（命令见 §4）
- [ ] 实验室能否借到 Gemini2 相机与机械手（非关键路径）
- [ ] Lab2 人体跟踪的付费授权问题短期不可解（非关键路径）
- [ ] 课程 DDL 未公布，三周排期自 2026-10-12 起算，需按真实 DDL 整体平移
- [ ] 数据规模是否从 120 例扩到 300 例（三周口径的上限）：实测补传速度可达 2.3 MB/s，
      扩量比原估计便宜，但**扩量会作废现有金标准与划分**，需重跑全链路后再定
