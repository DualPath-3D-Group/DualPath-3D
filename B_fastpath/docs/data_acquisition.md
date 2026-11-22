# docs/data_acquisition.md —— 主选数据获取实测与运行手册（A 负责）

> 归属：04 第〇节「最致命未知项」＋ 第 1 阶段（数据获取）。
> 纪律：本文件里的数字**全部是本机实测**；凡属推测一定标注「推测」。不写「应该可以」。
> 配套：机器判定结果见 `docs/go_nogo_data.md`，人工结论见 `docs/go_nogo_conclusion.txt`。

---

## 0. 一句话结论

**主选数据（Teeth3DS / 3DTeethSeg'22）确认可以匿名下载，不需要账号、不需要审批。**
但它的实际位置和大家的预期不一样——**OSF 主节点上根本没有数据**，数据在 9 个子组件里，
且整包 8.29 GB 在本机网络下要约 10 小时。因此本项目采用
**「官方公开训练集的患者前缀子集」**落盘（本次 60 名患者 / 120 例扫描），
拿到的每一例都是官方划分内的真实扫描，不是替代品、不是自造样本。

---

## 1. 勘误：数据到底在哪

### 1.1 主节点没有数据（这是此前测不出结论的真正原因）

| 位置 | 实测内容 |
| --- | --- |
| `https://osf.io/xctdy/`（主节点 osfstorage） | **只有** `license.txt` 与 3 份划分清单，**没有任何数据 zip** |
| 主节点元信息 | `public: true`、`access_requests_enabled: false`（不需要申请访问） |
| `https://osf.io/xctdy/download` | 抓取失败——因为主节点上没有可下载的数据包，不是被墙 |

所以「整包能不能下载」这个问题，在错误的位置上是永远测不出来的。
真正的入口是子组件：`https://api.osf.io/v2/nodes/xctdy/children/`（HTTP 200）。

### 1.2 九个数据子组件（全部 public）

| 子组件 | 体积 | 直链 | 里面是什么 |
| --- | --- | --- | --- |
| `data_part_1.zip` | 1.41 GB | `https://osf.io/download/qhprs/` | 300 例扫描（`upper`/`lower` 各半） |
| `data_part_2.zip` | 1.39 GB | `https://osf.io/download/4pwnr/` | 300 例扫描 |
| `data_part_3.zip` | 1.22 GB | `https://osf.io/download/frwdp/` | 300 例扫描 |
| `data_part_4.zip` | 1.20 GB | `https://osf.io/download/2arn4/` | 300 例扫描 |
| `data_part_5.zip` | 1.25 GB | `https://osf.io/download/xrz5f/` | 300 例扫描 |
| `data_part_6.zip` | 1.28 GB | `https://osf.io/download/23hgq/` | 300 例扫描 |
| `data_part_7.zip` | 551.19 MB | `https://osf.io/download/u83ad/` | 100 例扫描，**无逐顶点标注** |
| `Teeth3DS_sample.zip` | 4.07 MB | `https://osf.io/download/vr38s/` | 官方小样本（拿它验格式与可下性） |
| `3DTeethLand_landmarks_train/test` | 877.75 KB + 372.39 KB | `https://osf.io/download/k5hbj/`、`https://osf.io/download/sqw5e/` | 关键点标注（`__kpt.json`） |

**合计 8.29 GB。**

### 1.3 划分清单与许可（都挂在主节点上，体积小，可先取）

| 文件 | 直链 | 行数 |
| --- | --- | --- |
| 公开训练集 1 | `https://osf.io/download/pebtc/` | 600 |
| 公开训练集 2 | `https://osf.io/download/jd2fc/` | 600 |
| 私有测试集 | `https://osf.io/download/x7rfj/` | 600 |
| 许可原文 | `https://osf.io/download/9dutn/` | 19127 字节 |
| Teeth3DS 训练上/下颌 | `https://osf.io/download/zs5cg/`、`https://osf.io/download/zkge5/` | 各 600 |
| Teeth3DS 测试上/下颌 | `https://osf.io/download/c8g6u/`、`https://osf.io/download/snwye/` | 各 300 |
| 3DTeethLand 划分（4 份） | `2p97q` / `ka2pw` / `5a9ze` / `wcfru` | 240 训练 + 100 测试 |

---

## 2. 匿名可下：实测证据

- 官方小样本 `teeth3ds_sample.zip`（4.07 MB）**直接下载成功，全程未登录**；
  响应体开头为 `PK\x03\x04`（真 ZIP 归档，不是登录页或跳转页）。
- 该验证已固化进 `--check-availability`：探测到下载入口返回 ZIP 归档时，
  判定升级为「判据 2 匿名小样本实下通过」——**不再依赖人工肉眼看一眼**。
- OSF 节点 `xctdy` 的 `forks` / `linked_nodes` / `registrations` / `preprints` 均为 0 条，
  不存在镜像分支干扰。

---

## 3. 镜像结构审计（离线可下，逐条对齐官方清单）

考虑到 OSF 分卷整包太大，本项目改用 **HuggingFace 全解包镜像**按需取单例：

`https://huggingface.co/datasets/AllSmileOrthoTrackAI/Teeth3DS`
（文件基址 `https://huggingface.co/datasets/AllSmileOrthoTrackAI/Teeth3DS/resolve/main/`，
3713 个文件条目，`lastModified 2026-05-06`，downloads 706）

对 3713 条文件清单逐条审计的结果：

| 事实 | 数字 |
| --- | --- |
| `.obj` 网格文件 | **1900** 个 |
| 其中有同名 `.json` 逐顶点标注的 | **1800** 个 |
| 无标注的 | 100 个（都在 `data_part_7`） |
| `__kpt.json` 关键点文件 | **0** 个（关键点在另一个子组件里，本镜像不含） |

七份官方清单与镜像逐条对齐，**零缺口**：

| 官方清单 | 条目 | 镜像对得上 | 缺 |
| --- | --- | --- | --- |
| 公开训练集 1 | 600 | 600 | 0 |
| 公开训练集 2 | 600 | 600 | 0 |
| 私有测试集 | 600 | 600 | 0 |
| Teeth3DS 训练上颌 / 下颌 | 600 / 600 | 600 / 600 | 0 / 0 |
| Teeth3DS 测试上颌 / 下颌 | 300 / 300 | 300 / 300 | 0 / 0 |

由此得到三条**可写进报告**的结构事实：

1. 带标注的 1800 例 = 公开训练 1200 + 私有测试 600，**两者交集为 0**，
   患者级交集也是 **0**（公开 600 名患者 / 私有 300 名患者）——官方划分本身就是患者级隔离的，
   这与我们 04 里「同一患者不得跨划分」的要求一致，可以直接引用官方划分做对比。
2. 公开训练集 600 名患者**每人上下颌齐全**（上颌 600 + 下颌 600），
   所以按患者抽子集时上下颌会自动成对，不会出现单颌样本。
3. 镜像按患者重新打包过（每个 `data_part_i` 300 例，不是官方的分卷方式），
   因此**镜像里能同时取到公开训练集与私有测试集**。
   ⚠ 纪律：**私有测试集那 600 例本项目一律不用于训练、调参或调评测阈值**，
   只在报告里说明「为什么我们不碰它」。做得到这一点，结果才能在官方口径下站得住。

---

## 4. 网络实测与下载预算

实测本机到 OSF 文件后端（`storage.googleapis.com`，即 OSF 的对象存储）
与 `huggingface.co` 的链路：

| 方式 | 实测速率 | 备注 |
| --- | --- | --- |
| 单连接（OSF 分卷） | 41 KB/s 起、最高约 550 KB/s 且持续衰减 | 1.41 GB 单卷要 5 小时 |
| 8 连接聚合（OSF 分卷） | 0.24 – 0.39 MB/s | 32 连接也只有 0.28 MB/s |
| curl 走系统代理（`http://127.0.0.1:7890`） | 309 KB/s 稳定 | 支持 `--retry` / `-C -` 断点续传，最可靠 |
| 镜像按文件下载（3 并发，本次实跑） | **约 0.81 MB/s 稳定** | 见 §5 |
| 对照：同一时刻 `download.pytorch.org` | 4.8 MB/s | 说明瓶颈是国际链路，不是本机带宽 |

**结论：反复测出的总带宽在 0.3 – 0.8 MB/s 之间波动**，取保守值 0.3 MB/s 做排期。
于是：

| 目标 | 保守耗时 | 判定 |
| --- | --- | --- |
| 整包 8.29 GB | **约 10 小时** | 超过判据 2 的 2 小时预算 → 不做 |
| 120 例子集（约 1.1 GB） | 约 25–60 分钟 | 可接受 → 本次采用 |

另外一条与体积有关的实测：OBJ 是**文本**格式，官方 zip 压缩后约 4.3 MB/例，
而镜像给的是**未压缩**文件，实测约 **9.5 MB/例**（8–20 MB）。
所以走镜像省掉了「下完再解压」这一步，但字节数约为 zip 的 2 倍——两边各有利弊，
本项目取「镜像单例取用」是因为**要的是 120 例而不是 1800 例**。

---

## 5. 本项目的数据策略（可复现口径）

**不是「随便下几例」，而是「官方公开训练集的患者前缀子集」**，口径如下：

1. 取官方公开训练集（`public-training-set-1` + `-2`，共 1200 例 / 600 患者）；
2. 按患者号升序排序；
3. 成对取同一患者的上下颌，形成「患者完整」的前缀；
4. 本次取**前 60 名患者 / 120 例扫描**（约 1.1 GB）。
   这 60 名患者全部来自公开训练集，与私有测试集**无患者重叠**（§3 已核）。

选择依据：三周口径只要求 ≤300 例子集（不做全量 1200 例训练），
而 120 例已足够走通「数据 → 方法 → 系统 → 评测」全环，并把下载时间压到半小时量级。
**扩量只需改一个数字**（见 §7），不影响任何代码。

落盘位置：`data/raw/teeth3ds_subset/<患者ID>/<患者ID>_<upper|lower>.{obj,json}`，
每个文件的来源 URL、体积、sha256 记在 `data/raw/README.md`。

---

## 6. 真实数据格式规格（写代码的人看这一节）

实测（不是照抄文档）：

```
data/raw/teeth3ds_subset/
└── 00OMSZGW/
    ├── 00OMSZGW_upper.obj      # 网格
    ├── 00OMSZGW_upper.json     # 逐顶点标注
    └── 00OMSZGW_upper__kpt.json  # 可选：关键点（本镜像不含，需另取）
```

**OBJ**：顶点行为 6 个数 `x y z r g b`（**带顶点色**，第 4–6 列不是法向）；
面行为三角形。实测两例规模：

| 病例 | 顶点数 | 面数 |
| --- | --- | --- |
| `01F4JV8X_upper`（官方小样本） | 120 522 | 240 900 |
| `00OMSZGW_lower`（本次子集） | 180 225 | 359 917 |

**JSON**：顶层键 `id_patient` / `jaw` / `labels` / `instances`；
`labels` 与 `instances` 长度**等于顶点数**；`labels` 取值是 FDI 牙位号，
`0` 保留给牙龈；`instances` 是 `0..N` 的实例号。

实测解析结果：

| 病例 | 牙位类别 | 类别数 | 告警 |
| --- | --- | --- | --- |
| `01F4JV8X_upper` | `[11..17, 21..27]` | 14 | 0 |
| `00OMSZGW_lower` | `[31..37, 41..47]` | 14 | 0 |

这两条已固化进 `--check-availability` 的「判据 3 机器验证」，可随时复跑。

**配对规则**：`loaders.discover_raw_pairs` 用 `mesh_path.stem` 找同名侧车，
命中 `.json`（首个后缀），`__kpt.json` 不会被误选；
患者号从 JSON 的 `id_patient` 取，因此**上下颌会自动归到同一患者**，满足患者级防泄漏。

---

## 7. 命令：补全、扩量、换机器

```powershell
# 0) 先做可达性 + 判据 3 实测（会重新生成 docs/go_nogo_data.md）
python scripts\prepare_data.py --config configs\data.yaml --check-availability-only

# 1) 按 targets.txt 下载子集（可中断、可重跑，已存在的文件自动跳过）
#    脚本：D:\dp3d_scratch\fetch_subset.py（工作脚本，不进仓库）
$env:HTTPS_PROXY = "http://127.0.0.1:7890"
python fetch_subset.py

# 2) 扩量：改 pick_targets.py 里的患者数（如 60 → 150 名患者），重生成 targets.txt 再跑第 1 步
# 3) 若某天链路变快、要拿整包：直接取 §1.2 的 7 个分卷直链（8.29 GB），
#    解压后同样是 <PID>/<PID>_<jaw>.{obj,json} 结构，prepare_data.py 不用改
```

**给 Python / curl 跑国际站点时必须显式挂代理**：
`$env:HTTPS_PROXY="http://127.0.0.1:7890"`（curl 用 `-x http://127.0.0.1:7890`）。
本机系统代理是 `127.0.0.1:7890`，PowerShell/.NET 自动走它，但 Python 不自动走——
这就是「PowerShell 能通、Python 报 WinError 10060/10054」的原因。

---

## 8. 许可与引用纪律

- 数据许可：**CC BY-NC-ND 4.0**（已从 `license.txt` 原文核实）。
  ND 条款明确「派生材料不可再分发」⇒ **本项目只开源代码与脚本，绝不分发处理后的数据**
  （`data/processed/*.npz` 不进仓库、不进交付包）。详见 `docs/data_license.md`。
- 引用格式必须用 `https://arxiv.org/pdf/2305.18277`
  （v3 已更名为 *Teeth3Ds+: An Extended Benchmark for Intra-oral 3D Scans Analysis*）；
  **不要引** `https://arxiv.org/abs/2210.06094`。
- 数据集事实：1800 次口内扫描 / 900 名患者；官方划分 1200 训练（16004 颗牙）
  + 600 测试（7995 颗牙）。IOS 扫描精度 10–90 μm、点分辨率 30–80 pts/mm²。

---

## 9. 真数据跑出来的两个代码缺陷（已修，这是用真数据的最大收益）

| # | 文件 | 症状 | 根因 | 修法 | 实测效果 |
| --- | --- | --- | --- | --- | --- |
| 1 | `dp3d/data/loaders.py` | 读 OBJ 时**静默丢面** | `_read_obj` 只取面行前 3 个顶点，遇四边形/多边形面直接丢弃 | 整行扇形三角化，并支持 OBJ 负索引 | 面数不再少算 |
| 2 | `scripts/prepare_data.py` | 网格统一**打不到目标面数**且极慢 | 原「估算格数 + ×1.05 上探 + 上界 512」在真数据（24 万面）上直接撞上界退出；且逐簇众数是 Python 循环 | 新增 `_search_grid()` 按占用体素**二分**定位格数；`_mode_by_cell()` 用 `bincount+argmax` 向量化取众数 | 240 900 面 → **9 864 面（达标）**；单例 **64.6 s → 0.3 s**；14 个牙位全保留 |

第 2 条特别值得记：这个缺陷在自造样本（1.1 万面）上**永远不会暴露**——
只有真数据 24 万面才会撞上界。数据一旦换成真的，先崩的往往不是模型而是数据管道。
