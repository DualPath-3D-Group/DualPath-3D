# data/raw —— 原始数据目录（约定与来源）

## 来源登记约定

1. 原始网格与其逐顶点标注按 `<患者ID>/<患者ID>_<upper|lower>.{obj,json}` 落盘；
2. 同时往 `data/raw/SOURCES.json` 追加一条 `"原始文件相对路径": "在线直链"`；
3. 然后跑 `python scripts/prepare_data.py --config configs/data.yaml`：
   `SOURCES.json` 没登记的原始文件，会在 `data/MANIFEST.md` 里被**显式标注「来源未登记」**
   （不会安静地只写一个本地路径）。

`data/raw/` 保存来源台账，不包含原始扫描文件；处理后的演示数据公开位于 `data/processed/`。第三方原始数据的来源、署名与许可按 Teeth3DS / 3DTeethSeg'22 的 CC BY-NC-ND 4.0 条款保留。

## 本次落盘（2026-10-13）

| 项目 | 值 |
| --- | --- |
| 数据集 | Teeth3DS / 3DTeethSeg'22（主选 D1） |
| 规模 | **120 例扫描 / 60 名患者 / 1590.5 MB** |
| 划分归属 | 官方**公开训练集**（`public-training-set-1/2`，1200 例）内的患者前缀子集 |
| 与私有测试集的关系 | 零患者重叠（官方划分本身是患者级隔离的） |
| 获取方式 | HuggingFace 全解包镜像逐文件取（`AllSmileOrthoTrackAI/Teeth3DS`） |
| 逐文件台账 | 见同目录 `SOURCES.md`（体积 + sha256 + 直链） |
| 机器可读来源表 | 见同目录 `SOURCES.json` |

各官方分卷被取用的文件数：data_part_1 10 个、data_part_3 86 个、data_part_4 78 个、data_part_5 32 个、data_part_6 34 个

## 镜像与官方分卷

官方数据挂在 9 个子组件里，合计 **8.29 GB**；本机到其存储后端（Google Cloud Storage）
实测只有 **0.3 – 0.8 MB/s**，整包约需 10 小时 > 判据 2 的 2 小时预算。
镜像可按单例取用，只需取子集。若某天链路变快、要取整包，直接用下面这 7 个直链：

| 分卷 | 体积 | 直链 |
| --- | --- | --- |
| data_part_1.zip | 1.41 GB | https://osf.io/download/qhprs/ |
| data_part_2.zip | 1.39 GB | https://osf.io/download/4pwnr/ |
| data_part_3.zip | 1.22 GB | https://osf.io/download/frwdp/ |
| data_part_4.zip | 1.20 GB | https://osf.io/download/2arn4/ |
| data_part_5.zip | 1.25 GB | https://osf.io/download/xrz5f/ |
| data_part_6.zip | 1.28 GB | https://osf.io/download/23hgq/ |
| data_part_7.zip | 551.19 MB | https://osf.io/download/u83ad/ |

解压后同样是 `<PID>/<PID>_<jaw>.{obj,json}` 结构，`prepare_data.py` 不用改。

## 复现与补全

```powershell
# 按 targets.txt 下载（可中断、可重跑，已存在的文件自动跳过）
$env:HTTPS_PROXY = "http://127.0.0.1:7890"
python fetch_subset.py        # 脚本在 D:\dp3d_scratch\（工作脚本，不进仓库）
```

扩量只需改患者数后重生成 `targets.txt`，再跑同一个脚本；下载完重跑
`prepare_data.py` 就会把新病例一并纳入。
