# docs/data_license.md —— 数据许可与引用口径（A 负责）

> 纪律：本文件只写有出处的条目。拿不到出处的，一律写「未明示」或「待确认」，
> **不得标 ✅ 或「已查证」**。已核验与未核验混写是本项目最容易被追问的地方。

---

## 1. 本项目使用的数据域与角色

| 角色 | 数据集 | 许可 | 用途 |
| --- | --- | --- | --- |
| **主线** | D1 Teeth3DS / 3DTeethSeg'22（口内扫描三维网格） | CC BY-NC-ND 4.0 | 快通路 / 精通路 / 评测全部主线实验 |
| **第二数据域** | D12 颅面 CT 公开集（figshare PSI，745.37 MB） | CC BY 4.0 | 跨表示鲁棒性验证（**不叫跨中心泛化**） |
| **兜底** | D14 MedMNIST3D（只取 OrganMNIST3D） | CC BY 4.0 | 主选数据不可得时的链路兜底 |
| 兜底（可选） | D16 TotalSegmentator 骨类子集（28.4 GB） | CC BY 4.0 | 仅在 D12 也不通时启用 |
| 兜底（可选） | D17 MedShapeNet 子集 | **未明示统一许可** | 取子集时**逐源核许可** |

主线与第二数据域**都只用公开数据集**，不引入需要伦理审批的真实病人数据。

---

## 2. 主选数据集（D1 Teeth3DS / 3DTeethSeg'22）

| 项目 | 内容 |
| --- | --- |
| 规模 | 1800 次口内扫描 / 900 名患者 |
| 官方划分 | 训练 1200 扫（16004 颗牙）+ 测试 600 扫（7995 颗牙） |
| 标注 | 逐顶点 FDI 牙位标签 + 牙齿实例 |
| 许可 | **CC BY-NC-ND 4.0** |
| 托管 | OSF 节点 `xctdy` |
| 官方页 | `https://crns-smartvision.github.io/teeth3ds/` |
| 官方指标 | **TLA**（定位）/ **TIR**（识别率）/ **TSA**（分割 F1，**按牙齿实例平均，不是 IoU**） |
| 扫描精度 | 10–90 μm，点分辨率 30–80 pts/mm² |
| 本机实测 | 官方页与 OSF API **均 HTTP 200，匿名可达**（2026-10-13 实测，见 `docs/go_nogo_data.md`） |

**引用必须用带版本号的那一份**：

```
Teeth3Ds+: An Extended Benchmark for Intra-oral 3D Scans Analysis
https://arxiv.org/pdf/2305.18277
```

> 不得再引用不带版本号的 `https://arxiv.org/abs/2210.06094`：其 v3 已更名
> 为 *Teeth3Ds+: An Extended Benchmark for Intra-oral 3D Scans Analysis*。
> 引用旧 ID 会让审稿/答辩现场对不上版本。

### 2.1 ND 条款的后果（本项目必须遵守的一条）

CC BY-NC-ND 的 **ND** 禁止发布基于本数据改造的衍生作品。以「仅改变格式、
不构成演绎」的脚注为由，**纯格式转换**风险较低；但本项目做的
**重采样、统一面数、派生标注**已超出「只改格式」的范畴。

据此，本项目的开源边界写死为：

- ✅ **开源**：全部代码、脚本、配置、文档（即本仓库）
- ❌ **不开源**：`data/raw`、`data/processed`、任何由 D1 派生的网格或标注
- ✅ **可以写**：数据来源链接、文件 sha256、规模与许可说明

一句话：**只承诺开源代码，不承诺开源数据。**

`data/MANIFEST.md` 因此只登记文件名、体积、sha256 与**来源链接**，
不放数据本身。

---

## 3. 第二数据域（D12 颅面 CT）

| 项目 | 内容 |
| --- | --- |
| 规模 | 24 名患者 → 240 数据对 + 240 植入体 |
| 体积 | **745.37 MB**（全场最轻） |
| 许可 | **CC BY 4.0**（免注册） |
| 入口 | `https://doi.org/10.6084/m9.figshare.12423872` |

用途限定：只用于证明方法**不是牙齿专用**的，结论只能写成
**「跨表示鲁棒性」**，**不得**写成「跨中心泛化」（单一来源，不具备多中心证据）。

---

## 4. 兜底数据集

| 数据集 | 关键事实 | 许可 |
| --- | --- | --- |
| D14 MedMNIST v2 | 18 数据集（12×2D + 6×3D）；**OrganMNIST3D 1742 例（971 / 161 / 610）** | CC BY 4.0 |
| D16 TotalSegmentator | 1204 例 CT / 104 结构（含 59 骨类，含颅骨与颌面骨）/ 28.4 GB | CC BY 4.0 |
| D17 MedShapeNet | 超 10 万形状 / 106101 直链 / 23 个数据源 / 免注册 | **仓库页未明示统一许可，取子集须逐源核** |

数字口径纪律：OrganMNIST3D 是 **1742**（971/161/610），不是 1743/972。
这条在 01、02、方案书、PPT 四处必须一致。

> 已删除的一个错误引用：D17 条目的 `LiTS CC BY-SA` **无据**
> （来源表该行许可列为空），不得再出现。

---

## 5. 明确「无法确认」的条目（不得以 ✅ 呈现）

以下条目在任何交付物里都不得写成「已查证」：

1. D7 PMCanalSeg —— 对应 DOI 抓取多次失败，官方页无法打开
2. D6 的 Zenodo 记录号 —— 未能确认
3. D16 的论文 DOI `10.1148/radiol.222970` —— **link dead，不得引用**
4. D8 的 figshare 记录 —— 抓取失败，入口改官方双入口
5. D19 COBRA2026 的许可 —— 记录自相矛盾，**以 Zenodo 为准**
6. D20 3DTeethLand 的许可 —— 设计书内页（CC BY-NC-ND）与 Zenodo Rights（CC BY 4.0）**不一致**
7. 主选数据**整包大文件是否需要登录** —— 自动探测只能证明入口可达，整包下载未实测

第 7 条已转成 W1 第一天的实测动作与两级兜底时限，
见 `docs/go_nogo_data.md`（其中「结论回填」一节必须由 C 填写并留时间戳）。

---

## 6. 参考文献格式（报告直接用）

```
[1] Tan Z, et al. Teeth3Ds+: An Extended Benchmark for Intra-oral 3D Scans Analysis.
    arXiv:2305.18277.  https://arxiv.org/pdf/2305.18277
[2] 3DTeethSeg'22 / Teeth3DS 数据集. OSF. https://osf.io/xctdy/
[3] Head CT PSI collection（颅面 CT 公开集）. figshare.
    https://doi.org/10.6084/m9.figshare.12423872
[4] MedMNIST v2. https://medmnist.com/
[5] MedShapeNet. https://medshapenet.ikim.nrw/download
[6] TotalSegmentator. https://zenodo.org/records/6802614
```

方法学出处的引用格式与「借它什么 / 不借它什么」写在
《07_方法学出处与实用价值.md》，本文件不重复。

---

## 7. 交付前自检清单

- [ ] 仓库里没有 `data/raw`、`data/processed` 的任何数据文件（`.gitignore` 已挡）
- [ ] `data/MANIFEST.md` 只登记文件名 / 体积 / sha256 / 来源链接
- [ ] 报告与 PPT 里 D1 的引用是 `arxiv.org/pdf/2305.18277`
- [ ] 报告与 PPT 里没有出现 `autoimplant.org`（已死链，应为 grand-challenge 双入口）
- [ ] 第 5 节的 7 条在报告与 PPT 里都以「无法确认」呈现
- [ ] 第二数据域的结论措辞是「跨表示鲁棒性」，不是「跨中心泛化」
- [ ] 全仓库没有出现「荔枝 / Litchi」字样（企业方只写奥比中光 / Orbbec）
