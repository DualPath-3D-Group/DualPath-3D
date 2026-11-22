# -*- coding: utf-8 -*-
"""连通域实例化：从 GDT 核心取种子 -> 测地 Voronoi -> 单元清理。

「连通域实例化」有两种读法，本模块都实现并说明取舍：

1. **纯连通域**（``connected_cells``）：对 mask 做阈值 → 连通分量 → 一牙一块。
   在真实口扫上牙冠是彼此融合的（牙龈缘处连成一片），阈值一低就连成一整块，
   一高就碎成几十块，前提不成立。实验里它只能拿到 0.465 的召回（见
   docs/negative_results.md），因此不作为主路径。
2. **种子 + 测地 Voronoi**（``voronoi_cells``）：给每颗牙一个种子，让每个
   mask 顶点归给测地距离最近的种子。每个单元在 mask 网格上是连通的一整块，
   边界落在两颗牙之间的测地鞍点（牙缝）上——既是连通域，又切得开融合的冠。

本包把 (2) 拆成「连通域」那一步的等价物：单元本来就是连通域，
``graph.clean_cells`` 再把非连通的飞地并回去，最终每个实例严格是一个连通分量。
"""
from __future__ import annotations

import numpy as np

from . import graph

CORE_R, CORE_DMIN = 5.0, 2.5
SEED_Q = 0.85
SEED_CAP = 0.40


# ------------------------------------------------------------ 核心候选 ----
def core_candidates(v, faces, mask, D, radius=CORE_R, dmin=CORE_DMIN):
    """GDT 的严格局部极大值，按 `radius` mm 做非极大抑制。

    每颗牙的牙尖/冠中心是 GDT 的极大值，牙缝是两峰之间的鞍点。候选数通常
    略多于牙数（多出来的来自尖牙与磨牙的多牙尖），留给有序匹配去筛。
    """
    ind, nbr, _w = graph.csr(v, faces, mask)
    cand = []
    for i in np.where(mask)[0]:
        di = D[i]
        if di < dmin:
            continue
        loc = True
        for p in range(ind[i], ind[i + 1]):
            j = nbr[p]
            if D[j] > di or (D[j] == di and j < i):
                loc = False
                break
        if loc:
            cand.append(int(i))
    cand.sort(key=lambda i: -D[i])
    keep = []
    for i in cand:
        if all(np.linalg.norm(v[i] - v[k]) >= radius for k in keep):
            keep.append(i)
    return keep


# ---------------------------------------------------------------- 种子 ----
def pick_seeds(D, mask, u, bands, mode="midc", q=SEED_Q, cap=SEED_CAP):
    """每个播种带取一个种子。

    mode
    ----
    ``max``  带内 GDT 最大点。简单，但种子可能越过带边界跳到邻牙的峰上。
    ``cent`` 以 D² 为权的带内质心，再取最近的 GDT 核心。
    ``mid``  在 D 上限 q 的核心里，取离带中心最近的那个。
    ``midc`` 先把候选窗口收缩到带中间 ``1-2*cap`` 的比例内，再取窗内 GDT
             最大点。窗口限制了种子的活动范围，「一牙两种子」的错误因此明显
             减少；这是最终配置。
    ``pmax`` 带内 GDT 最大，但对偏离带中心加二次惩罚——「位置受限的 max」，
             比 max 稳、比 midc 更肯迁就真正的 GDT 峰。
    ``template`` 种子直接取离带中心最近的 mask 顶点，完全不看 GDT。最稳，
             但牙位被旋转/移位时种子会落在牙冠边缘。

    Returns
    -------
    seeds : list[int]   与 bands 一一对应的顶点号
    tags  : list[str]   每个种子的取法，便于调试
    """
    seeds, tags = [], []
    midx = np.where(mask)[0]
    for (lo, hi) in bands:
        sel = midx[(u[midx] >= lo) & (u[midx] < hi)]
        if len(sel) == 0:                       # 退化带：退回到带中心
            j = int(np.argmin(np.abs(u[midx] - 0.5 * (lo + hi))))
            seeds.append(int(midx[j]))
            tags.append("fb")
            continue
        dd = D[sel]
        center = 0.5 * (lo + hi)
        if mode == "template":
            j = int(np.argmin(np.abs(u[sel] - center)))
            seeds.append(int(sel[j]))
            tags.append("template")
            continue
        if mode == "pmax":
            w = hi - lo
            pen = 0.6 * float(dd.max()) * ((u[sel] - center) / (0.5 * w)) ** 2
            j = int(np.argmax(dd - pen))
            seeds.append(int(sel[j]))
            tags.append("pmax")
            continue
        if mode == "midc":
            w = hi - lo
            win = sel[(u[sel] >= lo + cap * w) & (u[sel] <= hi - cap * w)]
            if len(win) >= 5:
                sel = win
            seeds.append(int(sel[np.argmax(D[sel])]))
            tags.append("midc")
            continue
        core = sel[dd >= q * dd.max()]
        if mode == "max":
            seeds.append(int(sel[int(np.argmax(dd))]))
            tags.append("max")
            continue
        if mode == "cent":
            w = dd ** 2
            cu = float((u[sel] * w).sum() / w.sum())
            j = int(np.argmin(np.abs(u[core] - cu)))
            seeds.append(int(core[j]))
            tags.append("cent")
            continue
        j = int(np.argmin(np.abs(u[core] - 0.5 * (lo + hi))))
        seeds.append(int(core[j]))
        tags.append("ok")
    return seeds, tags


def refine_seeds(D, mask, Sg, sources, rounds=1, min_cell=10):
    """把种子挪到它自己单元内的 GDT 最大点上，迭代几轮。

    Voronoi 对种子位置是收敛的：种子挪到单元核心后，下一次分割的边界会更
    贴合牙缝。两轮之后基本不动。
    """
    for _ in range(rounds):
        new = list(sources)
        moved = False
        for k in range(len(sources)):
            cell = np.where((Sg == k) & mask)[0]
            if len(cell) < min_cell:
                continue
            j = int(cell[np.argmax(D[cell])])
            moved |= (j != sources[k])
            new[k] = j
        if not moved:
            break
        sources = new
    return sources


# ------------------------------------------------------------ 分割主体 ----
def voronoi_cells(v, faces, mask, sources, clean=True):
    """多源 Dijkstra（测地 Voronoi）+ 可选的连通域清理。

    Returns
    -------
    D, Sg : (N,) 到最近种子的测地距离 / 单元标签（-1 = mask 外）
    """
    ind, nbr, w = graph.csr(v, faces, mask)
    Dg, Sg = graph.geodesic_voronoi(ind, nbr, w, sources)
    Sg = np.where(mask, Sg, -1)
    if clean:
        Sg = graph.clean_cells(v, faces, mask, Sg, len(sources))
    return Dg, Sg


def connected_cells(v, faces, mask, level=0.5):
    """纯连通域基线：对 GDT 取阈值，按连通分量直接切牙。

    只用于负结果对照（docs/negative_results.md）。
    """
    from .graph import _components  # 同一份并查集

    D_ = graph.gdist_rim(v, faces, mask)
    thr = level * float(np.percentile(D_[mask], 99.0))
    core = mask & (D_ >= thr)
    e = np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    e = e[core[e[:, 0]] & core[e[:, 1]]]
    verts = np.where(core)[0]
    if len(verts) == 0:
        return np.zeros(len(mask), np.int32), []
    comps = _components(len(mask), [(int(a), int(b)) for a, b in e], verts)
    lab = np.full(len(mask), -1, np.int32)
    for k, c in enumerate(comps):
        lab[c] = k
    return lab, comps


# ------------------------------------------------------------ 碎块合并 ----
def merge_slivers(cells, min_frac=0.28):
    """同一侧里把过小的单元并进最近的邻居（一牙两种子的典型症状）。

    cells: [dict(sg=, u=, verts=bool mask, id=), ...]
    返回合并后的列表；被并入的单元从列表里消失，其顶点并进邻居的 ``verts``。
    """
    out = []
    for sg in (1.0, -1.0):
        cs = sorted([c for c in cells if c["sg"] == sg], key=lambda c: c["u"])
        if not cs:
            continue
        sz = np.array([c["verts"].sum() for c in cs], float)
        keep = [c for c, z in zip(cs, sz) if z >= min_frac * np.median(sz)]
        if not keep:
            keep = list(cs)
        kept_ids = {id(c) for c in keep}
        for c in cs:
            if id(c) in kept_ids:
                continue
            k = int(np.argmin([abs(c["u"] - k2["u"]) for k2 in keep]))
            keep[k]["verts"] = keep[k]["verts"] | c["verts"]
        out.extend(keep)
    return out
