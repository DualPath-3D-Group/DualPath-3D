# -*- coding: utf-8 -*-
"""传统区域生长 baseline（对照实验，不是主路径）。

传统做法
--------
牙冠分割的经典流水线是「曲率/法向种子 + 区域生长」：在网格上挑一些种子
（曲率极值或离牙龈最远的点），从种子出发按相似性准则向外长，遇到法向突变
或边二面角过大（牙缝）就停。它不依赖牙位模板，也不需要知道一共有几颗牙。

本实现
------
* 种子：与主流程**完全相同**的播种带 + midc 取点。这样两种方法的唯一差别
  就是「怎么分块」，比较是干净的消融；否则会分不清收益来自种子还是来自
  区域生长。
* 生长准则：三个门限
    1. 顶点未被占用（先长先得，按 GDT 从高到低的下一位）；
    2. 顶点法向与区域**种子法向**的夹角 ≤ ``max_normal``（度）；
    3. 跨过的网格边二面角 ≤ ``max_dih``（度），牙缝处通常是锐边。
* 停止后仍有未覆盖顶点：从已标注顶点出发做一次多源 Dijkstra，把剩下的
  按测地距离补给它最近的区域——传统实现里这一步叫「孔洞填充」。
* 编号：与主流程相同（``fdi.assign_by_order``），因此差异只来自分块。

为什么它打不过主流程
--------------------
门限一紧，同一颗牙的牙尖和舌侧斜面之间法向差 50°+，区域在冠中间就断了；
门限一松，牙缝的二面角也不过 30°，区域直接漫过邻牙。这两个约束在口扫
网格上没有可取的交集（见 docs/C_execution.md 的对照表）。
"""
from __future__ import annotations

import heapq

import numpy as np

from . import fdi, graph, instances


# --------------------------------------------------------------- 几何量 ----
def face_normals(v, faces):
    fn = np.cross(v[faces[:, 1]] - v[faces[:, 0]],
                  v[faces[:, 2]] - v[faces[:, 0]])
    ln = np.linalg.norm(fn, axis=1)
    ln[ln == 0] = 1.0
    return fn / ln[:, None]


def vertex_normals(v, faces):
    """面积加权顶点法向。"""
    fn = np.cross(v[faces[:, 1]] - v[faces[:, 0]],
                  v[faces[:, 2]] - v[faces[:, 0]])
    n = np.zeros_like(v)
    for c in range(3):
        np.add.at(n, faces[:, c], fn)
    ln = np.linalg.norm(n, axis=1)
    ln[ln == 0] = 1.0
    return n / ln[:, None]


def edge_dihedral(v, faces):
    """无向边 -> 相邻两面法向夹角（度）。边界边记为 0。"""
    fn = face_normals(v, faces)
    e2f = {}
    for fi, f in enumerate(faces):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            k = (int(min(a, b)), int(max(a, b)))
            e2f.setdefault(k, []).append(fi)
    out = {}
    for k, fs in e2f.items():
        if len(fs) == 2:
            c = float(np.clip(fn[fs[0]] @ fn[fs[1]], -1.0, 1.0))
            out[k] = float(np.degrees(np.arccos(c)))
        else:
            out[k] = 0.0
    return out


# ---------------------------------------------------------------- 生长 ----
def region_grow(ind, nbr, v, mask, height, seeds, nrm, dih, max_normal=45.0,
                max_dih=40.0, sequential=True):
    """标记控制区域生长。

    Parameters
    ----------
    height   (N,) GDT，越大越靠近牙冠中心；决定生长先后
    seeds    list[int]，与返回标签的序号一一对应
    sequential  True：一个种子长完再长下一个（传统做法）；False：所有种子
                同时在最大堆里竞争（近似分水岭）

    Returns
    -------
    lab (N,) int，-1 = 未覆盖
    """
    n = len(ind) - 1
    lab = np.full(n, -1, np.int32)
    cosn = np.cos(np.radians(max_normal))

    def gate_edge(i, j):
        return dih.get((min(i, j), max(i, j)), 0.0) <= max_dih

    if not sequential:
        pq = []
        for k, s0 in enumerate(seeds):
            heapq.heappush(pq, (-float(height[s0]), k, int(s0)))
        while pq:
            _h, k, i = heapq.heappop(pq)
            if lab[i] >= 0:
                continue
            lab[i] = k
            for p in range(ind[i], ind[i + 1]):
                j = int(nbr[p])
                if lab[j] >= 0 or not mask[j]:
                    continue
                if nrm[i] @ nrm[j] < cosn or not gate_edge(i, j):
                    continue
                heapq.heappush(pq, (-float(height[j]), k, j))
        return lab

    # 顺序生长：按种子 GDT 由高到低逐个开长
    order = sorted(range(len(seeds)), key=lambda k: -height[seeds[k]])
    for k in order:
        s0 = int(seeds[k])
        if lab[s0] >= 0:
            continue
        n0 = nrm[s0]
        lab[s0] = k
        pq = [(-float(height[s0]), s0)]
        while pq:
            _h, i = heapq.heappop(pq)
            for p in range(ind[i], ind[i + 1]):
                j = int(nbr[p])
                if lab[j] >= 0 or not mask[j]:
                    continue
                if nrm[j] @ n0 < cosn or not gate_edge(i, j):
                    continue
                lab[j] = k
                heapq.heappush(pq, (-float(height[j]), j))
    return lab


def fill_holes(ind, nbr, w, lab, mask, seeds):
    """未覆盖顶点补给它测地最近的已标注区域。"""
    n = len(ind) - 1
    D = np.full(n, np.inf)
    S = np.full(n, -1, np.int32)
    pq = []
    for i in np.where(mask & (lab >= 0))[0]:
        D[i] = 0.0
        S[i] = lab[i]
        pq.append((0.0, int(i)))
    heapq.heapify(pq)
    while pq:
        d, i = heapq.heappop(pq)
        if d > D[i] + 1e-12:
            continue
        for p in range(ind[i], ind[i + 1]):
            j = int(nbr[p])
            if not mask[j]:
                continue
            nd = d + w[p]
            if nd < D[j] - 1e-12:
                D[j] = nd
                S[j] = S[i]
                heapq.heappush(pq, (float(nd), j))
    out = lab.copy()
    lost = mask & (out < 0) & (S >= 0)
    out[lost] = S[lost]
    return out


# --------------------------------------------------------------- 主入口 ----
DEFAULT = dict(max_normal=45.0, max_dih=40.0, sequential=True, seeds="template")


def region_growing_case(v, faces, mask, jaw, **opts):
    """传统区域生长 baseline 的完整流程，返回与 ``pipeline.segment_arrays``
    同结构的字典（无 ``presence`` / ``Sg`` 语义差异，供评测脚本直接替换）。
    """
    from . import arch

    cfg = dict(DEFAULT)
    cfg.update(opts)

    th, s, R, Cg = arch.arch_s(v, mask)
    B, C = arch.jaw_priors(jaw)
    D = graph.gdist_rim(v, faces, mask)
    ind, nbr, w = graph.csr(v, faces, mask)
    nrm = vertex_normals(v, faces)
    dih = edge_dihedral(v, faces)

    sgv = np.sign(th)
    uu = np.abs(s)
    smax = {sg: float(np.percentile(uu[(sgv == sg) & mask], 99.4))
            for sg in (1.0, -1.0)}
    smean = 0.5 * (smax[1.0] + smax[-1.0])
    a, m = arch.prior_arch(smean, jaw)

    def U(sg):
        return np.where(sgv == sg, uu, -1.0e9)

    sides, seed_pos = {}, []
    for sg in (1.0, -1.0):
        d = sg * m
        if cfg["seeds"] == "core":
            cands = instances.core_candidates(v, faces, mask, D)
            cs = sorted([i for i in cands if sgv[i] == sg], key=lambda i: uu[i])
            seeds = cs
            pos = list(range(1, len(cs) + 1))
            bands = [(0.0, 0.0)] * len(cs)
        else:
            pr = arch.presence(D, mask, U(sg), smax[sg], C, a, d)
            pos = [p for p in range(1, 9) if pr[p]] or [1]
            bands = arch.bands_from_positions(C, a, d, pos, smax[sg], d)
            seeds, _tags = instances.pick_seeds(
                D, mask, U(sg), [(lo, hi) for (_, lo, hi) in bands],
                mode="midc", cap=0.40)
        sides[sg] = dict(a=a, d=d, pos=pos, bands=bands, smax=smax[sg])
        for p, sd in zip(pos, seeds):
            seed_pos.append((sg, p, sd))

    sources = [sd for (_sg, _p, sd) in seed_pos]
    lab = region_grow(ind, nbr, v, mask, D, sources, nrm, dih,
                      max_normal=cfg["max_normal"], max_dih=cfg["max_dih"],
                      sequential=cfg["sequential"])
    lab = fill_holes(ind, nbr, w, lab, mask, sources)
    Sg = np.where(mask, lab, -1)

    cells = []
    for ii, (sg, p, sd) in enumerate(seed_pos):
        sel = mask & (Sg == ii)
        if sel.any():
            cells.append(dict(sg=sg, p=p, u=float(np.median(U(sg)[sel])),
                              verts=sel, id=ii))
    cells = instances.merge_slivers(cells)
    triples = fdi.assign_by_order(cells, jaw)

    pred_lab = np.zeros(len(v), np.int64)
    pred_inst = np.zeros(len(v), np.int64)
    cell_of = {c["id"]: c for c in cells}
    for n, (cid, f, _p) in enumerate(sorted(triples, key=lambda t: t[1]), 1):
        c = cell_of.get(cid)
        if c is None:
            continue
        pred_lab[c["verts"]] = f
        pred_inst[c["verts"]] = n

    return dict(pred_inst=pred_inst, pred_lab=pred_lab, mask=mask, D=D, Sg=Sg,
                s=s, th=th, uu=uu, sgv=sgv, seed_pos=seed_pos, cells=cells,
                sides=sides, a=a, m=m, smax=smax, smean=smean, jaw=jaw,
                method="region_growing")


def region_growing_pid(pid, **opts):
    from . import io

    g = io.load_case(pid)
    m = io.load_mask(pid)
    out = region_growing_case(g["v"], g["faces"], m, pid.split("_")[-1], **opts)
    out.update(pid=pid, v=g["v"], faces=g["faces"],
               lab=g["labels"], ginst=g["instances"])
    return out
