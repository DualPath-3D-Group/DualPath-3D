# -*- coding: utf-8 -*-
"""阶段二主流程：B 的牙齿 mask -> 逐牙实例 + FDI。

```
mask
 ├─ arch.arch_s            弧长坐标 s、半弓符号、半弓长度 smax
 ├─ arch.prior_arch        由 smax 回归出牙弓尺度 a 与中线偏移 m
 ├─ arch.presence          逐牙位存在性（n / dmax / sb 三判据）
 ├─ arch.bands_from_positions  存在牙位 -> 播种带
 ├─ instances.pick_seeds   每带一个种子（midc：窗内 GDT 最大点）
 ├─ graph.geodesic_voronoi 多源 Dijkstra -> 每颗牙一个连通块
 ├─ instances.refine_seeds 种子收敛到各自单元的 GDT 极值（1 轮）
 ├─ graph.clean_cells      飞地并回相邻块
 └─ fdi.assign_by_seed     播种带位置即牙位（vn 版起默认）
```

最终配置（全部在 val 上调定；frozen_test 只在定稿后跑了一次）
-----------------------------------------------------------
    seed_mode="midc"  seed_cap=0.40  refine=1  number="seed"
    n_min=55  dmax_min=2.5  sb_min=1.0  gap_f=1.55  band_w=None
"""
from __future__ import annotations

import numpy as np

from . import arch, fdi, graph, instances, io

DEFAULT = dict(
    seed_mode="midc",
    seed_cap=0.40,
    refine=1,
    number="seed",           # order | seed | template（vn 版起默认 seed）
    flow="voronoi",          # voronoi | watershed（后者为负结果，见 docs）
    presence=True,
    n_min=arch.N_MIN,
    dmax_min=arch.DMAX_MIN,
    sb_min=arch.SB_MIN,
    gap_f=1.55,
    clean=True,
    band_w=None,             # dict {牙位: 带宽乘子}，如 {6:1.3,7:1.4,8:1.4}
    min_frac=0.28,           # merge_slivers 的碎块合并阈值（相对同侧中位单元）
)


# --------------------------------------------------------------- 主流程 ----
def segment_arrays(v, faces, mask, jaw, **opts):
    """对单个颌的网格做实例化 + 编号。

    Parameters
    ----------
    v, faces : 网格
    mask     : (N,) bool，B 输出的牙齿顶点 mask
    jaw      : "upper" | "lower"

    Returns
    -------
    dict
        pred_inst  (N,) 实例号，0 = 背景
        pred_lab   (N,) FDI，0 = 背景
        D          (N,) 牙龈缘测地距离
        Sg         (N,) 单元标签（清理后）
        seed_pos   [(sg, p, vertex), ...]
        a, m, smax, presence, tm_sb: 中间量，写失败案例时用
    """
    cfg = dict(DEFAULT)
    cfg.update(opts)

    th, s, R, Cg = arch.arch_s(v, mask)
    B, C = arch.jaw_priors(jaw)
    D = graph.gdist_rim(v, faces, mask)

    sgv = np.sign(th)
    uu = np.abs(s)
    smax = {sg: float(np.percentile(uu[(sgv == sg) & mask], 99.4))
            for sg in (1.0, -1.0)}
    smean = 0.5 * (smax[1.0] + smax[-1.0])
    a, m = arch.prior_arch(smean, jaw)

    def U(sg):
        """全域弧长坐标，但只保留 sg 这一侧（另一侧置 -1e9）。"""
        return np.where(sgv == sg, uu, -1.0e9)

    sides, seed_pos, pr_all = {}, [], {}
    for sg in (1.0, -1.0):
        d = sg * m
        pr = (arch.presence(D, mask, U(sg), smax[sg], C, a, d,
                            n_min=cfg["n_min"], dmax_min=cfg["dmax_min"],
                            sb_min=cfg["sb_min"], band_w=cfg["band_w"])
              if cfg["presence"] else {p: True for p in range(1, 9)})
        pos = [p for p in range(1, 9) if pr[p]] or [1]
        bands = arch.bands_from_positions(C, a, d, pos, smax[sg], d,
                                          cfg["band_w"])
        seeds, tags = instances.pick_seeds(
            D, mask, U(sg), [(lo, hi) for (_, lo, hi) in bands],
            mode=cfg["seed_mode"], cap=cfg["seed_cap"])
        sides[sg] = dict(a=a, d=d, pos=pos, bands=bands, smax=smax[sg],
                         tags=tags, pr=pr)
        pr_all[sg] = pr
        for p, sd in zip(pos, seeds):
            seed_pos.append((sg, p, sd))

    sources = [sd for (_sg, _p, sd) in seed_pos]
    ind, nbr, w = graph.csr(v, faces, mask)

    def split(src):
        if cfg["flow"] == "watershed":
            return None, np.where(mask, graph.watershed(ind, nbr, D, src), -1)
        dg, sg = graph.geodesic_voronoi(ind, nbr, w, src)
        return dg, np.where(mask, sg, -1)

    Dg, Sg = split(sources)

    if cfg["refine"]:
        sources = instances.refine_seeds(D, mask, Sg, sources,
                                         rounds=cfg["refine"])
        Dg, Sg = split(sources)
        seed_pos = [(sg, p, sources[i]) for i, (sg, p, _sd)
                    in enumerate(seed_pos)]

    if cfg["clean"]:
        Sg = graph.clean_cells(v, faces, mask, Sg, len(sources))

    # ---- 每单元一个「牙块」：质心弧长 + 顶点集合 -------------------------
    cells = []
    for ii, (sg, p, sd) in enumerate(seed_pos):
        sel = mask & (Sg == ii)
        if not sel.any():
            continue
        cells.append(dict(sg=sg, p=p, u=float(np.median(U(sg)[sel])),
                          verts=sel, id=ii))
    cells = instances.merge_slivers(cells, min_frac=cfg["min_frac"])

    if cfg["number"] == "order":
        triples = fdi.assign_by_order(cells, jaw, gap_f=cfg["gap_f"])
    elif cfg["number"] == "seed":
        triples = fdi.assign_by_seed(seed_pos, jaw)
        triples = [(i, l, p) for (i, l, p) in triples
                   if any(c["id"] == i for c in cells)]
    else:
        m0 = arch.prior_arch(smean, jaw)[1]
        triples = fdi.assign_by_template(cells, C, m0, jaw)

    pred_lab = np.zeros(len(v), np.int64)
    pred_inst = np.zeros(len(v), np.int64)
    cell_of = {c["id"]: c for c in cells}
    for n, (cid, f, _p) in enumerate(sorted(triples, key=lambda t: t[1]), 1):
        c = cell_of.get(cid)
        if c is None:
            continue
        pred_lab[c["verts"]] = f
        pred_inst[c["verts"]] = n

    tm_open, tm_sb = {}, {}
    for sg in (1.0, -1.0):
        ok, sb = fdi.third_molar_rule(cells, jaw, smax[sg], C, a, sg * m,
                                      sb_min=cfg["sb_min"])
        tm_open[sg], tm_sb[sg] = ok, sb

    return dict(pred_inst=pred_inst, pred_lab=pred_lab, mask=mask,
                D=D, Sg=Sg, s=s, th=th, uu=uu, sgv=sgv,
                seed_pos=seed_pos, sides=sides, cells=cells,
                a=a, m=m, smax=smax, smean=smean, presence=pr_all,
                tm_open=tm_open, tm_sb=tm_sb, jaw=jaw)


def segment_case(pid, mask=None, **opts):
    """读盘并跑一个病例。``pid`` 形如 ``013NUWYR_upper``。"""
    g = io.load_case(pid)
    m = io.load_mask(pid) if mask is None else mask
    jaw = pid.split("_")[-1]
    out = segment_arrays(g["v"], g["faces"], m, jaw, **opts)
    out.update(pid=pid, v=g["v"], faces=g["faces"],
               lab=g["labels"], ginst=g["instances"])
    return out
