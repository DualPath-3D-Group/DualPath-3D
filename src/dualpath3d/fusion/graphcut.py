# -*- coding: utf-8 -*-
"""窄带内的多标签图割：α-expansion（Kolmogorov 标准构造，PyMaxflow 求解）。

能量（分工卡 §二.2）：
    E(l) = Σ_v D(v, l_v) + Σ_{i~j} w_ij · [l_i ≠ l_j]
    D(v,c) = −log p_33(v,c)                      ← 一元项，牙龈单独一类
    w_ij   = λ · s_ij                            ← 二元项，s 见 mesh.smoothness_weights
    保护项：v ∉ B（窄带外）→ 硬约束在 E4 原标签（图中以 +INF 端子边实现）。

为什么用 α-expansion 而不是二值图割
------------------------------------
窄带里经常同时出现 3 颗牙（邻牙拥挤）甚至牙龈，二值图割只能回答"这一块
是不是 c"；多标签必须用 α-expansion。它保证每个 move 能量单调不增，是
"图割不会把已对的顶点改坏"的结构性保证，另外还有逐 move 的真实能量回滚校验。

为什么固定顶点不是"从图里删掉"
------------------------------
窄带外顶点仍是图中的固定端点：它们通过边权和窄带内顶点耦合，这正是
"边界外侧的牙体把边界往里推"的物理含义。删掉它们等于让窄带悬空。

工程备注：建图用向量化批处理（add_edges）+ 逐点 tedge，单例窄带 1~3k 顶点、
候选类 10~20 个时，PyMaxflow 求解在 0.2~0.6 s（见 results/*/timing.csv）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:                                     # PyMaxflow 是可选依赖，缺失时给清晰报错
    import maxflow
except Exception:                        # pragma: no cover
    maxflow = None

INF = 1.0e6


@dataclass
class CutResult:
    labels: np.ndarray                   # 全网格标签（窄带外 == 原标签）
    changed: np.ndarray                  # 布尔，被改写的顶点
    changed_ratio: float
    protected_violations: int            # 必须为 0：窄带外被改写即 bug
    sweeps: int
    moves: int
    energy_before: float
    energy_after: float
    band_vertices: int
    candidates: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    in_band_changed_ratio: float = 0.0


def _unary(prob: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(np.asarray(prob, dtype=np.float64), 1e-9, 1.0))


def _energy(D, r, c, w, labels) -> float:
    e = float(D[np.arange(labels.size), labels].sum())
    if r.size:
        e += float((w * (labels[r] != labels[c])).sum())
    return e


def _band_graph(labels, free, r, c, w):
    """把网格边整理成"窄带子图"的紧凑数组。

    Returns dict:
        node : 窄带顶点编号 (0..n-1)
        ea, eb, ew : 边的两个端点（顶点号或 -1 表示固定端点）
        la, lb     : 边两端当前标签（固定端点是常数）
    """
    free_idx = np.flatnonzero(free)
    node_of = np.full(labels.size, -1, dtype=np.int64)
    node_of[free_idx] = np.arange(free_idx.size)
    keep = free[r] | free[c]
    rr, cc, ww = r[keep], c[keep], w[keep]
    na = np.where(free[rr], node_of[rr], -1)
    nb = np.where(free[cc], node_of[cc], -1)
    # 注意：la/lb 只是建图时的快照，**不能**在一个 α 循环里复用——
    # 每个 α move 之前都必须按当前 labels 重新取（见 alpha_expansion）。
    return dict(free_idx=free_idx, node_of=node_of, na=na, nb=nb, ww=ww, ra=rr, cb=cc)


def alpha_expansion(D: np.ndarray, r: np.ndarray, c: np.ndarray, w: np.ndarray,
                    labels: np.ndarray, free: np.ndarray, candidates: list[int],
                    *, max_sweeps: int = 5, tol: float = 1e-9):
    if maxflow is None:
        raise RuntimeError("缺少 PyMaxflow：pip install PyMaxflow")
    labels = np.asarray(labels, dtype=np.int32).copy()
    G = _band_graph(labels, free, r, c, w)
    n_free = G["free_idx"].size
    if n_free == 0 or not candidates:
        return labels, {"sweeps": 0, "moves": 0, "energy_before": 0.0, "energy_after": 0.0}

    e_cur = _energy(D, G["ra"], G["cb"], G["ww"], labels)
    sweeps = moves = 0
    for _ in range(max_sweeps):
        changed_any = False
        for alpha in [int(a) for a in candidates]:
            cur = labels[G["free_idx"]]
            # 每条边两端的**当前**标签（不是建图时的快照）
            la, lb = labels[G["ra"]], labels[G["cb"]]
            na, nb, ww = G["na"], G["nb"], G["ww"]
            left = la != alpha
            right = lb != alpha
            both = left & right

            g = maxflow.Graph[float](n_free, int(both.sum()) + la.size + n_free + 8)
            g.add_nodes(n_free)

            # 1) 一元项（源侧=α，汇侧=保持当前标签）
            #    add_tedge(节点, cap_source, cap_sink)：节点在汇侧付 cap_source，
            #    在源侧付 cap_sink。D(α) 对应源侧，D(当前) 对应汇侧。
            for i in range(n_free):
                li = int(cur[i])
                if li == alpha:
                    g.add_tedge(i, INF, 0.0)                  # 必须留在源侧
                else:
                    g.add_tedge(i, float(D[G["free_idx"][i], li]),
                                float(D[G["free_idx"][i], alpha]))

            band_edge = (na >= 0) & (nb >= 0)
            fixed_edge = ~band_edge

            # 2) 二元项：两端都在窄带、且都 ≠α → Potts 边
            m2 = both & band_edge
            if m2.any():
                g.add_edges(na[m2], nb[m2], ww[m2], ww[m2])

            # 3) 二元项：两端都在窄带、一端为 α（源侧）另一端 ≠α
            #    → 那个 ≠α 的点若留在汇侧，付 w
            m3 = (~both) & band_edge & (~left)
            for k in np.where(m3)[0]:
                g.add_tedge(int(nb[k]), float(ww[k]), 0.0)
            m3 = (~both) & band_edge & (~right)
            for k in np.where(m3)[0]:
                g.add_tedge(int(na[k]), float(ww[k]), 0.0)

            # 4) 固定端点 f 与窄带端 b：w·[l_b ≠ l_f]
            #    l_f == α → b 留在 β(汇侧) 付 w；l_f ≠ α → b 取 α(源侧) 付 w
            for k in np.where(fixed_edge)[0]:
                if na[k] < 0:
                    b, lf = int(nb[k]), int(la[k])
                else:
                    b, lf = int(na[k]), int(lb[k])
                if lf == alpha:
                    g.add_tedge(b, float(ww[k]), 0.0)
                else:
                    g.add_tedge(b, 0.0, float(ww[k]))

            g.maxflow()
            seg = np.fromiter((g.get_segment(i) for i in range(n_free)),
                              dtype=np.int32, count=n_free)
            cand = labels.copy()
            cand[G["free_idx"][seg == 0]] = alpha          # 源侧 = α
            e_new = _energy(D, G["ra"], G["cb"], G["ww"], cand)
            if e_new < e_cur - tol:                        # 真实能量校验，不靠构造自信
                labels = cand
                e_cur = e_new
                moves += 1
                changed_any = True
        sweeps += 1
        if not changed_any:
            break

    return labels, {"sweeps": sweeps, "moves": moves,
                    "energy_before": None, "energy_after": e_cur}


def run_cut(prob: np.ndarray, labels_e4: np.ndarray, r: np.ndarray, c: np.ndarray,
            w: np.ndarray, free: np.ndarray, *, candidates: list[int] | None = None,
            max_sweeps: int = 5, cand_topk: int = 0,
            cand_p_min: float = 0.30) -> tuple[np.ndarray, dict]:
    """对外入口：返回 (E5 labels, 统计)。

    cand_topk > 0 时，在"窄带自带标签 + 邻接标签"之外，再补上窄带内
    概率峰 ≥ cand_p_min 的前 k 个类：这是允许图割修正"整颗牙被编成邻牙"
    的关键——否则目标类根本不在候选里，切也切不出来。
    """
    D = _unary(prob)
    labels0 = np.asarray(labels_e4, dtype=np.int32).copy()
    if candidates is None:
        cand = set(np.unique(labels0[free]).tolist())
        for (i, j) in zip(r, c):                 # 窄带外一层的标签也是候选
            if free[i] and not free[j]:
                cand.add(int(labels0[j]))
            elif free[j] and not free[i]:
                cand.add(int(labels0[i]))
        if cand_topk > 0 and free.any():
            pb = prob[free]
            k = min(int(cand_topk), pb.shape[1])
            top = np.argpartition(-pb, kth=k - 1, axis=1)[:, :k]
            # 只收"在窄带内真的拿到过 ≥ cand_p_min 峰值"的类，避免候选爆炸
            for cls in np.unique(top):
                if float(pb[:, int(cls)].max()) >= cand_p_min:
                    cand.add(int(cls))
        candidates = sorted(cand)
    e0 = _energy(D, r, c, w, labels0) if r.size else 0.0
    out, st = alpha_expansion(D, r, c, w, labels0, free, candidates,
                              max_sweeps=max_sweeps)
    st["energy_before"] = float(e0)
    st["candidates"] = [int(x) for x in candidates]
    return out, st
