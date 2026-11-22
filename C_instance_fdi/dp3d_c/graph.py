# -*- coding: utf-8 -*-
"""mask 网格上的图算法：CSR 邻接、测地距离场、测地 Voronoi、连通域清理。

为什么用测地距离而不是欧氏距离
------------------------------
牙冠在牙弓弧长方向挤在一起，两颗相邻牙在 3D 空间里只隔 0.2 mm，但它们的
牙冠表面要绕过硬组织接缝。沿网格边跑的测地距离天然把「穿越牙龈缘/牙缝」
的路径算得很长，于是牙冠中心彼此远、牙缝处是鞍点——这正是分割想要的信号。
欧氏距离做不出这个区分（相邻牙中心可以比同一颗牙的两端还近）。
"""
from __future__ import annotations

import heapq

import numpy as np


def csr(v, faces, mask):
    """mask 内部诱导子图的 CSR 邻接。

    Returns
    -------
    ind : (N+1,) int   第 i 个顶点的邻居是 nbr[ind[i]:ind[i+1]]
    nbr : (E,)   int
    w   : (E,)   float 边长（mm）
    """
    nv = len(v)
    e = np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    e = e[mask[e[:, 0]] & mask[e[:, 1]]]
    a = np.r_[e[:, 0], e[:, 1]].astype(np.int64)
    b = np.r_[e[:, 1], e[:, 0]].astype(np.int64)
    w = np.linalg.norm(v[a] - v[b], axis=1)
    order = np.argsort(a, kind="stable")
    a, b, w = a[order], b[order], w[order]
    ind = np.zeros(nv + 1, np.int64)
    np.add.at(ind, a + 1, 1)
    ind = np.cumsum(ind)
    return ind, b, w


def rim_vertices(faces, mask):
    """mask 边界顶点：有一条边跨越 mask 内外的那些顶点。

    这些点就是牙龈缘（cervical margin），也是 GDT 的零势面。
    """
    rim = np.zeros(len(mask), bool)
    e = np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    cross = mask[e[:, 0]] ^ mask[e[:, 1]]
    rim[e[cross, 0]] = True
    rim[e[cross, 1]] = True
    rim &= mask
    if not rim.any():
        rim = mask.copy()
    return rim


def gdist_rim(v, faces, mask):
    """从牙龈缘出发的测地距离场 D（mm）。牙冠中心 D 最大，牙缝处 D 有局部极小。"""
    ind, nbr, w = csr(v, faces, mask)
    n = len(v)
    D = np.full(n, np.inf)
    pq = []
    for r in np.where(rim_vertices(faces, mask))[0]:
        D[r] = 0.0
        heapq.heappush(pq, (0.0, int(r)))
    while pq:
        d, i = heapq.heappop(pq)
        if d > D[i] + 1e-12:
            continue
        for p in range(ind[i], ind[i + 1]):
            j = int(nbr[p])
            nd = d + w[p]
            if nd < D[j] - 1e-12:
                D[j] = nd
                heapq.heappush(pq, (float(nd), j))
    D[~mask] = 0.0
    return D


def dijkstra1(ind, nbr, w, src):
    """单源测地距离。"""
    n = len(ind) - 1
    D = np.full(n, np.inf)
    src = int(src)
    D[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, i = heapq.heappop(pq)
        if d > D[i] + 1e-12:
            continue
        for p in range(ind[i], ind[i + 1]):
            j = int(nbr[p])
            nd = d + w[p]
            if nd < D[j] - 1e-12:
                D[j] = nd
                heapq.heappush(pq, (float(nd), j))
    return D


def geodesic_voronoi(ind, nbr, w, sources):
    """多源 Dijkstra：每个 mask 顶点归给测地距离最近的种子。

    Returns
    -------
    D : (N,) 到最近种子的测地距离
    S : (N,) 最近种子的序号（未覆盖的顶点为 -1）
    """
    n = len(ind) - 1
    D = np.full(n, np.inf)
    S = np.full(n, -1, np.int32)
    pq = []
    for k, i in enumerate(sources):
        i = int(i)
        if D[i] > 0.0:
            D[i] = 0.0
            S[i] = k
            heapq.heappush(pq, (0.0, k, i))
    while pq:
        d, k, i = heapq.heappop(pq)
        if d > D[i] + 1e-12:
            continue
        for p in range(ind[i], ind[i + 1]):
            j = int(nbr[p])
            nd = d + w[p]
            if nd < D[j] - 1e-12:
                D[j] = nd
                S[j] = k
                heapq.heappush(pq, (float(nd), k, j))
    return D, S


def watershed(ind, nbr, height, seeds):
    """标记控制的分水岭：从种子出发在 height 上「由高向低」泛滥。

    height 用 GDT 时，各区域从牙冠核心向四周长，在两颗牙之间的鞍点相遇——
    这就是传统 watershed 分割牙齿的经典做法，作为 baseline 的对照实现。
    """
    n = len(ind) - 1
    lab = np.full(n, -1, np.int32)
    pq = []
    for k, i in enumerate(seeds):
        i = int(i)
        if lab[i] < 0:
            heapq.heappush(pq, (-float(height[i]), k, i))
    while pq:
        _h, k, i = heapq.heappop(pq)
        if lab[i] >= 0:
            continue
        lab[i] = k
        for p in range(ind[i], ind[i + 1]):
            j = int(nbr[p])
            if lab[j] < 0:
                heapq.heappush(pq, (-float(height[j]), k, j))
    return lab


# ------------------------------------------------------- 边界贴缝 ----
def _boundary_vertices(ind, nbr, mask, Sg):
    """标签与某个邻居不同的 mask 顶点（单元边界上的点）。"""
    bnd = np.zeros(len(ind) - 1, bool)
    for i in np.where(mask)[0]:
        for p in range(ind[i], ind[i + 1]):
            j = int(nbr[p])
            if Sg[j] != Sg[i]:
                bnd[i] = True
                break
    return bnd


def _bfs_depth(ind, nbr, start, max_depth):
    """从给定顶点出发的跳数（限制 max_depth 内）。"""
    from collections import deque

    n = len(ind) - 1
    dist = np.full(n, max_depth + 1, np.int32)
    dq = deque()
    for i in np.where(start)[0]:
        dist[i] = 0
        dq.append(int(i))
    while dq:
        i = dq.popleft()
        if dist[i] >= max_depth:
            continue
        for p in range(ind[i], ind[i + 1]):
            j = int(nbr[p])
            if dist[j] > dist[i] + 1:
                dist[j] = dist[i] + 1
                dq.append(j)
    return dist


def snap_to_crevice(ind, nbr, D, mask, Sg, depth=2):
    """把单元边界在一条窄带内「吸附」到 GDT 的谷线（牙缝）上。

    **未采用**（保留代码与结论，见 docs/negative_results.md）。思路本身没错：
    测地 Voronoi 的边界是两粒种子的等距线，而真正该落的地方是两颗牙之间的
    测地鞍点。但在窄带内做浸没式分水岭时，D 最高的那一侧会先进入带内并沿带
    蔓延，把别人的边界整段吃掉——depth=1 就把 val 召回从 0.79 打到 0.63，
    depth≥4 全崩。要修只能上图割（数据项 = 到种子的测地距离，平滑项 = 谷线），
    不在本轮范围内。
    """
    n = len(ind) - 1
    bnd = _boundary_vertices(ind, nbr, mask, Sg)
    if not bnd.any():
        return Sg
    dist = _bfs_depth(ind, nbr, bnd, depth)
    free = mask & (dist <= depth)
    fixed = mask & ~free
    lab = Sg.copy()
    lab[free] = -1
    done = np.zeros(n, bool)
    pq = []
    for i in np.where(fixed)[0]:
        heapq.heappush(pq, (-float(D[i]), int(Sg[i]), int(i)))
    while pq:
        _h, k, i = heapq.heappop(pq)
        if done[i]:
            continue
        done[i] = True
        if lab[i] < 0:
            lab[i] = k                     # 边界带里的顶点在这里被认领
        for p in range(ind[i], ind[i + 1]):
            j = int(nbr[p])
            if not done[j] and lab[j] < 0 and mask[j]:
                # 用「源头高度」而不是目标高度排队：这才是浸没式分水岭，
                # 区域沿着高 D 的一侧先淹没边界带，边界因此被推到谷线。
                heapq.heappush(pq, (min(-float(D[i]), -float(D[j])), k, j))
    lab[free & (lab < 0)] = Sg[free & (lab < 0)]
    return lab


# --------------------------------------------------------------- 清理 ----
def _components(nv, edges_same, verts):
    """在给定顶点子集上做并查集，返回连通分量列表。"""
    idx = {int(x): i for i, x in enumerate(verts)}
    par = list(range(len(verts)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for a, b in edges_same:
        ia, ib = idx.get(int(a)), idx.get(int(b))
        if ia is not None and ib is not None:
            ra, rb = find(ia), find(ib)
            if ra != rb:
                par[rb] = ra
    comp = {}
    for i, x in enumerate(verts):
        comp.setdefault(find(i), []).append(x)
    return [np.array(c) for c in comp.values()]


def clean_cells(v, faces, mask, S, ns, min_frac=0.25):
    """把每个 Voronoi 单元拆成连通分量，把「飞地」小碎块还给相邻单元。

    测地 Voronoi 的单元偶尔会在牙龈缘附近甩出一条细带，落在别的牙旁边。
    这类碎块面积小、与主体不连通，按多数邻接票补回去即可。
    """
    e = np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    e = e[mask[e[:, 0]] & mask[e[:, 1]]]
    same = [(int(a), int(b)) for a, b in e if S[a] == S[b] and S[a] >= 0]
    e2 = e[(S[e[:, 0]] >= 0) & (S[e[:, 1]] >= 0)]
    touch = {}
    for a, b in e2:
        if S[a] != S[b]:
            touch.setdefault(int(a), []).append(int(S[b]))
            touch.setdefault(int(b), []).append(int(S[a]))
    sizes = [int((S == l).sum()) for l in range(ns)]
    pos = [x for x in sizes if x > 0]
    med = float(np.median(pos)) if pos else 1.0
    S2 = S.copy()
    for l in range(ns):
        verts = np.where(S == l)[0]
        if len(verts) == 0:
            continue
        comps = _components(len(S), same, verts)
        if len(comps) == 1:
            continue
        comps.sort(key=len, reverse=True)
        for c in comps[1:]:
            if len(c) >= min_frac * med:
                continue
            votes = {}
            for x in c:
                for lb in touch.get(int(x), ()):
                    if lb != l:
                        votes[lb] = votes.get(lb, 0) + 1
            if votes:
                S2[c] = max(votes.items(), key=lambda kv: kv[1])[0]
    return S2
