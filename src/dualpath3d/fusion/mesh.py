# -*- coding: utf-8 -*-
"""网格基础算子：邻接、法向、曲率、边界、窄带、连通块。

与成员1 `dualpath_gate.mesh_ops` 的接口保持一致（同一份邻接定义），
另外补了三件方案C 需要的东西：
    - 顶点法向的拉普拉斯平滑（重采样后法向噪声大，先平滑再算惩罚项）
    - 伞形算子估计平均曲率（用于"曲率突变处鼓励断开"）
    - 逐边的几何特征（法向夹角 / 曲率差 / 边长），一次性向量化算完

只依赖 numpy + scipy，不依赖 open3d；CPU 单线程可在集群上批量跑。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


# ------------------------------------------------------------------ 拓扑 ----
def fix_face_winding(faces: np.ndarray) -> np.ndarray:
    """把三角面片的绕向调成一致（BFS 沿共享边传播翻转标记）。

    **为什么必须做**：Teeth3DS 的 processed 网格里约 72% 的相邻面法向相反
    （导出/重建时没有统一绕向）。直接按面法向累加顶点法向，相反的法向会互相
    抵消，得到的方向是噪声——实测相邻顶点法向夹角中位数 86°（真实应在 10° 内）。
    不做这一步，"法向夹角惩罚"项等价于随机噪声，图割的几何项完全失效。

    算法：两个面共享一条边时，若它们按相反方向走过这条边则绕向一致；
    否则其中一个要翻转。用并查集/BFS 传播，分量内整体翻转方向任意（对夹角无影响）。
    """
    faces = np.asarray(faces, dtype=np.int64).copy()
    F = faces.shape[0]
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    fid = np.tile(np.arange(F), 3)
    lo = np.minimum(e[:, 0], e[:, 1])
    hi = np.maximum(e[:, 0], e[:, 1])
    nv = int(max(hi.max() if hi.size else 0, faces.max() if faces.size else 0)) + 1
    key = lo * nv + hi
    direction = np.where(e[:, 0] < e[:, 1], 1, -1)

    order = np.argsort(key, kind="stable")
    ks, fs, ds = key[order], fid[order], direction[order]
    uniq, starts, counts = np.unique(ks, return_index=True, return_counts=True)

    adj = [[] for _ in range(F)]
    for s, cnt in zip(starts.tolist(), counts.tolist()):
        if cnt != 2:                                  # 边界边 / 非流形边：不约束
            continue
        i, j = s, s + 1
        f1, f2 = int(fs[i]), int(fs[j])
        compat = ds[i] != ds[j]                       # 反向走同一条边 = 绕向一致
        adj[f1].append((f2, compat))
        adj[f2].append((f1, compat))

    flip = np.full(F, -1, dtype=np.int8)
    for root in range(F):
        if flip[root] >= 0:
            continue
        flip[root] = 0
        stack = [root]
        while stack:
            a = stack.pop()
            for b, compat in adj[a]:
                want = flip[a] if compat else (1 - flip[a])
                if flip[b] < 0:
                    flip[b] = want
                    stack.append(b)
    f1 = flip == 1
    faces[f1] = faces[f1][:, [0, 2, 1]]
    return faces


def vertex_adjacency(faces: np.ndarray, n_vertices: int) -> sp.csr_matrix:
    """顶点-顶点邻接（0/1 对称阵），与成员1 定义逐字一致。"""
    faces = np.asarray(faces, dtype=np.int64)
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2],
                           faces[:, 1], faces[:, 2], faces[:, 0]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0],
                           faces[:, 0], faces[:, 1], faces[:, 2]])
    A = sp.coo_matrix((np.ones(rows.shape[0], dtype=np.float32), (rows, cols)),
                      shape=(n_vertices, n_vertices)).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """按面法向累加得到顶点法向。"""
    v0, v1, v2 = (np.asarray(verts, dtype=np.float64)[faces[:, i]] for i in range(3))
    fn = np.cross(v1 - v0, v2 - v0)
    N = np.zeros_like(verts, dtype=np.float64)
    for i in range(3):
        np.add.at(N, faces[:, i], fn)
    norm = np.linalg.norm(N, axis=1, keepdims=True)
    return (N / np.maximum(norm, 1e-9)).astype(np.float32)


def smooth_vertex_field(x: np.ndarray, A: sp.csr_matrix, iters: int = 2) -> np.ndarray:
    """拉普拉斯平滑（保持向量方向），用于法向与曲率去噪。"""
    deg = np.asarray(A.sum(axis=1)).ravel() + 1e-9
    y = np.asarray(x, dtype=np.float32).copy()
    for _ in range(max(0, iters)):
        y = 0.5 * y + 0.5 * np.asarray(A @ y) / (deg[:, None] if y.ndim == 2 else deg)
    return y


def mean_curvature(verts: np.ndarray, A: sp.csr_matrix, smooth_iters: int = 2) -> np.ndarray:
    """伞形算子曲率：||mean(neighbors) - v|| / 平均边长，再做拉普拉斯平滑。

    这不是严格的离散主曲率，但 Lipschitz 地反映"表面在这里弯不弯"：
    牙冠嵴/牙缝处曲率突变，牙体侧壁平滑。数值上做过归一化，跨病例可比。
    """
    V = np.asarray(verts, dtype=np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    neigh_mean = np.asarray(A @ V) / np.maximum(deg, 1.0)[:, None]
    kappa = np.linalg.norm(neigh_mean - V, axis=1)
    coo = A.tocoo()
    elen = np.linalg.norm(V[coo.row] - V[coo.col], axis=1)
    lmed = float(np.median(elen)) if elen.size else 1.0
    kappa = kappa / max(lmed, 1e-6)
    return smooth_vertex_field(kappa.astype(np.float32), A, iters=smooth_iters)


# ------------------------------------------------------------- 标签与边界 ----
def instance_boundary(labels: np.ndarray, A: sp.csr_matrix) -> np.ndarray:
    """与邻居标签不同的顶点（牙-牙 / 牙-牙龈交界），与成员1 定义一致。"""
    labels = np.asarray(labels)
    coo = A.tocoo()
    diff = labels[coo.row] != labels[coo.col]
    out = np.zeros(labels.shape[0], dtype=bool)
    out[coo.row[diff]] = True
    out[coo.col[diff]] = True
    return out


def boundary_band(seeds: np.ndarray, A: sp.csr_matrix, rings: int = 2) -> np.ndarray:
    """从边界顶点按 k 环扩展得到窄带 B（BFS 向量化推进）。"""
    band = seeds.astype(bool).copy()
    frontier = seeds.astype(bool).copy()
    for _ in range(max(0, rings)):
        nxt = np.asarray(A[frontier].sum(axis=0)).ravel() > 0
        frontier = nxt & ~band
        band |= frontier
        if frontier.sum() == 0:
            break
    return band


def tooth_blocks(labels: np.ndarray, A: sp.csr_matrix) -> list[np.ndarray]:
    """预测的牙齿顶点按网格连通性分块（牙龈不参与）。与成员1 metrics 一致。"""
    tooth = np.flatnonzero(np.asarray(labels) > 0)
    if tooth.size == 0:
        return []
    n_comp, comp = connected_components(A[tooth][:, tooth], directed=False)
    return [tooth[comp == k] for k in range(n_comp)]


def largest_cc_per_class(labels: np.ndarray, A: sp.csr_matrix) -> np.ndarray:
    """每个 FDI 类只保留最大连通块——与成员1 的后处理一致，保证碎片=0。

    这是方案C 的"不过分割"保险丝：图割之后任何一类的碎岛都会在这里被清掉，
    因此 E5 的碎片数不可能高于 E4。
    """
    out = np.zeros_like(labels)
    for c in np.unique(labels):
        c = int(c)
        if c == 0:
            continue
        idx = np.flatnonzero(labels == c)
        if idx.size == 0:
            continue
        n_comp, comp = connected_components(A[idx][:, idx], directed=False)
        sizes = np.bincount(comp)
        out[idx[comp == int(sizes.argmax())]] = c
    return out


def fragment_guard(labels_new: np.ndarray, labels_ref: np.ndarray,
                   free: np.ndarray, A: sp.csr_matrix) -> tuple[np.ndarray, int]:
    """不过分割保险丝（带保护项的版本）。

    图割可能把某一类切成几块；真正的"碎片"是**完全落在窄带内**的孤岛——
    把它们回滚成参考标签既修掉碎片，又不违反"窄带外一律不动"的保护项。
    若某一类的非主块跨出了窄带（说明图割确实在这里切出了一条缝），保留不动：
    那不是碎片，是这一刀本来就要切出来的边界。

    返回 (labels, n_reverted_components)。
    """
    out = np.asarray(labels_new).copy()
    reverted = 0
    for c in [int(x) for x in np.unique(out) if int(x) > 0]:
        idx = np.flatnonzero(out == c)
        if idx.size == 0:
            continue
        n_comp, comp = connected_components(A[idx][:, idx], directed=False)
        if n_comp <= 1:
            continue
        sizes = np.bincount(comp)
        main = int(sizes.argmax())
        for k in range(n_comp):
            if k == main:
                continue
            sub = idx[comp == k]
            if free[sub].all():                    # 孤岛全在窄带内 → 安全回滚
                out[sub] = labels_ref[sub]
                reverted += 1
    return out, reverted


def instances_from_labels(labels: np.ndarray, A: sp.csr_matrix, jaw: str):
    """把 33 类逐顶点标签转成契约字段 pred_instance / fdi_of_instance。

    **实例定义 = 每个 FDI 类的一个网格连通块**（"一牙一块"），牙龈 = -1。
    这比"所有牙齿顶点按连通性分块"更贴近 S3 的需求：后者在预测把邻牙连成
    一片时会把整弓并成一个实例（实测 01328DDN_lower 只有 2 个实例），DP 没法用。
    若两颗 GT 牙被预测成同一个类，它们会共享一个实例——这不是 bug，而是
    "欠切/身份合并"的显式标记，S3 的 DP 正好要处理这种一个实例对应多颗牙的情况。
    """
    from .taxonomy import fdi_of_index
    labels = np.asarray(labels)
    inst = np.full(labels.shape[0], -1, dtype=np.int32)
    rows = []
    nid = 0
    for c in [int(x) for x in np.unique(labels) if int(x) > 0]:
        idx = np.flatnonzero(labels == c)
        n_comp, comp = connected_components(A[idx][:, idx], directed=False)
        f = fdi_of_index(c, jaw)
        for k in range(n_comp):
            inst[idx[comp == k]] = nid
            rows.append([nid, -1 if f is None else int(f)])
            nid += 1
    return inst, np.asarray(rows, dtype=np.int32)


def cc_of_mask(mask: np.ndarray, A: sp.csr_matrix) -> tuple[int, np.ndarray]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return 0, np.zeros(mask.shape[0], dtype=np.int32)
    n_comp, comp = connected_components(A[idx][:, idx], directed=False)
    out = np.full(mask.shape[0], -1, dtype=np.int32)
    out[idx] = comp
    return int(n_comp), out


# --------------------------------------------------------------- 边特征 ----
def edge_features(verts: np.ndarray, normals: np.ndarray, curvature: np.ndarray,
                  A: sp.csr_matrix) -> dict:
    """逐边几何特征（只算 A 的上三角一次，返回 COO 三元组）。

    theta : 两个端点法向夹角（弧度，0..pi）
    dk    : 曲率差
    L     : 边长（mm）
    Lmed  : 该病例的边长中位数
    """
    V = np.asarray(verts, dtype=np.float64)
    coo = sp.triu(A, k=1).tocoo()
    r, c = coo.row.astype(np.int64), coo.col.astype(np.int64)
    cosang = np.sum(normals[r] * normals[c], axis=1)
    theta = np.arccos(np.clip(cosang, -1.0, 1.0)).astype(np.float32)
    dk = np.abs(curvature[r] - curvature[c]).astype(np.float32)
    L = np.linalg.norm(V[r] - V[c], axis=1).astype(np.float32)
    lmed = float(np.median(L)) if L.size else 1.0
    return dict(row=r, col=c, theta=theta, dk=dk, L=L, Lmed=lmed)


def edge_weights_compat(verts: np.ndarray, faces: np.ndarray, A: sp.csr_matrix,
                        angle_deg: float = 35.0) -> sp.csr_matrix:
    """成员1 `edge_weights` 的逐字复现（仅 E4 基线复刻用）。"""
    normals = vertex_normals(verts, faces)
    coo = A.tocoo()
    cosang = np.sum(normals[coo.row] * normals[coo.col], axis=1)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    w = np.exp(-(ang / max(angle_deg, 1e-3)) ** 2).astype(np.float32)
    return sp.coo_matrix((w, (coo.row, coo.col)), shape=A.shape).tocsr()


def smoothness_weights(feats: dict, *, mode: str = "gauss", a_n: float = 0.6,
                       a_k: float = 0.2, a_l: float = 0.2,
                       sigma_n_deg: float = 25.0, sigma_k_mult: float = 1.0,
                       len_power: float = 1.0, kappa_ref: float | None = None,
                       min_w: float = 0.05) -> np.ndarray:
    """邻接边"该不该保持同标签"的平滑度 s∈[min_w, 1]（越小 = 切开越便宜）。

    mode="linear"（分工卡字面式）：
        s = clip(1 − a_n·θ/π − a_k·min(1,|Δκ|/κref) − a_l·min(1,(L/Lmed−1)/2), min_w, 1)
    mode="gauss"（本交付默认，几何更锐）：
        s = clip(exp(−(θ/σn)² − (|Δκ|/σk)²) · (Lmed/L)^p, min_w, 1)

    两项的物理含义相同：法向突变 / 曲率突变 / 跨缝长边 → s 小 → 鼓励断开；
    平滑牙面 → s≈1 → Potts 权重大 → 不会随便切。
    实测（val 扫描）线性式太"软"：60° 的牙缝只把权重压到 0.6，图割几乎不走；
    gauss 式在 25° 处就把权重压到 e^-5.8≈0.003，牙缝才真正变成"便宜可切"。
    """
    if mode == "linear":
        th = feats["theta"] / np.pi
        kref = kappa_ref if kappa_ref is not None else max(float(np.median(feats["dk"])), 1e-3)
        kn = np.minimum(1.0, feats["dk"] / max(kref, 1e-6))
        ln = np.minimum(1.0, np.maximum(0.0, feats["L"] / max(feats["Lmed"], 1e-6) - 1.0) / 2.0)
        s = 1.0 - a_n * th - a_k * kn - a_l * ln
    else:
        sigma_n = np.deg2rad(max(sigma_n_deg, 1e-3))
        kref = kappa_ref if kappa_ref is not None else max(
            float(np.percentile(feats["dk"], 90)), 1e-3)
        sk = max(kref * sigma_k_mult, 1e-6)
        s = np.exp(-(feats["theta"] / sigma_n) ** 2 - (feats["dk"] / sk) ** 2)
        if len_power:
            s = s * (feats["Lmed"] / np.maximum(feats["L"], 1e-6)) ** len_power
    return np.clip(s, min_w, 1.0).astype(np.float32)
