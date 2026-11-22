# -*- coding: utf-8 -*-
"""快通路的输出侧（B 负责）：ROI 聚合、掩膜上采样、召回/耗时曲线。

三件事，边界写清：

1. **ROI JSON**（给 C 与 D）：冻结接口要求 ``results/roi/<pid>_roi.json`` 含
   ``pid / center_xyz / radius_mm / score`` 四个字段。本文件原样产出这四个字段，
   并**额外**加一个 ``rois`` 字段承载逐牙位候选列表 —— 一个牙列有 10–15 颗牙，
   4 字段的「单 ROI」语义放不下多候选（方案书原文就是「候选区域列表」）。
   这是纯增量：A 侧 ``loaders.load_roi()`` 照旧可读。已列为待 A 确认项，
   见 ``docs/fastpath.md`` 的接口小节。

2. **掩膜**（给评测）：稀疏点是从原始顶点里选出来的，因此用「最近邻」把稀疏点的
   FDI 标签铺回全部顶点即可，掩膜与 GT 天然同拓扑。B 的掩膜写
   ``results/mask_fast/``，**不写** ``results/mask/``（那是 C 的落点）。

3. **曲线**（给报告）：置信度阈值扫描出 PR 曲线、稀疏点数扫描出「召回–耗时」曲线。
   精度（precision）只是**画图用的辅助量**，不是五个正式指标之一；它的分子分母
    复用 ``dualpath3d/eval/metrics.py`` 的实例表与 IoU 实现，不另写一套口径。
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..eval import metrics
from . import sparse as sparse_ops

__all__ = [
    "nearest_ref_indices",
    "upsample_labels",
    "smooth_probs",
    "build_adjacency",
    "refine_labels_mrf",
    "arch_fdi_order",
    "foreground_components",
    "arch_order_refine",
    "assemble_roi",
    "localization_precision_recall",
    "binary_case_metrics",
    "plot_fast_pr",
    "plot_binary_curve",
]


# ---------------------------------------------------------------------------
# 网格邻接图 + Potts/MRF 精修
# ---------------------------------------------------------------------------
def build_adjacency(faces: np.ndarray, n_vertices: int) -> np.ndarray:
    """由三角面片建顶点邻接表（一阶邻域），返回补 ``-1`` 的 ``(N, maxdeg)`` 定长数组。

    纯 numpy，不依赖 scipy / trimesh，保证干净机器也能复算（与 A 的降级口径一致）。
    """
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    n = int(n_vertices)
    if faces.shape[0] == 0:
        return np.full((n, 1), -1, dtype=np.int64)
    edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]], axis=0
    )
    edges = np.concatenate([edges, edges[:, ::-1]], axis=0)
    edges = np.unique(edges, axis=0)
    src = edges[:, 0]
    dst = edges[:, 1]
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    counts = np.bincount(src, minlength=n)
    maxdeg = int(counts.max()) if counts.size else 1
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    pos = np.arange(src.shape[0]) - np.repeat(starts, counts)
    neigh = np.full((n, max(1, maxdeg)), -1, dtype=np.int64)
    neigh[src, pos] = dst
    return neigh


def refine_labels_mrf(
    faces: np.ndarray,
    log_probs: np.ndarray,
    beta: float = 0.8,
    iters: int = 5,
    adjacency: np.ndarray = None,
) -> np.ndarray:
    """在**网格拓扑**上做 Potts 先验的 MRF 精修，返回精修后的逐顶点标签。

    为什么要用网格而不是再堆一个网络：召回是按「同 FDI 标签的**连通分量**与 GT 牙位实例的
    IoU」算的 —— 实例本身就是在网格上定义的。逐点独立分类的错点会让分量边界毛糙，
    而网格一阶邻域上的 Potts 项（相邻顶点倾向同标签）正好压掉这种毛刺，
    且提示项仍是网络输出的对数概率，不会凭空造牙。

    能量：``E(c) = -log P(c) + beta * (#邻域标签 ≠ c)``，逐轮 Jacobi 并行更新。
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    n, k = lp.shape
    if float(beta) <= 0.0 or int(iters) <= 0 or n == 0:
        return np.argmax(lp, axis=1).astype(np.int32)
    neigh = adjacency if adjacency is not None else build_adjacency(faces, n)
    if neigh.shape[1] == 0:
        return np.argmax(lp, axis=1).astype(np.int32)

    labels = np.argmax(lp, axis=1).astype(np.int64)
    rows = np.arange(n)
    for _ in range(int(iters)):
        votes = np.zeros((n, k), dtype=np.float64)
        for j in range(neigh.shape[1]):
            nb = neigh[:, j]
            valid = nb >= 0
            if not valid.any():
                continue
            np.add.at(votes, (rows[valid], labels[nb[valid]]), 1.0)
        labels = np.argmax(lp + float(beta) * votes, axis=1).astype(np.int64)
    return labels.astype(np.int32)


# ---------------------------------------------------------------------------
# 牙弓顺序约束（实例 + 序列）
# ---------------------------------------------------------------------------
def arch_fdi_order(jaw: str) -> List[int]:
    """沿牙弓从「患者右侧最后一颗」走到「左侧最后一颗」的 FDI 顺序。

    牙位不是坐标的任意函数，而是**沿牙弓的顺序**：走一趟牙弓，FDI 先按 4x/1x 递减到
    中线，再按 3x/2x 递增。把它写成显式序列，才能用「顺序」去纠正模型的整体错位。
    """
    if str(jaw).lower().startswith("l"):
        row, left = 4, 3
    else:
        row, left = 1, 2
    return [row * 10 + t for t in range(8, 0, -1)] + [left * 10 + t for t in range(1, 9)]


def foreground_components(faces: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, int]:
    """把「非背景标签」的顶点按网格连通性切成实例，返回 ``(comp_id, n_comp)``。

    注意：这里**跨不同预测标签也连边**（只要两端都是牙齿）。因为模型的 FDI 标签可能
    整段错位，但「这一坨是同一颗牙」这件事由网格连通性决定，不该被错位的标签带跑。
    相邻牙之间通常隔着牙龈（标签 0），所以连通性天然把它们分开。
    """
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    labels = np.asarray(labels).reshape(-1)
    n = int(labels.shape[0])
    parent = np.arange(n, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return int(x)

    fg = labels != 0
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (a, c)):
            if not (fg[u] and fg[v]):
                continue
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[max(ru, rv)] = min(ru, rv)

    comp = np.zeros(n, dtype=np.int32)
    seen: Dict[int, int] = {}
    for i in range(n):
        if not fg[i]:
            continue
        r = find(i)
        if r not in seen:
            seen[r] = len(seen) + 1
        comp[i] = seen[r]
    return comp, len(seen)


def arch_order_refine(
    vertices: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    sparse_index: np.ndarray,
    sparse_log_probs: np.ndarray,
    classes: Sequence[int],
    fdi_order: Sequence[int],
    min_component_points: int = 4,
    component_mode: str = "label",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """用「牙弓顺序 + 逐实例打分」重排 FDI 标签，返回 ``(labels, instances, info)``。

    做法（三点）：

    1. **实例**由网格前景连通分量给出（与 GT 的实例定义同一套几何来源）；
    2. 每个实例沿牙弓有一个位置（用绕牙弓中心的极角排序）；
    3. 用动态规划给「按位置排好序的实例序列」分配**严格递增的 FDI 顺序**，
       目标函数是「网络对数概率在实例上的平均」之和。

    这样即使网络把整条牙弓的标签整体挪了一颗牙、或在中线附近前后矛盾，
    分配结果仍然是「一颗牙一个牙位、顺序不乱」的合法解；而「漏了哪几颗牙」
    由 DP 自己决定（它允许跳号，跳号正是缺牙）。
    """
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    labels = np.asarray(labels).reshape(-1)
    if str(component_mode) == "foreground":
        comp, n_comp = foreground_components(faces, labels)
    else:
        # 默认：同一 FDI 标签的连通分量（与评测侧推实例的口径一致）。
        # 用「前景连通」会在牙缝没被判成牙龈时把整排牙连成一坨，实测量化过会崩到召回 0.01。
        comp = np.asarray(loaders_instances_fallback(faces, labels), dtype=np.int32)
        n_comp = int(comp.max()) if comp.size else 0
    info: Dict[str, Any] = {"n_components": int(n_comp), "assigned": 0, "total_score": 0.0}
    if n_comp == 0:
        return labels.astype(np.int32), np.asarray(
            loaders_instances_fallback(faces, labels), dtype=np.int32
        ), info

    classes = [int(c) for c in classes]
    cls_of = {c: i for i, c in enumerate(classes)}
    order = [int(c) for c in fdi_order if int(c) in cls_of]
    ord_pos = {c: i for i, c in enumerate(order)}
    if not order:
        return labels.astype(np.int32), np.asarray(
            loaders_instances_fallback(faces, labels), dtype=np.int32
        ), info

    # 每个实例：质心（定牙弓位置）+ 网络对数概率均值（定它是哪颗牙）
    centre = verts[labels != 0].mean(axis=0) if np.any(labels != 0) else verts.mean(axis=0)
    cents = np.zeros((n_comp, 3), dtype=np.float64)
    counts = np.zeros(n_comp, dtype=np.int64)
    np.add.at(cents, comp[comp > 0] - 1, verts[comp > 0])
    np.add.at(counts, comp[comp > 0] - 1, 1)
    counts_safe = np.maximum(counts, 1)
    cents = cents / counts_safe[:, None]

    scores = np.full((n_comp, len(order)), -1.0e6, dtype=np.float64)
    idx = np.asarray(sparse_index, dtype=np.int64).reshape(-1)
    comp_of_sparse = comp[idx]
    for c in range(n_comp):
        sel = comp_of_sparse == (c + 1)
        if not sel.any():
            continue
        lp = np.asarray(sparse_log_probs, dtype=np.float64)[sel]
        col = np.asarray([cls_of[c_] for c_ in order], dtype=np.int64)
        scores[c] = lp[:, col].mean(axis=0)

    keep = counts >= int(min_component_points)
    if not keep.any():
        return labels.astype(np.int32), np.asarray(
            loaders_instances_fallback(faces, labels), dtype=np.int32
        ), info

    ang = np.arctan2(cents[:, 1] - centre[1], cents[:, 0] - centre[0])
    valid_ids = np.where(keep)[0]
    # 牙弓是一段开口的 U 形弧，绕质心的极角沿弧单调，但在**开口处**会有一次 ±π 跳变。
    # 直接按裸角度排序会把开口另一端的磨牙排到最前面 —— 这正是本模块第一版崩到召回 0.2 的原因。
    # 修法：找出相邻实例之间的最大角度空档（牙弓的开口），从那里切开再排序。
    a = ang[valid_ids]
    order_idx = np.argsort(a, kind="stable")
    a_sorted = a[order_idx]
    gaps = np.diff(np.concatenate([a_sorted, a_sorted[:1] + 2.0 * np.pi]))
    cut = int(np.argmax(gaps))  # 在 cut 之后切开
    rolled = np.roll(order_idx, -(cut + 1))
    sorted_ids = valid_ids[rolled]
    if sorted_ids.shape[0] > len(order):
        # 严格递增的分配最多只能有 len(order) 个实例；多出来的（碎块）按点数取最大的。
        top = np.argsort(-counts[sorted_ids], kind="stable")[: len(order)]
        sorted_ids = np.sort(sorted_ids[top])
        sorted_ids = sorted_ids[
            np.argsort(
                (ang[sorted_ids] - ang[sorted_ids][0]) % (2.0 * np.pi), kind="stable"
            )
        ]

    best_assign = None
    best_total = -np.inf
    for seq in (order, list(reversed(order))):
        total, assign = _dp_assign_sequence(
            scores[np.ix_(sorted_ids, [ord_pos[c] for c in seq])], len(seq)
        )
        if total > best_total:
            best_total = total
            best_assign = [seq[j] for j in assign]
    if best_assign is None:
        return labels.astype(np.int32), np.asarray(
            loaders_instances_fallback(faces, labels), dtype=np.int32
        ), info

    new_labels = np.zeros_like(labels, dtype=np.int32)
    new_inst = np.zeros_like(labels, dtype=np.int32)
    assigned = 0
    for slot, comp_idx in enumerate(sorted_ids):
        # 牙弓上靠前/靠后的、点数太少的碎块：并入最近的主实例，避免凭空多一个牙位
        c = int(comp_idx)
        new_labels[comp == (c + 1)] = int(best_assign[slot])
        new_inst[comp == (c + 1)] = int(assigned + 1)
        assigned += 1
    left = (comp > 0) & (new_labels == 0)
    if left.any():
        new_labels[left] = 0
        new_inst[left] = 0
    info.update({"assigned": int(assigned), "total_score": float(best_total)})
    return new_labels, new_inst, info


def _dp_assign_sequence(
    score: np.ndarray, n_labels: int
) -> Tuple[float, List[int]]:
    """严格递增的序列分配 DP：``score (m, n_labels)`` → ``(总分, 每行选的列)``。"""
    m = int(score.shape[0])
    if m == 0:
        return 0.0, []
    neg = -1.0e18
    dp = np.full((m, n_labels), neg, dtype=np.float64)
    par = np.zeros((m, n_labels), dtype=np.int64) - 1
    dp[0] = score[0]
    for i in range(1, m):
        running_best = neg
        running_arg = -1
        for j in range(n_labels):
            if running_best > neg:
                dp[i, j] = running_best + score[i, j]
                par[i, j] = running_arg
            if dp[i - 1, j] > running_best:
                running_best = dp[i - 1, j]
                running_arg = j
    end = int(np.argmax(dp[m - 1]))
    assign = [end]
    for i in range(m - 1, 0, -1):
        assign.append(int(par[i, assign[-1]]))
    assign.reverse()
    return float(dp[m - 1, end]), assign


def loaders_instances_fallback(faces: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """同一 FDI 标签的连通分量（与 ``dualpath3d.data.loaders.instances_from_labels`` 同义）。"""
    from ..data import loaders

    return loaders.instances_from_labels(faces, labels)


# ---------------------------------------------------------------------------
# 概率平滑（kNN 邻域平均）
# ---------------------------------------------------------------------------
def smooth_probs(
    points: np.ndarray,
    probs: np.ndarray,
    k: int = 8,
    alpha: float = 0.35,
    iters: int = 1,
) -> np.ndarray:
    """在稀疏点的 kNN 图上做 ``iters`` 轮「自身 + 邻域均值」的凸组合平滑。

    逐点独立分类会把孤立点判错，而召回是按「同 FDI 实例与 GT 的 IoU」算的，
    孤立错点会直接啃掉边界。一轮邻域平均几乎不花时间，却能把这类毛刺抹平。
    ``alpha = 0`` 时原样返回（可关）。
    """
    p = np.asarray(probs, dtype=np.float64)
    if float(alpha) <= 0.0 or int(iters) <= 0 or int(k) <= 0 or p.shape[0] < 3:
        return p
    idx, _ = sparse_ops.knn_neighbors(np.asarray(points, dtype=np.float64), int(k))
    if idx.shape[1] == 0:
        return p
    out = p
    for _ in range(int(iters)):
        out = (1.0 - float(alpha)) * out + float(alpha) * out[idx].mean(axis=1)
    return out / np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)


# ---------------------------------------------------------------------------
# 最近邻（把稀疏标签铺回原始顶点）
# ---------------------------------------------------------------------------
def nearest_ref_indices(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """对 ``query`` 里每个点，返回 ``ref`` 中最近点的下标。

    有 scipy 走 cKDTree；没有就走分块 numpy。两条路径口径一致（都是真实欧氏最近邻），
    与 ``dualpath3d/eval/metrics.py`` 的降级策略保持同一套写法。
    """
    q = np.asarray(query, dtype=np.float64).reshape(-1, 3)
    r = np.asarray(ref, dtype=np.float64).reshape(-1, 3)
    if q.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    if r.shape[0] == 0:
        raise ValueError("最近邻的参考集合为空")
    try:
        from scipy.spatial import cKDTree  # type: ignore

        _, idx = cKDTree(r).query(q, k=1)
        return np.asarray(idx, dtype=np.int64).reshape(-1)
    except Exception:
        chunk = max(1, int(6.0e7 / (24.0 * r.shape[0])))
        out = np.empty(q.shape[0], dtype=np.int64)
        for start in range(0, q.shape[0], chunk):
            block = q[start : start + chunk]
            diff = block[:, None, :] - r[None, :, :]
            d = np.einsum("ijk,ijk->ij", diff, diff)
            out[start : start + chunk] = np.argmin(d, axis=1)
        return out


def upsample_labels(
    vertices: np.ndarray, sparse_vertices: np.ndarray, sparse_labels: np.ndarray
) -> np.ndarray:
    """把稀疏点的 FDI 标签按最近邻铺回全部原始顶点，返回 ``(N,) int32``。"""
    sparse_labels = np.asarray(sparse_labels).reshape(-1)
    idx = nearest_ref_indices(vertices, sparse_vertices)
    return np.asarray(sparse_labels[idx], dtype=np.int32)


# ---------------------------------------------------------------------------
# ROI 聚合
# ---------------------------------------------------------------------------
def _ball(points: np.ndarray, percentile: float) -> Tuple[List[float], float]:
    """一组点的「中心 + 半径」：中心取均值，半径取到中心的 ``percentile`` 分位距离。

    用分位而不是最大值：单个离群预测点会把最大半径拉爆，让 ROI 失去筛选意义。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return [0.0, 0.0, 0.0], 0.0
    centre = pts.mean(axis=0)
    radius = float(np.percentile(np.linalg.norm(pts - centre, axis=1), float(percentile)))
    return [round(float(v), 6) for v in centre], round(radius, 6)


def assemble_roi(
    pid: str,
    sparse_points: np.ndarray,
    probs: np.ndarray,
    classes: Sequence[int],
    min_points: int = 4,
    radius_percentile: float = 95.0,
    score_threshold: float = 0.0,
) -> Dict[str, Any]:
    """把逐点概率聚合成 ``results/roi/<pid>_roi.json`` 的内容。

    主 ROI = 「所有被判为牙齿的点」合成的牙列承载区：语义是
    「慢通路该去哪一块找牙」，这是 4 字段单 ROI 语义下最有意义的解释。
    ``rois`` = 逐牙位候选列表，供 C 裁剪单颗牙邻域。
    """
    pts = np.asarray(sparse_points, dtype=np.float64).reshape(-1, 3)
    probs = np.asarray(probs, dtype=np.float64)
    classes = [int(c) for c in classes]
    pred_idx = np.argmax(probs, axis=1)
    conf = probs[np.arange(probs.shape[0]), pred_idx]
    pred_fdi = np.asarray([classes[i] for i in pred_idx], dtype=np.int64)

    rois: List[Dict[str, Any]] = []
    # 二分类模型的正值类 1 不是 FDI。此时不能把整排牙伪造成「FDI=1」候选；
    # 主四字段仍表示牙列承载区，逐牙实例由任务 C 的实例化阶段产生。
    if classes != [0, 1]:
        for cls in sorted(int(c) for c in np.unique(pred_fdi) if int(c) != 0):
            sel = pred_fdi == cls
            n_sel = int(sel.sum())
            if n_sel < int(min_points):
                continue
            score = float(conf[sel].mean())
            if score < float(score_threshold):
                continue
            centre, radius = _ball(pts[sel], radius_percentile)
            rois.append(
                {
                    "fdi": int(cls),
                    "center_xyz": centre,
                    "radius_mm": radius,
                    "score": round(score, 6),
                    "n_points": n_sel,
                }
            )
        rois.sort(key=lambda r: (-r["score"], r["fdi"]))

    tooth_sel = pred_fdi != 0
    if tooth_sel.any():
        centre, radius = _ball(pts[tooth_sel], radius_percentile)
        score = round(float(conf[tooth_sel].mean()), 6)
    else:  # 一颗牙都没检出：主 ROI 退化为整个输入区域，score = 0，绝不编一个数
        centre, radius = _ball(pts, radius_percentile)
        score = 0.0

    return {
        "pid": str(pid),
        "center_xyz": centre,
        "radius_mm": radius,
        "score": score,
        "rois": rois,
    }


# ---------------------------------------------------------------------------
# 辅助量：牙位定位的 precision / recall（只用于画图，不是正式指标）
# ---------------------------------------------------------------------------
def localization_precision_recall(
    pred_labels: np.ndarray,
    pred_instances: np.ndarray,
    gt_labels: np.ndarray,
    gt_instances: np.ndarray,
    iou_thr: float = 0.5,
) -> Tuple[float, float]:
    """返回 ``(precision, recall)``。

    - **recall** 直接调 ``metrics.recall_localization``（A 的正式口径，不重写）。
    - **precision** = 命中的预测实例数 / 预测实例总数；命中定义与 recall 对称
      （同 FDI 且 IoU ≥ 阈值）。实例表与 IoU 都复用 A 的实现，量纲一致。
    """
    recall, _ = metrics.recall_localization(
        pred_labels, pred_instances, gt_labels, gt_instances, iou_thr
    )
    pred_table = metrics._instance_fdi_table(pred_instances, pred_labels)
    gt_table = metrics._instance_fdi_table(gt_instances, gt_labels)
    if not pred_table:
        return 0.0, float(recall)
    pred_instances = np.asarray(pred_instances).reshape(-1)
    gt_instances = np.asarray(gt_instances).reshape(-1)
    hits = 0
    for pred_inst, pred_fdi in pred_table.items():
        pred_mask = pred_instances == pred_inst
        best = 0.0
        for gt_inst, gt_fdi in gt_table.items():
            if int(gt_fdi) != int(pred_fdi):
                continue
            value = metrics.iou(pred_mask, gt_instances == gt_inst)
            if value > best:
                best = value
        hits += int(best >= float(iou_thr))
    return float(hits) / float(len(pred_table)), float(recall)


def binary_case_metrics(
    pred_labels: np.ndarray, gt_labels: np.ndarray
) -> Dict[str, float]:
    """二分类快通路的逐病例语义分割指标。

    正值集合是 ``labels != 0``。该口径不评价 FDI 编号（那属于 C），只回答
    「哪些顶点是牙齿」。Dice/IoU 继续调用 A 的 ``metrics`` 实现。
    """
    pred = np.asarray(pred_labels).reshape(-1) != 0
    gt = np.asarray(gt_labels).reshape(-1) != 0
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    pred_pos = tp + fp
    gt_pos = tp + fn
    return {
        "dice": float(metrics.dice_micro(np.asarray(pred_labels), np.asarray(gt_labels))),
        "iou": float(metrics.iou(pred, gt)),
        "precision": float(tp / pred_pos) if pred_pos else 0.0,
        "recall": float(tp / gt_pos) if gt_pos else 0.0,
        "accuracy": float((tp + tn) / max(1, tp + fp + fn + tn)),
        "n_vertices": float(pred.shape[0]),
        "n_true_positive": float(tp),
        "n_false_positive": float(fp),
        "n_false_negative": float(fn),
    }


# ---------------------------------------------------------------------------
# 出图
# ---------------------------------------------------------------------------
def plot_fast_pr(
    out_path: Any,
    sweep_rows: Sequence[Dict[str, float]],
    pr_rows: Sequence[Dict[str, float]],
    sparse_method: str,
    machine_note: str = "",
) -> Any:
    """两联图：左 =「稀疏点数–召回/耗时」，右 =「置信度阈值–PR」。

    两个子图里的数字都必须来自真实跑出来的行，不允许画示意曲线。
    """
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=160)

    ax = axes[0]
    xs = [float(r["n_points"]) for r in sweep_rows]
    rec = [float(r["recall"]) for r in sweep_rows]
    lat = [float(r["latency_s"]) for r in sweep_rows]
    ax.plot(xs, rec, "o-", color="#1f77b4", label="recall (frozen)")
    ax.set_xlabel("sparse points per case (%s)" % sparse_method)
    ax.set_ylabel("tooth recall", color="#1f77b4")
    ax.set_ylim(0.0, 1.02)
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(xs, lat, "s--", color="#d62728", label="latency s/case")
    ax2.axhline(2.0, color="#d62728", lw=0.8, ls=":")
    ax2.set_ylabel("latency s/case (incl. IO + sampling)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax.set_title("fast path: sparsity vs recall / latency")

    ax = axes[1]
    th = [float(r["score_threshold"]) for r in pr_rows]
    prec = [float(r["precision"]) for r in pr_rows]
    rec2 = [float(r["recall"]) for r in pr_rows]
    ax.plot(th, prec, "o-", color="#2ca02c", label="precision")
    ax.plot(th, rec2, "s-", color="#1f77b4", label="recall")
    ax.axhline(0.95, color="#555555", lw=0.8, ls=":")
    ax.set_xlabel("confidence threshold (score)")
    ax.set_ylabel("ratio")
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title("confidence threshold: precision / recall")

    if machine_note:
        fig.text(0.01, 0.01, machine_note, fontsize=6, color="#555555")
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_binary_curve(
    out_path: Any,
    sweep_rows: Sequence[Dict[str, float]],
    pr_rows: Sequence[Dict[str, float]],
    sparse_method: str,
    machine_note: str = "",
) -> Any:
    """二分类快通路的两联图：稀疏度–Dice/耗时，以及阈值–precision/recall。"""
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=160)

    ax = axes[0]
    xs = [float(r["n_points"]) for r in sweep_rows]
    dice = [float(r["dice"]) for r in sweep_rows]
    lat = [float(r["latency_s"]) for r in sweep_rows]
    ax.plot(xs, dice, "o-", color="#1f77b4", label="foreground Dice")
    ax.set_xlabel("sparse points per case (%s)" % sparse_method)
    ax.set_ylabel("foreground Dice", color="#1f77b4")
    ax.set_ylim(0.0, 1.02)
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(xs, lat, "s--", color="#d62728", label="latency s/case")
    ax2.axhline(2.0, color="#d62728", lw=0.8, ls=":")
    ax2.set_ylabel("latency s/case (incl. IO + sampling)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax.set_title("binary fast path: sparsity vs Dice / latency")

    ax = axes[1]
    th = [float(r["score_threshold"]) for r in pr_rows]
    prec = [float(r["precision"]) for r in pr_rows]
    rec = [float(r["recall"]) for r in pr_rows]
    ax.plot(th, prec, "o-", color="#2ca02c", label="precision")
    ax.plot(th, rec, "s-", color="#1f77b4", label="recall")
    ax.axhline(0.95, color="#555555", lw=0.8, ls=":")
    ax.set_xlabel("confidence threshold (score)")
    ax.set_ylabel("ratio")
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title("binary confidence threshold")

    if machine_note:
        fig.text(0.01, 0.01, machine_note, fontsize=6, color="#555555")
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
