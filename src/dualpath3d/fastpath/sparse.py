# -*- coding: utf-8 -*-
"""快通路的稀疏化与稀疏基元（B 负责）。

方案书 4.2 的两条硬约束，本文件逐条落实：

1. **稀疏化二选一**：``voxel``（体素降采样）或 ``fps``（最远点采样）。两条都实现，
   但 ``configs/fastpath.yaml`` 里只有一个默认值；哪个当默认由**实测单例时延**定
   （见 ``scripts/infer_fast.py --bench-sparse``）。
2. **基元只读两类**：快通路只吃「局部梯度幅值」与「局部点密度」。坐标是点云网络的
   必要输入本身，不计入基元；法向、曲率、形状矩、FDI 先验一律**不喂**给快通路
   （那是慢通路的）。

所有采样都返回**原始顶点数组的下标**，不是新造的质心点 —— 这样下游把稀疏标签
铺回原始顶点时，「最近邻」有明确几何含义，且掩膜与 GT 同拓扑。
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = [
    "voxel_downsample_indices",
    "farthest_point_sample_indices",
    "sample_indices",
    "knn_neighbors",
    "local_primitives",
    "local_primitives_from_knn",
    "build_features",
    "set_coords",
]

#: 特征列的固定布局（改这里就必须同步改 build_features 与所有下游）
COORD_SLICE = slice(0, 3)
POLAR_SLICE = slice(3, 6)   # 仅 coord_mode='polar' 时存在


# ---------------------------------------------------------------------------
# kNN：有 scipy 走 cKDTree，没有就走分块 numpy（内存受控）
# ---------------------------------------------------------------------------
def knn_neighbors(points: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """返回每个点的 ``k`` 个最近邻（**不含自身**）的下标与距离。

    与 ``dualpath3d/eval/metrics.py`` 的写法保持一致的思路：两条路径在给定输入上
    必须给出一致结果，保证「干净机器（只有 numpy）」也能复算。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = int(pts.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.int64), np.zeros((0, 0), dtype=np.float64)
    kk = int(max(1, min(int(k), n - 1))) if n > 1 else 0
    if kk == 0:
        return np.zeros((n, 0), dtype=np.int64), np.zeros((n, 0), dtype=np.float64)
    try:
        from scipy.spatial import cKDTree  # type: ignore

        dist, idx = cKDTree(pts).query(pts, k=kk + 1)
        return (
            np.asarray(idx, dtype=np.int64)[:, 1:],
            np.asarray(dist, dtype=np.float64)[:, 1:],
        )
    except Exception:
        chunk = max(1, int(6.0e7 / (24.0 * n)))
        idx_out = np.empty((n, kk), dtype=np.int64)
        dist_out = np.empty((n, kk), dtype=np.float64)
        for start in range(0, n, chunk):
            block = pts[start : start + chunk]
            diff = block[:, None, :] - pts[None, :, :]
            d = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
            order = np.argsort(d, axis=1)[:, : kk + 1]
            for row, cols in enumerate(order):
                keep = [c for c in cols if c != start + row][:kk]
                idx_out[start + row] = keep
                dist_out[start + row] = d[row, keep]
        return idx_out, dist_out


# ---------------------------------------------------------------------------
# 稀疏化（二选一）
# ---------------------------------------------------------------------------
def voxel_downsample_indices(vertices: np.ndarray, voxel_size_mm: float) -> np.ndarray:
    """体素降采样：每个体素取「离体素质心最近的原始顶点」。

    返回原始顶点下标（升序，确定性）。体素不足时原样返回全部顶点。
    """
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    n = int(verts.shape[0])
    size = float(voxel_size_mm)
    if n == 0 or size <= 0:
        return np.arange(n, dtype=np.int64)

    keys = np.floor(verts / size).astype(np.int64)
    # 用「每轴偏移后线性化」得到每行的整数 key，避免 np.unique(axis=0) 的排序开销
    span = (keys.max(axis=0) - keys.min(axis=0) + 1).astype(np.float64)
    lin = (keys - keys.min(axis=0)).astype(np.float64)
    flat = (lin[:, 0] * span[1] + lin[:, 1]) * span[2] + lin[:, 2]
    uniq, inv = np.unique(flat, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)

    order = np.argsort(inv, kind="stable")
    inv_sorted = inv[order]
    boundaries = np.searchsorted(inv_sorted, np.arange(len(uniq) + 1))
    picked = np.empty(len(uniq), dtype=np.int64)
    for g in range(len(uniq)):
        members = order[boundaries[g] : boundaries[g + 1]]
        centre = verts[members].mean(axis=0)
        d = ((verts[members] - centre) ** 2).sum(axis=1)
        picked[g] = members[int(np.argmin(d))]
    return np.sort(picked)


def farthest_point_sample_indices(
    vertices: np.ndarray,
    n_points: int,
    seed: int = 0,
    initial: np.ndarray = None,
) -> np.ndarray:
    """最远点采样：从种子里迭代取离已选集合最远的点。

    起始点由 ``seed`` 决定（``numpy.random.default_rng``，**不能用内置 hash()**，
    它带随机盐会破坏可复现性）。返回原始顶点下标，首元素是起始点。

    ``initial`` 非空时把它当作「已经选好的集合」继续往下选（用于体素口径的点数补齐），
    此时 ``seed`` 不再影响结果，输出确定性。
    """
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    n = int(verts.shape[0])
    want = int(n_points)
    if n == 0 or want >= n:
        return np.arange(n, dtype=np.int64)
    if want <= 0:
        return np.zeros(0, dtype=np.int64)

    if initial is not None and len(initial) > 0:
        seed_set = np.unique(np.asarray(initial, dtype=np.int64).reshape(-1))
        seed_set = seed_set[(seed_set >= 0) & (seed_set < n)]
        if seed_set.shape[0] >= want:
            return seed_set[:want]
        selected = np.empty(want, dtype=np.int64)
        selected[: seed_set.shape[0]] = seed_set
        min_dist = np.full(n, np.inf, dtype=np.float64)
        for v in seed_set:
            diff = verts - verts[v]
            np.minimum(min_dist, np.einsum("ij,ij->i", diff, diff), out=min_dist)
        min_dist[seed_set] = -1.0
        for i in range(seed_set.shape[0], want):
            current = int(np.argmax(min_dist))
            selected[i] = current
            diff = verts - verts[current]
            np.minimum(min_dist, np.einsum("ij,ij->i", diff, diff), out=min_dist)
            min_dist[current] = -1.0
        return selected

    rng = np.random.default_rng(int(seed))
    start = int(rng.integers(0, n))
    selected = np.empty(want, dtype=np.int64)
    min_dist = np.full(n, np.inf, dtype=np.float64)
    current = start
    for i in range(want):
        selected[i] = current
        diff = verts - verts[current]
        d = np.einsum("ij,ij->i", diff, diff)
        np.minimum(min_dist, d, out=min_dist)
        min_dist[current] = -1.0
        current = int(np.argmax(min_dist))
    return selected


def sample_indices(
    vertices: np.ndarray,
    method: str = "fps",
    n_points: int = 2048,
    voxel_size_mm: float = 1.2,
    seed: int = 0,
) -> np.ndarray:
    """按配置二选一：``fps`` 或 ``voxel``。其它取值直接报错，不静默退化。

    **返回的点数固定为 ``n_points``**（当网格顶点数足够时）。本数据集每例顶点数
    3121–4989 不等，若让点数随病例变化，batch 里就拼不出等长张量；而把 ``n_points``
    压到最小病例的顶点数又会白白丢掉大网格的细节。这里的选择是：
    顶点数不足 ``n_points`` 的病例，用**确定性重复**补到 ``n_points``
    （重复点的标签与特征完全一致，对逐点分类无歧义，只是权重略高）。
    """
    key = str(method).strip().lower()
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    n = int(verts.shape[0])
    want = int(n_points)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if want <= 0:
        return np.arange(n, dtype=np.int64)

    if key == "fps":
        picked = farthest_point_sample_indices(verts, want, seed)
    elif key == "voxel":
        picked = voxel_downsample_indices(verts, voxel_size_mm)
        if picked.shape[0] > want:
            # 多了：确定性等步长抽稀（不用随机，保证同输入同输出）
            step = picked.shape[0] / float(want)
            picked = picked[(np.arange(want) * step).astype(np.int64)]
        elif picked.shape[0] < want and picked.shape[0] > 0:
            # 少了：以体素代表点为初始集合，用最远点法继续补到固定点数。
            # 这样两种稀疏化都产出「同样点数」，batch 与网络输入形状一致，
            # 时延对比才是在比稀疏化本身，而不是比张量大小。
            picked = farthest_point_sample_indices(verts, want, seed=seed, initial=picked)
        picked = np.sort(picked)
    else:
        raise ValueError("未知稀疏化方法 %r：只允许 fps / voxel" % (method,))

    if picked.shape[0] == 0:
        return np.arange(min(want, n), dtype=np.int64)
    if picked.shape[0] < want:  # 顶点数本身不足 n_points：确定性重复补齐
        picked = np.resize(picked, want)
    return np.ascontiguousarray(picked[:want], dtype=np.int64)


# ---------------------------------------------------------------------------
# 稀疏基元（只两类）
# ---------------------------------------------------------------------------
def local_primitives_from_knn(
    points: np.ndarray, idx: np.ndarray, dist: np.ndarray, k: int = 16
) -> Tuple[np.ndarray, np.ndarray]:
    """由给定的 kNN 表算两类稀疏基元（把 kNN 计算与基元计算拆开，便于复用同一张表）。

    - ``grad``：**局部梯度幅值**。对该点的 kNN 邻域（含自身）做协方差特征分解，
      取表面变化量 ``λ0 / (λ0+λ1+λ2)``。曲率大的地方（牙尖、牙龈沟）该值大。
    - ``dens``：**局部点密度**。取 kNN 平均距离的倒数，再按中位数归一化，
      因此它是「相对密度」，与网格绝对分辨率无关。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = int(pts.shape[0])
    k = int(min(k, idx.shape[1])) if idx.ndim == 2 and idx.shape[1] else 0
    if n == 0 or k == 0:
        return np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64)[:, :k]
    dist = np.asarray(dist, dtype=np.float64)[:, :k]
    if idx.shape[1] == 0:
        return np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64)

    neigh = pts[idx]                                   # (n, k, 3)
    centred = neigh - neigh.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centred, centred) / float(idx.shape[1])
    eigvals = np.linalg.eigvalsh(cov)                  # 升序 (n, 3)
    eigvals = np.clip(eigvals, 0.0, None)
    total = eigvals.sum(axis=1)
    grad = np.zeros(n, dtype=np.float64)
    nz = total > 1e-12
    grad[nz] = eigvals[nz, 0] / total[nz]

    mean_d = dist.mean(axis=1)
    mean_d = np.where(mean_d > 1e-9, mean_d, 1e-9)
    dens = 1.0 / mean_d
    med = float(np.median(dens))
    dens = dens / (med if med > 1e-12 else 1.0)
    return grad, dens


def local_primitives(points: np.ndarray, k: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """只需两类稀疏基元时的便捷入口（内部自己算 kNN）。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    idx, dist = knn_neighbors(pts, k)
    return local_primitives_from_knn(pts, idx, dist, k)


def build_features(
    vertices: np.ndarray,
    indices: np.ndarray,
    k: int = 16,
    center: np.ndarray = None,
    scale: float = None,
    jaw: float = None,
    local_k: int = 0,
    coord_mode: str = "cartesian",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """把「坐标(+ 极坐标)(+ 两类稀疏基元)(+ 局部邻域偏移)(+ 颌别)」拼成网络输入。

    列顺序：``x, y, z[, r, sinθ, cosθ], grad, dens[, local offsets][, jaw]``。
    坐标按病例质心平移、按最大半径归一化，
    因此网络看到的是**形状**而不是绝对位置与绝对尺寸（跨患者泛化更好）。

    ``coord_mode='polar'`` 时在坐标后追加牙弓平面内的极坐标 ``(r, sinθ, cosθ)``
    （``θ = atan2(y, x)``）。**这是坐标本身的一种无量纲重参数化，信息量不超过坐标**：
    牙列是一条 U 形弧，沿弧的顺序与 FDI 顺序单调对应，而 ``(x, y)`` 到 FDI 是一个
    很别扭的函数（相邻牙位在 (x, y) 上不单调）。换到极角后，「牙位是极角的单调函数」
    这件事对网络几乎免费，直接治「整条牙弓被平移一颗牙」这类系统错位。
    用 ``sin/cos`` 而不是裸角度，是为了避开 ``±π`` 处的跳变。

    ``local_k`` > 0 时追加「最近 ``local_k`` 个邻居相对自身的偏移（已按尺度归一化）」
    —— 这是标准点云局部聚合算子（PointNet++ / DGCNN 一类）的输入形式，用来补上
    逐点 MLP 看不到的**局部形状**；它不是新增基元类别，仍是同一个点云的邻域信息。

    ``jaw`` 给定时追加一列「上/下颌指示」（1.0 上、0.0 下、0.5 未知）。
    为什么要它：本数据集的上下颌扫描 **x 轴方向相反**（实测：上颌 FDI 16 在 x≈+0.45、
    下颌 FDI 36 在 x≈+0.45），同一个坐标 x 在上下颌指向的牙位象限不同。临床流程里
    「这次扫的是上颌还是下颌」本来就是已知的输入条件，因此它是一个正当的
    **条件变量**，不是标签泄漏；不加它模型必须先从几何反推颌别，白白浪费容量。
    """
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    pts = verts[idx]
    if center is None:
        center = pts.mean(axis=0)
    center = np.asarray(center, dtype=np.float64).reshape(3)
    if scale is None:
        scale = float(np.linalg.norm(pts - center, axis=1).max())
    scale = float(scale) if float(scale) > 1e-9 else 1.0

    coords = (pts - center) / scale
    nb_idx, nb_dist = knn_neighbors(pts, max(int(k), int(local_k)))
    grad, dens = local_primitives_from_knn(pts, nb_idx, nb_dist, k)
    cols = [coords]
    if str(coord_mode).strip().lower() == "polar":
        theta = np.arctan2(coords[:, 1], coords[:, 0])
        radius = np.linalg.norm(coords[:, :2], axis=1)
        cols.append(
            np.stack([radius, np.sin(theta), np.cos(theta)], axis=1)
        )
    cols.extend([grad[:, None], dens[:, None]])
    if int(local_k) > 0 and nb_idx.shape[1] > 0:
        kk = min(int(local_k), int(nb_idx.shape[1]))
        offs = (pts[nb_idx[:, :kk]] - pts[:, None, :]) / scale
        cols.append(offs.reshape(pts.shape[0], kk * 3))
    if jaw is not None:
        cols.append(np.full((pts.shape[0], 1), float(jaw), dtype=np.float64))
    feat = np.concatenate(cols, axis=1).astype(np.float32)
    return feat, center, scale


def set_coords(feat: np.ndarray, coords: np.ndarray, polar: bool = False) -> None:
    """**就地**改写 ``feat`` 的坐标列；带极坐标列时一并重算，避免两者失配。

    增强与测试时增强都会旋转/缩放坐标。极坐标是坐标的函数，坐标一动它就必须跟着动 ——
    忘了重算会让网络同时收到「两套互相矛盾的坐标」，这种 bug 不会报错，只会悄悄掉点。
    """
    c = np.asarray(coords, dtype=np.float64)
    feat[:, COORD_SLICE] = c.astype(feat.dtype)
    if bool(polar):
        theta = np.arctan2(c[:, 1], c[:, 0])
        radius = np.linalg.norm(c[:, :2], axis=1)
        polar_cols = np.stack([radius, np.sin(theta), np.cos(theta)], axis=1)
        feat[:, POLAR_SLICE] = polar_cols.astype(feat.dtype)
