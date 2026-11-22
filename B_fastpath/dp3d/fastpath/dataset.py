# -*- coding: utf-8 -*-
"""快通路的数据装配（B 负责）：标签空间、稀疏样本缓存、三维增强。

三件容易写错、所以集中在这里的事：

1. **标签空间不写死**。类 0 是牙龈/背景，其余是 FDI 牙位码。默认按**整个数据集**
   （``data/processed`` 里实际出现过的 FDI）定义标签空间，而不是按训练划分 ——
   理由写在 ``docs/fastpath.md``：FDI 码是数据集的属性，不是划分的属性；
   冻结集里出现的第三磨牙 28 / 38 / 48 在训练划分里一颗都没有，若按划分定义，
   模型在结构上就不可能预测它们（不是学不会，是没这个输出位），这是不公平的。
   按数据集定义只是让模型「有机会」预测，学不到照样会漏，报告里单列该子集召回。

2. **稀疏下标的缓存**。稀疏化是 CPU 上最贵的一步，训练时每轮重算纯属浪费；
   每种 (method, n_points, seed) 组合只算一次，之后复用。

3. **增强只做一套**（三周口径，不做多套增强的消融）：绕牙弓法向旋转 + 尺度抖动 +
   坐标高斯抖动。牙弓法向取点云协方差最小特征值方向，因此旋转是「沿牙弓滑动」，
   而不是把牙齿翻出牙弓平面这种非物理变换。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import DATA_DIR, repo_path
from ..data import loaders
from . import sparse as sparse_ops

__all__ = [
    "discover_label_space",
    "label_space_from_pids",
    "FastPathCache",
    "augment_features",
    "augment_sample",
    "mirror_fdi",
    "mirror_class_map",
    "class_weights",
]


# ---------------------------------------------------------------------------
# 标签空间
# ---------------------------------------------------------------------------
def _fdi_in_pid(pid: str, processed_dir: Optional[Path] = None) -> List[int]:
    labels = loaders.load_labels(pid, processed_dir)
    return sorted(int(c) for c in np.unique(labels) if int(c) != 0)


def label_space_from_pids(
    pids: Sequence[str],
    processed_dir: Optional[Path] = None,
    task: str = "fdi",
) -> List[int]:
    """由病例集合构造标签空间。

    ``task=fdi`` 返回 ``[0] + 出现过的 FDI``；``task=binary`` 返回 ``[0, 1]``，
    其中所有非零 FDI 统一映射为牙齿前景 1。二分类是任务 B 升级后的正式形态：
    快通路只负责牙齿/牙龈语义分割，逐实例化与 FDI 编号交给任务 C。
    """
    mode = str(task).strip().lower()
    if mode not in ("fdi", "binary"):
        raise ValueError("task 只允许 fdi / binary，实际 %r" % task)
    if mode == "binary":
        return [0, 1]
    found = set()
    for pid in pids:
        found.update(_fdi_in_pid(pid, processed_dir))
    return [0] + sorted(found)


def discover_label_space(
    label_space: str = "dataset",
    train_pids: Optional[Sequence[str]] = None,
    task: str = "fdi",
) -> List[int]:
    """按配置决定标签空间来源。

    - ``dataset``（默认）：整个 ``data/processed`` 出现过的 FDI；
    - ``split``：只用训练划分出现过的 FDI（会对冻结集里的第三磨牙形成结构性漏检）。
    """
    mode = str(task).strip().lower()
    if mode not in ("fdi", "binary"):
        raise ValueError("task 只允许 fdi / binary，实际 %r" % task)
    if mode == "binary":
        return [0, 1]
    root = DATA_DIR / "processed"
    if str(label_space).strip().lower() == "split":
        if not train_pids:
            raise ValueError("label_space=split 时必须给出 train_pids")
        return label_space_from_pids(train_pids, root, task=mode)
    return label_space_from_pids(loaders.list_pids(root), root, task=mode)


# ---------------------------------------------------------------------------
# 稀疏样本缓存 + 增强
# ---------------------------------------------------------------------------
class FastPathCache:
    """把「读网格 → 稀疏化 → 两类基元」的结果按 pid 缓存在内存里。

    缓存内容（每例）：

    - ``indices``     稀疏点的原始顶点下标（M,）
    - ``feat``        网络输入（M, 5）：归一化坐标 + 局部梯度 + 点密度
    - ``y``           稀疏点的 GT FDI 标签（M,）
    - ``arch_normal`` 归一化坐标下的牙弓法向（增强时绕它旋转）
    - ``n_vertices``  原始顶点数
    """

    def __init__(
        self,
        classes: Sequence[int],
        method: str = "fps",
        n_points: int = 2048,
        voxel_size_mm: float = 1.2,
        k_neighbors: int = 16,
        seed: int = 0,
        use_jaw: bool = True,
        local_k: int = 0,
        graph_k: int = 12,
        coord_mode: str = "cartesian",
        task: str = "fdi",
    ) -> None:
        self.classes = [int(c) for c in classes]
        self.class_of = {int(c): i for i, c in enumerate(self.classes)}
        self.method = str(method)
        self.n_points = int(n_points)
        self.voxel_size_mm = float(voxel_size_mm)
        self.k_neighbors = int(k_neighbors)
        self.seed = int(seed)
        self.use_jaw = bool(use_jaw)
        self.local_k = int(local_k)
        self.graph_k = int(graph_k)
        self.coord_mode = str(coord_mode)
        self.task = str(task).strip().lower()
        if self.task not in ("fdi", "binary"):
            raise ValueError("task 只允许 fdi / binary，实际 %r" % task)
        self._cache: Dict[str, Dict[str, Any]] = {}

    # -- 单例装配 ---------------------------------------------------------
    def build(self, pid: str) -> Dict[str, Any]:
        if pid in self._cache:
            return self._cache[pid]
        mesh = loaders.load_mesh(pid)
        indices = sparse_ops.sample_indices(
            mesh.vertices,
            method=self.method,
            n_points=self.n_points,
            voxel_size_mm=self.voxel_size_mm,
            # 每例给一个稳定的起始点：seed 只影响最远点采样的起点，不引入随机性
            seed=self.seed + crc32_pid(pid),
        )
        feat, center, scale = sparse_ops.build_features(
            mesh.vertices,
            indices,
            k=self.k_neighbors,
            jaw=(jaw_flag(pid) if self.use_jaw else None),
            local_k=self.local_k,
            coord_mode=self.coord_mode,
        )
        # 样本点的标签映射到类别下标；出现未登记 FDI 时直接报错，不静默丢点
        raw = np.asarray(mesh.labels, dtype=np.int64)[indices]
        if self.task == "binary":
            y = (raw != 0).astype(np.int64)
        else:
            unknown = sorted({int(v) for v in raw if int(v) not in self.class_of})
            if unknown:
                raise ValueError(
                    "病例 %s 的稀疏点里出现标签空间外的 FDI %s；"
                    "标签空间应由 data/processed 统计得到（见 discover_label_space）"
                    % (pid, unknown)
                )
            y = np.asarray([self.class_of[int(v)] for v in raw], dtype=np.int64)

        pts = np.asarray(feat[:, :3], dtype=np.float64)
        # 稀疏点固定后 kNN 图也固定：一次性算好存下来，网络里不再构图
        nb_idx, _ = sparse_ops.knn_neighbors(pts, self.graph_k)
        if nb_idx.shape[1] < self.graph_k:  # 点数少于 k 时补齐（极少见），保证形状固定
            pad = np.repeat(nb_idx[:, -1:], self.graph_k - nb_idx.shape[1], axis=1)
            nb_idx = np.concatenate([nb_idx, pad], axis=1)
        item_nb = np.ascontiguousarray(nb_idx, dtype=np.int64)
        cov = np.cov(pts.T) if pts.shape[0] > 3 else np.eye(3)
        normal = np.linalg.eigh(cov)[1][:, 0]
        normal = normal / (np.linalg.norm(normal) + 1e-12)

        item = {
            "pid": pid,
            "indices": indices,
            "feat": feat,
            "y": y,
            "nb": item_nb,
            "arch_normal": normal.astype(np.float64),
            "center": np.asarray(center, dtype=np.float64),
            "scale": float(scale),
            "n_vertices": int(mesh.vertices.shape[0]),
        }
        self._cache[pid] = item
        return item

    def prepare(self, pids: Sequence[str]) -> List[Dict[str, Any]]:
        return [self.build(pid) for pid in pids]


def crc32_pid(pid: str) -> int:
    """由 pid 派生一个稳定的整数种子。

    与 A 的 ``pid_seed`` 同因：**不能用内置 hash()**，它带随机盐，
    换个进程就变，会破坏「同输入同输出」的可复现性。
    """
    import zlib

    return int(zlib.crc32(str(pid).encode("utf-8")) % 100000)


def jaw_flag(pid: str) -> float:
    """从病例号末段取「上/下颌」指示：``_upper`` → 1.0，``_lower`` → 0.0，其余 0.5。

    A 的 ``data/processed`` 病例号固定形如 ``<患者号>_upper`` / ``<患者号>_lower``
    （``data/splits/patient_split.json`` 的键即此），所以这不是猜的。
    实测不到时不猜一个硬值，用 0.5 表示「未知」，让模型自己退化。
    """
    name = str(pid).lower()
    if name.endswith("_upper") or name.endswith("upper"):
        return 1.0
    if name.endswith("_lower") or name.endswith("lower"):
        return 0.0
    return 0.5


def augment_features(
    feat: np.ndarray,
    arch_normal: np.ndarray,
    rng: np.random.Generator,
    rot_deg: float = 15.0,
    scale_lo: float = 0.95,
    scale_hi: float = 1.05,
    noise: float = 0.01,
    polar: bool = False,
) -> np.ndarray:
    """对归一化坐标施加「一套」三维增强；梯度与密度两列不动（它们是旋转不变量）。

    - 绕牙弓法向旋转 ±``rot_deg``：对应「同一牙弓上牙齿排列略有差异」；
    - 全局尺度抖动：对应患者牙弓大小差异；
    - 坐标高斯抖动：模拟口扫网格的采样噪声。
    """
    out = np.array(feat, dtype=np.float32, copy=True)
    coords = out[:, :3].astype(np.float64)
    normal = np.asarray(arch_normal, dtype=np.float64).reshape(3)
    normal = normal / (np.linalg.norm(normal) + 1e-12)
    theta = float(rng.uniform(-rot_deg, rot_deg)) * np.pi / 180.0
    k = np.array(
        [
            [0.0, -normal[2], normal[1]],
            [normal[2], 0.0, -normal[0]],
            [-normal[1], normal[0], 0.0],
        ]
    )
    rot = np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)
    coords = coords @ rot.T
    coords = coords * float(rng.uniform(scale_lo, scale_hi))
    if noise > 0:
        coords += rng.normal(0.0, float(noise), size=coords.shape)
    sparse_ops.set_coords(out, coords, polar=polar)
    return out


def class_weights(
    items: Sequence[Dict[str, Any]], n_classes: int
) -> np.ndarray:
    """反频次类别权重（``1/sqrt(n)`` 再归一化到均值 1），抑制背景与缺牙带来的失衡。

    **训练集里一次都没出现过的类别权重必须置 0**：否则在标签平滑下，
    模型会被推着去预测那些「永远不会是正确答案」的类别（本数据集里就是冻结集才有的
    第三磨牙 28/38/48），纯属自伤。
    """
    counts = np.zeros(int(n_classes), dtype=np.float64)
    for item in items:
        for c in item["y"]:
            counts[int(c)] += 1.0
    present = counts > 0
    w = np.zeros(int(n_classes), dtype=np.float64)
    w[present] = 1.0 / np.sqrt(counts[present])
    w[present] = w[present] / w[present].mean()
    return w.astype(np.float32)


# ---------------------------------------------------------------------------
# 左右镜像增强（标签同步交换象限）
# ---------------------------------------------------------------------------
def mirror_fdi(fdi: int) -> int:
    """FDI 的左右镜像映射：``1x↔2x``、``3x↔4x``，牙龈 0 不变。

    牙列左右是对称的，把 x 反号再按这个表交换象限，得到的仍是一份合法的
    「同一个牙列，只是镜像了」的样本。用它做增强等于**把训练集翻倍**，
    而且直接治「左半边学得像、右半边学不像」这类偏侧问题。
    """
    f = int(fdi)
    q, t = f // 10, f % 10
    if q == 0:
        return 0
    return {1: 2, 2: 1, 3: 4, 4: 3}.get(q, q) * 10 + t


def mirror_class_map(classes: Sequence[int]) -> np.ndarray:
    """类别下标的镜像映射：``out[i]`` = 「镜像后应为类别 i 的那个原类别」的下标。

    用法：镜像输入的预测概率 ``q`` 要换回原标签空间时，取 ``p = q[map]``。
    """
    cls = [int(c) for c in classes]
    pos = {c: i for i, c in enumerate(cls)}
    out = np.arange(len(cls), dtype=np.int64)
    for i, c in enumerate(cls):
        out[i] = pos.get(mirror_fdi(c), i)
    return out


def augment_sample(
    feat: np.ndarray,
    y: np.ndarray,
    arch_normal: np.ndarray,
    rng: np.random.Generator,
    classes: Sequence[int],
    rot_deg: float = 10.0,
    scale_lo: float = 0.9,
    scale_hi: float = 1.1,
    noise: float = 0.012,
    mirror: bool = True,
    polar: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """一套几何增强 + 左右镜像；镜像时标签同步交换象限，保证标签仍然正确。

    返回 ``(feat, y)``；``y`` 已在镜像时重映射。
    """
    out = augment_features(
        feat, arch_normal, rng,
        rot_deg=rot_deg, scale_lo=scale_lo, scale_hi=scale_hi, noise=noise, polar=polar,
    )
    labels = np.array(y, dtype=np.int64, copy=True)
    if bool(mirror) and float(rng.random()) < 0.5:
        coords = np.array(out[:, :3], dtype=np.float64, copy=True)
        coords[:, 0] = -coords[:, 0]
        sparse_ops.set_coords(out, coords, polar=polar)
        labels = mirror_class_map(classes)[labels]
    return out, labels
