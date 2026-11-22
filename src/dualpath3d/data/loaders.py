# -*- coding: utf-8 -*-
"""三维牙颌数据的统一读取接口（A 负责）。

对外唯一读取入口是 :func:`load_mesh`，返回 :class:`Mesh`::

    vertices  (N, 3) float32   顶点坐标，单位 mm
    faces     (M, 3) int32     三角面片，0 基索引
    labels    (N,)   int32     逐顶点 FDI 牙位编码；0 = 牙龈 / 背景
    instances (N,)   int32     逐顶点牙齿实例号；0 = 背景（HD95 按实例配对）

数据分层（见《04_分工与交付全流程.md》「数据与模型权重存放路径」行）::

    data/raw/        官方原样下载物，只读不改
    data/interim/    清洗中间态
    data/processed/  统一格式 <pid>.npz（load_mesh 直接读这一层）
    data/splits/     patient_split.json 与 frozen_testset.csv

``data/processed/<pid>.npz`` 由 ``scripts/prepare_data.py`` 产出，四个数组键固定为
``vertices`` / ``faces`` / ``labels`` / ``instances``。

未核实项（W1 第一天必须确认，见 ``docs/go_nogo_data.md``）
----------------------------------------------------------
D1 Teeth3DS 官方原始包的目录结构与标签文件名**尚未实测**（OSF 通道当时未打开）。
因此 :func:`read_raw_mesh` 写成容错解析：同时接受 ``.obj`` / ``.ply`` / ``.npz``
三种网格与 ``.json`` / ``.txt`` 两种侧车标签，并把所有「猜出来的假设」写进
返回值的 ``warnings``。实测拿到真包后按真实结构收紧，在此之前不得把 raw 侧
解析结果当作最终口径。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import DATA_DIR, RESULTS_DIR, ensure_dir, read_json, repo_path

# ---------------------------------------------------------------------------
# FDI 牙位编码：11–18 / 21–28 / 31–38 / 41–48，0 保留给牙龈与背景
# ---------------------------------------------------------------------------
FDI_VALID: Tuple[int, ...] = tuple(
    [10 * q + p for q in (1, 2, 3, 4) for p in range(1, 9)]
)

_PROCESSED_SUFFIX = ".npz"
_MESH_SUFFIXES = (".obj", ".ply", ".npz")
_LABEL_JSON_SUFFIXES = (".json", "_seg.json", ".labels.json", "_label.json")
_LABEL_TXT_SUFFIXES = (".txt", "_seg.txt", ".labels.txt")
_LABEL_KEYS_INSTANCE = ("instances", "instance", "seg", "segmentation", "vertex_instance")
_LABEL_KEYS_FDI = ("labels", "label", "fdi", "vertex_labels")


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class Mesh:
    """一个病例的三维网格与其逐顶点标签。"""

    pid: str
    vertices: np.ndarray
    faces: np.ndarray
    labels: np.ndarray
    instances: np.ndarray
    source: str = "processed"
    path: Optional[Path] = None
    warnings: List[str] = field(default_factory=list)

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    def fdi_classes(self) -> List[int]:
        return sorted(int(c) for c in np.unique(self.labels) if int(c) != 0)

    def instance_table(self) -> Dict[int, int]:
        """实例号 -> FDI 牙位（按该实例内顶点标签的众数，确定性）。"""
        table: Dict[int, int] = {}
        for inst in np.unique(self.instances):
            inst = int(inst)
            if inst == 0:
                continue
            mask = self.instances == inst
            vals, counts = np.unique(self.labels[mask], return_counts=True)
            table[inst] = int(vals[int(np.argmax(counts))])
        return table

    def summary(self) -> Dict[str, Any]:
        return {
            "pid": self.pid,
            "n_vertices": self.n_vertices,
            "n_faces": self.n_faces,
            "n_teeth_instances": int(len([i for i in np.unique(self.instances) if i != 0])),
            "n_fdi_classes": len(self.fdi_classes()),
            "n_labeled_vertices": int(np.count_nonzero(self.labels)),
            "source": self.source,
            "path": str(self.path) if self.path else None,
        }

    def __repr__(self) -> str:  # pragma: no cover - 仅调试用
        return "Mesh(pid=%r, V=%d, F=%d, teeth=%d, classes=%d)" % (
            self.pid,
            self.n_vertices,
            self.n_faces,
            self.summary()["n_teeth_instances"],
            len(self.fdi_classes()),
        )


# ---------------------------------------------------------------------------
# 路径解析
# ---------------------------------------------------------------------------
def processed_dir(root: Any = None) -> Path:
    return Path(root) if root else (DATA_DIR / "processed")


def _processed_path(pid: str, root: Any = None) -> Path:
    return processed_dir(root) / ("%s%s" % (pid, _PROCESSED_SUFFIX))


def list_pids(root: Any = None) -> List[str]:
    """列出 data/processed 下已有的病例号（按名称排序，确定性）。"""
    d = processed_dir(root)
    if not d.exists():
        return []
    return sorted(p.name[: -len(_PROCESSED_SUFFIX)] for p in d.glob("*" + _PROCESSED_SUFFIX))


# ---------------------------------------------------------------------------
# 主读取入口
# ---------------------------------------------------------------------------
def load_mesh(pid: str, root: Any = None) -> Mesh:
    """读一个病例的统一格式网格。

    返回 :class:`Mesh`（顶点 / 面片 / 逐顶点 FDI 标签 / 逐顶点实例号）。
    文件不存在时报错并直接给出下一步该跑什么，不静默返回空数据。
    """
    path = _processed_path(pid, root)
    if not path.exists():
        raise FileNotFoundError(
            "找不到处理后的网格: %s\n"
            "请先执行: python scripts/prepare_data.py --config configs/data.yaml\n"
            "（data/processed/ 由 prepare_data.py 产出，不要手改）" % path
        )
    with np.load(path) as npz:
        vertices = np.ascontiguousarray(npz["vertices"], dtype=np.float32)
        faces = np.ascontiguousarray(npz["faces"], dtype=np.int32)
        labels = np.ascontiguousarray(npz["labels"], dtype=np.int32)
        if "instances" in npz.files:
            instances = np.ascontiguousarray(npz["instances"], dtype=np.int32)
        else:
            instances = instances_from_labels(faces, labels)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("%s: vertices 形状应为 (N,3)，实际 %s" % (path, vertices.shape))
    if labels.shape[0] != vertices.shape[0]:
        raise ValueError(
            "%s: labels 长度 %d 与顶点数 %d 不一致（逐顶点标签必须逐点对齐）"
            % (path, labels.shape[0], vertices.shape[0])
        )
    return Mesh(
        pid=pid,
        vertices=vertices,
        faces=faces,
        labels=labels,
        instances=instances,
        source="processed",
        path=path,
    )


def load_labels(pid: str, root: Any = None) -> np.ndarray:
    """只要逐顶点 FDI 标签时用这个，避免重复解包整个网格。"""
    return load_mesh(pid, root).labels


def load_instances(pid: str, root: Any = None) -> np.ndarray:
    return load_mesh(pid, root).instances


# ---------------------------------------------------------------------------
# 实例推导：同一 FDI 标签的连通分量（预测侧通常只给逐顶点标签，实例要现推）
# ---------------------------------------------------------------------------
def instances_from_labels(faces: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """由「面片 + 逐顶点标签」推出牙齿实例号。

    规则：只在同一非零 FDI 标签的相邻顶点之间连边，取连通分量；
    实例号按顶点下标首次出现的顺序从 1 递增编号，保证可复现。
    该实现不依赖 scipy / trimesh，纯 numpy + 并查集。
    """
    labels = np.asarray(labels).reshape(-1)
    faces = np.asarray(faces)
    n = int(labels.shape[0])
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)  # 固定以小编号做根，结果确定

    if faces.ndim == 2 and faces.shape[1] >= 3:
        for tri in faces[:, :3]:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            la, lb, lc = int(labels[a]), int(labels[b]), int(labels[c])
            if la != 0 and lb == la:
                union(a, b)
            if la != 0 and lc == la:
                union(a, c)
            if lb != 0 and lc == lb:
                union(b, c)

    out = np.zeros(n, dtype=np.int32)
    seen: Dict[int, int] = {}
    for i in range(n):
        if labels[i] == 0:
            continue
        r = find(i)
        if r not in seen:
            seen[r] = len(seen) + 1
        out[i] = seen[r]
    return out


def validate_fdi(labels: np.ndarray) -> Dict[str, Any]:
    """FDI 合法性检查：有无越界编码、覆盖几颗牙、背景占比。"""
    labels = np.asarray(labels).reshape(-1)
    valid = set(FDI_VALID)
    nonzero = labels[labels != 0]
    classes = sorted(int(c) for c in np.unique(nonzero))
    unknown = sorted(int(c) for c in np.unique(nonzero) if int(c) not in valid)
    return {
        "n_vertices": int(labels.shape[0]),
        "n_labeled_vertices": int(nonzero.shape[0]),
        "n_background_vertices": int(labels.shape[0] - nonzero.shape[0]),
        "n_fdi_classes": len(classes),
        "fdi_classes": classes,
        "unknown_codes": unknown,
        "ok": len(unknown) == 0,
    }


# ---------------------------------------------------------------------------
# 划分与冻结测试集
# ---------------------------------------------------------------------------
def load_patient_split(splits_file: Any = None) -> Dict[str, Any]:
    path = Path(splits_file) if splits_file else (DATA_DIR / "splits" / "patient_split.json")
    if not path.exists():
        raise FileNotFoundError(
            "找不到划分文件: %s\n先跑 python scripts/prepare_data.py --config configs/data.yaml" % path
        )
    return read_json(path)


def load_split(name: str = "train", splits_file: Any = None) -> List[str]:
    """按划分名取病例号列表；frozen 与 frozen_test 视为同一个划分。"""
    key = "frozen_test" if name in ("frozen", "frozen_test", "frozen_testset") else name
    split = load_patient_split(splits_file)
    if key not in split:
        raise KeyError(
            "划分 %r 不存在；%s 里可用的键: %s" % (name, "patient_split.json", sorted(split.keys()))
        )
    return list(split[key])


def load_frozen_testset(frozen_csv: Any = None) -> List[Dict[str, Any]]:
    """读冻结测试集清单（frozen_testset.csv）。只有进这个清单的结果才允许写进报告。"""
    path = Path(frozen_csv) if frozen_csv else (DATA_DIR / "splits" / "frozen_testset.csv")
    if not path.exists():
        raise FileNotFoundError(
            "找不到冻结测试集清单: %s\n先跑 python scripts/prepare_data.py --config configs/data.yaml" % path
        )
    import csv

    with open(path, "r", encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


# ---------------------------------------------------------------------------
# 上下游交换文件（B / C / D 与 A 之间的固定契约）
# ---------------------------------------------------------------------------
def load_roi(pid: str, results_root: Any = None) -> Dict[str, Any]:
    """读 B 的快通路输出 results/roi/<pid>_roi.json（字段固定 pid/center_xyz/radius_mm/score）。"""
    base = Path(results_root) if results_root else RESULTS_DIR
    path = base / "roi" / ("%s_roi.json" % pid)
    if not path.exists():
        raise FileNotFoundError("找不到快通路输出: %s" % path)
    return read_json(path)


def load_mask(pid: str, pred_root: Any = None) -> Tuple[np.ndarray, np.ndarray]:
    """读预测的逐顶点标签。

    优先按结果目录里的 ``<pid>_mask.npz`` 找（C 的输出路径），找不到时再在
    同目录下按 ``*.npz`` 模糊匹配。返回 ``(labels, instances)``；npz 里没有
    ``instances`` 时由面片 + 标签现推。
    """
    base = Path(pred_root) if pred_root else (RESULTS_DIR / "mask")
    candidates = [base / ("%s_mask.npz" % pid), base / ("%s.npz" % pid)]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        hits = sorted(base.rglob("%s*.npz" % pid)) if base.exists() else []
        path = hits[0] if hits else None
    if path is None:
        raise FileNotFoundError("在 %s 下找不到病例 %s 的预测 npz" % (base, pid))
    with np.load(path) as npz:
        labels = np.ascontiguousarray(npz["labels"], dtype=np.int32)
        if "instances" in npz.files:
            instances = np.ascontiguousarray(npz["instances"], dtype=np.int32)
        else:
            instances = None
    return labels, instances


def load_measure(pid: str, results_root: Any = None) -> Dict[str, Any]:
    base = Path(results_root) if results_root else RESULTS_DIR
    path = base / "measure" / ("%s_measure.json" % pid)
    if not path.exists():
        raise FileNotFoundError("找不到几何测量结果: %s" % path)
    return read_json(path)


# ---------------------------------------------------------------------------
# raw 侧容错解析（未核实结构，仅供 W1 第一天实测后收紧）
# ---------------------------------------------------------------------------
def discover_raw_pairs(raw_dir: Any) -> Dict[str, Dict[str, Any]]:
    """扫 raw 目录，把「网格文件 + 可能的侧车标签文件」按 pid 配对。

    返回 ``{pid: {"mesh": Path, "labels": Path|None}}``，按 pid 排序。
    """
    raw_dir = Path(raw_dir)
    found: Dict[str, Dict[str, Any]] = {}
    if not raw_dir.exists():
        return found
    for mesh_path in sorted(raw_dir.rglob("*")):
        if not mesh_path.is_file() or mesh_path.suffix.lower() not in _MESH_SUFFIXES:
            continue
        pid = mesh_path.stem
        label_path = None
        for suffix in _LABEL_JSON_SUFFIXES + _LABEL_TXT_SUFFIXES:
            cand = mesh_path.with_name(pid + suffix)
            if cand.exists():
                label_path = cand
                break
        found[pid] = {"mesh": mesh_path, "labels": label_path}
    return found


def read_raw_mesh(
    mesh_path: Any, label_path: Any = None, pid: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """读原始网格与侧车标签，返回 ``(vertices, faces, labels, instances, warnings)``。

    这是**容错**解析，不是官方格式的权威实现：官方包拿到前，任何「猜出来的
    假设」都会进 warnings，并由 prepare_data.py 写进日志。
    """
    warnings: List[str] = []
    mesh_path = Path(mesh_path)
    pid = pid or mesh_path.stem
    suffix = mesh_path.suffix.lower()

    if suffix == ".npz":
        with np.load(mesh_path) as npz:
            vertices = np.asarray(npz["vertices"], dtype=np.float32)
            faces = np.asarray(npz.get("faces", np.zeros((0, 3))), dtype=np.int32)
            labels = np.asarray(npz.get("labels", np.zeros(vertices.shape[0])), dtype=np.int32)
            instances = np.asarray(
                npz.get("instances", np.zeros(vertices.shape[0])), dtype=np.int32
            )
        return vertices, faces, labels, instances, warnings

    if suffix == ".obj":
        vertices, faces = _read_obj(mesh_path)
    elif suffix == ".ply":
        vertices, faces, ply_warnings = _read_ply_ascii(mesh_path)
        warnings.extend(ply_warnings)
    else:
        raise ValueError("%s: 不支持的网格后缀 %s" % (mesh_path, suffix))

    n = int(vertices.shape[0])
    labels = np.zeros(n, dtype=np.int32)
    instances = np.zeros(n, dtype=np.int32)

    if label_path is None:
        label_path = _guess_label_path(mesh_path)
    if label_path is None:
        warnings.append(
            "%s: 未找到侧车标签文件，labels/instances 全为 0（该病例只能做链路验证，不能算指标）" % pid
        )
        return vertices, faces, labels, instances, warnings

    label_path = Path(label_path)
    if label_path.suffix.lower() == ".json":
        labels, instances, jw = _read_label_json(label_path, n)
        warnings.extend(jw)
    else:
        instances, tw = _read_label_txt(label_path, n)
        warnings.extend(tw)

    if np.count_nonzero(instances) and not np.count_nonzero(labels):
        warnings.append(
            "%s: 侧车只给到实例号、没有 FDI 映射；FDI 标签留空，牙位级指标（TIR/召回）算不了" % pid
        )
        instances = np.zeros(n, dtype=np.int32)  # 没有 FDI 的实例无法参与牙位配对
    if np.count_nonzero(labels) and not np.count_nonzero(instances):
        instances = instances_from_labels(faces, labels)
        warnings.append("%s: 侧车只给到 FDI 标签，实例号由连通分量现推（口径见 metrics.py）" % pid)
    return vertices, faces, labels, instances, warnings


def _guess_label_path(mesh_path: Path) -> Optional[Path]:
    for suffix in _LABEL_JSON_SUFFIXES + _LABEL_TXT_SUFFIXES:
        cand = mesh_path.with_name(mesh_path.stem + suffix)
        if cand.exists():
            return cand
    return None


def _read_obj(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                idx = []
                for token in line.split()[1:]:
                    token = token.split("/")[0]
                    if not token:
                        continue
                    i = int(token)
                    # obj 是 1 基索引；负值表示相对当前已读顶点数的偏移
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                # 多边形面按扇形三角化。官方数据是三角面，但遇到四边形/多边形
                # 只取前 3 个顶点会静默丢面、把网格读坏，所以这里要忠实展开。
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.int32).reshape(-1, 3),
    )


def _read_ply_ascii(path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    warnings: List[str] = []
    with open(path, "rb") as fh:
        head = fh.read(2048).decode("ascii", errors="replace")
    if "binary" in head.split("end_header")[0].lower():
        raise NotImplementedError(
            "%s: 只支持 ascii 格式的 ply；二进制 ply 请先用官方工具或 trimesh 转 ascii" % path
        )
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        line = fh.readline()
        n_vert = n_face = 0
        while line and "end_header" not in line:
            if line.startswith("element vertex"):
                n_vert = int(line.split()[2])
            elif line.startswith("element face"):
                n_face = int(line.split()[2])
            line = fh.readline()
        for _ in range(n_vert):
            parts = fh.readline().split()
            verts.append((float(parts[0]), float(parts[1]), float(parts[2])))
        for _ in range(n_face):
            parts = fh.readline().split()
            if int(parts[0]) >= 3:
                faces.append((int(parts[1]), int(parts[2]), int(parts[3])))
    warnings.append("%s: ply 仅按 ascii 顶点/面片两段解析，其他元素被忽略" % path.name)
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.int32).reshape(-1, 3),
        warnings,
    )


def _read_label_json(path: Path, n_vertices: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """容错读 json 侧车。

    接受三种形态：
    1. ``{"instances": [每顶点实例号], "labels": [[实例号, FDI], ...]}``
    2. ``{"labels": [每顶点 FDI]}``
    3. ``{"ids": [...], "labels": {...}}`` 之类的映射表（取其中能对齐长度的那个）
    """
    warnings: List[str] = []
    labels = np.zeros(n_vertices, dtype=np.int32)
    instances = np.zeros(n_vertices, dtype=np.int32)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        # 截断 / 编码坏的侧车**不能把整批数据制备打断**（真数据是下载来的，
        # 链路掉线就会留下半截文件）。这里降级成「该病例无标签」，由调用方按
        # 「FDI 类别数 < 2」把它从数据集里剔除，并在报告里点名——降级但绝不静默。
        warnings.append(
            "%s: 侧车 JSON 读取失败（%s: %s），该病例无标签，应被剔除"
            % (path.name, type(exc).__name__, exc)
        )
        return labels, instances, warnings

    if not isinstance(data, dict):
        warnings.append("%s: json 顶层不是对象，已忽略" % path.name)
        return labels, instances, warnings

    inst_seq = None
    for key in _LABEL_KEYS_INSTANCE:
        val = data.get(key)
        if isinstance(val, list) and len(val) == n_vertices:
            inst_seq = val
            break
    if inst_seq is not None:
        instances = np.asarray(inst_seq, dtype=np.int32)

    fdi_seq = None
    for key in _LABEL_KEYS_FDI:
        val = data.get(key)
        if isinstance(val, list) and len(val) == n_vertices:
            fdi_seq = val
            break
    if fdi_seq is not None:
        labels = np.asarray(fdi_seq, dtype=np.int32)

    if fdi_seq is None:
        # 形态 1：labels 是 [实例号, FDI] 配对表 -> 按实例号把 FDI 铺到顶点上
        pair_key = None
        for key in _LABEL_KEYS_FDI:
            val = data.get(key)
            if isinstance(val, list) and val and isinstance(val[0], (list, tuple)):
                pair_key = key
                break
        if pair_key is not None and np.count_nonzero(instances):
            table = {int(p[0]): int(p[1]) for p in data[pair_key] if len(p) >= 2}
            labels = np.asarray(
                [table.get(int(i), 0) for i in instances], dtype=np.int32
            )
        elif isinstance(data.get("labels"), dict):
            table = {int(k): int(v) for k, v in data["labels"].items()}
            labels = np.asarray(
                [table.get(int(i), 0) for i in instances], dtype=np.int32
            )
        else:
            warnings.append(
                "%s: 认不出 FDI 标签字段（键: %s），labels 留空"
                % (path.name, sorted(data.keys()))
            )
    return labels, instances, warnings


def _read_label_txt(path: Path, n_vertices: int) -> Tuple[np.ndarray, List[str]]:
    warnings: List[str] = []
    rows = [
        line.strip()
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    if len(rows) != n_vertices:
        warnings.append(
            "%s: 行数 %d 与顶点数 %d 不一致，按前 %d 行对齐"
            % (path.name, len(rows), n_vertices, min(len(rows), n_vertices))
        )
    out = np.zeros(n_vertices, dtype=np.int32)
    for i, row in enumerate(rows[:n_vertices]):
        token = row.split()[0] if row.split() else "0"
        try:
            out[i] = int(float(token))
        except ValueError:
            out[i] = 0
    return out, warnings
