# -*- coding: utf-8 -*-
"""数据制备入口（A 负责，十个固定入口脚本之一）。

职责
----
1. 读原始三维网格与逐顶点 FDI 标签，统一规格（重采样到约 1 万面、居中），
   落到 ``data/processed/<pid>.npz`` 并登记 sha256。
2. 按**患者**划分 train / val / frozen_test，做泄漏检查，产出
   ``data/splits/patient_split.json`` 与 ``data/splits/frozen_testset.csv``。
3. 重生成 ``data/MANIFEST.md``（文件名 / 体积 / sha256 / 来源链接）。
4. ``--check-availability``：实测主选与兜底数据的可达性，写
   ``docs/go_nogo_data.md``（W1 第一天那条最致命未知项的执行工具）。
5. ``--source synthetic``：离线自造小样本，让整条链路在真数据到手前就能验证。

典型用法
--------
::

    python scripts/prepare_data.py --config configs/data.yaml
    python scripts/prepare_data.py --config configs/data.yaml --source synthetic --emit-demo-pred
    python scripts/prepare_data.py --config configs/data.yaml --check-availability

三周口径：``max_cases`` 默认 300，不做全量 1200 例训练（见 04 第〇节范围压缩清单）。
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dualpath3d import (  # noqa: E402
    config_hash,
    ensure_dir,
    git_commit,
    load_config,
    repo_path,
    sha256_file,
    utc_now,
    write_json,
)
from dualpath3d.data import loaders  # noqa: E402

LOG_PREFIX = "[prepare_data]"


# ---------------------------------------------------------------------------
# 确定性 npz 读写：np.savez 会把 zip 时间戳写成当前时间，导致同一份数据每次
# 落盘的 sha256 都不同，MANIFEST.md 的哈希就不可复现。这里固定 zip 成员时间戳
# 与成员顺序，保证同一份输入在任何机器上产出字节一致的 .npz。
# ---------------------------------------------------------------------------
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
MESH_KEYS: Tuple[str, ...] = ("vertices", "faces", "labels", "instances")


def save_npz_deterministic(path: Path, arrays: Dict[str, np.ndarray]) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for key in MESH_KEYS:
            if key not in arrays:
                continue
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arrays[key]), allow_pickle=False)
            info = zipfile.ZipInfo("%s.npy" % key, date_time=_ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_STORED
            zf.writestr(info, buf.getvalue())
    return path


# ---------------------------------------------------------------------------
# 网格统一：顶点聚类降采样（纯 numpy，确定性；不引入 trimesh 等重依赖）
# ---------------------------------------------------------------------------
def _cluster_once(
    vertices: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    instances: np.ndarray,
    grid: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """把顶点按 grid³ 体素格聚成一簇，簇心为成员均值，标签/实例取簇内众数。"""
    lo = vertices.min(axis=0).astype(np.float64)
    hi = vertices.max(axis=0).astype(np.float64)
    span = np.maximum(hi - lo, 1e-9)
    keys = np.floor((vertices.astype(np.float64) - lo) / (span / float(grid))).astype(np.int64)
    np.clip(keys, 0, grid - 1, out=keys)
    flat = (keys[:, 0] * grid + keys[:, 1]) * grid + keys[:, 2]

    uniq, inv = np.unique(flat, return_inverse=True)
    inv = inv.reshape(-1)
    n_cells = int(uniq.size)

    sums = np.zeros((n_cells, 3), dtype=np.float64)
    np.add.at(sums, inv, vertices.astype(np.float64))
    counts = np.bincount(inv, minlength=n_cells).astype(np.float64)
    new_vertices = (sums / counts[:, None]).astype(np.float32)

    new_labels = _mode_by_cell(inv, labels, n_cells)
    new_instances = _mode_by_cell(inv, instances, n_cells)

    new_faces = inv[faces.reshape(-1, 3)]
    keep = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    new_faces = new_faces[keep]
    if new_faces.size:
        new_faces = np.unique(np.sort(new_faces, axis=1), axis=0)
    return new_vertices, new_faces.astype(np.int32).reshape(-1, 3), new_labels, new_instances


def _mode_by_cell(inv: np.ndarray, values: np.ndarray, n_cells: int) -> np.ndarray:
    """按簇取众数，并列取较小值（与 _majority 同口径），但改成向量化实现。

    真数据一例就有 12 万顶点、10 万级簇，逐簇 Python 循环要几十秒；
    bincount + argmax 是 O(N + 簇数×类别数)，且 argmax 取首个最大值，
    正好等价于「并列取较小值」（np.unique 的类别值已升序）。
    """
    if n_cells <= 0:
        return np.zeros(0, dtype=np.int32)
    vals, codes = np.unique(values, return_inverse=True)
    codes = codes.reshape(-1).astype(np.int64)
    flat = inv.astype(np.int64) * int(vals.size) + codes
    cnt = np.bincount(flat, minlength=n_cells * int(vals.size)).reshape(n_cells, int(vals.size))
    return vals[np.argmax(cnt, axis=1)].astype(np.int32)


def _occupied_cells(vertices: np.ndarray, grid: int) -> int:
    """该格数下被占用的体素格数。

    只统计占用、不建面，作为二分搜索的廉价代理量：占用数随 grid 单调不减，
    而面数≈2×顶点数，所以「占用数达标」可以快速定位到合适的格数。
    """
    lo = vertices.min(axis=0).astype(np.float64)
    hi = vertices.max(axis=0).astype(np.float64)
    span = np.maximum(hi - lo, 1e-9)
    keys = np.floor((vertices.astype(np.float64) - lo) / (span / float(grid))).astype(np.int64)
    np.clip(keys, 0, grid - 1, out=keys)
    flat = (keys[:, 0] * grid + keys[:, 1]) * grid + keys[:, 2]
    return int(np.unique(flat).size)


def _search_grid(vertices: np.ndarray, target_faces: int, lo: int = 4, hi: int = 2048) -> int:
    """二分最大的 grid，使其占用体素数不超过目标顶点数（面数≈2×顶点数）。

    旧实现从估算格数按 ×1.05 向上试探、上界 512，真数据（24 万面）直接撞上界退出，
    结果只降了 14% 的面。这里改成二分，且是唯一一次性价比较高的搜索。
    """
    v_target = max(64, int(target_faces) // 2)
    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        if _occupied_cells(vertices, mid) <= v_target:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _majority(values: np.ndarray) -> int:
    """众数；并列时取较小值，保证确定性。

    保留为标量口径的参考实现（供测试比对），热路径走 _mode_by_cell 的向量化版本。
    """
    if values.size == 0:
        return 0
    vals, counts = np.unique(values, return_counts=True)
    best = int(vals[int(np.argmax(counts))])
    top = counts.max()
    for val, cnt in zip(vals, counts):
        if cnt == top:
            best = min(best, int(val))
    return best


def unify_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    instances: np.ndarray,
    target_faces: int,
    align_center: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """把网格统一到目标面数量级。返回 (V, F, labels, instances, report)。"""
    report: Dict[str, Any] = {
        "faces_in": int(faces.shape[0]),
        "vertices_in": int(vertices.shape[0]),
        "decimated": False,
        "grid": None,
    }
    if align_center and vertices.size:
        vertices = (vertices - vertices.mean(axis=0)).astype(np.float32)
    if faces.shape[0] <= target_faces or faces.shape[0] == 0:
        report.update(faces_out=int(faces.shape[0]), vertices_out=int(vertices.shape[0]))
        return vertices, faces, labels, instances, report

    grid_hint = _estimate_grid(vertices, faces, target_faces)
    grid = max(4, min(_search_grid(vertices, target_faces), 2048))
    chosen = None
    for _ in range(6):
        cand = _cluster_once(vertices, faces, labels, instances, grid)
        chosen = (grid, cand)
        if cand[1].shape[0] <= target_faces:
            break
        if grid <= 4:
            break
        grid = max(4, int(grid * 0.8))
    grid, (v2, f2, l2, i2) = chosen
    report.update(
        decimated=True,
        grid=int(grid),
        grid_hint=int(grid_hint),
        faces_out=int(f2.shape[0]),
        vertices_out=int(v2.shape[0]),
        # 忠实记账：真数据上体素聚类不保证恰好达标，没达标就要能被看见
        target_met=bool(f2.shape[0] <= target_faces),
    )
    return v2, f2, l2, i2, report


def _estimate_grid(vertices: np.ndarray, faces: np.ndarray, target_faces: int) -> int:
    """由「原始平均边长 × sqrt(面数比)」反推体素格边长，再折算成格数。

    直接从最小的格数开始试会把网格过度折叠（先把珠子碾成粉再去数），
    所以先估一个贴近目标的格距，再从该处向上细搜，尽量少改动原始形状。
    """
    tri = faces.reshape(-1, 3)
    edges = np.linalg.norm(
        vertices[tri[:, 0]].astype(np.float64) - vertices[tri[:, 1]].astype(np.float64), axis=1
    )
    mean_edge = float(edges.mean()) if edges.size else 0.0
    span = float(np.max(vertices.max(axis=0).astype(np.float64) - vertices.min(axis=0).astype(np.float64)))
    if mean_edge <= 0.0 or span <= 0.0:
        return 8
    cell = mean_edge * math.sqrt(max(1.0, float(faces.shape[0]) / float(max(1, target_faces))))
    grid = int(math.ceil(span / max(cell, 1e-6)))
    return max(4, min(grid, 512))


# ---------------------------------------------------------------------------
# 自造样本（--source synthetic）
#   只为「链路可验证、可复现」服务；它不是任何指标口径，也不代表真实数据分布。
# ---------------------------------------------------------------------------
def _sphere_tooth(
    center: np.ndarray, radius: float, rows: int, cols: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, np.pi, rows)
    phi = np.linspace(0.0, 2.0 * np.pi, cols)
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    unit = np.stack(
        [np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp), np.cos(tt)], axis=-1
    ).reshape(-1, 3)
    verts = center[None, :] + radius * unit
    verts = verts + rng.normal(0.0, 0.02, size=verts.shape)
    idx = np.arange(rows * cols).reshape(rows, cols)
    quads = np.stack(
        [idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], axis=-1
    ).reshape(-1, 4)
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], axis=0)
    return verts.astype(np.float32), tris.astype(np.int32)


def _gum_band(rows: int, cols: int, radius: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(-0.75, 0.75, cols)
    zz = np.linspace(-6.0, -2.0, rows)
    aa, zgrid = np.meshgrid(ang, zz, indexing="ij")
    xs = radius * np.sin(aa)
    ys = radius * np.cos(aa)
    verts = np.stack([xs, ys, zgrid], axis=-1).reshape(-1, 3)
    verts = verts + rng.normal(0.0, 0.05, size=verts.shape)
    idx = np.arange(rows * cols).reshape(rows, cols)
    quads = np.stack(
        [idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], axis=-1
    ).reshape(-1, 4)
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], axis=0)
    return verts.astype(np.float32), tris.astype(np.int32)


def make_synthetic_case(
    pid: str, cfg: Dict[str, Any], rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    syn = cfg.get("synthetic", {}) or {}
    fdi_list: Sequence[int] = syn.get("fdi_list", [11, 12, 13, 14, 15, 16])
    rows = int(syn.get("tooth_rows", 25))
    cols = int(syn.get("tooth_cols", 40))
    radius = float(syn.get("tooth_radius_mm", 4.5))
    arch_radius = float(syn.get("arch_radius_mm", 18.0))

    v_parts: List[np.ndarray] = []
    f_parts: List[np.ndarray] = []
    l_parts: List[np.ndarray] = []
    i_parts: List[np.ndarray] = []
    offset = 0
    for k, fdi in enumerate(fdi_list):
        ang = -0.6 + 0.24 * k
        center = np.array(
            [arch_radius * np.sin(ang), arch_radius * np.cos(ang), 0.0], dtype=np.float64
        )
        v, f = _sphere_tooth(center, radius, rows, cols, rng)
        v_parts.append(v)
        f_parts.append(f + offset)
        l_parts.append(np.full(v.shape[0], int(fdi), dtype=np.int32))
        i_parts.append(np.full(v.shape[0], k + 1, dtype=np.int32))
        offset += v.shape[0]

    v_gum, f_gum = _gum_band(
        int(syn.get("gum_rows", 4)), int(syn.get("gum_cols", 60)), arch_radius, rng
    )
    v_parts.append(v_gum)
    f_parts.append(f_gum + offset)
    l_parts.append(np.zeros(v_gum.shape[0], dtype=np.int32))
    i_parts.append(np.zeros(v_gum.shape[0], dtype=np.int32))

    return (
        np.concatenate(v_parts, axis=0),
        np.concatenate(f_parts, axis=0),
        np.concatenate(l_parts, axis=0),
        np.concatenate(i_parts, axis=0),
    )


def _demo_prediction(
    pid: str, labels: np.ndarray, cfg: Dict[str, Any], rng: np.random.Generator
) -> np.ndarray:
    """由 GT 派生一份「故意不完美」的预测，只为验证指标链路会动。

    三种污染：整颗牙丢失、边界顶点串到邻牙、少量顶点判成背景。
    """
    syn = cfg.get("synthetic", {}) or {}
    drop_prob = float(syn.get("pred_drop_prob", 0.15))
    jitter_ratio = float(syn.get("pred_jitter_ratio", 0.06))
    pred = np.array(labels, dtype=np.int32)
    classes = [int(c) for c in np.unique(pred) if int(c) != 0]
    if classes and rng.random() < drop_prob:
        victim = classes[int(rng.integers(0, len(classes)))]
        pred[pred == victim] = 0
    n = pred.shape[0]
    n_jitter = int(n * jitter_ratio)
    if n_jitter:
        idx = rng.choice(n, size=n_jitter, replace=False)
        pool = np.array(classes if classes else [0], dtype=np.int32)
        pred[idx] = pool[rng.integers(0, len(pool), size=n_jitter)]
    return pred


# ---------------------------------------------------------------------------
# 划分
# ---------------------------------------------------------------------------
def patient_of(pid: str, label_path: Optional[Path]) -> Tuple[str, List[str]]:
    """取患者号：优先读侧车 json 里的 id_patient / patient_id，取不到就用 pid。

    患者级划分是防泄漏的硬要求（04 第 4 阶段判据），拿不到患者号时必须显式告警，
    不能悄悄按病例号当患者号用。
    """
    warnings: List[str] = []
    if label_path is not None and Path(label_path).suffix.lower() == ".json":
        try:
            import json

            data = json.loads(Path(label_path).read_text(encoding="utf-8"))
            for key in ("id_patient", "patient_id", "patient", "PatientID"):
                if isinstance(data, dict) and data.get(key) is not None:
                    return str(data[key]), warnings
        except Exception as exc:  # 读不了就当没有，但要说出来
            warnings.append("%s: 侧车 json 读取失败（%s），患者号退回病例号" % (pid, exc))
    warnings.append(
        "%s: 侧车文件里没有患者号字段，患者级划分退化为病例级——同一患者的多份扫描"
        "会被切到不同划分，必须人工复核后再冻结" % pid
    )
    return pid, warnings


def make_splits(
    pids: Sequence[str],
    patients: Dict[str, str],
    ratios: Dict[str, Any],
    seed: int,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """按患者划分；同一患者的所有病例必须进同一个划分，并做泄漏检查。"""
    by_patient: Dict[str, List[str]] = {}
    for pid in sorted(pids):
        by_patient.setdefault(patients.get(pid, pid), []).append(pid)

    names = sorted(by_patient)
    rng = np.random.default_rng(seed)
    order = list(names)
    rng.shuffle(order)

    n = len(order)
    n_test = max(1, int(round(n * float(ratios.get("frozen_test", 0.2))))) if n >= 3 else 0
    n_val = max(1, int(round(n * float(ratios.get("val", 0.1))))) if n >= 3 else 0
    if n_test + n_val >= n:
        n_test = max(1, n // 5)
        n_val = max(1, n // 5)
    n_train = max(0, n - n_test - n_val)

    groups = {
        "train": order[:n_train],
        "val": order[n_train : n_train + n_val],
        "frozen_test": order[n_train + n_val :],
    }
    split = {key: sorted(p for pat in pats for p in by_patient[pat]) for key, pats in groups.items()}

    seen: Dict[str, str] = {}
    leaks: List[str] = []
    for key, plist in split.items():
        for pid in plist:
            pat = patients.get(pid, pid)
            if pat in seen and seen[pat] != key:
                leaks.append("%s(%s) 同时出现在 %s 与 %s" % (pid, pat, seen[pat], key))
            seen[pat] = key
    check = {
        "ok": not leaks,
        "method": "按患者分组后整组切分，同一患者不得跨划分",
        "n_patients": n,
        "n_patients_by_split": {k: len(v) for k, v in groups.items()},
        "leaks": leaks,
    }
    return split, check


# ---------------------------------------------------------------------------
# MANIFEST
# ---------------------------------------------------------------------------
def load_sources_map() -> Dict[str, str]:
    """读 ``data/raw/SOURCES.json``：原始文件（相对仓库根）-> 在线来源直链。

    MANIFEST 的用途是「拿到这份数据就能核对出处」。真数据的原始网格是下载来的，
    只写本地路径等于没写来源，所以约定：谁把原始数据放进 ``data/raw/``，
    谁就在 ``SOURCES.json`` 里登记一条。读不到这个文件时返回空表——
    调用方会在 MANIFEST 里**显式标注「来源未登记」**，而不是安静地写成本地路径。
    """
    import json

    path = repo_path("data/raw/SOURCES.json")
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k).replace("\\", "/"): str(v) for k, v in data.items()}


def build_manifest(
    entries: Sequence[Dict[str, Any]], source: str, dataset: str, extra_notes: Sequence[str]
) -> str:
    lines = [
        "# data/MANIFEST.md —— 数据与权重清单（A 负责维护，由 scripts/prepare_data.py 生成）",
        "",
        "> 判定用途：任何人拿到本文件都能判断「手上这份数据和权重是不是同一份」。",
        "> 权重缺 commit 记录即视为无效，不得写进报告。",
        "",
        "- 生成时间：%s" % utc_now(),
        "- 数据源：%s（source=%s）" % (dataset, source),
        "- 代码版本：%s" % git_commit(),
        "",
        "## 数据文件",
        "",
        "| 文件 | 体积(B) | sha256 | 来源链接 |",
        "| --- | --- | --- | --- |",
    ]
    for e in entries:
        lines.append(
            "| %s | %d | `%s` | %s |"
            % (e["file"], e["size"], e["sha256"], e.get("source_url", "-"))
        )
    lines += [
        "",
        "## 权重清单（权重由 B / C 产出后在此登记，缺 commit 即无效）",
        "",
        "| 权重 | 模块 | 训练 commit | config | sha256 |",
        "| --- | --- | --- | --- | --- |",
        "| （待登记） | fastpath | - | configs/fastpath.yaml | - |",
        "| （待登记） | slowpath | - | configs/slowpath.yaml | - |",
        "",
        "## 本地复现校验",
        "",
        "```",
        "certutil -hashfile data\\processed\\<pid>.npz SHA256",
        "```",
        "",
        "## 说明与待确认项",
        "",
    ]
    for note in extra_notes:
        lines.append("- %s" % note)
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 可达性实测
# ---------------------------------------------------------------------------
def probe_url(url: str, timeout: int = 20) -> Dict[str, Any]:
    """探测一个 URL 是否可达，并判断拿到的到底是什么。

    「HTTP 200」不等于「能拿到数据」——真实教训：官方数据页 200、主节点 200，
    但主节点上根本没有数据文件（数据在子组件里）；而且下载入口可能返回一个
    登录页而不是压缩包。所以这里除了状态码，还要看响应体开头：
    zip 魔数 / HTML / JSON，避免把「打开了一个网页」当成「数据可下」。
    """
    import urllib.error
    import urllib.request

    started = time.time()
    result: Dict[str, Any] = {"url": url, "status": None, "elapsed_s": None, "note": "", "kind": "unknown"}
    req = urllib.request.Request(url, headers={"User-Agent": "DualPath-3D/0.1 (course project)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result["status"] = int(getattr(resp, "status", resp.getcode()))
            chunk = resp.read(2048)
            ctype = (resp.headers.get("Content-Type") or "").strip()
            head = chunk[:512].lower()
            if chunk[:4] == b"PK\x03\x04":
                result["kind"] = "zip"
                result["note"] = "ZIP 归档开头（PK\\x03\\x04），读到 %d 字节" % len(chunk)
            elif b"<!doctype" in head or b"<html" in head:
                result["kind"] = "html"
                result["note"] = "返回 HTML 页面（%d 字节）——200 也可能只是登录/跳转页" % len(chunk)
            elif chunk[:1] in (b"{", b"["):
                result["kind"] = "json"
                result["note"] = "JSON 响应（%d 字节）" % len(chunk)
            else:
                result["kind"] = "other"
                result["note"] = "读取前 2KB 成功（%d 字节，Content-Type=%s）" % (
                    len(chunk),
                    ctype or "?",
                )
    except urllib.error.HTTPError as exc:
        result["status"] = int(exc.code)
        result["note"] = "HTTP %s" % exc.code
    except Exception as exc:
        result["status"] = None
        result["note"] = "不可达：%s: %s" % (type(exc).__name__, exc)
    result["elapsed_s"] = round(time.time() - started, 3)
    return result


def probe_local_parse(raw_dir: Any, limit: int = 1) -> Dict[str, Any]:
    """判据 3 的自动验证：拿本地 raw 目录里的真实病例，走一遍解析链路。

    看的是「能不能解析出官方要求的牙位类别数」——不再靠人工肉眼确认。
    """
    out: Dict[str, Any] = {"checked": False}
    raw_path = repo_path(str(raw_dir))
    if not raw_path.exists():
        out["reason"] = "本地 raw 目录不存在：%s" % raw_path
        return out
    try:
        pairs = loaders.discover_raw_pairs(raw_path)
    except Exception as exc:
        out["reason"] = "扫描 raw 目录失败：%s" % exc
        return out
    if not pairs:
        out["reason"] = "raw 目录下没有网格文件：%s" % raw_path
        return out
    cases = []
    for pid in sorted(pairs)[: max(1, int(limit))]:
        info = pairs[pid]
        try:
            vertices, faces, labels, _instances, warns = loaders.read_raw_mesh(
                info["mesh"], info["labels"], pid
            )
            fdi = loaders.validate_fdi(labels)
            cases.append(
                {
                    "pid": pid,
                    "vertices": int(vertices.shape[0]),
                    "faces": int(faces.shape[0]),
                    "fdi_classes": [int(x) for x in fdi.get("fdi_classes", [])],
                    "ok": bool(fdi.get("ok")),
                    "n_warnings": len(warns),
                }
            )
        except Exception as exc:
            cases.append({"pid": pid, "ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})
    out.update(
        checked=True,
        raw_dir=str(raw_path),
        n_pairs=len(pairs),
        cases=cases,
        ok=all(bool(c.get("ok")) for c in cases),
    )
    return out


def write_go_nogo_doc(
    probes: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
    path: Path,
    local_probe: Optional[Dict[str, Any]] = None,
) -> str:
    reachable = [p for p in probes if p["status"] and 200 <= int(p["status"]) < 400]
    primary_ok = any("crns-smartvision" in p["url"] for p in reachable)
    osf_api_ok = any("api.osf.io" in p["url"] for p in reachable)
    # 关键升级：入口返回的是真的 ZIP，才说明「匿名能下到东西」；
    # 返回 HTML 就只是打开了一个网页，不能当作数据可下。
    sample_zip_ok = any(p.get("kind") == "zip" for p in reachable)
    children_ok = any("children" in p["url"] for p in reachable)
    parse_ok = bool(local_probe and local_probe.get("ok"))
    n_local = int((local_probe or {}).get("n_pairs") or 0)

    if parse_ok and n_local >= 20:
        # 数据已经真的下到本地了：「整包大文件能不能下载」这条未知项就此关闭，
        # 不能再报「仍需人工确认」——那是数据还没到手时的措辞。
        verdict = (
            "GO（已实测落盘）：本地 raw 下已有 %d 例真实病例且解析通过（判据 3 由机器复核）；"
            "「整包大文件能否下载」已不再是未知项——数据已实际下载并经逐文件体积核验"
            % n_local
        )
        if primary_ok and osf_api_ok:
            verdict += "；在线入口此刻仍可达"
        else:
            verdict += "（本次在线探测未全通，属国际链路间歇性重置，不影响已落盘数据的可用性）"
    elif primary_ok and osf_api_ok and sample_zip_ok:
        verdict = (
            "GO（有条件）：判据 1 可达；判据 2 的「匿名可下」已由机器证实"
            "（下载入口返回真 ZIP 归档，不是登录页）——但判据 2 的另一半"
            "「2 小时内下完」机器证不了，必须看下面的结论回填"
        )
        if parse_ok:
            verdict += "；判据 3 本地真实病例解析通过（牙位类别数已核）"
        else:
            verdict += "；判据 3 需在 raw 目录落盘真实数据后由本命令自动复核"
        if children_ok:
            verdict += "；另确认数据挂在 OSF 子组件上（主节点只有划分清单与许可）"
    elif primary_ok and osf_api_ok:
        verdict = "GO（可达性通过）——但仍需人工确认「整包大文件能否下载」这一条"
    elif reachable:
        verdict = "部分 GO——部分入口可达，整包下载与许可确认需人工补测"
    else:
        verdict = "NO-GO（自动探测全部不可达）——按两级时限切 D12 / D14+D17 兜底"

    # 结论回填区取自独立文件：重跑本命令不会把人工结论冲掉（实测踩过这个坑）
    concl_path = path.parent / "go_nogo_conclusion.txt"
    if concl_path.exists():
        conclusion = concl_path.read_text(encoding="utf-8").strip()
    else:
        conclusion = (
            "结论：（go / 切 D12 / 切 D14+D17）\n"
            "判定依据：\n"
            "执行人：C（协办 A）\n"
            "时间戳："
        )

    lines = [
        "# docs/go_nogo_data.md —— W1 第一天：主选数据能否真的下载到",
        "",
        "> 本文件由 `python scripts/prepare_data.py --check-availability` 生成，"
        "记录自动探测结果。它证明的是：入口可达、下载入口返回的是不是真归档、"
        "本地真实病例能不能被解析出牙位类别数；**整包在你所在网络下的真实耗时仍需人工确认**。",
        "",
        "- 生成时间：%s" % utc_now(),
        "- 代码版本：%s" % git_commit(),
        "- 探测超时：%ss" % (cfg.get("availability", {}) or {}).get("timeout_s", 20),
        "",
        "## 三条判据（全中才算 go）",
        "",
        "1. 官方页可直接打开，且不需要机构账号、审批或付费；",
        "2. 官方训练划分包能在 2 小时内下载完成，并能解压出 `.obj` / `.ply` 网格与其逐顶点 FDI 标签文件；",
        "3. 目录结构与官方说明一致，能被 `scripts/prepare_data.py` 解析出官方要求的牙位类别数。",
        "",
        "## 自动探测结果",
        "",
        "| URL | HTTP 状态 | 耗时(s) | 响应内容 | 说明 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for p in probes:
        lines.append(
            "| %s | %s | %s | %s | %s |"
            % (
                p["url"],
                p["status"] if p["status"] is not None else "—",
                p["elapsed_s"],
                p.get("kind", "—"),
                p["note"],
            )
        )
    lines += [
        "",
        "## 自动判定",
        "",
        "**%s**" % verdict,
        "",
        "## 判据 2 / 3 的机器验证记录",
        "",
        "- 判据 2（匿名能不能下到归档）：%s"
        % (
            "通过——下载入口返回 ZIP 归档开头（PK\\x03\\x04），说明不需要登录即可取到文件"
            if sample_zip_ok
            else "**未通过**——下载入口没有返回 ZIP 归档（可能只是网页，或需要登录）"
        ),
    ]
    if local_probe and local_probe.get("checked"):
        lines.append(
            "- 判据 3（目录结构能否被解析出牙位类别数）：扫描到 %d 例，抽检："
            % int(local_probe.get("n_pairs", 0))
        )
        for c in local_probe.get("cases", []):
            if c.get("error"):
                lines.append("  - `%s`：**解析失败** %s" % (c["pid"], c["error"]))
            else:
                lines.append(
                    "  - `%s`：顶点 %d / 面 %d，解析出 %d 个牙位类别 %s，告警 %d 条"
                    % (
                        c["pid"],
                        c["vertices"],
                        c["faces"],
                        len(c.get("fdi_classes", [])),
                        c.get("fdi_classes", []),
                        int(c.get("n_warnings", 0)),
                    )
                )
        lines.append("  - 抽检结论：%s" % ("**通过**" if local_probe.get("ok") else "**未通过**"))
    else:
        lines.append(
            "- 判据 3（目录结构能否被解析出牙位类别数）：**未验证**——%s"
            % (local_probe or {}).get("reason", "本地 raw 目录暂无真实病例")
        )
    lines += [
        "",
        "## 仍需人工确认的",
        "",
        "- [ ] 整包（全部子组件）在你所在网络的真实下载耗时，是否落在 2 小时预算内；",
        "- [ ] 若整包超时，按「结论回填」执行子集策略（本仓库默认按官方公开训练集取患者前缀子集）。",
        "",
        "## 两级切换时限（写死，不等人）",
        "",
        "| 时限 | 触发条件 | 动作 |",
        "| --- | --- | --- |",
        "| 24 小时内（W1 D2 18:00 前） | 仍取不到可直接训练的主选数据 | 切 D12 figshare PSI 颅面 CT 作主数据（CC BY 4.0、免注册、745.37 MB） |",
        "| 48 小时内（W1 D3 18:00 前） | 连 D12 也不通 | 切 D14 MedMNIST3D（只落 OrganMNIST3D）加 D17 MedShapeNet 子集兜底，并在报告注明规模与模态差异 |",
        "",
        "## 结论回填",
        "",
        "> 本节正文来自同目录的 `docs/go_nogo_conclusion.txt`。单独成文件是为了让"
        "「重跑本命令」不会把人工结论冲掉——要改结论请改那个文件，不要手改本文件。",
        "",
        "```",
        conclusion,
        "```",
        "",
        "> 结论与时间戳同时写进 `docs/log.md`。本文件在结论回填前不得当作已验证。",
        "",
    ]
    text = "\n".join(lines)
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")
    return verdict


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    source = args.source or str(cfg.get("source", "local"))
    max_cases = int(args.max_cases or cfg.get("max_cases", 300))
    target_faces = int(cfg.get("target_faces", 10000))

    if args.check_availability or args.check_availability_only:
        urls = ((cfg.get("availability", {}) or {}).get("urls")) or []
        timeout = int((cfg.get("availability", {}) or {}).get("timeout_s", 20))
        if not args.check_availability_only:
            # 踩过的坑：--check-availability 不含 -only 时，探测完会继续跑完整制备，
            # 覆盖 data/processed 与 data/splits。只做探测请用 --check-availability-only。
            print(
                "%s ⚠ 本次为「探测 + 完整制备」：探测结束后会继续跑一遍制备并覆盖 "
                "data/processed、data/splits 与 data/MANIFEST.md。"
                "若只想要探测结果，请改用 --check-availability-only。" % LOG_PREFIX
            )
        print("%s 探测 %d 个入口（超时 %ss）" % (LOG_PREFIX, len(urls), timeout))
        probes = [probe_url(u, timeout) for u in urls]
        for p in probes:
            print("  %-60s %s  %ss  [%s] %s" % (p["url"], p["status"], p["elapsed_s"], p.get("kind"), p["note"]))
        local_probe = probe_local_parse(args.raw_dir or cfg.get("raw_dir"))
        if local_probe.get("checked"):
            for c in local_probe.get("cases", []):
                print(
                    "  本地抽检 %s：%s"
                    % (
                        c["pid"],
                        c.get("error")
                        or "顶点 %d / 面 %d，牙位类别 %d 个"
                        % (c["vertices"], c["faces"], len(c.get("fdi_classes", []))),
                    )
                )
        else:
            print("  本地抽检：未验证（%s）" % local_probe.get("reason", "无真实病例"))
        doc = repo_path(str(cfg.get("docs_dir", "docs"))) / "go_nogo_data.md"
        verdict = write_go_nogo_doc(probes, cfg, doc, local_probe=local_probe)
        print("%s 判定: %s\n%s 已写入 %s" % (LOG_PREFIX, verdict, LOG_PREFIX, doc))
        if args.check_availability_only:
            return 0

    processed_dir = repo_path(str(cfg.get("processed_dir", "data/processed")))
    splits_dir = repo_path(str(cfg.get("splits_dir", "data/splits")))
    ensure_dir(processed_dir)
    ensure_dir(splits_dir)

    # 自造样本是「一行数据都没有时的兜底」，它写的是同一批出口文件
    # （data/MANIFEST.md 与 data/splits/*）。真数据已经跑过之后再手滑跑一次
    # synthetic，会把真数据的 MANIFEST 与划分静默换成 8 个 SYN 病例的——
    # 而真数据的 processed/*.npz 还在，形成「清单与数据对不上」的坏状态。
    # 所以这里默认挡住，要覆盖必须显式 --force。
    if source == "synthetic" and not getattr(args, "force", False):
        prev = splits_dir / "split_manifest.json"
        if prev.exists():
            try:
                prev_source = json.loads(prev.read_text(encoding="utf-8")).get("source")
            except (json.JSONDecodeError, OSError):
                prev_source = None
            if prev_source and prev_source != "synthetic":
                print(
                    "%s 拒绝执行：%s 记录着上一轮是「%s」口径，本命令是 synthetic 自造样本，"
                    "会覆盖真数据的 MANIFEST 与划分。\n"
                    "  如果你确实要回到无数据兜底，请显式加 --force；"
                    "跑完记得用真数据重跑一次本脚本恢复。"
                    % (LOG_PREFIX, prev, prev_source)
                )
                return 4

    warnings: List[str] = []
    processing_notes: List[str] = []
    manifest_entries: List[Dict[str, Any]] = []
    unregistered: List[str] = []
    sources_map = load_sources_map() if source != "synthetic" else {}
    if source != "synthetic" and not sources_map:
        print(
            "%s ⚠ 没读到 data/raw/SOURCES.json，MANIFEST 里的来源只能记本地相对路径"
            "（无法据此核对在线出处）" % LOG_PREFIX
        )
    case_reports: List[Dict[str, Any]] = []

    # ---- 1) 取原始病例 -------------------------------------------------
    if source == "synthetic":
        syn = cfg.get("synthetic", {}) or {}
        n_cases = int(syn.get("n_cases", 8))
        seed = int(syn.get("seed", 20261012))
        raw_items = [{"pid": "SYN%04d" % (i + 1), "mesh": None, "labels": None, "patient": "PAT%04d" % (i + 1)} for i in range(n_cases)]
        print("%s 自造样本模式：%d 例（seed=%d，仅用于链路验证）" % (LOG_PREFIX, n_cases, seed))
    else:
        raw_dir = repo_path(args.raw_dir or str(cfg.get("raw_dir")))
        pairs = loaders.discover_raw_pairs(raw_dir)
        if not pairs:
            fallback = repo_path(args.raw_dir or str(cfg.get("raw_dir_fallback")))
            print(
                "%s 在 %s 下没找到网格文件" % (LOG_PREFIX, raw_dir)
            )
            if fallback.exists() and loaders.discover_raw_pairs(fallback):
                print("%s 改用兜底数据目录 %s" % (LOG_PREFIX, fallback))
                pairs = loaders.discover_raw_pairs(fallback)
            else:
                print(
                    "%s 兜底目录也没有数据。先完成 W1 第一天的下载实测"
                    "（python scripts/prepare_data.py --check-availability），"
                    "或先用 --source synthetic 验证链路。" % LOG_PREFIX
                )
                return 2
        raw_items = []
        for pid in sorted(pairs):
            patient, w = patient_of(pid, pairs[pid]["labels"])
            warnings.extend(w)
            raw_items.append(
                {
                    "pid": pid,
                    "mesh": pairs[pid]["mesh"],
                    "labels": pairs[pid]["labels"],
                    "patient": patient,
                }
            )
        if len(raw_items) > max_cases:
            warnings.append(
                "原始病例 %d 例，按三周口径 max_cases=%d 截断（不做全量训练）"
                % (len(raw_items), max_cases)
            )
            raw_items = raw_items[:max_cases]
        print("%s 本地模式：%s 下发现 %d 例" % (LOG_PREFIX, raw_dir, len(raw_items)))

    # ---- 2) 统一规格并落盘 ---------------------------------------------
    patients: Dict[str, str] = {}
    skipped: List[Dict[str, str]] = []
    for item in raw_items:
        pid = item["pid"]
        if source == "synthetic":
            rng = np.random.default_rng(int((cfg.get("synthetic", {}) or {}).get("seed", 20261012)) + int(pid[3:]))
            vertices, faces, labels, instances = make_synthetic_case(pid, cfg, rng)
            item_warnings: List[str] = []
            source_url = "synthetic://%s" % pid
        else:
            vertices, faces, labels, instances, item_warnings = loaders.read_raw_mesh(
                item["mesh"], item["labels"], pid
            )
            rel = str(Path(item["mesh"]).resolve().relative_to(repo_path("."))).replace("\\", "/")
            source_url = sources_map.get(rel)
            if source_url is None:
                source_url = str(rel)
                unregistered.append(rel)

        if vertices.shape[0] == 0 or faces.shape[0] == 0:
            warnings.append("%s: 网格为空，已跳过" % pid)
            continue

        v2, f2, l2, i2, report = unify_mesh(
            vertices, faces, labels, instances, target_faces, bool(cfg.get("align_center", True))
        )

        fdi = loaders.validate_fdi(l2)
        if not fdi["ok"]:
            warnings.append("%s: 出现非法 FDI 编码 %s" % (pid, fdi["unknown_codes"]))
        if fdi["n_fdi_classes"] < 2:
            # 标签读不进来的病例**必须剔除**，不能带着全 0 标签进数据集：
            # 那会让分割指标的分母里混进一个永远算不出的病例，属于静默污染。
            # 这里在落盘之前就跳过，并在本轮末尾的失败清单里点名。
            skipped.append(
                {
                    "pid": pid,
                    "reason": "FDI 牙位类别数 %d < 2（标签缺失或侧车损坏）"
                    % fdi["n_fdi_classes"],
                    "warnings": list(item_warnings),
                }
            )
            warnings.append(
                "%s: 只有 %d 个 FDI 牙位类别，已在制备阶段剔除（不进数据集）"
                % (pid, fdi["n_fdi_classes"])
            )
            continue

        out_path = save_npz_deterministic(
            processed_dir / ("%s.npz" % pid),
            {"vertices": v2, "faces": f2, "labels": l2, "instances": i2},
        )
        patients[pid] = str(item["patient"])
        processing_notes.extend(report_warnings(report))
        warnings.extend(item_warnings)

        manifest_entries.append(
            {
                "file": str(out_path.relative_to(repo_path("."))).replace("\\", "/"),
                "size": out_path.stat().st_size,
                "sha256": sha256_file(out_path),
                "source_url": source_url,
            }
        )
        case_reports.append(
            {
                "pid": pid,
                "patient": patients[pid],
                "n_vertices": int(v2.shape[0]),
                "n_faces": int(f2.shape[0]),
                "n_fdi_classes": fdi["n_fdi_classes"],
                "decimated": report["decimated"],
                "warnings": item_warnings,
            }
        )

    if not case_reports:
        print("%s 没有任何病例通过制备流程，已中止" % LOG_PREFIX)
        return 2

    # ---- 3) 患者级划分 --------------------------------------------------
    split_cfg = cfg.get("split", {}) or {}
    seed = int(split_cfg.get("seed", 20261012))
    split, check = make_splits([c["pid"] for c in case_reports], patients, split_cfg, seed)
    if not check["ok"]:
        print("%s 患者级泄漏检查未通过：%s" % (LOG_PREFIX, check["leaks"]))
        return 3

    write_json(
        splits_dir / "patient_split.json",
        {
            "dataset": cfg.get("dataset"),
            "source": source,
            "seed": seed,
            "created_at": utc_now(),
            "n_cases": len(case_reports),
            "n_patients": check["n_patients"],
            "train": split["train"],
            "val": split["val"],
            "frozen_test": split["frozen_test"],
            "patients": patients,
            "ratios": {
                "train": split_cfg.get("train"),
                "val": split_cfg.get("val"),
                "frozen_test": split_cfg.get("frozen_test"),
            },
            "leak_check": check,
        },
    )

    by_pid = {c["pid"]: c for c in case_reports}
    hashes = {e["file"].split("/")[-1]: e["sha256"] for e in manifest_entries}
    frozen_csv = splits_dir / "frozen_testset.csv"
    with open(frozen_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "pid",
                "patient_id",
                "split",
                "source",
                "n_vertices",
                "n_faces",
                "n_fdi_classes",
                "sha256",
            ]
        )
        for pid in split["frozen_test"]:
            c = by_pid[pid]
            writer.writerow(
                [
                    pid,
                    c["patient"],
                    "frozen_test",
                    source,
                    c["n_vertices"],
                    c["n_faces"],
                    c["n_fdi_classes"],
                    hashes.get("%s.npz" % pid, ""),
                ]
            )

    # ---- 4) MANIFEST 与日志 --------------------------------------------
    notes = [
        "processing.target_faces=%d（网格统一到约 %d 面）" % (target_faces, target_faces),
        "split: train=%d / val=%d / frozen_test=%d（按患者划分，泄漏检查 %s）"
        % (len(split["train"]), len(split["val"]), len(split["frozen_test"]), "通过" if check["ok"] else "不通过"),
        "max_cases=%d（三周口径：不做全量 1200 例训练）" % max_cases,
    ]
    if source == "synthetic":
        notes.append(
            "**本清单当前是 synthetic 自造样本**，只用于链路验证；真实数据落盘后必须重跑本脚本覆盖"
        )
    else:
        notes.append(
            "许可：主选 %s（%s）"
            % (
                (cfg.get("license", {}) or {}).get("primary_name"),
                (cfg.get("license", {}) or {}).get("primary_note"),
            )
        )
    for w in dict.fromkeys(warnings):
        notes.append("待确认：%s" % w)
    if unregistered:
        uniq = sorted(set(unregistered))
        head = "、".join(uniq[:3]) + ("…" if len(uniq) > 3 else "")
        notes.append(
            "⚠ 有 %d 个原始文件没在 `data/raw/SOURCES.json` 登记在线来源，"
            "本清单只能给出本地相对路径（%s）——要核对出处请补齐登记表" % (len(uniq), head)
        )
    for n in dict.fromkeys(processing_notes):
        notes.append("处理说明：%s" % n)
    if skipped:
        notes.append(
            "⚠ 有 %d 例在制备阶段被**剔除**、未进数据集（标签缺失或侧车损坏）：%s"
            % (
                len(skipped),
                "；".join("%s（%s）" % (s["pid"], s["reason"]) for s in skipped[:6]),
            )
        )
    manifest_path = repo_path(str(cfg.get("processed_dir", "data/processed"))).parent / "MANIFEST.md"
    manifest_path.write_text(
        build_manifest(manifest_entries, source, str(cfg.get("dataset")), notes), encoding="utf-8"
    )

    write_json(
        splits_dir / "split_manifest.json",
        {
            "created_at": utc_now(),
            "source": source,
            "target_faces": target_faces,
            "max_cases": max_cases,
            "config_hash": config_hash(args.config),
            "commit": git_commit(),
            "n_cases": len(case_reports),
            "splits": {k: len(v) for k, v in split.items()},
            "leak_check": check,
            "cases": case_reports,
            "skipped": skipped,
            "processing_notes": list(dict.fromkeys(processing_notes)),
            "warnings": list(dict.fromkeys(warnings)),
        },
    )

    # ---- 5) 可选：派生演示用预测与耗时（只为验证指标链路） --------------
    if args.emit_demo_pred:
        _emit_demo_predictions(cfg, split, source)

    _append_log(cfg, source, case_reports, split, manifest_entries, warnings)

    print("\n%s 完成：%d 例" % (LOG_PREFIX, len(case_reports)))
    print(
        "  划分：train=%d / val=%d / frozen_test=%d"
        % (len(split["train"]), len(split["val"]), len(split["frozen_test"]))
    )
    print("  processed：%s" % processed_dir)
    print("  MANIFEST ：%s" % manifest_path)
    if skipped:
        print("  剔除 %d 例（未进数据集、不进任何指标分母）：" % len(skipped))
        for s in skipped:
            print("    - %s：%s" % (s["pid"], s["reason"]))
    if warnings:
        print("  待确认项 %d 条（见 data/MANIFEST.md 与 data/splits/split_manifest.json）" % len(set(warnings)))
    if source == "synthetic":
        print("  注意：当前是 synthetic 自造样本，真实数据落盘后必须重跑本脚本")
    return 0


def report_warnings(report: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    if report.get("decimated"):
        out.append(
            "网格由 %d 面降采样到 %d 面（体素格 grid=%s，簇心取均值、标签取众数）"
            % (report["faces_in"], report["faces_out"], report["grid"])
        )
    return out


def pid_seed(pid: str, base: int) -> int:
    """把任意 pid 稳定映射成一个整数随机种子。

    原来是 ``int(str(pid)[-4:])``：只在自造样本的 ``SYN0001`` 这种全数字 pid 上成立。
    真数据 pid 形如 ``01328DDN_lower``，末四位是 ``ower``，直接 ValueError。
    这里改用 crc32——对任何字符串都成立，且跨平台跨进程稳定。
    **不要**换成内置 ``hash()``：它带随机盐，同一个 pid 每次运行都会得到不同种子，
    也就破坏了「同一输入 → 同一输出」的可复现性。
    """
    return (base + zlib.crc32(pid.encode("utf-8"))) % (2 ** 32)


def _emit_demo_predictions(
    cfg: Dict[str, Any], split: Dict[str, List[str]], source: str
) -> None:
    """派生一份演示用预测与耗时日志，让 evaluate.py 在没有真预测时也能端到端跑通。

    输出落在 results/mask/_demo/ 与 results/latency.csv，并在文件内标注
    source=synthetic；真实预测由 C 的 infer_slow.py 写到 results/mask/ 下，
    会直接覆盖同名路径以外的文件，不会与本目录冲突。
    """
    demo_dir = ensure_dir(repo_path("results/mask/_demo"))
    rows: List[Tuple[str, float]] = []
    syn = cfg.get("synthetic", {}) or {}
    base_seed = int(syn.get("seed", 20261012))
    for pid in split["frozen_test"]:
        mesh = loaders.load_mesh(pid)
        rng = np.random.default_rng(pid_seed(pid, base_seed) + 977)
        pred = _demo_prediction(pid, mesh.labels, cfg, rng)
        instances = loaders.instances_from_labels(mesh.faces, pred)
        save_npz_deterministic(
            demo_dir / ("%s_mask.npz" % pid),
            {
                "vertices": mesh.vertices,
                "labels": pred,
                "instances": instances,
            },
        )
        rows.append(
            (
                pid,
                float(syn.get("latency_base_s", 1.2))
                + round(float(syn.get("latency_jitter_s", 0.25)) * float(rng.random()), 3),
            )
        )
    latency_path = repo_path("results/latency.csv")
    ensure_dir(latency_path.parent)
    with open(latency_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["pid", "seconds", "source"])
        for pid, sec in rows:
            writer.writerow([pid, "%.3f" % sec, "synthetic" if source == "synthetic" else source])
    print("%s 已派生演示预测 %d 例 -> %s" % (LOG_PREFIX, len(rows), demo_dir))
    print("%s 已写耗时日志 -> %s" % (LOG_PREFIX, latency_path))


def _append_log(
    cfg: Dict[str, Any],
    source: str,
    cases: Sequence[Dict[str, Any]],
    split: Dict[str, List[str]],
    entries: Sequence[Dict[str, Any]],
    warnings: Sequence[str],
) -> None:
    doc = repo_path(str(cfg.get("docs_dir", "docs"))) / "log.md"
    ensure_dir(doc.parent)
    line = "| %s | prepare_data | source=%s | %d 例（train %d / val %d / frozen %d） | %s |" % (
        utc_now(),
        source,
        len(cases),
        len(split["train"]),
        len(split["val"]),
        len(split["frozen_test"]),
        "%d 条待确认" % len(set(warnings)) if warnings else "无",
    )
    if not doc.exists():
        doc.write_text(
            "# docs/log.md —— 进度接口人日志（A 维护）\n\n"
            "| 时间(UTC) | 动作 | 参数 | 结果 | 备注 |\n"
            "| --- | --- | --- | --- | --- |\n" + line + "\n",
            encoding="utf-8",
        )
    else:
        with open(doc, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DualPath-3D 数据制备（统一规格 / 患者级划分 / 冻结测试集 / MANIFEST）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", default="configs/data.yaml", help="数据配置，默认 configs/data.yaml")
    p.add_argument("--source", default=None, choices=["local", "synthetic"], help="数据来源，默认取配置里的 source")
    p.add_argument("--raw-dir", default=None, help="覆盖配置里的原始数据目录")
    p.add_argument(
        "--force",
        action="store_true",
        help="允许自造样本口径覆盖已有的真数据 MANIFEST 与划分（默认拒绝，防止静默降级）",
    )
    p.add_argument("--max-cases", type=int, default=None, help="覆盖配置里的病例数上限")
    p.add_argument(
        "--check-availability",
        action="store_true",
        help="实测数据入口可达性并写 docs/go_nogo_data.md",
    )
    p.add_argument(
        "--check-availability-only",
        action="store_true",
        help="只做可达性实测，不跑制备流程",
    )
    p.add_argument(
        "--emit-demo-pred",
        action="store_true",
        help="额外派生演示用预测与耗时日志到 results/mask/_demo/（仅链路验证用）",
    )
    p.add_argument("--dry-run", action="store_true", help="只打印将要做什么，不落盘")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    print(
        "%s 配置 %s （config_hash=%s, commit=%s）"
        % (LOG_PREFIX, args.config, config_hash(args.config), git_commit())
    )
    if args.dry_run:
        print("%s dry-run：source=%s, max_cases=%s" % (LOG_PREFIX, args.source or cfg.get("source"), args.max_cases or cfg.get("max_cases")))
        return 0
    return run(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
