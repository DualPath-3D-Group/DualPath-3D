# -*- coding: utf-8 -*-
"""唯一指标实现（A 负责）。

任何人不得另写一份指标；唯一入口是 ``scripts/evaluate.py``。
本文件只做纯计算，不读文件、不写结果、不打印。

四个对外指标
------------
+---------------+--------------------------------------------------------------+--------+
| 字段名        | 口径                                                         | 单位   |
+===============+==============================================================+========+
| dice_macro    | 逐 FDI 牙位算 Dice 后对「GT 中出现的牙位」取均值             | ratio  |
| dice_micro    | 全牙位合并成一个前景集合算 Dice                              | ratio  |
| hd95_mm       | 逐牙位实例的对称 95 分位表面距离，再对 GT 牙位取均值         | mm     |
| recall        | 牙位召回：同 FDI 且与 GT 实例 IoU≥阈值才算命中               | ratio  |
| latency_s     | 单例推理耗时，由 results/latency.csv 汇总                    | s/case |
+---------------+--------------------------------------------------------------+--------+

口径必须写进报告
----------------
1. **HD95 用顶点集合当表面点集**（不是三角面片上采样点），单位与网格坐标一致
   （口内扫描为 mm）。对称距离 = ``max(P95(d(pred→gt)), P95(d(gt→pred)))``。
2. **Dice 以顶点为统计单位**，不是体素、也不是面片。
3. 数值一律 round 到 6 位小数；均值/标准差用总体口径（ddof=0），保证换机器重跑
   逐位一致。
4. 某牙位在 GT 里存在、预测里没有 → Dice 记 0、HD95 记 miss（不计入均值，但计入
   召回分母），两者都会写进失败案例库。
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .. import round6

METRIC_FIELDS: Tuple[str, ...] = (
    "metric",
    "value",
    "unit",
    "n",
    "commit",
    "config_hash",
    "timestamp",
)

_MAX_BLOCK_BYTES = 6.0e7  # numpy 回退路径的单块内存上限（约 60 MB）


# ---------------------------------------------------------------------------
# 表面距离
# ---------------------------------------------------------------------------
def surface_distances(
    points_a: np.ndarray, points_b: np.ndarray, chunk: Optional[int] = None
) -> np.ndarray:
    """对 a 里每个点，求它到 b 中最近点的距离。

    有 scipy 时走 cKDTree；没有 scipy 时走分块 numpy（内存受控），
    两条路径在同一份输入上给出一致结果，保证 clean machine 也能复算。
    """
    a = np.asarray(points_a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(points_b, dtype=np.float64).reshape(-1, 3)
    if a.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    if b.shape[0] == 0:
        return np.full(a.shape[0], np.inf, dtype=np.float64)
    try:
        from scipy.spatial import cKDTree  # type: ignore

        dist, _ = cKDTree(b).query(a, k=1)
        return np.asarray(dist, dtype=np.float64)
    except Exception:
        if chunk is None:
            chunk = max(1, min(2048, int(_MAX_BLOCK_BYTES / (24.0 * b.shape[0]))))
        out = np.empty(a.shape[0], dtype=np.float64)
        for start in range(0, a.shape[0], chunk):
            block = a[start : start + chunk]
            diff = block[:, None, :] - b[None, :, :]
            out[start : start + chunk] = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff)).min(
                axis=1
            )
        return out


def hd95_for_instance(pred_points: np.ndarray, gt_points: np.ndarray) -> float:
    """一个牙位实例的对称 95 分位表面距离（单位 mm）。"""
    pred = np.asarray(pred_points, dtype=np.float64).reshape(-1, 3)
    gt = np.asarray(gt_points, dtype=np.float64).reshape(-1, 3)
    if pred.shape[0] == 0 or gt.shape[0] == 0:
        return float("inf")
    d_p2g = surface_distances(pred, gt)
    d_g2p = surface_distances(gt, pred)
    return float(max(np.percentile(d_p2g, 95), np.percentile(d_g2p, 95)))


# ---------------------------------------------------------------------------
# Dice / IoU
# ---------------------------------------------------------------------------
def _mask_for(labels: np.ndarray, cls: int) -> np.ndarray:
    return np.asarray(labels).reshape(-1) == int(cls)


def dice_for_class(pred_labels: np.ndarray, gt_labels: np.ndarray, cls: int) -> float:
    """单个 FDI 牙位的顶点级 Dice；两侧都为空约定返回 0.0。"""
    p = _mask_for(pred_labels, cls)
    g = _mask_for(gt_labels, cls)
    denom = int(p.sum()) + int(g.sum())
    if denom == 0:
        return 0.0
    inter = int(np.logical_and(p, g).sum())
    return 2.0 * inter / denom


def dice_macro(
    pred_labels: np.ndarray, gt_labels: np.ndarray, classes: Optional[Iterable[int]] = None
) -> float:
    """逐牙位 Dice 后取均值。classes 缺省取 GT 中出现的所有非零牙位。"""
    if classes is None:
        classes = [int(c) for c in np.unique(np.asarray(gt_labels)) if int(c) != 0]
    classes = sorted(int(c) for c in classes)
    if not classes:
        return 0.0
    return float(np.mean([dice_for_class(pred_labels, gt_labels, c) for c in classes]))


def dice_micro(pred_labels: np.ndarray, gt_labels: np.ndarray) -> float:
    """全牙位合并成一个前景集合后的 Dice（背景不计）。"""
    p = np.asarray(pred_labels).reshape(-1) != 0
    g = np.asarray(gt_labels).reshape(-1) != 0
    denom = int(p.sum()) + int(g.sum())
    if denom == 0:
        return 0.0
    return 2.0 * int(np.logical_and(p, g).sum()) / denom


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a).reshape(-1).astype(bool)
    b = np.asarray(mask_b).reshape(-1).astype(bool)
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    return int(np.logical_and(a, b).sum()) / union


# ---------------------------------------------------------------------------
# 牙位召回
# ---------------------------------------------------------------------------
def _instance_fdi_table(instances: np.ndarray, labels: np.ndarray) -> Dict[int, int]:
    """实例号 -> FDI（取该实例内顶点标签的众数；并列时取较小 FDI，保证确定性）。"""
    table: Dict[int, int] = {}
    instances = np.asarray(instances).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    for inst in np.unique(instances):
        inst = int(inst)
        if inst == 0:
            continue
        vals, counts = np.unique(labels[instances == inst], return_counts=True)
        best = int(vals[np.argmax(counts)])
        for val, cnt in zip(vals, counts):
            if cnt == counts.max():
                best = min(best, int(val))
        table[inst] = best
    return table


def recall_localization(
    pred_labels: np.ndarray,
    pred_instances: np.ndarray,
    gt_labels: np.ndarray,
    gt_instances: np.ndarray,
    iou_thr: float = 0.5,
) -> Tuple[float, List[Dict[str, Any]]]:
    """牙位召回：GT 每颗牙是否被「同 FDI 且 IoU ≥ 阈值」的预测实例命中。

    返回 ``(recall, detail_list)``；detail 里逐颗牙给出命中情况，供失败案例库直接用。
    """
    pred_labels = np.asarray(pred_labels).reshape(-1)
    gt_labels = np.asarray(gt_labels).reshape(-1)
    gt_instances = np.asarray(gt_instances).reshape(-1)
    pred_instances = np.asarray(pred_instances).reshape(-1)

    gt_table = _instance_fdi_table(gt_instances, gt_labels)
    pred_table = _instance_fdi_table(pred_instances, pred_labels)
    pred_masks = {i: (pred_instances == i) for i in pred_table}

    detail: List[Dict[str, Any]] = []
    hits = 0
    for gt_inst in sorted(gt_table):
        fdi = gt_table[gt_inst]
        gt_mask = gt_instances == gt_inst
        best_iou = 0.0
        for pred_inst in sorted(pred_table):
            if pred_table[pred_inst] != fdi:
                continue
            value = iou(gt_mask, pred_masks[pred_inst])
            if value > best_iou:
                best_iou = value
        hit = best_iou >= float(iou_thr)
        hits += int(hit)
        detail.append(
            {
                "gt_instance": int(gt_inst),
                "fdi": int(fdi),
                "best_iou": round6(best_iou),
                "hit": bool(hit),
            }
        )
    recall = float(hits / len(detail)) if detail else 0.0
    return recall, detail


# ---------------------------------------------------------------------------
# 单例汇总
# ---------------------------------------------------------------------------
def per_case_metrics(
    vertices: np.ndarray,
    pred_labels: np.ndarray,
    pred_instances: np.ndarray,
    gt_labels: np.ndarray,
    gt_instances: np.ndarray,
    iou_thr: float = 0.5,
) -> Dict[str, Any]:
    """一个病例的全部指标，并直接给出失败原因标签（供 results/failure_cases/ 用）。"""
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    gt_labels = np.asarray(gt_labels).reshape(-1)
    pred_labels = np.asarray(pred_labels).reshape(-1)
    if pred_labels.shape[0] != gt_labels.shape[0]:
        raise ValueError(
            "预测顶点数 %d 与 GT 顶点数 %d 不一致：预测必须与 GT 同拓扑对齐"
            % (pred_labels.shape[0], gt_labels.shape[0])
        )

    classes = [int(c) for c in np.unique(gt_labels) if int(c) != 0]
    dice_m = dice_macro(pred_labels, gt_labels, classes)
    dice_u = dice_micro(pred_labels, gt_labels)
    recall, detail = recall_localization(
        pred_labels, pred_instances, gt_labels, gt_instances, iou_thr
    )

    hd95_values: List[float] = []
    missed: List[int] = []
    for cls in classes:
        gt_mask = gt_labels == cls
        pred_mask = pred_labels == cls
        if not pred_mask.any():
            missed.append(cls)
            continue
        value = hd95_for_instance(vertices[pred_mask], vertices[gt_mask])
        if np.isfinite(value):
            hd95_values.append(value)
        else:
            missed.append(cls)

    failures: List[str] = []
    if missed:
        failures.append("missing_fdi:" + ",".join(str(c) for c in missed))
    if dice_m < 0.5:
        failures.append("low_dice_macro")
    if recall < 0.95:
        failures.append("low_recall")

    return {
        "n_vertices": int(gt_labels.shape[0]),
        "n_gt_teeth": len(classes),
        "n_hit": int(sum(1 for d in detail if d["hit"])),
        "dice_macro": round6(dice_m),
        "dice_micro": round6(dice_u),
        "hd95_mm": round6(float(np.mean(hd95_values))) if hd95_values else None,
        "hd95_n": len(hd95_values),
        "recall": round6(recall),
        "missed_fdi": missed,
        "per_tooth": detail,
        "failures": failures,
    }


def aggregate(values: Sequence[float]) -> Dict[str, Any]:
    """均值 / 标准差 / 极值 / 样本数。std 用总体口径（ddof=0），换机器逐位一致。"""
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n": int(arr.size),
        "mean": round6(float(arr.mean())),
        "std": round6(float(arr.std(ddof=0))),
        "min": round6(float(arr.min())),
        "max": round6(float(arr.max())),
    }


def metric_record(
    metric: str,
    value: Any,
    unit: str,
    n: int,
    commit: str,
    config_hash_value: str,
    timestamp: str,
) -> Dict[str, Any]:
    """按固定字段产出一条结果记录（字段顺序即 METRIC_FIELDS，不得增删改名）。"""
    return {
        "metric": metric,
        "value": round6(value),
        "unit": unit,
        "n": int(n),
        "commit": commit,
        "config_hash": config_hash_value,
        "timestamp": timestamp,
    }


def validate_record(record: Dict[str, Any]) -> None:
    """任何结果 JSON 都必须通过这道字段校验，缺字段或改名直接报错。"""
    missing = [f for f in METRIC_FIELDS if f not in record]
    extra = [k for k in record if k not in METRIC_FIELDS]
    if missing:
        raise ValueError("结果记录缺少字段: %s" % missing)
    if extra:
        raise ValueError("结果记录出现未约定字段: %s（字段固定为 %s）" % (extra, list(METRIC_FIELDS)))
