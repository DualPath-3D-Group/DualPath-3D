# -*- coding: utf-8 -*-
"""E6：语义概率 → 原始 MRF 标签 → 窄带 α-expansion 图割 → 病例级置信度路由。

这一层是「语义快路」与「几何慢路」之间的桥：

    32 类稀疏概率 → build_prob33（共用索引，按颌过滤）→ 全分辨率 p33
    原始 MRF（``refine_labels_mrf``，β=0.8）给出初始标签 init_labels
    ``apply_chain`` 只在牙-牙窄带内做多标签图割，并用无监督判据做病例级路由

设计纪律：
* 图割只改窄带内的顶点，窄带外一律回滚（保护项越权必须为 0）；
* 路由判据只用概率（p33[新类] 与 p33[旧类] 的大小关系），不读 GT；
* 不重新训练、不重跑分割模型，只消费上游 prob_33。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .graphcut import run_cut
from .mesh import fragment_guard, vertex_adjacency
from .pipeline import CutConfig, _smooth_prob, build_band, energy_terms
from .taxonomy import GINGIVA, NUM_CLASSES, tooth_index


# 按成员1交付记录继承成员2的 val 配置；路由阈值不在此配置内。
DEFAULT_CUT: Dict[str, Any] = {
    "band_mode": "contact",
    "band_rings": 1,
    "lam": 12.0,
    "weight_mode": "gauss",
    "sigma_n_deg": 40.0,
    "sigma_k_mult": 1.0,
    "len_power": 0.0,
    "a_n": 0.6,
    "a_k": 0.2,
    "a_l": 0.2,
    "smooth_normals": 2,
    "smooth_curv": 2,
    "unary_smooth": 0,
    "cand_topk": 0,
    "cand_p_min": 0.3,
    "passes": 2,
    "max_sweeps": 5,
    "post_lcc": True,
    "use_geometry": True,
    "free_tooth_only": False,
}


def default_cut_config() -> CutConfig:
    return CutConfig(**DEFAULT_CUT)


FDI_BY_JAW = {
    "upper": [11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28],
    "lower": [31, 32, 33, 34, 35, 36, 37, 38, 41, 42, 43, 44, 45, 46, 47, 48],
}


def fdi_to_local(labels: np.ndarray, jaw: str) -> np.ndarray:
    """FDI → 本颌本地索引 0..16（可逆；绕开 3x/4x 共用索引无法回推的问题）。"""
    fdis = FDI_BY_JAW[jaw]
    lab = np.asarray(labels, dtype=np.int32)
    out = np.zeros_like(lab)
    for k, fdi in enumerate(fdis, start=1):
        out[lab == fdi] = k
    return out


def local_to_fdi(local: np.ndarray, jaw: str) -> np.ndarray:
    table = np.asarray([0] + FDI_BY_JAW[jaw], dtype=np.int32)
    return table[np.asarray(local, dtype=np.int32)]


def fdi_to_index(labels: np.ndarray) -> np.ndarray:
    """FDI 码 → 33 类共用索引（31..38 → 1..8，41..48 → 9..16）。"""
    out = np.full(np.asarray(labels).shape, GINGIVA, dtype=np.int32)
    for fdi in np.unique(np.asarray(labels)):
        if int(fdi) == 0:
            continue
        out[np.asarray(labels) == fdi] = tooth_index(int(fdi))
    return out


def index_to_fdi(idx: np.ndarray, jaw: str) -> np.ndarray:
    """共用列 → FDI；按 tooth_index 反向建表，保留下颌象限顺序。"""
    if jaw not in FDI_BY_JAW:
        raise ValueError("jaw 必须是 upper / lower")
    idx = np.asarray(idx, dtype=np.int32)
    table = np.full(NUM_CLASSES, -1, dtype=np.int32)
    table[GINGIVA] = 0
    for fdi in FDI_BY_JAW[jaw]:
        table[tooth_index(fdi)] = fdi
    if np.any((idx < 0) | (idx >= NUM_CLASSES)):
        raise ValueError("类别索引越界")
    if np.any(table[idx] < 0):
        raise ValueError("索引不是该共用标签空间的有效列")
    return table[idx]


@dataclass
class ChainResult:
    labels: np.ndarray            # 最终标签（与 init_labels 同标签空间）
    routed_back: bool             # 是否整例退回 MRF
    bad_ratio: float              # 低置信改动占比（路由判据）
    band_ratio: float
    changed_ratio: float
    violations: int               # 窄带外改动（必须 0）
    reverted: int                 # 孤岛回滚处数
    energy: Optional[Tuple[float, float]] = None


def apply_chain(
    vertices: np.ndarray,
    faces: np.ndarray,
    prob33: np.ndarray,
    init_fdi: np.ndarray,
    jaw: str,
    cfg: Optional[CutConfig] = None,
    route_tau: Optional[float] = None,
) -> ChainResult:
    """在 ``init_fdi``（通常为原始 MRF 输出，FDI 码）上做窄带图割。

    内部把标签与概率一起换到「本颌本地 0..16」空间。共用列映射为
    1x/4x → 1..8、2x/3x → 9..16；因此必须带颌别解码。
    37 与 47 在同一颌内并不同列，不能使用简单的“下颌 +20”反向映射。
    本地空间与 FDI 一一对应，主链往返无损。

    ``route_tau=None`` 表示不路由（纯 E6）；阈值应在 val 上选好后冻结。
    """
    cfg = cfg or default_cut_config()
    verts = np.asarray(vertices, dtype=np.float32)
    faces_i = np.asarray(faces).astype(np.int64)
    prob = np.asarray(prob33, dtype=np.float32)
    if prob.shape[0] != verts.shape[0]:
        raise ValueError("prob33 顶点数 %d 与网格顶点数 %d 不一致" % (prob.shape[0], verts.shape[0]))
    if jaw not in FDI_BY_JAW:
        raise ValueError("jaw 必须是 upper / lower")

    fdis = FDI_BY_JAW[jaw]
    cols = [GINGIVA] + [tooth_index(f) for f in fdis]
    p_local = prob[:, cols]                       # (V, 17)，列 0 = 牙龈
    init_local = fdi_to_local(init_fdi, jaw)

    A = vertex_adjacency(faces_i, verts.shape[0])
    band = build_band(init_local, A, cfg.band_rings, cfg.band_mode, cfg.free_tooth_only)
    r, c, w = energy_terms(verts, faces_i, A, init_local, cfg)
    p_used = p_local if cfg.unary_smooth <= 0 else _smooth_prob(p_local, A, cfg.unary_smooth)

    lab, stats = run_cut(p_used, init_local, r, c, w, band, max_sweeps=cfg.max_sweeps,
                         cand_topk=cfg.cand_topk, cand_p_min=cfg.cand_p_min)
    for _ in range(max(1, int(cfg.passes)) - 1):
        band2 = build_band(lab, A, cfg.band_rings, cfg.band_mode, cfg.free_tooth_only)
        lab, _ = run_cut(p_used, lab, r, c, w, band2, max_sweeps=cfg.max_sweeps)
        band = band | band2

    if cfg.post_lcc:
        lab, reverted = fragment_guard(lab, init_local, band, A)
    else:
        reverted = 0

    ch = lab != init_local
    violations = int((ch & ~band).sum())
    ar = np.arange(len(lab))
    bad_ratio = float(((p_local[ar, lab] < p_local[ar, init_local]) & ch).sum() / max(int(ch.sum()), 1))

    routed = route_tau is not None and bad_ratio > float(route_tau)
    final_local = init_local.copy() if routed else lab
    energy = (stats.get("energy_before"), stats.get("energy_after"))
    return ChainResult(
        labels=local_to_fdi(final_local, jaw),
        routed_back=bool(routed),
        bad_ratio=round(bad_ratio, 4),
        band_ratio=round(float(band.mean()), 4),
        changed_ratio=round(float(ch.mean()), 4),
        violations=violations,
        reverted=int(reverted),
        energy=energy,
    )


__all__ = [
    "ChainResult", "DEFAULT_CUT", "FDI_BY_JAW", "NUM_CLASSES", "apply_chain",
    "default_cut_config", "fdi_to_index", "fdi_to_local", "index_to_fdi", "local_to_fdi",
]
