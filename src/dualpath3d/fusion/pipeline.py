# -*- coding: utf-8 -*-
"""方案C 主流程：E4 → 边界窄带 → α-expansion 图割 → E5。

    输入（契约字段）：verts / faces / prob_33 (+ gt 仅用于评测)
    输出：
        labels_e1 : 33 类单路（argmax + 每类最大连通块）
        labels_e4 : 成员1 门控修复版（对照基线）
        labels_e5 : 本方案（窄带图割）
        band      : 边界窄带（布尔，可视化/审计用）
        stats     : 窄带占比、改动占比、能量前后、耗时

与分工卡的一一对应：
    §二.1 窄带生成      → build_band()
    §二.2 图割能量      → energy_terms()（一元 -log p；二元 λ1 法向/曲率/边长）
    §二.3 求解          → graphcut.run_cut()（PyMaxflow，单例 < 1 s）
    §二.4 多标签        → α-expansion，窄带内可能出现多颗牙
    §二.5 回写与校验    → 只替换窄带内标签 + 保护项断言 + 每类最大连通块
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from . import baseline_e4 as B4
from .graphcut import run_cut
from .mesh import (boundary_band, edge_features, fix_face_winding,
                   fragment_guard, instance_boundary, largest_cc_per_class,
                   mean_curvature, smooth_vertex_field, smoothness_weights,
                   vertex_adjacency, vertex_normals)


@dataclass
class CutConfig:
    band_rings: int = 1          # 窄带宽度 w（环数）：val 上 {1,2,3} 选 1
    band_mode: str = "contact"   # all=任何类边界; contact=仅牙-牙边界（分工卡 §二.1 的"实例"义）
    lam: float = 12.0            # 二元项总权重 λ：val 上 {0.5..20} 选 12
    weight_mode: str = "gauss"   # gauss（锐几何）/ linear（分工卡字面式）
    a_n: float = 0.6             # 法向夹角占比（仅 linear）
    a_k: float = 0.2             # 曲率差占比（仅 linear）
    a_l: float = 0.2             # 边长（跨缝桥）占比（仅 linear）
    sigma_n_deg: float = 40.0    # gauss：法向夹角的尺度（val 上 {15,25,40} 选 40）
    sigma_k_mult: float = 1.0    # gauss：曲率差的尺度（× p90）
    len_power: float = 0.0       # gauss：(Lmed/L)^p，p=0 关闭长度项（val 上 p=1 无增益）
    smooth_normals: int = 2      # 法向拉普拉斯平滑次数（分工卡坑点）
    smooth_curv: int = 2
    unary_smooth: int = 0        # 一元概率的邻域平滑次数（0=干净，按原 prob_33）
    cand_topk: int = 0           # 候选类补充：窄带内 p33 top-k（0=只用邻接标签）
    cand_p_min: float = 0.30
    passes: int = 2              # 图割轮数：第 2 轮按 E5 重建窄带再切（val 上 pass2 收敛）
    max_sweeps: int = 5
    post_lcc: bool = True        # 每类最大连通块：不过分割保险丝
    use_geometry: bool = True    # False = 只用一元项（消融）
    free_tooth_only: bool = False  # True 时只放开"牙齿顶点"，不放开牙龈边

    @classmethod
    def from_dict(cls, d: dict) -> "CutConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class CaseResult:
    pid: str
    labels_e1: np.ndarray
    labels_e4: np.ndarray
    labels_e5: np.ndarray
    band: np.ndarray
    changed: np.ndarray
    stats: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


def e4_labels(prob33: np.ndarray, faces: np.ndarray, verts: np.ndarray,
              A: sp.csr_matrix | None = None, W: sp.csr_matrix | None = None):
    """复刻成员1 的 E1/E4（见 baseline_e4 模块头）。"""
    if A is None:
        A = vertex_adjacency(faces, verts.shape[0])
    if W is None:
        from .mesh import edge_weights_compat
        W = edge_weights_compat(verts, faces, A)
    e1 = largest_cc_per_class(prob33.argmax(axis=1).astype(np.int32), A)
    boundary = instance_boundary(e1, A)
    band = boundary_band(boundary, A, rings=B4.BAND_RINGS)
    gate = B4.gate_mask(prob33, band)
    repaired, _, _ = B4.icm_repair(prob33, gate, W, e1)
    e4 = largest_cc_per_class(repaired.astype(np.int32), A)
    return e1, e4, alpha_gate_ratio(gate)


def alpha_gate_ratio(gate: np.ndarray) -> float:
    return float(gate.mean()) if gate.size else 0.0


def _smooth_prob(prob: np.ndarray, A: sp.csr_matrix, iters: int) -> np.ndarray:
    """一元概率的邻域平滑（可选）：p ← 0.5p + 0.5·mean(neighbors)，再归一化。

    只影响图割的数据项，不改上游概率本身；用于验证"块状 NN 上采样概率"
    是否会把边界钉在采样格上（消融项，默认关闭）。
    """
    deg = np.asarray(A.sum(axis=1)).ravel() + 1e-9
    p = np.asarray(prob, dtype=np.float32).copy()
    for _ in range(max(0, iters)):
        p = 0.5 * p + 0.5 * np.asarray(A @ p) / deg[:, None]
        p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-8)
    return p


def build_band(labels: np.ndarray, A: sp.csr_matrix, rings: int,
               mode: str = "all", tooth_only: bool = False) -> np.ndarray:
    """窄带种子 = 实例边界。

    mode="all"     : 任何标签变化处（牙-牙 + 牙-牙龈 + 牙龈内部）
    mode="contact" : 只有"两颗不同牙"的交界（pred_instance 的 Voronoi 边界），
                     这是分工卡 §二.1 的字面义，窄带最窄、只做"外科手术"。
    """
    if mode == "contact":
        coo = A.tocoo()
        lr, lc = labels[coo.row], labels[coo.col]
        diff = (lr != lc) & (lr > 0) & (lc > 0)
        seeds = np.zeros(labels.shape[0], dtype=bool)
        seeds[coo.row[diff]] = True
        seeds[coo.col[diff]] = True
    else:
        seeds = instance_boundary(labels, A)
    if tooth_only:
        seeds &= (labels > 0)
    return boundary_band(seeds, A, rings=max(1, int(rings)))


def energy_terms(verts, faces, A, labels, cfg: CutConfig):
    """返回 (边 r, c, 权重 w)。
    权重 = λ · s_ij；s 由法向夹角 / 曲率差 / 边长三部分组成。
    """
    # 先统一绕向，否则顶点法向是噪声（见 mesh.fix_face_winding 的说明）
    faces_c = fix_face_winding(faces)
    normals = smooth_vertex_field(vertex_normals(verts, faces_c), A, cfg.smooth_normals)
    curv = mean_curvature(verts, A, smooth_iters=cfg.smooth_curv)
    feats = edge_features(verts, normals, curv, A)
    if cfg.use_geometry:
        s = smoothness_weights(feats, mode=cfg.weight_mode, a_n=cfg.a_n,
                               a_k=cfg.a_k, a_l=cfg.a_l,
                               sigma_n_deg=cfg.sigma_n_deg,
                               sigma_k_mult=cfg.sigma_k_mult,
                               len_power=cfg.len_power)
    else:
        s = np.ones_like(feats["theta"])
    w = (cfg.lam * s).astype(np.float64)
    return feats["row"], feats["col"], w


def run_case(pid: str, verts: np.ndarray, faces: np.ndarray, prob33: np.ndarray,
             cfg: CutConfig, *, with_e4: bool = True) -> CaseResult:
    t = {}
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    prob33 = np.asarray(prob33, dtype=np.float32)

    t0 = time.perf_counter()
    A = vertex_adjacency(faces, verts.shape[0])
    gate_ratio = None
    if with_e4:
        e1, e4, gate_ratio = e4_labels(prob33, faces, verts, A)
    else:
        e1 = e4 = largest_cc_per_class(prob33.argmax(1).astype(np.int32), A)
    t["e4"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    band = build_band(e4, A, cfg.band_rings, cfg.band_mode, cfg.free_tooth_only)
    t["band"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    r, c, w = energy_terms(verts, faces, A, e4, cfg)
    t["energy_build"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    p_used = prob33
    if cfg.unary_smooth > 0:
        p_used = _smooth_prob(prob33, A, cfg.unary_smooth)
    e5_raw, st = run_cut(p_used, e4, r, c, w, band, max_sweeps=cfg.max_sweeps,
                         cand_topk=cfg.cand_topk, cand_p_min=cfg.cand_p_min)
    for _ in range(max(1, int(cfg.passes)) - 1):
        band2 = build_band(e5_raw, A, cfg.band_rings, cfg.band_mode, cfg.free_tooth_only)
        e5_raw, st2 = run_cut(p_used, e5_raw, r, c, w, band2, max_sweeps=cfg.max_sweeps,
                              cand_topk=cfg.cand_topk, cand_p_min=cfg.cand_p_min)
        band = band | band2
        st["moves"] = st.get("moves", 0) + st2.get("moves", 0)
        st["sweeps"] = st.get("sweeps", 0) + st2.get("sweeps", 0)
        st["candidates"] = sorted(set(st.get("candidates", [])) | set(st2.get("candidates", [])))
    t["graphcut"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    viol_raw = int(((e5_raw != e4) & ~band).sum())
    reverted = 0
    if cfg.post_lcc:
        e5, reverted = fragment_guard(e5_raw, e4, band, A)
    else:
        e5 = e5_raw
    t["post"] = time.perf_counter() - t0

    changed = e5 != e4
    violations = int((changed & ~band).sum())
    stats = {
        "vertices": int(verts.shape[0]),
        "band_vertices": int(band.sum()),
        "band_ratio": round(float(band.mean()), 4),
        "changed_vertices": int(changed.sum()),
        "changed_ratio": round(float(changed.mean()), 4),
        "in_band_changed_ratio": round(float(changed[band].mean()) if band.any() else 0.0, 4),
        "protected_violations": violations,
        "protected_violations_raw": viol_raw,
        "fragments_reverted": int(reverted),
        "candidates": st.get("candidates", []),
        "sweeps": st.get("sweeps", 0),
        "moves": st.get("moves", 0),
        "energy_before": st.get("energy_before"),
        "energy_after": st.get("energy_after"),
        "gate_ratio_e4": None if gate_ratio is None else round(float(gate_ratio), 4),
    }
    if stats["energy_before"] is not None and stats["energy_after"] is not None:
        stats["energy_delta"] = round(float(stats["energy_after"] - stats["energy_before"]), 4)
    stats["total_s"] = round(float(sum(t.values())), 4)
    return CaseResult(pid=pid, labels_e1=e1, labels_e4=e4, labels_e5=e5,
                      band=band, changed=changed, stats=stats,
                      timings={k: round(float(v), 4) for k, v in t.items()})
