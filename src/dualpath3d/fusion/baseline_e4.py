# -*- coding: utf-8 -*-
"""E4 基线（成员1 · 方案B）的可复现副本，仅用于生成对照。

!! 这不是方案C 的方法 !! 它是成员1 交付物的最小复刻：
    E1 = argmax(prob_33) → 每类最大连通块
    门控 = 熵 H > h_thr 或 margin m < m_thr，且（边界 或 H > 1.5），预算 15%
    修复 = 门控顶点上的受保护 ICM（λ=1.2, 5 轮）+ 逐点能量回滚
    E4 = 修复后再做一次每类最大连通块
参数取值与附件 `DualPath-3D_成员1_门控修复` 的 real_eval.py 完全一致，
目的是让 E4→E5 的对照在同一台机器、同一套指标下可复现，而不依赖跨包 import。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .mesh import largest_cc_per_class

# 成员1 在 val 上选定并冻结的阈值（禁止在 test 上改）
H_THR = 1.15
M_THR = 0.22
BUDGET = 0.15
BAND_RINGS = 2
LAM = 1.2
ITERS = 5


def entropy(prob: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    p = np.clip(prob, eps, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def top1_margin(prob: np.ndarray) -> np.ndarray:
    part = np.partition(prob, -2, axis=-1)
    return (part[..., -1] - part[..., -2]).astype(np.float32)


def gate_mask(prob, boundary, *, h_thr=H_THR, m_thr=M_THR, budget_ratio=BUDGET):
    V = prob.shape[0]
    H = entropy(prob)
    M = top1_margin(prob)
    need = ((H > h_thr) | (M < m_thr)) & (boundary | (H > max(h_thr, 1.5)))
    flag = need.copy()
    budget = int(np.ceil(budget_ratio * V))
    n_flag = int(flag.sum())
    if n_flag > budget > 0:
        score = H + np.where(boundary, 0.5, 0.0)
        order = np.argsort(-score[flag])
        keep = np.zeros(n_flag, dtype=bool)
        keep[order[:budget]] = True
        idx = np.flatnonzero(flag)
        flag[:] = False
        flag[idx[keep]] = True
    return flag


def icm_repair(prob, gate, W, init_labels, *, lam=LAM, iters=ITERS, only_top_k=6):
    prob = np.asarray(prob, dtype=np.float32)
    V, C = prob.shape
    labels = np.asarray(init_labels).copy()
    logp = -np.log(np.clip(prob, 1e-9, 1.0))
    deg = np.asarray(W.sum(axis=1)).ravel()
    idx = np.flatnonzero(gate)
    if idx.size == 0:
        return labels, labels.copy(), 0
    topk = np.argpartition(-prob[idx], kth=min(only_top_k, C - 1), axis=1)[:, :only_top_k]
    allowed = np.zeros((idx.size, C), dtype=bool)
    allowed[np.arange(idx.size)[:, None], topk] = True
    before = labels.copy()
    for _ in range(iters):
        onehot = np.eye(C, dtype=np.float32)[labels]
        aff = np.asarray(W @ onehot)
        energy = logp + lam * (deg[:, None] - aff)
        cand = np.where(allowed, energy[idx], np.inf)
        new = np.argmin(cand, axis=1).astype(np.int32)
        if np.array_equal(new, labels[idx]):
            break
        labels[idx] = new
    # 逐点回滚：任何"改了反而更差"的顶点恢复原标签
    onehot = np.eye(C, dtype=np.float32)[labels]
    aff = np.asarray(W @ onehot)
    energy = logp + lam * (deg[:, None] - aff)
    worse = energy[idx, labels[idx]] > energy[idx, before[idx]] + 1e-6
    labels[idx[worse]] = before[idx[worse]]
    return labels, before, int((labels != before).sum())
