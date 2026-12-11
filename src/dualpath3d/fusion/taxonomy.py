# -*- coding: utf-8 -*-
"""FDI 33 类标签体系（与成员1 · 方案B 的 taxonomy.py 完全一致）。

类别顺序（全组契约，不得改）：
    index 0            : 牙龈 / 背景
    index 1..8         : 右上 11..18
    index 9..16        : 左上 21..28
    index 17..24       : 左下 31..38
    index 25..32       : 右下 41..48
下颌 3x/4x 与上颌 1x/2x 共用索引（14 与 24 同一列），靠 jaw 字段区分。
"""
from __future__ import annotations

import numpy as np

QUADRANTS = [("upper_right", 11), ("upper_left", 21), ("lower_left", 31), ("lower_right", 41)]

FDI = [fdi for _, base in QUADRANTS for fdi in range(base, base + 8)]
CLASSES = ["gingiva"] + [f"tooth_{f}" for f in FDI]
NUM_CLASSES = len(CLASSES)            # 33
GINGIVA = 0
TOOTH_CLASSES = list(range(1, NUM_CLASSES))
UPPER_FDI = [11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER_FDI = [31, 32, 33, 34, 35, 36, 37, 38, 41, 42, 43, 44, 45, 46, 47, 48]


def tooth_index(fdi: int) -> int:
    q = fdi // 10
    unit = fdi % 10
    if q in (1, 4):
        return unit
    if q in (2, 3):
        return unit + 8
    raise ValueError(f"非法 FDI: {fdi}")


def fdi_of_index(idx, jaw: str = "upper"):
    """类别索引 → FDI（显示用）。

    **注意**：类别索引只编码"象限组 + 牙位"（1..8 与 9..16 各 8 个），
    上颌与下颌共用同一列（这是成员1 taxonomy 的既定设计，也是"按颌过滤"
    那个坑的来源）。显示成具体 FDI 时必须带 jaw：
        上颌 index 1..8 → 11..18,  9..16 → 21..28
        下颌 index 1..8 → 31..38,  9..16 → 41..48  （+20）
    """
    if isinstance(idx, np.ndarray):
        out = np.full(idx.shape, -1, dtype=np.int32)
        m = idx > 0
        f = np.asarray(FDI, dtype=np.int32)[idx[m] - 1]
        out[m] = f + (20 if jaw == "lower" else 0)
        return out
    if int(idx) == GINGIVA:
        return None
    f = FDI[int(idx) - 1]
    return f + (20 if jaw == "lower" else 0)


def describe() -> str:
    return ("33 类：0=牙龈，1..8=11-18，9..16=21-28，"
            "17..24=31-38，25..32=41-48")
