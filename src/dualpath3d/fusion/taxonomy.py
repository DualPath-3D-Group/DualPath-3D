# -*- coding: utf-8 -*-
"""FDI 33 类标签体系（与成员1 · 方案B 的 taxonomy.py 完全一致）。

类别顺序（全组契约，不得改）：
    index 0            : 牙龈 / 背景
    index 1..8         : 右上 11..18
    index 9..16        : 左上 21..28
    index 17..24       : 左下 31..38
    index 25..32       : 右下 41..48
以上为33类名称清单。兼容接口 tooth_index 使用共用列：1x/4x→1..8，
2x/3x→9..16；0是牙龈，17..32在该共用映射中不使用。解码必须带jaw。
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
    if unit not in range(1, 9):
        raise ValueError(f"非法 FDI: {fdi}")
    if q in (1, 4):
        return unit
    if q in (2, 3):
        return unit + 8
    raise ValueError(f"非法 FDI: {fdi}")


def fdi_of_index(idx, jaw: str = "upper"):
    """类别索引 → FDI（显示用）。

    共用列：上颌1..8→11..18、9..16→21..28；
    下颌1..8→41..48、9..16→31..38。背景标量返回None，数组返回-1。
    """
    if jaw not in ("upper", "lower"):
        raise ValueError("jaw 必须是 upper / lower")
    fdis = UPPER_FDI if jaw == "upper" else LOWER_FDI
    table = np.full(NUM_CLASSES, -1, dtype=np.int32)
    for fdi in fdis:
        table[tooth_index(fdi)] = fdi
    values = np.asarray(idx, dtype=np.int32)
    if np.any((values < 0) | (values >= NUM_CLASSES)):
        raise ValueError("类别索引越界")
    if np.any((values != GINGIVA) & (table[values] < 0)):
        raise ValueError("未使用的共用类别索引")
    if isinstance(idx, np.ndarray):
        return table[values]
    return None if int(values) == GINGIVA else int(table[values])


def describe() -> str:
    return ("33 类：0=牙龈，1..8=11-18，9..16=21-28，"
            "17..24=31-38，25..32=41-48")
