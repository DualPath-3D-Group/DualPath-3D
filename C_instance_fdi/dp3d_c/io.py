# -*- coding: utf-8 -*-
"""路径与数据读取。

数据一律直接复用 B（成员 B 阶段二）已经处理好的资产，不重复拷贝大文件：

    <B_ROOT>/data/processed/<pid>.npz              顶点 / 面片 / GT 顶点标签 / GT 实例号
    <B_ROOT>/results/mask_fast_binary/<pid>_mask.npz  阶段一 B 的牙齿 mask（vertex mask）
    <B_ROOT>/data/splits/patient_split.json          train / val / frozen_test 划分
    <B_ROOT>/dp3d/eval/metrics.py                    A 的唯一下游指标实现

B_ROOT 默认指向同一最终交付包中的 `../B_fastpath`，也可以用环境变量
DP3D_B_ROOT 覆盖。
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STAGE2 = os.path.dirname(HERE)

B_ROOT = os.environ.get(
    "DP3D_B_ROOT", os.path.join(_STAGE2, "B_fastpath")
)
PROC = os.path.join(B_ROOT, "data", "processed")
MASK_DIR = os.path.join(B_ROOT, "results", "mask_fast_binary")
SPLIT_FILE = os.path.join(B_ROOT, "data", "splits", "patient_split.json")
OUT_DIR = os.path.join(HERE, "results")


def splits():
    with open(SPLIT_FILE, encoding="utf-8") as fh:
        return json.load(fh)


def load_case(pid):
    """读取一个病例的网格与 GT。

    Returns
    -------
    dict(v, faces, labels, instances)
        v        (N,3) float64  顶点坐标（mm）
        faces    (F,3) int      三角面片
        labels   (N,)  int      GT FDI 标签，0 = 牙龈
        instances(N,)  int      GT 牙齿实例号，0 = 牙龈
    """
    g = np.load(os.path.join(PROC, pid + ".npz"))
    return dict(
        v=g["vertices"].astype(np.float64),
        faces=g["faces"].astype(np.int64),
        labels=g["labels"].astype(np.int64),
        instances=g["instances"].astype(np.int64),
    )


def load_mask(pid, mask_dir=None):
    """B 阶段一输出的顶点级牙齿 mask（bool, 长度 = 顶点数）。"""
    path = os.path.join(mask_dir or MASK_DIR, pid + "_mask.npz")
    return np.load(path)["labels"] == 1


def have_mask(pid, mask_dir=None):
    return os.path.exists(os.path.join(mask_dir or MASK_DIR, pid + "_mask.npz"))


def metrics_module():
    """A 的唯一指标实现（dp3d.eval.metrics）；不进 dp3d_c 包，避免复制指标。"""
    import sys

    if B_ROOT not in sys.path:
        sys.path.insert(0, B_ROOT)
    from dp3d.eval import metrics  # noqa: WPS433  (runtime import on purpose)

    return metrics
