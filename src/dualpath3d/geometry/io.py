# -*- coding: utf-8 -*-
"""Path and data access used by the geometry/FDI stage.

All assets now live in the product-level repository layout:

    data/processed/<pid>.npz
    results/fastpath/masks/<pid>_mask.npz
    data/splits/patient_split.json
    src/dualpath3d/eval/metrics.py

Environment variables can relocate the data and result roots without changing
the package layout.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .. import REPO_ROOT

DATA_ROOT = os.environ.get("DP3D_DATA_ROOT", str(REPO_ROOT / "data"))
RESULTS_ROOT = os.environ.get("DP3D_RESULTS_ROOT", str(REPO_ROOT / "results"))
PROC = os.path.join(DATA_ROOT, "processed")
MASK_DIR = os.path.join(RESULTS_ROOT, "fastpath", "masks")
SPLIT_FILE = os.path.join(DATA_ROOT, "splits", "patient_split.json")
OUT_DIR = os.path.join(RESULTS_ROOT, "geometry")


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
    """Load the vertex-level semantic tooth mask for one case."""
    path = os.path.join(mask_dir or MASK_DIR, pid + "_mask.npz")
    return np.load(path)["labels"] == 1


def have_mask(pid, mask_dir=None):
    return os.path.exists(os.path.join(mask_dir or MASK_DIR, pid + "_mask.npz"))


def metrics_module():
    """Return the single shared metric implementation."""
    from ..eval import metrics

    return metrics
