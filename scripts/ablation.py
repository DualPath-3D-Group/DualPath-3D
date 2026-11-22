# -*- coding: utf-8 -*-
"""消融 / 配置对比表。

每一行只改一个开关，其余取 ``pipeline.DEFAULT``。输出到 stdout，也可以
``--csv results/ablation.csv`` 落盘给文档引用。

    python scripts/ablation.py --split val
    python scripts/ablation.py --split frozen_test --csv results/ablation.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from dualpath3d.geometry import io, pipeline, regiongrow  # noqa: E402

#: (标签, 方法, 覆盖参数)
#: 注意：``full`` 现在就是 number="seed"（vn 版起默认），
#: ``num_order`` 是旧的 order 默认，保留作对照。
CONFIGS = [
    ("full", "pipeline", {}),                               # = seed 默认
    ("num_order", "pipeline", dict(number="order")),        # 旧默认对照
    ("no_sb_gate", "pipeline", dict(sb_min=-99.0)),
    ("no_presence", "pipeline", dict(presence=False)),
    ("seed_mid", "pipeline", dict(seed_mode="mid")),
    ("seed_max", "pipeline", dict(seed_mode="max")),
    ("no_refine", "pipeline", dict(refine=0)),
    ("no_clean", "pipeline", dict(clean=False)),
    ("num_template", "pipeline", dict(number="template")),
    ("no_template_split", "pipeline", dict(gap_f=99.0)),
    ("region_grow", "regiongrow", dict(max_normal=30.0, max_dih=20.0)),
    ("region_grow_core", "regiongrow", dict(seeds="core")),
]


def eval_one(split, method, opts):
    mm = io.metrics_module()
    hit = gt = 0
    dm, du, hd = [], [], []
    for pid in io.splits()[split]:
        r = (regiongrow.region_growing_pid(pid, **opts) if method == "regiongrow"
             else pipeline.segment_case(pid, **opts))
        m = mm.per_case_metrics(r["v"], r["pred_lab"], r["pred_inst"],
                                r["lab"], r["ginst"])
        hit += m["n_hit"]
        gt += m["n_gt_teeth"]
        dm.append(m["dice_macro"])
        du.append(m["dice_micro"])
        if m["hd95_mm"] is not None:
            hd.append(m["hd95_mm"])
    return dict(recall=hit / gt if gt else 0.0, hit=hit, gt=gt,
                dice_macro=float(np.mean(dm)), dice_micro=float(np.mean(du)),
                hd95_mm=float(np.mean(hd)) if hd else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rows = []
    print("%-18s %7s %9s %10s %8s %s" %
          ("config", "recall", "dice_mac", "dice_mic", "hd95", "hit/gt"))
    for tag, method, opts in CONFIGS:
        m = eval_one(a.split, method, opts)
        print("%-18s %.4f  %.4f    %.4f   %.3f   %d/%d" % (
            tag, m["recall"], m["dice_macro"], m["dice_micro"],
            m["hd95_mm"] if m["hd95_mm"] is not None else float("nan"),
            m["hit"], m["gt"]))
        rows.append(dict(config=tag, method=method, split=a.split, **m))
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("saved", a.csv)
