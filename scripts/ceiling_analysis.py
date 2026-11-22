# -*- coding: utf-8 -*-
"""召回上界分析：阶段一 mask 决定了 C 能做到的上限。

C 的输出永远是 B 的 mask 的子集。对一颗 GT 牙 G，若预测 pred ⊆ mask，则

    IoU(pred, G) <= |mask ∩ G| / |G|      （取 pred = mask ∩ G 时取等）

所以 |mask ∩ G| / |G| < 0.5 的牙，任何分块/编号算法都救不回来——这是
阶段一直接决定的「不可回收」牙。

dice_micro 同理：GT 牙齿顶点集合为 G，pred ⊆ mask，

    dice(pred, G) <= 2|mask ∩ G| / (|mask ∩ G| + |G|)   （pred = mask ∩ G）

这个值才是 C 在 dice_micro 上的真天花板；它通常**高于**直接把整个 mask
当预测的 dice(mask, G)，因为 mask 里混进来的牙龈顶点可以被丢掉。

用法
    python scripts/ceiling_analysis.py --split frozen_test
    python scripts/ceiling_analysis.py --split frozen_test --csv results/ceiling_frozen.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from dualpath3d.geometry import io  # noqa: E402


def analyse(split):
    rows = []
    for pid in io.splits()[split]:
        if not io.have_mask(pid):
            continue
        g = io.load_case(pid)
        m = io.load_mask(pid)
        ginst = g["instances"]
        tooth = ginst > 0
        for k in [int(x) for x in np.unique(ginst) if x]:
            gs = ginst == k
            n_gt = int(gs.sum())
            covered = int((gs & m).sum())
            fdi = int(np.bincount(g["labels"][gs]).argmax())
            rows.append(dict(pid=pid, gt_instance=k, fdi=fdi, n_gt=n_gt,
                             covered=covered,
                             coverage=round(covered / n_gt, 4),
                             iou_ub=round(covered / n_gt, 4)))
    cov_hi = [r for r in rows if r["iou_ub"] >= 0.5]
    return rows, dict(
        split=split, n_gt_teeth=len(rows),
        recoverable=len(cov_hi),
        unrecoverable=len(rows) - len(cov_hi),
        recall_ceiling=len(cov_hi) / len(rows) if rows else 0.0,
    )


def dice_micro_ceiling(split):
    """dice_micro 的两种口径：

    * ``mask``     直接把整个 B mask 当预测：2|M∩G| / (|M|+|G|)
    * ``best_sub`` 完美剔除牙龈后的最优子集：2|M∩G| / (|M∩G|+|G|)

    后者是 C 的硬上界（预测必须是 mask 的子集）。
    """
    inter = nm = ng = 0
    for pid in io.splits()[split]:
        if not io.have_mask(pid):
            continue
        g = io.load_case(pid)
        m = io.load_mask(pid)
        gt = g["instances"] > 0
        inter += int((m & gt).sum())
        nm += int(m.sum())
        ng += int(gt.sum())
    return dict(mask=2 * inter / (nm + ng) if nm + ng else 0.0,
                best_subset=2 * inter / (inter + ng) if inter + ng else 0.0,
                inter=inter, n_mask=nm, n_gt=ng)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="frozen_test")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rows, s = analyse(a.split)
    print("%s: GT 牙 %d 颗；B mask 覆盖足够（IoU 上界>=0.5）%d 颗，"
          "不可回收 %d 颗 -> 纯召回上界 %.4f" % (
              a.split, s["n_gt_teeth"], s["recoverable"],
              s["unrecoverable"], s["recall_ceiling"]))
    d = dice_micro_ceiling(a.split)
    print("dice_micro: 整个 mask 作预测 %.4f | 最优子集（C 的真上界）%.4f"
          % (d["mask"], d["best_subset"]))
    print("   |M∩G| %d, |M| %d, |G| %d -> mask 精确率 %.4f, 召回 %.4f"
          % (d["inter"], d["n_mask"], d["n_gt"],
             d["inter"] / d["n_mask"], d["inter"] / d["n_gt"]))
    cov = np.array([r["coverage"] for r in rows])
    print("逐牙覆盖度 |M∩G|/|G|: 中位数 %.3f, p10 %.3f, p05 %.3f, <0.9 的牙 %d 颗"
          % (np.median(cov), np.percentile(cov, 10), np.percentile(cov, 5),
             int((cov < 0.9).sum())))
    bad = [r for r in rows if r["iou_ub"] < 0.5]
    if bad:
        print("不可回收的牙（按覆盖度升序前 12 颗）：")
        for r in sorted(bad, key=lambda x: x["coverage"])[:12]:
            print("  %-16s FDI %2d  覆盖 %.2f  IoU上界 %.2f"
                  % (r["pid"], r["fdi"], r["coverage"], r["iou_ub"]))
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("saved", a.csv)
