# -*- coding: utf-8 -*-
"""FDI 编号正确率：把「检出」和「编号」两个误差拆开。

官方 recall（``per_case_metrics``）的口径是「同 FDI 且 IoU>=0.5 才算命中」，
于是漏检和编错号会混在一起。本文档里额外报告一个更纯的编号指标：

    对每颗 GT 牙，取与之 IoU 最大的预测实例；
    - 若最大 IoU < 0.5            -> 记为「未匹配」（属于实例化/检出问题）
    - 若最大 IoU >= 0.5 且 FDI 相同 -> 「编号正确」
    - 若最大 IoU >= 0.5 但 FDI 不同 -> 「编号错误」

    fdi_acc = 编号正确 / 已匹配
    overall = 编号正确 / 全部 GT 牙   （= 官方 tooth recall）

用法
    python scripts/fdi_accuracy.py --split frozen_test
    python scripts/fdi_accuracy.py --split val --method regiongrow
    python scripts/fdi_accuracy.py --split frozen_test --csv results/fdi_acc_frozen.csv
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


def iou_sets(a, b):
    inter = np.count_nonzero(a & b)
    uni = np.count_nonzero(a | b)
    return inter / uni if uni else 0.0


def case_rows(r, iou_thr=0.5):
    """返回该病例里每颗 GT 牙的 (gt_fdi, best_iou, pred_fdi, ok, matched)。"""
    out = []
    v = r["v"]
    gl = r["lab"]
    gi = r["ginst"]
    pl = r["pred_lab"]
    pi = r["pred_inst"]
    pred_ids = [int(x) for x in np.unique(pi) if x]
    pred_sets = {k: (pi == k) for k in pred_ids}
    for g in [int(x) for x in np.unique(gi) if x]:
        gs = gi == g
        best, bid = 0.0, 0
        for k in pred_ids:
            x = iou_sets(gs, pred_sets[k])
            if x > best:
                best, bid = x, k
        pfdi = int(pl[gs][pi[gs] == bid][0]) if bid and np.any(pi[gs] == bid) else 0
        if pfdi == 0 and bid:
            m = pi == bid
            vals = pl[m]
            pfdi = int(np.bincount(vals).argmax()) if len(vals) else 0
        gfdi = int(np.bincount(gl[gs]).argmax())
        matched = best >= iou_thr
        out.append(dict(gt_fdi=gfdi, pred_fdi=pfdi, best_iou=round(float(best), 4),
                        matched=matched, ok=matched and pfdi == gfdi))
    return out


def run(split, method="pipeline", **opts):
    rows = []
    for pid in io.splits()[split]:
        r = (regiongrow.region_growing_pid(pid, **opts) if method == "regiongrow"
             else pipeline.segment_case(pid, **opts))
        for x in case_rows(r):
            x.update(pid=pid, split=split, method=method)
            rows.append(x)
    n = len(rows)
    matched = sum(1 for x in rows if x["matched"])
    ok = sum(1 for x in rows if x["ok"])
    wrong = matched - ok
    return rows, dict(split=split, method=method, n_gt=n, matched=matched,
                      ok=ok, matched_but_wrong=wrong,
                      unmatched=n - matched,
                      fdi_acc=ok / matched if matched else 0.0,
                      overall=ok / n if n else 0.0)


def by_position(rows):
    """按牙位（FDI 个位）统计编号正确率。"""
    tab = {}
    for x in rows:
        p = x["gt_fdi"] % 10
        d = tab.setdefault(p, dict(pos=p, n=0, matched=0, ok=0))
        d["n"] += 1
        d["matched"] += int(x["matched"])
        d["ok"] += int(x["ok"])
    return [tab[k] for k in sorted(tab)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="frozen_test")
    ap.add_argument("--method", default="pipeline",
                    choices=("pipeline", "regiongrow"))
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    opts = dict(max_normal=30.0, max_dih=20.0) if a.method == "regiongrow" else {}
    rows, s = run(a.split, a.method, **opts)
    print("%s / %s: 编号正确 %d / 已匹配 %d = %.4f  (未匹配 %d, 匹配但错号 %d)"
          % (a.split, a.method, s["ok"], s["matched"], s["fdi_acc"],
             s["unmatched"], s["matched_but_wrong"]))
    print("           总体（= 官方 tooth recall） %d/%d = %.4f"
          % (s["ok"], s["n_gt"], s["overall"]))
    print("%-6s %4s %8s %6s %8s" % ("pos", "n", "matched", "ok", "acc"))
    for d in by_position(rows):
        print("%-6d %4d %8d %6d %8.4f" % (
            d["pos"], d["n"], d["matched"], d["ok"],
            d["ok"] / d["matched"] if d["matched"] else 0.0))
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("saved", a.csv)
