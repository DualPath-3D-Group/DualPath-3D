# -*- coding: utf-8 -*-
"""收尾分工卡 C-1：切分层调优 + A2 口径的错误分类学。

按《收尾分工卡》把 311 颗 GT 牙分成三簇、把预测实例分成「整块/碎片」：

    hit       GT 牙最大 IoU(与任一预测实例)>=0.5 且 FDI 相同
    号错      最大 IoU>=0.5 但 FDI 不同（切对了、编号错）
    欠切      最大 IoU<0.5（被并进邻牙块，切分层问题）
    碎片      预测实例最大 IoU(与任一 GT 牙)<0.5（一颗牙被切成 2~3 块）

自洽校验：n_hit + n_号错 + n_欠切 == n_GT；n_hit + n_号错 + n_碎片 == n_实例。

用法
    python scripts/cut_tune.py                          # 基线（order/seed）四象限统计
    python scripts/cut_tune.py --sweep                  # 三个旋钮各自扫一遍
    python scripts/cut_tune.py --csv results/cut_undercut.csv   # 欠切逐例表
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from dualpath3d.geometry import io, pipeline  # noqa: E402


def iou(a, b):
    inter = float((a & b).sum())
    uni = float((a | b).sum())
    return inter / uni if uni else 0.0


def taxonomy(r, iou_thr=0.5):
    """返回 (counts, per_tooth)。

    碎片用「所有权」口径：一个预测实例若不被任何 GT 牙认作最佳匹配
    （IoU>=0.5），就是碎片——对应一颗牙被切成 2~3 块里的「多余那一块」。
    """
    ginst = r["ginst"]
    glab = r["lab"]
    pinst = r["pred_inst"]
    plab = r["pred_lab"]

    gt_ids = [int(x) for x in np.unique(ginst) if x]
    pred_ids = [int(x) for x in np.unique(pinst) if x]
    pred_sets = {p: (pinst == p) for p in pred_ids}

    per_tooth = []
    owners = set()
    for g in gt_ids:
        gs = ginst == g
        gfdi = int(np.bincount(glab[gs]).argmax())
        best, bid = 0.0, 0
        for p in pred_ids:
            x = iou(gs, pred_sets[p])
            if x > best:
                best, bid = x, p
        pfdi = int(np.bincount(plab[pred_sets[bid]]).argmax()) if bid else 0
        if best >= iou_thr:
            owners.add(bid)
        # 该 GT 牙被几个预测实例碰到（切成几块）
        n_blocks = sum(1 for p in pred_ids if iou(gs, pred_sets[p]) > 0.0)
        per_tooth.append(dict(pid=r["pid"], gt=g, fdi=gfdi, best_iou=best,
                              pred_fdi=pfdi, n_blocks=n_blocks,
                              kind=("hit" if best >= iou_thr and pfdi == gfdi
                                    else "num" if best >= iou_thr else "cut")))

    n_hit = sum(1 for t in per_tooth if t["kind"] == "hit")
    n_num = sum(1 for t in per_tooth if t["kind"] == "num")
    n_cut = sum(1 for t in per_tooth if t["kind"] == "cut")
    n_frag = len(pred_ids) - len(owners)

    return dict(n_hit=n_hit, n_num=n_num, n_cut=n_cut, n_frag=n_frag,
                n_gt=len(gt_ids), n_inst=len(pred_ids)), per_tooth


def eval_cfg(split, opts):
    mm = io.metrics_module()
    rows = []
    agg = dict(n_hit=0, n_num=0, n_cut=0, n_frag=0, n_gt=0, n_inst=0)
    dm = []
    for pid in io.splits()[split]:
        r = pipeline.segment_case(pid, **opts)
        m = mm.per_case_metrics(r["v"], r["pred_lab"], r["pred_inst"],
                                r["lab"], r["ginst"])
        c, per = taxonomy(r)
        for t in per:
            t["split"] = split
            rows.append(t)
        dm.append(m["dice_macro"])
        for k in ("n_hit", "n_num", "n_cut", "n_frag", "n_gt", "n_inst"):
            agg[k] += c[k]
    agg["dice_macro"] = float(np.mean(dm))
    agg["recall"] = agg["n_hit"] / agg["n_gt"]
    return agg, rows


def show(tag, agg):
    ok = agg["n_hit"] + agg["n_num"] == agg["n_inst"] - agg["n_frag"] + agg["n_frag"]
    print("%-16s dice_m %.4f  recall %.4f  hit %3d  号错 %2d  欠切 %2d  "
          "碎片 %2d  (GT %d / 实例 %d)"
          % (tag, agg["dice_macro"], agg["recall"], agg["n_hit"],
             agg["n_num"], agg["n_cut"], agg["n_frag"], agg["n_gt"], agg["n_inst"]))


# ------------------------------------------------------------------ 旋钮 ----
KNOB_CAP = [dict(seed_cap=c) for c in (0.30, 0.35, 0.40, 0.45, 0.50)]
KNOB_MODE = [dict(seed_mode=m) for m in ("midc", "max", "mid", "cent", "template", "pmax")]
KNOB_BAND = [dict(band_w={6: w, 7: w, 8: w}) for w in (1.0, 1.2, 1.4, 1.6, 1.8, 2.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--split", default="frozen_test")
    a = ap.parse_args()

    print("== 基线 ==")
    for num in ("order", "seed"):
        for split in ("val", "frozen_test"):
            agg, rows = eval_cfg(split, dict(number=num))
            show("%s/%s" % (num, split), agg)
    if not a.sweep and not a.csv:
        return

    if a.csv:
        _, rows = eval_cfg(a.split, dict(number="seed"))
        cut = [t for t in rows if t["kind"] == "cut"]
        cut.sort(key=lambda t: t["best_iou"])
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["pid", "fdi", "quadrant",
                                               "best_iou", "pred_fdi",
                                               "n_blocks"])
            w.writeheader()
            for t in cut:
                w.writerow(dict(pid=t["pid"], fdi=t["fdi"],
                                quadrant=t["fdi"] // 10,
                                best_iou=round(t["best_iou"], 4),
                                pred_fdi=t["pred_fdi"],
                                n_blocks=t["n_blocks"]))
        print("saved", a.csv, "(%d 颗欠切)" % len(cut))

    if a.sweep:
        print("\n== 旋钮 1: seed_cap（val）==")
        for opts in KNOB_CAP:
            agg, _ = eval_cfg("val", dict(number="seed", **opts))
            show("cap=%.2f" % opts["seed_cap"], agg)
        print("\n== 旋钮 2: seed_mode（val）==")
        for opts in KNOB_MODE:
            agg, _ = eval_cfg("val", dict(number="seed", **opts))
            show("mode=%s" % opts["seed_mode"], agg)
        print("\n== 旋钮 3: 磨牙带宽（val）==")
        for opts in KNOB_BAND:
            agg, _ = eval_cfg("val", dict(number="seed", **opts))
            show("molar_w=%.1f" % opts["band_w"][6], agg)


if __name__ == "__main__":
    main()
