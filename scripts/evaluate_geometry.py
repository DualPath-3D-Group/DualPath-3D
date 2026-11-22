# -*- coding: utf-8 -*-
"""在 val / frozen_test 上评测阶段二（主流程或区域生长 baseline）。

指标全部来自统一实现 ``dualpath3d.eval.metrics``（不复制、不改写）：

    dice_macro   逐 FDI 求 Dice 再平均（缺牙位按 0 计）
    dice_micro   全体前牙合并成一个二分类算 Dice
    hd95_mm      逐 FDI 的 95% 豪斯多夫距离（mm）
    recall       GT 牙命中率：某颗 GT 牙存在同 FDI 且 IoU≥0.5 的预测实例
    latency_s    单例耗时

用法
    python scripts/evaluate.py --split frozen_test
    python scripts/evaluate.py --split frozen_test --method regiongrow
    python scripts/evaluate.py --split frozen_test --range 0 6 -v
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from dualpath3d.geometry import io, pipeline, regiongrow  # noqa: E402


def run(split="frozen_test", method="pipeline", verbose=False, picks=None,
        **opts):
    mm = io.metrics_module()
    pids = io.splits()[split]
    if picks is not None:
        pids = [p for p in pids if p in picks]
    rows, t_all = [], 0.0
    for pid in pids:
        t = time.time()
        if method == "regiongrow":
            r = regiongrow.region_growing_pid(pid, **opts)
        else:
            r = pipeline.segment_case(pid, **opts)
        dt = time.time() - t
        t_all += dt
        m = mm.per_case_metrics(r["v"], r["pred_lab"], r["pred_inst"],
                                r["lab"], r["ginst"])
        m["pid"] = pid
        m["wall_s"] = dt
        rows.append(m)
        if verbose:
            print("%-16s rec %.3f  dice_m %.3f  dice_u %.3f  hd95 %6s  "
                  "hit %2d/%2d  %.2fs" % (
                      pid, m["recall"], m["dice_macro"], m["dice_micro"],
                      ("%.2f" % m["hd95_mm"]) if m["hd95_mm"] is not None else "-",
                      m["n_hit"], m["n_gt_teeth"], dt))
    out = {}
    for k in ("dice_macro", "dice_micro", "recall", "hd95_mm"):
        vals = [m[k] for m in rows if m.get(k) is not None]
        if vals:
            out[k] = (float(np.mean(vals)), float(np.std(vals)), len(vals))
    hit = sum(m["n_hit"] for m in rows)
    gt = sum(m["n_gt_teeth"] for m in rows)
    out["tooth_recall"] = (hit / gt if gt else 0.0, hit, gt)
    out["wall_s"] = (float(np.mean([m["wall_s"] for m in rows])), t_all, len(rows))
    return rows, out


def summary(out):
    lines = []
    lines.append("=" * 62)
    for k in ("dice_macro", "dice_micro", "recall", "hd95_mm"):
        if k in out:
            m, s, n = out[k]
            lines.append("%-12s %.4f  +- %.4f  (n=%d)" % (k, m, s, n))
    tr, hit, gt = out["tooth_recall"]
    lines.append("%-12s %d/%d = %.4f" % ("tooth rec", hit, gt, tr))
    lines.append("%-12s %.2f s/case (total %.1f s)" %
                 ("latency", out["wall_s"][0], out["wall_s"][1]))
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="frozen_test")
    ap.add_argument("--method", default="pipeline", choices=("pipeline", "regiongrow"))
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--range", type=int, nargs=2, default=None,
                    help="只跑该 split 的第 [a,b) 个病例")
    ap.add_argument("--json", default=None, help="把逐例结果存成 json")
    a = ap.parse_args()
    picks = None
    if a.range:
        pids = io.splits()[a.split][a.range[0]:a.range[1]]
        picks = set(pids)
    rows, out = run(a.split, a.method, a.verbose, picks)
    print(summary(out))
    if a.json:
        import json
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump([{k: v for k, v in r.items()} for r in rows], fh,
                      ensure_ascii=False, indent=1)
        print("saved", a.json)
