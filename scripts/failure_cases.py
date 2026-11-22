# -*- coding: utf-8 -*-
"""失败案例库：逐例落盘 + 索引 + 失败类型归类。

对每颗 GT 牙，在 ``best_iou``（同 FDI）之外再算一个 ``iou_any``（不限 FDI，
即「切得对不对」），于是未命中可以拆成三类：

    split_miss   iou_any < 0.5          —— 实例边界就没切对
    number_miss  iou_any >= 0.5 但 FDI 不对 —— 切对了、编号错了（记 delta = pred-gt）
    margin_miss  iou_any 在 [0.45,0.5)  —— 差一点点，用于判断提升空间

产物
----
results/failure_cases/<pid>.json     逐例（与 A 的 metrics.per_case_metrics 字段兼容）
results/failure_cases/index.csv      一行一例
results/failure_cases/README.md      字段说明（自动生成）

用法
    python scripts/failure_cases.py --split frozen_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from dualpath3d.geometry import io, pipeline, regiongrow  # noqa: E402


def iou(a, b):
    u = int(np.logical_or(a, b).sum())
    return 0.0 if u == 0 else int(np.logical_and(a, b).sum()) / u


def analyse(r):
    """在官方指标之外补 iou_any 与失败类型。"""
    g, pl, pi = r["ginst"], r["pred_lab"], r["pred_inst"]
    out = []
    for c in sorted({int(x) for x in np.unique(g)} - {0}):
        m = g == c
        if m.sum() < 20:
            continue
        f = int(np.bincount(r["lab"][m]).argmax())
        best_f, best_any, any_id = 0.0, 0.0, 0
        for p in sorted({int(x) for x in np.unique(pi[m])} - {0}):
            v = iou(m, pi == p)
            pf = int(np.bincount(pl[pi == p]).argmax())
            if pf == f:
                best_f = max(best_f, v)
            if v > best_any:
                best_any, any_id = v, p
        pred_f = (int(np.bincount(pl[pi == any_id]).argmax())
                  if any_id else 0)
        if best_f >= 0.5:
            kind = "hit"
        elif best_any >= 0.5:
            kind = "number_miss"
        elif best_any >= 0.45:
            kind = "margin_miss"
        else:
            kind = "split_miss"
        out.append(dict(gt_instance=c, fdi=f, pred_fdi=pred_f,
                        best_iou=round(best_f, 6),
                        iou_any=round(best_any, 6),
                        delta=(pred_f - f) if pred_f else None,
                        kind=kind,
                        n_vertices=int(m.sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="frozen_test")
    ap.add_argument("--method", default="pipeline",
                    choices=("pipeline", "regiongrow"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out_dir = a.out or os.path.join(io.OUT_DIR, "failure_cases")
    os.makedirs(out_dir, exist_ok=True)
    mm = io.metrics_module()

    index, kinds = [], {}
    for pid in io.splits()[a.split]:
        r = (regiongrow.region_growing_pid(pid, max_normal=30.0, max_dih=20.0)
             if a.method == "regiongrow" else pipeline.segment_case(pid))
        m = mm.per_case_metrics(r["v"], r["pred_lab"], r["pred_inst"],
                                r["lab"], r["ginst"])
        teeth = analyse(r)
        for t in teeth:
            kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
        doc = dict(split=a.split, method=a.method, pid=pid,
                   iou_thr=0.5, **m, teeth_detail=teeth,
                   a=round(float(r["a"]), 4), m_arc=round(float(r["m"]), 4),
                   tm_sb={str(int(k)): round(float(v), 3)
                          for k, v in r.get("tm_sb", {}).items()})
        with open(os.path.join(out_dir, pid + ".json"), "w",
                  encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=1)
        tags = sorted({t["kind"] for t in teeth if t["kind"] != "hit"})
        index.append(dict(
            pid=pid, split=a.split, dice_macro=m["dice_macro"],
            dice_micro=m["dice_micro"], hd95_mm=m["hd95_mm"],
            recall=m["recall"], n_gt_teeth=m["n_gt_teeth"],
            n_hit=m["n_hit"],
            missed_fdi=";".join(str(x) for x in m["missed_fdi"]),
            failure_tags=";".join(tags),
            status="ok" if not tags else "failure"))
        print("%-16s rec %.3f  %s" % (pid, m["recall"], ",".join(tags) or "-"))

    with open(os.path.join(out_dir, "index.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(index[0].keys()))
        w.writeheader()
        w.writerows(index)

    print("\nfailure kinds:", kinds)
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(
            "# failure_cases —— 阶段二失败案例库\n\n"
            "由 `python scripts/failure_cases.py --split %s` 生成。\n\n"
            "| 字段 | 含义 |\n| --- | --- |\n"
            "| `best_iou` | 同 FDI 的预测实例与 GT 牙的最大 IoU（官方召回口径） |\n"
            "| `iou_any` | 不限 FDI 的最大 IoU（衡量「切」得对不对） |\n"
            "| `kind` | `hit` / `number_miss`（切对编号错）/ `margin_miss`（IoU 0.45–0.5）/ `split_miss` |\n"
            "| `delta` | `pred_fdi - fdi`，`+1` 即「整排向后一牙」 |\n\n"
            "本次统计：%s\n" % (a.split, json.dumps(kinds, ensure_ascii=False)))
    print("saved", out_dir)


if __name__ == "__main__":
    main()
