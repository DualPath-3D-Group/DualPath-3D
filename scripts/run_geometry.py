# -*- coding: utf-8 -*-
"""Geometry-stage entry point: tooth mask -> instances + FDI.

产物
----
results/geometry/mask_inst/<pid>_inst.npz
    labels     int32 (N,)   FDI 码（11–48，0 = 牙龈）
    instances  int32 (N,)   实例号（0 = 牙龈，其余从 1 连续）
    vertices   float32 (N,3) 顶点坐标（与 data/processed 同拓扑）
    mask        bool  (N,)  输入 mask（便于溯源）
results/geometry/fdi/<pid>_fdi.json
    逐牙位块：FDI、顶点数、质心、弧长位置、所属半弓；以及本侧的
    a / m / smax / 存在性判据 / 第三磨牙 sb 值。
results/geometry/latency.csv
    pid,method,seconds,source

用法
----
    python scripts/run_geometry.py --split frozen_test
    python scripts/run_geometry.py --split val --method regiongrow --out results/geometry/baseline
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from dualpath3d.geometry import arch, fdi, io, pipeline, regiongrow  # noqa: E402


def _jsonable(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def dump_case(pid, r, out_dir, method, seconds):
    inst_dir = os.path.join(out_dir, "mask_inst")
    fdi_dir = os.path.join(out_dir, "fdi")
    os.makedirs(inst_dir, exist_ok=True)
    os.makedirs(fdi_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(inst_dir, pid + "_inst.npz"),
        labels=r["pred_lab"].astype(np.int32),
        instances=r["pred_inst"].astype(np.int32),
        vertices=r["v"].astype(np.float32),
        mask=r["mask"],
    )
    g = r["ginst"]
    teeth = []
    for lab in sorted({int(x) for x in np.unique(r["pred_lab"]) if x}):
        sel = r["pred_lab"] == lab
        teeth.append(dict(
            fdi=lab,
            n_vertices=int(sel.sum()),
            centroid=[round(float(x), 4) for x in r["v"][sel].mean(0)],
            arc_u=round(float(np.median(np.abs(r["s"][sel]))), 4),
        ))
    present = {}
    for sg in (1.0, -1.0):
        present[str(int(sg))] = {int(p): bool(v) for p, v
                                 in r.get("presence", {}).get(sg, {}).items()}
    doc = dict(
        pid=pid, method=method, jaw=r["jaw"], seconds=round(seconds, 4),
        a=round(float(r["a"]), 6), m=round(float(r["m"]), 6),
        smax={str(int(k)): round(float(v), 4) for k, v in r["smax"].items()},
        presence=present,
        tm_sb={str(int(k)): round(float(v), 4)
               for k, v in r.get("tm_sb", {}).items()},
        n_teeth=len(teeth),
        fdi_list=[t["fdi"] for t in teeth],
        teeth=teeth,
        n_vertices=int(len(r["v"])),
        n_mask=int(r["mask"].sum()),
        n_gt_teeth=int(len({int(x) for x in np.unique(g) if x})),
    )
    with open(os.path.join(fdi_dir, pid + "_fdi.json"), "w",
              encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1, default=_jsonable)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="frozen_test")
    ap.add_argument("--method", default="pipeline",
                    choices=("pipeline", "regiongrow"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--range", type=int, nargs=2, default=None)
    ap.add_argument("--no-metrics", action="store_true")
    a = ap.parse_args()

    out_dir = a.out or os.path.join(io.OUT_DIR,
                                    "" if a.method == "pipeline" else "baseline")
    os.makedirs(out_dir, exist_ok=True)
    mm = io.metrics_module()
    pids = io.splits()[a.split]
    if a.range:
        pids = pids[a.range[0]:a.range[1]]

    rows, lat = [], []
    for pid in pids:
        t = time.time()
        if a.method == "regiongrow":
            r = regiongrow.region_growing_pid(pid, max_normal=30.0, max_dih=20.0)
        else:
            r = pipeline.segment_case(pid)
        dt = time.time() - t
        dump_case(pid, r, out_dir, a.method, dt)
        lat.append((pid, a.method, round(dt, 4), a.split))
        m = mm.per_case_metrics(r["v"], r["pred_lab"], r["pred_inst"],
                                r["lab"], r["ginst"])
        m["pid"] = pid
        rows.append(m)
        print("%-16s teeth %2d  rec %.3f  dice_m %.3f  dice_u %.3f  %.2fs" % (
            pid, len({int(x) for x in np.unique(r["pred_lab"]) if x}),
            m["recall"], m["dice_macro"], m["dice_micro"], dt))

    with open(os.path.join(out_dir, "latency.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pid", "method", "seconds", "split"])
        w.writerows(lat)

    if not a.no_metrics:
        agg = {}
        for k in ("dice_macro", "dice_micro", "recall", "hd95_mm"):
            vals = [m[k] for m in rows if m.get(k) is not None]
            if vals:
                agg[k] = dict(mean=round(float(np.mean(vals)), 6),
                              std=round(float(np.std(vals)), 6),
                              n=len(vals))
        hit = sum(m["n_hit"] for m in rows)
        gt = sum(m["n_gt_teeth"] for m in rows)
        agg["tooth_recall"] = dict(hit=hit, gt=gt,
                                   value=round(hit / gt, 6) if gt else 0.0)
        agg["latency_s"] = dict(
            mean=round(float(np.mean([x[2] for x in lat])), 6),
            total=round(float(np.sum([x[2] for x in lat])), 4), n=len(lat))
        agg["split"] = a.split
        agg["method"] = a.method
        agg["per_case"] = rows
        path = os.path.join(out_dir, "metrics_%s.json" % a.split)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(agg, fh, ensure_ascii=False, indent=1, default=_jsonable)
        print("=" * 62)
        for k in ("dice_macro", "dice_micro", "recall", "hd95_mm"):
            if k in agg:
                print("%-11s %.4f +- %.4f (n=%d)" % (
                    k, agg[k]["mean"], agg[k]["std"], agg[k]["n"]))
        print("tooth rec   %d/%d = %.4f" % (
            hit, gt, hit / gt if gt else 0))
        print("saved", path)


if __name__ == "__main__":
    main()
