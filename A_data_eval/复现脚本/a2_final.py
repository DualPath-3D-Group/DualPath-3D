# -*- coding: utf-8 -*-
"""A2 定稿 v2：命中用官方 per_case_metrics；多切按"最高 IoU"分级；同时核对 dice 是否等于 0.7108"""
import sys, os, json, csv
D = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包"
OUT = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work"
sys.path.insert(0, D)
import numpy as np
from dp3d.eval.metrics import per_case_metrics

split = json.load(open(os.path.join(D, "data", "splits", "patient_split.json"), encoding="utf-8"))
cases = split["frozen_test"]

agg = dict(hit=0, number=0, under=0, overflow=0, missing=0)
gt_total = pred_total = 0
fake_strict = frag = 0
rows, detail_rows = [], []
dices, hd95s, hits = [], [], []

for pid in cases:
    gtz = np.load(os.path.join(D, "data", "processed", pid + ".npz"), allow_pickle=True)
    pr = np.load(os.path.join(D, "results", "mask_inst_seed", pid + "_inst.npz"), allow_pickle=True)
    gtl = gtz["labels"].astype(np.int64); gti = gtz["instances"].astype(np.int64)
    pl = pr["labels"].astype(np.int64);  pi = pr["instances"].astype(np.int64)
    m = per_case_metrics(gtz["vertices"], pl, pi, gtl, gti)
    dices.append(m["dice_macro"]); hd95s.append(m["hd95_mm"]); hits.append(m["n_hit"])

    pm = {int(k): np.where(pi == k)[0] for k in np.unique(pi)}
    pr_ids = [k for k in pm if k > 0]
    gum = {k: float((gtl[pm[k]] == 0).mean()) for k in pr_ids}
    inter = {}
    for k in pr_ids:
        vals, cnt = np.unique(gti[pm[k]], return_counts=True)
        for vv, cc in zip(vals, cnt):
            inter[(int(vv), k)] = int(cc)

    gt_ids = [int(x) for x in np.unique(gti) if x > 0]
    best_pred = {}
    pmax_iou = {k: 0.0 for k in pr_ids}
    for g in gt_ids:
        sizg = int((gti == g).sum())
        best = (0.0, 0)
        for p in pr_ids:
            iv = inter.get((g, p), 0)
            if iv == 0:
                continue
            iou = iv / float(sizg + len(pm[p]) - iv)
            pmax_iou[p] = max(pmax_iou[p], iou)
            if iou > best[0]:
                best = (iou, p)
        best_pred[g] = best

    def majority(lab, idx):
        v = lab[idx]; vals, cnt = np.unique(v, return_counts=True)
        return int(vals[cnt.argmax()])

    num = under = over = miss = 0
    for t in m["per_tooth"]:
        g = int(t["gt_instance"]); gfdi = int(t["fdi"]); iou, p = best_pred[g]
        if t["hit"]:
            agg["hit"] += 1; continue
        if p == 0:
            agg["missing"] += 1; miss += 1
            detail_rows.append([pid, gfdi, "完全漏切", 0.0, 0.0]); continue
        pfdi = majority(pl, pm[p])
        if iou >= 0.5:
            agg["number"] += 1; num += 1
            detail_rows.append([pid, gfdi, "编号错位(->%d)" % pfdi, round(iou, 3), round(gum[p], 3)])
        elif gum[p] >= 0.5:
            agg["overflow"] += 1; over += 1
            detail_rows.append([pid, gfdi, "溢牙龈", round(iou, 3), round(gum[p], 3)])
        else:
            agg["under"] += 1; under += 1
            detail_rows.append([pid, gfdi, "欠切/粘连", round(iou, 3), round(gum[p], 3)])

    # 多切分级：看该预测实例与所有 GT 实例的最高 IoU
    for k in pr_ids:
        if pmax_iou[k] < 0.2:
            fake_strict += 1
        elif pmax_iou[k] < 0.5:
            frag += 1

    gt_total += len(gt_ids); pred_total += len(pr_ids)
    rows.append([pid, m["n_gt_teeth"], len(pr_ids), m["n_hit"], num, under, over, miss,
                 round(m["n_hit"] / max(1, m["n_gt_teeth"]), 4),
                 round(m["dice_macro"], 4), round(m["hd95_mm"], 3)])

print("=" * 76)
print("A2 错误分类学 | frozen 24 例 | fused 掩膜 + seed 编号")
print("=" * 76)
tot = sum(agg.values())
for k, name in [("hit", "命中（切对 + 编号对）"), ("number", "编号错位（切对了、号错了）"),
                ("under", "欠切/粘连（IoU<0.5，区域对不上）"), ("overflow", "溢牙龈（把牙龈并成牙）"),
                ("missing", "完全漏切（无任何实例覆盖）")]:
    print(f"{name:32s} {agg[k]:4d}   {100*agg[k]/max(1,tot):5.1f}%")
print("-" * 76)
print(f"GT 牙 {gt_total} 颗 | 命中 {agg['hit']} 颗 | 未命中 {gt_total-agg['hit']} 颗")
print(f"预测实例 {pred_total} 个 | 真·多切(IoU<0.2) {fake_strict} 个 | 碎片(0.2<=IoU<0.5) {frag} 个")
print(f"命中数汇总 {sum(hits)}/311  dice_macro 均值 {sum(dices)/len(dices):.4f}  hd95 均值 {sum(hd95s)/len(hd95s):.3f}")

with open(os.path.join(OUT, "A2_错误分类_逐例.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["case", "gt_teeth", "pred_inst", "hit", "num_wrong", "under_cut", "overflow", "missing", "recall", "dice_macro", "hd95_mm"])
    for r in rows: w.writerow(r)
with open(os.path.join(OUT, "A2_错误分类_逐颗明细.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["case", "gt_fdi", "error_type", "best_iou", "pred_gum_ratio"])
    for r in detail_rows: w.writerow(r)

print("\n最差 6 例（按召回）：")
for r in sorted(rows, key=lambda x: x[8])[:6]:
    print(f"  {r[0]:18s} recall={r[8]:.3f} hit={r[3]}/{r[1]}  号错={r[4]}  欠切={r[5]}  溢={r[6]}  假牙={r[7]}")
