# -*- coding: utf-8 -*-
"""导出答辩级查看器数据：8 个代表病例 × 4 个视图（gt / seed / baseline / diff）。

数据来源（本机内部交付，不在公开仓库）：
  - GT 网格与标注：<B交付>/data/processed/<pid>.npz
  - seed 编号预测：<C交付>/results/mask_inst/<pid>_inst.npz （= 融合 mask + seed 编号，推荐配置）
  - 区域生长基线：<C交付>/results/baseline/mask_inst/<pid>_inst.npz
  - 官方逐例指标：仓库 results/final/metrics_frozen_seed.json

输出：platform/viewer_data.js（window.CASES = [...]）
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

# ---- 本机内部数据路径（离线演示打包用；公开仓库不依赖这些路径） ----
PROCESSED_DIR = r"C:\Users\kaya\Desktop\3D\第二阶段\DualPath3D__B\data\processed"
MASK_INST_DIR = r"C:\Users\kaya\Desktop\3D\第二阶段\DualPath3D__C_收尾交付\results\mask_inst"
BASELINE_DIR = r"C:\Users\kaya\Desktop\3D\第二阶段\DualPath3D__C_收尾交付\results\baseline\mask_inst"
METRICS_JSON = os.path.join(REPO, "results", "final", "metrics_frozen_seed.json")
OUT_JS = os.path.join(REPO, "platform", "viewer_data.js")

# 覆盖 好例 / 中例 / 差例 /「seed 修好了」/「seed 修坏了」五种情形
CASES = [
    "01533UH2_upper",   # 最好的例（dice≈0.83）
    "01328DDN_lower",   # 好例（0.77）
    "013JX8W4_lower",   # 中例（0.69）
    "01346914_lower",   # 差例（0.55）
    "014Z13Z2_upper",   # seed 修好
    "014Z13Z2_lower",   # seed 修好（但整体仍差，典型失败）
    "01558X1D_lower",   # seed 修好
    "013NUWYR_lower",   # seed 修坏（诚实展示）
]


def color_for(fdi):
    if fdi == 0:
        return [0.40, 0.42, 0.46]
    q, p = divmod(int(fdi), 10)
    base = {(1, 1): (0.93, 0.35, 0.35), (1, 2): (0.20, 0.62, 0.86),
            (2, 1): (0.99, 0.62, 0.20), (2, 2): (0.16, 0.72, 0.55),
            (3, 1): (0.60, 0.40, 0.85), (3, 2): (0.95, 0.78, 0.16),
            (4, 1): (0.35, 0.50, 0.85), (4, 2): (0.90, 0.42, 0.62)}
    c = base.get((q, 1 if p <= 5 else 2), (0.6, 0.6, 0.6))
    k = 0.78 + 0.22 * ((p - 1) % 5) / 4.0
    return [min(1.0, v * k) for v in c]


def pack(lab):
    return {"labels": [int(x) for x in lab],
            "colors": [[round(c, 3) for c in color_for(int(x))] for x in lab]}


def per_tooth_metrics(pred_lab, pred_inst, gt_lab, gt_inst):
    """按官方口径：同 FDI 且 IoU≥0.5 计命中；dice_macro = 逐 GT 牙 Dice 平均（缺牙记 0）。"""
    gt_teeth = [i for i in np.unique(gt_inst) if int(i) != 0]
    n_gt = len(gt_teeth)
    hits = 0
    dice_sum = 0.0
    missed = []
    for gi in gt_teeth:
        gmask = gt_inst == gi
        glabel = int(gt_lab[gmask][0]) if np.any(gmask) else 0
        # 只匹配同 FDI 的预测实例
        cand = [pi for pi in np.unique(pred_inst) if int(pi) != 0
                and int(pred_lab[pred_inst == pi][0]) == glabel]
        best_dice = 0.0
        best_iou = 0.0
        for pi in cand:
            pmask = pred_inst == pi
            inter = int(np.sum(gmask & pmask))
            union = int(np.sum(gmask | pmask))
            if union == 0:
                continue
            iou = inter / union
            dice = 2 * inter / (int(np.sum(gmask)) + int(np.sum(pmask)))
            if iou > best_iou:
                best_iou = iou
                best_dice = dice
        if best_iou >= 0.5:
            hits += 1
        else:
            missed.append(glabel)
        dice_sum += best_dice
    dice_macro = dice_sum / n_gt if n_gt else 0.0
    return {"n_gt_teeth": n_gt, "n_hit": hits,
            "dice_macro": round(dice_macro, 4),
            "missed_fdi": sorted(set(missed))}


def main():
    with open(METRICS_JSON, encoding="utf-8") as fh:
        metrics = json.load(fh)
    per_case = {m["case"]: m for m in metrics["per_case"]}

    out = []
    for pid in CASES:
        gt = np.load(os.path.join(PROCESSED_DIR, pid + ".npz"), allow_pickle=False)
        sd = np.load(os.path.join(MASK_INST_DIR, pid + "_inst.npz"), allow_pickle=False)
        bl = np.load(os.path.join(BASELINE_DIR, pid + "_inst.npz"), allow_pickle=False)

        v = np.asarray(gt["vertices"], dtype=np.float64)
        f = np.asarray(gt["faces"], dtype=np.int64)
        v = v - v.mean(axis=0)
        gtl = np.asarray(gt["labels"], dtype=np.int32)
        gti = np.asarray(gt["instances"], dtype=np.int32)

        sl = np.asarray(sd["labels"], dtype=np.int32)
        si = np.asarray(sd["instances"], dtype=np.int32)
        bll = np.asarray(bl["labels"], dtype=np.int32)
        bli = np.asarray(bl["instances"], dtype=np.int32)

        # seed 用官方逐例指标（与 0.7112 / 231-311 故事逐位一致）
        off = per_case.get(pid, {})
        seed_stats = {
            "n_vertices": int(len(v)),
            "n_gt_teeth": int(off.get("n_gt_teeth", 0)),
            "n_hit": int(off.get("n_hit", 0)),
            "dice_macro": round(float(off.get("dice_macro", 0.0)), 4),
            "hd95_mm": None if off.get("hd95_mm") is None else round(float(off["hd95_mm"]), 3),
            "missed_fdi": [int(x) for x in (off.get("missed_fdi") or [])],
        }
        # baseline 对照用就地计算
        base_stats = per_tooth_metrics(bll, bli, gtl, gti)

        variants = {
            "gt": pack(gtl),
            "seed": pack(sl),
            "baseline": pack(bll),
        }

        # 差异图：seed vs GT
        diff = []
        for i in range(len(v)):
            g, p = int(gtl[i]), int(sl[i])
            if p == g:
                diff.append([0.26, 0.28, 0.32] if g == 0 else [0.62, 0.64, 0.68])
            elif p == 0:
                diff.append([0.10, 0.40, 0.95])   # 漏
            elif g == 0:
                diff.append([0.95, 0.18, 0.18])   # 溢
            else:
                diff.append([1.00, 0.72, 0.05])   # 编号错
        variants["diff"] = {"labels": [int(x) for x in sl], "colors": diff}

        out.append({
            "pid": pid,
            "jaw": pid.split("_")[-1],
            "vertices": [[round(float(x), 3) for x in p] for p in v],
            "faces": f.reshape(-1).tolist(),
            "variants": variants,
            "stats": {
                "n_vertices": seed_stats["n_vertices"],
                "n_gt_teeth": seed_stats["n_gt_teeth"],
                "n_hit": seed_stats["n_hit"],
                "dice_macro": seed_stats["dice_macro"],
                "hd95_mm": seed_stats["hd95_mm"],
                "missed_fdi": seed_stats["missed_fdi"],
                "base_hit": base_stats["n_hit"],
                "base_dice": base_stats["dice_macro"],
            },
        })

    os.makedirs(os.path.dirname(OUT_JS), exist_ok=True)
    with open(OUT_JS, "w", encoding="utf-8") as fh:
        fh.write("window.CASES = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print("written %s  %.1f KB" % (OUT_JS, os.path.getsize(OUT_JS) / 1024))
    for o in out:
        s = o["stats"]
        print(f"{o['pid']:18s} seed dice={s['dice_macro']:.4f} hit={s['n_hit']}/{s['n_gt_teeth']} "
              f"hd95={s['hd95_mm']} | base dice={s['base_dice']:.4f} hit={s['base_hit']}")


if __name__ == "__main__":
    main()
