# -*- coding: utf-8 -*-
"""导出答辩级查看器数据：8 个代表病例 × 5 个视图（gt / seed / fused / fast33 / diff）。

与旧版差异：新增 seed 编号视图（本论文推荐配置），差异图改为 seed vs GT。
"""
import json, os, sys
import numpy as np

ROOT = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包"
B33 = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\B\DualPath3D\results\mask_fast"
DST = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\3d_viewer\viewer_data.js"
sys.path.insert(0, ROOT)
from dp3d.eval import metrics as M

# 覆盖好例 / 中例 / 差例 / 「seed 修好了」/「seed 修坏了」五种情形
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


def pack(d, lab):
    return {"labels": [int(x) for x in lab],
            "colors": [[round(c, 3) for c in color_for(int(x))] for x in lab]}


out = []
for pid in CASES:
    gt = np.load(os.path.join(ROOT, "data", "processed", pid + ".npz"))
    fu = np.load(os.path.join(ROOT, "results", "mask_inst", pid + "_inst.npz"))
    sd = np.load(os.path.join(ROOT, "results", "mask_inst_seed", pid + "_inst.npz"))

    v = np.asarray(gt["vertices"], dtype=np.float64)
    f = np.asarray(gt["faces"], dtype=np.int64)
    v = v - v.mean(axis=0)
    gtl = np.asarray(gt["labels"], dtype=np.int32)
    gti = np.asarray(gt["instances"], dtype=np.int32)

    sl = np.asarray(sd["labels"], dtype=np.int32)
    si = np.asarray(sd["instances"], dtype=np.int32)
    fl = np.asarray(fu["labels"], dtype=np.int32)
    fi = np.asarray(fu["instances"], dtype=np.int32)

    r_seed = M.per_case_metrics(v, sl, si, gtl, gti)
    r_fuse = M.per_case_metrics(v, fl, fi, gtl, gti)

    variants = {
        "gt": pack(None, gtl),
        "seed": pack(None, sl),
        "fused": pack(None, fl),
    }
    bf = os.path.join(B33, pid + "_mask.npz")
    if os.path.exists(bf):
        variants["fast33"] = pack(None, np.asarray(np.load(bf)["labels"], dtype=np.int32))

    diff = []
    for i in range(len(v)):
        g, p = int(gtl[i]), int(sl[i])
        if p == g:
            # 正确的牙压成中性灰、牙龈压更暗，让错误颜色跳出来
            diff.append([0.26, 0.28, 0.32] if g == 0 else [0.62, 0.64, 0.68])
        elif p == 0:
            diff.append([0.10, 0.40, 0.95])
        elif g == 0:
            diff.append([0.95, 0.18, 0.18])
        else:
            diff.append([1.00, 0.72, 0.05])
    variants["diff"] = {"labels": [int(x) for x in sl], "colors": diff}

    out.append({
        "pid": pid,
        "jaw": pid.split("_")[-1],
        "vertices": [[round(float(x), 3) for x in p] for p in v],
        "faces": f.reshape(-1).tolist(),
        "variants": variants,
        "stats": {
            "n_vertices": int(len(v)),
            "n_gt_teeth": int(r_seed["n_gt_teeth"]),
            "n_hit": int(r_seed["n_hit"]),
            "dice_macro": round(float(r_seed["dice_macro"]), 4),
            "hd95_mm": None if r_seed["hd95_mm"] is None else round(float(r_seed["hd95_mm"]), 3),
            "missed_fdi": [int(x) for x in (r_seed.get("missed_fdi") or [])],
            "fuse_hit": int(r_fuse["n_hit"]),
            "fuse_dice": round(float(r_fuse["dice_macro"]), 4),
        },
    })

with open(DST, "w", encoding="utf-8") as fh:
    fh.write("window.CASES = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")
print("written %s  %.1f KB" % (DST, os.path.getsize(DST) / 1024))
for o in out:
    s = o["stats"]
    print(f"{o['pid']:18s} seed dice={s['dice_macro']:.4f} hit={s['n_hit']}/{s['n_gt_teeth']} "
          f"hd95={s['hd95_mm']} | fused dice={s['fuse_dice']:.4f} hit={s['fuse_hit']}")
