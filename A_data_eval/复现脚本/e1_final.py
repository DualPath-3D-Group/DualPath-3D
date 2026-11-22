"""E1 定稿：4 个配置逐例对照 + 导出 seed 编号产物。"""
import json, os, sys, csv
import numpy as np

ROOT = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包"
os.environ["DP3D_B_ROOT"] = ROOT
sys.path.insert(0, ROOT)
from dp3d_c import pipeline           # noqa: E402
from dp3d.eval.metrics import per_case_metrics  # noqa: E402

OUTDIR = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work"
S = json.load(open(os.path.join(ROOT, "data", "splits", "patient_split.json"), encoding="utf-8"))
NAME = sys.argv[1] if len(sys.argv) > 1 else "frozen_test"
CASES = S[NAME]
SAVE_SEED = os.path.join(ROOT, "results", "mask_inst_seed")
os.makedirs(SAVE_SEED, exist_ok=True)

CONFIGS = [("fast_order", "fast", "order"), ("fast_seed", "fast", "seed"),
           ("fused_order", "fused", "order"), ("fused_seed", "fused", "seed")]


def fused_mask(pid):
    p = os.path.join(ROOT, "results", "mask_inst", pid + "_inst.npz")
    return np.asarray(np.load(p)["mask"]).astype(bool)


rows = {}
for pid in CASES:
    rec = {"case": pid}
    for tag, mk, num in CONFIGS:
        m = None if mk == "fast" else fused_mask(pid)
        out = pipeline.segment_case(pid, mask=m, number=num, gap_f=1.55, presence=True)
        r = per_case_metrics(out["v"], out["pred_lab"], out["pred_inst"], out["lab"], out["ginst"])
        rec[tag] = r
        rec["gt"] = r["n_gt_teeth"]
        if tag == "fused_seed":
            np.savez(os.path.join(SAVE_SEED, pid + "_inst.npz"),
                     vertices=np.asarray(out["v"]), faces=np.asarray(out["faces"]),
                     instances=np.asarray(out["pred_inst"]),
                     labels=np.asarray(out["pred_lab"]),
                     mask=np.asarray(out["mask"]).astype(bool))
    rows[pid] = rec

tags = [c[0] for c in CONFIGS]
for t in tags:
    dm = np.mean([rows[p][t]["dice_macro"] for p in CASES])
    hit = sum(rows[p][t]["n_hit"] for p in CASES)
    gtn = sum(rows[p]["gt"] for p in CASES)
    print(f"{t:12s} dice_macro={dm:.4f} hit={hit}/{gtn}={hit/gtn:.4f}")

# 逐例 delta：fused_order -> fused_seed
path = os.path.join(OUTDIR, f"编号修正_delta_{NAME}.csv")
with open(path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["case", "dice_order", "dice_seed", "delta_dice", "hit_order", "hit_seed", "hit_delta", "gt"])
    for pid in CASES:
        a, b = rows[pid]["fused_order"], rows[pid]["fused_seed"]
        w.writerow([pid, f"{a['dice_macro']:.4f}", f"{b['dice_macro']:.4f}",
                    f"{b['dice_macro'] - a['dice_macro']:+.4f}", a["n_hit"], b["n_hit"],
                    b["n_hit"] - a["n_hit"], rows[pid]["gt"]])
    A = np.mean([rows[p]["fused_order"]["dice_macro"] for p in CASES])
    B = np.mean([rows[p]["fused_seed"]["dice_macro"] for p in CASES])
    H0 = sum(rows[p]["fused_order"]["n_hit"] for p in CASES)
    H1 = sum(rows[p]["fused_seed"]["n_hit"] for p in CASES)
    G = sum(rows[p]["gt"] for p in CASES)
    worse = sum(1 for p in CASES if rows[p]["fused_seed"]["dice_macro"] - rows[p]["fused_order"]["dice_macro"] < -0.01)
    w.writerow(["SUMMARY", f"{A:.4f}", f"{B:.4f}", f"{B - A:+.4f}", H0, H1, H1 - H0, G])
    print(f"\nsummary fused_order->fused_seed: dice {A:.4f}->{B:.4f} ({B - A:+.4f}) hit {H0}->{H1}/{G} worse_cases={worse}")
print("csv:", path)
