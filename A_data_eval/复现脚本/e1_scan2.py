"""二因素扫描：mask 来源 × 编号模式。"""
import json, os, sys
import numpy as np

ROOT = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包"
os.environ["DP3D_B_ROOT"] = ROOT
sys.path.insert(0, ROOT)
from dp3d_c import pipeline           # noqa: E402
from dp3d.eval.metrics import per_case_metrics  # noqa: E402

S = json.load(open(os.path.join(ROOT, "data", "splits", "patient_split.json"), encoding="utf-8"))
NAME = sys.argv[1] if len(sys.argv) > 1 else "frozen_test"
CASES = S[NAME]


def mask_fused(pid):
    p = os.path.join(ROOT, "results", "mask_inst", pid + "_inst.npz")
    return np.asarray(np.load(p)["mask"]).astype(bool)


def run(mask_kind, cfg):
    dm, hit, gtn, micro, bad = [], 0, 0, [], []
    for pid in CASES:
        try:
            m = None if mask_kind == "fast" else mask_fused(pid)
            out = pipeline.segment_case(pid, mask=m, **cfg)
            r = per_case_metrics(out["v"], out["pred_lab"], out["pred_inst"], out["lab"], out["ginst"])
            dm.append(r["dice_macro"]); micro.append(r["dice_micro"])
            hit += r["n_hit"]; gtn += r["n_gt_teeth"]
        except Exception as e:
            bad.append(f"{pid}:{type(e).__name__}"); continue
    return np.mean(dm), hit, gtn, np.mean(micro), len(bad)


for mk in ("fast", "fused"):
    for num in ("order", "template", "seed"):
        cfg = dict(number=num, gap_f=1.55, presence=True)
        dm, hit, gtn, mc, bad = run(mk, cfg)
        print(f"mask={mk:6s} number={num:9s} dice_macro={dm:.4f} hit={hit}/{gtn}={hit/gtn:.4f} micro={mc:.4f} fail={bad}")
