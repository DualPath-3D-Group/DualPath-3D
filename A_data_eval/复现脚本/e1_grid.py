"""种子编号 × gap_f 小网格（val + frozen 双集复核）。"""
import json, os, sys
import numpy as np

ROOT = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包"
os.environ["DP3D_B_ROOT"] = ROOT
sys.path.insert(0, ROOT)
from dp3d_c import pipeline           # noqa: E402
from dp3d.eval.metrics import per_case_metrics  # noqa: E402

S = json.load(open(os.path.join(ROOT, "data", "splits", "patient_split.json"), encoding="utf-8"))
GRID = [dict(number="seed", gap_f=g, presence=True) for g in (1.45, 1.55, 1.70, 1.85)]

for split in ("val", "frozen_test"):
    CASES = S[split]
    for cfg in GRID:
        dm, hit, gtn = [], 0, 0
        for pid in CASES:
            out = pipeline.segment_case(pid, **cfg)
            r = per_case_metrics(out["v"], out["pred_lab"], out["pred_inst"], out["lab"], out["ginst"])
            dm.append(r["dice_macro"]); hit += r["n_hit"]; gtn += r["n_gt_teeth"]
        print(f"{split:12s} seed gap_f={cfg['gap_f']:.2f} dice={np.mean(dm):.4f} hit={hit}/{gtn}={hit/gtn:.4f}")
