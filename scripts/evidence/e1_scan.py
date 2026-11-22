"""编号模式扫描：用 C 自己的 pipeline 在 fast_binary mask 上换 number / gap_f / presence。"""
import json, os, sys, itertools, traceback
import numpy as np

ROOT = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包"
os.environ["DP3D_B_ROOT"] = ROOT
sys.path.insert(0, ROOT)
from dp3d_c import pipeline           # noqa: E402
from dp3d.eval.metrics import per_case_metrics  # noqa: E402

SPLIT = json.load(open(os.path.join(ROOT, "data", "splits", "patient_split.json"), encoding="utf-8"))
SPLIT_NAME = sys.argv[1] if len(sys.argv) > 1 else "frozen_test"
CASES = SPLIT[SPLIT_NAME]

COMBOS = [
    dict(number="order", gap_f=1.55, presence=True),   # 现状基线
    dict(number="order", gap_f=1.55, presence=False),
    dict(number="template", gap_f=1.55, presence=True),
    dict(number="seed", gap_f=1.55, presence=True),
    dict(number="order", gap_f=1.30, presence=True),
    dict(number="order", gap_f=1.45, presence=True),
    dict(number="order", gap_f=1.70, presence=True),
    dict(number="order", gap_f=1.85, presence=True),
]


def run(cfg):
    dm, hit, gt_n, micro, bad = [], 0, 0, [], []
    for pid in CASES:
        try:
            out = pipeline.segment_case(pid, **cfg)
            m = per_case_metrics(out["v"], out["pred_lab"], out["pred_inst"],
                                 out["lab"], out["ginst"])
            dm.append(m["dice_macro"])
            micro.append(m["dice_micro"])
            hit += m["n_hit"]
            gt_n += m["n_gt_teeth"]
        except Exception as e:
            bad.append(f"{pid}:{type(e).__name__}")
            continue
    return dm, hit, gt_n, micro, bad


for cfg in COMBOS:
    dm, hit, gt_n, micro, bad = run(cfg)
    if not dm:
        print(cfg, "ALL FAILED", bad[:3])
        continue
    print(f"{str(cfg):60s} dice_macro={np.mean(dm):.4f} hit={hit}/{gt_n}={hit/gt_n:.4f} "
          f"micro={np.mean(micro):.4f} n_ok={len(dm)} fail={len(bad)} {bad[:2]}")
