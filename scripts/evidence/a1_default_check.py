"""验证：pipeline.DEFAULT 已改为 seed —— 不传 number 也应是交付态，而不是 order。

对 3 个已知病例（seed 与 order 结果不同的那两个）对比：
  013NUWYR_lower / 014Z13Z2_upper / 014Z13Z2_lower
若默认仍是 order，dice 会明显低于 seed 值。
"""
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包"
os.environ["DP3D_B_ROOT"] = ROOT
sys.path.insert(0, ROOT)

from dp3d_c import pipeline                      # noqa: E402
from dp3d.eval.metrics import per_case_metrics   # noqa: E402

CASES = ["013NUWYR_lower", "014Z13Z2_upper", "014Z13Z2_lower"]
RES = os.path.join(ROOT, "results")


def fused_mask(pid):
    return np.asarray(np.load(os.path.join(RES, "mask_inst", pid + "_inst.npz"))["mask"]).astype(bool)


print("pipeline.DEFAULT['number'] =", pipeline.DEFAULT["number"])
assert pipeline.DEFAULT["number"] == "seed", "DEFAULT 没改成功"

for pid in CASES:
    m = fused_mask(pid)
    outs = {}
    for num in ("default", "order", "seed"):
        kw = {} if num == "default" else {"number": num}
        out = pipeline.segment_case(pid, mask=m, **kw)
        r = per_case_metrics(out["v"], out["pred_lab"], out["pred_inst"], out["lab"], out["ginst"])
        outs[num] = r
    same_as_seed = abs(outs["default"]["dice_macro"] - outs["seed"]["dice_macro"]) < 1e-9
    order_seed_gap = outs["seed"]["dice_macro"] - outs["order"]["dice_macro"]
    print(f"{pid:18s} default={outs['default']['dice_macro']:.4f} "
          f"order={outs['order']['dice_macro']:.4f} seed={outs['seed']['dice_macro']:.4f} "
          f"hit {outs['default']['n_hit']}/{outs['order']['n_hit']}/{outs['seed']['n_hit']} "
          f"| identical_to_seed={same_as_seed} seed-order={order_seed_gap:+.4f}")
    assert same_as_seed, f"{pid}: 默认值不等于 seed，说明改动未生效"
print("\nOK: 不传 number 时默认即 seed（交付态），order 需显式指定作对照。")
