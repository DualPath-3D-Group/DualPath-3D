"""A-1 定稿重跑：把 configs/run.yaml 的 number=seed 真正跑出交付态数字。

产出：
  results/metrics_frozen_seed.json     （正式口径，报告/PPT 只引这个）
  results/metrics_frozen_order.json    （同参数 order 版，用于 0.6983 -> 0.7112 的对照）
  results/metrics_val_seed.json        （val 12 例，验证 val 不跌）
  results/metrics_frozen_seed_per_case.csv
日志：a1_seed_run.log
"""
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime

# OpenBLAS 在本机多线程分配大内存会失败（"Memory allocation still failed"），先锁单线程
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ROOT = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包"
os.environ["DP3D_B_ROOT"] = ROOT
sys.path.insert(0, ROOT)

from dp3d_c import pipeline                      # noqa: E402
from dp3d.eval.metrics import per_case_metrics   # noqa: E402

OUTDIR = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work"
SPLITS = json.load(open(os.path.join(ROOT, "data", "splits", "patient_split.json"), encoding="utf-8"))
RES = os.path.join(ROOT, "results")


# ---------------------------------------------------------------- 配置读取 ---
def read_stage2(path):
    """只读 stage2 段，避免引入 yaml 依赖。"""
    cfg, inblock = {}, False
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if line.strip().startswith("stage2:"):
                inblock = True
                continue
            if not inblock:
                continue
            if line and not line.startswith((" ", "\t")):
                break
            s = line.split("#")[0].strip()
            if not s or ":" not in s:
                continue
            k, v = s.split(":", 1)
            k, v = k.strip(), v.strip()
            if v in ("null", ""):
                v = None
            elif v.lower() in ("true", "false"):
                v = v.lower() == "true"
            else:
                for cast in (int, float):
                    try:
                        v = cast(v)
                        break
                    except ValueError:
                        continue
            cfg[k] = v
    return cfg


CFG_PATH = os.path.join(ROOT, "configs", "run.yaml")
CFG = read_stage2(CFG_PATH)
CFG_HASH = hashlib.sha256(open(CFG_PATH, "rb").read()).hexdigest()[:16]
print("config stage2:", CFG)
print("config_hash:", CFG_HASH)
assert CFG.get("number") == "seed", "configs/run.yaml 的 number 不是 seed，先改配置再跑"

# 只把 pipeline 认识的键传进去
import inspect  # noqa: E402
KNOWN = set(inspect.signature(pipeline.segment_arrays).parameters) - {"v", "faces", "mask", "jaw"}


def kwargs_from_cfg(cfg, override=None):
    kw = {k: v for k, v in cfg.items() if k in KNOWN and v is not None}
    if override:
        kw.update(override)
    return kw


def fused_mask(pid):
    p = os.path.join(RES, "mask_inst", pid + "_inst.npz")
    return np.asarray(np.load(p)["mask"]).astype(bool)


def fast_mask(pid):
    p = os.path.join(RES, "mask_fast_binary", pid + "_mask.npz")
    z = np.load(p)
    key = "mask" if "mask" in z.files else z.files[0]
    return np.asarray(z[key]).astype(bool)


def run_split(split, mask_kind, number, tag):
    cases = SPLITS[split]
    rows, t_all = [], []
    for pid in cases:
        m = fused_mask(pid) if mask_kind == "fused" else None   # None -> io.load_mask 读 mask_fast_binary
        t0 = time.perf_counter()
        out = pipeline.segment_case(pid, mask=m, **kwargs_from_cfg(CFG, {"number": number}))
        dt = time.perf_counter() - t0
        r = per_case_metrics(out["v"], out["pred_lab"], out["pred_inst"], out["lab"], out["ginst"])
        rows.append(dict(case=pid, n_gt_teeth=r["n_gt_teeth"], n_hit=r["n_hit"],
                         dice_macro=r["dice_macro"], dice_micro=r["dice_micro"],
                         hd95_mm=r["hd95_mm"], recall=r["recall"], latency_s=dt,
                         missed_fdi=r.get("missed_fdi", [])))
        t_all.append(dt)

    dm = float(np.mean([x["dice_macro"] for x in rows]))
    dicem = float(np.mean([x["dice_micro"] for x in rows]))
    hd = float(np.mean([x["hd95_mm"] for x in rows]))
    hit = int(sum(x["n_hit"] for x in rows))
    gtn = int(sum(x["n_gt_teeth"] for x in rows))
    lat = float(np.mean(t_all))

    payload = dict(
        split=split, method=f"dp3d_c geometric pipeline ({mask_kind} mask, number={number})",
        mask_source=mask_kind, number=number, config_stage2=CFG, config_hash=CFG_HASH,
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        n_cases=len(rows), n_gt_teeth=gtn, n_hit=hit,
        recall=round(hit / gtn, 6),
        dice_macro=round(dm, 6), dice_micro=round(dicem, 6), hd95_mm=round(hd, 6),
        latency_s_mean=round(lat, 6), latency_s_total=round(float(sum(t_all)), 6),
        per_case=rows,
        notes="A 收尾定稿重跑：configs/run.yaml number=seed，frozen 用 fused(mask_inst) 掩膜；"
              "val 无 fused 产物（mask_inst 只覆盖 frozen 24 例），故 val 用 mask_fast_binary。",
    )
    p = os.path.join(RES, f"metrics_{tag}.json")
    json.dump(payload, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[{tag}] {split} n={len(rows)} dice_macro={dm:.4f} dice_micro={dicem:.4f} "
          f"hit={hit}/{gtn}={hit / gtn:.4f} hd95={hd:.4f} lat={lat:.4f}s -> {p}")
    return payload, rows


# frozen：order 作对照，seed 作交付口径；val：seed
order_payload, _ = run_split("frozen_test", "fused", "order", "frozen_order")
seed_payload, seed_rows = run_split("frozen_test", "fused", "seed", "frozen_seed")
val_payload, _ = run_split("val", "fast_binary_auto", "seed", "val_seed")

# 逐例 CSV（交付口径）
csv_path = os.path.join(RES, "metrics_frozen_seed_per_case.csv")
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["case", "n_gt_teeth", "n_hit", "recall", "dice_macro", "dice_micro", "hd95_mm", "latency_s"])
    for x in seed_rows:
        w.writerow([x["case"], x["n_gt_teeth"], x["n_hit"], f"{x['recall']:.4f}",
                    f"{x['dice_macro']:.6f}", f"{x['dice_micro']:.6f}",
                    f"{x['hd95_mm']:.4f}", f"{x['latency_s']:.4f}"])
    w.writerow(["SUMMARY", seed_payload["n_gt_teeth"], seed_payload["n_hit"],
                f"{seed_payload['recall']:.4f}", f"{seed_payload['dice_macro']:.6f}",
                f"{seed_payload['dice_micro']:.6f}", f"{seed_payload['hd95_mm']:.4f}",
                f"{seed_payload['latency_s_mean']:.4f}"])
print("csv:", csv_path)

# 一致性断言（与 E1 实验态逐位对齐）
exp = dict(dice_macro=0.7112, hit=231, hd95=2.883)
print("\n=== 与 E1 实验态核对 ===")
print(f"dice_macro  {seed_payload['dice_macro']:.4f}  expect ~{exp['dice_macro']}")
print(f"hit         {seed_payload['n_hit']}/{seed_payload['n_gt_teeth']}  expect {exp['hit']}/311")
print(f"hd95        {seed_payload['hd95_mm']:.4f}  expect ~{exp['hd95']}")
print(f"order->seed {order_payload['dice_macro']:.4f} -> {seed_payload['dice_macro']:.4f} "
      f"({seed_payload['dice_macro'] - order_payload['dice_macro']:+.4f}) "
      f"hit {order_payload['n_hit']} -> {seed_payload['n_hit']}")
print(f"val seed    {val_payload['dice_macro']:.4f} hit {val_payload['n_hit']}/{val_payload['n_gt_teeth']} "
      f"(order 基线 0.7304 / 123-155)")

ok = (abs(seed_payload["dice_macro"] - exp["dice_macro"]) < 0.001
      and seed_payload["n_hit"] == exp["hit"]
      and abs(seed_payload["hd95_mm"] - exp["hd95"]) < 0.01)
print("\nVERDICT:", "PASS 交付态与实验态一致" if ok else "FAIL 不一致，需排查")
