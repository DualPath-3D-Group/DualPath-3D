# -*- coding: utf-8 -*-
"""串联实验 E6：我的 MRF 主力 + 成员2 的窄带图割（把图割的起点从 E4 换成 MRF）。

为什么值得做：成员2 的图割在 E4（0.749355）上把欠切从 125 降到 76，但命中
从 252 掉到 241。如果能以更强的 MRF（0.757756）作起点，有望同时拿到
「更高的 Dice」和「更少的欠切」。图割代码与配置原样使用成员2 的（未改一行）。
"""
import os, sys, json
from pathlib import Path
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
M2 = Path("/home/user/.doubao/agent_mode/workspace/unz_M2")
sys.path.insert(0, str(M2))
B = Path("/home/user/.doubao/agent_mode/workspace/deliv/unz_B/DualPath3D")

from dualpath_gate.mesh_ops import vertex_adjacency            # noqa: E402
from dualpath_gate.metrics import evaluate_case                # noqa: E402
from real_eval import micro_dice, recall_pair                  # noqa: E402
from dualpath_cut.pipeline import CutConfig, build_band, energy_terms, _smooth_prob  # noqa: E402
from dualpath_cut.graphcut import run_cut                      # noqa: E402
from dualpath_cut.mesh import fragment_guard                   # noqa: E402
from dualpath_cut.pipeline import e4_labels                 # noqa: E402
import yaml                                                    # noqa: E402

cfg_raw = yaml.safe_load(open(M2 / "configs/cut.yaml", encoding="utf-8"))
cfg = CutConfig(**{k: v for k, v in cfg_raw.items() if k in CutConfig.__dataclass_fields__})

def mrf_labels(p33, faces, beta=0.8, iters=5):
    from dp3d.fastpath import roi as R
    lp = np.log(np.clip(p33, 1e-12, None)).astype(np.float64)
    return R.refine_labels_mrf(np.asarray(faces, dtype=np.int64), lp, beta=beta, iters=iters).astype(np.int32)

rows = []
for f in sorted((M2 / "cache_frozen").glob("*.npz")):
    pid = f.stem
    z = np.load(f)
    p33 = z["p33"].astype(np.float32); gt = z["gt"].astype(np.int32)
    faces = z["faces"].astype(np.int32)
    mz = np.load(B / "data" / "processed" / (pid + ".npz"))
    verts = np.asarray(mz["vertices"], dtype=np.float32)
    if verts.shape[0] != p33.shape[0]:
        print("skip", pid); continue
    sys.path.insert(0, str(B))
    from dp3d.fastpath import roi as R
    A = vertex_adjacency(faces.astype(np.int64), verts.shape[0])
    mrf = mrf_labels(p33, faces)
    e1, e4, gr = e4_labels(p33, faces, verts, A)

    band = build_band(mrf, A, cfg.band_rings, cfg.band_mode, cfg.free_tooth_only)
    r, c, w = energy_terms(verts, faces.astype(np.int64), A, mrf, cfg)
    p_used = p33 if cfg.unary_smooth <= 0 else _smooth_prob(p33, A, cfg.unary_smooth)
    e6, st = run_cut(p_used, mrf, r, c, w, band, max_sweeps=cfg.max_sweeps,
                     cand_topk=cfg.cand_topk, cand_p_min=cfg.cand_p_min)
    for _ in range(max(1, cfg.passes) - 1):
        b2 = build_band(e6, A, cfg.band_rings, cfg.band_mode, cfg.free_tooth_only)
        e6, _ = run_cut(p_used, e6, r, c, w, b2, max_sweeps=cfg.max_sweeps)
        band = band | b2
    e6, reverted = fragment_guard(e6, mrf, band, A)
    viol = int(((e6 != mrf) & ~band).sum())

    for tag, lab in (("MRF", mrf), ("E1", e1), ("E4(gate)", e4), ("MRF+cut(E6)", e6)):
        ev = evaluate_case(pid, lab, gt, verts, A)
        ha, hf, nt = recall_pair(lab, gt)
        rows.append({"pid": pid, "scheme": tag, "macro": round(ev.macro_dice, 6),
                     "micro": round(micro_dice(lab, gt), 6), "hd95": round(ev.hd95, 4),
                     "hit_any": ha, "hit_fdi": hf, "gt": nt,
                     "cls_under": ev.undersegment, "frag": ev.fragments})
    rows.append({"pid": pid, "scheme": "_stats", "macro": round(float(band.mean()), 4),
                 "micro": round(float((e6 != mrf).mean()), 4), "hd95": viol,
                 "hit_any": reverted, "hit_fdi": 0, "gt": 0, "cls_under": 0, "frag": 0})
    print(pid, "band %.3f chg %.3f viol %d revert %d" % (band.mean(), (e6 != mrf).mean(), viol, reverted))

summ = {}
for tag in ("MRF", "E1", "E4(gate)", "MRF+cut(E6)"):
    L = [r for r in rows if r["scheme"] == tag]
    summ[tag] = {"macro": round(float(np.mean([r["macro"] for r in L])), 6),
                 "micro": round(float(np.mean([r["micro"] for r in L])), 6),
                 "hd95": round(float(np.nanmean([r["hd95"] for r in L])), 4),
                 "hit_any": sum(r["hit_any"] for r in L), "hit_fdi": sum(r["hit_fdi"] for r in L),
                 "gteeth": sum(r["gt"] for r in L), "cls_under": sum(r["cls_under"] for r in L),
                 "frag": sum(r["frag"] for r in L)}
S = [r for r in rows if r["scheme"] == "_stats"]
summ["stats"] = {"band_ratio": round(float(np.mean([r["macro"] for r in S])), 4),
                 "changed_ratio": round(float(np.mean([r["micro"] for r in S])), 4),
                 "violations": int(sum(r["hd95"] for r in S)), "reverted": int(sum(r["hit_any"] for r in S))}
out = ROOT / "results" / "real"
open(out / "chain_mrf_cut.json", "w", encoding="utf-8").write(json.dumps(summ, ensure_ascii=False, indent=2))
md = ["| 方案 | Macro Dice | 微 Dice | HD95(mm) | 命中(无关) | 命中(一致) | 类实例欠切 | 碎片 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
for tag in ("E1", "E4(gate)", "MRF", "MRF+cut(E6)"):
    a = summ[tag]
    md.append(f"| {tag} | {a['macro']:.6f} | {a['micro']:.6f} | {a['hd95']} | {a['hit_any']}/{a['gteeth']} | {a['hit_fdi']}/{a['gteeth']} | {a['cls_under']} | {a['frag']} |")
md += ["", f"窄带占比 {summ['stats']['band_ratio']:.3f}，改动率 {summ['stats']['changed_ratio']:.3f}，"
           f"保护项越权 {summ['stats']['violations']}，孤岛回滚 {summ['stats']['reverted']}。"]
(out / "chain_mrf_cut.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n" + "\n".join(md))
