# -*- coding: utf-8 -*-
"""全链条 E7：MRF → 成员2 窄带图割 → 实例化 → 成员4(D) 的序列 DP 编号。

三方接口原样复用：图割来自 unz_M2/dualpath_cut，DP 来自 unz_D_FDI/.../geometry/fdi_dp。
只为回答「四条方案能不能串成一条端到端管线、串起来结果如何」。
"""
import sys, json
from pathlib import Path
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
M2 = Path("/home/user/.doubao/agent_mode/workspace/unz_M2")
Dp = Path("/home/user/.doubao/agent_mode/workspace/unz_D_FDI/DualPath3D_D_FDI_DP")
B = Path("/home/user/.doubao/agent_mode/workspace/deliv/unz_B/DualPath3D")
for p in (str(M2), str(Dp / "src"), str(B)):
    sys.path.insert(0, p)

import yaml
from dualpath_gate.mesh_ops import vertex_adjacency
from dualpath_gate.metrics import evaluate_case
from real_eval import micro_dice, recall_pair
from dualpath_cut.pipeline import CutConfig, build_band, energy_terms, _smooth_prob, e4_labels
from dualpath_cut.graphcut import run_cut
from dualpath_cut.mesh import fragment_guard, instances_from_labels
from dualpath3d.geometry import fdi_dp
from dp3d.fastpath import roi as R

UP = [11,12,13,14,15,16,17,18,21,22,23,24,25,26,27,28]
LO = [31,32,33,34,35,36,37,38,41,42,43,44,45,46,47,48]


def idx_to_fdi(idx, jaw):
    """共用索引 → FDI：idx 1..8 = 1x/4x 组，9..16 = 2x/3x 组（带颌别，+20）。"""
    base = UP if jaw == "upper" else LO
    out = np.zeros_like(idx, dtype=np.int32)
    m = idx > 0
    out[m] = np.asarray(base, np.int32)[idx[m] - 1]
    return out


def fdi_to_idx(fdi):
    """FDI 码 → 共用索引（31..38 → 1..8, 41..48 → 9..16 各自的组号）。"""
    f = np.asarray(fdi, np.int32)
    out = np.zeros_like(f)
    m = f > 0
    q, u = f[m] // 10, f[m] % 10
    out[m] = np.where((q == 1) | (q == 4), u, u + 8)
    return out


def names_for(jaw):
    base = UP if jaw == "upper" else LO
    return [0] + base + base      # 33 项：冗余 16 列复制本颌组，保证软证据列对齐
cfg_raw = yaml.safe_load(open(M2 / "configs/cut.yaml", encoding="utf-8"))
cfg = CutConfig(**{k: v for k, v in cfg_raw.items() if k in CutConfig.__dataclass_fields__})

rows = []
for f in sorted((M2 / "cache_frozen").glob("*.npz")):
    pid = f.stem; jaw = pid.rsplit("_", 1)[1]
    z = np.load(f); p33 = z["p33"].astype(np.float32); gt = z["gt"].astype(np.int32)
    faces = z["faces"].astype(np.int32)
    mz = np.load(B / "data" / "processed" / (pid + ".npz"))
    verts = np.asarray(mz["vertices"], dtype=np.float32)
    if verts.shape[0] != p33.shape[0]:
        continue
    A = vertex_adjacency(faces.astype(np.int64), verts.shape[0])
    lp = np.log(np.clip(p33, 1e-12, None)).astype(np.float64)
    mrf = R.refine_labels_mrf(np.asarray(faces, np.int64), lp, beta=0.8, iters=5).astype(np.int32)
    e1, e4, _ = e4_labels(p33, faces, verts, A)

    band = build_band(mrf, A, cfg.band_rings, cfg.band_mode, cfg.free_tooth_only)
    r, c, w = energy_terms(verts, faces.astype(np.int64), A, mrf, cfg)
    p_used = p33 if cfg.unary_smooth <= 0 else _smooth_prob(p33, A, cfg.unary_smooth)
    e6, _ = run_cut(p_used, mrf, r, c, w, band, max_sweeps=cfg.max_sweeps)
    for _ in range(max(1, cfg.passes) - 1):
        b2 = build_band(e6, A, cfg.band_rings, cfg.band_mode, cfg.free_tooth_only)
        e6, _ = run_cut(p_used, e6, r, c, w, b2)
        band = band | b2
    e6, _ = fragment_guard(e6, mrf, band, A)

    # 实例化 + DP 重编号
    fdi_lab = idx_to_fdi(e6, jaw)
    inst, irows = instances_from_labels(e6, A, jaw)
    inst = inst.copy(); inst[inst >= 0] += 1  # 0 留给背景，实例从 1 开始
    try:
        dp = fdi_dp.assign_fdi_sequence_dp(verts, inst, jaw, prob_33=p33,
                                           label_names=names_for(jaw), seed_labels=fdi_lab)
        e7 = np.asarray(dp["labels"], dtype=np.int32)
        dp_ok = 1
    except Exception as ex:
        print(pid, "DP fail", ex); e7 = fdi_lab; dp_ok = 0

    for tag, lab_idx in (("E1", e1), ("E4(gate)", e4), ("MRF", mrf),
                         ("E6=MRF+cut", e6), ("E7=E6+DP", fdi_to_idx(e7))):
        lab = idx_to_fdi(lab_idx, jaw)
        ev = evaluate_case(pid, lab_idx, gt, verts, A)
        ha, hf, nt = recall_pair(lab_idx, gt)
        rows.append({"pid": pid, "scheme": tag, "macro": round(ev.macro_dice, 6),
                     "micro": round(micro_dice(lab, gt), 6), "hd95": round(ev.hd95, 4),
                     "hit_any": ha, "hit_fdi": hf, "gt": nt, "under": ev.undersegment,
                     "frag": ev.fragments, "dp_ok": dp_ok})
    print(pid, "ok")

out = ROOT / "results/real"
json.dump(rows, open(out / "chain_full_per_case.json", "w"), indent=1)
summ = {}
for tag in ("E1", "E4(gate)", "MRF", "E6=MRF+cut", "E7=E6+DP"):
    L = [r for r in rows if r["scheme"] == tag]
    summ[tag] = {"macro": round(float(np.mean([r["macro"] for r in L])), 6),
                 "micro": round(float(np.mean([r["micro"] for r in L])), 6),
                 "hd95": round(float(np.nanmean([r["hd95"] for r in L])), 4),
                 "hit_any": sum(r["hit_any"] for r in L), "hit_fdi": sum(r["hit_fdi"] for r in L),
                 "gteeth": sum(r["gt"] for r in L), "under": sum(r["under"] for r in L),
                 "frag": sum(r["frag"] for r in L)}
json.dump(summ, open(out / "chain_full.json", "w"), indent=1, ensure_ascii=False)
md = ["| 环节 | Macro Dice | 微 Dice | HD95(mm) | 命中(无关) | 命中(一致) | 块级欠切 | 碎片 |",
      "| --- | --- | --- | --- | --- | --- | --- | --- |"]
for tag in ("E1", "E4(gate)", "MRF", "E6=MRF+cut", "E7=E6+DP"):
    a = summ[tag]
    md.append(f"| {tag} | {a['macro']:.6f} | {a['micro']:.6f} | {a['hd95']} | {a['hit_any']}/{a['gteeth']} | {a['hit_fdi']}/{a['gteeth']} | {a['under']} | {a['frag']} |")
(out / "chain_full.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n" + "\n".join(md))
