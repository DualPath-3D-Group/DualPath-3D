# -*- coding: utf-8 -*-
"""E6 加固版：给「MRF + 窄带图割」加两条不依赖 GT 的止损规则，让融合不再掉命中。

规则 1（块级保护回滚）：图割把某个预测牙类切成了比原块小一半以上的碎块，
或整类消失时，把该块回滚到 MRF 的值。只保护"本来就完整"的牙，不阻止牙-牙边界交换。
规则 2（逐例似然择优）：比较 MRF 与 E6 在同一 prob_33 上的平均对数似然
（Σ log p[label] / V），取高者。纯无监督，不看 GT，等价于"谁的标签更被概率支持"。
"""
import sys, json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
M2 = Path("/home/user/.doubao/agent_mode/workspace/unz_M2")
PROJ = Path("/home/user/.doubao/agent_mode/workspace/deliv/unz_B/DualPath3D")
sys.path.insert(0, str(M2)); sys.path.insert(0, str(PROJ))

from dualpath_gate.mesh_ops import vertex_adjacency
from scipy.sparse.csgraph import connected_components
from dualpath_gate.metrics import evaluate_case
from real_eval import fdi_to_index, micro_dice, recall_pair
from dualpath_cut.pipeline import CutConfig, build_band, energy_terms, _smooth_prob
from dualpath_cut.graphcut import run_cut
from dualpath_cut.mesh import fragment_guard

from dp3d import load_config
from dp3d.data import loaders
from dp3d.fastpath import dataset as ds, predict as P, sparse as S

cfg = load_config(str(PROJ / "configs/fastpath.yaml"))
ck = P.load_checkpoint(str(PROJ / "checkpoints/fastpath/best.pt"))
pred = P.FastPathPredictor(ck, cfg, device="cpu")
sc = dict(ck.get("sparse", {}))
cut = CutConfig(**{k: v for k, v in yaml.safe_load(
    open(M2 / "configs/cut.yaml", encoding="utf-8")).items()
    if k in CutConfig.__dataclass_fields__})
pred.cfg.setdefault("refine", {}).update({"beta": 0.8, "iters": 5})


def guard_blocks(mrf, e6, A, min_keep=0.5):
    """块级保护：某牙类被切到明显小于原块（或整类消失）时回滚。"""
    out = e6.copy()
    for c in [int(x) for x in np.unique(mrf) if int(x) > 0]:
        idx0 = np.flatnonzero(mrf == c)
        if idx0.size == 0:
            continue
        s0 = idx0.size
        idx1 = np.flatnonzero(out == c)
        if idx1.size == 0:
            out[idx0] = mrf[idx0]           # 整类消失 → 全回滚
            continue
        n, comp = connected_components(A[idx1][:, idx1], directed=False)
        new_idx = np.flatnonzero(out != mrf)          # 只可能是图割改过的地方
        # 找出"新块"：位于原类区域之外、被图割赋成 c 的块
        for k in range(n):
            blk = idx1[comp == k]
            was = (mrf[blk] == c).mean()          # 这块里原本就属于 c 的比例
            frac = blk.size / s0
            if was >= 0.5 and frac < min_keep:   # 原本是 c 的块被切小了 → 回滚
                out[blk] = mrf[blk]
    return out


def loglik(p33, lab):
    p = np.clip(p33, 1e-12, None)
    return float(np.mean(np.log(p[np.arange(len(lab)), lab])))


rows = []
pids = [p["pid"] for p in loaders.load_frozen_testset()]
for pid in pids:
    mesh = loaders.load_mesh(pid)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    gt = fdi_to_index(np.asarray(mesh.labels, dtype=np.int32))
    V = verts.shape[0]
    idx = S.sample_indices(mesh.vertices, method=str(sc.get("method", "fps")),
                          n_points=int(sc.get("n_points", 2048)),
                          voxel_size_mm=float(sc.get("voxel_size_mm", 1.2)),
                          seed=int(cfg.get("seed", 20261012)) + ds.crc32_pid(pid))
    feat, _, _ = S.build_features(mesh.vertices, idx, k=int(sc.get("k_neighbors", 16)),
                                  jaw=ds.jaw_flag(pid), local_k=0, coord_mode="cartesian")
    nb, _ = S.knn_neighbors(np.asarray(mesh.vertices, dtype=np.float64)[idx], int(sc.get("graph_k", 16)))
    o = pred.predict_case(mesh, feat, idx, nb=nb)
    mrf = fdi_to_index(np.asarray(o["labels_full"], dtype=np.int32))
    p33 = np.asarray(o["probs_full"], dtype=np.float32) if "probs_full" in o else None
    if p33 is None or p33.shape != (V, 33):
        p33 = np.load(M2 / "cache_frozen" / (pid + ".npz"))["p33"].astype(np.float32)

    A = vertex_adjacency(faces, V)
    band = build_band(mrf, A, cut.band_rings, cut.band_mode, cut.free_tooth_only)
    r, c, w = energy_terms(verts, faces, A, mrf, cut)
    p_used = p33 if cut.unary_smooth <= 0 else _smooth_prob(p33, A, cut.unary_smooth)
    e6, _ = run_cut(p_used, mrf, r, c, w, band, max_sweeps=cut.max_sweeps)
    for _ in range(max(1, cut.passes) - 1):
        b2 = build_band(e6, A, cut.band_rings, cut.band_mode, cut.free_tooth_only)
        e6, _ = run_cut(p_used, e6, r, c, w, b2)
        band = band | b2
    e6, _ = fragment_guard(e6, mrf, band, A)

    e6g = guard_blocks(mrf, e6, A)
    # 规则 2：逐例似然择优（含 guard 版）
    cands = {"MRF": mrf, "E6": e6, "E6_guard": e6g}
    ll = {k: loglik(p33, v) for k, v in cands.items()}
    best = "E6_guard" if ll["E6_guard"] >= ll["MRF"] else "MRF"
    e6s = cands[best]

    for tag, lab in (("MRF", mrf), ("E6", e6), ("E6_guard", e6g), ("E6_select", e6s)):
        ev = evaluate_case(pid, lab, gt, verts, A)
        ha, hf, nt = recall_pair(lab, gt)
        rows.append({"pid": pid, "scheme": tag, "macro": round(ev.macro_dice, 6),
                     "micro": round(micro_dice(lab, gt), 6), "hd95": round(ev.hd95, 4),
                     "hit_any": ha, "hit_fdi": hf, "gt": nt,
                     "under": ev.undersegment, "frag": ev.fragments,
                     "ll_mrf": round(ll["MRF"], 5), "ll_guard": round(ll["E6_guard"], 5),
                     "chosen": best})
    print(pid, "ll mrf %.5f e6g %.5f -> %s" % (ll["MRF"], ll["E6_guard"], best), flush=True)

out = ROOT / "results/real"
json.dump(rows, open(out / "chain_guard_per_case.json", "w"), indent=1)
summ = {}
for tag in ("MRF", "E6", "E6_guard", "E6_select"):
    L = [r for r in rows if r["scheme"] == tag]
    summ[tag] = {"macro": round(float(np.mean([r["macro"] for r in L])), 6),
                 "micro": round(float(np.mean([r["micro"] for r in L])), 6),
                 "hd95": round(float(np.nanmean([r["hd95"] for r in L])), 4),
                 "hit_any": sum(r["hit_any"] for r in L), "hit_fdi": sum(r["hit_fdi"] for r in L),
                 "gteeth": sum(r["gt"] for r in L), "under": sum(r["under"] for r in L),
                 "frag": sum(r["frag"] for r in L)}
summ["selected_mrf"] = sum(1 for r in rows if r["scheme"] == "E6_select" and r["chosen"] == "MRF")
json.dump(summ, open(out / "chain_guard.json", "w"), indent=1, ensure_ascii=False)
md = ["| 环节 | Macro Dice | 微 Dice | HD95(mm) | 命中(无关) | 命中(一致) | 块级欠切 | 碎片 |",
      "| --- | --- | --- | --- | --- | --- | --- | --- |"]
for tag in ("MRF", "E6", "E6_guard", "E6_select"):
    a = summ[tag]
    md.append(f"| {tag} | {a['macro']:.6f} | {a['micro']:.6f} | {a['hd95']} | {a['hit_any']}/{a['gteeth']} | {a['hit_fdi']}/{a['gteeth']} | {a['under']} | {a['frag']} |")
md.append("")
md.append(f"逐例择优：{24 - summ['selected_mrf']} 例选 E6_guard、{summ['selected_mrf']} 例退回 MRF。")
(out / "chain_guard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
