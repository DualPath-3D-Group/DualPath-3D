# -*- coding: utf-8 -*-
"""E6 的「置信度闸门」版：图割只保留被概率支持的改动。

对每个被图割改过的顶点 v，比较 p33[v, 新类] 与 p33[v, 旧类]：
只有新类概率 >= ratio × 旧类概率才接受，否则回滚到 MRF。
ratio 是无监督的自信度阈值（不看 GT），扫 1.0 / 1.2 / 1.5 / 2.0 / 3.0。
这是成员1 方案B「置信度门控」的思路，用在图割改动上，而不是全图上。
"""
import sys, json
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
M2 = Path("/home/user/.doubao/agent_mode/workspace/unz_M2")
PROJ = Path("/home/user/.doubao/agent_mode/workspace/deliv/unz_B/DualPath3D")
sys.path.insert(0, str(M2)); sys.path.insert(0, str(PROJ))

from dualpath_gate.mesh_ops import vertex_adjacency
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

RATIOS = [1.0, 1.2, 1.5, 2.0, 3.0, 99.0]
rows = []
for pid in [x["pid"] for x in loaders.load_frozen_testset()]:
    mesh = loaders.load_mesh(pid)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    gt = fdi_to_index(np.asarray(mesh.labels, dtype=np.int32))
    V = verts.shape[0]
    idx = S.sample_indices(mesh.vertices, method=str(sc.get("method", "fps")), n_points=int(sc.get("n_points", 2048)),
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

    ch = e6 != mrf
    p_new = p33[np.arange(V), e6]; p_old = p33[np.arange(V), mrf]
    for ratio in RATIOS:
        keep = ch & (p_new >= ratio * p_old)
        e = np.where(keep, e6, mrf)
        ev = evaluate_case(pid, e, gt, verts, A)
        ha, hf, nt = recall_pair(e, gt)
        rows.append({"pid": pid, "ratio": ratio, "macro": round(ev.macro_dice, 6),
                     "micro": round(micro_dice(e, gt), 6), "hd95": round(ev.hd95, 4),
                     "hit_any": ha, "hit_fdi": hf, "gt": nt, "under": ev.undersegment,
                     "changed": round(float(keep.mean()), 4), "revert": round(float((ch & ~keep).mean()), 4)})
    print(pid, "changed %.4f" % ch.mean(), flush=True)

out = ROOT / "results/real"
json.dump(rows, open(out / "chain_margin_per_case.json", "w"), indent=1)
summ = []
for ratio in RATIOS:
    L = [r for r in rows if r["ratio"] == ratio]
    summ.append({"ratio": ratio, "macro": round(float(np.mean([r["macro"] for r in L])), 6),
                 "micro": round(float(np.mean([r["micro"] for r in L])), 6),
                 "hd95": round(float(np.nanmean([r["hd95"] for r in L])), 4),
                 "hit_any": sum(r["hit_any"] for r in L), "hit_fdi": sum(r["hit_fdi"] for r in L),
                 "gteeth": sum(r["gt"] for r in L), "under": sum(r["under"] for r in L),
                 "changed_ratio": round(float(np.mean([r["changed"] for r in L])), 4),
                 "reverted_ratio": round(float(np.mean([r["revert"] for r in L])), 4)})
json.dump(summ, open(out / "chain_margin.json", "w"), indent=1, ensure_ascii=False)
md = ["| 概率闸门 | Macro Dice | 微 Dice | HD95(mm) | 命中(无关) | 命中(一致) | 块级欠切 | 接受改动率 | 回滚率 |",
      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
lab = {1.0: "1.0（只收概率上升）", 1.2: "1.2", 1.5: "1.5", 2.0: "2.0", 3.0: "3.0", 99.0: "不设闸门（原 E6）"}
for a in summ:
    md.append(f"| {lab[a['ratio']]} | {a['macro']:.6f} | {a['micro']:.6f} | {a['hd95']} | {a['hit_any']}/{a['gteeth']} | {a['hit_fdi']}/{a['gteeth']} | {a['under']} | {a['changed_ratio']} | {a['reverted_ratio']} |")
(out / "chain_margin.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
