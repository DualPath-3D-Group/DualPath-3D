# -*- coding: utf-8 -*-
"""在冻结集上复现 E6：MRF 初始标签 + 窄带图割（+ 可选病例级路由）。

用法::

    python scripts/run_chain_cut.py --split frozen_test --tau 0.84 \\
        --json results/final/metrics_chain_cut.json

``--tau`` 缺省时不做路由（纯 E6）。脚本不训练、不重跑分割模型以外的东西，
只消费 fastpath 的 prob_33 与项目原生 MRF 输出。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(HERE / "src"))

from dualpath3d import load_config  # noqa: E402
from dualpath3d.data import loaders  # noqa: E402
from dualpath3d.eval import metrics  # noqa: E402
from dualpath3d.fastpath import dataset as ds  # noqa: E402
from dualpath3d.fastpath import predict as P  # noqa: E402
from dualpath3d.fastpath import roi as roi_lib  # noqa: E402
from dualpath3d.fastpath import sparse as S  # noqa: E402
from dualpath3d.fusion import chain as CH  # noqa: E402
from dualpath3d.fusion.taxonomy import NUM_CLASSES, tooth_index  # noqa: E402


def build_prob33(sparse_probs: np.ndarray, classes, jaw: str) -> np.ndarray:
    """32 类稀疏概率 → 33 类共用索引（按颌过滤，防止对颌近零列覆盖本颌）。"""
    p33 = np.zeros((sparse_probs.shape[0], NUM_CLASSES), dtype=np.float32)
    for k, fdi in enumerate(classes):
        fdi = int(fdi)
        if fdi == 0:
            p33[:, 0] += sparse_probs[:, k]
            continue
        quad = fdi // 10
        if jaw == "upper" and quad not in (1, 2):
            continue
        if jaw == "lower" and quad not in (3, 4):
            continue
        p33[:, tooth_index(fdi)] += sparse_probs[:, k]
    p33[:, 0] += np.clip(1.0 - p33.sum(axis=1), 0.0, 1.0)
    p33 /= np.maximum(p33.sum(axis=1, keepdims=True), 1e-8)
    return p33


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(HERE), help="仓库根（含 configs/checkpoints/data）")
    ap.add_argument("--split", default="frozen_test")
    ap.add_argument("--config", default="configs/fastpath_research.yaml")
    ap.add_argument("--tau", type=float, default=None, help="路由阈值；缺省不路由")
    ap.add_argument("--beta", type=float, default=0.8)
    ap.add_argument("--no-cut", action="store_true", help="只输出初始（MRF）标签，做同口径基线")
    ap.add_argument("--json", default="results/final/metrics_chain_cut.json")
    ap.add_argument("--csv", default=None, help="逐例CSV；缺省与--json同目录、同前缀，避免覆盖其他实验")
    args = ap.parse_args(argv)

    project = Path(args.project).resolve()
    cfg = load_config(str(project / args.config))
    ck = P.load_checkpoint(str(project / "checkpoints/fastpath/best.pt"))
    pred = P.FastPathPredictor(ck, cfg, device="cpu")
    sparse_cfg = dict(ck.get("sparse", {}))
    pred.cfg.setdefault("refine", {}).update({"beta": float(args.beta), "iters": 5})

    pids = [p["pid"] for p in loaders.load_frozen_testset()] if args.split.startswith("frozen") \
        else loaders.load_split(args.split)
    rows, t0 = [], time.perf_counter()
    for pid in pids:
        mesh = loaders.load_mesh(pid)
        jaw = "upper" if pid.endswith("_upper") else "lower"
        indices = S.sample_indices(
            mesh.vertices, method=str(sparse_cfg.get("method", "fps")),
            n_points=int(sparse_cfg.get("n_points", 2048)),
            voxel_size_mm=float(sparse_cfg.get("voxel_size_mm", 1.2)),
            seed=int(cfg.get("seed", 20261012)) + ds.crc32_pid(pid),
        )
        feat, _, _ = S.build_features(mesh.vertices, indices, k=int(sparse_cfg.get("k_neighbors", 16)),
                                      jaw=ds.jaw_flag(pid), local_k=0, coord_mode="cartesian")
        nb, _ = S.knn_neighbors(np.asarray(mesh.vertices, dtype=np.float64)[indices],
                                int(sparse_cfg.get("graph_k", 16)))
        out = pred.predict_case(mesh, feat, indices, nb=nb)

        sparse_verts = np.asarray(mesh.vertices, dtype=np.float64)[indices]
        p33 = build_prob33(np.asarray(out["probs"], dtype=np.float32), pred.classes, jaw)
        p33_full = p33[roi_lib.nearest_ref_indices(mesh.vertices, sparse_verts)]

        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces)
        init_fdi = np.asarray(out["labels_full"], dtype=np.int32)
        if args.no_cut:
            res = CH.ChainResult(labels=init_fdi.copy(), routed_back=False, bad_ratio=0.0,
                                 band_ratio=0.0, changed_ratio=0.0, violations=0, reverted=0)
        else:
            res = CH.apply_chain(verts, faces, p33_full, init_fdi, jaw, route_tau=args.tau)
        pred_fdi = res.labels

        gt_fdi = np.asarray(mesh.labels, dtype=np.int32)
        gt_inst = loaders.instances_from_labels(faces, gt_fdi)
        pred_inst = loaders.instances_from_labels(faces, pred_fdi)
        m = metrics.per_case_metrics(verts, pred_fdi, pred_inst, gt_fdi, gt_inst)
        rows.append({
            "pid": pid,
            "dice_macro": m["dice_macro"], "dice_micro": m["dice_micro"],
            "hd95_mm": m["hd95_mm"], "n_hit": m["n_hit"], "n_gt_teeth": m["n_gt_teeth"],
            "routed_back": int(res.routed_back), "bad_ratio": res.bad_ratio,
            "band_ratio": res.band_ratio, "changed_ratio": res.changed_ratio,
            "violations": res.violations, "reverted": res.reverted,
        })
        print("%-22s macro %.4f hit %2d/%2d routed %d bad %.3f"
              % (pid, m["dice_macro"], m["n_hit"], m["n_gt_teeth"], res.routed_back, res.bad_ratio),
              flush=True)

    summary = {
        "split": args.split,
        "method": ("semantic checkpoint prob + native MRF(beta=%.2f)" % args.beta)
                  + ("" if args.no_cut else " + narrow-band cut")
                  + (" + case routing(tau=%.2f)" % args.tau
                     if args.tau is not None and not args.no_cut else ""),
        "route_tau": None if args.no_cut else args.tau,
        "route_validation_status": "not_applicable" if args.no_cut or args.tau is None
                                   else "caller_must_document_validation_provenance",
        "n_cases": len(rows),
        "n_gt_teeth": sum(r["n_gt_teeth"] for r in rows),
        "n_hit": sum(r["n_hit"] for r in rows),
        "dice_macro": metrics.aggregate([r["dice_macro"] for r in rows])["mean"],
        "dice_micro": metrics.aggregate([r["dice_micro"] for r in rows])["mean"],
        "hd95_mm": metrics.aggregate([r["hd95_mm"] for r in rows])["mean"],
        "band_ratio": metrics.aggregate([r["band_ratio"] for r in rows])["mean"],
        "changed_ratio": metrics.aggregate([r["changed_ratio"] for r in rows])["mean"],
        "violations": sum(r["violations"] for r in rows),
        "routed_cases": sum(r["routed_back"] for r in rows),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_json = project / args.json
    out_csv = project / args.csv if args.csv else out_json.with_name(out_json.stem + "_per_case.csv")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"summary": summary, "per_case": rows}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
