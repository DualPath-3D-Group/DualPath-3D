# -*- coding: utf-8 -*-
"""快通路推理入口（B 负责，十个固定入口脚本之一）。

三种用法，同一个脚本：

1. **正式推理**（默认）：在给定划分上逐例跑完，写出
   ``results/fastpath/roi/<pid>_roi.json``、
   ``results/fastpath/masks/<pid>_mask.npz`` 与逐例耗时
   ``results/fastpath/latency_binary.csv``。
2. ``--bench-sparse``：实测「体素降采样 vs 最远点采样」的单例耗时，
   给方案书要求的「稀疏化二选一」提供实测依据。
3. ``--make-figure``：置信度阈值 PR 扫描 + 稀疏点数扫描，出
   ``results/figures/fast_pr.png``。

纪律：

* 掩膜写 ``results/mask_fast/``（B 的落点），**绝不**写 ``results/mask/``（C 的落点）；
* 耗时按「读网格 → 稀疏化 → 基元 → 前向 → 上采样 → 写盘」端到端计，含 IO，
  不挑对自己有利的口径；
* 本脚本不产出任何正式指标：召回/耗时由 ``scripts/evaluate.py`` 统一算，
  这里打印的只是运行期自检数。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dualpath3d import (  # noqa: E402
    config_hash,
    ensure_dir,
    git_commit,
    load_config,
    repo_path,
    utc_now,
    write_json,
)
from dualpath3d.data import loaders  # noqa: E402
from dualpath3d.eval import metrics  # noqa: E402
from dualpath3d.fastpath import dataset as ds  # noqa: E402
from dualpath3d.fastpath import predict as predict_lib  # noqa: E402
from dualpath3d.fastpath import roi as roi_lib  # noqa: E402
from dualpath3d.fastpath import sparse as sparse_ops  # noqa: E402

LOG_PREFIX = "[infer_fast]"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DualPath-3D 快通路推理（ROI + 粗掩膜 + 耗时日志）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", default="configs/fastpath_binary.yaml", help="快通路配置")
    p.add_argument(
        "--ckpt", default=None,
        help="快通路权重；缺省为 <paths.ckpt_dir>/best.pt；逗号分隔可做集成",
    )
    p.add_argument("--data-config", default=None, help="数据配置，默认取快通路配置里的 data_config")
    p.add_argument("--split", default="frozen", help="train / val / frozen，默认 frozen")
    p.add_argument("--pid", action="append", default=None, help="只跑指定病例，可重复")
    p.add_argument("--roi-dir", default=None, help="ROI JSON 落点，默认取配置")
    p.add_argument("--mask-dir", default=None, help="粗掩膜落点，默认取配置")
    p.add_argument("--latency-csv", default=None, help="逐例耗时日志，默认取配置")
    p.add_argument("--score-threshold", type=float, default=None, help="覆盖 ROI 置信度阈值")
    p.add_argument("--n-points", type=int, default=None, help="覆盖稀疏点数")
    p.add_argument("--sparse-method", default=None, help="fps 或 voxel")
    p.add_argument("--device", default=None, help="cuda / cpu；缺省取配置")
    p.add_argument("--no-write", action="store_true", help="只算不落盘（自检用）")
    p.add_argument("--bench-sparse", action="store_true", help="实测两种稀疏化的单例耗时后退出")
    p.add_argument("--bench-cases", type=int, default=6, help="稀疏化实测用的病例数")
    p.add_argument("--make-figure", action="store_true", help="出 results/figures/fast_pr.png")
    p.add_argument("--figure", default=None, help="图片目录，默认取配置 paths.figures_dir")
    return p


# ---------------------------------------------------------------------------
# 单例端到端
# ---------------------------------------------------------------------------
def run_case(
    predictor: predict_lib.FastPathPredictor,
    pid: str,
    sparse_cfg: Dict[str, Any],
    seed: int,
    score_threshold: Optional[float],
    use_jaw: bool = True,
    local_k: int = 0,
    coord_mode: str = "cartesian",
) -> Dict[str, Any]:
    """从读网格一路做到全分辨率标签；``latency_s`` 是端到端墙上时钟（含 IO）。"""
    import torch

    cuda_sync = predictor.device.type == "cuda"
    if cuda_sync:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    mesh = loaders.load_mesh(pid)
    indices = sparse_ops.sample_indices(
        mesh.vertices,
        method=str(sparse_cfg.get("method", "fps")),
        n_points=int(sparse_cfg.get("n_points", 2048)),
        voxel_size_mm=float(sparse_cfg.get("voxel_size_mm", 1.2)),
        seed=int(seed) + ds.crc32_pid(pid),
    )
    feat, _, _ = sparse_ops.build_features(
        mesh.vertices,
        indices,
        k=int(sparse_cfg.get("k_neighbors", 16)),
        jaw=(ds.jaw_flag(pid) if use_jaw else None),
        local_k=int(local_k),
        coord_mode=str(coord_mode),
    )
    nb, _ = sparse_ops.knn_neighbors(
        np.asarray(mesh.vertices, dtype=np.float64)[indices],
        int(sparse_cfg.get("graph_k", 12)),
    )
    out = predictor.predict_case(
        mesh, feat, indices, score_threshold=score_threshold, nb=nb
    )
    if cuda_sync:
        torch.cuda.synchronize()
    out["latency_s"] = time.perf_counter() - t0
    out["mesh"] = mesh
    out["feat"] = feat
    out["indices"] = indices
    return out


def write_case_outputs(out: Dict[str, Any], roi_dir: Path, mask_dir: Path) -> None:
    """落盘 ROI JSON 与粗掩膜；掩膜字段与 A 的读取口径一致（vertices/labels/instances）。"""
    pid = str(out["pid"])
    write_json(roi_dir / ("%s_roi.json" % pid), out["roi"])
    mesh = out["mesh"]
    np.savez_compressed(
        mask_dir / ("%s_mask.npz" % pid),
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        labels=np.asarray(out["labels_full"], dtype=np.int32),
        instances=np.asarray(out["instances_full"], dtype=np.int32),
    )


def append_latency(path: Path, pid: str, seconds: float, source: str = "fast") -> None:
    """按 pid 更新耗时；字段与 A 的 ``results/latency.csv`` 兼容。"""
    ensure_dir(path.parent)
    rows: Dict[str, Dict[str, str]] = {}
    if path.exists():
        with open(path, "r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row.get("pid") or "").strip()
                if key:
                    rows[key] = {
                        "seconds": (row.get("seconds") or "").strip(),
                        "source": (row.get("source") or "fast").strip(),
                    }
    rows[str(pid)] = {"seconds": "%.6f" % float(seconds), "source": str(source)}
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["pid", "seconds", "source"])
        for key in sorted(rows):
            writer.writerow([key, rows[key]["seconds"], rows[key]["source"]])


# ---------------------------------------------------------------------------
# 稀疏化二选一：实测
# ---------------------------------------------------------------------------
def bench_sparse(
    pids: Sequence[str], sparse_cfg: Dict[str, Any], seed: int, rounds: int = 3
) -> List[Dict[str, Any]]:
    """对两种稀疏化各测「读网格 / 稀疏化 / 基元」耗时，返回逐行统计。"""
    rows: List[Dict[str, Any]] = []
    for method in ("fps", "voxel"):
        t_load = t_sample = t_feat = 0.0
        counts: List[int] = []
        for pid in pids:
            best = None
            for _ in range(int(rounds)):
                t0 = time.perf_counter()
                mesh = loaders.load_mesh(pid)
                t1 = time.perf_counter()
                idx = sparse_ops.sample_indices(
                    mesh.vertices,
                    method=method,
                    n_points=int(sparse_cfg.get("n_points", 2048)),
                    voxel_size_mm=float(sparse_cfg.get("voxel_size_mm", 1.2)),
                    seed=int(seed) + ds.crc32_pid(pid),
                )
                t2 = time.perf_counter()
                sparse_ops.build_features(
                    mesh.vertices, idx, k=int(sparse_cfg.get("k_neighbors", 16))
                )
                t3 = time.perf_counter()
                cur = (t1 - t0, t2 - t1, t3 - t2, len(idx))
                if best is None or cur[1] < best[1]:
                    best = cur
            t_load += best[0]
            t_sample += best[1]
            t_feat += best[2]
            counts.append(int(best[3]))
        n = max(1, len(pids))
        rows.append(
            {
                "method": method,
                "load_mesh_s": round(t_load / n, 4),
                "sample_s": round(t_sample / n, 4),
                "features_s": round(t_feat / n, 4),
                "pre_forward_s": round((t_load + t_sample + t_feat) / n, 4),
                "n_sparse": int(np.mean(counts)),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 出图
# ---------------------------------------------------------------------------
def make_figure(
    predictor: predict_lib.FastPathPredictor,
    cfg: Dict[str, Any],
    pids: Sequence[str],
    sparse_cfg: Dict[str, Any],
    seed: int,
    iou_thr: float,
    score_threshold: float,
    figure_path: Path,
    use_jaw: bool = True,
    local_k: int = 0,
    coord_mode: str = "cartesian",
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    """稀疏点数扫描 + 置信度阈值扫描，出图并返回两组行。"""
    eval_cfg = dict(cfg.get("eval", {}) or {})
    sweep_points = [int(v) for v in (eval_cfg.get("sweep_n_points") or [512, 1024, 2048])]
    thresholds = [float(v) for v in (eval_cfg.get("pr_thresholds") or [0.0, 0.5, 0.9])]
    default_points = int(sparse_cfg.get("n_points", 2048))

    sweep_rows: List[Dict[str, float]] = []
    cache_default: Dict[str, Dict[str, Any]] = {}
    binary = str(getattr(predictor, "task", "fdi")) == "binary"
    for n_pts in sweep_points:
        sub_cfg = dict(sparse_cfg)
        sub_cfg["n_points"] = int(n_pts)
        recalls: List[float] = []
        latencies: List[float] = []
        for pid in pids:
            out = run_case(
                predictor, pid, sub_cfg, seed, score_threshold,
                use_jaw=use_jaw, local_k=local_k, coord_mode=coord_mode,
            )
            if binary:
                values = roi_lib.binary_case_metrics(
                    out["labels_full"], out["mesh"].labels
                )
                recalls.append(float(values["dice"]))
            else:
                recall, _ = metrics.recall_localization(
                    out["labels_full"], out["instances_full"], out["mesh"].labels,
                    out["mesh"].instances, iou_thr,
                )
                recalls.append(float(recall))
            latencies.append(float(out["latency_s"]))
            if int(n_pts) == default_points:
                cache_default[pid] = out
        sweep_row = {
            "n_points": float(n_pts),
            "latency_s": round(float(np.mean(latencies)), 6),
        }
        sweep_row["dice" if binary else "recall"] = round(
            float(np.mean(recalls)), 6
        )
        sweep_rows.append(sweep_row)
        print(
            "%s 扫描 n_points=%5d → %s %.6f  单例 %.3f s"
            % (
                LOG_PREFIX, n_pts,
                "Dice" if binary else "召回",
                sweep_rows[-1]["dice" if binary else "recall"],
                sweep_rows[-1]["latency_s"],
            )
        )

    if not cache_default:  # 默认点数不在扫描表里时补跑一次
        for pid in pids:
            cache_default[pid] = run_case(
                predictor, pid, sparse_cfg, seed, score_threshold,
                use_jaw=use_jaw, local_k=local_k, coord_mode=coord_mode,
            )

    pr_rows: List[Dict[str, float]] = []
    for thr in thresholds:
        precs: List[float] = []
        recs: List[float] = []
        for pid in pids:
            out = cache_default[pid]
            if binary:
                labels = predict_lib.threshold_binary_labels(
                    out["probs"], out["sparse_vertices"],
                    out["mesh"].vertices, float(thr),
                )
            else:
                labels = predict_lib.threshold_labels(
                    out["probs"], out["sparse_vertices"], out["mesh"].vertices,
                    predictor.classes, float(thr),
                )
            instances = loaders.instances_from_labels(out["mesh"].faces, labels)
            if binary:
                values = roi_lib.binary_case_metrics(labels, out["mesh"].labels)
                prec, rec = values["precision"], values["recall"]
            else:
                prec, rec = roi_lib.localization_precision_recall(
                    labels, instances, out["mesh"].labels, out["mesh"].instances, iou_thr
                )
            precs.append(float(prec))
            recs.append(float(rec))
        pr_rows.append(
            {
                "score_threshold": round(float(thr), 4),
                "precision": round(float(np.mean(precs)), 6),
                "recall": round(float(np.mean(recs)), 6),
            }
        )
        print(
            "%s 阈值 %.2f → precision %.6f  召回 %.6f"
            % (LOG_PREFIX, thr, pr_rows[-1]["precision"], pr_rows[-1]["recall"])
        )

    machine = "DualPath-3D fastpath | torch device=%s | machine: see docs/fastpath.md" % (
        predictor.device.type,
    )
    plotter = roi_lib.plot_binary_curve if binary else roi_lib.plot_fast_pr
    plotter(
        figure_path, sweep_rows, pr_rows,
        sparse_method=str(sparse_cfg.get("method", "fps")), machine_note=machine,
    )
    print("%s 已出图：%s" % (LOG_PREFIX, figure_path))
    return sweep_rows, pr_rows


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    data_cfg_path = args.data_config or str(cfg.get("data_config", "configs/data.yaml"))
    data_cfg = load_config(data_cfg_path)
    paths = dict(cfg.get("paths", {}) or {})
    sparse_cfg = dict(cfg.get("sparse", {}) or {})
    if args.n_points is not None:
        sparse_cfg["n_points"] = int(args.n_points)
    if args.sparse_method:
        sparse_cfg["method"] = args.sparse_method
    seed = int(cfg.get("seed", 0) or 0)

    splits_dir = str(data_cfg.get("splits_dir", "data/splits"))
    splits_file = repo_path(splits_dir + "/patient_split.json")
    if args.pid:
        pids = list(args.pid)
        split_name = "explicit"
    else:
        split_name = args.split
        pids = loaders.load_split(split_name, splits_file)
    if not pids:
        print("%s 没有可跑的病例（split=%s）" % (LOG_PREFIX, split_name))
        return 2

    iou_thr = float((cfg.get("eval", {}) or {}).get("iou_thr", 0.5))
    score_threshold = (
        float(args.score_threshold)
        if args.score_threshold is not None
        else float((cfg.get("roi", {}) or {}).get("score_threshold", 0.0))
    )

    # --bench-sparse 不需要权重：它量的是稀疏化本身的代价，要先于权重加载处理
    if args.bench_sparse:
        n_bench = max(1, int(args.bench_cases))
        rows = bench_sparse(pids[:n_bench], sparse_cfg, seed)
        print(
            "\n%s 稀疏化实测（单例，含读网格 / 稀疏化 / 基元；n=%d 例取最好一轮）"
            % (LOG_PREFIX, min(len(pids), n_bench))
        )
        print(
            "  %-6s %10s %10s %10s %14s %9s"
            % ("方法", "读网格", "稀疏化", "基元", "前向之前合计", "点数")
        )
        for r in rows:
            print(
                "  %-6s %10.4f %10.4f %10.4f %14.4f %9d"
                % (r["method"], r["load_mesh_s"], r["sample_s"], r["features_s"],
                   r["pre_forward_s"], r["n_sparse"])
            )
        faster = min(rows, key=lambda r: r["pre_forward_s"])
        print(
            "  结论（按「前向之前合计」）：%s 更快；是否作为默认值还要看召回是否同档，"
            "依据见 docs/fastpath.md 的稀疏化小节" % faster["method"]
        )
        return 0

    default_ckpt = str(Path(str(paths.get("ckpt_dir", "checkpoints/fastpath"))) / "best.pt")
    ckpt_paths = [
        p.strip() for p in str(args.ckpt or default_ckpt).split(",") if p.strip()
    ]
    ckpt = predict_lib.load_checkpoint(repo_path(ckpt_paths[0]), device="cpu")
    ckpt_sparse = dict(ckpt.get("sparse", {}) or {})
    # 稀疏化设置的优先级：命令行覆盖 > 配置文件 > 权重里记录训练时的值 > 代码默认
    sparse_defaults = {"method": "fps", "n_points": 2048, "voxel_size_mm": 1.2,
                       "k_neighbors": 16}
    for key, dflt in sparse_defaults.items():
        if key not in sparse_cfg:
            sparse_cfg[key] = ckpt_sparse.get(key, dflt)
    # 配置与权重记录的稀疏化口径不一致 = 用 A 口径喂养 B 口径训出来的网络，
    # 不会报错、只会悄悄掉点。这里必须显式喊出来。
    for key in ("method", "n_points"):
        if key in ckpt_sparse and str(sparse_cfg.get(key)) != str(ckpt_sparse[key]):
            print(
                "%s ⚠ 稀疏化口径与权重不一致：config %s=%s / 权重训练时 %s=%s。"
                "请把 configs/fastpath.yaml 改回权重训练时的口径，否则会掉点。"
                % (LOG_PREFIX, key, sparse_cfg.get(key), key, ckpt_sparse[key])
            )
    print(
        "%s 权重：%s（task=%s，epoch=%s，逐点准确率=%s，commit=%s，config_hash=%s）"
        % (LOG_PREFIX, ckpt_paths[0], ckpt.get("task", "fdi"), ckpt.get("epoch"),
           ckpt.get("val_point_acc") or ckpt.get("val_recall"),
           ckpt.get("commit"), ckpt.get("config_hash"))
    )

    if len(ckpt_paths) > 1:
        members = [ckpt] + [
            predict_lib.load_checkpoint(repo_path(p), device="cpu") for p in ckpt_paths[1:]
        ]
        predictor = predict_lib.FastPathEnsemble(members, cfg, device=args.device)
        print("%s 集成推理：%d 个权重的 softmax 平均" % (LOG_PREFIX, len(members)))
    else:
        predictor = predict_lib.FastPathPredictor(ckpt, cfg, device=args.device)
    # 是否使用「上/下颌」条件列：权重里记了训练时的选择，优先按权重走，
    # 避免训练用了、推理忘了（或反过来）导致输入维度不一致。
    ckpt_feat = dict(ckpt.get("features", {}) or {})
    use_jaw = bool(
        ckpt_feat.get("use_jaw", (cfg.get("features", {}) or {}).get("use_jaw", True))
    )
    local_k = int(
        ckpt_feat.get("local_k", (cfg.get("features", {}) or {}).get("local_k", 0))
    )
    coord_mode = str(
        ckpt_feat.get(
            "coord_mode", (cfg.get("features", {}) or {}).get("coord_mode", "cartesian")
        )
    )

    if args.make_figure:
        fig_dir = ensure_dir(
            repo_path(args.figure or str(paths.get("figures_dir", "results/figures")))
        )
        fig_path = fig_dir / "fast_pr.png"
        sweep_rows, pr_rows = make_figure(
            predictor, cfg, pids, sparse_cfg, seed, iou_thr, score_threshold, fig_path,
            use_jaw=use_jaw, local_k=local_k, coord_mode=coord_mode,
        )
        if not args.no_write:
            write_json(
                repo_path("results") / "fast_pr_rows.json",
                {
                    "sweep": sweep_rows,
                    "pr": pr_rows,
                    "sparse_method": sparse_cfg.get("method"),
                    "n_points_default": int(sparse_cfg.get("n_points", 2048)),
                },
            )
        return 0

    roi_dir = ensure_dir(repo_path(args.roi_dir or str(paths.get("roi_dir", "results/roi"))))
    mask_dir = ensure_dir(
        repo_path(args.mask_dir or str(paths.get("mask_dir", "results/mask_fast")))
    )
    latency_path = repo_path(
        args.latency_csv or str(paths.get("latency_log", "results/latency_fast.csv"))
    )
    print(
        "%s split=%s，%d 例；稀疏化=%s n_points=%s；ROI→%s；掩膜→%s"
        % (LOG_PREFIX, split_name, len(pids), sparse_cfg.get("method"),
           sparse_cfg.get("n_points"), roi_dir, mask_dir)
    )

    recalls: List[float] = []
    latencies: List[float] = []
    binary_rows: List[Dict[str, Any]] = []
    binary = str(getattr(predictor, "task", "fdi")) == "binary"
    for pid in pids:
        out = run_case(
            predictor, pid, sparse_cfg, seed, score_threshold,
            use_jaw=use_jaw, local_k=local_k, coord_mode=coord_mode,
        )
        if not args.no_write:
            write_case_outputs(out, roi_dir, mask_dir)
            append_latency(latency_path, pid, out["latency_s"])
        if binary:
            values = roi_lib.binary_case_metrics(
                out["labels_full"], out["mesh"].labels
            )
            recalls.append(float(values["dice"]))
            binary_rows.append({"pid": pid, **values, "latency_s": out["latency_s"]})
        else:
            recall, _ = metrics.recall_localization(
                out["labels_full"], out["instances_full"], out["mesh"].labels,
                out["mesh"].instances, iou_thr,
            )
            recalls.append(float(recall))
        latencies.append(float(out["latency_s"]))
        if binary:
            print(
                "  - %-22s Dice %.4f  Precision %.4f  Recall %.4f  单例 %.3f s"
                % (
                    pid, values["dice"], values["precision"],
                    values["recall"], out["latency_s"],
                )
            )
        else:
            print(
                "  - %-22s 召回 %.4f  候选牙位 %2d  单例 %.3f s"
                % (pid, recall, len(out["roi"]["rois"]), out["latency_s"])
            )

    mean_primary = float(np.mean(recalls)) if recalls else 0.0
    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    print(
        "\n%s 自检汇总：%s %.6f，单例 %.4f s（n=%d）"
        % (
            LOG_PREFIX, "前景 Dice" if binary else "牙位召回",
            mean_primary, mean_lat, len(pids),
        )
    )
    if binary and not args.no_write:
        stamp = utc_now()
        commit = git_commit()
        cfg_hash = config_hash(args.config)
        records: List[Dict[str, Any]] = []
        for name, values, unit in (
            ("dice_micro", [row["dice"] for row in binary_rows], "ratio"),
            ("iou_micro", [row["iou"] for row in binary_rows], "ratio"),
            ("precision", [row["precision"] for row in binary_rows], "ratio"),
            ("recall", [row["recall"] for row in binary_rows], "ratio"),
            ("accuracy", [row["accuracy"] for row in binary_rows], "ratio"),
            ("latency_s", [row["latency_s"] for row in binary_rows], "s/case"),
        ):
            stat = metrics.aggregate(values)
            record = metrics.metric_record(
                name, stat["mean"], unit, stat["n"], commit, cfg_hash, stamp
            )
            record.update(
                {"std": stat["std"], "min": stat["min"], "max": stat["max"]}
            )
            records.append(record)
        metrics_name = (
            "metrics_fast_binary.json"
            if split_name == "frozen"
            else "metrics_fast_binary_%s.json" % split_name
        )
        out_metrics = repo_path("results") / metrics_name
        write_json(
            out_metrics,
            {
                "meta": {
                    "task": "binary",
                    "split": split_name,
                    "n": len(binary_rows),
                    "report_eligible": split_name == "frozen",
                    "positive_class": "all tooth FDI codes collapsed to 1",
                    "note": "B evaluates tooth/gum semantics; FDI identity belongs to C.",
                    "commit": commit,
                    "config_hash": cfg_hash,
                    "timestamp": stamp,
                },
                "results": records,
                "per_case": binary_rows,
            },
        )
        print("%s 二分类指标：%s" % (LOG_PREFIX, out_metrics))
    if not args.no_write:
        print("%s 耗时日志：%s" % (LOG_PREFIX, latency_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
