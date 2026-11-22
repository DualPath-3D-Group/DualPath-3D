# -*- coding: utf-8 -*-
"""唯一评测入口（A 负责，十个固定入口脚本之一）。

纪律（见 04 第二节「评测脚本的唯一入口」行）
--------------------------------------------
- 唯一入口是本脚本，唯一指标实现在 ``src/dualpath3d/eval/metrics.py``，禁止另写一份指标。
- 结果 JSON 的字段固定为 ``metric / value / unit / n / commit / config_hash / timestamp``。
- **只有 ``--split frozen`` 的结果才允许写进报告**；跑 val/train 会显式报警。

典型用法
--------
::

    python scripts/evaluate.py --split frozen --pred results/mask/
    python scripts/evaluate.py --split frozen --pred results/mask/ --latency results/latency.csv

输出
----
- ``results/metrics_<split>.json``：五个指标 + meta（含 skipped 清单）
- ``results/failure_cases/index.csv``：逐例明细，失败案例库的索引
- ``results/failure_cases/<pid>.json``：逐例明细（含逐颗牙的命中情况）
"""

from __future__ import annotations

import argparse
import csv
import sys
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

LOG_PREFIX = "[evaluate]"


# ---------------------------------------------------------------------------
# 读耗时日志
# ---------------------------------------------------------------------------
def read_latency_log(path: Path) -> Dict[str, float]:
    """读 results/latency.csv（pid,seconds[,source]）。文件不存在就返回空表。"""
    if not path.exists():
        return {}
    out: Dict[str, float] = {}
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pid = (row.get("pid") or "").strip()
            raw = (row.get("seconds") or "").strip()
            if not pid or not raw:
                continue
            try:
                out[pid] = float(raw)
            except ValueError:
                continue
    return out


# ---------------------------------------------------------------------------
# 单例评测
# ---------------------------------------------------------------------------
def evaluate_case(
    pid: str, pred_dir: Path, iou_thr: float
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """返回 (逐例指标, 跳过原因)。跳过原因非空表示本病例不参与均值。"""
    try:
        mesh = loaders.load_mesh(pid)
    except FileNotFoundError as exc:
        return None, "no_gt:%s" % exc
    try:
        pred_labels, pred_instances = loaders.load_mask(pid, pred_dir)
    except FileNotFoundError:
        return None, "no_prediction"

    if pred_instances is None:
        pred_instances = loaders.instances_from_labels(mesh.faces, pred_labels)
    if pred_labels.shape[0] != mesh.labels.shape[0]:
        return None, "topology_mismatch:%d!=%d" % (pred_labels.shape[0], mesh.labels.shape[0])
    gt_instances = mesh.instances
    if gt_instances.shape[0] != mesh.labels.shape[0]:
        gt_instances = loaders.instances_from_labels(mesh.faces, mesh.labels)

    result = metrics.per_case_metrics(
        mesh.vertices, pred_labels, pred_instances, mesh.labels, gt_instances, iou_thr
    )
    result["pid"] = pid
    return result, None


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    split = args.split or str(cfg.get("default_split", "frozen"))
    pred_dir = repo_path(args.pred or str(cfg.get("pred_dir", "results/mask")))
    results_dir = ensure_dir(repo_path(str(cfg.get("results_dir", "results"))))
    failure_dir = ensure_dir(repo_path(str(cfg.get("failure_dir", "results/failure_cases"))))
    iou_thr = float(cfg.get("iou_thr", 0.5))

    if split != "frozen":
        print(
            "%s ⚠ 当前 split=%s，不是 frozen。按纪律，这一轮结果不得写进报告"
            "（只有 --split frozen 的结果才允许）。" % (LOG_PREFIX, split)
        )

    try:
        pids = loaders.load_split(split, repo_path(str(cfg.get("splits_file", "data/splits/patient_split.json"))))
    except (FileNotFoundError, KeyError) as exc:
        print("%s 读划分失败：%s" % (LOG_PREFIX, exc))
        print("%s 先跑：python scripts/prepare_data.py --config configs/data.yaml" % LOG_PREFIX)
        return 2
    if not pids:
        print("%s 划分 %s 是空的，没有可评测病例" % (LOG_PREFIX, split))
        return 2

    print(
        "%s split=%s，%d 例；预测目录 %s；config_hash=%s；commit=%s"
        % (LOG_PREFIX, split, len(pids), pred_dir, config_hash(args.config), git_commit())
    )

    per_case: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    for pid in pids:
        result, reason = evaluate_case(pid, pred_dir, iou_thr)
        if result is None:
            skipped.append({"pid": pid, "reason": reason or "unknown"})
            print("  - %s 跳过：%s" % (pid, reason))
            continue
        per_case.append(result)

    if not per_case:
        print(
            "%s 没有任何病例拿到「GT + 预测」配对，无法产出指标。\n"
            "  预测应由 C 的 scripts/infer_slow.py 写到 %s 下（<pid>_mask.npz）；\n"
            "  链路自检可先跑：python scripts/prepare_data.py --source synthetic --emit-demo-pred"
            % (LOG_PREFIX, pred_dir)
        )
        return 2

    latency = read_latency_log(repo_path(str(cfg.get("latency_log", "results/latency.csv"))))
    latency_values = [latency[p] for p in [c["pid"] for c in per_case] if p in latency]

    commit = git_commit()
    cfg_hash = config_hash(args.config)
    stamp = utc_now()
    dice_macro_stats = metrics.aggregate([c["dice_macro"] for c in per_case])
    dice_micro_stats = metrics.aggregate([c["dice_micro"] for c in per_case])
    hd95_stats = metrics.aggregate([c["hd95_mm"] for c in per_case])
    recall_stats = metrics.aggregate([c["recall"] for c in per_case])
    latency_stats = metrics.aggregate(latency_values)

    records: List[Dict[str, Any]] = []
    for stat, name, unit in (
        (dice_macro_stats, "dice_macro", "ratio"),
        (dice_micro_stats, "dice_micro", "ratio"),
        (hd95_stats, "hd95_mm", "mm"),
        (recall_stats, "recall", "ratio"),
        (latency_stats, "latency_s", "s/case"),
    ):
        value = stat["mean"]
        record = metrics.metric_record(name, value, unit, stat["n"], commit, cfg_hash, stamp)
        record["std"] = stat["std"]
        record["min"] = stat["min"]
        record["max"] = stat["max"]
        metrics.validate_record({k: record[k] for k in metrics.METRIC_FIELDS})
        records.append(record)

    out_json = results_dir / ("metrics_%s.json" % split)
    verify_ok = True
    if args.verify_against:
        verify_ok = verify_golden(Path(args.verify_against), records)
    write_json(
        out_json,
        {
            "meta": {
                "project": cfg.get("project"),
                "split": split,
                "report_eligible": split == "frozen",
                "n_pids_in_split": len(pids),
                "n_evaluated": len(per_case),
                "n_skipped": len(skipped),
                "skipped": skipped,
                "pred_dir": str(pred_dir),
                "iou_thr": iou_thr,
                "latency_log_samples": len(latency_values),
                "thresholds": {
                    "recall": cfg.get("recall_threshold"),
                    "latency_s": cfg.get("latency_threshold_s"),
                    "dice": cfg.get("dice_threshold"),
                    "hd95_mm": cfg.get("hd95_threshold_mm"),
                },
                "commit": commit,
                "config_hash": cfg_hash,
                "timestamp": stamp,
                "note": "阈值一栏是判定线，不是实测值；达标线与数字以基线跑通后第一次实测为准",
            },
            "results": records,
            "per_case": [
                {
                    "pid": c["pid"],
                    "dice_macro": c["dice_macro"],
                    "dice_micro": c["dice_micro"],
                    "hd95_mm": c["hd95_mm"],
                    "recall": c["recall"],
                    "n_gt_teeth": c["n_gt_teeth"],
                    "n_hit": c["n_hit"],
                    "missed_fdi": c["missed_fdi"],
                    "failures": c["failures"],
                }
                for c in per_case
            ],
        },
    )

    if bool(cfg.get("write_per_case", True)):
        write_failure_cases(failure_dir, per_case, skipped, split, iou_thr, cfg)

    print("\n%s 指标（split=%s，n=%d 例）" % (LOG_PREFIX, split, len(per_case)))
    for record in records:
        value = record["value"]
        shown = "null（无样本）" if value is None else "%.6f" % value
        print(
            "  %-12s %-8s n=%-3d  均值=%s  标准差=%s"
            % (record["metric"], record["unit"], record["n"], shown, record["std"])
        )
    if skipped:
        print("  跳过 %d 例（见 meta.skipped 与 failure_cases/index.csv）" % len(skipped))
    print("  结果文件：%s" % out_json)
    print("  失败案例：%s" % failure_dir)

    # 达标线只做提示，不参与计算；未达标时给出人话结论
    if recall_stats["mean"] is not None and cfg.get("recall_threshold") is not None:
        if recall_stats["mean"] < float(cfg["recall_threshold"]):
            print(
                "  提示：牙位召回 %.6f 低于验收线 %s（阈值可调，需在报告里说明取舍）"
                % (recall_stats["mean"], cfg["recall_threshold"])
            )
    return 0 if verify_ok else 1


#: 04 第 2 阶段的验收判据是：「能复现 results/metrics_frozen.json 里的 Dice、HD95、
#: 召回、单例耗时四项数值（**耗时允许 ±5%**，其余须逐位一致）」。
#: 所以单例耗时按相对误差 ≤5% 判过，其余指标逐位比。这一条必须落在代码里：
#: 真实模型的耗时是墙上时钟，换台机器必然不同，拿「逐位一致」去卡会把
#: 符合验收的重跑误判成「复现失败」。
LATENCY_TOLERANCE = 0.05


def verify_golden(golden_path: Path, records: Sequence[Dict[str, Any]]) -> bool:
    """把本次结果与一份金标准比对（验收判据「四项数值可复现」的检查器）。

    B / C / D 换一台机器重跑时用这个，不必人眼看数：
        python scripts/evaluate.py --split frozen --pred results/mask/ \
            --verify-against results/_demo_real/metrics_frozen.golden.json
    比对口径：Dice / HD95 / 召回逐位一致；单例耗时按 ±5% 相对容差（见
    ``LATENCY_TOLERANCE``）。只比 metric / value / unit / n；commit、
    config_hash、timestamp 本来就该不同（换了机器或换了代码版本），不入比对。

    ⚠ 金标准绑定「代码版本 + 配置版本」：改了数据管道或影响处理与划分的配置后，
    旧金标准立即作废，须先重刷再比对，否则得到的是假警报。
    """
    from dualpath3d import read_json

    if not golden_path.exists():
        print("%s ⚠ 找不到金标准 %s，跳过比对" % (LOG_PREFIX, golden_path))
        return False
    golden = read_json(golden_path)
    gold_map = {r["metric"]: r for r in golden.get("results", [])}
    ok = True
    print(
        "\n%s 与金标准比对：%s（Dice/HD95/召回逐位一致；耗时容差 ±%.0f%%）"
        % (LOG_PREFIX, golden_path, LATENCY_TOLERANCE * 100.0)
    )
    for record in records:
        ref = gold_map.get(record["metric"])
        if ref is None:
            print("  %-12s 金标准里没有这一项 —— 无法比对" % record["metric"])
            ok = False
            continue
        same_unit = record["unit"] == ref["unit"]
        if record["metric"] == "latency_s":
            base = float(ref["value"]) or 1e-12
            dev = abs(float(record["value"]) - base) / base
            if dev <= LATENCY_TOLERANCE and same_unit:
                print(
                    "  %-12s ✓ 本次 %s / 金标准 %s（相对偏差 %.2f%%，容差 ±%.0f%%）"
                    % (record["metric"], record["value"], ref["value"],
                       dev * 100.0, LATENCY_TOLERANCE * 100.0)
                )
            else:
                print(
                    "  %-12s ✗ 本次 %s / 金标准 %s（相对偏差 %.2f%% 超出容差 ±%.0f%%；unit %s / %s）"
                    % (record["metric"], record["value"], ref["value"],
                       dev * 100.0, LATENCY_TOLERANCE * 100.0, record["unit"], ref["unit"])
                )
                ok = False
            continue
        same_value = record["value"] == ref["value"]
        if same_value and same_unit:
            print("  %-12s ✓ %s %s" % (record["metric"], record["value"], record["unit"]))
        else:
            print(
                "  %-12s ✗ 本次 %s / 金标准 %s（unit %s / %s）"
                % (record["metric"], record["value"], ref["value"], record["unit"], ref["unit"])
            )
            ok = False
    missing = sorted(set(gold_map) - {r["metric"] for r in records})
    if missing:
        print("  金标准里有、本次没算的项：%s" % missing)
        ok = False
    print("  结论：%s" % ("与金标准一致，可复现" if ok else "不一致 —— 不要把它当作复现成功"))
    return ok


def write_failure_cases(
    failure_dir: Path,
    per_case: Sequence[Dict[str, Any]],
    skipped: Sequence[Dict[str, str]],
    split: str,
    iou_thr: float,
    cfg: Dict[str, Any],
) -> None:
    """失败案例库：索引 + 逐例明细。报告里点名的失败案例一律从这两个文件取。"""
    dice_line = cfg.get("dice_threshold")
    index_path = failure_dir / "index.csv"
    with open(index_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "pid",
                "split",
                "dice_macro",
                "dice_micro",
                "hd95_mm",
                "recall",
                "n_gt_teeth",
                "n_hit",
                "missed_fdi",
                "failure_tags",
                "status",
            ]
        )
        for c in per_case:
            writer.writerow(
                [
                    c["pid"],
                    split,
                    c["dice_macro"],
                    c["dice_micro"],
                    c["hd95_mm"],
                    c["recall"],
                    c["n_gt_teeth"],
                    c["n_hit"],
                    ";".join(str(x) for x in c["missed_fdi"]),
                    ";".join(c["failures"]),
                    "ok" if not c["failures"] else "failure",
                ]
            )
        for s in skipped:
            writer.writerow([s["pid"], split, "", "", "", "", "", "", "", s["reason"], "skipped"])
    for c in per_case:
        write_json(failure_dir / ("%s.json" % c["pid"]), {"split": split, "iou_thr": iou_thr, **c})
    readme = failure_dir / "README.md"
    readme.write_text(
        "# results/failure_cases/ —— 失败案例库（A 负责维护）\n"
        "\n"
        "由 `python scripts/evaluate.py` 生成，报告里点名的失败案例一律从这里取。\n"
        "\n"
        "- `index.csv`：逐例明细（Dice / HD95 / 召回 / 漏掉的牙位 / 自动失败标签）\n"
        "- `<pid>.json`：单例明细，含逐颗牙的 IoU 与是否命中\n"
        "\n"
        "自动失败标签含义：\n"
        "\n"
        "- `missing_fdi:<牙位>`：GT 里存在但预测里整颗缺失\n"
        "- `low_dice_macro`：顶点级 macro Dice 低于 `configs/eval.yaml` 的 `dice_threshold`\n"
        "- `low_recall`：牙位召回低于 `recall_threshold`\n"
        "- `no_prediction` / `topology_mismatch` / `no_gt`：跳过原因，不参与均值但必须出现在报告里\n"
        "\n"
        "> 达标阈值不预设。`dice_threshold` 与 `hd95_threshold_mm` 以基线跑通后第一次实测为准。\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DualPath-3D semantic evaluation entry point",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", default="configs/eval.yaml", help="评测配置，默认 configs/eval.yaml")
    p.add_argument("--split", default=None, help="train / val / frozen，默认取配置里的 default_split")
    p.add_argument("--pred", default=None, help="预测目录或文件，默认取配置里的 pred_dir")
    p.add_argument("--latency", default=None, help="耗时日志 csv，默认取配置里的 latency_log")
    p.add_argument("--iou-thr", type=float, default=None, help="覆盖配置里的牙位命中 IoU 阈值")
    p.add_argument("--out-dir", default=None, help="覆盖结果目录")
    p.add_argument(
        "--verify-against",
        default=None,
        help="与一份金标准 metrics_*.json 逐位比对（换机器重跑时验证可复现性）",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.latency:
        cfg["latency_log"] = args.latency
    if args.iou_thr is not None:
        cfg["iou_thr"] = args.iou_thr
    if args.out_dir:
        cfg["results_dir"] = args.out_dir
        cfg["failure_dir"] = str(Path(args.out_dir) / "failure_cases")
    return run(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
