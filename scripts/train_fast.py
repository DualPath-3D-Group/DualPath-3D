# -*- coding: utf-8 -*-
"""快通路训练入口（B 负责，十个固定入口脚本之一）。

只做命令行与流程编排，业务逻辑全在 ``src/dualpath3d/fastpath/`` 里。

典型用法::

    python scripts/train_fast.py --config configs/fastpath.yaml
    python scripts/train_fast.py --epochs 30 --device cpu        # 无 GPU 时

产出::

    checkpoints/fastpath/best.pt   按「验证集牙位召回」选的权重
    checkpoints/fastpath/last.pt   最后一轮权重

权重里除了 ``state_dict`` 还写了 ``classes / in_dim / model / sparse / commit /
config_hash / history``：缺这些元信息，权重按纪律视为无效，不得写进报告。
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dualpath3d import (  # noqa: E402
    config_hash,
    ensure_dir,
    git_commit,
    load_config,
    repo_path,
    utc_now,
)
from dualpath3d.data import loaders  # noqa: E402
from dualpath3d.fastpath import dataset as ds  # noqa: E402
from dualpath3d.fastpath import model as model_lib  # noqa: E402
from dualpath3d.fastpath import predict as predict_lib  # noqa: E402

LOG_PREFIX = "[train_fast]"


def set_seed(seed: int) -> None:
    """固定随机源：CPU 侧走 numpy，深度侧走 torch；cudnn 也钉死到确定性档。"""
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DualPath-3D fast-path training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", default="configs/fastpath_binary.yaml", help="快通路配置")
    p.add_argument("--data-config", default=None, help="数据配置，默认取快通路配置里的 data_config")
    p.add_argument("--epochs", type=int, default=None, help="覆盖配置里的训练轮数")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--dice-weight", type=float, default=None, help="软 Dice 辅助损失权重")
    p.add_argument("--aug-rot-deg", type=float, default=None, help="覆盖绕牙弓法向旋转增强角度")
    p.add_argument("--aug-noise", type=float, default=None, help="覆盖归一化坐标高斯噪声")
    p.add_argument("--aug-scale-lo", type=float, default=None, help="覆盖几何增强最小尺度")
    p.add_argument("--aug-scale-hi", type=float, default=None, help="覆盖几何增强最大尺度")
    p.add_argument("--n-points", type=int, default=None, help="覆盖稀疏点数")
    p.add_argument("--sparse-method", default=None, help="fps 或 voxel")
    p.add_argument("--label-space", default="dataset", help="dataset（默认）或 split")
    p.add_argument("--task", default=None, help="fdi（原有逐牙位）/ binary（牙齿与牙龈二分类）")
    p.add_argument("--device", default=None, help="cuda / cpu；缺省取配置")
    p.add_argument("--seed", type=int, default=None, help="覆盖配置里的随机种子（集成成员靠它区分）")
    p.add_argument("--out-dir", default=None, help="权重目录，默认取配置 paths.ckpt_dir")
    p.add_argument("--eval-every", type=int, default=1, help="每多少轮在验证集上算一次召回")
    p.add_argument(
        "--select-by", default=None,
        help="point_acc / recall / binary_dice；缺省由配置 train.select_by 决定",
    )
    p.add_argument(
        "--init-ckpt", default=None,
        help="可选：从旧 FDI 权重迁移同形状主干参数；输出头仍按当前任务重建",
    )
    p.add_argument(
        "--train-splits", default=None,
        help="用哪些划分训练，逗号分隔；缺省取配置 train.splits（默认 train）",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    data_cfg_path = args.data_config or str(cfg.get("data_config", "configs/data.yaml"))
    data_cfg = load_config(data_cfg_path)

    sparse_cfg = dict(cfg.get("sparse", {}) or {})
    feat_cfg = dict(cfg.get("features", {}) or {})
    model_cfg = dict(cfg.get("model", {}) or {})
    train_cfg = dict(cfg.get("train", {}) or {})
    paths = dict(cfg.get("paths", {}) or {})
    task = str(args.task or cfg.get("task", "fdi")).strip().lower()
    if task not in ("fdi", "binary"):
        print("%s 未知 task=%r（只允许 fdi / binary）" % (LOG_PREFIX, task))
        return 2
    select_by = str(args.select_by or train_cfg.get("select_by", "point_acc"))

    if args.n_points is not None:
        sparse_cfg["n_points"] = int(args.n_points)
    if args.sparse_method:
        sparse_cfg["method"] = args.sparse_method
    if args.epochs is not None:
        train_cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        train_cfg["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        train_cfg["lr"] = float(args.lr)
    if args.dice_weight is not None:
        train_cfg["dice_weight"] = float(args.dice_weight)
    if args.aug_rot_deg is not None:
        train_cfg["aug_rot_deg"] = float(args.aug_rot_deg)
    if args.aug_noise is not None:
        train_cfg["aug_noise"] = float(args.aug_noise)
    if args.aug_scale_lo is not None:
        train_cfg["aug_scale_lo"] = float(args.aug_scale_lo)
    if args.aug_scale_hi is not None:
        train_cfg["aug_scale_hi"] = float(args.aug_scale_hi)
    if args.device:
        train_cfg["device"] = args.device

    seed = int(args.seed if args.seed is not None else (cfg.get("seed", 0) or 0))
    set_seed(seed)

    import torch
    import torch.nn as nn

    device_name = str(train_cfg.get("device", "cuda"))
    device = torch.device(
        device_name if (device_name != "cuda" or torch.cuda.is_available()) else "cpu"
    )
    if device_name.startswith("cuda") and device.type == "cpu":
        print("%s ⚠ 配置要求 cuda 但当前不可用，已自动退到 cpu 训练" % LOG_PREFIX)

    splits_dir = str(data_cfg.get("splits_dir", "data/splits"))
    splits_file = repo_path(splits_dir + "/patient_split.json")
    train_splits = [
        s.strip() for s in str(
            args.train_splits or train_cfg.get("splits", "train")
        ).split(",") if s.strip()
    ]
    train_pids: List[str] = []
    for name in train_splits:
        train_pids.extend(loaders.load_split(name, splits_file))
    train_pids = sorted(set(train_pids))
    val_pids = loaders.load_split("val", splits_file)
    print(
        "%s 训练划分=%s（%d 例）/ 验证=%d 例；稀疏化=%s n_points=%s；device=%s"
        % (LOG_PREFIX, "+".join(train_splits), len(train_pids), len(val_pids),
           sparse_cfg.get("method"), sparse_cfg.get("n_points"), device)
    )

    classes = ds.discover_label_space(
        args.label_space, train_pids=train_pids, task=task
    )
    if len(classes) < 2:
        print("%s 标签空间只有 %s，无法训练" % (LOG_PREFIX, classes))
        return 2
    print(
        "%s task=%s 标签空间（label_space=%s）：%d 类 —— %s"
        % (
            LOG_PREFIX, task, args.label_space, len(classes),
            "背景 0 + 牙齿前景 1" if task == "binary" else "背景 0 + FDI %s" % classes[1:],
        )
    )

    cache = ds.FastPathCache(
        classes=classes,
        method=str(sparse_cfg.get("method", "fps")),
        n_points=int(sparse_cfg.get("n_points", 2048)),
        voxel_size_mm=float(sparse_cfg.get("voxel_size_mm", 1.2)),
        k_neighbors=int(sparse_cfg.get("k_neighbors", 16)),
        seed=seed,
        use_jaw=bool(feat_cfg.get("use_jaw", True)),
        local_k=int(feat_cfg.get("local_k", 0)),
        graph_k=int(sparse_cfg.get("graph_k", 12)),
        coord_mode=str(feat_cfg.get("coord_mode", "cartesian")),
        task=task,
    )
    t0 = time.time()
    train_items = cache.prepare(train_pids)
    val_items = cache.prepare(val_pids)
    print(
        "%s 稀疏样本装配完成，用时 %.1f s（每种设置只算一次，后续轮次直接复用）"
        % (LOG_PREFIX, time.time() - t0)
    )

    in_dim = int(train_items[0]["feat"].shape[1])
    model = model_lib.build_model(model_cfg, in_dim=in_dim, n_classes=len(classes))
    init_path = args.init_ckpt or cfg.get("init_checkpoint")
    if init_path:
        init_file = repo_path(str(init_path))
        if init_file.exists():
            init_ckpt = torch.load(str(init_file), map_location="cpu", weights_only=False)
            src_state = init_ckpt.get("state_dict", init_ckpt)
            own_state = model.state_dict()
            transfer = {
                key: value for key, value in src_state.items()
                if key in own_state and tuple(value.shape) == tuple(own_state[key].shape)
            }
            model.load_state_dict(transfer, strict=False)
            skipped = sorted(set(own_state) - set(transfer))
            print(
                "%s 从 %s 迁移主干：%d/%d 个张量形状匹配；重建/跳过 %s"
                % (LOG_PREFIX, init_file, len(transfer), len(own_state), skipped)
            )
        else:
            print("%s ⚠ 初始化权重不存在，改为随机初始化：%s" % (LOG_PREFIX, init_file))
    model.to(device)
    summary = model_lib.model_summary(model)
    print(
        "%s 网络：%s  参数量=%d（%.3f M）"
        % (LOG_PREFIX, type(model).__name__, summary["params_total"],
           summary["params_total"] / 1e6)
    )

    class_w = torch.from_numpy(ds.class_weights(train_items, len(classes))).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_w, label_smoothing=float(train_cfg.get("label_smoothing", 0.05))
    )
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(train_cfg.get("epochs", 60))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(1, epochs))

    rng = np.random.default_rng(seed)
    batch_size = int(train_cfg.get("batch_size", 8))
    rot = float(train_cfg.get("aug_rot_deg", 15.0))
    lo = float(train_cfg.get("aug_scale_lo", 0.95))
    hi = float(train_cfg.get("aug_scale_hi", 1.05))
    noise = float(train_cfg.get("aug_noise", 0.01))
    mirror = bool(train_cfg.get("aug_mirror", True))
    polar = str(feat_cfg.get("coord_mode", "cartesian")).strip().lower() == "polar"
    log_every = int(train_cfg.get("log_every", 10))
    dice_weight = float(train_cfg.get("dice_weight", 0.0))

    val_predictor = predict_lib.FastPathPredictor(
        {"state_dict": model.state_dict(), "classes": classes, "in_dim": in_dim,
         "model": model_cfg, "task": task},
        {
            "model": model_cfg,
            "sparse": sparse_cfg,
            "roi": cfg.get("roi", {}),
            "smooth": cfg.get("smooth", {}),
            "refine": cfg.get("refine", {}),
            "arch_refine": cfg.get("arch_refine", {}),
            "tta": cfg.get("tta", {}),
            "train": {"device": device.type},
        },
        device=device.type,
    )
    iou_thr = float((cfg.get("eval", {}) or {}).get("iou_thr", 0.5))

    def val_point_acc() -> float:
        """验证集逐点分类准确率。比 12 例上的牙位召回稳得多，用来选权重。"""
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for item in val_items:
                logits = model_lib.forward_model(
                    model,
                    torch.from_numpy(item["feat"][None]).to(device),
                    torch.from_numpy(item["nb"][None]).to(device),
                )
                pred = logits[0].argmax(dim=-1).cpu().numpy()
                correct += int((pred == item["y"]).sum())
                total += int(item["y"].shape[0])
        return float(correct) / float(max(1, total))

    ckpt_dir = ensure_dir(
        repo_path(args.out_dir or str(paths.get("ckpt_dir", "checkpoints/fastpath")))
    )
    best_recall = -1.0
    best_epoch = -1
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_items))
        running = 0.0
        n_batch = 0
        for start in range(0, len(order), batch_size):
            sel = order[start : start + batch_size]
            feats: List[np.ndarray] = []
            labels: List[np.ndarray] = []
            graphs: List[np.ndarray] = []
            for i in sel:
                item = train_items[int(i)]
                f, yy = ds.augment_sample(
                    item["feat"], item["y"], item["arch_normal"], rng, classes,
                    rot_deg=rot, scale_lo=lo, scale_hi=hi, noise=noise,
                    mirror=mirror, polar=polar,
                )
                feats.append(f)
                labels.append(yy)
                graphs.append(item["nb"])
            x = torch.from_numpy(np.stack(feats)).to(device)
            y = torch.from_numpy(np.stack(labels)).to(device)
            nb = torch.from_numpy(np.stack(graphs)).to(device)
            optim.zero_grad(set_to_none=True)
            logits = model_lib.forward_model(model, x, nb)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            if dice_weight > 0.0:
                prob_fg = torch.softmax(logits, dim=-1)[..., 1]
                target_fg = (y != 0).to(dtype=prob_fg.dtype)
                inter = (prob_fg * target_fg).sum()
                denom = prob_fg.square().sum() + target_fg.square().sum()
                soft_dice = 1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)
                loss = loss + dice_weight * soft_dice
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            running += float(loss.detach().cpu())
            n_batch += 1
        sched.step()
        avg_loss = running / max(1, n_batch)
        row: Dict[str, Any] = {"epoch": epoch, "train_loss": round(avg_loss, 6)}
        acc = val_point_acc()
        row["val_point_acc"] = round(float(acc), 6)
        score = float(acc) if select_by == "point_acc" else None
        if epoch % max(1, args.eval_every) == 0 or epoch == epochs:
            val_predictor.model.load_state_dict(model.state_dict())
            val_predictor.model.eval()
            t_eval = time.time()
            if task == "binary":
                mean_dice, _, _ = val_predictor.evaluate_binary_split(val_pids, cache)
                row["val_dice"] = round(float(mean_dice), 6)
                if select_by == "binary_dice":
                    score = float(mean_dice)
            else:
                mean_recall, _, _ = val_predictor.evaluate_split(val_pids, cache, iou_thr=iou_thr)
                row["val_recall"] = round(float(mean_recall), 6)
                if select_by == "recall":
                    score = float(mean_recall)
            row["val_seconds"] = round(time.time() - t_eval, 3)
        if score is not None and score > best_recall:
            best_recall = float(score)
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "task": task,
                    "in_dim": in_dim,
                    "model": model_cfg,
                    "sparse": sparse_cfg,
                    "features": feat_cfg,
                    "roi": cfg.get("roi", {}),
                    "smooth": cfg.get("smooth", {}),
                    "train": train_cfg,
                    "seed": seed,
                    "epoch": epoch,
                    "select_by": select_by,
                    "select_score": round(float(score), 6),
                    "val_point_acc": round(float(acc), 6),
                    "val_recall": row.get("val_recall"),
                    "val_dice": row.get("val_dice"),
                    "commit": git_commit(),
                    "config_hash": config_hash(args.config),
                    "timestamp": utc_now(),
                },
                ckpt_dir / "best.pt",
            )
        history.append(row)

        if epoch % max(1, log_every) == 0 or epoch == 1 or epoch == epochs:
            extra = ""
            if "val_recall" in row:
                extra = "  val_recall=%.4f" % row["val_recall"]
            if "val_dice" in row:
                extra += "  val_dice=%.4f" % row["val_dice"]
            print(
                "%s epoch %3d/%d  loss=%.4f  val_acc=%.4f%s  best(%s)=%.4f@ep%d"
                % (LOG_PREFIX, epoch, epochs, avg_loss, acc, extra,
                   select_by, best_recall, best_epoch)
            )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "task": task,
            "in_dim": in_dim,
            "model": model_cfg,
            "sparse": sparse_cfg,
            "features": feat_cfg,
            "roi": cfg.get("roi", {}),
            "smooth": cfg.get("smooth", {}),
            "train": train_cfg,
            "seed": seed,
            "epoch": epochs,
            "history": history,
            "val_point_acc": history[-1].get("val_point_acc"),
            "val_recall": history[-1].get("val_recall"),
            "val_dice": history[-1].get("val_dice"),
            "commit": git_commit(),
            "config_hash": config_hash(args.config),
            "timestamp": utc_now(),
        },
        ckpt_dir / "last.pt",
    )

    print(
        "%s 训练完成：best 选择指标（%s）=%.4f（epoch %d）；权重目录 %s"
        % (LOG_PREFIX, select_by, best_recall, best_epoch, ckpt_dir)
    )
    print(
        "%s 下一步：python scripts/infer_fast.py --ckpt %s"
        % (LOG_PREFIX, ckpt_dir / "best.pt")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
