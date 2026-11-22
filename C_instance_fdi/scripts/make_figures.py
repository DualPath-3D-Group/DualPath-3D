# -*- coding: utf-8 -*-
"""补图：阶段二的全部报告用图（matplotlib，无交互）。

配色约定（全篇一致）
--------------------
* 牙位颜色 = **色相分左右半弓 + 明度分牙位序号**：一侧蓝色（#2a78d6）、另一侧
  橙色（#eb6834），第 1 位最浅、第 8 位最深。一张图里只出现两个色相（同颌只
  有左右两侧），这对色相是 CVD 安全的最强配对；序号靠明度和直接标注的 FDI
  数字表达，不靠单一颜色。
* 数据墨色：主 #0b0b0b / 次 #52514e / 轴 #898781 / 网格 #e1e0d9 / 底 #fcfcfb。

生成
----
    python scripts/make_figures.py
    python scripts/make_figures.py --figs fig01 fig03
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402

from dp3d_c import io, pipeline, regiongrow  # noqa: E402

FIG_DIR = os.path.join(io.OUT_DIR, "figures")
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BLUE = "#2a78d6"
ORANGE = "#eb6834"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


# ------------------------------------------------------------------ 配色 ----
def _mix(c, other, t):
    a, b = np.array(mcolors.to_rgb(c)), np.array(mcolors.to_rgb(other))
    return tuple(a * (1 - t) + b * t)


def fdi_color(fdi):
    """FDI -> 颜色：色相 = 左右半弓，明度 = 牙位序号 1..8（浅->深）。"""
    if not fdi:
        return (0.86, 0.86, 0.84)
    q, p = fdi // 10, fdi % 10
    base = BLUE if q in (1, 3) else ORANGE
    t = (min(max(p, 1), 8) - 1) / 7.0
    if t <= 0.43:
        return _mix(base, "#ffffff", 0.55 * (1 - t / 0.43))
    return _mix(base, "#0b0b0b", 0.45 * ((t - 0.43) / 0.57))


def face_majority(faces, lab):
    """每个三角面片的代表标签（三点取多数，平票取第一点）。

    按「面」上色而不是按「点」上色，边界才不会出现锯齿状的混合色带——文档
    要的「每颗牙整块同色、边界干净」在渲染上就是这个意思。
    """
    l = lab[faces]
    a, b, c = l[:, 0], l[:, 1], l[:, 2]
    return np.where(a == b, a, np.where(a == c, a, np.where(b == c, b, a)))


_FDI_LUT = None


def fdi_cmap():
    """FDI 码（0–99）-> 颜色的查找表，供 tripcolor 按面着色。"""
    global _FDI_LUT
    if _FDI_LUT is None:
        cols = [fdi_color(i) for i in range(100)]
        _FDI_LUT = mcolors.ListedColormap(cols)
    return _FDI_LUT


def _paint_arch(ax, v, faces, lab, title=None, show_label=True, fs=6.5):
    maj = face_majority(faces, lab).astype(float)
    ax.tripcolor(v[:, 0], v[:, 1], faces, maj, cmap=fdi_cmap(),
                 vmin=-0.5, vmax=99.5, shading="flat",
                 edgecolors="none", antialiased=False)
    if show_label:
        for f in sorted({int(x) for x in np.unique(lab) if x}):
            sel = lab == f
            cx, cy = v[sel, 0].mean(), v[sel, 1].mean()
            ax.text(cx, cy, str(f), fontsize=fs, ha="center", va="center",
                    color="#0b0b0b", fontweight="bold")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, color=INK, pad=4)


# ------------------------------------------------------------------ 图 1 ----
def fig01(cases, path):
    fig, axes = plt.subplots(2, len(cases), figsize=(4.2 * len(cases), 7.4))
    for j, pid in enumerate(cases):
        r = pipeline.segment_case(pid)
        _paint_arch(axes[0, j], r["v"], r["faces"], r["lab"], title="GT  " + pid)
        _paint_arch(axes[1, j], r["v"], r["faces"], r["pred_lab"],
                    title="Pred  " + pid)
    fig.suptitle("图1  GT 与阶段二预测的 FDI 着色对比（每颗牙一整块同色，数字为 FDI）",
                 fontsize=11, color=INK, y=0.99)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------ 图 2 ----
def fig02(cases, path):
    """牙弓展开图：横轴 = 弧长 u，纵轴 = 牙位序号，GT 空心 / 预测实心。"""
    fig, axes = plt.subplots(1, len(cases), figsize=(4.0 * len(cases), 3.4))
    if len(cases) == 1:
        axes = [axes]
    for ax, pid in zip(axes, cases):
        r = pipeline.segment_case(pid)
        u = np.abs(r["s"])
        for lab, style in ((r["lab"], "o"), (r["pred_lab"], "s")):
            for f in sorted({int(x) for x in np.unique(lab) if x}):
                sel = lab == f
                ax.scatter([np.median(u[sel])], [f % 10], marker=style, s=46,
                           facecolors=fdi_color(f) if style == "s" else "none",
                           edgecolors=(INK if style == "o" else "none"),
                           linewidths=1.2, zorder=3)
        ax.set_yticks(range(1, 9))
        ax.set_xlabel("弧长 |s| (mm)")
        ax.set_title(pid, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("牙位序号")
    handles = [plt.Line2D([], [], marker="o", ls="", mfc="none", mec=INK,
                          label="GT"),
               plt.Line2D([], [], marker="s", ls="", mfc=BLUE, mec="none",
                          label="Pred")]
    fig.legend(handles=handles, loc="upper right", ncol=2)
    fig.suptitle("图2  牙弓展开：质心沿弧长的次序即牙位次序", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 图 3 ----
def fig03(split, path):
    """逐牙位结果构成：编号正确 / 匹配但错号 / 未匹配（分块失败）。

    口径与 ``scripts/fdi_accuracy.py`` 一致：对每颗 GT 牙取最大 IoU 的预测实例，
    IoU>=0.5 才算匹配，再看 FDI 是否相同。堆叠柱让「切」与「编号」两类错误
    在同一个牙位上直接可比。
    """
    import fdi_accuracy

    rows = []
    for pid in io.splits()[split]:
        rows.extend(fdi_accuracy.case_rows(pipeline.segment_case(pid)))
    n = np.zeros(9, int)
    ok = np.zeros(9, int)
    wrong = np.zeros(9, int)
    miss = np.zeros(9, int)
    for x in rows:
        p = x["gt_fdi"] % 10
        n[p] += 1
        if not x["matched"]:
            miss[p] += 1
        elif x["ok"]:
            ok[p] += 1
        else:
            wrong[p] += 1

    x = np.arange(1, 9)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.bar(x, ok[1:], width=0.62, color=BLUE, edgecolor=SURFACE, linewidth=2,
           label="编号正确")
    ax.bar(x, wrong[1:], width=0.62, bottom=ok[1:], color=ORANGE,
           edgecolor=SURFACE, linewidth=2, label="切对但编号错")
    ax.bar(x, miss[1:], width=0.62, bottom=ok[1:] + wrong[1:], color=MUTED,
           edgecolor=SURFACE, linewidth=2, label="未匹配（分块失败）")
    for i in range(1, 9):
        tot = int(n[i])
        if tot == 0:
            continue
        ax.text(i, tot + 0.6, "n=%d" % tot, ha="center", va="bottom",
                fontsize=8, color=INK2)
        for val, base in ((ok[i], 0), (wrong[i], ok[i]), (miss[i], ok[i] + wrong[i])):
            if val >= 6:
                ax.text(i, base + val / 2.0, str(int(val)), ha="center",
                        va="center", fontsize=8,
                        color="#ffffff" if val != miss[i] else INK)
    acc = ok.sum() / max(1, ok.sum() + wrong.sum())
    ax.set_xticks(x)
    ax.set_xticklabels(["%d" % i for i in x])
    ax.set_ylim(0, max(n[1:].max() * 1.22, 1))
    ax.set_xlabel("牙位序号（1=中切牙 … 8=第三磨牙）")
    ax.set_ylabel("GT 牙数")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.set_title("图3  逐牙位结果构成（%s，n=%d 颗 GT 牙；切对前提下编号正确率 %.1f%%）"
                 % (split, int(n.sum()), 100.0 * acc))
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------ 图 4 ----
def fig04(path):
    """消融：从 ablation csv 直接画（没有就先算 val）。"""
    csv_path = os.path.join(io.OUT_DIR, "ablation_val.csv")
    if not os.path.exists(csv_path):
        import ablation  # 同目录脚本，直接调用，避免再开子进程

        rows = []
        for tag, method, opts in ablation.CONFIGS:
            m = ablation.eval_one("val", method, opts)
            rows.append(dict(config=tag, method=method, split="val", **m))
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    labels = [r["config"] for r in rows]
    vals = [float(r["recall"]) for r in rows]
    order = np.argsort(vals)
    labels = [labels[i] for i in order]
    vals = [vals[i] for i in order]
    fig, ax = plt.subplots(figsize=(6.6, 0.30 * len(rows) + 1.4))
    y = np.arange(len(rows))
    colors = [ORANGE if l.startswith("region") else BLUE for l in labels]
    ax.barh(y, vals, height=0.62, color=colors, edgecolor=SURFACE, linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + 0.006, i, "%.3f" % v, va="center", fontsize=8, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("牙齿检出 recall（val）")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("图4  消融：每一行只改一个开关（蓝=主流程，橙=区域生长基线）")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------ 图 5 ----
def fig05(path):
    """逐例对比：主流程 vs 传统区域生长（哑铃图）。"""
    main = json.load(open(os.path.join(io.OUT_DIR, "metrics_frozen_test.json"),
                          encoding="utf-8"))
    base_path = os.path.join(io.OUT_DIR, "baseline", "metrics_frozen_test.json")
    base = json.load(open(base_path, encoding="utf-8"))
    per_m = {r["pid"]: r["recall"] for r in main["per_case"]}
    per_b = {r["pid"]: r["recall"] for r in base["per_case"]}
    pids = sorted(per_m, key=lambda p: per_m[p])
    fig, ax = plt.subplots(figsize=(7.2, 0.24 * len(pids) + 1.3))
    y = np.arange(len(pids))
    for i, p in enumerate(pids):
        a, b = per_b[p], per_m[p]
        ax.plot([a, b], [i, i], color=GRID, lw=2.2, zorder=1)
        ax.scatter([a], [i], s=34, color=ORANGE, zorder=2, linewidths=0)
        ax.scatter([b], [i], s=34, color=BLUE, zorder=2, linewidths=0)
    ax.set_yticks(y)
    ax.set_yticklabels(pids, fontsize=7)
    ax.set_xlim(-0.02, 1.04)
    ax.set_xlabel("牙齿检出 recall（frozen_test）")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="区域生长"),
               plt.Line2D([], [], marker="o", ls="", color=BLUE, label="主流程")]
    ax.legend(handles=handles, loc="lower right", ncol=2)
    ax.set_title("图5  逐例对比：几何 Voronoi 主流程 vs 传统区域生长")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------ 图 6 ----
def fig06(pid, path):
    """方法示意：GDT / 种子与边界 / 最终 FDI。"""
    r = pipeline.segment_case(pid)
    v, faces, mask, D = r["v"], r["faces"], r["mask"], r["D"]
    Dv = np.where(np.isfinite(D), D, 0.0)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.4))
    ax = axes[0]
    tp = ax.tripcolor(v[:, 0], v[:, 1], faces, Dv, cmap="Blues",
                      shading="gouraud", edgecolors="none")
    plt.colorbar(tp, ax=ax, shrink=0.72, label="牙龈缘测地距离 D (mm)")
    ax.set_title("(a) GDT：牙冠中心高、牙缝低")
    ax = axes[1]
    _paint_arch(ax, v, faces, r["pred_lab"], show_label=False)
    sd = np.array([x[2] for x in r["seed_pos"]])
    ax.scatter(v[sd, 0], v[sd, 1], s=52, marker="x", color=INK,
               linewidths=1.6, zorder=5)
    ax.set_title("(b) 每颗牙一个种子（×）+ 测地 Voronoi")
    ax = axes[2]
    _paint_arch(ax, v, faces, r["pred_lab"],
                title="(c) 排序 + FDI + 补第三磨牙")
    for ax in axes[:2]:
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("图6  方法链路（%s）：mask -> GDT -> 种子 -> Voronoi -> 编号" % pid,
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------ 图 7 ----
def fig07(path):
    """失败类型示意：number_miss / split_miss / margin_miss。"""
    cands = []
    for pid in io.splits()["frozen_test"]:
        r = pipeline.segment_case(pid)
        g, pl, pi = r["ginst"], r["pred_lab"], r["pred_inst"]
        for c in sorted({int(x) for x in np.unique(g)} - {0}):
            m = g == c
            if m.sum() < 20:
                continue
            f = int(np.bincount(r["lab"][m]).argmax())
            bf, ba, aid = 0.0, 0.0, 0
            for p in sorted({int(x) for x in np.unique(pi[m])} - {0}):
                inter = np.logical_and(m, pi == p).sum()
                uni = np.logical_or(m, pi == p).sum()
                vv = inter / uni if uni else 0
                if int(np.bincount(pl[pi == p]).argmax()) == f:
                    bf = max(bf, vv)
                if vv > ba:
                    ba, aid = vv, p
            if bf >= 0.5:
                continue
            kind = ("number_miss" if ba >= 0.5 else
                    "margin_miss" if ba >= 0.45 else "split_miss")
            pf = int(np.bincount(pl[pi == aid]).argmax()) if aid else 0
            cands.append((kind, -ba, pid, f, pf, ba, c))
    want = ["number_miss", "split_miss", "margin_miss"]
    picked = []
    for k in want:
        opts = [c for c in cands if c[0] == k]
        if opts:
            picked.append(sorted(opts, key=lambda t: t[1])[0])
    if not picked:
        return
    fig, axes = plt.subplots(1, len(picked), figsize=(4.2 * len(picked), 4.2))
    if len(picked) == 1:
        axes = [axes]
    for ax, (kind, _nb, pid, f, pf, ba, gt_inst) in zip(axes, picked):
        r = pipeline.segment_case(pid)
        v = r["v"]
        ax.scatter(v[:, 0], v[:, 1], c="#e6e5df", s=4, linewidths=0)
        sel = r["ginst"] == gt_inst
        ax.scatter(v[sel, 0], v[sel, 1], c=BLUE, s=7, linewidths=0,
                   label="GT %d" % f)
        pm = r["pred_lab"] == pf
        if pm.any():
            ax.scatter(v[pm, 0], v[pm, 1], c=ORANGE, s=7, linewidths=0,
                       alpha=0.75, label="Pred %d" % pf)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.legend(loc="lower right", fontsize=7)
        nm = {"number_miss": "编号错（IoU %.2f，FDI %d→%d）" % (ba, f, pf),
              "split_miss": "切分错（最好 IoU %.2f）" % ba,
              "margin_miss": "边界差一点（IoU %.2f）" % ba}[kind]
        ax.set_title("%s\n%s" % (pid, nm), fontsize=8.5)
    fig.suptitle("图7  三类失败的典型样本", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 图 8 ----
def _auc(x, y):
    """Mann-Whitney 形式的 AUC（不依赖 sklearn）。"""
    x = np.asarray(x, float)
    y = np.asarray(y, int)
    pos, neg = x[y == 1], x[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = 0.0
    for p in pos:
        s += float((neg < p).sum()) + 0.5 * float((neg == p).sum())
    return s / (len(pos) * len(neg))


def _presence_points():
    """逐牙位收集 (sb, 该位是否有牙, 牙位号, 病例, split)。"""
    from dp3d_c import arch

    pts = []
    for split in ("val", "frozen_test"):
        for pid in io.splits()[split]:
            if not io.have_mask(pid):
                continue
            r = pipeline.segment_case(pid)
            gt = set()
            for c in sorted({int(x) for x in np.unique(r["ginst"])} - {0}):
                m = r["ginst"] == c
                if m.sum() >= 20:
                    gt.add(int(np.bincount(r["lab"][m]).argmax()))
            _B, C = arch.jaw_priors(r["jaw"])
            for sg in (1.0, -1.0):
                q = ((1 if sg > 0 else 2) if r["jaw"] == "upper"
                     else (3 if sg > 0 else 4))
                d = r["sides"][sg]["d"]
                a, smax = r["a"], r["smax"][sg]
                for p in range(1, 9):
                    sb = float(smax - (a * C[p - 1] + d))
                    pts.append(dict(sb=sb, y=int(q * 10 + p in gt), p=p,
                                    fdi=q * 10 + p, pid=pid, split=split))
    return pts


def fig08(path):
    """第三磨牙判据：(a) sb 作为通用存在性判据；(b) 只有 3 颗 GT 第三磨牙。"""
    pts = _presence_points()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))

    ax = axes[0]
    rng = np.random.default_rng(0)
    xs = np.array([q["sb"] for q in pts])
    ys = np.array([q["y"] for q in pts])
    jit = (rng.random(len(xs)) - 0.5) * 0.30
    for val, col, name in ((0, MUTED, "该位无牙"), (1, BLUE, "该位有牙")):
        sel = ys == val
        ax.scatter(xs[sel], val + jit[sel], s=16, color=col, linewidths=0,
                   alpha=0.65, label="%s（%d）" % (name, int(sel.sum())))
    ax.axvline(1.0, color=ORANGE, lw=1.6, ls="--")
    txt = []
    for split in ("val", "frozen_test"):
        sub = [q for q in pts if q["split"] == split]
        txt.append("%s AUC %.3f" % (
            {"val": "val", "frozen_test": "frozen"}[split],
            _auc([q["sb"] for q in sub], [q["y"] for q in sub])))
    ax.text(0.02, 0.97, "\n".join(txt), transform=ax.transAxes, va="top",
            fontsize=8, color=INK2,
            bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=GRID, lw=0.8))
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["无牙", "有牙"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("sb = 牙弓延伸量 − 该位模板质心 (mm)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=7.5)
    ax.set_title("(a) 全部 8 个牙位：sb 判据")

    ax = axes[1]
    p8 = [q for q in pts if q["p"] == 8]
    x8 = np.array([q["sb"] for q in p8])
    y8 = np.array([q["y"] for q in p8])
    j8 = (rng.random(len(x8)) - 0.5) * 0.26
    for val, col, name in ((0, MUTED, "该位无牙"), (1, BLUE, "该位有牙")):
        sel = y8 == val
        ax.scatter(x8[sel], val + j8[sel], s=22, color=col, linewidths=0,
                   alpha=0.75)
    ax.axvline(1.0, color=ORANGE, lw=1.6, ls="--")
    offs = [(0, 14), (26, 34), (-26, 34)]
    for i, q in enumerate(sorted([q for q in p8 if q["y"]],
                                 key=lambda z: z["sb"])):
        ax.annotate("%s\nFDI %d (sb %.2f)" % (q["pid"], q["fdi"], q["sb"]),
                    (q["sb"], 1.0), xytext=offs[i % len(offs)],
                    textcoords="offset points", ha="center", fontsize=6.5,
                    color=INK2,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6,
                                    shrinkA=2, shrinkB=3))
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["无牙", "有牙"])
    ax.set_ylim(-0.6, 1.7)
    ax.set_xlabel("sb = 牙弓延伸量 − 第 8 位模板质心 (mm)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("(b) 只看第 8 位：%d 侧里仅 %d 颗有牙" % (len(p8), int(y8.sum())))

    fig.suptitle("图8  sb 判据：全体牙位可用，第三磨牙样本太少（结论见报告 §4.3.1）",
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


FIGS = ["fig01", "fig02", "fig03", "fig04", "fig05", "fig06", "fig07", "fig08"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", nargs="*", default=None)
    ap.add_argument("--cases", nargs="*",
                    default=["01328DDN_lower", "013NXHPV_upper", "014JV25R_upper"])
    a = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    want = a.figs or FIGS
    todo = {
        "fig01": lambda p: fig01(a.cases, p),
        "fig02": lambda p: fig02(a.cases, p),
        "fig03": lambda p: fig03("frozen_test", p),
        "fig04": fig04,
        "fig05": fig05,
        "fig06": lambda p: fig06(a.cases[0], p),
        "fig07": fig07,
        "fig08": fig08,
    }
    for name in want:
        path = os.path.join(FIG_DIR, name + ".png")
        todo[name](path)
        print("saved", path)
