# -*- coding: utf-8 -*-
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent / "results/real"
off = json.load(open(R / "chain_official_per_case.json"))
cache = json.load(open(R / "chain_full_per_case.json"))
S = json.load(open(R / "chain_official.json"))
pids = sorted({r["pid"] for r in off})
mrf = {r["pid"]: r for r in off if r["scheme"] == "MRF(official)"}
e6 = {r["pid"]: r for r in off if r["scheme"] == "E6=MRF+cut"}

# 1) 逐例 MRF vs E6（官方口径）
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
x = np.arange(len(pids))
w = 0.38
ax[0].bar(x - w / 2, [mrf[p]["macro"] for p in pids], w, label="MRF (beta=0.8)", color="#4C78A8")
ax[0].bar(x + w / 2, [e6[p]["macro"] for p in pids], w, label="E6 = MRF + narrow-band cut", color="#F58518")
for i, p in enumerate(pids):
    d = e6[p]["macro"] - mrf[p]["macro"]
    ax[0].annotate(f"{d:+.3f}", (i, max(mrf[p]["macro"], e6[p]["macro"]) + 0.02),
                   ha="center", fontsize=6.5, color=("#2E7D32" if d > 0 else "#C62828"))
ax[0].set_xticks(x); ax[0].set_xticklabels([p.replace("_", "\n") for p in pids], fontsize=6, rotation=90)
ax[0].set_ylim(0.5, 0.95); ax[0].set_ylabel("Macro Dice (per case)")
ax[0].set_title("Frozen 24 cases: MRF vs E6 (same p33, same GT)", fontsize=10)
ax[0].legend(fontsize=8, loc="lower right"); ax[0].grid(axis="y", ls=":", alpha=.4)

labels = ["C pipeline", "D fused", "M1 E1 argmax", "M1 E4 gate", "M2 cut (on E4)",
          "M1 MRF", "M1+M2 E6"]
vals = [0.715401, 0.721776, 0.748186, 0.749372, 0.752890, 0.757756, S["E6=MRF+cut"]["macro"]]
cols = ["#BAB0AC", "#BAB0AC", "#9E9E9E", "#9E9E9E", "#F58518", "#4C78A8", "#E45756"]
y = np.arange(len(labels))
ax[1].barh(y, vals, color=cols, height=0.62)
for i, v in enumerate(vals):
    ax[1].text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=7.5)
ax[1].set_yticks(y); ax[1].set_yticklabels(labels, fontsize=8)
ax[1].set_xlim(0.68, 0.80); ax[1].invert_yaxis(); ax[1].grid(axis="x", ls=":", alpha=.4)
ax[1].set_title("Macro Dice: all schemes", fontsize=10)
plt.tight_layout(); plt.savefig(R / "fig_chain_official.png", dpi=170)

# 2) HD95 + 命中 对比
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].barh(y, [2.7184, 2.6482, 2.2458, 2.2331, 2.2530, 2.2140, S["E6=MRF+cut"]["hd95"]], color=cols, height=0.62)
for i, v in enumerate([2.7184, 2.6482, 2.2458, 2.2331, 2.2530, 2.2140, S["E6=MRF+cut"]["hd95"]]):
    ax[0].text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=7.5)
ax[0].set_yticks(y); ax[0].set_yticklabels(labels, fontsize=8); ax[0].invert_yaxis()
ax[0].set_xlim(1.9, 2.9); ax[0].set_xlabel("HD95 (mm, lower better)")
ax[0].set_title("HD95", fontsize=10); ax[0].grid(axis="x", ls=":", alpha=.4)

hits = [232, 233, 246, 246, 241, 251, 249]
ax[1].barh(y, hits, color=cols, height=0.62)
for i, v in enumerate(hits):
    ax[1].text(v + 1.5, i, f"{v}/311", va="center", fontsize=7.5)
ax[1].set_yticks(y); ax[1].set_yticklabels([""] * len(labels)); ax[1].invert_yaxis()
ax[1].set_xlim(200, 275); ax[1].set_xlabel("teeth hit with correct FDI number (IoU>=0.5)")
ax[1].set_title("Number-consistent hits", fontsize=10); ax[1].grid(axis="x", ls=":", alpha=.4)
plt.tight_layout(); plt.savefig(R / "fig_scheme_hd95_hits.png", dpi=170)

# 3) 串联阶梯（缓存口径 + 官方口径两列）
fig, ax = plt.subplots(figsize=(7.6, 4.2))
steps = [("E1\nargmax", 0.748186), ("E4\ngate", 0.749372), ("MRF\n(beta=0.8)", 0.752860),
         ("E6 = MRF\n+ cut", 0.759077), ("E7 = E6\n+ DP", 0.751322)]
v = [s[1] for s in steps]
b = ax.bar(range(len(steps)), v, color=["#9E9E9E", "#9E9E9E", "#4C78A8", "#E45756", "#BAB0AC"])
for i, s in enumerate(steps):
    ax.text(i, s[1] + 0.002, f"{s[1]:.4f}", ha="center", fontsize=9, weight="bold")
    if i:
        d = s[1] - steps[i - 1][1]
        ax.text(i - 0.5, min(v) - 0.008, f"{d:+.4f}", ha="center", fontsize=8,
                color=("#2E7D32" if d > 0 else "#C62828"))
ax.set_xticks(range(len(steps))); ax.set_xticklabels([s[0] for s in steps], fontsize=9)
ax.set_ylim(0.72, 0.785); ax.set_ylabel("Macro Dice (frozen 24)")
ax.set_title("Chain ladder (single p33 cache, one clock): which stage pays off", fontsize=11)
ax.grid(axis="y", ls=":", alpha=.4)
plt.tight_layout(); plt.savefig(R / "fig_chain_ladder.png", dpi=170)
print("figs ok")
