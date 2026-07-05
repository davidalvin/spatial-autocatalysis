#!/usr/bin/env python3
"""Quantitative figure for the paper: (A) compression-ratio trajectories for all
10 runs, (B) final state-group composition per run. Semantic colors match the
simulator's state-group palette."""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "paper", "figures")

RUNS = [
    ("e01-baseline", "baseline"),
    ("e02-mut-1e-6", "mut 1e-6"),
    ("e03-mut-1e-5", "mut 1e-5"),
    ("e04-mut-1e-4", "mut 1e-4"),
    ("e05-mut-1e-3", "mut 1e-3"),
    ("e06-exc-1e-5", "exc 1e-5"),
    ("e07-exc-1e-4", "exc 1e-4"),
    ("e08-exc-1e-3", "exc 1e-3"),
    ("e09-mix-lo", "mix-lo"),
    ("e10-mix-hi", "mix-hi"),
]

# family color + intensity-by-rate. baseline neutral; mut=purple, exc=amber, mix=teal
LINE_COLORS = {
    "e01-baseline": "#7a7f8c",
    "e02-mut-1e-6": "#d9b3ff", "e03-mut-1e-5": "#b072ff",
    "e04-mut-1e-4": "#8a3ffb", "e05-mut-1e-3": "#5f1fb0",
    "e06-exc-1e-5": "#ffd27a", "e07-exc-1e-4": "#f5a524", "e08-exc-1e-3": "#c26a00",
    "e09-mix-lo": "#4fd0c0", "e10-mix-hi": "#0e9e8e",
}

summary = {}
with open(os.path.join(ROOT, "experiments", "summary.csv")) as f:
    for r in csv.DictReader(f):
        summary[r["name"]] = r


def load_curve(name):
    d = summary[name]["run_dir"]
    ticks, ratio = [], []
    with open(os.path.join(ROOT, d, "metrics.csv")) as f:
        for row in csv.DictReader(f):
            ticks.append(int(row["tick"]))
            ratio.append(float(row["brotli_ratio"]))
    return np.array(ticks), np.array(ratio)


plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": "#c8ccd6", "axes.linewidth": 0.8,
    "xtick.color": "#4a4f5c", "ytick.color": "#4a4f5c",
    "axes.labelcolor": "#23262e", "text.color": "#23262e",
})

fig, (axA, axB) = plt.subplots(
    1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1.35, 1]})

# ---- Panel A: compression ratio over time --------------------------------
for name, lab in RUNS:
    t, r = load_curve(name)
    lw = 2.4 if name in ("e02-mut-1e-6", "e09-mix-lo") else 1.5
    axA.plot(t / 1000, r, color=LINE_COLORS[name], lw=lw,
             label=lab, zorder=3 if lw > 2 else 2)
axA.set_xlabel("tick (thousands)")
axA.set_ylabel("brotli ratio\n(high = incompressible noise;  low = ordered / empty)")
axA.set_title("A   One noise ceiling, one ordered floor, one slow erosion",
              loc="left", fontweight="bold", fontsize=12.5)
axA.grid(True, color="#eceef2", lw=0.8)
axA.set_axisbelow(True)
for s in ("top", "right"):
    axA.spines[s].set_visible(False)
axA.legend(ncol=2, fontsize=8.5, frameon=False, loc="lower right",
           handlelength=1.4, columnspacing=1.0, labelspacing=0.3)
axA.margins(x=0.01)

# ---- Panel B: final composition (stacked horizontal bars) ----------------
GROUPS = [
    ("ground", "#3a3f4b", ["final_ground"]),
    ("construction", "#3fb56b", ["final_construction"]),
    ("transmission", "#3b6ef2", ["final_ordinary", "final_ordinary_excited"]),
    ("special", "#c04fd0", ["final_special", "final_special_excited"]),
    ("confluent", "#37c9d6", ["final_confluent", "final_confluent_excited"]),
]
labels = [lab for _, lab in RUNS]
y = np.arange(len(RUNS))[::-1]
left = np.zeros(len(RUNS))
for gname, gcol, cols in GROUPS:
    vals = np.array([sum(float(summary[n][c]) for c in cols) for n, _ in RUNS])
    axB.barh(y, vals, left=left, color=gcol, label=gname, height=0.72,
             edgecolor="white", linewidth=1.2)
    left += vals
axB.set_yticks(y)
axB.set_yticklabels(labels, fontsize=9)
axB.set_xlim(0, 1)
axB.set_xlabel("fraction of cells (final grid)")
axB.set_title("B   Final composition (2M ticks)", loc="left",
              fontweight="bold", fontsize=12.5)
for s in ("top", "right", "left"):
    axB.spines[s].set_visible(False)
axB.tick_params(length=0)
axB.legend(ncol=5, fontsize=8.5, frameon=False, loc="upper center",
           bbox_to_anchor=(0.5, -0.13), handlelength=1.2, columnspacing=1.0)

fig.tight_layout(w_pad=2.5)
out = os.path.join(FIG, "fig_metrics.png")
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print("wrote", out)

