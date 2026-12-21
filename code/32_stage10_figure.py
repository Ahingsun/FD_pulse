"""Figure 2 of the R1 manuscript: temporal-validation accuracy and balanced accuracy (95% bootstrap CIs) of all
stage-10 models and of the initial Random Forest Model 5, for three and six patterns.

Numbers come from summary/stage10_table.csv (written by 30_stage10_summary.py). Model 5 values are those reported
for the initial analysis (accuracy 0.355, 95% CI 0.194-0.516; balanced accuracy 0.395, no CI reported).

Usage: python 32_stage10_figure.py <reanalysis folder> <output folder>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE, OUT = sys.argv[1], sys.argv[2]
t = pd.read_csv(os.path.join(BASE, "summary", "stage10_table.csv"))
LABEL = {("a", "P"): "Parsimonious, all candidates", ("a", "PX"): "Parsimonious, without pattern questionnaires",
         ("b", "P"): "XGBoost, all features", ("b", "PX"): "XGBoost, without pattern questionnaires",
         ("b", "B"): "XGBoost, bio-signals only", ("b", "O"): "XGBoost, non-pattern questionnaires only"}
ORDER = [("a", "P"), ("a", "PX"), ("b", "P"), ("b", "PX"), ("b", "B"), ("b", "O")]
BASELINE = {"3m": 14 / 31, "6": 14 / 40}
CHANCE = {"3m": 1 / 3, "6": 1 / 6}
BLUE, ORANGE = "#0072B2", "#D55E00"

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                     "ytick.major.width": 0.8})
fig, axes = plt.subplots(2, 2, figsize=(7.09, 4.6), sharex=True, gridspec_kw={"height_ratios": [7, 6]})
panels = [("3m", "acc", "A"), ("3m", "ba", "B"), ("6", "acc", "C"), ("6", "ba", "D")]
for ax, (target, metric, tag) in zip(axes.flat, panels):
    rows = [t[(t.target == target) & (t.analysis == a) & (t.set == s)].iloc[0] for a, s in ORDER]
    labels = [LABEL[k] for k in ORDER]
    est = [r[metric] for r in rows]
    lo = [float(r[f"{metric}_ci"].strip("()").split(",")[0]) for r in rows]
    hi = [float(r[f"{metric}_ci"].strip("()").split(",")[1]) for r in rows]
    if target == "3m":
        labels.append("Initial Random Forest Model 5")
        est.append(0.355 if metric == "acc" else 0.395)
        lo.append(0.194 if metric == "acc" else None)
        hi.append(0.516 if metric == "acc" else None)
    y = list(range(len(labels)))[::-1]
    for yi, e, l, h in zip(y, est, lo, hi):
        if l is not None:
            ax.plot([l, h], [yi, yi], color=BLUE, lw=1.2)
        ax.plot(e, yi, "o", color=BLUE, ms=4.5, mfc=BLUE if l is not None else "white", mew=1.2)
    ref = BASELINE[target] if metric == "acc" else CHANCE[target]
    ax.axvline(ref, color=ORANGE, ls="--", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels if metric == "acc" else [])
    ax.set_xlim(0, 0.7)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.spines[["top", "right"]].set_visible(False)
    name = "Accuracy" if metric == "acc" else "Balanced accuracy"
    ax.set_title(f"{tag}  {name}, {'three patterns' if target == '3m' else 'six patterns'}",
                 loc="left", fontsize=8, fontweight="bold")
    ax.text(ref + 0.01, len(labels) - 0.55, "Majority-class baseline" if metric == "acc" else "Chance",
            color=ORANGE, fontsize=7, va="top")
for ax in axes[1]:
    ax.set_xlabel("Temporal-validation estimate (95% CI)")
fig.tight_layout(w_pad=1.0, h_pad=1.2)
os.makedirs(OUT, exist_ok=True)
for ext, kw in (("tif", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}), ("png", {"dpi": 300})):
    fig.savefig(os.path.join(OUT, f"Figure_2_R1.{ext}"), **kw)
print("saved")
