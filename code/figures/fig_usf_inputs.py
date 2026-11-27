"""Pooled F1 of open and urban floods in the UrbanSARFloods test scenes, with the
post-event intensity alone (two bands) and with all eight images, for each network.

    python figures/fig_usf_inputs.py      # on the PBS cluster or the Slurm cluster, after scripts/collect_results.py

Reads results/summary_clean.json (scripts/collect_results.py: the pooled scores of
each run, two-band "urbansarfloods" and eight-band "urbansarfloods_all"). For each
network and input: the pooled F1 of each seed, and the mean and sample standard
deviation over the three seeds; open floods in panel a, urban floods in panel b.
Written on 2026-10-14, before any eight-band run had finished. Writes
results/figures/fig_usf_inputs.png, 174 mm wide with lettering of 8 pt or more, at
300 dpi. FIG_FONT sets the font family, FIG_DPI the resolution (for a journal's
artwork rules).
"""
import argparse
import json
import math
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MM = 1 / 25.4
NETWORKS = [("baseline_unet", "U-Net (baseline)"), ("scalematched_unet", "Wide U-Net (size control)"),
            ("control_scratch", "ResNet-50 U-Net, random weights\n(priors control)"),
            ("foundation_fullft", "ResNet-50 U-Net, MoCo"), ("foundation_lora", "ResNet-50 U-Net,\nMoCo with LoRA")]
INPUTS = [("urbansarfloods", "Post-event intensity (two bands)", "#CC79A7", -0.17),
          ("urbansarfloods_all", "All eight images", "#009E73", 0.17)]
CLASSES = [("open flood", "Pooled F1, open floods"), ("urban flood", "Pooled F1, urban floods")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary_clean.json")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 8, "font.family": os.environ.get("FIG_FONT", "DejaVu Sans"),
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    usf = json.load(open(args.summary))["urbansarfloods"]
    for data, *_ in INPUTS:
        if not usf.get(data, {}).get("runs"):
            raise SystemExit(f"summary_clean.json has no {data} runs: run collect_results.py after them")
    n = len(NETWORKS)
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, (26 + 10.0 * n) * MM), sharey=True)
    for ax, (cls, xlabel), letter in zip(axes, CLASSES, "ab"):
        for y, (m, _) in enumerate(NETWORKS):
            for data, _, colour, dy in INPUTS:
                vals = [r["scores"]["pooled"][cls]["f1"] for r in usf[data]["runs"] if r["model"] == m]
                vals = [v for v in vals if v is not None and math.isfinite(v)]
                if not vals:
                    continue
                ax.scatter(vals, [y + dy] * len(vals), s=10, facecolor="none", edgecolor=colour, lw=0.6, zorder=2)
                sd = st.stdev(vals) if len(vals) > 1 else 0
                ax.errorbar(st.mean(vals), y + dy, xerr=sd, fmt="o", ms=4.5, mfc=colour, mec=colour,
                            ecolor=colour, elinewidth=0.9, capsize=2, zorder=3)
        ax.set_xlabel(xlabel)
        ax.set_xlim(left=0)
        ax.text(-0.02, 1.01, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")
        ax.grid(axis="x", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([label for _, label in NETWORKS])
    axes[0].set_ylim(n - 0.5, -0.6)
    handles = [Line2D([], [], marker="o", ms=4.5, mfc=colour, mec=colour, color=colour, lw=0.9, label=label)
               for _, label, colour, _ in INPUTS]
    handles += [Line2D([], [], ls="none", marker="o", ms=3.2, mfc="none", mec="0.2", label="One seed"),
                Line2D([], [], marker="o", ms=4.5, mfc="0.2", mec="0.2", color="0.2", lw=0.9,
                       label="Mean ± standard deviation over three seeds")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "fig_usf_inputs.png")
    fig.savefig(path, dpi=int(os.environ.get("FIG_DPI", 300)))
    print("wrote", path)


if __name__ == "__main__":
    main()
