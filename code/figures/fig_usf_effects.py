"""Effects of pretraining and of size on open and urban floods in the UrbanSARFloods
test scenes, post-event intensity (two bands).

    python figures/fig_usf_effects.py      # on the PBS cluster or the Slurm cluster, after scripts/collect_results.py

Reads results/summary_clean.json (scripts/collect_results.py, "effects by scene"
of the two-band input). For each test scene and for the four pooled: the effect
of pretraining (MoCo network minus the priors control) and of size (size control
minus baseline U-Net) on the F1 of open and of urban floods, with each seed, and
their mean and sample standard deviation. Writes results/figures/fig_usf_effects.png,
174 mm wide with lettering of 8 pt or more, at 300 dpi. FIG_FONT sets the font
family, FIG_DPI the resolution (for a journal's artwork rules).
"""
import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MM = 1 / 25.4
SCENES = [("20210727_Weihui", "Weihui"), ("20231201_Jubba_1", "Jubba, first scene"),
          ("20231201_Jubba_2", "Jubba, second scene"), ("20230609_NovaKakhovka", "Nova Kakhovka")]
CLASSES = [("open flood", "Open flood", "#0072B2", -0.18), ("urban flood", "Urban flood", "#D55E00", 0.18)]
EFFECTS = [("pretraining (foundation_fullft)", "MoCo network minus priors control (F1)"),
           ("size", "Size control minus baseline (F1)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary_clean.json")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 8, "font.family": os.environ.get("FIG_FONT", "DejaVu Sans"),
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    usf = json.load(open(args.summary))["urbansarfloods"].get("urbansarfloods") or {}
    eff = usf.get("effects by scene")
    if not eff:
        raise SystemExit("summary_clean.json has no two-band effects by scene: run collect_results.py")
    rows = [("pooled", "All four scenes")] + SCENES
    n = len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, (26 + 9.0 * n) * MM), sharey=True)
    for ax, (key, xlabel), letter in zip(axes, EFFECTS, "ab"):
        ax.axvline(0, color="0.55", lw=0.6, zorder=1)
        ax.axhline(0.5, color="0.8", lw=0.5, zorder=0)              # the pooled scores above, each scene below
        for y, (s, _) in enumerate(rows):
            for c, _, colour, dy in CLASSES:
                e = eff[s][f"{key}, {c}"]
                vals = [v for v in e.get("values", []) if v is not None and math.isfinite(v)]
                ax.scatter(vals, [y + dy] * len(vals), s=10, facecolor="none", edgecolor=colour, lw=0.6,
                           alpha=0.8, zorder=2)
                ax.errorbar(e["mean"], y + dy, xerr=e["sd"] or 0, fmt="o", ms=4.5, mfc=colour, mec=colour,
                            ecolor=colour, elinewidth=0.9, capsize=2, zorder=3)
        ax.set_xlabel(xlabel)
        ax.text(-0.02, 1.01, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")
        ax.grid(axis="x", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([r[1] for r in rows])
    axes[0].set_ylim(n - 0.5, -0.6)
    handles = [Line2D([], [], marker="o", ms=4.5, mfc=colour, mec=colour, color=colour, lw=0.9, label=label)
               for _, label, colour, _ in CLASSES]
    handles += [Line2D([], [], ls="none", marker="o", ms=3.2, mfc="none", mec="0.4", label="One seed"),
                Line2D([], [], marker="o", ms=4.5, mfc="0.4", mec="0.4", color="0.4", lw=0.9,
                       label="Mean ± standard deviation over three seeds")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "fig_usf_effects.png")
    fig.savefig(path, dpi=int(os.environ.get("FIG_DPI", 300)))
    print("wrote", path)


if __name__ == "__main__":
    main()
