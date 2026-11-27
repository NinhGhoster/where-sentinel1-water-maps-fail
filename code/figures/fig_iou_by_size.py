"""IoU of each network against its number of parameters, on the three test sets.

    python figures/fig_iou_by_size.py      # on the PBS cluster or the Slurm cluster, after scripts/collect_results.py

Reads results/summary_clean.json (scripts/collect_results.py): for each test set
(the held-out events and the in-distribution split of Kuro Siwo, and DFC2020)
and each network trained on it, the IoU of each seed with its mean and sample
standard deviation, and the number of parameters. The ResNet-50 U-Nets share one
size, so they are drawn side by side around it, inside a shaded band; a dashed
line joins the baseline to the size control. Dark marks start from random
weights, orange ones from an encoder pretrained on Sentinel-1. Writes
fig_iou_by_size.png, 174 mm wide with lettering of 8 pt or more, at 300 dpi.
FIG_FONT, FIG_FONT_DIR and FIG_DPI as in figstyle.py.
"""
import argparse
import json
import math

from figstyle import DARK, MM, ORANGE, save, setup

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PANELS = [("cb_flood_events", "IoU, held-out events"), ("cb_flood_id", "IoU, in-distribution split"),
          ("cb_dfc", "IoU, DFC2020")]
# model, legend label, marker, pretrained, sideways shift in decades (the ResNet-50 U-Nets share one size)
NETWORKS = [("baseline_unet", "Random weights", "o", False, 0.0), ("scalematched_unet", None, "o", False, 0.0),
            ("control_scratch", None, "o", False, -0.22),
            ("foundation_fullft", "Pretrained: MoCo", "s", True, -0.11),
            ("foundation_lora", "Pretrained: MoCo with LoRA", "D", True, 0.0),
            ("foundation_softcon", "Pretrained: SoftCon", "^", True, 0.11),
            ("foundation_decur", "Pretrained: DeCUR", "v", True, 0.22)]
BAND = 0.29                         # half-width of the shaded band, in decades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary_clean.json")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    setup()
    nets = json.load(open(args.summary))["networks"]
    size = {m: nets["cb_flood_events"][m]["params_total"] / 1e6 for m, *_ in NETWORKS}
    group = size["control_scratch"]                  # where the ResNet-50 U-Nets are drawn
    ticks = [size["baseline_unet"], group, size["scalematched_unet"]]
    names = ["U-Net", "ResNet-50\nU-Net", "wide\nU-Net"]

    fig, axes = plt.subplots(1, 3, figsize=(174 * MM, 76 * MM))
    for ax, (data, ylabel), letter in zip(axes, PANELS, "abc"):
        ax.axvspan(group * 10 ** -BAND, group * 10 ** BAND, color="0.93", lw=0, zorder=0)
        means = {}
        for m, _, marker, pretrained, shift in NETWORKS:
            if m not in nets[data]:
                continue
            e = nets[data][m]["iou"]
            x = (group if m not in ("baseline_unet", "scalematched_unet") else size[m]) * 10 ** shift
            colour = ORANGE if pretrained else DARK
            vals = [v for v in e["values"] if v is not None and math.isfinite(v)]
            ax.scatter([x] * len(vals), vals, s=10, marker=marker, facecolor="none", edgecolor=colour, lw=0.6, zorder=3)
            ax.errorbar(x, e["mean"], yerr=e["sd"] or 0, fmt=marker, ms=4.5, mfc=colour, mec=colour, ecolor=colour,
                        elinewidth=0.9, capsize=2, zorder=4)
            means[m] = (x, e["mean"])
        ax.plot(*zip(means["baseline_unet"], means["scalematched_unet"]), ls="--", color="0.45", lw=0.7, zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(5, 300)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:.1f}\n{n}" if t < 99.5 else f"{t:.0f}\n{n}" for t, n in zip(ticks, names)])
        ax.minorticks_off()
        ax.set_xlabel("Parameters (millions)")
        ax.set_ylabel(ylabel)
        ax.text(-0.02, 1.01, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")
        ax.grid(axis="y", color="0.92", lw=0.5)
        ax.set_axisbelow(True)

    handles = [Line2D([], [], ls="none", marker=marker, ms=4.5, mfc=ORANGE if pretrained else DARK,
                      mec=ORANGE if pretrained else DARK, label=label)
               for _, label, marker, pretrained, _ in NETWORKS if label]
    handles += [Line2D([], [], ls="--", color="0.45", lw=0.7, label="Baseline to size control"),
                Line2D([], [], ls="none", marker="o", ms=3.2, mfc="none", mec="0.2", label="One seed"),
                Line2D([], [], marker="o", ms=4.5, mfc="0.2", mec="0.2", color="0.2", lw=0.9,
                       label="Mean ± standard deviation\nover three seeds")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.21, 1, 1), w_pad=1.2)
    save(fig, args.out, "fig_iou_by_size.png")


if __name__ == "__main__":
    main()
