"""The design of the comparison: the seven networks, the two effects, and the
tests each network enters.

    python figures/fig_design.py      # on the PBS cluster or the Slurm cluster, after scripts/collect_results.py

Reads results/summary_clean.json (scripts/collect_results.py) for the number of
parameters of each network and for which networks were trained on which test,
so the diagram cannot drift from the runs. Panel a sets the baseline beside the
size control (the effect of size) and the priors control beside the four
pretrained networks (the effect of pretraining); panel b marks the tests each
network enters. Writes fig_design.png, 174 mm wide with lettering of 8 pt or
more, at 300 dpi. FIG_FONT, FIG_FONT_DIR and FIG_DPI as in figstyle.py.
"""
import argparse
import json

from figstyle import BLUE, DARK, MM, ORANGE, save, setup

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

FILL = "#fde3cf"                    # a light tint of ORANGE: encoder pretrained on Sentinel-1
FILL_IN = "#dbe9f6"                 # a light tint of BLUE: encoder pretrained on ImageNet (added 2026-12-15)
PRETRAINED = [("foundation_fullft", "MoCo"), ("foundation_lora", "MoCo with LoRA"),
              ("foundation_softcon", "SoftCon"), ("foundation_decur", "DeCUR"),
              ("foundation_imagenet", "ImageNet (natural images)")]
COLUMNS = [("baseline_unet", "Baseline"), ("scalematched_unet", "Size\ncontrol"),
           ("control_scratch", "Priors\ncontrol"), ("foundation_fullft", "MoCo"),
           ("foundation_lora", "MoCo with\nLoRA"), ("foundation_softcon", "SoftCon"), ("foundation_decur", "DeCUR"),
           ("foundation_imagenet", "ImageNet")]
TESTS = [("cb_flood_events", "Kuro Siwo, held-out events"), ("cb_flood_id", "Kuro Siwo, in-distribution split"),
         ("cb_dfc", "DFC2020"), ("urbansarfloods", "UrbanSARFloods, two inputs")]
PITCH = 3.6                         # mm between lines of 8 pt text


def millions(n):
    return f"{n / 1e6:.1f}" if n < 99.5e6 else f"{n / 1e6:.0f}"


def box(ax, x0, y0, w, h, lines, pretrained=False, bold=True):
    """pretrained: False, True (on Sentinel-1) or "imagenet"."""
    face, edge = {False: ("white", DARK), True: (FILL, ORANGE), "imagenet": (FILL_IN, BLUE)}[pretrained]
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=face, edgecolor=edge, lw=0.8))
    for j, text in enumerate(lines):
        ax.text(x0 + w / 2, y0 + h / 2 + ((len(lines) - 1) / 2 - j) * PITCH, text, ha="center", va="center",
                fontweight="bold" if bold and j == 0 else "normal")


def effect(ax, x0, x1, y, title, detail):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=DARK, shrinkA=0, shrinkB=0, mutation_scale=9))
    ax.text((x0 + x1) / 2, y + 1.3, title, ha="center", va="bottom", fontweight="bold")
    ax.text((x0 + x1) / 2, y - 1.5, detail, ha="center", va="top", linespacing=1.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary_clean.json")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    setup()
    S = json.load(open(args.summary))
    net = S["networks"]["cb_flood_events"]
    total = {m: net[m]["params_total"] for m in net}
    if len({total[m] for m in ("control_scratch", "foundation_fullft", "foundation_softcon", "foundation_decur",
                               "foundation_imagenet")}) != 1:
        raise SystemExit("the ResNet-50 U-Nets no longer share one size: redraw the group's caption")
    trained = {data: set(S["networks"][data]) for data in ("cb_flood_events", "cb_flood_id", "cb_dfc")}
    usf = S["urbansarfloods"]
    both = [{r["model"] for r in usf[d]["runs"]} for d in ("urbansarfloods", "urbansarfloods_all")]
    if both[0] != both[1]:
        raise SystemExit(f"the two UrbanSARFloods inputs were not run with the same networks: {both}")
    trained["urbansarfloods"] = both[0]

    height, below = 106.0, 6.0                                   # below: room for the two rows of the legend
    fig = plt.figure(figsize=(174 * MM, (height + below) * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 174)
    ax.set_ylim(-below, height)
    ax.axis("off")

    # panel a: the networks and the two effects
    xl, wl, xr, wr = 4.0, 56.0, 104.0, 66.0                      # left and right columns of boxes
    box(ax, xl, 86.0, wl, 13.5, ["Baseline", "U-Net", f"{millions(total['baseline_unet'])} million parameters"])
    box(ax, xr, 86.0, wr, 13.5, ["Size control", "U-Net, five times as wide",
                                 f"{millions(total['scalematched_unet'])} million parameters"])
    effect(ax, xl + wl, xr, 92.75, "Effect of size", "size control\nminus baseline")
    y0, bh, gap = 42.0, 6.0, 1.2
    top = y0 + len(PRETRAINED) * bh + (len(PRETRAINED) - 1) * gap
    mid = (y0 + top) / 2
    box(ax, xl, mid - 6.75, wl, 13.5, ["Priors control", "ResNet-50 U-Net",
                                       f"{millions(total['control_scratch'])} million parameters"])
    for j, (m, label) in enumerate(PRETRAINED):
        if net[m]["params_trainable"] != net[m]["params_total"]:
            label += f" ({millions(net[m]['params_trainable'])} million trained)"
        box(ax, xr, top - (j + 1) * bh - j * gap, wr, bh, [label],
            pretrained="imagenet" if m == "foundation_imagenet" else True, bold=False)
    ax.text(xr + wr / 2, top + 1.6 + PITCH, f"ResNet-50 U-Net, {millions(total['foundation_fullft'])} million parameters,",
            ha="center", va="center")
    ax.text(xr + wr / 2, top + 1.6, "encoder pretrained by", ha="center", va="center")
    xb = xr - 2.5                                                # a bracket gathers the five pretrained networks
    ax.plot([xb + 1.2, xb, xb, xb + 1.2], [top, top, y0, y0], color=DARK, lw=0.8, solid_capstyle="butt")
    effect(ax, xl + wl, xb, mid, "Effect of pretraining", "pretrained network\nminus priors control")
    ax.text(1.0, 101.5, "a", fontweight="bold", fontsize=9, ha="left", va="bottom")

    # panel b: the tests each network enters
    x0, dx, dy, ybase = 68.0, 13.5, 5.0, 11.0
    for i, (m, label) in enumerate(COLUMNS):
        ax.text(x0 + i * dx, ybase + 4 * dy + 0.2, label, ha="center", va="bottom", linespacing=1.1)
    for r, (data, label) in enumerate(TESTS):
        y = ybase + (3 - r) * dy
        ax.plot([x0 - dx / 2, x0 + (len(COLUMNS) - 0.5) * dx], [y, y], color="0.85", lw=0.5, zorder=1)
        ax.text(x0 - dx / 2 - 1.5, y, label, ha="right", va="center")
        for i, (m, _) in enumerate(COLUMNS):
            if m in trained[data]:
                ax.plot(x0 + i * dx, y, "o", ms=4.5, color=DARK, zorder=2)
    ax.text(1.0, 37.0, "b", fontweight="bold", fontsize=9, ha="left", va="bottom")

    handles = [Patch(facecolor="white", edgecolor=DARK, lw=0.8, label="Trained from random weights"),
               Patch(facecolor=FILL, edgecolor=ORANGE, lw=0.8, label="Encoder pretrained on Sentinel-1"),
               Patch(facecolor=FILL_IN, edgecolor=BLUE, lw=0.8, label="Encoder pretrained on ImageNet"),
               Line2D([], [], ls="none", marker="o", ms=4.5, color=DARK, label="Trained with three seeds and tested")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.5, columnspacing=1.8)
    save(fig, args.out, "fig_design.png")


if __name__ == "__main__":
    main()
