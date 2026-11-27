"""One held-out chip for each of four settings, with the maps of three networks.

    python figures/fig_examples_by_setting.py      # on the PBS cluster, after scripts/example_chips.py

Reads results/examples_by_setting.npz and .json (scripts/example_chips.py: the
chips its rule chose, fixed in PREREGISTRATION.md on 2026-11-11 before any was
seen). One row per setting; columns: the post-event VV backscatter in dB with a
500 m bar (a), the pixels of the row's setting (b), the reference water (c),
and the maps of the baseline (d), the priors control (e) and the MoCo network
(f) of seed 0, each coloured by what it got right and wrong, with the IoU
inside the row's setting on that chip. Writes fig_examples_by_setting.png,
174 mm wide with lettering of 8 pt or more, at 300 dpi. FIG_FONT, FIG_FONT_DIR
and FIG_DPI as in figstyle.py.
"""
import argparse
import json

import numpy as np

from figstyle import BLUE, MAGENTA, MM, ORANGE, bare, save, setup

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

ROWS = [("built-up", "Built-up"), ("steep", "Steep terrain"), ("cropland", "Cropland"),
        ("grass and shrub", "Grass and shrub")]
EVENTS = {"275": "Croatia", "277": "Turkey", "555": "Spain", "502": "Ireland", "1111006": "Madagascar"}
NETWORKS = [("baseline_unet", "Baseline"), ("control_scratch", "Priors control"), ("foundation_fullft", "MoCo network")]
HEADS = ["Post-event VV", "Setting", "Reference"] + [label for _, label in NETWORKS]
SETTING = "0.35"
INVALID = "0.72"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default="results/examples_by_setting", help="path of the .npz and .json, without suffix")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    setup()
    z = np.load(args.examples + ".npz")
    info = json.load(open(args.examples + ".json"))["chips"]

    left, gap, top, bottom = 9.0, 1.5, 5.5, 17.5                 # mm
    p = (174 - left - gap - 5 * gap) / 6
    height = top + 4 * p + 3 * gap + bottom
    fig = plt.figure(figsize=(174 * MM, height * MM))
    errors = ListedColormap(["white", BLUE, ORANGE, MAGENTA, INVALID])    # neither, hit, miss, false alarm, invalid
    any_invalid = False
    for r, (s, label) in enumerate(ROWS):
        d = info[s]
        i = d["i"]
        y0 = bottom + (3 - r) * (p + gap)
        axes = [fig.add_axes([(left + c * (p + gap)) / 174, y0 / height, p / 174, p / height]) for c in range(6)]
        fig.text((left - 4.6) / 174, (y0 + p / 2) / height, f"{label}\n{EVENTS[d['event']]} ({d['event']})",
                 rotation=90, ha="center", va="center", linespacing=1.25)
        vv = z[f"vv_{i}"].astype(np.float32)
        ref = (z[f"ref_{i}"] == 1) | (z[f"ref_{i}"] == 2)          # permanent water or flood
        invalid = z[f"ref_{i}"] == 3                               # Kuro Siwo's invalid pixels: not scored
        any_invalid |= bool(invalid.any())
        im = axes[0].imshow(10 * np.log10(np.clip(vv, 1e-4, None)), cmap="gray", vmin=-25, vmax=0,
                            interpolation="nearest")
        h, w = vv.shape
        n = 500 / d["ground_pixel_m"][0]                          # pixels in 500 m on the ground
        axes[0].add_patch(Rectangle((5, h - 48), max(n, 62) + 12, 43, facecolor="white", edgecolor="none", alpha=0.9))
        axes[0].plot([11, 11 + n], [h - 12, h - 12], color="black", lw=2.0, solid_capstyle="butt")
        axes[0].text(11 + max(n, 62) / 2, h - 17, "500 m", color="black", ha="center", va="bottom")
        axes[1].imshow(z[f"setting_{i}"], cmap=ListedColormap(["white", SETTING]), vmin=0, vmax=1,
                       interpolation="nearest")
        axes[2].imshow(np.where(invalid, 2, ref), cmap=ListedColormap(["white", BLUE, INVALID]), vmin=0, vmax=2,
                       interpolation="nearest")
        for ax, (m, _) in zip(axes[3:], NETWORKS):
            pred = z[f"prob_{m}_{i}"] > 0.5
            ax.imshow(np.where(invalid, 4, np.where(pred & ref, 1, np.where(~pred & ref, 2, np.where(pred, 3, 0)))),
                      cmap=errors, vmin=0, vmax=4, interpolation="nearest")
            iou = d["maps"][m]["in_setting"]["iou"]
            ax.text(0.04, 0.05, "IoU " + ("undefined" if iou is None else f"{iou:.2f}"), transform=ax.transAxes,
                    ha="left", va="bottom", bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))
        for c, ax in enumerate(axes):
            bare(ax)
            if r == 0:
                ax.text(0.0, 1.03, "abcdef"[c], transform=ax.transAxes, fontweight="bold", fontsize=9, ha="left",
                        va="bottom")
                ax.text(0.13, 1.03, HEADS[c], transform=ax.transAxes, ha="left", va="bottom")

    cb = fig.colorbar(im, cax=fig.add_axes([left / 174, 11.3 / height, p / 174, 1.8 / height]), orientation="horizontal")
    cb.set_label("VV backscatter (dB)")
    cb.ax.tick_params(width=0.6, length=2.5)
    handles = [Patch(facecolor=SETTING, label="Pixels of the row's setting"),
               Patch(facecolor=BLUE, label="Water: in the reference, or mapped correctly"),
               Patch(facecolor=ORANGE, label="Water missed"), Patch(facecolor=MAGENTA, label="False alarm")]
    if any_invalid:
        handles.append(Patch(facecolor=INVALID, label="Invalid in the reference, not scored"))
    fig.legend(handles=handles, loc="lower left", ncol=2, frameon=False,
               bbox_to_anchor=((left + p + 6) / 174, 3.5 / height), handletextpad=0.5, columnspacing=1.8)
    save(fig, args.out, "fig_examples_by_setting.png")


if __name__ == "__main__":
    main()
