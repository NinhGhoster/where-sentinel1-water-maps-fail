"""An example of urban flooding at Weihui: the images, the reference and the maps
of two networks from each input.

    python figures/fig_urban_examples.py      # on the PBS cluster, after scripts/example_urban.py

Reads results/examples_urban.npz and .json (scripts/example_urban.py: the tile its
rule chose, fixed in PREREGISTRATION.md on 2026-11-11 before it was seen). Top
row: the pre-event and post-event VV intensity (a, b), the pre-event and co-event
VV coherence (c, d) and the reference (e). Bottom row: the maps of the priors
control (f, g) and of the MoCo network (h, i) of seed 0, each from post-event
intensity and from all eight images, with the F1 of urban floods on the tile.
Pixels are drawn at their ground proportions (the grid is geographic). Writes
fig_urban_examples.png, 174 mm wide with lettering of 8 pt or more, at 300 dpi.
FIG_FONT, FIG_FONT_DIR and FIG_DPI as in figstyle.py.
"""
import argparse
import json

import numpy as np

from figstyle import BLUE, MM, ORANGE, bare, save, setup

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

# band of the file (0-based, config urbansarfloods), title, kind
IMAGES = [(5, ("Pre-event", "VV intensity"), "intensity"), (7, ("Post-event", "VV intensity"), "intensity"),
          (1, ("Pre-event", "VV coherence"), "coherence"), (3, ("Co-event", "VV coherence"), "coherence")]
MAPS = [("control_scratch", "post_intensity", ("Priors control,", "post-event intensity")),
        ("control_scratch", "all", ("Priors control,", "all eight images")),
        ("foundation_fullft", "post_intensity", ("MoCo network,", "post-event intensity")),
        ("foundation_fullft", "all", ("MoCo network,", "all eight images"))]
NO_DATA = "0.72"
CLASSES = ListedColormap(["white", BLUE, ORANGE, NO_DATA])           # no flood, open flood, urban flood, no data


def title(ax, letter, lines):
    ax.text(0.0, 1.13, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="left", va="center")
    for j, text in enumerate(lines):
        ax.text(0.1, 1.13 - 0.085 * j, text, transform=ax.transAxes, ha="left", va="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default="results/examples_urban", help="path of the .npz and .json, without suffix")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    setup()
    z = np.load(args.examples + ".npz")
    info = json.load(open(args.examples + ".json"))
    x = z["x"].astype(np.float32)
    dx, dy = info["grid"]["pixel_m"]
    rows, cols = x.shape[1:]

    left, gap, head, foot = 1.5, 2.0, 8.5, 2.0                    # mm
    pw = (174 - 2 * left - 4 * gap) / 5
    ph = pw * (rows * dy) / (cols * dx)
    height = 2 * (ph + head) + foot
    fig = plt.figure(figsize=(174 * MM, height * MM))

    def panel(row, col):
        ax = fig.add_axes([(left + col * (pw + gap)) / 174, (foot + (1 - row) * (ph + head)) / height,
                           pw / 174, ph / height])
        bare(ax)
        return ax

    shown = {}
    for c, (band, lines, kind) in enumerate(IMAGES):
        ax = panel(0, c)
        lim = (-25, 0) if kind == "intensity" else (0, 1)
        shown[kind] = ax.imshow(x[band], cmap="gray", vmin=lim[0], vmax=lim[1], aspect=dy / dx,
                                interpolation="nearest")
        title(ax, "abcd"[c], lines)
        if c == 0:                                               # a 2 km bar, on a white box
            n = 2000 / dx
            ax.add_patch(Rectangle((14, rows - 96), n + 28, 84, facecolor="white", edgecolor="none", alpha=0.9))
            ax.plot([28, 28 + n], [rows - 26, rows - 26], color="black", lw=2.0, solid_capstyle="butt")
            ax.text(28 + n / 2, rows - 36, "2 km", color="black", ha="center", va="bottom")
    ref = z["y_post_intensity"].astype(np.int64)
    ax = panel(0, 4)
    ax.imshow(np.where(ref > 2, 3, ref), cmap=CLASSES, vmin=0, vmax=3, aspect=dy / dx, interpolation="nearest")
    title(ax, "e", ("Reference",))
    for c, (model, key, lines) in enumerate(MAPS):
        ax = panel(1, c)
        ignored = z[f"y_{key}"] > 2
        ax.imshow(np.where(ignored, 3, z[f"pred_{model}_{key}"]), cmap=CLASSES, vmin=0, vmax=3, aspect=dy / dx,
                  interpolation="nearest")
        title(ax, "fghi"[c], lines)
        f1 = info["maps"][f"{model}_{key}"]["scores"]["urban flood"]["f1"]
        ax.text(0.04, 0.04, "F1 " + ("undefined" if f1 is None else f"{f1:.2f}"), transform=ax.transAxes, ha="left",
                va="bottom", bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))

    # the tenth cell: the key
    x0, y0 = left + 4 * (pw + gap), foot
    handles = [Patch(facecolor=BLUE, label="Open flood"), Patch(facecolor=ORANGE, label="Urban flood"),
               Patch(facecolor="white", edgecolor="0.4", lw=0.5, label="No flood")]
    if any((z[f"y_{key}"] > 2).any() for _, key, _ in MAPS):         # keyed only if the tile holds such pixels
        handles.append(Patch(facecolor=NO_DATA, label="No data"))
    fig.legend(handles=handles, loc="upper left", ncol=1, frameon=False, borderaxespad=0,
               bbox_to_anchor=((x0 + 1.0) / 174, (y0 + ph + 1.0) / height), handletextpad=0.5)
    for k, (kind, label, ticks) in enumerate((("intensity", "VV intensity (dB)", [-25, -15, -5]),
                                              ("coherence", "VV coherence", [0, 0.5, 1]))):
        cb = fig.colorbar(shown[kind], cax=fig.add_axes([(x0 + 1.5) / 174, (y0 + 20.0 - 12.5 * k) / height,
                                                         (pw - 4.0) / 174, 1.8 / height]),
                          orientation="horizontal", ticks=ticks)
        cb.set_label(label, labelpad=1.5)
        cb.ax.tick_params(width=0.6, length=2.5)
    save(fig, args.out, "fig_urban_examples.png")


if __name__ == "__main__":
    main()
