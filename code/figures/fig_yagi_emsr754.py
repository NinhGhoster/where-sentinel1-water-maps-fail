"""The Typhoon Yagi scene against the Copernicus EMS map EMSR754, unfiltered and with
its speckle matched to the training chips (PREREGISTRATION.md, 2026-12-15).

    python figures/fig_yagi_emsr754.py      # on the PBS cluster, after scripts/yagi_emsr754_eval.py

Reads the scene (data/nv_yagi_2026-10-11.npz), the reference
(data/yagi_emsr754_reference.npz, scripts/yagi_reference.py), the seed-0
probability maps (results/yagi_emsr754_maps_s0.npz) and the scores
(results/yagi_emsr754_eval.json). The networks shown are those of the earlier
figure of this scene, fixed before any map was drawn: the MoCo network and its
priors control, seed 0. Panels, cropped to the analysed area of the reference:
VV backscatter in dB as fetched (a) and after the chosen boxcar filter (e); the
reference (b: water, flood traces left out, outside the analysed area); and the
maps of the two networks on the unfiltered (c, d) and the filtered scene (f, g),
coloured as water mapped correctly, water missed and false alarm, with each map's
IoU against the reference. Writes fig_yagi_emsr754.png, 174 mm wide with
lettering of 8 pt or more, at 300 dpi. FIG_FONT, FIG_FONT_DIR and FIG_DPI as in
figstyle.py.
"""
import argparse
import json
import os
import sys

import numpy as np

from figstyle import BLUE, MAGENTA, MM, ORANGE, bare, letter, save, setup

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import speckle as S

V = "/scratch/PBS_PROJECT/PBS_USER/vinuni/data"
TRACE, OUTSIDE = "0.72", "white"
NETS = [("foundation_fullft", "MoCo"), ("control_scratch", "Priors control")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=f"{V}/nv_yagi_2026-10-11.npz")
    ap.add_argument("--reference", default=f"{V}/yagi_emsr754_reference.npz")
    ap.add_argument("--maps", default="results/yagi_emsr754_maps_s0.npz")
    ap.add_argument("--eval", default="results/yagi_emsr754_eval.json")
    ap.add_argument("--summary", default=None, help="unused; accepted for scripts/figures_job.pbs")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    setup()
    ev = json.load(open(args.eval))
    k = ev["boxcar_k"]
    raw_v, filt_v = ev["versions"]
    vv = np.load(args.scene)["vv"].astype(np.float64)
    R = np.load(args.reference)
    ref = R["ref"]
    maps = np.load(args.maps)
    analysed = ref != 255
    rows, cols = np.where(analysed.any(1))[0], np.where(analysed.any(0))[0]
    win = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    db = {raw_v: 10 * np.log10(np.clip(vv, 1e-4, None)),
          filt_v: 10 * np.log10(np.clip(S.boxcar(vv, k), 1e-4, None))}
    water = (ref == 1) | (ref == 2)
    scored = analysed & (ref != 3)

    def outcome(prob):
        """0 dry correct, 1 water correct, 2 water missed, 3 false alarm, 4 trace, 5 outside, 6 unscored tile."""
        p = np.nan_to_num(prob.astype(np.float32), nan=-1.0)
        o = np.full(ref.shape, 5, np.uint8)
        o[scored & (p >= 0) & (p <= 0.5) & ~water] = 0
        o[scored & (p > 0.5) & water] = 1
        o[scored & (p >= 0) & (p <= 0.5) & water] = 2
        o[scored & (p > 0.5) & ~water] = 3
        o[analysed & (ref == 3)] = 4
        o[analysed & (p < 0)] = 6
        return o

    cmap = ListedColormap(["#f2f2f2", BLUE, ORANGE, MAGENTA, TRACE, OUTSIDE, "0.9"])
    fig = plt.figure(figsize=(174 * MM, 100 * MM))
    gs = fig.add_gridspec(2, 4, hspace=0.14, wspace=0.05, left=0.01, right=0.99, top=0.95, bottom=0.01)
    ax = [[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(2)]
    panels = [(0, 0, "a", "VV, unfiltered", None), (1, 0, "e", f"VV, {k} × {k} boxcar", None)]
    for r, c, lt, title, _ in panels:
        v = raw_v if r == 0 else filt_v
        ax[r][c].imshow(db[v][win], cmap="gray", vmin=-25, vmax=0, interpolation="antialiased")
        ax[r][c].set_title(title, fontsize=8, pad=3)
        letter(ax[r][c], lt)
    refimg = np.full(ref.shape, 5, np.uint8)
    refimg[scored & ~water] = 0
    refimg[scored & water] = 1
    refimg[analysed & (ref == 3)] = 4
    ax[0][1].imshow(refimg[win], cmap=cmap, vmin=0, vmax=6, interpolation="nearest")
    ax[0][1].set_title("Reference", fontsize=8, pad=3)
    letter(ax[0][1], "b")
    ax[1][1].axis("off")
    for j, (m, name) in enumerate(NETS):
        for r, v in enumerate((raw_v, filt_v)):
            a = ax[r][2 + j]
            a.imshow(outcome(maps[f"{m}__{v}"])[win], cmap=cmap, vmin=0, vmax=6, interpolation="nearest")
            score = ev["networks"][m]["0"][v]["all"]["iou"]
            a.set_title(name, fontsize=8, pad=3)
            a.text(0.98, 0.02, f"IoU {score:.2f}", transform=a.transAxes, ha="right", va="bottom",
                   bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
            letter(a, (("c", "f"), ("d", "g"))[j][r])
    for row in ax:
        for a in row:
            bare(a)
    h = win[0].stop - win[0].start                    # scale bar: 500 pixels of 10 m
    ax[0][0].add_patch(Rectangle((40, h - 300), 600, 250, facecolor="white", edgecolor="none", alpha=0.9))
    ax[0][0].plot([90, 590], [h - 90, h - 90], color="black", lw=2.0, solid_capstyle="butt")
    ax[0][0].text(340, h - 140, "5 km", color="black", ha="center", va="bottom")
    handles = [Patch(facecolor=BLUE, label="Water, mapped"), Patch(facecolor=ORANGE, label="Water, missed"),
               Patch(facecolor=MAGENTA, label="False alarm"), Patch(facecolor="#f2f2f2", edgecolor="0.6", lw=0.4,
                                                                   label="Dry, mapped dry"),
               Patch(facecolor=TRACE, label="Flood trace, not scored"),
               Patch(facecolor="0.9", edgecolor="0.6", lw=0.4, label="Outside the scored tiles")]
    ax[1][1].legend(handles=handles, loc="center", ncol=1, frameon=False, handletextpad=0.5, labelspacing=0.7,
                    title="Top row unfiltered,\nbottom row filtered", title_fontsize=8)
    save(fig, args.out, "fig_yagi_emsr754.png")


if __name__ == "__main__":
    main()
