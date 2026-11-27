"""The Typhoon Yagi scene and the water each network maps on it without
retraining.

    python figures/fig_yagi.py       # on the PBS cluster, after xai_yagi_job.pbs

Reads the scene (data/nv_yagi_2026-10-11.npz: VV and VH, linear power) and the
two probability maps of nv_case_study.py (results/nv_yagi_pred_cb_flood_events.npz).
Panel a shows VV in dB with a 5 km scale bar; panels b and c show the water
(probability above 0.5) of the MoCo network and of its priors control over
it, with the edge of the scored area (whole 224-pixel tiles) dashed. Writes
results/figures/fig_yagi.png, 174 mm wide with lettering of 8 pt or more, at
300 dpi. FIG_FONT sets the font family, FIG_DPI the resolution (for a journal's artwork rules).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

MM = 1 / 25.4
V = "/scratch/PBS_PROJECT/PBS_USER/vinuni/data"
WATER = "#1f78b4"
EDGE = "#e66101"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=f"{V}/nv_yagi_2026-10-11.npz")
    ap.add_argument("--pred", default="results/nv_yagi_pred_cb_flood_events.npz")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 8, "font.family": os.environ.get("FIG_FONT", "DejaVu Sans"),
                         "axes.linewidth": 0.6})
    vv = np.load(args.scene)["vv"].astype(np.float32)
    db = 10 * np.log10(np.clip(vv, 1e-4, None))
    p = np.load(args.pred)
    maps = [p["foundation"].astype(np.float32), p["control"].astype(np.float32)]
    if any(m.shape != db.shape for m in maps):
        raise SystemExit(f"prediction shapes {[m.shape for m in maps]} differ from the scene's {db.shape}")
    scored = np.isfinite(maps[0])
    rows, cols = np.where(scored.any(1))[0], np.where(scored.any(0))[0]
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1

    fig = plt.figure(figsize=(174 * MM, 74 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.045], hspace=0.12, wspace=0.05,
                          left=0.03, right=0.985, top=0.95, bottom=0.12)
    axes = [fig.add_subplot(gs[0, k]) for k in range(3)]
    for k, ax in enumerate(axes):
        im = ax.imshow(db, cmap="gray", vmin=-25, vmax=0, interpolation="antialiased")
        if k:
            ax.imshow(np.where(maps[k - 1] > 0.5, 1.0, np.nan), cmap=ListedColormap([WATER]), alpha=0.8,
                      interpolation="nearest")
            ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False, ec=EDGE, lw=0.8, ls="--"))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.0, 1.015, "abc"[k], transform=ax.transAxes, fontweight="bold", fontsize=9, ha="left", va="bottom")
    h = db.shape[0]                                   # scale bar: 500 pixels of 10 m, on a white box
    axes[0].add_patch(Rectangle((90, h - 420), 620, 330, facecolor="white", edgecolor="none", alpha=0.9))
    axes[0].plot([150, 650], [h - 160, h - 160], color="black", lw=2.2, solid_capstyle="butt")
    axes[0].text(400, h - 220, "5 km", color="black", ha="center", va="bottom")
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[1, 0]), orientation="horizontal")
    cb.set_label("VV backscatter (dB)")
    cb.ax.tick_params(width=0.6, length=2.5)
    handles = [Patch(facecolor=WATER, alpha=0.8, label="Mapped as water (probability above 0.5)"),
               Line2D([], [], color=EDGE, lw=0.8, ls="--", label="Edge of the scored area")]
    leg_ax = fig.add_subplot(gs[1, 1:])
    leg_ax.axis("off")
    leg_ax.legend(handles=handles, loc="center", ncol=2, frameon=False, handletextpad=0.5, columnspacing=1.5)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "fig_yagi.png")
    fig.savefig(path, dpi=int(os.environ.get("FIG_DPI", 300)))
    print("wrote", path)


if __name__ == "__main__":
    main()
