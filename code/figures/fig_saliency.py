"""Where two networks look: the saved saliency examples and the share of saliency
that falls on water.

    python figures/fig_saliency.py      # on the PBS cluster, after src/explain.py and scripts/collect_results.py

Reads results/xai_examples_cb_flood_events_s0.pt (src/explain.py: the first six
held-out chips with at least 50 water pixels, in the order the chips are read,
with the input-gradient saliency of the MoCo network and of its priors control,
seed 0; all six are shown, none is chosen) and results/summary_clean.json (the
share of saliency inside the reference water, every seed). Rows a to d: the
post-event VV image as the networks receive it (standardised per chip, black at
-3 and white at 3 standard deviations), the reference water, and the saliency of
the MoCo network and of the priors control, each map scaled to its own 99.9th
percentile, with the edge of the reference water and the share of the chip's
saliency inside it. Panel e: that share over the 1,051 chips, for each seed and
as mean and sample standard deviation, beside the water share of the chips.
Writes fig_saliency.png, 174 mm wide with lettering of 8 pt or more, at 300 dpi,
and the shares printed in rows c and d to
results/xai_examples_shares_cb_flood_events_s0.json, for the text and its check.
FIG_FONT, FIG_FONT_DIR and FIG_DPI as in figstyle.py.
"""
import argparse
import json
import os

import numpy as np
import torch

from figstyle import BLUE, DARK, MM, ORANGE, bare, save, setup

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INVALID = "0.72"
ROWS = ["Post-event VV", "Reference water", "MoCo network", "Priors control"]
NETWORKS = [("foundation_fullft", "MoCo network", ORANGE), ("control_scratch", "Priors control", DARK)]
SALIENCY = LinearSegmentedColormap.from_list("saliency", ["#ffffff", "#fdbe85", ORANGE, "#7f2704"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default="results/xai_examples_cb_flood_events_s0.pt")
    ap.add_argument("--summary", default="results/summary_clean.json")
    ap.add_argument("--shares", default="results/xai_examples_shares_cb_flood_events_s0.json")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    setup()
    d = torch.load(args.examples, map_location="cpu")
    found, ctrl = d["foundation"], d["control"]
    if len(found) != len(ctrl) or any(not torch.equal(f[0], c[0]) or not torch.equal(f[1], c[1])
                                      for f, c in zip(found, ctrl)):
        raise SystemExit("the two networks' saved examples are not the same chips")
    n = len(found)
    sal = json.load(open(args.summary))["saliency, every seed"]

    def share(example):                     # as src/explain.py: the saliency inside the reference water over all of it
        s, mask = example[2].numpy().squeeze().astype(np.float64), example[1].numpy().squeeze().astype(bool)
        return float(s[mask].sum() / (s.sum() + 1e-8))

    def valid_of(example):                  # the chip's valid pixels (saved since 2026-11-16; every pixel before)
        return example[3].numpy().squeeze().astype(bool) if len(example) > 3 else np.ones(example[1].shape[-2:], bool)

    shares = {"foundation_fullft": [share(e) for e in found], "control_scratch": [share(e) for e in ctrl]}
    json.dump({"examples": os.path.basename(args.examples), "chips": n,
               "water share of each chip": [float(e[1].sum() / valid_of(e).sum()) for e in found],
               "invalid pixels of each chip": [int((~valid_of(e)).sum()) for e in found],
               "share of saliency inside the reference water": shares}, open(args.shares, "w"), indent=1)
    any_invalid = any((~valid_of(e)).any() for e in found)

    left, gap, top = 8.0, 1.5, 1.5                                 # mm
    up = 6.0 if any_invalid else 0.0                             # room for the fifth key, above the colour bar
    band = 40.0 + up                                             # panel e and the keys, below the images
    p = (174 - left - gap - (n - 1) * gap) / n
    height = top + 4 * p + 3 * gap + band
    fig = plt.figure(figsize=(174 * MM, height * MM))
    for r, label in enumerate(ROWS):
        y0 = band + (3 - r) * (p + gap)
        fig.text((left - 2.6) / 174, (y0 + p / 2) / height, label, rotation=90, ha="center", va="center")
        fig.text(0.8 / 174, (y0 + p) / height, "abcd"[r], fontweight="bold", fontsize=9, ha="left", va="top")
        for c in range(n):
            ax = fig.add_axes([(left + c * (p + gap)) / 174, y0 / height, p / 174, p / height])
            bare(ax)
            x, mask = found[c][0][0].numpy(), found[c][1].numpy().squeeze().astype(bool)
            if r == 0:
                ax.imshow(x, cmap="gray", vmin=-3, vmax=3, interpolation="nearest")
            elif r == 1:
                ax.imshow(np.where(valid_of(found[c]), mask, 2), cmap=ListedColormap(["white", BLUE, INVALID]), vmin=0,
                          vmax=2, interpolation="nearest")
            else:
                s = (found if r == 2 else ctrl)[c][2].numpy().squeeze().astype(np.float64)
                shown = ax.imshow(np.clip(s / np.percentile(s, 99.9), 0, 1), cmap=SALIENCY, vmin=0, vmax=1,
                                  interpolation="nearest")
                if 0 < mask.mean() < 1:
                    ax.contour(mask.astype(float), levels=[0.5], colors=[BLUE], linewidths=0.5)
                ax.text(0.04, 0.05, f"{100 * shares[NETWORKS[r - 2][0]][c]:.0f}%", transform=ax.transAxes,
                        ha="left", va="bottom", bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))

    # panel e: the share of saliency inside the reference water, every seed
    ax = fig.add_axes([36 / 174, (16.0 + up) / height, 64 / 174, 14.0 / height])
    water = 100 * sal["water share of the chips"]["mean"]
    ax.axvline(water, color="0.45", lw=0.8, ls="--", zorder=1)
    for y, (m, label, colour) in enumerate(NETWORKS):
        e = sal["energy in water"][m]
        vals = [100 * v for v in e["values"]]
        ax.scatter(vals, [y] * len(vals), s=10, facecolor="none", edgecolor=colour, lw=0.6, zorder=2)
        ax.errorbar(100 * e["mean"], y, xerr=100 * e["sd"], fmt="o", ms=4.5, mfc=colour, mec=colour, ecolor=colour,
                    elinewidth=0.9, capsize=2, zorder=3)
    ax.set_yticks(range(len(NETWORKS)))
    ax.set_yticklabels([label for _, label, _ in NETWORKS])
    ax.set_ylim(len(NETWORKS) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Share of saliency inside the reference water (%)")
    ax.grid(axis="x", color="0.92", lw=0.5)
    ax.set_axisbelow(True)
    fig.text(0.8 / 174, (31.0 + up) / height, "e", fontweight="bold", fontsize=9, ha="left", va="center")

    handles = [Line2D([], [], ls="none", marker="o", ms=3.2, mfc="none", mec="0.2", label="One seed"),
               Line2D([], [], marker="o", ms=4.5, mfc="0.2", mec="0.2", color="0.2", lw=0.9,
                      label="Mean ± standard deviation\nover three seeds"),
               Line2D([], [], color="0.45", lw=0.8, ls="--", label="Water share of the chips"),
               Line2D([], [], color=BLUE, lw=0.8, label="Edge of the reference water")]
    if any_invalid:
        handles.append(Patch(facecolor=INVALID, label="Invalid in the reference"))
    fig.legend(handles=handles, loc="upper left", ncol=1, frameon=False, borderaxespad=0,
               bbox_to_anchor=(107 / 174, (35.5 + up) / height), handletextpad=0.5)
    cb = fig.colorbar(shown, cax=fig.add_axes([122 / 174, 10.5 / height, 40 / 174, 1.8 / height]),
                      orientation="horizontal", ticks=[0, 0.5, 1])
    cb.set_label("Saliency (scaled to each map)", labelpad=1.5)
    cb.ax.tick_params(width=0.6, length=2.5)
    save(fig, args.out, "fig_saliency.png")


if __name__ == "__main__":
    main()
