"""Effects of pretraining and of size on the held-out flood events, pooled and
by setting: land cover, terrain and event.

    python figures/fig_effects_by_setting.py      # on the PBS cluster, after scripts/collect_results.py

Reads results/summary_clean.json (scripts/collect_results.py). For each
setting: the effect of pretraining (MoCo network minus the priors control) and
of size (size control minus baseline U-Net) with each seed, their mean and
sample standard deviation, and whether the setting meets the registered
support of 10,000 water pixels; a setting below it is drawn hollow. Writes
results/figures/fig_effects_by_setting.png, 174 mm wide with lettering of
8 pt or more, at 300 dpi. FIG_FONT sets the font family, FIG_DPI the resolution (for a journal's artwork rules).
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
LAND = ["built-up", "cropland", "tree cover", "grass and shrub", "bare", "herbaceous wetland", "permanent water"]
EVENTS = [("275", "Croatia"), ("277", "Turkey"), ("555", "Spain"), ("502", "Ireland"), ("1111006", "Madagascar")]
EFFECTS = [("pretraining (foundation_fullft)", "MoCo network minus priors control (IoU)"),
           ("size", "Size control minus baseline (IoU)")]


def layout(strata):
    """(setting key or None, label, is_header) from top to bottom."""
    steep = next(s for s in strata if s.startswith("steep"))
    gentle = next(s for s in strata if s.startswith("gentle"))
    rows = [("all", "All held-out pixels", False), (None, "Land cover", True)]
    rows += [(g, g[0].upper() + g[1:], False) for g in LAND]
    rows += [(None, "Terrain", True), (steep, "Steep (10° or more)", False), (gentle, "Gentle (under 10°)", False)]
    rows += [(None, "Event", True)] + [(f"event {e}", f"{name} ({e})", False) for e, name in EVENTS]
    return [r for r in rows if r[0] is None or r[0] in strata]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary_clean.json")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 8, "font.family": os.environ.get("FIG_FONT", "DejaVu Sans"),
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    strata = json.load(open(args.summary))["strata"]
    if not strata:
        raise SystemExit("summary_clean.json has no settings yet: run eval_stratified.py, then collect_results.py")
    rows = layout(strata)
    n = len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, (24 + 5.0 * n) * MM), sharey=True)
    for ax, (key, xlabel), letter in zip(axes, EFFECTS, "ab"):
        ax.axvline(0, color="0.55", lw=0.6, zorder=1)
        for y, (s, _, header) in enumerate(rows):
            if header:
                ax.axhline(y - 0.5, color="0.8", lw=0.5, zorder=0)
                continue
            e = strata[s][key]
            vals = [v for v in e.get("values", []) if v is not None and math.isfinite(v)]
            if not vals:
                ax.text(0, y, " no water pixels", color="0.4", va="center", ha="left")
                continue
            ax.scatter(vals, [y] * len(vals), s=10, facecolor="none", edgecolor="0.5", lw=0.6, zorder=2)
            full = strata[s]["meets_support"]
            ax.errorbar(e["mean"], y, xerr=e["sd"] or 0, fmt="o", ms=4.5, mfc="black" if full else "white",
                        mec="black", ecolor="black", elinewidth=0.9, capsize=2, zorder=3)
        ax.set_xlabel(xlabel)
        ax.text(-0.02, 1.01, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")
        ax.grid(axis="x", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([r[1] for r in rows])
    for t, r in zip(axes[0].get_yticklabels(), rows):
        if r[2]:
            t.set_fontweight("bold")
    axes[0].set_ylim(n - 0.5, -0.7)
    handles = [Line2D([], [], ls="none", marker="o", ms=3.2, mfc="none", mec="0.5", label="One seed"),
               Line2D([], [], marker="o", ms=4.5, mfc="black", mec="black", color="black", lw=0.9,
                      label="Mean ± standard deviation over three seeds")]
    if any(not strata[s]["meets_support"] for s, _, header in rows if not header):   # keyed only if drawn
        handles.append(Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec="black",
                              label="Mean where the setting has fewer than 10,000 water pixels"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "fig_effects_by_setting.png")
    fig.savefig(path, dpi=int(os.environ.get("FIG_DPI", 300)))
    print("wrote", path)


if __name__ == "__main__":
    main()
