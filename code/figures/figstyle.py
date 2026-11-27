"""Settings shared by the figures added on 2026-11-11 (fig_events_map, fig_design,
fig_iou_by_size, fig_examples_by_setting, fig_urban_examples, fig_saliency): 174 mm
wide with lettering of 8 pt or more, as the earlier figures. FIG_FONT sets the
font family and FIG_DPI the resolution (for a journal's artwork rules);
FIG_FONT_DIR names a folder of .ttf files to register first, for a font the
system lacks (the PBS cluster has no Liberation Sans). A font that cannot be found stops the
script: the fallback would draw the figure in another font without saying so.
The three colours were checked together for colour-blind readers (every pair).
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

MM = 1 / 25.4
WIDTH = 174 * MM
BLUE, ORANGE, MAGENTA = "#1f78b4", "#e66101", "#c51b7d"
DARK = "0.15"


def setup():
    if os.environ.get("FIG_FONT_DIR"):
        for path in sorted(glob.glob(os.path.join(os.environ["FIG_FONT_DIR"], "*.ttf"))):
            font_manager.fontManager.addfont(path)
    family = os.environ.get("FIG_FONT", "DejaVu Sans")
    font_manager.findfont(family, fallback_to_default=False)
    plt.rcParams.update({"font.size": 8, "font.family": family, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def letter(ax, text, x=0.0, y=1.015, ha="left"):
    """A bold panel letter above the axes' corner."""
    ax.text(x, y, text, transform=ax.transAxes, fontweight="bold", fontsize=9, ha=ha, va="bottom")


def bare(ax):
    """An image panel: no ticks, a thin frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_linewidth(0.6)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name)
    fig.savefig(path, dpi=int(os.environ.get("FIG_DPI", 300)))
    print("wrote", path)
