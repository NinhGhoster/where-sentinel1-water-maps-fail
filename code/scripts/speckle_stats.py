"""Speckle level of the Kuro Siwo chips and of the Typhoon Yagi scene, and the boxcar
window that matches them (PREREGISTRATION.md, 2026-12-15).

    python scripts/speckle_stats.py --config <job config>        # CPU; flood_s1 unpacked

Kuro Siwo's images were filtered for speckle with a filter its authors do not name
(Section 2 of the paper); Biswas et al. (2026, preprint) measured its effect as a
lower local coefficient of variation than that of unfiltered Sentinel-1 images.
This measures the local CV (src/speckle.py, windows of w x w valid pixels, linear
power, w = 5, 7 and 9) of the post-event image of every training chip of the 15
training events and of every held-out chip (valid pixels: reference not 3, value
positive), and of the Typhoon Yagi scene over its 144 whole tiles of 224 pixels,
unfiltered and after a boxcar filter of k x k pixels, k = 3, 5, 7, 9, 11, applied in
linear power to the whole scene. The rule fixed beforehand: the window k (1 = no
filter) whose median local CV at w = 7 lies closest to that of the training chips,
averaging the absolute differences of VV and VH. Writes results/speckle_stats.json.
No network and no reference map is read.
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import speckle as S

WINDOWS = (5, 7, 9)
RULE_W = 7
KS = (1, 3, 5, 7, 9, 11)
TILE = 224
BANDS = ("VV", "VH")


def chip_histograms(ds):
    h = {b: {w: np.zeros(len(S.CV_EDGES) - 1, np.int64) for w in WINDOWS} for b in BANDS}
    for k in range(len(ds)):
        s = ds[k]
        img, ref = s["image"].numpy(), s["mask"].numpy()
        ref = ref[0] if ref.ndim == 3 else ref
        post = img[-1]                                     # MS1, the post-event image the networks saw
        for i, b in enumerate(BANDS):
            for w in WINDOWS:
                h[b][w] += S.cv_histogram(S.local_cv(post[i], w, ref != 3))
    return h


def medians(h):
    return {b: {str(w): S.histogram_median(h[b][w]) for w in WINDOWS} for b in BANDS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--scene", default="/scratch/PBS_PROJECT/PBS_USER/vinuni/data/nv_yagi_2026-10-11.npz")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    root, rdir = cfg["paths"]["flood_s1"], cfg["paths"]["results"]
    from datasets import ItemsDataset
    from splits import event_split
    sp = event_split(json.load(open(os.path.join(root, "ood_split.json"))))
    out = {"what": "median local coefficient of variation of linear power (src/speckle.py), "
                   "PREREGISTRATION.md 2026-12-15", "windows": list(WINDOWS), "rule_window": RULE_W,
           "kuro_siwo": {}, "yagi": {}}
    for part in ("train", "test"):
        ds = ItemsDataset(root, sp[part])
        out["kuro_siwo"][part] = {"chips": len(ds), "median_cv": medians(chip_histograms(ds))}
        print(part, out["kuro_siwo"][part], flush=True)

    d = np.load(args.scene)
    scene = {"VV": d["vv"].astype(np.float64), "VH": d["vh"].astype(np.float64)}
    H, W = scene["VV"].shape
    tiles = [(i, j) for i in range(0, H - TILE + 1, TILE) for j in range(0, W - TILE + 1, TILE)]
    out["yagi"]["tiles"] = len(tiles)
    for k in KS:
        res = {}
        for b in BANDS:
            f = S.boxcar(scene[b], k)
            h = {w: np.zeros(len(S.CV_EDGES) - 1, np.int64) for w in WINDOWS}
            for i, j in tiles:                             # per tile, as the networks see the scene
                t = f[i:i + TILE, j:j + TILE]
                for w in WINDOWS:
                    h[w] += S.cv_histogram(S.local_cv(t, w))
            res[b] = {str(w): S.histogram_median(h[w]) for w in WINDOWS}
        out["yagi"][f"k{k}"] = res
        print(f"yagi boxcar {k}: {res}", flush=True)

    ref = out["kuro_siwo"]["train"]["median_cv"]
    gap = {k: float(np.mean([abs(out["yagi"][f"k{k}"][b][str(RULE_W)] - ref[b][str(RULE_W)]) for b in BANDS]))
           for k in KS}
    out["gap_to_training_chips"] = {f"k{k}": g for k, g in gap.items()}
    out["chosen_k"] = min(KS, key=lambda k: gap[k])
    path = os.path.join(rdir, "speckle_stats.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"chosen boxcar window {out['chosen_k']} (gaps {gap}); wrote {path}")


if __name__ == "__main__":
    main()
