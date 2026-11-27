"""An example of urban flooding in the UrbanSARFloods test scenes, with the maps
of two networks from each input, for the paper's figure of urban flooding.

    python scripts/example_urban.py --checkpoints <dir>     # on the PBS cluster, CPU

The rule was fixed before this ran (PREREGISTRATION.md, amendment of 2026-11-11):
in the Weihui scene, the test scene with the most flooded urban pixels, the
512-pixel scoring tile (the tiles of usf.scene_confusion) with the most flooded
urban pixels; the earlier tile wins a tie. The choice reads the reference only.
The tile is then mapped by the priors control and the MoCo network of seed 0,
each trained on post-event intensity and on all eight images, as
scene_confusion maps it (standardised per tile, float32). --checkpoints holds
their <model>_<data>_s<seed>_best.pt and, to check the pixel counts read here
against the runs' own, <model>_urbansarfloods_s<seed>_test.json (the Slurm cluster
runs' files). Writes results/examples_urban.npz (the tile's eight images x in
file order, the labels as each input scores them, y_post_intensity and y_all,
and each map pred_<model>_<input>) and results/examples_urban.json (the scenes'
flooded urban pixels, the tile, its grid, and each map's confusion matrix and
scores on the tile).
"""
import argparse
import json
import os
import sys

import numpy as np
import rasterio
import torch
import yaml
from rasterio.windows import Window

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from build import build_model
from inputs import standardise
from metrics import class_scores, confusion
from strata import pixel_size_m
from usf import CLASSES, IGNORE, no_data, scene_paths

SCENE = "20210727_Weihui"
NETWORKS = ("control_scratch", "foundation_fullft")
INPUTS = (("post_intensity", "urbansarfloods"), ("all", "urbansarfloods_all"))     # config key, data name of the runs
TILE = 512


def tiles(width, height):
    """The windows of usf.scene_confusion, in its order."""
    return [Window(c, r, min(TILE, width - c), min(TILE, height - r))
            for r in range(0, height, TILE) for c in range(0, width, TILE)]


def labels(g, x, w, ignore):
    """The tile's labels as scene_confusion scores them for the bands x: no data and unknown codes ignored."""
    y = g.read(1, window=w).astype(np.int64)
    y[no_data(x) | ~np.isin(y, (0, 1, 2))] = ignore
    return y


def urban_by_tile(sar_path, gt_path, bands, ignore):
    """The scoring tiles of a scene and the flooded urban pixels of each, for these bands."""
    with rasterio.open(sar_path) as s, rasterio.open(gt_path) as g:
        if (s.width, s.height) != (g.width, g.height):
            raise ValueError(f"{os.path.basename(sar_path)} is {s.width}x{s.height} but its labels "
                             f"are {g.width}x{g.height}")
        wins = tiles(s.width, s.height)
        bidx = [int(b) + 1 for b in bands]
        return wins, [int((labels(g, s.read(bidx, window=w).astype(np.float32), w, ignore) == 2).sum()) for w in wins]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--checkpoints", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    u = cfg["urbansarfloods"]
    ignore = u.get("ignore_index", IGNORE)
    root, rdir = cfg["paths"]["urbansarfloods"], cfg["paths"]["results"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # the rule: flooded urban pixels of every test scene, counted as the two-band runs scored them
    scenes, per_tile = {}, {}
    for ev in u["test_events"]:
        wins, n = urban_by_tile(*scene_paths(root, ev), u["inputs"]["post_intensity"]["bands"], ignore)
        scenes[ev] = {"tiles": len(wins), "urban_flood_pixels": sum(n)}
        per_tile[ev] = (wins, n)
        print(f"{ev:24s} {len(wins):4d} tiles, {sum(n):7d} flooded urban pixels", flush=True)
    run = json.load(open(os.path.join(args.checkpoints, f"{NETWORKS[0]}_urbansarfloods_s{args.seed}_test.json")))
    for ev, d in scenes.items():
        want = sum(run["events"][ev]["confusion"][2])
        if d["urban_flood_pixels"] != want:
            sys.exit(f"{ev}: {d['urban_flood_pixels']} flooded urban pixels read here, {want} in the run's test file")
    if max(scenes, key=lambda e: scenes[e]["urban_flood_pixels"]) != SCENE:
        sys.exit(f"{SCENE} is not the test scene with the most flooded urban pixels: {scenes}")
    wins, n = per_tile[SCENE]
    order = sorted(range(len(wins)), key=lambda i: (-n[i], i))
    t = order[0]
    w = wins[t]
    print(f"tile {t} of {SCENE}: columns {w.col_off} to {w.col_off + w.width}, rows {w.row_off} to "
          f"{w.row_off + w.height}, {n[t]} flooded urban pixels; next {[(i, n[i]) for i in order[1:4]]}", flush=True)

    arrays, maps, reference = {}, {}, {}
    sar_path, gt_path = scene_paths(root, SCENE)
    with rasterio.open(sar_path) as s, rasterio.open(gt_path) as g:
        x8 = s.read(window=w).astype(np.float32)             # every band, in file order
        if x8.shape[0] != 8:
            sys.exit(f"{os.path.basename(sar_path)} holds {x8.shape[0]} bands, not 8")
        transform, crs = s.window_transform(w), s.crs
        arrays["x"] = x8
        for key, data in INPUTS:
            spec = u["inputs"][key]
            x = x8[spec["bands"]]
            y = labels(g, x, w, ignore)
            arrays[f"y_{key}"] = y.astype(np.uint8)
            reference[key] = {name: int((y == c).sum()) for c, name in enumerate(CLASSES)}
            reference[key]["ignored"] = int((y == ignore).sum())
            xt = standardise(torch.from_numpy(np.nan_to_num(x, nan=0.0))[None])[0]
            pad = torch.zeros(len(spec["bands"]), TILE, TILE)
            pad[:, :x.shape[1], :x.shape[2]] = xt
            for name in NETWORKS:
                tag = f"{name}_{data}_s{args.seed}"
                model = build_model(cfg, name, len(spec["bands"]), len(CLASSES), spec["roles"], for_loading=True)
                model.load_state_dict(torch.load(os.path.join(args.checkpoints, f"{tag}_best.pt"), map_location=dev))
                model = model.to(dev).eval()
                with torch.no_grad():
                    pred = model(pad[None].to(dev)).argmax(1)[0].cpu()[:y.shape[0], :y.shape[1]]
                cm = confusion(pred, torch.from_numpy(y), len(CLASSES), ignore)
                arrays[f"pred_{name}_{key}"] = pred.numpy().astype(np.uint8)
                maps[f"{name}_{key}"] = {"checkpoint": f"{tag}_best.pt", "confusion": cm.tolist(),
                                         "scores": class_scores(cm, CLASSES)}
                sc = maps[f"{name}_{key}"]["scores"]
                print(f"  {tag:44s} open F1 {sc['open flood']['f1']}  urban F1 {sc['urban flood']['f1']}", flush=True)

    lon, lat = transform * (w.width / 2, w.height / 2)
    if not crs.is_geographic:
        sys.exit(f"the scene's grid is {crs}, not geographic; convert the tile centre before taking its pixel size")
    np.savez_compressed(os.path.join(rdir, "examples_urban.npz"), **arrays)
    out = {"rule": "in the test scene with the most flooded urban pixels (Weihui), the 512-pixel scoring tile with the "
                   "most flooded urban pixels; earlier tile in a tie (PREREGISTRATION.md, 2026-11-11)",
           "scene": SCENE, "seed": args.seed, "networks": list(NETWORKS), "device": dev, "scenes": scenes,
           "tile": {"index": t, "col_off": int(w.col_off), "row_off": int(w.row_off), "width": int(w.width),
                    "height": int(w.height), "urban_flood_pixels": n[t], "ranking": [[i, n[i]] for i in order[:4]]},
           "grid": {"crs": str(crs), "transform": list(transform)[:6], "centre_lonlat": [float(lon), float(lat)],
                    "pixel_m": [float(v) for v in pixel_size_m(transform, True, lat)]},
           "inputs": {key: u["inputs"][key] for key, _ in INPUTS}, "classes": list(CLASSES), "ignore_index": ignore,
           "reference_pixels": reference, "maps": maps}
    path = os.path.join(rdir, "examples_urban.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
