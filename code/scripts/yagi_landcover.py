"""Land cover of what each network maps as water in the Typhoon Yagi scene.

    python scripts/yagi_landcover.py --config configs/config.yaml     # on a node with internet (copyq)

The deployment check has no reference flood map, so it can only test
plausibility. This reads ESA WorldCover 2021 (Planetary Computer) onto the
scene's own grid (data/nv_yagi_2026-10-11.json: CRS, transform, shape; nearest
neighbour, as stratify_flood_s1.py does for the chips) and crosses it with the
two water maps of nv_case_study.py (results/nv_yagi_pred_<data>[_s<seed>].npz,
probability > 0.5). For the scored pixels it writes, per WorldCover group
(strata.WORLDCOVER_GROUPS), the group's share of the scene and the share of
the group's pixels that each network maps as water, to
results/nv_yagi_landcover_<data>[_s<seed>].json (_s<seed> for a seed other than 0,
added 2026-10-14; seed 0 keeps its file names).
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from stratify_flood_s1 import STAC, read_onto
from strata import WORLDCOVER_GROUPS

V = "/scratch/PBS_PROJECT/PBS_USER/vinuni/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--data", default="cb_flood_events")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scene-meta", default=f"{V}/nv_yagi_2026-10-11.json")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    rdir = cfg["paths"]["results"]
    tag = args.data + (f"_s{args.seed}" if args.seed else "")

    import planetary_computer
    import pystac_client
    import rasterio
    from affine import Affine
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds

    meta = json.load(open(args.scene_meta))
    h, w = meta["shape"]
    tr = Affine(*meta["transform"])
    pred = np.load(os.path.join(rdir, f"nv_yagi_pred_{tag}.npz"))
    maps = {"foundation_fullft": pred["foundation"].astype(np.float32),
            "control_scratch": pred["control"].astype(np.float32)}
    if any(m.shape != (h, w) for m in maps.values()):
        sys.exit(f"prediction shapes {[m.shape for m in maps.values()]} differ from the scene's {(h, w)}")
    scored = np.isfinite(maps["foundation_fullft"]) & np.isfinite(maps["control_scratch"])

    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    left, top = tr.c, tr.f
    bbox = transform_bounds(meta["crs"], "EPSG:4326", left, top + tr.e * h, left + tr.a * w, top, densify_pts=21)
    wc = list(cat.search(collections=["esa-worldcover"], bbox=bbox, datetime="2021-01-01/2021-12-31").items())
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2"):
        lc = read_onto(wc, "map", meta["crs"], tr, w, h, Resampling.nearest, np.uint8, 0)

    n = int(scored.sum())
    out = {"scene": os.path.basename(args.scene_meta), "data": args.data, "seed": args.seed, "worldcover": [it.id for it in wc],
           "pixels_scored": n, "unmapped_share": float((lc[scored] == 0).mean()),
           "water_share_all": {k: float((m[scored] > 0.5).mean()) for k, m in maps.items()},
           "groups": {}}
    for g, codes in WORLDCOVER_GROUPS.items():
        sel = scored & np.isin(lc, codes)
        k = int(sel.sum())
        out["groups"][g] = {"pixels": k, "share_of_scene": k / n,
                            "mapped_as_water": {name: (float((m[sel] > 0.5).mean()) if k else None)
                                                for name, m in maps.items()}}
    path = os.path.join(rdir, f"nv_yagi_landcover_{tag}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"{n} scored pixels; WorldCover items {out['worldcover']}; unmapped {out['unmapped_share']:.4f}")
    for g, d in out["groups"].items():
        mw = "  ".join(f"{k} {v:.3f}" for k, v in d["mapped_as_water"].items() if v is not None)
        print(f"  {g:20s} {d['share_of_scene']:.3f} of the scene   mapped as water: {mw}")
    print("wrote", path)


if __name__ == "__main__":
    main()
