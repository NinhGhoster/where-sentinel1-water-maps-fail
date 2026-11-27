"""Describe the five held-out flood events for the paper's Table 1.

    python scripts/describe_heldout.py --config configs/config.yaml     # on the PBS cluster, after stratify_flood_s1.py

Reads the strata manifest and arrays (data/flood_s1_strata) and the split file
(ood_split.json). For each held-out event it writes the number of chips, the
post-event acquisition date(s) (from the chips' file names), the mean chip
centre (longitude, latitude), the share of each WorldCover group and of steep
terrain, and the range of true ground pixel sizes, to
results/heldout_events.json. Water shares come from the strata scores
(eval_stratified.py), which hold the labels.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from strata import WORLDCOVER_GROUPS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    sdir, root = cfg["paths"]["flood_s1_strata"], cfg["paths"]["flood_s1"]
    steep_deg = cfg["strata"]["steep_slope_deg"]
    man = json.load(open(os.path.join(sdir, "manifest.json")))
    z = np.load(os.path.join(sdir, "strata.npz"))
    sp = json.load(open(os.path.join(root, "ood_split.json")))
    event = [r for r in sp["test_regions"] for _ in sp["region_index"][r]]
    if len(event) != len(man):
        sys.exit(f"{len(man)} chips in the manifest, {len(event)} in the held-out events")

    out = {"steep_slope_deg": steep_deg, "events": {}}
    for e in sp["test_regions"]:
        ks = [k for k in range(len(event)) if event[k] == e]
        lc = np.concatenate([z[f"lc_{k:05d}"].ravel() for k in ks])
        sl = np.concatenate([z[f"slope_{k:05d}"].ravel() for k in ks])
        px = [man[str(k)]["ground_pixel_m"] for k in ks]
        out["events"][e] = {
            "chips": len(ks),
            "post_event_dates": dict(collections.Counter(
                os.path.basename(man[str(k)]["file"]).rsplit("_", 1)[-1][:8] for k in ks)),
            "centre_lon": float(np.mean([man[str(k)]["centre_lonlat"][0] for k in ks])),
            "centre_lat": float(np.mean([man[str(k)]["centre_lonlat"][1] for k in ks])),
            "land_cover_share": {g: float(np.isin(lc, c).mean()) for g, c in WORLDCOVER_GROUPS.items()},
            "land_cover_unmapped_share": float((lc == 0).mean()),
            "steep_share": float(np.nanmean(sl >= steep_deg)),
            "slope_missing_share": float(np.isnan(sl).mean()),
            "ground_pixel_m": [float(min(p[0] for p in px)), float(max(p[0] for p in px))],
            "crs": sorted({man[str(k)]["crs"] for k in ks}),
        }
    path = os.path.join(cfg["paths"]["results"], "heldout_events.json")
    json.dump(out, open(path, "w"), indent=1)
    for e, d in out["events"].items():
        print(f"{e:8s} {d['chips']:4d} chips  {list(d['post_event_dates'])}  "
              f"{d['centre_lat']:+.3f} {d['centre_lon']:+.3f}  steep {d['steep_share']:.3f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
