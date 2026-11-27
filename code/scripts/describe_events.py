"""Where the flood events of the study lie, for the paper's map of the events.

    python scripts/describe_events.py --usf-chips <unpacked urban_sar_floods folder>     # on the PBS cluster, CPU

Kuro Siwo (Copernicus-Bench flood_s1): for each of the 20 events of the split
(ood_split.json: 15 training, 5 held-out), the number of chips and the mean
centre of their footprints, from the archive's own index (grid_dict_*.json, each
chip's "geom" polygon in Web Mercator). The held-out centres must agree with
results/heldout_events.json (Table 1), which describe_heldout.py took from the
chips themselves. UrbanSARFloods: the mean centre of the label chips of each
training and validation event (a chip's name begins with date and place; two
scenes of one flood, such as Hebei_1 and Hebei_2, are one event) and the centre
of each test scene. The Typhoon Yagi scene: its bounding box
(data/nv_yagi_2026-10-11.json). Every event is listed, none is chosen
(PREREGISTRATION.md, amendment of 2026-11-11). Writes results/events_map.json.
"""
import argparse
import collections
import json
import os
import re
import sys
import zipfile

import numpy as np
import rasterio
import yaml
from pyproj import Transformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from usf import _chip_id, _index, scene_paths


def kuro_siwo(zip_path, split_path, heldout_path):
    """{event: role, chips, centre, flood dates} for the 20 events of the split."""
    sp = json.load(open(split_path))
    zf = zipfile.ZipFile(zip_path)
    meta = {}
    for s in ("train", "val", "test"):
        hits = [n for n in zf.namelist() if n.endswith(f"grid_dict_{s}.json")]
        if len(hits) != 1:
            raise FileNotFoundError(f"archive holds {len(hits)} grid_dict_{s}.json")
        meta[s] = json.loads(zf.read(hits[0]))
    keys = {s: sorted(meta[s]) for s in meta}                 # torchgeo: sorted(self.metadata.keys())
    to_lonlat = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    events = {}
    for role, regions in (("training", sp["train_regions"]), ("held-out", sp["test_regions"])):
        for e in regions:
            lon, lat, dates = [], [], collections.Counter()
            for split, idx in sp["region_index"][e]:
                m = meta[split][keys[split][idx]]
                if m["path"].strip("/").split("/")[0] != e:
                    sys.exit(f"chip {split}/{idx} lies in {m['path']}, not in event {e}")
                xy = np.array([float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", m["info"]["geom"])]).reshape(-1, 2)
                lo, la = to_lonlat.transform((xy[:, 0].min() + xy[:, 0].max()) / 2,
                                             (xy[:, 1].min() + xy[:, 1].max()) / 2)
                lon.append(lo)
                lat.append(la)
                dates[m["info"]["flood_date"][:10]] += 1
            events[e] = {"role": role, "chips": len(lon), "centre_lon": float(np.mean(lon)),
                         "centre_lat": float(np.mean(lat)), "flood_dates": dict(dates)}
    for e, h in json.load(open(heldout_path))["events"].items():
        d = events[e]
        if (d["role"] != "held-out" or d["chips"] != h["chips"] or abs(d["centre_lon"] - h["centre_lon"]) > 0.01
                or abs(d["centre_lat"] - h["centre_lat"]) > 0.01):
            sys.exit(f"event {e}: {d} disagrees with heldout_events.json ({h['chips']} chips at "
                     f"{h['centre_lon']:.3f}, {h['centre_lat']:.3f})")
    return events


def event_of(name):
    """'20230805_Hebei_1_ID_19_33' and '20231201_Jubba_2' -> '20230805_Hebei', '20231201_Jubba':
    date and place; the number of a scene is dropped."""
    return re.sub(r"_\d+$", "", name.split("_ID_")[0])


def centre_lonlat(path):
    with rasterio.open(path) as f:
        b, crs = f.bounds, f.crs
    if crs is None:
        sys.exit(f"{path} has no coordinate reference system")
    x, y = (b.left + b.right) / 2, (b.bottom + b.top) / 2
    if not crs.is_geographic:
        x, y = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    return float(x), float(y)


def urbansarfloods(chips_dir, root, test_events):
    """{event: role, chips or scenes, centre} for the training and validation events and the test events."""
    gt = _index(chips_dir, "GT")
    used = {}
    for lst in ("Train_dataset.txt", "Valid_dataset.txt"):
        with open(os.path.join(chips_dir, lst)) as f:
            for line in f:
                if line.strip():
                    used[_chip_id(line.split()[0])] = True
    missing = [c for c in used if c not in gt]
    if missing:
        sys.exit(f"{len(missing)} listed chips have no label file under {chips_dir}, e.g. {missing[:3]}")
    acc = {}
    for c in used:
        a = acc.setdefault(event_of(c), {"lon": [], "lat": [], "scenes": set()})
        lon, lat = centre_lonlat(gt[c])
        a["lon"].append(lon)
        a["lat"].append(lat)
        a["scenes"].add(c.split("_ID_")[0])
    events = {e: {"role": "training and validation", "chips": len(a["lon"]), "scenes": sorted(a["scenes"]),
                  "centre_lon": float(np.mean(a["lon"])), "centre_lat": float(np.mean(a["lat"]))}
              for e, a in sorted(acc.items())}
    tests = {}
    for ev in test_events:
        tests.setdefault(event_of(ev), []).append((ev, centre_lonlat(scene_paths(root, ev)[1])))
    for e, scenes in tests.items():
        if e in events:
            sys.exit(f"test event {e} also has training chips")
        events[e] = {"role": "test", "scenes": [s for s, _ in scenes],
                     "scene_centres_lonlat": [list(c) for _, c in scenes],
                     "centre_lon": float(np.mean([c[0] for _, c in scenes])),
                     "centre_lat": float(np.mean([c[1] for _, c in scenes]))}
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--usf-chips", required=True,
                    help="the unpacked urban_sar_floods folder: <class>/GT/*_GT.tif and the two lists")
    ap.add_argument("--yagi", default="/scratch/PBS_PROJECT/PBS_USER/vinuni/data/nv_yagi_2026-10-11.json")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    p = cfg["paths"]
    bbox = json.load(open(args.yagi))["bbox_lonlat"]
    out = {"kuro_siwo": kuro_siwo(p["flood_s1_zip"], os.path.join(p["flood_s1"], "ood_split.json"),
                                  os.path.join(p["results"], "heldout_events.json")),
           "urbansarfloods": urbansarfloods(args.usf_chips, p["urbansarfloods"], cfg["urbansarfloods"]["test_events"]),
           "yagi": {"bbox_lonlat": bbox, "centre_lon": (bbox[0] + bbox[2]) / 2, "centre_lat": (bbox[1] + bbox[3]) / 2}}
    path = os.path.join(p["results"], "events_map.json")
    json.dump(out, open(path, "w"), indent=1)
    for name in ("kuro_siwo", "urbansarfloods"):
        roles = collections.Counter(d["role"] for d in out[name].values())
        print(f"{name}: {dict(roles)}; {sum(d.get('chips', 0) for d in out[name].values())} chips")
        for e, d in out[name].items():
            print(f"  {e:28s} {d['role']:24s} {d.get('chips', len(d.get('scenes', []))):5d}  "
                  f"{d['centre_lat']:+8.3f} {d['centre_lon']:+9.3f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
