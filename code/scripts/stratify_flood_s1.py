"""Land cover and slope for every held-out chip of the cross-region test.

    python scripts/stratify_flood_s1.py          # on a node with internet (copyq)

The cross-region test (flood_s1_ood) holds out whole regions of the
Copernicus-Bench flood_s1 task (drawn from Kuro Siwo, not Sen1Floods11: see
torchgeo's CopernicusBenchFloodS1). Each chip is a georeferenced GeoTIFF, so
ESA WorldCover 2021 (10 m) and the Copernicus GLO-30 DEM can be read onto its
exact grid from Microsoft Planetary Computer (no login). The chips are read
straight from the packed archive (paths.flood_s1_zip; nothing is unpacked), in
the order OODFloodDataset(test regions) yields them: torchgeo indexes each
split by its sorted grid_dict keys. Writes two files:

    <strata dir>/strata.npz      lc_<k> (uint8 WorldCover code, 0 = no data) and
                                 slope_<k> (float32 degrees, NaN = no data), k = 00000, ...
    <strata dir>/manifest.json   the chip behind each k (split, index, key, file),
                                 its grid, and the WorldCover and DEM items used

eval_stratified.py checks the manifest against the dataset before scoring.
Re-running resumes from the last save (every 50 chips).
"""
import argparse
import json
import os
import sys
import time
import zipfile

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from strata import ground_pixel_size_m, slope_degrees

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def heldout_chips(zf, split_path):
    """[(split, index, key, member)] for every held-out chip, in OODFloodDataset
    order; member is the chip's post-event VV GeoTIFF inside the archive zf."""
    sp = json.load(open(split_path))
    names = zf.namelist()
    grid = {s: [n for n in names if n.endswith(f"grid_dict_{s}.json")] for s in ("train", "val", "test")}
    for s, hits in grid.items():
        if len(hits) != 1:
            raise FileNotFoundError(f"archive holds {len(hits)} grid_dict_{s}.json")
    meta = {s: json.loads(zf.read(hits[0])) for s, hits in grid.items()}
    base = os.path.dirname(grid["train"][0])                 # "flood_s1"
    vv = {}
    for n in names:
        if os.path.basename(n).startswith("MS1_IVV_") and n.endswith(".tif"):
            vv.setdefault(os.path.dirname(n), []).append(n)
    keys = {s: sorted(meta[s].keys()) for s in meta}          # torchgeo: sorted(self.metadata.keys())
    chips = []
    for region in sp["test_regions"]:
        for split, idx in sp["region_index"][region]:
            key = keys[split][idx]
            d = "/".join(p for p in (base, "data", meta[split][key]["path"].strip("/")) if p)
            hits = vv.get(d, [])
            if len(hits) != 1:
                raise FileNotFoundError(f"chip {split}/{idx} ({key}): {len(hits)} MS1_IVV files in {d}")
            chips.append((split, idx, key, hits[0]))
    return chips


def read_onto(items, asset, crs, transform, width, height, resampling, dtype, nodata):
    """Mosaic the given STAC items onto the chip grid, first item first."""
    import rasterio
    from rasterio.vrt import WarpedVRT
    out = np.full((height, width), nodata, dtype=dtype)
    for it in items:
        with rasterio.open(it.assets[asset].href) as src, \
                WarpedVRT(src, crs=crs, transform=transform, width=width, height=height,
                          resampling=resampling, src_nodata=src.nodata, nodata=nodata) as vrt:
            a = vrt.read(1).astype(dtype)
        empty = np.isnan(out) if np.isnan(nodata) else out == nodata
        out[empty] = a[empty]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    zip_path = cfg["paths"]["flood_s1_zip"]
    split_path = os.path.join(cfg["paths"]["flood_s1"], "ood_split.json")
    out_dir = cfg["paths"]["flood_s1_strata"]
    os.makedirs(out_dir, exist_ok=True)

    import planetary_computer
    import pystac_client
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.io import MemoryFile
    from rasterio.warp import transform_bounds

    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    zf = zipfile.ZipFile(zip_path)
    chips = heldout_chips(zf, split_path)
    man_path, npz_path = os.path.join(out_dir, "manifest.json"), os.path.join(out_dir, "strata.npz")
    arrays = dict(np.load(npz_path)) if os.path.exists(npz_path) else {}
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else {}
    manifest = {k: v for k, v in manifest.items() if f"lc_{int(k):05d}" in arrays}
    print(f"{len(chips)} held-out chips; {len(manifest)} already done", flush=True)

    def save():
        np.savez_compressed(npz_path + ".part.npz", **arrays)
        os.replace(npz_path + ".part.npz", npz_path)
        json.dump(manifest, open(man_path + ".part", "w"))
        os.replace(man_path + ".part", man_path)

    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5",
               GDAL_HTTP_RETRY_DELAY="2", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")
    with rasterio.Env(**env):
        for k, (split, idx, key, member) in enumerate(chips):
            if str(k) in manifest:
                continue
            with MemoryFile(zf.read(member)) as mem, mem.open() as f:
                crs, tr, w, h, b = f.crs, f.transform, f.width, f.height, f.bounds
            bbox = transform_bounds(crs, "EPSG:4326", *b, densify_pts=21)
            for attempt in range(5):
                try:
                    wc = list(cat.search(collections=["esa-worldcover"], bbox=bbox,
                                         datetime="2021-01-01/2021-12-31").items())
                    dem = list(cat.search(collections=["cop-dem-glo-30"], bbox=bbox).items())
                    lc = read_onto(wc, "map", crs, tr, w, h, Resampling.nearest, np.uint8, 0)
                    z = read_onto(dem, "data", crs, tr, w, h, Resampling.bilinear, np.float32, np.nan)
                    break
                except Exception as e:                       # network: retry, then fail loudly
                    if attempt == 4:
                        raise
                    print(f"  chip {k}: {type(e).__name__} {str(e)[:80]}; retrying", flush=True)
                    time.sleep(10 * (attempt + 1))
            pw, ph = ground_pixel_size_m(crs, tr, w, h)        # true metres (chips are Web Mercator)
            sl = slope_degrees(np.nan_to_num(z, nan=np.nanmean(z) if np.isfinite(z).any() else 0.0), pw, ph)
            sl[~np.isfinite(z)] = np.nan
            arrays[f"lc_{k:05d}"], arrays[f"slope_{k:05d}"] = lc, sl.astype(np.float32)
            manifest[str(k)] = {"split": split, "index": idx, "key": str(key), "file": member,
                                "crs": str(crs), "transform": list(tr)[:6], "shape": [h, w],
                                "ground_pixel_m": [pw, ph],
                                "centre_lonlat": [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2],
                                "worldcover": [it.id for it in wc], "dem": [it.id for it in dem],
                                "lc_nodata_fraction": float((lc == 0).mean()),
                                "slope_nodata_fraction": float(np.isnan(sl).mean())}
            if (k + 1) % 50 == 0:
                save()
                print(f"  {k + 1}/{len(chips)} chips; this one: CRS {crs}, {w}x{h}, "
                      f"WorldCover {len(wc)} item(s), DEM {len(dem)} item(s)", flush=True)
    save()
    print(f"done: {len(manifest)} chips in {out_dir}")


if __name__ == "__main__":
    main()
