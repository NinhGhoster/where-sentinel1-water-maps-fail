"""A reference water map for the Typhoon Yagi scene from Copernicus EMS rapid mapping
(PREREGISTRATION.md, 2026-12-15).

    python scripts/yagi_reference.py          # on a node with internet (copyq)

Activation EMSR754 (flood in Viet Nam, activated 11 September 2024) mapped eleven
areas; its area 3, Hanoi, lies inside the scene. Its delineation product (version 1,
delivered 15 September 2024) traces the flooded area and the flood traces seen on a
WorldView-2 image of 14 September 2024, 03:44 UTC, 29 hours after the Sentinel-1
scene (12 September, 22:51 UTC), and marks the parts of that image it did not
analyse. The package is downloaded from the address the EMS dashboard gives and
checked against the SHA-256 that its storage reports. Its layers are drawn onto the
scene's grid (data/nv_yagi_2026-10-11.json; a pixel belongs to a polygon if its
centre does), with ESA WorldCover 2021 read onto the same grid as for the land cover
check (scripts/yagi_landcover.py). Reference codes:

    255  outside the analysed area: outside area 3, outside the WorldView-2 image,
         or in a part of it marked "Not Analysed"
      1  water: flooded area
      3  flood trace (ground flooded before the image and drained by then): left out
         of the scores, because it may have been under water at the radar's pass
      2  water: WorldCover permanent water (class 80) that is neither of the above,
         since EMS maps the flood, not the rivers and lakes
      0  not water

Writes data/yagi_emsr754_reference.npz (ref, landcover; uint8, the scene's shape) and
results/yagi_emsr754_reference.json (provenance and pixel counts).
"""
import hashlib
import io
import json
import os
import sys
import urllib.request
import zipfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from stratify_flood_s1 import STAC, read_onto

V = "/scratch/PBS_PROJECT/PBS_USER/vinuni"
URL = "https://rapidmapping.emergency.copernicus.eu/backend/EMSR754/AOI03/DEL_PRODUCT/EMSR754_AOI03_DEL_PRODUCT_v1.zip"
SHA256 = "1168add00c8d6bf70171d020d9f9677eb3b7974785ab6be3504acf2a41934492"
PREFIX = "EMSR754_AOI03_DEL_PRODUCT_"
TILE = 224


def layer(zf, name):
    g = json.loads(zf.read(f"{PREFIX}{name}_v1.json"))
    crs = g.get("crs", {}).get("properties", {}).get("name", "")
    if "CRS84" not in crs:
        sys.exit(f"{name}: coordinates in {crs!r}, expected CRS84 (longitude, latitude)")
    return g["features"]


def main():
    import rasterio
    from affine import Affine
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.warp import transform_bounds, transform_geom
    import planetary_computer
    import pystac_client

    meta = json.load(open(f"{V}/data/nv_yagi_2026-10-11.json"))
    h, w = meta["shape"]
    tr = Affine(*meta["transform"])

    os.makedirs(f"{V}/data/emsr754", exist_ok=True)
    zpath = f"{V}/data/emsr754/{os.path.basename(URL)}"
    if not os.path.exists(zpath):
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (research data download)"})
        with urllib.request.urlopen(req, timeout=300) as r:
            open(zpath, "wb").write(r.read())
    blob = open(zpath, "rb").read()
    sha = hashlib.sha256(blob).hexdigest()
    if sha != SHA256:
        sys.exit(f"{zpath}: SHA-256 {sha}, expected {SHA256}")
    zf = zipfile.ZipFile(io.BytesIO(blob))

    def draw(features):
        shapes = [(transform_geom("OGC:CRS84", meta["crs"], f["geometry"]), 1) for f in features]
        if not shapes:
            return np.zeros((h, w), bool)
        return rasterize(shapes, out_shape=(h, w), transform=tr, fill=0, all_touched=False, dtype="uint8") == 1

    aoi = layer(zf, "areaOfInterestA")
    foot = layer(zf, "imageFootprintA")
    obs = layer(zf, "observedEventA")
    image2 = [f for f in foot if f["properties"].get("obj_type") == "Image Footprint"
              and f["properties"].get("or_src_id") == 2]
    unanalysed = [f for f in foot if f["properties"].get("obj_type") == "Not Analysed"]
    flooded = [f for f in obs if f["properties"].get("notation") == "Flooded area"]
    trace = [f for f in obs if f["properties"].get("notation") == "Flood trace"]
    if len(aoi) != 1 or len(image2) != 1 or not flooded:
        sys.exit(f"unexpected layers: {len(aoi)} areas, {len(image2)} WorldView-2 footprints, {len(flooded)} floods")
    other = sorted({f["properties"].get("notation") for f in obs} - {"Flooded area", "Flood trace"})
    if other:
        sys.exit(f"observed event layer holds other kinds: {other}")
    analysed = draw(aoi) & draw(image2) & ~draw(unanalysed)

    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    bbox = transform_bounds(meta["crs"], "EPSG:4326", tr.c, tr.f + tr.e * h, tr.c + tr.a * w, tr.f, densify_pts=21)
    wc = list(cat.search(collections=["esa-worldcover"], bbox=bbox, datetime="2021-01-01/2021-12-31").items())
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2"):
        lc = read_onto(wc, "map", meta["crs"], tr, w, h, Resampling.nearest, np.uint8, 0)

    ref = np.zeros((h, w), np.uint8)
    ref[lc == 80] = 2
    ref[draw(trace)] = 3
    ref[draw(flooded)] = 1
    ref[~analysed] = 255
    scored = np.zeros((h, w), bool)
    for i in range(0, h - TILE + 1, TILE):
        for j in range(0, w - TILE + 1, TILE):
            scored[i:i + TILE, j:j + TILE] = True

    def counts(m):
        return {name: int(((ref == c) & m).sum()) for name, c in
                (("not water", 0), ("flooded area", 1), ("permanent water", 2), ("flood trace", 3), ("outside", 255))}

    img = [f for f in zf.namelist() if f.endswith("_ORTHO.tif")]
    out = {"product": URL, "sha256": sha, "activation": "EMSR754", "area": "AOI03 Hanoi", "version": 1,
           "post_event_image": "WorldView-2, 2024-09-14T03:44:09Z, 2.0 m (source table of the product)",
           "sentinel1_scene": "2024-09-12T22:51 UTC (data/nv_yagi_2026-10-11.json)",
           "features": {"flooded area": len(flooded), "flood trace": len(trace), "not analysed": len(unanalysed)},
           "worldcover": [it.id for it in wc], "codes": {"0": "not water", "1": "flooded area (water)",
                                                       "2": "WorldCover permanent water (water)",
                                                       "3": "flood trace (left out)", "255": "outside the analysed area"},
           "pixels_scene": counts(np.ones((h, w), bool)), "pixels_scored_tiles": counts(scored),
           "orthoimage_in_package": img}
    os.makedirs(f"{V}/code/results", exist_ok=True)
    np.savez_compressed(f"{V}/data/yagi_emsr754_reference.npz", ref=ref, landcover=lc)
    path = f"{V}/code/results/yagi_emsr754_reference.json"
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
