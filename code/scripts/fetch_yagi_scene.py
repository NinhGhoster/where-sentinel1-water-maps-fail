"""Fetch the Typhoon Yagi scene over Hanoi and the Red River Delta, with its
provenance recorded (the June copy, data/nv_yagi.npz, kept only the pixels).

    python scripts/fetch_yagi_scene.py          # on a node with internet (copyq)

Searches Microsoft Planetary Computer's sentinel-1-rtc collection (radiometric
terrain-corrected gamma0, linear power, 10 m) for scenes covering BBOX between
DATES, takes the acquisition closest to TARGET, reads VV and VH over BBOX in
the item's own grid, and writes

    data/nv_yagi_2026-10-11.npz    vv, vh (float32, linear), as the June file
    data/nv_yagi_2026-10-11.json   item id, time, platform, orbit, bbox, CRS,
                                   transform, shape, and how it compares with
                                   the June array if the shapes agree
"""
import json
import os
from datetime import datetime, timezone

import numpy as np

V = "/scratch/PBS_PROJECT/PBS_USER/vinuni/data"
BBOX = (105.70, 20.90, 105.97, 21.15)        # lon/lat: Hanoi and the Red River around it
DATES = "2024-09-08/2024-09-16"
TARGET = datetime(2024, 9, 12, tzinfo=timezone.utc)
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def main():
    import planetary_computer
    import pystac_client
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    items = list(cat.search(collections=["sentinel-1-rtc"], bbox=BBOX, datetime=DATES).items())
    print(f"{len(items)} sentinel-1-rtc items over the box in {DATES}:")
    for it in items:
        print(f"  {it.id}  {it.datetime}  {it.properties.get('sat:orbit_state')}  "
              f"{it.properties.get('platform')}")
    full = []
    for it in items:                                   # keep scenes that cover the whole box
        lo, la, hi, ha = it.bbox
        if lo <= BBOX[0] and la <= BBOX[1] and hi >= BBOX[2] and ha >= BBOX[3]:
            full.append(it)
    if not full:
        raise SystemExit("no scene covers the whole box; widen DATES or shrink BBOX")
    it = min(full, key=lambda i: abs((i.datetime - TARGET).total_seconds()))
    print(f"chosen: {it.id} ({it.datetime})")

    bands, meta = {}, {}
    for pol in ("vv", "vh"):
        with rasterio.open(it.assets[pol].href) as src:
            b = transform_bounds("EPSG:4326", src.crs, *BBOX, densify_pts=21)
            win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
            a = src.read(1, window=win).astype(np.float32)
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
            bands[pol] = a
            meta = {"crs": str(src.crs), "transform": list(src.window_transform(win))[:6],
                    "shape": list(a.shape), "nodata": src.nodata}
    out = os.path.join(V, "nv_yagi_2026-10-11")
    np.savez_compressed(out + ".npz", vv=bands["vv"], vh=bands["vh"])
    record = {"collection": "sentinel-1-rtc", "item": it.id, "datetime": str(it.datetime),
              "platform": it.properties.get("platform"), "orbit_state": it.properties.get("sat:orbit_state"),
              "relative_orbit": it.properties.get("sat:relative_orbit"), "bbox_lonlat": BBOX,
              "search_dates": DATES, "units": "gamma0, linear power (Planetary Computer sentinel-1-rtc)",
              **meta}
    june = os.path.join(V, "nv_yagi.npz")
    if os.path.exists(june):
        j = np.load(june)
        record["june_shape"] = list(j["vv"].shape)
        if j["vv"].shape == bands["vv"].shape:
            a, b = j["vv"].ravel(), bands["vv"].ravel()
            ok = np.isfinite(a) & np.isfinite(b)
            record["june_vv_correlation"] = float(np.corrcoef(a[ok], b[ok])[0, 1])
            record["june_vv_identical"] = bool(np.array_equal(a[ok], b[ok]))
    json.dump(record, open(out + ".json", "w"), indent=1)
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
