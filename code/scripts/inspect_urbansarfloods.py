"""Inspect the downloaded UrbanSARFloods data before any training.

    python scripts/inspect_urbansarfloods.py --root <unpacked root>     # run by scripts/inspect_usf.pbs

Prints what the loader assumes, so it is checked rather than trusted: the
class folders and file counts, the format of the train/valid lists, each
band's range in sample chips, and each band's mean over non-flood, open-flood
and urban-flood pixels. Per Zhao et al. (2024, Sec. 3) the 8 bands are
pre-event intensity VV, VH; post-event intensity VV, VH (dB); then pre-event
and co-event coherence VV, VH (0 to 1). Post-event intensity should be
clearly darker than pre-event intensity over open-flood pixels. Send the
output back; config urbansarfloods.bands_checked is set from it.
"""
import argparse
import glob
import os
import sys

import numpy as np
import rasterio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from usf import _chip_id, _index


def stats(a):
    f = a[np.isfinite(a)]
    if f.size == 0:
        return "all NaN"
    return f"min {f.min():8.3f}  mean {f.mean():8.3f}  max {f.max():8.3f}  NaN {100 * (1 - f.size / a.size):5.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--per-class", type=int, default=20, help="chips sampled from each class folder")
    args = ap.parse_args()
    base = os.path.join(args.root, "urban_sar_floods")

    print("== class folders")
    for d in sorted(glob.glob(os.path.join(base, "*"))):
        if os.path.isdir(d):
            print(f"  {os.path.basename(d):10s} SAR {len(glob.glob(os.path.join(d, 'SAR', '*.tif'))):6d}"
                  f"   GT {len(glob.glob(os.path.join(d, 'GT', '*.tif'))):6d}")
    for lst in ("Train_dataset.txt", "Valid_dataset.txt"):
        p = os.path.join(base, lst)
        lines = [ln.strip() for ln in open(p) if ln.strip()] if os.path.exists(p) else []
        print(f"== {lst}: {len(lines)} lines; first three: {lines[:3]}")
    norm = os.path.join(base, "data_norm.txt")         # shipped with the archive; may name the bands
    if os.path.exists(norm):
        print("== data_norm.txt, verbatim:")
        print(open(norm).read())

    print("\n== sample chips (a fixed random draw from each class folder): per band, range and mean over each label")
    by_label = {}
    gts = _index(base, "GT")                            # labels end in _GT, images in _SAR
    rng = np.random.default_rng(0)
    for d in sorted(glob.glob(os.path.join(base, "0*"))):
        files = sorted(glob.glob(os.path.join(d, "SAR", "*.tif")))
        pick = sorted(rng.choice(len(files), size=min(args.per_class, len(files)), replace=False))
        for sar in (files[i] for i in pick):
            gt = gts[_chip_id(sar)]
            with rasterio.open(sar) as f:
                x = f.read().astype(np.float64)
                hdr = (f"{os.path.basename(d)}/{os.path.basename(sar)}: {f.count} bands, {f.dtypes[0]}, "
                       f"{f.width}x{f.height}, CRS {f.crs}, nodata {f.nodata}, descriptions {f.descriptions}")
            with rasterio.open(gt) as f:
                y = f.read(1)
            vals, cnt = np.unique(y, return_counts=True)
            print(hdr)
            print(f"   GT values {dict(zip(vals.tolist(), cnt.tolist()))}")
            for b in range(x.shape[0]):
                print(f"   band {b} (0-based): {stats(x[b])}")
                for lab in (0, 1, 2):
                    m = (y == lab) & np.isfinite(x[b])
                    if m.any():
                        by_label.setdefault((b, lab), []).append(x[b][m].mean())

    names = {0: "non-flood", 1: "open flood", 2: "urban flood"}
    print("\n== mean of each band over each label, across the sampled chips")
    for b in sorted({k[0] for k in by_label}):
        row = "  ".join(f"{names[lab]} {np.mean(by_label[(b, lab)]):8.3f}" if (b, lab) in by_label
                        else f"{names[lab]}      n/a" for lab in (0, 1, 2))
        print(f"   band {b}: {row}")

    print("\n== test scenes")
    for d in sorted(glob.glob(os.path.join(args.root, "testing_case_orig", "*"))):
        ev = os.path.basename(d)
        for kind in ("SAR", "GT"):
            hits = sorted(glob.glob(os.path.join(d, f"*_{kind}.tif")))   # names need not match the folder
            if len(hits) != 1:
                print(f"   {ev}: {len(hits)} *_{kind}.tif files")
                continue
            p = hits[0]
            with rasterio.open(p) as f:
                w = rasterio.windows.Window(f.width // 2, f.height // 2, min(1024, f.width // 2), min(1024, f.height // 2))
                a = f.read(1, window=w)
                extra = (f"values in a central window {np.unique(a).tolist()[:10]}" if kind == "GT"
                         else f"band 1 central window {stats(a.astype(np.float64))}")
                print(f"   {ev} {kind} ({os.path.basename(p)}): {f.count} bands, {f.width}x{f.height}, "
                      f"{f.dtypes[0]}, CRS {f.crs}, blocks {f.block_shapes[0]}, "
                      f"compression {f.compression}; {extra}")


if __name__ == "__main__":
    main()
