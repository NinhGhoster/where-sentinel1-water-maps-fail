"""Check that the UrbanSARFloods chips served from memory (usf.UrbanSARFloods,
cache=True) are the chips read from the files (cache=False): image and label
equal, bit for bit, for a fixed random sample of the validation chips.

    python scripts/check_usf_cache.py --config "$CFG"      # on the PBS cluster, after unpack_usf

Exits with an error at the first chip that differs.
"""
import argparse
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from usf import UrbanSARFloods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--input", default="post_intensity", help="urbansarfloods.inputs entry")
    ap.add_argument("--n", type=int, default=64, help="chips compared")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    root, bands = cfg["paths"]["urbansarfloods"], cfg["urbansarfloods"]["inputs"][args.input]["bands"]
    cached = UrbanSARFloods(root, "valid", bands, cache=True)
    files = UrbanSARFloods(root, "valid", bands)
    idx = np.random.default_rng(0).choice(len(files), size=min(args.n, len(files)), replace=False)
    for i in map(int, idx):
        a, b = cached[i], files[i]
        for k in ("image", "mask"):
            if a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k]):
                sys.exit(f"cache differs from the files at {files.items[i][0]} ({k})")
    print(f"cache check: {len(idx)} of {len(files)} validation chips ({args.input}) equal to the files, "
          f"image and label", flush=True)


if __name__ == "__main__":
    main()
