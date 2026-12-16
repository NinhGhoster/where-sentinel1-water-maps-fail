"""Fit the two classical water rules on the training events (PREREGISTRATION.md, 2026-12-15).

    python scripts/fit_classical.py --config <job config>        # CPU; flood_s1 unpacked

Reads every chip of the 15 training events of the event-held-out split
(src/splits.py): the training chips fit each rule's parameters for VV and for VH
(src/classical.py: the threshold maximising the pooled IoU of water, exactly, over
the bin edges), and the validation chips choose the polarisation, the one with the
higher validation IoU, as validation chose the networks' epoch. The held-out events
are not read. Writes results/classical_fit.json: per rule and polarisation the
parameters with their training and validation IoU, and the chosen polarisation;
scripts/eval_stratified.py --rules then scores the chosen rules on the held-out
events, and scripts/yagi_emsr754_eval.py applies the threshold rule to the Typhoon
Yagi scene.
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import classical as C


def accumulate(ds):
    h = C.Histograms()
    for k in range(len(ds)):
        s = ds[k]
        img = s["image"].numpy()                      # [time: SL1, MS1][VV, VH][H, W], linear power
        if img.ndim != 4 or img.shape[:2] != (2, 2):
            sys.exit(f"chip {k}: image of shape {img.shape}, expected (2, 2, H, W) (SL1, MS1; VV, VH)")
        ref = s["mask"].numpy()
        if ref.ndim == 3:
            ref = ref[0]
        if ((ref < 0) | (ref > 3)).any():
            sys.exit(f"chip {k}: reference values {np.unique(ref).tolist()} outside 0 to 3")
        h.add(img[0], img[1], ref)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    root, rdir = cfg["paths"]["flood_s1"], cfg["paths"]["results"]
    from datasets import ItemsDataset
    from splits import event_split
    sp = event_split(json.load(open(os.path.join(root, "ood_split.json"))))
    train, val = ItemsDataset(root, sp["train"]), ItemsDataset(root, sp["val"])
    print(f"{len(train)} training and {len(val)} validation chips of the training events", flush=True)
    ht, hv = accumulate(train), accumulate(val)
    fitted = C.fit(ht)
    out = {"what": "classical water rules fitted on the training chips, polarisation chosen on validation "
                   "(PREREGISTRATION.md, 2026-12-15)",
           "chips": {"train": len(train), "val": len(val)},
           "valid_pixels": {"train": int(ht.post[0].sum()), "val": int(hv.post[0].sum())},
           "water_pixels": {"train": int(ht.post[0, 1].sum()), "val": int(hv.post[0, 1].sum())},
           "pre_event_image": "SL1", "floor_linear": C.FLOOR,
           "edges_db": {"threshold": [float(C.POST_EDGES[0]), float(C.POST_EDGES[-1]), 0.1],
                        "change_post": [float(C.CHANGE_POST_EDGES[0]), float(C.CHANGE_POST_EDGES[-1]), 0.25],
                        "change_diff": [float(C.CHANGE_DIFF_EDGES[0]), float(C.CHANGE_DIFF_EDGES[-1]), 0.25]},
           "rules": {}}
    for rule, per_band in fitted.items():
        for band, p in per_band.items():
            tp, fp, fn = C.score_hist(rule, band, p, hv)
            p["val_iou"] = float(C.iou(tp, fp, fn))
            p["val_counts"] = {"tp": tp, "fp": fp, "fn": fn}
        chosen = max(per_band, key=lambda b: per_band[b]["val_iou"])
        out["rules"][rule] = {"bands": per_band, "chosen_band": chosen,
                              "params": {k: v for k, v in per_band[chosen].items() if k.endswith("_db")}}
        print(f"{rule}: " + "; ".join(f"{b} {v}" for b, v in per_band.items()) + f" -> {chosen}", flush=True)
    path = os.path.join(rdir, "classical_fit.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
