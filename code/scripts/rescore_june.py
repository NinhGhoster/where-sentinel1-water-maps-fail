"""Re-score every recovered June checkpoint and write the scores to JSON.

    python scripts/rescore_june.py --config <job config>      # run by scripts/rescore_job.pbs

The June runs printed their scores only to their logs; the paper may quote
only numbers read from files. For each checkpoint in results/

    <model>_flood_s1_s0_best.pt or <model>_flood_s1_best.pt
                                      in-distribution flood_s1 validation chips
    <model>_flood_s1_ood_s<seed>_best.pt  the held-out regions of the cross-region split
    <model>_dfc_s<seed>_best.pt       DFC2020 validation chips (water, class 10)

this computes the dataset-level water IoU and F1 at a 0.5 threshold, exactly
as the June training loop computed its selection metric (global_iou in
src/train.py: true positives, false positives and false negatives summed over
every pixel of every chip). Writes results/june_rescored.json.
"""
import argparse
import json
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from build import build_model
from metrics import scores_from_counts


@torch.no_grad()
def counts(model, loader, xyfn, dev):
    tp = fp = fn = chips = 0
    for s in loader:
        x, y = xyfn(s)
        p = torch.sigmoid(model(x.to(dev))) > 0.5
        yb = y.to(dev).bool()
        tp += int((p & yb).sum())
        fp += int((p & ~yb).sum())
        fn += int((~p & yb).sum())
        chips += x.shape[0]
    return tp, fp, fn, chips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rdir = cfg["paths"]["results"]
    from datasets import dfc_loaders, flood_s1_loaders, flood_s1_ood_loaders, to_xy_dfc, to_xy_flood

    def june_flood(sample):
        """The June reading of the Kuro Siwo reference, kept here only to reproduce June's scores:
        every value of 1 or more is water, the invalid pixels (3) among them (the defect found on
        2026-11-12; to_xy_flood now leaves them out)."""
        x, _, _ = to_xy_flood(sample)
        m = sample["mask"].float()
        return x, ((m.unsqueeze(1) if m.ndim == 3 else m) >= 1).float()

    tasks = {   # data -> (evaluation loader, xy function, checkpoint names to try per seed)
        "flood_s1": (lambda: flood_s1_loaders(cfg["paths"]["flood_s1"], batch=16)[1], june_flood,
                     lambda m: [(0, f"{m}_flood_s1_s0_best.pt"), (None, f"{m}_flood_s1_best.pt")]),
        "flood_s1_ood": (lambda: flood_s1_ood_loaders(cfg["paths"]["flood_s1"], batch=16)[1], june_flood,
                         lambda m: [(s, f"{m}_flood_s1_ood_s{s}_best.pt") for s in cfg["seeds"]]),
        "dfc": (lambda: dfc_loaders(cfg["paths"]["dfc"], batch=16)[1], to_xy_dfc,
                lambda m: [(s, f"{m}_dfc_s{s}_best.pt") for s in cfg["seeds"]]),
    }
    out = {"metric": "dataset-level water IoU and F1, threshold 0.5 (as train.py global_iou)", "runs": []}
    for data, (make_loader, xyfn, names) in tasks.items():
        loader = None
        for model_name in cfg["models"]:
            for seed, fname in names(model_name):
                ckpt = os.path.join(rdir, fname)
                if not os.path.exists(ckpt):
                    continue
                if loader is None:
                    loader = make_loader()
                model = build_model(cfg, model_name, cfg["train"]["in_channels"], 1, for_loading=True)
                model.load_state_dict(torch.load(ckpt, map_location=dev))
                tp, fp, fn, chips = counts(model.to(dev).eval(), loader, xyfn, dev)
                run = dict(model=model_name, data=data, seed=seed, checkpoint=fname, chips=chips,
                           **scores_from_counts(tp, fp, fn))
                out["runs"].append(run)
                print(f"{data:13s} {model_name:20s} seed {seed}: IoU {run['iou']:.4f} ({chips} chips)", flush=True)
    path = os.path.join(rdir, "june_rescored.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}: {len(out['runs'])} checkpoints")


if __name__ == "__main__":
    main()
