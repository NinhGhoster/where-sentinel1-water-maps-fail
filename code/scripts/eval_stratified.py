"""Score the cross-region models by land cover and terrain.

    python scripts/eval_stratified.py                 # every model x seed with a checkpoint
    python scripts/eval_stratified.py --model foundation_fullft --seed 0
    python scripts/eval_stratified.py --data cb_flood_events --by-event        # added 2026-12-15
    python scripts/eval_stratified.py --data cb_flood_events --rules results/classical_fit.json

Uses the checkpoints the cross-region runs saved
(results/<model>_<data>_s<seed>_best.pt, data = flood_s1_ood for the June runs
or cb_flood_events for the clean retraining) and the strata written by
stratify_flood_s1.py. Water pixels are counted per stratum (WorldCover group,
steep or gentle slope, all) and summed over every held-out chip, so each score
is a dataset-level IoU or F1 within that setting; "event <id>" strata hold the
chips of one held-out flood event (the split's "regions" are Kuro Siwo
events, the first part of each chip's path), a descriptive breakdown with no
hypothesis attached. The "all"
stratum repeats the June selection metric. Writes
results/<model>_<data>_s<seed>_strata.json with the counts, the scores
and each stratum's pixel and water-pixel totals. Kuro Siwo's invalid pixels
(reference value 3) are left out of every count (PREREGISTRATION.md,
2026-11-16): a stratum's pixels are those that remain, and invalid_pixels
those left out.

Added on 2026-12-15 (PREREGISTRATION.md, amendment of that day), neither changing
the scores above:
  --by-event   also counts every setting within each event ("event <id> | <setting>")
               and writes results/<tag>_strata_by_event.json instead, leaving the
               _strata.json files as they are; the event-level uncertainty
               (scripts/event_uncertainty.py) reads these files and checks their
               event and setting totals against the _strata.json files.
  --rules F    scores the classical rules fitted by scripts/fit_classical.py (F, each
               with its chosen polarisation) instead of networks, from the chips'
               pre-event (SL1) and post-event backscatter, and writes
               results/<rule>_<data>_strata.json (with --by-event, _strata_by_event.json).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from build import build_model
from metrics import binary_counts, scores_from_counts
from strata import strata_masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--model")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--data", default="flood_s1_ood", choices=("flood_s1_ood", "cb_flood_events"),
                    help="whose checkpoints: the June runs or the clean retraining (same held-out chips)")
    ap.add_argument("--by-event", action="store_true",
                    help="also count each setting within each event; write *_strata_by_event.json")
    ap.add_argument("--rules", help="score the classical rules of this fit file instead of networks")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rdir, sdir, root = cfg["paths"]["results"], cfg["paths"]["flood_s1_strata"], cfg["paths"]["flood_s1"]
    steep = cfg["strata"]["steep_slope_deg"]
    suffix = "_strata_by_event.json" if args.by_event else "_strata.json"

    from datasets import OODFloodDataset, to_xy_flood, _flood_collate
    sp = json.load(open(os.path.join(root, "ood_split.json")))
    ds = OODFloodDataset(root, sp["test_regions"])
    manifest = json.load(open(os.path.join(sdir, "manifest.json")))
    strata = np.load(os.path.join(sdir, "strata.npz"))
    if len(manifest) != len(ds):
        sys.exit(f"strata cover {len(manifest)} chips, the held-out regions hold {len(ds)}; "
                 f"finish stratify_flood_s1.py")
    for k, (split, idx) in enumerate(ds.items):          # the strata must describe these chips
        m = manifest.get(str(k))
        key = str(ds.ds[split].files[idx])
        if m is None or (m["split"], m["index"], m["key"]) != (split, idx, key):
            sys.exit(f"strata manifest does not match held-out chip {k} ({split}, {idx}, {key}); "
                     f"re-run stratify_flood_s1.py")

    # the held-out flood event (Kuro Siwo event code) of each chip, in OODFloodDataset order
    event = [r for r in sp["test_regions"] for _ in sp["region_index"][r]]
    if len(event) != len(ds):
        sys.exit(f"{len(event)} event labels for {len(ds)} chips")

    def score(predict):
        """Counts per stratum over every held-out chip, for predict(sample) -> bool [H, W]."""
        acc, size = {}, {}
        for k in range(len(ds)):
            sample = _flood_collate([ds[k]])
            _, y, valid = to_xy_flood(sample)
            pred = predict(sample)
            target, ok = y[0, 0].bool(), valid[0, 0]      # ok: not one of Kuro Siwo's invalid pixels
            lc, slope = strata[f"lc_{k:05d}"], strata[f"slope_{k:05d}"]
            if lc.shape != tuple(target.shape) or tuple(pred.shape) != tuple(target.shape):
                sys.exit(f"chip {k}: strata {lc.shape}, map {tuple(pred.shape)} vs label {tuple(target.shape)}")
            masks = strata_masks(lc, slope, steep)
            if args.by_event:
                for s in list(masks):
                    if s != "all":
                        masks[f"event {event[k]} | {s}"] = masks[s]
            masks[f"event {event[k]}"] = masks["all"]     # descriptive: one held-out event
            for s, mask in masks.items():
                mt = torch.from_numpy(mask) & ok
                tp, fp, fn = binary_counts(pred, target, mt)
                a = acc.setdefault(s, [0, 0, 0])
                a[0] += tp; a[1] += fp; a[2] += fn
                n = size.setdefault(s, [0, 0, 0])
                n[0] += int(mt.sum()); n[1] += int((target & mt).sum()); n[2] += int(mask.sum()) - int(mt.sum())
        return {s: dict(scores_from_counts(*acc[s]), pixels=size[s][0], water_pixels=size[s][1],
                        invalid_pixels=size[s][2]) for s in acc}

    if args.rules:                                        # classical rules (src/classical.py)
        import classical as C
        fit = json.load(open(args.rules))
        for rule, r in fit["rules"].items():
            band, params = r["chosen_band"], r["params"]

            def predict(sample, rule=rule, band=band, params=params):
                img = sample["image"][0].numpy()          # [SL1, MS1][VV, VH][H, W], linear power
                return torch.from_numpy(C.predict(rule, band, params, img[1], img[0]))

            out = {"model": rule, "rule": rule, "band": band, "params": params, "fit": os.path.basename(args.rules),
                   "chips": len(ds), "steep_slope_deg": steep, "strata": score(predict)}
            path = os.path.join(rdir, f"{rule}_{args.data}{suffix}")
            json.dump(out, open(path, "w"), indent=1)
            print(f"wrote {path}: all IoU {out['strata']['all']['iou']}, built-up IoU "
                  f"{out['strata']['built-up']['iou']}", flush=True)
        return

    models = [args.model] if args.model else list(cfg["models"])
    seeds = [args.seed] if args.seed is not None else cfg["seeds"]
    for name in models:
        for seed in seeds:
            tag = f"{name}_{args.data}_s{seed}"
            ckpt = os.path.join(rdir, f"{tag}_best.pt")
            if not os.path.exists(ckpt):
                print(f"skip {tag}: no checkpoint", flush=True)
                continue
            model = build_model(cfg, name, cfg["train"]["in_channels"], 1, for_loading=True)
            model.load_state_dict(torch.load(ckpt, map_location=dev))
            model = model.to(dev).eval()

            def predict(sample, model=model):
                x, _, _ = to_xy_flood(sample)
                return (torch.sigmoid(model(x.to(dev))) > 0.5)[0, 0].cpu()

            with torch.no_grad():
                st = score(predict)
            out = {"model": name, "seed": seed, "checkpoint": os.path.basename(ckpt), "chips": len(ds),
                   "steep_slope_deg": steep, "strata": st}
            path = os.path.join(rdir, f"{tag}{suffix}")
            json.dump(out, open(path, "w"), indent=1)
            print(f"wrote {path}: all IoU {out['strata']['all']['iou']}, built-up IoU "
                  f"{out['strata']['built-up']['iou']}", flush=True)


if __name__ == "__main__":
    main()
