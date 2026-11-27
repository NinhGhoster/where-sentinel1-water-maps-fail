"""Example held-out chips by setting, with the maps of three networks, for the
paper's figure of examples.

    python scripts/example_chips.py --config <job config>     # on the PBS cluster, CPU, after stratify_flood_s1.py

The rule was fixed before this ran (PREREGISTRATION.md, amendment of 2026-11-11).
For each of the four settings H5 names, in the order built-up, steep, cropland,
grass and shrub: among the held-out chips in which reference water covers at
most half of the pixels, the chip with the most reference water pixels inside
that setting; the earlier chip wins a tie, and a chip already chosen is passed
over. The choice reads the reference and the strata (stratify_flood_s1.py) only.
Reference water is label value 1 (permanent water) or 2 (flood). Value 3 marks
Kuro Siwo's invalid pixels: they are neither water nor land, are kept in the
reference array so that the figure can show them, and are left out of the
counts and scores written here (PREREGISTRATION.md, note of 2026-11-12; the
first run of this script stopped on finding them). Each chosen chip is then
mapped, in float32, by the baseline, the priors control and the MoCo network of
seed 0 (results/<model>_cb_flood_events_s0_best.pt), as eval_stratified.py maps
it. Writes results/examples_by_setting.npz (for chip i: the post-event image vv_i
and vh_i in linear power, the reference ref_i, land cover lc_i, slope_i, the
setting's mask setting_i and each network's water probability prob_<model>_i)
and results/examples_by_setting.json (which chips and why, and each map's pixel
counts and scores on the chip and inside the setting).
"""
import argparse
import collections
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

SETTINGS = ("built-up", "steep", "cropland", "grass and shrub")       # H5's strata, in the amendment's order
NETWORKS = ("baseline_unet", "control_scratch", "foundation_fullft")
MAX_WATER_SHARE = 0.5
INVALID = 3                                                           # Kuro Siwo: "Invalid pixels"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rdir, sdir, root = cfg["paths"]["results"], cfg["paths"]["flood_s1_strata"], cfg["paths"]["flood_s1"]
    steep = cfg["strata"]["steep_slope_deg"]

    from datasets import OODFloodDataset, to_xy_flood, _flood_collate
    sp = json.load(open(os.path.join(root, "ood_split.json")))
    ds = OODFloodDataset(root, sp["test_regions"])
    manifest = json.load(open(os.path.join(sdir, "manifest.json")))
    strata = np.load(os.path.join(sdir, "strata.npz"))
    if len(manifest) != len(ds):
        sys.exit(f"strata cover {len(manifest)} chips, the held-out events hold {len(ds)}")
    for k, (split, idx) in enumerate(ds.items):          # the strata must describe these chips
        m = manifest.get(str(k))
        if m is None or (m["split"], m["index"], m["key"]) != (split, idx, str(ds.ds[split].files[idx])):
            sys.exit(f"strata manifest does not match held-out chip {k} ({split}, {idx}); re-run stratify_flood_s1.py")
    event = [r for r in sp["test_regions"] for _ in sp["region_index"][r]]

    def setting_masks(k):
        m = strata_masks(strata[f"lc_{k:05d}"], strata[f"slope_{k:05d}"], steep)
        return {"built-up": m["built-up"], "steep": m[f"steep (slope >= {steep:g} deg)"],
                "cropland": m["cropland"], "grass and shrub": m["grass and shrub"]}

    # one pass over the reference: the water share of each chip and its water pixels in each setting
    water_share, in_setting, values = [], [], collections.Counter()
    for k in range(len(ds)):
        ref = ds[k]["mask"].numpy().squeeze()
        values.update(dict(zip(*(a.tolist() for a in np.unique(ref, return_counts=True)))))
        masks = setting_masks(k)
        if ref.shape != masks["built-up"].shape:
            sys.exit(f"chip {k}: strata {masks['built-up'].shape} vs label {ref.shape}")
        water = (ref == 1) | (ref == 2)
        water_share.append(float(water.mean()))
        in_setting.append({s: int((water & masks[s]).sum()) for s in SETTINGS})
    if set(values) - {0, 1, 2, INVALID}:
        sys.exit(f"the reference holds values other than 0, 1, 2 and 3: {dict(values)}")

    chosen, ranking = {}, {}
    for s in SETTINGS:
        ok = [k for k in range(len(ds)) if water_share[k] <= MAX_WATER_SHARE and k not in chosen.values()]
        order = sorted(ok, key=lambda k: (-in_setting[k][s], k))
        chosen[s], ranking[s] = order[0], [[k, in_setting[k][s]] for k in order[:4]]

    arrays, info, xs, labels = {}, {}, {}, {}
    for i, (s, k) in enumerate(chosen.items()):
        sample = _flood_collate([ds[k]])
        raw = sample["image"][0].float()                 # [time, channel, H, W]: pre-event then post-event; VV, VH
        post = raw[-1] if raw.ndim == 4 else raw
        ref = sample["mask"][0].numpy().squeeze().astype(np.uint8)
        masks = setting_masks(k)
        xs[s], _, _ = to_xy_flood(sample)
        labels[s] = torch.from_numpy(ref)
        arrays.update({f"vv_{i}": post[0].numpy(), f"vh_{i}": post[1].numpy(), f"ref_{i}": ref,
                       f"lc_{i}": strata[f"lc_{k:05d}"], f"slope_{i}": strata[f"slope_{k:05d}"],
                       f"setting_{i}": masks[s]})
        m = manifest[str(k)]
        info[s] = {"i": i, "k": k, "event": event[k], "split": m["split"], "index": m["index"], "file": m["file"],
                   "centre_lonlat": m["centre_lonlat"], "ground_pixel_m": m["ground_pixel_m"],
                   "pixels": int(ref.size), "water_pixels": int(((ref == 1) | (ref == 2)).sum()),
                   "invalid_pixels": int((ref == INVALID).sum()), "water_share": water_share[k],
                   "setting_pixels": int(masks[s].sum()), "setting_water_pixels": in_setting[k][s],
                   "setting_invalid_pixels": int((masks[s] & (ref == INVALID)).sum()),
                   "ranking": ranking[s], "maps": {}}
        print(f"{s:16s} chip {k:4d} (event {event[k]}): {in_setting[k][s]} water pixels in the setting, "
              f"water share {water_share[k]:.3f}, {info[s]['invalid_pixels']} invalid pixels; next {ranking[s][1:]}",
              flush=True)

    for name in NETWORKS:
        ckpt = os.path.join(rdir, f"{name}_cb_flood_events_s{args.seed}_best.pt")
        model = build_model(cfg, name, cfg["train"]["in_channels"], 1, for_loading=True)
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        model = model.to(dev).eval()
        with torch.no_grad():
            for s in SETTINGS:
                i = info[s]["i"]
                prob = torch.sigmoid(model(xs[s].to(dev)))[0, 0].float().cpu()
                pred = prob > 0.5
                water, valid = (labels[s] == 1) | (labels[s] == 2), labels[s] != INVALID
                arrays[f"prob_{name}_{i}"] = prob.numpy()
                inside = torch.from_numpy(arrays[f"setting_{i}"]) & valid
                info[s]["maps"][name] = {"chip": scores_from_counts(*binary_counts(pred, water, valid)),
                                         "in_setting": scores_from_counts(*binary_counts(pred, water, inside))}
                print(f"  {name:18s} {s:16s} IoU {info[s]['maps'][name]['chip']['iou']}, in the setting "
                      f"{info[s]['maps'][name]['in_setting']['iou']}", flush=True)

    np.savez_compressed(os.path.join(rdir, "examples_by_setting.npz"), **arrays)
    out = {"rule": "per setting, the held-out chip with the most reference water pixels inside it among chips at most "
                   "half water; earlier chip in a tie; a chip already chosen is passed over (PREREGISTRATION.md, "
                   "2026-11-11); reference water is label 1 or 2, and label 3 (invalid) is left out of every count "
                   "and score",
           "settings": list(SETTINGS), "max_water_share": MAX_WATER_SHARE, "steep_slope_deg": steep,
           "seed": args.seed, "networks": list(NETWORKS), "device": dev, "held_out_chips": len(ds),
           "reference_values": {str(v): int(n) for v, n in sorted(values.items())}, "chips": info}
    path = os.path.join(rdir, "examples_by_setting.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
