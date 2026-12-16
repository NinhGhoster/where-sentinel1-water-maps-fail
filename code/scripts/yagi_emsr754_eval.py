"""Score every held-out-event network on the Typhoon Yagi scene against Copernicus EMS
EMSR754, unfiltered and with its speckle matched to the training chips
(PREREGISTRATION.md, 2026-12-15).

    python scripts/yagi_emsr754_eval.py --config <job config>        # CPU (normal queue)

Every network of the event-held-out runs with a checkpoint (results/<model>_
cb_flood_events_s<seed>_best.pt) is applied, without retraining, to the scene as
the deployment check applied it (scripts/nv_case_study.py): tiles of 224 pixels,
linear power, each tile standardised on its own, water where the probability is
above 0.5, only whole tiles scored. Two versions of the scene: as fetched, and
after the boxcar filter whose window scripts/speckle_stats.py chose
(results/speckle_stats.json, chosen_k) before any of this ran. The threshold rule
fitted on the training events (results/classical_fit.json) is applied to both too.

Scores, within the whole tiles and the analysed area of the reference
(scripts/yagi_reference.py; water = flooded area or permanent water, flood traces
left out): IoU, F1, precision, recall and false alarm rate (the share of non-water
pixels mapped as water), pooled and per WorldCover group (src/strata.py); the
recall of the flooded area alone; the share of flood traces mapped as water; and
the share of the scored tiles mapped as water, the deployment check's measure.
Writes results/yagi_emsr754_eval.json and, for figures, the seed-0 probability maps
of every network (code/results/yagi_emsr754_maps_s0.npz, float16).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import classical as C
import speckle as S
from build import build_model
from strata import WORLDCOVER_GROUPS

V = "/scratch/PBS_PROJECT/PBS_USER/vinuni"
TILE = 224


def counts(pred, water, region):
    p, t = pred[region], water[region]
    tp = int((p & t).sum()); fp = int((p & ~t).sum()); fn = int((~p & t).sum()); tn = int((~p & ~t).sum())
    r = lambda a, b: a / b if b else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "pixels": tp + fp + fn + tn, "water_pixels": tp + fn,
            "iou": r(tp, tp + fp + fn), "f1": r(2 * tp, 2 * tp + fp + fn), "precision": r(tp, tp + fp),
            "recall": r(tp, tp + fn), "false_alarm_rate": r(fp, fp + tn)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--scene", default=f"{V}/data/nv_yagi_2026-10-11.npz")
    ap.add_argument("--reference", default=f"{V}/data/yagi_emsr754_reference.npz")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    rdir = cfg["paths"]["results"]
    torch.set_num_threads(int(os.environ.get("PBS_NCPUS", "4")))

    k = json.load(open(os.path.join(rdir, "speckle_stats.json")))["chosen_k"]
    fit = json.load(open(os.path.join(rdir, "classical_fit.json")))["rules"]["threshold"]
    d = np.load(args.scene)
    raw = np.stack([d["vv"], d["vh"]]).astype(np.float64)
    R = np.load(args.reference)
    ref, lc = R["ref"], R["landcover"]
    H, W = ref.shape
    if raw.shape[1:] != (H, W):
        sys.exit(f"scene {raw.shape[1:]} and reference {(H, W)} differ")
    tiles = [(i, j) for i in range(0, H - TILE + 1, TILE) for j in range(0, W - TILE + 1, TILE)]
    whole = np.zeros((H, W), bool)
    for i, j in tiles:
        whole[i:i + TILE, j:j + TILE] = True
    region = whole & (ref != 255) & (ref != 3)            # analysed, not a flood trace
    water = (ref == 1) | (ref == 2)
    versions = {"unfiltered": raw}
    if k > 1:
        versions[f"boxcar {k}"] = np.stack([S.boxcar(b, k) for b in raw])

    def score(pred):
        out = {"all": counts(pred, water, region)}
        for g, codes in WORLDCOVER_GROUPS.items():
            out[g] = counts(pred, water, region & np.isin(lc, codes))
        fl, tr_ = whole & (ref == 1), whole & (ref == 3)
        out["flooded area recall"] = float(pred[fl].mean()) if fl.any() else None
        out["flood traces mapped as water"] = float(pred[tr_].mean()) if tr_.any() else None
        out["share of scored tiles mapped as water"] = float(pred[whole].mean())
        return out

    res = {"what": "Typhoon Yagi scene against EMSR754 (PREREGISTRATION.md, 2026-12-15)", "boxcar_k": k,
           "tiles": len(tiles), "region_pixels": int(region.sum()), "water_pixels": int((water & region).sum()),
           "versions": list(versions), "networks": {}, "threshold": {}}
    for v, x in versions.items():
        pred = C.predict("threshold", fit["chosen_band"], fit["params"], x)
        res["threshold"][v] = {"band": fit["chosen_band"], "params": fit["params"], "scores": score(pred & whole)}
        print(f"threshold {v}: IoU {res['threshold'][v]['scores']['all']['iou']}", flush=True)

    maps = {}
    for name in cfg["models"]:
        for seed in cfg["seeds"]:
            ckpt = os.path.join(rdir, f"{name}_cb_flood_events_s{seed}_best.pt")
            if not os.path.exists(ckpt):
                print(f"skip {name} seed {seed}: no checkpoint", flush=True)
                continue
            model = build_model(cfg, name, 2, 1, for_loading=True)
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.eval()
            entry = {}
            for v, x in versions.items():
                prob = np.full((H, W), np.nan, np.float32)
                with torch.no_grad():
                    for i, j in tiles:                     # as nv_case_study.py and datasets.to_xy_flood
                        t = torch.nan_to_num(torch.tensor(x[:, i:i + TILE, j:j + TILE]).float(), nan=0.0)
                        mu = t.mean((-2, -1), keepdim=True); sd = t.std((-2, -1), keepdim=True) + 1e-6
                        t = ((t - mu) / sd).clamp(-3, 3).unsqueeze(0)
                        prob[i:i + TILE, j:j + TILE] = torch.sigmoid(model(t))[0, 0].numpy()
                pred = np.nan_to_num(prob, nan=0.0) > 0.5
                entry[v] = score(pred)
                if seed == 0:
                    maps[f"{name}|{v}"] = prob.astype(np.float16)
                print(f"{name} seed {seed} {v}: IoU {entry[v]['all']['iou']:.3f}, false alarm rate "
                      f"{entry[v]['all']['false_alarm_rate']:.3f}, water share "
                      f"{entry[v]['share of scored tiles mapped as water']:.3f}", flush=True)
            res["networks"].setdefault(name, {})[str(seed)] = entry
    path = os.path.join(rdir, "yagi_emsr754_eval.json")
    json.dump(res, open(path, "w"), indent=1)
    np.savez_compressed(os.path.join(rdir, "yagi_emsr754_maps_s0.npz"), **{kk.replace("|", "__"): m for kk, m in maps.items()})
    print("wrote", path)


if __name__ == "__main__":
    main()
