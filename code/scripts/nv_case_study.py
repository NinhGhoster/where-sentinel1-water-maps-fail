"""Northern Vietnam / Typhoon Yagi 2024 case study: run the event-held-out
foundation model and its random-init control (seed 0, or --seed; the chips are
Kuro Siwo, not Sen1Floods11) zero-shot on a real Sentinel-1 scene, and compare the
predicted water.

    python scripts/nv_case_study.py --config <job config>                      # June checkpoints
    python scripts/nv_case_study.py --config <job config> --data cb_flood_events  # clean retraining

Same computation as the June run (CPU, 224-pixel tiles, per-tile
standardisation; linear power input, as the training chips, unless --input-db
repeats the June mismatch of dB input). June printed the water fractions and wrote
results/fig_nv_yagi.png; reruns write results/nv_yagi_<tag>.json (the numbers
the paper may quote), results/nv_yagi_pred_<tag>.npz (both probability maps,
for the paper's figure) and results/fig_nv_yagi_<tag>.png, tag = <data>, plus
_db with --input-db and _s<seed> for a seed other than 0 (added 2026-10-14), leaving
June's files and seed 0's alone.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from foundation import build_seg_model
from models import build_unet

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/config.yaml")
ap.add_argument("--scene", default="/scratch/PBS_PROJECT/PBS_USER/vinuni/data/nv_yagi.npz")
ap.add_argument("--data", default="flood_s1_ood", choices=("flood_s1_ood", "cb_flood_events"),
                help="whose checkpoints: the June runs or the clean retraining")
ap.add_argument("--seed", type=int, default=0, help="seed of the two checkpoints (seed 0 keeps its file names)")
ap.add_argument("--input-db", action="store_true",
                help="convert to dB before standardising, as the June run did; a mismatch, because "
                     "the training chips (Kuro Siwo) are linear power. Only for reproducing June.")
args = ap.parse_args()
torch.set_num_threads(4)
cfg = yaml.safe_load(open(args.config)); dev = "cpu"
rdir = cfg["paths"]["results"]
ckpt = {m: f"{m}_{args.data}_s{args.seed}_best.pt" for m in ("foundation_fullft", "control_scratch")}
d = np.load(args.scene); vv, vh = d["vv"], d["vh"]
todb = lambda a: 10*np.log10(np.clip(a, 1e-4, None))
vvdb = todb(vv); H, W = vvdb.shape                      # dB only for the figure's backdrop
x = np.stack([vvdb, todb(vh)]) if args.input_db else np.stack([vv, vh]).astype(np.float32)
tag = args.data + ("_db" if args.input_db else "") + (f"_s{args.seed}" if args.seed else "")
def load(name):
    mc = cfg["models"][name]
    m = build_seg_model(pretrained=False, in_channels=2) if mc.get("arch")=="foundation" else build_unet(mc, in_channels=2)
    m.load_state_dict(torch.load(f"{rdir}/{ckpt[name]}", map_location=dev)); return m.to(dev).eval()
fnd, ctl = load("foundation_fullft"), load("control_scratch")
C = 224; pf = np.full((H, W), np.nan); pc_ = np.full((H, W), np.nan)
with torch.no_grad():
    for i in range(0, H-C+1, C):
        for j in range(0, W-C+1, C):
            t = torch.nan_to_num(torch.tensor(x[:, i:i+C, j:j+C]).float(), nan=0.0)   # as to_xy_flood
            mu = t.mean((-2,-1), keepdim=True); sd = t.std((-2,-1), keepdim=True)+1e-6
            t = ((t-mu)/sd).clamp(-3, 3).unsqueeze(0)
            pf[i:i+C, j:j+C] = torch.sigmoid(fnd(t))[0,0].numpy()
            pc_[i:i+C, j:j+C] = torch.sigmoid(ctl(t))[0,0].numpy()
scored = np.isfinite(pf)                        # whole tiles only; the margin is not scored
frac = {"foundation_fullft": float((pf[scored] > 0.5).mean()), "control_scratch": float((pc_[scored] > 0.5).mean())}
tiles = [(i, j) for i in range(0, H-C+1, C) for j in range(0, W-C+1, C)]
per_tile = {k: [float((p[i:i+C, j:j+C] > 0.5).mean()) for i, j in tiles]
            for k, p in (("foundation_fullft", pf), ("control_scratch", pc_))}
tile_counts = {k: {"tiles": len(v), "over_90pct_water": sum(f > 0.9 for f in v),
                   "under_10pct_water": sum(f < 0.1 for f in v)} for k, v in per_tile.items()}
print("tiles over 90% / under 10% water:", {k: (v["over_90pct_water"], v["under_10pct_water"]) for k, v in tile_counts.items()})
# June printed np.nanmean(p > 0.5): the boolean array has no NaN, so the unscored margin counted as dry
whole = {"foundation_fullft": float((pf > 0.5).mean()), "control_scratch": float((pc_ > 0.5).mean())}
print("water frac of scored pixels: foundation", round(frac["foundation_fullft"], 3),
      "control", round(frac["control_scratch"], 3), "| of the whole array (June):",
      round(whole["foundation_fullft"], 3), round(whole["control_scratch"], 3))
json.dump({"scene": os.path.basename(args.scene), "shape": [H, W], "tile": C, "data": args.data, "seed": args.seed,
           "input": ("dB, then per-tile standardisation (the June mismatch)" if args.input_db else
                     "linear power, per-tile standardisation, as the training chips"),
           "pixels_scored": int(scored.sum()),
           "metric": "fraction of scored pixels predicted water (probability > 0.5)",
           "checkpoints": ckpt, "water_fraction": frac,
           "water_fraction_of_whole_array": whole,
           "whole_array_note": "June's computation: the unscored margin (beyond whole 224-pixel tiles) counted as not water",
           "tile_counts": tile_counts, "tile_water_fraction": per_tile, "tile_origins": tiles},
          open(f"{rdir}/nv_yagi_{tag}.json", "w"), indent=1)
np.savez_compressed(f"{rdir}/nv_yagi_pred_{tag}.npz", foundation=pf.astype(np.float16),
                    control=pc_.astype(np.float16))
fig, ax = plt.subplots(1, 3, figsize=(15, 5.6))
ax[0].imshow(vvdb, cmap="gray", vmin=-25, vmax=5); ax[0].set_title("Sentinel-1 VV (dB)\nN. Vietnam, Typhoon Yagi, 2024-09-12")
for a, p, t in [(ax[1], pf, "Foundation (S1-pretrained)"), (ax[2], pc_, "Control (random init)")]:
    a.imshow(vvdb, cmap="gray", vmin=-25, vmax=5); a.imshow(np.where(p>0.5, 1, np.nan), cmap="cool", alpha=0.65, vmin=0, vmax=1)
    a.set_title(t + "\npredicted water (cyan)")
for a in ax: a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(f"{rdir}/fig_nv_yagi_{tag}.png", dpi=160); print(f"saved fig_nv_yagi_{tag}.png")
