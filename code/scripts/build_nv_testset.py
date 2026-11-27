"""Build the Northern Vietnam regime-stratified TEST set (PLAN P1).

This is the study's OOD evaluation set — the bespoke part of the project.
Pipeline:
  1. For each of the ~10 events (see ../paper_planning_archive.md), acquire the
     Sentinel-1 GRD/RTC scene(s) and EMSR/UNOSAT flood-polygon ground truth, plus
     aux layers (Copernicus DEM -> HAND + slope; ESA WorldCover; distance-to-coast),
     all co-registered to the S1 grid.
     [STEP 1 = ACQUISITION: needs GEE/ASF + Copernicus EMSR (your access). Stage the
      per-event rasters into --rasters as described below. This step is the stub.]
  2. Tile each scene into chip x chip patches (S1 VV/VH + rasterised flood mask).
  3. Per chip, summarise the aux layers and assign a regime via
     regime_label.label_chip (urban / deltaic / coastal / mountainous).
  4. Save {chip_id}_s1.pt, {chip_id}_mask.pt; append to regimes.csv. Freeze it.

Steps 2-4 are implemented; step 1 is the acquisition stub. Run on the PBS cluster once the
per-event rasters are staged under --rasters:
  E_s1.pt[2,H,W]  E_mask.pt[H,W]  E_hand.pt[H,W]  E_slope.pt[H,W]
  E_lc.pt[H,W]    E_coast.pt[H,W]      (co-registered; E = event id)
"""
import argparse
import csv
import os
import sys
from collections import Counter

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from regime_label import label_chip


def chip_regime(slope, hand, lc, coast):
    """Aux-layer chip tiles -> regime. WorldCover: 50=built-up, 40=cropland."""
    return label_chip(
        slope_deg=slope.float().mean().item(),
        hand_m=hand.float().mean().item(),
        builtup_frac=(lc == 50).float().mean().item(),
        cropland_frac=(lc == 40).float().mean().item(),
        coast_dist_km=coast.float().mean().item(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rasters", required=True, help="dir of staged per-event rasters")
    ap.add_argument("--out", default="../data/nv_regime_testset")
    ap.add_argument("--chip", type=int, default=512)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    events = sorted({f.split("_")[0] for f in os.listdir(args.rasters)
                     if f.endswith("_s1.pt")})
    if not events:
        print(f"No staged rasters in {args.rasters}. Complete STEP 1 acquisition "
              f"(stage E_s1/mask/hand/slope/lc/coast .pt per event) first.")
        return

    rows, n, C = [], 0, args.chip
    for E in events:
        L = {k: torch.load(f"{args.rasters}/{E}_{k}.pt")
             for k in ("s1", "mask", "hand", "slope", "lc", "coast")}
        H, W = L["s1"].shape[-2:]
        for i in range(0, H - C + 1, C):
            for j in range(0, W - C + 1, C):
                sl = (slice(i, i + C), slice(j, j + C))
                regime = chip_regime(L["slope"][sl], L["hand"][sl], L["lc"][sl], L["coast"][sl])
                cid = f"{E}_{i}_{j}"
                torch.save(L["s1"][:, i:i + C, j:j + C].clone(), f"{args.out}/{cid}_s1.pt")
                torch.save(L["mask"][i:i + C, j:j + C].clone(), f"{args.out}/{cid}_mask.pt")
                rows.append({"chip_id": cid, "regime": regime, "event": E})
                n += 1

    with open(f"{args.out}/regimes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["chip_id", "regime", "event"])
        w.writeheader()
        w.writerows(rows)
    print(f"built {n} chips ->", dict(Counter(r["regime"] for r in rows)))


if __name__ == "__main__":
    main()
