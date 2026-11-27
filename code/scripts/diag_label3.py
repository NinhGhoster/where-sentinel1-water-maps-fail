"""Label value 3 in the Kuro Siwo reference: where it lies and what it does to the scores.

    python scripts/diag_label3.py --config <job config> --dfc <unpacked DFC2020>     # on the PBS cluster

Kuro Siwo's code names label value 3 "Invalid pixels" and leaves it out of every
loss and score; Copernicus-Bench's configuration of flood_s1 sets ignore_index 3.
This study's loader (datasets.to_xy_flood) took every value of 1 or more as water
(PREREGISTRATION.md, note of 2026-11-12). This script changes nothing. It measures:

  inventory  for every chip, the pixels of each label value and of each value of
             Kuro Siwo's mask of valid pixels (MK0_MNA), how the two relate, and
             what the post-event image holds under value 3 (zeros, non-finite
             values); summed by event, by the study's split and by
             Copernicus-Bench's own split
  runs       for each saved network of the held-out-event task and of the
             in-distribution task: the test scores with value 3 as water (as
             reported), with value 3 left out, and with value 3 as no water; the
             share of the invalid pixels it maps as water; for the held-out
             events, the IoU by setting under the first two readings
  networks,  the mean and sample standard deviation over seeds of each network's
  effects    IoU, and of the effects of pretraining and of size, under each
             reading; for the held-out events also by setting
  dfc2020    the label values of each split of DFC2020, whose loader takes
             class 10 as water and every other value as not water

Writes results/label3_diagnostic.json (after the inventory and after each run, so
a part that fails does not lose the parts before it). It ran on 2026-11-12 over the
runs that counted value 3 as water; those are now in results/label3_as_water/, so
point paths.results there to repeat it.
"""
import argparse
import collections
import glob
import json
import os
import statistics as st
import sys

import numpy as np
import rasterio
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from build import build_model
from metrics import binary_counts, scores_from_counts
from splits import event_split
from strata import strata_masks

READINGS = ("as reported", "invalid left out", "invalid as no water")
PRETRAINED = ("foundation_fullft", "foundation_lora", "foundation_softcon", "foundation_decur")


def read1(d, prefix):
    hits = glob.glob(os.path.join(d, prefix + "*.tif"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{d}: {len(hits)} files {prefix}*.tif")
    with rasterio.open(hits[0]) as f:
        return f.read(1)


def chip_record(d):
    """Pixel counts of one chip folder."""
    mlu, mna = read1(d, "MK0_MLU"), read1(d, "MK0_MNA")
    vv, vh = read1(d, "MS1_IVV"), read1(d, "MS1_IVH")
    inv, off = mlu == 3, mna != 1
    zero, bad = (vv == 0) & (vh == 0), ~np.isfinite(vv) | ~np.isfinite(vh)
    r = collections.Counter({"chips": 1, "pixels": int(mlu.size), "chips with label 3": int(inv.any())})
    for v, n in zip(*np.unique(mlu, return_counts=True)):
        r[f"label {int(v)}"] = int(n)
    for v, n in zip(*np.unique(mna, return_counts=True)):
        r[f"valid mask {int(v)}"] = int(n)
    r["label 3, outside the valid mask"] = int((inv & off).sum())
    r["label 3, inside the valid mask"] = int((inv & ~off).sum())
    r["other labels, outside the valid mask"] = int((~inv & off).sum())
    r["label 3, post-event VV and VH both zero"] = int((inv & zero).sum())
    r["label 3, post-event not finite"] = int((inv & bad).sum())
    r["other labels, post-event VV and VH both zero"] = int((~inv & zero).sum())
    return r


def inventory(root, sp):
    from torchgeo.datasets import CopernicusBenchFloodS1
    ds = {s: CopernicusBenchFloodS1(root=root, split=s) for s in ("train", "val", "test")}
    rec = {}
    for s, d in ds.items():
        for i, key in enumerate(d.files):
            rec[(s, i)] = chip_record(os.path.join(root, d.directory, "data", d.metadata[key]["path"].strip("/")))
        print(f"inventory: {s} split read ({len(d)} chips)", flush=True)

    def total(items):
        t = collections.Counter()
        for it in items:
            t.update(rec[tuple(it)])
        return dict(sorted(t.items()))

    out = {"study split": {k: total(v) for k, v in event_split(sp).items()},
           "Copernicus-Bench split": {s: total((s, i) for i in range(len(ds[s]))) for s in ds}, "events": {}}
    for role, regions in (("training", sp["train_regions"]), ("held-out", sp["test_regions"])):
        for e in regions:
            out["events"][e] = dict(role=role, **total(sp["region_index"][e]))
    return out


@torch.no_grad()
def score(model, dl, dev, masks_of=None):
    """Pixel counts of a network over a test set under the three readings of label value 3, how it maps the
    invalid pixels and, with masks_of(k), the IoU by setting under the first two readings."""
    from datasets import to_xy_flood
    acc = {r: [0, 0, 0] for r in READINGS}
    inv_water, inv_all, k, by = 0, 0, 0, {}
    for sample in dl:
        x, _, _ = to_xy_flood(sample)
        lab = sample["mask"]
        lab = lab[:, 0] if lab.ndim == 4 else lab
        pred = (torch.sigmoid(model(x.to(dev))) > 0.5)[:, 0].cpu()
        for b in range(pred.shape[0]):
            p, m = pred[b], lab[b]
            inv, water = m == 3, (m == 1) | (m == 2)
            counts = {"as reported": binary_counts(p, m >= 1), "invalid left out": binary_counts(p, water, ~inv),
                      "invalid as no water": binary_counts(p, water)}
            for r in READINGS:
                acc[r] = [a + c for a, c in zip(acc[r], counts[r])]
            inv_water += int((p & inv).sum())
            inv_all += int(inv.sum())
            if masks_of is not None:
                for s, mask in masks_of(k).items():
                    mt = torch.from_numpy(mask)
                    a = by.setdefault(s, {"as reported": [0, 0, 0], "invalid left out": [0, 0, 0], "pixels": 0,
                                          "invalid pixels": 0})
                    a["as reported"] = [u + v for u, v in zip(a["as reported"], binary_counts(p, m >= 1, mt))]
                    a["invalid left out"] = [u + v for u, v in
                                             zip(a["invalid left out"], binary_counts(p, water, mt & ~inv))]
                    a["pixels"] += int(mt.sum())
                    a["invalid pixels"] += int((mt & inv).sum())
            k += 1
    out = {"scores": {r: scores_from_counts(*acc[r]) for r in READINGS}, "invalid pixels": inv_all,
           "invalid pixels mapped as water": inv_water / inv_all if inv_all else None}
    if masks_of is not None:
        out["strata"] = {s: {"as reported": scores_from_counts(*a["as reported"])["iou"],
                             "invalid left out": scores_from_counts(*a["invalid left out"])["iou"],
                             "pixels": a["pixels"], "invalid pixels": a["invalid pixels"]} for s, a in by.items()}
    return out


def over_seeds(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": st.mean(values), "sd": st.stdev(values) if len(values) > 1 else None, "values": values}


def effects(runs, data, value):
    """The two effects, per seed and over seeds, of value(run) among the runs of one task."""
    v = {(r["model"], r["seed"]): value(r) for r in runs if r["data"] == data}
    pairs = [(f"pretraining ({m})", m, "control_scratch") for m in PRETRAINED]
    pairs += [("size", "scalematched_unet", "baseline_unet"), ("MoCo minus baseline", "foundation_fullft", "baseline_unet")]
    out = {}
    for label, a, b in pairs:
        seeds = sorted(s for (m, s) in v if m == a and (b, s) in v)
        e = over_seeds([v[(a, s)] - v[(b, s)] for s in seeds if v[(a, s)] is not None and v[(b, s)] is not None])
        if e:
            out[label] = e
    return out


def summarise(out):
    runs = out["runs"]
    out["networks"], out["effects"], out["strata effects"] = {}, {}, {}
    for data in sorted({r["data"] for r in runs}):
        models = sorted({r["model"] for r in runs if r["data"] == data})
        out["networks"][data] = {r_: {m: over_seeds([r["scores"][r_]["iou"] for r in runs
                                                     if r["data"] == data and r["model"] == m]) for m in models}
                                 for r_ in READINGS}
        out["effects"][data] = {r_: effects(runs, data, lambda r, r_=r_: r["scores"][r_]["iou"]) for r_ in READINGS}
        settings = sorted({s for r in runs if r["data"] == data for s in r.get("strata", {})})
        if settings:
            out["strata effects"][data] = {
                s: {r_: effects(runs, data, lambda r, s=s, r_=r_: r["strata"][s][r_]) for r_ in READINGS[:2]}
                for s in settings}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--dfc", help="the unpacked Copernicus-Bench DFC2020 folder; left out, its labels are not listed")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rdir, sdir, root = cfg["paths"]["results"], cfg["paths"]["flood_s1_strata"], cfg["paths"]["flood_s1"]
    steep = cfg["strata"]["steep_slope_deg"]
    sp = json.load(open(os.path.join(root, "ood_split.json")))
    path = os.path.join(rdir, "label3_diagnostic.json")

    def save():
        json.dump(out, open(path + ".part", "w"), indent=1)
        os.replace(path + ".part", path)

    out = {"device": dev, "inventory": inventory(root, sp), "runs": []}
    save()

    if args.dfc:
        from torchgeo.datasets import CopernicusBenchDFC2020S1
        out["dfc2020"] = {}
        for s in ("train", "val", "test"):
            ds = CopernicusBenchDFC2020S1(root=args.dfc, split=s)
            c = collections.Counter()
            for i in range(len(ds)):
                vals, n = np.unique(ds[i]["mask"].numpy(), return_counts=True)
                c.update(dict(zip(vals.tolist(), n.tolist())))
            out["dfc2020"][s] = {"chips": len(ds), "label values": {str(k): int(v) for k, v in sorted(c.items())}}
            print(f"dfc2020 {s}: {out['dfc2020'][s]}", flush=True)
        save()

    from datasets import OODFloodDataset, _flood_collate
    from torchgeo.datasets import CopernicusBenchFloodS1
    held = OODFloodDataset(root, sp["test_regions"])
    manifest = json.load(open(os.path.join(sdir, "manifest.json")))
    z = np.load(os.path.join(sdir, "strata.npz"))
    if len(manifest) != len(held):
        sys.exit(f"strata cover {len(manifest)} chips, the held-out events hold {len(held)}")
    for k, (split, idx) in enumerate(held.items):
        m = manifest.get(str(k))
        if m is None or (m["split"], m["index"], m["key"]) != (split, idx, str(held.ds[split].files[idx])):
            sys.exit(f"strata manifest does not match held-out chip {k} ({split}, {idx})")
    event = [r for r in sp["test_regions"] for _ in sp["region_index"][r]]
    layers = [(z[f"lc_{k:05d}"], z[f"slope_{k:05d}"]) for k in range(len(held))]

    def masks_of(k):
        m = strata_masks(*layers[k], steep)
        m[f"event {event[k]}"] = m["all"]
        return m

    tests = {"cb_flood_events": (held, masks_of), "cb_flood_id": (CopernicusBenchFloodS1(root=root, split="test"), None)}
    for data, (ds, mo) in tests.items():
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, collate_fn=_flood_collate)
        for name in cfg["models"]:
            for seed in cfg["seeds"]:
                tag = f"{name}_{data}_s{seed}"
                ckpt = os.path.join(rdir, f"{tag}_best.pt")
                if not os.path.exists(ckpt):
                    continue
                model = build_model(cfg, name, cfg["train"]["in_channels"], 1, for_loading=True)
                model.load_state_dict(torch.load(ckpt, map_location=dev))
                r = dict(data=data, model=name, seed=seed, **score(model.to(dev).eval(), dl, dev, mo))
                run = os.path.join(rdir, f"{tag}.json")
                r["reported test IoU"] = json.load(open(run))["test_scores"]["iou"] if os.path.exists(run) else None
                out["runs"].append(r)
                summarise(out)
                save()
                s = r["scores"]
                print(f"{tag:44s} reported {r['reported test IoU']}  as reported {s['as reported']['iou']:.4f}  "
                      f"invalid left out {s['invalid left out']['iou']:.4f}  as no water "
                      f"{s['invalid as no water']['iou']:.4f}  invalid mapped as water "
                      f"{r['invalid pixels mapped as water']}", flush=True)
                del model
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
