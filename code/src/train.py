"""Training / adaptation loop (PLAN P2/P3). Config-driven.

    python src/train.py --model baseline_unet --data cb_flood_id              # in-distribution
    python src/train.py --model foundation_lora --data cb_flood_events --seed 1  # held-out flood events
    python src/train.py --model control_scratch --data urbansarfloods --seed 0   # open vs urban floods

Binary water tasks use the balanced Tversky + mild weighted BCE loss and
dataset-level (global) IoU for model selection, as in the earlier runs. NOTE:
Copernicus-Bench flood_s1 is drawn from Kuro Siwo (Bountos et al., 2024), not
Sen1Floods11 (torchgeo docstring).

    cb_flood_events   train and validation chips from the 15 training events,
                      test = the 5 held-out events (src/splits.py)
    cb_flood_id       flood_s1's own train / val / test splits
    cb_dfc            DFC2020's own train / val / test splits (water, class 10)

In the two Kuro Siwo tasks water is reference value 1 or 2, and value 3, Kuro
Siwo's invalid pixels, is ignored in the loss, in the validation score and in the
test scores (since 2026-11-16; the runs made before, which counted it as water,
are in results/label3_as_water/).

These clean tasks (2026-10-11) choose the epoch on validation and then score
that epoch once on test (test_scores in the JSON). The June names flood_s1,
flood_s1_ood and dfc chose the epoch on the set they reported; they are kept
only to reproduce the June checkpoints.

urbansarfloods / urbansarfloods_all are three-class tasks (non-flood, open
flood, urban flood) on post-event intensity (2 bands) or all 8 bands; they use
class-weighted cross-entropy + Dice and select the epoch with the best mean IoU
of the two flood classes on the validation chips.

Every run writes results/<model>_<data>_s<seed>.json (best epoch, validation
scores, parameter counts, class weights) next to its checkpoint; the paper's
numbers are read from those files, never typed.

Mixed precision: train.amp_dtype in the config, bfloat16 since 2026-10-13. Under
float16 the wide U-Net (scalematched_unet) collapsed in four runs: its validation
score fell to 0.000 at one epoch and stayed there (DFC2020 seeds 0-2,
UrbanSARFloods seed 2), as when a value beyond float16's 65,504 leaves BatchNorm
with non-finite running statistics. bfloat16 has the range of float32. After
every epoch the run stops with an error if any weight or buffer is not finite.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from build import build_model, count_all
from losses import multiclass_loss
from metrics import class_scores, confusion, scores_from_counts
from models import count_params


def seg_loss(logits, y, pos_weight, valid=None, alpha=0.5, beta=0.5, eps=1.0):
    """Weighted BCE plus Tversky. valid (bool, as y) marks the pixels that count: where it is False
    (Kuro Siwo's invalid pixels, datasets.to_xy_flood) a pixel enters neither term."""
    if valid is None:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        p = torch.sigmoid(logits)
        tp = (p * y).sum()
        fp = (p * (1 - y)).sum()
        fn = ((1 - p) * y).sum()
    else:
        v = valid.to(y.dtype)              # float32 like y: under autocast the logits' 16-bit type cannot count pixels
        bce = (nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
               .float() * v).sum() / v.sum().clamp(min=1)
        p = torch.sigmoid(logits)
        tp = (p * y * v).sum()
        fp = (p * (1 - y) * v).sum()
        fn = ((1 - p) * y * v).sum()
    return bce + (1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps))


def xy_valid(batch, dev):
    """(x, y, valid) on the device from an xy function's (x, y) or (x, y, valid); valid is None
    when every pixel counts."""
    x, y, *valid = batch
    return x.to(dev), y.to(dev), valid[0].to(dev) if valid else None


@torch.no_grad()
def global_iou(model, val_dl, dev, xyfn):
    tp = fp = fn = 0.0
    for s in val_dl:
        x, y, valid = xy_valid(xyfn(s), dev)
        p = torch.sigmoid(model(x)) > 0.5
        yb = y.bool()
        if valid is not None:              # invalid pixels: neither predicted nor reference water
            p, yb = p & valid, yb & valid
        tp += float((p & yb).sum())
        fp += float((p & ~yb).sum())
        fn += float((~p & yb).sum())
    return tp / (tp + fp + fn + 1e-6)


@torch.no_grad()
def water_counts(model, dl, dev, xyfn):
    """True positive, false positive and false negative water pixels over a loader,
    at a 0.5 threshold: the counts behind global_iou, kept as integers."""
    tp = fp = fn = 0
    for s in dl:
        x, y, valid = xy_valid(xyfn(s), dev)
        p = torch.sigmoid(model(x)) > 0.5
        yb = y.bool()
        if valid is not None:
            p, yb = p & valid, yb & valid
        tp += int((p & yb).sum())
        fp += int((p & ~yb).sum())
        fn += int((~p & yb).sum())
    return tp, fp, fn


@torch.no_grad()
def val_confusion(model, val_dl, dev, xyfn, n_classes, ignore_index):
    cm = torch.zeros(n_classes, n_classes, dtype=torch.long)
    for s in val_dl:
        x, y = xyfn(s)
        pred = model(x.to(dev)).argmax(1).cpu()
        cm += confusion(pred, y, n_classes, ignore_index)
    return cm


def get_task(cfg, name, tr):
    """(train_dl, val_dl, test_dl or None, xy function, task description) for a data name.
    The June names (flood_s1, flood_s1_ood, dfc, mmflood) have no test loader: their
    validation set was also the reported set. The cb_* names keep the three apart."""
    binary = {"kind": "binary", "in_channels": tr["in_channels"], "n_classes": 1, "roles": None}
    if name in ("flood_s1", "flood_s1_ood", "dfc", "mmflood"):
        from datasets import (mmflood_loaders, to_xy, flood_s1_loaders, to_xy_flood,
                              flood_s1_ood_loaders, dfc_loaders, to_xy_dfc)
        if name == "flood_s1":
            tdl, vdl = flood_s1_loaders(cfg["paths"]["flood_s1"], batch=tr["batch_size"])
            return tdl, vdl, None, to_xy_flood, binary
        if name == "flood_s1_ood":
            tdl, vdl = flood_s1_ood_loaders(cfg["paths"]["flood_s1"], batch=tr["batch_size"])
            return tdl, vdl, None, to_xy_flood, binary
        if name == "dfc":
            tdl, vdl = dfc_loaders(cfg["paths"]["dfc"], batch=tr["batch_size"])
            return tdl, vdl, None, to_xy_dfc, binary
        tdl, vdl = mmflood_loaders(cfg["paths"]["mmflood"], patch=tr["chip"],
                                   batch=tr["batch_size"], length=tr.get("length", 8000))
        return tdl, vdl, None, to_xy, binary
    if name in ("cb_flood_events", "cb_flood_id", "cb_dfc"):
        from datasets import (cb_dfc_loaders, cb_flood_events_loaders, cb_flood_id_loaders,
                              to_xy_dfc, to_xy_flood)
        make, root, xyfn = {"cb_flood_events": (cb_flood_events_loaders, "flood_s1", to_xy_flood),
                            "cb_flood_id": (cb_flood_id_loaders, "flood_s1", to_xy_flood),
                            "cb_dfc": (cb_dfc_loaders, "dfc", to_xy_dfc)}[name]
        tdl, vdl, sdl = make(cfg["paths"][root], batch=tr["batch_size"])
        from datasets import INVALID        # Kuro Siwo's invalid pixels: in no loss and no score
        return tdl, vdl, sdl, xyfn, dict(binary, chips={"train": len(tdl.dataset), "val": len(vdl.dataset),
                                                        "test": len(sdl.dataset)},
                                         ignored_reference_value=INVALID if xyfn is to_xy_flood else None)
    if name in ("urbansarfloods", "urbansarfloods_all"):
        from usf import usf_loaders, to_xy_usf, class_weights, CLASSES
        u = cfg["urbansarfloods"]
        if not u.get("bands_checked"):
            sys.exit("urbansarfloods.bands_checked is false in the config: run "
                     "scripts/inspect_urbansarfloods.py and confirm the band order first")
        spec = u["inputs"]["all" if name.endswith("_all") else "post_intensity"]
        tdl, vdl = usf_loaders(cfg["paths"]["urbansarfloods"], spec["bands"],
                               batch=u.get("batch_size", tr["batch_size"]))
        w, counts = class_weights(tdl.dataset, power=u.get("class_weight_power", 0.5))
        # test scenes are scored by scripts/eval_urbansarfloods.py
        return tdl, vdl, None, to_xy_usf, {"kind": "multiclass", "in_channels": len(spec["bands"]),
                                     "n_classes": len(CLASSES), "classes": list(CLASSES),
                                     "roles": spec["roles"], "bands": spec["bands"],
                                     "ignore_index": u.get("ignore_index", 255),
                                     "class_weights": w.tolist(), "class_pixel_counts": counts,
                                     "epochs": u.get("epochs"), "batch_size": u.get("batch_size", tr["batch_size"]),
                                     "early_stop_patience": u.get("early_stop_patience")}
    sys.exit(f"unknown --data {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--model", default="baseline_unet")
    ap.add_argument("--data", default="mmflood")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = yaml.safe_load(open(args.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = cfg["train"]
    os.makedirs(cfg["paths"]["results"], exist_ok=True)
    print(f"device={dev} model={args.model} data={args.data} seed={args.seed}", flush=True)

    train_dl, val_dl, test_dl, xyfn, task = get_task(cfg, args.data, tr)
    multi = task["kind"] == "multiclass"
    model = build_model(cfg, args.model, task["in_channels"], task["n_classes"], task["roles"]).to(dev)
    print(f"params={count_params(model)/1e6:.1f}M trainable of {count_all(model)/1e6:.1f}M", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], tr["lr"], weight_decay=1e-4)
    epochs = args.epochs or task.get("epochs") or tr["max_epochs"]
    patience_max = task.get("early_stop_patience") or tr["early_stop_patience"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp = tr.get("amp_dtype", "float16")
    amp_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[amp]
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda" and amp_dtype == torch.float16))
    pos_weight = torch.tensor([tr.get("pos_weight", 3.0)], device=dev)
    cw = torch.tensor(task["class_weights"], device=dev) if multi else None
    tag = f"{args.model}_{args.data}_s{args.seed}"
    rdir = cfg["paths"]["results"]

    best, best_ep, best_scores, patience, t_start, ep = -1.0, -1, None, 0, time.time(), -1
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for s in train_dl:
            x, y, valid = xy_valid(xyfn(s), dev)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(dev == "cuda")):
                logits = model(x)
                loss = (multiclass_loss(logits, y, cw, task["ignore_index"]) if multi
                        else seg_loss(logits, y, pos_weight, valid))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        bad = [k for k, v in model.state_dict().items() if v.is_floating_point() and not torch.isfinite(v).all()]
        if bad:
            sys.exit(f"epoch {ep}: {len(bad)} weight or buffer tensors hold non-finite values "
                     f"(first: {bad[0]}); the run has failed")
        model.eval()
        if multi:
            sc = class_scores(val_confusion(model, val_dl, dev, xyfn, task["n_classes"],
                                            task["ignore_index"]), task["classes"])
            flood = [sc[c]["iou"] for c in task["classes"][1:] if sc[c]["iou"] is not None]
            metric = sum(flood) / len(flood) if flood else 0.0
            print(f"ep {ep:03d} val flood mIoU {metric:.3f} (open {sc['open flood']['iou']}, "
                  f"urban {sc['urban flood']['iou']}) ({time.time()-t0:.0f}s)", flush=True)
        else:
            metric, sc = global_iou(model, val_dl, dev, xyfn), None
            print(f"ep {ep:03d} val_IoU {metric:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if metric > best:
            best, best_ep, best_scores, patience = metric, ep, sc, 0
            torch.save(model.state_dict(), f"{rdir}/{tag}_best.pt")
        else:
            patience += 1
            if patience >= patience_max:
                print("early stop", flush=True)
                break
    print(f"BEST_VAL_IOU {best:.4f}", flush=True)
    test_scores = None
    if test_dl is not None and best_ep >= 0:          # the chosen epoch, scored once on test
        model.load_state_dict(torch.load(f"{rdir}/{tag}_best.pt", map_location=dev))
        model.eval()
        tp, fp, fn = water_counts(model, test_dl, dev, xyfn)
        test_scores = scores_from_counts(tp, fp, fn)
        print(f"TEST_IOU {test_scores['iou']:.4f} (epoch {best_ep}, {len(test_dl.dataset)} chips)", flush=True)
    out = {"model": args.model, "data": args.data, "seed": args.seed, "config": cfg["models"][args.model],
           "params_trainable": count_params(model), "params_total": count_all(model),
           "best_epoch": best_ep, "epochs_run": ep + 1, "epochs_max": epochs,
           "selection_metric": "mean IoU of the flood classes" if multi else "global water IoU",
           "selection_set": "validation" if (test_dl is not None or multi) else "the reported set (June protocol)",
           "best_val": best, "best_val_scores": best_scores, "test_scores": test_scores,
           "train_seconds": round(time.time() - t_start),
           "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
           "amp_dtype": amp if dev == "cuda" else None,
           "task": {k: v for k, v in task.items() if k not in ("kind",)}, "kind": task["kind"]}
    json.dump(out, open(f"{rdir}/{tag}.json", "w"), indent=1)
    print(f"wrote {rdir}/{tag}.json", flush=True)


if __name__ == "__main__":
    main()
