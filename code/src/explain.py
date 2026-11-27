"""Mechanistic explainability (PLAN §3.6): does the pretraining prior make the
model attend to water? Compares the S1-pretrained foundation model vs its
random-init twin (control_scratch) on the held-out OOD regions.

Metric — energy-in-mask: the fraction of input-gradient saliency mass
|d(sum sigmoid(logit))/dx| that falls inside the true water region. Higher =>
the model relies on the actual water structure rather than spurious background.
Pre-registered H1: foundation > control. Saves example maps for the figure.

    python src/explain.py --seed 0
"""
import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from models import build_unet
from foundation import build_seg_model, add_lora
from datasets import flood_s1_ood_loaders, to_xy_flood


def load_model(cfg, name, seed, dev, data="flood_s1_ood"):
    mc = cfg["models"][name]
    if mc.get("arch") == "foundation":
        m = build_seg_model(encoder=mc.get("encoder", "resnet50"), pretrained=False,
                            in_channels=cfg["train"]["in_channels"])
        if mc.get("lora"):
            m = add_lora(m)
    else:
        m = build_unet(mc, in_channels=cfg["train"]["in_channels"])
    m.load_state_dict(torch.load(
        f"{cfg['paths']['results']}/{name}_{data}_s{seed}_best.pt", map_location=dev))
    return m.to(dev).eval()


def saliency(model, x, valid):
    """Input-gradient saliency [B,1,H,W] of the predicted water probability summed over the valid pixels."""
    x = x.clone().requires_grad_(True)
    score = (torch.sigmoid(model(x)) * valid).sum()
    model.zero_grad()
    score.backward()
    return x.grad.abs().sum(1, keepdim=True)


def energy_in_mask(model, te, dev, n=200):
    """Mean over chips (with at least 50 water pixels) of the fraction of saliency
    inside true water; stops after about n such chips (June: 200), or uses every
    chip when n is 0. Also returns the mean water fraction of those chips, the
    level a model that ignored water would score near. Both fractions are taken
    over the chip's valid pixels: Kuro Siwo's invalid pixels (reference value 3)
    are neither water nor land (PREREGISTRATION.md, 2026-11-16). Each example is
    (input, water, saliency over the valid pixels, valid)."""
    fr, prev, seen, examples = [], [], 0, []
    for s in te:
        x, y, valid = to_xy_flood(s)
        x, valid = x.to(dev), valid.to(dev)
        yb = (y.to(dev) > 0.5)
        sal = saliency(model, x, valid) * valid
        for b in range(sal.shape[0]):
            if yb[b].sum() < 50:
                continue
            sb = sal[b]
            fr.append(float(sb[yb[b]].sum() / (sb.sum() + 1e-8)))
            prev.append(float(yb[b].sum() / valid[b].sum()))
            if len(examples) < 6:
                examples.append((x[b].detach().cpu(), yb[b].cpu(), sb.detach().cpu(), valid[b].cpu()))
            seen += 1
        if n and seen >= n:
            break
    return sum(fr) / max(len(fr), 1), len(fr), examples, sum(prev) / max(len(prev), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="flood_s1_ood", choices=("flood_s1_ood", "cb_flood_events"),
                    help="whose checkpoints: the June runs or the clean retraining (same held-out chips)")
    ap.add_argument("--max-chips", type=int, default=200,
                    help="stop after this many chips with water, as June did; 0 = every held-out chip")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _, te = flood_s1_ood_loaders(cfg["paths"]["flood_s1"], batch=8)      # the held-out events, in order

    metrics, ex, prevalence = {}, {}, None
    for name in ["foundation_fullft", "control_scratch"]:
        frac, n, examples, prevalence = energy_in_mask(load_model(cfg, name, args.seed, dev, args.data),
                                                       te, dev, args.max_chips)
        metrics[name] = (frac, n)
        ex[name] = examples
        print(f"{name}: saliency-energy-in-water = {frac:.4f} ({n} held-out chips)", flush=True)
    # June wrote results/xai_examples.pt; reruns write files named by data and seed
    # beside it, and the numbers also go to JSON, the only form the paper reads.
    torch.save({"metrics": metrics, "foundation": ex["foundation_fullft"], "control": ex["control_scratch"]},
               f"{cfg['paths']['results']}/xai_examples_{args.data}_s{args.seed}.pt")
    import json
    json.dump({"metric": "fraction of input-gradient saliency inside true water (reference value 1 or 2), taken over "
                         "the chip's valid pixels (reference value 3 left out); the score differentiated is the "
                         "water probability summed over the valid pixels; mean over held-out chips with at least "
                         "50 water pixels", "data": args.data, "seed": args.seed,
               "max_chips": args.max_chips, "mean_water_fraction_of_those_chips": prevalence,
               "models": {m: {"energy_in_water": f, "chips": n} for m, (f, n) in metrics.items()}},
              open(f"{cfg['paths']['results']}/xai_saliency_{args.data}_s{args.seed}.json", "w"), indent=1)
    print(f"DELTA (foundation - control) = {metrics['foundation_fullft'][0] - metrics['control_scratch'][0]:+.4f}",
          flush=True)


if __name__ == "__main__":
    main()
