"""Evaluation — aggregate + regime-stratified IoU/F1 (PLAN §3.4).

  python src/eval.py --model foundation_lora            # MMFlood val (aggregate)
  python src/eval.py --model foundation_lora --nv DIR   # NV regime test set (stratified)

The regime-stratified mode is the study's headline: per-regime IoU/F1 on the
Northern Vietnam OOD set. Until that set is built, --model evaluates on the
MMFlood val split (aggregate) so checkpoints can be scored immediately.
"""
import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from models import build_unet
from foundation import build_seg_model, add_lora
from metrics import iou_f1, regime_stratified
from datasets import mmflood_loaders, to_xy, NVRegimeTestSet


def load_model(cfg, name, dev):
    mc = cfg["models"][name]
    if mc.get("arch") == "foundation":
        m = build_seg_model(encoder=mc.get("encoder", "resnet50"), pretrained=False,
                            in_channels=cfg["train"]["in_channels"])
        if mc.get("lora"):
            m = add_lora(m)
    else:
        m = build_unet(mc, in_channels=cfg["train"]["in_channels"])
    sd = torch.load(f"{cfg['paths']['results']}/{name}_best.pt", map_location=dev)
    m.load_state_dict(sd)
    return m.to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--nv", help="NV regime test-set dir (else MMFlood val)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(cfg, args.model, dev)

    if args.nv:
        from torch.utils.data import DataLoader
        ds = NVRegimeTestSet(args.nv)
        preds, tgts, regs = [], [], []
        with torch.no_grad():
            for x, y, regime in DataLoader(ds, batch_size=1):
                preds.append(model(x.to(dev))[0].cpu())
                tgts.append(y[0])
                regs.append(regime[0])
        print(f"=== {args.model} on NV regime test set ===")
        for rg, (iou, f1) in sorted(regime_stratified(preds, tgts, regs).items()):
            print(f"  {rg:12s} IoU={iou:.3f}  F1={f1:.3f}")
    else:
        _, val_dl = mmflood_loaders(cfg["paths"]["mmflood"], patch=cfg["train"]["chip"],
                                    batch=cfg["train"]["batch_size"])
        ious, f1s = [], []
        with torch.no_grad():
            for s in val_dl:
                x, y = to_xy(s)
                iou, f1 = iou_f1(model(x.to(dev)), y.to(dev))
                ious.append(iou)
                f1s.append(f1)
        n = max(len(ious), 1)
        print(f"=== {args.model} on MMFlood val === IoU={sum(ious)/n:.3f}  F1={sum(f1s)/n:.3f}")


if __name__ == "__main__":
    main()
