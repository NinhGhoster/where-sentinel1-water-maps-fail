"""Score a trained model on the UrbanSARFloods test events, whole scenes.

    python scripts/eval_urbansarfloods.py --model foundation_fullft --data urbansarfloods --seed 0

Loads results/<model>_<data>_s<seed>_best.pt (saved by src/train.py), tiles
each test scene in config urbansarfloods.test_events, and writes
results/<model>_<data>_s<seed>_test.json: per-event and pooled confusion
matrices with IoU, F1, precision and recall for open and urban floods. This is
how Zhao et al. (2024, Tables 3-6) scored the same events, so the U-Net
baseline can be checked against their published values.
"""
import argparse
import json
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from build import build_model
from metrics import class_scores
from usf import CLASSES, scene_confusion, scene_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="urbansarfloods", choices=("urbansarfloods", "urbansarfloods_all"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    u = cfg["urbansarfloods"]
    spec = u["inputs"]["all" if args.data.endswith("_all") else "post_intensity"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tag = f"{args.model}_{args.data}_s{args.seed}"
    ckpt = os.path.join(cfg["paths"]["results"], f"{tag}_best.pt")

    model = build_model(cfg, args.model, len(spec["bands"]), len(CLASSES), spec["roles"], for_loading=True)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model = model.to(dev).eval()

    out = {"model": args.model, "data": args.data, "seed": args.seed, "checkpoint": os.path.basename(ckpt),
           "bands": spec["bands"], "classes": list(CLASSES), "events": {}}
    pooled = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    for ev in u["test_events"]:
        sar, gt = scene_paths(cfg["paths"]["urbansarfloods"], ev)
        cm = scene_confusion(model, sar, gt, spec["bands"], dev, n_classes=len(CLASSES),
                             ignore_index=u.get("ignore_index", 255))
        pooled += cm
        out["events"][ev] = {"confusion": cm.tolist(), "scores": class_scores(cm, CLASSES)}
        s = out["events"][ev]["scores"]
        print(f"{ev:24s} open F1 {s['open flood']['f1']}  urban F1 {s['urban flood']['f1']}", flush=True)
    out["pooled"] = {"confusion": pooled.tolist(), "scores": class_scores(pooled, CLASSES)}
    path = os.path.join(cfg["paths"]["results"], f"{tag}_test.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
