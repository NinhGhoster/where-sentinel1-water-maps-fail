"""Diagnostic, not a result of the study: how close a checkpoint's activations come
to the largest finite float16 number, 65,504.

Training runs under float16 autocast (src/train.py), and so does the scoring of the
test scenes (src/usf.py, scene_confusion). A convolution output beyond 65,504 becomes
infinite. A BatchNorm layer that normalises it in training mode stores a non-finite
running mean or variance, and from then on the network outputs NaN in evaluation,
where the arg max of every pixel is class 0 (non-flood). For each checkpoint this
script

  1. counts the non-finite values in its weights and buffers;
  2. passes training chips through it under float16 autocast, in evaluation mode (as
     the test scenes are scored) and in training mode (as train.py trains), and
     records the largest absolute input of every BatchNorm layer and the largest
     absolute output of the network, with any non-finite values.

    python scripts/diag_activation_range.py --config CFG --chips 400 \\
        scalematched_unet:/path/to/scalematched_unet_urbansarfloods_s2_best.pt ...
"""
import argparse
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from build import build_model                 # noqa: E402
from usf import CLASSES, UrbanSARFloods, to_xy_usf   # noqa: E402

F16_MAX = float(torch.finfo(torch.float16).max)


def scan(model, dl, train_mode):
    """Largest finite |input| and count of non-finite inputs of every BatchNorm layer,
    and the same for the network's output, over every chip of the loader."""
    peak, bad = {}, {}

    def hook(name):
        def f(mod, inp):
            x = inp[0].detach()
            bad[name] = bad.get(name, 0) + int((~torch.isfinite(x)).sum())
            m = float(torch.nan_to_num(x.abs(), nan=0.0, posinf=0.0).max())
            peak[name] = max(peak.get(name, 0.0), m)
        return f

    hooks = [m.register_forward_pre_hook(hook(n)) for n, m in model.named_modules()
             if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    model.train(train_mode)
    out_peak, out_bad = 0.0, 0
    with torch.no_grad():
        for s in dl:
            x, _ = to_xy_usf(s)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                y = model(x.cuda())
            out_bad += int((~torch.isfinite(y)).sum())
            out_peak = max(out_peak, float(torch.nan_to_num(y.abs(), nan=0.0, posinf=0.0).max()))
    for h in hooks:
        h.remove()
    return peak, bad, out_peak, out_bad


def report(label, peak, bad, out_peak, out_bad):
    top = sorted(peak.items(), key=lambda kv: -kv[1])
    nbad = sum(bad.values())
    print(f"  {label}: largest BatchNorm input {top[0][1]:.4g} ({top[0][0]}), "
          f"{F16_MAX / max(top[0][1], 1e-30):.3g} times below the float16 limit; "
          f"non-finite BatchNorm inputs {nbad}; largest output {out_peak:.4g}, non-finite outputs {out_bad}")
    for name, v in top[:5]:
        print(f"      {v:10.4g}  {name}" + (f"  ({bad[name]} non-finite)" if bad[name] else ""))
    for name in [n for n, c in bad.items() if c][:5]:
        print(f"      first layers with non-finite input: {name} ({bad[name]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--chips", type=int, default=400, help="training chips drawn (fixed draw)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("ckpts", nargs="+", help="model_name:checkpoint_path")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    spec = cfg["urbansarfloods"]["inputs"]["post_intensity"]
    ds = UrbanSARFloods(cfg["paths"]["urbansarfloods"], "train", spec["bands"], cache=False)
    pick = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[:a.chips].tolist()
    dl = DataLoader(Subset(ds, pick), batch_size=a.batch, shuffle=False, num_workers=4)
    print(f"{len(pick)} of {len(ds)} training chips, batch {a.batch}, float16 limit {F16_MAX:.0f}", flush=True)
    for item in a.ckpts:
        name, path = item.split(":", 1)
        print(f"{name}  {os.path.basename(path)}", flush=True)
        try:
            sd = torch.load(path, map_location="cpu")
        except Exception as e:                        # a checkpoint being rewritten by its run
            print(f"  could not load: {e}", flush=True)
            continue
        nonfinite = {k: int((~torch.isfinite(v)).sum()) for k, v in sd.items()
                     if v.is_floating_point() and not torch.isfinite(v).all()}
        wmax = max(float(v.abs().max()) for k, v in sd.items() if v.is_floating_point() and v.numel())
        print(f"  weights and buffers: {len(nonfinite)} tensors with non-finite values"
              + (f" {list(nonfinite.items())[:5]}" if nonfinite else "") + f"; largest |value| {wmax:.4g}", flush=True)
        for train_mode in (False, True):              # evaluation first, on the stored statistics
            model = build_model(cfg, name, len(spec["bands"]), len(CLASSES), spec["roles"], for_loading=True)
            model.load_state_dict(sd)
            model = model.cuda()
            report("training mode" if train_mode else "evaluation mode", *scan(model, dl, train_mode))
            del model
            torch.cuda.empty_cache()
        sys.stdout.flush()


if __name__ == "__main__":
    main()
