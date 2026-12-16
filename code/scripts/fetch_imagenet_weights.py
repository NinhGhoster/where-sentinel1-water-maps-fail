"""Cache and record the ImageNet weights of the ImageNet control (PREREGISTRATION.md, 2026-12-15).

    python scripts/fetch_imagenet_weights.py --config configs/config.yaml     # on a node with internet (copyq)

segmentation-models-pytorch 0.5.0 distributes its ImageNet ResNet-50 encoder on the
Hugging Face Hub (smp-hub/resnet50.imagenet, at the revision the package pins).
Building the ImageNet control once downloads it into the Hugging Face cache, from
which the training jobs read it on GPU nodes without internet (HF_HUB_OFFLINE=1 in
scripts/pbs_job.pbs). Writes results/imagenet_weights.json: repository, revision,
file size and SHA-256, the encoder tensors loaded unchanged, and a check that the
first layer was mapped onto VV and VH as smp does (red and green filters, times 3/2).
"""
import argparse
import hashlib
import json
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from segmentation_models_pytorch.encoders import encoders
    s = encoders["resnet50"]["pretrained_settings"]["imagenet"]
    hf_hub_download(s["repo_id"], filename="config.json", revision=s["revision"])
    path = hf_hub_download(s["repo_id"], filename="model.safetensors", revision=s["revision"])
    blob = open(path, "rb").read()
    sd = load_file(path, device="cpu")

    from build import build_model
    model = build_model(cfg, "foundation_imagenet", 2, 1)       # as training builds it
    enc = model.encoder.state_dict()
    # The file also holds ImageNet's classifier (fc.weight, fc.bias), which smp's ResNet encoder drops
    # on loading, and no batch counters (num_batches_tracked), which start at zero.
    expected = [k for k in sd if k != "conv1.weight" and not k.startswith("fc.")]
    same = sorted(k for k in expected if k in enc and torch.equal(sd[k], enc[k]))
    w3, w2 = sd["conv1.weight"], enc["conv1.weight"]
    first = bool(w2.shape[1] == 2 and torch.allclose(w2[:, 0], w3[:, 0] * 1.5) and torch.allclose(w2[:, 1], w3[:, 1] * 1.5))
    rest = sorted(set(enc) - set(same) - {"conv1.weight"})
    out = {"repo_id": s["repo_id"], "revision": s["revision"], "file": "model.safetensors", "bytes": len(blob),
           "sha256": hashlib.sha256(blob).hexdigest(), "tensors_in_file": len(sd),
           "classifier_tensors_dropped": sorted(k for k in sd if k.startswith("fc.")),
           "encoder_tensors": len(enc), "loaded_unchanged": len(same),
           "first_layer": "VV = red filters x 3/2, VH = green filters x 3/2 (smp patch_first_conv)",
           "first_layer_as_expected": first,
           "encoder_tensors_not_in_file": rest}
    if not first or len(same) != len(expected) or any(not k.endswith("num_batches_tracked") for k in rest):
        raise SystemExit(f"ImageNet weights did not load as expected: {out}")
    path = os.path.join(cfg["paths"]["results"], "imagenet_weights.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
