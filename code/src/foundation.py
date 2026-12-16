"""Foundation-model arm + scale-matched control (PLAN §3.2), via torchgeo's
Sentinel-1-pretrained backbones (geospatial foundation models pretrained on S1
SAR with MAE / FG-MAE / MoCo / DINOv2 / SoftCon) as the U-Net encoder.

The priors-vs-scale comparison is exact: the SAME architecture, the only change
being pretrained-on-S1 weights vs random init.

  build_seg_model(pretrained=True)   # foundation: S1 pretraining priors
  build_seg_model(pretrained=False)  # scale-matched control: random init
  add_lora(model)                    # parameter-efficient adaptation

NOTE: the encoder-weight transfer is validated on the PBS cluster (scripts/check_fm.py) —
torchgeo and smp both use timm ResNet50, so keys should align; the transfer
count is logged so a mismatch is visible.
"""
import segmentation_models_pytorch as smp
import torch
import torchgeo.models as tgm

from inputs import inflate_conv

# default S1-pretrained weights per encoder (FG-MAE / MoCo are strong SAR priors)
S1_WEIGHTS = {
    "moco": tgm.ResNet50_Weights.SENTINEL1_ALL_MOCO,
    "softcon": tgm.ResNet50_Weights.SENTINEL1_GRD_SOFTCON,
    "decur": tgm.ResNet50_Weights.SENTINEL1_ALL_DECUR,
}


def build_seg_model(encoder="resnet50", pretrained=True, in_channels=2, classes=1, weights="moco",
                    roles=None):
    """U-Net with a torchgeo encoder. pretrained=True loads S1 SAR priors;
    pretrained=False is the scale-matched control (random init, same arch).

    roles: for an input other than VV, VH, the polarisation of each channel
    ("vv", "vh" or None); the pretrained first layer is mapped onto it by
    inputs.inflate_conv instead of being left at random.

    weights="imagenet" (the ImageNet control, PREREGISTRATION.md 2026-12-15): the
    encoder starts from the ImageNet weights that segmentation-models-pytorch
    distributes (smp-hub/resnet50.imagenet at the revision smp 0.5.0 pins), and smp
    maps their three-channel first layer onto the two channels as it does for any
    input (patch_first_conv: VV takes the red filters and VH the green, both times
    3/2). Only for VV, VH input; GPU nodes read the weights from the cache that
    scripts/fetch_imagenet_weights.py fills (HF_HUB_OFFLINE=1)."""
    if pretrained and weights == "imagenet":
        if roles is not None or in_channels != 2:
            raise ValueError("the ImageNet control is defined for the two-channel VV, VH input only")
        model = smp.Unet(encoder_name=encoder, encoder_weights="imagenet",
                         in_channels=in_channels, classes=classes)
        print(f"foundation: {encoder} encoder from smp's ImageNet weights, first layer mapped onto "
              f"{in_channels} channels by smp")
        return model
    model = smp.Unet(encoder_name=encoder, encoder_weights=None,
                     in_channels=in_channels, classes=classes)
    if pretrained:
        weights = S1_WEIGHTS[weights]
        backbone = getattr(tgm, encoder)(weights=weights)   # S1-pretrained timm model
        src, dst = backbone.state_dict(), model.encoder.state_dict()
        keep = {k: v for k, v in src.items() if k in dst and v.shape == dst[k].shape}
        # The pretrained first layer expects VV, VH. Given roles, map it onto the input's
        # channels even when the shapes already match: UrbanSARFloods stores VH before VV.
        # Without roles (Kuro Siwo, DFC2020: VV, VH) it is loaded as it is.
        if "conv1.weight" in src and (roles is not None or "conv1.weight" not in keep):
            if roles is None or len(roles) != in_channels:
                raise ValueError(f"{in_channels}-channel input: give one role per channel so the "
                                 f"pretrained first layer can be mapped, not dropped")
            keep["conv1.weight"] = inflate_conv(src["conv1.weight"], roles)
            print(f"foundation: first layer mapped onto {in_channels} channels as {roles}")
        dst.update(keep)
        model.encoder.load_state_dict(dst)
        print(f"foundation: loaded {len(keep)}/{len(dst)} encoder tensors from {weights}")
    return model


def add_lora(model, r=8):
    """LoRA on the pretrained ENCODER (efficient prior adaptation) while the
    randomly-initialised decoder + head train FULLY -- freezing them collapses IoU."""
    from peft import LoraConfig, get_peft_model
    enc = [n for n, m in model.named_modules()
           if n.startswith("encoder") and isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    pm = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, target_modules=enc))
    for n, p in pm.named_parameters():
        if "decoder" in n or "segmentation_head" in n:
            p.requires_grad = True
    return pm


def count_trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":   # validated on the PBS cluster
    fm = build_seg_model(pretrained=True)
    ctrl = build_seg_model(pretrained=False)
    x = torch.randn(2, 2, 256, 256)
    print("foundation out", tuple(fm(x).shape), "| control out", tuple(ctrl(x).shape))
    print("foundation params", count_trainable(fm) / 1e6, "M")
    lm = add_lora(build_seg_model(pretrained=True))
    print("LoRA trainable", count_trainable(lm) / 1e6, "M (vs full encoder)")
