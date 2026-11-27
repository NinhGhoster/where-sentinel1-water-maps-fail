"""Input-layer helpers that need neither torchgeo nor smp (unit-testable anywhere).

The Sentinel-1-pretrained encoders (torchgeo ResNet50, SSL4EO-S12 MoCo /
SoftCon / DeCUR) expect two input channels, VV and VH backscatter. A dataset
with more bands (UrbanSARFloods: pre- and post-event intensity plus coherence)
would otherwise leave the first convolution randomly initialised, because
foundation.build_seg_model copies only tensors whose shapes match. That would
quietly remove part of the prior under test. inflate_conv instead builds the
first-layer weights from the pretrained VV and VH filters.
"""
import torch


def inflate_conv(weight, roles):
    """Map a pretrained first-layer weight [out, 2, k, k] (VV, VH) onto the
    channels of a new input.

    roles: one entry per input channel, "vv", "vh" or None. A VV or VH channel
    gets the pretrained filter for that polarisation, divided by the number of
    channels sharing it, so a stack of pre- and post-event intensity starts
    with the same response scale as one image. A None channel (coherence, which
    the encoder never saw) starts at zero and is learnt in fine-tuning."""
    if weight.ndim != 4 or weight.shape[1] != 2:
        raise ValueError(f"expected a [out, 2, k, k] VV/VH weight, got {tuple(weight.shape)}")
    bad = [r for r in roles if r not in ("vv", "vh", None)]
    if bad:
        raise ValueError(f"unknown input roles {bad}; use 'vv', 'vh' or None")
    share = {r: max(sum(1 for x in roles if x == r), 1) for r in ("vv", "vh")}
    out = torch.zeros(weight.shape[0], len(roles), *weight.shape[2:], dtype=weight.dtype)
    for c, role in enumerate(roles):
        if role is not None:
            out[:, c] = weight[:, 0 if role == "vv" else 1] / share[role]
    return out


def standardise(x, eps=1e-6, clip=3.0):
    """Per-image, per-channel standardisation, as every loader in this study
    applies it: x [B, C, H, W] -> zero mean, unit SD, clipped to +-clip."""
    mu = x.mean(dim=(-2, -1), keepdim=True)
    sd = x.std(dim=(-2, -1), keepdim=True) + eps
    return ((x - mu) / sd).clamp(-clip, clip)
