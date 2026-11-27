"""Segmentation models (PLAN P2/P3).

UNet is width-parameterized so the *same architecture* serves two roles:
  * baseline       width=32   (~8M params, from scratch)
  * scale-matched  width=160  (~param-matched to a foundation model, from
    scratch, NO pretraining) — the load-bearing CONTROL that separates
    pretraining *priors* from parameter *count* (PLAN §3.2).

Foundation-model backbones (Prithvi/Clay/DOFA) + LoRA/adapters live in
foundation.py. Pure PyTorch; runs on CPU/MPS for the smoke test, GPU on the PBS cluster.
"""
import torch
import torch.nn as nn


def _block(ci, co):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
        nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Width-parameterized 4-level U-Net. `width` = channels of the first
    encoder block; channels double per downsample."""

    def __init__(self, in_channels=2, n_classes=1, width=32):
        super().__init__()
        w = [width, width * 2, width * 4, width * 8, width * 16]
        self.e1, self.e2 = _block(in_channels, w[0]), _block(w[0], w[1])
        self.e3, self.e4 = _block(w[1], w[2]), _block(w[2], w[3])
        self.bott = _block(w[3], w[4])
        self.pool = nn.MaxPool2d(2)
        self.up4, self.d4 = nn.ConvTranspose2d(w[4], w[3], 2, 2), _block(w[4], w[3])
        self.up3, self.d3 = nn.ConvTranspose2d(w[3], w[2], 2, 2), _block(w[3], w[2])
        self.up2, self.d2 = nn.ConvTranspose2d(w[2], w[1], 2, 2), _block(w[2], w[1])
        self.up1, self.d1 = nn.ConvTranspose2d(w[1], w[0], 2, 2), _block(w[1], w[0])
        self.head = nn.Conv2d(w[0], n_classes, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        b = self.bott(self.pool(e4))
        d4 = self.d4(torch.cat([self.up4(b), e4], 1))
        d3 = self.d3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.d2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)


def build_unet(cfg_model, in_channels=2, n_classes=1):
    return UNet(in_channels=in_channels, n_classes=n_classes, width=cfg_model["width"])


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    for name, width in [("baseline", 32), ("scale-matched", 160)]:
        m = UNet(in_channels=2, width=width)
        y = m(torch.randn(2, 2, 128, 128))
        print(f"{name:14s} width={width:3d}  params={count_params(m)/1e6:6.1f}M  out={tuple(y.shape)}")
