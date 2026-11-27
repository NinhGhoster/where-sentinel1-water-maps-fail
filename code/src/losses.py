"""Losses that need neither torchgeo nor smp, so the smoke test runs anywhere.

The binary water loss (Tversky + weighted BCE) stays in train.py, where the
earlier runs used it; this module adds the multiclass loss for UrbanSARFloods.
"""
import torch
import torch.nn.functional as F


def multiclass_loss(logits, y, weights=None, ignore_index=255, dice_classes=(1, 2), eps=1.0):
    """Class-weighted cross-entropy plus soft Dice over the flood classes.

    logits [B, K, H, W]; y [B, H, W] integer labels, ignore_index for no-data.
    Urban flood pixels are rare (Zhao et al. 2024 report imbalance ratios above
    1000), so the cross-entropy is weighted and the flood classes also enter
    through a Dice term, which does not depend on how many background pixels
    a chip contains."""
    ce = F.cross_entropy(logits.float(), y, weight=weights, ignore_index=ignore_index)
    valid = (y != ignore_index).float()
    p = torch.softmax(logits.float(), dim=1)
    y0 = torch.where(y == ignore_index, torch.zeros_like(y), y)
    dice = logits.new_zeros((), dtype=torch.float32)
    for k in dice_classes:
        pk = p[:, k] * valid
        tk = (y0 == k).float() * valid
        dice = dice + 1 - (2 * (pk * tk).sum() + eps) / (pk.sum() + tk.sum() + eps)
    return ce + dice / max(len(dice_classes), 1)
