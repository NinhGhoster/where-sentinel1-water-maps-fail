"""Segmentation metrics — regime-stratified IoU and F1 (PLAN §3.4).

The core reporting unit is **per-regime AND aggregate** IoU/F1: the companion
review's central argument is that aggregate metrics hide regime-level failure.
"""
from collections import defaultdict
import torch


def iou_f1(pred_logits, target, thr=0.5, eps=1e-7):
    """IoU and F1 for one (logits, mask) pair or batch."""
    p = (torch.sigmoid(pred_logits) >= thr)
    t = target.bool()
    inter = (p & t).sum().float()
    union = (p | t).sum().float()
    tp, fp, fn = inter, (p & ~t).sum().float(), (~p & t).sum().float()
    iou = ((inter + eps) / (union + eps)).item()
    f1 = ((2 * tp + eps) / (2 * tp + fp + fn + eps)).item()
    return iou, f1


def confusion(pred, target, n_classes, ignore_index=None):
    """Confusion counts [K, K] (rows: truth, columns: prediction) for integer
    label tensors of the same shape; pixels labelled ignore_index are skipped."""
    p, t = pred.reshape(-1).long(), target.reshape(-1).long()
    if ignore_index is not None:
        keep = t != ignore_index
        p, t = p[keep], t[keep]
    return torch.bincount(t * n_classes + p, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def _ratio(num, den):
    return float(num) / float(den) if den > 0 else None     # undefined, not zero


def scores_from_counts(tp, fp, fn):
    """IoU, F1, precision and recall from summed pixel counts. A score whose
    denominator is zero is None (reported as such), never a silent 0 or 1."""
    return {"iou": _ratio(tp, tp + fp + fn), "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def class_scores(cm, names):
    """Per-class scores from a confusion matrix, keyed by class name."""
    cm = cm.long()
    out = {}
    for k, name in enumerate(names):
        tp = int(cm[k, k])
        out[name] = scores_from_counts(tp, int(cm[:, k].sum()) - tp, int(cm[k, :].sum()) - tp)
        out[name]["support"] = int(cm[k, :].sum())
    return out


def binary_counts(pred, target, mask=None):
    """tp, fp, fn of boolean prediction vs boolean truth, inside an optional
    boolean mask (a land-cover or terrain stratum)."""
    pred, target = pred.bool(), target.bool()
    if mask is not None:
        mask = mask.bool()
        pred, target = pred & mask, target & mask
    return int((pred & target).sum()), int((pred & ~target).sum()), int((~pred & target).sum())


def regime_stratified(preds, targets, regimes, thr=0.5):
    """preds/targets: iterables of per-sample logits/masks; regimes: per-sample
    regime label. Returns {regime: (IoU, F1), 'aggregate': (IoU, F1)}."""
    buckets = defaultdict(list)
    for pl, tg, rg in zip(preds, targets, regimes):
        buckets[rg].append((pl, tg))
        buckets["aggregate"].append((pl, tg))
    out = {}
    for rg, items in buckets.items():
        pl = torch.stack([i[0] for i in items])
        tg = torch.stack([i[1] for i in items])
        out[rg] = iou_f1(pl, tg, thr)
    return out
