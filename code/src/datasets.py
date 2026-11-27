"""Datasets for SAR flood segmentation (PLAN P1/P2).

Primary training corpus: **MMFlood** (Montello et al., 2022) — Sentinel-1 SAR
flood delineation, via torchgeo (auto-download). MMFlood is a torchgeo
*GeoDataset*, so fixed-size patches are drawn with a GeoSampler.

The Northern Vietnam regime-stratified TEST set (the study's OOD evaluation,
PLAN P1) is built separately from S1 + EMSR/UNOSAT and labelled by
regime_label.py; a loader stub is below for when those chips exist.

NOTE: `to_xy` normalisation + the channel/mask layout are verified against a
real MMFlood sample once the download completes (see scripts/check_sample.py).
"""
import os
import sys

import torch
from torch.utils.data import DataLoader
from torchgeo.datasets import MMFlood, stack_samples

sys.path.insert(0, os.path.dirname(__file__))
from torchgeo.samplers import RandomGeoSampler, GridGeoSampler


def mmflood_loaders(root, patch=512, batch=16, length=2000, num_workers=4,
                    include_dem=False):
    """Return (train_dl, val_dl) over MMFlood S1 patches."""
    train_ds = MMFlood(root=root, split="train", include_dem=include_dem)
    val_ds = MMFlood(root=root, split="val", include_dem=include_dem)
    train_dl = DataLoader(
        train_ds, batch_size=batch,
        sampler=RandomGeoSampler(train_ds, size=patch, length=length),
        collate_fn=stack_samples, num_workers=num_workers)
    val_dl = DataLoader(
        val_ds, batch_size=batch,
        sampler=GridGeoSampler(val_ds, size=patch, stride=patch),
        collate_fn=stack_samples, num_workers=num_workers)
    return train_dl, val_dl


def to_xy(sample):
    """torchgeo sample dict -> (image [B,2,H,W] VV/VH, mask [B,1,H,W] {0,1})."""
    x = torch.nan_to_num(sample["image"].float(), nan=0.0)
    x = x[:, :2] if x.shape[1] > 2 else x          # keep S1 VV/VH
    x = 10 * torch.log10(x.clamp(min=1e-3))        # MMFlood S1 linear intensity -> dB
    x = (x.clamp(-30, 5) + 30) / 35.0              # -> ~[0,1], robust to bright outliers
    y = sample["mask"].float()
    if y.ndim == 3:
        y = y.unsqueeze(1)
    return x, (y > 0).float()


def _flood_collate(batch):
    return {"image": torch.stack([b["image"] for b in batch]),
            "mask": torch.stack([b["mask"] for b in batch])}


def flood_s1_loaders(root, batch=16, num_workers=4):
    """Sen1Floods11 (Copernicus-Bench flood_s1) loaders -- indexed S1 chips."""
    from torchgeo.datasets import CopernicusBenchFloodS1
    tr = CopernicusBenchFloodS1(root=root, split="train")
    va = CopernicusBenchFloodS1(root=root, split="val")
    return (DataLoader(tr, batch_size=batch, shuffle=True, num_workers=num_workers, collate_fn=_flood_collate),
            DataLoader(va, batch_size=batch, shuffle=False, num_workers=num_workers, collate_fn=_flood_collate))


INVALID = 3      # Kuro Siwo's "Invalid pixels": ignore_index 3 in its own trainers and in Copernicus-Bench


def to_xy_flood(sample, target="water"):
    """CopernicusBenchFloodS1 sample -> (image [B,2,H,W], mask [B,1,H,W] {0,1}, valid [B,1,H,W] bool).
    Reference: 0 No Water, 1 Permanent Waters, 2 Floods, 3 Invalid pixels.
      target='water' -> 1 or 2 (permanent water and flood); 'flood' -> 2 only.
    valid is False where the reference is 3. Those pixels are neither water nor land: they enter no
    loss and no score (PREREGISTRATION.md, 2026-11-16). Until then this function took every value of
    1 or more as water, the defect behind the runs now in results/label3_as_water/."""
    x = sample["image"].float()
    if x.ndim == 5:
        x = x[:, -1]                       # bi-temporal -> post-flood acquisition
    x = torch.nan_to_num(x, nan=0.0)
    mu = x.mean(dim=(-2, -1), keepdim=True)
    sd = x.std(dim=(-2, -1), keepdim=True) + 1e-6
    x = ((x - mu) / sd).clamp(-3, 3)       # per-image standardise, clip outliers
    m = sample["mask"].float()
    if m.ndim == 3:
        m = m.unsqueeze(1)
    if ((m < 0) | (m > INVALID)).any():
        raise ValueError(f"reference values outside 0 to {INVALID}: {m.unique().tolist()}")
    y = ((m == 1) | (m == 2)).float() if target == "water" else (m == 2).float()
    return x, y, m != INVALID


def dfc_loaders(root, batch=16, num_workers=4):
    """DFC2020 (Copernicus-Bench) S1 loaders for binary WATER segmentation."""
    from torchgeo.datasets import CopernicusBenchDFC2020S1
    tr = CopernicusBenchDFC2020S1(root=root, split="train")
    va = CopernicusBenchDFC2020S1(root=root, split="val")
    return (DataLoader(tr, batch_size=batch, shuffle=True, num_workers=num_workers, collate_fn=_flood_collate),
            DataLoader(va, batch_size=batch, shuffle=False, num_workers=num_workers, collate_fn=_flood_collate))


def to_xy_dfc(sample):
    """DFC2020 sample -> (image [B,2,H,W], mask [B,1,H,W]; target = Water, class 10)."""
    x = sample["image"].float()
    if x.ndim == 5:
        x = x[:, -1]
    x = torch.nan_to_num(x, nan=0.0)
    mu = x.mean(dim=(-2, -1), keepdim=True); sd = x.std(dim=(-2, -1), keepdim=True) + 1e-6
    x = ((x - mu) / sd).clamp(-3, 3)
    m = sample["mask"].float()
    if m.ndim == 3:
        m = m.unsqueeze(1)
    return x, (m == 10).float()


class OODFloodDataset(torch.utils.data.Dataset):
    """Cross-region split of Sen1Floods11: chips selected by held-out region.
    ood_split.json maps region -> [(official_split, idx)]; pools the official
    train/val/test into a region-based train vs held-out-region test."""

    def __init__(self, root, regions):
        import json
        from torchgeo.datasets import CopernicusBenchFloodS1
        self.ds = {s: CopernicusBenchFloodS1(root=root, split=s) for s in ("train", "val", "test")}
        ri = json.load(open(f"{root}/ood_split.json"))["region_index"]
        self.items = [tuple(x) for r in regions for x in ri[r]]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        s, i = self.items[k]
        return self.ds[s][i]


def flood_s1_ood_loaders(root, batch=16, num_workers=4):
    """Train on training regions; evaluate on entirely held-out regions (OOD).
    June protocol: the held-out events also chose the epoch (see cb_* below)."""
    import json
    sp = json.load(open(f"{root}/ood_split.json"))
    tr = OODFloodDataset(root, sp["train_regions"])
    te = OODFloodDataset(root, sp["test_regions"])
    return (DataLoader(tr, batch_size=batch, shuffle=True, num_workers=num_workers, collate_fn=_flood_collate),
            DataLoader(te, batch_size=batch, shuffle=False, num_workers=num_workers, collate_fn=_flood_collate))


# Clean protocol (2026-10-11): train, validation (chooses the epoch) and test
# (only scored) are separate for every task. Data names cb_* keep these runs'
# files apart from the June runs'.

class ItemsDataset(torch.utils.data.Dataset):
    """Copernicus-Bench flood_s1 chips listed as (official split, index)."""

    def __init__(self, root, items):
        from torchgeo.datasets import CopernicusBenchFloodS1
        self.ds = {s: CopernicusBenchFloodS1(root=root, split=s) for s in ("train", "val", "test")}
        self.items = list(items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        s, i = self.items[k]
        return self.ds[s][i]


def _three(tr, va, te, batch, num_workers):
    kw = dict(batch_size=batch, num_workers=num_workers, collate_fn=_flood_collate)
    return DataLoader(tr, shuffle=True, **kw), DataLoader(va, shuffle=False, **kw), DataLoader(te, shuffle=False, **kw)


def cb_flood_events_loaders(root, batch=16, num_workers=4):
    """Event-held-out: train and validation chips from the 15 training events
    (Copernicus-Bench's own val split is the validation part), test = every
    chip of the 5 held-out events, in OODFloodDataset order (splits.event_split)."""
    import json
    from splits import event_split
    sp = event_split(json.load(open(f"{root}/ood_split.json")))
    return _three(*(ItemsDataset(root, sp[k]) for k in ("train", "val", "test")), batch, num_workers)


def cb_flood_id_loaders(root, batch=16, num_workers=4):
    """In-distribution: Copernicus-Bench flood_s1's own train, val and test splits."""
    from torchgeo.datasets import CopernicusBenchFloodS1
    return _three(*(CopernicusBenchFloodS1(root=root, split=s) for s in ("train", "val", "test")),
                  batch, num_workers)


def cb_dfc_loaders(root, batch=16, num_workers=4):
    """DFC2020 water: Copernicus-Bench's own train, val and test splits."""
    from torchgeo.datasets import CopernicusBenchDFC2020S1
    return _three(*(CopernicusBenchDFC2020S1(root=root, split=s) for s in ("train", "val", "test")),
                  batch, num_workers)


class NVRegimeTestSet(torch.utils.data.Dataset):
    """Northern Vietnam regime-stratified test chips (built in PLAN P1).

    Expects a directory of {chip_id}_s1.pt (2xHxW), {chip_id}_mask.pt (1xHxW)
    and a regimes.csv mapping chip_id -> {urban,deltaic,coastal,mountainous}.
    Returns (image, mask, regime) so eval.py can stratify.
    """
    def __init__(self, root):
        import csv
        import os
        self.root = root
        self.items = []
        with open(os.path.join(root, "regimes.csv")) as f:
            for row in csv.DictReader(f):
                self.items.append((row["chip_id"], row["regime"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import os
        cid, regime = self.items[i]
        x = torch.load(os.path.join(self.root, f"{cid}_s1.pt")).float()
        y = torch.load(os.path.join(self.root, f"{cid}_mask.pt")).float()
        return x, (y > 0).float(), regime
