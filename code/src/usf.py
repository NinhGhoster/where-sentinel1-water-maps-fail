"""UrbanSARFloods (Zhao, Xiong and Zhu, 2024, CVPR Workshops): flooded open
areas and flooded urban areas, labelled separately.

Source: huggingface.co/datasets/S1Floodbenchmark/UrbanSARFloods_v1 (CC BY 4.0),
fetched by scripts/download_urbansarfloods.pbs. Layout after extraction:

    <root>/urban_sar_floods/{01_NF,02_FO,03_FU}/{SAR,GT}/<chip>.tif
    <root>/urban_sar_floods/Train_dataset.txt, Valid_dataset.txt
    <root>/testing_case_orig/<event>/*_SAR.tif, *_GT.tif     (see scene_paths)

Chips are 512 x 512 pixels in EPSG:4326; the test scenes lie on a grid of
0.00016666 degrees (0.6 arc seconds, about 18.5 m north to south; gdalinfo,
2026-10-13). Per Zhao et al. (2024, Sec. 3), each SAR file
holds 8 bands: pre-event intensity VV, VH; post-event intensity VV, VH;
pre-event coherence VV, VH; co-event coherence VV, VH; intensity in dB. The
order in the files is checked by scripts/inspect_urbansarfloods.py, and
training refuses to start until config urbansarfloods.bands_checked is true.
Labels: 0 non-flood, 1 flooded open area, 2 flooded urban area. The test
events (Weihui, Jubba, Nova Kakhovka) are full scenes, scored whole, as Zhao
et al. scored them.

Needs rasterio and torch only (no torchgeo), so the smoke test can run it.
"""
import glob
import os
import time

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import DataLoader, Dataset

from inputs import standardise
from metrics import confusion

CLASSES = ("non-flood", "open flood", "urban flood")
IGNORE = 255


def _chip_id(name):
    """Chip identity from any of its file names or list entries:
    '../03_FU/GT/20190329_Iran_ID_17_19_GT.tif', '03_FU/SAR/20190329_Iran_ID_17_19_SAR.tif'
    and '20190329_Iran_ID_17_19' all give '20190329_Iran_ID_17_19'. (The dataset's
    lists name the label files; the image files end in _SAR, the labels in _GT.)"""
    stem = os.path.splitext(os.path.basename(name.strip()))[0]
    for suffix in ("_SAR", "_GT"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _index(base, kind):
    """{chip id: path} of every <class folder>/<kind>/*.tif; a chip id found twice is an error."""
    out = {}
    for p in glob.glob(os.path.join(base, "*", kind, "*.tif")):
        c = _chip_id(p)
        if c in out:
            raise ValueError(f"chip {c} appears twice among the {kind} files: {out[c]}, {p}")
        out[c] = p
    return out


class UrbanSARFloods(Dataset):
    """Training or validation chips of UrbanSARFloods.

    split: "train" or "valid" (the dataset's own Train_dataset.txt and
    Valid_dataset.txt). bands: 0-based band indices to load. cache: read every
    chip once, here, and serve it from memory afterwards (2 bands: 2.4 MB a chip,
    15 GB for training and validation together). Read from the files at every
    epoch, the chips had kept the GPU idle (one 8-band run: 325 SU, GPU 1% busy).
    The chips served are the same either way (smoke_test.py, check_usf_cache.py)."""

    def __init__(self, root, split, bands, ignore_index=IGNORE, cache=False, threads=None):
        base = os.path.join(root, "urban_sar_floods")
        lst = os.path.join(base, {"train": "Train_dataset.txt", "valid": "Valid_dataset.txt"}[split])
        sar, gt = _index(base, "SAR"), _index(base, "GT")
        self.items, missing = [], []
        with open(lst) as f:
            for line in f:
                if not line.strip():
                    continue
                c = _chip_id(line.split()[0])
                if c not in sar or c not in gt:
                    missing.append(c)
                    continue
                self.items.append((sar[c], gt[c]))
        if missing:
            raise FileNotFoundError(f"{len(missing)} chips in {os.path.basename(lst)} lack a SAR or GT "
                                    f"file, e.g. {missing[:3]}; check the list format against "
                                    f"scripts/inspect_urbansarfloods.py")
        self.bands = [int(b) + 1 for b in bands]           # rasterio counts from 1
        self.ignore_index = ignore_index
        self.cache = None
        if cache:
            self._fill_cache(threads or len(os.sched_getaffinity(0)))

    def __len__(self):
        return len(self.items)

    def _read(self, i):
        sar_path, gt_path = self.items[i]
        with rasterio.open(sar_path) as f:
            x = f.read(self.bands).astype(np.float32)
        with rasterio.open(gt_path) as f:
            y = f.read(1).astype(np.int64)
        y[no_data(x) | ~np.isin(y, (0, 1, 2))] = self.ignore_index
        return np.nan_to_num(x, nan=0.0), y

    def _fill_cache(self, threads):
        """Read every chip once, by several threads (rasterio releases the GIL while
        it reads), into one image array and one label array (uint8: 0, 1, 2 and the
        ignore index)."""
        from concurrent.futures import ThreadPoolExecutor
        if not 0 <= self.ignore_index <= 255:
            raise ValueError(f"ignore_index {self.ignore_index} does not fit the uint8 label cache")
        t0 = time.time()
        x0, y0 = self._read(0)
        xs = np.empty((len(self.items),) + x0.shape, np.float32)
        ys = np.empty((len(self.items),) + y0.shape, np.uint8)

        def put(i):
            x, y = self._read(i)
            if x.shape != x0.shape or y.shape != y0.shape:
                raise ValueError(f"{self.items[i][0]}: image {x.shape}, label {y.shape}; "
                                 f"the first chip has {x0.shape}, {y0.shape}")
            xs[i], ys[i] = x, y

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(put, range(len(self.items))))
        self.cache = (xs, ys)
        print(f"cached {len(self.items)} chips ({(xs.nbytes + ys.nbytes) / 1e9:.1f} GB) "
              f"in {time.time() - t0:.0f}s with {threads} threads", flush=True)

    def __getitem__(self, i):
        if self.cache is None:
            x, y = self._read(i)
        else:
            x, y = self.cache[0][i].copy(), self.cache[1][i].astype(np.int64)   # copies: the cache stays as read
        return {"image": torch.from_numpy(x), "mask": torch.from_numpy(y)}


def no_data(x):
    """Pixels [H, W] without data in the bands read [C, H, W]: any band NaN, or every
    band exactly 0. Some chips fill gaps with 0, which in dB would read as a bright
    1.0 power return (one of 60 sampled chips, inspect_urbansarfloods.txt)."""
    return ~np.isfinite(x).all(axis=0) | (x == 0).all(axis=0)


def to_xy_usf(sample):
    """Batch dict -> (image [B, C, H, W] standardised per chip, labels [B, H, W])."""
    return standardise(sample["image"].float()), sample["mask"].long()


def usf_loaders(root, bands, batch=16, num_workers=4, cache=True):
    tr = UrbanSARFloods(root, "train", bands, cache=cache)
    va = UrbanSARFloods(root, "valid", bands, cache=cache)
    return (DataLoader(tr, batch_size=batch, shuffle=True, num_workers=num_workers, drop_last=True),
            DataLoader(va, batch_size=batch, shuffle=False, num_workers=num_workers))


def class_weights(ds, n_classes=3, sample=400, power=0.5, seed=0, ignore_index=IGNORE):
    """Inverse-frequency class weights (to the given power, normalised to mean
    1) from the labels of a fixed random sample of training chips. Returns the
    weights and the pixel counts they came from, both reported with the run."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(sample, len(ds)), replace=False)
    counts = np.zeros(n_classes, dtype=np.int64)
    for i in idx:
        y = ds[int(i)]["mask"].numpy()
        y = y[y != ignore_index]
        counts += np.bincount(y, minlength=n_classes)[:n_classes]
    freq = counts / max(counts.sum(), 1)
    present = freq > 0
    w = np.zeros(n_classes)
    w[present] = (1.0 / freq[present]) ** power
    if not present.all():          # a weight of 0 would drop the class from the loss
        print(f"WARNING: classes {np.flatnonzero(~present).tolist()} absent from the {len(idx)} sampled "
              f"chips; given the largest weight of the others", flush=True)
        w[~present] = w[present].max()
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32), counts.tolist()


def scene_paths(root, event):
    """SAR and label file of one full test scene. The names do not all follow
    the folder (testing_case_orig/20231201_Jubba_1 holds 20231201_Jubba_SAR.tif
    beside 20231201_Jubba_1_GT.tif), so each folder must hold exactly one
    *_SAR.tif and one *_GT.tif."""
    d = os.path.join(root, "testing_case_orig", event)
    found = []
    for kind in ("SAR", "GT"):
        hits = sorted(glob.glob(os.path.join(d, f"*_{kind}.tif")))
        if len(hits) != 1:
            raise FileNotFoundError(f"{d}: expected one *_{kind}.tif, found {len(hits)}")
        found.append(hits[0])
    return found[0], found[1]


@torch.no_grad()
def scene_confusion(model, sar_path, gt_path, bands, dev, n_classes=3, tile=512, batch=8,
                    ignore_index=IGNORE):
    """Score a model over a whole test scene: tile it, standardise each tile
    as training standardised each chip, predict, and sum the confusion matrix
    over every labelled pixel. Edge tiles are padded with zeros and cropped.
    The model runs in float32 (float16 until 2026-10-13; see src/train.py)."""
    cm = torch.zeros(n_classes, n_classes, dtype=torch.long)
    with rasterio.open(sar_path) as s, rasterio.open(gt_path) as g:
        if (s.width, s.height) != (g.width, g.height):
            raise ValueError(f"{os.path.basename(sar_path)} is {s.width}x{s.height} but its labels "
                             f"are {g.width}x{g.height}")
        wins = [Window(c, r, min(tile, s.width - c), min(tile, s.height - r))
                for r in range(0, s.height, tile) for c in range(0, s.width, tile)]
        bidx = [int(b) + 1 for b in bands]
        for k in range(0, len(wins), batch):
            xs, ys = [], []
            for w in wins[k:k + batch]:
                x = s.read(bidx, window=w).astype(np.float32)
                y = g.read(1, window=w).astype(np.int64)
                y[no_data(x) | ~np.isin(y, (0, 1, 2))] = ignore_index
                if (y != ignore_index).sum() == 0:
                    continue
                xt = standardise(torch.from_numpy(np.nan_to_num(x, nan=0.0))[None])[0]
                pad = torch.zeros(len(bidx), tile, tile)
                pad[:, :x.shape[1], :x.shape[2]] = xt
                xs.append(pad)
                ys.append(torch.from_numpy(y))
            if not xs:
                continue
            pred = model(torch.stack(xs).to(dev)).argmax(1).cpu()     # float32, as validation
            for p, y in zip(pred, ys):
                cm += confusion(p[:y.shape[0], :y.shape[1]], y, n_classes, ignore_index)
    return cm
