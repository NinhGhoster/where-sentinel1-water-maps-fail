"""Synthetic end-to-end pipeline smoke test (PLAN P2).

Proves data -> UNet -> train step -> regime-stratified eval runs end-to-end,
on CPU/MPS/GPU, in seconds, with NO real data and NO GPU required. Run this
before spending a single PBS cluster GPU-hour.

    python scripts/smoke_test.py     # from code/  (adds src/ to path)

Since 2026-10-11 it also checks, against answers known in advance, every
piece the regime-stratified study adds: the three-class loss and confusion
scores, the land-cover and slope strata, the first-layer mapping of the
pretrained encoder, and the UrbanSARFloods reader and whole-scene scoring on
small synthetic GeoTIFFs. Needs torch, numpy, PyYAML and rasterio; not
torchgeo or smp.
"""
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import torch.nn as nn
from models import UNet, count_params
from metrics import binary_counts, class_scores, confusion, regime_stratified, scores_from_counts


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  ok  {msg}")


def original_pipeline(dev):
    N, C, H, W = 16, 2, 128, 128
    x = torch.randn(N, C, H, W, device=dev)
    y = (x.mean(1, keepdim=True) > 0.3).float()              # synthetic flood mask
    regimes = ["urban", "deltaic", "coastal", "mountainous"] * (N // 4)
    model = UNet(in_channels=C, width=16).to(dev)            # tiny, for speed
    print(f"model params: {count_params(model)/1e6:.2f}M")
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(20):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    print(f"final train loss: {loss.item():.4f}")
    model.eval()
    with torch.no_grad():
        logits = model(x)
    res = regime_stratified(list(logits), list(y), regimes)
    for rg, (iou, f1) in sorted(res.items()):
        print(f"  {rg:12s} IoU={iou:.3f}  F1={f1:.3f}")
    check(loss.item() < loss_fn(torch.zeros_like(y), y).item() + 1.0, "binary loss moved")


def metric_checks():
    # 3 classes; truth rows, prediction columns. 255 is ignored.
    t = torch.tensor([0, 0, 1, 1, 1, 2, 2, 255])
    p = torch.tensor([0, 1, 1, 1, 0, 2, 1, 2])
    cm = confusion(p, t, 3, ignore_index=255)
    check(cm.tolist() == [[1, 1, 0], [1, 2, 0], [0, 1, 1]], "confusion matrix counts")
    sc = class_scores(cm, ("nf", "open", "urban"))
    check(abs(sc["open"]["iou"] - 2 / 5) < 1e-9 and abs(sc["open"]["f1"] - 4 / 7) < 1e-9, "open IoU 2/5, F1 4/7")
    check(abs(sc["urban"]["recall"] - 0.5) < 1e-9 and sc["urban"]["precision"] == 1.0, "urban recall 1/2, precision 1")
    check(scores_from_counts(0, 0, 0)["iou"] is None, "an empty score is None, not 0 or 1")
    pred = torch.tensor([[1, 1], [0, 1]]).bool()
    truth = torch.tensor([[1, 0], [1, 1]]).bool()
    mask = torch.tensor([[1, 1], [1, 0]]).bool()
    check(binary_counts(pred, truth, mask) == (1, 1, 1), "binary counts inside a stratum mask")


def strata_checks():
    from rasterio.transform import from_origin
    from strata import pixel_size_m, slope_degrees, strata_masks
    pw, ph = pixel_size_m(from_origin(0, 0, 30, 30), crs_is_geographic=False)
    dem = np.tile(np.arange(20) * 30 * math.tan(math.radians(10)), (20, 1))   # 10 degree ramp
    s = slope_degrees(dem, pw, ph)
    check(abs(float(s[5:-5, 5:-5].mean()) - 10.0) < 1e-3, "slope of a 10 degree plane")
    gw, gh = pixel_size_m(from_origin(0, 1, 1 / 3600, 1 / 3600), crs_is_geographic=True, centre_lat_deg=60)
    check(abs(gh - 30.887) < 0.05 and abs(gw - gh / 2) < 0.05, "1 arc-second is ~30.9 m, half that eastward at 60N")
    from rasterio.warp import transform as warp
    from strata import ground_pixel_size_m
    (x0,), (y0,) = warp("EPSG:4326", "EPSG:3857", [10.0], [60.0])     # Web Mercator, as Kuro Siwo's chips
    gw, gh = ground_pixel_size_m("EPSG:3857", from_origin(x0 - 50, y0 + 50, 10, 10), 10, 10)
    check(abs(gw - 5.0) < 0.05 and abs(gh - 5.0) < 0.05, "Web Mercator 10 m pixels are 5 m on the ground at 60N")
    (x0,), (y0,) = warp("EPSG:4326", "EPSG:32648", [105.8], [21.0])     # UTM 48N, as the Yagi scene
    gw, gh = ground_pixel_size_m("EPSG:32648", from_origin(x0 - 50, y0 + 50, 10, 10), 10, 10)
    check(abs(gw - 10.0) < 0.06 and abs(gh - 10.0) < 0.06, "UTM 10 m pixels are 10 m on the ground")
    gw, gh = ground_pixel_size_m("EPSG:4326", from_origin(9.99, 60.01, 1 / 3600, 1 / 3600), 10, 10)
    check(abs(gh - 30.887) < 0.05 and abs(gw - 15.44) < 0.05, "and 1 arc-second pixels as before")
    lc = np.array([[50, 40], [10, 0]])
    sl = np.array([[12.0, 3.0], [np.nan, 25.0]])
    m = strata_masks(lc, sl, 10.0)
    check(m["built-up"].sum() == 1 and m["tree cover"][1, 0] and not m["cropland"][0, 0], "WorldCover groups")
    check(m["steep (slope >= 10 deg)"].sum() == 2 and m["gentle (slope < 10 deg)"].sum() == 1, "slope strata skip NaN")


def inflate_checks():
    from inputs import inflate_conv, standardise
    w = torch.randn(4, 2, 3, 3)
    out = inflate_conv(w, ["vv", "vh", "vv", "vh", None, None])
    check(out.shape == (4, 6, 3, 3), "first layer mapped onto 6 channels")
    check(torch.allclose(out[:, 0], w[:, 0] / 2) and torch.allclose(out[:, 3], w[:, 1] / 2), "VV and VH copies halved")
    check(float(out[:, 4:].abs().sum()) == 0.0, "coherence channels start at zero")
    check(torch.allclose(inflate_conv(w, ["vv", "vh"]), w), "two channels: the pretrained layer unchanged")
    sw = inflate_conv(w, ["vh", "vv"])                       # UrbanSARFloods stores VH before VV
    check(torch.allclose(sw[:, 0], w[:, 1]) and torch.allclose(sw[:, 1], w[:, 0]), "VH, VV input: the filters swap")
    from usf import no_data
    xb = np.ones((2, 3, 3), np.float32)
    xb[:, 0, 0] = 0.0                                        # every band 0: a fill value
    xb[0, 1, 1] = 0.0                                        # one band 0: data
    xb[1, 2, 2] = np.nan
    nd = no_data(xb)
    check(nd[0, 0] and not nd[1, 1] and nd[2, 2] and nd.sum() == 2, "no data: all bands 0, or any NaN")
    z = standardise(torch.randn(2, 3, 16, 16) * 5 + 7)
    check(float(z.mean(dim=(-2, -1)).abs().max()) < 0.05, "per-chip standardisation")


def multiclass_checks(dev):
    from build import build_model
    from losses import multiclass_loss
    torch.manual_seed(0)
    x = torch.randn(8, 2, 64, 64, device=dev)
    y = torch.zeros(8, 64, 64, dtype=torch.long, device=dev)
    y[x[:, 0] > 0.8] = 1
    y[x[:, 1] > 1.2] = 2
    y[:, :2, :2] = 255                                          # some no-data
    model = build_model({"models": {"tiny": {"arch": "unet", "width": 8}}}, "tiny", 2, 3).to(dev)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    w = torch.tensor([0.5, 1.0, 1.5], device=dev)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = multiclass_loss(model(x), y, w, 255)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    check(loss.item() < first * 0.7, f"three-class loss fell ({first:.3f} -> {loss.item():.3f})")
    with torch.no_grad():
        cm = confusion(model(x).argmax(1).cpu(), y.cpu(), 3, 255)
    check(cm.sum() == int((y != 255).sum()), "no-data pixels left out of the scores")


def usf_checks():
    import rasterio
    from rasterio.transform import from_origin
    from usf import UrbanSARFloods, class_weights, scene_confusion, scene_paths, to_xy_usf

    def write(path, arr):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        arr = arr if arr.ndim == 3 else arr[None]
        with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1],
                           count=arr.shape[0], dtype=arr.dtype, crs="EPSG:4326",
                           transform=from_origin(0, 1, 0.0002, 0.0002)) as f:
            f.write(arr)

    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as root:
        base = os.path.join(root, "urban_sar_floods")
        names = []
        for k, folder in enumerate(("01_NF", "02_FO", "03_FU")):
            for j in range(2):
                n = f"chip_{k}_{j}"
                names.append(n)
                sar = rng.normal(-15, 3, (8, 32, 32)).astype(np.float32)
                sar[2] += k                                     # a band carrying the class
                gt = np.zeros((32, 32), np.uint8)
                gt[8:16, 8:16] = k
                if j == 1:
                    sar[:, 0, 0] = np.nan                       # a no-data pixel
                write(os.path.join(base, folder, "SAR", n + "_SAR.tif"), sar)       # the real naming
                write(os.path.join(base, folder, "GT", n + "_GT.tif"), gt)
        folder_of = {n: ("01_NF", "02_FO", "03_FU")[int(n.split("_")[1])] for n in names}
        open(os.path.join(base, "Train_dataset.txt"), "w").write(           # as the real lists: label paths
            "\n".join(f"../{folder_of[n]}/GT/{n}_GT.tif" for n in names[:4]) + "\n")
        open(os.path.join(base, "Valid_dataset.txt"), "w").write("\n".join(names[4:]))   # bare ids also resolve
        tr = UrbanSARFloods(root, "train", [2, 3])
        va = UrbanSARFloods(root, "valid", [2, 3])
        check(len(tr) == 4 and len(va) == 2, "train and valid lists resolve (label paths and bare ids)")
        check(all(p.endswith("_SAR.tif") and g.endswith("_GT.tif") and os.path.basename(p)[:-8] == os.path.basename(g)[:-7]
                  for p, g in tr.items), "each image paired with its own label file")
        s = tr[1]
        check(s["image"].shape == (2, 32, 32) and int(s["mask"][0, 0]) == 255, "two bands read; a NaN pixel ignored")
        x, y = to_xy_usf({"image": s["image"][None], "mask": s["mask"][None]})
        check(x.shape == (1, 2, 32, 32) and y.dtype == torch.long, "to_xy_usf shapes")
        w, counts = class_weights(tr, sample=4)
        check(len(counts) == 3 and counts[0] > counts[1] > 0 and abs(float(w.mean()) - 1) < 1e-6,
              "class weights from label counts, mean 1")
        tc = UrbanSARFloods(root, "train", [2, 3], cache=True, threads=2)
        check(all(tc[i][k].dtype == tr[i][k].dtype and torch.equal(tc[i][k], tr[i][k])
                  for i in range(len(tr)) for k in ("image", "mask")),
              "chips served from memory equal the chips read from the files")

        # a 150 x 130 scene scored in 64 px tiles; the model says "open flood" everywhere
        ev = os.path.join(root, "testing_case_orig", "ev")
        gt = rng.integers(0, 3, (130, 150)).astype(np.uint8)
        gt[:5, :] = 255                                         # unlabelled strip
        write(os.path.join(ev, "ev_SAR.tif"), rng.normal(-15, 3, (8, 130, 150)).astype(np.float32))
        write(os.path.join(ev, "ev_GT.tif"), gt)

        class AlwaysOpen(nn.Module):
            def forward(self, x):
                out = torch.zeros(x.shape[0], 3, x.shape[2], x.shape[3])
                out[:, 1] = 1.0
                return out

        cm = scene_confusion(AlwaysOpen(), *scene_paths(root, "ev"), [2, 3], "cpu", tile=64, batch=3)
        truth = [int((gt == c).sum()) for c in range(3)]
        check(cm[:, 1].tolist() == truth and int(cm.sum()) == sum(truth),
              "whole-scene tiling counts every labelled pixel once, edges cropped")

        jub = os.path.join(root, "testing_case_orig", "20231201_Jubba_1")   # as on Hugging Face
        write(os.path.join(jub, "20231201_Jubba_SAR.tif"), np.zeros((8, 4, 4), np.float32))
        write(os.path.join(jub, "20231201_Jubba_1_GT.tif"), np.zeros((4, 4), np.uint8))
        s, g = scene_paths(root, "20231201_Jubba_1")
        check(os.path.basename(s) == "20231201_Jubba_SAR.tif" and os.path.basename(g) == "20231201_Jubba_1_GT.tif",
              "test scene files found when their names differ from the folder")


def split_checks():
    """The clean event-held-out split: validation = the training events' chips in
    Copernicus-Bench's val split, never a held-out event's chip; test = every chip
    of the held-out events, in the June order (so the June strata still apply)."""
    from splits import event_split
    sp = {"train_regions": ["a", "b"], "test_regions": ["c"],
          "region_index": {"a": [["train", 0], ["val", 1], ["test", 2]],
                           "b": [["val", 3], ["train", 4]],
                           "c": [["test", 5], ["val", 6], ["train", 7]]}}
    s = event_split(sp)
    check(s["train"] == [("train", 0), ("test", 2), ("train", 4)], "training chips: train and test splits of training events")
    check(s["val"] == [("val", 1), ("val", 3)], "validation chips: val split of training events only")
    check(s["test"] == [("test", 5), ("val", 6), ("train", 7)], "test chips: every chip of the held-out events, in order")
    check(not set(s["test"]) & (set(s["train"]) | set(s["val"])), "no held-out chip in training or validation")


def strata_zip_checks():
    """stratify_flood_s1.heldout_chips must list the held-out chips in the
    order OODFloodDataset yields them: regions in split order, and within each
    torchgeo split the index into the sorted grid_dict keys."""
    import importlib.util
    import json
    import zipfile
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("stratify_flood_s1", os.path.join(here, "stratify_flood_s1.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    grid = {"train": {"k2": {"path": "1/a"}, "k1": {"path": "1/b"}},
            "val": {"v1": {"path": "2/c"}},
            "test": {"t9": {"path": "3/d"}, "t1": {"path": "3/e"}}}
    with tempfile.TemporaryDirectory() as d:
        zp = os.path.join(d, "flood_s1.zip")
        with zipfile.ZipFile(zp, "w") as z:
            for split, g in grid.items():
                z.writestr(f"flood_s1/grid_dict_{split}.json", json.dumps(g))
                for key, m in g.items():
                    for kind in ("MS1_IVV", "MS1_IVH", "SL1_IVV", "MK0_MLU"):
                        z.writestr(f"flood_s1/data/{m['path']}/{kind}_x_{key}.tif", b"")
        sp = os.path.join(d, "ood_split.json")
        json.dump({"train_regions": ["r0"], "test_regions": ["r2", "r1"],
                   "region_index": {"r0": [["train", 1]], "r1": [["train", 0]],
                                    "r2": [["test", 1], ["val", 0]]}}, open(sp, "w"))
        chips = mod.heldout_chips(zipfile.ZipFile(zp), sp)
    check([c[2] for c in chips] == ["t9", "v1", "k1"], "held-out chips in region order, indexed by sorted keys")
    check(chips[0][3] == "flood_s1/data/3/d/MS1_IVV_x_t9.tif", "each chip's post-event VV file found in the archive")


def invalid_checks():
    """Kuro Siwo's invalid pixels (reference value 3) enter no loss and no score
    (PREREGISTRATION.md, 2026-11-16)."""
    from train import global_iou, seg_loss, water_counts
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(2, 1, 6, 6, generator=g, requires_grad=True)
    y = (torch.rand(2, 1, 6, 6, generator=g) > 0.5).float()
    valid = torch.rand(2, 1, 6, 6, generator=g) > 0.3
    y = y * valid                                             # the loader gives 0 where the reference is invalid
    pw = torch.tensor([3.0])
    masked = seg_loss(logits, y, pw, valid)
    alone = seg_loss(logits[valid], y[valid], pw)             # the same loss over the valid pixels alone
    check(abs(masked.item() - alone.item()) < 1e-5, "the loss with a valid mask equals the loss over the valid pixels")
    masked.backward()
    check(float(logits.grad[~valid].abs().max()) == 0.0 and float(logits.grad[valid].abs().max()) > 0,
          "an invalid pixel sends no gradient")
    full = torch.ones_like(valid)
    check(abs(seg_loss(logits, y, pw, full).item() - seg_loss(logits, y, pw).item()) < 1e-5,
          "with every pixel valid, the masked loss is the unmasked one")

    class Fixed(nn.Module):                                   # predicts water where the first channel is positive
        def forward(self, x):
            return x[:, :1] * 10

    x = torch.tensor([[[[1.0, 1.0, -1.0, -1.0, 1.0, -1.0]]]])
    truth = torch.tensor([[[[1.0, 0.0, 1.0, 0.0, 0.0, 0.0]]]])
    ok = torch.tensor([[[[True, True, True, True, False, False]]]])
    batch = [None]
    check(water_counts(Fixed(), batch, "cpu", lambda s: (x, truth, ok)) == (1, 1, 1),
          "counts leave out an invalid pixel predicted as water")
    check(water_counts(Fixed(), batch, "cpu", lambda s: (x, truth)) == (1, 2, 1), "and count it when no mask is given")
    check(abs(global_iou(Fixed(), batch, "cpu", lambda s: (x, truth, ok)) - 1 / 3) < 1e-5, "the validation IoU likewise")
    try:
        from datasets import to_xy_flood
    except ImportError as e:                                  # torchgeo is not needed by the rest of this test
        print(f"  --  to_xy_flood not checked here: {e}")
        return
    ref = torch.tensor([[[0, 1], [2, 3]]])
    _, yy, vv = to_xy_flood({"image": torch.rand(1, 2, 2, 2), "mask": ref})
    check(yy.flatten().tolist() == [0.0, 1.0, 1.0, 0.0] and vv.flatten().tolist() == [True, True, True, False],
          "reference 1 and 2 are water, 3 is invalid and not water")
    try:
        to_xy_flood({"image": torch.rand(1, 2, 2, 2), "mask": torch.tensor([[[0, 1], [2, 4]]])})
        raised = False
    except ValueError:
        raised = True
    check(raised, "an unknown reference value stops the loader")


def main():
    torch.manual_seed(0)
    dev = ("mps" if torch.backends.mps.is_available()
           else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {dev}")
    original_pipeline(dev)
    print("metrics"); metric_checks()
    print("invalid pixels"); invalid_checks()
    print("strata"); strata_checks()
    print("first layer"); inflate_checks()
    print("three classes"); multiclass_checks("cpu")
    print("UrbanSARFloods"); usf_checks()
    print("strata archive"); strata_zip_checks()
    print("event split"); split_checks()
    print("SMOKE TEST: OK — pipeline runs end-to-end")


if __name__ == "__main__":
    main()
