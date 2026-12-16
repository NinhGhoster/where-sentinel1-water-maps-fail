"""Self-test of src/classical.py and src/speckle.py against brute force (2026-12-15).

    python scripts/test_new_modules.py        # any node; numpy only

Stops with an error on the first mismatch.
"""
import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import classical as C
import speckle as S

rng = np.random.default_rng(0)


def brute_iou(pred, ref):
    v = ref != 3
    t = (ref == 1) | (ref == 2)
    p = pred & v
    tp, fp, fn = int((p & t & v).sum()), int((p & ~t & v).sum()), int((~p & t & v).sum())
    return tp, fp, fn


# classical: fitted parameters reproduce their histogram counts on the pixels themselves
h = C.Histograms()
chips = []
for _ in range(6):
    ref = rng.integers(0, 4, size=(40, 40))
    water = (ref == 1) | (ref == 2)
    post = np.where(water, 10 ** (rng.normal(-20, 3, (2, 40, 40)) / 10), 10 ** (rng.normal(-10, 3, (2, 40, 40)) / 10))
    pre = np.where(water & (ref == 2), 10 ** (rng.normal(-10, 3, (2, 40, 40)) / 10), post * 10 ** (rng.normal(0, 1, (2, 40, 40)) / 10))
    post[0, 0, :5] = 0.0                                  # no-data pixels
    h.add(pre, post, ref)
    chips.append((pre, post, ref))
fit = C.fit(h)
for rule in ("threshold", "change"):
    for band in C.BANDS:
        p = fit[rule][band]
        tp = fp = fn = 0
        for pre, post, ref in chips:
            a, b, c = brute_iou(C.predict(rule, band, p, post, pre), ref)
            tp, fp, fn = tp + a, fp + b, fn + c
        hist = C.score_hist(rule, band, p, h)
        if (tp, fp, fn) != hist:
            sys.exit(f"classical {rule} {band}: brute force {(tp, fp, fn)} vs histogram {hist}")
        if abs(tp / (tp + fp + fn) - p["train_iou"]) > 1e-12:
            sys.exit(f"classical {rule} {band}: IoU {tp / (tp + fp + fn)} vs fitted {p['train_iou']}")
        # no other edge does better (threshold rule, exhaustive over its edges)
        if rule == "threshold":
            best = 0.0
            for t in C.POST_EDGES:
                q = {"t_db": float(t)}
                a = b = c = 0
                for pre, post, ref in chips:
                    x, y, z = brute_iou(C.predict(rule, band, q, post, pre), ref)
                    a, b, c = a + x, b + y, c + z
                best = max(best, a / (a + b + c))
            if best > p["train_iou"] + 1e-12:
                sys.exit(f"threshold {band}: an edge reaches {best} > fitted {p['train_iou']}")
print("classical: fits reproduce brute force", {r: {b: round(v["train_iou"], 4) for b, v in d.items()} for r, d in fit.items()})

# speckle: box sums, boxcar and local CV against loops
a = rng.random((13, 17))
for k in (1, 3, 5):
    r = k // 2
    want = np.array([[a[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1].sum() for j in range(17)] for i in range(13)])
    if not np.allclose(S.box_sum(a, k), want):
        sys.exit(f"box_sum k={k} differs")
b = a.copy(); b[3, 4] = np.nan
f = S.boxcar(b, 3)
if not np.isnan(f[3, 4]) or not np.isclose(f[2, 4], np.nanmean(b[1:4, 3:6])):
    sys.exit("boxcar mishandles a missing pixel")
cv = S.local_cv(a, 5)
want = [np.std(a[i - 2:i + 3, j - 2:j + 3]) / np.mean(a[i - 2:i + 3, j - 2:j + 3]) for i in range(2, 11) for j in range(2, 15)]
if not np.allclose(np.sort(cv), np.sort(want)):
    sys.exit("local_cv differs from the loop")
g = 10 ** (rng.normal(-10, 2, (300, 300)) / 10) * rng.exponential(1.0, (300, 300))   # one-look speckle
m1 = S.histogram_median(S.cv_histogram(S.local_cv(g, 7)))
m5 = S.histogram_median(S.cv_histogram(S.local_cv(S.boxcar(g, 5), 7)))
if not m5 < m1:
    sys.exit(f"boxcar did not lower the local CV ({m1} -> {m5})")
print(f"speckle: loops agree; one-look median CV {m1:.3f}, after 5 x 5 boxcar {m5:.3f}")

# event bootstrap weights
comps = [c for c in itertools.product(range(6), repeat=5) if sum(c) == 5]
w = sum(math.factorial(5) / math.prod(math.factorial(k) for k in c) / 5 ** 5 for c in comps)
if len(comps) != 126 or abs(w - 1) > 1e-12:
    sys.exit(f"{len(comps)} compositions, weights sum to {w}")
print("event bootstrap: 126 distinct resamples, weights sum to 1")
print("all tests passed")
