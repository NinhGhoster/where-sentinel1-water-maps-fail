"""Two classical water rules for the Kuro Siwo chips (PREREGISTRATION.md, 2026-12-15).

Each rule reads one polarisation of the backscatter in dB and has no learnt
features; its parameters are fitted on the training chips of the 15 training
events, its polarisation (VV or VH) is chosen on their validation chips, and it is
then scored once on the held-out events, as the networks were:

  threshold   water where the post-event backscatter is below t dB
  change      water where the post-event backscatter is below t dB, or where it
              fell by more than |d| dB from the pre-event image (post minus
              pre below d); the pre-event image is SL1, the one image before the
              flood that torchgeo's CopernicusBenchFloodS1 loads by default

Fitting maximises the IoU of water, pooled over the valid pixels of the training
chips (reference 1 or 2 is water, 0 is not, 3 is invalid and left out), exactly,
over thresholds at the edges of the bins below, from histograms. Pure numpy, so
it is unit-testable anywhere.
"""
import numpy as np

FLOOR = 1e-6                                   # linear power floor before dB (no-data pixels hold 0)
BANDS = ("VV", "VH")                           # channel order of the chips
POST_EDGES = np.round(np.arange(-50.0, 20.0001, 0.1), 4)      # threshold rule, dB
CHANGE_POST_EDGES = np.round(np.arange(-40.0, 10.0001, 0.25), 4)   # change rule, post-event dB
CHANGE_DIFF_EDGES = np.round(np.arange(-20.0, 20.0001, 0.25), 4)   # change rule, post minus pre, dB


def to_db(x):
    return 10.0 * np.log10(np.maximum(np.asarray(x, dtype=np.float64), FLOOR))


def _bin(v, edges):
    """Bin index of each value; values beyond the outer edges go to the outer bins."""
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


class Histograms:
    """Water and non-water histograms of the valid pixels, per polarisation:
    post-event dB (threshold rule) and post-event dB against post minus pre (change rule)."""

    def __init__(self):
        n1, n2, n3 = len(POST_EDGES) - 1, len(CHANGE_POST_EDGES) - 1, len(CHANGE_DIFF_EDGES) - 1
        self.post = np.zeros((len(BANDS), 2, n1), dtype=np.int64)          # [band, water?, bin]
        self.change = np.zeros((len(BANDS), 2, n2, n3), dtype=np.int64)    # [band, water?, post bin, diff bin]

    def add(self, pre, post, ref):
        """pre, post: [2, H, W] linear power (VV, VH); ref: [H, W] Kuro Siwo reference 0 to 3."""
        ref = np.asarray(ref)
        valid = ref != 3
        water = (ref == 1) | (ref == 2)
        for b in range(len(BANDS)):
            p, q = to_db(post[b]), to_db(pre[b])
            for w, sel in ((1, valid & water), (0, valid & ~water)):
                self.post[b, w] += np.bincount(_bin(p[sel], POST_EDGES), minlength=self.post.shape[2])
                i, j = _bin(p[sel], CHANGE_POST_EDGES), _bin(p[sel] - q[sel], CHANGE_DIFF_EDGES)
                self.change[b, w] += np.bincount(i * self.change.shape[3] + j,
                                                 minlength=self.change.shape[2] * self.change.shape[3]
                                                 ).reshape(self.change.shape[2:])


def threshold_counts(h_water, h_dry):
    """tp, fp, fn of 'water below edge k' for every edge k (arrays of len(edges))."""
    tp = np.concatenate([[0], np.cumsum(h_water)])
    fp = np.concatenate([[0], np.cumsum(h_dry)])
    return tp, fp, h_water.sum() - tp


def change_counts(h_water, h_dry):
    """tp, fp, fn of 'water if post < edge i or diff < edge j' for every pair (i, j):
    a pixel is dry only if post >= edge i and diff >= edge j, so the dry counts are
    suffix sums of the 2-D histograms."""
    def suffix(h):
        s = np.zeros((h.shape[0] + 1, h.shape[1] + 1), dtype=np.int64)
        s[:-1, :-1] = h[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]
        return s
    dry_w, dry_d = suffix(h_water), suffix(h_dry)
    tp = h_water.sum() - dry_w
    fp = h_dry.sum() - dry_d
    return tp, fp, dry_w


def iou(tp, fp, fn):
    tp, fp, fn = (np.asarray(a, dtype=np.float64) for a in (tp, fp, fn))
    den = tp + fp + fn
    return np.where(den > 0, tp / np.where(den > 0, den, 1), np.nan)


def fit(train):
    """Best parameters per rule and polarisation on a Histograms of the training chips."""
    out = {"threshold": {}, "change": {}}
    for b, band in enumerate(BANDS):
        tp, fp, fn = threshold_counts(train.post[b, 1], train.post[b, 0])
        k = int(np.nanargmax(iou(tp, fp, fn)))
        out["threshold"][band] = {"t_db": float(POST_EDGES[k]), "train_iou": float(iou(tp[k], fp[k], fn[k]))}
        tp, fp, fn = change_counts(train.change[b, 1], train.change[b, 0])
        i, j = np.unravel_index(int(np.nanargmax(iou(tp, fp, fn))), tp.shape)
        out["change"][band] = {"t_db": float(CHANGE_POST_EDGES[i]), "d_db": float(CHANGE_DIFF_EDGES[j]),
                               "train_iou": float(iou(tp[i, j], fp[i, j], fn[i, j]))}
    return out


def score_hist(rule, band, params, h):
    """tp, fp, fn of a fitted rule on another Histograms (exact: thresholds lie on bin edges)."""
    b = BANDS.index(band)
    if rule == "threshold":
        k = int(np.flatnonzero(np.isclose(POST_EDGES, params["t_db"]))[0])
        tp, fp, fn = threshold_counts(h.post[b, 1], h.post[b, 0])
        return int(tp[k]), int(fp[k]), int(fn[k])
    i = int(np.flatnonzero(np.isclose(CHANGE_POST_EDGES, params["t_db"]))[0])
    j = int(np.flatnonzero(np.isclose(CHANGE_DIFF_EDGES, params["d_db"]))[0])
    tp, fp, fn = change_counts(h.change[b, 1], h.change[b, 0])
    return int(tp[i, j]), int(fp[i, j]), int(fn[i, j])


def predict(rule, band, params, post, pre=None):
    """Boolean water map [H, W] of a fitted rule; post, pre: [2, H, W] linear power."""
    b = BANDS.index(band)
    p = to_db(post[b])
    water = p < params["t_db"]
    if rule == "change":
        if pre is None:
            raise ValueError("the change rule needs the pre-event image")
        water |= (p - to_db(pre[b])) < params["d_db"]
    return water
