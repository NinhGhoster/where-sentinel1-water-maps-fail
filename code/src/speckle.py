"""Speckle statistics and a boxcar filter, in pure numpy (PREREGISTRATION.md, 2026-12-15).

Speckle is the grainy noise of radar images. Its level is measured here by the
local coefficient of variation (CV), the standard deviation of linear power over
its mean within a w x w window: for fully developed speckle averaged over L
independent looks it is about 1/sqrt(L), and filtering lowers it. Only windows
whose w x w pixels are all valid are counted. A boxcar filter, the mean over a
k x k window (multilooking without reducing the pixel count), lowers it in turn.
"""
import numpy as np

CV_EDGES = np.linspace(0.0, 5.0, 5001)          # histogram of local CV values, steps of 0.001


def box_sum(a, k):
    """Sum over the k x k window centred on each pixel (k odd), zero outside the array."""
    if k % 2 != 1:
        raise ValueError("k must be odd")
    r = k // 2
    p = np.pad(np.asarray(a, dtype=np.float64), r + 1)
    c = p.cumsum(0).cumsum(1)
    h, w = a.shape
    return (c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w])


def boxcar(a, k):
    """Mean of the valid (finite) pixels of each k x k window; NaN where the pixel itself
    is not finite, so the filter never fills a gap. k = 1 returns the array unchanged."""
    a = np.asarray(a, dtype=np.float64)
    if k == 1:
        return a.copy()
    m = np.isfinite(a)
    num, den = box_sum(np.where(m, a, 0.0), k), box_sum(m, k)
    out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    out[~m] = np.nan
    return out


def local_cv(a, w, valid=None):
    """Local CV of every pixel whose w x w window is wholly valid (finite, positive and,
    if given, inside valid), as a 1-D array."""
    a = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a) & (a > 0)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)
    x = np.where(ok, a, 0.0)
    n = box_sum(ok, w)
    full = n >= w * w - 0.5
    s1, s2 = box_sum(x, w), box_sum(x * x, w)
    mean = s1[full] / (w * w)
    var = np.maximum(s2[full] / (w * w) - mean * mean, 0.0)
    return np.sqrt(var) / mean


def cv_histogram(values):
    return np.histogram(np.clip(values, CV_EDGES[0], CV_EDGES[-1] - 1e-9), bins=CV_EDGES)[0].astype(np.int64)


def histogram_median(h):
    """Median of the values behind a CV_EDGES histogram (the centre of the median bin)."""
    c = np.cumsum(h)
    if c[-1] == 0:
        return None
    i = int(np.searchsorted(c, c[-1] / 2.0))
    return float((CV_EDGES[i] + CV_EDGES[i + 1]) / 2.0)
