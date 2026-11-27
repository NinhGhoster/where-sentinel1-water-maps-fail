"""Land-cover and terrain strata for scoring water maps by setting.

The companion review argues that one pooled score hides where flood maps fail,
and counts how rarely studies report accuracy by land cover or terrain. This
module defines the strata used to score the held-out Kuro Siwo regions (the
Copernicus-Bench flood_s1 task) that way:

  land cover  ESA WorldCover 2021 (10 m), grouped as below
  terrain     slope from the Copernicus GLO-30 DEM; "steep" is slope >= the
              threshold in configs/config.yaml (strata.steep_slope_deg), the
              same 10 degrees regime_label.py uses for the mountainous regime

Pure numpy, so it is unit-testable without torchgeo.
"""
import numpy as np

# ESA WorldCover 2021 class codes -> the groups reported
WORLDCOVER_GROUPS = {
    "built-up": (50,),
    "cropland": (40,),
    "tree cover": (10, 95),             # forest and mangroves
    "grass and shrub": (20, 30, 100),   # shrubland, grassland, moss and lichen
    "bare": (60, 70),                   # bare or sparse vegetation, snow and ice
    "herbaceous wetland": (90,),
    "permanent water": (80,),
}

EARTH_RADIUS_M = 6371008.8


def pixel_size_m(transform, crs_is_geographic, centre_lat_deg=None):
    """Pixel width and height in metres for an affine transform. A geographic
    grid (degrees) is converted at the chip's centre latitude."""
    dx, dy = abs(transform.a), abs(transform.e)
    if not crs_is_geographic:
        return dx, dy
    if centre_lat_deg is None:
        raise ValueError("a geographic grid needs the centre latitude to convert degrees to metres")
    k = np.pi / 180 * EARTH_RADIUS_M
    return dx * k * np.cos(np.radians(centre_lat_deg)), dy * k


def ground_pixel_size_m(crs, transform, width, height):
    """Ground distance in metres of one pixel step along x and along y at the
    chip centre, for any CRS. Needed because Kuro Siwo chips are in Web
    Mercator (EPSG:3857), whose nominal metres overstate ground distance by
    1/cos(latitude): read as metres, a 10 degree slope at 40 N would show as
    about 7.7 degrees. The centre and its two neighbours are taken to
    longitude and latitude and measured on the sphere (haversine)."""
    from rasterio.warp import transform as warp
    cx, cy = width / 2.0, height / 2.0
    xs, ys = zip(*(transform * p for p in ((cx, cy), (cx + 1, cy), (cx, cy + 1))))
    lon, lat = warp(crs, "EPSG:4326", list(xs), list(ys))
    lon, lat = np.radians(lon), np.radians(lat)

    def dist(i, j):
        a = (np.sin((lat[j] - lat[i]) / 2) ** 2
             + np.cos(lat[i]) * np.cos(lat[j]) * np.sin((lon[j] - lon[i]) / 2) ** 2)
        return float(2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a)))

    return dist(0, 1), dist(0, 2)


def slope_degrees(dem, px_w_m, px_h_m):
    """Slope in degrees from a DEM [H, W] (metres) with the given pixel size."""
    dz_dy, dz_dx = np.gradient(dem.astype(np.float64), px_h_m, px_w_m)
    return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)


def strata_masks(landcover, slope, steep_deg=10.0):
    """Boolean masks [H, W] per stratum: each WorldCover group, steep and
    gentle terrain, and "all". Pixels with no land cover (code 0) or no slope
    (NaN) fall outside the strata that need them, but stay in "all"."""
    lc = np.asarray(landcover)
    sl = np.asarray(slope, dtype=np.float32)
    out = {"all": np.ones(lc.shape, dtype=bool)}
    for name, codes in WORLDCOVER_GROUPS.items():
        out[name] = np.isin(lc, codes)
    finite = np.isfinite(sl)
    out[f"steep (slope >= {steep_deg:g} deg)"] = finite & (sl >= steep_deg)
    out[f"gentle (slope < {steep_deg:g} deg)"] = finite & (sl < steep_deg)
    return out
