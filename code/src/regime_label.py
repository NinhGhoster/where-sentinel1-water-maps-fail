"""Regime labelling for Northern Vietnam SAR flood chips (PLAN P1).

Assigns each Sentinel-1 chip to one of four flood regimes from auxiliary
terrain + land-cover summaries (no flood label needed). Decision order is
priority-based: the regimes that dominate the SAR signature where present
(steep terrain -> layover/shadow; built-up -> double-bounce) are tested first.
Thresholds come from configs/config.yaml -> regime_label.

Pure-Python and dependency-free so it runs anywhere and is unit-testable.
"""
from dataclasses import dataclass

REGIMES = ("urban", "deltaic", "coastal", "mountainous")


@dataclass
class RegimeThresholds:
    slope_mountain_deg: float = 10.0
    hand_floodplain_m: float = 15.0
    builtup_frac_urban: float = 0.30
    cropland_frac_deltaic: float = 0.30
    coast_dist_km: float = 25.0


def label_chip(slope_deg, hand_m, builtup_frac, cropland_frac, coast_dist_km,
               t=RegimeThresholds()):
    """Return one of REGIMES for a chip given its summary statistics."""
    if slope_deg >= t.slope_mountain_deg:          # 1. steep terrain dominates
        return "mountainous"
    if builtup_frac >= t.builtup_frac_urban:        # 2. built-up double-bounce
        return "urban"
    low_floodplain = hand_m <= t.hand_floodplain_m
    if coast_dist_km <= t.coast_dist_km and low_floodplain:   # 3. coastal
        return "coastal"
    if cropland_frac >= t.cropland_frac_deltaic and low_floodplain:  # 4. deltaic paddy
        return "deltaic"
    return "deltaic" if low_floodplain else "mountainous"   # fallback by floodplain


if __name__ == "__main__":   # tiny self-check
    cases = [
        (dict(slope_deg=18, hand_m=40, builtup_frac=0.0, cropland_frac=0.0, coast_dist_km=200), "mountainous"),
        (dict(slope_deg=2,  hand_m=8,  builtup_frac=0.6, cropland_frac=0.1, coast_dist_km=80),  "urban"),
        (dict(slope_deg=1,  hand_m=5,  builtup_frac=0.0, cropland_frac=0.05, coast_dist_km=10), "coastal"),
        (dict(slope_deg=1,  hand_m=6,  builtup_frac=0.0, cropland_frac=0.7, coast_dist_km=120), "deltaic"),
    ]
    for kw, want in cases:
        got = label_chip(**kw)
        assert got == want, f"{kw} -> {got}, expected {want}"
    print("regime_label self-check: OK")
