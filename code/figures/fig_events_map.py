"""Map of the flood events of the study: the Kuro Siwo events of the split, the
UrbanSARFloods events and the Typhoon Yagi scene.

    python figures/fig_events_map.py      # on the PBS cluster, after scripts/describe_events.py

Reads results/events_map.json (scripts/describe_events.py: every event at the
mean centre of its chips or scenes) and the land polygons of Natural Earth
(public domain; ne_50m_land.geojson of github.com/nvkelso/natural-earth-vector,
tag v5.1.2, SHA-256 e874b27a51d146452be360cafb3cc50c86001074a67d534113e6534682f9826b).
Panel a shows the world in the Equal Earth projection, panel b the part of
Europe that its rectangle marks (ETRS89-LAEA, EPSG:3035). Held-out and test
events and the Yagi scene are named, each in the panel where there is room.
Writes fig_events_map.png, 174 mm wide with lettering of 8 pt or more, at
300 dpi. FIG_FONT, FIG_FONT_DIR and FIG_DPI as in figstyle.py.
"""
import argparse
import hashlib
import json

import numpy as np
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.geometry.polygon import orient

from figstyle import BLUE, MM, ORANGE, letter, save, setup

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.patheffects import withStroke
from matplotlib.path import Path

LAND_SHA256 = "e874b27a51d146452be360cafb3cc50c86001074a67d534113e6534682f9826b"
WORLD = "+proj=eqearth +lon_0=0 +datum=WGS84 +units=m"
EUROPE = "EPSG:3035"
LAT = (-58.0, 84.0)                                  # the world panel leaves out Antarctica
EUROPE_XY = (2.55e6, 6.55e6, 1.45e6, 4.15e6)         # panel b in EPSG:3035 metres: x0, x1, y0, y1
EUROPE_LONLAT = (-45.0, 75.0, 20.0, 76.0)            # land is cut to this box before it is projected for panel b
STYLE = {("kuro_siwo", "training"): dict(marker="o", mfc="white", mec=BLUE, ms=3.6, mew=0.9),
         ("kuro_siwo", "held-out"): dict(marker="o", mfc=BLUE, mec="black", ms=4.8, mew=0.5),
         ("urbansarfloods", "training and validation"): dict(marker="s", mfc="white", mec=ORANGE, ms=3.3, mew=0.9),
         ("urbansarfloods", "test"): dict(marker="s", mfc=ORANGE, mec="black", ms=4.5, mew=0.5)}
YAGI = dict(marker="*", mfc="black", mec="black", ms=7.0, mew=0.3)
LEGEND = [(("kuro_siwo", "training"), "Kuro Siwo, training event"),
          (("kuro_siwo", "held-out"), "Kuro Siwo, held-out event"),
          (("urbansarfloods", "training and validation"), "UrbanSARFloods, training event"),
          (("urbansarfloods", "test"), "UrbanSARFloods, test event")]
# name and label offset (points; horizontal and vertical alignment) of the events that are named
NAMES = {"275": ("Croatia", 4, 4, "left", "bottom"), "277": ("Turkey", 4, -4, "left", "top"),
         "555": ("Spain", -4, -4, "right", "top"), "502": ("Ireland", 4, 4, "left", "bottom"),
         "1111006": ("Madagascar", 5, 0, "left", "center"),
         "20210727_Weihui": ("Weihui", 5, 2, "left", "bottom"), "20231201_Jubba": ("Jubba", 5, 0, "left", "center"),
         "20230609_NovaKakhovka": ("Nova Kakhovka", -4, 4, "right", "bottom"),
         "yagi": ("Hanoi", -5, -2, "right", "top")}


def land_patch(geoms, tf, **kw):
    """One patch for many polygons, holes included, projected by tf."""
    verts, codes = [], []
    for g in geoms:
        for poly in getattr(g, "geoms", [g]):
            if poly.geom_type != "Polygon" or poly.is_empty:
                continue
            poly = orient(poly, 1.0)
            for ring in [poly.exterior, *poly.interiors]:
                lon, lat = np.asarray(ring.coords)[:, :2].T
                x, y = tf.transform(lon, lat)
                verts.append(np.column_stack([x, y]))
                codes.append([Path.MOVETO] + [Path.LINETO] * (len(x) - 2) + [Path.CLOSEPOLY])
    return PathPatch(Path(np.concatenate(verts), np.concatenate(codes)), **kw)


def graticule(ax, tf, lons, lats, lon_range, lat_range):
    for lon in lons:
        la = np.linspace(*lat_range, 200)
        ax.plot(*tf.transform(np.full_like(la, lon), la), color="0.82", lw=0.3, zorder=1)
    for lat in lats:
        lo = np.linspace(*lon_range, 400)
        ax.plot(*tf.transform(lo, np.full_like(lo, lat)), color="0.82", lw=0.3, zorder=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="results/events_map.json")
    ap.add_argument("--land", default="/scratch/PBS_PROJECT/PBS_USER/vinuni/data/naturalearth/ne_50m_land.geojson")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    setup()
    raw = open(args.land, "rb").read()
    if hashlib.sha256(raw).hexdigest() != LAND_SHA256:
        raise SystemExit(f"{args.land} is not the Natural Earth file this figure was drawn from (SHA-256 differs)")
    land = [shape(f["geometry"]) for f in json.loads(raw)["features"]]
    ev = json.load(open(args.events))
    points = [(key, name, d["role"], d["centre_lon"], d["centre_lat"])
              for key in ("kuro_siwo", "urbansarfloods") for name, d in ev[key].items()]

    to_world = Transformer.from_crs("EPSG:4326", WORLD, always_xy=True)
    to_europe = Transformer.from_crs("EPSG:4326", EUROPE, always_xy=True)
    from_europe = Transformer.from_crs(EUROPE, "EPSG:4326", always_xy=True)
    wx = to_world.transform(180, 0)[0]
    wy0, wy1 = (to_world.transform(0, la)[1] for la in LAT)
    ex0, ex1, ey0, ey1 = EUROPE_XY
    aspect_a, aspect_b = 2 * wx / (wy1 - wy0), (ex1 - ex0) / (ey1 - ey0)
    left, gap, top, bottom = 1.5, 4.0, 6.0, 11.5                    # mm
    h = (174 - 2 * left - gap) / (aspect_a + aspect_b)
    height = h + top + bottom
    fig = plt.figure(figsize=(174 * MM, height * MM))
    ax_a = fig.add_axes([left / 174, bottom / height, aspect_a * h / 174, h / height])
    ax_b = fig.add_axes([(left + aspect_a * h + gap) / 174, bottom / height, aspect_b * h / 174, h / height])

    # panel a: the world
    la = np.linspace(*LAT, 200)
    lo = np.linspace(-180, 180, 400)
    edge = np.column_stack([np.concatenate(c) for c in zip(
        to_world.transform(np.full_like(la, -180), la), to_world.transform(lo, np.full_like(lo, LAT[1])),
        to_world.transform(np.full_like(la, 180), la[::-1]), to_world.transform(lo[::-1], np.full_like(lo, LAT[0])))])
    ax_a.fill(edge[:, 0], edge[:, 1], facecolor="white", edgecolor="0.4", lw=0.5, zorder=0.5)
    graticule(ax_a, to_world, range(-150, 151, 30), range(-30, 61, 30), (-180, 180), LAT)
    ax_a.add_patch(land_patch(land, to_world, facecolor="0.88", edgecolor="0.55", lw=0.25, zorder=2))
    ax_a.set_xlim(-wx, wx)
    ax_a.set_ylim(wy0, wy1)
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    t = np.linspace(0, 1, 50)
    bx = np.concatenate([ex0 + (ex1 - ex0) * t, np.full_like(t, ex1), ex1 - (ex1 - ex0) * t, np.full_like(t, ex0)])
    by = np.concatenate([np.full_like(t, ey0), ey0 + (ey1 - ey0) * t, np.full_like(t, ey1), ey1 - (ey1 - ey0) * t])
    ax_a.plot(*to_world.transform(*from_europe.transform(bx, by)), color="black", lw=0.6, zorder=3)

    # panel b: Europe
    window = box(EUROPE_LONLAT[0], EUROPE_LONLAT[2], EUROPE_LONLAT[1], EUROPE_LONLAT[3])
    near = [(g if g.is_valid else g.buffer(0)).intersection(window) for g in land if g.intersects(window)]
    graticule(ax_b, to_europe, range(-40, 71, 10), range(30, 71, 10), (-45, 75), (20, 76))
    ax_b.add_patch(land_patch(near, to_europe, facecolor="0.88", edgecolor="0.55", lw=0.25, zorder=2))
    ax_b.set_xlim(ex0, ex1)
    ax_b.set_ylim(ey0, ey1)
    ax_b.set_aspect("equal")
    ax_b.set_xticks([])
    ax_b.set_yticks([])

    def in_b(lon, lat):
        x, y = to_europe.transform(lon, lat)
        return ex0 < x < ex1 and ey0 < y < ey1

    def name_it(key, lon, lat):
        if key not in NAMES:
            return
        text, dx, dy, ha, va = NAMES[key]
        ax, tf = (ax_b, to_europe) if in_b(lon, lat) else (ax_a, to_world)
        ax.annotate(text, tf.transform(lon, lat), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    zorder=6, path_effects=[withStroke(linewidth=1.6, foreground="white")])

    order = {"training": 4.0, "training and validation": 4.1, "test": 4.6, "held-out": 4.7}
    for ax, tf in ((ax_a, to_world), (ax_b, to_europe)):
        for key, name, role, lon, lat in points:
            ax.plot(*tf.transform(lon, lat), ls="none", zorder=order[role], **STYLE[(key, role)])
        ax.plot(*tf.transform(ev["yagi"]["centre_lon"], ev["yagi"]["centre_lat"]), ls="none", zorder=4.8, **YAGI)
    for key, name, role, lon, lat in points:
        name_it(name, lon, lat)
    name_it("yagi", ev["yagi"]["centre_lon"], ev["yagi"]["centre_lat"])
    letter(ax_a, "a", x=0.0)
    letter(ax_b, "b", x=0.0)

    handles = [Line2D([], [], ls="none", label=label, **STYLE[k]) for k, label in LEGEND]
    handles.append(Line2D([], [], ls="none", label="Typhoon Yagi scene", **YAGI))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.3, columnspacing=1.6, borderaxespad=0.2)
    save(fig, args.out, "fig_events_map.png")


if __name__ == "__main__":
    main()
