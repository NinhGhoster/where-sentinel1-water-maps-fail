"""Check that the numbers the draft prints agree with the results files.

    python3 scripts/check_numbers.py --results results --draft draft.md     # on the PBS cluster or the Slurm cluster; standard library only

Every expected value is derived here from the results files (summary_clean.json,
heldout_events.json, nv_yagi_landcover_cb_flood_events.json, events_map.json,
examples_urban.json, examples_by_setting.json, xai_examples_shares_cb_flood_events_s0.json,
label3_diagnostic.json, and the per-run strata files <network>_cb_flood_events_s<seed>_strata.json)\nand rounded as the draft rounds it. Table cells are compared exactly, in the row and column where
the table names the network, setting or scene; values quoted in the text are
looked for anywhere in the body (before the references), so a check of the text
catches a number that has drifted from its source, not one placed in the wrong
sentence. Which numbers to expect is decided from the results, never by reading
the draft. Exits 1 if any value is missing or differs.
"""
import argparse
import json
import os
import re

# The first five of NET and COL are the networks of UrbanSARFloods and of the in-distribution split, in
# the order their tables print them; the ImageNet control (2026-12-15) comes last.
NET = {"U-Net (baseline)": "baseline_unet", "Wide U-Net (size control)": "scalematched_unet",
       "ResNet-50 U-Net, random weights (priors control)": "control_scratch",
       "ResNet-50 U-Net, MoCo": "foundation_fullft", "ResNet-50 U-Net, MoCo with LoRA": "foundation_lora",
       "ResNet-50 U-Net, SoftCon": "foundation_softcon", "ResNet-50 U-Net, DeCUR": "foundation_decur",
       "ResNet-50 U-Net, ImageNet": "foundation_imagenet"}
COL = {"Baseline": "baseline_unet", "Size control": "scalematched_unet", "Priors control": "control_scratch",
       "MoCo": "foundation_fullft", "MoCo with LoRA": "foundation_lora", "SoftCon": "foundation_softcon",
       "DeCUR": "foundation_decur", "ImageNet": "foundation_imagenet"}
SENTINEL1 = ("foundation_fullft", "foundation_softcon", "foundation_lora", "foundation_decur")
SUPPORT = 10_000                                   # water pixels; the registered support threshold
words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
SETTING = {"All held-out pixels": "all", "Built-up": "built-up", "Cropland": "cropland", "Tree cover": "tree cover",
           "Grass and shrub": "grass and shrub", "Bare": "bare", "Herbaceous wetland": "herbaceous wetland",
           "Permanent water": "permanent water", "Steep terrain": "steep (slope >= 10 deg)",
           "Gentle terrain": "gentle (slope < 10 deg)", "Croatia (275)": "event 275", "Turkey (277)": "event 277",
           "Spain (555)": "event 555", "Ireland (502)": "event 502", "Madagascar (1111006)": "event 1111006"}
SCENE = {"Weihui": "20210727_Weihui", "Jubba, first scene": "20231201_Jubba_1",
         "Jubba, second scene": "20231201_Jubba_2", "Nova Kakhovka": "20230609_NovaKakhovka",
         "All four scenes": "pooled"}
LAND = ("built-up", "cropland", "tree cover", "grass and shrub")


def f(x, d):
    """x to d decimals, with the draft's minus sign."""
    s = f"{x:.{d}f}"
    return s.replace("-", "−") if s.startswith("-") and float(s) != 0 else s.lstrip("-")


def pm(e, d, absolute=False):
    m = abs(e["mean"]) if absolute else e["mean"]
    return f"{f(m, d)} ± {f(e['sd'], d)}"


def pct(x, d=0):
    return f"{f(100 * x, d)}%"


def span(xs, d):
    return f"{f(min(xs), d)} to {f(max(xs), d)}"


def tables(text):
    """{n: rows} for every '**Table n.**' caption followed by a pipe table; row 0 is the header."""
    out = {}
    for m in re.finditer(r"\*\*Table (\d+)\.\*\*[^\n]*\n\n((?:\|[^\n]*\n)+)", text):
        rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in m.group(2).splitlines()]
        out[int(m.group(1))] = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
    return out


class Check:
    def __init__(self, body):
        self.body, self.bad, self.n = body, [], 0

    def cell(self, table, rows, label, col, want, src):
        self.n += 1
        head = rows[0]
        row = next((r for r in rows[1:] if r[0] == label), None)
        got = row[head.index(col)] if row and col in head else None
        if got != want:
            self.bad.append(f"Table {table}, {label} / {col}: draft {got!r}, {src} gives {want!r}")

    def text(self, want, src):
        self.n += 1
        if want not in self.body:
            self.bad.append(f"text: {want!r} not found ({src})")

    def true(self, cond, what):
        self.n += 1
        if not cond:
            self.bad.append(f"condition failed: {what}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--draft", default="draft.md")
    args = ap.parse_args()
    load = lambda name: json.load(open(os.path.join(args.results, name)))
    s, held, yagi = load("summary_clean.json"), load("heldout_events.json"), load("nv_yagi_landcover_cb_flood_events.json")
    ev, urb, lab = load("events_map.json"), load("examples_urban.json"), load("label3_diagnostic.json")
    exs, xex = load("examples_by_setting.json"), load("xai_examples_shares_cb_flood_events_s0.json")
    draft = open(args.draft, encoding="utf-8").read()
    body = draft.split("\n## References")[0]
    T, c = tables(body), Check(body)

    # Table 1: the held-out events (heldout_events.json)
    for row in T[1][1:]:
        e = held["events"][row[0]]
        lat, lon = e["centre_lat"], e["centre_lon"]
        (date,) = e["post_event_dates"]
        want = {"Centre": f"{f(abs(lat), 2)}° {'N' if lat >= 0 else 'S'}, {f(abs(lon), 2)}° {'E' if lon >= 0 else 'W'}",
                "Post-event image": f"{date[:4]}-{date[4:6]}-{date[6:]}", "Chips": str(e["chips"]),
                "Steep (%)": f(100 * e["steep_share"], 1)}
        want.update({f"{g[0].upper()}{g[1:]} (%)": f(100 * e["land_cover_share"][g], 1) for g in LAND})
        for col, v in want.items():
            c.cell(1, T[1], row[0], col, v, f"heldout_events.json event {row[0]}")

    # Table 4 and 4.2: the held-out events pooled (networks.cb_flood_events, effects.cb_flood_events)
    nets, eff = s["networks"]["cb_flood_events"], s["effects"]["cb_flood_events"]
    for label, m in NET.items():
        p = nets[m]["params_trainable"] / 1e6
        c.cell(4, T[4], label, "Trainable parameters", f(p, 0 if p >= 100 else 1), f"networks.cb_flood_events.{m}")
        for k, col in (("iou", "IoU"), ("f1", "F1"), ("precision", "Precision"), ("recall", "Recall")):
            c.cell(4, T[4], label, col, pm(nets[m][k], 4), f"networks.cb_flood_events.{m}.{k}")
    c.text(f"{f(nets['foundation_lora']['params_total'] / 1e6, 1)} million in all", "LoRA params_total")
    pre = {m: eff[f"pretraining ({m})"] for m in ("foundation_fullft", "foundation_softcon", "foundation_lora", "foundation_decur")}
    for m, e in pre.items():
        c.text(pm(e, 3), f"effects.cb_flood_events pretraining ({m})")
        c.true(all(v > 0 for v in e["values"]), f"{m} above the priors control with every seed")
    c.text(span([e["mean"] for e in pre.values()], 3), "range of the four pretraining effects (abstract)")
    size = eff["size (scalematched_unet - baseline_unet)"]
    c.text(pm(size, 3, absolute=True), "effects.cb_flood_events size")
    c.true(all(v < 0 for v in size["values"]), "size control below the baseline with every seed")
    c.text(pm(eff["versus baseline (foundation_fullft)"], 3), "versus baseline (MoCo)")
    c.text(pm(eff["versus baseline (foundation_softcon)"], 3), "versus baseline (SoftCon)")
    vb = {m: eff[f"versus baseline ({m})"] for m in pre}
    c.true(all(all(v > 0 for v in vb[m]["values"]) and vb[m]["mean"] > vb[m]["sd"] for m in ("foundation_fullft", "foundation_softcon")),
           "MoCo and SoftCon above the baseline with every seed and by more than the SD")
    c.text(f"by {f(vb['foundation_fullft']['mean'], 3)} and {f(vb['foundation_softcon']['mean'], 3)} IoU", "Discussion: MoCo and SoftCon over the baseline")
    c.text(f"{f(max(e['mean'] for e in vb.values()), 3)} IoU for the best pretrained network", "Conclusions: the best gain over the baseline")
    # 95% intervals of a mean over three seeds: mean +- t * sd / sqrt(3), t the 0.975 quantile of Student's t
    # with 2 degrees of freedom
    T975 = 4.302652729911275
    ci = lambda e: (e["mean"] - T975 * e["sd"] / 3 ** 0.5, e["mean"] + T975 * e["sd"] / 3 ** 0.5)
    c.text(f"spans {f(T975 / 3 ** 0.5, 2)} standard deviations on either side", "half-width of a 95% interval over three seeds")
    lows = [ci(e)[0] for e in pre.values()]
    c.true(min(lows) > 0, "the 95% interval of every pretraining gain lies above zero")
    c.text(f"its lower bound ranging from {span(lows, 3)}", "lower bounds of the four pretraining gains' intervals")
    c.true(ci(size)[0] < 0 < ci(size)[1], "the 95% interval of the size effect includes zero")
    c.text(f"its 95% interval, {f(ci(size)[0], 3)} to {f(ci(size)[1], 3)}, includes zero", "95% interval of the size effect")
    (lo_m, hi_m), (lo_s, hi_s) = ci(vb["foundation_fullft"]), ci(vb["foundation_softcon"])
    c.true(lo_m > 0 > lo_s, "the MoCo network's lead over the baseline excludes zero, SoftCon's does not")
    c.text(f"({f(lo_m, 3)} to {f(hi_m, 3)}, against {f(lo_s, 3)} to {f(hi_s, 3)})", "95% intervals of the MoCo and SoftCon leads")
    c.text(f"scored {f(abs(size['mean']), 3)} below the baseline", "abstract: size effect")
    c.true(all(v > 0 for v in vb["foundation_decur"]["values"]) and vb["foundation_decur"]["mean"] < vb["foundation_decur"]["sd"],
           "DeCUR above the baseline with every seed, by less than its SD")
    c.text(f"({pm(vb['foundation_decur'], 3)})", "versus baseline (DeCUR)")
    c.true(vb["foundation_lora"]["mean"] > 0 and sum(v < 0 for v in vb["foundation_lora"]["values"]) == 1
           and vb["foundation_lora"]["mean"] < vb["foundation_lora"]["sd"],
           "LoRA above the baseline on average, below it with one seed, by less than its SD")
    c.text(f"by {pm(vb['foundation_lora'], 3)} on average", "versus baseline (LoRA)")
    # (the sentence on how the MoCo seeds traded precision against recall was cut on 2026-12-15)
    iou = {m: nets[m]["iou"]["mean"] for m in NET.values()}
    c.true(min(iou, key=iou.get) == "control_scratch", "the priors control the weakest of the seven networks")

    # (The figure of IoU against size was dropped on 2026-12-15; its checks went with it.)
    c.text(f"{round(nets['scalematched_unet']['params_trainable'] / nets['baseline_unet']['params_trainable'])} times larger",
           "the size control against the baseline")
    for task in ("cb_flood_events", "cb_flood_id", "cb_dfc"):
        nt = s["networks"][task]
        c.true(nt["scalematched_unet"]["iou"]["mean"] < nt["baseline_unet"]["iou"]["mean"],
               f"{task}: the size control below the baseline on average")
    c.text(f"(IoU {f(iou['control_scratch'], 3)})", "priors control IoU")
    c.text(f"({f(iou['baseline_unet'], 3)})", "baseline IoU")
    c.text(span(iou.values(), 3), "range of the seven networks' IoU on the held-out events")

    # Table 3 and 4.1: the settings (strata)
    st = s["strata"]
    for label, k in SETTING.items():
        c.cell(3, T[3], label, "Pixels (millions)", f(st[k]["pixels"] / 1e6, 1), f"strata.{k}.pixels")
        c.cell(3, T[3], label, "Water pixels", f"{st[k]['water_pixels']:,}", f"strata.{k}.water_pixels")
        for col, m in COL.items():
            c.cell(3, T[3], label, col, f(st[k]["iou"][m]["mean"], 3), f"strata.{k}.iou.{m}")
    c.true(all(r["meets_support"] for r in st.values()), "every setting meets the support threshold")
    c.true(min(r["water_pixels"] for r in st.values()) == st["built-up"]["water_pixels"], "built-up has the fewest water pixels")
    sbe = load("baseline_unet_cb_flood_events_s0_strata_by_event.json")["strata"]
    ho = [e for e, d in ev["kuro_siwo"].items() if d["role"] == "held-out"]
    near = lambda e, lon0, lon1, lat0, lat1: lon0 < ev["kuro_siwo"][e]["centre_lon"] < lon1 and lat0 < ev["kuro_siwo"][e]["centre_lat"] < lat1
    where = {name: [e for e in ho if near(e, *b)] for name, b in
             (("Spanish", (-10, 4, 36, 44)), ("Malagasy", (43, 51, -26, -11)), ("Croatian", (13, 20, 42, 47)))}
    c.true(all(len(v) == 1 for v in where.values()), "one held-out event each in Spain, Madagascar and Croatia")
    ewp = lambda e, k: sbe[f"event {e} | {k}"]["water_pixels"]
    parts = []
    for name, k, noun in (("Spanish", "built-up", "built-up water pixels"), ("Malagasy", "bare", "over bare ground"),
                          ("Croatian", "tree cover", "under trees")):
        e = where[name][0]
        c.true(sum(ewp(x, k) for x in ho) == st[k]["water_pixels"], f"the events' {k} water pixels add up to the setting's")
        c.true(ewp(e, k) == max(ewp(x, k) for x in ho) and ewp(e, k) > st[k]["water_pixels"] / 2,
               f"the {name} event holds most of the {k} water")
        parts.append(f"the {name} event {ewp(e, k):,} of the {st[k]['water_pixels']:,} {noun}")
    c.text("The support threshold counts pixels, not floods: " + parts[0].replace(" event ", " event holds ", 1) + ", " + ", ".join(parts[1:-1])
           + " and " + parts[-1], "4.1: the sparse settings rest largely on one event each")
    from itertools import product
    bw = [ewp(e, "built-up") for e in ho]
    below = sum(sum(d) < SUPPORT for d in product(bw, repeat=len(bw)))
    c.text(f"in {below:,} of the {len(bw) ** len(bw):,} resamples of the bootstrap (Section 3.4) built-up land holds fewer than {SUPPORT:,} water pixels",
           "4.1: resamples in which built-up land falls below the support threshold")
    c.text("whose water lies mostly in the Malagasy event", "Discussion: the water over bare ground mostly in Madagascar")
    bu_share = [e["land_cover_share"]["built-up"] for e in held["events"].values()]   # as Table 1 and Section 2 give it
    rng = lambda ks: span([st[k]["iou"][m]["mean"] for k in ks for m in COL.values()], 3)
    for ks in (["built-up"], ["steep (slope >= 10 deg)"], ["bare", "herbaceous wetland", "permanent water"],
               ["cropland"], ["grass and shrub"], ["tree cover"]):
        c.text(rng(ks), f"IoU range in {ks}")
    for k in ("built-up", "steep (slope >= 10 deg)", "cropland"):
        c.text(span([st[k]["iou"][m]["mean"] for m in COL.values()], 2), f"two-decimal IoU range in {k} (abstract)")
    gain = lambda k: st[k]["pretraining (foundation_fullft)"]
    for k in ("built-up", "steep (slope >= 10 deg)", "cropland", "grass and shrub", "event 275", "event 555"):
        c.text(pm(gain(k), 3), f"strata.{k} pretraining")
    for k in ("built-up", "steep (slope >= 10 deg)", "event 1111006"):
        c.text(pm(st[k]["size"], 3), f"strata.{k} size")
    mixed = lambda e: min(e["values"]) < 0 < max(e["values"])
    best = ("bare", "herbaceous wetland", "permanent water")
    for k in best:
        c.text(pm(gain(k), 3), f"strata.{k} pretraining")
    c.true(all(abs(gain(k)["mean"]) < min(gain(j)["mean"] for j in st if j not in best) for k in ("bare", "permanent water")),
           "pretraining gain over bare ground and permanent water nearer zero than in any other setting or event")
    c.true(abs(gain("bare")["mean"]) < gain("bare")["sd"] and all(v < 0 for v in gain("permanent water")["values"]),
           "pretraining: within its SD of zero over bare ground, negative over permanent water with every seed")
    c.true(mixed(gain("herbaceous wetland")) and mixed(gain("built-up")) and mixed(gain("bare")),
           "pretraining changed sign between seeds over herbaceous wetland, bare ground and in built-up land")
    c.true(gain("steep (slope >= 10 deg)")["mean"] < min(gain(k)["mean"] for k in ("cropland", "grass and shrub"))
           and gain("built-up")["mean"] < min(gain(k)["mean"] for k in ("cropland", "grass and shrub")),
           "pretraining gain smaller in built-up land and on steep slopes than in cropland and in grass and shrub")
    c.text(f"({f(gain('cropland')['mean'], 3)} and {f(gain('grass and shrub')['mean'], 3)})", "Discussion: gain in cropland and grass and shrub")
    # the size effect by setting (H6): never positive beyond its SD; which settings change sign
    land = [k for k in st if not k.startswith("event") and k != "all"]
    h6 = s["hypotheses"]["size effect not positive beyond its SD in any supported setting"]
    c.true(h6["holds"] and all(st[k]["size"]["mean"] <= st[k]["size"]["sd"] for k in st), "size: positive beyond its SD in no setting")
    c.true({k for k in land if st[k]["size"]["mean"] < 0} == {"built-up", "cropland", "grass and shrub", "bare",
                                                            "steep (slope >= 10 deg)", "gentle (slope < 10 deg)"},
           "size: mean negative in built-up, cropland, grass and shrub, bare and both classes of terrain")
    for k in ("tree cover", "herbaceous wetland", "permanent water"):
        c.text(pm(st[k]["size"], 3), f"strata.{k} size")
    c.true({k for k in land if mixed(st[k]["size"])} == {"built-up", "steep (slope >= 10 deg)", "tree cover", "grass and shrub",
                                                         "herbaceous wetland"},
           "size changed sign between seeds in built-up, steep, tree cover, grass and shrub and herbaceous wetland")
    # by event
    evs = {e: st[f"event {e}"] for e in held["events"]}
    for e in ("502", "277", "1111006"):
        c.text(pm(evs[e]["pretraining (foundation_fullft)"], 3), f"event {e} pretraining")
    c.true(sum(r["size"]["mean"] < 0 for r in evs.values()) == 4 and evs["275"]["size"]["mean"] > 0
           and min(evs, key=lambda e: evs[e]["size"]["mean"]) == "555", "size lowered the IoU in four events, most in Spain, not in Croatia")
    c.text(f"Spain ({pm(evs['555']['size'], 3)})", "event 555 size")
    c.text(f"Croatia ({pm(evs['275']['size'], 3)})", "event 275 size")
    c.true({e for e, r in evs.items() if mixed(r["size"])} == {"275", "277", "1111006"},
           "size changed sign between seeds in Croatia, Turkey and Madagascar")
    c.text(span([gain(k)["mean"] for k in ("tree cover", "built-up", "steep (slope >= 10 deg)")], 3),
           "pretraining gain in tree cover, built-up land and steep terrain (Discussion)")
    c.text(span([gain(f"event {e}")["mean"] for e in held["events"]], 3), "range of the pretraining gain by event")
    c.text(f(st["event 555"]["iou"]["control_scratch"]["mean"], 3) + " against " +
           f(st["event 555"]["iou"]["baseline_unet"]["mean"], 3), "Spain: priors control against baseline")
    c.text(f(st["event 1111006"]["iou"]["baseline_unet"]["mean"], 3), "baseline on the Malagasy event")

    # 4.1: the kinds of error by setting, from the per-run strata files (<network>_cb_flood_events_s<seed>_strata.json)
    runs = {m: [load(f"{m}_cb_flood_events_s{sd}_strata.json")["strata"] for sd in (0, 1, 2)] for m in COL.values()}
    far = lambda r: r["fp"] / (r["pixels"] - r["water_pixels"])
    netmean = lambda k, fn: [sum(fn(r[k]) for r in runs[m]) / 3 for m in COL.values()]
    share = lambda k: st[k]["water_pixels"] / st[k]["pixels"]
    ST = "steep (slope >= 10 deg)"
    c.text(f"{pct(share('built-up'), 1)} of the built-up pixels and {pct(share(ST), 1)} of the steep ones, against "
           f"{pct(share('cropland'))} of cropland", "water share of built-up, steep and cropland pixels")
    c.true(share("built-up") < 0.01, "water under 1% of the built-up pixels")
    n_fa = sum(r["built-up"]["fp"] > r["built-up"]["fn"] for m in COL.values() for r in runs[m])
    n_miss = sum(r[ST]["fn"] > r[ST]["fp"] for m in COL.values() for r in runs[m])
    c.text(f"the false alarms outnumbered the missed water in {n_fa} of the {3 * len(COL)} runs", "built-up: runs with more false alarms than misses")
    c.text(f"the missed water outnumbered the false alarms in {n_miss} of the {3 * len(COL)} runs", "steep: runs with more misses than false alarms")
    c.true(n_fa > 10 and n_miss > 10, "most runs: false alarms in built-up land, misses on steep slopes")
    fr = {k: netmean(k, far) for k in ("built-up", ST, "cropland")}
    rg = lambda xs, d=1: f"{pct(min(xs), d)} to {pct(max(xs), d)}"
    c.text(f"the networks mapped as water {rg(fr['built-up'])} of the dry built-up pixels", "built-up: share of dry pixels mapped as water")
    c.text(f"than in cropland ({rg(fr['cropland'])})", "cropland: share of dry pixels mapped as water")
    c.text(f"the share of dry steep pixels mapped as water, {rg(fr[ST])},", "steep: share of dry pixels mapped as water")
    c.true(max(fr["built-up"]) < min(fr["cropland"]) and max(fr[ST]) < min(fr["cropland"]),
           "built-up and steep: smaller share of dry pixels mapped as water than in cropland, for every network")
    rec = lambda k: netmean(k, lambda r: r["recall"])
    c.text(f"found only {rg(rec('built-up'), 0)} of the water", "built-up recall")
    c.text(f"(precision {span(netmean('built-up', lambda r: r['precision']), 2)})", "built-up precision")
    c.text(f"(recall {span(rec(ST), 2)})", "steep recall")
    c.text(f"(precision {span(netmean(ST, lambda r: r['precision']), 2)})", "steep precision")
    c.true(0.4 < sum(netmean(ST, lambda r: r["precision"])) / len(COL) < 0.6, "steep: about half of what was mapped as water was not")
    c.text(f"(recall {span(rec('tree cover'), 2)})", "tree cover recall")
    c.true(0.45 < min(rec("tree cover")) and max(rec("tree cover")) < 0.6, "under trees: about half of the water missed")
    # 4.1: the other pretrained networks, gain over the priors control by setting (mean over seeds of the paired differences)
    def g(m, k):
        return [a[k]["iou"] - b[k]["iou"] for a, b in zip(runs[m], runs["control_scratch"])]
    gm = lambda m, k: sum(g(m, k)) / 3
    sets = [k for k in st if not k.startswith("event") and k != "all"]
    c.text(f"with LoRA the gain on steep slopes ({f(gm('foundation_lora', ST), 3)}) exceeded those in cropland "
           f"({f(gm('foundation_lora', 'cropland'), 3)}) and in grass and shrub ({f(gm('foundation_lora', 'grass and shrub'), 3)}) with every seed",
           "LoRA: gain on steep slopes against cropland and grass and shrub")
    c.true(all(s_ > max(c_, g_) for s_, c_, g_ in zip(g("foundation_lora", ST), g("foundation_lora", "cropland"), g("foundation_lora", "grass and shrub"))),
           "LoRA: steep gain above the cropland and grass and shrub gains with every seed")
    dw = [b_ > max(c_, g_) for b_, c_, g_ in zip(g("foundation_decur", "built-up"), g("foundation_decur", "cropland"), g("foundation_decur", "grass and shrub"))]
    c.text(f"DeCUR gained more in built-up land ({f(gm('foundation_decur', 'built-up'), 3)}) than in either "
           f"({f(gm('foundation_decur', 'cropland'), 3)} and {f(gm('foundation_decur', 'grass and shrub'), 3)}) with two of the three seeds",
           "DeCUR: gain in built-up land against cropland and grass and shrub")
    c.true(sum(dw) == 2, "DeCUR: built-up gain above both with two of the three seeds")
    c.true(max(sets, key=lambda k: gm("foundation_lora", k)) == ST and max(sets, key=lambda k: gm("foundation_decur", k)) == "built-up",
           "LoRA gained most on steep slopes and DeCUR in built-up land, of all settings")
    # Discussion: the MoCo gain relative to the priors control
    rel = lambda k: f"{f(100 * (st[k]['iou']['foundation_fullft']['mean'] / st[k]['iou']['control_scratch']['mean'] - 1), 0)}%"
    c.text(f"the gain being {rel('built-up')} in built-up land, where it changed sign between seeds, and {rel(ST)} on steep slopes, "
           f"against {rel('cropland')} in cropland and {rel('grass and shrub')} in grass and shrub", "MoCo gain relative to the priors control by setting")
    c.true(min(gain("built-up")["values"]) < 0 < max(gain("built-up")["values"]), "built-up: the pretraining gain changed sign between seeds")
    # 4.2 (2026-12-15): the ImageNet control and H8 (summary: effects.cb_flood_events, hypotheses)
    ein = eff["pretraining (foundation_imagenet)"]
    c.true(all(v > 0 for v in ein["values"]), "the ImageNet control above the priors control with every seed")
    c.text(f"by {pm(ein, 3)}, about four fifths of the MoCo network's gain", "ImageNet against the priors control")
    c.true(0.75 < ein["mean"] / pre["foundation_fullft"]["mean"] < 0.85, "the ImageNet gain about four fifths of the MoCo gain")
    evb = eff["versus baseline (foundation_imagenet)"]
    c.true(min(evb["values"]) < 0 < max(evb["values"]), "ImageNet against the baseline changes sign between seeds")
    c.text(f"level with the baseline U-Net ({pm(evb, 3)}, changing sign between seeds)", "ImageNet against the baseline")
    h8 = s["hypotheses"]["H8 MoCo against the ImageNet start on the held-out events"]
    c.true(h8["outcome"] == "Sentinel-1 pretraining adds to the ImageNet start" and h8["every MoCo run above every ImageNet run"],
           "H8 held, and every MoCo run above every ImageNet run")
    mi = eff["versus ImageNet (foundation_fullft)"]
    c.text(f"scored above the ImageNet control with every seed, by {pm(mi, 3)}", "H8: MoCo against ImageNet")
    d1 = (load("foundation_fullft_cb_flood_events_s1.json")["test_scores"]["iou"]
          - load("foundation_imagenet_cb_flood_events_s1.json")["test_scores"]["iou"])
    c.true(abs(d1 - min(mi["values"])) < 1e-9, "seed 1 gives the narrowest MoCo lead over ImageNet")
    c.text(f"by {pm(mi, 3)} but by only {f(d1, 4)} with seed 1", "H8: the narrowest seed")
    c.text(f"Held narrowly, by {f(d1, 4)} with one seed", "Table 2: H8")
    c.text(f"MoCo encoder led the ImageNet start with every seed, by only {f(mi['mean'], 3)} on average", "contribution 3: MoCo against ImageNet")
    c.text(f"{f(mi['mean'], 3)} on average and positive with every seed", "Discussion: MoCo against ImageNet")
    c.text(f"and ImageNet weights by {f(ein['mean'], 3)};", "abstract: the ImageNet gain")
    sci, dci = eff["versus ImageNet (foundation_softcon)"], eff["versus ImageNet (foundation_decur)"]
    c.true(all(v > 0 for v in sci["values"] + dci["values"]), "SoftCon and DeCUR above the ImageNet control with every seed")
    c.text(f"by {pm(sci, 3)} and {pm(dci, 3)}", "SoftCon and DeCUR against ImageNet")
    ub = load("event_uncertainty.json")
    mib = ub["bootstrap"]["effects"]["foundation_fullft minus foundation_imagenet"]["all"]
    c.true(mib["low"] < 0 < mib["high"], "the MoCo lead over ImageNet not above zero in every resample")
    c.text(f"was {f(mib['low'], 3)} to {f(mib['high'], 3)} (the lead was positive in {pct(mib['p_above_zero'])} of them), and its mean over seeds was positive "
           f"in only {words[ub['per_event']['foundation_fullft minus foundation_imagenet']['events_with_positive_mean']]} of the five events",
           "H8 over events")
    sib = ub["bootstrap"]["effects"]["foundation_softcon minus foundation_imagenet"]["all"]
    c.true(abs(sib["p_above_zero"] - 3124 / 3125) < 1e-12, "SoftCon above ImageNet in all but one resample")
    c.text(f"stayed above zero in all but one resample (interval {f(sib['low'], 3)} to {f(sib['high'], 3)})", "SoftCon against ImageNet over events")
    c.text(f"SoftCon, {f(sci['mean'], 3)}, held in all but one", "Discussion: SoftCon against ImageNet")
    bu = st["built-up"]
    c.true(all(v > 0 for v in bu["pretraining (foundation_imagenet)"]["values"]) and all(v < 0 for v in bu["MoCo minus ImageNet"]["values"]),
           "built-up: the ImageNet start gained more than the MoCo network with every seed")
    gs = st["grass and shrub"]
    c.true(all(v > 0 for v in gs["MoCo minus ImageNet"]["values"]), "grass and shrub: the MoCo network gained more than the ImageNet start with every seed")
    c.text(f"({pm(bu['pretraining (foundation_imagenet)'], 3)} against {pm(bu['pretraining (foundation_fullft)'], 3)}) and less in grass and shrub "
           f"({f(gs['pretraining (foundation_imagenet)']['mean'], 3)} against {f(gs['pretraining (foundation_fullft)']['mean'], 3)})", "ImageNet against MoCo by setting")

    # 4.1 (2026-12-15): the classical rules, fitted on the training events (classical_fit.json) and scored on
    # the held-out events in the networks' second pass (threshold_/change_cb_flood_events_strata.json)
    fit = load("classical_fit.json")["rules"]
    thr = load("threshold_cb_flood_events_strata.json")["strata"]
    chg = load("change_cb_flood_events_strata.json")["strata"]
    tf, cf = fit["threshold"], fit["change"]
    c.true(tf["chosen_band"] == "VV" and cf["chosen_band"] == "VV", "both rules chose VV on validation")
    c.text(f"chose VV and {f(tf['params']['t_db'], 1)} dB, with a validation IoU of {f(tf['bands']['VV']['val_iou'], 3)} "
           f"against {f(tf['bands']['VH']['val_iou'], 3)} for VH", "threshold rule: polarisation, threshold, validation IoU")
    c.text(f"Threshold rule (VV below {f(tf['params']['t_db'], 1)} dB)", "Table 4: the threshold rule's label")
    c.true(cf["params"]["d_db"] == -20.0 and cf["params"]["t_db"] == tf["params"]["t_db"],
           "change rule: same threshold, second threshold at the end of its search range (a fall of 20 dB)")
    added = (chg["all"]["tp"] - thr["all"]["tp"]) + (chg["all"]["fp"] - thr["all"]["fp"])
    c.true(chg["all"]["tp"] >= thr["all"]["tp"] and chg["all"]["fp"] >= thr["all"]["fp"], "the change rule only adds water")
    c.text(f"differ from the threshold rule's in {added:,} of the {f(thr['all']['pixels'] / 1e6, 1)} million held-out pixels",
           "change rule: pixels in which its map differs")
    for label, k in SETTING.items():
        c.cell(3, T[3], label, "Threshold", f(thr[k]["iou"], 3), f"threshold strata.{k}.iou")
    for col, x in (("IoU", "iou"), ("F1", "f1"), ("Precision", "precision"), ("Recall", "recall")):
        c.cell(4, T[4], f"Threshold rule (VV below {f(tf['params']['t_db'], 1)} dB)", col, f(thr["all"][x], 4), f"threshold all.{x}")
    supported = [k for k in st if st[k]["meets_support"] and k != "all" and not k.startswith("event")]
    low2 = sorted(supported, key=lambda k: thr[k]["iou"])[:2]
    c.true(set(low2) == {"built-up", ST}, "H7: the threshold rule's two lowest settings are built-up land and steep terrain")
    c.true(all(set(sorted(supported, key=lambda k: chg[k]["iou"])[:2]) == {"built-up", ST} for _ in [0]),
           "H7: so are the change rule's")
    c.true(all(set(sorted(supported, key=lambda k, m=m: sum(r[k]["iou"] for r in runs[m]) / 3)[:2]) == {"built-up", ST}
               for m in COL.values()), "every network's two lowest settings are built-up land and steep terrain")
    c.text(f"built-up land (IoU {f(thr['built-up']['iou'], 3)}) and steep terrain ({f(thr[ST]['iou'], 3)})",
           "H7: the threshold rule's two lowest settings")
    lead = lambda k: [sum(r[k]["iou"] for r in runs[m]) / 3 - thr[k]["iou"] for m in COL.values()]
    c.text(f"led it by {span(lead('built-up'), 3)}, about as much as pooled, so that none exceeded an IoU of 0.12",
           "networks against the threshold rule in built-up land")
    c.true(max(sum(r["built-up"]["iou"] for r in runs[m]) / 3 for m in COL.values()) < 0.12, "every network below an IoU of 0.12 in built-up land")
    c.text(f"Under trees the threshold rule found a third of the water (recall {f(thr['tree cover']['recall'], 3)})", "threshold recall under trees")
    c.text(f"in tree cover (by {span(lead('tree cover'), 3)}), over bare ground ({span(lead('bare'), 3)}) and on steep slopes "
           f"({span(lead(ST), 3)})", "networks against the threshold rule under trees, over bare ground and on steep slopes")
    below = sum(x < 0 for x in lead("grass and shrub"))
    c.text(f"in grass and shrub {words[below]} of the {words[len(COL)]} networks scored below it ({f(thr['grass and shrub']['iou'], 3)})",
           "networks below the threshold rule in grass and shrub")
    c.true(max(lead("tree cover") + lead("bare") + lead(ST)) > max(max(lead(k)) for k in supported if k not in ("tree cover", "bare", ST)),
           "the networks led the threshold rule most under trees, over bare ground and on steep slopes")
    c.text(f"the threshold rule scored {f(thr['all']['iou'], 3)}, {span(lead('all'), 3)} below the networks in the same pass",
           "threshold rule pooled, against the networks")
    c.text(f"precision ({f(thr['all']['precision'], 3)}) and a lower recall ({f(thr['all']['recall'], 3)})",
           "threshold rule pooled precision and recall")
    c.true(all(thr["all"]["precision"] > sum(r["all"]["precision"] for r in runs[m]) / 3 and
               thr["all"]["recall"] < sum(r["all"]["recall"] for r in runs[m]) / 3 for m in COL.values()),
           "the threshold rule: higher precision and lower recall than every network")
    c.true(thr["tree cover"]["recall"] < 0.34 and min(rec("tree cover")) > 0.45,
           "under trees the threshold found about a third of the water, the networks about half")
    c.text(f"by only {span(lead('all'), 3)} IoU", "Discussion and Conclusions: the networks' pooled lead over the threshold")

    # 4.1 and 4.2 (2026-12-15): the bootstrap over the five held-out events (event_uncertainty.json)
    unc = load("event_uncertainty.json")
    from math import comb
    c.true(2 ** 3 == 8 and comb(6, 3) == 20, "three seeds agree by chance one time in eight; three runs above three, one in twenty")
    c.text("all three seeds favour a given one by chance one time in eight, and every run of a given one lies above every run of the other one time in twenty",
           "3.4: chance agreement of three seeds")
    c.true(unc["consistency"] == "every event and setting total equals the _strata.json files",
           "the per-event pass reproduces the counts of the strata files")
    c.true(unc["resamples"]["equally_likely_draws"] == 3125, "3,125 equally likely resamples")
    c.text("3,125", "the number of resamples")
    bo = unc["bootstrap"]
    who = list(COL.values()) + ["threshold"]
    CB, CS = "cropland minus built-up", f"cropland minus {ST}"
    con = lambda m, k: bo["contrasts"][m][k]
    c.true(all(con(m, CB)["p_above_zero"] == 1 and con(m, CS)["p_above_zero"] == 1 for m in who),
           "cropland above built-up land and above steep terrain in every resample, every network and the threshold rule")
    c.text(f"were {f(min(con(m, CB)['low'] for m in who), 2)} and {f(min(con(m, CS)['low'] for m in who), 2)} at the least",
           "the lowest lower ends of the two contrasts' intervals")
    bi = bo["iou"]["baseline_unet"]
    c.text(f"the 95% interval of the baseline's IoU over the resamples spanned {f(bi['built-up']['low'], 3)} to {f(bi['built-up']['high'], 3)}, "
           f"and that of its pooled IoU {f(bi['all']['low'], 3)} to {f(bi['all']['high'], 3)}", "the baseline's intervals over events")
    ef = lambda k: bo["effects"][k]["all"]
    pg = ef("foundation_fullft minus control_scratch")
    c.true(pg["p_above_zero"] == 1, "the MoCo gain above zero in every resample")
    c.text(f"(interval {f(pg['low'], 3)} to {f(pg['high'], 3)})", "the MoCo gain's interval over events")
    pe = unc["per_event"]["foundation_fullft minus control_scratch"]
    c.true(all(pe[e]["every_seed_positive"] for e in unc["events"]), "the MoCo gain positive within each event with every seed")
    c.text(f"it ranged from {span(unc['leave_one_out']['foundation_fullft minus control_scratch'].values(), 3)}",
           "the MoCo gain with one event left out")
    c.true(all(ef(f"{m} minus control_scratch")["p_above_zero"] == 1 for m in ("foundation_softcon", "foundation_lora", "foundation_decur")),
           "the SoftCon, LoRA and DeCUR gains above zero in every resample")
    sz_ = ef("scalematched_unet minus baseline_unet")
    sev = unc["per_event"]["scalematched_unet minus baseline_unet"]
    c.true(abs(sz_["p_above_zero"] - 1 / 3125) < 1e-12 and sev["events_with_positive_mean"] == 1 and sev["275"]["mean"] > 0,
           "the size effect below zero in all but one resample, the one made of the Croatian event alone")
    c.text("stayed below zero in all but one of the 3,125 resamples, the one that draws the Croatian event five times",
           "the size effect over events")
    c.text(f"(interval {f(sz_['low'], 3)} to {f(sz_['high'], 3)})", "the size effect's interval over events")
    ct = ef("control_scratch minus threshold")
    c.true(ct["low"] < 0 < ct["high"], "the priors control against the threshold rule: the interval includes zero")
    c.text(f"(interval {f(ct['low'], 3)} to {f(ct['high'], 3)})", "the priors control against the threshold rule over events")
    c.true(unc["per_event"]["control_scratch minus threshold"]["events_with_positive_mean"] == 2,
           "the priors control below the threshold rule in three of the five events")

    # Sections 2 and 3.5 (2026-12-15): the speckle of the chips and of the Yagi scene (speckle_stats.json), and
    # the EMSR754 reference (yagi_emsr754_reference.json)
    spk = load("speckle_stats.json")
    tr7, yk = spk["kuro_siwo"]["train"]["median_cv"], spk["yagi"]
    c.true(spk["chosen_k"] == 11, "the registered rule chose an 11 x 11 boxcar")
    c.text(f"{f(tr7['VV']['7'], 2)} in VV and {f(tr7['VH']['7'], 2)} in VH", "median local CV of the training chips")
    c.text(f"{f(yk['k1']['VV']['7'], 2)} and {f(yk['k1']['VH']['7'], 2)} in the scene as fetched", "median local CV of the scene")
    c.text(f"{f(yk['k11']['VV']['7'], 2)} and {f(yk['k11']['VH']['7'], 2)} after an 11 × 11 boxcar", "median local CV after the boxcar")
    c.true(min(spk["gap_to_training_chips"], key=spk["gap_to_training_chips"].get) == "k11", "11 is the window closest to the chips")
    yr = load("yagi_emsr754_reference.json")["pixels_scored_tiles"]
    scored_px = yr["not water"] + yr["flooded area"] + yr["permanent water"]
    c.text(f"this leaves {scored_px:,} pixels, of which {yr['flooded area'] + yr['permanent water']:,} are water, and leaves out "
           f"{yr['flood trace']:,} pixels of flood traces", "the scored part of the Yagi scene")

    # 4.2 and 4.3: comparisons that do not rest on pairing the runs by seed
    for task, pre_ in (("cb_flood_events", ("foundation_fullft", "foundation_lora", "foundation_softcon", "foundation_decur")),
                       ("cb_dfc", ("foundation_fullft",)), ("cb_flood_id", ("foundation_fullft", "foundation_lora"))):
        nt = s["networks"][task]
        runs_of = lambda m: nt[m]["iou"]["values"]
        c.true(all(min(runs_of(m)) > max(runs_of("control_scratch")) for m in pre_),
               f"{task}: every run of a pretrained network above every run of the priors control")
        c.true(max(runs_of("scalematched_unet")) > min(runs_of("baseline_unet")),
               f"{task}: the best run of the size control above the weakest run of the baseline")
    nr = lambda m: nets[m]["iou"]["values"]
    c.true(min(nr("foundation_fullft")) > max(nr("baseline_unet"))
           and all(min(nr(m)) < max(nr("baseline_unet")) for m in ("foundation_lora", "foundation_softcon", "foundation_decur",
                                                                    "foundation_imagenet")),
           "every MoCo run above every baseline run, which no other pretrained network did")
    c.text(f"its best run ({f(max(nr('scalematched_unet')), 3)}) scored above the weakest run of the baseline ({f(min(nr('baseline_unet')), 3)})",
           "size control: best run against the weakest baseline run")
    # Discussion and abstract: the share of city in the Typhoon Yagi scene against the held-out events
    c.text(f"no more than {f(100 * max(e['land_cover_share']['built-up'] for e in held['events'].values()), 1)}% of any event",
           "largest built-up share of a held-out event")

    # 4.2: DFC2020 and the in-distribution split (their table was dropped on 2026-12-15; the text quotes them)
    dfc, idn = s["networks"]["cb_dfc"], s["networks"]["cb_flood_id"]
    ed, ei = s["effects"]["cb_dfc"], s["effects"]["cb_flood_id"]
    c.text(pm(ed["pretraining (foundation_fullft)"], 4), "DFC2020 pretraining")
    c.text(pm(ed["size (scalematched_unet - baseline_unet)"], 4, absolute=True), "DFC2020 size")
    c.text(pm(ed["versus baseline (foundation_fullft)"], 4), "DFC2020 MoCo versus baseline")
    c.true(all(v > 0 for v in ed["pretraining (foundation_fullft)"]["values"]) and
           all(v < 0 for v in ed["size (scalematched_unet - baseline_unet)"]["values"]) and
           all(v > 0 for v in ed["versus baseline (foundation_fullft)"]["values"]), "DFC2020 signs with every seed")
    c.text(f"between {span([dfc[m]['iou']['mean'] for m in dfc], 3).replace(' to ', ' and ')}", "DFC2020 IoU range")
    for k in ("pretraining (foundation_fullft)", "pretraining (foundation_lora)", "versus baseline (foundation_fullft)",
              "versus baseline (foundation_lora)"):
        c.text(pm(ei[k], 3), f"in-distribution {k}")
        c.true(all(v > 0 for v in ei[k]["values"]), f"in-distribution {k} positive with every seed")
    sz = ei["size (scalematched_unet - baseline_unet)"]
    c.text(pm(sz, 3, absolute=True), "in-distribution size")
    c.true(all(v < 0 for v in sz["values"]), "in-distribution size: negative with every seed")
    c.text(f"size lowered it by {pm(sz, 3, absolute=True)}", "in-distribution size")
    c.text(span([idn[m]["iou"]["mean"] for m in idn], 3), "in-distribution IoU range")
    c.true(all(idn[m]["iou"]["mean"] > nets[m]["iou"]["mean"] for m in idn),
           "every network scored higher on the in-distribution split than on the held-out events")
    c.text(f"than on the held-out events ({span([iou[m] for m in idn], 3)})",
           "held-out IoU range of the same networks beside the in-distribution one")

    # Table 5 and 4.3: UrbanSARFloods, two bands (Table 6 until 2026-12-15)
    u = s["urbansarfloods"]["urbansarfloods"]
    hc = lambda x, cl: s["urbansarfloods"]["harness check"]["scores"][x][cl]["f1"]     # the float16 code check, one run
    c.true(u["support identical in every run"], "UrbanSARFloods support identical in every run")
    c.true(len(u["runs"]) == 15, "15 two-band runs")
    scene = None
    for row in T[5][1:]:
        scene = row[0] or scene
        sc, cls = SCENE[scene], {"Open": "open flood", "Urban": "urban flood"}[row[1]]
        rows = [T[5][0], [scene] + row[1:]]               # the scene cell is empty on its second row
        c.cell(5, rows, scene, "Flooded pixels", f"{u['support'][sc][cls]:,}", f"support.{sc}.{cls}")
        for col, m in list(COL.items())[:5]:
            c.cell(5, rows, scene, col, f(u["networks"][m][sc][cls]["f1"]["mean"], 3), f"{m}.{sc}.{cls}.f1 ({row[1]})")
    pooled = lambda m, cls, k="f1": u["networks"][m]["pooled"][cls][k]
    sup = u["support"]
    c.text(f"{f(sup['20230609_NovaKakhovka']['open flood'] / 1e6, 1)} of {f(sup['pooled']['open flood'] / 1e6, 1)} million",
           "Nova Kakhovka share of the flooded open pixels")
    c.text(f"{sup['Jubba, both scenes']['urban flood']:,}", "flooded urban pixels at Jubba")
    five = list(COL.values())[:5]
    c.text(span([pooled(m, "open flood")["mean"] for m in five], 3), "pooled open-flood F1 range")
    c.text(span([pooled(m, "urban flood")["mean"] for m in five], 3), "pooled urban-flood F1 range")
    c.true(max(pooled(m, "urban flood")["mean"] for m in five) < 0.06, "pooled urban-flood F1 below 0.06")
    h = u["hypotheses"]
    c.true(not h["H1 pretraining gain in pooled F1 larger for urban than for open floods"]["holds"], "H1 failed")
    c.true(h["H2 size control not above baseline in pooled urban-flood F1 beyond its SD"]["holds"], "H2 held")
    h3 = h["H3 every network lower F1 on urban than on open floods in every test scene"]
    c.true(h3["holds"] and h3["holds for every seed"], "H3 held, by mean and by every run")
    c.text(pm(h["H1 pretraining gain in pooled F1 larger for urban than for open floods"]["urban minus open gain"], 3),
           "H1 urban minus open gain")
    ef, es = u["effects"], u["effects by scene"]
    for k in ("pretraining (foundation_fullft), urban flood", "pretraining (foundation_fullft), open flood",
              "pretraining (foundation_lora), open flood", "pretraining (foundation_lora), urban flood",
              "size, urban flood", "size, open flood"):
        c.text(pm(ef[k], 3), f"urbansarfloods effect {k}")
    c.true(all(v > 0 for v in ef["pretraining (foundation_fullft), urban flood"]["values"]), "urban gain positive, every seed")
    c.text(f(max(ef["pretraining (foundation_fullft), open flood"]["values"]), 3), "largest seed of the open gain")
    for k in ("pretraining (foundation_fullft), open flood", "pretraining (foundation_fullft), urban flood"):
        c.text(pm(es["20210727_Weihui"][k], 3), f"Weihui {k}")
    sc4 = ["20231201_Jubba_1", "20231201_Jubba_2", "20230609_NovaKakhovka"]
    c.true(max(es[x][f"pretraining (foundation_fullft), {cl}"]["mean"] for x in sc4 for cl in ("open flood", "urban flood")) <= 0.035,
           "outside Weihui neither gain averages more than 0.035")
    c.text(f(es["20230609_NovaKakhovka"]["pretraining (foundation_fullft), open flood"]["mean"], 3), "Nova Kakhovka open gain")
    c.text(f(max(es[x]["pretraining (foundation_fullft), urban flood"]["mean"] for x in ["20210727_Weihui"] + sc4), 3),
           "largest urban gain in any scene")
    c.true(all(es[x][f"size, {cl}"]["mean"] <= es[x][f"size, {cl}"]["sd"] for x in ["20210727_Weihui"] + sc4
               for cl in ("open flood", "urban flood")), "in no scene does size raise either F1 beyond its SD")
    four = [m for m in five if m != "foundation_lora"]
    for k in ("precision", "recall"):
        c.text(span([pooled(m, "urban flood", k)["mean"] for m in four], 3), f"pooled urban {k} of four networks")
        c.text(f(pooled("foundation_lora", "urban flood", k)["mean"], 3), f"LoRA pooled urban {k}")
    c.true(min(min(r["scores"]["pooled"][cl]["errors_with_no_flood"] for cl in ("open flood", "urban flood"))
               for r in u["runs"]) > 0.97, "more than 97% of each flood class's errors against no flood, every run")
    # the code check (float16, one run): since 2026-12-15 the text states only where it fell short of
    # Zhao et al.'s U-Net (urban floods at Jubba); its numbers are no longer quoted
    for cl in ("open flood", "urban flood"):
        c.text(f(pooled("baseline_unet", cl)["mean"], 3), f"baseline two-band pooled {cl}")
    zhao = {("20210727_Weihui", "open flood"): 0.70, ("Jubba, both scenes", "open flood"): 0.55,
            ("20230609_NovaKakhovka", "open flood"): 0.32, ("20210727_Weihui", "urban flood"): 0.10,
            ("Jubba, both scenes", "urban flood"): 0.50, ("20230609_NovaKakhovka", "urban flood"): 0.04}
    c.true([k for k, v in zhao.items() if hc(*k) < v] == [("Jubba, both scenes", "urban flood")],
           "the code check fell short of Zhao et al.'s U-Net (their Tables 3 and 4) only for urban floods at Jubba")

    # Table 6 and 4.3: all eight images (H4; Table 7 until 2026-12-15)
    ua = s["urbansarfloods"]["urbansarfloods_all"]
    c.true(len(ua["runs"]) == 15 and ua["support identical in every run"], "15 eight-band runs sharing one support")
    scene = None
    for row in T[6][1:]:
        scene = row[0] or scene
        sc, cls = SCENE[scene], {"Open": "open flood", "Urban": "urban flood"}[row[1]]
        rows = [T[6][0], [scene] + row[1:]]
        c.cell(6, rows, scene, "Flooded pixels", f"{ua['support'][sc][cls]:,}", f"eight bands support.{sc}.{cls}")
        for col, m in list(COL.items())[:5]:
            c.cell(6, rows, scene, col, f(ua["networks"][m][sc][cls]["f1"]["mean"], 3), f"eight bands {m}.{sc}.{cls}.f1 ({row[1]})")
    p8 = lambda m, cls, k="f1": ua["networks"][m]["pooled"][cls][k]
    two = lambda cls, k="f1": [pooled(m, cls, k)["mean"] for m in five]
    eight = lambda cls, k="f1": [p8(m, cls, k)["mean"] for m in five]
    between = lambda xs: f"between {f(min(xs), 3)} and {f(max(xs), 3)}"
    c.text(f"from {between(two('open flood'))} with post-event intensity to {between(eight('open flood'))}", "pooled open F1, two against eight images")
    c.text(f"from {between(two('urban flood'))} to {between(eight('urban flood'))}", "pooled urban F1, two against eight images")
    c.true(all(ua["networks"][m][sc][cl]["f1"]["mean"] > u["networks"][m][sc][cl]["f1"]["mean"] for m in five
               for sc in ("20210727_Weihui", "20231201_Jubba_1", "20231201_Jubba_2", "20230609_NovaKakhovka")
               for cl in ("open flood", "urban flood")), "eight images: every network better in every scene, both kinds of flood")
    gains = [a - b for a, b in zip(eight("urban flood"), two("urban flood"))]
    c.true(min(gains) > max(max(eight("urban flood")) - min(eight("urban flood")), max(two("urban flood")) - min(two("urban flood"))),
           "the smallest gain from eight images exceeds any difference between networks given the same input")
    c.true(min(a / b for a, b in zip(eight("urban flood"), two("urban flood"))) > 3, "urban flood F1 several (over three) times higher with eight images")
    c.text(f"rose to {span(eight('urban flood'), 2)}", "eight-image urban F1 (abstract)")
    for k in ("precision", "recall"):
        c.text(f"from {between(two('urban flood', k))} to {between(eight('urban flood', k))}", f"pooled urban {k}, two against eight images")
    others = ["20210727_Weihui", "20231201_Jubba_1", "20231201_Jubba_2"]
    for sc in others + ["20230609_NovaKakhovka"]:
        c.true(all(ua["networks"][m][sc]["urban flood"]["f1"]["mean"] < ua["networks"][m][sc]["open flood"]["f1"]["mean"]
                   for m in five), f"eight images: urban below open at {sc}")
    nk = max(ua["networks"][m]["20230609_NovaKakhovka"]["open flood"]["f1"]["mean"] for m in five)
    c.true(all(nk < ua["networks"][m][sc]["open flood"]["f1"]["mean"] for m in five for sc in others),
           "eight images: Nova Kakhovka the hardest scene for open floods")
    d_open = u["support"]["pooled"]["open flood"] - ua["support"]["pooled"]["open flood"]
    c.true(0 < d_open < 0.001 * u["support"]["pooled"]["open flood"], "the eight-image input leaves out under 0.1% of the open-flood pixels")
    c.true(ua["support"]["pooled"]["urban flood"] == u["support"]["pooled"]["urban flood"], "the same urban pixels with either input")
    h4 = next(iter(ua["hypotheses"].values()))
    pa = h4["(a) every network's pooled urban-flood F1 higher with eight bands"]
    pb = h4["(b) with eight bands, pretraining gain larger for urban than for open floods"]
    c.true(pa["holds"] and pa["holds for every seed"] and pb["holds (mean above 0)"] is False and h4["holds"] is False,
           "H4: (a) holds with every seed, (b) fails")
    c.text(f"by {span([r['eight minus two, per seed']['mean'] for r in pa['networks'].values()], 2)} depending",
           "H4 (a): the rise per network")
    c.text(pm(pb["urban minus open gain"], 3), "H4 (b): urban minus open gain")
    e8 = ua["effects"]
    c.text(pm(e8["pretraining (foundation_fullft), urban flood"], 3, absolute=True), "eight images: pretraining, urban floods")
    c.true(all(v < 0 for v in e8["pretraining (foundation_fullft), urban flood"]["values"]),
           "eight images: MoCo below its control for urban floods with every seed")
    c.text(f"within {pm(e8['pretraining (foundation_fullft), open flood'], 3)}", "eight images: pretraining, open floods")
    c.text(pm(p8("control_scratch", "urban flood"), 3), "eight images: the priors control's urban F1")
    c.true(max(eight("urban flood")) == p8("control_scratch", "urban flood")["mean"], "eight images: the priors control best for urban floods")
    c.true(all(v < 0 for cl in ("open flood", "urban flood") for v in e8[f"pretraining (foundation_lora), {cl}"]["values"]),
           "eight images: LoRA below its control for both kinds of flood with every seed")
    c.text(pm(e8["size, open flood"], 3, absolute=True), "eight images: size, open floods")
    c.true(all(v < 0 for v in e8["size, open flood"]["values"]), "eight images: size control below the baseline for open floods, every seed")
    c.text(pm(e8["size, urban flood"], 3, absolute=True), "eight images: size, urban floods")
    c.true(not all(v < 0 for v in e8["size, urban flood"]["values"]), "eight images: size for urban floods not negative with every seed")
    c.text(f"from {between(two('urban flood'))} to {between(eight('urban flood'))}, a gain larger", "Discussion: urban F1, two against eight images")
    c.text(span([u["networks"][m]["20230609_NovaKakhovka"]["open flood"]["f1"]["mean"] for m in five], 3), "Nova Kakhovka open F1 range (3 d.)")
    for m in ("foundation_fullft", "baseline_unet", "foundation_lora"):
        for cl in ("open flood", "urban flood"):
            c.text(f(pooled(m, cl)["mean"], 3), f"pooled {cl} F1 of {m}")

    # 4.2: the attribution analysis, three seeds (its figure was dropped on 2026-12-15)
    x = s["saliency, every seed"]
    c.true(x["seeds"] == [0, 1, 2], "saliency for seeds 0 to 2")
    nchips = {v for ch in x["chips"].values() for v in ch.values()}
    c.true(len(nchips) == 1, "saliency on the same chips for both networks with every seed")
    c.text(f"{min(nchips):,} held-out chips with at least 50 water pixels", "saliency chips")
    c.text(pct(x["water share of the chips"]["mean"]), "saliency: water share of the chips")
    ew = {m: f"{f(100 * e['mean'], 1)} ± {f(100 * e['sd'], 1)}%" for m, e in x["energy in water"].items()}
    c.text(f"{ew['foundation_fullft']} against {ew['control_scratch']}", "saliency shares, MoCo against its control")
    c.text(f"from {ew['control_scratch']} to {ew['foundation_fullft']}", "saliency, Discussion")
    p = x["pretraining (foundation_fullft minus control_scratch)"]
    c.text(f"{f(100 * p['mean'], 1)} ± {f(100 * p['sd'], 1)} percentage points", "saliency: pretraining")
    c.true(all(v > 0 for v in p["values"]), "saliency: pretraining raises the share with every seed")

    # 4.4 and Section 5 (2026-12-15): the Typhoon Yagi scene against EMSR754 (yagi_emsr754_eval.json)
    ye = load("yagi_emsr754_eval.json")
    raw_v, filt_v = ye["versions"]
    c.true(ye["boxcar_k"] == 11 and filt_v == "boxcar 11", "the filtered scene is the 11 x 11 boxcar's")
    c.true(ye["region_pixels"] == scored_px and ye["water_pixels"] == yr["flooded area"] + yr["permanent water"],
           "the evaluation scores the pixels of the reference")
    yn = {m: ye["networks"][m] for m in COL.values() if m in ye["networks"]}
    c.true(len(yn) == len(COL) and all(sorted(v) == ["0", "1", "2"] for v in yn.values()), "every network and seed scored on the scene")
    ym = lambda m, v, k, g="all": sum(yn[m][sd][v][g][k] for sd in yn[m]) / len(yn[m])
    yt = lambda m, v, k: sum(yn[m][sd][v][k] for sd in yn[m]) / len(yn[m])
    th = {v: ye["threshold"][v]["scores"] for v in (raw_v, filt_v)}
    TL = f"Threshold rule (VV below {f(tf['params']['t_db'], 1)} dB)"
    for vl, v in (("unfiltered", raw_v), ("filtered", filt_v)):
        c.cell(7, T[7], TL, f"IoU, {vl}", f(th[v]["all"]["iou"], 3), f"Yagi threshold {v} IoU")
        c.cell(7, T[7], TL, f"False alarm rate, {vl}", f(th[v]["all"]["false_alarm_rate"], 3), f"Yagi threshold {v} false alarm rate")
        c.cell(7, T[7], TL, f"Flooded area found, {vl}", f(th[v]["flooded area recall"], 3), f"Yagi threshold {v} flooded area")
        for label, m in NET.items():
            c.cell(7, T[7], label, f"IoU, {vl}", f(ym(m, v, "iou"), 3), f"Yagi {m} {v} IoU")
            c.cell(7, T[7], label, f"False alarm rate, {vl}", f(ym(m, v, "false_alarm_rate"), 3), f"Yagi {m} {v} false alarm rate")
            c.cell(7, T[7], label, f"Flooded area found, {vl}", f(yt(m, v, "flooded area recall"), 3), f"Yagi {m} {v} flooded area")
    nets_ = list(yn)
    runs_ = lambda v: [yn[m][sd][v]["all"]["iou"] for m in nets_ for sd in yn[m]]
    c.text(f"averaged {span([ym(m, raw_v, 'iou') for m in nets_], 3)} over seeds, and ranged from {span(runs_(raw_v), 3)} for single runs",
           "Yagi: networks' IoU unfiltered")
    c.text(f"(recall {span([ym(m, raw_v, 'recall') for m in nets_], 3)})", "Yagi: networks' recall unfiltered")
    fa = [ym(m, raw_v, "false_alarm_rate") for m in nets_]
    sh = [yt(m, raw_v, "share of scored tiles mapped as water") for m in nets_]
    c.text(f"mapped as water {pct(min(fa))} to {pct(max(fa))} of the dry pixels, and {pct(min(sh))} to {pct(max(sh))} of all pixels in the {ye['tiles']} tiles",
           "Yagi: false alarms and water share unfiltered")
    c.text(f"scored {f(th[raw_v]['all']['iou'], 3)} and mapped {pct(th[raw_v]['all']['false_alarm_rate'], 1)} of the dry pixels as water",
           "Yagi: the threshold rule unfiltered")
    ybu = th[raw_v]["built-up"]["pixels"] / ye["region_pixels"]
    c.text(f"Built-up land made up {pct(ybu)} of the scored pixels, against at most {pct(max(bu_share), 1)} of any held-out event (Table 1)",
           "4.4: built-up share of the Yagi scene and of the held-out events")
    c.text(f"its city, which covers {pct(ybu)} of the scored pixels", "Discussion: built-up share of the Yagi scene")
    c.true(0.45 < ybu < 0.55, "Conclusions: about half of the Yagi scene built-up")
    c.text("another processing chain, about half of it built-up", "Conclusions: about half of the scene built-up")
    bfr = [ym(m, raw_v, "false_alarm_rate", "built-up") for m in nets_]
    c.text(f"networks that mapped {pct(min(bfr))} to {pct(max(bfr))} of the dry built-up pixels as water", "4.4: built-up false alarms, scene as fetched")
    c.text(f"it averages over {ye['boxcar_k'] * 10} m without regard to edges", "4.4: the reach of the boxcar on 10 m pixels")
    c.true(yk["k11"]["VV"]["7"] - tr7["VV"]["7"] > 0.02 and abs(yk["k11"]["VH"]["7"] - tr7["VH"]["7"]) < 0.005
           and spk["gap_to_training_chips"]["k11"] < spk["gap_to_training_chips"]["k9"],
           "after the boxcar VV still rougher than the training chips, VH matched, and the gap still shrinking at k = 11")
    c.text(f"make up {pct(yr['permanent water'] / (yr['flooded area'] + yr['permanent water']))} of the reference water",
           "Yagi: permanent water's share of the reference water")
    fr = [yt(m, raw_v, "flooded area recall") for m in nets_]
    c.text(f"it found {pct(th[raw_v]['flooded area recall'])}, against {pct(min(fr))} to {pct(max(fr))} for the networks",
           "Yagi: flooded area found, threshold against networks")
    better = [m for m in nets_ if ym(m, filt_v, "false_alarm_rate") < ym(m, raw_v, "false_alarm_rate")
              and ym(m, filt_v, "iou") > ym(m, raw_v, "iou")]
    c.text(f"{words[len(better)]} of the {words[len(nets_)]} networks raised fewer false alarms and scored a higher mean IoU, "
           f"{span([ym(m, filt_v, 'iou') for m in better], 3)}", "Yagi: networks better after filtering")
    c.text(f"({span([yt(m, filt_v, 'flooded area recall') for m in nets_], 3)} of the flooded area for all {words[len(nets_)]})",
           "Yagi: flooded area found after filtering")
    bfa = lambda v, ms: [ym(m, v, "false_alarm_rate", "built-up") for m in ms]
    c.true(set(nets_) - set(better) == {"scalematched_unet"}, "the wide U-Net the one network not better after filtering")
    c.text(f"the false alarm rate of these {words[len(better)]} fell from between {f(min(bfa(raw_v, better)), 3)} and {f(max(bfa(raw_v, better)), 3)} "
           f"to between {f(min(bfa(filt_v, better)), 3)} and {f(max(bfa(filt_v, better)), 3)}, while that of the wide U-Net rose from "
           f"{f(ym('scalematched_unet', raw_v, 'false_alarm_rate', 'built-up'), 3)} to {f(ym('scalematched_unet', filt_v, 'false_alarm_rate', 'built-up'), 3)}",
           "Yagi: built-up false alarm rate before and after filtering")
    avg = lambda v: sum(ym(m, v, "iou") for m in nets_) / len(nets_)
    closed = (avg(filt_v) - avg(raw_v)) / (th[raw_v]["all"]["iou"] - avg(raw_v))
    c.text(f"raised the IoU from {f(avg(raw_v), 3)} to {f(avg(filt_v), 3)}, closing {pct(closed)} of the gap", "Yagi: the gap closed on average")
    c.text(f"closed only {pct(closed)} of the gap on average", "contribution 4 and Conclusions: the gap closed")
    perm = [yn[m][sd][raw_v]["permanent water"]["recall"] for m in nets_ for sd in yn[m]]
    c.true(min(perm) > th[raw_v]["permanent water"]["recall"], "every run found more of the permanent water than the threshold rule")
    c.text(f"it found {pct(th[raw_v]['permanent water']['recall'])} of them, but every run of every network found more, at least {pct(min(perm))}",
           "Yagi: permanent water found")
    readable = [g for g, v in th[raw_v].items() if isinstance(v, dict) and g not in ("all", "permanent water") and v["water_pixels"] >= SUPPORT]
    c.true(sorted(readable) == ["cropland", "grass and shrub", "tree cover"] and all(
        th[raw_v][g]["iou"] > max(yn[m][sd][raw_v][g]["iou"] for m in nets_ for sd in yn[m]) for g in readable),
           "the threshold rule above every run in cropland, tree cover and grass and shrub, the groups with 10,000 water pixels or more")
    c.text(f"(recall {f(th[filt_v]['permanent water']['recall'], 3)} against {f(th[raw_v]['permanent water']['recall'], 3)})", "Yagi: the threshold rule's rivers and lakes, filtered")
    c.text(f"({f(th[filt_v]['flooded area recall'], 3)} against {f(th[raw_v]['flooded area recall'], 3)})", "Yagi: the threshold rule's flooded area, filtered")
    c.text(f"(at most {f(max(runs_(raw_v)), 2)}, against {f(th[raw_v]['all']['iou'], 2)} for the threshold)", "abstract: the Yagi scene as fetched")
    c.text(f"closed only part of the gap (at most {f(max(runs_(filt_v)), 2)})", "abstract: the Yagi scene filtered")
    up = {m: [yn[m][sd][filt_v]["all"]["iou"] > yn[m][sd][raw_v]["all"]["iou"] for sd in yn[m]] for m in nets_}
    c.true(not all(all(v) for v in up.values()), "H9 failed: filtering did not raise every network's IoU with every seed")
    c.true(sum(not x for x in up["scalematched_unet"]) == 2 and sum(not x for x in up["foundation_decur"]) == 2
           and sum(not x for x in up["foundation_softcon"]) == 1
           and all(all(up[m]) for m in nets_ if m not in ("scalematched_unet", "foundation_decur", "foundation_softcon")),
           "Yagi: lower after filtering with two seeds of the wide U-Net, two of DeCUR and one of SoftCon, and no other run")
    n_up = sum(sum(v) for v in up.values())
    c.text(f"raised the IoU in {n_up} of the {3 * len(nets_)} runs", "Yagi: runs whose IoU filtering raised")
    best_run = max(runs_(raw_v) + runs_(filt_v))
    c.text(f"came within {f(th[raw_v]['all']['iou'] - best_run, 2)} of the threshold rule", "Yagi: no run near the threshold rule")
    c.text(f"against at most {f(best_run, 3)} for any run", "Discussion: the best run on the Yagi scene")
    c.true(min(nets_, key=lambda m: ym(m, raw_v, "iou")) == "foundation_imagenet"
           and max(nets_, key=lambda m: ym(m, filt_v, "iou")) == "foundation_imagenet",
           "the ImageNet control the weakest network unfiltered and the strongest filtered")
    c.text(f"the weakest network on the scene as fetched ({f(ym('foundation_imagenet', raw_v, 'iou'), 3)}), was the strongest on "
           f"the filtered scene ({f(ym('foundation_imagenet', filt_v, 'iou'), 3)})", "Yagi: the ImageNet control unfiltered and filtered")
    c.text(f"lowered the threshold rule's own IoU to {f(th[filt_v]['all']['iou'], 3)}", "Yagi: the threshold rule filtered")
    c.true(th[filt_v]["flooded area recall"] < th[raw_v]["flooded area recall"], "the filtered threshold rule lost flooded area")
    tr_ = [yt(m, raw_v, "flood traces mapped as water") for m in nets_]
    c.text(f"the threshold rule mapped {pct(th[raw_v]['flood traces mapped as water'])} of those traces as water and the networks {pct(min(tr_))} to {pct(max(tr_))}, "
           f"against {pct(min(fa))} to {pct(max(fa))} of the dry pixels", "Yagi: flood traces mapped as water")
    cut = [1 - ym(m, filt_v, "false_alarm_rate") / ym(m, raw_v, "false_alarm_rate") for m in nets_
           if ym(m, filt_v, "false_alarm_rate") < ym(m, raw_v, "false_alarm_rate")]
    c.text(f"lowered the false alarm rate of {words[len(cut)]} of the {words[len(nets_)]} networks, by {pct(min(cut))} to {pct(max(cut))}",
           "Discussion: the fall of the false alarm rate after filtering")
    ratio = [yk["k1"][b]["7"] / tr7[b]["7"] for b in ("VV", "VH")]
    c.true(all(3.5 < r < 5 for r in ratio), "the scene's local CV about four times that of the training chips, in VV and in VH")

    # Section 2: the map of the flood events (events_map.json), by rough boxes of longitude and latitude
    ks, usf = ev["kuro_siwo"], ev["urbansarfloods"]
    box = lambda d, lon0, lon1, lat0, lat1: lon0 < d["centre_lon"] < lon1 and lat0 < d["centre_lat"] < lat1
    europe = lambda d: box(d, -12, 40, 34, 60)
    regions = {"the Americas": (-130, -60, 5, 60), "Africa": (-20, 52, -35, 20), "Asia": (53, 146, 5, 55),
               "Australia": (110, 155, -45, -10)}
    place = lambda d: [r for r, b in regions.items() if box(d, *b)]
    spread = lambda ds: all(len(place(d)) == 1 for d in ds) and {place(d)[0] for d in ds} == set(regions)
    held_out = [d for d in ks.values() if d["role"] == "held-out"]
    c.true(len(ks) == 20 and len(held_out) == 5, "20 Kuro Siwo events, five of them held out")
    dom = max((d for d in ks.values() if d["role"] == "training"), key=lambda d: d["chips"])
    c.true(dom is ks["1111013"] and box(dom, -91, -89, 38, 39) and all(k.startswith("2017-05") for k in dom["flood_dates"]),
           "the largest training event: near St Louis, May 2017")
    c.text(f"contributes {dom['chips']:,} of the {sum(d['chips'] for d in ks.values() if d['role'] == 'training'):,} training chips",
           "chips of the largest training event")
    c.true(sum(europe(d) for d in ks.values()) > len(ks) / 2, "most Kuro Siwo events lie in Europe")
    c.true(sum(europe(d) for d in held_out) == 4 and box(ks["1111006"], 43, 51, -26, -11),
           "four of the five held-out events lie in Europe, the fifth in Madagascar")
    others = [d for d in ks.values() if not europe(d)]
    c.true(spread(others), "the other Kuro Siwo events lie in the Americas, Africa, Asia and Australia")
    lat = [d["centre_lat"] for d in others if place(d) == ["the Americas"]]
    c.true(max(lat) > 30 and min(lat) < 20, "Kuro Siwo events in North and in Central America")
    train = [d for d in usf.values() if d["role"] != "test"]
    c.true(len(train) == 15 and len(usf) == 18, "UrbanSARFloods: 15 training events and three test events")
    c.true(spread(train) and all(d["centre_lat"] > 25 for d in train if place(d) == ["the Americas"]),
           "the UrbanSARFloods training events lie in North America, Africa, Asia and Australia")
    c.true(box(usf["20210727_Weihui"], 110, 118, 33, 38) and box(usf["20231201_Jubba"], 40, 45, -2, 3)
           and box(usf["20230609_NovaKakhovka"], 31, 36, 45, 48), "the test events lie in China, Somalia and Ukraine")
    c.true(box(ev["yagi"], 105, 107, 20, 22), "the Typhoon Yagi scene lies in northern Vietnam")

    # 4.4: the example of urban flooding (examples_urban.json)
    t, grid = urb["tile"], urb["grid"]
    most = max(urb["scenes"], key=lambda k: urb["scenes"][k]["urban_flood_pixels"])
    c.true(urb["scene"] == most == "20210727_Weihui" and t["ranking"][0] == [t["index"], t["urban_flood_pixels"]]
           and (t["width"], t["height"]) == (512, 512), "the example tile follows its rule")
    c.true(all(urb["scenes"][k]["urban_flood_pixels"] == u["support"][k]["urban flood"] for k in urb["scenes"]),
           "the example script counts the flooded urban pixels of each scene as the runs did")
    c.text(f"about {f(t['width'] * grid['pixel_m'][0] / 1000, 1)} by {f(t['height'] * grid['pixel_m'][1] / 1000, 1)} km",
           "size of the example tile")
    uf = lambda k: urb["maps"][k]["scores"]["urban flood"]["f1"]
    c.text(f"an F1 of {f(uf('control_scratch_post_intensity'), 2)} and {f(uf('foundation_fullft_post_intensity'), 2)} on the tile",
           "example tile, post-event intensity")
    c.text(f"with an F1 of {f(uf('control_scratch_all'), 2)} and {f(uf('foundation_fullft_all'), 2)}",
           "example tile, all eight images")

    # Section 2: the reference values of the held-out chips (examples_by_setting.json, which counts every held-out
    # pixel; label3_diagnostic.json counted them independently)
    rv = {int(k): v for k, v in exs["reference_values"].items()}
    te = lab["inventory"]["study split"]["test"]
    c.true(exs["held_out_chips"] == sum(e["chips"] for e in held["events"].values()) == 1088, "1,088 held-out chips")
    c.true(rv[3] == te["label 3"] and rv[1] == te["label 1"] and rv[2] == te["label 2"],
           "two independent counts of the held-out reference values agree")
    c.true(rv[1] + rv[2] == st["all"]["water_pixels"] and rv[0] + rv[1] + rv[2] == st["all"]["pixels"],
           "the water and valid pixels scored are the reference's values 1 and 2, and 0 to 2, invalid pixels left out")
    c.text(f"{f(sum(rv.values()) / 1e6, 1)} million pixels, of which {rv[3]:,} ({pct(rv[3] / sum(rv.values()), 1)}) are invalid",
           "held-out pixels and invalid pixels")
    c.text(f"of the {f(st['all']['pixels'] / 1e6, 1)} million valid pixels, {st['all']['water_pixels']:,} are water", "held-out valid and water pixels")

    # 4.2 and Figure 4: one chip per setting, networks of seed 0 (examples_by_setting.json)
    ch = exs["chips"]
    c.true(exs["seed"] == 0 and list(ch) == ["built-up", "steep", "cropland", "grass and shrub"], "Figure 4: four settings, seed 0")
    c.true(all(r["ranking"][0] == [r["k"], r["setting_water_pixels"]] and r["water_share"] <= exs["max_water_share"]
               and r["invalid_pixels"] == 0 for r in ch.values()) and len({r["k"] for r in ch.values()}) == 4,
           "Figure 4: each chip follows the rule, four different chips")
    adj = {"275": "Croatian", "277": "Turkish", "555": "Spanish", "502": "Irish", "1111006": "Malagasy"}
    country = {"275": "Croatia", "277": "Turkey", "555": "Spain", "502": "Ireland", "1111006": "Madagascar"}
    c.text(f"In the built-up chip, from the {adj[ch['built-up']['event']]} event", "Figure 4: event of the built-up chip")
    c.text(f"In the steep-terrain chip, from the {adj[ch['steep']['event']]} event", "Figure 4: event of the steep chip")
    c.text(f"The cropland chip, from {country[ch['cropland']['event']]}, and the grass and shrub chip, from "
           f"{country[ch['grass and shrub']['event']]}", "Figure 4: events of the cropland and grass and shrub chips")
    mp = lambda k, m, w="in_setting": ch[k]["maps"][m][w]
    b = mp("built-up", "baseline_unet")
    c.text(f"(IoU {f(b['iou'], 3)}), the MoCo network almost none of it ({f(mp('built-up', 'foundation_fullft')['iou'], 3)})"
           f" and the priors control none ({f(mp('built-up', 'control_scratch')['iou'], 3)})", "Figure 4: built-up chip, IoU in the setting")
    c.true(round(b["recall"], 1) == 0.5 and mp("built-up", "control_scratch")["tp"] == 0, "Figure 4: the baseline found about half of the built-up water, the control none")
    c.text("over the whole chip they scored " + ", ".join(f(mp("built-up", m, "chip")["iou"], 3) for m in ("baseline_unet", "foundation_fullft"))
           + f" and {f(mp('built-up', 'control_scratch', 'chip')['iou'], 3)}", "Figure 4: built-up chip, IoU over the chip")
    three = ("baseline_unet", "control_scratch", "foundation_fullft")
    sw = ch["steep"]["setting_water_pixels"]
    c.text(f"most of the {sw:,} steep water pixels", "Figure 4: steep water pixels of the chip")
    c.true(all(mp("steep", m)["fn"] > sw / 2 for m in three), "Figure 4: every network missed most of the steep water pixels")
    c.text(f"scored {span([mp('steep', m)['iou'] for m in three], 3)} on the steep pixels", "Figure 4: steep chip, IoU in the setting")
    c.text(f"(IoU {span([mp('cropland', m)['iou'] for m in three], 3)} and {span([mp('grass and shrub', m)['iou'] for m in three], 3)})",
           "Figure 4: cropland and grass and shrub chips, IoU in the setting")

    print(f"{c.n} checks, {len(c.bad)} failed")
    for b in c.bad:
        print("  " + b)
    raise SystemExit(1 if c.bad else 0)


if __name__ == "__main__":
    main()
