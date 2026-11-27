"""Check that the numbers the draft prints agree with the results files.

    python3 scripts/check_numbers.py --results results --draft draft.md     # on the PBS cluster or the Slurm cluster; standard library only

Every expected value is derived here from the results files (summary_clean.json,
heldout_events.json, nv_yagi_landcover_cb_flood_events.json, events_map.json,
examples_urban.json, examples_by_setting.json, xai_examples_shares_cb_flood_events_s0.json,
label3_diagnostic.json) and rounded as the draft rounds it. Table cells are compared exactly, in the row and column where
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

NET = {"U-Net (baseline)": "baseline_unet", "Wide U-Net (size control)": "scalematched_unet",
       "ResNet-50 U-Net, random weights (priors control)": "control_scratch",
       "ResNet-50 U-Net, MoCo": "foundation_fullft", "ResNet-50 U-Net, MoCo with LoRA": "foundation_lora",
       "ResNet-50 U-Net, SoftCon": "foundation_softcon", "ResNet-50 U-Net, DeCUR": "foundation_decur"}
COL = {"Baseline": "baseline_unet", "Size control": "scalematched_unet", "Priors control": "control_scratch",
       "MoCo": "foundation_fullft", "MoCo with LoRA": "foundation_lora", "SoftCon": "foundation_softcon",
       "DeCUR": "foundation_decur"}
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

    # Table 3 and 4.1: the held-out events (networks.cb_flood_events, effects.cb_flood_events)
    nets, eff = s["networks"]["cb_flood_events"], s["effects"]["cb_flood_events"]
    for label, m in NET.items():
        p = nets[m]["params_trainable"] / 1e6
        c.cell(3, T[3], label, "Trainable parameters", f(p, 0 if p >= 100 else 1), f"networks.cb_flood_events.{m}")
        for k, col in (("iou", "IoU"), ("f1", "F1"), ("precision", "Precision"), ("recall", "Recall")):
            c.cell(3, T[3], label, col, pm(nets[m][k], 4), f"networks.cb_flood_events.{m}.{k}")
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
    c.text(f"the best pretrained network led the baseline by {f(max(e['mean'] for e in vb.values()), 3)}",
           "abstract: the best pretrained network over the baseline")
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
    mo, pc = nets["foundation_fullft"], nets["control_scratch"]
    c.true(all(a > b for k in ("precision", "recall") for a, b in zip(mo[k]["values"], pc[k]["values"])),
           "MoCo: higher precision and higher recall than its priors control with every seed")
    P, R = mo["precision"]["values"], mo["recall"]["values"]
    hi, lo = P.index(max(P)), P.index(min(P))
    c.text(f"one reached a precision of {f(P[hi], 3)} with a recall of {f(R[hi], 3)}, another a precision of {f(P[lo], 3)}"
           f" with a recall of {f(R[lo], 3)}", "MoCo: the seeds of highest and lowest precision")
    c.true(R[hi] < R[lo] and min(mo["precision"]["sd"], mo["recall"]["sd"]) > mo["iou"]["sd"],
           "MoCo: seeds trade precision against recall, which vary more between seeds than IoU")
    iou = {m: nets[m]["iou"]["mean"] for m in NET.values()}
    c.true(min(iou, key=iou.get) == "control_scratch", "the priors control the weakest of the seven networks")

    # Figure 3: IoU against size on the three test sets (networks.*)
    p_lora = nets["foundation_lora"]["params_total"] / 1e6
    c.text(f"({f(nets['control_scratch']['params_trainable'] / 1e6, 1)} million parameters; {f(p_lora, 1)} million with LoRA)",
           "Figure 3 caption: sizes of the ResNet-50 U-Nets")
    c.text(f"{round(nets['scalematched_unet']['params_trainable'] / nets['baseline_unet']['params_trainable'])} times larger than the baseline",
           "Figure 3: the size control against the baseline")
    for task in ("cb_flood_events", "cb_flood_id", "cb_dfc"):
        nt = s["networks"][task]
        mean = lambda m: nt[m]["iou"]["mean"]
        c.true(mean("scalematched_unet") < mean("baseline_unet"), f"Figure 3, {task}: the dashed line slopes downwards")
        c.true(all(mean(m) > mean("control_scratch") for m in nt if m.startswith("foundation_")),
               f"Figure 3, {task}: every pretrained network above the priors control")
    for task in ("cb_flood_events", "cb_flood_id"):
        nt = s["networks"][task]
        c.true(nt["control_scratch"]["iou"]["mean"] < min(nt[m]["iou"]["mean"] for m in ("baseline_unet", "scalematched_unet")),
               f"Figure 3, {task}: the priors control below both U-Nets")
    c.text(f"(IoU {f(iou['control_scratch'], 3)})", "priors control IoU")
    c.text(f"({f(iou['baseline_unet'], 3)})", "baseline IoU")
    c.text(span(iou.values(), 3), "range of the seven networks' IoU on the held-out events")

    # Table 4 and 4.2: the settings (strata)
    st = s["strata"]
    for label, k in SETTING.items():
        c.cell(4, T[4], label, "Pixels (millions)", f(st[k]["pixels"] / 1e6, 1), f"strata.{k}.pixels")
        c.cell(4, T[4], label, "Water pixels", f"{st[k]['water_pixels']:,}", f"strata.{k}.water_pixels")
        for col, m in COL.items():
            c.cell(4, T[4], label, col, f(st[k]["iou"][m]["mean"], 3), f"strata.{k}.iou.{m}")
    c.true(all(r["meets_support"] for r in st.values()), "every setting meets the support threshold")
    c.true(min(r["water_pixels"] for r in st.values()) == st["built-up"]["water_pixels"], "built-up has the fewest water pixels")
    rng = lambda ks: span([st[k]["iou"][m]["mean"] for k in ks for m in COL.values()], 3)
    for ks in (["built-up"], ["steep (slope >= 10 deg)"], ["bare", "herbaceous wetland", "permanent water"],
               ["cropland"], ["grass and shrub"], ["tree cover"]):
        c.text(rng(ks), f"IoU range in {ks}")
    for k in ("built-up", "steep (slope >= 10 deg)"):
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

    # Table 5 and 4.3: DFC2020 and the in-distribution split
    dfc, idn = s["networks"]["cb_dfc"], s["networks"]["cb_flood_id"]
    for label, m in list(NET.items())[:5]:
        c.cell(5, T[5], label, "DFC2020", pm(dfc[m]["iou"], 4) if m in dfc else "–", f"networks.cb_dfc.{m}")
        c.cell(5, T[5], label, "Kuro Siwo, in-distribution split", pm(idn[m]["iou"], 4), f"networks.cb_flood_id.{m}")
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
    c.text(f"Size lowered the IoU with every seed, by {pm(sz, 3, absolute=True)}", "in-distribution size, every seed")
    c.text(span([idn[m]["iou"]["mean"] for m in idn], 3), "in-distribution IoU range")
    c.true(all(idn[m]["iou"]["mean"] > nets[m]["iou"]["mean"] for m in idn),
           "every network scored higher on the in-distribution split than on the held-out events")
    c.text(f"than on the held-out events ({span(iou.values(), 3)})", "held-out IoU range beside the in-distribution one")

    # Table 6 and 4.4: UrbanSARFloods, two bands
    u = s["urbansarfloods"]["urbansarfloods"]
    hc = lambda x, cl: s["urbansarfloods"]["harness check"]["scores"][x][cl]["f1"]     # the float16 code check, one run
    c.true(u["support identical in every run"], "UrbanSARFloods support identical in every run")
    c.true(len(u["runs"]) == 15, "15 two-band runs")
    scene = None
    for row in T[6][1:]:
        scene = row[0] or scene
        sc, cls = SCENE[scene], {"Open": "open flood", "Urban": "urban flood"}[row[1]]
        rows = [T[6][0], [scene] + row[1:]]               # the scene cell is empty on its second row
        c.cell(6, rows, scene, "Flooded pixels", f"{u['support'][sc][cls]:,}", f"support.{sc}.{cls}")
        for col, m in list(COL.items())[:5]:
            c.cell(6, rows, scene, col, f(u["networks"][m][sc][cls]["f1"]["mean"], 3), f"{m}.{sc}.{cls}.f1 ({row[1]})")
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
    # the code check (float16, one run): per event in 4.4's first paragraph, pooled beside its bfloat16 repeat
    for cl in ("open flood", "urban flood"):
        c.text(f(pooled("baseline_unet", cl)["mean"], 3), f"baseline two-band pooled {cl}")
        for x in ("20210727_Weihui", "Jubba, both scenes", "20230609_NovaKakhovka"):
            c.text(f(hc(x, cl), 3), f"code check, {x} {cl}")

    # Table 7 and 4.4: all eight images (H4)
    ua = s["urbansarfloods"]["urbansarfloods_all"]
    c.true(len(ua["runs"]) == 15 and ua["support identical in every run"], "15 eight-band runs sharing one support")
    scene = None
    for row in T[7][1:]:
        scene = row[0] or scene
        sc, cls = SCENE[scene], {"Open": "open flood", "Urban": "urban flood"}[row[1]]
        rows = [T[7][0], [scene] + row[1:]]
        c.cell(7, rows, scene, "Flooded pixels", f"{ua['support'][sc][cls]:,}", f"eight bands support.{sc}.{cls}")
        for col, m in list(COL.items())[:5]:
            c.cell(7, rows, scene, col, f(ua["networks"][m][sc][cls]["f1"]["mean"], 3), f"eight bands {m}.{sc}.{cls}.f1 ({row[1]})")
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
    c.text(f"{d_open:,} fewer pixels of open flood ({f(100 * d_open / u['support']['pooled']['open flood'], 2)}%)",
           "open-flood pixels left out with eight images")
    c.true(ua["support"]["pooled"]["urban flood"] == u["support"]["pooled"]["urban flood"], "the same urban pixels with either input")
    r0 = next(r for r in ua["runs"] if r["model"] == "baseline_unet" and r["seed"] == 0)
    c.text(f"{f(r0['scores']['pooled']['open flood']['f1'], 3)} for open and {f(r0['scores']['pooled']['urban flood']['f1'], 3)}"
           f" for urban floods, close to the code check's {f(hc('pooled', 'open flood'), 3)} and {f(hc('pooled', 'urban flood'), 3)}",
           "bfloat16 repeat of the code check")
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
    c.text(span([u["networks"][m]["20210727_Weihui"]["open flood"]["f1"]["mean"] for m in five], 2), "Weihui open F1 range")
    c.text(span([u["networks"][m]["20230609_NovaKakhovka"]["open flood"]["f1"]["mean"] for m in five], 2), "Nova Kakhovka open F1 range (2 d.)")
    c.text(span([u["networks"][m]["20230609_NovaKakhovka"]["open flood"]["f1"]["mean"] for m in five], 3), "Nova Kakhovka open F1 range (3 d.)")
    for m in ("foundation_fullft", "baseline_unet", "foundation_lora"):
        for cl in ("open flood", "urban flood"):
            c.text(f(pooled(m, cl)["mean"], 3), f"pooled {cl} F1 of {m}")

    # 4.5 and 4.6: saliency and the Typhoon Yagi scene, three seeds (seed 0 in the Yagi figure and its paragraph)
    x = s["saliency, every seed"]
    c.true(x["seeds"] == [0, 1, 2], "saliency for seeds 0 to 2")
    nchips = {v for ch in x["chips"].values() for v in ch.values()}
    c.true(len(nchips) == 1, "saliency on the same chips for both networks with every seed")
    c.text(f"The {min(nchips):,} held-out chips with at least 50 water pixels", "saliency chips")
    c.text(f"over all {min(nchips):,} chips", "saliency chips (Figure 9 caption)")
    c.text(pct(x["water share of the chips"]["mean"]), "saliency: water share of the chips")
    ew = {m: f"{f(100 * e['mean'], 1)} ± {f(100 * e['sd'], 1)}%" for m, e in x["energy in water"].items()}
    for m, v in ew.items():
        c.text(v, f"saliency share, {m}")
    c.text(f"from {ew['control_scratch']} to {ew['foundation_fullft']}", "saliency, Discussion")
    p = x["pretraining (foundation_fullft minus control_scratch)"]
    c.text(f"{f(100 * p['mean'], 1)} ± {f(100 * p['sd'], 1)} percentage points", "saliency: pretraining")
    c.true(all(v > 0 for v in p["values"]), "saliency: pretraining raises the share with every seed")
    # Figure 9: the six example chips of seed 0 (xai_examples_shares_cb_flood_events_s0.json), in the order they are read
    xe = xex["share of saliency inside the reference water"]
    ws, inv = xex["water share of each chip"], xex["invalid pixels of each chip"]
    c.true(xex["chips"] == 6 == len(ws) == len(xe["foundation_fullft"]) == len(xe["control_scratch"]), "Figure 9: six chips")
    order = sorted(range(6), key=lambda i: ws[i])
    little, wet, river = sorted(order[:4]), order[5], order[4]
    c.true(little == [0, 1, 2, 3] and wet == 4 and river == 5, "Figure 9: the first four chips hold the least water, the fifth the most")
    sh = lambda m, ix: [xe[m][i] for i in ix]
    w4 = [ws[i] for i in little]
    c.text(f"({pct(min(w4))} to {pct(max(w4))} of their pixels)", "Figure 9: water share of the four chips")
    c.text(f"placed {pct(min(sh('foundation_fullft', little)))} to {pct(max(sh('foundation_fullft', little)))} of its saliency inside the water"
           f" and the control {pct(min(sh('control_scratch', little)))} to {pct(max(sh('control_scratch', little)))}",
           "Figure 9: saliency shares in the four chips")
    c.true(all(a > b for a, b in zip(sh("foundation_fullft", little), sh("control_scratch", little))),
           "Figure 9: MoCo above its control in each of the four chips")
    c.text(f"which is {pct(ws[wet])} water", "Figure 9: water share of the fifth chip")
    c.text(f"({pct(xe['foundation_fullft'][wet])} and {pct(xe['control_scratch'][wet])})", "Figure 9: saliency shares in the fifth chip")
    c.text(f"placed {pct(xe['foundation_fullft'][river])} and the control {pct(xe['control_scratch'][river])}, against a water share of"
           f" {pct(ws[river])}", "Figure 9: the sixth chip")
    c.true([i for i in range(6) if inv[i]] == [wet], "Figure 9: only the fifth chip holds invalid pixels")
    c.text(f"({inv[wet]:,} pixels)", "Figure 9: invalid pixels of the fifth chip")
    ys = s["yagi, every seed"]
    c.true(ys["seeds"] == [0, 1, 2] and ys["land cover seeds"] == [0, 1, 2], "Yagi for seeds 0 to 2")
    wf = ys["water fraction"]
    c.text(f"mapped {pct(wf['foundation_fullft']['values'][1])} and {pct(wf['foundation_fullft']['values'][2])}", "Yagi MoCo seeds 1 and 2")
    c.text(f"controls {pct(wf['control_scratch']['values'][1])} and {pct(wf['control_scratch']['values'][2])}", "Yagi controls seeds 1 and 2")
    for m in ("foundation_fullft", "control_scratch"):
        c.text(f"{f(100 * wf[m]['mean'], 0)} ± {f(100 * wf[m]['sd'], 0)}%", f"Yagi water share over seeds, {m}")
    allw = wf["foundation_fullft"]["values"] + wf["control_scratch"]["values"]
    c.text(f"({pct(min(allw))} to {pct(max(allw))})", "Yagi range over the six networks")
    more = [a > b for a, b in zip(wf["foundation_fullft"]["values"], wf["control_scratch"]["values"])]
    c.true(more.count(True) == 2, "Yagi: MoCo above its control with two seeds")
    n = s["nv_yagi_cb_flood_events.json"]
    for m in ("foundation_fullft", "control_scratch"):
        c.text(pct(n["water_fraction"][m]), f"Yagi water share, {m}")
        c.text(str(n["tile_counts"][m]["over_90pct_water"]), f"Yagi tiles over 90%, {m}")
        c.text(str(n["tile_counts"][m]["under_10pct_water"]), f"Yagi tiles under 10%, {m}")
    c.text(f"{n['tile_counts']['foundation_fullft']['tiles']} whole tiles", "Yagi tiles")
    c.text(f"{f(n['pixels_scored'] / 1e6, 1)} million pixels", "Yagi pixels scored")
    g = yagi["groups"]
    for k in ("built-up", "tree cover", "cropland", "permanent water"):
        c.text(pct(g[k]["share_of_scene"]), f"Yagi share of {k}")
    c.text(pct(g["herbaceous wetland"]["share_of_scene"], 2), "Yagi herbaceous wetland share")
    rest = [k for k in g if k not in ("permanent water", "herbaceous wetland")]
    for m, d in (("foundation_fullft", 1), ("control_scratch", 0)):
        w = {k: g[k]["mapped_as_water"][m] for k in rest}
        c.text(pct(min(w.values())), f"Yagi lowest share mapped as water, {m} ({min(w, key=w.get)})")
        c.text(pct(max(w.values())), f"Yagi highest share mapped as water, {m} ({max(w, key=w.get)})")
        c.text(pct(g["permanent water"]["mapped_as_water"][m], d), f"Yagi permanent water mapped as water, {m}")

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
