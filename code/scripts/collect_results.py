"""Gather the clean runs' result files into one summary for the paper.

    python scripts/collect_results.py --config configs/config.yaml     # on the PBS cluster, after the runs

Reads results/<model>_<data>_s<seed>.json (src/train.py), the strata files
results/<model>_cb_flood_events_s<seed>_strata.json (scripts/eval_stratified.py),
xai_saliency_cb_flood_events_s0.json and nv_yagi_cb_flood_events.json, and
writes results/summary_clean.json:

  runs        every run: parameters, epochs, validation and test scores, device
  networks    per task and network: test IoU, F1, precision and recall, mean
              and SD over seeds
  effects     per task: pretraining (each pretrained network minus the random-
              init control) and size (size control minus baseline), per seed,
              then mean and SD; SD is the sample SD (n - 1) over the seeds;
              also, without a hypothesis, each pretrained network minus the
              baseline U-Net ("versus baseline")
  strata      per setting: each network's IoU, the two effects, the setting's
              pixel and water-pixel support, and whether it meets the
              registered threshold of 10,000 water pixels
  hypotheses  the registered statements about the settings, evaluated
  urbansarfloods  Study 1, per input (two bands, all eight): F1 and IoU of open
              and urban floods per test scene and pooled, per run and per
              network, the effects, H1 to H3, H4, and the float16 harness
              check (usf_summary)
  saliency, every seed; yagi, every seed
              the saliency analysis and the Typhoon Yagi check over the seeds
              run (seeds 1 and 2 added on 2026-10-14)

Added on 2026-12-15 (PREREGISTRATION.md, amendment of that day), before any of
its runs had finished: the ImageNet control (foundation_imagenet) among the
pretrained networks; per task, the MoCo network minus the ImageNet one and H8;
per setting, the two classical rules (results/<rule>_cb_flood_events_strata.json)
and H7; and yagi_emsr754, the Typhoon Yagi scene against EMSR754
(results/yagi_emsr754_eval.json) per network and version, with H9.

Nothing is rounded here; the paper rounds when it quotes.
"""
import argparse
import glob
import json
import os
import statistics as st

PRETRAINED = ("foundation_fullft", "foundation_lora", "foundation_softcon", "foundation_decur", "foundation_imagenet")
RULES = ("threshold", "change")                  # the classical rules (2026-12-15)
SUPPORT = 10_000                                  # water pixels; registered threshold
FLOODS = {"open flood": 1, "urban flood": 2}      # UrbanSARFloods class indices


def cm_scores(cm, k):
    """F1, IoU, precision and recall of class k from a confusion matrix (rows truth,
    columns prediction), and the share of its errors (false positives and false
    negatives) that lie between it and class 0, no flood, rather than another class."""
    tp = cm[k][k]
    fn = sum(cm[k]) - tp
    fp = sum(row[k] for row in cm) - tp
    return {"f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "errors_with_no_flood": (cm[0][k] + cm[k][0]) / (fp + fn) if k and fp + fn else None,
            "tp": tp, "fp": fp, "fn": fn, "support": tp + fn}


def usf_runs(rdir, data):
    """{(model, seed): run} from rdir/<model>_<data>_s<seed>.json and its _test.json:
    per run, the scores of open and urban floods in each test scene, in Jubba's two
    scenes together and pooled over the four scenes."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(rdir, f"*_{data}_s[0-9]_test.json"))):
        t = json.load(open(path))
        if t.get("data") != data:
            continue
        r = json.load(open(path[: -len("_test.json")] + ".json"))
        scenes = {e: v["confusion"] for e, v in t["events"].items()}
        for e, v in t["events"].items():              # the stored scores must be the confusion's
            for c, k in FLOODS.items():
                a, b = cm_scores(v["confusion"], k)["f1"], v["scores"][c]["f1"]
                if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9):
                    raise SystemExit(f"{path}: {e} {c} F1 {b} differs from its confusion's {a}")
        jub = [cm for e, cm in scenes.items() if "Jubba" in e]
        if jub:
            scenes["Jubba, both scenes"] = [[sum(cm[i][j] for cm in jub) for j in range(3)] for i in range(3)]
        scenes["pooled"] = t["pooled"]["confusion"]
        runs[(t["model"], t["seed"])] = {
            "model": t["model"], "seed": t["seed"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
            "val_flood_miou": r["best_val"], "train_seconds": r["train_seconds"], "device": r.get("device"),
            "scores": {e: {c: cm_scores(cm, k) for c, k in FLOODS.items()} for e, cm in scenes.items()}}
    return runs


H4 = "H4 eight bands: urban-flood F1 higher than with two, and the priors gain keeps H1's direction"
USF_NETWORKS = ("baseline_unet", "scalematched_unet", "control_scratch", "foundation_fullft", "foundation_lora")


def h4(two, eight, seeds):
    """H4 of PREREGISTRATION.md (exploratory), as its amendment of 2026-10-14 fixes it
    before any eight-band run had started:
      (a) every network's pooled urban-flood F1, mean over seeds, is higher with all
          eight bands than with the two bands of post-event intensity (whether every
          seed agrees is reported beside);
      (b) with eight bands, the priors gain keeps the direction H1 states: per seed,
          the urban gain minus the open gain (foundation_fullft minus control_scratch,
          pooled F1) has a positive mean (whether the mean also exceeds its SD, as H1
          asks, is reported beside).
    A part whose runs are incomplete is undecided (None)."""
    f1 = lambda d, m, s, c: next((r["scores"]["pooled"][c]["f1"] for r in d["runs"]
                                  if r["model"] == m and r["seed"] == s), None)
    rows = {}
    for m in USF_NETWORKS:
        a, b = [f1(eight, m, s, "urban flood") for s in seeds], [f1(two, m, s, "urban flood") for s in seeds]
        complete = None not in a and None not in b
        ea, eb = mean_sd(a), mean_sd(b)
        rows[m] = {"eight bands": ea, "two bands": eb, "complete": complete,
                   "eight minus two, per seed": mean_sd([x - y for x, y in zip(a, b) if None not in (x, y)]),
                   "higher with eight bands": complete and ea["mean"] > eb["mean"],
                   "higher with every seed": complete and all(x > y for x, y in zip(a, b))}
    complete = all(r["complete"] for r in rows.values())
    diff = []
    for s in seeds:
        v = [f1(eight, m, s, c) for m in ("foundation_fullft", "control_scratch") for c in FLOODS]
        if None not in v:                                  # MoCo open, MoCo urban, control open, control urban
            diff.append((v[1] - v[3]) - (v[0] - v[2]))
    d = mean_sd(diff)
    full = d["n"] == len(seeds)
    a_holds = all(r["higher with eight bands"] for r in rows.values()) if complete else None
    b_holds = d["mean"] > 0 if full else None
    return {"(a) every network's pooled urban-flood F1 higher with eight bands": {
                "networks": rows, "holds": a_holds,
                "holds for every seed": all(r["higher with every seed"] for r in rows.values()) if complete else None},
            "(b) with eight bands, pretraining gain larger for urban than for open floods": {
                "urban minus open gain": d, "holds (mean above 0)": b_holds,
                "mean exceeds its SD, as H1 asks": (d["n"] > 1 and d["mean"] > d["sd"]) if full else None},
            "holds": (a_holds and b_holds) if None not in (a_holds, b_holds) else None}


def usf_summary(rdir, seeds):
    """UrbanSARFloods (Study 1), from results/<model>_<data>_s<seed>.json and its
    _test.json: per run, F1 and IoU of open and urban floods in each test scene, in
    Jubba's two scenes together and pooled over the four scenes; per network, mean
    and SD over seeds; the effects; and, for the primary two-band input, the
    registered hypotheses of PREREGISTRATION.md:
      H1  the pretraining gain (foundation_fullft minus control_scratch) in pooled F1
          is larger for urban than for open floods: per seed, urban gain minus open
          gain, whose mean must exceed its SD
      H2  scalematched_unet does not exceed baseline_unet in pooled urban-flood F1
          by more than its SD
      H3  every network scores a lower F1 on urban than on open floods in every
          test scene (each network's mean over seeds; whether every seed does too is
          reported beside it)
    Written on 2026-10-13, before any two-band run had finished. Added on
    2026-10-14, after H1 to H3 had been read, as description only (they test
    nothing): precision and recall beside F1 and IoU, the share of each flood
    class's errors that lie between it and no flood, each scene's pixel support
    (which every run should share), and the effects within each scene. Added later
    on 2026-10-14, before any eight-band run had started (PREREGISTRATION.md,
    amendment of that day): H4 for the eight-band input (h4), and the harness check,
    the float16 eight-band baseline of 2026-10-12, read from results/float16/ (its
    bfloat16 repeat writes the same names) and reported apart as "harness check"."""
    out = {}
    for data in ("urbansarfloods", "urbansarfloods_all"):
        runs = usf_runs(rdir, data)
        if not runs:
            continue

        def f1(m, s, scene="pooled", c="urban flood"):
            r = runs.get((m, s))
            return r["scores"][scene][c]["f1"] if r and scene in r["scores"] else None

        models = sorted({m for m, _ in runs})
        scene_names = list(next(iter(runs.values()))["scores"])
        score = lambda m, s, sc, c, k: (runs.get((m, s)) or {}).get("scores", {}).get(sc, {}).get(c, {}).get(k)
        networks = {m: {sc: {c: {k: mean_sd([score(m, s, sc, c, k) for s in seeds])
                                 for k in ("f1", "iou", "precision", "recall", "errors_with_no_flood")}
                             for c in FLOODS} for sc in scene_names} for m in models}
        first = next(iter(runs.values()))                  # the reference labels should be the same for every run
        support = {sc: {c: first["scores"][sc][c]["support"] for c in FLOODS} for sc in scene_names}
        same = all({c: r["scores"][sc][c]["support"] for c in FLOODS} == support[sc]
                   for r in runs.values() for sc in scene_names)

        def per_seed(a, b, c, scene="pooled"):
            return [f1(a, s, scene, c) - f1(b, s, scene, c) for s in seeds
                    if f1(a, s, scene, c) is not None and f1(b, s, scene, c) is not None]

        def effects_in(scene):
            eff = {}
            for m in ("foundation_fullft", "foundation_lora"):
                for c in FLOODS:
                    if per_seed(m, "control_scratch", c, scene):
                        eff[f"pretraining ({m}), {c}"] = mean_sd(per_seed(m, "control_scratch", c, scene))
            for c in FLOODS:
                if per_seed("scalematched_unet", "baseline_unet", c, scene):
                    eff[f"size, {c}"] = mean_sd(per_seed("scalematched_unet", "baseline_unet", c, scene))
            return eff

        out[data] = {"runs": [runs[k] for k in sorted(runs)], "networks": networks,
                     "support": support, "support identical in every run": same,
                     "effects": effects_in("pooled"),
                     "effects by scene": {sc: effects_in(sc) for sc in scene_names}}

        if data != "urbansarfloods":                       # the hypotheses are about the two-band input
            continue
        hyp = {}
        diff = []                                          # per seed: urban gain minus open gain
        for s in seeds:
            v = [f1(m, s, "pooled", c) for m in ("foundation_fullft", "control_scratch") for c in FLOODS]
            if None not in v:                              # MoCo open, MoCo urban, control open, control urban
                diff.append((v[1] - v[3]) - (v[0] - v[2]))
        if diff:
            d = mean_sd(diff)
            hyp["H1 pretraining gain in pooled F1 larger for urban than for open floods"] = {
                "urban minus open gain": d,
                "holds": d["n"] > 1 and d["mean"] > d["sd"]}
        su = per_seed("scalematched_unet", "baseline_unet", "urban flood")
        if su:
            e = mean_sd(su)
            hyp["H2 size control not above baseline in pooled urban-flood F1 beyond its SD"] = {
                "size, urban flood": e, "holds": e["n"] < 2 or not e["mean"] > e["sd"]}
        tests = [sc for sc in scene_names if sc not in ("pooled", "Jubba, both scenes")]
        rows = {m: {sc: {"open": networks[m][sc]["open flood"]["f1"]["mean"],
                         "urban": networks[m][sc]["urban flood"]["f1"]["mean"]} for sc in tests} for m in models}
        lower = lambda u, o: u is not None and o is not None and u < o      # undefined F1 counts as not lower
        hyp["H3 every network lower F1 on urban than on open floods in every test scene"] = {
            "mean F1 over seeds": rows,
            "holds": all(lower(v["urban"], v["open"]) for m in rows for v in rows[m].values()),
            "holds for every seed": all(lower(f1(m, s, sc, "urban flood"), f1(m, s, sc, "open flood"))
                                        for (m, s) in runs for sc in tests)}
        out[data]["hypotheses"] = hyp
    if "urbansarfloods" in out and "urbansarfloods_all" in out:
        out["urbansarfloods_all"]["hypotheses"] = {H4: h4(out["urbansarfloods"], out["urbansarfloods_all"], seeds)}
    harness = usf_runs(os.path.join(rdir, "float16"), "urbansarfloods_all").get(("baseline_unet", 0))
    if harness:
        out["harness check"] = harness
    return out


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": st.mean(xs), "sd": st.stdev(xs) if len(xs) > 1 else None, "n": len(xs), "values": xs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(args.config))
    rdir, seeds = cfg["paths"]["results"], cfg["seeds"]

    runs = {}
    for path in sorted(glob.glob(os.path.join(rdir, "*_cb_*_s[0-9].json"))):
        r = json.load(open(path))
        if "model" not in r:                      # xai_saliency_<data>_s<seed>.json matches the pattern too
            continue
        key = (r["data"], r["model"], r["seed"])
        t = r.get("test_scores") or {}
        runs[key] = {"data": r["data"], "model": r["model"], "seed": r["seed"],
                     "params_trainable": r["params_trainable"], "params_total": r["params_total"],
                     "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                     "val_iou": r["best_val"], "test": t, "device": r.get("device"),
                     "train_seconds": r["train_seconds"]}

    def test_iou(data, model, seed, metric="iou"):
        r = runs.get((data, model, seed))
        return (r["test"] or {}).get(metric) if r else None

    networks, effects = {}, {}
    for data in sorted({k[0] for k in runs}):
        models = sorted({k[1] for k in runs if k[0] == data})
        networks[data] = {m: {"iou": mean_sd([test_iou(data, m, s) for s in seeds]),
                              "f1": mean_sd([test_iou(data, m, s, "f1") for s in seeds]),
                              "precision": mean_sd([test_iou(data, m, s, "precision") for s in seeds]),
                              "recall": mean_sd([test_iou(data, m, s, "recall") for s in seeds]),
                              "params_trainable": next(runs[k]["params_trainable"] for k in runs if k[:2] == (data, m)),
                              "params_total": next(runs[k]["params_total"] for k in runs if k[:2] == (data, m))}
                          for m in models}
        eff = {}
        for m in PRETRAINED:
            per = [test_iou(data, m, s) - test_iou(data, "control_scratch", s)
                   for s in seeds if test_iou(data, m, s) is not None and test_iou(data, "control_scratch", s) is not None]
            if per:
                eff[f"pretraining ({m})"] = mean_sd(per)
        per = [test_iou(data, "scalematched_unet", s) - test_iou(data, "baseline_unet", s)
               for s in seeds if test_iou(data, "scalematched_unet", s) is not None
               and test_iou(data, "baseline_unet", s) is not None]
        if per:
            eff["size (scalematched_unet - baseline_unet)"] = mean_sd(per)
        for m in PRETRAINED:
            per = [test_iou(data, m, s) - test_iou(data, "baseline_unet", s)
                   for s in seeds if test_iou(data, m, s) is not None and test_iou(data, "baseline_unet", s) is not None]
            if per:
                eff[f"versus baseline ({m})"] = mean_sd(per)
        for m in PRETRAINED[:-1]:                 # each Sentinel-1 encoder against the ImageNet start (2026-12-15)
            per = [test_iou(data, m, s) - test_iou(data, "foundation_imagenet", s)
                   for s in seeds if test_iou(data, m, s) is not None
                   and test_iou(data, "foundation_imagenet", s) is not None]
            if per:
                eff[f"versus ImageNet ({m})"] = mean_sd(per)
        effects[data] = eff

    # H8 (2026-12-15): MoCo against the ImageNet start on the held-out events, paired by seed
    h8 = (effects.get("cb_flood_events") or {}).get("versus ImageNet (foundation_fullft)")
    h8_out = None
    if h8 and h8["n"] == len(seeds):
        v = h8["values"]
        h8_out = {"MoCo minus ImageNet": h8,
                  "outcome": ("Sentinel-1 pretraining adds to the ImageNet start" if all(x > 0 for x in v) else
                              "the ImageNet start is as good" if all(x <= 0 for x in v) else "undecided"),
                  "every MoCo run above every ImageNet run": (
                      min(test_iou("cb_flood_events", "foundation_fullft", s) for s in seeds)
                      > max(test_iou("cb_flood_events", "foundation_imagenet", s) for s in seeds))}

    # strata of the held-out events
    strata = {}
    sfiles = {(j["model"], j["seed"]): j for j in
              (json.load(open(p)) for p in glob.glob(os.path.join(rdir, "*_cb_flood_events_s[0-9]_strata.json")))}
    if sfiles:
        names = sorted({s for j in sfiles.values() for s in j["strata"]})
        for s in names:
            any_file = next(iter(sfiles.values()))["strata"][s]
            iou = lambda m, sd: (sfiles.get((m, sd)) or {}).get("strata", {}).get(s, {}).get("iou")
            row = {"pixels": any_file["pixels"], "water_pixels": any_file["water_pixels"],
                   "meets_support": any_file["water_pixels"] >= SUPPORT,
                   "iou": {m: mean_sd([iou(m, sd) for sd in seeds]) for m in sorted({k[0] for k in sfiles})}}
            pre = [iou("foundation_fullft", sd) - iou("control_scratch", sd) for sd in seeds
                   if iou("foundation_fullft", sd) is not None and iou("control_scratch", sd) is not None]
            size = [iou("scalematched_unet", sd) - iou("baseline_unet", sd) for sd in seeds
                    if iou("scalematched_unet", sd) is not None and iou("baseline_unet", sd) is not None]
            row["pretraining (foundation_fullft)"] = mean_sd(pre)
            row["size"] = mean_sd(size)
            for a, b, key in (("foundation_imagenet", "control_scratch", "pretraining (foundation_imagenet)"),
                              ("foundation_fullft", "foundation_imagenet", "MoCo minus ImageNet")):
                per = [iou(a, sd) - iou(b, sd) for sd in seeds if iou(a, sd) is not None and iou(b, sd) is not None]
                if per:
                    row[key] = mean_sd(per)
            strata[s] = row
        rules = {r: json.load(open(p))["strata"] for r in RULES
                 if os.path.exists(p := os.path.join(rdir, f"{r}_cb_flood_events_strata.json"))}
        for s, row in strata.items():         # the classical rules, no seeds (2026-12-15)
            row["rules"] = {r: st_[s]["iou"] for r, st_ in rules.items() if s in st_}

    hyp = {}
    if strata:
        steep = next((s for s in strata if s.startswith("steep")), None)
        g = lambda s: (strata.get(s) or {}).get("pretraining (foundation_fullft)", {}).get("mean")
        hard, easy = [s for s in ("built-up", steep) if s], ["cropland", "grass and shrub"]
        hyp["pretraining effect larger in built-up and steep than in cropland and grass and shrub"] = {
            "means": {s: g(s) for s in hard + easy},
            "support": {s: strata.get(s, {}).get("meets_support") for s in hard + easy},
            "holds": all(g(h) is not None and g(e) is not None and g(h) > g(e) for h in hard for e in easy)}
        rows = {s: r["size"] for s, r in strata.items() if r["meets_support"] and not s.startswith("event ")}
        hyp["size effect not positive beyond its SD in any supported setting"] = {
            "settings": rows,
            "holds": all(r["mean"] is None or r["sd"] is None or r["mean"] <= r["sd"] for r in rows.values())}
        # H7 (2026-12-15, exploratory): each rule's two lowest IoUs among the supported land cover
        # and terrain settings are in built-up land and on steep terrain
        settings = [s for s, r in strata.items() if r["meets_support"] and s != "all" and not s.startswith("event ")]
        h7 = {}
        for r in RULES:
            v = {s: strata[s].get("rules", {}).get(r) for s in settings}
            if any(x is None for x in v.values()):
                continue
            low = sorted(v, key=v.get)[:2]
            h7[r] = {"two lowest": low, "iou": v, "holds": set(low) == {"built-up", steep}}
        if h7:
            hyp["H7 each rule's two lowest settings are built-up land and steep terrain"] = {
                "rules": h7, "holds": all(x["holds"] for x in h7.values()) if len(h7) == len(RULES) else None}
    if h8_out:
        hyp["H8 MoCo against the ImageNet start on the held-out events"] = h8_out

    extra = {}
    for name in ("xai_saliency_cb_flood_events_s0.json", "nv_yagi_cb_flood_events.json"):
        p = os.path.join(rdir, name)
        if os.path.exists(p):
            extra[name] = json.load(open(p))
    # the saliency analysis and the Typhoon Yagi check with every seed run (seeds 1 and 2
    # added on 2026-10-14; seed 0's files keep their names, the others end in _s<seed>)
    load = lambda name: json.load(open(os.path.join(rdir, name))) if os.path.exists(os.path.join(rdir, name)) else None
    sal = {s: load(f"xai_saliency_cb_flood_events_s{s}.json") for s in seeds}
    sal = {s: j for s, j in sal.items() if j}
    if sal:
        ss = sorted(sal)
        extra["saliency, every seed"] = {
            "seeds": ss,
            "water share of the chips": mean_sd([sal[s]["mean_water_fraction_of_those_chips"] for s in ss]),
            "chips": {s: {m: v["chips"] for m, v in sal[s]["models"].items()} for s in ss},
            "energy in water": {m: mean_sd([sal[s]["models"][m]["energy_in_water"] for s in ss])
                                for m in ("foundation_fullft", "control_scratch")},
            "pretraining (foundation_fullft minus control_scratch)": mean_sd(
                [sal[s]["models"]["foundation_fullft"]["energy_in_water"] - sal[s]["models"]["control_scratch"]["energy_in_water"]
                 for s in ss])}
    tag = lambda s: "" if s == 0 else f"_s{s}"
    yg = {s: load(f"nv_yagi_cb_flood_events{tag(s)}.json") for s in seeds}
    yl = {s: load(f"nv_yagi_landcover_cb_flood_events{tag(s)}.json") for s in seeds}
    yg, yl = {s: j for s, j in yg.items() if j}, {s: j for s, j in yl.items() if j}
    if yg:
        ms, sg, sl = ("foundation_fullft", "control_scratch"), sorted(yg), sorted(yl)
        groups = yl[sl[0]]["groups"] if sl else {}
        extra["yagi, every seed"] = {
            "seeds": sg, "land cover seeds": sl,
            "water fraction": {m: mean_sd([yg[s]["water_fraction"][m] for s in sg]) for m in ms},
            "tile counts": {s: yg[s]["tile_counts"] for s in sg},
            "share of scene": {g: v["share_of_scene"] for g, v in groups.items()},
            "mapped as water": {g: {m: mean_sd([yl[s]["groups"][g]["mapped_as_water"][m] for s in sl]) for m in ms}
                                for g in groups}}

    # Typhoon Yagi against EMSR754, unfiltered and with matched speckle (2026-12-15)
    ye = load("yagi_emsr754_eval.json")
    if ye:
        versions = ye["versions"]
        measures = ("iou", "f1", "precision", "recall", "false_alarm_rate")
        nets = {}
        for m, per_seed in ye["networks"].items():
            ss = sorted(per_seed)
            nets[m] = {v: {"all": {k: mean_sd([per_seed[s][v]["all"][k] for s in ss]) for k in measures},
                           "groups": {g: {k: mean_sd([per_seed[s][v][g][k] for s in ss]) for k in measures}
                                      for g in per_seed[ss[0]][v] if isinstance(per_seed[ss[0]][v][g], dict)
                                      and g != "all"},
                           "share of scored tiles mapped as water": mean_sd(
                               [per_seed[s][v]["share of scored tiles mapped as water"] for s in ss]),
                           "flood traces mapped as water": mean_sd(
                               [per_seed[s][v]["flood traces mapped as water"] for s in ss]),
                           "flooded area recall": mean_sd([per_seed[s][v]["flooded area recall"] for s in ss])}
                       for v in versions}
            nets[m]["seeds"] = ss
        h9 = None
        if len(versions) == 2:
            raw, filt = versions
            rows = {m: [ye["networks"][m][s][filt]["all"]["iou"] - ye["networks"][m][s][raw]["all"]["iou"]
                        for s in sorted(ye["networks"][m])] for m in ye["networks"]}
            h9 = {"filtered minus unfiltered IoU, per seed": rows,
                  "holds": all(len(v) == len(seeds) and all(x > 0 for x in v) for v in rows.values())
                  and len(rows) == len(cfg["models"])}
        extra["yagi_emsr754"] = {"boxcar_k": ye["boxcar_k"], "versions": versions, "networks": nets,
                                 "threshold": ye["threshold"], "region_pixels": ye["region_pixels"],
                                 "water_pixels": ye["water_pixels"], "H9 filtered above unfiltered, every network and seed": h9}

    out = {"runs": [runs[k] for k in sorted(runs)], "networks": networks, "effects": effects,
           "strata": strata, "hypotheses": hyp, "support_threshold_water_pixels": SUPPORT,
           "urbansarfloods": usf_summary(rdir, seeds), **extra}
    path = os.path.join(rdir, "summary_clean.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}: {len(runs)} runs, {len(strata)} settings")
    for data, eff in effects.items():
        for k, v in eff.items():
            print(f"  {data:16s} {k:45s} {v['mean']:+.4f} ± {v['sd'] if v['sd'] is None else round(v['sd'], 4)} (n={v['n']})")


if __name__ == "__main__":
    main()
