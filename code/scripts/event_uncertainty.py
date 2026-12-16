"""How much the held-out results vary from flood event to flood event
(PREREGISTRATION.md, 2026-12-15). Standard library only.

    python3 -I scripts/event_uncertainty.py --results results

The scores of the paper pool five held-out events, and their standard deviations
are over three seeds, not over events. This reads the counts of every network run
and of the two classical rules per event and setting (results/*_cb_flood_events
[_s<seed>]_strata_by_event.json, scripts/eval_stratified.py --by-event), checks that
the events add up to the pooled counts of the same file and compares them with the
_strata.json files of the paper, and writes results/event_uncertainty.json:

  bootstrap    an exact bootstrap over events: every resample of the five events with
               replacement (5^5 = 3,125 equally likely draws, 126 distinct ones, taken
               with their multinomial weights). Per resample, each run's IoU is
               computed from the counts summed over the drawn events (an event drawn
               twice counts twice), pooled and per setting; networks are averaged over
               their seeds, effects are paired by seed as registered. Reported: the
               estimate on the five events, the 2.5th and 97.5th percentiles (the
               smallest value whose cumulative probability reaches each) and the
               probability that the statistic is above zero.
  leave_one_out   the pooled effects with each event left out in turn
  per_event    each effect within each event: per seed, mean and SD, and in how many
               events its mean is above zero
"""
import argparse
import glob
import itertools
import json
import math
import os
import statistics as st

NETWORKS = ("baseline_unet", "scalematched_unet", "control_scratch", "foundation_fullft", "foundation_lora",
            "foundation_softcon", "foundation_decur", "foundation_imagenet")
RULES = ("threshold", "change")
PRETRAINED = ("foundation_fullft", "foundation_lora", "foundation_softcon", "foundation_decur", "foundation_imagenet")
CONTRASTS = (("cropland", "built-up"), ("cropland", "steep (slope >= 10 deg)"))


def iou(c):
    tp, fp, fn = c
    return tp / (tp + fp + fn) if tp + fp + fn else None


def weighted_quantile(pairs, q):
    """Smallest value whose cumulative weight reaches q; pairs = [(value, weight)]."""
    acc = 0.0
    for v, w in sorted(pairs):
        acc += w
        if acc >= q - 1e-12:
            return v
    return sorted(pairs)[-1][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    R = args.results

    runs, problems = {}, []                 # (name, seed or None) -> {event: {setting: (tp, fp, fn)}}
    settings, events = None, None
    files = sorted(glob.glob(os.path.join(R, "*_cb_flood_events*_strata_by_event.json")))
    for path in files:
        f = json.load(open(path))
        name, seed = f["model"], f.get("seed")
        if name not in NETWORKS + RULES:
            continue
        S = f["strata"]
        ev = sorted(k[len("event "):] for k in S if k.startswith("event ") and " | " not in k)
        se = [k for k in S if not k.startswith("event ")]
        if events is None:
            events, settings = ev, se
        if ev != events or se != settings:
            raise SystemExit(f"{path}: events {ev} or settings {se} differ from the first file's")
        c = {e: {s: tuple(S[f"event {e}"][x] if s == "all" else S[f"event {e} | {s}"][x] for x in ("tp", "fp", "fn"))
                 for s in settings} for e in events}
        for s in settings:                  # events must add up to the pooled counts
            tot = tuple(sum(c[e][s][i] for e in events) for i in range(3))
            if tot != tuple(S[s][x] for x in ("tp", "fp", "fn")):
                raise SystemExit(f"{path}: events add up to {tot} in {s}, the file pools {S[s]}")
        old = path.replace("_strata_by_event.json", "_strata.json")
        if os.path.exists(old):             # against the scores of the paper
            O = json.load(open(old))["strata"]
            d = max(abs(O[s][x] - S[s][x]) for s in O if s in S for x in ("tp", "fp", "fn"))
            if d:
                problems.append({"file": os.path.basename(path), "max_count_difference_from_strata_json": d})
        runs[(name, seed)] = c
    if not runs:
        raise SystemExit(f"no *_strata_by_event.json files in {R}")
    seeds = {n: sorted(s for (m, s) in runs if m == n) for n in NETWORKS + RULES}
    present = [n for n in NETWORKS + RULES if seeds[n]]

    comps = [c for c in itertools.product(range(6), repeat=len(events)) if sum(c) == len(events)]
    weight = {c: math.factorial(len(events)) / math.prod(math.factorial(k) for k in c) / len(events) ** len(events)
              for c in comps}
    unit = tuple(1 for _ in events)

    def pooled(run, s, w):
        return iou(tuple(sum(w[i] * run[e][s][x] for i, e in enumerate(events)) for x in range(3)))

    def net_iou(n, s, w):
        v = [pooled(runs[(n, sd)], s, w) for sd in seeds[n]]
        return None if any(x is None for x in v) else st.mean(v)

    def effect(a, b, s, w):
        common = [sd for sd in seeds[a] if sd in seeds[b]]
        if a in RULES or b in RULES:
            x, y = net_iou(a, s, w), net_iou(b, s, w)
            return None if x is None or y is None else x - y
        v = [(pooled(runs[(a, sd)], s, w), pooled(runs[(b, sd)], s, w)) for sd in common]
        return None if not v or any(x is None or y is None for x, y in v) else st.mean(x - y for x, y in v)

    def summary(fn):
        vals = [(fn(c), weight[c]) for c in comps]
        good = [(v, w) for v, w in vals if v is not None]
        tw = sum(w for _, w in good)
        if not good:
            return None
        good = [(v, w / tw) for v, w in good]
        return {"estimate": fn(unit), "low": weighted_quantile(good, 0.025), "high": weighted_quantile(good, 0.975),
                "p_above_zero": sum(w for v, w in good if v > 0), "resample_weight_defined": tw}

    pairs = [(p, "control_scratch") for p in PRETRAINED] + [("scalematched_unet", "baseline_unet")]
    pairs += [(p, "baseline_unet") for p in PRETRAINED]
    pairs += [("foundation_fullft", "foundation_imagenet"), ("foundation_softcon", "foundation_imagenet"),
              ("foundation_decur", "foundation_imagenet"), ("foundation_lora", "foundation_imagenet")]
    pairs += [(n, r) for n in NETWORKS for r in RULES]
    pairs = [(a, b) for a, b in pairs if seeds[a] and seeds[b]]

    out = {"events": events, "settings": settings, "seeds": {n: seeds[n] for n in present},
           "resamples": {"distinct": len(comps), "equally_likely_draws": len(events) ** len(events)},
           "consistency": problems or "every event and setting total equals the _strata.json files",
           "bootstrap": {"iou": {}, "effects": {}, "contrasts": {}}, "leave_one_out": {}, "per_event": {}}
    for n in present:
        out["bootstrap"]["iou"][n] = {s: summary(lambda w, n=n, s=s: net_iou(n, s, w)) for s in settings}
        out["bootstrap"]["contrasts"][n] = {
            f"{a} minus {b}": summary(lambda w, n=n, a=a, b=b: (lambda x, y: None if x is None or y is None else x - y)(
                net_iou(n, a, w), net_iou(n, b, w))) for a, b in CONTRASTS}
    for a, b in pairs:
        key = f"{a} minus {b}"
        out["bootstrap"]["effects"][key] = {s: summary(lambda w, a=a, b=b, s=s: effect(a, b, s, w)) for s in settings}
        out["leave_one_out"][key] = {e: effect(a, b, "all", tuple(0 if j == i else 1 for j in range(len(events))))
                                     for i, e in enumerate(events)}
        pe = {}
        for i, e in enumerate(events):
            w = tuple(1 if j == i else 0 for j in range(len(events)))
            if a in RULES or b in RULES:
                pe[e] = {"mean": effect(a, b, "all", w)}
            else:
                common = [sd for sd in seeds[a] if sd in seeds[b]]
                per = [pooled(runs[(a, sd)], "all", w) - pooled(runs[(b, sd)], "all", w) for sd in common]
                pe[e] = {"per_seed": per, "mean": st.mean(per), "sd": st.stdev(per) if len(per) > 1 else None,
                         "every_seed_positive": all(x > 0 for x in per), "every_seed_negative": all(x < 0 for x in per)}
        pe["events_with_positive_mean"] = sum(1 for e in events if pe[e]["mean"] > 0)
        out["per_event"][key] = pe
    path = os.path.join(R, "event_uncertainty.json")
    json.dump(out, open(path, "w"), indent=1)
    eff = out["bootstrap"]["effects"]
    for key in ("foundation_fullft minus control_scratch", "scalematched_unet minus baseline_unet",
                "foundation_fullft minus foundation_imagenet"):
        if key in eff:
            a = eff[key]["all"]
            print(f"{key}: {a['estimate']:.4f} [{a['low']:.4f}, {a['high']:.4f}], P(>0) {a['p_above_zero']:.3f}")
    print("consistency:", out["consistency"])
    print("wrote", path)


if __name__ == "__main__":
    main()
