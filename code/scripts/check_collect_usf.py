"""Check collect_results.usf_summary on made-up UrbanSARFloods run files whose
answers are known, before any real two-band result exists (H1 to H3, 2026-10-13)
and before any eight-band run had started (H4 and the harness check, 2026-10-14).

    python3 scripts/check_collect_usf.py      # standard library only

Each made-up confusion matrix gives a flood class F1 = 100 / (100 + x), where x
is its false positives and also its false negatives. Case A is built so that H1,
H2 and H3 all hold; case B so that all three fail.
"""
import json
import os
import statistics as st
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
from collect_results import H4, usf_summary

H1 = "H1 pretraining gain in pooled F1 larger for urban than for open floods"
H2 = "H2 size control not above baseline in pooled urban-flood F1 beyond its SD"
H3 = "H3 every network lower F1 on urban than on open floods in every test scene"
SCENES = ("W", "20231201_Jubba_1", "20231201_Jubba_2", "N")


def cm(xo, xu, tp=100):
    return [[1000, xo, xu], [xo, tp, 0], [xu, 0, tp]]


def write_runs(d, xs, data):
    """Made-up run files in d: xs = {model: [(x open, x urban) per seed]}."""
    os.makedirs(d, exist_ok=True)
    for m, per in xs.items():
        for s, (xo, xu) in enumerate(per):
            c = cm(xo, xu)
            ev = {e: {"confusion": c, "scores": {"open flood": {"f1": 100 / (100 + xo)},
                                                 "urban flood": {"f1": 100 / (100 + xu)}}} for e in SCENES}
            json.dump({"model": m, "data": data, "seed": s, "events": ev,
                       "pooled": {"confusion": [[4 * v for v in row] for row in c]}},
                      open(os.path.join(d, f"{m}_{data}_s{s}_test.json"), "w"))
            json.dump({"best_epoch": 1, "epochs_run": 2, "best_val": 0.3, "train_seconds": 1, "device": "x"},
                      open(os.path.join(d, f"{m}_{data}_s{s}.json"), "w"))


def run_full(xs, xs8=None, harness=None):
    """Two-band runs xs, eight-band runs xs8 and a float16 harness run -> usf_summary."""
    with tempfile.TemporaryDirectory() as d:
        write_runs(d, xs, "urbansarfloods")
        if xs8:
            write_runs(d, xs8, "urbansarfloods_all")
        if harness:
            write_runs(os.path.join(d, "float16"), {"baseline_unet": [harness]}, "urbansarfloods_all")
        return usf_summary(d, [0, 1, 2])


def run_case(xs):
    """xs: {model: [(x open, x urban) per seed]} -> the two-band summary."""
    return run_full(xs)["urbansarfloods"]


def check(cond, msg):
    if not cond:
        raise SystemExit(f"FAILED: {msg}")
    print(f"  ok  {msg}")


def main():
    f = lambda x: 100 / (100 + x)
    a = {"control_scratch": [(100, 300)] * 3, "foundation_fullft": [(90, 150), (88, 140), (92, 160)],
         "foundation_lora": [(95, 200)] * 3, "baseline_unet": [(100, 200)] * 3,
         "scalematched_unet": [(100, 250)] * 3}
    u = run_case(a)
    h = u["hypotheses"]
    want = st.mean([(f(xu) - f(300)) - (f(xo) - f(100)) for xo, xu in a["foundation_fullft"]])
    check(h[H1]["holds"] and abs(h[H1]["urban minus open gain"]["mean"] - want) < 1e-12,
          "case A: H1 holds, urban minus open gain computed per seed")
    check(h[H2]["holds"] and abs(h[H2]["size, urban flood"]["mean"] - (f(250) - f(200))) < 1e-12,
          "case A: H2 holds, size effect on urban F1")
    check(h[H3]["holds"] and h[H3]["holds for every seed"], "case A: H3 holds, by mean and by every seed")
    jub = next(r for r in u["runs"] if r["model"] == "control_scratch")["scores"]["Jubba, both scenes"]
    check(abs(jub["urban flood"]["f1"] - f(300)) < 1e-12 and jub["urban flood"]["support"] == 2 * (300 + 100),
          "Jubba's two scenes summed")
    n = u["networks"]["control_scratch"]["pooled"]["urban flood"]       # fp = fn = 300: precision = recall = 0.25
    check(abs(n["precision"]["mean"] - 0.25) < 1e-12 and abs(n["recall"]["mean"] - 0.25) < 1e-12,
          "precision and recall from the confusion")
    check(n["errors_with_no_flood"]["mean"] == 1.0, "made-up errors all lie between a flood class and no flood")
    check(u["support"]["W"] == {"open flood": 200, "urban flood": 300} and not u["support identical in every run"],
          "support of a scene, flagged when the runs differ (made-up runs do)")
    e = u["effects by scene"]["W"]["pretraining (foundation_fullft), urban flood"]
    check(abs(e["mean"] - st.mean([f(xu) - f(300) for _, xu in a["foundation_fullft"]])) < 1e-12
          and u["effects by scene"]["pooled"] == u["effects"], "effects within a scene, and pooled as before")

    b = {"control_scratch": [(100, 150)] * 3, "foundation_fullft": [(60, 150), (55, 140), (65, 160)],
         "foundation_lora": [(200, 50)] * 3,              # urban above open for one network
         "baseline_unet": [(100, 300)] * 3, "scalematched_unet": [(100, 150)] * 3}
    h = run_case(b)["hypotheses"]
    check(not h[H1]["holds"], "case B: H1 fails when the open gain is the larger")
    check(not h[H2]["holds"], "case B: H2 fails when the size control is clearly above the baseline")
    check(not h[H3]["holds"] and not h[H3]["holds for every seed"], "case B: H3 fails when one network is higher on urban")

    # H4 (written 2026-10-14, before any eight-band run had started): eight bands against two
    a8 = {m: [(xo, xu // 2) for xo, xu in per] for m, per in a.items()}      # every urban F1 higher with eight bands
    a8["foundation_fullft"] = [(95, 100), (94, 98), (96, 102)]               # urban gain above the open gain
    full = run_full(a, a8, harness=(80, 120))
    h4 = full["urbansarfloods_all"]["hypotheses"][H4]
    pa = h4["(a) every network's pooled urban-flood F1 higher with eight bands"]
    pb = h4["(b) with eight bands, pretraining gain larger for urban than for open floods"]
    want = st.mean([(f(xu) - f(150)) - (f(xo) - f(100)) for xo, xu in a8["foundation_fullft"]])
    check(pa["holds"] and pa["holds for every seed"], "case A: H4 (a) holds when every network's urban F1 rises")
    check(pb["holds (mean above 0)"] and abs(pb["urban minus open gain"]["mean"] - want) < 1e-12 and h4["holds"],
          "case A: H4 (b) holds, urban minus open gain computed per seed from the eight-band runs")
    hc = full["harness check"]
    check(hc["model"] == "baseline_unet" and hc["seed"] == 0 and abs(hc["scores"]["pooled"]["urban flood"]["f1"] - f(120)) < 1e-12
          and len(full["urbansarfloods_all"]["runs"]) == 15, "harness check read from float16/, apart from the eight-band runs")
    b8 = dict(a8, scalematched_unet=[(100, 400)] * 3,                       # one network lower with eight bands
              foundation_fullft=[(50, 150), (55, 150), (52, 150)])           # open gain above the urban gain
    h4 = run_full(a, b8)["urbansarfloods_all"]["hypotheses"][H4]
    check(h4["(a) every network's pooled urban-flood F1 higher with eight bands"]["holds"] is False,
          "case B: H4 (a) fails when one network's urban F1 falls with eight bands")
    check(h4["(b) with eight bands, pretraining gain larger for urban than for open floods"]["holds (mean above 0)"] is False
          and h4["holds"] is False, "case B: H4 (b) fails when the open gain is the larger")
    part = {m: per for m, per in a8.items() if m != "foundation_lora"}
    h4 = run_full(a, part)["urbansarfloods_all"]["hypotheses"][H4]
    check(h4["(a) every network's pooled urban-flood F1 higher with eight bands"]["holds"] is None and h4["holds"] is None,
          "H4 undecided while a network's eight-band runs are missing")
    print("usf_summary: OK")


if __name__ == "__main__":
    main()
