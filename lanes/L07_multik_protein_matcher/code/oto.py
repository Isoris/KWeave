"""oto.py: one-to-one orthologue microsynteny validation (addendum of spec 08 v1.1).

    python oto.py                      self-test on the planted fixture (no project data)
    python oto.py real  [--out DIR] [--paths FILE.json]     the 17,614 pairs, existing tables only
    python oto.py post   [--out DIR]   exact J4 check + block direction relative to the chromosome pair (from the tables in DIR)
    python oto.py figure [--out DIR]   supplementary figure + source data from the tables in DIR
    python oto.py settings

'real' resolves every input by itself (the paths block in otosynteny/real.py); --paths replaces any of them.
Default --out: ..\\RESULTS\\otosynteny_2026-11-29. Thresholds are proposals chosen from the NEG- controls.
Microsynteny supports an orthologue assignment; it does not prove it, and no support is not an error call.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from otosynteny import core, analysis, planted           # noqa: E402

DEFAULT_OUT = os.path.join(os.path.dirname(HERE), "RESULTS", "otosynteny_2026-11-29")


def selftest():
    f = planted.build()
    tab = analysis.pair_table(f["A"], f["B"], f["pairs"], gaps_a=f["gaps_a"], excl_a=f["excl_a"])
    pos = {(a, b) for a, b in f["pairs"] if a in {"g%02d" % i for i in range(5, 10)}}
    ctrl = analysis.controls(f["A"], f["B"], f["pairs"], pos_pairs=pos)
    thr, scan = analysis.calibrate_all(ctrl)
    tab = analysis.add_classes(tab, thr)
    r = {g: tab[(tab.a_id == g) & (tab.W == 3)].iloc[0] for g in ("g10", "g30", "g45", "g00", "g50", "u04", "g55")}
    m = ctrl[ctrl.W == 3].groupby("group").shared.mean()
    checks = [
        ("POS-collinear-block: all 6 neighbours shared, forward, order and orientation kept",
         r["g10"].shared == 6 and r["g10"].block_direction == "forward" and r["g10"].order_frac == 1 and r["g10"].orient_agree_direction == 1),
        ("POS-inverted-block: all 6 shared, direction reversed, order kept in reverse, strands as an inversion predicts, class supported",
         r["g30"].shared == 6 and r["g30"].block_direction == "reversed" and r["g30"].order_frac == 1 and r["g30"].orient_agree_direction == 1
         and r["g30"]["class"] == "supported"),
        ("NEG-translocated-gene: 0 shared neighbours, discordant, non-corresponding chromosome flagged",
         r["g45"].shared == 0 and r["g45"]["class"] == "discordant" and r["g45"].noncorresponding_chrom == 1),
        ("chromosome end: window cut and flagged, the 3 existing neighbours shared", r["g00"].chr_end == 1 and r["g00"].shared == 3),
        ("tandem array among neighbours: 3 genes without partner leave the denominator, tandem flag raised",
         r["g50"].n_partner_a == 3 and r["g50"].tandem_a == 3 and r["g50"].shared == 3),
        ("too few partnered neighbours: unresolved, never discordant", r["u04"]["class"] == "unresolved"),
        ("assembly gap and excluded interval flagged", r["g10"].gap_in_window == 1 and r["g55"].excluded_focal == 1),
        ("POS-long-block-anchor keeps full support (mean shared 6)", m["POS-long-block-anchor"] == 6),
        ("NEG-mismatched-other-chromosome: almost no shared neighbour (mean < 0.1)", m["NEG-mismatched-other-chromosome"] < 0.1),
        ("NEG-shifted-k20 and NEG-permuted-gene-order lose support", m["NEG-shifted-k20"] < 0.5 and m["NEG-permuted-gene-order"] < 1.5),
        ("thresholds chosen from the controls for every window", all(0 < thr[W] <= 1 for W in core.SETTINGS["windows"])),
    ]
    print("otosynteny self-test on the planted fixture (not a production result)")
    for name, ok in checks:
        print("  [%s] %s" % ("pass" if ok else "FAIL", name))
    print("  fixture thresholds on shared_frac:", thr)
    n = sum(not ok for _, ok in checks)
    print("SELFTEST %s: %d of %d controls passed" % ("PASSED" if n == 0 else "FAILED", len(checks) - n, len(checks)))
    return 1 if n else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        return selftest()
    ap = argparse.ArgumentParser(prog="oto.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["selftest", "real", "post", "figure", "settings"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--paths")
    a = ap.parse_args(argv)
    if a.command == "selftest":
        return selftest()
    if a.command == "settings":
        for k, v in core.SETTINGS.items():
            print("  %-26s %s" % (k, v))
        return 0
    if a.command == "real":
        from otosynteny import run_real, real
        paths = json.load(open(a.paths, encoding="utf-8")) if a.paths else None
        for k, v in dict(real.PATHS, **(paths or {})).items():
            print("  %-24s = %s" % (k, v))
        res = run_real.run(a.out, paths)
        print("tables in", a.out)
        for o in res["outs"]:
            print("  ", os.path.basename(o))
        return 0
    if a.command == "post":
        from otosynteny import postprocess
        r = postprocess.run(a.out, json.load(open(a.paths, encoding="utf-8")) if a.paths else None)
        print("  I001 exact:", r["exact"])
        print(r["relation"].to_string(index=False))
        return 0
    if a.command == "figure":
        from otosynteny import figure
        for o in figure.make(a.out):
            print("  ", o)
        return 0


if __name__ == "__main__":
    sys.exit(main())
