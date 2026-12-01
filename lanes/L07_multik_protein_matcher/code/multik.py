"""multik.py: command line of aamultik (multi-k amino-acid protein / domain matcher, task F-C02).

Run with NO argument: self-test on the synthetic fixture (reads no project data).

    python multik.py                       self-test on the fixture
    python multik.py profile     [--fasta F ...] [--pairs T] [--out D]         pair_profiles.tsv + pair_summary.tsv
    python multik.py legacy-j4   [--fasta F ...] [--pairs T] [--out D]         legacy distinct-set J4 only (M136 / W40b mode)
    python multik.py calibrate   [--fasta F ...] [--reference-pairs T] [--out D]
    python multik.py rank        [--fasta F ...] [--candidates T] [--reference D] [--out D]
    python multik.py sixframe    [--queries F] [--dna F] [--cases T] [--out D]
    python multik.py fixture --write       regenerate the fixture files (deterministic)
    python multik.py settings              print the settings block

Arguments resolve themselves in this order: command line > paths file (--paths FILE, else multik_paths.json in the
current folder, else beside this script) > the fixture. Every resolved path and its origin is printed. A run whose
inputs come from the fixture is marked input_kind = fixture in its manifest and is never a production result.
--set key=value overrides one setting (all thresholds are proposals; see aamultik/settings.py).

A score alone does not establish orthology.
"""
import argparse
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from aamultik import settings as st, fixture, pipeline, selftest      # noqa: E402

KEYS = {  # argument -> fixture file key
    "fasta": "fasta", "pairs": "reference_pairs", "reference_pairs": "reference_pairs", "candidates": "candidates",
    "queries": "queries", "dna": "dna", "cases": "sixframe_cases",
}


def load_paths_file(explicit):
    for p in ([explicit] if explicit else []) + [os.path.join(os.getcwd(), "multik_paths.json"), os.path.join(HERE, "multik_paths.json")]:
        if p and os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                return json.load(fh), p
    if explicit:
        raise FileNotFoundError(explicit)
    return {}, None


def resolve(args, names):
    """fill the named arguments; returns (values, input_kind)"""
    pf, pf_path = load_paths_file(args.paths)
    fx = fixture.paths()
    vals, origin = {}, {}
    for n in names:
        v = getattr(args, n, None)
        if v:
            vals[n], origin[n] = v, "command line"
        elif pf.get(n):
            vals[n], origin[n] = pf[n], "paths file %s" % pf_path
        elif n in KEYS:
            vals[n], origin[n] = fx[KEYS[n]], "FIXTURE"
        elif n == "out":
            vals[n], origin[n] = tempfile.mkdtemp(prefix="aamultik_%s_" % args.command), "temporary folder (no --out given)"
        else:
            vals[n], origin[n] = None, "not resolved"
    for n in names:
        print("  %-16s = %s   [%s]" % (n, vals[n], origin[n]))
    required = [n for n in names if n in KEYS and n != "cases"]
    from_fixture = [n for n in required if origin[n] == "FIXTURE"]
    if from_fixture and len(from_fixture) < len(required):
        # never mix the user's inputs with fixture inputs without saying so: stop
        raise SystemExit("some inputs are yours and some would come from the fixture (%s): give them all" % ", ".join(from_fixture))
    kind = "fixture" if from_fixture else "user"
    if "cases" in names and origin["cases"] == "FIXTURE" and kind == "user":
        vals["cases"] = None                              # user queries / windows: all-against-all, no fixture cases
        print("  cases            = none (your inputs: every query against every window)")
    if "cases" in names and origin["cases"] != "FIXTURE" and kind == "fixture":
        raise SystemExit("a cases table of yours cannot be run on the fixture queries and windows")
    if kind == "fixture":
        print("  NOTE: all inputs are the synthetic FIXTURE; the tables are test outputs, not a production result")
    return vals, kind


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        return selftest.main()
    ap = argparse.ArgumentParser(prog="multik.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["selftest", "profile", "legacy-j4", "calibrate", "rank", "sixframe", "fixture", "settings"])
    ap.add_argument("--fasta", nargs="+")
    ap.add_argument("--pairs")
    ap.add_argument("--reference-pairs", dest="reference_pairs")
    ap.add_argument("--candidates")
    ap.add_argument("--reference", help="folder written by 'calibrate'")
    ap.add_argument("--queries")
    ap.add_argument("--dna")
    ap.add_argument("--cases")
    ap.add_argument("--out")
    ap.add_argument("--paths", help="JSON file with any of the argument names as keys")
    ap.add_argument("--set", action="append", default=[], metavar="key=value")
    ap.add_argument("--write", action="store_true", help="fixture: write the files")
    ap.add_argument("--update-expected", action="store_true", help="selftest: refreeze fixture/EXPECTED_selftest.json")
    a = ap.parse_args(argv)
    s = st.with_overrides(dict(st.parse_override(x) for x in a.set))
    cmd = a.command
    if cmd == "settings":
        print(st.TOOL_VERSION)
        for k, v in s.items():
            print("  %-28s %s%s" % (k, v, "   [precedent]" if k in st.PRECEDENT_KEYS else ""))
        return 0
    if cmd == "selftest":
        if a.set:
            raise SystemExit("the self-test runs on the settings block as written; --set is not accepted here")
        return selftest.main(a.out, a.update_expected)
    if cmd == "fixture":
        if a.write:
            print("fixture written to", fixture.write())
        else:
            b = fixture.build()
            print("fixture: %d sequences, %d reference pairs, %d candidate rows, %d six-frame cases (use --write to write the files)" % (
                len(b["seqs"]), len(b["reference_pairs"]), len(b["candidates"]), len(b["sixframe"]["cases"])))
        return 0
    print("%s  %s" % (st.TOOL_VERSION, cmd))
    if cmd in ("profile", "legacy-j4"):
        v, kind = resolve(a, ["fasta", "pairs", "out"])
        fn = pipeline.cmd_profile if cmd == "profile" else pipeline.cmd_legacy_j4
        fn(v["fasta"], v["pairs"], v["out"], s, kind)
    elif cmd == "calibrate":
        v, kind = resolve(a, ["fasta", "reference_pairs", "out"])
        r = pipeline.cmd_calibrate(v["fasta"], v["reference_pairs"], v["out"], s, kind)
        print("  reference pairs per split:", dict(r["reference_pairs"]["split"].value_counts().sort_index()))
    elif cmd == "rank":
        v, kind = resolve(a, ["fasta", "candidates", "reference", "out"])
        if not v["reference"]:
            if kind != "fixture":
                raise SystemExit("--reference (folder written by 'calibrate') is needed")
            v["reference"] = os.path.join(v["out"], "reference")
            print("  reference        = %s   [built now from the fixture]" % v["reference"])
            pipeline.cmd_calibrate(v["fasta"], fixture.paths()["reference_pairs"], v["reference"], s, "fixture")
        r = pipeline.cmd_rank(v["fasta"], v["candidates"], v["reference"], v["out"], s, kind)
        if "decision" in r:
            print("  benchmark decision on these inputs:", r["decision"])
    elif cmd == "sixframe":
        v, kind = resolve(a, ["queries", "dna", "cases", "out"])
        pipeline.cmd_sixframe(v["queries"], v["dna"], v["out"], v["cases"], s, kind)
    print("  done; tables in", v["out"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
