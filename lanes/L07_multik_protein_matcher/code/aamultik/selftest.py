"""Self-test on the synthetic fixture: runs calibrate -> rank -> benchmark -> six-frame and checks named controls.

Control names start with POS- (a planted, known answer must be recovered) or NEG- (a random / shuffled / decoy
input must not give the signal). The numbers printed are FIXTURE values: they say that the code behaves as
written, they are not results about the catfish genomes and they do not show that multi-k is better or worse
than the 4-mer score on real proteins.
"""
import json
import os
import tempfile

import numpy as np
import pandas as pd

from .settings import SETTINGS
from . import fixture, pipeline, legacy

EXPECTED = os.path.join(fixture.FIXTURE_DIR, "EXPECTED_selftest.json")
REAL_FASTA = os.path.join(fixture.FIXTURE_DIR, "real_1to1_regression.faa")
REAL_TSV = os.path.join(fixture.FIXTURE_DIR, "real_1to1_regression_pairs.tsv")


def run_fixture(out, settings=None, fixture_dir=None):
    """the whole fixture run; returns the tables"""
    s = settings or SETTINGS
    p = fixture.paths(fixture_dir)
    if not all(os.path.isfile(x) for x in p.values()):
        raise FileNotFoundError("fixture files missing in %s (write them with: python multik.py fixture --write)" % os.path.dirname(p["fasta"]))
    ref_dir = os.path.join(out, "reference")
    cal = pipeline.cmd_calibrate(p["fasta"], p["reference_pairs"], ref_dir, s, "fixture")
    rk = pipeline.cmd_rank(p["fasta"], p["candidates"], ref_dir, os.path.join(out, "rank"), s, "fixture")
    six = pipeline.cmd_sixframe(p["queries"], p["dna"], os.path.join(out, "sixframe"), p["sixframe_cases"], s, "fixture")
    return dict(cal=cal, rank=rk, six=six, cases=pipeline.read_tsv(p["sixframe_cases"]),
                candidates=pipeline.read_tsv(p["candidates"]))


def summary(res):
    """the frozen numbers of the fixture run (compared with fixture/EXPECTED_selftest.json)"""
    v = res["cal"]["vectors"]
    cal = v[v["split"] == "calibration"]

    def med(label, col):
        x = cal.loc[cal["label"] == label, col].astype(float)
        return round(float(np.nanmedian(x)), 6) if len(x) else None

    out = dict(n_reference_pairs=int(len(v)), split_counts={k: int(n) for k, n in sorted(v["split"].value_counts().items())},
               class_counts_calibration={k: int(n) for k, n in sorted(cal["label_class"].value_counts().items())},
               median_calibration={lab: {c: med(lab, c) for c in ("legacy_j4_distinct_set", "jaccard_multiset_k2", "jaccard_multiset_k4",
                                                                  "jaccard_multiset_k8", "containment_min_k4", "containment_max_k4")}
                                   for lab in sorted(set(cal["label"]))},
               decision=res["rank"]["decision"])
    b = res["rank"]["benchmark"]
    out["benchmark"] = {"%s|%s|%s" % (r.method, r.task, r.metric): (None if pd.isna(r.value) else round(float(r.value), 6))
                        for r in b.itertuples() if r.method != "DECISION"}
    six = res["six"]
    a = six[six["row_type"] == "ALL_FRAMES"]
    out["sixframe_all_frames_c4"] = {r.case_id: round(float(r.containment_query_in_target_k4), 6) for r in a.itertuples()}
    out["sixframe_best_segment_c4"] = {r.case_id: round(float(r.best_segment_containment_k4), 6) for r in a.itertuples()}
    return out


def checks(res):
    """[(name, passed, detail)]"""
    out = []

    def add(name, ok, detail):
        out.append((name, bool(ok), detail))

    v = res["cal"]["vectors"]
    used = v[v["split"].isin(SETTINGS["split_names"])]
    cal = v[v["split"] == "calibration"]
    # regression: the legacy distinct-set J4 is untouched and equals the sparse engine where both are defined
    d = np.abs(v["legacy_j4_distinct_set"].astype(float) - v["jaccard_set_k4"].astype(float))
    add("POS-legacy-J4-distinct-set-equals-sparse-set-Jaccard-k4", float(d.max()) < 1e-12,
        "%d fixture pairs, max abs difference %.1e" % (len(v), float(d.max())))
    d = np.abs(v["legacy_j4_weighted_c06"].astype(float) - v["jaccard_multiset_k4"].astype(float))
    add("POS-legacy-weighted-J4-equals-sparse-multiset-Jaccard-k4", float(d.max()) < 1e-12,
        "max abs difference %.1e" % float(d.max()))
    differ = int((np.abs(v["jaccard_set_k4"].astype(float) - v["jaccard_multiset_k4"].astype(float)) > 1e-9).sum())
    add("POS-set-and-multiset-Jaccard-are-separate-outputs", differ > 0, "%d of %d pairs differ at k = 4" % (differ, len(v)))
    if os.path.isfile(REAL_TSV) and os.path.isfile(REAL_FASTA):
        seqs = pipeline.read_fasta(REAL_FASTA)
        t = pipeline.read_tsv(REAL_TSV)
        got = [legacy.legacy_j4_distinct_set(legacy.legacy_prepare(seqs[a]), legacy.legacy_prepare(seqs[b]))
               for a, b in zip(t["seq_a"], t["seq_b"])]
        dd = max(abs(g - float(x)) for g, x in zip(got, t["stored_jaccard4"]))
        add("POS-legacy-J4-reproduces-stored-values-of-record", dd == 0.0,
            "%d frozen real pairs, max abs difference %.1e" % (len(t), dd))
    # splits
    fam_split = {}
    leak = 0
    for fa, sp in zip(used["family"], used["split"]):
        for f in str(fa).split("|"):
            leak += fam_split.setdefault(f, sp) != sp
    add("POS-family-splits-have-no-leakage", leak == 0, "%d families, each in one split" % len(fam_split))
    add("NEG-cross-split-pair-set-aside", int((v["split"] == "CROSS_SPLIT").sum()) == 1,
        "%d pair(s) marked CROSS_SPLIT and unused" % int((v["split"] == "CROSS_SPLIT").sum()))
    # controls on the measures (calibration split)
    pos = cal.loc[cal["label"] == "POS-orthologue", "jaccard_multiset_k4"].astype(float)
    neg = cal.loc[cal["label"] == "NEG-shuffled", "jaccard_multiset_k4"].astype(float)
    add("POS-orthologue-above-NEG-shuffled-at-k4", float(pos.min()) > float(neg.max()),
        "POS-orthologue min %.3f, NEG-shuffled max %.3f" % (float(pos.min()), float(neg.max())))
    hi = cal.loc[cal["label"].isin(["NEG-shuffled", "NEG-unrelated-lenmatched"]), ["jaccard_multiset_k5", "jaccard_multiset_k6",
                                                                               "jaccard_multiset_k7", "jaccard_multiset_k8"]]
    lowc = cal["flags"].str.contains("LOW_COMPLEXITY")
    hi_plain = hi[~lowc.reindex(hi.index).values].astype(float)
    add("NEG-matched-negatives-near-zero-at-k5-to-k8", float(np.nanmax(hi_plain.values)) < 0.05,
        "largest multiset Jaccard among NEG pairs without a low-complexity flag: %.4f" % float(np.nanmax(hi_plain.values)))
    k2 = cal.loc[cal["label"] == "NEG-shuffled", "jaccard_multiset_k2"].astype(float)
    add("NEG-k2-is-not-near-zero-for-shuffled-pairs", float(k2.median()) > 0.2,
        "NEG-shuffled median multiset Jaccard at k = 2: %.3f (k = 2 alone cannot separate)" % float(k2.median()))
    tr = v[v["label"] == "POS-truncated"]
    asym = (tr["containment_b_in_a_k4"].astype(float) - tr["containment_a_in_b_k4"].astype(float))
    add("POS-truncated-copy-directional-containment", len(tr) > 0 and float(asym.min()) > 0.2 and tr["flags"].str.contains("LENGTH_RATIO_LOW").all(),
        "%d pairs; C4(half->full) - C4(full->half) min %.3f; all flagged LENGTH_RATIO_LOW" % (len(tr), float(asym.min())))
    ch = v[v["label"] == "NEG-shared-domain-architecture"]
    add("NEG-shared-domain-architecture-below-its-orthologue", len(ch) > 0 and all(
        float(r.jaccard_multiset_k4) < float(v.loc[(v["label"] == "POS-orthologue") & (v["pair_id"].str.startswith(r.pair_id.split("__")[0] + "__")),
                                                   "jaccard_multiset_k4"].iloc[0]) for r in ch.itertuples()),
        "%d chimera pairs, each below the same query's POS-orthologue at k = 4" % len(ch))
    planted = sorted(f for f, d in fixture.build()["families"].items() if d["lowcomp"])
    po = v[(v["label"] == "POS-orthologue")]
    hit = po[po["family"].isin(planted)]
    other = po[~po["family"].isin(planted) & po["flags"].str.contains("LOW_COMPLEXITY")]
    add("POS-planted-low-complexity-run-is-flagged", len(hit) == 2 * len(planted) and hit["flags"].str.contains("LOW_COMPLEXITY_A").all()
        and hit["flags"].str.contains("LOW_COMPLEXITY_B").all(),
        "%d of %d protein pairs of the %d planted families flagged on both sides; %d other protein pairs flagged" % (
            int(hit["flags"].str.contains("LOW_COMPLEXITY_A").sum()), len(hit), len(planted), len(other)))
    # ranking
    rk = res["rank"]["rankings"]
    kinds = res["candidates"].drop_duplicates("query_id").set_index("query_id")["family_kind"]
    tie_q = sorted(kinds[kinds == "identical_B_copies"].index)
    amb = rk[rk["query_id"].isin(tie_q)].groupby(["method", "query_id"])["ambiguity"].first()
    add("NEG-identical-copies-give-AMBIGUOUS_TIE-not-a-forced-choice", len(amb) > 0 and (amb == "AMBIGUOUS_TIE").all(),
        "%d method x query cases, all AMBIGUOUS_TIE" % len(amb))
    std_q = sorted(kinds[kinds == "standard"].index)
    top = rk[(rk["rank"] == 1) & rk["query_id"].isin(std_q) & (rk["method"] == "legacy_j4_set")]
    add("POS-planted-counterpart-ranked-first-standard-families-legacy-J4", len(top) == len(std_q) and (top["is_true"].astype(int) == 1).all(),
        "%d of %d queries" % (int((top["is_true"].astype(int) == 1).sum()), len(std_q)))
    top = rk[(rk["rank"] == 1) & rk["query_id"].isin(std_q) & (rk["method"] == "multik_joint")]
    add("POS-planted-counterpart-ranked-first-standard-families-multik", (top["is_true"].astype(int) == 1).mean() >= 0.9,
        "%d of %d queries" % (int((top["is_true"].astype(int) == 1).sum()), len(std_q)))
    unrel = rk[rk["candidate_id"].str[:3] != rk["query_id"].str[:3]]          # candidate of another family
    add("NEG-unrelated-candidate-never-ranked-first", int((unrel["rank"] == 1).sum()) == 0,
        "%d unrelated candidate rows, none at rank 1" % len(unrel))
    add("POS-stop-rule-returns-a-decision", res["rank"]["decision"].startswith(("KEEP_LEGACY_4MER_PRIMARY", "MULTIK_IMPROVES")),
        res["rank"]["decision"])
    # six-frame
    six, cases = res["six"], res["cases"].set_index("case_id")
    allf = six[six["row_type"] == "ALL_FRAMES"].set_index("case_id")
    best = six[six["rank"] == 1].set_index("case_id")
    for cid in ("POS-forward", "POS-reverse"):
        b, c = best.loc[cid], cases.loc[cid]
        ok = b["strand"] == c["planted_strand"] and int(b["start0"]) <= int(c["planted_start0"]) and int(b["end0"]) >= int(c["planted_end0"]) \
            and float(b["containment_query_in_target_k4"]) > 0.5
        add("%s-six-frame-copy-found-on-planted-strand" % cid, ok,
            "segment %s, planted %s:%s-%s, C4(query->segment) %.3f" % (b["seg_id"], c["planted_strand"], c["planted_start0"], c["planted_end0"],
                                                                      float(b["containment_query_in_target_k4"])))
    ref_c = float(allf.loc["POS-forward", "containment_query_in_target_k4"])
    for cid in ("POS-frameshift", "POS-internal-stop"):
        a = allf.loc[cid]
        ok = float(a["containment_query_in_target_k4"]) > ref_c - 0.1 and float(a["all_frames_minus_best_segment_k4"]) > 0.2
        add("%s-broken-ORF-kept-by-ALL_FRAMES" % cid, ok, "ALL_FRAMES C4 %.3f (intact %.3f), best single segment %.3f" % (
            float(a["containment_query_in_target_k4"]), ref_c, float(a["best_segment_containment_k4"])))
    for cid in ("NEG-random-window", "NEG-shuffled-decoy-query"):
        a = allf.loc[cid]
        # the pooled k = 4 value has a chance floor that grows with the window; k = 6 has none at this size
        add("%s-six-frame-no-copy" % cid, float(a["containment_query_in_target_k4"]) < 0.25 * ref_c
            and float(a["best_segment_containment_k4"]) < 0.05 and float(a["containment_query_in_target_k6"]) == 0.0,
            "ALL_FRAMES C4 %.3f (chance floor; intact copy %.3f), C6 %.3f, best segment C4 %.3f" % (
                float(a["containment_query_in_target_k4"]), ref_c, float(a["containment_query_in_target_k6"]),
                float(a["best_segment_containment_k4"])))
    return out


def _same(a, b, tol=1e-6, path=""):
    """differences between two nested summaries"""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append("%s/%s present on one side only" % (path, k))
            else:
                out += _same(a[k], b[k], tol, "%s/%s" % (path, k))
        return out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if abs(a - b) <= tol else ["%s: %r != %r" % (path, a, b)]
    return [] if a == b else ["%s: %r != %r" % (path, a, b)]


def main(out=None, update_expected=False, verbose=True):
    """returns 0 when every control passes and the summary equals the frozen expected summary"""
    out = out or tempfile.mkdtemp(prefix="aamultik_selftest_")
    res = run_fixture(out)
    cs = checks(res)
    summ = summary(res)
    if update_expected:
        with open(EXPECTED, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(summ, fh, indent=1, sort_keys=True)
    diffs = ["no expected file %s" % EXPECTED]
    if os.path.isfile(EXPECTED):
        with open(EXPECTED, encoding="utf-8") as fh:
            diffs = _same(json.load(fh), json.loads(json.dumps(summ)))
    cs.append(("POS-fixture-summary-equals-frozen-expected-values", not diffs, "; ".join(diffs[:5]) if diffs else os.path.basename(EXPECTED)))
    if verbose:
        print("aamultik self-test on the SYNTHETIC FIXTURE (not a production result)")
        for name, ok, detail in cs:
            print("  [%s] %s  --  %s" % ("pass" if ok else "FAIL", name, detail))
        print("  fixture benchmark decision: %s" % res["rank"]["decision"])
        print("  tables written to: %s" % out)
        nfail = sum(not ok for _, ok, _ in cs)
        print("SELFTEST %s: %d of %d controls passed" % ("PASSED" if nfail == 0 else "FAILED", len(cs) - nfail, len(cs)))
    return 0 if all(ok for _, ok, _ in cs) else 1
