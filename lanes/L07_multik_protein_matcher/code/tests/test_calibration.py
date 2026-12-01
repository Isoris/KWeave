"""Family splits, strata back-off, the joint score, ranking / ambiguity and the stop rule. Synthetic fixture only."""
import math
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aamultik import calibrate, fixture, pipeline, selftest        # noqa: E402
from aamultik.settings import SETTINGS, with_overrides             # noqa: E402

_RES = {}


def fixture_run():
    """one fixture run shared by the test classes of this file"""
    if not _RES:
        out = tempfile.mkdtemp(prefix="aamultik_test_")
        _RES.update(selftest.run_fixture(out), out=out)
    return _RES


def tearDownModule():
    if _RES:
        shutil.rmtree(_RES["out"], ignore_errors=True)


class FamilySplits(unittest.TestCase):
    def test_deterministic_and_order_free(self):
        fams = ["F%02d" % i for i in range(1, 25)]
        a = calibrate.assign_family_splits(fams)
        b = calibrate.assign_family_splits(list(reversed(fams)) + fams[:5])
        self.assertEqual(a, b)
        n = pd.Series(list(a.values())).value_counts().to_dict()
        self.assertEqual(n, {"calibration": 12, "tuning": 6, "test": 6})
        self.assertNotEqual(a, calibrate.assign_family_splits(fams, with_overrides({"seed": 1})))

    def test_POS_held_out_families_never_shared_between_splits(self):
        ref = fixture_run()["cal"]["reference_pairs"]
        used = ref[ref["split"].isin(SETTINGS["split_names"])]
        seen = {}
        for col in ("family_a", "family_b"):
            for f, s in zip(used[col], used["split"]):
                self.assertEqual(seen.setdefault(f, s), s)
        self.assertEqual(len(seen), 24)
        # every copy and every domain of a family is in that family's split
        seqsplit = {}
        for col in ("seq_a", "seq_b"):
            for sid, s in zip(used[col], used["split"]):
                self.assertEqual(seqsplit.setdefault(sid, s), s)

    def test_NEG_cross_split_pair_is_set_aside(self):
        ref = fixture_run()["cal"]["reference_pairs"]
        x = ref[ref["split"] == "CROSS_SPLIT"]
        self.assertEqual(list(x["label"]), ["NEG-unrelated-crosssplit-example"])
        r = calibrate.Reference(fixture_run()["cal"]["vectors"])
        self.assertNotIn(x["pair_id"].iloc[0], set(r.v["pair_id"]))

    def test_NEG_leakage_is_detected(self):
        ref = fixture_run()["cal"]["reference_pairs"].copy()
        i = ref.index[ref["split"] == "calibration"][0]
        ref.loc[i, "split"] = "test"
        with self.assertRaises(ValueError):
            calibrate.check_no_leakage(ref)

    def test_reference_uses_only_the_calibration_split(self):
        v = fixture_run()["cal"]["vectors"]
        r = calibrate.Reference(v)
        self.assertEqual(set(r.v["split"]), {"calibration"})
        prof = fixture_run()["cal"]["profiles"]
        n_cal_pos = int(((v["split"] == "calibration") & (v["label_class"] == "POS")).sum())
        top = prof[(prof["stratum"] == "ALL") & (prof["label_class"] == "POS") & (prof["measure"] == "jaccard_set") & (prof["k"] == 4)]
        self.assertEqual(int(top["n_pairs"].iloc[0]), n_cal_pos)


class StrataAndBackoff(unittest.TestCase):
    def test_stratum_parts(self):
        self.assertEqual(calibrate.stratum_parts("protein", 250, 240, 0.0, 0.0), ("protein", "len100-299", "ratio>=0.80", "not_lowcomp"))
        self.assertEqual(calibrate.stratum_parts("domain", 60, 300, 0.3, 0.0), ("domain", "len<100", "ratio<0.80", "lowcomp"))
        self.assertEqual(calibrate.stratum_key(("a", "b", "c", "d"), 2), "a|b")
        self.assertEqual(calibrate.stratum_key(("a", "b", "c", "d"), 0), "ALL")

    def test_sparse_stratum_backs_off_and_says_so(self):
        r = calibrate.Reference(fixture_run()["cal"]["vectors"])
        parts = ("protein", "len100-299", "ratio<0.80", "lowcomp")            # nothing like this in the reference
        level = r.pick_level(parts, ("POS", "NEG"))
        self.assertIsNotNone(level)
        self.assertLess(level, 4)
        rk = fixture_run()["rank"]["rankings"]
        self.assertTrue((rk["calibration"] == "calibrated_backoff").all())     # 12 calibration families: never the full stratum
        self.assertTrue((rk["backoff_level"].astype(int) >= 1).all())

    def test_too_small_reference_is_UNCALIBRATED_not_a_guess(self):
        v = fixture_run()["cal"]["vectors"]
        s = with_overrides({"min_stratum_n": 10_000})
        r = calibrate.Reference(v, s)
        row = v.iloc[0].to_dict()
        j = calibrate.joint_score(row, r, "multik")
        self.assertEqual(j["calibration"], "UNCALIBRATED")
        self.assertTrue(math.isnan(j["llr_vs_neg"]) and math.isnan(j["llr_vs_hard"]))
        sc = calibrate.method_scores(pd.DataFrame([dict(row, query_id="q", candidate_id="c")]), r, s)
        rk = calibrate.rank_candidates(sc, s)
        self.assertEqual(rk.loc[rk["method"] == "multik_joint", "ambiguity"].iloc[0], "NOT_SCORED")
        self.assertEqual(rk.loc[rk["method"] == "legacy_j4_set", "ambiguity"].iloc[0], "SINGLE_CANDIDATE")   # legacy score needs no reference

    def test_reference_profiles_quantiles(self):
        prof = fixture_run()["cal"]["profiles"]
        self.assertTrue({"p05", "p25", "median", "p75", "p95", "n_pairs", "n_assessed", "usable"} <= set(prof.columns))
        ok = prof.dropna(subset=["median"])
        self.assertTrue((ok["p05"] <= ok["median"] + 1e-12).all() and (ok["median"] <= ok["p95"] + 1e-12).all())
        a = prof[(prof["stratum"] == "protein") & (prof["measure"] == "jaccard_multiset") & (prof["k"] == 4)].set_index("label_class")["median"]
        self.assertGreater(a["POS"], a["HARD"])
        self.assertGreater(a["HARD"], a["NEG"])


class JointScore(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)            # numbers for the algebra only, not a fixture of record
        base = np.linspace(0.9, 0.4, 7)
        self.pos = base + rng.normal(0, 0.03, (60, 1)) + rng.normal(0, 0.01, (60, 7))     # strongly correlated across k
        self.neg = np.abs(rng.normal(0, 0.01, (60, 7))) + np.array([0.3, 0.05, 0.01, 0, 0, 0, 0])

    def test_POS_vector_scores_as_POS_and_NEG_as_NEG(self):
        gp, gn = calibrate.GaussianRef(self.pos), calibrate.GaussianRef(self.neg)
        x = self.pos.mean(0)
        self.assertLess(gp.score(x)["d2"], gn.score(x)["d2"])
        self.assertGreater(gp.score(x)["share"], 0.9)
        self.assertEqual(gn.score(x)["share"], 0.0)
        y = self.neg.mean(0)
        self.assertGreater(gp.score(y)["d2"], gn.score(y)["d2"])

    def test_covariance_is_used_not_seven_independent_tests(self):
        gp = calibrate.GaussianRef(self.pos)
        centre = self.pos.mean(0)
        along = centre + 0.03                               # all k shift together: the usual way POS pairs vary
        across = centre + 0.03 * np.array([1, -1, 1, -1, 1, -1, 1])   # same per-k deviation, pattern never seen
        self.assertGreater(gp.score(across)["d2"], 3 * gp.score(along)["d2"])

    def test_NA_dimensions_are_dropped_not_imputed(self):
        gp = calibrate.GaussianRef(self.pos)
        x = self.pos.mean(0).copy()
        x[5:] = np.nan
        s = gp.score(x)
        self.assertEqual(s["n_dims"], 5)
        self.assertTrue(np.isfinite(s["d2"]))
        self.assertTrue(math.isnan(gp.score(np.full(7, np.nan))["d2"]))

    def test_singular_reference_is_regularised(self):
        const = np.tile(np.array([0.3, 0.05, 0.01, 0, 0, 0, 0.0]), (30, 1))     # zero variance: plain inverse would fail
        s = calibrate.GaussianRef(const).score(const[0])
        self.assertAlmostEqual(s["d2"], 0.0)


class Ranking(unittest.TestCase):
    def test_POS_counterpart_first_NEG_unrelated_never_first(self):
        res = fixture_run()
        rk = res["rank"]["rankings"]
        kinds = res["candidates"].drop_duplicates("query_id").set_index("query_id")["family_kind"]
        std = set(kinds[kinds == "standard"].index)
        for m in calibrate.METHODS:
            top = rk[(rk["method"] == m) & (rk["rank"] == 1)]
            self.assertEqual(len(top), 48)
            t = top[top["query_id"].isin(std)]
            self.assertTrue((t["is_true"].astype(int) == 1).all(), m)
            self.assertTrue((top["candidate_id"].str[:3] == top["query_id"].str[:3]).all(), m)

    def test_difficult_paralogues(self):
        res = fixture_run()
        rk = res["rank"]["rankings"]
        kinds = res["candidates"].drop_duplicates("query_id").set_index("query_id")["family_kind"]
        ties = set(kinds[kinds == "identical_B_copies"].index)
        self.assertEqual(len(ties), 4)
        a = rk[rk["query_id"].isin(ties)]
        self.assertTrue((a["ambiguity"] == "AMBIGUOUS_TIE").all())                 # no forced choice between identical copies
        self.assertTrue((a[a["rank"] == 1]["margin_to_next"].astype(float) == 0).all())
        recent = set(kinds[kinds == "recent_duplicate"].index)
        self.assertEqual(len(recent), 4)
        r = rk[rk["query_id"].isin(recent) & (rk["method"] == "legacy_j4_set") & (rk["rank"] == 1)]
        std = rk[rk["query_id"].isin(set(kinds[kinds == "standard"].index)) & (rk["method"] == "legacy_j4_set") & (rk["rank"] == 1)]
        self.assertLess(r["margin_to_next"].astype(float).median(), std["margin_to_next"].astype(float).median())

    def test_margin_and_ambiguity_rules(self):
        def run(scores, method="legacy_j4_set"):
            df = pd.DataFrame(dict(method=method, query_id="q", candidate_id=["c%d" % i for i in range(len(scores))], score=scores))
            return calibrate.rank_candidates(df)
        r = run([0.5, 0.9, 0.2])
        self.assertEqual(list(r["candidate_id"]), ["c1", "c0", "c2"])
        self.assertAlmostEqual(r["margin_to_next"].iloc[0], 0.4)
        self.assertEqual(r["ambiguity"].iloc[0], "separated")
        self.assertEqual(run([0.5, 0.5])["ambiguity"].iloc[0], "AMBIGUOUS_TIE")
        self.assertEqual(run([0.50, 0.49])["ambiguity"].iloc[0], "AMBIGUOUS_MARGIN")
        self.assertEqual(run([0.5])["ambiguity"].iloc[0], "SINGLE_CANDIDATE")
        self.assertEqual(run([np.nan, np.nan])["ambiguity"].iloc[0], "NOT_SCORED")
        r = run([np.nan, 0.3, 0.8])
        self.assertEqual(list(r["rank"]), [1, 2, 0])                          # the unscored candidate is last, rank 0
        self.assertEqual(run([5.0, 4.0], "multik_joint")["ambiguity"].iloc[0], "AMBIGUOUS_MARGIN")   # llr margin 2.0 (proposal)

    def test_shares_against_both_reference_classes(self):
        rk = fixture_run()["rank"]["rankings"]
        t = rk[(rk["method"] == "legacy_j4_set") & (rk["candidate_id"].str[:3] != rk["query_id"].str[:3])]
        self.assertGreater((t["share_neg"].astype(float) > 0).mean(), 0.8)     # an unrelated candidate looks like the NEG reference
        self.assertTrue((t["share_pos"].astype(float) == 0).all())             # and like no POS reference pair
        self.assertTrue(rk["share_hard"].notna().all())                        # distance to the wrong-paralogue class is reported too


class BenchmarkAndStopRule(unittest.TestCase):
    def test_fixture_benchmark_table(self):
        res = fixture_run()["rank"]
        b = res["benchmark"]
        self.assertEqual(set(b["method"]) - {"DECISION"}, set(calibrate.METHODS))
        leg = b[(b["method"] == "legacy_j4_set") & (b["metric"] == "top1_accuracy")].iloc[0]
        self.assertEqual(leg["split"], "test")
        self.assertEqual(int(leg["n"]), 12)                                    # 6 held-out families x 2 queries
        self.assertTrue(0 <= leg["ci_low"] <= leg["value"] <= leg["ci_high"] <= 1)
        fpr = b[(b["metric"] == "false_positive_rate_neg") & (b["method"] == "legacy_j4_set")]["value"].iloc[0]
        self.assertEqual(fpr, 0.0)
        self.assertTrue(res["decision"] in ("KEEP_LEGACY_4MER_PRIMARY",) or res["decision"].startswith("MULTIK_IMPROVES"))

    def _rankings(self, legacy_correct, other_correct):
        rows = []
        for i, (lc, oc) in enumerate(zip(legacy_correct, other_correct)):
            for m, ok in (("legacy_j4_set", lc), ("legacy_j4_weighted", lc), ("multik_mean_jaccard", lc), ("multik_joint", oc),
                          ("multik_containment_joint", lc)):
                rows.append(dict(method=m, query_id="q%d" % i, candidate_id="true", score=1.0 if ok else 0.0, is_true=1,
                                 family="fam%d" % i, split="test"))
                rows.append(dict(method=m, query_id="q%d" % i, candidate_id="wrong", score=0.5, is_true=0, family="fam%d" % i, split="test"))
        return calibrate.rank_candidates(pd.DataFrame(rows))

    def _ref_scores(self):
        return pd.DataFrame([dict(method=m, split=sp, label_class=c, score_class=v) for m in calibrate.METHODS
                             for sp in ("tuning", "test") for c, v in (("POS", 0.9), ("POS", 0.8), ("NEG", 0.1), ("NEG", 0.0), ("HARD", 0.5))])

    def test_NEG_no_improvement_keeps_the_legacy_4mer(self):
        ok = [True] * 16 + [False] * 4
        _, decision = calibrate.benchmark(self._rankings(ok, ok), self._ref_scores())
        self.assertEqual(decision, "KEEP_LEGACY_4MER_PRIMARY")

    def test_NEG_small_gain_inside_the_bootstrap_interval_keeps_the_legacy_4mer(self):
        leg = [True] * 15 + [False] * 5
        oth = [True] * 16 + [False] * 4
        b, decision = calibrate.benchmark(self._rankings(leg, oth), self._ref_scores())
        self.assertEqual(decision, "KEEP_LEGACY_4MER_PRIMARY")
        g = b[(b["method"] == "multik_joint") & (b["metric"] == "top1_gain_vs_legacy_j4_set")].iloc[0]
        self.assertAlmostEqual(g["value"], 0.05)
        self.assertLessEqual(g["ci_low"], 0.0)

    def test_POS_planted_improvement_is_reported(self):
        leg = [True] * 8 + [False] * 12
        oth = [True] * 20
        b, decision = calibrate.benchmark(self._rankings(leg, oth), self._ref_scores())
        self.assertEqual(decision, "MULTIK_IMPROVES_TOP1_ON_THIS_BENCHMARK:multik_joint")
        self.assertEqual(calibrate.benchmark(self._rankings(leg, oth), self._ref_scores())[1], decision)   # bootstrap is seeded

    def test_threshold_comes_from_tuning_only(self):
        rs = self._ref_scores()
        rs.loc[(rs["split"] == "test") & (rs["label_class"] == "NEG"), "score_class"] = 0.95      # test negatives move; threshold must not
        b, _ = calibrate.benchmark(self._rankings([True] * 4, [True] * 4), rs)
        r = b[(b["method"] == "legacy_j4_set")].set_index("metric")
        self.assertAlmostEqual(r.loc["threshold", "value"], 0.8)
        self.assertEqual(r.loc["false_positive_rate_neg", "value"], 1.0)

    def test_changed_matches_lists_only_changes(self):
        leg = [True, True, False]
        oth = [True, False, False]
        ch = calibrate.changed_matches(self._rankings(leg, oth))
        self.assertEqual(list(ch["query_id"]), ["q1"])
        self.assertEqual(ch["method"].iloc[0], "multik_joint")
        self.assertEqual((ch["legacy_top1"].iloc[0], ch["method_top1"].iloc[0]), ("true", "wrong"))


if __name__ == "__main__":
    unittest.main()
