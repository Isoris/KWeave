"""Tests of dev/calibration (mechanism classifier per low call). Synthetic cells only; POS- = planted answer, NEG- = must refuse.
Run from the repository folder: python -B -m unittest discover -s dev/calibration/tests -t dev/calibration/tests  (about 10 s)
"""
import os
import sys
import time
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # <repo>/dev
from calibration import reasons as R, states as S  # noqa: E402


def cell(**kw):
    """One observation row with neutral defaults (UNRESOLVED_MECHANISM unless changed)."""
    base = dict(fish_id="CGA001", target_id="NWP:0000001", copy_id="Gar:LOC1", cluster_id="OG1|Gar|C_gar_LG01|1",
                found=0.05, dosage=0.10, pattern_class="unresolved_heterogeneous", mac_recovery="not_recovered",
                depth_class="intermediate", inheritance="not_testable", fish_quality_flag="ok", locus_vs_fish="locus_effect",
                deletion_support="no_call", a2_support="supported", c2_support="supported", copy_low_fish=10.0,
                a3_p_low_ctrl=1e-6, a3_p_low_sampling=1e-8, a2_expected_low_upper95_per_cell=1e-4, unique_word_share=0.9,
                c2_p_ge1_technical=0.1, d1_correspondence_state="not_available")
    base.update(kw)
    return base


def frame(rows):
    df = pd.DataFrame(rows)
    df["fish_id"] = ["CGA%03d" % i for i in range(len(df))]
    return df


class TestStates(unittest.TestCase):
    def test_pos_one_cell_per_state(self):
        rows = [
            cell(deletion_support="supported_hom"),                                                   # DELETION_SUPPORTED
            cell(deletion_support="supported_het", pattern_class="a_uniform_near_zero"),               # DELETION_SUPPORTED (het, compatible)
            cell(pattern_class="b_subset_regions", inheritance="yes"),                                 # DIVERGED_INHERITED
            cell(pattern_class="a_uniform_near_zero", depth_class="unique_reads_present", inheritance="yes"),  # DIVERGED_INHERITED
            cell(a2_support="insufficient"),                                                           # INSUFFICIENT
            cell(pattern_class="unresolved_few_reference_fish"),                                       # INSUFFICIENT
            cell(fish_quality_flag="coverage_problem", pattern_class="a_proportional_reduced"),        # TECHNICAL
            cell(a3_p_low_ctrl=0.02),                                                                  # TECHNICAL
            cell(unique_word_share=0.3),                                                               # PARALOGUE_AMBIGUOUS
            cell(),                                                                                    # UNRESOLVED
            cell(pattern_class="a_proportional_reduced", inheritance="yes"),                           # UNRESOLVED (heritable dosage reduction, no breakpoint)
        ]
        want = ["DELETION_SUPPORTED", "DELETION_SUPPORTED", "DIVERGED_INHERITED", "DIVERGED_INHERITED", "INSUFFICIENT_CALIBRATION_SUPPORT",
                "INSUFFICIENT_CALIBRATION_SUPPORT", "NOT_DETECTED_TECHNICAL", "NOT_DETECTED_TECHNICAL", "PARALOGUE_AMBIGUOUS",
                "UNRESOLVED_MECHANISM", "UNRESOLVED_MECHANISM"]
        res = S.assign_states(frame(rows))
        self.assertEqual(list(res.state), want)
        self.assertTrue(set(res.state) <= set(S.STATES))

    def test_neg_het_deletion_with_proportional_pattern_is_not_deletion_supported(self):
        res = S.assign_states(frame([cell(deletion_support="supported_het", pattern_class="a_proportional_reduced")]))
        self.assertEqual(res.state.iloc[0], "UNRESOLVED_MECHANISM")
        self.assertIn("R01", res.reason_rules.iloc[0])            # the reason is still listed, with the het caveat
        self.assertIn("het explains dosage 0.5", res.candidate_reasons.iloc[0])

    def test_neg_subset_pattern_never_technical(self):
        res = S.assign_states(frame([cell(fish_quality_flag="coverage_problem", pattern_class="b_subset_regions")]))
        self.assertNotEqual(res.state.iloc[0], "NOT_DETECTED_TECHNICAL")
        self.assertIn("R08", res.reason_rules.iloc[0])

    def test_neg_inherited_never_technical(self):
        res = S.assign_states(frame([cell(fish_quality_flag="coverage_problem", pattern_class="a_proportional_reduced", inheritance="yes")]))
        self.assertNotEqual(res.state.iloc[0], "NOT_DETECTED_TECHNICAL")

    def test_neg_mac_recovered_blocks_diverged(self):
        res = S.assign_states(frame([cell(pattern_class="b_subset_regions", inheritance="yes", mac_recovery="recovered")]))
        self.assertNotEqual(res.state.iloc[0], "DIVERGED_INHERITED")
        self.assertIn("R07", res.reason_rules.iloc[0])

    def test_priority_deletion_over_inherited_over_insufficient(self):
        res = S.assign_states(frame([cell(deletion_support="supported_hom", pattern_class="b_subset_regions", inheritance="yes", a2_support="insufficient"),
                                     cell(pattern_class="b_subset_regions", inheritance="yes", a2_support="insufficient")]))
        self.assertEqual(list(res.state), ["DELETION_SUPPORTED", "DIVERGED_INHERITED"])

    def test_paralogue_excludes_proportional_and_reads_missing(self):
        res = S.assign_states(frame([cell(unique_word_share=0.3, pattern_class="a_proportional_reduced"),
                                     cell(unique_word_share=0.3, pattern_class="a_uniform_near_zero", depth_class="reads_missing")]))
        self.assertEqual(list(res.state), ["UNRESOLVED_MECHANISM", "UNRESOLVED_MECHANISM"])
        self.assertIn("R05", res.reason_rules.iloc[1])

    def test_wording_never_absent_or_lost(self):
        res = S.assign_states(frame([cell(**k) for k in [dict(), dict(deletion_support="supported_hom"), dict(pattern_class="b_subset_regions", inheritance="yes"),
                                                       dict(mac_recovery="recovered"), dict(unique_word_share=0.1), dict(fish_quality_flag="burden_outlier")]]))
        for col in ("state", "state_reason", "candidate_reasons", "not_testable_reasons"):
            low = res[col].astype(str).str.lower()
            for w in R.FORBIDDEN_WORDS:
                self.assertFalse(low.str.contains(w, regex=False).any(), (col, w))
        self.assertFalse(any(w in " ".join(S.STATES).lower() for w in ("absent", "lost")))


class TestReasons(unittest.TestCase):
    def test_reasons_ordered_by_strength_and_unresolved_fallback(self):
        res = R.candidate_reasons(frame([cell(deletion_support="supported_hom", pattern_class="b_subset_regions", found=0.18, unique_word_share=0.2),
                                         cell(pattern_class="unresolved_heterogeneous", found=0.19)]))
        ids = res.reason_rules.iloc[0].split(",")
        self.assertEqual(ids[0], "R01")                           # supported first
        self.assertLess(ids.index("R03"), ids.index("R11"))      # candidate before uncalibrated
        self.assertEqual(ids[-1], "R13")                          # informational last
        self.assertTrue(res.mechanism_found.iloc[0])
        self.assertEqual(res.reason_rules.iloc[1].split(",")[0], "R99")
        self.assertFalse(res.mechanism_found.iloc[1])
        self.assertIn("missing input", res.not_testable_reasons.iloc[0])

    def test_neg_vocabulary_refused(self):
        with self.assertRaises(ValueError):
            R.validate(frame([cell(pattern_class="subset loss")]))
        with self.assertRaises(ValueError):
            R.validate(frame([cell()]).drop(columns=["deletion_support"]))
        df = frame([cell(), cell()]); df["fish_id"] = "CGA001"
        with self.assertRaises(ValueError):
            R.validate(df)

    def test_rule_table_matches_code(self):
        T = S.rules_table()
        self.assertEqual(list(T[T.kind == "state"].output), list(S.STATES))
        self.assertEqual(set(T[T.kind == "reason"].rule_id), {r["id"] for r in R.REASON_RULES} | {"R99"})
        self.assertTrue((T.maturity == "[EXPERIMENTAL]").all())
        self.assertTrue(T.condition.str.len().gt(5).all())

    def test_nan_numeric_is_not_evidence(self):
        res = S.assign_states(frame([cell(a3_p_low_ctrl=np.nan, a3_p_low_sampling=np.nan, unique_word_share=np.nan, c2_p_ge1_technical=np.nan)]))
        self.assertEqual(res.state.iloc[0], "UNRESOLVED_MECHANISM")
        self.assertNotIn("R09", res.reason_rules.iloc[0]); self.assertNotIn("R11", res.reason_rules.iloc[0])


class TestNull(unittest.TestCase):
    def test_null_reproducible_and_marginals_kept(self):
        rng = np.random.default_rng(1)
        rows = []
        for i in range(300):
            rows.append(cell(pattern_class=rng.choice(R.VOCAB["pattern_class"][:4]), inheritance=rng.choice(["yes", "no", "not_testable"]),
                             deletion_support=rng.choice(["supported_hom", "no_call", "no_call", "no_call"]), unique_word_share=float(rng.uniform(0.3, 1.0))))
        df = frame(rows)
        t = time.time()
        a = S.shuffle_null(df, n_rep=20, seed=5); b = S.shuffle_null(df, n_rep=20, seed=5)
        self.assertLess(time.time() - t, 60)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(int(a[a.subset == "all"].observed.sum()), 300)
        self.assertAlmostEqual(float(a[a.subset == "all"].null_mean.sum()), 300.0, places=6)
        # a planted joint signal: inherited cells all carry the subset pattern -> DIVERGED_INHERITED above the null
        df2 = df.copy(); df2.loc[df2.inheritance == "yes", "pattern_class"] = "b_subset_regions"; df2.loc[df2.inheritance == "yes", "deletion_support"] = "no_call"
        n2 = S.shuffle_null(df2, n_rep=30, seed=5).set_index(["subset", "state"])
        self.assertGreater(n2.loc[("all", "DIVERGED_INHERITED"), "observed"], n2.loc[("all", "DIVERGED_INHERITED"), "null_p97.5"])


if __name__ == "__main__":
    unittest.main()
