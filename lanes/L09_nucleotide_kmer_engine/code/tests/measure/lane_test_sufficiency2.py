"""Tests of the phase A.1 rules (kweave03.sufficiency2): noise false positives, tail safeguard, zero variance, model
values, Chao2 forms, common design reference."""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import sufficiency as S   # noqa: E402
from kweave_measure import sufficiency2 as S2   # noqa: E402

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kweave_measure", "params", "FROZEN_VALIDATION_DEFINITIONS_WL58_phaseA1.json"), encoding="utf-8") as fh:
    _D = json.load(fh)
CFG = dict(_D["sufficiency"])
CFG.update({k: v for k, v in _D["contrasts"].items() if not isinstance(v, (dict, list))})
# the real NLR A18 design: 17 informative fish, F2 1/1/1, F5 3/2, F6 3/2, F10 2/2 (arrangement dose)
G_NLR = np.array([0, 1, 2, 1, 1, 1, 2, 2, 0, 0, 0, 1, 1, 1, 1, 2, 2], float)
F_NLR = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3])


class TestContrastNoise(unittest.TestCase):
    def test_pure_noise_is_not_called_a_directional_effect(self):
        for sd in (0.1, 0.15, 0.3):
            Y = np.random.default_rng(int(sd * 1000)).normal(1.0, sd, size=(17, 200))
            r = S2.contrast_split(Y, G_NLR, F_NLR, np.random.default_rng(5), CFG, n_boot=0)
            es = r["status"] == "EMPIRICALLY_STABILIZED"
            fp = float((es & (r["contrast_class"] == "direction consistent")).mean())
            self.assertLessEqual(fp, 0.05, f"sd {sd}: {fp}")
            self.assertEqual(int((es & (r["contrast_class"] == "direction not determined")).sum()), 0)

    def test_strong_effect_is_found(self):
        rng = np.random.default_rng(3)
        Y = 1.0 + 0.5 * G_NLR[:, None] + rng.normal(0, 0.05, size=(17, 100)) + rng.normal(0, 0.3, size=4)[F_NLR][:, None]
        r = S2.contrast_split(Y, G_NLR, F_NLR, np.random.default_rng(6), CFG, n_boot=0)
        es = (r["status"] == "EMPIRICALLY_STABILIZED") & (r["contrast_class"] == "direction consistent")
        self.assertGreaterEqual(float(es.mean()), 0.8)

    def test_zero_variance_is_non_identifiable(self):
        Y = np.ones((17, 3))
        Y[:, 1] = 0.0
        Y[:, 2] = np.array([0.2, 0.5, 0.9, 1.4])[F_NLR]          # differs between families only
        r = S2.contrast_split(Y, G_NLR, F_NLR, np.random.default_rng(7), CFG, n_boot=0)
        self.assertTrue((r["status"] == "NON_IDENTIFIABLE").all())
        self.assertTrue(r["zero_variance"].all())

    def test_nan_bootstrap_replicates_are_excluded_consistently(self):
        Y = 1.0 + 0.5 * G_NLR[:, None] + np.random.default_rng(1).normal(0, 0.05, size=(17, 2))
        r = S2.contrast_split(Y, G_NLR, F_NLR, np.random.default_rng(8), CFG, n_boot=0)
        self.assertTrue(0 < r["boot_share_identifiable"] <= 1)
        self.assertTrue((r["boot_direction_consistency"] >= 0.99).all())          # not diluted by non-identifiable replicates

    def test_largest_half_never_exceeds_half_of_the_informative_fish(self):
        Y = np.random.default_rng(2).normal(1, 0.2, size=(17, 2))
        r = S2.contrast_split(Y, G_NLR, F_NLR, np.random.default_rng(9), CFG, n_boot=0)
        self.assertEqual(max(s[0] for s in r["split"]), 8)
        self.assertEqual(r["largest_informative_half"], 8)


class TestTail(unittest.TestCase):
    def test_informative_sizes(self):
        self.assertEqual(S2.informative_sizes(30), list(range(2, 16)))
        self.assertEqual(S2.informative_sizes(6), [2, 3])
        self.assertEqual(S2.informative_sizes(3), [])

    def test_value_rows_stop_at_half(self):
        x = np.random.default_rng(0).normal(1, 0.02, 30)
        rows, s = S2.value_split(x, np.random.default_rng(1), CFG, "dosage", n_boot=5)
        self.assertEqual(max(r["n_units"] for r in rows), 15)
        self.assertEqual(s["largest_informative_n"], 15)
        self.assertEqual(s["status"], "EMPIRICALLY_STABILIZED")
        self.assertLessEqual(s["minimum_units"], 15)

    def test_noisy_values_are_not_stabilized_and_model_inside_sample_is_insufficient(self):
        x = np.random.default_rng(0).normal(1, 0.25, 30)          # split model: 2 (1.96 * 0.25 / 0.1)^2 = 48
        rows, s = S2.value_split(x, np.random.default_rng(1), CFG, "dosage", n_boot=5)
        self.assertIn(s["status"], ("MODEL_EXTRAPOLATION", "INSUFFICIENT_SAMPLING"))
        if s["status"] == "MODEL_EXTRAPOLATION":
            self.assertGreater(s["minimum_units"], 30)
        x = np.random.default_rng(0).normal(1, 0.16, 30)          # model value near 20: inside the sample
        rows, s = S2.value_split(x, np.random.default_rng(1), CFG, "dosage", n_boot=0)
        if s["status"] != "EMPIRICALLY_STABILIZED":
            self.assertTrue(s["status"] == "INSUFFICIENT_SAMPLING" or s["minimum_units"] > 30)

    def test_model_status_rule(self):
        self.assertEqual(S2.model_status(10, 30, 15, 2.0, "m")[0], "INSUFFICIENT_SAMPLING")
        self.assertEqual(S2.model_status(30, 30, 15, 2.0, "m")[0], "INSUFFICIENT_SAMPLING")          # phase A wrote MODEL_EXTRAPOLATION 30
        self.assertEqual(S2.model_status(31, 30, 15, 2.0, "m")[0], "MODEL_EXTRAPOLATION")
        self.assertEqual(S2.model_status(None, 30, 15, 2.0, "m")[0], "INSUFFICIENT_SAMPLING")

    def test_too_few_units_for_an_empirical_judgement(self):
        rows, s = S2.value_split(np.array([1.0, 1.0, 1.01, 0.99, 1.0, 1.0]), np.random.default_rng(1), CFG, "dosage")
        self.assertNotEqual(s["status"], "EMPIRICALLY_STABILIZED")          # sizes 2 and 3 only
        self.assertEqual(s["n_informative_sizes"], 2)

    def test_no_variation_flag_is_in_the_row(self):
        rows, s = S2.value_split(np.zeros(30), np.random.default_rng(1), CFG, "frequency", n_boot=3)
        self.assertTrue(s["no_variation_among_observed_units"])
        self.assertIn("trivial", s["reason"])

    def test_discovery_tail_tautology_is_gone(self):
        # 30 units, 60 states each seen in exactly 3 units: phase A's expected recovery of common states is exactly 1 at
        # n = 28..30 by construction; two disjoint halves of 15 do not recover each other's states
        rng = np.random.default_rng(4)
        I = np.zeros((30, 60), bool)
        for j in range(60):
            I[rng.choice(30, 3, replace=False), j] = True
        exp = S.rarefaction_expected(I.sum(0), 30)
        self.assertAlmostEqual(exp[28] / 60, 1.0)
        rows, s = S2.discovery_split(I, np.random.default_rng(5), CFG, "fish", n_boot=3)
        self.assertEqual(max(r["n_units"] for r in rows), 15)
        self.assertNotEqual(s["status"], "EMPIRICALLY_STABILIZED")
        self.assertLess(rows[-1]["split_cross_coverage_mean"], 0.95)

    def test_saturated_discovery_is_stabilized(self):
        I = np.random.default_rng(6).random((30, 12)) < 0.8
        rows, s = S2.discovery_split(I, np.random.default_rng(7), CFG, "fish", n_boot=3)
        self.assertEqual(s["status"], "EMPIRICALLY_STABILIZED")


class TestChao2Forms(unittest.TestCase):
    def test_classic_form_when_doubletons_exist(self):
        Y = np.array([1] * 4 + [2] * 2 + [5] * 4)
        c = S2.chao2_inext(Y, 10)
        self.assertAlmostEqual(c["S_chao2"], 10 + 0.9 * 16 / 4)                    # published classic formula, hand value 13.6
        self.assertAlmostEqual(c["S_chao2_bias_corrected"], 10 + 0.9 * 4 * 3 / 6)  # phase A value 11.8

    def test_bias_corrected_form_without_doubletons(self):
        c = S2.chao2_inext(np.array([1, 1, 1, 4, 4, 4, 4, 4, 4, 4]), 10)
        self.assertAlmostEqual(c["S_chao2"], 10 + 0.9 * 3 * 2 / 2)

    def test_values_recomputed_independently_by_the_verifier(self):
        # verify-defeat F6 (independent script): TRIM absent-set configurations S 12, Q1 8, Q2 2, N 30 -> 21.0 vs 27.5;
        # CTL S 16, Q1 12, Q2 3 -> 32.0 vs 39.2
        c = S2.chao2_inext(np.array([1] * 8 + [2] * 2 + [9, 9]), 30)
        self.assertAlmostEqual(round(c["S_chao2"], 1), 27.5)
        self.assertAlmostEqual(round(c["S_chao2_bias_corrected"], 1), 21.0)
        c = S2.chao2_inext(np.array([1] * 12 + [2] * 3 + [9]), 30)
        self.assertAlmostEqual(round(c["S_chao2"], 1), 39.2)
        self.assertAlmostEqual(c["S_chao2_bias_corrected"], 32.0, delta=0.06)          # 31.95

    def test_coverage_interpolation_and_extrapolation_meet_and_rise(self):
        Y = np.array([1] * 5 + [2] * 3 + [6] * 8)
        c = [S2.coverage_at(Y, 20, n) for n in (5, 19, 20, 21, 40)]
        self.assertTrue(all(b >= a - 1e-9 for a, b in zip(c, c[1:])))
        self.assertAlmostEqual(c[2], S.chao2(Y, 20)["coverage"], places=6)


class TestDesignReference(unittest.TestCase):
    def test_common_reference_is_the_mean_over_all_units(self):
        X = np.random.default_rng(0).normal(1, 0.3, (30, 4))
        X[0, 0] = np.nan
        ref = S2.common_reference(X)
        self.assertAlmostEqual(ref[1], X[:, 1].mean())
        self.assertAlmostEqual(ref[0], np.nanmean(X[:, 0]))

    def test_family_census_cell_is_not_closer_by_construction(self):
        # 2 families x 6 fish out of families of 7 and 6: near-census of two families; against the 30-fish mean its sample
        # means sit at the two-family mean, far from the cohort mean when families differ
        fam = np.repeat(np.arange(6), [7, 6, 4, 3, 5, 5])
        X = (np.array([0.5, 0.6, 1.0, 1.2, 1.4, 1.5])[fam] + np.random.default_rng(1).normal(0, 0.01, 30))[:, None]
        ref = S2.common_reference(X)
        groups = {f: np.where(fam == f)[0].tolist() for f in range(6)}
        cell = [c for c in S.design_cells(groups, "balanced") if c["n_groups"] == 2 and c["units_per_group"] == 6][0]
        self.assertTrue(S2.near_census(cell["n_distinct_samples"], 200))
        rng = np.random.default_rng(2)
        means = np.array([X[S.draw_cell(rng, cell, groups)].mean() for _ in range(50)])
        self.assertGreater(np.abs(means - ref[0]).min(), 0.3)

    def test_near_census_flag(self):
        self.assertTrue(S2.near_census(7, 200))
        self.assertFalse(S2.near_census(567000, 200))


if __name__ == "__main__":
    unittest.main()
