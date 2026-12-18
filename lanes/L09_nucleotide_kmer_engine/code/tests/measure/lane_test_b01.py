"""Tests of the phase B0.1 rules (kweave05.b01): Wilson rule for constant indicators (F1), contrast range v4 (F3),
independence notes (F2)."""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import sufficiency3 as S3   # noqa: E402
from kweave_measure import b01 as B   # noqa: E402

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kweave_measure", "params", "FROZEN_VALIDATION_DEFINITIONS_WL58_phaseB01.json"), encoding="utf-8") as fh:
    _D = json.load(fh)
CFG = dict(_D["sufficiency"])
CFG.update({k: v for k, v in _D["contrasts"].items() if not isinstance(v, (dict, list))})
NC = _D["B0"]["near_constant"]
TH = _D["B01"]["F1_constant_indicator"]["target_halfwidth"]
G_NLR = np.array([0, 1, 2, 1, 1, 1, 2, 2, 0, 0, 0, 1, 1, 1, 1, 2, 2], float)
F_NLR = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3])


class TestWilsonRule(unittest.TestCase):
    def test_wilson_values_of_the_verifier(self):
        self.assertAlmostEqual(B.wilson(0, 13)[2], 0.114, places=3)
        self.assertAlmostEqual(B.wilson(0, 30)[2], 0.057, places=3)
        self.assertAlmostEqual(B.wilson(0, 13)[1], 3.841459 / (13 + 3.841459), places=4)
        lo, hi, _ = B.wilson(13, 13)
        self.assertAlmostEqual(1 - lo, B.wilson(0, 13)[1], places=9)          # symmetric for k = n
        lo, hi, hw = B.wilson(5, 20)
        self.assertTrue(lo < 0.25 < hi)

    def test_sixteen_units_are_needed(self):
        self.assertEqual(B.min_units_for_constant_indicator(TH), 16)
        self.assertEqual(B.constant_indicator(15, 0, TH)["status"], "INSUFFICIENT_SAMPLING")
        self.assertEqual(B.constant_indicator(16, 0, TH)["status"], "NO_DETECTABLE_VARIATION")
        self.assertEqual(B.constant_indicator(13, 13, TH)["status"], "INSUFFICIENT_SAMPLING")
        self.assertEqual(B.constant_indicator(30, 30, TH)["status"], "NO_DETECTABLE_VARIATION")

    def test_the_bound_is_written(self):
        r = B.constant_indicator(30, 0, TH)
        self.assertAlmostEqual(r["wilson_upper_bound_of_the_unobserved_state"], 0.1135, places=3)
        self.assertIn("at most 0.11", r["text"])
        r = B.constant_indicator(13, 0, TH)
        self.assertGreater(r["wilson_halfwidth"], TH)


class TestContrastRangeV4(unittest.TestCase):
    def _data(self, eff, sd, n=20, seed=1):
        Y = np.random.default_rng(seed).normal(1.0, sd, size=(17, n))
        return Y + eff * G_NLR[:, None]

    def test_strong_effect_reaches_stabilization_in_most_replicates(self):
        # a design large enough for rule v4: 4 families x 12 fish (D about 30 distinct fish, half sizes up to about 15)
        g = np.tile(np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], float), 4)
        f = np.repeat(np.arange(4), 12)
        Y = np.random.default_rng(1).normal(1.0, 0.03, size=(48, 10)) + 0.5 * g[:, None]
        r = B.contrast_range_v4(Y, g, f, np.random.default_rng(3), CFG, ["direction consistent"] * 10, n_boot=20)
        self.assertEqual(r["n_assessable"], 20)
        self.assertGreater(np.nanmean(r["share"]), 0.9)

    def test_small_design_is_limited_by_the_distinct_fish_of_a_replicate(self):
        # the real NLR A18 design (17 fish): a replicate holds about 11 distinct fish, half sizes 2 .. 5, where fewer than half of
        # the splits are identifiable at m <= 4; even a strong effect seldom meets 3 successive sizes. The range is conservative
        # by construction there; the status (from the original 17 fish) is not affected.
        Y = self._data(0.5, 0.03)
        r0 = S3.contrast_split3(Y, G_NLR, F_NLR, np.random.default_rng(2), CFG, NC, n_boot=0)
        self.assertTrue((r0["status"] == "STABLE_MEASUREMENT").all())
        r = B.contrast_range_v4(Y, G_NLR, F_NLR, np.random.default_rng(3), CFG, r0["contrast_class_A1"], n_boot=30)
        self.assertGreater(r["n_assessable"], 0)
        self.assertLess(np.nanmean(r["share"]), 0.5)
        self.assertTrue((r["p97_5"][np.isfinite(r["p97_5"])] <= 17 // 2).all())

    def test_noise_does_not_reach_stabilization(self):
        Y = self._data(0.0, 0.15, n=100)
        r0 = S3.contrast_split3(Y, G_NLR, F_NLR, np.random.default_rng(2), CFG, NC, n_boot=0)
        r = B.contrast_range_v4(Y, G_NLR, F_NLR, np.random.default_rng(3), CFG, r0["contrast_class_A1"], n_boot=20)
        self.assertLess(np.nanmean(r["share"]), 0.05)

    def test_undetermined_class_never_stabilizes(self):
        Y = self._data(0.5, 0.03, n=5)
        r = B.contrast_range_v4(Y, G_NLR, F_NLR, np.random.default_rng(3), CFG, ["direction not determined"] * 5, n_boot=10)
        self.assertTrue((r["share"] == 0).all())

    def test_halves_hold_only_fish_of_positive_multiplicity(self):
        rng = np.random.default_rng(4)
        mult = np.array([2, 0, 1, 0, 0, 3, 1, 1, 0, 2, 1, 0, 1, 1, 0, 1, 1], float)
        order = S3._orders_positive_first(rng, mult, 50)
        rank = np.argsort(order, axis=1)
        D = int((mult > 0).sum())
        for m in range(2, D // 2 + 1):
            inhalf = rank < 2 * m
            self.assertTrue((mult[None, :].repeat(50, 0)[inhalf] > 0).all())

    def test_too_few_distinct_fish_is_not_assessable(self):
        # 2 informative families of 4 fish: D <= 8, at most the half sizes 2, 3, 4 and often fewer
        g = np.array([0, 0, 1, 1, 0, 0, 1, 1], float)
        f = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        Y = np.random.default_rng(5).normal(1, 0.05, (8, 3)) + 0.5 * g[:, None]
        r = B.contrast_range_v4(Y, g, f, np.random.default_rng(6), CFG, ["direction consistent"] * 3, n_boot=30)
        self.assertLess(r["n_assessable"], 30)


class TestNotes(unittest.TestCase):
    def test_union_block_and_remainder_segment(self):
        self.assertTrue(B.independence_note(False, False, False, "of the block", "U", "panel_inclusive_k31").startswith("union of B1 and B2: listed, not counted"))
        self.assertTrue(B.independence_note(False, True, False, "composite_k31", "B1", "remainder_segment_k31").startswith("subset of the composite record words"))
        self.assertTrue(B.independence_note(False, True, False, "copy_k31", "B1", "copy_k51").startswith("NOT a block primary"))
        self.assertIn("mapped CDS depth", B.HISTORICAL_WORDING["five"])
        self.assertNotIn("depth", B.HISTORICAL_WORDING["four"])


if __name__ == "__main__":
    unittest.main()
