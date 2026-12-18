"""Unit tests of kweave03.sufficiency on synthetic data (no lane file is read)."""
import math
import os
import sys
import unittest

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import sufficiency as S  # noqa: E402

CFG = dict(k_successive_increments=3, recovery_common_min=0.95, common_min_share=0.10, new_state_rate_max_per_fish=0.25,
           new_state_rate_max_per_family=1.0, sample_coverage_min=0.95, extrapolation_factor=2.0, share_of_resamples_min=0.95,
           min_units_for_estimate=3, low_dosage_cut=0.25, mean_change_rel_tolerance=0.05, mean_change_abs_tolerance_low_dosage=0.0125,
           ci_halfwidth_rel_target=0.10, ci_halfwidth_abs_target_low_dosage=0.025, frequency_change_abs_tolerance=0.05,
           frequency_ci_halfwidth_abs_target=0.10, effect_tolerance_abs=0.10, direction_consistency_min=0.95,
           contrast_bootstrap_resamples=400, contrast_nested_resamples=200, contrast_min_informative_families=2)


class TestSeeds(unittest.TestCase):
    def test_seed_depends_on_key_only(self):
        a, ka, ha = S.seed_for(1, "x", "y")
        b, kb, hb = S.seed_for(1, "x", "y")
        c, _, hc = S.seed_for(1, "x", "z")
        self.assertEqual(a, b)
        self.assertNotEqual(ha, hc)
        r1 = S.rng_for(1, "x", "y")[0].random(3)
        r2 = S.rng_for(1, "x", "y")[0].random(3)
        self.assertTrue((r1 == r2).all())

    def test_nested_orders_are_permutations(self):
        o = S.nested_orders(np.random.default_rng(0), 7, 50)
        self.assertTrue((np.sort(o, axis=1) == np.arange(7)).all())
        self.assertEqual(len(S.all_orders(4)), 24)


class TestSustained(unittest.TestCase):
    def test_first_crossing_does_not_count(self):
        self.assertIsNone(S.first_sustained([True, False, False, True, True], 3))      # last run too short
        self.assertEqual(S.first_sustained([True, False, True, True, True], 3), 2)     # the early crossing is ignored
        self.assertIsNone(S.first_sustained([True, True, True, False], 3))             # not sustained to the end
        self.assertEqual(S.first_sustained([True] * 5, 3), 0)


class TestDiscovery(unittest.TestCase):
    def test_rarefaction_analytic_matches_monte_carlo_and_ends(self):
        rng = np.random.default_rng(1)
        I = rng.random((12, 20)) < 0.3
        Y = I.sum(0)
        e = S.rarefaction_expected(Y[Y > 0], 12)
        self.assertAlmostEqual(e[12], (Y > 0).sum())
        self.assertAlmostEqual(e[1], I.sum() / 12)
        Sn, new, rep = S.accumulation(I[:, Y > 0], S.nested_orders(rng, 12, 4000))
        self.assertTrue(np.allclose(Sn.mean(0), e[1:], atol=0.15))
        self.assertTrue((new.sum(1) == (Y > 0).sum()).all())                 # every item is discovered exactly once
        self.assertTrue(((new + rep).sum(1) == I.sum()).all())               # new + repeat = all observations

    def test_chao2_hand_case(self):
        # 10 units; items seen in 1,1,1,2,2,5 units: Q1 3, Q2 2, U 12
        c = S.chao2([1, 1, 1, 2, 2, 5], 10)
        self.assertEqual((c["S_obs"], c["Q1"], c["Q2"], c["U"]), (6, 3, 2, 12))
        self.assertAlmostEqual(c["Q0_hat"], 0.9 * 3 * 2 / (2 * 3))
        self.assertAlmostEqual(c["coverage"], 1 - (3 / 12) * (9 * 3 / (9 * 3 + 4)))
        self.assertAlmostEqual(S.chao2_extrapolate(c, 10, 0), 6.0)
        self.assertLess(S.chao2_extrapolate(c, 10, 1000), c["S_chao2"] + 1e-9)
        self.assertEqual(S.chao2([3, 4, 9], 10)["coverage"], 1.0)

    def test_saturated_set_is_stabilized_and_open_set_is_not(self):
        rng = np.random.default_rng(2)
        N = 30
        I = np.zeros((N, 4), bool)
        I[:, 0] = True
        I[::2, 1] = True
        I[1::2, 2] = True
        I[::3, 3] = True
        rows, s = S.discovery(I, S.nested_orders(rng, N, 300), CFG)
        self.assertEqual(s["status"], "EMPIRICALLY_STABILIZED")
        self.assertLessEqual(s["minimum_units"], 15)
        I2 = np.eye(N, dtype=bool)                                           # every fish carries its own state
        rows, s2 = S.discovery(I2, S.nested_orders(rng, N, 300), CFG)
        self.assertEqual(s2["status"], "INSUFFICIENT_SAMPLING")
        self.assertEqual(s2["singletons_Q1"], N)
        rows, s3 = S.discovery(np.zeros((N, 3), bool), S.nested_orders(rng, N, 10), CFG)
        self.assertEqual(s3["status"], "NON_IDENTIFIABLE")

    def test_new_and_repeat_are_separate_columns(self):
        rng = np.random.default_rng(3)
        I = np.ones((10, 2), bool)
        rows, s = S.discovery(I, S.nested_orders(rng, 10, 50), CFG)
        self.assertEqual(rows[0]["new_states_at_this_increment_mean"], 2.0)
        self.assertEqual(rows[0]["repeat_observations_of_known_states_mean"], 0.0)
        self.assertEqual(rows[5]["new_states_at_this_increment_mean"], 0.0)
        self.assertEqual(rows[5]["repeat_observations_of_known_states_mean"], 2.0)


class TestValueStabilization(unittest.TestCase):
    def test_tight_values_stabilize_noisy_do_not(self):
        rng = np.random.default_rng(4)
        x = 1.0 + 0.03 * rng.standard_normal(30)
        rows, s = S.value_stabilization(x, S.nested_orders(rng, 30, 300), CFG)
        self.assertEqual(s["status"], "EMPIRICALLY_STABILIZED")
        self.assertLessEqual(s["minimum_units"], 10)
        y = 1.0 + 0.6 * rng.standard_normal(30)
        rows, s2 = S.value_stabilization(y, S.nested_orders(rng, 30, 300), CFG)
        self.assertIn(s2["status"], ("MODEL_EXTRAPOLATION", "INSUFFICIENT_SAMPLING"))
        self.assertNotEqual(s2["status"], "EMPIRICALLY_STABILIZED")

    def test_zero_dosage_uses_absolute_rule(self):
        rng = np.random.default_rng(5)
        x = np.abs(0.004 * rng.standard_normal(30))                         # near zero: a relative rule would never pass
        rows, s = S.value_stabilization(x, S.nested_orders(rng, 30, 200), CFG)
        self.assertEqual(s["status"], "EMPIRICALLY_STABILIZED")
        z = np.zeros(30)
        rows, s0 = S.value_stabilization(z, S.nested_orders(rng, 30, 50), CFG)
        self.assertEqual(s0["status"], "EMPIRICALLY_STABILIZED")

    def test_too_few_units(self):
        rows, s = S.value_stabilization(np.array([1.0, 1.1]), S.all_orders(2), CFG)
        self.assertEqual(s["status"], "NON_IDENTIFIABLE")

    def test_three_units_cannot_be_empirically_stabilized(self):
        rows, s = S.value_stabilization(np.array([1.0, 1.0, 1.0]), S.all_orders(3), CFG)
        self.assertNotEqual(s["status"], "EMPIRICALLY_STABILIZED")          # only 2 increments exist (n = 2, 3)

    def test_frequency_wilson(self):
        rng = np.random.default_rng(6)
        b = (rng.random(30) < 0.5).astype(float)
        rows, s = S.value_stabilization(b, S.nested_orders(rng, 30, 200), CFG, kind="frequency")
        self.assertNotEqual(s["status"], "EMPIRICALLY_STABILIZED")          # Wilson half-width at n 30, p 0.5 is about 0.17
        self.assertAlmostEqual(float(S._wilson_half(0.5, 30)), 1.959964 * math.sqrt(0.25 / 30 + 1.959964 ** 2 / 3600) / (1 + 1.959964 ** 2 / 30), places=6)


class TestDesigns(unittest.TestCase):
    def setUp(self):
        self.fam = {"F1": list(range(0, 7)), "F3": list(range(7, 13)), "F2": list(range(13, 16))}

    def test_only_existing_cells(self):
        cells = S.design_cells(self.fam, "balanced")
        keys = {(c["n_groups"], c["units_per_group"]) for c in cells}
        self.assertIn((3, 3), keys)
        self.assertNotIn((3, 4), keys)                                       # F2 has 3 fish: no 3 families x 4 fish
        self.assertIn((2, 6), keys)
        self.assertNotIn((2, 7), keys)
        c = [c for c in cells if (c["n_groups"], c["units_per_group"]) == (3, 3)][0]
        self.assertEqual(c["n_distinct_samples"], math.comb(7, 3) * math.comb(6, 3) * 1)

    def test_draw_respects_cell(self):
        rng = np.random.default_rng(7)
        cells = S.design_cells(self.fam, "balanced")
        c = [c for c in cells if (c["n_groups"], c["units_per_group"]) == (2, 5)][0]
        for _ in range(20):
            idx = S.draw_cell(rng, c, self.fam)
            self.assertEqual(len(idx), 10)
            self.assertEqual(len(set(idx)), 10)
            self.assertTrue(all(i < 13 for i in idx))                        # F2 cannot give 5 fish

    def test_strata_cells_need_two_strata(self):
        strata = {"F10": {"1": [0, 1], "2": [2, 3]}, "F2": {"0": [4], "1": [5], "2": [6]}, "F1": {"0": [7, 8, 9]}}
        cells = S.design_cells(None, "within_group_strata", strata)
        keys = {(c["n_groups"], c["units_per_group"]) for c in cells}
        self.assertEqual(keys, {(1, 1), (2, 1), (1, 2)})                     # F1 has one stratum: never used; m = 2 only in F10
        c = [c for c in cells if (c["n_groups"], c["units_per_group"]) == (1, 2)][0]
        self.assertEqual(c["feasible_groups"], ["F10"])
        idx = S.draw_cell(np.random.default_rng(0), c, None, strata)
        self.assertEqual(sorted(idx.tolist()), [0, 1, 2, 3])


class TestContrast(unittest.TestCase):
    def _data(self, effect, noise, seed=8):
        rng = np.random.default_rng(seed)
        fam = np.repeat(np.arange(5), 6)
        g = np.tile([0, 0, 1, 1, 2, 2], 5).astype(float)
        fe = rng.standard_normal(5)[fam] * 2.0                               # large family effects must not leak into the slope
        Y = (fe + effect * g + noise * rng.standard_normal(30))[:, None]
        return Y, g, fam

    def test_slope_recovers_within_family_effect(self):
        Y, g, fam = self._data(0.3, 0.0)
        b, ssg, ninf = S.slope_weighted(np.ones((1, 30)), Y, g, fam)
        self.assertAlmostEqual(float(b[0, 0]), 0.3, places=8)
        self.assertEqual(int(ninf[0]), 5)

    def test_family_without_variation_is_not_informative(self):
        Y, g, fam = self._data(0.3, 0.0)
        g2 = g.copy()
        g2[fam == 0] = 0
        b, ssg, ninf = S.slope_weighted(np.ones((1, 30)), Y, g2, fam)
        self.assertEqual(int(ninf[0]), 4)
        b, ssg, ninf = S.slope_weighted(np.ones((1, 30)), Y, np.zeros(30), fam)
        self.assertTrue(np.isnan(b[0, 0]))

    def test_strong_effect_stabilizes_null_within_tolerance_noisy_not(self):
        Y, g, fam = self._data(0.5, 0.05)
        res, rows = S.contrast_stability(Y, g, fam, np.random.default_rng(9), CFG)
        ro = [(r["n_fish"], r["share_identifiable"], r["direction_consistency"][0], r["change_p95"][0]) for r in rows]
        st, n, why = S.contrast_status(res["effect"][0], res["boot_lo"][0], res["boot_hi"][0], res["boot_direction_consistency"][0],
                                       res["family_drop_sign_flip"][0], res["family_drop_max_abs_change"][0], res["n_informative_families"],
                                       res["n_informative_fish"], ro, CFG)
        self.assertEqual(st, "EMPIRICALLY_STABILIZED")
        # (phase A.1, verify-defeat F2 / F12) the assertion that a near-constant target is EMPIRICALLY_STABILIZED was removed:
        # the phase A status functions are superseded by kweave03.sufficiency2 (tests in test_sufficiency2.py)
        Y, g, fam = self._data(0.1, 1.5)
        res, rows = S.contrast_stability(Y, g, fam, np.random.default_rng(9), CFG)
        ro = [(r["n_fish"], r["share_identifiable"], r["direction_consistency"][0], r["change_p95"][0]) for r in rows]
        st, n, why = S.contrast_status(res["effect"][0], res["boot_lo"][0], res["boot_hi"][0], res["boot_direction_consistency"][0],
                                       res["family_drop_sign_flip"][0], res["family_drop_max_abs_change"][0], res["n_informative_families"],
                                       res["n_informative_fish"], ro, CFG)
        self.assertNotEqual(st, "EMPIRICALLY_STABILIZED")

    def test_single_informative_family_is_non_identifiable(self):
        Y, g, fam = self._data(0.5, 0.05)
        g2 = np.where(fam == 0, g, 0.0)
        res, rows = S.contrast_stability(Y, g2, fam, np.random.default_rng(9), CFG)
        self.assertEqual(res["n_informative_families"], 1)
        st, n, why = S.contrast_status(res["effect"][0], res["boot_lo"][0], res["boot_hi"][0], 1.0, False, float("nan"), 1, 6, [], CFG)
        self.assertEqual(st, "NON_IDENTIFIABLE")


if __name__ == "__main__":
    unittest.main()
