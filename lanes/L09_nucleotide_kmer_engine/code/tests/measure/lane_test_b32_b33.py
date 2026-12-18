"""Tests of phase B3.2 (kweave06.b32: independence-grouping null, weighted bootstrap, seed-noise description) and of
phase B3.3 (kweave07.empirical: empirical sampling sufficiency). Synthetic data only."""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import sufficiency3 as S3   # noqa: E402
from kweave_measure import phaseb as PB   # noqa: E402
from kweave_measure import b32 as F   # noqa: E402
from kweave_measure import empirical as E   # noqa: E402

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kweave_measure", "params", "FROZEN_VALIDATION_DEFINITIONS_WL58_phaseB33.json"), encoding="utf-8") as fh:
    _D = json.load(fh)
CFG = dict(_D["sufficiency"])


class TestIndependenceNull(unittest.TestCase):          # B3.2 item 1
    def setUp(self):
        self.member = np.zeros((20, 5), bool)
        for j in range(20):
            self.member[j, j // 4] = True                # 5 items of 4 copies

    def test_independent_copies_sit_at_the_null(self):
        rng = np.random.default_rng(1)
        Ic = rng.random((200, 20)) < 0.6
        r = F.independence_null(Ic, self.member, np.random.default_rng(2), [1, 3], 200)[0]
        self.assertTrue(r["reading"].startswith("at the independence value"))
        self.assertGreater(r["observed"], 0.2)           # grouping alone gives a large copy-minus-item difference
        self.assertLess(abs(r["observed_minus_null"]), 0.03)
        self.assertGreater(r["p_two_sided"], 0.05)

    def test_co_absent_copies_fall_below_the_null(self):
        rng = np.random.default_rng(3)
        g = rng.random((200, 5)) < 0.6                   # the 4 copies of an item are present or absent together
        Ic = np.repeat(g, 4, axis=1)
        r = F.independence_null(Ic, self.member, np.random.default_rng(4), [1], 200)[0]
        self.assertTrue(r["reading"].startswith("co-absence"))
        self.assertAlmostEqual(r["observed"], 0.0, places=9)
        self.assertLess(r["observed_minus_null"], -0.2)
        self.assertLess(r["p_two_sided"], 0.02)

    def test_complementary_copies_rise_above_the_null(self):
        rng = np.random.default_rng(5)
        Ic = np.zeros((200, 20), bool)
        for j in range(5):                               # exactly two of the four copies of every item in every fish
            pick = np.argsort(rng.random((200, 4)), axis=1)[:, :2]
            for k in range(2):
                Ic[np.arange(200), 4 * j + pick[:, k]] = True
        r = F.independence_null(Ic, self.member, np.random.default_rng(6), [1], 200)[0]
        self.assertTrue(r["reading"].startswith("complementary"))

    def test_single_copy_items_give_zero_for_data_and_null(self):
        Ic = np.random.default_rng(7).random((40, 6)) < 0.5
        r = F.independence_null(Ic, np.eye(6, dtype=bool), np.random.default_rng(8), [1], 50)[0]
        self.assertAlmostEqual(r["observed"], 0.0, places=12)
        self.assertAlmostEqual(r["null_mean"], 0.0, places=12)
        self.assertTrue(r["reading"].startswith("at the independence value"))

    def test_bh(self):
        q = F.bh([0.01, 0.04, 0.03, np.nan, 0.5])
        self.assertAlmostEqual(q[0], 0.04)
        self.assertTrue(np.isnan(q[3]))
        self.assertTrue((q[[0, 1, 2, 4]] >= np.array([0.01, 0.04, 0.03, 0.5])).all())


class TestWeightedBootstrap(unittest.TestCase):          # B3.2 item 3
    def test_unit_weights_equal_the_rarefaction_of_phaseb(self):
        I = np.random.default_rng(1).random((30, 12)) < 0.4
        a = F.rarefied_share_seen_w(I, np.ones(30), [1, 2, 5])
        b = PB.rarefied_share_seen(I, np.ones(30), [1, 2, 5])
        self.assertTrue(np.allclose(a, b))

    def test_multiplicities_weight_the_prevalence(self):
        I = np.array([[1, 1], [1, 0], [1, 0], [1, 0]], bool)
        w = np.array([3, 1, 0, 0.0])                     # item 2 is carried by 3 of the 4 fish of the bootstrap sample
        self.assertAlmostEqual(F.rarefied_share_seen_w(I, w, [1])[0], (1 + 0.75) / 2)
        self.assertAlmostEqual(PB.rarefied_share_seen(I, w, [1])[0], (1 + 0.5) / 2)       # the B123 function ignored them
        self.assertAlmostEqual(F.rarefied_share_seen_w(I, np.array([0, 2, 1, 1.0]), [1])[0], 1.0)   # unseen item leaves the denominator

    def test_weighted_interval_is_wider_than_the_subsample_interval(self):
        rng = np.random.default_rng(2)
        Ia = rng.random((56, 30)) < 0.7
        member = np.zeros((30, 6), bool)
        member[np.arange(30), np.arange(30) % 6] = True
        Ib = PB.group_incidence(Ia, member)
        new = F.paired_bootstrap_coverage_w(Ia, Ib, np.random.default_rng(3), [1], 300)[0]
        r = np.random.default_rng(3)
        old = []
        for _ in range(300):
            w = S3._weights(r, 1, 56)[0]
            old.append((1 - PB.rarefied_share_seen(Ia, w, [1])[0]) - (1 - PB.rarefied_share_seen(Ib, w, [1])[0]))
        ratio = np.std(old) / new["sd"]
        self.assertGreater(ratio, 0.6)
        self.assertLess(ratio, 0.92)                     # theory: about 0.76
        self.assertEqual(F.interval_call(new["lo"], new["hi"]), "interval above 0")


class TestSeedNoiseDescription(unittest.TestCase):       # B3.2 item 4
    S = "STABLE_MEASUREMENT"

    def test_no_difference_is_called_when_the_seed_spread_is_unmeasured(self):
        t = F.seed_noise_reading(self.S, self.S, 3, 2, 1, 3, 3)
        self.assertEqual(t, "no difference called: seed spread unmeasured")

    def test_with_replicates_the_range_decides_and_no_reading_says_earlier(self):
        a = F.seed_noise_reading(self.S, self.S, 5, 2, 14, 4, 5)
        b = F.seed_noise_reading(self.S, self.S, 5, 4, 14, 4, 5)
        c = F.seed_noise_reading(self.S, self.S, 5, 8, 14, 4, 5)
        self.assertIn("below the seed range", a)
        self.assertIn("inside the seed range", b)
        self.assertIn("above the seed range", c)
        d = F.seed_noise_reading(self.S, "NO_DETECTABLE_VARIATION", 5, np.nan, 14, 4, 5)
        e = F.seed_noise_reading("INSUFFICIENT_SAMPLING", "INSUFFICIENT_SAMPLING", np.nan, np.nan, 1, np.nan, np.nan)
        for t in (a, b, c, d, e):
            self.assertNotIn("earlier", t)
        self.assertIn("not a finding", d)
        self.assertTrue(e.startswith("neither"))

    def test_notes(self):
        self.assertIn("minority", F.support_note(0.13))
        self.assertNotIn("minority", F.support_note(0.8))
        self.assertIn("every observed class is a singleton", F.chao2_note(30, 30, 0))
        self.assertIn("no doubleton", F.chao2_note(12, 5, 0))
        self.assertEqual(F.chao2_note(12, 5, 3), "")


class TestConfigurationControls(unittest.TestCase):
    def test_permuting_columns_keeps_marginals_and_removes_configurations(self):
        rng = np.random.default_rng(1)
        X = np.repeat(rng.normal(2, 1, (3, 40)), 10, axis=0) + rng.normal(0, 0.01, (30, 40))     # 3 configurations
        Xp = F.permute_columns(X, np.random.default_rng(2))
        self.assertTrue(np.allclose(np.sort(X, 0), np.sort(Xp, 0)))
        _, cov, mn = F.coverage_curve(PB.config_distance(X), 0.1, np.random.default_rng(3), 0.95, 3, 100)
        p = F.permuted_control(X, 0.1, np.random.default_rng(4), 0.95, 3, 5, 100)
        self.assertIsNotNone(mn)
        self.assertEqual(p["share_of_replicates_reaching_the_criteria"], 0.0)

    def test_k_control_and_fit(self):
        rng = np.random.default_rng(1)
        X = rng.normal(2, 1, (30, 40))
        lo, hi = X - 0.02, X + 0.02
        rows = [F.k_configuration_control(X, lo, hi, K, 0.1, np.random.default_rng(K), 0.95, 3, 4, 100) for K in (2, 5, 30)]
        self.assertEqual(rows[0]["share_of_replicates_reaching_the_criteria"], 1.0)
        self.assertLess(rows[2]["coverage_at_largest_half_max"], 0.05)
        self.assertEqual(F.power_limit(rows), 2 if rows[1]["share_of_replicates_reaching_the_criteria"] < 1 else 5)
        fit, txt = F.fit_k(rows, rows[0]["coverage_at_largest_half_mean"])
        self.assertIn(2, fit)
        fit, txt = F.fit_k(rows, 0.5)
        self.assertIn("between", txt)


class TestEmpiricalSufficiency(unittest.TestCase):       # B3.3
    def _crafted(self, N, stable_from, drift=False):
        g = E.grid(N)
        rng = np.random.default_rng(1)
        full = np.array([2.0])
        vals = []
        for n in g:
            if n == N:
                vals.append(full[None, :].copy())
            elif drift:
                vals.append(full[None, :] * (0.5 + 0.5 * n / N) + rng.normal(0, 0.001, (200, 1)))
            else:
                vals.append(full[None, :] + rng.normal(0, 0.005 if n >= stable_from else 0.5, (200, 1)))
        return g, vals, full

    def test_grid(self):
        self.assertEqual(E.grid(30), [5, 10, 15, 20, 25, 30])
        self.assertEqual(E.grid(56)[-3:], [50, 55, 56])

    def test_quantity_that_stabilises_at_a_known_n_is_found_at_that_n(self):
        for known in (10, 20, 40):
            g, vals, full = self._crafted(56, known)
            steps, out = E.judge(vals, full, E.tol_value(full, CFG), g)
            self.assertEqual(out[0]["status"], "STABLE_MEASUREMENT")
            self.assertEqual(out[0]["stabilises_at_n"], known)
            self.assertIn(f"about {known} fish", out[0]["conclusion"])

    def test_quantity_drifting_to_N_is_insufficient(self):
        g, vals, full = self._crafted(56, None, drift=True)
        steps, out = E.judge(vals, full, E.tol_value(full, CFG), g)
        self.assertEqual(out[0]["status"], "INSUFFICIENT_SAMPLING")
        self.assertEqual(out[0]["conclusion"], E.CONCL_NOT)
        self.assertTrue(np.isnan(out[0]["stabilises_at_n"]))

    def test_run_that_begins_too_close_to_N_does_not_count(self):
        g, vals, full = self._crafted(30, 25)            # stable at 25 and 30 only: the second-last step
        _, out = E.judge(vals, full, E.tol_value(full, CFG), g)
        self.assertEqual(out[0]["status"], "INSUFFICIENT_SAMPLING")
        self.assertEqual(out[0]["first_step_of_final_stable_run"], 25)
        g, vals, full = self._crafted(30, 20)            # 20, 25, 30: begins at N minus 2 steps
        _, out = E.judge(vals, full, E.tol_value(full, CFG), g)
        self.assertEqual(out[0]["status"], "STABLE_MEASUREMENT")
        self.assertEqual(out[0]["status_three_steps_below_N"], "INSUFFICIENT_SAMPLING")
        self.assertEqual(E.stable_run([True, False, True, True, True, True]), (2, True, True))
        self.assertEqual(E.stable_run([True, True, True, False]), (None, False, False))

    def test_shared_fish_and_construction_flag(self):
        g, vals, full = self._crafted(30, 10)
        steps, _ = E.judge(vals, full, E.tol_value(full, CFG), g)
        self.assertAlmostEqual(steps[0]["share_of_fish_shared_with_the_full_sample"], 5 / 30)
        self.assertTrue(steps[-1]["stable_by_construction"])
        self.assertEqual(steps[-1]["finite_population_factor"], 0.0)

    def test_end_to_end_on_draws(self):
        N = 60
        rng = np.random.default_rng(2)
        g = E.grid(N)
        draws = lambda n, R: E.draw_random(rng, N, n, R)    # noqa: E731
        X = np.column_stack([2.0 + rng.normal(0, 0.02, N), rng.lognormal(0, 1.5, N)])
        full = X.mean(0)
        _, out = E.judge(E.curve(lambda i: E.est_mean(X, i), N, g, draws, 200), full, E.tol_value(full, CFG), g)
        self.assertEqual(out[0]["stabilises_at_n"], 5)                         # low-noise dosage
        self.assertEqual(out[1]["status"], "INSUFFICIENT_SAMPLING")            # heavy-tailed dosage
        three = np.arange(N) % 3
        distinct = np.arange(N)
        for code, want in ((three, "STABLE_MEASUREMENT"), (distinct, "INSUFFICIENT_SAMPLING")):
            fullc = np.array([float(len(set(code)))])
            _, o = E.judge(E.curve(lambda i: E.est_distinct(code, i), N, g, draws, 200), fullc, E.tol_count(fullc, CFG), g)
            self.assertEqual(o[0]["status"], want)
        self.assertLessEqual(o[0].get("stabilises_at_n", 0) if want == "STABLE_MEASUREMENT" else 0, 15)

    def test_balanced_draw_takes_one_fish_per_family_first(self):
        fam_rows = [np.arange(0, 7), np.arange(7, 10), np.arange(10, 16), np.array([16])]
        idx = E.draw_balanced(np.random.default_rng(1), fam_rows, 4, 50)
        fam = np.zeros(17, int)
        for j, r in enumerate(fam_rows):
            fam[r] = j
        self.assertTrue(all(len(set(fam[r])) == 4 for r in idx))
        idx = E.draw_balanced(np.random.default_rng(1), fam_rows, 7, 50)        # second round: 3 families left
        self.assertTrue(all(np.bincount(fam[r], minlength=4).tolist() == [2, 2, 2, 1] for r in idx))
        self.assertTrue(all(len(set(r)) == 7 for r in idx))

    def test_tolerance_classes_and_items(self):
        X = np.array([[0.0], [0.05], [1.0], [1.05], [5.0]])
        D = PB.config_distance(X)
        self.assertEqual(E.est_tolerance_classes(D, 0.1, np.array([[0, 1, 2, 3, 4], [0, 2, 4, 1, 3]])).ravel().tolist(), [3.0, 3.0])
        self.assertEqual(E.est_tolerance_classes(D, 0.1, np.array([[0, 2]])).ravel().tolist(), [2.0])
        self.assertEqual(E.est_neighbour_share(D, 0.1, np.array([[0, 1, 4], [0, 2, 4]])).ravel().tolist(), [2 / 3, 0.0])
        I = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 0], [1, 0, 1]], bool)
        self.assertEqual(E.est_items_seen(I, np.array([[0], [1], [0, 3][:1]])).ravel().tolist(), [1.0, 2.0, 1.0])
        self.assertEqual(E.common_items(I, 0.1).tolist(), [True, True, False])
        self.assertEqual(E.est_recovery(I, np.array([[0, 3]]), E.common_items(I, 0.1)).tolist(), [0.5])

    def test_family_contribution_and_extrapolation(self):
        rng = np.random.default_rng(3)
        fam_rows = [np.arange(4 * j, 4 * j + 4) for j in range(15)]
        fe = np.repeat(rng.normal(0, 1, 15), 4)
        X = np.column_stack([5 + fe + rng.normal(0, 0.05, 60), 5 + rng.normal(0, 1, 60)])    # family effect / none
        s31, s32, s61 = (E.cell_sd(X, fam_rows, f, m, np.random.default_rng(4), 2000) for f, m in ((3, 1), (3, 2), (6, 1)))
        self.assertGreater(s32[0] / s31[0], 0.93)        # more fish inside the same families: no gain under a family effect
        self.assertLess(s32[1] / s31[1], 0.8)            # no family effect: gain
        self.assertLess(s61[0] / s31[0], 0.75)           # more families: gain
        self.assertAlmostEqual(float(E.expected_ratio_fish(1.0)), 1.0)
        self.assertAlmostEqual(float(E.expected_ratio_fish(0.0)), 0.7071, places=3)
        N, g = 60, E.grid(60)
        r2 = np.random.default_rng(5)
        Y = 2.0 + r2.normal(0, 0.4, (N, 1))
        full = Y.mean(0)
        steps, _ = E.judge(E.curve(lambda i: E.est_mean(Y, i), N, g, lambda n, R: E.draw_random(r2, N, n, R), 400), full, E.tol_value(full, CFG), g)
        cred, s, r2v, nm, txt = E.extrapolate_value(steps, E.tol_value(full, CFG), N)[0]
        self.assertTrue(cred)
        self.assertAlmostEqual(s, float(Y.std()), delta=0.06)
        self.assertIn("model extrapolation, not observed", txt)
        self.assertAlmostEqual(nm, (1.96 * float(Y.std()) / 0.1) ** 2, delta=20)


if __name__ == "__main__":
    unittest.main()
