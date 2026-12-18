"""Tests of WL58 W1.1 (kweave09.w11): t-based design model, D2 rule, wild cluster bootstrap, 6-family checks.
Synthetic data only (dose vectors are synthetic stand-ins with the within-family share of the data)."""
import os
import sys
import unittest

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import w1 as W   # noqa: E402
from kweave_measure import w11 as V   # noqa: E402

S56 = [7, 3, 6, 5, 5, 4, 2, 3, 3, 1, 3, 3, 3, 3, 3, 2]
S30 = [7, 3, 6, 5, 5, 4]


def fams(sizes):
    out, i = [], 0
    for n in sizes:
        out.append(np.arange(i, i + n))
        i += n
    return out


def sim(rng, sizes, icc, O, mean=2.0, sd=0.4):
    return mean + sd * V.simulate_null(rng, fams(sizes), icc, O)


class TestDesignModelT(unittest.TestCase):
    def test_df_of_each_design(self):
        self.assertEqual(float(V.design_df(30, "unrelated_fish", S56)), 29)
        self.assertEqual(float(V.design_df(30, "family_balanced_new_families_m3", S56)), 9)       # n / 3 - 1
        self.assertEqual(float(V.design_df(56, "random_fish_cohort_family_structure", S56)), 15)
        self.assertEqual(float(V.design_df(500, "random_fish_cohort_family_structure", S56)), 15)  # no new family is added
        self.assertEqual(float(V.design_df(30, "random_fish_cohort_family_structure", S30)), 5)
        d = V.df_table_random(S56)
        self.assertTrue(np.all(np.diff(d) >= 0))
        self.assertAlmostEqual(V.expected_distinct_families(S56, 56), 16.0)
        self.assertAlmostEqual(V.expected_distinct_families([1, 1, 1, 1], 2), 2.0)

    def test_model_at_N_uses_t_and_is_close_to_the_observed_halfwidth(self):
        rng = np.random.default_rng(3)
        X = sim(rng, S56, 0.3, 400)
        fr = fams(S56)
        cm, vc = W.cluster_mean(X, fr), W.components(X, fr)
        hw = V.halfwidth_model_t(vc, cm["S"], 56, "random_fish_cohort_family_structure", S56)
        z = W.halfwidth_model(vc, 56, "random_fish_cohort_family_structure")
        self.assertTrue(np.allclose(hw / z, stats.t.ppf(0.975, 15) / W.Z))                        # the only change is z -> t(G - 1)
        self.assertLess(abs(np.median(hw / cm["halfwidth"]) - 1.0), 0.1)                           # projection at N about the observed value
        self.assertGreater(np.mean(z < cm["halfwidth"]), 0.5)                                      # the z model lies below the observed half-width more often than not (J1)

    def test_fish_needed_is_the_smallest_n_and_exceeds_the_z_value(self):
        rng = np.random.default_rng(4)
        X = sim(rng, S56, 0.3, 30)
        fr = fams(S56)
        cm, vc = W.cluster_mean(X, fr), W.components(X, fr)
        eps = np.full(30, 0.12)
        need = V.fish_needed_t(vc, cm["S"], eps, S56)
        old = W.fish_needed(vc, cm["S"], eps)
        for d in ("unrelated_fish", "family_balanced_new_families_m3", "iid_CV_based"):
            n = need[d]
            self.assertTrue(np.all(n >= old[d]))
            unit = 3 if d.endswith("m3") else 1
            self.assertTrue(np.all(V.halfwidth_model_t(vc, cm["S"], n, d, S56) <= eps + 1e-9))
            lower = np.maximum(n - unit, 2 * unit)
            bad = V.halfwidth_model_t(vc, cm["S"], lower, d, S56) <= eps + 1e-9
            self.assertTrue(np.all(~bad | (n == 2 * unit)))                                        # one unit fewer is not enough
        self.assertTrue(np.all(need["family_balanced_new_families_m3"] % 3 == 0))
        r = need["random_fish_cohort_family_structure"]
        lim = stats.t.ppf(0.975, 15) ** 2 * vc["s2_total"] * vc["icc"] * vc["sum_p2"] >= eps ** 2
        self.assertTrue(np.all(np.isinf(r[lim])))                                                  # not reachable inside these families
        self.assertTrue(np.all(np.isfinite(r[~lim])))

    def test_a_copy_not_at_target_at_N_is_not_called_reachable_with_at_most_N_in_the_cohort_design(self):
        rng = np.random.default_rng(5)
        X = sim(rng, S30, 0.3, 300)
        fr = fams(S30)
        cm, vc = W.cluster_mean(X, fr), W.components(X, fr)
        eps = np.full(300, 0.15)
        need = V.fish_needed_t(vc, cm["S"], eps, S30)["random_fish_cohort_family_structure"]
        hwN = V.halfwidth_model_t(vc, cm["S"], 30, "random_fish_cohort_family_structure", S30)
        self.assertTrue(np.all((need <= 30) == (hwN <= eps + 1e-12)))

    def test_zero_variance_needs_the_minimum(self):
        X = np.full((30, 2), 1.0)
        fr = fams(S30)
        need = V.fish_needed_t(W.components(X, fr), X.std(0, ddof=1), np.array([0.1, 0.1]), S30)
        self.assertEqual(need["unrelated_fish"].tolist(), [2, 2])
        self.assertEqual(need["family_balanced_new_families_m3"].tolist(), [6, 6])


class TestD2Rule(unittest.TestCase):
    def test_three_steps_at_or_below_the_limit(self):
        self.assertTrue(V.d2_three_steps_inside(30, 44))
        self.assertFalse(V.d2_three_steps_inside(35, 44))
        self.assertFalse(V.d2_three_steps_inside(40, 44))
        self.assertTrue(V.d2_three_steps_inside(5, 18))
        self.assertFalse(V.d2_three_steps_inside(10, 18))
        self.assertFalse(V.d2_three_steps_inside(float("nan"), 18))


def doses(rng, sizes, within_share=0.55):
    """Synthetic 0 / 1 / 2 dose vector with about the stated share of its variance within families."""
    g = []
    for n in sizes:
        base = rng.integers(0, 3)
        g.append(np.where(rng.random(n) < within_share, rng.integers(0, 3, n), base))
    return np.concatenate(g).astype(float)


class TestWildClusterBootstrap(unittest.TestCase):
    def test_slope_and_cr1_match_w1(self):
        rng = np.random.default_rng(7)
        fr = fams(S56)
        X = sim(rng, S56, 0.3, 5)
        g = doses(rng, S56)
        a = W.contrast_cr(X, g, fr)
        b = V.wild_cluster_p(X, g, fr, rng, 99)
        self.assertTrue(np.allclose(a["effect"], b["effect"]))
        self.assertTrue(np.allclose(a["se"], b["se"]))

    def test_size_with_six_families_wild_is_closer_to_nominal_than_cr1(self):
        rng = np.random.default_rng(8)
        fr = fams(S30)
        tot_c, tot_w = [], []
        for _ in range(4):
            r = V.contrast_size(doses(rng, S30), fr, 0.3, rng, n_sim=1500, n_boot=399)
            tot_c.append(r["size_cr1_t"])
            tot_w.append(r["size_wild_webb"])
        self.assertLess(np.mean(tot_w), 0.075)                                                    # near nominal (0.05)
        self.assertLessEqual(np.mean(tot_w), np.mean(tot_c) + 0.01)

    def test_size_with_sixteen_families(self):
        rng = np.random.default_rng(9)
        r = V.contrast_size(doses(rng, S56), fams(S56), 0.3, rng, n_sim=2000, n_boot=399)
        self.assertLess(r["size_wild_webb"], 0.075)
        self.assertGreater(r["size_wild_webb"], 0.025)

    def test_power_on_a_planted_slope(self):
        rng = np.random.default_rng(10)
        fr = fams(S56)
        g = doses(rng, S56)
        X = sim(rng, S56, 0.3, 200) + 0.4 * g[:, None]
        r = V.wild_cluster_p(X, g, fr, rng, 499)
        self.assertGreater((r["p_wild"] < 0.05).mean(), 0.8)

    def test_fish_without_a_dose_are_left_out_and_bh(self):
        rng = np.random.default_rng(11)
        fr = fams(S56)
        g = doses(rng, S56)
        g[3] = np.nan
        r = V.wild_cluster_p(sim(rng, S56, 0.3, 3), g, fr, rng, 99)
        self.assertEqual(r["n_fish"], 55)
        q = V.bh([0.01, 0.04, 0.03, np.nan])
        self.assertTrue(np.allclose(q[:3], [0.03, 0.04, 0.04]))
        self.assertTrue(np.isnan(q[3]))


class TestSixFamilies(unittest.TestCase):
    def test_primary_interval_covers_the_true_mean_at_known_icc(self):
        fr = fams(S30)
        for j, icc in enumerate((0.0, 0.3, 0.6)):
            X = sim(np.random.default_rng(20 + j), S30, icc, 4000)
            cm = W.cluster_mean(X, fr)
            cov = (np.abs(cm["mean"] - 2.0) <= cm["halfwidth"]).mean()
            self.assertGreater(cov, 0.92)
            self.assertLess(cov, 0.975)

    def test_heldout_check_is_not_informative_with_six_families(self):
        rng = np.random.default_rng(30)
        fr = fams(S30)
        X = sim(rng, S30, 0.3, 1500)
        parts, ex = W.parts_leave_families_out(fr, rng, 200)
        self.assertTrue(ex)
        self.assertEqual(len(parts), 10)
        hl = W.heldout(X, parts, np.full(1500, 0.2))
        self.assertGreater(hl["coverage"].mean(), 0.96)                                            # over nominal under a correct model
        self.assertGreater((hl["coverage"] >= 1 - 1e-9).mean(), 0.6)                               # most datasets read exactly 1.00


if __name__ == "__main__":
    unittest.main()
