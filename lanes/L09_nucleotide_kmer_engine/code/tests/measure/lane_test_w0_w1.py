"""Tests of WL58 W0 + W1 (kweave08.w1). Synthetic data only."""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import empirical as E   # noqa: E402
from kweave_measure import w1 as W   # noqa: E402

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kweave_measure", "params", "FROZEN_VALIDATION_DEFINITIONS_WL58_phaseW0_W1.json"), encoding="utf-8") as fh:
    _D = json.load(fh)
CFG = dict(_D["sufficiency"])


def fams(sizes):
    out, i = [], 0
    for n in sizes:
        out.append(np.arange(i, i + n))
        i += n
    return out


def simulate(rng, sizes, icc, mean=2.0, sd=0.4, O=1):
    s2b, s2w = icc * sd ** 2, (1 - icc) * sd ** 2
    X = np.concatenate([mean + rng.normal(0, np.sqrt(s2b), (1, O)) + rng.normal(0, np.sqrt(s2w), (n, O)) for n in sizes])
    return X


class TestW0(unittest.TestCase):
    def test_cv_expected_n_matches_the_empirical_rule_on_iid_noise(self):
        N, rng = 56, np.random.default_rng(1)
        g = E.grid(N)
        hits = 0
        for j, sd in enumerate((0.05, 0.2, 0.35, 0.5, 0.8)):
            X = 2.0 + rng.normal(0, sd, (N, 1))
            full, tol = X.mean(0), E.tol_value(X.mean(0), CFG)
            r = np.random.default_rng(10 + j)
            _, out = E.judge(E.curve(lambda i: E.est_mean(X, i), N, g, lambda n, R: E.draw_random(r, N, n, R), 400), full, tol, g)
            exp, good = W.cv_expected_n(float(X.std(ddof=1)), float(tol[0]), N, g)
            emp = out[0]["stabilises_at_n"]
            if (np.isnan(exp) and np.isnan(emp)) or (not np.isnan(exp) and not np.isnan(emp) and abs(exp - emp) <= 5):
                hits += 1
        self.assertEqual(hits, 5)                        # verify-defeat G1: the empirical n is a function of CV and N

    def test_model_n_and_closed_form(self):
        self.assertEqual(float(W.n_model_cv(0.5, 0.1)), np.ceil((1.959964 * 5) ** 2))
        self.assertAlmostEqual(float(W.expected_sd(1.0, 56, 56)), 0.0)
        self.assertAlmostEqual(float(W.expected_sd(1.0, 56, 14)), np.sqrt(42 / (14 * 56)))

    def test_exhaustion_limit(self):
        self.assertEqual(W.exhaustion_limit([7, 3, 6, 5, 5, 4, 2, 3, 3, 1, 3, 3, 3, 3, 3, 2]), 44)
        self.assertEqual(W.exhaustion_limit([7, 3, 6, 5, 5, 4]), 18)


class TestPrimaryPrecision(unittest.TestCase):
    def test_iid_noise_gives_the_cv_predicted_precision(self):
        """Required test: without family structure the cluster-robust precision equals S / sqrt(N) on average, the
        design effect is about 1, and the fish needed equal the CV-based value."""
        rng = np.random.default_rng(1)
        sizes = [4] * 40
        X = 2.0 + rng.normal(0, 0.4, (160, 400))
        fr = fams(sizes)
        c = W.cluster_mean(X, fr)
        self.assertAlmostEqual(float(np.median(c["se"] / c["se_iid"])), 1.0, delta=0.04)
        self.assertAlmostEqual(float(np.median(c["deff_observed"])), 1.0, delta=0.08)
        self.assertAlmostEqual(float(np.mean(c["se_iid"])), 0.4 / np.sqrt(160), delta=0.001)
        vc = W.components(X, fr)
        self.assertLess(float(np.median(vc["icc"])), 0.05)
        eps = W.eps_target(c["mean"], CFG)
        need = W.fish_needed(vc, c["S"], eps)
        cv = (1.959964 * 0.4 / 0.2) ** 2                 # (z x CV / 0.10)^2 with CV = 0.2 : about 15.4
        self.assertAlmostEqual(float(np.median(need["iid_CV_based"])), np.ceil(cv), delta=2)
        self.assertAlmostEqual(float(np.median(need["unrelated_fish"])), np.ceil(cv), delta=2)
        self.assertLessEqual(float(np.median(need["random_fish_cohort_family_structure"] / need["iid_CV_based"])), 1.1)
        # empirical check of the predicted half-width: 95 % of the means of n iid fish within z x S / sqrt(n)
        n = 16
        means = (2.0 + rng.normal(0, 0.4, (4000, n))).mean(1)
        self.assertAlmostEqual(float((np.abs(means - 2.0) <= 1.959964 * 0.4 / np.sqrt(n)).mean()), 0.95, delta=0.012)

    def test_family_structure_raises_the_fish_needed(self):
        rng = np.random.default_rng(2)
        sizes = [4] * 60
        X = simulate(rng, sizes, 0.5, O=50)
        fr = fams(sizes)
        c, vc = W.cluster_mean(X, fr), W.components(X, fr)
        self.assertAlmostEqual(float(np.median(vc["icc"])), 0.5, delta=0.1)
        self.assertAlmostEqual(float(np.median(c["deff_observed"])), 1 + 3 * 0.5, delta=0.4)
        need = W.fish_needed(vc, c["S"], W.eps_target(c["mean"], CFG))
        self.assertTrue((need["family_balanced_new_families_m3"] >= need["unrelated_fish"]).all())      # more fish, fewer families
        self.assertTrue((need["families_needed_m3"] <= need["unrelated_fish"]).all())

    def test_not_reachable_inside_the_same_families(self):
        vc = dict(s2_between=np.array([0.5]), s2_within=np.array([0.5]), s2_total=np.array([1.0]), icc=np.array([0.5]), sum_p2=0.25)
        need = W.fish_needed(vc, np.array([1.0]), np.array([0.2]))
        self.assertTrue(np.isinf(need["random_fish_cohort_family_structure"][0]))      # z^2 x 1 x 0.5 x 0.25 = 0.48 > 0.04
        self.assertTrue(np.isfinite(need["unrelated_fish"][0]))
        hw = [float(W.halfwidth_model(vc, n, "random_fish_cohort_family_structure")[0]) for n in (10, 1000, 100000)]
        self.assertGreater(hw[2], 0.69)                  # floor = z x sqrt(s2_total x ICC x sum p^2)
        self.assertAlmostEqual(float(W.halfwidth_model(vc, 96, "unrelated_fish")[0]), 1.959964 / np.sqrt(96))

    def test_model_halfwidth_matches_simulation_under_the_cohort_structure(self):
        rng = np.random.default_rng(3)
        sizes = [7, 3, 6, 5, 5, 4, 2, 3, 3, 1, 3, 3, 3, 3, 3, 2]
        vc = dict(s2_between=np.array([0.048]), s2_within=np.array([0.112]), s2_total=np.array([0.16]), icc=np.array([0.3]), sum_p2=float(((np.array(sizes) / 56) ** 2).sum()))
        p = np.array(sizes) / 56.0                       # random fish: the family counts are multinomial with the cohort's proportions
        means = []
        for _ in range(4000):
            cnt = rng.multinomial(56, p)
            means.append(simulate(rng, [c for c in cnt if c > 0], 0.3).mean())
        hw = float(W.halfwidth_model(vc, 56, "random_fish_cohort_family_structure")[0])
        self.assertAlmostEqual(float((np.abs(np.array(means) - 2.0) <= hw).mean()), 0.95, delta=0.015)


class TestHeldOut(unittest.TestCase):
    def test_heldout_coverage_is_about_95_percent_with_a_known_icc(self):
        """Required test: simulated cohorts with ICC 0.3 and the TRIM56 family sizes; leave-families-out coverage of
        the held-out mean is about the nominal 0.95."""
        rng = np.random.default_rng(4)
        sizes = [7, 3, 6, 5, 5, 4, 2, 3, 3, 1, 3, 3, 3, 3, 3, 2]
        fr = fams(sizes)
        X = np.column_stack([np.concatenate([2.0 + rng.normal(0, np.sqrt(0.3) * 0.4) + rng.normal(0, np.sqrt(0.7) * 0.4, n) for n in sizes]) for _ in range(600)])
        parts, exhaustive = W.parts_leave_families_out(fr, np.random.default_rng(5), 40)
        self.assertFalse(exhaustive)
        h = W.heldout(X, parts, W.eps_target(X.mean(0), CFG))
        self.assertAlmostEqual(float(h["coverage"].mean()), 0.95, delta=0.03)
        self.assertLess(float(h["naive"].mean()), float(h["coverage"].mean()))        # the training CI alone under-covers a held-out mean

    def test_ignoring_families_would_under_cover(self):
        rng = np.random.default_rng(6)
        sizes = [4] * 16
        fr = fams(sizes)
        X = np.column_stack([simulate(rng, sizes, 0.6)[:, 0] for _ in range(400)])
        parts, _ = W.parts_leave_families_out(fr, np.random.default_rng(7), 40)
        cov_iid = []
        for fa, fb in parts:
            a, b = np.concatenate(fa), np.concatenate(fb)
            d = np.abs(X[a].mean(0) - X[b].mean(0))
            se = np.sqrt(X[a].var(0, ddof=1) / len(a) + X[b].var(0, ddof=1) / len(b))
            cov_iid.append((d <= 1.959964 * se).mean())
        h = W.heldout(X, parts, W.eps_target(X.mean(0), CFG))
        self.assertLess(float(np.mean(cov_iid)), 0.85)
        self.assertGreater(float(h["coverage"].mean()), 0.91)

    def test_partitions(self):
        P, ex = W.family_partitions(6, np.random.default_rng(1), 200)
        self.assertTrue(ex)
        self.assertEqual(len(P), 10)
        self.assertTrue(all(len(a) == 3 and len(b) == 3 and not set(a) & set(b) for a, b in P))
        P, ex = W.family_partitions(16, np.random.default_rng(1), 200)
        self.assertFalse(ex)
        self.assertEqual(len(P), 200)
        self.assertTrue(all(len(a) == 8 and len(set(a) | set(b)) == 16 for a, b in P))
        fr = fams([3, 3, 2, 2])
        for fa, fb in W.parts_split_fish(fr, np.random.default_rng(2), 20):
            a, b = np.concatenate(fa), np.concatenate(fb)
            self.assertEqual(len(a), 5)
            self.assertFalse(set(a) & set(b))


class TestOtherIntervals(unittest.TestCase):
    def test_absence_frequency_counts_decided_fish_only(self):
        cls = np.array(list("aappppuupp"))
        r = W.absence_frequency(cls, fams([5, 5]))
        self.assertEqual((r["n_decided"], r["n_undecided"], r["n_absent"]), (8, 2, 2))
        self.assertAlmostEqual(r["frequency"], 0.25)
        self.assertTrue(r["lo"] < 0.25 < r["hi"])
        self.assertGreaterEqual(r["deff"], 1.0)
        z = W.absence_frequency(np.array(list("pppppppppp")), fams([5, 5]))
        self.assertEqual(z["frequency"], 0.0)
        self.assertAlmostEqual(z["hi"], 3.841459 / (10 + 3.841459), places=4)

    def test_contrast_recovers_a_slope_and_keeps_nominal_size_under_family_structure(self):
        rng = np.random.default_rng(8)
        sizes = [4] * 20
        fr = fams(sizes)
        g = np.repeat(rng.integers(0, 3, 20), 4).astype(float)      # dose constant inside a family (worst case)
        X0 = np.column_stack([simulate(rng, sizes, 0.5)[:, 0] for _ in range(500)])
        c = W.contrast_cr(X0, g, fr)
        reject = ((c["lo"] > 0) | (c["hi"] < 0)).mean()
        self.assertLess(reject, 0.09)
        c1 = W.contrast_cr(X0 + 0.7 * g[:, None], g, fr)
        self.assertAlmostEqual(float(np.median(c1["effect"])), 0.7, delta=0.05)
        self.assertAlmostEqual(float(W.power_at(0.0, 1.0, 1.96)), 0.025, delta=0.001)

    def test_limitation_classes_and_mdd(self):
        self.assertEqual(W.limitation_class(True, True, 0.0, 0.1), "no detectable variation (precision adequate)")
        self.assertEqual(W.limitation_class(True, False, 9.0, 0.1), "resolved at N")
        self.assertEqual(W.limitation_class(False, False, 0.021, 0.2), "identifiable but poorly measured")
        self.assertEqual(W.limitation_class(False, False, 0.01, 0.2), "identifiable but insufficiently sampled")
        self.assertAlmostEqual(float(W.design_mdd(1.0, 1.0, 100)), (1.959964 + 0.841621) * 0.2)

    def test_unrelated_draw_and_loss_curve(self):
        fr = fams([3, 3, 2, 1])
        idx = W.draw_unrelated(np.random.default_rng(1), fr, 3, 30)
        fam = np.repeat(np.arange(4), [3, 3, 2, 1])
        self.assertTrue(all(len(set(fam[r])) == 3 for r in idx))
        X = np.arange(9.0)[:, None]
        L = W.loss_curve(X, [np.arange(9)[None, :]], [9])
        self.assertEqual(float(L[0]["q95"][0]), 0.0)


if __name__ == "__main__":
    unittest.main()
