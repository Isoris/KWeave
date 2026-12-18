"""Tests of the phase B1-B3 functions (kweave05.phaseb) on synthetic data only."""
import json
import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import phaseb as PB   # noqa: E402

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kweave_measure", "params", "FROZEN_VALIDATION_DEFINITIONS_WL58_phaseB123.json"), encoding="utf-8") as fh:
    _D = json.load(fh)
CFG = dict(_D["sufficiency"])
CFG.update({k: v for k, v in _D["contrasts"].items() if not isinstance(v, (dict, list))})


def fam_rows(sizes):
    out, i = [], 0
    for n in sizes:
        out.append(np.arange(i, i + n))
        i += n
    return out


class TestB1(unittest.TestCase):
    def test_variance_components_recover_a_between_family_design(self):
        rng = np.random.default_rng(1)
        fr = fam_rows([20] * 40)
        fe = rng.normal(0, 1.0, 40)
        X = np.concatenate([fe[j] + rng.normal(0, 0.5, 20) for j in range(40)])[:, None] + 5.0
        vc = PB.variance_components(X, fr)
        self.assertAlmostEqual(float(vc["sigma2_within"][0]), 0.25, delta=0.04)
        self.assertAlmostEqual(float(vc["sigma2_between"][0]), 1.0, delta=0.45)
        self.assertEqual(vc["df_between"], 39)
        self.assertEqual(vc["df_within"], 800 - 40)

    def test_variance_components_floor_at_zero_without_family_effect(self):
        rng = np.random.default_rng(2)
        fr = fam_rows([5] * 12)
        X = rng.normal(2.0, 0.3, (60, 30))
        vc = PB.variance_components(X, fr)
        self.assertTrue((vc["sigma2_between"] >= 0).all())
        self.assertTrue((vc["icc"][np.isfinite(vc["icc"])] <= 1).all())
        self.assertLess(float(np.median(vc["icc"])), 0.2)

    def test_six_families_are_non_identifiable_and_write_no_value(self):
        rng = np.random.default_rng(3)
        fr = fam_rows([7, 3, 6, 5, 5, 4])
        X = np.full((30, 3), 2.0)                              # even constant data gets no value with 6 families
        r = PB.family_split(X, fr, 1, rng, np.random.default_rng(4), CFG, np.zeros(3, bool), n_splits=20, n_boot=2)
        self.assertTrue((r["status"] == "NON_IDENTIFIABLE").all())
        self.assertTrue(np.isnan(r["minimum_families"]).all())
        self.assertTrue(np.isnan(r["model_value"]).all())

    def test_sixteen_identical_families_are_stable_and_noisy_ones_are_not(self):
        fr = fam_rows([3] * 16)
        rng = np.random.default_rng(5)
        X = np.column_stack([np.full(48, 2.0) + rng.normal(0, 0.005, 48), np.repeat(rng.normal(2.0, 1.5, 16), 3)])
        r = PB.family_split(X, fr, 1, np.random.default_rng(6), np.random.default_rng(7), CFG, np.zeros(2, bool), n_splits=100, n_boot=4)
        self.assertEqual(r["status"][0], "STABLE_MEASUREMENT")
        self.assertEqual(r["minimum_families"][0], 2)
        self.assertNotEqual(r["status"][1], "STABLE_MEASUREMENT")
        self.assertTrue(np.isnan(r["minimum_families"][1]))

    def test_near_constant_flag_decides_non_identifiable(self):
        fr = fam_rows([3] * 16)
        X = np.full((48, 1), 2.0)
        r = PB.family_split(X, fr, 1, np.random.default_rng(6), np.random.default_rng(7), CFG, np.ones(1, bool), n_splits=50, n_boot=2)
        self.assertEqual(r["status"][0], "NON_IDENTIFIABLE")

    def test_number_of_designs(self):
        self.assertEqual(PB.n_distinct_family_designs([3, 3, 2], 2, 1), 3 * 3 + 3 * 2 + 3 * 2)
        self.assertEqual(PB.n_distinct_family_designs([3, 3, 1], 2, 2), 9)          # the family with 1 fish cannot give 2
        self.assertEqual(PB.n_distinct_family_designs([4], 1, 2), 6)

    def test_within_family_agreement_needs_two_families_with_2m_fish(self):
        fr = fam_rows([4, 1, 1])
        n, v = PB.within_family_agreement(np.ones((6, 2)), fr, 2, np.random.default_rng(1), CFG, 10)
        self.assertEqual(n, 1)
        self.assertTrue(np.isnan(v).all())
        fr = fam_rows([4, 4, 4])
        n, v = PB.within_family_agreement(np.full((12, 2), 2.0), fr, 2, np.random.default_rng(1), CFG, 10)
        self.assertEqual(n, 3)
        self.assertTrue((v == 1).all())


class TestB2(unittest.TestCase):
    def test_distance_and_components(self):
        X = np.array([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2], [2.0, 2.0]])
        D = PB.config_distance(X)
        self.assertAlmostEqual(D[0, 1], 0.1)
        self.assertAlmostEqual(D[0, 3], 2.0)
        self.assertTrue(np.allclose(D, D.T))
        self.assertEqual(len(set(PB.components(D, 0.11))), 2)       # chaining: 0-1-2 in one class although d(0,2) = 0.2
        self.assertEqual(len(set(PB.components(D, 0.05))), 4)
        self.assertEqual(len(set(PB.components(D, 5.0))), 1)

    def test_tau_region_bootstrap_scales_with_the_interval(self):
        X = np.full((10, 40), 2.0)
        t0, _ = PB.tau_region_bootstrap(X, X, X, np.random.default_rng(1), 50)
        t1, _ = PB.tau_region_bootstrap(X, X - 0.2, X + 0.2, np.random.default_rng(1), 50)
        t2, _ = PB.tau_region_bootstrap(X, X - 0.4, X + 0.4, np.random.default_rng(1), 50)
        self.assertEqual(t0, 0.0)
        self.assertAlmostEqual(t2 / t1, 2.0, delta=0.05)
        # expected mean |a - b| = 2 sd / sqrt(pi), sd = 0.2 / 1.96
        self.assertAlmostEqual(t1, 2 * (0.2 / 1.959964) / math.sqrt(math.pi), delta=0.04)

    def test_tau_read_policy_leaves_out_missing_columns(self):
        X = np.zeros((5, 4))
        A = np.full((5, 4), 0.2)
        A[:, 0] = np.nan
        t, n = PB.tau_read_policy(X, [A])
        self.assertAlmostEqual(t, 0.2)
        self.assertEqual(n, 5)
        self.assertEqual(PB.tau_read_policy(X, [np.full((5, 4), np.nan)])[1], 0)

    def test_neighbour_coverage_two_tight_clusters_against_all_distinct(self):
        rng = np.random.default_rng(1)
        X = np.concatenate([rng.normal(0, 0.01, (15, 20)), rng.normal(3, 0.01, (15, 20))])
        groups = [np.array([i]) for i in range(30)]
        rows, s = PB.neighbour_coverage(PB.config_distance(X), 0.1, groups, np.random.default_rng(2), np.random.default_rng(3), CFG, 0.9, n_splits=60, n_boot=3)
        self.assertEqual(s["status"], "STABLE_MEASUREMENT")
        Y = np.arange(30)[:, None] * np.ones((1, 20))
        rows, s = PB.neighbour_coverage(PB.config_distance(Y), 0.1, groups, np.random.default_rng(2), np.random.default_rng(3), CFG, 0.9, n_splits=60, n_boot=3)
        self.assertEqual(s["status"], "INSUFFICIENT_SAMPLING")
        self.assertEqual(s["coverage_at_largest_informative_n"], 0.0)

    def test_neighbour_coverage_with_six_units_is_non_identifiable(self):
        X = np.zeros((6, 3))
        rows, s = PB.neighbour_coverage(PB.config_distance(X), 0.1, [np.array([i]) for i in range(6)], np.random.default_rng(2), np.random.default_rng(3), CFG, 0.9, 20, 2, "family")
        self.assertEqual(s["status"], "NON_IDENTIFIABLE")
        self.assertEqual(rows, [])


class TestB3(unittest.TestCase):
    def test_group_incidence(self):
        rep = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 1]], bool)
        member = np.array([[1, 0], [1, 0], [0, 1]], bool)
        I = PB.group_incidence(rep, member)
        self.assertEqual(I.tolist(), [[True, False], [False, False], [True, True]])

    def test_a_copy_outside_every_group_is_invisible_at_the_group_level(self):
        rep = np.array([[1, 1], [0, 1]], bool)
        member = np.array([[1], [0]], bool)                     # copy 2 carries no annotation
        I = PB.group_incidence(rep, member)
        self.assertEqual(I[:, 0].tolist(), [True, False])

    def test_pattern_incidence(self):
        I = np.array([[1, 0], [1, 0], [0, 1], [1, 1]], bool)
        P, keys = PB.pattern_incidence(I)
        self.assertEqual(P.shape, (4, 3))
        self.assertTrue((P.sum(1) == 1).all())
        self.assertEqual(sorted(P.sum(0).tolist()), [1, 1, 2])

    def test_rarefaction_exact_values(self):
        I = np.array([[1, 1], [1, 0], [1, 0], [1, 0]], bool)   # item 1 in all 4 units, item 2 in one
        v = PB.rarefied_share_seen(I, np.ones(4), [1, 2, 4, 5])
        self.assertAlmostEqual(v[0], (1 + 0.25) / 2)
        self.assertAlmostEqual(v[1], (1 + 0.5) / 2)
        self.assertAlmostEqual(v[2], 1.0)
        self.assertTrue(np.isnan(v[3]))
        w = np.array([0, 2, 1, 1.0])                             # the unit carrying item 2 is not drawn: item 2 leaves the denominator
        self.assertAlmostEqual(PB.rarefied_share_seen(I, w, [1])[0], 1.0)

    def test_paired_bootstrap_sign_and_equal_matrices(self):
        rng = np.random.default_rng(1)
        Ia = rng.random((30, 40)) < 0.3                          # sparse items: missed often
        Ib = np.ones((30, 5), bool)                              # items in every fish: never missed
        pr = PB.paired_bootstrap_coverage(Ia, Ib, np.random.default_rng(2), [1, 3], 40)
        self.assertGreater(pr[0]["lo"], 0)
        self.assertEqual(pr[0]["share_seen_b"], 1.0)
        self.assertGreater(pr[0]["missing_a_minus_missing_b"], pr[1]["missing_a_minus_missing_b"])
        pr = PB.paired_bootstrap_coverage(Ia, Ia, np.random.default_rng(2), [1], 20)
        self.assertEqual(pr[0]["lo"], 0.0)
        self.assertEqual(pr[0]["hi"], 0.0)
        self.assertEqual(pr[0]["share_of_replicates_equal"], 1.0)


if __name__ == "__main__":
    unittest.main()
