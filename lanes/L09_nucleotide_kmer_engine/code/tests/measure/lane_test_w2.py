"""Tests of WL58 W2 (kweave09.w2). Synthetic data only."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import w2 as G   # noqa: E402

SIZES = [7, 3, 6, 5, 5, 4, 2, 3, 3, 1, 3, 3, 3, 3, 3, 2]


def labels(sizes):
    return np.concatenate([np.full(n, f"F{i}") for i, n in enumerate(sizes)])


def fam_rows(sizes):
    out, i = [], 0
    for n in sizes:
        out.append(np.arange(i, i + n))
        i += n
    return out


class TestPartition(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.fam = labels(SIZES)
        self.N = len(self.fam)
        self.grp = np.where(self.rng.random(self.N) < 0.4, "upper", "lower")

    def test_parts_add_up_in_both_orders(self):
        Y = self.rng.normal(size=(self.N, 6)) + (self.grp == "upper")[:, None] * 1.5
        p = G.partition(Y, self.grp, self.fam)
        self.assertTrue(np.allclose(p["ss_group"] + p["ss_family_given_group"] + p["ss_residual"], p["ss_total"]))
        self.assertTrue(np.allclose(p["ss_family"] + p["ss_group_given_family"] + p["ss_residual"], p["ss_total"]))
        self.assertTrue(np.all(p["ss_family_given_group"] >= -1e-9))

    def test_group_only_signal_goes_to_the_group(self):
        g = (self.grp == "upper").astype(float)
        Y = g[:, None] * np.array([2.0, 5.0])[None] + self.rng.normal(0, 0.01, (self.N, 2))
        s = G.shares(G.partition(Y, self.grp, self.fam))
        self.assertGreater(s["share_group_trace"], 0.99)
        self.assertGreater(s["share_group_item_mean"], 0.99)

    def test_family_only_signal_goes_to_the_family_and_the_permutation_sees_it(self):
        fe = {f: self.rng.normal() for f in set(self.fam)}
        Y = np.array([fe[f] for f in self.fam])[:, None] + self.rng.normal(0, 0.3, (self.N, 4))
        s = G.shares(G.partition(Y, self.grp, self.fam))
        self.assertGreater(s["share_family_trace"], 0.7)
        obs, nm, p = G.perm_family_within_group(Y, self.grp, self.fam, np.random.default_rng(2), 199)
        self.assertGreater(obs, nm)
        self.assertLess(p, 0.02)

    def test_no_family_signal_gives_uniform_p_and_a_null_mean_near_the_observed(self):
        ps = []
        for k in range(40):
            Y = np.random.default_rng(100 + k).normal(size=(self.N, 3))
            ps.append(G.perm_family_within_group(Y, self.grp, self.fam, np.random.default_rng(k), 99)[2])
        self.assertLess(np.mean(np.array(ps) < 0.05), 0.2)
        self.assertGreater(np.mean(ps), 0.3)

    def test_without_a_group_only_the_family_is_partitioned(self):
        Y = self.rng.normal(size=(self.N, 3))
        p = G.partition(Y, None, self.fam)
        self.assertTrue(np.all(np.isnan(p["ss_group"])))
        self.assertTrue(np.allclose(p["ss_family"] + p["ss_residual"], p["ss_total"]))
        s = G.shares(p)
        self.assertTrue(np.isnan(s["share_group_trace"]))
        self.assertTrue(np.isfinite(s["share_family_trace"]))

    def test_trace_and_item_mean_differ_when_items_differ_in_variance(self):
        g = (self.grp == "upper").astype(float)
        Y = np.column_stack([10 * g + self.rng.normal(0, 0.1, self.N), self.rng.normal(0, 0.1, self.N)])
        s = G.shares(G.partition(Y, self.grp, self.fam))
        self.assertGreater(s["share_group_trace"], 0.95)
        self.assertLess(s["share_group_item_mean"], 0.6)

    def test_bootstrap_interval_contains_the_estimate_for_a_stable_signal(self):
        g = (self.grp == "upper").astype(float)
        Y = g[:, None] + self.rng.normal(0, 1.0, (self.N, 5))
        s = G.shares(G.partition(Y, self.grp, self.fam))
        b = G.boot_shares(Y, self.grp, self.fam, fam_rows(SIZES), np.random.default_rng(3), 200)
        lo, hi = b["share_group_trace"]
        self.assertLessEqual(lo, s["share_group_trace"])
        self.assertGreaterEqual(hi, s["share_group_trace"])


class TestResidualAgainstLayers(unittest.TestCase):
    def test_planted_item_structure_is_found_and_a_random_layer_is_not(self):
        rng = np.random.default_rng(5)
        N, C, I = 55, 40, 5
        member = np.zeros((C, I), bool)
        member[np.arange(C), np.arange(C) % I] = True
        grp = np.where(rng.random(N) < 0.4, "upper", "lower")
        X = 2 + (grp == "upper")[:, None] * 1.0 + rng.normal(0, 0.5, (N, I)) @ member.T.astype(float) + rng.normal(0, 0.3, (N, C))
        R, keep = G.within_group_residual(X, grp)
        self.assertTrue(keep.all())
        a = G.captured_null(R, member, np.random.default_rng(6), 199)
        self.assertGreater(a["share_added_by_layer"], a["null_p95"])
        self.assertLess(a["p_upper"], 0.02)
        X0 = 2 + (grp == "upper")[:, None] * 1.0 + rng.normal(0, 0.5, (N, C))
        R0, _ = G.within_group_residual(X0, grp)
        ps = [G.captured_null(R0, member[np.random.default_rng(k).permutation(C)], np.random.default_rng(50 + k), 99)["p_upper"] for k in range(20)]
        self.assertLess(np.mean(np.array(ps) < 0.05), 0.25)

    def test_common_component_is_separated_from_the_layer(self):
        rng = np.random.default_rng(7)
        N, C = 50, 30
        member = np.zeros((C, 3), bool)
        member[np.arange(C), np.arange(C) % 3] = True
        X = 2 + rng.normal(0, 1.0, (N, 1)) + rng.normal(0, 0.2, (N, C))          # one value common to all copies
        R, _ = G.within_group_residual(X, None)
        s0, s1 = G.captured(R, member)
        self.assertGreater(s0, 0.85)
        self.assertLess(s1, 0.05)

    def test_group_mean_is_removed(self):
        rng = np.random.default_rng(8)
        grp = np.array(["a"] * 20 + ["b"] * 20)
        X = rng.normal(size=(40, 4)) + (grp == "b")[:, None] * 7
        R, keep = G.within_group_residual(X, grp)
        self.assertTrue(np.allclose(R[grp == "a"].mean(0), 0))
        self.assertTrue(np.allclose(R[grp == "b"].mean(0), 0))
        Xc = np.column_stack([X, np.where(grp == "b", 1.0, 0.0)])                  # no within-group variance
        _, k2 = G.within_group_residual(Xc, grp)
        self.assertFalse(k2[-1])


class TestMixtureAndConfigurations(unittest.TestCase):
    def test_two_separated_modes_are_supported_and_one_mode_is_not(self):
        rng = np.random.default_rng(9)
        x2 = np.concatenate([rng.normal(30, 2, 34), rng.normal(46, 3, 21)])
        m2 = G.mixture_1d(x2)
        self.assertGreater(m2["delta_bic"], 10)
        self.assertEqual(int(m2["label"].sum()), 21)
        self.assertLess(abs(m2["means"][0] - 30), 1.5)
        hits = 0
        for k in range(30):
            m1 = G.mixture_1d(np.random.default_rng(200 + k).normal(40, 4, 30))
            hits += m1["delta_bic"] > 10
        self.assertLessEqual(hits, 1)

    def test_components_and_distances(self):
        near = np.zeros((6, 6), bool)
        for a, b in ((0, 1), (1, 2), (4, 5)):
            near[a, b] = near[b, a] = True
        np.fill_diagonal(near, True)
        lab = G.components_labels(near)
        self.assertEqual(lab.max() + 1, 3)
        self.assertEqual(len({lab[0], lab[1], lab[2]}), 1)
        D = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]).astype(float)
        self.assertAlmostEqual(G.mean_pair_distance(D, [0, 1, 2]), 4 / 3)
        self.assertAlmostEqual(G.mean_pair_distance(D, [0, 1], [3]), 2.5)
        self.assertTrue(np.isnan(G.mean_pair_distance(D, [0])))

    def test_overlapping_bins_aggregate_without_a_hierarchy(self):
        X = np.array([[1.0, 2.0, 3.0]])
        member = np.array([[1, 1], [0, 1], [0, 0]], bool)                          # copy 0 in two bins, copy 2 in none
        self.assertTrue(np.allclose(G.aggregate(X, member), [[1.0, 3.0]]))
        self.assertTrue(np.allclose(G.composition(np.array([[1.0, 3.0]])), [[0.25, 0.75]]))


if __name__ == "__main__":
    unittest.main()
