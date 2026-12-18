"""Tests of WL58 W2.1 (kweave10.w21) and of the W3 formula interface (kweave10.formula). Synthetic data only."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import w2 as G   # noqa: E402
from kweave_measure import formula as F   # noqa: E402
from kweave_measure import w21 as W   # noqa: E402


def blocks(sizes):
    C = sum(sizes)
    m = np.zeros((C, len(sizes)), bool)
    at = 0
    for j, s in enumerate(sizes):
        m[at:at + s, j] = True
        at += s
    return m


def scattered(C, k, rng):
    lab = rng.permutation(np.arange(C) % k)
    return np.array([lab == j for j in range(k)]).T


class TestOrderTools(unittest.TestCase):
    def test_chain_starts_and_lag1(self):
        s = W.chain_starts(["a", "a", "b", "b", "b"])
        self.assertEqual(s.tolist(), [True, False, True, False, False])
        R = np.array([[1.0, 1.0, -1.0, -1.0]])
        self.assertAlmostEqual(W.lag1(R), (1 - 1 + 1) / 4)
        self.assertAlmostEqual(W.lag1(R, np.array([True, False, True, False])), 2 / 4)   # the pair across the chain break is left out

    def test_lag1_recovers_rho_and_null_is_near_zero(self):
        rng = np.random.default_rng(3)
        X = W.simulate_ar1(rng, 200, 60, 0.6)
        self.assertAlmostEqual(W.lag1(X), 0.6, delta=0.05)
        r = W.lag1_null(X, None, rng, 99)
        self.assertLess(abs(r["null_mean"]), 0.05)
        self.assertEqual(r["p_upper"], 0.01)

    def test_contiguity_and_block_sizes(self):
        m = blocks([2, 5, 3])
        self.assertTrue(W.is_contiguous(m))
        self.assertEqual(W.block_sizes(m)[0], [2, 5, 3])
        m2 = m.copy()
        m2[0, 0], m2[9, 0] = False, True   # item 0 split in two runs
        self.assertFalse(W.is_contiguous(m2))
        m3 = m.copy()
        m3[3, 0] = True   # a copy in two items
        self.assertFalse(W.is_contiguous(m3))
        m4 = m.copy()
        m4[2:4, 1] = False   # two copies outside every item
        sizes, inside = W.block_sizes(m4)
        self.assertEqual(sizes, [2, 2, 3, 3])
        self.assertEqual(inside, [True, False, True, True])
        back = W.member_from_sizes(sizes, inside, 10)
        self.assertTrue((back.sum(0) == np.array([2, 3, 3])).all())

    def test_innovations_remove_the_autocorrelation(self):
        rng = np.random.default_rng(5)
        X = W.simulate_ar1(rng, 300, 50, 0.7)
        E, rho = W.ar1_innovations(X)
        self.assertAlmostEqual(rho, 0.7, delta=0.05)
        self.assertLess(abs(W.lag1(E)), 0.05)
        self.assertTrue(np.allclose(E[:, 0], X[:, 0]))

    def test_n_classes(self):
        D = np.array([[0, 1, 5], [1, 0, 5], [5, 5, 0]], float)
        self.assertEqual(W.n_classes(D, 1.0), 2)
        self.assertEqual(W.n_classes(D, 0.5), 3)
        self.assertEqual(W.n_classes(D, 5.0), 1)


class TestAdjacencyAwareNulls(unittest.TestCase):
    """AR(1) noise holds no layer effect. The copy-permutation null rejects a contiguous layer; the block null does not."""

    def test_contiguous_layer_under_ar1_noise(self):
        m = blocks([2, 5, 7, 5, 5, 6, 7, 5, 2])
        rej_perm = rej_block = 0
        n = 40
        for s in range(n):
            rng = np.random.default_rng(100 + s)
            R = W.simulate_ar1(rng, 30, m.shape[0], 0.6)
            R = R - R.mean(0)
            rej_perm += G.captured_null(R, m, rng, 99)["p_upper"] < 0.05
            rej_block += W.contiguous_nulls(R, m, rng, 99)["p_upper_blocks"] < 0.05
        self.assertGreater(rej_perm / n, 0.8)
        self.assertLess(rej_block / n, 0.2)

    def test_scattered_layer_under_ar1_noise(self):
        n = 40
        rej_perm = rej_adj = 0
        for s in range(n):
            rng = np.random.default_rng(300 + s)
            m = np.zeros((60, 6), bool)
            for j in range(6):   # items of adjacent pairs scattered along the locus: not contiguous items, but adjacent members
                for a in rng.choice(np.arange(0, 60, 2), 4, replace=False):
                    m[a:a + 2, j] = True
            m[m.sum(1) > 1] = False
            R = W.simulate_ar1(rng, 30, 60, 0.6)
            R = R - R.mean(0)
            rej_perm += G.captured_null(R, m, rng, 99)["p_upper"] < 0.05
            rej_adj += W.beyond_adjacency(R, m, None, rng, 99)["p_upper"] < 0.05
        self.assertGreater(rej_perm / n, 0.5)
        self.assertLess(rej_adj / n, 0.2)

    def test_planted_layer_is_found_beyond_adjacency(self):
        rng = np.random.default_rng(7)
        m = scattered(48, 6, rng)
        eff = rng.normal(size=(30, 6)) * 1.5
        R = W.simulate_ar1(rng, 30, 48, 0.5) + eff @ m.T.astype(float)
        R = R - R.mean(0)
        self.assertLess(W.beyond_adjacency(R, m, None, rng, 199)["p_upper"], 0.05)

    def test_planted_block_effect_is_found_by_the_block_null(self):
        rng = np.random.default_rng(8)
        m = blocks([2, 5, 7, 5, 5, 6, 7, 5, 2])
        R = rng.normal(size=(30, 44)) + (rng.normal(size=(30, 9)) * 1.5) @ m.T.astype(float)
        R = R - R.mean(0)
        r = W.contiguous_nulls(R, m, rng, 199)
        self.assertLess(r["p_upper_blocks"], 0.05)
        self.assertEqual(r["n_shifts"], 43)
        self.assertEqual(r["block_sizes"], "2/5/7/5/5/6/7/5/2")


class TestFormula(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.N, self.C = 24, 6
        self.fam = np.repeat([f"F{i}" for i in range(8)], 3)
        self.grp = np.array(["lower"] * 12 + ["upper"] * 11 + [""])
        self.fish = np.array([f"CGA{i:03d}" for i in range(self.N)])
        self.X = rng.gamma(4, 0.5, size=(self.N, self.C)) + (self.grp == "upper")[:, None] * 0.8
        self.cop = [f"COPY:{i}" for i in range(self.C)]
        dt = np.array([[1, 0], [1, 0], [1, 1], [0, 1], [0, 1], [0, 0]], bool)   # overlapping; one copy in no item
        self.layers = [("copy", np.eye(self.C, dtype=bool), self.cop), ("domain type", dt, ["A", "B"]), ("feature bin (overlapping)", dt, ["bin A", "bin B"])]
        self.g = F.ClusterGraph("test cluster", self.X, self.fish, self.fam, self.grp, self.layers)
        self.g0 = F.ClusterGraph("no group", self.X, self.fish, self.fam, np.array([""] * self.N), self.layers)

    def test_parse_errors_list_the_grammar(self):
        for bad in ("cluster / copy", "~ copy", "~ cluster / diplotype", "~ cluster / copy / copy", "~ cluster / domain_type / feature_bin", "~ cluster / copy / domain_type",
                    "dosage ~ group", "total@copy ~ group", "dosage@residue ~ group", "dosage@copy ~ group * family", "dosage@copy ~ karyotype", "dosage@copy ~ group + group", "allele@copy ~ group"):
            with self.assertRaises(F.FormulaError) as e:
                F.parse(bad)
            self.assertIn("supported", str(e.exception))

    def test_parse_shapes(self):
        p = F.parse(" ~ cluster / group / domain_type / copy ")
        self.assertEqual((p["kind"], p["sample"], p["object"]), ("nesting", ["group"], ["domain_type", "copy"]))
        p = F.parse("composition@OG ~ family + group")
        self.assertEqual((p["kind"], p["target"], p["level"], p["terms"]), ("model", "composition", "OG", ["family", "group"]))

    def test_copy_means(self):
        r = F.evaluate("~ cluster / copy", self.g)
        self.assertEqual(r["copy"].tolist(), self.cop)
        self.assertTrue(np.allclose(r["mean"], self.X.mean(0)))
        self.assertTrue(np.allclose(r["sd"], self.X.std(0, ddof=1)))
        self.assertEqual(set(r["n_fish"]), {self.N})
        self.assertEqual(r.attrs["formula"], "~ cluster / copy")

    def test_group_copy_leaves_out_fish_without_a_group(self):
        r = F.evaluate("~ cluster / group / copy", self.g)
        self.assertEqual(len(r), 2 * self.C)
        u = r[r.group == "upper"]
        self.assertEqual(set(u["n_fish"]), {11})
        self.assertTrue(np.allclose(u["mean"], self.X[self.grp == "upper"].mean(0)))

    def test_item_is_the_sum_of_member_copies_and_members_overlap(self):
        r = F.evaluate("~ cluster / domain_type", self.g)
        self.assertAlmostEqual(float(r.loc[r.domain_type == "A", "mean"].iloc[0]), self.X[:, :3].sum(1).mean())
        r2 = F.evaluate("~ cluster / feature_bin / copy", self.g)
        self.assertEqual(len(r2), 6)   # copy 2 is listed in both bins, copy 5 in none
        self.assertEqual(sorted(r2["copy"].tolist()).count("COPY:2"), 2)
        self.assertNotIn("COPY:5", r2["copy"].tolist())

    def test_fish_level_is_the_locus_total(self):
        r = F.evaluate("~ cluster / family / fish", self.g)
        self.assertEqual(len(r), self.N)
        self.assertTrue(np.allclose(r.set_index("fish")["mean"].reindex(self.fish), self.X.sum(1)))
        self.assertTrue(r["sd"].isna().all())

    def test_model_shares_equal_the_partition(self):
        use = self.grp != ""
        sh = G.shares(G.partition(self.X[use], self.grp[use], self.fam[use]))
        r = F.evaluate("dosage@copy ~ group + family", self.g).iloc[0]
        for k in ("share_group_item_mean", "share_family_given_group_item_mean", "share_residual_item_mean", "share_group_trace"):
            self.assertAlmostEqual(r[k], sh[k])
        self.assertAlmostEqual(r.share_group_item_mean + r.share_family_given_group_item_mean + r.share_residual_item_mean, 1.0)
        self.assertEqual(r.n_fish, 23)
        r2 = F.evaluate("dosage@copy ~ family + group", self.g).iloc[0]
        self.assertAlmostEqual(r2.share_family_item_mean, sh["share_family_item_mean"])
        self.assertAlmostEqual(r2.share_group_given_family_item_mean, sh["share_group_given_family_item_mean"])
        r3 = F.evaluate("dosage@copy ~ group", self.g).iloc[0]
        self.assertAlmostEqual(r3.share_group_item_mean, sh["share_group_item_mean"])
        self.assertAlmostEqual(r3.share_residual_item_mean, 1 - sh["share_group_item_mean"])

    def test_composition_and_total(self):
        use = self.grp != ""
        Y = self.X[use] / self.X[use].sum(1, keepdims=True)
        sh = G.shares(G.partition(Y, self.grp[use], self.fam[use]))
        self.assertAlmostEqual(F.evaluate("composition@copy ~ group + family", self.g).iloc[0].share_group_item_mean, sh["share_group_item_mean"])
        t = F.evaluate("total ~ group + family", self.g).iloc[0]
        self.assertEqual(t.n_items, 1)
        self.assertGreater(t.share_group_trace, 0.3)

    def test_cluster_without_a_group(self):
        with self.assertRaises(F.FormulaError):
            F.evaluate("~ cluster / group / copy", self.g0)
        with self.assertRaises(F.FormulaError):
            F.evaluate("dosage@copy ~ group + family", self.g0)
        r = F.evaluate("dosage@copy ~ family", self.g0).iloc[0]
        sh = G.shares(G.partition(self.X, None, self.fam))
        self.assertAlmostEqual(r.share_family_item_mean, sh["share_family_item_mean"])
        self.assertEqual(r.n_fish, self.N)

    def test_missing_layer(self):
        with self.assertRaises(F.FormulaError):
            F.evaluate("~ cluster / OG", self.g)


if __name__ == "__main__":
    unittest.main()
