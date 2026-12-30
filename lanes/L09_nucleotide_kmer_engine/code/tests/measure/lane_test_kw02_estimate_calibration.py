"""KW02 unit tests: the estimator / state rule and the control simulation, on synthetic Poisson pools (no lane data)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import estimate as E  # noqa: E402
from kweave_measure import calibration as C  # noqa: E402


def pool(depth=20.0, n_fish=4, n_words=4000, n_neg=3000, seed=1, k51=None):
    rng = np.random.default_rng(seed)
    d = np.full((n_fish, n_words), depth)
    return C.ControlPool(rng.poisson(d), d, np.zeros((n_fish, n_neg), int), np.full((n_fish, n_neg), depth), np.full(n_fish, depth),
                         k51_ratio=k51)


class TestStateRule(unittest.TestCase):
    def test_scalar_rule_every_branch(self):
        s = E.state_of
        self.assertEqual(s(1.0, 0.8, 1.2, 0, 2), "not resolvable")
        self.assertEqual(s(np.nan, 0.8, 1.2, 0, 5), "not resolvable")
        self.assertEqual(s(1.0, 0.8, 1.2, 0, 5, exp_half=10, min_expected_obs=30), "insufficient coverage")
        self.assertEqual(s(1.0, 0.8, 1.2, 0, 5, exp_half=10), "presence")           # no minimum given -> rule not applied
        self.assertEqual(s(1.0, 0.8, 1.2, 0, 5), "presence")
        self.assertEqual(s(0.75, 0.26, 1.2, 0, 5), "presence")
        self.assertEqual(s(0.7499, 0.26, 1.2, 0, 5), "low")
        self.assertEqual(s(0.5, 0.25, 0.8, 0, 5), "ambiguous")                      # lo must be > cut
        self.assertEqual(s(0.1, 0.0, 0.2, 3, 5), "absent")
        self.assertEqual(s(0.1, 0.0, 0.2, 2, 5), "ambiguous")                       # needs >= 3 regions below the cut
        self.assertEqual(s(0.1, 0.0, 0.25, 5, 5), "ambiguous")                      # hi must be < cut

    def test_vector_rule_equals_scalar_rule(self):
        rng = np.random.default_rng(3)
        n = 5000
        r = rng.uniform(0, 1.5, n)
        lo = r - rng.uniform(0, 0.6, n)
        hi = r + rng.uniform(0, 0.6, n)
        nl = rng.integers(0, 6, n)
        nr = rng.integers(1, 7, n)
        eh = rng.uniform(0, 80, n)
        r[::97] = np.nan
        for me in (None, 30):
            v = E.states_vec(r, lo, hi, nl, nr, eh, me)
            sc = [E.state_of(r[i], lo[i], hi[i], nl[i], nr[i], eh[i], me) for i in range(n)]
            self.assertEqual(v.tolist(), sc)

    def test_boot_weights_are_resampling_counts(self):
        w = E.boot_weights(7, 500, np.random.default_rng(1))
        self.assertEqual(w.shape, (500, 7))
        self.assertTrue((w.sum(1) == 7).all())

    def test_unit_estimate_equals_index_resampling(self):
        rng = np.random.default_rng(5)
        num = rng.poisson(40, (3, 6)).astype(float)
        den = np.full((3, 6), 40.0)
        w = E.boot_weights(6, 400, np.random.default_rng(9))
        est = E.unit_estimate(num, den, weights=w)
        idx = np.random.default_rng(9).integers(0, 6, (400, 6))
        for i in range(3):
            b = num[i][idx].sum(1) / den[i][idx].sum(1)
            lo, hi = np.percentile(b, [2.5, 97.5])
            self.assertAlmostEqual(est["lo"][i], lo, places=12)
            self.assertAlmostEqual(est["hi"][i], hi, places=12)
            self.assertAlmostEqual(est["dosage"][i], num[i].sum() / den[i].sum(), places=12)

    def test_single_region_has_no_interval_and_is_not_resolvable(self):
        est = E.unit_estimate([[10.0]], [[10.0]], rng=np.random.default_rng(1))
        self.assertTrue(np.isnan(est["lo"][0]))
        self.assertEqual(est["state"][0], "not resolvable")

    def test_region_pattern_classes(self):
        p = E.region_pattern_class
        self.assertEqual(p([10], [0], [0], 10)[0], "uniform_absence")
        self.assertEqual(p([5], [0], [5], 10)[0], "mixed_regions")
        self.assertEqual(p([1], [8], [1], 10)[0], "mixed_regions")
        self.assertEqual(p([1], [18], [1], 20)[0], "uniform_reduced")               # 1 of 20 is below the 10 % share
        self.assertEqual(p([2], [8], [0], 10)[0], "uniform_reduced")
        self.assertEqual(p([9], [1], [0], 10)[0], "uniform_absence")


class TestGeometry(unittest.TestCase):
    def test_m_eff_one_word_is_one(self):
        self.assertAlmostEqual(C.m_eff([17], 31, 134), 1.0)

    def test_m_eff_contiguous_block_closed_form(self):
        # 120 contiguous 31-mers, reads of 134: sum n = 120 * 104; sum n^2 = 380380 + 16 * 104^2 + 369564
        me = C.m_eff(np.arange(120), 31, 134)
        self.assertAlmostEqual(me, (120 * 104) ** 2 / (380380 + 16 * 104 ** 2 + 369564) / 104, places=9)
        self.assertGreater(me, 1.5)
        self.assertLess(me, 1.7)

    def test_m_eff_far_apart_words_are_independent(self):
        self.assertAlmostEqual(C.m_eff([0, 1000, 2000], 31, 134), 3.0)

    def test_m_eff_matches_read_simulation(self):
        # variance of a region sum under uniform read starts: CV^2 = 1 / (m_eff * D)
        rng = np.random.default_rng(11)
        pos = np.arange(0, 120, 2)
        k, L, D = 31, 134, 30.0
        span = L - k
        starts = np.arange(pos[0] - span, pos[-1] + 1)
        n = np.searchsorted(pos, starts + span, side="right") - np.searchsorted(pos, starts, side="left")
        lam = D / (span + 1)
        sims = rng.poisson(lam, (40000, starts.size)) @ n
        cv2 = sims.var() / sims.mean() ** 2
        self.assertAlmostEqual(cv2 * C.m_eff(pos, k, L) * D, 1.0, delta=0.04)

    def test_block_weights(self):
        for me in (1.0, 1.3, 1.62, 2.0, 2.4, 3.7):
            w = C.block_weights(me)
            self.assertAlmostEqual(w.sum(), 1.0, places=12)
            self.assertAlmostEqual((w ** 2).sum(), 1.0 / me, places=10)
            self.assertTrue((w >= 0).all())

    def test_lost_words_run_of_k(self):
        rng = np.random.default_rng(2)
        lost = C._lost(np.arange(100), 31, 0.02, 20000, rng)
        self.assertAlmostEqual(lost.mean(), 1 - 0.98 ** 31, delta=0.01)
        # adjacent words are lost together far more often than independent words would be
        both = (lost[:, 10] & lost[:, 11]).mean()
        self.assertGreater(both, 0.9 * lost[:, 10].mean())


class TestSimulation(unittest.TestCase):
    def setUp(self):
        self.pool = pool()
        self.arch = C.generic_architecture("T", 31, 10)

    def run_sc(self, sc, arch=None, draws=150, seed=7, pool_=None, me=None):
        return C.simulate(arch or self.arch, pool_ or self.pool, sc, draws, np.random.default_rng(seed), nb=300, min_expected_obs=me)

    def test_POS_dosage_one_is_presence_and_unbiased(self):
        r = self.run_sc(C.Scenario(1.0))
        self.assertGreater((r["est"]["state"] == "presence").mean(), 0.97)
        self.assertAlmostEqual(r["est"]["dosage"].mean(), 1.0, delta=0.02)

    def test_POS_half_dosage_is_low_and_unbiased(self):
        r = self.run_sc(C.Scenario(0.5))
        self.assertAlmostEqual(r["est"]["dosage"].mean(), 0.5, delta=0.02)
        self.assertGreater((r["est"]["state"] == "low").mean(), 0.80)

    def test_POS_dosage_two(self):
        r = self.run_sc(C.Scenario(2.0))
        self.assertAlmostEqual(r["est"]["dosage"].mean(), 2.0, delta=0.04)

    def test_NEG_absent_is_absent(self):
        r = self.run_sc(C.Scenario(0.0))
        self.assertTrue((r["est"]["state"] == "absent").all())
        self.assertTrue((r["pattern"] == "uniform_absence").all())

    def test_coverage_factor_keeps_expectation_and_widens(self):
        a = self.run_sc(C.Scenario(1.0, coverage=1.0))
        b = self.run_sc(C.Scenario(1.0, coverage=0.25))
        self.assertAlmostEqual(b["est"]["dosage"].mean(), 1.0, delta=0.03)
        self.assertGreater(b["est"]["dosage"].std(), 1.5 * a["est"]["dosage"].std())
        self.assertAlmostEqual(b["est"]["exp_half"].mean() / a["est"]["exp_half"].mean(), 0.25, places=6)

    def test_divergence_lowers_the_estimate_by_word_survival(self):
        r = self.run_sc(C.Scenario(1.0, divergence=0.02))
        # contiguous block: survival of a 31-mer = 0.98 ^ 31
        self.assertAlmostEqual(r["est"]["dosage"].mean(), 0.98 ** 31, delta=0.03)

    def test_unreferenced_paralogue_on_absent_target_gives_detection(self):
        r = self.run_sc(C.Scenario(0.0, paralogue_identity=0.99))
        self.assertAlmostEqual(r["est"]["dosage"].mean(), 0.99 ** 31, delta=0.03)
        self.assertGreater(np.isin(r["est"]["state"], ["presence", "low"]).mean(), 0.9)
        r2 = self.run_sc(C.Scenario(0.0, paralogue_identity=0.80))
        self.assertLess(np.isin(r2["est"]["state"], ["presence", "low"]).mean(), 0.02)

    def test_partial_change_removes_a_contiguous_share(self):
        r = self.run_sc(C.Scenario(1.0, partial=0.5))
        self.assertAlmostEqual(r["est"]["dosage"].mean(), 0.5, delta=0.03)
        self.assertGreater((r["pattern"][r["est"]["state"] != "presence"] == "mixed_regions").mean(), 0.95)
        z = (r["num"] == 0)
        # the removed regions are adjacent
        self.assertTrue(all(np.ptp(np.flatnonzero(row)) == row.sum() - 1 for row in z if row.any()))

    def test_INDEP_WORDS_is_narrower_than_CORR_BLOCK(self):
        a = self.run_sc(C.Scenario(1.0, model="CORR_BLOCK"))
        b = self.run_sc(C.Scenario(1.0, model="INDEP_WORDS"))
        # 64 independent words per region against about 1.6 word-equivalents
        self.assertGreater(a["est"]["dosage"].std(), 4 * b["est"]["dosage"].std())

    def test_CORR_BLOCK_variance_matches_geometry(self):
        r = self.run_sc(C.Scenario(1.0), draws=600)
        me = C.m_eff(np.arange(120), 31, 134)
        expected_sd = np.sqrt(1.0 / (me * 20.0 * 10))                # Poisson pool, depth 20, 10 regions
        self.assertAlmostEqual(r["est"]["dosage"].std(), expected_sd, delta=0.15 * expected_sd)

    def test_k51_uses_the_fish_ratio_and_needs_it(self):
        with self.assertRaises(ValueError):
            self.run_sc(C.Scenario(1.0), arch=C.generic_architecture("T", 51, 10, 100))
        p = pool(k51=np.full(4, 0.7))
        r = self.run_sc(C.Scenario(1.0), arch=C.generic_architecture("T", 51, 10, 100), pool_=p)
        self.assertAlmostEqual(r["est"]["dosage"].mean(), 1.0, delta=0.03)
        self.assertAlmostEqual(r["est"]["exp_half"][0], 0.5 * 10 * 100 * 20 * 0.7, places=6)

    def test_pool_too_small_is_refused(self):
        big = C.generic_architecture("T", 31, 2500)
        with self.assertRaises(ValueError):
            self.run_sc(C.Scenario(1.0), arch=big, draws=1)

    def test_insufficient_coverage_state(self):
        p = pool(depth=2.0)
        r = self.run_sc(C.Scenario(1.0, coverage=0.02), arch=C.generic_architecture("T", 31, 3, 20), pool_=p, me=30)
        self.assertTrue((r["est"]["state"] == "insufficient coverage").all())

    def test_seed_reproducible(self):
        a = self.run_sc(C.Scenario(0.5), seed=3)
        b = self.run_sc(C.Scenario(0.5), seed=3)
        self.assertTrue(np.array_equal(a["est"]["dosage"], b["est"]["dosage"]))
        self.assertEqual(a["est"]["state"].tolist(), b["est"]["state"].tolist())


class TestAccumulator(unittest.TestCase):
    def test_metric_definitions(self):
        acc = C.Accumulator()
        st = np.array(["presence", "low", "absent", "ambiguous"], dtype=object)
        est = dict(state=st, dosage=np.array([1.0, 0.6, 0.1, 0.4]), lo=np.array([0.9, 0.3, 0.0, 0.1]), hi=np.array([1.1, 0.9, 0.2, 1.2]))
        pat = np.array(["uniform_reduced", "uniform_reduced", "uniform_absence", "mixed_regions"], dtype=object)
        acc.add(("x",), dict(est=est, truth=1.0, pattern=pat))
        r = acc.rows(["k"])[0]
        self.assertEqual(r["n_pseudo_copies"], 4)
        self.assertAlmostEqual(r["sensitivity"], 0.5)
        self.assertAlmostEqual(r["false_absence"], 0.25)
        self.assertAlmostEqual(r["ambiguity"], 0.25)
        self.assertTrue(np.isnan(r["false_detection"]))
        self.assertAlmostEqual(r["dosage_bias"], np.mean([0.0, -0.4, -0.9, -0.6]))
        self.assertAlmostEqual(r["rmse"], np.sqrt(np.mean(np.array([0.0, -0.4, -0.9, -0.6]) ** 2)))
        self.assertAlmostEqual(r["interval_coverage"], 0.5)                          # cells 1 and 4 hold the truth
        self.assertEqual(r["n_not_presence_with_pattern"], 3)
        acc.add(("y",), dict(est=est, truth=0.0, pattern=pat))
        r0 = [x for x in acc.rows(["k"]) if x["k"] == "y"][0]
        self.assertAlmostEqual(r0["false_detection"], 0.5)
        self.assertAlmostEqual(r0["specificity"], 0.5)
        self.assertAlmostEqual(r0["correct_absence"], 0.25)
        self.assertTrue(np.isnan(r0["sensitivity"]))

    def test_region_bins(self):
        self.assertEqual([C.region_bin(n) for n in (1, 2, 3, 4, 5, 9, 10, 19, 20, 49, 50, 1084)],
                         ["1-2", "1-2", "3-4", "3-4", "5-9", "5-9", "10-19", "10-19", "20-49", "20-49", ">=50", ">=50"])


class TestLaneReplica(unittest.TestCase):
    def test_replica_rates_sum_to_one_and_follow_dosage(self):
        rng = np.random.default_rng(4)
        den = np.full((5, 300), 200.0)
        rows = C.lane_replica(rng.poisson(den).astype(float), den, [3, 10], 50, rng, nb=200, min_expected_obs=30)
        for r in rows:
            self.assertAlmostEqual(sum(r[s] for s in ("presence", "low", "absent", "ambiguous", "insufficient coverage")), 1.0)
            self.assertGreater(r["presence"], 0.99)


if __name__ == "__main__":
    unittest.main()


class TestPhase11(unittest.TestCase):
    """Phase 1.1 fixes (verifier findings F3, F4, F5, F7)."""

    def test_F3_each_cell_has_its_own_resamplings(self):
        rng = np.random.default_rng(3)
        row = rng.gamma(4.0, 0.25, 12)
        num, den = np.tile(row, (50, 1)), np.ones((50, 12))
        e = E.unit_estimate(num, den, rng=np.random.default_rng(1), nb=200, method="resample")
        self.assertGreater(np.unique(e["lo"]).size, 40)              # identical cells, different draws
        shared = E.unit_estimate(num, den, weights=E.boot_weights(12, 200, np.random.default_rng(1)))
        self.assertEqual(np.unique(shared["lo"]).size, 1)            # the phase 1 behaviour: one matrix for all cells
        # same distribution: the mean bound over cells is the bound of a long shared run
        long = E.unit_estimate(num[:1], den[:1], weights=E.boot_weights(12, 20000, np.random.default_rng(2)))
        self.assertAlmostEqual(float(e["lo"].mean()), float(long["lo"][0]), delta=0.02)
        self.assertAlmostEqual(float(e["hi"].mean()), float(long["hi"][0]), delta=0.03)

    def test_F3_per_cell_equals_explicit_index_resampling(self):
        num = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 0.0, 1.0]])
        den = np.array([[1.0, 2.0, 2.0, 4.0], [1.0, 3.0, 2.0, 2.0]])
        lo, hi = E.boot_per_cell(num, den, 300, np.random.default_rng(9))
        idx = np.random.default_rng(9).integers(0, 4, (2, 300, 4), dtype=np.int32)
        for c in range(2):
            b = num[c][idx[c]].sum(1) / den[c][idx[c]].sum(1)
            self.assertAlmostEqual(lo[c], np.percentile(b, 2.5), places=12)
            self.assertAlmostEqual(hi[c], np.percentile(b, 97.5), places=12)

    def test_F3_chunking_does_not_change_the_result_shape_or_seed_use(self):
        rng = np.random.default_rng(0)
        num, den = rng.random((7, 5)), np.ones((7, 5))
        a = E.boot_per_cell(num, den, 50, np.random.default_rng(4), max_elements=10 ** 9)
        b = E.boot_per_cell(num, den, 50, np.random.default_rng(4), max_elements=10 ** 9)
        np.testing.assert_array_equal(a[0], b[0])
        c = E.boot_per_cell(num, den, 50, np.random.default_rng(4), max_elements=1)      # one cell per chunk
        self.assertTrue(np.isfinite(c[0]).all() and (c[0] <= c[1]).all())

    def test_F4_recentring_removes_a_planted_offset(self):
        rng = np.random.default_rng(5)
        d = np.full((3, 5000), 20.0)
        x = rng.poisson(d * np.array([1.03, 1.06, 1.12])[:, None])   # positive controls read 3-12 % above the GC depth
        raw = C.ControlPool(x, d, np.zeros((3, 3000), int), d[:, :3000], np.full(3, 20.0))
        rec = C.ControlPool(x, d, np.zeros((3, 3000), int), d[:, :3000], np.full(3, 20.0), recentre=True)
        np.testing.assert_allclose(raw.bu_offset, [1.03, 1.06, 1.12], atol=0.01)
        np.testing.assert_allclose(rec.bu_x.sum(1) / rec.bu_d.sum(1), 1.0, atol=1e-12)
        ar = C.generic_architecture("T", 31, 20, 120)
        m_raw = C.simulate(ar, raw, C.Scenario(1.0), 40, np.random.default_rng(1), nb=100)["est"]["dosage"].mean()
        m_rec = C.simulate(ar, rec, C.Scenario(1.0), 40, np.random.default_rng(1), nb=100)["est"]["dosage"].mean()
        self.assertAlmostEqual(m_raw, 1.07, delta=0.02)
        self.assertAlmostEqual(m_rec, 1.00, delta=0.02)

    def test_F7_cluster_interval(self):
        ci = C.Accumulator.cluster_interval
        self.assertTrue(all(np.isnan(v) for v in ci({"a": dict(det=5, n=10)}, "det", "n")))           # one architecture
        same = {i: dict(det=8, n=10) for i in range(6)}
        self.assertEqual(ci(same, "det", "n"), (0.8, 0.8))
        mixed = {i: dict(det=(10 if i % 2 else 0), n=10) for i in range(10)}
        lo, hi = ci(mixed, "det", "n")
        self.assertLess(lo, 0.3)
        self.assertGreater(hi, 0.7)
        acc = C.Accumulator()
        p = pool()
        for n in (3, 4, 5):
            ar = C.generic_architecture("T", 31, n, 120)
            acc.add(("k",), C.simulate(ar, p, C.Scenario(1.0), 5, np.random.default_rng(n), nb=100))
        r = acc.rows(["key"])[0]
        self.assertEqual(r["n_architectures"], 3)
        self.assertLessEqual(r["detected_rate_cluster_lo"], r["sensitivity"])
        self.assertGreaterEqual(r["detected_rate_cluster_hi"], r["sensitivity"])

    @unittest.skip("lane adapter (lane_adapters) not ported: KWeave takes interface tables instead (REVIEW 2.3 reason 2)")
    def test_F5_repeated_word_sits_in_its_first_region_only(self):
        from kweave_measure.lane_adapters import anchor_regions
        unit = ["g", "g", "g", "g", "h"]
        word = [7, 8, 7, 9, 7]
        pos = [100, 110, 900, 905, 50]
        region = ["g|0", "g|0", "g|900", "g|900", "h|0"]
        anc, first = anchor_regions(unit, word, pos, region)
        self.assertEqual(list(anc), ["g|0", "g|0", "g|0", "g|900", "h|0"])   # second occurrence of word 7 moves to g|0
        self.assertEqual(list(first), [True, True, False, True, True])
        # a region that holds only repeated words disappears; the sums of the unit do not change
        anc, first = anchor_regions(["g"] * 4, [1, 2, 1, 2], [0, 1, 300, 301], ["a", "a", "b", "b"])
        self.assertEqual(set(anc), {"a"})


class TestKeyedBootstrapAndReadings(unittest.TestCase):
    """phase 1.3: one generator per cell, keyed on (locus, unit, fish ID, k, variant); readings never empty"""

    def _cells(self, n_reg, seed=3):
        rng = np.random.default_rng(seed)
        den = rng.uniform(20, 40, (4, n_reg))
        return rng.poisson(den * 0.3).astype(float), den

    def test_cell_seed_stable_and_distinct(self):
        a = E.cell_seed(20261206, "locusX", "copy1", "F304", 31, "copy_level")
        self.assertEqual(a, E.cell_seed(20261206, "locusX", "copy1", "F304", 31, "copy_level"))
        self.assertEqual(a[0], 20261206)
        self.assertEqual(a[1], int.from_bytes(__import__("hashlib").sha256(b"locusX|copy1|F304|31|copy_level").digest()[:8], "big"))
        others = [E.cell_seed(20261206, "locusX", "copy2", "F304", 31, "copy_level"), E.cell_seed(20261206, "locusX", "copy1", "F045", 31, "copy_level"),
                  E.cell_seed(20261206, "locusX", "copy1", "F304", 51, "copy_level"), E.cell_seed(20261206, "locusX", "copy1", "F304", 31, "group_level"),
                  E.cell_seed(1, "locusX", "copy1", "F304", 31, "copy_level")]
        self.assertEqual(len({tuple(x) for x in others + [a]}), 6)

    def test_cell_does_not_depend_on_other_cells_or_order(self):
        num, den = self._cells(8)
        seeds = [E.cell_seed(7, "L", "u", f, 31, "copy_level") for f in "abcd"]
        full = E.unit_estimate(num, den, nb=300, cell_seeds=seeds)
        alone = E.unit_estimate(num[2:3], den[2:3], nb=300, cell_seeds=seeds[2:3])
        rev = E.unit_estimate(num[::-1], den[::-1], nb=300, cell_seeds=seeds[::-1])
        self.assertEqual((full["lo"][2], full["hi"][2]), (alone["lo"][0], alone["hi"][0]))
        np.testing.assert_array_equal(full["lo"], rev["lo"][::-1])
        np.testing.assert_array_equal(full["hi"], rev["hi"][::-1])
        # a preceding unit with another region count (the phase 1.2 dependence) changes nothing: there is no shared stream
        n2, d2 = self._cells(5, seed=9)
        E.unit_estimate(n2, d2, nb=300, cell_seeds=[E.cell_seed(7, "L", "other", f, 31, "copy_level") for f in "abcd"])
        again = E.unit_estimate(num, den, nb=300, cell_seeds=seeds)
        np.testing.assert_array_equal(full["lo"], again["lo"])

    def test_keyed_equals_reference_resampling(self):
        num, den = self._cells(6)
        s = E.cell_seed(7, "L", "u", "a", 31, "copy_level")
        lo, hi = E.boot_keyed(num[:1], den[:1], 200, [s])
        idx = np.random.default_rng(s).integers(0, 6, (200, 6))
        b = num[0][idx].sum(1) / den[0][idx].sum(1)
        self.assertEqual((lo[0], hi[0]), tuple(np.percentile(b, [2.5, 97.5])))
        with self.assertRaises(ValueError):
            E.boot_keyed(num, den, 10, [s])

    def test_state_reading_never_empty_outside_presence(self):
        self.assertEqual(E.state_reading("presence", "mixed_regions"), "")
        self.assertEqual(E.state_reading("ambiguous", "uniform_reduced"), "reference words uniformly reduced (ambiguous)")
        self.assertEqual(E.state_reading("low", "mixed_regions"), "reference words partly not observed (mixed regions)")
        for st in E.STATES:
            if st != "presence":
                for pat in ("mixed_regions", "uniform_reduced", "uniform_absence", ""):
                    self.assertTrue(E.state_reading(st, pat))


if __name__ == "__main__":
    unittest.main()
