"""Round F-C07b (second split of test_fc07b_depth.py, five-minute rule on a loaded machine): mechanics of the depth
estimator: checkpoint, region mode by construction, tables, midpoint measure, reference binding, N-masked windows, the
historical W25 depth arithmetic. Synthetic data only.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nkmer  # noqa: E402
from nkmer import stream, regions  # noqa: E402
from nkmer.fixture_depth import ArrayWorld, write_fasta_with_fai, random_seq  # noqa: E402
import test_fc07b_depth as base  # noqa: E402
from test_fc07b_depth import run_cell, tmpdir, dv, TOL, K  # noqa: E402,F401


def tearDownModule():
    base.tearDownModule()


class TestDepthMechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = run_cell(5, 5, store=os.path.join(tmpdir(), "depth_fish.npz"),
                         world=ArrayWorld(tmpdir(), seed=4242, r_reference=5, controls_per_block=8))

    def test_checkpoint_complete_store_answers_without_the_stream(self):
        o = self.o
        acc2 = nkmer.DepthAccumulator(o["iv"], store_path=os.path.join(tmpdir(), "depth_fish.npz"), source_id=o["src"].source_id, read_source="full")
        self.assertFalse(acc2.wants())
        n0 = o["src"].opened
        r = nkmer.scan_records(o["src"], observers=[acc2])
        self.assertFalse(r["stream_opened"])
        self.assertEqual(o["src"].opened, n0)
        self.assertTrue((acc2.bases == o["acc"].bases).all())
        with self.assertRaises(ValueError):          # NEG-: another source is never answered from this store
            nkmer.DepthAccumulator(o["iv"], store_path=os.path.join(tmpdir(), "depth_fish.npz"), source_id="another fish", read_source="full")

    def test_region_mode_by_construction_gives_the_same_depth_counts(self):
        o = self.o
        regs = o["iv"].regions(pad=0)
        sel = list(regions.select_records(o["recs"], regs, False))
        self.assertLess(len(sel), len(o["recs"]))
        acc = nkmer.DepthAccumulator(o["iv"], source_id="slice", read_source="regions")
        nkmer.scan_records(stream.ListSource(sel, "slice", "regions"), observers=[acc])
        self.assertTrue((acc.bases == o["acc"].bases).all())
        self.assertTrue((acc.mid == o["acc"].mid).all())
        est, _w, _d = nkmer.estimate_depth(acc, "fish")
        self.assertTrue((est.read_source == "regions").all())
        self.assertTrue(est.qc_flags.str.contains("READ_SOURCE_REGIONS").all())
        self.assertAlmostEqual(float(est.estimate.iloc[0]), dv(o), places=9)
        # the control windows of the depth estimate are the intervals of the control set, and they are in the region list
        for c, s, e, _l in o["world"].controls[:20]:
            self.assertTrue(any(rc == c and rs <= s and re >= e for rc, rs, re in regs))

    def test_tables_name_estimand_mapq_policies_and_normalisation_inputs(self):
        d = self.o["depth"]
        self.assertEqual(d.mapq_policy.tolist(), ["MAPQ0_included", "MAPQ0_excluded", "MAPQ20_or_more"])   # q0, q>=1, q>=20 side by side
        self.assertEqual(d.min_mapq.tolist(), [0, 1, 20])
        self.assertTrue(d.control_centre.str.contains("trimmed_mean").all())
        self.assertTrue(d.estimand.str.contains("unit equivalents by depth").all())
        self.assertTrue(d.estimand.str.contains("not a validated copy number").all())
        self.assertEqual(set(d.control_set), {"genome_windows"})
        for col in ("boot_sd", "boot_lo", "boot_hi", "window_ratio_q1", "window_ratio_q3", "n_control_windows", "depth_ratio_no_gc", "gc_model"):
            self.assertIn(col, d.columns)
        self.assertEqual(int(d.boot_n.iloc[0]), nkmer.Settings().depth_bootstrap_draws)
        for diag, unit in ((self.o["ddiag"], "depth per window"), (self.o["kdiag"], "count per control word")):
            for col in ("gc_class", "n_controls", "share_zero", "mean", "trimmed_mean", "median", "cv", "supported", "trim_top", "min_per_class"):
                self.assertIn(col, diag.columns)
            self.assertTrue(diag.unit.str.startswith(unit).all())
            self.assertIn("all", diag.gc_class.astype(str).tolist())
        kd = self.o["kdiag"]
        self.assertEqual(int(kd[kd.gc_class.astype(str) == "all"].n_controls.iloc[0]), self.o["cw"].size)

    def test_measure_midpoint_agrees_with_coverage(self):
        est, _w, _d = nkmer.estimate_depth(self.o["acc"], "fish", measure="midpoint")
        self.assertLess(abs(float(est.estimate.iloc[0]) - 5) / 5, TOL)
        self.assertTrue((est.estimator == "K6_depth_midpoint").all())

    def test_NEG_intervals_are_bound_to_one_assembly_version(self):
        iv = self.o["iv"]
        with self.assertRaises(ValueError):
            iv.check_header([("chrS", self.o["world"].ref.size + 1)])
        with self.assertRaises(ValueError):
            iv.check_header([("chrOther", 10)])
        cs = nkmer.ControlSet("x", K, np.zeros(0, np.uint64), self.o["world"].controls, reference_sha256="0" * 64)
        with self.assertRaises(ValueError):
            nkmer.DepthIntervals([self.o["world"].target], cs, self.o["world"].reference)
        with self.assertRaises(ValueError):          # a control inside the target is refused
            w = self.o["world"]
            nkmer.DepthIntervals([w.target], [(w.contig, w.A0 + 10, w.A0 + 210, "bad")], w.reference)

    def test_n_masked_windows_are_not_used(self):
        seq = random_seq(np.random.default_rng(1), 3000).tobytes().decode()
        ref = write_fasta_with_fai(os.path.join(tmpdir(), "nmask.fa"), {"c": seq[:1000] + "N" * 1000 + seq[2000:]})
        iv = nkmer.DepthIntervals([("T", "c", 800, 2200, 1, "unit")], [("c", 0, 200, "k1"), ("c", 2600, 2800, "k2")], ref)
        t = iv.windows[iv.windows.set == "target"]
        self.assertEqual(int(t.callable.sum()), 400)
        self.assertEqual(int((~t.usable).sum()), 5)

    def test_w25_depth_regression_is_the_historical_arithmetic(self):
        """copy_number.py: d = reads by midpoint x Lr / segment length; D = mapped x Lr / assembly; copies = sum N x d / D."""
        n = dict(rest=30000, stretch=9000, flank=5200)
        bp = dict(rest=666865 - 113132, stretch=113132, flank=83000)
        Lr, mapped, asm = 134.0, 70_000_000, 988_000_000
        r = nkmer.w25_depth_regression(n, bp, dict(rest=757, stretch=167), Lr, mapped, asm, flank_segment="flank")
        D = mapped * Lr / asm
        d_rest, d_str, d_fl = n["rest"] * Lr / bp["rest"], n["stretch"] * Lr / bp["stretch"], n["flank"] * Lr / bp["flank"]
        self.assertAlmostEqual(r["copies_depth_vs_genome"], 757 * d_rest / D + 167 * d_str / D, places=9)
        self.assertAlmostEqual(r["copies_depth_vs_flanks"], 757 * d_rest / d_fl + 167 * d_str / d_fl, places=9)
        self.assertAlmostEqual(r["genome_depth"], D, places=12)


if __name__ == "__main__":
    unittest.main()
