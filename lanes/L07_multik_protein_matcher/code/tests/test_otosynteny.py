"""otosynteny on the planted fixture: every measure and every edge case has a known answer."""
import math
import os
import subprocess
import sys
import unittest

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from otosynteny import core, analysis, planted                      # noqa: E402
from aamultik.rng import SplitMix64                                 # noqa: E402


class Planted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = planted.build()
        f = cls.f
        cls.tab = analysis.pair_table(f["A"], f["B"], f["pairs"], gaps_a=f["gaps_a"], excl_a=f["excl_a"])
        cls.ctrl = analysis.controls(f["A"], f["B"], f["pairs"], pos_pairs={(a, b) for a, b in f["pairs"] if a in ("g%02d" % i for i in range(5, 10))})
        cls.thr, cls.scan = analysis.calibrate_all(cls.ctrl)
        cls.cls_tab = analysis.add_classes(cls.tab, cls.thr)

    def row(self, gene, W=3, tab=None):
        t = self.cls_tab if tab is None else tab
        r = t[(t["a_id"] == gene) & (t["W"] == W)]
        self.assertEqual(len(r), 1)
        return r.iloc[0]

    # ---- identifiers
    def test_every_pair_kept_with_its_identifier(self):
        self.assertEqual(len(self.tab), 3 * len(self.f["pairs"]))
        self.assertEqual(sorted(set(self.tab["pair_id"])), sorted("%s__%s" % p for p in self.f["pairs"]))
        ids = ["P%03d" % i for i in range(len(self.f["pairs"]))]
        t = analysis.pair_table(self.f["A"], self.f["B"], self.f["pairs"], pair_ids=ids)
        self.assertEqual(list(t[t["W"] == 3]["pair_id"]), ids)                     # order and ids of the input kept

    # ---- the three measures, separately
    def test_POS_collinear_block(self):
        r = self.row("g10")
        self.assertEqual((r["shared"], r["n_partner_a"], r["n_partner_b"]), (6, 6, 6))
        self.assertEqual(r["shared_frac"], 1.0)
        self.assertEqual((r["block_direction"], r["order_frac"], r["side_frac"], r["orient_agree_direction"]), ("forward", 1.0, 1.0, 1.0))
        self.assertEqual(r["focal_rel"], 1)
        self.assertEqual(r["class"], "supported")
        r10 = self.row("g10", 10)
        self.assertEqual((r10["n_left_a"], r10["n_right_a"]), (10, 10))
        self.assertEqual(r10["shared"], 19)                                         # g20 lies across the inversion breakpoint

    def test_POS_inverted_block_is_conserved_order_in_reverse(self):
        r = self.row("g30")
        self.assertEqual(r["shared"], 6)
        self.assertEqual(r["shared_frac"], 1.0)
        self.assertEqual((r["block_direction"], r["order_frac"]), ("reversed", 1.0))
        self.assertEqual((r["order_chain_forward"], r["order_chain_reversed"]), (1, 6))
        self.assertEqual(r["orient_agree_direction"], 1.0)                          # every strand flipped, as an inversion predicts
        self.assertEqual((r["focal_rel"], r["nb_rel_opposite"], r["nb_rel_same"]), (-1, 6, 0))
        self.assertEqual(r["side_frac"], 1.0)
        self.assertEqual(r["class"], "supported")                                   # not a loss

    def test_NEG_translocated_gene_is_discordant_not_unresolved(self):
        r = self.row("g45")
        self.assertEqual((r["shared"], r["n_partner_a"], r["n_partner_b"]), (0, 6, 6))
        self.assertEqual(r["class"], "discordant")
        self.assertEqual(r["noncorresponding_chrom"], 1)
        self.assertEqual(r["block_direction"], "undetermined")
        self.assertTrue(math.isnan(r["order_frac"]))
        n = self.row("g44")                                                         # its neighbour loses one shared gene only
        self.assertEqual((n["shared"], n["n_partner_a"]), (5, 6))
        self.assertAlmostEqual(n["shared_frac"], 5 / 6)
        self.assertEqual(n["class"], "supported")
        h = self.row("h14")                                                         # the receiving locus gains one unshared gene
        self.assertEqual((h["shared"], h["n_partner_b"]), (5, 6))

    def test_breakpoint_of_the_inversion(self):
        r = self.row("g20")
        self.assertEqual((r["shared"], r["shared_left"], r["shared_right"]), (3, 0, 3))
        self.assertEqual(r["shared_frac"], 0.5)
        self.assertEqual(r["block_direction"], "reversed")

    def test_order_and_content_are_separate(self):
        """same content, scrambled order: shared stays, order drops, direction mixed"""
        f = self.f
        recs = []
        B = f["B"]
        swap = {"Bg07": "Bg12", "Bg12": "Bg07"}                                     # one transposition inside the window of g10
        for i, g in enumerate(B.ids):
            src = B.index[swap.get(g, g)]
            recs.append(dict(id=g, chrom=B.chrom[src], start=B.start[src], end=B.end[src], strand="+" if B.strand[i] == 1 else "-", og=B.og[i]))
        t = analysis.pair_table(f["A"], core.Genome(recs), f["pairs"])
        r = t[(t["a_id"] == "g10") & (t["W"] == 3)].iloc[0]
        self.assertEqual(r["shared"], 6)                                            # content unchanged
        self.assertLess(r["order_frac"], 1.0)                                       # order is not
        self.assertEqual(r["orient_agree_focal"], 1.0)                              # strands untouched
        self.assertLess(r["side_frac"], 1.0)
        self.assertEqual(r["block_direction"], "mixed")

    def test_orientation_is_separate_from_order(self):
        f = self.f
        B = f["B"]
        recs = [dict(id=g, chrom=B.chrom[i], start=B.start[i], end=B.end[i],
                     strand=("-" if B.strand[i] == 1 else "+") if g in ("Bg09", "Bg11") else ("+" if B.strand[i] == 1 else "-"), og=B.og[i])
                for i, g in enumerate(B.ids)]
        t = analysis.pair_table(f["A"], core.Genome(recs), f["pairs"])
        r = t[(t["a_id"] == "g10") & (t["W"] == 3)].iloc[0]
        self.assertEqual((r["shared"], r["order_frac"], r["block_direction"]), (6, 1.0, "forward"))
        self.assertAlmostEqual(r["orient_agree_direction"], 4 / 6)

    # ---- edge cases
    def test_chromosome_end(self):
        r = self.row("g00")
        self.assertEqual((r["chr_end"], r["n_left_a"], r["n_right_a"]), (1, 0, 3))
        self.assertEqual((r["shared"], r["n_partner_a"], r["shared_frac"]), (3, 3, 1.0))
        self.assertEqual(r["class"], "supported")
        self.assertEqual(self.row("g10")["chr_end"], 0)
        self.assertEqual(self.row("g10", 10)["chr_end"], 0)
        self.assertEqual(self.row("g05", 10)["chr_end"], 1)

    def test_assembly_gap_in_window_is_flagged(self):
        self.assertEqual(self.row("g10")["gap_in_window"], 1)
        self.assertEqual(self.row("g12")["gap_in_window"], 1)
        self.assertEqual(self.row("g14")["gap_in_window"], 0)                       # window g11..g17 starts after the gap
        self.assertEqual(self.row("g16", 10)["gap_in_window"], 1)

    def test_excluded_interval_flags_gene_and_window(self):
        A = self.f["A"]
        inside = [g for g in A.ids if A.chrom[A.index[g]] == "a1" and A.start[A.index[g]] >= 555000 and A.end[A.index[g]] <= 580000]
        self.assertEqual(inside, ["g54", "g55", "g56"])
        self.assertEqual(self.row("g55")["excluded_focal"], 1)
        self.assertEqual(self.row("g52")["excluded_focal"], 0)
        self.assertEqual(self.row("g52")["excluded_window"], 1)                     # its window reaches g54
        self.assertEqual(self.row("g40")["excluded_window"], 0)

    def test_genes_without_partner_and_tandem_array_among_neighbours(self):
        r = self.row("g50")
        self.assertEqual((r["n_right_a"], r["n_partner_a"], r["n_partner_b"]), (3, 3, 4))   # three tandem genes carry no partner
        self.assertEqual((r["shared"], r["shared_left"], r["shared_right"]), (3, 3, 0))
        self.assertAlmostEqual(r["shared_frac"], 0.75)
        self.assertAlmostEqual(r["shared_frac_a"], 1.0)                             # raw count kept beside both denominators
        self.assertEqual((r["tandem_a"], r["tandem_b"]), (3, 2))
        self.assertEqual(self.row("g10")["tandem_a"], 0)

    def test_too_few_partnered_neighbours_is_unresolved_never_discordant(self):
        r = self.row("u04")
        self.assertEqual((r["n_partner_a"], r["shared"]), (0, 0))
        self.assertTrue(math.isnan(r["shared_frac"]))
        for W in (3, 5, 10):
            self.assertEqual(self.row("u04", W)["class"], "unresolved")
        self.assertEqual(core.classify(0, float("nan"), 1, 6, 0.5), "unresolved")
        self.assertEqual(core.classify(0, 0.0, 2, 6, 0.5), "discordant")

    def test_noncorresponding_chromosome(self):
        corr = analysis.corresponding_chromosomes(self.f["A"], self.f["B"], self.f["pairs"])
        self.assertEqual(corr["a1"], {"b1"})
        self.assertEqual(self.row("g44")["noncorresponding_chrom"], 0)

    # ---- controls and calibration
    def test_control_groups_are_labelled_POS_or_NEG(self):
        g = set(self.ctrl["group"])
        self.assertTrue(all(x == "observed" or x.startswith(("POS-", "NEG-")) for x in g))
        self.assertTrue({"NEG-shifted-k1", "NEG-shifted-k50", "NEG-mismatched-same-chromosome", "NEG-mismatched-other-chromosome",
                         "NEG-permuted-gene-order", "POS-long-block-anchor", "observed"} <= g)

    def test_NEG_controls_lose_support_POS_keep_it(self):
        c = self.ctrl[self.ctrl["W"] == 3]
        m = c.groupby("group")["shared"].mean()
        self.assertEqual(m["POS-long-block-anchor"], 6.0)
        self.assertLess(m["NEG-mismatched-other-chromosome"], 0.1)        # only the translocated gene can be shared
        self.assertLess(m["NEG-shifted-k20"], 0.5)
        self.assertLess(m["NEG-permuted-gene-order"], 1.5)
        self.assertGreater(m["NEG-shifted-k1"], 3.0)             # a shift inside the window keeps most neighbours: stated limit
        self.assertLess(m["NEG-shifted-k1"], m["observed"])

    def test_side_measure_sees_a_shift_inside_the_window(self):
        c = self.ctrl[(self.ctrl["W"] == 5)]
        obs = c[(c["group"] == "observed") & c["block_direction"].isin(["forward", "reversed"])]["side_frac"].mean()
        sh = c[(c["group"] == "NEG-shifted-k2") & c["block_direction"].isin(["forward", "reversed"])]["side_frac"].mean()
        self.assertGreater(obs, 0.95)
        self.assertLess(sh, obs - 0.1)

    def test_shift_control_partner(self):
        B = self.f["B"]
        i = B.index["Bg10"]
        for _ in range(20):
            j = core.control_partners(B, i, "shift", SplitMix64(_), 5)
            self.assertIn(B.ids[j], ("Bg05", "Bg15"))
        self.assertEqual(B.ids[core.control_partners(B, B.index["Bg00"], "shift", SplitMix64(1), 5)], "Bg05")   # only one side exists
        self.assertEqual(core.control_partners(B, B.index["Bu04"], "shift", SplitMix64(1), 50), -1)
        for seed in range(20):
            j = core.control_partners(B, i, "same_chrom", SplitMix64(seed))
            self.assertTrue(B.chrom[j] == "b1" and j != i)
            j = core.control_partners(B, i, "other_chrom", SplitMix64(seed))
            self.assertNotEqual(B.chrom[j], "b1")

    def test_permuted_genome_keeps_genes_and_chromosomes(self):
        B = self.f["B"]
        P = B.permuted(SplitMix64(3))
        self.assertEqual(sorted(P.ids), sorted(B.ids))
        self.assertTrue(all(P.chrom[P.index[g]] == B.chrom[B.index[g]] for g in B.ids))
        self.assertNotEqual(P.ids, B.ids)
        self.assertEqual(sorted(P.start), sorted(B.start))

    def test_threshold_comes_from_the_controls(self):
        for W in (3, 5, 10):
            t = self.thr[W]
            self.assertTrue(0 < t <= 1)
            s = self.scan[(self.scan["W"] == W) & (self.scan["threshold"] == t)].set_index("group")
            self.assertLessEqual(s.loc["NEG-pooled", "share_assessable"], core.SETTINGS["target_false_support"])
            self.assertEqual(s.loc["POS-long-block-anchor", "share_assessable"], 1.0)
            self.assertEqual(int(s.loc["NEG-shifted-k1", "pooled_for_threshold"]), 0)     # inside the window: reported, not pooled
            self.assertEqual(int(s.loc["NEG-shifted-k50", "pooled_for_threshold"]), 1)
            lower = self.scan[(self.scan["W"] == W) & (self.scan["threshold"] < t) & (self.scan["group"] == "NEG-pooled")]
            self.assertTrue((lower["share_assessable"] > core.SETTINGS["target_false_support"]).all())   # smallest value that meets the target
        self.assertEqual(analysis.neg_groups_for(5, ["NEG-shifted-k10", "NEG-shifted-k20", "NEG-permuted-gene-order", "observed"]),
                         {"NEG-shifted-k20", "NEG-permuted-gene-order"})

    def test_calibrate_by_hand(self):
        vals = {"NEG-x": [(0, 0.0, 6, 6)] * 98 + [(3, 0.5, 6, 6)] * 2, "observed": [(6, 1.0, 6, 6)] * 10}
        t, scan = core.calibrate(vals, {"NEG-x"})
        self.assertEqual(t, 0.55)                                 # at 0.50 two of 100 NEG pairs pass (2% > 1%)
        t, _ = core.calibrate({"NEG-x": [(6, 1.0, 6, 6)] * 10}, {"NEG-x"})
        self.assertTrue(math.isnan(t))                            # no threshold reaches the target: none is invented

    def test_class_counts_carry_both_denominators(self):
        cc = analysis.class_counts(self.cls_tab, "all")
        a = cc[cc["W"] == 3].set_index("class")
        self.assertEqual(int(a["n"].sum()), len(self.f["pairs"]))
        self.assertEqual(int(a.loc["unresolved", "n"]), 1)
        self.assertEqual(int(a.loc["supported", "n_assessable"]), len(self.f["pairs"]) - 1)
        self.assertAlmostEqual(a.loc["supported", "pct_of_assessable"], 100.0 * a.loc["supported", "n"] / (len(self.f["pairs"]) - 1))
        self.assertGreaterEqual(int(a.loc["discordant", "n"]), 1)                    # at least the translocated gene
        oo = analysis.order_orientation_counts(self.cls_tab, "all")
        d = oo[(oo["W"] == 3)].set_index("measure")
        self.assertGreater(d.loc["block_direction=reversed", "n"], 10)
        self.assertGreater(d.loc["block_direction=forward", "n"], 50)

    def test_deterministic(self):
        f = self.f
        c2 = analysis.controls(f["A"], f["B"], f["pairs"])
        a = self.ctrl[self.ctrl["group"] != "POS-long-block-anchor"].reset_index(drop=True)
        self.assertTrue(a.equals(c2.reset_index(drop=True)))


class Small(unittest.TestCase):
    def test_lis(self):
        self.assertEqual(core.lis_length([]), 0)
        self.assertEqual(core.lis_length([3, 1, 2, 5, 4]), 3)
        self.assertEqual(core.lis_length([5, 4, 3]), 1)
        self.assertEqual(core.lis_length([1, 2, 3, 4]), 4)

    def test_overlaps(self):
        self.assertTrue(core.overlaps((100, 200), [(150, 160)]))
        self.assertTrue(core.overlaps((100, 200), [(199, 300)]))
        self.assertFalse(core.overlaps((100, 200), [(200, 300)]))      # BED start 200 = base 201
        self.assertFalse(core.overlaps((100, 200), [(0, 99)]))
        self.assertTrue(core.overlaps((100, 200), [(0, 100)]))

    def test_pairs_must_be_one_to_one(self):
        f = planted.build()
        with self.assertRaises(ValueError):
            core.partner_arrays(f["A"], f["B"], f["pairs"] + [("g01", "Bg02")])

    def test_cli_no_argument_is_the_selftest(self):
        r = subprocess.run([sys.executable, os.path.join(CODE, "oto.py")], capture_output=True, text=True, cwd=CODE)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SELFTEST PASSED", r.stdout)
        self.assertIn("planted fixture", r.stdout)


if __name__ == "__main__":
    unittest.main()
