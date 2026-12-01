"""Addendum 2: the vectorised engine equals the reference loop; the position-aware class on the planted fixture."""
import math
import os
import sys
import unittest

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from otosynteny import core, analysis, planted                      # noqa: E402


def same(x, y):
    return bool(((x == y) | (x.isna() & y.isna())).all())


class FastEqualsReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = planted.build()

    def test_pair_table_identical_columns_values_order(self):
        f = self.f
        a = analysis.pair_table_reference(f["A"], f["B"], f["pairs"], gaps_a=f["gaps_a"], excl_a=f["excl_a"])
        b = analysis.pair_table(f["A"], f["B"], f["pairs"], gaps_a=f["gaps_a"], excl_a=f["excl_a"])
        self.assertEqual(list(a.columns), list(b.columns))
        self.assertEqual(len(a), len(b))
        for c in a.columns:
            self.assertTrue(same(a[c], b[c]), c)
        self.assertEqual(a.to_csv(sep="\t", index=False, na_rep="NA"), b.to_csv(sep="\t", index=False, na_rep="NA"))   # byte-identical text

    def test_controls_identical_values_and_draws(self):
        f = self.f
        pos = {(a, b) for a, b in f["pairs"] if a in {"g%02d" % i for i in range(5, 10)}}
        k = ["pair_index", "W", "group"]
        a = analysis.controls_reference(f["A"], f["B"], f["pairs"], pos_pairs=pos).sort_values(k).reset_index(drop=True)
        b = analysis.controls(f["A"], f["B"], f["pairs"], pos_pairs=pos).sort_values(k).reset_index(drop=True)
        self.assertEqual(a.shape, b.shape)
        for c in a.columns:
            self.assertTrue(same(a[c], b[c]), c)
        self.assertEqual(analysis.calibrate_all(a)[0], analysis.calibrate_all(b)[0])            # same thresholds


class Position(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f = planted.build()
        cls.A, cls.B = f["A"], f["B"]
        cls.pa, cls.pb = core.partner_arrays(cls.A, cls.B, f["pairs"])

    def m(self, g, b, W=3):
        return core.measure(self.A, self.B, self.A.index[g], self.B.index[b], W, self.pa, self.pb)

    def cls_(self, r, neighbourhood="supported"):
        return core.classify_position4(neighbourhood, r["pos_inside_interval"], r["adjacent_tandem"])

    def test_POS_exact_position_forward_and_inverted_block(self):
        for g, b in (("g10", "Bg10"), ("g30", "Bg30"), ("g00", "Bg00")):
            r = self.m(g, b)
            self.assertEqual((r["pos_inside_interval"], r["pos_offset"], r["pos_other_at_predicted"]), (1.0, 0.0, 0), g)
            self.assertEqual(self.cls_(r), "position-supported")
        self.assertEqual(self.m("g30", "Bg30")["block_direction"], "reversed")
        self.assertEqual((self.m("g10", "Bg10")["imm_agree"], self.m("g10", "Bg10")["imm_n"]), (2, 2))
        self.assertEqual(self.m("g00", "Bg00")["pos_one_sided"], 1)                    # chromosome end: one flank only
        self.assertEqual(self.m("g10", "Bg10", 10)["pos_inside_interval"], 1.0)

    def test_POS_insertion_deletion_and_rearrangement_stay_position_supported(self):
        h = self.m("h14", "Bh14")                       # a partnered gene inserted beside the partner on one haplotype
        self.assertEqual((h["pos_inside_interval"], h["imm_agree"], h["imm_n"]), (1.0, 1, 2))
        self.assertEqual(self.cls_(h), "position-supported")                           # immediate neighbour differs, interval holds
        d = self.m("g44", "Bg44")                       # the neighbouring gene is missing on the other haplotype (translocated away)
        self.assertEqual((d["pos_inside_interval"], d["imm_agree"]), (1.0, 1))
        t = self.m("g50", "Bg50")                       # non-partnered genes inserted beside the gene on both haplotypes
        self.assertEqual(self.cls_(t), "position-supported")
        for g, b in (("g19", "Bg19"), ("g20", "Bg20")):  # either side of an inversion breakpoint
            self.assertEqual(self.cls_(self.m(g, b)), "position-supported", g)

    def test_NEG_adjacent_swap_is_rejected(self):
        for b, off in (("Bg09", -1.0), ("Bg11", 1.0)):
            r = self.m("g10", b)
            self.assertGreaterEqual(r["shared"], 4)                                   # the neighbourhood still looks conserved
            self.assertEqual((r["pos_inside_interval"], r["pos_offset"], r["imm_agree"]), (0.0, off, 0))
            self.assertEqual(self.cls_(r), "neighbourhood-supported, position-discordant")
        r = self.m("g30", "Bg31")                                                    # inside the inverted block
        self.assertEqual(self.cls_(r), "neighbourhood-supported, position-discordant")

    def test_NEG_shift_by_two_inside_a_collinear_block_is_rejected(self):
        r = self.m("g10", "Bg12")
        self.assertEqual((r["shared"], r["block_direction"], r["pos_offset"], r["pos_inside_interval"]), (3, "forward", 2.0, 0.0))
        self.assertEqual(self.cls_(r), "neighbourhood-supported, position-discordant")

    def test_tandem_duplicates_beside_the_gene_are_unresolved_not_discordant(self):
        r = self.m("g50", "Bg49")                       # outside the interval, but g50 sits beside a tandem array
        self.assertEqual((r["pos_inside_interval"], r["adjacent_tandem"]), (0.0, 1))
        self.assertEqual(self.cls_(r), "neighbourhood-supported, position unresolved")
        t = self.m("g50", "BgT0")                       # a tandem copy without a partner tested as the partner: inside the interval,
        self.assertEqual((t["pos_inside_interval"], t["pos_other_at_predicted"]), (1.0, 1))      # position alone cannot reject it; flagged

    def test_position_class_follows_and_never_replaces_the_neighbourhood_class(self):
        r = self.m("g45", "Bg45")                       # translocated gene
        self.assertTrue(math.isnan(r["pos_inside_interval"]))
        self.assertEqual(self.cls_(r, "discordant"), "neighbourhood-discordant")
        self.assertEqual(self.cls_(self.m("u04", "Bu04"), "unresolved"), "unresolved")
        self.assertEqual(core.classify_position4("supported", float("nan"), 0), "neighbourhood-supported, position unresolved")

    def test_controls_shifted_1_2_3_5_are_rejected_POS_kept(self):
        f = planted.build()
        pos = {(a, b) for a, b in f["pairs"] if a in {"g%02d" % i for i in range(5, 10)}}
        c = analysis.controls(f["A"], f["B"], f["pairs"], pos_pairs=pos)
        c["class"] = "supported"                        # isolate the position rule from the fixture's neighbourhood threshold
        c = analysis.add_position_classes(c)
        for W in (3, 5, 10):
            d = c[c.W == W]
            for k in (1, 2, 3, 5):
                g = d[d.group == "NEG-shifted-k%d" % k]
                strict = (g.pos_class == "position-supported") & (g.pos_other_at_predicted == 0)
                self.assertEqual(int(strict.sum()), 0, (W, k))                         # only a replacement without a partner can pass, and is flagged
            self.assertTrue((d[d.group == "POS-long-block-anchor"].pos_class == "position-supported").all(), W)

    def test_fast_calibration_equals_reference(self):
        f = planted.build()
        c = analysis.controls(f["A"], f["B"], f["pairs"])
        t1, s1 = analysis.calibrate_all(c)
        t2, s2 = analysis.calibrate_all(c, reference=True)
        self.assertEqual(t1, t2)
        self.assertTrue(s1.equals(s2))
        x = analysis.add_classes(analysis.pair_table(f["A"], f["B"], f["pairs"]), t1)
        self.assertTrue(all(core.classify(sh, fr, na, nb, t) == k for sh, fr, na, nb, t, k in
                            zip(x.shared, x.shared_frac, x.n_partner_a, x.n_partner_b, x.threshold, x["class"])))


if __name__ == "__main__":
    unittest.main()
