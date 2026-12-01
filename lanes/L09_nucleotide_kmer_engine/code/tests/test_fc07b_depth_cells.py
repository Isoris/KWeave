"""Round F-C07b (third part of the depth tests, five-minute rule on a loaded machine): NEG- absent target, collapsed
reference (what depth and k-mers each report), GC-rich target (the GC step; word GC against fragment GC). Synthetic only.
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nkmer  # noqa: E402
from nkmer import core  # noqa: E402
import test_fc07b_depth as base  # noqa: E402
from test_fc07b_depth import run_cell, dv, kv, TOL, K  # noqa: E402,F401


def tearDownModule():
    base.tearDownModule()


class TestDepthAndKmerSpecialCells(unittest.TestCase):
    def test_NEG_absent_target_gives_zero_in_both_estimates(self):
        o = run_cell(0, 2)
        self.assertLess(dv(o), 0.05)
        self.assertLess(dv(o, "MAPQ0_excluded"), 0.05)
        self.assertEqual(kv(o), 0.0)
        self.assertGreater(float(o["depth"].control_depth_global.iloc[0]), 10)       # the fish has reads: zero is a counted zero

    def test_POS_collapsed_reference_what_depth_and_kmers_each_report(self):
        """Reference holds 1 copy, the sample 5. Identical copies: both report 5 assembled-unit equivalents. Copies
        that diverged by 3 % (mapped all the same): depth still reports 5, exact words report the subset that still
        carries the assembled words (1 copy + 4 x 0.97^31 = 2.56): different estimands, no conversion."""
        same = run_cell(5, 1)
        self.assertLess(abs(dv(same) - 5) / 5, TOL)
        self.assertLess(abs(dv(same, "MAPQ0_excluded") - 5) / 5, TOL)                # one placement only: MAPQ stays high
        self.assertLess(abs(kv(same) - 5) / 5, TOL)
        div = run_cell(5, 1, divergence=0.03)
        self.assertLess(abs(dv(div) - 5) / 5, TOL)
        expect = 1 + 4 * 0.97 ** 31
        self.assertLess(abs(kv(div) - expect) / expect, 0.2)
        self.assertLess(kv(div), 0.7 * dv(div))
        long, comp = nkmer.kmer_depth_table(div["kmer"], div["depth"], pairs=[("ratio_of_sums", "K6_depth_coverage", "MAPQ0_included")])
        self.assertEqual(set(long.method_type), {"K2-type k-mer", "K6-type depth"})
        self.assertTrue(long.estimand.str.contains("equivalents").all())
        self.assertEqual(len(set(long.estimand)), len(long))                          # every row names its own estimand
        self.assertLess(float(comp.ratio_kmer_over_depth.iloc[0]), 0.7)
        print("\ncollapsed reference (1 assembled copy, 5 in the sample): identical copies depth %.2f k-mer %.2f; 3 %% diverged copies "
              "depth %.2f k-mer %.2f (expected word subset %.2f)" % (dv(same), kv(same), dv(div), kv(div), expect))

    def test_POS_gc_rich_target_needs_the_gc_matched_step_NEG_global_depth(self):
        """The coverage model thins READS by their GC. Depth windows (200 bp) carry that GC: recovered. For k-mers,
        the GC count of the 31-bp WORD is only a noisy proxy of the read's GC: matching on it under-corrects (the
        known limit of the historical estimates); giving the normalisation the GC class of the fragment around each
        word instead (the same swappable step, another class variable) recovers the planted value."""
        o = run_cell(5, 5, unit_gc=0.60)
        self.assertLess(abs(dv(o) - 5) / 5, TOL)
        no_gc = 5 * dv(o, col="depth_ratio_no_gc")
        self.assertGreater(abs(no_gc - 5) / 5, TOL, "NEG-: one global depth must miss a GC-rich target under GC-biased coverage")
        w, nt = o["world"], o["tw"].size
        words = pd.DataFrame(dict(kmer_int=o["tw"], word_class="ARRAY", multiplicity=5))
        cw, ctx = w.control_words(K, every=3, with_context=True)
        self.assertTrue((cw == o["cw"]).all())
        k_no = nkmer.panel_dosage(words, o["counts"][:nt], {"g": (core.gc_count(cw, K), o["counts"][nt:])}, K,
                                  units={"ARRAY": (5.0, "unit")}, gc_model="global_trimmed_mean")[0]
        k_word = kv(o)
        k_ctx = nkmer.panel_dosage(words.assign(gc_count=w.unit_context_gc(K)), o["counts"][:nt], {"g": (ctx, o["counts"][nt:])}, K,
                                   units={"ARRAY": (5.0, "unit")})[0]
        e_no, e_word, e_ctx = (abs(float(x) - 5) / 5 for x in (k_no.estimate.iloc[0], k_word, k_ctx.estimate.iloc[0]))
        print("\nGC-rich unit (60 %% GC), planted 5: k-mer no GC step %.2f, word-GC classes %.2f, fragment-GC classes %.2f; depth %.2f, depth no GC step %.2f"
              % (k_no.estimate.iloc[0], k_word, k_ctx.estimate.iloc[0], dv(o), no_gc))
        self.assertGreater(e_no, TOL)
        self.assertLess(e_word, e_no)                       # word-GC matching helps ...
        self.assertGreater(e_word, 0.05)                    # ... but under-corrects (stated limit)
        self.assertLess(e_ctx, TOL)                         # fragment-GC classes recover the planted value


if __name__ == "__main__":
    unittest.main()
