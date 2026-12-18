"""Unit tests of kweave03.evidence (the hogweave_graph object tests stay with HOGweave, KWeave REVIEW 2.3 reason 3), kweave03.crossinfo and kweave03.schemas (synthetic data)."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import evidence as E, crossinfo as X, schemas as SC  # noqa: E402


def _meas(vals):
    rows = []
    for ch, (d, st, nr) in vals.items():
        rows.append(dict(benchmark="B", object_id="o", level="copy", fish_id="F001", channel=ch, dosage=d, lo=np.nan, hi=np.nan,
                         state=st, n_regions=nr, n_words=100))
    return pd.DataFrame(rows)


CH = pd.DataFrame([
    dict(benchmark="B", channel="copy_k31", estimator_family="word_dosage", dependence_block="copy", block_label="diagnostic copy words", block_primary=True, has_state=True, shares_reads_with="", shares_words_with="", source="t"),
    dict(benchmark="B", channel="copy_k51", estimator_family="word_dosage", dependence_block="copy", block_label="diagnostic copy words", block_primary=False, has_state=True, shares_reads_with="", shares_words_with="copy_k31", source="t"),
    dict(benchmark="B", channel="junction", estimator_family="word_dosage", dependence_block="junction", block_label="junction words", block_primary=True, has_state=True, shares_reads_with="", shares_words_with="", source="t"),
    dict(benchmark="B", channel="cds_depth", estimator_family="mapped_depth", dependence_block="depth", block_label="mapped CDS depth", block_primary=True, has_state=False, shares_reads_with="copy_k31", shares_words_with="", source="t"),
])


class TestEvidence(unittest.TestCase):
    def test_author_example_is_named_not_averaged(self):
        m = _meas({"copy_k31": (0.95, "presence", 20), "copy_k51": (0.97, "presence", 20), "junction": (0.90, "presence", 8), "cds_depth": (0.20, None, np.nan)})
        ev = E.multi_marker_evidence(m, CH)
        cs = E.combined_status(ev).iloc[0]
        self.assertEqual(cs.combined_status, "DISAGREEMENT")
        self.assertIn("diagnostic copy words represented", cs.combined_state_name)
        self.assertIn("mapped CDS depth depleted", cs.combined_state_name)
        self.assertEqual(cs.n_dependence_blocks, 3)                         # 4 channels, 3 blocks
        self.assertEqual(cs.n_independent_pieces_of_evidence, 3)
        self.assertEqual(cs.n_channels_not_independent, 1)
        self.assertNotIn("mean", cs.values_by_block)
        self.assertTrue(cs.averaged_across_channels.startswith("no"))

    def test_concordant_single_block_and_not_assessable(self):
        m = _meas({"copy_k31": (0.95, "presence", 20), "junction": (0.9, "presence", 8), "cds_depth": (0.9, None, np.nan)})
        self.assertEqual(E.combined_status(E.multi_marker_evidence(m, CH)).iloc[0].combined_status, "CONCORDANT")
        m = _meas({"copy_k31": (0.95, "presence", 20), "copy_k51": (0.2, "absent", 20)})
        cs = E.combined_status(E.multi_marker_evidence(m, CH)).iloc[0]
        self.assertEqual(cs.combined_status, "SINGLE_BLOCK")                # two channels of ONE block are one piece of evidence
        self.assertTrue(cs.any_within_block_disagreement)
        m = _meas({"copy_k31": (0.5, "ambiguous", 20), "junction": (0.9, "presence", 2)})
        self.assertEqual(E.combined_status(E.multi_marker_evidence(m, CH)).iloc[0].combined_status, "NOT_ASSESSABLE")

    def test_words_not_observed_and_depth_depleted_are_concordant(self):
        m = _meas({"copy_k31": (0.02, "absent", 20), "cds_depth": (0.05, None, np.nan)})
        cs = E.combined_status(E.multi_marker_evidence(m, CH)).iloc[0]
        self.assertEqual(cs.combined_status, "CONCORDANT")
        self.assertNotIn("deletion", cs.combined_state_name)


class TestCrossInfo(unittest.TestCase):
    def test_shared_words_are_refused(self):
        with self.assertRaises(ValueError):
            X.check_no_shared_words({"a", "b"}, {"p": {"b", "c"}})
        X.check_no_shared_words({"a"}, {"p": {"b"}})

    def test_held_out_share_and_shapley(self):
        rng = np.random.default_rng(0)
        fam = np.repeat(np.arange(6), 40)
        rec = np.tile(np.arange(8), 30)
        a = rng.standard_normal(240)
        b = rng.standard_normal(240)
        noise = rng.standard_normal(240)
        y = 1.0 * a + 0.5 * b + 0.3 * rng.standard_normal(240) + rec
        blocks = {"a": a[:, None], "b": b[:, None], "noise": noise[:, None]}
        full = X.held_out_explained_share(y, blocks, ["a", "b"], fam, rec)
        self.assertGreater(full, 0.85)
        self.assertAlmostEqual(X.held_out_explained_share(y, blocks, [], fam, rec), 0.0, places=9)
        self.assertLess(X.held_out_explained_share(y, blocks, ["noise"], fam, rec), 0.03)
        inc = X.ordered_increments(y, blocks, ["a", "b", "noise"], fam, rec)
        self.assertAlmostEqual(inc[1]["cumulative"], full, places=9)
        sh, val = X.shapley_shares(y, blocks, ["a", "b", "noise"], fam, rec)
        self.assertAlmostEqual(sum(sh.values()), val[frozenset(["a", "b", "noise"])], places=9)
        self.assertGreater(sh["a"], sh["b"])
        self.assertLess(abs(sh["noise"]), 0.02)


class TestSchemas(unittest.TestCase):
    def test_fifteen_standard_outputs_and_register(self):
        self.assertEqual(len(SC.SCHEMAS), 16)          # 15 standard outputs + the A.1 split-sample discovery table
        for n in ("CROSS_INFORMATION_MATRIX.tsv", "INCREMENTAL_RESOLUTION_INFORMATION.tsv", "UNIQUE_SHARED_EXPLANATION.tsv"):
            self.assertEqual(SC.SCHEMAS[n]["phase"], "interface")
            for c in SC.REGISTER:
                self.assertIn(c, SC.SCHEMAS[n]["columns"])
        with self.assertRaises(ValueError):
            SC.validate(pd.DataFrame(dict(a=[1])), "CONTRAST_STABILITY.tsv")


if __name__ == "__main__":
    unittest.main()
