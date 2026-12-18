"""Unit tests of kweave03.repconfig (schemas, guard, part-3 primitives) on synthetic profiles."""
import os
import sys
import unittest

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import repconfig as RC  # noqa: E402


class TestRepConfig(unittest.TestCase):
    def test_six_parts_have_schemas_and_wl59_mapping(self):
        self.assertEqual(sorted({v["part"] for v in RC.RCR_SCHEMAS.values()}), [1, 2, 3, 4, 5, 6])
        for n, v in RC.RCR_SCHEMAS.items():
            self.assertTrue(v["wl59_mapping"], n)
        self.assertEqual(set(RC.CANDIDATE_MODELS), {"two_state", "three_state_diploid", "several_haplotypes", "continuous", "mosaic"})
        self.assertEqual(len(RC.GUARD), 4)

    def test_guard_refuses_inference_words(self):
        for bad in ("the lower group arose by deletion", "ancestral configuration", "phased haplotype A", "Mendelian segregation"):
            with self.assertRaises(ValueError):
                RC.check_wording(bad)
        RC.check_wording("reference words not observed in the lower group")

    def test_nested_alternative_and_proportional(self):
        up = np.ones((5, 6))
        low_nested = np.ones((5, 6))
        low_nested[:, 4:] = 0.0
        r = RC.relationship_summary(low_nested, up, 0.25)
        self.assertEqual(r["containment_a_in_b"], 1.0)
        self.assertAlmostEqual(r["containment_b_in_a"], 4 / 6)
        self.assertAlmostEqual(r["jaccard"], 4 / 6)
        self.assertIn("subset", r["relationship_reading"])
        alt = np.ones((5, 6))
        alt[:, :2] = 0.0
        r = RC.relationship_summary(low_nested, alt, 0.25)
        self.assertLess(r["containment_a_in_b"], 1.0)
        self.assertLess(r["containment_b_in_a"], 1.0)
        self.assertIn("each group", r["relationship_reading"])
        r = RC.relationship_summary(0.5 * up, up, 0.25)                      # same composition, half the dosage
        self.assertAlmostEqual(r["bray_curtis"], 1 / 3)
        self.assertAlmostEqual(r["bray_curtis_after_total_dosage_normalisation"], 0.0)
        self.assertAlmostEqual(r["total_dosage_ratio_a_over_b"], 0.5)
        self.assertAlmostEqual(r["copywise_ratio_cv"], 0.0)

    def test_difference_profile_shares_sum_to_one(self):
        rng = np.random.default_rng(0)
        a, b = 1 + 0.1 * rng.random((4, 7)), 0.6 + 0.1 * rng.random((6, 7))
        d = RC.difference_profile(a, b)
        self.assertAlmostEqual(float(d["share_of_total_difference"].sum()), 1.0)
        self.assertAlmostEqual(float(np.nansum(RC.normalise_total(a), axis=1)[0]), 1.0)
        self.assertAlmostEqual(float(d["difference_normalised"].sum()), 0.0)


if __name__ == "__main__":
    unittest.main()


class TestMolRep(unittest.TestCase):
    def test_eleven_outputs(self):
        from kweave_measure import molrep as MR
        self.assertEqual(len(MR.MOLREP_SCHEMAS), 11)
        self.assertIn("share_of_previous_residual_explained", MR.MOLREP_SCHEMAS["RESIDUAL_EXPLANATION_PARTITION.tsv"]["columns"])
        self.assertIn("measurement_basis", MR.MOLREP_SCHEMAS["FISH_DOMAIN_REPRESENTATION.tsv"]["columns"])

    def test_nested_residual_partition(self):
        from kweave_measure import molrep as MR
        r = MR.nested_residual_partition([("a", 0.40), ("b", 0.70), ("c", 0.70), ("d", 0.64)])
        self.assertAlmostEqual(r[0]["incremental_percentage_points"], 40.0)
        self.assertAlmostEqual(r[1]["incremental_percentage_points"], 30.0)
        self.assertAlmostEqual(r[1]["share_of_previous_residual_explained"], 0.5)      # 30 points of a 60-point residual
        self.assertAlmostEqual(r[2]["share_of_previous_residual_explained"], 0.0)
        self.assertLess(r[3]["share_of_previous_residual_explained"], 0)               # held-out share can fall
        self.assertAlmostEqual(r[3]["residual_after"], 0.36)
