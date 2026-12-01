"""Profile engine: hand-calculated values, NA rules, effective windows, flags. Synthetic inputs only."""
import collections
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aamultik                                                    # noqa: E402
from aamultik import profiles, legacy, fixture                     # noqa: E402
from aamultik.settings import SETTINGS, with_overrides             # noqa: E402
from aamultik.rng import SplitMix64                                # noqa: E402


def w40b_lowcomp_fraction(s, w=12, thr=2.2):
    """verbatim copy of W40b code/common.py lowcomp_fraction (regression reference)"""
    n = len(s)
    if n < w:
        return 0.0
    cov = np.zeros(n, bool)
    for i in range(n - w + 1):
        c = collections.Counter(s[i:i + w])
        p = np.array(list(c.values())) / w
        if -(p * np.log2(p)).sum() < thr:
            cov[i:i + w] = True
    return cov.mean()


def w40b_redundancy(s, k=4):
    """verbatim copy of W40b code/common.py redundancy"""
    n = len(s) - k + 1
    if n <= 0:
        return 0.0
    return 1 - len({s[i:i + k] for i in range(len(s) - k + 1)}) / n


class HandCalculated(unittest.TestCase):
    def test_counts_exact_and_sparse(self):
        p = profiles.build_profile("x", "AAAAC")
        self.assertEqual(p.by_k[2].as_dict(), {"AA": 3, "AC": 1})
        self.assertEqual(p.by_k[4].as_dict(), {"AAAA": 1, "AAAC": 1})
        self.assertEqual((p.by_k[2].n_windows, p.by_k[2].n_valid, p.by_k[2].n_distinct), (4, 4, 2))

    def test_pair_measures_by_hand(self):
        # A = ACACAC : AC x3, CA x2 ; B = ACACGG : AC x2, CA x1, CG x1, GG x1   (k = 2)
        r = profiles.compare("ACACAC", "ACACGG").rows[0]
        self.assertEqual(r["k"], 2)
        self.assertEqual((r["shared_distinct"], r["sum_min"], r["sum_max"]), (2, 3, 7))
        self.assertAlmostEqual(r["jaccard_set"], 2 / 4)             # {AC, CA} of {AC, CA, CG, GG}
        self.assertAlmostEqual(r["jaccard_multiset"], 3 / 7)        # min 2 + 1, max 3 + 2 + 1 + 1
        self.assertAlmostEqual(r["containment_a_in_b"], 3 / 5)
        self.assertAlmostEqual(r["containment_b_in_a"], 3 / 5)
        self.assertAlmostEqual(r["containment_set_a_in_b"], 2 / 2)
        self.assertAlmostEqual(r["containment_set_b_in_a"], 2 / 4)
        self.assertNotEqual(r["jaccard_set"], r["jaccard_multiset"])   # two outputs, not one

    def test_identical_and_disjoint(self):
        s = "MKTAYIAKQRQISFVKSHFSRQ"
        for r in profiles.compare(s, s).rows:
            self.assertEqual(r["jaccard_set"], 1.0)
            self.assertEqual(r["jaccard_multiset"], 1.0)
        r4 = profiles.compare("ACDEFGHIKL", "MNPQRSTVWY").get("jaccard_multiset", 4)
        self.assertEqual(r4, 0.0)                                   # assessed and truly 0, not NA

    def test_k8_codes_do_not_collide(self):
        rng = SplitMix64(7, "k8")
        s = fixture.rand_protein(400, rng)
        p = profiles.build_profile("x", s)
        ref = collections.Counter(s[i:i + 8] for i in range(len(s) - 7))
        self.assertEqual(p.by_k[8].as_dict(), dict(ref))
        self.assertEqual(profiles.decode_kmer(int(p.by_k[8].codes[0]), 8), min(ref))   # sorted codes = alphabet order


class NotAssessable(unittest.TestCase):
    def test_short_sequence_is_NA_not_zero(self):
        pr = profiles.compare("MKTAYI", "MKTAYI")                    # 6 residues: k = 7, 8 have no window
        self.assertEqual(pr.get("jaccard_set", 6), 1.0)
        for k in (7, 8):
            self.assertTrue(math.isnan(pr.get("jaccard_set", k)))
            self.assertTrue(math.isnan(pr.get("jaccard_multiset", k)))
            self.assertTrue(math.isnan(pr.get("containment_a_in_b", k)))
            self.assertEqual(pr.get("k_status", k), "NA_NO_VALID_WINDOWS")
        self.assertIn("NA_AT_K7_8", pr.flags)
        self.assertIn("SHORT_SEQUENCE", pr.flags)

    def test_ambiguous_residues_skip_windows_and_are_counted(self):
        a = "ACDEFGHIKLMNPQRSTVWY"
        b = "ACDEFGHIKXMNPQRSTVWY"
        pr = profiles.compare(a, b)
        r = pr.rows[2]                                              # k = 4
        self.assertEqual((r["windows_b"], r["skipped_b"], r["valid_b"]), (17, 4, 13))
        self.assertEqual(r["shared_distinct"], 13)
        self.assertAlmostEqual(r["containment_b_in_a"], 1.0)        # every valid window of B is in A
        self.assertAlmostEqual(r["containment_a_in_b"], 13 / 17)
        self.assertIn("NONSTANDARD_RESIDUES", pr.flags)

    def test_all_ambiguous_is_NA(self):
        pr = profiles.compare("XXXXXXXXXX", "ACDEFGHIKL")
        self.assertTrue(all(math.isnan(v) for v in pr.vector("jaccard_multiset")))

    def test_few_windows_flag_uses_the_c06_precedent(self):
        pr = profiles.compare("ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWY")
        self.assertEqual(pr.get("k_status", 4), "FEW_WINDOWS")       # 17 valid 4-mers < 30
        s = with_overrides({"na_below_valid_windows": 30})
        self.assertTrue(math.isnan(profiles.compare("ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWY", settings=s).get("jaccard_set", 4)))

    def test_terminal_stop_and_case(self):
        self.assertEqual(profiles.clean_sequence(" mkta\nyi* "), "MKTAYI")


class DirectionalContainment(unittest.TestCase):
    def setUp(self):
        self.full = fixture.rand_protein(300, SplitMix64(11, "full"))

    def test_POS_truncation_is_asymmetric(self):
        half = self.full[:150]
        pr = profiles.compare(self.full, half)
        for k in (3, 4, 5, 6):
            self.assertAlmostEqual(pr.get("containment_b_in_a", k), 1.0)           # the half is inside the full protein
            self.assertLess(pr.get("containment_a_in_b", k), 0.55)
            self.assertGreater(pr.get("containment_a_in_b", k), 0.45)
        self.assertIn("LENGTH_RATIO_LOW", pr.flags)

    def test_POS_domain_inside_multidomain_protein(self):
        dom = self.full[100:170]
        host = fixture.rand_protein(120, SplitMix64(11, "n")) + dom + fixture.rand_protein(200, SplitMix64(11, "c"))
        pr = profiles.compare(dom, host)
        self.assertAlmostEqual(pr.get("containment_a_in_b", 5), 1.0)               # domain retained
        self.assertLess(pr.get("containment_b_in_a", 5), 0.25)                     # host mostly elsewhere
        self.assertLess(pr.get("jaccard_multiset", 5), 0.25)                       # Jaccard alone would hide the retention

    def test_NEG_shuffled_partner(self):
        sh = fixture.shuffled(self.full, SplitMix64(11, "sh"))
        pr = profiles.compare(self.full, sh)
        self.assertLess(pr.get("jaccard_multiset", 4), 0.03)
        self.assertEqual(pr.get("jaccard_multiset", 6), 0.0)
        self.assertGreater(pr.get("jaccard_multiset", 2), 0.2)                     # k = 2 is composition, not homology


class ProteinHasNoReverseComplement(unittest.TestCase):
    def test_reversed_protein_is_a_different_sequence(self):
        s = fixture.rand_protein(200, SplitMix64(3, "rc"))
        pr = profiles.compare(s, s[::-1])
        self.assertLess(pr.get("jaccard_set", 4), 0.05)             # no canonical form: orientation is kept as written


class SequenceFlags(unittest.TestCase):
    def test_lowcomp_equals_w40b_definition(self):
        rng = SplitMix64(5, "lc")
        seqs = [fixture.rand_protein(n, rng) for n in (11, 12, 40, 150, 333)]
        seqs += ["Q" * 40 + fixture.rand_protein(60, rng), "SGSGSGSGSGSGSGSGSGSG", "ACDEFGHIKLMNPQRSTVWY" * 3, "AX" * 30]
        for s in seqs:
            self.assertAlmostEqual(profiles.lowcomp_fraction(s), float(w40b_lowcomp_fraction(s)), places=12)

    def test_redundancy_equals_w40b_definition(self):
        rng = SplitMix64(5, "red")
        for s in [fixture.rand_protein(200, rng), "ACDE" * 20, "Q" * 50]:
            self.assertAlmostEqual(profiles.build_profile("x", s).redundancy4, w40b_redundancy(s), places=12)

    def test_POS_low_complexity_flag_and_NEG_plain_sequence(self):
        rng = SplitMix64(5, "flag")
        plain = fixture.rand_protein(200, rng)
        lowc = plain[:60] + "Q" * 80 + plain[60:]
        self.assertIn("LOW_COMPLEXITY_A", profiles.compare(lowc, plain).flags)
        self.assertNotIn("LOW_COMPLEXITY_B", profiles.compare(lowc, plain).flags)

    def test_set_jaccard_ignores_repeat_copy_number_multiset_does_not(self):
        unit = fixture.rand_protein(30, SplitMix64(5, "unit"))
        a, b = unit * 2, unit * 6
        pr = profiles.compare(a, b)
        self.assertEqual(pr.get("jaccard_set", 4), 1.0)
        self.assertLess(pr.get("jaccard_multiset", 4), 0.4)
        self.assertAlmostEqual(pr.get("containment_a_in_b", 4), 1.0)


class FunctionApi(unittest.TestCase):
    def test_pair_similarity_record(self):
        a = fixture.rand_protein(120, SplitMix64(9, "a"))
        b = fixture.mutate(a, 0.9, SplitMix64(9, "b"))
        d = aamultik.pair_similarity(a, b, "a", "b")
        self.assertEqual(d["schema"], aamultik.SCHEMA_VERSION)
        for m in aamultik.MEASURES:
            for k in SETTINGS["ks"]:
                self.assertIn("%s_k%d" % (m, k), d)
        self.assertEqual(d["legacy_j4_distinct_set"], legacy.legacy_j4_distinct_set(a, b))
        self.assertAlmostEqual(d["legacy_j4_distinct_set"], d["jaccard_set_k4"], places=12)
        t = aamultik.score_pairs({"a": a, "b": b}, [("a", "b"), ("b", "a")])
        self.assertEqual(len(t), 2)
        self.assertAlmostEqual(t.loc[0, "containment_a_in_b_k4"], t.loc[1, "containment_b_in_a_k4"])


if __name__ == "__main__":
    unittest.main()
