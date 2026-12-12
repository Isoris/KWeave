"""Regression: the legacy measures are kept exactly.

Three layers
  1. frozen copies in aamultik/legacy.py  ==  the functions cut out of the LIVE legacy scripts (skipped when the
     drive with those scripts is not reachable);
  2. legacy_j4_distinct_set reproduces 12 stored jaccard4 values of the table of record (frozen real fixture);
  3. where both are defined, the new sparse engine gives the same numbers; where they differ by design
     (non-standard residues, sequences shorter than k) the difference is asserted, so it cannot change silently.
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aamultik                                                    # noqa: E402
from aamultik import legacy, profiles, fixture, pipeline, selftest  # noqa: E402
from aamultik.rng import SplitMix64                                # noqa: E402


def cases():
    """synthetic sequence pairs covering identity levels, repeats, non-standard residues and short sequences"""
    rng = SplitMix64(41, "legacy-cases")
    out = []
    for n in (30, 90, 250, 600):
        a = fixture.rand_protein(n, rng)
        for ident in (1.0, 0.97, 0.85, 0.6):
            out.append((a, fixture.mutate(a, ident, rng)))
        out.append((a, fixture.shuffled(a, rng)))
        out.append((a, a[: n // 2]))
    unit = fixture.rand_protein(25, rng)
    out += [(unit * 3, unit * 7), ("Q" * 60, "Q" * 20 + "SG" * 20), ("ACDEFGHIK", "ACDEFGHIK"),
            ("ACD", "ACD"), ("ACDE", "ACDF"), ("", "ACDEFG"), ("ACDEFGHIKXXMNPQRST", "ACDEFGHIKLMNPQRST"),
            ("MKTAYIAKQR*", "MKTAYIAKQR")]
    return out


class FrozenEqualsLive(unittest.TestCase):
    """the frozen copies against the scripts that produced the tables of record"""

    def _live(self, key, names, extra=None):
        path = legacy.SOURCES[key]
        if not os.path.isfile(path):
            self.skipTest("live legacy script not reachable: %s" % path)
        return legacy.load_live_functions(path, names, extra)

    def test_s1_distinct_set_j4(self):
        live = self._live("s1", ["kmers"])["kmers"]
        for a, b in cases():
            a, b = legacy.legacy_prepare(a), legacy.legacy_prepare(b)
            ka, kb = live(a), live(b)
            self.assertEqual(legacy.legacy_j4_distinct_set(a, b), len(ka & kb) / max(1, len(ka | kb)))   # expression of s1 work()

    def test_w40b_measures(self):
        live = self._live("w40b", ["kset", "kcount", "measures"])["measures"]
        for a, b in cases():
            for k in (2, 3, 4, 5, 6):
                self.assertEqual(legacy.legacy_w40b_measures(a, b, k), live(a, b, k))
                self.assertEqual(legacy.legacy_w40b_measures(a, b, 4)[0], legacy.legacy_j4_distinct_set(a, b))

    def test_c06_weighted_jaccard(self):
        f = self._live("c06", ["AA20", "kmer_counts", "kmer_metrics"])
        for a, b in cases():
            want = f["kmer_metrics"](f["kmer_counts"](a)[0], f["kmer_counts"](b)[0])
            got = legacy.c06_kmer_metrics(legacy.c06_kmer_counts(a)[0], legacy.c06_kmer_counts(b)[0])
            for x, y in zip(got, want):
                self.assertTrue(x == y or (math.isnan(x) and math.isnan(y)))


REAL_FIXTURE_MISSING = ("real regression fixture %s / %s is not in this copy: tools/sync_from_lanes.py excludes it on purpose "
                        "(real protein sequences of the table of record); it is built in the lane by tools/build_real_regression_fixture.py. "
                        "The test runs where the lane fixture exists; it is never faked" % (selftest.REAL_FASTA, selftest.REAL_TSV))


def real_fixture_missing():
    return not (os.path.isfile(selftest.REAL_FASTA) and os.path.isfile(selftest.REAL_TSV))


class StoredValuesOfRecord(unittest.TestCase):
    @unittest.skipIf(real_fixture_missing(), REAL_FIXTURE_MISSING)
    def test_legacy_j4_reproduces_stored_jaccard4(self):
        seqs = pipeline.read_fasta(selftest.REAL_FASTA)
        t = pipeline.read_tsv(selftest.REAL_TSV)
        self.assertEqual(len(t), 12)
        for a, b, stored in zip(t["seq_a"], t["seq_b"], t["stored_jaccard4"]):
            self.assertEqual(aamultik.legacy_j4_distinct_set(seqs[a], seqs[b]), float(stored))   # exact, not approximate
        vals = [float(x) for x in t["stored_jaccard4"]]
        self.assertEqual((min(vals), max(vals)), (0.0, 1.0))        # the fixture spans the range


class LegacyVersusSparseEngine(unittest.TestCase):
    def test_equal_on_standard_sequences_at_least_k_long(self):
        n = 0
        for a, b in cases():
            if min(len(a), len(b)) < 4 or set(a + b) - set(profiles.ALPHABET):
                continue
            pr = profiles.compare(a, b)
            self.assertAlmostEqual(pr.get("jaccard_set", 4), legacy.legacy_j4_distinct_set(a, b), places=14)
            self.assertAlmostEqual(pr.get("jaccard_multiset", 4), legacy.legacy_weighted_jaccard_c06(a, b), places=14)
            for k in (2, 3, 4, 5, 6):
                if min(len(a), len(b)) < k:
                    continue                                             # legacy 0, new engine NA (asserted below)
                jac, wj, cont = legacy.legacy_w40b_measures(a, b, k)
                self.assertAlmostEqual(pr.get("jaccard_set", k), jac, places=14)
                self.assertAlmostEqual(pr.get("jaccard_multiset", k), wj, places=14)
                # W40b "containment of the smaller set" = the larger of the two directional set containments
                self.assertAlmostEqual(max(pr.get("containment_set_a_in_b", k), pr.get("containment_set_b_in_a", k)), cont, places=14)
            n += 1
        self.assertGreater(n, 20)

    def test_set_score_is_not_replaced_by_the_weighted_score(self):
        unit = fixture.rand_protein(25, SplitMix64(41, "u"))
        a, b = unit * 3, unit * 7
        self.assertEqual(legacy.legacy_j4_distinct_set(a, b), 1.0)
        self.assertLess(legacy.legacy_weighted_jaccard_c06(a, b), 0.5)
        d = aamultik.pair_similarity(a, b)
        self.assertEqual(d["legacy_j4_distinct_set"], 1.0)                       # the named mode keeps the set definition
        self.assertNotEqual(d["legacy_j4_distinct_set"], d["legacy_j4_weighted_c06"])

    def test_documented_differences(self):
        # shorter than k: legacy 0 (max(1, ...) guard), new engine NA
        self.assertEqual(legacy.legacy_j4_distinct_set("ACD", "ACD"), 0.0)
        self.assertTrue(math.isnan(profiles.compare("ACD", "ACD").get("jaccard_set", 4)))
        # non-standard residue: legacy keeps the window as a k-mer, new engine skips it
        a, b = "ACDEFGHIKXXMNPQRST", "ACDEFGHIKXXMNPQRST"
        self.assertEqual(legacy.legacy_j4_distinct_set(a, b), 1.0)
        r = [x for x in profiles.compare(a, b).rows if x["k"] == 4][0]
        self.assertEqual(r["skipped_a"], 5)
        self.assertEqual(r["valid_a"], 10)
        # the c06 weighted score skips those windows too: nan when neither side has a valid window, 0 when one
        # side has none; the new engine gives NA in both cases
        self.assertTrue(math.isnan(legacy.legacy_weighted_jaccard_c06("XXXXXX", "XXXXX")))
        self.assertEqual(legacy.legacy_weighted_jaccard_c06("XXXXXX", "ACDEFG"), 0.0)
        self.assertTrue(math.isnan(profiles.compare("XXXXXX", "ACDEFG").get("jaccard_multiset", 4)))
        # terminal stop: the legacy scripts strip it before the k-mer step; the wrapper does the same
        self.assertEqual(aamultik.legacy_j4_distinct_set("MKTAYIAKQR*", "MKTAYIAKQR"), 1.0)

    def test_whole_fixture_reference_table(self):
        seqs = pipeline.read_fasta(fixture.paths()["fasta"])
        ref = pipeline.read_tsv(fixture.paths()["reference_pairs"])
        _, wide = pipeline.pair_tables(seqs, ref)
        for r in wide.itertuples():
            self.assertEqual(r.legacy_j4_distinct_set, legacy.legacy_j4_distinct_set(seqs[r.seq_a], seqs[r.seq_b]))
            self.assertAlmostEqual(r.legacy_j4_distinct_set, r.jaccard_set_k4, places=14)


if __name__ == "__main__":
    unittest.main()
