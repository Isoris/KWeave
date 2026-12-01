"""Six-frame candidates: translation, coordinates, planted copies (POS-), broken ORFs, decoys (NEG-)."""
import importlib.util
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aamultik import sixframe, fixture, pipeline                   # noqa: E402
from aamultik.rng import SplitMix64                                # noqa: E402

H08 = "F:/data/Siluriformes_comparative_v1.0/_hemizygous_arrays_2026-10-30/code/h08_genome_check.py"


class Translation(unittest.TestCase):
    def test_known_codons(self):
        self.assertEqual(sixframe.translate("ATGGCCAAATAA"), "MAK*")
        self.assertEqual(sixframe.translate("ATGNCCAAA"), "MXK")
        self.assertEqual(sixframe.translate("atggcc"), "MA")
        self.assertEqual(sixframe.translate("ATGGC"), "M")              # incomplete last codon dropped
        self.assertEqual(len(sixframe.CODON), 64)
        self.assertEqual(sorted(set(sixframe.CODON.values())), sorted("ACDEFGHIKLMNPQRSTVWY*"))

    def test_reverse_complement(self):
        self.assertEqual(sixframe.reverse_complement("ATGCN"), "NGCAT")
        fr = dict(((s, f), aa) for s, f, aa in sixframe.six_frames("TTATTTGGCCAT"))     # rc of ATGGCCAAATAA
        self.assertEqual(fr[("-", 0)], "MAK*")

    def test_back_translation_round_trip(self):
        p = fixture.rand_protein(120, SplitMix64(2, "bt"))
        self.assertEqual(sixframe.translate(sixframe.back_translate(p, SplitMix64(2, "codons"))), p)

    def test_equal_to_the_live_h08_translation(self):
        """the existing six-frame search (h08_genome_check.py, reused by W38) translates the same way"""
        if not os.path.isfile(H08):
            self.skipTest("live h08_genome_check.py not reachable")
        try:
            spec = importlib.util.spec_from_file_location("h08_live", H08)
            h08 = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(h08)                                 # imports only; its main block is guarded
        except ImportError as e:
            self.skipTest("h08 needs a module that is not installed: %s" % e)
        rng = SplitMix64(8, "dna")
        dna = "".join(rng.choice("ACGT") for _ in range(900)) + "NNN" + "".join(rng.choice("ACGT") for _ in range(301))
        letters = h08.ALPH + "*X"
        want = [("+-"[st], f, "".join(letters[i] for i in aa)) for st, f, aa in h08.six_frames(dna.encode())]
        self.assertEqual(want, sixframe.six_frames(dna))


class SegmentsAndCoordinates(unittest.TestCase):
    def test_segments_map_back_to_the_forward_strand(self):
        rng = SplitMix64(4, "seg")
        dna = "".join(rng.choice("ACGT") for _ in range(1500))
        segs = sixframe.stop_to_stop_segments(dna, 10)
        self.assertGreater(len(segs), 5)
        self.assertEqual({s["strand"] for s in segs}, {"+", "-"})
        for s in segs:
            piece = dna[s["start0"]:s["end0"]]
            if s["strand"] == "-":
                piece = sixframe.reverse_complement(piece)
            self.assertEqual(sixframe.translate(piece), s["aa"])
            self.assertNotIn("*", s["aa"])
            self.assertGreaterEqual(len(s["aa"]), 10)


class FixtureCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = fixture.paths()
        q, w = pipeline.read_fasta(p["queries"]), pipeline.read_fasta(p["dna"])
        cls.cases = pipeline.read_tsv(p["sixframe_cases"]).set_index("case_id")
        cls.rows = {c: sixframe.score_query_vs_window(r["query_id"], q[r["query_id"]], r["window_id"], w[r["window_id"]])
                    for c, r in cls.cases.iterrows()}

    def best(self, case):
        return [r for r in self.rows[case] if r["rank"] == 1][0]

    def allf(self, case):
        return [r for r in self.rows[case] if r["row_type"] == "ALL_FRAMES"][0]

    def test_POS_forward_and_reverse_copy(self):
        for case in ("POS-forward", "POS-reverse"):
            b, c = self.best(case), self.cases.loc[case]
            self.assertEqual(b["strand"], c["planted_strand"])
            self.assertLessEqual(b["start0"], int(c["planted_start0"]))
            self.assertGreaterEqual(b["end0"], int(c["planted_end0"]))
            self.assertGreater(b["containment_query_in_target_k4"], 0.7)
            self.assertGreater(b["margin_to_next"], 0.5)
        f, r = self.best("POS-forward"), self.best("POS-reverse")
        for k in range(2, 9):                                           # the strand of the window changes nothing
            self.assertEqual(f["containment_query_in_target_k%d" % k], r["containment_query_in_target_k%d" % k])

    def test_POS_broken_orfs_are_split_but_not_lost(self):
        intact = self.allf("POS-forward")["containment_query_in_target_k4"]
        for case in ("POS-frameshift", "POS-internal-stop"):
            a = self.allf(case)
            segs = [r for r in self.rows[case] if r["row_type"] == "segment"]
            self.assertGreater(a["containment_query_in_target_k4"], intact - 0.05)
            self.assertLess(a["best_segment_containment_k4"], 0.6 * intact)
            self.assertGreater(a["all_frames_minus_best_segment_k4"], 0.3)
            two = sorted(segs, key=lambda r: -r["containment_query_in_target_k4"])[:2]
            self.assertGreater(two[1]["containment_query_in_target_k4"], 0.3)       # the second half is a candidate too
            same_frame = two[0]["frame"] == two[1]["frame"]
            self.assertEqual(same_frame, case == "POS-internal-stop")               # a stop keeps the frame, a frameshift changes it

    def test_NEG_random_window_and_decoy_query(self):
        intact = self.allf("POS-forward")["containment_query_in_target_k4"]
        for case in ("NEG-random-window", "NEG-shuffled-decoy-query"):
            a = self.allf(case)
            self.assertLess(a["containment_query_in_target_k4"], 0.1)               # chance floor of the pooled k = 4 profile
            self.assertLess(a["containment_query_in_target_k4"], 0.25 * intact)
            self.assertEqual(a["containment_query_in_target_k6"], 0.0)
            self.assertLess(a["best_segment_containment_k4"], 0.05)

    def test_all_frames_row_reports_no_jaccard(self):
        a = self.allf("POS-forward")
        self.assertTrue(np.isnan(a["jaccard_multiset_k4"]) and np.isnan(a["jaccard_set_k4"]))
        self.assertIn("jaccard_not_applicable", a["flags"])


if __name__ == "__main__":
    unittest.main()
