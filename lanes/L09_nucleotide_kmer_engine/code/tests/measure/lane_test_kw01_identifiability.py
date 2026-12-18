"""KW01 unit tests on planted loci (no lane data). Names: POS- = a planted structure that must be found;
NEG- = a structure that must NOT be reported."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import identifiability as I  # noqa: E402


def locus(copies, pattern_specs, spans=None, k=31):
    """pattern_specs: list of (dict copy->mult, n_words, n_regions, outside). Words of one pattern are spread over
    n_regions distinct regions."""
    words, inc = [], []
    w = 0
    for pi, (vec, n_words, n_regions, outside) in enumerate(pattern_specs):
        for j in range(n_words):
            words.append(dict(region=f"p{pi}_r{j % n_regions}", outside=outside, locus_mult=float(sum(vec.values())), eligible=True))
            for c, m in vec.items():
                inc.append(dict(word=w, copy=copies.index(c), mult=m))
            w += 1
    return I.LocusMarkers("T", k, copies, pd.DataFrame(words), pd.DataFrame(inc), spans or {})


class TestPatterns(unittest.TestCase):
    def test_POS_patterns_words_regions_counted(self):
        lm = locus(["a", "b"], [({"a": 1}, 30, 5, 0), ({"b": 1}, 12, 4, 0), ({"a": 1, "b": 1}, 9, 3, 0), ({"a": 2}, 4, 2, 0)])
        r = I.resolve(lm)
        p = r["patterns"]
        self.assertEqual(len(p), 4)
        self.assertEqual(sorted(p.n_words.tolist()), [4, 9, 12, 30])
        got = {(row.unit_names, row.multiplicities): (row.n_words, row.n_regions) for row in p.itertuples()}
        self.assertEqual(got[("a", "a:1")], (30, 5))
        self.assertEqual(got[("a", "a:2")], (4, 2))
        self.assertEqual(got[("a;b", "a:1;b:1")], (9, 3))
        # every word has exactly one pattern
        self.assertTrue((r["word_pattern"] >= 0).all())

    def test_multiplicity_distinguishes_patterns(self):
        lm = locus(["a", "b"], [({"a": 1, "b": 1}, 6, 3, 0), ({"a": 2, "b": 1}, 6, 3, 0)])
        r = I.resolve(lm)
        self.assertEqual(len(r["patterns"]), 2)
        s = r["summary"].query("scope == 'all_locus_confined' and min_regions == 3").iloc[0]
        self.assertEqual(s["rank"], 2)                      # (1,1) and (2,1) separate a and b by subtraction
        c = r["classes"].query("scope == 'all_locus_confined' and min_regions == 3")
        self.assertEqual(c.estimate_level.tolist(), ["COPY_BY_DIFFERENCE_ONLY"] * 2)

    def test_outside_patterns_never_in_matrix(self):
        lm = locus(["a", "b"], [({"a": 1}, 9, 3, 2), ({"b": 1}, 9, 3, 0)])
        r = I.resolve(lm)
        s = r["summary"].query("scope == 'all_locus_confined' and min_regions == 3").iloc[0]
        self.assertEqual(s["rank"], 1)
        c = r["classes"].query("scope == 'all_locus_confined' and min_regions == 3").set_index("copy")
        self.assertEqual(c.loc["a", "estimate_level"], "NO_MARKER")
        self.assertEqual(c.loc["b", "estimate_level"], "COPY_DIRECT")


class TestIdentifiability(unittest.TestCase):
    def cls(self, lm, scope="all_locus_confined", mr=3):
        r = I.resolve(lm)
        return (r["classes"].query("scope == @scope and min_regions == @mr").set_index("copy"),
                r["summary"].query("scope == @scope and min_regions == @mr").iloc[0], r)

    def test_POS_full_rank_diagonal(self):
        lm = locus(["a", "b", "c"], [({"a": 1}, 9, 3, 0), ({"b": 1}, 9, 4, 0), ({"c": 1}, 9, 5, 0)])
        c, s, _ = self.cls(lm)
        self.assertEqual(s["rank"], 3)
        self.assertEqual(s["rank_deficiency"], 0)
        self.assertAlmostEqual(s["condition_number_unweighted"], 1.0)
        self.assertTrue((c.estimate_level == "COPY_DIRECT").all())
        self.assertTrue((c.class_direct_size == 1).all())
        # weighted least squares on a diagonal design: equivalent regions = own regions
        self.assertEqual(c.equivalent_regions_weighted_least_squares.tolist(), [3.0, 4.0, 5.0])

    def test_POS_identical_copies_form_one_class_with_identifiable_sum(self):
        # b and c carry only words they share: indistinguishable; a is separate
        lm = locus(["a", "b", "c"], [({"a": 1}, 9, 3, 0), ({"b": 1, "c": 1}, 20, 6, 0)])
        c, s, _ = self.cls(lm)
        self.assertEqual(s["rank"], 2)
        self.assertEqual(c.loc["a", "estimate_level"], "COPY_DIRECT")
        for x in ("b", "c"):
            self.assertEqual(c.loc[x, "estimate_level"], "GROUP_ONLY")
            self.assertEqual(c.loc[x, "class_direct"], "b+c")
            self.assertEqual(c.loc[x, "class_structural"], "b+c")
            self.assertTrue(bool(c.loc[x, "class_structural_sum_identifiable"]))
            self.assertFalse(bool(c.loc[x, "algebraically_identifiable"]))
        self.assertEqual(s["n_copies_GROUP_ONLY"], 2)

    def test_POS_by_difference_only_is_flagged_not_direct(self):
        # b has no own words; shared (a, b) words and a's own words make b identifiable by subtraction only
        lm = locus(["a", "b"], [({"a": 1}, 30, 10, 0), ({"a": 1, "b": 1}, 30, 10, 0)])
        c, s, _ = self.cls(lm)
        self.assertEqual(s["rank"], 2)
        self.assertEqual(c.loc["a", "estimate_level"], "COPY_DIRECT")
        self.assertEqual(c.loc["b", "estimate_level"], "COPY_BY_DIFFERENCE_ONLY")
        self.assertEqual(c.loc["b", "class_direct"], "a+b")            # reporting class stays the group
        self.assertEqual(c.loc["b", "class_structural_size"], 1)
        # variance: d_b = shared - own_a -> 1/10 + 1/10 -> 5 equivalent regions
        self.assertAlmostEqual(c.loc["b", "equivalent_regions_weighted_least_squares"], 5.0, places=3)

    def test_NEG_min_regions_rule_removes_thin_patterns(self):
        lm = locus(["a", "b"], [({"a": 1}, 9, 3, 0), ({"b": 1}, 4, 2, 0)])
        c3, s3, r = self.cls(lm, mr=3)
        self.assertEqual(c3.loc["b", "estimate_level"], "NO_MARKER")
        c1 = r["classes"].query("scope == 'all_locus_confined' and min_regions == 1").set_index("copy")
        self.assertEqual(c1.loc["b", "estimate_level"], "COPY_DIRECT")

    def test_scope_copy_specific_only_ignores_shared(self):
        lm = locus(["a", "b"], [({"a": 1}, 30, 10, 0), ({"a": 1, "b": 1}, 30, 10, 0)])
        c, s, _ = self.cls(lm, scope="copy_specific_only")
        self.assertEqual(s["rank"], 1)
        self.assertEqual(c.loc["b", "estimate_level"], "NO_MARKER")

    def _nested_locus(self, with_shared_remainder=False):
        # b and c lie inside a's span and do not overlap each other; their word occurrences are listed for a as well
        spans = {"a": ("x", 0, 1000), "b": ("x", 100, 300), "c": ("x", 500, 700), "d": ("x", 2000, 3000)}
        words, inc = [], []

        def add(copies_mult, n, nreg, tag, lmult=1.0):
            for j in range(n):
                words.append(dict(region=f"{tag}{j % nreg}", outside=0, locus_mult=lmult, eligible=True))
                for ci, m in copies_mult.items():
                    inc.append(dict(word=len(words) - 1, copy=ci, mult=m))
        add({0: 1}, 40, 10, "a")            # remainder of a
        add({0: 1, 1: 1}, 20, 5, "ab")      # inside b (listed for a and b; one occurrence)
        add({0: 1, 2: 1}, 12, 4, "ac")      # inside c
        add({3: 1}, 9, 3, "d")
        if with_shared_remainder:
            add({0: 2, 1: 1}, 6, 3, "rb", 2.0)   # one occurrence in a's remainder + one inside b
        return I.LocusMarkers("T", 31, ["a", "b", "c", "d"], pd.DataFrame(words), pd.DataFrame(inc), spans)

    def test_POS_disjoint_nested_records_keep_their_own_segments(self):
        # phase 1.1 (verifier F1): nested records that are disjoint are NOT merged; each is estimated from its own segment
        r = I.resolve(self._nested_locus())
        c = r["classes"].query("scope == 'all_locus_confined' and min_regions == 3").set_index("copy")
        s = r["summary"].query("scope == 'all_locus_confined' and min_regions == 3").iloc[0]
        self.assertEqual(s["n_physical_units"], 4)
        self.assertEqual(s["n_nested_records"], 2)
        self.assertEqual(s["rank"], 4)
        self.assertEqual(r["unit_names"], ["a[remainder]", "b", "c", "d"])
        for x, n in (("b", 5), ("c", 4), ("d", 3)):
            self.assertEqual(c.loc[x, "estimate_level"], "COPY_DIRECT")
            self.assertEqual(c.loc[x, "own_pattern_regions"], n)
            self.assertEqual(c.loc[x, "class_direct"], x)
        self.assertEqual(c.loc["b", "segment_type"], "nested segment")
        self.assertEqual(c.loc["b", "nested_in"], "a")
        self.assertEqual(c.loc["a", "estimate_level"], "COMPOSITE_CONTAINER")
        self.assertEqual(c.loc["a", "segment_type"], "container remainder")
        self.assertEqual(c.loc["a", "nested_records"], "b+c")
        self.assertEqual(c.loc["a", "own_pattern_regions"], 10)      # the remainder only, not the nested segments
        self.assertEqual(int(s["n_copies_COMPOSITE_CONTAINER"]), 1)
        self.assertEqual(int(s["n_classes_direct_size_ge2"]), 0)
        # double listing is counted before the segment step and gone after it
        self.assertEqual(r["diag"]["n_words_copy_incidence_above_locus_occurrences"], 0)
        self.assertEqual(r["diag"]["n_word_segment_multiplicities_negative_set_to_0"], 0)
        seg = r["segment_inc"]
        self.assertEqual(len(seg), 40 + 20 + 12 + 9)                 # one row per word: every word sits in ONE segment

    def test_POS_word_in_remainder_and_nested_segment_is_shared_pattern(self):
        r = I.resolve(self._nested_locus(with_shared_remainder=True))
        p = r["patterns"]
        got = {row.multiplicities: row.n_words for row in p.itertuples()}
        self.assertEqual(got["a[remainder]:1;b:1"], 6)               # 2 - 1 = 1 in the remainder, 1 in b
        self.assertEqual(got["b:1"], 20)

    def test_segment_chain_and_negative_remainder(self):
        # c inside b inside a: each parent loses only its DIRECT child's occurrences
        spans = {"a": ("x", 0, 1000), "b": ("x", 100, 500), "c": ("x", 200, 300)}
        self.assertEqual(I.direct_parent(["a", "b", "c"], spans), {"b": "a", "c": "b"})
        words = pd.DataFrame([dict(region="r0", outside=0, locus_mult=1.0, eligible=True)] * 3)
        inc = pd.DataFrame([dict(word=0, copy=0, mult=1), dict(word=0, copy=1, mult=1), dict(word=0, copy=2, mult=1),   # inside c
                            dict(word=1, copy=0, mult=1), dict(word=1, copy=1, mult=1),                                # inside b, outside c
                            dict(word=2, copy=1, mult=1)])                                                             # listed for b, missing for a
        lm = I.LocusMarkers("T", 31, ["a", "b", "c"], words, inc, spans)
        seg, n_neg = I.segment_incidence(lm, I.direct_parent(lm.copies, spans))
        got = {(int(r.word), int(r.copy)): int(r.mult) for r in seg.itertuples()}
        self.assertEqual(got, {(0, 2): 1, (1, 1): 1, (2, 1): 1})
        self.assertEqual(n_neg, 1)                                   # word 2: a's remainder would be -1 -> set to 0, counted

    def test_single_unit_words_follow_the_copy_specific_eligibility(self):
        lm = self._nested_locus()
        lm.words["eligible_single"] = [i % 2 == 0 for i in range(len(lm.words))]
        r = I.resolve(lm)
        p = r["patterns"].set_index("multiplicities")
        self.assertEqual(p.loc["b:1", "n_words_eligible"], 10)

    def test_NEG_without_spans_no_nesting_is_assumed(self):
        lm = locus(["a", "b"], [({"a": 1}, 30, 10, 0), ({"a": 1, "b": 1}, 30, 10, 0)])
        r = I.resolve(lm)
        self.assertEqual(r["container_of"], {})

    def test_nesting_identical_spans_and_chain(self):
        sp = {"a": ("x", 0, 100), "b": ("x", 0, 100), "c": ("x", 10, 20), "d": ("y", 10, 20)}
        n = I.nesting(["a", "b", "c", "d"], sp)
        self.assertEqual(n, {"b": "a", "c": "a"})
        self.assertEqual(I.direct_parent(["a", "b", "c", "d"], sp), {"b": "a", "c": "b"})

    def test_rank_deficient_chain_group_sum(self):
        # only pairwise sums a+b and b+c observed: no unit identifiable; a - c identifiable but the plain sum is not
        lm = locus(["a", "b", "c"], [({"a": 1, "b": 1}, 9, 3, 0), ({"b": 1, "c": 1}, 9, 3, 0)])
        c, s, _ = self.cls(lm)
        self.assertEqual(s["rank"], 2)
        self.assertEqual(s["n_units_algebraically_identifiable"], 0)
        self.assertTrue((c.class_structural == "a+b+c").all())
        self.assertFalse(bool(c.loc["a", "class_structural_sum_identifiable"]))
        self.assertTrue((c.estimate_level == "GROUP_ONLY").all())

    def test_condition_number_of_near_collinear_design(self):
        lm = locus(["a", "b"], [({"a": 1, "b": 1}, 300, 100, 0), ({"a": 1}, 9, 3, 0)])
        c, s, _ = self.cls(lm)
        A = np.array([[1.0, 1.0], [1.0, 0.0]])
        sv = np.linalg.svd(A, compute_uv=False)
        self.assertAlmostEqual(s["condition_number_unweighted"], round(sv[0] / sv[-1], 4), places=4)
        self.assertGreater(s["condition_number_region_weighted"], s["condition_number_unweighted"])


class TestLeaveCopyOut(unittest.TestCase):
    def test_POS_missing_paralogue_inflates_partner(self):
        lm = locus(["a", "b", "c"], [({"a": 1}, 30, 10, 0), ({"b": 1}, 30, 10, 0), ({"a": 1, "b": 1}, 30, 10, 0), ({"c": 1}, 9, 3, 0)])
        r = I.resolve(lm)
        L = I.leave_copy_out(r["patterns"], r["unit_names"], 3, r["diag"]["own_regions"])
        row = L[(L.missing_unit == "a") & (L.affected_unit == "b")].iloc[0]
        self.assertEqual(row.regions_becoming_specific_to_affected, 10)
        self.assertAlmostEqual(row.cross_detection_share, 0.5)
        rc = L[L.missing_unit == "c"].iloc[0]
        self.assertEqual(rc.affected_unit, "")
        self.assertEqual(rc.cross_detection_share, 0.0)

    def test_leave_set_out_group(self):
        lm = locus(["a", "b", "c"], [({"a": 1}, 30, 10, 0), ({"b": 1}, 30, 10, 0), ({"c": 1}, 30, 10, 0), ({"a": 1, "c": 1}, 15, 5, 0),
                                     ({"a": 1, "b": 1}, 12, 4, 0), ({"a": 1, "b": 1, "c": 1}, 9, 3, 0)])
        r = I.resolve(lm)
        L = I.leave_set_out(r["patterns"], r["unit_names"], {"G": [0, 1]}, r["diag"]["own_regions"])
        row = L[L.affected_unit == "c"].iloc[0]
        self.assertEqual(row.regions_becoming_specific_to_affected, 8)          # (a, c) 5 regions + (a, b, c) 3 regions
        self.assertAlmostEqual(row.cross_detection_share, 8 / 18, places=5)
        self.assertEqual(row.regions_confined_to_the_set, 24)                   # a 10 + b 10 + (a, b) 4


if __name__ == "__main__":
    unittest.main()


class TestPanelIncidenceSplit(unittest.TestCase):
    """Phase 1.2: the shortcut 'locus multiplicity == number of copies -> one occurrence per copy' is not used for a word
    that involves a nested record or its container."""

    @unittest.skip("lane adapter (lane_adapters) not ported: KWeave takes interface tables instead (REVIEW 2.3 reason 2)")
    def test_shortcut_refused_for_words_of_nested_records(self):
        from kweave_measure.lane_adapters import incidence_rows
        cidx = {"cont": 0, "nest": 1, "x": 2, "y": 3}
        copies = [("cont", "nest"), ("x", "y"), ("cont",), ("cont", "nest"), ("cont", "x")]
        mult = [2.0, 2.0, 3.0, 1.0, 2.0]
        kmers = ["w0", "w1", "w2", "w3", "w4"]
        # w0: one occurrence in the nested record and one in the container's remainder -> panel lists cont 2, nest 1
        split = {("w0", "cont"): 2, ("w0", "nest"): 1, ("w3", "cont"): 1, ("w3", "nest"): 1, ("w4", "cont"): 1, ("w4", "x"): 1}
        inc, n_unsplit = incidence_rows(copies, mult, kmers, cidx, split, involved=frozenset({"cont", "nest"}))
        got = {(int(r.word), int(r.copy)): int(r.mult) for r in inc.itertuples()}
        self.assertEqual(got[(0, 0)], 2)                 # NOT 1: the shortcut would hide the remainder occurrence
        self.assertEqual(got[(0, 1)], 1)
        self.assertEqual((got[(1, 2)], got[(1, 3)]), (1, 1))      # free-standing copies: shortcut kept
        self.assertEqual(got[(2, 0)], 3)
        self.assertEqual((got[(4, 0)], got[(4, 2)]), (1, 1))      # container + other copy: taken from the panel
        self.assertEqual(n_unsplit, 0)
        # without `involved` the old behaviour (the error) is reproduced, which is what the test guards against
        old, _ = incidence_rows(copies, mult, kmers, cidx, split)
        self.assertEqual({(int(r.word), int(r.copy)): int(r.mult) for r in old.itertuples()}[(0, 0)], 1)
        # segment step: w0 becomes a pattern shared by the container remainder and the nested record
        words = pd.DataFrame(dict(region=["r0"] * 5, outside=0, locus_mult=mult, eligible=True))
        lm = I.LocusMarkers("T", 31, ["cont", "nest", "x", "y"], words, inc, {"cont": ("c", 0, 1000), "nest": ("c", 100, 200), "x": ("c", 2000, 3000), "y": ("c", 4000, 5000)})
        seg, n_neg = I.segment_incidence(lm, I.direct_parent(lm.copies, lm.spans))
        s = {(int(r.word), int(r.copy)): int(r.mult) for r in seg.itertuples()}
        self.assertEqual((s[(0, 0)], s[(0, 1)]), (1, 1))
        self.assertNotIn((3, 0), s)                      # w3 sits in the nested segment only
        self.assertEqual(n_neg, 0)

    @unittest.skip("lane adapter (lane_adapters) not ported: KWeave takes interface tables instead (REVIEW 2.3 reason 2)")
    def test_word_missing_from_the_panel_is_counted(self):
        from kweave_measure.lane_adapters import incidence_rows
        inc, n = incidence_rows([("a", "b")], [3.0], ["w"], {"a": 0, "b": 1}, {})
        self.assertEqual(n, 1)
        self.assertEqual(inc.mult.tolist(), [1, 1])
