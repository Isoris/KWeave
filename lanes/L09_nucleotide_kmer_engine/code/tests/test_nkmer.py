"""Tests of the nucleotide k-mer engine (F-C07). Synthetic sequences only; no real read set, no real genome.

Run:  python -m unittest discover -s tests -v        (from the code folder)
Controls carry POS- (known answer) or NEG- (expected nothing) in the test or sample name.
"""
import collections
import hashlib
import importlib.util
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nkmer  # noqa: E402
from nkmer import core, fixture, spectra  # noqa: E402
from nkmer.settings import PROPOSED_SETTINGS, Settings  # noqa: E402
import nkmer_cli  # noqa: E402

K = 31
_STATE = {}


def slow_kmers(s, k):
    """Reference implementation with strings: canonical k-mers of the windows made of A, C, G, T only."""
    out = []
    for i in range(len(s) - k + 1):
        w = s[i:i + k].upper()
        if set(w) <= set("ACGT"):
            out.append(min(w, core.revcomp(w)))
    return out


def state():
    """Fixture, catalogue and read counts, built once for all test classes."""
    if not _STATE:
        tmp = tempfile.mkdtemp(prefix="nkmer_tests_")
        fx = fixture.build_fixture(os.path.join(tmp, "fixture"))
        cache = os.path.join(tmp, "cache")
        cat = nkmer.discover(fx.targets, reference=fx.reference, cache_dir=cache, exclude_fasta=fx.exclude_fasta,
                             exclude_bed=fx.exclude_bed)
        counts = {}
        for s in fx.samples:
            counts[s], _ = nkmer.count_reads(cat.markers.kmer_int.to_numpy(), K, lambda s=s: fixture.simulate_reads(fx, s),
                                             cache_dir=cache, source_id="fixture|" + s, read_source="full")
        _STATE.update(tmp=tmp, fx=fx, cache=cache, cat=cat, counts=counts)
    return _STATE


def tearDownModule():
    if _STATE:
        shutil.rmtree(_STATE["tmp"], ignore_errors=True)


def est_row(e, level, group):
    return e[(e.level == level) & (e.group == group)].iloc[0]


class TestCore(unittest.TestCase):
    def test_canonical_equals_string_implementation_for_every_k(self):
        rng = np.random.default_rng(11)
        s = "".join(rng.choice(list("ACGTacgtNRYKMSWn-"), 700, p=[.2, .2, .2, .2, .03, .03, .03, .03] + [.08 / 9] * 9))
        for k in range(1, 33):
            km, pos = core.kmers_of(s, k)
            self.assertEqual(list(core.decode_kmers(km, k)), slow_kmers(s, k), f"k={k}")

    def test_reverse_complement_gives_the_same_kmers(self):
        rng = np.random.default_rng(12)
        s = "".join(rng.choice(list("ACGT"), 500))
        for k in (5, 25, 31, 32):
            a = np.sort(core.kmers_of(s, k)[0])
            b = np.sort(core.kmers_of(core.revcomp(s), k)[0])
            self.assertTrue(np.array_equal(a, b))

    def test_NEG_ambiguous_bases_never_give_a_kmer(self):
        for bad in "NRYSWKMBDHVUX-*.n":
            s = "ACGTTGCAAGGCTTAACCGGTTAAGCGCTAGCTAGGATCCA" + bad + "ACGTTGCAAGGCTTAACCGGTTAAGCGCTAGCTAGGATCCA"
            km, pos = core.kmers_of(s, K)
            self.assertEqual(km.size, 2 * (41 - K + 1), bad)
            self.assertTrue(((pos + K <= 41) | (pos >= 42)).all(), bad)
        self.assertEqual(core.kmers_of("N" * 100, K)[0].size, 0)
        self.assertEqual(core.kmers_of("ACGT", K)[0].size, 0)
        with self.assertRaises(ValueError):
            core.kmers_from_strings(["ACGTN" + "A" * 26], K)

    def test_integer_helpers(self):
        rng = np.random.default_rng(13)
        strs = ["".join(rng.choice(list("ACGT"), K)) for _ in range(200)]
        fwd = core.kmers_from_strings(strs, K, canonical=False)
        self.assertEqual(list(core.decode_kmers(fwd, K)), strs)
        self.assertEqual(list(core.decode_kmers(core.revcomp_int(fwd, K), K)), [core.revcomp(s) for s in strs])
        self.assertEqual(list(core.gc_count(fwd, K)), [s.count("G") + s.count("C") for s in strs])
        run, dim = core.complexity(core.kmers_from_strings(["A" * 31, "AC" * 15 + "A", strs[0]], K, canonical=False), K)
        self.assertEqual(list(run[:2]), [31, 1])
        self.assertEqual(list(dim[:2]), [1, 2])
        self.assertEqual(int(dim[2]), len({strs[0][i:i + 2] for i in range(30)}))

    def test_k_outside_1_32_is_refused(self):
        for k in (0, 33, 35):
            with self.assertRaises(ValueError):
                core.kmers_of("ACGT" * 20, k)

    def test_regression_same_integers_as_the_pilot_code(self):
        """W35 (M129) and U1d (M130) k-mer integers are reproduced exactly (pilot files are read, never changed)."""
        pilots = {
            "w35_common": r"F:\data\manuscript_ready\_worklines_2026-11-26\W35_population_markers_encodings\code\w35_common.py",
            "kmer_lib": r"F:\data\manuscript_ready\_figure_upgrades_2026-11-26\U1d_SD_group_kmer_WGS\code\kmer_lib.py",
        }
        if not all(os.path.exists(p) for p in pilots.values()):
            self.skipTest("pilot code not reachable (F: drive absent)")
        mods = {}
        sys.dont_write_bytecode = True
        for name, path in pilots.items():
            spec = importlib.util.spec_from_file_location("pilot_" + name, path)
            mods[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mods[name])
        rng = np.random.default_rng(14)
        s = "".join(rng.choice(list("ACGTN"), 5000, p=[.245, .245, .245, .245, .02])).encode()
        mine, ok = core.canonical_kmers(core.encode(s), 31)
        w, wok = mods["w35_common"].kmers_canonical(mods["w35_common"].encode(s), 31)
        wf, _ = mods["w35_common"].kmers_canonical_fast(mods["w35_common"].encode(s))
        u, ubad = mods["kmer_lib"].canon(mods["kmer_lib"].LUT[np.frombuffer(s, np.uint8)])
        self.assertTrue(np.array_equal(ok, wok) and np.array_equal(ok, ~ubad))
        self.assertTrue(np.array_equal(mine[ok], w[ok]))
        self.assertTrue(np.array_equal(mine[ok], wf[ok]))
        self.assertTrue(np.array_equal(mine[ok], u[ok]))

    def test_chunks_and_threads_do_not_change_a_scan(self):
        rng = np.random.default_rng(15)
        s = "".join(rng.choice(list("ACGTN"), 60_000, p=[.249, .249, .249, .249, .004]))
        codes = core.encode(s)
        km, pos = core.kmers_of(s, K)
        idx = core.KmerIndex(km[::7])
        ref = None
        for chunk, threads in ((1_000_000, 1), (997, 1), (997, 4), (31, 3), (5000, 8)):
            res = core.ScanResult(len(idx))
            core.scan_codes(codes, K, idx, res, 0, True, chunk, threads)
            res.finish()
            o = np.lexsort((res.hit_idx, res.hit_pos))
            got = (res.counts.tolist(), res.hit_pos[o].tolist(), res.hit_idx[o].tolist())
            ref = ref or got
            self.assertEqual(got, ref, (chunk, threads))
        reads = [s[i:i + 150] for i in range(0, len(s) - 150, 50)]
        a = core.count_read_stream(reads, K, idx, batch_bp=1_000_000, threads=1)
        b = core.count_read_stream(reads, K, idx, batch_bp=2_000, threads=4)
        self.assertTrue(np.array_equal(a[0], b[0]) and a[1:] == b[1:])

    def test_tracts(self):
        start, region, nonov = core.tracts([0, 0, 0, 0, 1], [0, 10, 40, 100, 0], 31)
        self.assertEqual(list(start), [0, 0, 0, 100, 0])       # 0-10-40 chain (gaps < 31); 100 alone; other key alone
        self.assertEqual(list(region), list(start))            # block = 0: region = tract
        self.assertEqual(list(nonov), [True, False, True, True, True])
        pos = list(range(0, 400, 10))                          # one 400-bp tract cut into regions of 150 start positions
        start, region, nonov = core.tracts([0] * len(pos), pos, 31, block=150)
        self.assertEqual(set(start), {0})
        self.assertEqual(sorted(set(region)), [0, 150, 300])
        self.assertEqual(int(nonov.sum()), 10)                 # historical count: words >= 31 bp apart


class TestLayer1Spectra(unittest.TestCase):
    def test_profile_identical_fragment_and_strand(self):
        fx = state()["fx"]
        g = fx.elements["G"]
        p = nkmer.multik_profile(g, core.revcomp(g), (11, 31))
        self.assertTrue((p.jaccard_set == 1).all() and (p.jaccard_multiset == 1).all())
        p = nkmer.multik_profile(g[100:400], g, (31,)).iloc[0]
        self.assertEqual(p.containment_a_in_b, 1.0)
        self.assertLess(p.containment_b_in_a, 0.3)

    def test_profile_depends_on_k_for_diverged_copies(self):
        """G3 has a substitution every 20 bp: no shared 31-mer with G, but shared 11- and 15-mers."""
        fx = state()["fx"]
        p = nkmer.multik_profile(fx.elements["G"], _g3_plain(fx), (11, 15, 21, 31)).set_index("k")
        self.assertEqual(p.loc[31, "n_shared"], 0)
        self.assertEqual(p.loc[21, "n_shared"], 0)
        self.assertGreater(p.loc[15, "jaccard_set"], 0)
        self.assertGreater(p.loc[11, "jaccard_set"], p.loc[15, "jaccard_set"])

    def test_set_and_multiset_jaccard_are_different_quantities(self):
        s = state()["fx"].elements["H"]
        p = nkmer.multik_profile(s, s + "N" + s, (31,)).iloc[0]
        self.assertEqual(p.jaccard_set, 1.0)
        self.assertEqual(p.jaccard_multiset, 0.5)

    def test_spectrum_matches_a_counter_and_does_not_depend_on_buckets(self):
        rng = np.random.default_rng(21)
        unit = "".join(rng.choice(list("ACGT"), 300))
        seqs = [("c1", "".join(rng.choice(list("ACGT"), 5000)) + unit + "NN" + unit), ("c2", unit + "".join(rng.choice(list("ACGT"), 3000)))]
        cnt = collections.Counter(k for _n, s in seqs for k in slow_kmers(s, K))
        want = collections.Counter(cnt.values())
        for b in (1, 4, 16):
            df = nkmer.reference_spectrum(lambda: iter(seqs), K, n_buckets=b)
            self.assertEqual(dict(zip(df.multiplicity, df.n_distinct_kmers)), dict(want), f"buckets={b}")
        self.assertEqual(want[3], 300 - K + 1)

    def test_joint_spectrum_keeps_missing_apart_from_zero(self):
        df = nkmer.joint_spectrum([1, 1, 2, 2], [0, np.nan, 5, -1])
        got = {(a, b): n for a, b, n in zip(df.ref_multiplicity, df.read_count, df.n_kmers)}
        self.assertEqual(got, {(1, 0): 1, (1, -1): 1, (2, 5): 1, (2, -1): 1})
        ms = nkmer.multiplicity_spectrum([0, 0, 3, np.nan])
        self.assertEqual(dict(zip(ms.multiplicity, ms.n_distinct_kmers)), {0: 2, 3: 1, -1: 1})


def _g3_plain(fx):
    c, s, e = fx.coords["G3"]
    return fx.contigs[c][s:e]


class TestLayer2Markers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st = state()
        cls.fx, cls.cat = st["fx"], st["cat"]
        cls.m = cls.cat.markers.set_index("kmer")
        cls.res = cls.cat.resolvability.set_index(["level", "group"])
        cls.tr = cls.cat.target_resolution.set_index("target_id")

    def kmers_of_target(self, tid):
        return set(self.cat.incidence.kmer[self.cat.incidence.target_id == tid])

    def test_reference_counts_equal_a_string_oracle(self):
        cnt = collections.Counter(k for s in self.fx.contigs.values() for k in slow_kmers(s, K))
        got = self.cat.markers.ref_count.to_numpy()
        want = np.array([cnt.get(k, 0) for k in self.cat.markers.kmer])
        self.assertTrue(np.array_equal(got, want))

    def test_incidence_equals_a_string_oracle(self):
        for t in self.fx.targets:
            want = collections.Counter(slow_kmers(t.sequence, K))
            sub = self.cat.incidence[self.cat.incidence.target_id == t.target_id]
            self.assertEqual(dict(zip(sub.kmer, sub["count"])), dict(want), t.target_id)
        A, mk, tid = self.cat.incidence_matrix()
        self.assertEqual(int(A.sum()), len(self.cat.occurrences))

    def test_duplicated_targets_are_reported_as_not_separable(self):
        self.assertEqual(self.tr.loc["A1_c1", "indistinguishable_from"], "A1_c2|A1_c4")
        self.assertEqual(self.tr.loc["H_c2", "indistinguishable_from"], "H_c1|H_c3")
        for c in ("A1_c1", "A1_c2", "A1_c4", "A2_c1", "H_c1"):
            self.assertEqual(self.res.loc[("copy", c), "status"], "UNRESOLVED")
            self.assertEqual(self.res.loc[("copy", c), "n_specific"], 0)
        self.assertEqual(self.tr.loc["A1_c1", "finest_level_resolved"], "subfamily")
        self.assertEqual(self.tr.loc["G1", "finest_level_resolved"], "copy")
        sep = self.cat.separation
        row = sep[(sep.level == "copy") & (sep.group_a == "A1_c1") & (sep.group_b == "A1_c2")].iloc[0]
        self.assertIn("cannot tell them apart", row.note)

    def test_reverse_complement_copy_has_the_same_markers(self):
        self.assertEqual(self.kmers_of_target("A1_c4"), self.kmers_of_target("A1_c1"))

    def test_shared_targets_levels(self):
        """A1 / A2 share 140 k-mers: specific to family A, not to a subfamily. Counts follow from the construction."""
        a1, a2 = self.kmers_of_target("A1_c1"), self.kmers_of_target("A2_c1")
        self.assertEqual(len(a1 & a2), 140)
        sub = self.m.loc[sorted(a1 & a2)]
        self.assertTrue(sub["specific@family"].all())
        self.assertFalse(sub["specific@subfamily"].any())
        self.assertEqual(int(self.res.loc[("subfamily", "A1"), "n_core"]), 70)
        self.assertEqual(int(self.res.loc[("subfamily", "A2"), "n_core"]), 70)
        self.assertEqual(int(self.res.loc[("family", "A"), "n_core"]), 48)       # 9 + 10 + 29 windows free of every variant
        self.assertEqual(int(self.res.loc[("family", "A"), "n_regions_core"]), 3)
        self.assertEqual(int(self.res.loc[("copy", "A1_c3"), "n_specific"]), 62)  # 2 substitutions x 31 windows
        self.assertEqual(int(self.res.loc[("copy", "A1_c3"), "n_regions_specific"]), 2)
        self.assertEqual(int(self.res.loc[("copy", "A1_c3"), "n_tracts_specific"]), 2)
        self.assertEqual(int(self.res.loc[("copy", "A1_c3"), "n_nonoverlap_specific"]), 2)
        self.assertEqual(self.res.loc[("copy", "A1_c3"), "status"], "FRAGILE")    # 2 < 3 independent regions
        self.assertEqual(int(self.res.loc[("copy", "A2_c3"), "n_specific"]), 31)

    def test_shared_between_families_is_kept_as_SHARED_not_allocated(self):
        sh = self.cat.markers[self.cat.markers.status == "SHARED"]
        self.assertEqual(len(sh), 120 - K + 1)
        self.assertTrue((sh.finest_level == "").all())
        self.assertTrue((sh.target_class == "(several)").all())

    def test_NEG_ambiguous_positions_in_a_target(self):
        """G1 holds N at 300 and R at 310: 41 windows give no k-mer."""
        self.assertEqual(int(self.tr.loc["G1", "n_valid_windows"]), 1200 - K + 1 - 41)
        pos = self.cat.occurrences.pos0[self.cat.occurrences.target_id == "G1"].to_numpy()
        self.assertFalse(((pos > 300 - K) & (pos <= 310)).any())

    def test_NEG_off_target_copy_rejects_the_markers(self):
        frag = set(slow_kmers(self.fx.elements["G"][500:650], K))
        self.assertEqual(len(frag), 120)
        sub = self.m.loc[sorted(frag)]
        self.assertTrue((sub.off_target >= 1).all())
        self.assertTrue((sub.status == "REJECT").all())
        self.assertTrue(sub.reason.str.contains("off_target").all())
        self.assertFalse(sub[[c for c in sub.columns if c.startswith("specific@")]].to_numpy().any())

    def test_NEG_exclusion_fasta_and_bed(self):
        sine_div = set(slow_kmers(self.fx.elements["SINE_div"], K))
        sub = self.m.loc[sorted(sine_div & self.kmers_of_target("SD1_a"))]
        self.assertEqual(len(sub), 150)
        self.assertTrue(sub.excluded_by.str.contains("exclusion_fasta").all())
        self.assertTrue((sub.status == "REJECT").all())
        self.assertTrue((sub.off_target == 0).all())            # removed by the exclusion list alone
        sdb = self.fx.targets.targets[[t.target_id for t in self.fx.targets].index("SD1_b")].sequence
        bed = self.m.loc[sorted(set(slow_kmers(sdb[:200 + K - 1], K)))]
        self.assertTrue(bed.excluded_by.str.contains("exclusion_bed").all())
        imp = self.cat.exclusion_impact.set_index("target_class")
        self.assertEqual(int(imp.loc["FIX_SD1", "removed_by:exclusion_bed:fixture_exclusion"]), 200)
        self.assertEqual(int(imp.loc["FIX_GENE_G", "removed_by:exclusion_fasta:fixture_exclusion_SINE"]), 150)
        self.assertEqual(int(imp.loc["FIX_A_UNIT", "n_removed_any"]), 0)

    def test_controls_single_copy_only(self):
        dup = self.cat.markers[self.cat.markers.anchor_target == "NEG-CTRL_dup"]
        self.assertEqual(len(dup), 400 - K + 1)
        self.assertTrue((dup.status == "CONTROL_REJECTED").all())
        self.assertTrue((dup.ref_count == 2).all())
        ok = self.cat.controls()
        self.assertTrue((ok.ref_count == 1).all() and (ok.off_target == 0).all())
        self.assertEqual(ok.anchor_target.nunique(), 40)

    def test_negative_and_hypothetical_targets(self):
        neg = self.cat.markers[self.cat.markers.anchor_target == "NEG-absent_sequence"]
        self.assertTrue((neg.ref_count == 0).all())
        self.assertTrue(neg.quality_flags.str.contains("not_in_reference").all())
        j = self.cat.markers[(self.cat.markers.anchor_target == "JUNC_A2_tandem_hypothetical") & (self.cat.markers.status == "ACCEPT")]
        self.assertGreater(len(j), 20)
        self.assertTrue((j.ref_count == 0).all())
        self.assertFalse(j.quality_flags.str.contains("not_in_reference").any())
        self.assertTrue((j.k_role == "K5").all())

    def test_without_a_reference_nothing_is_called_specific(self):
        cat = nkmer.discover(self.fx.targets)
        self.assertTrue((cat.markers.status == "UNSCREENED").all())
        self.assertFalse(cat.markers[[c for c in cat.markers.columns if c.startswith("specific@")]].to_numpy().any())
        self.assertTrue(cat.markers.off_target.isna().all())
        self.assertTrue((cat.resolvability.status == "UNSCREENED").all())

    def test_near_match_audit_sees_sibling_copies(self):
        c3 = self.cat.markers[self.cat.markers["specific@copy"] & (self.cat.markers["group@copy"] == "A1_c3")]
        self.assertTrue((c3.near_same_class >= 1).all())      # one substitution away from the A1_c1 words
        self.assertTrue((c3.near_other_class == 0).all())

    def test_repeat_gene_and_sd_targets_share_the_interface(self):
        types = set(self.cat.resolvability.target_types)
        self.assertTrue({"repeat_unit", "gene", "sd_block", "junction", "negative"} <= types)
        self.assertTrue(all(isinstance(t, str) for t in self.cat.incidence.target_id))

    def test_identifiability(self):
        sub = nkmer.identifiability(self.cat, "subfamily")
        self.assertTrue(sub["full_rank"])
        cp = nkmer.identifiability(self.cat, "copy")
        self.assertFalse(cp["full_rank"])                     # identical copies: no forced decomposition
        self.assertLess(cp["rank"], cp["n_groups"])

    def test_target_table_round_trip_and_class_definitions(self):
        t2 = nkmer.TargetSet.from_tsv(self.fx.targets_tsv, reference=self.fx.reference, fasta=self.fx.targets_fasta)
        self.assertEqual(t2.hash(), self.fx.targets.hash())
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "target_definitions")
        mir = nkmer.read_class_definitions(os.path.join(d, "MIR430_classes.tsv"))
        s5 = nkmer.read_class_definitions(os.path.join(d, "5S_classes.tsv"))
        self.assertEqual(set(mir), {"MIR430_HAIRPIN", "MIR430_PROMOTER", "MIR430_UNIT_JUNCTION", "MIR430_MATURE_REGION"})
        self.assertEqual(set(s5), {"5S_FULL", "5S_PARTIAL", "5S_SAT", "5S_SHARED"})
        self.assertFalse(set(mir) & set(s5))
        with self.assertRaises(ValueError):
            nkmer.TargetSet(list(self.fx.targets) + [self.fx.targets.targets[0]])

    def test_determinism_of_the_catalogue(self):
        digests = []
        for i in range(2):
            d = tempfile.mkdtemp(prefix="nkmer_det_")
            try:
                fx = fixture.build_fixture(os.path.join(d, "fx"))
                cat = nkmer.discover(fx.targets, reference=fx.reference, cache_dir=os.path.join(d, "cache"),
                                     exclude_fasta=fx.exclude_fasta, exclude_bed=fx.exclude_bed)
                out = cat.write(os.path.join(d, "out"))
                h = hashlib.sha256()
                for f in ("marker_candidates.tsv", "marker_copy_incidence.tsv", "resolvability.tsv", "separation.tsv",
                          "target_resolution.tsv", "exclusion_impact.tsv", "marker_panel.fa"):
                    with open(os.path.join(out, f), "rb") as fh:
                        h.update(fh.read())
                digests.append(h.hexdigest())
            finally:
                shutil.rmtree(d, ignore_errors=True)
        self.assertEqual(digests[0], digests[1])


class TestCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nkmer_cache_")
        self.fx = fixture.build_fixture(os.path.join(self.tmp, "fx"))
        self.cache = os.path.join(self.tmp, "cache")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def discover(self, tset=None, reference=None):
        return nkmer.discover(tset or self.fx.targets, reference=reference or self.fx.reference, cache_dir=self.cache)

    def test_second_call_does_no_counting(self):
        c1 = self.discover()
        self.assertEqual(c1.cache_reports[0].n_from_cache, 0)
        self.assertEqual(c1.cache_reports[0].n_counted, len(c1.markers))
        real = core.scan_sequences
        core.scan_sequences = lambda *a, **k: (_ for _ in ()).throw(AssertionError("the reference was scanned again"))
        try:
            c2 = self.discover()
        finally:
            core.scan_sequences = real
        self.assertEqual(c2.cache_reports[0].n_counted, 0)
        self.assertEqual(c2.cache_reports[0].n_from_cache, len(c1.markers))
        self.assertIn("counted now 0", c2.cache_reports[0].line())
        pd.testing.assert_frame_equal(c1.markers, c2.markers)

    def test_new_targets_count_only_the_missing_kmers(self):
        targets = list(self.fx.targets)
        few = nkmer.TargetSet([t for t in targets if t.target_id.startswith(("A1", "CTRL_mid_0"))])
        c1 = self.discover(few)
        c2 = self.discover()
        rep = c2.cache_reports[0]
        self.assertEqual(rep.n_from_cache, len(c1.markers))
        self.assertEqual(rep.n_counted, len(c2.markers) - len(c1.markers))
        fresh = nkmer.discover(self.fx.targets, reference=self.fx.reference)       # no cache at all
        pd.testing.assert_frame_equal(c2.markers, fresh.markers)

    def test_another_reference_is_never_answered_from_the_cache(self):
        self.discover()
        ref2 = os.path.join(self.tmp, "other_reference.fa")
        with open(self.fx.reference) as fh, open(ref2, "w", newline="\n") as out:
            out.write(fh.read().replace(">fixLG02", ">fixLG02 edited", 1) + ">extra\n" + "ACGT" * 30 + "\n")
        few = nkmer.TargetSet([t for t in self.fx.targets if not t.has_interval])
        rep = nkmer.discover(few, reference=ref2, cache_dir=self.cache).cache_reports[0]
        self.assertEqual(rep.n_from_cache, 0)
        self.assertGreater(rep.n_counted, 0)

    def test_changed_batch_file_raises_instead_of_recounting(self):
        c1 = self.discover()
        store = c1.cache_reports[0].store_dir
        with open(os.path.join(store, "batch_0001.npz"), "ab") as fh:
            fh.write(b"x")
        with self.assertRaises(nkmer.CacheIntegrityError):
            self.discover()

    def test_validated_flag(self):
        c1 = self.discover()
        ks = c1.markers.kmer_int.to_numpy()
        with self.assertRaises(nkmer.CacheIntegrityError):
            nkmer.reference_counts(ks, K, self.fx.reference, self.cache, require_validated=True)
        store = nkmer.CountStore(self.cache, "reference", core.sha256_file(self.fx.reference), K)
        store.mark_validated(by="test", note="fixture")
        _k, counts, _h, _c, rep = nkmer.reference_counts(ks, K, self.fx.reference, self.cache, require_validated=True)
        self.assertEqual(rep.n_counted, 0)
        self.assertTrue(np.array_equal(counts, c1.markers.ref_count.to_numpy()))

    def test_reads_second_call_does_not_open_the_stream(self):
        cat = self.discover()
        ks = cat.markers.kmer_int.to_numpy()
        half = ks[: ks.size // 2]
        opened = []

        def reads():
            opened.append(1)
            return fixture.simulate_reads(self.fx, "POS-1x", depth=5)

        def explode():
            raise AssertionError("the read stream was opened although every marker is cached")

        a, r1 = nkmer.count_reads(half, K, reads, cache_dir=self.cache, source_id="POS-1x|d5", read_source="full")
        self.assertEqual((r1.n_counted, r1.n_from_cache, len(opened)), (half.size, 0, 1))
        b, r2 = nkmer.count_reads(half, K, explode, cache_dir=self.cache, source_id="POS-1x|d5", read_source="full")
        self.assertEqual((r2.n_counted, r2.n_from_cache), (0, half.size))
        self.assertTrue(np.array_equal(a, b))
        c, r3 = nkmer.count_reads(ks, K, reads, cache_dir=self.cache, source_id="POS-1x|d5", read_source="full")
        self.assertEqual((r3.n_counted, r3.n_from_cache, len(opened)), (ks.size - half.size, half.size, 2))
        direct, _ = nkmer.count_reads(ks, K, reads)                       # no cache
        self.assertTrue(np.array_equal(c, direct))
        with self.assertRaises(ValueError):
            nkmer.count_reads(ks, K, reads, cache_dir=self.cache, read_source="full")        # a cache needs a source id

    def test_same_source_id_with_other_reads_is_refused(self):
        cat = self.discover()
        ks = cat.markers.kmer_int.to_numpy()
        nkmer.count_reads(ks[:100], K, lambda: fixture.simulate_reads(self.fx, "POS-1x", depth=2), cache_dir=self.cache, source_id="S", read_source="full")
        with self.assertRaises(nkmer.CacheIntegrityError):
            nkmer.count_reads(ks[:200], K, lambda: fixture.simulate_reads(self.fx, "POS-1x", depth=3), cache_dir=self.cache, source_id="S", read_source="full")


class TestLayer3Dosage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st = state()
        cls.fx, cls.cat, cls.counts, cls.cache = st["fx"], st["cat"], st["counts"], st["cache"]
        cls.est = {s: nkmer.estimate_dosage(cls.cat, cls.counts[s], s) for s in cls.counts}

    def test_read_counts_equal_a_string_oracle(self):
        rng = np.random.default_rng(31)
        g = self.fx.elements["G"]
        reads = [g[i:i + 80] for i in rng.integers(0, 1100, 40)]
        reads += [core.revcomp(r) for r in reads[:15]] + [g[:40] + "N" + g[41:90], "ACGTRYACGT" * 9, ""]
        ks, _pos = core.kmers_of(g, K)
        ks = np.unique(ks)
        got, rep = nkmer.count_reads({"g": ks, "none": np.zeros(0, np.uint64)}, K, reads)
        want = collections.Counter(k for r in reads for k in slow_kmers(r, K))
        self.assertEqual(list(got["g"]), [want.get(s, 0) for s in core.decode_kmers(ks, K)])
        self.assertEqual(got["none"].size, 0)
        self.assertEqual(rep.n_counted, ks.size)

    def test_POS_spike_ins_recovered_within_the_stated_tolerance(self):
        for sample in ("POS-1x", "POS-spike"):
            e = self.est[sample].estimates
            for (lv, g), v in self.fx.truth[sample].items():
                r = est_row(e, lv, g)
                if lv == "copy":
                    self.assertLessEqual(abs(r.estimate - v), fixture.COPY_ABS_TOL, f"{sample} {lv}:{g} {r.estimate}")
                else:
                    self.assertLessEqual(abs(r.estimate - v), fixture.DOSAGE_REL_TOL * v, f"{sample} {lv}:{g} {r.estimate}")

    def test_statuses_never_say_absent(self):
        e = self.est["POS-spike"].estimates
        self.assertEqual(est_row(e, "copy", "G3").status, "NOT_DETECTED")          # deleted on both homologues
        self.assertEqual(est_row(e, "copy", "G2").status, "DETECTED")              # one homologue
        self.assertEqual(est_row(e, "copy", "NEG-absent_sequence").status, "NOT_DETECTED")
        self.assertEqual(est_row(e, "copy", "JUNC_A2_tandem_hypothetical").status, "DETECTED")
        e1 = self.est["POS-1x"].estimates
        self.assertEqual(est_row(e1, "copy", "JUNC_A2_tandem_hypothetical").status, "UNRESOLVED")   # 1 region only
        for c in ("A1_c1", "A2_c2", "H_c3"):                                         # identical copies
            r = est_row(e1, "copy", c)
            self.assertEqual(r.status, "UNRESOLVED")
            self.assertTrue(np.isnan(r.estimate))
        allowed = {"ESTIMATED", "ESTIMATED_SUBSET_OF_COPIES", "DETECTED", "NOT_DETECTED", "UNRESOLVED", "NOT_COUNTED",
                   "NO_ELIGIBLE_MARKER", "NO_CORE_MARKER", "NO_MULTICOPY_MARKER"}
        for s in self.est.values():
            self.assertTrue(set(s.estimates.status) <= allowed, set(s.estimates.status) - allowed)

    def test_different_estimators_per_target_type_same_interface(self):
        e = self.est["POS-1x"].estimates
        self.assertEqual(est_row(e, "family", "A").estimator, "direct_q")
        self.assertEqual(est_row(e, "subfamily", "G_s1").estimator, "assembly_ratio")
        self.assertEqual(est_row(e, "family", "SD1").estimator, "assembly_ratio")
        self.assertEqual(est_row(e, "copy", "G1").estimator, "copy_presence")
        self.assertEqual(est_row(e, "family", "G").status, "ESTIMATED_SUBSET_OF_COPIES")   # G3 shares no marker
        self.assertEqual(est_row(e, "locus", "A_loc2").status, "NO_CORE_MARKER")

    def test_POS_gc_matched_normalisation_recovers_a_gc_rich_unit(self):
        c = self.counts["POS-gcbias"]
        matched = est_row(nkmer.estimate_dosage(self.cat, c, "POS-gcbias").estimates, "family", "H").estimate
        plain = est_row(nkmer.estimate_dosage(self.cat, c, "POS-gcbias", gc_matched=False).estimates, "family", "H").estimate
        self.assertLessEqual(abs(matched - 3) / 3, fixture.GC_REL_TOL, matched)
        self.assertGreater(abs(plain - 3) / 3, 0.5, plain)                        # NEG-: one global depth is biased
        cd = self.est["POS-gcbias"].control_depth
        self.assertIn("exact_bin", set(cd.fallback))
        self.assertIn("global_median_extrapolated", set(cd.fallback))             # GC bins without controls are flagged

    def test_holdout_controls_check_the_normaliser(self):
        for s in self.est:
            r = est_row(self.est[s].estimates, "control", "CONTROL_HOLDOUT")
            self.assertLessEqual(abs(r.estimate - 1), 0.10, f"{s} {r.estimate}")

    def test_shared_abundance_is_reported_not_allocated(self):
        r = est_row(self.est["POS-1x"].estimates, "shared", "FIX_GENE_G|FIX_SD1")
        self.assertEqual(r.estimator, "shared_abundance")
        self.assertIn("not copies of any one class", r.scale)

    def test_missing_is_not_zero(self):
        m = self.cat.markers
        c = self.counts["POS-1x"].astype(float)
        a2 = (m["group@subfamily"] == "A2").to_numpy()
        c_missing = np.where(a2, np.nan, c)
        e = nkmer.estimate_dosage(self.cat, c_missing, "missing").estimates
        r = est_row(e, "subfamily", "A2")
        self.assertEqual(r.status, "NOT_COUNTED")
        self.assertTrue(np.isnan(r.estimate))
        self.assertEqual(r.n_markers_missing, r.n_markers_eligible)
        c_zero = np.where(a2, 0.0, c)
        r0 = est_row(nkmer.estimate_dosage(self.cat, c_zero, "zero").estimates, "subfamily", "A2")
        self.assertEqual((r0.status, r0.estimate), ("ESTIMATED", 0.0))
        g3 = (m["group@copy"] == "G3").to_numpy()
        part = c.copy()
        part[np.flatnonzero(g3)[::2]] = np.nan
        rp = est_row(nkmer.estimate_dosage(self.cat, part, "partial").estimates, "copy", "G3")
        self.assertGreater(rp.n_markers_missing, 0)
        self.assertEqual(rp.status, "DETECTED")
        cens = nkmer.estimate_dosage(self.cat, self.counts["POS-spike"], "censored", censor_below=2)
        rc = est_row(cens.estimates, "copy", "G3")                                # zeros censored: not counted, not absent
        self.assertEqual(rc.status, "NOT_COUNTED")
        self.assertGreater(rc.n_markers_censored, 0)

    def test_NEG_shuffled_kmers_are_not_found(self):
        rng = np.random.default_rng(32)
        ks = np.unique(rng.integers(0, 1 << 62, 2000, dtype=np.uint64))
        _k, counts, _h, _c, _r = nkmer.reference_counts(ks, K, self.fx.reference)
        self.assertEqual(int(counts.sum()), 0)
        got, _ = nkmer.count_reads(ks, K, fixture.simulate_reads(self.fx, "POS-1x", depth=3))
        self.assertEqual(int(got.sum()), 0)

    def test_determinism_of_counts_and_estimates(self):
        ks = self.cat.markers.kmer_int.to_numpy()
        again, _ = nkmer.count_reads(ks, K, fixture.simulate_reads(self.fx, "POS-spike"))
        self.assertTrue(np.array_equal(again, self.counts["POS-spike"]))
        e2 = nkmer.estimate_dosage(self.cat, again, "POS-spike").estimates
        pd.testing.assert_frame_equal(e2, self.est["POS-spike"].estimates)

    def test_estimator_registry_and_trimmed_mean(self):
        self.assertTrue({"direct_q", "assembly_ratio", "copy_presence", "copy_sum"} <= set(nkmer.ESTIMATORS))
        S = Settings(centre="trimmed_mean")
        e = nkmer.estimate_dosage(self.cat, self.counts["POS-1x"], "POS-1x", S).estimates
        self.assertLessEqual(abs(est_row(e, "family", "H").estimate - 3), 0.15 * 3)
        S2 = Settings(estimator_by_target_type={"gene": "copy_sum"})
        e = nkmer.estimate_dosage(self.cat, self.counts["POS-spike"], "POS-spike", S2).estimates
        r = est_row(e, "family", "G")                                            # G1 1 + G2 0.5 + G3 0
        self.assertEqual(r.estimator, "copy_sum")
        self.assertLessEqual(abs(r.estimate - 1.5), 0.25)

    def test_fastq_reader_and_bam_interface(self):
        d = tempfile.mkdtemp(prefix="nkmer_fq_")
        try:
            fq = fixture.write_reads_fastq(self.fx, "POS-1x", os.path.join(d, "POS-1x.fastq.gz"))
            src = nkmer.FastxSource(fq, sample="POS-1x", read_source="full")
            ks = self.cat.markers.kmer_int.to_numpy()
            got, rep = nkmer.count_reads(ks, K, src, cache_dir=os.path.join(d, "cache"))
            self.assertTrue(np.array_equal(got, self.counts["POS-1x"]))
            self.assertIn("POS-1x.fastq.gz", rep.source_label)
        finally:
            shutil.rmtree(d, ignore_errors=True)
        with self.assertRaises(nkmer.BamFormatError):      # a file that is not BGZF is refused, not half-read
            next(iter(nkmer.BamSource(__file__)))


class TestCliAndSettings(unittest.TestCase):
    def test_no_argument_runs_the_self_test(self):
        ok, table = nkmer_cli.selftest(verbose=False)
        self.assertTrue(ok, table[~table.ok].to_string())

    def test_discover_and_dosage_commands_write_the_tables(self):
        st = state()
        fx = st["fx"]
        d = tempfile.mkdtemp(prefix="nkmer_cli_")
        try:
            fq = fixture.write_reads_fastq(fx, "POS-spike", os.path.join(d, "POS-spike.fastq.gz"))
            base = ["dosage", "--targets", fx.targets_tsv, "--targets-fasta", fx.targets_fasta,
                    "--reference", fx.reference, "--exclude-fasta", fx.exclude_fasta,
                    "--exclude-bed", fx.exclude_bed, "--cache-dir", os.path.join(d, "cache"),
                    "--out", os.path.join(d, "out"), "--reads", f"POS-spike={fq}"]
            # N8 (re-verify 12 Dec 2026): another reference without --assembly-version is refused before counting
            with self.assertRaises(SystemExit) as cm:
                nkmer_cli.main(base)
            self.assertIn("--assembly-version", str(cm.exception))
            self.assertFalse(os.path.exists(os.path.join(d, "out", "marker_counts.tsv")))
            rc = nkmer_cli.main(base + ["--assembly-version", "fixture"])
            self.assertEqual(rc, 0)
            for f in ("marker_candidates.tsv", "marker_copy_incidence.tsv", "marker_occurrences.tsv", "resolvability.tsv",
                      "separation.tsv", "target_resolution.tsv", "exclusion_impact.tsv", "marker_panel.tsv",
                      "marker_panel.fa", "targets.tsv", "run_manifest.json", "sample_copy_estimates.tsv",
                      "marker_counts.tsv", "control_depth.tsv"):
                self.assertTrue(os.path.getsize(os.path.join(d, "out", f)) > 0, f)
            e = pd.read_csv(os.path.join(d, "out", "sample_copy_estimates.tsv"), sep="\t")
            self.assertLessEqual(abs(est_row(e, "subfamily", "A2").estimate - 5.5), 0.15 * 5.5)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_settings_block_is_the_only_source_of_defaults(self):
        S = Settings()
        for name, value in S.as_dict().items():
            v = PROPOSED_SETTINGS[name][0]
            self.assertEqual(value, list(v) if isinstance(v, tuple) else v, name)
        self.assertTrue(all(o in ("existing", "proposal") for _v, o, _n in PROPOSED_SETTINGS.values()))
        self.assertEqual(sorted(nkmer.K_ROLES), ["K1", "K2", "K3", "K4", "K5", "K6"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
