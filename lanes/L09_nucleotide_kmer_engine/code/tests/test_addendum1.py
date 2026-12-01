"""Tests of addendum 1 (2026-11-29): combined-reference screen per haplotype, regions and validation tools, mixture
gate, pure-Python BAM reader with read policy, cache identity, k = 25. Synthetic data only.
Controls carry POS- (known answer) or NEG- (expected nothing / expected refusal) in the test or sample name.
"""
import collections
import gzip
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nkmer  # noqa: E402
from nkmer import core, fixture, bamio  # noqa: E402
from nkmer.settings import Settings  # noqa: E402
from test_nkmer import state, slow_kmers, est_row, K  # noqa: E402

_EXTRA = {}


def extra():
    """Counts of the extra samples (error reads, planted variants), built once."""
    if not _EXTRA:
        st = state()
        fx, cat = st["fx"], st["cat"]
        ks = cat.markers.kmer_int.to_numpy()
        if "POS-variant" not in fx.samples:
            fixture.add_variant_sample(fx)
        _EXTRA["variant"], _ = nkmer.count_reads(ks, K, fixture.simulate_reads(fx, "POS-variant"))
        _EXTRA["error"], _ = nkmer.count_reads(ks, K, fixture.simulate_reads(fx, "POS-spike", error_rate=0.005))
    return _EXTRA


class TestCombinedReferenceHaplotypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="nkmer_hap_")
        cls.fx = fixture.build_haplotype_fixture(os.path.join(cls.tmp, "fx"))
        cls.cache = os.path.join(cls.tmp, "cache")
        kw = dict(reference=cls.fx.reference, cache_dir=cls.cache, haplotypes=cls.fx.haplotypes)
        cls.own = nkmer.discover(cls.fx.targets, background="own", **kw)
        cls.all = nkmer.discover(cls.fx.targets, background="all", **kw)
        cls.bgA = nkmer.discover(cls.fx.targets, background=("hapA",), **kw)
        el = cls.fx.elements
        sa, sb = set(slow_kmers(el["XA"], K)), set(slow_kmers(el["XB"], K))
        cls.shared, cls.a_only, cls.b_only = sa & sb, sa - sb, sb - sa
        cnt_a = collections.Counter(slow_kmers(cls.fx.contigs["hapA_c1"], K))
        cnt_b = collections.Counter(slow_kmers(cls.fx.contigs["hapB_c1"], K))
        cls.f_cross = {w for w in cls.a_only if cnt_b.get(w, 0) > 0}    # A-only words also on haplotype B, outside targets
        cls.f_own = {w for w in cls.a_only if cnt_a.get(w, 0) > 2}      # A-only words a third time on haplotype A
        assert set(slow_kmers(el["XA"][190:260], K)) <= cls.f_cross and set(slow_kmers(el["XA"][380:460], K)) <= cls.f_own

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_incidence_is_kept_per_haplotype(self):
        m = self.own.markers.set_index("kmer")
        for hap, contig in (("hapA", "hapA_c1"), ("hapB", "hapB_c1")):
            cnt = collections.Counter(slow_kmers(self.fx.contigs[contig], K))
            self.assertTrue(np.array_equal(m[f"ref_count@{hap}"].to_numpy(), np.array([cnt.get(k_, 0) for k_ in m.index])), hap)
        self.assertTrue((m["ref_count@hapA"] + m["ref_count@hapB"] == m.ref_count).all())
        inc = self.own.incidence
        self.assertEqual(set(inc.haplotype[inc.target_id == "XB1"]), {"hapB"})
        self.assertEqual(set(inc.haplotype[inc.target_id == "XA2"]), {"hapA"})
        self.assertTrue(self.f_cross <= self.a_only and self.f_own <= self.a_only)

    def test_POS_shared_words_are_retained_and_labelled_shared(self):
        m = self.own.markers.set_index("kmer").loc[sorted(self.shared)]
        self.assertTrue((m.status == "ACCEPT").all())
        self.assertTrue((m.haplotype_label == "shared_between_haplotypes").all())
        self.assertTrue(m["specific@family"].all() and not m["specific@subfamily"].any())
        self.assertTrue(((m["ref_count@hapA"] == 2) & (m["ref_count@hapB"] == 1)).all())

    def test_own_background_evaluates_a_marker_in_its_own_haplotype(self):
        m = self.own.markers.set_index("kmer")
        good = m.loc[sorted(self.a_only - self.f_own - self.f_cross)]
        self.assertTrue((good["group@subfamily"] == "X_A").all() and good["specific@subfamily"].all())
        self.assertTrue((good.haplotype_label == "own_haplotype_only").all())
        cross = m.loc[sorted(self.f_cross)]                       # also on haplotype B, outside every target
        self.assertTrue(cross["specific@subfamily"].all())        # still a marker of X_A in the A background
        self.assertTrue((cross.haplotype_label == "cross_haplotype_offtarget").all())
        self.assertTrue(((cross.off_target == 0) & (cross["off_target@hapB"] >= 1) & (cross.off_target_outside_background >= 1)).all())
        own = m.loc[sorted(self.f_own)]                           # NEG-: off-target inside its own haplotype
        self.assertTrue((own.status == "REJECT").all() and own.reason.str.contains("off_target").all())
        b = m.loc[sorted(self.b_only)]
        self.assertTrue((b["group@subfamily"] == "X_B").all() and b["specific@subfamily"].all())

    def test_NEG_all_background_rejects_cross_haplotype_words(self):
        m = self.all.markers.set_index("kmer")
        self.assertTrue((m.loc[sorted(self.f_cross)].status == "REJECT").all())
        self.assertTrue((m.loc[sorted(self.f_own)].status == "REJECT").all())
        self.assertTrue((m.loc[sorted(self.shared)].status == "ACCEPT").all())      # shared words are never rejected

    def test_population_background_one_haplotype(self):
        m = self.bgA.markers.set_index("kmer")
        sh = m.loc[sorted(self.shared)]
        self.assertTrue((sh["group@subfamily"] == "X_A").all() and sh["core@subfamily"].all())   # core of the A copies
        self.assertTrue((sh.haplotype_label == "shared_between_haplotypes").all())
        self.assertTrue(((sh.n_targets == 2) & (sh.n_targets_all_haplotypes == 3)).all())
        self.assertTrue((m.loc[sorted(self.b_only)].status == "OUT_OF_BACKGROUND").all())
        self.assertTrue(m.loc[sorted(self.f_cross)]["specific@subfamily"].all())
        groups = set(self.bgA.resolvability.group[self.bgA.resolvability.level == "subfamily"])
        self.assertEqual(groups, {"X_A"})
        tr = self.bgA.target_resolution.set_index("target_id")
        self.assertFalse(tr.loc["XB1", "in_background"])
        ok = self.bgA.controls()
        self.assertTrue(ok.anchor_target.str.startswith("CTRL_A").any())
        self.assertIn("CTRL_both", set(ok.anchor_target))        # one copy in the A background: a valid control there
        self.assertFalse(ok.anchor_target.str.startswith("CTRL_B").any())

    def test_panel_is_bound_to_the_reference_hash(self):
        sha = core.sha256_file(self.fx.reference)
        self.assertEqual(self.own.manifest["reference_sha256"], sha)
        kw = dict(reference=self.fx.reference, cache_dir=self.cache, haplotypes=self.fx.haplotypes)
        again = nkmer.discover(self.fx.targets, approved_reference_sha256=sha, **kw)
        self.assertEqual(again.panel_version, self.own.panel_version)
        self.assertEqual(again.cache_reports[0].n_counted, 0)
        self.assertNotEqual(self.own.panel_version, self.bgA.panel_version)
        with self.assertRaises(ValueError):                       # NEG-: another file than the approved one
            nkmer.discover(self.fx.targets, approved_reference_sha256="0" * 64, **kw)
        ref2 = os.path.join(self.tmp, "edited.fa")
        with open(self.fx.reference) as fh, open(ref2, "w", newline="\n") as out:
            out.write(fh.read() + ">hapB_extra\n" + "ACGT" * 20 + "\n")
        with self.assertRaises(ValueError):
            nkmer.discover(self.fx.targets, reference=ref2, haplotypes=self.fx.haplotypes, approved_reference_sha256=sha)
        other = nkmer.discover(self.fx.targets, reference=ref2, haplotypes=self.fx.haplotypes)
        self.assertNotEqual(other.panel_version, self.own.panel_version)

    def test_context_interval_is_target_territory_not_a_copy(self):
        c, s, e = self.fx.coords["_own_offtarget"]
        ctx = nkmer.Target("ctx_fragment", "context", "FIX_X", self.fx.contigs[c][s:e], c, s, e)
        cat = nkmer.discover(nkmer.TargetSet(list(self.fx.targets) + [ctx]), reference=self.fx.reference,
                             haplotypes=self.fx.haplotypes)
        m = cat.markers.set_index("kmer").loc[sorted(self.f_own)]
        self.assertTrue((m.off_target == 0).all() and m["specific@subfamily"].all())
        self.assertNotIn("ctx_fragment", set(cat.incidence.target_id))
        self.assertNotIn("ctx_fragment", set(cat.resolvability.group))


class TestRegionsAndValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st = state()
        cls.fx, cls.cat, cls.counts = st["fx"], st["cat"], st["counts"]
        cls.res = cls.cat.resolvability.set_index(["level", "group"])

    def test_resolvability_is_decided_on_regions_old_rule_reported_beside(self):
        r = self.res.loc[("subfamily", "H")]                    # 210 words in one tract: 2 regions, 7 non-overlapping words
        self.assertEqual((int(r.n_tracts_specific), int(r.n_regions_specific), int(r.n_nonoverlap_specific)), (1, 2, 7))
        self.assertTrue(bool(r.historical_min3))
        self.assertEqual(r.status, "FRAGILE")                   # the old rule would have said resolvable
        g3 = self.res.loc[("copy", "G3")]
        self.assertGreaterEqual(int(g3.n_regions_specific), 3)
        self.assertEqual(g3.status, "RESOLVED")
        a = self.res.loc[("family", "A")]
        self.assertEqual(int(a.n_regions_core), 3)
        self.assertLessEqual(float(a.max_region_share), 1.0)
        self.assertEqual(self.cat.manifest["settings"]["historical_min_nonoverlap"], 3)

    def test_leave_copy_out(self):
        sub = nkmer.leave_copy_out(self.cat, "subfamily")
        self.assertEqual(len(sub), 4 + 3 + 2 + 3 + 2)             # A1, A2, G_s1, H, SD1
        self.assertTrue(sub.correct.all(), sub[~sub.correct].to_string())
        self.assertTrue((sub.false_rate_best_other < 0.1).all())
        sd = sub.set_index("held_out_copy").loc["SD1_a"]          # POS-: it shares 31 words with G3 only (planted stretch)
        self.assertEqual(sd.best_other_group, "G_s2")
        self.assertGreater(sd.false_rate_best_other, 0)
        ident = sub[sub.held_out_copy.isin(["A1_c1", "A1_c2", "A1_c4", "H_c2"])]
        self.assertTrue((ident.recall_core == 1.0).all())
        fam = nkmer.leave_copy_out(self.cat, "family").set_index("held_out_copy")
        self.assertTrue(fam.loc["A2_c3", "correct"])
        self.assertFalse(fam.loc["G3", "correct"])               # NEG-: a divergent copy shares no word with its family
        self.assertEqual(float(fam.loc["G3", "recall_any"]), 0.0)
        self.assertEqual(fam.loc["G3", "assigned_to"], "SD1")    # ... and is pulled to SD1 by the planted shared stretch
        self.assertGreater(float(fam.loc["G3", "false_rate_best_other"]), 0)

    def test_panel_size_sweep_has_a_discriminator(self):
        truth = {k_: v for k_, v in self.fx.truth["POS-spike"].items() if k_[0] in ("copy", "subfamily")}
        sw = nkmer.panel_size_sweep(self.cat, self.counts["POS-spike"], truth, "POS-spike", sizes=(1, 3, 0), reps=2)
        self.assertEqual(set(sw.columns) >= {"n_regions_kept", "recovered", "false_call", "no_call", "false_call_rate"}, True)
        cp = sw[sw.level == "copy"].set_index("n_regions_kept")
        self.assertEqual(int(cp.loc["all", "false_call"]), 0)
        self.assertGreater(int(cp.loc[1, "no_call"]), int(cp.loc["all", "no_call"]))   # one region never supports NOT_DETECTED
        self.assertGreaterEqual(float(cp.loc["all", "recovered_rate"]), float(cp.loc[1, "recovered_rate"]))
        sf = sw[sw.level == "subfamily"].set_index("n_regions_kept")
        self.assertEqual(int(sf.loc["all", "false_call"]), 0)

    def test_POS_reads_with_sequencing_errors(self):
        """0.5 % substitutions (the pilots used 0.2-0.5 %): markers and controls lose words alike."""
        c = extra()["error"]
        e = nkmer.estimate_dosage(self.cat, c, "POS-spike_err0.5").estimates
        for (lv, g), v in self.fx.truth["POS-spike"].items():
            r = est_row(e, lv, g)
            tol = fixture.COPY_ABS_TOL if lv == "copy" else fixture.DOSAGE_REL_TOL * v
            self.assertLessEqual(abs(r.estimate - v), tol, f"{lv}:{g} {r.estimate}")
        d_err = est_row(e, "family", "A").control_depth_global
        d_ok = est_row(nkmer.estimate_dosage(self.cat, self.counts["POS-spike"], "x").estimates, "family", "A").control_depth_global
        self.assertLess(abs(d_err / d_ok - 0.995 ** K), 0.06)     # exact-word survival (1 - e)^k = 0.856

    def test_planted_variants_in_marker_positions(self):
        e = nkmer.estimate_dosage(self.cat, extra()["variant"], "POS-variant").estimates
        a = est_row(e, "family", "A")                           # one of three core tracts carries a substitution
        self.assertLessEqual(abs(a.estimate - 7), fixture.DOSAGE_REL_TOL * 7)
        self.assertIn("DISCORDANT_REGIONS", a.qc_flags)
        self.assertEqual(a.region_min, 0.0)
        for g, v in (("A1", 4), ("A2", 3)):
            self.assertLessEqual(abs(est_row(e, "subfamily", g).estimate - v), fixture.DOSAGE_REL_TOL * v)
        g2 = est_row(e, "copy", "G2")                           # 1-bp deletion inside one copy-specific tract
        self.assertEqual(g2.status, "DETECTED")
        self.assertLessEqual(abs(g2.estimate - 1), fixture.COPY_ABS_TOL)
        self.assertIn("DISCORDANT_REGIONS", g2.qc_flags)
        b = est_row(e, "copy", "SD1_b")                         # divergent allele of a present copy
        self.assertEqual(b.status, "NOT_DETECTED")
        self.assertIn("divergent allele cannot be told apart", b.note)
        self.assertNotIn("absent'", b.status)
        self.assertLessEqual(abs(est_row(e, "copy", "SD1_a").estimate - 2), 0.15 * 2)

    def test_k25_and_k31_give_the_same_dosage(self):
        d = tempfile.mkdtemp(prefix="nkmer_k25_")
        try:
            cat = nkmer.discover(self.fx.targets, k=25, reference=self.fx.reference, exclude_fasta=self.fx.exclude_fasta,
                                 exclude_bed=self.fx.exclude_bed)
            res = cat.resolvability.set_index(["level", "group"])
            self.assertEqual(int(res.loc[("copy", "A1_c3"), "n_specific"]), 2 * 25)
            c, _ = nkmer.count_reads(cat.markers.kmer_int.to_numpy(), 25, fixture.simulate_reads(self.fx, "POS-spike"))
            e = nkmer.estimate_dosage(cat, c, "POS-spike").estimates
            for (lv, g), v in self.fx.truth["POS-spike"].items():
                r = est_row(e, lv, g)
                tol = fixture.COPY_ABS_TOL if lv == "copy" else fixture.DOSAGE_REL_TOL * v
                self.assertLessEqual(abs(r.estimate - v), tol, f"k=25 {lv}:{g} {r.estimate}")
            self.assertNotEqual(cat.panel_version, self.cat.panel_version)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class TestMixtureGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st = state()
        cls.fx, cls.cat, cls.counts = st["fx"], st["cat"], st["counts"]
        cls.res = {s: nkmer.estimate_dosage(cls.cat, cls.counts[s], s) for s in ("POS-1x", "POS-spike")}

    def comp(self, sample, level, group):
        m = self.res[sample].mixture
        return m[(m.level == level) & (m.group == group)].set_index("component")

    def test_regression_family_G_subset_is_not_the_whole_family(self):
        """Receipt of 29 Nov: family G read 2.38 for a planted 1.5. Cause: the markers used (shared by G1 and G2) do not
        exist in G3, yet their ratio was multiplied by all 3 copies. Now: scaled by the 2 copies covered, labelled."""
        r = est_row(self.res["POS-spike"].estimates, "family", "G")
        self.assertEqual(r.status, "ESTIMATED_SUBSET_OF_COPIES")
        self.assertEqual(int(r.n_copies_covered), 2)
        self.assertIn("SEQUENCE SUBSET", r.note)
        self.assertLessEqual(abs(r.estimate - 1.5), 0.15 * 1.5)      # G1 (1) + G2 (0.5): the two copies covered
        self.assertGreater(abs(r.estimate - 2.38), 0.5)
        r1 = est_row(self.res["POS-1x"].estimates, "family", "G")    # here the subset (2) is NOT the family (3)
        self.assertLessEqual(abs(r1.estimate - 2), 0.15 * 2)
        self.assertLessEqual(abs(self.comp("POS-1x", "family", "G").loc["(sum)", "estimate"] - 3), 0.15 * 3)

    def test_POS_mixture_where_identifiable(self):
        g = self.comp("POS-spike", "family", "G")
        self.assertTrue((g.status == "MIXTURE_ESTIMATED").all())
        for c, v in (("G1", 1), ("G2", 0.5), ("G3", 0), ("(sum)", 1.5)):
            self.assertLessEqual(abs(g.loc[c, "estimate"] - v), 0.25, f"{c} {g.loc[c, 'estimate']}")
        a = self.comp("POS-spike", "family", "A")                    # identical copies = one component, never split
        self.assertEqual(set(a.index), {"A1_c1+A1_c2+A1_c4", "A1_c3", "A2_c1+A2_c2", "A2_c3", "(sum)"})
        for c, v in (("A1_c1+A1_c2+A1_c4", 3), ("A2_c1+A2_c2", 4.5), ("(sum)", 9.5)):
            self.assertLessEqual(abs(a.loc[c, "estimate"] - v), 0.15 * v, f"{c} {a.loc[c, 'estimate']}")
        self.assertEqual(int(a.loc["A1_c1+A1_c2+A1_c4", "n_copies_merged"]), 3)
        h = self.comp("POS-1x", "family", "H")
        self.assertEqual(list(h.index), ["H_c1+H_c2+H_c3", "(sum)"])
        self.assertLessEqual(abs(h.loc["(sum)", "estimate"] - 3), 0.45)

    def test_NEG_no_number_where_not_identifiable(self):
        m = self.cat.markers
        c = self.counts["POS-spike"].astype(float)
        c[(m["group@copy"] == "G3").to_numpy()] = np.nan             # the only words of G3 were not counted
        mx = nkmer.mixture_estimate(self.cat, c, "family", "G", "missing")
        self.assertTrue((mx.status == "NOT_IDENTIFIABLE").all() and mx.estimate.isna().all())
        self.assertIn("missing, not zero", mx.note.iloc[0])
        strict = nkmer.mixture_estimate(self.cat, self.counts["POS-spike"], "family", "A", "strict",
                                        settings=Settings(mixture_max_condition=1.0))
        self.assertTrue((strict.status == "NOT_IDENTIFIABLE").all() and strict.estimate.isna().all())
        self.assertIn("ill-conditioned", strict.note.iloc[0])
        d = nkmer.mixture_design(self.cat, "family", "A")
        self.assertEqual(d["rank"], 4)
        self.assertEqual(d["n_members"], 7)


def _bam_records(n=60, seed=5):
    rng = np.random.default_rng(seed)
    g = "".join(rng.choice(list("ACGT"), 3000))
    recs = []
    for i in range(n):
        s = int(rng.integers(0, 2800))
        L = int(rng.integers(60, 151))
        seq = g[s:s + L]
        if i % 7 == 0:
            seq = seq[:20] + "N" + seq[21:]
        flag = [0, 0x4, 0x10, 0x41, 0x81, 0x100, 0x800, 0x400, 0x4 | 0x400][i % 9]
        qual = rng.integers(2, 41, len(seq)).tolist() if i % 5 else None
        cigar = [(0, len(seq))] if not flag & 0x4 else []
        recs.append(dict(name=f"r{i}", flag=flag, seq=seq, qual=qual, ref_id=-1 if flag & 0x4 else 0,
                         pos=-1 if flag & 0x4 else s, cigar=cigar))
    return g, recs


class TestBamReaderAndReadPolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nkmer_bam_")
        self.g, self.recs = _bam_records()
        self.bam = bamio.write_bam(os.path.join(self.tmp, "tiny.bam"), self.recs, references=[("chr1", 3000)], block_bytes=700)
        self.ks = np.unique(core.kmers_of(self.g, K)[0])

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def oracle(self, policy):
        want = collections.Counter()
        n = 0
        for r in self.recs:
            if policy.skip(r["flag"]):
                continue
            n += 1
            s = r["seq"]
            if policy.min_base_quality and r["qual"] is not None:
                s = "".join("N" if q < policy.min_base_quality else b for b, q in zip(s, r["qual"]))
            want.update(slow_kmers(s, K))
        return [want.get(x, 0) for x in core.decode_kmers(self.ks, K)], n

    def test_round_trip_of_records_across_many_blocks(self):
        with open(self.bam, "rb") as fh:
            self.assertGreater(sum(1 for _ in bamio.bgzf_blocks(fh)), 10)      # records span block borders
        header, recs = nkmer.read_bam(self.bam)
        got = list(recs)
        self.assertEqual(header["references"], [("chr1", 3000)])
        self.assertIn("@HD", header["text"])
        self.assertEqual(len(got), len(self.recs))
        for (flag, seq, qual, name), r in zip(got, self.recs):
            self.assertEqual((flag, seq.decode(), name.decode()), (r["flag"], r["seq"], r["name"]))
            self.assertEqual(list(qual), r["qual"] if r["qual"] is not None else [255] * len(r["seq"]))

    def test_counts_under_each_policy_equal_a_string_oracle(self):
        for pol in (nkmer.ReadPolicy(), nkmer.ReadPolicy(min_base_quality=20), nkmer.ReadPolicy(keep_duplicates=False),
                    nkmer.ReadPolicy(drop_flags=0), nkmer.ReadPolicy(pair_policy="first_only"),
                    nkmer.ReadPolicy(min_base_quality=30, keep_duplicates=False, pair_policy="first_only")):
            src = nkmer.BamSource(self.bam, sample="tiny", policy=pol)
            got, rep = nkmer.count_reads(self.ks, K, src)
            want, n = self.oracle(pol)
            self.assertEqual(list(got), want, pol.key())
            self.assertEqual(src.n_seen - src.n_skipped, n, pol.key())
            self.assertIn(pol.key(), rep.note)
        default = nkmer.ReadPolicy()
        self.assertTrue(default.skip(0x100) and default.skip(0x800) and not default.skip(0x400) and not default.skip(0x4))

    def test_a_low_quality_base_breaks_the_window(self):
        seq = self.g[100:200]
        qual = [40] * 100
        qual[50] = 5
        bam = bamio.write_bam(os.path.join(self.tmp, "one.bam"), [("r", 4, seq, qual)])
        plain, _ = nkmer.count_reads(self.ks, K, nkmer.BamSource(bam, policy=nkmer.ReadPolicy()))
        masked, _ = nkmer.count_reads(self.ks, K, nkmer.BamSource(bam, policy=nkmer.ReadPolicy(min_base_quality=20)))
        self.assertEqual(int(plain.sum()), 100 - K + 1)
        self.assertEqual(int(masked.sum()), 100 - K + 1 - K)          # the 31 windows over base 50 are gone

    def test_fastq_quality_filter_matches_the_bam_reader(self):
        fq = os.path.join(self.tmp, "tiny.fastq.gz")
        with gzip.open(fq, "wt", newline="\n") as fh:
            for r in self.recs:
                q = r["qual"] if r["qual"] is not None else [40] * len(r["seq"])
                fh.write(f"@{r['name']}\n{r['seq']}\n+\n{''.join(chr(33 + x) for x in q)}\n")
        pol = nkmer.ReadPolicy(min_base_quality=20, drop_flags=0)
        a, _ = nkmer.count_reads(self.ks, K, nkmer.FastxSource(fq, policy=pol))
        b, _ = nkmer.count_reads(self.ks, K, nkmer.BamSource(self.bam, policy=pol))
        self.assertTrue(np.array_equal(a, b))
        fa = os.path.join(self.tmp, "x.fa")
        with open(fa, "w") as fh:
            fh.write(">a\nACGT\n")
        with self.assertRaises(ValueError):                             # NEG-: a quality filter on FASTA
            list(nkmer.FastxSource(fa, policy=pol))

    def test_NEG_truncated_file_and_bad_eof_block_are_refused(self):
        raw = open(self.bam, "rb").read()
        self.assertTrue(raw.endswith(bamio.EOF_BLOCK))
        cases = {"cut inside a block": raw[: int(len(raw) * 0.6)],
                 "EOF block missing": raw[: -len(bamio.EOF_BLOCK)],
                 "EOF block damaged": raw[:-8] + b"\x01\x02\x03\x04" + raw[-4:],
                 "CRC of a data block wrong": raw[:400] + bytes([raw[400] ^ 0xFF]) + raw[401:],
                 "not BGZF": b"\x1f\x8b\x08\x00" + raw[4:],
                 "empty": b""}
        for name, data in cases.items():
            p = os.path.join(self.tmp, "bad.bam")
            with open(p, "wb") as fh:
                fh.write(data)
            with self.assertRaises(nkmer.BamFormatError, msg=name):
                list(nkmer.BamSource(p))
            with self.assertRaises(nkmer.BamFormatError, msg=name + " (through count_reads)"):
                nkmer.count_reads(self.ks, K, nkmer.BamSource(p))
        p = os.path.join(self.tmp, "noeof.bam")
        with open(p, "wb") as fh:
            fh.write(raw[: -len(bamio.EOF_BLOCK)])
        self.assertEqual(len(list(nkmer.BamSource(p, policy=nkmer.ReadPolicy(drop_flags=0), require_eof=False))), len(self.recs))

    def test_cram_goes_through_an_approved_route(self):
        p = os.path.join(self.tmp, "x.cram")
        open(p, "wb").write(b"CRAM")
        with self.assertRaises(ValueError):
            nkmer.BamSource(p)
        with self.assertRaises(NotImplementedError) as cm:
            list(nkmer.CramSource(p))
        self.assertIn("Galaxy", str(cm.exception))

    def test_POS_fixture_reads_through_a_bam_give_the_same_counts(self):
        st = state()
        fx, cat = st["fx"], st["cat"]
        reads = list(fixture.simulate_reads(fx, "POS-spike", depth=4))
        bam = bamio.write_bam(os.path.join(self.tmp, "fx.bam"), ((f"q{i}", 4, r, [30] * len(r)) for i, r in enumerate(reads)))
        ks = cat.markers.kmer_int.to_numpy()
        a, _ = nkmer.count_reads(ks, K, reads)
        b, rep = nkmer.count_reads(ks, K, nkmer.BamSource(bam, sample="POS-spike", policy=nkmer.ReadPolicy(min_base_quality=20), read_source="full"),
                                   cache_dir=os.path.join(self.tmp, "cache"), panel_version=cat.panel_version)
        self.assertTrue(np.array_equal(a, b))
        self.assertGreater(int(a.sum()), 0)
        self.assertIn(f"{len(reads):,} reads", rep.note)


class TestCacheIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nkmer_cid_")
        self.g, self.recs = _bam_records()
        self.bam = bamio.write_bam(os.path.join(self.tmp, "tiny.bam"), self.recs)
        self.ks = np.unique(core.kmers_of(self.g, K)[0])
        self.cache = os.path.join(self.tmp, "cache")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def count(self, pol, version="v1", compatible=(), ks=None):
        return nkmer.count_reads(self.ks if ks is None else ks, K, nkmer.BamSource(self.bam, sample="s", policy=pol, read_source="full"),
                                 cache_dir=self.cache, panel_version=version, compatible_panel_versions=compatible)

    def test_another_read_policy_is_another_store(self):
        p0, p20 = nkmer.ReadPolicy(), nkmer.ReadPolicy(min_base_quality=20)
        a, r1 = self.count(p0)
        b, r2 = self.count(p20)
        self.assertEqual((r1.n_from_cache, r2.n_from_cache), (0, 0))
        self.assertNotEqual(r1.store_dir, r2.store_dir)
        self.assertGreater(int(a.sum()), int(b.sum()))
        a2, r3 = self.count(p0)
        self.assertEqual((r3.n_counted, r3.n_from_cache), (0, self.ks.size))
        self.assertTrue(np.array_equal(a, a2))
        for pol in (nkmer.ReadPolicy(keep_duplicates=False), nkmer.ReadPolicy(pair_policy="first_only"), nkmer.ReadPolicy(drop_flags=0)):
            _c, r = self.count(pol)
            self.assertEqual(r.n_from_cache, 0, pol.key())

    def test_another_panel_version_is_not_reused_unless_declared_compatible(self):
        pol = nkmer.ReadPolicy()
        a, r1 = self.count(pol, "v1")
        b, r2 = self.count(pol, "v2")
        self.assertEqual((r2.n_from_cache, r2.n_counted), (0, self.ks.size))
        self.assertTrue(np.array_equal(a, b))
        _c, r3 = self.count(pol, "v3", compatible=("v1",))
        self.assertEqual((r3.n_from_cache, r3.n_counted), (self.ks.size, 0))
        half = self.ks[: self.ks.size // 2]
        _c, r4 = self.count(pol, "v4", ks=half)                   # a new version counts again, even for known words
        self.assertEqual(r4.n_counted, half.size)
        _c, r5 = self.count(pol, "v4")                            # same version: only the missing half
        self.assertEqual((r5.n_from_cache, r5.n_counted), (half.size, self.ks.size - half.size))

    def test_declared_policy_must_be_the_policy_of_the_source(self):
        src = nkmer.BamSource(self.bam, policy=nkmer.ReadPolicy(min_base_quality=20))
        with self.assertRaises(ValueError):
            nkmer.count_reads(self.ks, K, src, policy=nkmer.ReadPolicy())


if __name__ == "__main__":
    unittest.main(verbosity=2)
