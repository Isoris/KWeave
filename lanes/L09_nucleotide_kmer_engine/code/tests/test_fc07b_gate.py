"""Round F-C07b: requests of lane L17 taken into the round (R01 control centre, R02 both zero rules, R03 per-fish
GC model, R06 control exclusions, R09 NEG- rows, R10 group bootstrap, R12 units, R13 censoring outside the slice,
R14 BUSCO set from a miniprot GFF) and the control gate of a production call (author, 2026-11-30). Synthetic only.
"""
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nkmer  # noqa: E402
from nkmer import core, normalise, gate  # noqa: E402
from nkmer.fixture_depth import write_fasta_with_fai, random_seq  # noqa: E402

K = 31
_T = {}


def tmpdir():
    if "tmp" not in _T:
        _T["tmp"] = tempfile.mkdtemp(prefix="nkmer_fc07b_gate_", dir=os.environ.get("TMP"))
    return _T["tmp"]


def tearDownModule():
    if "tmp" in _T:
        shutil.rmtree(_T["tmp"], ignore_errors=True)


def words_table(n, cls="unit", mult=1, seed=0):
    rng = np.random.default_rng(seed)
    ks = np.unique(core.canonical_int(rng.integers(0, 2 ** 62, n + 200, dtype=np.uint64), K))[:n]
    return pd.DataFrame(dict(kmer_int=ks, word_class=cls, multiplicity=mult, pos0=np.arange(n) * 200, gc_count=15))


class TestControlCentreAndZeroRules(unittest.TestCase):
    def test_R01_median_is_quantised_at_six_counts_trimmed_mean_is_not(self):
        rng = np.random.default_rng(1)
        ctrl = rng.poisson(6.4, 10000).astype(float)
        cgc = np.full(ctrl.size, 15)
        w = words_table(4000)
        N = rng.poisson(1.10 * 6.4, len(w)).astype(float)
        out = {}
        for model in ("class_median", "class_trimmed_mean"):
            e = nkmer.panel_dosage(w, N, {"c": (cgc, ctrl)}, K, gc_model=model)[0].set_index("estimator")
            out[model] = float(e.loc["ratio_of_sums", "estimate"])
            self.assertIn("median" if model == "class_median" else "trimmed_mean", e.loc["ratio_of_sums", "control_centre"])
        self.assertEqual(np.median(ctrl), 6.0)
        self.assertGreater(abs(out["class_median"] - 1.10) / 1.10, 0.04)          # the integer median: 7.04 / 6 = 1.17
        self.assertLess(abs(out["class_trimmed_mean"] - 1.10) / 1.10, 0.02)
        # the engine's own estimator carries the same named option; the default is unchanged
        self.assertEqual(nkmer.Settings().control_centre, "median")
        cd_m = nkmer.ControlDepth(cgc, ctrl, K, nkmer.Settings())
        cd_t = nkmer.ControlDepth(cgc, ctrl, K, nkmer.Settings(control_centre="trimmed_mean"))
        self.assertEqual(cd_m.depth(np.array([15]))[0][0], 6.0)
        self.assertLess(abs(cd_t.depth(np.array([15]))[0][0] - 6.4), 0.1)
        with self.assertRaises(ValueError):
            nkmer.ControlDepth(cgc, ctrl, K, nkmer.Settings(control_centre="mode"))

    def test_R02_both_zero_rules_are_written_in_every_row(self):
        rng = np.random.default_rng(2)
        ctrl = rng.poisson(12, 20000).astype(float)
        ctrl[rng.random(ctrl.size) < 0.15] = 0                                    # structural zeros among the controls
        cgc = rng.integers(12, 18, ctrl.size)
        w = words_table(3000)
        w["gc_count"] = rng.integers(12, 18, len(w))
        N = rng.poisson(12 * 0.85, len(w)).astype(float)
        e = nkmer.panel_dosage(w, N, {"c": (cgc, ctrl)}, K)[0]
        self.assertEqual(len(e), 3)
        for r in e.itertuples():
            self.assertTrue(np.isfinite(r.estimate_zeros_kept) and np.isfinite(r.estimate_zeros_excluded), r.estimator)
            self.assertEqual(r.control_zero_rule, "zeros_kept")
            self.assertAlmostEqual(r.estimate, r.estimate_zeros_kept, places=12)
            self.assertLess(abs(r.estimate_zeros_kept / r.estimate_zeros_excluded - 1 / 0.85) / (1 / 0.85), 0.01, r.estimator)
        e2 = nkmer.panel_dosage(w, N, {"c": (cgc, ctrl)}, K, gc_model_kw=dict(include_zeros=False))[0]
        self.assertTrue((e2.control_zero_rule == "zeros_excluded").all())
        self.assertTrue(np.allclose(e2.estimate, e.estimate_zeros_excluded))
        self.assertTrue(np.allclose(e2.estimate_zeros_kept, e.estimate))

    def test_R03_per_fish_smooth_model_opposite_slopes_and_flagged_range(self):
        rng = np.random.default_rng(3)
        for fish, slope in (("up", +0.25), ("down", -0.25)):
            cgc = rng.integers(8, 21, 60000)                                      # controls span classes 8..20
            few = rng.random(cgc.size) < 0.006                                    # class 22: about 360 controls; class 6: none
            cgc[few] = 22
            mu = 10 + slope * (cgc - 14)
            ctrl = rng.poisson(mu).astype(float)
            for g_t in (9, 19):
                w = words_table(3000, seed=g_t)
                w["gc_count"] = g_t
                N = rng.poisson(2.0 * (10 + slope * (g_t - 14)), len(w)).astype(float)
                for model in ("class_trimmed_mean", "class_smooth"):
                    e = nkmer.panel_dosage(w, N, {"c": (cgc, ctrl)}, K, gc_model=model)[0].set_index("estimator")
                    self.assertLess(abs(float(e.loc["ratio_of_sums", "estimate"]) - 2.0) / 2.0, 0.05, f"{fish} class {g_t} {model}")
            m = normalise.ClassSmooth().fit(cgc, ctrl)
            D, _n, basis = m.depth(np.array([6, 14, 25]))
            self.assertEqual(basis.tolist(), ["outside_supported_range:8", "smooth_fit", "outside_supported_range:22"])
            Df, _n, bf = normalise.ClassSmooth(on_sparse="flag").fit(cgc, ctrl).depth(np.array([6, 14, 25]))
            self.assertTrue(np.isnan(Df[[0, 2]]).all() and np.isfinite(Df[1]))
            self.assertEqual(bf[0], "class_outside_supported_range")
            w = words_table(500, seed=99)
            w["gc_count"] = 6
            e = nkmer.panel_dosage(w, rng.poisson(10, 500).astype(float), {"c": (cgc, ctrl)}, K, gc_model="class_smooth")[0]
            self.assertIn("GC_CLASS_BELOW_MIN_CONTROLS", e.qc_flags.iloc[0])      # the unsupported class is flagged, never silent
        self.assertIn("PROPOSAL", normalise.ClassSmooth.__doc__)

    def test_R10_bootstrap_resamples_groups_when_given(self):
        rng = np.random.default_rng(4)
        genes = np.repeat(np.arange(200), 100)
        gene_effect = rng.normal(1.0, 0.25, 200)[genes]                           # words of one gene move together
        ctrl = rng.poisson(10 * gene_effect).astype(float)
        cgc = np.full(ctrl.size, 15)
        w = words_table(2000)
        N = rng.poisson(10, len(w)).astype(float)
        by_word = nkmer.panel_dosage(w, N, {"c": (cgc, ctrl)}, K, n_boot=100)[0].iloc[0]
        by_gene = nkmer.panel_dosage(w, N, {"c": (cgc, ctrl, genes)}, K, n_boot=100)[0].iloc[0]
        self.assertEqual((by_word.bootstrap_unit, by_gene.bootstrap_unit), ("control words", "control groups"))
        self.assertGreater(by_gene.boot_sd, 3 * by_word.boot_sd)                  # word bootstrap understates the dispersion


class TestNegRowsCensoringUnits(unittest.TestCase):
    def test_NEG_rows(self):
        rng = np.random.default_rng(5)
        cgc = rng.integers(10, 20, 50000)
        ctrl = rng.poisson(8 + 0.2 * (cgc - 15)).astype(float)
        chrom = rng.integers(0, 28, ctrl.size)
        neg = nkmer.neg_control_rows(cgc, ctrl, "F", "genome", parts=5, groups=chrom)
        self.assertEqual(len(neg), 5)
        self.assertTrue(neg.target.str.startswith("NEG-control_split_part").all())
        self.assertTrue(((neg.estimate - 1).abs() < 0.03).all())
        self.assertIn("28 groups", neg.split.iloc[0])
        half = nkmer.neg_control_rows(cgc, ctrl, "F", "genome", parts=2)
        self.assertEqual(len(half), 2)
        a = nkmer.neg_absent_row(np.r_[np.zeros(9990), np.ones(10)], "F", control_depth=8.0)
        self.assertEqual((int(a.n_words.iloc[0]), int(a.n_words_seen.iloc[0]), float(a.share_words_seen.iloc[0])), (10000, 10, 0.001))
        s = nkmer.kmer_survival(6.0, 10_000_000_000, 1_000_000_000, 134, 31)
        self.assertAlmostEqual(s["kmer_survival"], 6.0 / (10 * 104 / 134), places=9)

    def test_R13_a_word_outside_the_slice_is_censored_not_zero(self):
        contigs = ["c1", "c2"]
        regions_ = [("c1", 1000, 5000), ("c2", 0, 800)]
        hit_word = np.array([0, 0, 1, 1, 2, 3, 3])
        hit_contig = np.array([0, 0, 0, 0, 1, 0, 1])
        hit_pos = np.array([1000, 4969, 2000, 15000, 100, 4980, 100])          # word 1: one occurrence 10 kb outside; word 3: runs over the edge
        inside = nkmer.words_inside_regions(5, hit_word, hit_contig, hit_pos, contigs, regions_, K)
        self.assertEqual(inside.tolist(), [True, False, True, False, False])     # word 4 has no reference occurrence at all
        c, n = nkmer.censor_outside_slice(np.array([40, 0, 12, 3, 0]), inside)
        self.assertEqual(n, 3)
        self.assertTrue(np.isnan(c[[1, 3, 4]]).all())
        self.assertEqual(c[[0, 2]].tolist(), [40.0, 12.0])
        w = words_table(5)
        e = nkmer.panel_dosage(w, c, {"c": (np.full(5000, 15), np.random.default_rng(1).poisson(10, 5000).astype(float))}, K)[0]
        self.assertEqual(int(e.n_words_missing.iloc[0]), 3)                     # missing, and counted as missing

    def test_R12_no_ratio_between_unlike_units(self):
        kmer = pd.DataFrame([dict(sample="F", target="T", estimator="ratio_of_sums", estimate=9.0, unit="SD copy", n_units_reference=9.0, estimand="a")])
        dep = pd.DataFrame([dict(sample="F", target="T", estimator="K6_depth_coverage", mapq_policy="MAPQ0_included", estimate=5.1,
                                 unit="member gene", n_units_reference=5.0, estimand="b")])
        with self.assertRaises(nkmer.UnitMismatchError):
            nkmer.kmer_depth_table(kmer, dep, pairs=[("ratio_of_sums", "K6_depth_coverage", "MAPQ0_included")])
        _l, comp = nkmer.kmer_depth_table(kmer, dep, pairs=[("ratio_of_sums", "K6_depth_coverage", "MAPQ0_included")], allow_unlike_units=True)
        self.assertEqual(comp.unit_flag.iloc[0], "UNLIKE_UNITS")
        same = dep.assign(unit="SD copy", n_units_reference=9.0)
        _l, comp = nkmer.kmer_depth_table(kmer, same, pairs=[("ratio_of_sums", "K6_depth_coverage", "MAPQ0_included")])
        self.assertEqual(comp.unit_flag.iloc[0], "")

    def test_platform_is_read_from_the_header_never_assumed(self):
        h = "@HD\tVN:1.6\n@RG\tID:a\tSM:fish\tPL:ILLUMINA\tLB:lib1\n@RG\tID:b\tSM:fish\tPL:ILLUMINA\tLB:lib2\n"
        p = nkmer.read_group_platform(h)
        self.assertEqual((p["platform"], p["library"], p["platform_source"]), ("ILLUMINA", "lib1|lib2", "@RG PL"))
        self.assertEqual(nkmer.read_group_platform("@HD\tVN:1.6\n@RG\tID:a\n")["platform"], "not in header")
        src = open(os.path.join(os.path.dirname(nkmer.__file__), "cramsource.py")).read() + open(os.path.join(os.path.dirname(nkmer.__file__), "gate.py")).read()
        self.assertNotIn('"MGISEQ"', src.replace("label 'MGISEQ' was wrong", ""))


class TestControlSetBuilders(unittest.TestCase):
    def test_R06_exclusions_are_named_recorded_filters(self):
        lengths = {"c1": 12_000_000}
        iv = [("c1", 100_000, 100_200, "near_end"), ("c1", 4_000_000, 4_000_200, "in_sd"), ("c1", 4_150_000, 4_150_200, "near_sd"),
              ("c1", 6_000_000, 6_000_200, "ok"), ("c1", 7_000_100, 7_000_300, "in_gap")]
        ex = {"segmental_duplications": ([("c1", 3_990_000, 4_010_000)], 200_000), "gaps": ([("c1", 7_000_000, 7_000_500)], 0)}
        kept, tab, rec = nkmer.filter_control_intervals(iv, lengths, ex, end_margin=3_000_000)
        self.assertEqual([k[3] for k in kept], ["ok"])
        t = tab.set_index("label")
        self.assertEqual(t.loc["near_end", "reasons"], "contig_end(<3000000)")
        self.assertEqual(t.loc["in_sd", "reasons"], "segmental_duplications(<200000)")
        self.assertEqual(t.loc["near_sd", "reasons"], "segmental_duplications(<200000)")
        self.assertEqual(t.loc["in_gap", "reasons"], "gaps(overlap)")
        self.assertEqual((rec["n_in"], rec["n_kept"], rec["layers"]["gaps"]["min_distance"]), (5, 1, 0))

    def test_R14_busco_set_from_a_miniprot_gff_with_filters_and_alternate_genome(self):
        rng = np.random.default_rng(12)
        s = lambda n: random_seq(rng, n).tobytes().decode()  # noqa: E731
        e1a, e1b, e2, e3, e4 = s(300), s(250), s(400), s(300), s(350)
        intron = s(500)
        A = s(1000) + e1a + intron + e1b + s(800) + e2 + s(800) + e3 + s(600) + e3 + s(700) + e4 + s(1000)
        B = s(900) + e1a + s(450) + e1b + s(800) + e2 + s(900) + e3 + s(900) + e4 + s(1100)
        ref = write_fasta_with_fai(os.path.join(tmpdir(), "mp_ref.fa"), {"hapA_1": A, "hapB_1": B})
        g = "ACGT"[("ACGT".index(e2[200]) + 1) % 4]                             # guard base: the planted piece is not extended by chance
        alt = write_fasta_with_fai(os.path.join(tmpdir(), "mp_alt.fa"), {"alt1": s(300) + e1a + s(300) + e1b + s(200) + e2[:200] + g + s(100) + e2[:200] + g + s(300)})

        def gff(path, seq, genes):
            with open(path, "w") as fh:
                fh.write("##gff-version 3\n")
                for i, (pid, exons) in enumerate(genes):
                    spans = []
                    for ex, nth in exons:
                        j = -1
                        for _ in range(nth + 1):
                            j = seq.index(ex, j + 1)
                        spans.append((j + 1, j + len(ex)))
                    lo, hi = min(a for a, _b in spans), max(b for _a, b in spans)
                    fh.write(f"{genes_contig[path]}\tminiprot\tmRNA\t{lo}\t{hi}\t100\t+\t.\tID=MP{i:06d};Rank=1;Identity=0.99;Target={pid} 1 100\n")
                    for a, b_ in spans:
                        fh.write(f"{genes_contig[path]}\tminiprot\tCDS\t{a}\t{b_}\t50\t+\t0\tParent=MP{i:06d};Rank=1;Target={pid} 1 50\n")
                    fh.write(f"{genes_contig[path]}\tminiprot\tstop_codon\t{hi - 2}\t{hi}\t0\t+\t0\tParent=MP{i:06d};Rank=1\n")
        ga, gb = os.path.join(tmpdir(), "A.gff"), os.path.join(tmpdir(), "B.gff")
        genes_contig = {ga: "hapA_1", gb: "hapB_1"}
        gff(ga, A, [("p1", [(e1a, 0), (e1b, 0)]), ("p2", [(e2, 0)]), ("p3", [(e3, 0)]), ("p3", [(e3, 1)]), ("p4", [(e4, 0)])])
        gff(gb, B, [("p1", [(e1a, 0), (e1b, 0)]), ("p2", [(e2, 0)]), ("p3", [(e3, 0)]), ("p4", [(e4, 0)])])
        g, ex = nkmer.read_miniprot_gff(ga)
        self.assertEqual((len(g), len(ex), int(g.set_index("gene_id").n_alignments.loc["p3"].iloc[0])), (5, 6, 2))
        mask = [("hapA_1", A.index(e4) - 50, A.index(e4) + 20)]                 # p4 lies in a masked interval of hapA
        hap = {"hapA": "hapA_", "hapB": "hapB_"}
        cs, G = nkmer.build_miniprot_busco_controlset({"hapA": ga, "hapB": gb}, ref, hap, k=K, cache_dir=os.path.join(tmpdir(), "mp_cache"),
                                                      exclusions={"v102_mask": (mask, 0)}, alternate_references={"RefSeqAlt": alt})
        canon = lambda x: {min(x[i:i + K], core.revcomp(x[i:i + K])) for i in range(len(x) - K + 1)}  # noqa: E731
        self.assertEqual(sorted(set(G[G.kept].gene_id)), ["p1", "p2"])          # p3 twice in hapA; p4 masked
        self.assertEqual(G[G.gene_id == "p4"].reasons.iloc[0], "hapA:v102_mask(overlap)")
        self.assertEqual(set(core.decode_kmers(cs.kmers, K).tolist()), canon(e1a) | canon(e1b) | canon(e2))   # CDS words only: no intron word
        self.assertEqual(cs.name, "BUSCO_miniprot_both_haplotypes")
        self.assertIn("ASSUMED", cs.definition)
        self.assertEqual(cs.meta["filters"]["n_genes_dropped_by_filters"], 1)
        self.assertEqual(cs.meta["filters"]["alternate_genomes"]["RefSeqAlt"]["used_as_filter"], False)
        self.assertEqual(cs.meta["filters"]["alternate_genomes"]["RefSeqAlt"]["n_words_count_2plus"], 170)
        self.assertEqual(len(cs.intervals), 4)
        self.assertEqual(cs.intervals[0][2] - cs.intervals[0][1], 300 + 500 + 250)     # the gene interval (for depth) spans the intron
        cs2, _g = nkmer.build_miniprot_busco_controlset({"hapA": ga, "hapB": gb}, ref, hap, k=K, cache_dir=os.path.join(tmpdir(), "mp_cache"),
                                                        exclusions={"v102_mask": (mask, 0)}, alternate_references={"RefSeqAlt": alt},
                                                        alternate_unique=True, name="BUSCO_alt_unique")
        self.assertEqual(set(core.decode_kmers(cs2.kmers, K).tolist()), canon(e1a) | canon(e1b))      # e2 is duplicated or absent in the alternate genome
        self.assertIn("exactly one occurrence in RefSeqAlt", cs2.screen)
        base = cs.write(os.path.join(tmpdir(), "cs_out"))
        self.assertTrue(os.path.exists(base.replace(".controlset.json", ".intervals.bed")))


class TestProductionGate(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(21)
        self.w = pd.concat([words_table(400, "junction", 3, 1), words_table(2000, "spacer", 1, 2)], ignore_index=True)
        self.N = rng.poisson(8 * self.w.multiplicity.to_numpy()).astype(float)
        g = rng.integers(12, 19, 30000)
        self.A = (g, rng.poisson(8, g.size).astype(float))
        g2 = rng.integers(12, 19, 12000)
        self.B = (g2, rng.poisson(8, g2.size).astype(float), np.repeat(np.arange(120), 100))
        self.units = {"junction": (924, "hairpin"), "spacer": (348, "unit")}

    def test_matrix_lists_every_required_control(self):
        m = nkmer.control_matrix()
        self.assertEqual(len(m), len(nkmer.REQUIRED_CONTROLS))
        self.assertEqual(m.control_id.tolist(), [f"C{i:02d}" for i in range(1, len(m) + 1)])
        for word in ("zero rules", "NEG- absent", "held-out", "MAPQ", "duplicates", "leave-copy-out", "leave-group-out", "leave-lineage-out",
                     "region-versus-full", "bootstrap", "long-read", "spikes", "exclusion masks", "k-mer and depth"):
            self.assertTrue(m.control.str.contains(word).any(), word)

    def test_POS_both_control_sets_side_by_side_and_gate(self):
        r = nkmer.fish_report("F1", self.w, self.N, {"genome_unique_words": self.A, "BUSCO_miniprot_both_haplotypes": self.B}, K, self.units,
                              read_source="full", policy="minQ=0|dup=keep", absent_counts=np.zeros(5000), n_boot=30, platform="ILLUMINA")
        e = r["estimates"]
        self.assertEqual(set(e.control_set), {"genome_unique_words", "BUSCO_miniprot_both_haplotypes"})
        self.assertEqual(len(e), 2 * 2 * 3)
        self.assertTrue((e.control_sets_unavailable == "").all())
        self.assertTrue((e.platform == "ILLUMINA").all())
        s = r["side_by_side"]
        self.assertEqual(len(s), 6)
        self.assertIn("ratio:BUSCO_miniprot_both_haplotypes/genome_unique_words", s.columns)
        self.assertTrue(((s["ratio:BUSCO_miniprot_both_haplotypes/genome_unique_words"] - 1).abs() < 0.05).all())
        neg = r["neg"]
        self.assertEqual(int(neg.target.str.startswith("NEG-control_split").sum()), 10)
        self.assertEqual(int(neg.target.str.startswith("NEG-heldout_half").sum()), 4)
        self.assertEqual(int((neg.target == "NEG-absent_words").sum()), 1)
        self.assertEqual(e[e.control_set == "BUSCO_miniprot_both_haplotypes"].bootstrap_unit.iloc[0], "control groups")
        led = r["ledger"]
        with self.assertRaises(nkmer.ControlGateError) as cm:                    # the separate control steps were not declared
            nkmer.check_gate(led)
        self.assertIn("C09 FAIL_MISSING", str(cm.exception))                      # fix round F-C07c wording of the refusal
        self.assertIn("C19 FAIL_MISSING", str(cm.exception))
        for c in ("C09", "C10", "C11", "C12", "C15", "C16", "C17", "C18"):
            led.run(c, "RESULTS/x.tsv")
        led.run("C13", "RESULTS/parity.tsv", cells=[dict(cell="junction", recovered=0.995, change=0.003)])
        with self.assertRaises(nkmer.ControlGateError):                          # a fixture result is never RUN for a real fish
            led.run("C14", "RESULTS/x.tsv", cells=[dict(cell="x2", value=0.9)], evidence="fixture")
        led.not_tested("C14", "fixture only: synthetic spikes TESTED, no spiked reads in this fish")
        with self.assertRaises(nkmer.ControlGateError):
            led.not_tested("C19", "  ")
        led.not_tested("C19", "no long reads exist for this fish")
        with self.assertRaises(nkmer.ControlGateError):                          # NOT_TESTED not allow-listed + no binding
            nkmer.check_gate(led)
        led.bind_reference("a" * 64, "a" * 64, "v1.0.2")
        t = nkmer.check_gate(led, allow_not_tested={"C14": "test allow-list", "C19": "test allow-list"})
        self.assertEqual(t.status.value_counts().to_dict(), {"RUN": 17, "NOT_TESTED": 2})
        self.assertEqual(t.set_index("control_id").loc["C19", "reason"], "no long reads exist for this fish")
        self.assertEqual(t.set_index("control_id").loc["C05", "result"], "PASS")

    def test_NEG_single_control_set_needs_its_reason_in_every_row(self):
        with self.assertRaises(nkmer.ControlGateError):
            nkmer.fish_report("F1", self.w, self.N, {"genome_unique_words": self.A}, K, self.units)
        r = nkmer.fish_report("F1", self.w, self.N, {"genome_unique_words": self.A}, K, self.units, n_boot=0,
                              unavailable_control_sets={"BUSCO_miniprot_both_haplotypes": "its words were not counted in the cached stores"})
        self.assertTrue(r["estimates"].control_sets_unavailable.str.contains("BUSCO_miniprot_both_haplotypes unavailable: its words").all())
        t = r["ledger"].table().set_index("control_id")
        self.assertEqual((t.loc["C01", "status"], t.loc["C05", "status"], t.loc["C06", "status"], t.loc["C09", "status"]),
                         ("NOT_TESTED", "NOT_TESTED", "NOT_TESTED", "MISSING"))
        self.assertTrue(len(r["side_by_side"]) == 0)
        self.assertEqual(nkmer.Settings().single_number_control_set, "")
        self.assertIn("PROPOSAL", nkmer.PROPOSED_SETTINGS["single_number_control_set"][2])


if __name__ == "__main__":
    unittest.main()
