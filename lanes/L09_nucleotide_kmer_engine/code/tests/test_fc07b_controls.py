"""Round F-C07b (split from test_fc07b_depth.py to keep every test file under five minutes on a loaded machine):
spanning reads, GC models, control sets side by side, the BUSCO control-set builder. Synthetic data only.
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
from nkmer import core, stream, normalise  # noqa: E402
from nkmer.bamio import RecText  # noqa: E402
from nkmer.fixture_depth import ArrayWorld, write_fasta_with_fai, random_seq  # noqa: E402
from nkmer.readers import ReadPolicy  # noqa: E402

K = 31
TOL = 0.15
_S = {}


def tmpdir():
    if "tmp" not in _S:
        _S["tmp"] = tempfile.mkdtemp(prefix="nkmer_fc07b_controls_", dir=os.environ.get("TMP"))
    return _S["tmp"]


def tearDownModule():
    if "tmp" in _S:
        shutil.rmtree(_S["tmp"], ignore_errors=True)


class TestSpanningReads(unittest.TestCase):
    def rec(self, pos, cigar, mapq=60, flag=0, ref="c"):
        L = sum(n for op, n in cigar if op in "MIS=X")
        return RecText((flag, ref, pos, mapq, tuple(cigar), b"A" * L, b"I" * L, b"r"))

    def test_spans_anchors_clips_and_filters(self):
        iv = [("c", 100, 200, "unit"), ("c", 300, 300, "junction")]
        recs = [self.rec(50, [("M", 200)]),                       # spans unit with 50-bp anchors
                self.rec(95, [("M", 110)]),                       # spans unit with 5-bp anchors only
                self.rec(150, [("M", 100)]),                      # ends inside the unit (starts inside)
                self.rec(60, [("M", 60), ("S", 40)]),             # clip point at 120, inside the unit
                self.rec(50, [("M", 40), ("D", 120), ("M", 60)]),  # a deletion over the unit: not spanning
                self.rec(50, [("M", 200)], mapq=0),               # low MAPQ
                self.rec(50, [("M", 200)], flag=0x100),           # secondary: dropped
                self.rec(250, [("M", 100)]),                      # spans the junction with 50-bp anchors
                self.rec(290, [("M", 100)]),                      # spans the junction with a 10-bp left anchor
                self.rec(200, [("M", 100), ("S", 30)]),           # ends at the junction with a clip
                self.rec(50, [("M", 200)], ref="other")]
        a = nkmer.spanning_reads(recs, iv, min_anchor=20, min_mapq=1).set_index("label")
        self.assertEqual(a.loc["unit", ["n_spanning", "n_clipped_inside", "n_ending_inside", "n_low_mapq"]].tolist(), [1, 1, 3, 1])
        self.assertEqual(a.loc["junction", ["n_spanning", "n_clipped_inside", "n_ending_inside"]].tolist(), [1, 1, 1])
        b = nkmer.spanning_reads(recs, iv, min_anchor=0, min_mapq=0).set_index("label")
        self.assertEqual(int(b.loc["unit", "n_spanning"]), 3)
        self.assertEqual(int(b.loc["junction", "n_spanning"]), 2)
        c = nkmer.spanning_reads([self.rec(50, [("S", 30), ("M", 200)])], iv, min_anchor=0, max_clip=10).set_index("label")
        self.assertEqual(int(c.loc["unit", "n_spanning"]), 0)


class TestGCModelsAndControlSets(unittest.TestCase):
    def test_class_trimmed_mean_is_the_w25_rule(self):
        rng = np.random.default_rng(4)
        gc = rng.integers(5, 22, 60000)
        v = rng.poisson(6 + 0.3 * (gc - 12)).astype(float)
        v[rng.random(v.size) < 0.1] = 0
        v[rng.random(v.size) < 0.002] = 500                      # a few repeated words among the controls
        gc[:150] = 30                                            # a class with fewer than 200 controls
        m = normalise.ClassTrimmedMean().fit(gc, v)
        dg = {}
        for g in np.unique(gc):                                  # the W25 lines, written again here
            s = np.sort(v[gc == g])
            s = s[:max(1, int(len(s) * 0.995))]
            if len(s) >= 200:
                dg[int(g)] = s.mean()
        gs = np.array(sorted(dg))
        q = np.array([3, 5, 12, 21, 30, 31])
        want = np.array([dg[gs[np.argmin(np.abs(gs - g))]] for g in q])
        D, n, basis = m.depth(q)
        self.assertTrue(np.allclose(D, want, rtol=0, atol=1e-12))
        self.assertEqual(basis.tolist(), ["nearest_class:5", "exact_class", "exact_class", "exact_class", "nearest_class:21", "nearest_class:21"])
        d_all = np.sort(v)
        self.assertAlmostEqual(m.global_depth, d_all[:int(len(d_all) * 0.995)].mean(), places=12)
        # NEG-: with on_sparse='flag' an unsupported class gets NO depth (no silent borrowing)
        Df, _n, bf = normalise.ClassTrimmedMean(on_sparse="flag").fit(gc, v).depth(q)
        self.assertTrue(np.isnan(Df[[0, 4, 5]]).all())
        self.assertEqual(bf[4], "class_without_enough_controls")
        self.assertTrue(np.allclose(Df[1:4], want[1:4]))
        # the other models are swappable through one interface
        for name in nkmer.GC_MODELS:
            Dm, _nm, bm = nkmer.make_gc_model(name).fit(gc, v).depth(q)
            self.assertEqual(Dm.shape, (6,), name)
        self.assertTrue((nkmer.make_gc_model("global_trimmed_mean").fit(gc, v).depth(q)[2] == "global_not_gc_matched").all())
        with self.assertRaises(KeyError):
            nkmer.make_gc_model("no_such_model")

    def test_two_control_sets_side_by_side_with_agreement_and_flagged_gc_classes(self):
        """Set A = controls over every GC region; set B = controls from GC-rich regions only (the BUSCO-exon case).
        The AT-rich target has GC classes without enough B controls: flagged, counted, and with on_sparse='flag' left
        unnormalised instead of borrowing a neighbouring class."""
        rows = []
        for fish, seed in (("f1", 1), ("f2", 2), ("f3", 3)):
            w = ArrayWorld(tmpdir(), seed=77, r_reference=4, unit_gc=0.36, controls_per_block=12)
            recs = w.sample(4, depth=20.0, seed=seed)
            tw, mult, pos = w.unit_words(K)
            cwA = w.control_words(K, every=2)
            gcA = core.gc_count(cwA, K)
            rich = gcA >= 15
            cs = {"A_genome_words": nkmer.controlset_from_words("A_genome_words", cwA, K, definition="all control windows"),
                  "B_gc_rich_only": nkmer.controlset_from_words("B_gc_rich_only", cwA[rich], K, definition="GC-rich windows only")}
            pol = ReadPolicy()
            bait = np.concatenate([tw, cwA])
            c = nkmer.scan_records(stream.ListSource(recs, fish), K, bait, [pol])["counts"][pol]
            look = dict(zip(bait.tolist(), c.tolist()))
            sets = {n: (s.gc, np.array([look[x] for x in s.kmers.tolist()], float)) for n, s in cs.items()}
            words = pd.DataFrame(dict(kmer_int=tw, word_class="unit", multiplicity=mult, pos0=pos))
            est, diag, sup = nkmer.panel_dosage(words, c[:tw.size], sets, K, units={"unit": (4.0, "unit")}, sample=fish, n_boot=20)
            rows.append(est)
            if fish == "f1":
                s = sup.set_index(["control_set", "gc_class"])
                self.assertFalse(sup[sup.control_set == "B_gc_rich_only"].supported.all())
                self.assertEqual(int(s.loc[("B_gc_rich_only", 10), "n_controls"]), 0)
                e = est[est.estimator == "ratio_of_sums"].set_index("control_set")
                self.assertLess(float(e.loc["A_genome_words", "share_target_weight_in_unsupported_gc_classes"]), 0.03)
                self.assertGreater(float(e.loc["B_gc_rich_only", "share_target_weight_in_unsupported_gc_classes"]), 0.5)
                self.assertIn("GC_CLASS_BELOW_MIN_CONTROLS", e.loc["B_gc_rich_only", "qc_flags"])
                self.assertIn("GC_NEAREST_CLASS", e.loc["B_gc_rich_only", "qc_flags"])
                self.assertLess(abs(float(e.loc["A_genome_words", "estimate"]) - 4) / 4, 0.25)   # word-GC classes under-correct (stated limit)
                self.assertTrue(np.isfinite(e.loc["A_genome_words", "boot_sd"]))
                strict, _d, _s = nkmer.panel_dosage(words, c[:tw.size], sets, K, units={"unit": (4.0, "unit")}, sample=fish,
                                                    gc_model_kw=dict(on_sparse="flag"))
                sb = strict[strict.estimator == "ratio_of_sums"].set_index("control_set")
                self.assertGreater(int(sb.loc["B_gc_rich_only", "n_words_unnormalised"]), 0.5 * tw.size)
                self.assertLess(int(sb.loc["A_genome_words", "n_words_unnormalised"]), 0.03 * tw.size)
                self.assertEqual(set(diag.control_set), set(cs))
                self.assertEqual(cs["A_genome_words"].manifest()["gc_class_counts"][15], int((gcA == 15).sum()))
        allrows = pd.concat(rows, ignore_index=True)
        side = nkmer.compare_control_sets(allrows)
        self.assertEqual(len(side), 3 * 3)                                           # 3 fish x 3 estimators, one target
        for col in ("estimate@A_genome_words", "estimate@B_gc_rich_only", "ratio:A_genome_words/B_gc_rich_only",
                    "difference:A_genome_words-B_gc_rich_only"):
            self.assertIn(col, side.columns)
        agr = nkmer.agreement_summary(side)
        self.assertEqual(set(agr.n_fish), {3})
        self.assertIn("q1", agr.columns)
        r = side[side.estimator == "ratio_of_sums"]["ratio:A_genome_words/B_gc_rich_only"]
        self.assertTrue(((r - 1).abs() > 0.03).all(), "the two control sets must disagree here (AT-rich target, GC-rich controls)")

    def test_control_set_is_named_versioned_and_round_trips(self):
        w = ArrayWorld(tmpdir(), seed=5, r_reference=1, n_blocks=6, controls_per_block=3)
        cs = nkmer.ControlSet("Genome_Unique", K, w.control_words(K), w.controls, definition="d", source="s",
                              reference_sha256=core.sha256_file(w.reference), screen="unique on hapA")
        p = cs.write(os.path.join(tmpdir(), "cs"))
        self.assertNotEqual(os.path.basename(p), os.path.basename(p).lower().replace("~", ""))
        back = nkmer.ControlSet.read(p)
        self.assertEqual((back.name, back.version, back.kmers.size, len(back.intervals), back.screen), (cs.name, cs.version, cs.kmers.size, len(cs.intervals), cs.screen))
        other = nkmer.ControlSet("Genome_Unique", K, w.control_words(K)[:-1], w.controls)
        self.assertNotEqual(other.version, cs.version)
        # case-only names never share a file
        self.assertNotEqual(core.safe_name("EDTA_unknown").lower(), core.safe_name("EDTA_Unknown").lower())
        self.assertEqual(core.safe_name("plain_name-1.x"), "plain_name-1.x")
        with self.assertRaises(ValueError):
            core.check_case_clash(["mask_EDTA_unknown", "mask_EDTA_Unknown"])

    def test_busco_control_set_builder_on_a_fixture(self):
        rng = np.random.default_rng(8)
        s = lambda n: random_seq(rng, n).tobytes().decode()  # noqa: E731
        g1, g2, g3, g4, g5 = (s(600) for _ in range(5))
        dup = g2[100:220]
        g2b = "".join("ACGT"[("ACGT".index(ch) + 1) % 4] if i % 25 == 0 else ch for i, ch in enumerate(g2))   # diverged on hapB
        A = s(500) + g1 + s(300) + g2 + s(300) + g3 + s(200) + g3 + s(200) + g5 + s(300) + dup + s(400)
        B = s(400) + g1 + s(300) + g2b + s(300) + g3 + s(300) + g4 + s(500)
        ref = write_fasta_with_fai(os.path.join(tmpdir(), "busco_ref.fa"), {"hapA_1": A, "hapB_1": B})

        def at(seq, g, nth=0):
            i = -1
            for _ in range(nth + 1):
                i = seq.index(g, i + 1)
            return i + 1, i + len(g)
        head = "# BUSCO version is: 5.x\n# Busco id\tStatus\tSequence\tGene Start\tGene End\tStrand\tScore\tLength\n"
        ta = os.path.join(tmpdir(), "full_table_A.tsv")
        tb = os.path.join(tmpdir(), "full_table_B.tsv")
        with open(ta, "w") as fh:
            fh.write(head + "b1\tComplete\thapA_1\t%d\t%d\t+\t900\t200\n" % at(A, g1) + "b2\tComplete\thapA_1:1-9999\t%d\t%d\t-\t800\t200\n" % at(A, g2)
                     + "b3\tDuplicated\thapA_1\t%d\t%d\t+\t700\t200\n" % at(A, g3) + "b3\tDuplicated\thapA_1\t%d\t%d\t+\t700\t200\n" % at(A, g3, 1)
                     + "b4\tMissing\n" + "b5\tComplete\thapA_1\t%d\t%d\t+\t600\t200\n" % at(A, g5) + "b6\tFragmented\thapA_1\t10\t90\t+\t100\t30\n")
        with open(tb, "w") as fh:
            fh.write(head + "b1\tComplete\thapB_1\t%d\t%d\t+\t900\t200\n" % at(B, g1) + "b2\tComplete\thapB_1\t%d\t%d\t+\t800\t200\n" % at(B, g2b)
                     + "b3\tComplete\thapB_1\t%d\t%d\t+\t700\t200\n" % at(B, g3) + "b4\tComplete\thapB_1\t%d\t%d\t+\t700\t200\n" % at(B, g4)
                     + "b5\tMissing\n" + "b6\tComplete\thapB_1\t20\t90\t+\t100\t30\n")
        cs, genes = nkmer.build_busco_controlset({"hapA": ta, "hapB": tb}, ref, {"hapA": "hapA_", "hapB": "hapB_"}, k=K,
                                                 cache_dir=os.path.join(tmpdir(), "busco_cache"))
        self.assertEqual(sorted(set(genes.busco_id)), ["b1", "b2"])                   # complete and single copy in BOTH tables
        self.assertEqual(cs.meta["n_genes"], 2)
        self.assertEqual(len(cs.intervals), 4)
        got = set(core.decode_kmers(cs.kmers, K).tolist())
        canon = lambda x: {min(x[i:i + K], core.revcomp(x[i:i + K])) for i in range(len(x) - K + 1)}  # noqa: E731
        self.assertEqual(got, (canon(g1) | canon(g2)) - canon(dup))                   # words of the repeated stretch fail the screen
        self.assertEqual(cs.meta["n_words_unique_in_all_haplotypes"], len(canon(g1)))  # g2 diverged on hapB
        self.assertIn("gene intervals", cs.definition)
        self.assertIn("exactly one occurrence in haplotype hapA", cs.screen)
        self.assertEqual(sum(cs.gc_class_counts().values()), cs.kmers.size)
        self.assertEqual(cs.reference_sha256, core.sha256_file(ref))
        # exon table: words only from the exons
        ex = {"hapA": [("hapA_1", at(A, g1)[0] - 1, at(A, g1)[0] - 1 + 200, "b1")]}
        cs2, _g = nkmer.build_busco_controlset({"hapA": ta, "hapB": tb}, ref, {"hapA": "hapA_", "hapB": "hapB_"}, k=K, exons=ex,
                                               cache_dir=os.path.join(tmpdir(), "busco_cache"))
        self.assertEqual(set(core.decode_kmers(cs2.kmers, K).tolist()), canon(g1[:200]))
        self.assertIn("exon intervals", cs2.definition)
        self.assertNotEqual(cs.version, cs2.version)
        # as depth controls: the gene intervals of the reads' haplotype
        iv = nkmer.DepthIntervals([("T", "hapA_1", 0, 400, 1, "unit")], [x for x in cs.intervals if x[0] == "hapA_1"], ref)
        self.assertEqual(set(iv.windows[iv.windows.set == "control"].owner), {"b1|hapA", "b2|hapA"})


if __name__ == "__main__":
    unittest.main()
