"""Fix round F-C07c (2026-12-01): the five MUST points of the verifier's review REVIEW_F-C07b_2026-12-01.md plus the
one-line SHOULD points, each with a POS- (the legitimate case passes) and a NEG- (the defeat is refused / flagged) test.
Synthetic only: these are TESTED results, never VALIDATED.

  1 gate (D1, D2)            per-cell pass rules, NOT_TESTED fails unless allow-listed, evidence path, no fixture RUN
  2 read_source (D3)         part of the count-store identity; an unlabelled source is refused with a cache
  3 bait containment (D4)    checked by every counting path that reads a bait store
  4 GC support (D5, D6)      the model's own count, per zero rule, flagged when borrowed
  5 reference binding        scan_records, panel_dosage, fish_report, estimate_depth
  S MAPQ 255                 not counted as >= 1 / >= 20
"""
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nkmer  # noqa: E402
from nkmer import core, bamio, stream, gate  # noqa: E402
from nkmer.bamio import RecText  # noqa: E402
from nkmer.readers import ReadPolicy  # noqa: E402
from nkmer.fixture_depth import write_fasta_with_fai, random_seq  # noqa: E402
from nkmer.panel import PanelReferenceError  # noqa: E402

K = 31
SHA_A = "a" * 64
SHA_B = "b" * 64
_T = {}


def tmpdir():
    if "tmp" not in _T:
        _T["tmp"] = tempfile.mkdtemp(prefix="nkmer_fc07c_", dir=os.environ.get("TMP"))
    return _T["tmp"]


def tearDownModule():
    if "tmp" in _T:
        shutil.rmtree(_T["tmp"], ignore_errors=True)


def world(n_bp=20000, seed=1):
    d = tempfile.mkdtemp(dir=tmpdir())
    rng = np.random.default_rng(seed)
    seq = random_seq(rng, n_bp).tobytes().decode()
    ref = write_fasta_with_fai(os.path.join(d, "ref.fa"), {"chrS": seq})
    return d, seq, ref, "@HD\tVN:1.6\n@SQ\tSN:chrS\tLN:%d\n" % n_bp


def reads_uniform(seq, n, L=100, seed=2, mapq=60):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        p = int(rng.integers(0, len(seq) - L))
        out.append(RecText((0, "chrS", p, mapq, (("M", L),), seq[p:p + L].encode(), b"I" * L, f"r{i}".encode())))
    return out


def words_of(seq, a, b, step=1):
    km, _p = core.kmers_of(seq[a:b].encode(), K)
    return np.unique(km)[::step]


def gate_inputs():
    rng = np.random.default_rng(21)
    ks = np.unique(core.canonical_int(rng.integers(0, 2 ** 62, 1200, dtype=np.uint64), K))[:1000]
    w = pd.DataFrame(dict(kmer_int=ks, word_class="junction", multiplicity=1, pos0=np.arange(1000) * 200, gc_count=15))
    N = rng.poisson(8, 1000).astype(float)
    A = (rng.integers(12, 19, 20000), rng.poisson(8, 20000).astype(float))
    B = (rng.integers(12, 19, 8000), rng.poisson(8, 8000).astype(float))
    return w, N, A, B


def complete_ledger(led):
    """The separate control steps of a call, all RUN with an evidence path (real-data stand-ins for the test)."""
    for c in ("C09", "C10", "C11", "C12", "C15", "C16", "C17", "C18", "C19"):
        led.run(c, f"evidence/{c}.tsv", "reported")
    led.run("C13", "evidence/C13.tsv", cells=[dict(cell="junction", recovered=0.999, change=0.002)])
    led.run("C14", "evidence/C14.tsv", cells=[dict(cell="spike_x2", value=0.95)])
    return led


# ------------------------------------------------------------------------------------------------ 1 gate
class TestGate(unittest.TestCase):
    def test_NEG_all_not_tested_fails_and_POS_allow_list_passes(self):
        led = gate.ControlLedger("F", "T")
        led.bind_reference(SHA_A, SHA_A, "v1.0.2")
        for c in gate.REQUIRED_CONTROLS:
            led.not_tested(c[0], "not done")
        with self.assertRaises(gate.ControlGateError) as e:
            gate.check_gate(led)
        self.assertIn("C01 FAIL_NOT_TESTED", str(e.exception))
        self.assertEqual(nkmer.Settings().gate_allow_not_tested, {})                  # empty by default
        allow = {c[0]: "author allow-list (test)" for c in gate.REQUIRED_CONTROLS}
        t = gate.check_gate(led, allow_not_tested=allow)                               # POS: allow-listed
        self.assertTrue((t.gate_state == "ALLOWED_NOT_TESTED").all())
        t2 = gate.check_gate(led, settings=nkmer.Settings(gate_allow_not_tested=allow))
        self.assertEqual(len(t2), len(gate.REQUIRED_CONTROLS))

    def test_NEG_run_without_evidence_path_is_refused(self):
        led = gate.ControlLedger("F", "T")
        with self.assertRaises(gate.ControlGateError):
            led.run("C09")
        with self.assertRaises(gate.ControlGateError):
            led.run("C09", "   ")

    def test_NEG_fixture_control_never_RUN_for_a_real_fish_POS_fixture_ledger(self):
        led = gate.ControlLedger("CGA315", "miR-430")
        with self.assertRaises(gate.ControlGateError):
            led.run("C14", "code\\tests\\test_fc07b_depth.py", "synthetic spikes: fixture control (TESTED)",
                    cells=[dict(cell="x2", value=0.99)])
        with self.assertRaises(gate.ControlGateError):
            led.run("C14", "evidence.tsv", cells=[dict(cell="x2", value=0.99)], evidence="fixture")
        led.not_tested("C14", "fixture only: synthetic spikes TESTED in test_fc07b_depth.py; no spiked reads in this fish's stream")
        self.assertEqual(led.rows["C14"]["status"], "NOT_TESTED")
        fx = gate.ControlLedger("POS-fixture", "T", real_fish=False)                   # a fixture world may record it
        fx.run("C14", "fixture table", cells=[dict(cell="x2", value=0.99)], evidence="fixture")
        self.assertEqual(fx.rows["C14"]["result"], "PASS")

    def test_NEG_absent_words_seen_fail_C05_POS_absent_zero_pass(self):
        w, N, A, B = gate_inputs()
        r = gate.fish_report("F", w, N, {"A": A, "B": B}, K, {"junction": (924, "hairpin")}, absent_counts=np.full(5000, 3.0),
                             n_boot=5, panel_reference_sha256=SHA_A, approved_reference_sha256=SHA_A, assembly_version="v1.0.2")
        led = complete_ledger(r["ledger"])
        self.assertEqual(led.rows["C05"]["result"], "FAIL")
        with self.assertRaises(gate.ControlGateError) as e:
            gate.check_gate(led)
        self.assertIn("C05 FAIL_RULE", str(e.exception))
        t, fails = gate.gate_table(led)
        self.assertEqual(t.call_gate.iloc[0], "FAIL")
        self.assertIn("5000/5000", t.set_index("control_id").loc["C05", "cells"])
        r = gate.fish_report("F", w, N, {"A": A, "B": B}, K, {"junction": (924, "hairpin")}, absent_counts=np.zeros(5000),
                             n_boot=5, panel_reference_sha256=SHA_A, approved_reference_sha256=SHA_A, assembly_version="v1.0.2")
        led = complete_ledger(r["ledger"])
        t = gate.check_gate(led)                                                        # POS: every rule passes
        self.assertTrue((t.gate_state.isin(["PASS", "PASS_REPORTED"])).all())
        self.assertEqual(t.set_index("control_id").loc["C03", "result"], "PASS")
        self.assertEqual((t.assembly_version == "v1.0.2").all(), True)

    def test_NEG_control_split_far_from_one_fails_C03(self):
        w, N, A, B = gate_inputs()
        grp = np.arange(A[1].size) % 10
        A_bad = (A[0], A[1] * np.where(grp == 0, 3.0, 1.0), grp)
        r = gate.fish_report("F", w, N, {"A": A_bad, "B": B}, K, {"junction": (924, "hairpin")}, absent_counts=np.zeros(5000),
                             n_boot=0, panel_reference_sha256=SHA_A, approved_reference_sha256=SHA_A, assembly_version="v1.0.2")
        self.assertEqual(r["ledger"].rows["C03"]["result"], "FAIL")
        self.assertIn("FAIL", r["ledger"].rows["C03"]["cells"])
        with self.assertRaises(gate.ControlGateError):
            gate.check_gate(complete_ledger(r["ledger"]))

    def test_rule_controls_need_cells_and_parity_rule(self):
        led = gate.ControlLedger("F", "T")
        with self.assertRaises(gate.ControlGateError):
            led.run("C13", "parity.tsv")                                                # no cells
        led.run("C13", "parity.tsv", cells=[dict(cell="a", recovered=0.995, change=0.004), dict(cell="b", recovered=0.97, change=0.0)])
        self.assertEqual(led.rows["C13"]["result"], "FAIL")
        led.run("C13", "parity.tsv", cells=[dict(cell="a", recovered=0.995, change=-0.009)])
        self.assertEqual(led.rows["C13"]["result"], "PASS")

    def test_NEG_unbound_call_fails_the_gate(self):
        w, N, A, B = gate_inputs()
        r = gate.fish_report("F", w, N, {"A": A, "B": B}, K, {"junction": (924, "hairpin")}, absent_counts=np.zeros(5000), n_boot=0)
        self.assertTrue((r["estimates"].assembly_version == "NOT_BOUND").all())
        self.assertTrue(r["estimates"].qc_flags.str.contains("REFERENCE_NOT_BOUND").all())
        with self.assertRaises(gate.ControlGateError) as e:
            gate.check_gate(complete_ledger(r["ledger"]))
        self.assertIn("REFERENCE_NOT_BOUND", str(e.exception))


# ------------------------------------------------------------------------------------------------ 2 read_source
class TestReadSourceIdentity(unittest.TestCase):
    def setUp(self):
        self.d, self.seq, self.ref, self.header = world()
        recs = reads_uniform(self.seq, 3000)
        self.lines_all = [bamio.format_sam_line(r, 8) for r in recs]
        self.regs = [("chrS", 0, 5000)]
        self.lines_reg = [bamio.format_sam_line(r, 8) for r in nkmer.select_records(recs, self.regs, True)]
        self.words = words_of(self.seq, 9000, 12000, 7)
        self.fake = os.path.join(self.d, "F.cram")
        with open(self.fake, "wb") as fh:
            fh.write(b"fake")

    def mk(self, mode, lines, sid, **kw):
        return nkmer.CramSource(self.fake, reference=self.ref, sample="F", mode=mode, source_id=sid,
                                stream_factory=lambda: iter(lines), header_factory=lambda: self.header, **kw)

    def test_NEG_region_store_never_answers_full_decode_POS_same_mode_reuses(self):
        cache = os.path.join(self.d, "cache")
        nkmer.count_reads(self.words, K, self.mk("regions", self.lines_reg, "F|explicit", regions=self.regs, include_unmapped=True),
                          cache_dir=cache, panel_version="p")
        c_full, rep = nkmer.count_reads(self.words, K, self.mk("full", self.lines_all, "F|explicit"), cache_dir=cache, panel_version="p")
        truth, _ = nkmer.count_reads(self.words, K, self.mk("full", self.lines_all, "F|other"), panel_version="p")
        self.assertEqual(rep.n_from_cache, 0)                                           # recounted, not answered
        self.assertTrue((c_full == truth).all())
        self.assertGreater(int(truth.sum()), 0)
        _c, rep2 = nkmer.count_reads(self.words, K, self.mk("full", self.lines_all, "F|explicit"), cache_dir=cache, panel_version="p")
        self.assertEqual(rep2.n_from_cache, self.words.size)                             # POS: same mode answered by its store
        res = nkmer.scan_records(self.mk("regions", self.lines_reg, "F|explicit", regions=self.regs, include_unmapped=True), K,
                                 self.words, [ReadPolicy(0, 0x900, True)], cache_dir=cache, panel_version="p")
        self.assertEqual(res["reports"][ReadPolicy(0, 0x900, True)].n_from_cache, self.words.size)   # its own region store

    def test_full_identity_is_the_historical_one(self):
        self.assertEqual(stream.store_ident("S", "q0", "full"), "S||policy:q0")
        self.assertNotEqual(stream.store_ident("S", "q0", "regions"), stream.store_ident("S", "q0", "full"))
        self.assertNotEqual(stream.store_ident("S", "q0", "regions"), stream.store_ident("S", "q0", "regions+unmapped"))

    def test_NEG_unlabelled_source_refused_with_cache_POS_labelled_not_declared_without(self):
        recs = list(bamio.read_sam_text(iter(self.lines_reg)))
        with self.assertRaises(ValueError):
            nkmer.scan_records(recs, K, self.words, [ReadPolicy()], cache_dir=os.path.join(self.d, "c2"), source_id="x")
        with self.assertRaises(ValueError):
            nkmer.count_reads(self.words, K, lambda: (r[5] for r in recs), cache_dir=os.path.join(self.d, "c2"), source_id="x")
        res = nkmer.scan_records(recs, K, self.words, [ReadPolicy()])
        self.assertEqual(res["read_source"], "not declared")
        res = nkmer.scan_records(recs, K, self.words, [ReadPolicy()], read_source="regions")
        self.assertEqual(res["read_source"], "regions")
        _c, rep = nkmer.count_reads(self.words, K, lambda: (r[5] for r in recs), cache_dir=os.path.join(self.d, "c3"),
                                    source_id="x", read_source="regions")
        self.assertIn("read_source:regions", rep.line())
        with self.assertRaises(ValueError):
            nkmer.scan_records(recs, K, self.words, [ReadPolicy()], read_source="everything")


# ------------------------------------------------------------------------------------------------ 3 bait containment
class TestBaitContainment(unittest.TestCase):
    def test_NEG_outside_words_refused_POS_inside_words_equal_direct(self):
        d, seq, ref, header = world(30000, seed=3)
        recs = reads_uniform(seq, 4000, seed=5)
        inside = words_of(seq, 5000, 5400, 3)
        outside = words_of(seq, 12000, 14000, 5)
        bait = nkmer.BaitSet({"t": inside}, K)
        path = os.path.join(d, "bait.sam.gz")
        nkmer.bait_extract(stream.ListSource(recs, "F|bait", "full", 0), bait, path)
        ss = nkmer.StoreSource(path)
        pol = ReadPolicy()
        with self.assertRaises(nkmer.BaitContainmentError):
            nkmer.scan_records(ss, K, outside, [pol])
        with self.assertRaises(nkmer.BaitContainmentError):
            nkmer.scan_records(ss, K, np.r_[inside, outside[:3]], [pol], bait=bait)        # 3 outside words, BaitSet given
        with self.assertRaises(nkmer.BaitContainmentError):
            nkmer.count_reads(outside, K, lambda: (r[5] for r in ss.records()), cache_dir=os.path.join(d, "c"),
                              source_id=ss.source_id, read_source="full")
        a = nkmer.scan_records(ss, K, inside, [pol])["counts"][pol]                     # POS: the bait set itself
        b = nkmer.scan_records(stream.ListSource(recs, "direct", "full"), K, inside, [pol])["counts"][pol]
        self.assertTrue((a == b).all())
        sub = inside[::2]                                                               # POS: a subset, with its BaitSet
        a2 = nkmer.scan_records(nkmer.StoreSource(path, bait=bait), K, sub, [pol])["counts"][pol]
        b2 = nkmer.scan_records(stream.ListSource(recs, "direct", "full"), K, sub, [pol])["counts"][pol]
        self.assertTrue((a2 == b2).all())


# ------------------------------------------------------------------------------------------------ 4 GC support per zero rule
class TestGCSupportPerZeroRule(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.rng = rng
        ks = np.unique(core.canonical_int(rng.integers(0, 2 ** 62, 700, dtype=np.uint64), K))[:500]
        self.w = pd.DataFrame(dict(kmer_int=ks, word_class="t", multiplicity=1, gc_count=15))
        self.N = rng.poisson(10, 500).astype(float)

    def row(self, g, v):
        e, _d, sup = nkmer.panel_dosage(self.w, self.N, {"c": (g, v)}, K)
        return e[e.estimator == "ratio_of_sums"].iloc[0], sup.iloc[0]

    def test_NEG_zeros_excluded_borrowing_is_flagged(self):
        v15 = self.rng.poisson(10, 300).astype(float)
        v15[:150] = 0
        g = np.r_[np.full(300, 15), np.full(5000, 16)]
        v = np.r_[v15, self.rng.poisson(20, 5000).astype(float)]
        r, s = self.row(g, v)
        self.assertIn("ZEROS_EXCLUDED_NEAREST_CLASS", r.qc_flags)
        self.assertIn("ZEROS_EXCLUDED_CLASS_BELOW_MIN_CONTROLS", r.qc_flags)
        self.assertIn("GC_NEAREST_CLASS", r.qc_flags_zeros_excluded)
        self.assertEqual(r.qc_flags_zeros_kept, "")                                     # 298 after the trim: supported
        self.assertTrue(bool(s.supported_zeros_kept))
        self.assertFalse(bool(s.supported_zeros_excluded))
        self.assertEqual(int(s.n_controls_zeros_excluded), 149)                          # 150 present, top 0.5 % trimmed
        self.assertEqual(r.share_unsupported_zeros_excluded, 1.0)

    def test_NEG_exactly_200_controls_is_not_supported_after_the_trim(self):
        g = np.r_[np.full(200, 15), np.full(5000, 16)]
        v = np.r_[self.rng.poisson(10, 200), self.rng.poisson(20, 5000)].astype(float)
        r, s = self.row(g, v)
        self.assertFalse(bool(s.supported))
        self.assertEqual(int(s.n_controls), 199)
        self.assertIn("GC_NEAREST_CLASS", r.qc_flags)
        self.assertIn("GC_CLASS_BELOW_MIN_CONTROLS", r.qc_flags)

    def test_NEG_censored_controls_are_no_support(self):
        g = np.r_[np.full(400, 15), np.full(5000, 16)]
        v = np.r_[np.full(400, np.nan), self.rng.poisson(20, 5000)].astype(float)
        r, s = self.row(g, v)
        self.assertFalse(bool(s.supported))
        self.assertEqual(int(s.n_controls), 0)

    def test_POS_supported_class_has_no_gc_flag(self):
        g = np.full(5000, 15)
        v = self.rng.poisson(10, 5000).astype(float)
        r, s = self.row(g, v)
        self.assertTrue(bool(s.supported_zeros_kept) and bool(s.supported_zeros_excluded))
        self.assertNotIn("GC_", r.qc_flags)
        self.assertNotIn("NEAREST", r.qc_flags)
        self.assertLess(abs(r.estimate - 1.0), 0.05)

    def test_smooth_model_flags_borrowed_classes(self):
        g = np.r_[np.full(1000, 13), np.full(50, 15), np.full(1000, 17), np.full(1000, 19)]
        v = self.rng.poisson(10, g.size).astype(float)
        e, _d, sup = nkmer.panel_dosage(self.w, self.N, {"c": (g, v)}, K, gc_model="class_smooth")
        r = e[e.estimator == "ratio_of_sums"].iloc[0]
        self.assertIn("GC_SMOOTH_BORROWED", r.qc_flags)
        self.assertFalse(bool(sup.iloc[0].supported))


# ------------------------------------------------------------------------------------------------ 5 reference binding
class TestReferenceBinding(unittest.TestCase):
    def test_NEG_mismatch_refused_everywhere_POS_bound_rows(self):
        w, N, A, B = gate_inputs()
        with self.assertRaises(PanelReferenceError):
            nkmer.panel_dosage(w, N, {"A": A}, K, panel_reference_sha256=SHA_A, approved_reference_sha256=SHA_B, assembly_version="v")
        with self.assertRaises(PanelReferenceError):
            gate.fish_report("F", w, N, {"A": A, "B": B}, K, panel_reference_sha256=SHA_A, approved_reference_sha256=SHA_B,
                             assembly_version="v1.0.2")
        with self.assertRaises(PanelReferenceError):
            nkmer.scan_records(stream.ListSource([], "x", "full"), K, w.kmer_int.to_numpy(), [ReadPolicy()],
                               panel_reference_sha256=SHA_A, approved_reference_sha256=SHA_B)
        e = nkmer.panel_dosage(w, N, {"A": A}, K, panel_reference_sha256=SHA_A, approved_reference_sha256=SHA_A,
                               assembly_version="fClaHyb v1.0.2")[0]
        self.assertTrue((e.assembly_version == "fClaHyb v1.0.2").all())
        self.assertFalse(e.qc_flags.str.contains("REFERENCE_NOT_BOUND").any())
        e = nkmer.panel_dosage(w, N, {"A": A}, K)[0]
        self.assertTrue((e.assembly_version == "NOT_BOUND").all())
        self.assertTrue(e.qc_flags.str.contains("REFERENCE_NOT_BOUND").all())
        res = nkmer.scan_records(stream.ListSource([], "x", "full"), K, w.kmer_int.to_numpy(), [ReadPolicy()],
                                 panel_reference_sha256=SHA_A, approved_reference_sha256=SHA_A)
        self.assertEqual(res["reference_binding"], "bound")

    def test_depth_binding_and_MAPQ255(self):
        d = tempfile.mkdtemp(dir=tmpdir())
        rng = np.random.default_rng(9)
        seq = random_seq(rng, 40000).tobytes().decode()
        ref = write_fasta_with_fai(os.path.join(d, "dref.fa"), {"chrD": seq})
        S = nkmer.Settings(depth_min_controls_per_class=5)
        ctrl = [("chrD", s, s + 200, f"c{s}") for s in range(10000, 34000, 400)]
        iv = nkmer.DepthIntervals([("T", "chrD", 2000, 4000, 1, "copy")], ctrl, ref, settings=S, cache_dir=d)
        recs = []
        for _i in range(4000):
            p = int(rng.integers(0, 39900))
            recs.append(RecText((0, "chrD", p, 60, (("M", 100),), seq[p:p + 100].encode(), b"I" * 100, b"r")))
        acc = nkmer.DepthAccumulator(iv, source_id="d", read_source="regions")
        nkmer.scan_records(stream.ListSource(recs, "d", "regions", 0x900), observers=[acc])
        with self.assertRaises(PanelReferenceError):
            nkmer.estimate_depth(acc, "F", n_boot=0, approved_reference_sha256=SHA_B, assembly_version="v")
        est, _w, _d = nkmer.estimate_depth(acc, "F", n_boot=0, approved_reference_sha256=iv.reference_sha256, assembly_version="v1.0.2")
        self.assertTrue((est.assembly_version == "v1.0.2").all())
        self.assertFalse(est.qc_flags.str.contains("REFERENCE_NOT_BOUND").any())
        est, _w, _d = nkmer.estimate_depth(acc, "F", n_boot=0)
        self.assertTrue(est.qc_flags.str.contains("REFERENCE_NOT_BOUND").all())
        for m in ("class_median", "class_smooth"):                                       # SHOULD 6 (D7): settings reach every class model
            e, _w, _d = nkmer.estimate_depth(acc, "F", gc_model=m, n_boot=0)
            self.assertTrue(np.isfinite(e[e.mapq_policy == "MAPQ0_included"].estimate.iloc[0]), m)
            self.assertIn("min 5 per class", e.control_centre.iloc[0])
        # MAPQ 255 = not available: only the MAPQ0_included column (NEG-: never >= 1 or >= 20)
        recs255 = [RecText((0, "chrD", r[2], 255) + tuple(r)[4:]) for r in recs]
        acc2 = nkmer.DepthAccumulator(iv, source_id="d255", read_source="regions")
        nkmer.scan_records(stream.ListSource(recs255, "d255", "regions", 0x900), observers=[acc2])
        e2 = nkmer.estimate_depth(acc2, "F", n_boot=0)[0].set_index("mapq_policy")
        self.assertTrue(np.isfinite(e2.loc["MAPQ0_included", "estimate"]))
        self.assertTrue(np.isnan(e2.loc["MAPQ20_or_more", "estimate"]))
        self.assertEqual(int(acc2.n_placed[-1]), 0)
        acc3 = nkmer.DepthAccumulator(nkmer.DepthIntervals([("T", "chrD", 2000, 4000, 1, "copy")], ctrl, ref, cache_dir=d,
                                                           settings=nkmer.Settings(depth_min_controls_per_class=5,
                                                                                   depth_mapq255_counts_as_high=True)),
                                      source_id="d255b", read_source="regions")
        nkmer.scan_records(stream.ListSource(recs255, "d255b", "regions", 0x900), observers=[acc3])
        self.assertEqual(int(acc3.n_placed[-1]), len(recs))                              # POS: stated setting counts it


if __name__ == "__main__":
    unittest.main()
