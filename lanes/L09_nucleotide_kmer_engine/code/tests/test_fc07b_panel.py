"""Round F-C07b, work items D (specificity states), E (group-level hold-out), F (exclusions, orientation) and
G (panels bound to the reference, rebuild on a masked assembly version). Synthetic sequences only.
"""
import os
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nkmer  # noqa: E402
from nkmer import core, validation  # noqa: E402
from nkmer.fixture_depth import write_fasta_with_fai, random_seq  # noqa: E402
from nkmer.settings import Settings  # noqa: E402
from nkmer.targets import Target, TargetSet  # noqa: E402

K = 31
_T = {}


def tmpdir():
    if "tmp" not in _T:
        _T["tmp"] = tempfile.mkdtemp(prefix="nkmer_fc07b_panel_", dir=os.environ.get("TMP"))
    return _T["tmp"]


def tearDownModule():
    if "tmp" in _T:
        shutil.rmtree(_T["tmp"], ignore_errors=True)


def nb(*avoid):
    """A base that differs from the given ones (guards a planted piece against a chance one-base extension)."""
    return next(ch for ch in "ACGT" if ch not in avoid)


def piece(full, a, b):
    """full[a:b] with one guard base on each side that differs from the true neighbour in `full`."""
    return (nb(full[a - 1]) if a > 0 else "") + full[a:b] + (nb(full[b]) if b < len(full) else "")


def canon(x, k=K):
    return {min(x[i:i + k], core.revcomp(x[i:i + k])) for i in range(len(x) - k + 1)}


class Builder:
    """A contig built piece by piece, remembering where each labelled piece lies."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.parts, self.n, self.at = [], 0, {}

    def rnd(self, n):
        return random_seq(self.rng, n).tobytes().decode()

    def add(self, seq, label=None):
        if label:
            self.at[label] = (self.n, self.n + len(seq))
        self.parts.append(seq)
        self.n += len(seq)
        return self

    def gap(self, n=400):
        return self.add(self.rnd(n))

    def seq(self):
        return "".join(self.parts)


def tgt(b, label, ttype, tclass, contig="c1", family="", context_of="", seq=None, **kw):
    s, e = b.at[label]
    return Target(label, ttype, tclass, seq if seq is not None else b.seq()[s:e], contig, s, e,
                  levels=((("family", family),) if family else ()), context_of=context_of, **kw)


class TestCompetitorState(unittest.TestCase):
    """5S request R1: on-target / competitor / off-target are three states."""

    @classmethod
    def setUpClass(cls):
        b = Builder(31)
        X, Y = b.rnd(300), b.rnd(300)
        cls.X, cls.Y = X, Y
        b.gap().add(X, "X1").gap().add(X, "X2").gap()
        b.add(b.rnd(100) + X + b.rnd(100) + piece(Y, 50, 110) + b.rnd(100), "ctxX")           # an unannotated X unit; a Y piece inside X territory
        b.gap().add(Y, "Y1").gap()
        b.add(b.rnd(80) + piece(X, 100, 160) + b.rnd(80), "ctxY")                             # an X piece inside Y territory
        b.gap().add(piece(X, 200, 250), "te_locus").gap().add(piece(X, 260, 300), "plain_locus").gap()
        b.add(Y[:120] + nb(Y[120], X[19]) + X[20:70] + nb(X[70], Y[169]) + Y[170:], "Y2").gap()                               # a Y copy that carries an X piece
        for i in range(6):
            b.add(b.rnd(200), f"ctrl{i}").gap(100)
        cls.b = b
        cls.ref = write_fasta_with_fai(os.path.join(tmpdir(), "competitor.fa"), {"c1": b.seq()})
        cls.bed = os.path.join(tmpdir(), "TE.bed")
        with open(cls.bed, "w") as fh:
            fh.write("c1\t%d\t%d\tte\n" % b.at["te_locus"])

    def targets(self, labelled=True):
        b = self.b
        T = [tgt(b, "X1", "repeat_unit", "X", family="FX"), tgt(b, "X2", "repeat_unit", "X", family="FX"),
             tgt(b, "Y1", "repeat_unit", "Y", family="FY"), tgt(b, "Y2", "repeat_unit", "Y", family="FY"),
             tgt(b, "ctxX", "context", "", context_of="X" if labelled else ""),
             tgt(b, "ctxY", "context", "", context_of="FY" if labelled else "")]
        T += [tgt(b, f"ctrl{i}", "control", nkmer.CONTROL_CLASS) for i in range(6)]
        return TargetSet(T, level_order=("family", "copy"))

    def discover(self, labelled=True, **kw):
        return nkmer.discover(self.targets(labelled), k=K, reference=self.ref, cache_dir=os.path.join(tmpdir(), "comp_cache"),
                              offtarget_categories={"TE": self.bed}, near_match=False, **kw)

    def test_POS_three_states_and_reasons(self):
        m = self.discover().markers.set_index("kmer")
        X = self.X
        comp, off_te, off_plain, in_y2 = canon(X[100:160]), canon(X[200:250]), canon(X[260:300]), canon(X[20:70])
        for w in comp:                                           # an X word inside Y territory
            r = m.loc[w]
            self.assertEqual((r.status, int(r.off_target), int(r.competitor_occ), r.competitor_labels), ("REJECT", 0, 1, "FY"), w)
            self.assertEqual(r.reason, "competitor:FY;")
        for w in off_te:
            r = m.loc[w]
            self.assertEqual((r.status, int(r.off_target), int(r.competitor_occ), r.reason), ("REJECT", 1, 0, "off_target;"))
            self.assertEqual((int(r["off_target_in:TE"]), int(r.off_target_uncategorised)), (1, 0))
        for w in off_plain:
            r = m.loc[w]
            self.assertEqual((int(r.off_target), int(r["off_target_in:TE"]), int(r.off_target_uncategorised)), (1, 0, 1))
        for w in in_y2:                                          # carried by copies of two families: shared, never allocated
            r = m.loc[w]
            self.assertEqual((r.status, int(r["competitor_occ@family"]), int(r.competitor_occ)), ("SHARED", 1, 0))
        rest = canon(X) - comp - off_te - off_plain - in_y2
        for w in rest:                                           # the unannotated X unit in X territory is on-target
            r = m.loc[w]
            self.assertEqual((r.status, int(r.off_target), int(r.competitor_occ), int(r.ref_count), int(r.ref_in_target)), ("ACCEPT", 0, 0, 3, 3), w)
        for w in canon(self.Y[50:110]):                          # a Y word inside X territory: competitor for Y
            r = m.loc[w]
            self.assertEqual((r.status, r.reason), ("REJECT", "competitor:X;"))

    def test_NEG_neutral_context_keeps_the_old_behaviour(self):
        m = self.discover(labelled=False).markers.set_index("kmer")
        for w in canon(self.X[100:160]):
            self.assertEqual((m.loc[w].status, int(m.loc[w].competitor_occ)), ("ACCEPT", 0))

    def test_tolerance_is_a_named_setting_and_defaults_are_unchanged(self):
        S = Settings()
        self.assertEqual((S.offtarget_max_occurrences, S.offtarget_max_fraction, S.competitor_max_occurrences, S.competitor_max_fraction),
                         (0, 0.0, 0, 0.0))
        self.assertEqual(S.reject_flags, ("homopolymer", "low_complexity"))
        for name in ("offtarget_max_occurrences", "offtarget_max_fraction", "competitor_max_occurrences", "competitor_max_fraction"):
            self.assertEqual(nkmer.PROPOSED_SETTINGS[name][1], "proposal")
            self.assertIn("PROPOSAL", nkmer.PROPOSED_SETTINGS[name][2])
        cat = self.discover(settings=Settings(competitor_max_fraction=0.5, offtarget_max_occurrences=1))
        m = cat.markers.set_index("kmer")
        for w in canon(self.X[100:160]) | canon(self.X[200:250]):
            self.assertEqual((m.loc[w].status, bool(m.loc[w].leakage_tolerated)), ("ACCEPT", True))
        self.assertNotEqual(cat.panel_version, self.discover().panel_version)       # a tolerance is part of the panel version

    def test_setting_impact_reports_words_kept_under_each_setting(self):
        cat = self.discover()
        t = validation.specificity_setting_impact(cat, offtarget_fractions=(0.0, 0.3), competitor_fractions=(0.0, 0.3))
        x = t[t.target_class == "X"].set_index(["low_complexity_filter", "offtarget_max_fraction", "competitor_max_fraction"])
        n = len(canon(self.X)) - 20                 # the 20 words also carried by the Y copy are class '(several)'
        self.assertEqual(int(x.loc[("on", 0.0, 0.0), "n_candidate_words"]), n)
        self.assertEqual(int(x.loc[("on", 0.0, 0.0), "n_words_kept"]), n - 30 - 20 - 10)
        self.assertEqual(int(x.loc[("on", 0.0, 0.3), "n_words_kept"]), n - 20 - 10)
        self.assertEqual(int(x.loc[("on", 0.3, 0.3), "n_words_kept"]), n)
        self.assertEqual(int(t.is_current_setting.sum()), t.target_class.nunique())
        self.assertTrue(bool(x.loc[("on", 0.0, 0.0), "is_current_setting"]))
        imp = cat.exclusion_impact.set_index("target_class")
        self.assertEqual((int(imp.loc["X", "removed_by:competitor"]), int(imp.loc["X", "removed_by:off_target"])), (30, 30))

    def test_NEG_case_only_names_are_refused(self):
        with self.assertRaises(ValueError):
            nkmer.discover(self.targets(), k=K, reference=self.ref, offtarget_categories={"te": self.bed, "TE": self.bed})


class TestGroupHoldOut(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_nkmer import state
        cls.cat = state()["cat"]

    def test_POS_single_copy_sets_equal_the_per_copy_implementation(self):
        for level in ("subfamily", "family"):
            old = nkmer.leave_copy_out(self.cat, level)
            sets = {c: [c] for c in old.held_out_copy}
            new = nkmer.leave_group_out(self.cat, level, holdout_sets=sets).set_index("holdout")
            self.assertEqual(len(new), len(old))
            for r in old.itertuples():
                n = new.loc[r.held_out_copy]
                self.assertEqual((n.group, int(n.n_specific_rebuilt)), (r.group, int(r.n_markers_designed)), r.held_out_copy)
                if r.n_markers_designed:
                    self.assertAlmostEqual(float(n.recall_any_mean), float(r.recall_any), places=4, msg=r.held_out_copy)

    def test_POS_random_fraction_of_every_group_recovers_identical_copies(self):
        d = nkmer.leave_group_out(self.cat, "family", fraction=0.34, reps=2, seed=3)
        self.assertEqual(d.attrs["n_holdout_sets_run"], 2)
        self.assertEqual(set(d.holdout), {"random_0.34_rep1", "random_0.34_rep2"})
        h = d[d.group == "FIX_REPEAT_H"] if "FIX_REPEAT_H" in set(d.group) else d[d.group.str.contains("H")]
        self.assertTrue(len(h) > 0)
        self.assertTrue((h.dosage_recovery_ratio == 1.0).all())                       # three identical copies: one left out is fully recovered
        self.assertTrue((h.false_assignment_mean == 0).all())
        ok = d[d.status == "REBUILT"]
        self.assertTrue(np.isfinite(ok.dosage_recovery_ratio).all())
        self.assertTrue((d.seconds_per_holdout_set >= 0).all())

    def test_leave_lineage_out_rebuilds_from_the_other_lineages(self):
        d = nkmer.leave_lineage_out(self.cat, "family", "subfamily")
        self.assertTrue(d.holdout.str.startswith("subfamily=").all())
        gone = d[d.n_remaining == 0]
        self.assertTrue(gone.status.str.startswith("GROUP_FULLY_LEFT_OUT").all())
        self.assertTrue(gone.dosage_recovery_ratio.isna().all())                      # no forced number for a group that cannot be rebuilt
        part = d[(d.n_remaining > 0) & (d.n_core_rebuilt > 0)]
        self.assertTrue(len(part) > 0)
        self.assertTrue(((part.recall_core_mean >= 0) & (part.recall_core_mean <= 1)).all())
        few = nkmer.leave_lineage_out(self.cat, "family", "subfamily", max_sets=1)
        self.assertEqual((few.attrs["n_holdout_sets_run"], few.attrs["n_holdout_sets_not_run"] > 0), (1, True))

    def test_runtime_on_a_50000_target_set(self):
        """Synthetic incidence of the size of the 5S junction sets: 50,000 copies in 500 groups, 100 words per copy
        (80 shared by the whole group, 20 private) = 5,000,000 incidence rows. Seconds per left-out set are printed
        and must leave room for a design of 20 minutes."""
        G, per, n_core, n_priv = 500, 100, 80, 20
        nT = G * per
        t = np.arange(nT)
        g = t // per
        core_m = (g[:, None] * n_core + np.arange(n_core)[None, :]).ravel()
        core_t = np.repeat(t, n_core)
        priv_m = G * n_core + np.arange(nT * n_priv)
        priv_t = np.repeat(t, n_priv)
        m_, t_ = np.concatenate([core_m, priv_m]), np.concatenate([core_t, priv_t])
        o = np.lexsort((t_, m_))
        m_, t_ = m_[o], t_[o]
        nM = G * n_core + nT * n_priv
        rng = np.random.default_rng(1)
        held = np.zeros(nT, bool)
        held[rng.choice(nT, nT // 10, replace=False)] = True
        t0 = time.time()
        r = validation.holdout_core(m_, t_, np.ones(m_.size, np.int64), g, np.ones(nM, bool), held, nM, G)
        sec = time.time() - t0
        self.assertTrue((r["n_core"] == n_core).all())
        self.assertTrue((r["own_core"][held] == n_core).all())
        self.assertTrue(np.allclose(r["dose_sum"][held] / n_core, 1.0))
        self.assertTrue((r["false_words"] == 0).all())
        des = nkmer.holdout_design(n_sets=500, seconds_per_set=sec)
        print(f"\nhold-out on 50,000 targets / 5,000,000 incidence rows: {sec:.2f} s per left-out set; "
              f"500 sets (every group once) = {des['full_seconds']:.0f} s; fits 20 min: {des['fits_budget']}; "
              f"sets in budget: {des['n_sets_in_budget']}")
        self.assertLess(sec, 60)
        self.assertEqual(nkmer.holdout_design(10000, 2.0)["fits_budget"], False)
        self.assertEqual(nkmer.holdout_design(10000, 2.0)["n_sets_in_budget"], 600)


class TestExclusionsAndOrientation(unittest.TestCase):
    def test_immunoglobulin_tcr_flag_no_copy_matching(self):
        b = Builder(7)
        I1 = b.rnd(1200)
        I2 = "".join("ACGT"[("ACGT".index(ch) + 1) % 4] if i % 100 == 50 else ch for i, ch in enumerate(I1))
        b.gap().add(I1, "IG1").gap().add(I2, "IG2").gap()
        for i in range(30):
            b.add(b.rnd(200), f"ctrl{i}").gap(60)
        ref = write_fasta_with_fai(os.path.join(tmpdir(), "ig.fa"), {"c1": b.seq()})
        s, e = b.at["IG2"]
        sample = b.seq()[:s] + b.seq()[e:]                                            # the sample has no IG2 sequence
        reads = [sample[i:i + 100] for i in range(0, len(sample) - 100, 4)]
        out = {}
        for flag in (False, True):
            T = [tgt(b, "IG1", "gene", "IG", family="IGH", no_copy_matching=flag), tgt(b, "IG2", "gene", "IG", family="IGH", no_copy_matching=flag)]
            T += [tgt(b, f"ctrl{i}", "control", nkmer.CONTROL_CLASS) for i in range(30)]
            cat = nkmer.discover(TargetSet(T, level_order=("family", "copy")), k=K, reference=ref, near_match=False)
            c, _r = nkmer.count_reads(cat.markers.kmer_int.to_numpy(), K, reads)
            out[flag] = (cat, nkmer.estimate_dosage(cat, c, "s").estimates.set_index(["level", "group"]))
        plain, flagged = out[False][1], out[True][1]
        self.assertEqual(plain.loc[("copy", "IG2"), "status"], "NOT_DETECTED")       # POS-: without the flag the copy is called
        self.assertEqual(plain.loc[("copy", "IG1"), "status"], "DETECTED")
        for c in ("IG1", "IG2"):
            self.assertEqual(flagged.loc[("copy", c), "status"], "EXCLUDED_FROM_COPY_MATCHING")
            self.assertTrue(np.isnan(flagged.loc[("copy", c), "estimate"]))
            self.assertIn("never evidence about the copy", flagged.loc[("copy", c), "note"])
        self.assertEqual(flagged.loc[("family", "IGH"), "status"], plain.loc[("family", "IGH"), "status"])
        self.assertAlmostEqual(flagged.loc[("family", "IGH"), "estimate"], plain.loc[("family", "IGH"), "estimate"], places=9)
        self.assertTrue(out[True][0].target_resolution.set_index("target_id").loc["IG1", "no_copy_matching"])
        self.assertNotEqual(out[True][0].panel_version, out[False][0].panel_version)
        # table round trip of the two new columns
        p = os.path.join(tmpdir(), "ig_targets.tsv")
        out[True][0].targets.to_tsv(p)
        back = TargetSet.from_tsv(p, reference=ref)
        self.assertTrue(all(t.no_copy_matching for t in back if t.target_id.startswith("IG")))
        self.assertEqual(back.hash(), out[True][0].targets.hash())

    def test_target_hash_is_unchanged_for_tables_without_the_new_fields(self):
        T = [Target("a", "gene", "G", "ACGT" * 20, "c", 5, 85, levels=(("family", "F"),)), Target("b", "control", "SINGLE_COPY", "ACGT" * 10)]
        old = core.sha256_bytes(*["\x1e".join([t.target_id, t.target_type, t.target_class, t.sequence.upper(), t.contig, str(t.start0),
                                                str(t.end), t.strand, repr(sorted(t.levels)), str(t.hypothetical), t.haplotype])
                                  for t in sorted(T, key=lambda t: t.target_id)])
        self.assertEqual(TargetSet(T).hash(), old)

    def test_orientation_is_retained_beside_the_canonical_profile(self):
        rng = np.random.default_rng(2)
        a = random_seq(rng, 900).tobytes().decode()
        rc = core.revcomp(a)
        inv = a[:300] + core.revcomp(a[300:600]) + a[600:]
        other = random_seq(rng, 900).tobytes().decode()
        for b_, want in ((a, "+"), (rc, "-"), (inv, "mixed"), (other, "none")):
            o = nkmer.oriented_profile(a, b_, ks=(15, 31))
            self.assertEqual(set(o.orientation), {want})
        o = nkmer.oriented_profile(a, rc, ks=(31,)).iloc[0]
        self.assertEqual((int(o.n_shared_same_strand), int(o.n_shared_opposite_strand), float(o.a_covered_minus)), (0, 900 - 30, 1.0))
        # the canonical profile cannot see the strand: identical for the forward and the reverse-complemented copy
        p1, p2 = nkmer.multik_profile(a, a, ks=(31,)), nkmer.multik_profile(a, rc, ks=(31,))
        self.assertEqual(float(p1.jaccard_set.iloc[0]), float(p2.jaccard_set.iloc[0]))
        path = nkmer.signed_path(nkmer.signed_anchors(a, inv, 31), 31)
        self.assertEqual(path.strand.tolist(), ["+", "-", "+"])
        self.assertTrue(abs(int(path.a_start.iloc[1]) - 300) <= 1 and abs(int(path.a_end.iloc[1]) - 600) <= 1)
        self.assertTrue(abs(int(path.b_start.iloc[1]) - 300) <= 1 and abs(int(path.b_end.iloc[1]) - 600) <= 1)
        self.assertTrue(all(270 <= n <= 272 for n in path.n_words.tolist()), path.n_words.tolist())   # +1 per chance base at a breakpoint

    def test_k35_is_still_refused_with_the_reason(self):
        with self.assertRaises(ValueError) as cm:
            core.check_k(35)
        self.assertIn("one uint64", str(cm.exception))


class TestPanelBoundToReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b = Builder(99)
        T1, T2, C1 = b.rnd(400), b.rnd(300), b.rnd(200)
        cls.T1, cls.T2, cls.C1 = T1, T2, C1
        b.gap().add(T1, "T1").gap()
        b.add(b.rnd(150) + piece(T1, 50, 150) + b.rnd(100) + C1 + b.rnd(100) + T2 + b.rnd(150), "MASK")   # the interval masked in v2
        b.gap().add(C1, "C1").gap().add(b.rnd(200), "C2").gap()
        v1 = b.seq()
        ms, me = b.at["MASK"]
        cls.t2_at = (v1.index(T2), v1.index(T2) + len(T2))
        v2 = v1[:ms] + "N" * (me - ms) + v1[me:]
        d = tmpdir()
        cls.v1 = write_fasta_with_fai(os.path.join(d, "asm_v1.fa"), {"c1": v1})
        cls.v2 = write_fasta_with_fai(os.path.join(d, "asm_v2.fa"), {"c1": v2})
        cls.v3 = write_fasta_with_fai(os.path.join(d, "asm_v3.fa"), {"c1": v2[:-1]})
        cls.mask = os.path.join(d, "mask_v2.bed")
        with open(cls.mask, "w") as fh:
            fh.write(f"c1\t{ms}\t{me}\tmasked\n")
        b.at["T2"] = cls.t2_at
        tset = TargetSet([tgt(b, "T1", "repeat_unit", "X", family="FX"), tgt(b, "T2", "repeat_unit", "Z", family="FZ"),
                          tgt(b, "C1", "control", nkmer.CONTROL_CLASS), tgt(b, "C2", "control", nkmer.CONTROL_CLASS)],
                         level_order=("family", "copy"))
        cls.tsv = os.path.join(d, "panel_targets.tsv")
        tset.to_tsv(cls.tsv)
        cls.cache = os.path.join(d, "panel_cache")
        cls.old = nkmer.discover(TargetSet.from_tsv(cls.tsv, reference=cls.v1), k=K, reference=cls.v1, cache_dir=cls.cache, near_match=False)
        cls.old_dir = cls.old.write(os.path.join(d, "panel_v1"))

    def test_NEG_counting_against_a_panel_of_another_assembly_is_refused(self):
        man = nkmer.require_reference(self.old_dir, reference=self.v1)
        self.assertEqual(man["reference_sha256"], core.sha256_file(self.v1))
        with self.assertRaises(nkmer.PanelReferenceError):
            nkmer.require_reference(self.old_dir, reference=self.v2)
        with self.assertRaises(nkmer.PanelReferenceError):
            nkmer.require_reference(dict(panel_version="x"), reference=self.v1)       # an unbound panel

        def never():
            raise RuntimeError("STREAM OPENED")
        with self.assertRaises(nkmer.PanelReferenceError):
            nkmer.count_reads(self.old.markers.kmer_int.to_numpy(), K, never, panel_reference_sha256=man["reference_sha256"],
                              approved_reference_sha256=core.sha256_file(self.v2))
        c, _r = nkmer.count_reads(self.old.markers.kmer_int.to_numpy()[:5], K, [self.T1], panel_reference_sha256=man["reference_sha256"],
                                  approved_reference_sha256=man["reference_sha256"])
        self.assertEqual(c.size, 5)

    def test_POS_rebuild_on_the_masked_version_rescreens_every_word(self):
        out = os.path.join(tmpdir(), "panel_v2")
        cat, comp = nkmer.rebuild(self.tsv, self.v2, old_reference=self.v1, old_panel_dir=self.old_dir, mask_bed=self.mask,
                                  out_dir=out, k=K, cache_dir=self.cache, near_match=False)
        self.assertNotEqual(cat.panel_version, self.old.panel_version)
        self.assertEqual(cat.manifest["reference_sha256"], core.sha256_file(self.v2))
        rep = cat.cache_reports[0]
        self.assertEqual((rep.n_from_cache, rep.n_counted), (0, len(cat.markers)))   # nothing assumed from the v1 counts
        o, n = self.old.markers.set_index("kmer"), cat.markers.set_index("kmer")
        for w in canon(self.T1[50:150]):                                              # the off-target copy lay in the masked interval
            self.assertEqual((o.loc[w].status, n.loc[w].status), ("REJECT", "ACCEPT"))
        for w in canon(self.C1):                                                      # a control that was duplicated there
            self.assertEqual((o.loc[w].status, n.loc[w].status), ("CONTROL_REJECTED", "CONTROL_OK"))
        self.assertTrue(all(o.loc[w].status == "ACCEPT" and w not in n.index for w in canon(self.T2)))   # a target inside the mask has no word left
        cnt = {(a, b_): int(x) for a, b_, x in comp["counts"].itertuples(index=False)}
        self.assertEqual(cnt[("REJECT", "ACCEPT")], 70)
        self.assertEqual(cnt[("CONTROL_REJECTED", "CONTROL_OK")], 170)
        self.assertEqual(cnt[("ACCEPT", "(not a candidate)")], 270)
        self.assertEqual(cnt[("ACCEPT", "ACCEPT")], 370 - 70)
        self.assertEqual(len(comp["changed"]), 70 + 170 + 270)
        for f in ("REBUILD_states_old_vs_new.tsv", "REBUILD_words_changed.tsv", "run_manifest.json", "marker_panel.tsv"):
            self.assertTrue(os.path.exists(os.path.join(out, f)), f)
        nkmer.require_reference(out, reference=self.v2)
        with self.assertRaises(nkmer.PanelReferenceError):
            nkmer.require_reference(out, reference=self.v1)

    def test_NEG_coordinates_are_not_carried_to_an_assembly_with_other_lengths(self):
        self.assertTrue(nkmer.same_coordinates(self.v1, self.v2))
        self.assertFalse(nkmer.same_coordinates(self.v1, self.v3))
        with self.assertRaises(nkmer.PanelReferenceError):
            nkmer.rebuild(self.tsv, self.v3, old_reference=self.v1, k=K)


class TestFrozenPanelDosage(unittest.TestCase):
    def test_ratio_of_sums_is_the_w25_formula_and_units_are_never_mixed(self):
        rng = np.random.default_rng(6)
        n_ctrl, n_h, n_s = 40000, 300, 3000
        ks = np.unique(core.canonical_int(rng.integers(0, 2 ** 62, n_ctrl + n_h + n_s + 2000, dtype=np.uint64), K))
        rng.shuffle(ks)
        self.assertGreaterEqual(ks.size, n_ctrl + n_h + n_s)
        cw, hw, sw = ks[:n_ctrl], ks[n_ctrl:n_ctrl + n_h], ks[n_ctrl + n_h:n_ctrl + n_h + n_s]
        gcc = core.gc_count(cw, K)
        cc = rng.poisson(6 + 0.2 * (gcc - 15)).astype(float)
        words = pd.DataFrame(dict(kmer_int=np.concatenate([hw, sw]), word_class=["junction"] * hw.size + ["spacer"] * sw.size,
                                  multiplicity=np.concatenate([rng.integers(1, 900, hw.size), rng.integers(1, 5, sw.size)]),
                                  pos0=np.concatenate([np.arange(hw.size) * 700, np.arange(sw.size) * 13])))
        gcw = core.gc_count(words.kmer_int.to_numpy(), K)
        N = rng.poisson(0.7 * 6 * words.multiplicity.to_numpy()).astype(float)
        est, diag, sup = nkmer.panel_dosage(words, N, {"genome_unique_words": (gcc, cc)}, K,
                                            units={"junction": (924, "hairpin"), "spacer": (348, "unit")}, sample="F",
                                            read_source="full", policy="minQ=0|dup=keep")
        # the W25 lines, written again here
        dg = {}
        for g in np.unique(gcc):
            v = np.sort(cc[gcc == g])
            v = v[:max(1, int(len(v) * 0.995))]
            if len(v) >= 200:
                dg[int(g)] = v.mean()
        gs = np.array(sorted(dg))
        d = np.array([dg[gs[np.argmin(np.abs(gs - g))]] for g in gcw])
        e = est.set_index(["target", "estimator"])
        for cls, n0 in (("junction", 924), ("spacer", 348)):
            s = (words.word_class == cls).to_numpy()
            want = N[s].sum() / (words.multiplicity.to_numpy()[s] * d[s]).sum()
            self.assertAlmostEqual(float(e.loc[(cls, "ratio_of_sums"), "ratio"]), want, places=12)
            self.assertAlmostEqual(float(e.loc[(cls, "ratio_of_sums"), "estimate"]), n0 * want, places=8)
            self.assertAlmostEqual(float(e.loc[(cls, "median_word_ratio"), "ratio"]),
                                   float(np.median(N[s] / (words.multiplicity.to_numpy()[s] * d[s]))), places=12)
            self.assertIn((cls, "region_balanced_median"), e.index)
        self.assertIn("hairpin equivalents", e.loc[("junction", "ratio_of_sums"), "estimand"])
        self.assertIn("unit equivalents", e.loc[("spacer", "ratio_of_sums"), "estimand"])
        self.assertTrue(est.estimand.str.contains("not a validated absolute copy number").all())
        self.assertEqual(set(est.read_source), {"full"})
        self.assertEqual(set(est.control_set), {"genome_unique_words"})
        self.assertEqual(int(e.loc[("junction", "region_balanced_median"), "n_regions"]), 300)      # words 700 bp apart: one region each
        # NEG-: a word that was not counted is missing, not zero
        N2 = N.copy()
        N2[:10] = np.nan
        e2 = nkmer.panel_dosage(words, N2, {"genome_unique_words": (gcc, cc)}, K)[0].set_index(["target", "estimator"])
        self.assertEqual(int(e2.loc[("junction", "ratio_of_sums"), "n_words_missing"]), 10)
        with self.assertRaises(ValueError):
            nkmer.panel_dosage(words, N[:-1], {"g": (gcc, cc)}, K)


if __name__ == "__main__":
    unittest.main()
