"""Additional panels beside the L09 word list (coordinator request of 1 Dec 2026, lane L41): pilot\\fc07f_panel_extension.py,
`--panels-root` of pilot\\fc07c_cohort_gfc.py, and the extended-pass steps of pilot\\fc07e_mapq_bins.py (parity against a
reference fish, region gate for every family, regions of the extra panels). Fake streams and hand-made panel folders only
(the layout lane L41's s4_panel_extension.py writes: run_manifest.json, marker_candidates.tsv, GAR_WORDS.tsv.gz,
MAC_ONLY_WORDS.tsv.gz, L41_INFO.json, targets_<panel>.tsv beside the folder). TESTED, never VALIDATED. No CRAM, no WSL.
Base-quality threshold 0 only (one worker process per script run).

  panels   two extra panels X1 / X2 that share words: merged list, roles, overlap table, flags; the base root untouched
  refusal  a panel whose declaration does not match its candidate table / manifest (7 cells), a missing expected panel
  count    interval mode and default mode on the extended list; the L09 words keep their counts; a shared word is one
           count that enters both panels; a store of another word list is refused, never overwritten
  parity   reference fish by full decode (all panels) against the stored L09 arrays; region store against the reference
           fish: gate per family, old and new, POS- (all pass) and NEG- (X2 loses low-MAPQ reads -> exit 7 with its name);
           families without a full-decode reference are not passed
  bed      regions of the extra panels: gene bodies, candidate-word occurrences from a cache, per-panel report
"""
import hashlib
import json
import os
import shutil
import sys
import unittest

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapq_fixture as FX  # noqa: E402
from mapq_fixture import G, E, K, NEW, OLD, EDGES, CLASSES, W, rc, run_script, lines, arr  # noqa: E402,F401
import fc07f_panel_extension as X  # noqa: E402
from nkmer import core  # noqa: E402
from nkmer.fixture_depth import write_fasta_with_fai  # noqa: E402

QS_TEST = (0,)
SHA = "38af451986484af928a2e85324e20c4b593330fcb138d913f3023cea8c9d8dd4"      # the approved v1.0.2 hash (driver constant)
HAP = {"Gar": "C_gar_", "Mac": "C_mac_"}
SPANS = {"X1": (26000, 27500), "X2": (27300, 28800)}
P = {}


def digest(d):
    return {f: hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest() for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f))}


def canon_words(a, b):
    g = W["genome"]
    return [min(g[i:i + K], rc(g[i:i + K])) for i in range(a, b - K + 1)]


def make_panel(root, pid, span, rng, n_gar=3, n_mac=2, sha=SHA, background="own"):
    """A panel folder as lane L41 writes it, consistent with the rule: Gar words = the words of genome[span], Mac-only
    words = 20 words absent from the genome; 15 rejected candidates (off-target in Gar) that are in no table."""
    d = os.path.join(root, pid)
    os.makedirs(d, exist_ok=True)
    gar = list(dict.fromkeys(canon_words(*span)))
    mac = [min(w, rc(w)) for w in (bytes(np.frombuffer(b"ACGT", np.uint8)[rng.integers(0, 4, K)]) for _ in range(20))]
    rej = [min(w, rc(w)) for w in (bytes(np.frombuffer(b"ACGT", np.uint8)[rng.integers(0, 4, K)]) for _ in range(15))]
    rows = []
    for i, w in enumerate(gar):
        rows.append(dict(kmer=w.decode(), gc_count=sum(c in b"GC" for c in w), anchor_target=f"{pid}|Gar|g1|C_gar_LG01:{span[0]}|seg0", anchor_pos0=i,
                         **{"ref_in_target@Gar": 1, "off_target@Gar": 0, "ref_in_target@Mac": int(i % 7 == 0), "off_target@Mac": int(i % 50 == 0)}, status="ACCEPT"))
    for i, w in enumerate(mac):
        rows.append(dict(kmer=w.decode(), gc_count=sum(c in b"GC" for c in w), anchor_target=f"{pid}|Mac|m1|C_mac_LG01:5|seg0", anchor_pos0=i,
                         **{"ref_in_target@Gar": 0, "off_target@Gar": 0, "ref_in_target@Mac": 2, "off_target@Mac": 0}, status="ACCEPT"))
    for i, w in enumerate(rej):
        rows.append(dict(kmer=w.decode(), gc_count=sum(c in b"GC" for c in w), anchor_target=f"{pid}|Gar|g1|C_gar_LG01:{span[0]}|seg0", anchor_pos0=5000 + i,
                         **{"ref_in_target@Gar": 1, "off_target@Gar": 1, "ref_in_target@Mac": 0, "off_target@Mac": 0}, status="REJECT"))
    C = pd.DataFrame(rows)
    C.insert(1, "k", K)
    C.to_csv(os.path.join(d, "marker_candidates.tsv"), sep="\t", index=False, lineterminator="\n")
    kw = dict(sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(dict(kmer_int=core.kmers_from_strings([w.decode() for w in gar], K).astype(np.uint64), multiplicity=1)).to_csv(
        os.path.join(d, "GAR_WORDS.tsv.gz"), **kw)
    pd.DataFrame(dict(kmer_int=core.kmers_from_strings([w.decode() for w in mac], K).astype(np.uint64), multiplicity=2)).to_csv(
        os.path.join(d, "MAC_ONLY_WORDS.tsv.gz"), **kw)
    with open(os.path.join(d, "run_manifest.json"), "w") as fh:
        json.dump(dict(engine="fixture", panel_version="pv_" + pid, k=K, reference="fixture.fa", reference_sha256=sha,
                       approved_reference_sha256=sha, haplotypes=HAP, background=background), fh)
    with open(os.path.join(d, "L41_INFO.json"), "w") as fh:
        json.dump(dict(n_gar=n_gar, n_mac=n_mac, n_words_Gar_words=len(gar), n_words_Mac_only_words=len(mac), panel_version="pv_" + pid), fh)
    pd.DataFrame([{"target_id": f"{pid}|Gar|g1|C_gar_LG01:{span[0]}|seg0", "target_type": "gene", "target_class": pid, "contig": "C_gar_LG01",
                   "start0": span[0], "end": span[1], "strand": "+", "level:family": pid, "level:copy": f"{pid}|Gar|g1|C_gar_LG01:{span[0]}"}]).to_csv(
        os.path.join(root, f"targets_{pid}.tsv"), **kw)
    return d, gar, mac


def setUpModule():
    FX.build([])
    tmp = W["tmp"]
    rng = np.random.default_rng(7)
    base = os.path.join(tmp, "base_panels")
    os.makedirs(base)
    np.save(os.path.join(base, "UNION_words.npy"), W["ks"])
    W["roles"].to_pickle(os.path.join(base, "WORD_ROLES.pkl"))
    with open(os.path.join(base, "PANELS_manifest.json"), "w") as fh:
        json.dump(dict(union_hash=core.kmer_set_hash(W["ks"], K), union_words=int(W["ks"].size)), fh)
    xroot = os.path.join(tmp, "L41like", "panels")
    P.update(base=base, xroot=xroot, ext=os.path.join(tmp, "ext_panels"), words={})
    for pid, span in SPANS.items():
        _d, gar, mac = make_panel(xroot, pid, span, rng)
        P["words"][pid] = (gar, mac)
    P["base_digest"] = digest(base)
    P["man"] = X.extend_root(base, [xroot], P["ext"], SHA, HAP, "L41", expected=["X1", "X2"], log=lambda *a: None)
    P["union"] = np.load(os.path.join(P["ext"], "UNION_words.npy"))
    P["roles"] = pd.read_pickle(os.path.join(P["ext"], "WORD_ROLES.pkl"))
    extw = os.path.join(P["ext"], "UNION_words.npy")
    # region stream: half of the MAPQ < 20 records placed inside X2 only (27,600-28,700) are lost
    keep, n = [], 0
    for r in W["recs"]:
        if r[2] == b"*":
            continue
        if 27600 <= r[4] < 28700 and r[1] < 20:
            n += 1
            if n % 2:
                continue
        keep.append(r)
    runs = [("RA", "ext_full", NEW, W["stream"], ("--mapq-edges", EDGES, "--qs", "0"), extw),
            ("RB", "ext_reg", NEW, lines(keep), ("--mapq-edges", EDGES, "--qs", "0", "--read-source", "regions+unmapped"), extw),
            ("COHORT", "base_default", OLD, W["stream"], ("--qs", "0"), W["words"]),
            ("RD", "ext_default", NEW, W["stream"], ("--qs", "0"), extw)]
    for root, name, mod, stream, extra, words in runs:
        out = os.path.join(tmp, root, "fish", "FIXFISH")
        r = run_script(mod, stream, out, extra, words)
        assert r.returncode == 0, (name, r.stderr[-1500:])
        with open(os.path.join(out, "DRIVER_OK.json"), "w") as fh:
            json.dump(dict(wsl_exit=0, seconds=1.0), fh)
        W["runs"][name] = out
        P[root] = os.path.join(tmp, root)
    W["QS_keep"] = E.QS
    E.QS = QS_TEST


def tearDownModule():
    E.QS = W.get("QS_keep", (0, 20))
    FX.destroy()


def uidx(words):
    return np.searchsorted(P["union"], core.kmers_from_strings([w.decode() for w in words], K).astype(np.uint64))


class TestExtendedRoot(unittest.TestCase):
    def test_POS_merged_list_roles_and_base_untouched(self):
        u, R, man = P["union"], P["roles"], P["man"]
        self.assertEqual(digest(P["base"]), P["base_digest"])                     # the base panels folder is never written
        self.assertTrue((np.diff(u.astype(np.uint64)) > 0).all())
        self.assertTrue(np.isin(W["ks"], u).all())
        all_x = set(P["words"]["X1"][0]) | set(P["words"]["X1"][1]) | set(P["words"]["X2"][0]) | set(P["words"]["X2"][1])
        self.assertEqual(u.size, W["ks"].size + len(all_x))                        # no extra word is a base word in the fixture
        self.assertEqual(man["union_words"], int(u.size))
        self.assertEqual(man["union_hash"], core.kmer_set_hash(u, K))
        self.assertEqual(man["base_union_hash"], core.kmer_set_hash(W["ks"], K))
        self.assertEqual([c["panel"] for c in man["extra_panels"]], ["X1", "X2"])
        self.assertTrue((u[R.union_index.to_numpy()] == R.kmer_int.to_numpy()).all())
        b = R[R.panel_set == X.BASE_SET]
        self.assertEqual(len(b), len(W["roles"]))
        self.assertEqual(sorted(b.word_class.unique()), sorted(W["roles"].word_class.unique()))
        for pid in ("X1", "X2"):
            g = R[R.word_class == f"{pid}|Gar_words"]
            m = R[R.word_class == f"{pid}|Mac_only_words"]
            self.assertEqual((len(g), len(m)), (len(P["words"][pid][0]), 20))
            self.assertEqual(set(g.family) | set(m.family), {pid})
            self.assertEqual(set(g.role) | set(m.role), {"family_panel"})
            self.assertEqual(set(g.panel_set), {"L41"})
            self.assertEqual((int(g.n_units.iloc[0]), g.unit.iloc[0], int(m.n_units.iloc[0]), int(m.multiplicity.iloc[0])), (3, "Gar assembled copy", 2, 2))
            self.assertEqual(os.path.basename(g.panel_dir.iloc[0]), pid)
            self.assertEqual(g.pos0.nunique(), len(g))

    def test_POS_overlap_table_and_flags(self):
        R = P["roles"]
        shared = set(P["words"]["X1"][0]) & set(P["words"]["X2"][0])
        self.assertGreater(len(shared), 100)                                       # 27,300-27,500 is in both panels
        O = pd.read_csv(os.path.join(P["ext"], "PANEL_OVERLAP.tsv"), sep="\t")
        row = O[(O.word_class_a == "X1|Gar_words") & (O.word_class_b == "X2|Gar_words")]
        self.assertEqual(len(row), 1)
        self.assertEqual(int(row.n_shared_words.iloc[0]), len(shared))
        self.assertEqual(row.kind.iloc[0], "two families / panels")
        self.assertEqual(int(row.n_words_a.iloc[0]), len(P["words"]["X1"][0]))
        ctl = O[(O.role_a == "control") & (O.role_b == "control")]
        self.assertEqual(len(ctl), 1)                                              # the BUSCO subset inside the genome-wide set
        self.assertTrue(ctl.kind.iloc[0].startswith("control sets"))
        self.assertEqual(P["man"]["overlap_pairs_between_panels"], 1)
        x1 = R[R.word_class == "X1|Gar_words"]
        fl = x1.n_classes_with_word.to_numpy() > 1
        self.assertEqual(int(fl.sum()), len(shared))
        self.assertEqual(set(x1.shared_with_classes[fl]), {"X1|Gar_words;X2|Gar_words"})
        self.assertEqual(set(x1.shared_with_classes[~fl]), {""})
        self.assertEqual(int((R[R.word_class == "FA|Gar_words"].n_classes_with_word > 1).sum()), 0)
        s = pd.read_csv(os.path.join(P["ext"], "WORD_ROLES_summary.tsv"), sep="\t").set_index("word_class")
        self.assertEqual(int(s.loc["X2|Gar_words", "n_words_in_other_classes"]), len(shared))
        self.assertEqual(P["man"]["extra_panels"][0]["n_gar_words_with_Mac_occurrence"], int(sum(1 for i in range(len(P["words"]["X1"][0])) if i % 7 == 0 or i % 50 == 0)))

    def test_idempotent_and_NEG_never_over_another_root(self):
        before = digest(P["ext"])
        X.extend_root(P["base"], [P["xroot"]], P["ext"], SHA, HAP, "L41", log=lambda *a: None)
        self.assertEqual(digest(P["ext"]), before)
        with self.assertRaises(ValueError) as e:                                   # another panel list into the same root
            X.extend_root(P["base"], [os.path.join(P["xroot"], "X1")], P["ext"], SHA, HAP, "L41", log=lambda *a: None)
        self.assertIn("REFUSED", str(e.exception))
        self.assertEqual(digest(P["ext"]), before)
        with self.assertRaises(ValueError):
            X.extend_root(P["base"], [P["xroot"]], P["base"], SHA, HAP, log=lambda *a: None)
        self.assertEqual(digest(P["base"]), P["base_digest"])

    def test_NEG_missing_expected_panel(self):
        new = os.path.join(W["tmp"], "ext_missing")
        with self.assertRaises(X.PanelSpecificityError) as e:
            X.extend_root(P["base"], [P["xroot"]], new, SHA, HAP, expected=["X1", "X2", "NLR_notbuilt"], log=lambda *a: None)
        self.assertIn("NLR_notbuilt", str(e.exception))
        self.assertFalse(os.path.exists(new))
        man = X.extend_root(P["base"], [P["xroot"]], new, SHA, HAP, expected=["X1", "X2", "NLR_notbuilt"], allow_missing=True, log=lambda *a: None)
        self.assertEqual(man["expected_panels_missing"], ["NLR_notbuilt"])


class TestWrongDeclarationIsRefused(unittest.TestCase):
    def _bad(self, name, mutate):
        root = os.path.join(W["tmp"], "bad_" + name)
        d, _g, _m = make_panel(root, "X3", (28800, 29500), np.random.default_rng(11))
        mutate(d)
        with self.assertRaises(X.PanelSpecificityError) as e:
            X.load_extra_panel(d, SHA, HAP)
        self.assertIn("REFUSED", str(e.exception))
        new = os.path.join(W["tmp"], "ext_bad_" + name)
        with self.assertRaises(X.PanelSpecificityError):                           # and nothing is written by the build
            X.extend_root(P["base"], [P["xroot"], d], new, SHA, HAP, log=lambda *a: None)
        self.assertFalse(os.path.exists(new))
        return str(e.exception)

    def _cand(self, d, fn):
        p = os.path.join(d, "marker_candidates.tsv")
        t = pd.read_csv(p, sep="\t")
        fn(t)
        t.to_csv(p, sep="\t", index=False, lineterminator="\n")

    def _words(self, d, f, fn):
        p = os.path.join(d, f)
        t = fn(pd.read_csv(p, sep="\t", dtype={"kmer_int": "uint64"}))
        t.to_csv(p, sep="\t", index=False, lineterminator="\n")

    def test_POS_the_unchanged_panel_loads(self):
        d, gar, _m = make_panel(os.path.join(W["tmp"], "good"), "X3", (28800, 29500), np.random.default_rng(11))
        rows, check = X.load_extra_panel(d, SHA, HAP, panel_set="L41")
        self.assertEqual(check["n_Gar_words"], len(gar))
        self.assertEqual(len(rows), len(gar) + 20)

    def test_NEG_declared_Gar_word_with_an_off_target_occurrence(self):
        msg = self._bad("offtarget", lambda d: self._cand(d, lambda t: t.__setitem__("off_target@Gar", np.where(t.index == 3, 1, t["off_target@Gar"]))))
        self.assertIn("1 declared words do not satisfy the rule", msg)

    def test_NEG_declared_word_not_accepted(self):
        msg = self._bad("status", lambda d: self._cand(d, lambda t: t.__setitem__("status", np.where(t.index == 5, "REJECT", t.status))))
        self.assertIn("Gar_words: 1 declared", msg)

    def test_NEG_word_of_the_rule_missing_from_the_table(self):
        msg = self._bad("missing", lambda d: self._words(d, "GAR_WORDS.tsv.gz", lambda t: t.iloc[2:]))
        self.assertTrue("L41_INFO.json declares" in msg or "2 words that satisfy it are not declared" in msg)

    def test_NEG_multiplicity_differs(self):
        msg = self._bad("mult", lambda d: self._words(d, "MAC_ONLY_WORDS.tsv.gz", lambda t: t.assign(multiplicity=1)))
        self.assertIn("20 multiplicities differ", msg)

    def test_NEG_another_reference(self):
        def f(d):
            p = os.path.join(d, "run_manifest.json")
            m = json.load(open(p))
            m["reference_sha256"] = "3f541018" + "0" * 56
            json.dump(m, open(p, "w"))
        self.assertIn("reference_sha256", self._bad("sha", f))

    def test_NEG_another_background_or_another_declared_rule(self):
        def f(d):
            p = os.path.join(d, "run_manifest.json")
            m = json.load(open(p))
            m["background"] = "both"
            json.dump(m, open(p, "w"))
        self.assertIn("background", self._bad("background", f))

        def g(d):
            p = os.path.join(d, "L41_INFO.json")
            m = json.load(open(p))
            m["panel_rule"] = "unique in the whole genome, both haplotypes"
            json.dump(m, open(p, "w"))
        self.assertIn("declared panel_rule", self._bad("rule", g))

    def test_NEG_declared_number_of_words(self):
        def f(d):
            p = os.path.join(d, "L41_INFO.json")
            m = json.load(open(p))
            m["n_words_Gar_words"] += 1
            json.dump(m, open(p, "w"))
        self.assertIn("declares", self._bad("count", f))


class TestCountingOnTheExtendedList(unittest.TestCase):
    def test_POS_L09_words_keep_their_counts_and_extra_words_equal_an_independent_count(self):
        new_idx, ref_map = E.word_maps(P["union"], W["ks"])
        self.assertEqual(int((ref_map >= 0).sum()), W["ks"].size)
        T, ok = E.parity_exact(W["runs"]["ext_full"], W["runs"]["base_default"], QS_TEST, new_idx)      # interval mode, extended list
        self.assertTrue(ok, T.to_string())
        T, ok = E.parity_exact(W["runs"]["ext_default"], W["runs"]["base_default"], QS_TEST, new_idx)   # default mode, extended list
        self.assertTrue(ok, T.to_string())
        T, ok = E.parity_exact(W["runs"]["ext_full"], W["runs"]["ext_default"], QS_TEST)                # the two modes, same list
        self.assertTrue(ok, T.to_string())
        m = E.read_meta(W["runs"]["ext_default"])
        self.assertEqual((m["groups"], m["n_words"], m["words_hash"]), (["N_lo", "N_hi", "D_lo", "D_hi"], int(P["union"].size), P["man"]["union_hash"]))
        # independent total count (all records, all groups) of every extra Gar word
        index = {}
        for pid in SPANS:
            for w, j in zip(P["words"][pid][0], uidx(P["words"][pid][0])):
                index[w] = int(j)
        exp = np.zeros(P["union"].size, np.int64)
        for fl, mq, s, ql, p in W["recs"]:
            if s == b"*":
                continue
            for i in range(len(s) - K + 1):
                w = s[i:i + K]
                j = index.get(w, index.get(rc(w)))
                if j is not None:
                    exp[j] += 1
        got = sum(np.load(os.path.join(W["runs"]["ext_full"], f"counts_{d}_{c}_q0.npy")).astype(np.int64) for d in "ND" for c in CLASSES)
        sel = np.array(sorted(set(index.values())))
        self.assertGreater(int(exp[sel].sum()), 20000)
        self.assertTrue(np.array_equal(got[sel], exp[sel]))
        mac = np.concatenate([uidx(P["words"][pid][1]) for pid in SPANS])
        self.assertEqual(int(got[mac].sum()), 0)                                   # Mac-only fixture words are absent from the reads

    def test_POS_a_shared_word_is_one_count_in_both_panels(self):
        T = E.bins_table(W["runs"]["ext_full"], P["roles"], "FIXFISH", QS_TEST)
        got = sum(np.load(os.path.join(W["runs"]["ext_full"], f"counts_{d}_{c}_q0.npy")).astype(np.int64) for d in "ND" for c in CLASSES)
        a = T[(T.duplicates == "included") & (T.mapq_class == "ALL")].set_index("word_class")
        i1, i2 = uidx(P["words"]["X1"][0]), uidx(P["words"]["X2"][0])
        sh = np.intersect1d(i1, i2)
        self.assertEqual(int(a.loc["X1|Gar_words", "word_count_sum"]), int(got[i1].sum()))
        self.assertEqual(int(a.loc["X2|Gar_words", "word_count_sum"]), int(got[i2].sum()))
        self.assertGreater(int(got[sh].sum()), 500)
        self.assertEqual(int(a.loc["X1|Gar_words", "word_count_sum"]) + int(a.loc["X2|Gar_words", "word_count_sum"]) - int(got[sh].sum()),
                         int(got[np.union1d(i1, i2)].sum()))
        self.assertEqual((a.loc["X1|Gar_words", "panel_set"], a.loc["FA|Gar_words", "panel_set"]), ("L41", X.BASE_SET))
        self.assertEqual(int(a.loc["X1|Gar_words", "n_words_in_other_classes"]), sh.size)
        self.assertEqual(int(a.loc["X1|Gar_words", "family"] == "X1") + int(a.loc["X2|Mac_only_words", "family"] == "X2"), 2)
        self.assertEqual(sorted(set(T.word_class)), sorted(set(P["roles"][P["roles"].role != "regression"].word_class)))

    def test_NEG_a_store_of_another_word_list_is_refused_not_overwritten(self):
        extw = os.path.join(P["ext"], "UNION_words.npy")
        for name, extra, words in (("base_default", ("--qs", "0"), extw), ("ext_default", ("--qs", "0"), W["words"]),
                                   ("ext_full", ("--mapq-edges", EDGES, "--qs", "0"), W["words"])):
            d = os.path.join(W["tmp"], "copy_" + name)
            shutil.copytree(W["runs"][name], d)
            before = digest(d)
            r = run_script(NEW, W["stream"], d, extra, words)
            self.assertNotEqual(r.returncode, 0, name)
            self.assertIn(b"REFUSED", r.stderr)
            self.assertIn(b"another word list", r.stderr)
            self.assertEqual(digest(d), before)


def load_driver():
    try:
        import fc07c_cohort_gfc as C
    except Exception as e:  # noqa: BLE001  (the driver imports lane L16's w25_formula from F:)
        raise unittest.SkipTest(f"driver not importable here: {e!r}")
    return C


class TestDriverAndParityMode(unittest.TestCase):
    def setUp(self):
        self.C = C = load_driver()
        self.keep = (C.FISHD, C.PANELS, C.COHORT_FISHD, C.COHORT_PANELS, C.order_fish, C.cmd_count)
        C.COHORT_PANELS, C.COHORT_FISHD = P["base"], os.path.join(P["COHORT"], "fish")
        C.order_fish = lambda: ["FIXFISH"]

        def never(*a, **k):
            raise AssertionError("cmd_count must not be reached in a test (it starts WSL)")
        C.cmd_count = never
        C.set_panels_root(P["ext"])

    def tearDown(self):
        C = self.C
        C.FISHD, C.PANELS, C.COHORT_FISHD, C.COHORT_PANELS, C.order_fish, C.cmd_count = self.keep

    def test_panels_root_option(self):
        C = self.C
        self.assertTrue(C.extended_panels())
        self.assertEqual(C.union_hash(), P["man"]["union_hash"])
        self.assertEqual(sorted(C.load_roles().family.unique()), sorted(P["roles"].family.unique()))
        with self.assertRaises(SystemExit) as e:                                   # not a complete root
            C.set_panels_root(os.path.join(W["tmp"], "L41like"))
        self.assertIn("REFUSED", str(e.exception))
        C.FISHD = C.COHORT_FISHD                                                    # extended list in the cohort folder: refused
        C.cmd_count = self.keep[5]
        with self.assertRaises(SystemExit) as e:
            C.cmd_count("FIXFISH", go=True)
        self.assertIn("REFUSED", str(e.exception))
        self.assertIn("--panels-root", str(e.exception))
        t = C.pipeline_text("F1", r"D:\c\F1.cram", os.path.join(C.PANELS, "UNION_words.npy"), "/mnt/d/y/fish/F1", "src|all records")
        self.assertIn("--words '" + C.wsl_d(os.path.join(P["ext"], "UNION_words.npy")) + "'", t)
        self.assertNotIn("--mapq-edges", t)                                        # default mode on the extended list

    def test_fish_done_and_load_counts_follow_the_word_list(self):
        C = self.C
        C.FISHD = os.path.join(P["RA"], "fish")
        self.assertTrue(C.fish_done("FIXFISH", EDGES, "full", C.union_hash()))
        C.FISHD = os.path.join(P["COHORT"], "fish")
        with self.assertRaises(SystemExit) as e:
            C.fish_done("FIXFISH", "20", "full", C.union_hash())
        self.assertIn("another word list", str(e.exception))
        for root in ("RA", "RD"):                                                  # interval store and default store, extended list
            C.FISHD = os.path.join(P[root], "fish")
            a = C.load_counts("FIXFISH", 0, ["N_lo", "N_hi", "D_lo", "D_hi"])
            self.assertEqual(a.size, P["union"].size)
            R = C.load_roles()
            x2 = R[R.word_class == "X2|Gar_words"]
            self.assertGreater(int(a[x2.union_index.to_numpy()].sum()), 5000)
            self.assertEqual(set(x2.family), {"X2"})

    def test_parity_of_the_reference_fish_against_the_stored_L09_arrays(self):
        out = E.cmd_parity("FIXFISH", P["RA"])
        self.assertEqual(out["status"], "PASS", out)
        self.assertIn("words of the L09 list inside", out["words_compared"])
        self.assertTrue(out["reference"].startswith("cohort run"))
        out = E.cmd_parity("FIXFISH", P["RD"])                                     # default mode on the extended list
        self.assertEqual(out["status"], "PASS", out)

    def test_region_gate_NEG_family_X2_fails_and_run_exits_7_with_its_name(self):
        C = self.C
        out = E.cmd_parity("FIXFISH", P["RB"], P["RA"])
        self.assertEqual(out["status"], "FAIL")
        self.assertEqual(out["families_full_decode_required"], ["X2"])
        self.assertEqual(out["families_passed"], ["FA", "FB", "X1"])               # every family, old and new, was evaluated
        self.assertEqual((out["families_tested"], out["families_without_full_decode_reference"]), (4, []))
        self.assertTrue(out["reference"].startswith("reference root"))
        T = pd.read_csv(os.path.join(P["RB"], "fish", "FIXFISH", "PARITY_FIXFISH.tsv"), sep="\t")
        x2 = T[(T.unit_type == "family") & (T.unit == "X2")]
        self.assertTrue((x2.recovered < 0.995).all() and (x2.share_difference > 0.01).all())
        x1 = T[(T.unit_type == "family") & (T.unit == "X1")]
        self.assertTrue((x1.recovered >= 0.995).all())
        os.remove(os.path.join(P["RB"], "fish", "FIXFISH", "PARITY.json"))
        gate = os.path.join(P["RB"], "REGION_GATE_first_fish.json")
        if os.path.exists(gate):
            os.remove(gate)
        with self.assertRaises(SystemExit) as e:                                   # the loop: store exists, so no count; gate -> exit 7
            E.cmd_run(P["RB"], EDGES, go=True, read_source="regions+unmapped", bed="x.bed", ref_root=P["RA"])
        self.assertEqual(e.exception.code, 7)
        g = json.load(open(gate))
        self.assertEqual(g["families_full_decode_required"], ["X2"])
        txt = open(os.path.join(P["RB"], "RESUME_mapq_bins.md"), encoding="utf-8").read()
        self.assertIn("['X2']", txt)
        self.assertIn("--panels-root", txt)
        self.assertIn("--reference-root", txt)
        E.cmd_run(P["RB"], EDGES, go=True, read_source="regions+unmapped", bed="x.bed", ref_root=P["RA"])   # nothing left to count: returns
        self.assertEqual(C.FISHD, os.path.join(P["RB"], "fish"))

    def test_region_gate_POS_all_families_pass(self):
        root = os.path.join(W["tmp"], "RB_pass")
        d = os.path.join(root, "fish", "FIXFISH")
        shutil.copytree(W["runs"]["ext_full"], d)                                  # a region store that lost nothing
        for f in ("PARITY.json", "PARITY_FIXFISH.tsv"):
            if os.path.exists(os.path.join(d, f)):
                os.remove(os.path.join(d, f))
        m = E.read_meta(d)
        m["read_source"] = "regions+unmapped"
        with open(os.path.join(d, "RUN_META.json"), "w") as fh:
            json.dump(m, fh)
        E.cmd_run(root, EDGES, go=True, read_source="regions+unmapped", bed="x.bed", ref_root=P["RA"])       # no exit
        g = json.load(open(os.path.join(root, "REGION_GATE_first_fish.json")))
        self.assertEqual((g["status"], g["families_passed"], g["families_full_decode_required"]), ("PASS", ["FA", "FB", "X1", "X2"], []))

    def test_NEG_families_without_a_full_decode_reference_are_not_passed(self):
        out = E.cmd_parity("FIXFISH", P["RB"])
        self.assertTrue(out["reference"].startswith("cohort run"))                 # no reference root: only the L09 families have arrays
        self.assertEqual(out["families_without_full_decode_reference"], ["X1", "X2"])
        self.assertEqual(out["status"], "PARTIAL_REFERENCE")
        self.assertEqual(out["families_passed"], ["FA", "FB"])
        self.assertNotIn("X1", out["families_passed"])
        root = os.path.join(W["tmp"], "RB_noref")
        d = os.path.join(root, "fish", "FIXFISH")
        shutil.copytree(W["runs"]["ext_reg"], d)
        for f in ("PARITY.json", "PARITY_FIXFISH.tsv"):
            if os.path.exists(os.path.join(d, f)):
                os.remove(os.path.join(d, f))
        with self.assertRaises(SystemExit) as e:                                   # gate fish without a reference store: refused
            E.cmd_run(root, EDGES, go=True, read_source="regions+unmapped", bed="x.bed", ref_root=os.path.join(W["tmp"], "empty_ref"))
        self.assertIn("REFUSED", str(e.exception))
        with self.assertRaises(SystemExit) as e:                                   # no reference root at all: gate not passed, exit 7
            E.cmd_run(root, EDGES, go=True, read_source="regions+unmapped", bed="x.bed")
        self.assertEqual(e.exception.code, 7)
        g = json.load(open(os.path.join(root, "REGION_GATE_first_fish.json")))
        self.assertEqual(g["families_without_full_decode_reference"], ["X1", "X2"])


class TestRegionsOfTheExtraPanels(unittest.TestCase):
    def test_gene_bodies_candidate_words_and_per_panel_report(self):
        from nkmer.cache import reference_counts
        d = os.path.join(W["tmp"], "bedfix")
        g = W["genome"]
        rng = np.random.default_rng(3)
        other = bytes(np.frombuffer(b"ACGT", np.uint8)[rng.integers(0, 4, 5000)])
        def differs(c):                    # a base that is not c: the flanks of the copy do not extend the shared words by chance
            return b"A" if c != ord("A") else b"C"
        # a second Gar occurrence of the 170 X1 candidate words of genome 26,100-26,300, at C_gar_LG02 2,000-2,200
        lg02 = other[:1999] + differs(g[26099]) + g[26100:26300] + differs(g[26300]) + other[2001:]
        ref = write_fasta_with_fai(os.path.join(d, "ref.fa"), {"C_gar_LG01": g.decode(), "C_gar_LG02": lg02.decode(), "C_mac_LG01": other.decode()})
        sha = core.sha256_file(ref)
        cache = os.path.join(d, "cache")
        ks = np.unique(core.kmers_of(g[26000:27500], K)[0])
        reference_counts(ks, K, ref, cache, "fixture", threads=1)                   # X1 has cached positions; X2 has none
        genes = os.path.join(d, "genes.tsv")
        pd.DataFrame([dict(fam="X1", hap="Gar", gid="g1", chrom="C_gar_LG01", start0=25900, end=27600),
                      dict(fam="X1", hap="Mac", gid="m1", chrom="C_mac_LG01", start0=5, end=900)]).to_csv(genes, sep="\t", index=False)
        sources = dict(panels={pid: os.path.join(P["xroot"], pid) for pid in SPANS}, genes_table=genes, extra_cache=[cache])
        parts, states = E.extra_panel_parts(sources, ref, sha, pad=100)
        self.assertEqual(parts["X1|gene_bodies"], [("C_gar_LG01", 25800, 27700)])                       # gene table, +- pad
        self.assertEqual(parts["X2|gene_bodies"], [("C_gar_LG01", 27200, 28900)])                       # no gene row: span of the targets
        self.assertIn("gene table", states["X1"]["gene_bodies"])
        self.assertIn("targets table", states["X2"]["gene_bodies"])
        occ = parts["X1|candidate_word_occurrences_Gar"]
        self.assertEqual(occ, [("C_gar_LG01", 25900, 27600), ("C_gar_LG02", 1900, 2300)])
        self.assertEqual(parts["X2|candidate_word_occurrences_Gar"], [])
        self.assertTrue(states["X2"]["candidate_words"].startswith("NOT AVAILABLE"))
        fai = core.read_fai(ref)
        regs, size, per = E.summarise_parts(dict(parts, other=[("C_gar_LG01", 0, 500)]), {c: v[0] for c, v in fai.items()}, list(fai))
        per = per.set_index("panel")
        self.assertEqual((int(per.loc["X1", "n_regions"]), int(per.loc["X1", "bp"])), (2, 1900 + 400))
        self.assertEqual((int(per.loc["X2", "n_regions"]), int(per.loc["X2", "bp"]), int(per.loc["X2", "bp_candidate_word_occurrences_Gar"])), (1, 1700, 0))
        self.assertEqual(regs, [("C_gar_LG01", 0, 500), ("C_gar_LG01", 25800, 28900), ("C_gar_LG02", 1900, 2300)])
        self.assertEqual(size["X1|gene_bodies"]["bp_merged"], 1900)


if __name__ == "__main__":
    unittest.main()
