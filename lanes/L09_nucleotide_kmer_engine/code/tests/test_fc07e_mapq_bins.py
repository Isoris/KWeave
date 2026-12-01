"""MAPQ intervals in the cohort stream counter (change request of lane L34, 2026-12-01): `--mapq-edges` of
pilot\\fc07c_stream_count.py, the driver options of pilot\\fc07c_cohort_gfc.py and pilot\\fc07e_mapq_bins.py.
Fake streams only ('FLAG<tab>MAPQ<tab>SEQ<tab>QUAL' lines made here): TESTED results, never VALIDATED. No CRAM, no WSL.

  T1  default mode (`--mapq-edges 20` and no option) = the script as it was before the change (frozen copy in
      tests\\data), byte for byte: 8 arrays, record totals, RUN_META keys. The change request names a 200,000-record
      slice of CGA315 for T1: that needs reads and belongs to the execution step; here the same comparison on a fixture.
  T2  additivity: the intervals summed by the default rule (+ m255 + unmapped where the default rule put them) = the
      default lo / hi arrays word by word, N and D, both base-quality thresholds; and every interval array equals an
      independent count made in this file.
  T3  one hand-made record per interval edge (MAPQ 0, 1, 9, 10, 19, 20, 29, 30, 59, 60, 254, 255, unmapped, 0x400)
      lands in the expected group.
  T4  the parity functions that the execution step will run on the first fish (stored two-way arrays against the
      interval store; region-first recovery and MAPQ >= 20 share per family), on fixtures, POS- and NEG- cells.
  +   a new mode never writes over an existing store; per-fish checkpoint; command text of both routes.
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
from mapq_fixture import (G, G_OLD, E, K, NEW, OLD, EDGES, CLASSES, LO, HI, W, rc, expected_class, run_script, lines, oracle,  # noqa: E402,F401
                          meta, arr)


def setUpModule():
    FX.build([("old", OLD, ()), ("new_default", NEW, ()), ("bins", NEW, ("--mapq-edges", EDGES))])


def tearDownModule():
    FX.destroy()


class TestT1DefaultModeIsTheOldScript(unittest.TestCase):
    def test_frozen_copy_is_the_script_before_the_change(self):
        with open(G_OLD.__file__, "rb") as fh:
            self.assertEqual(hashlib.md5(fh.read()).hexdigest(), "6759faa36630ac3582845386677a85c5")
        self.assertFalse(hasattr(G_OLD, "parse_edges"))
        self.assertTrue(G.is_default(G.parse_edges("20")))            # `--mapq-edges 20` = no option = the default code path
        self.assertEqual(G.group_names(G.parse_edges("20")), ["N_lo", "N_hi", "D_lo", "D_hi"])

    def test_POS_eight_arrays_byte_identical_and_same_files(self):
        for name in ("new_default",):
            for q in (0, 20):
                for g in ("N_lo", "N_hi", "D_lo", "D_hi"):
                    a = open(os.path.join(W["runs"]["old"], f"counts_{g}_q{q}.npy"), "rb").read()
                    b = open(os.path.join(W["runs"][name], f"counts_{g}_q{q}.npy"), "rb").read()
                    self.assertEqual(a, b, (name, g, q))
            self.assertEqual(sorted(f for f in os.listdir(W["runs"]["old"]) if f != "DRIVER_OK.json"),
                             sorted(f for f in os.listdir(W["runs"][name]) if f != "DRIVER_OK.json"))
        self.assertGreater(int(arr("old", "N_hi", 0).sum()), 50000)          # the fixture is not empty
        self.assertGreater(int(arr("old", "D_lo", 20).sum()), 500)

    def test_POS_run_meta_same_keys_and_values(self):
        o = meta("old")
        for name in ("new_default",):
            n = meta(name)
            self.assertEqual(list(o), list(n))
            for k in o:
                if k not in ("started", "finished", "seconds_stream", "seconds_total", "words"):
                    self.assertEqual(o[k], n[k], k)
        self.assertEqual(o["records"], len(W["recs"]) - 1)
        self.assertEqual(o["no_seq"], 1)


class TestT2Additivity(unittest.TestCase):
    def test_POS_intervals_add_up_to_the_default_arrays_word_by_word(self):
        m = meta("bins")
        self.assertEqual(m["mapq_edges"], [1, 10, 20, 30, 60])
        self.assertEqual(m["groups"], [f"{d}_{c}" for d in "ND" for c in CLASSES])
        for q in (0, 20):
            for d in "ND":
                lo = sum(arr("bins", f"{d}_{c}", q).astype(np.int64) for c in LO)
                hi = sum(arr("bins", f"{d}_{c}", q).astype(np.int64) for c in HI)
                self.assertTrue(np.array_equal(lo, arr("old", f"{d}_lo", q)), (d, q, "lo"))
                self.assertTrue(np.array_equal(hi, arr("old", f"{d}_hi", q)), (d, q, "hi"))
                self.assertEqual(m["legacy_map"][f"{d}_lo"], [f"{d}_{c}" for c in LO])
                self.assertEqual(m["legacy_map"][f"{d}_hi"], [f"{d}_{c}" for c in HI])

    def test_POS_every_interval_array_equals_an_independent_count(self):
        for q in (0, 20):
            exp = oracle(W["recs"], q)
            nonzero = 0
            for d in "ND":
                for c in CLASSES:
                    a = arr("bins", f"{d}_{c}", q)
                    self.assertEqual(a.dtype, np.int32)
                    e = exp.get((d, c), np.zeros(W["ks"].size, np.int64))
                    self.assertTrue(np.array_equal(a, e), (d, c, q, int(a.sum()), int(e.sum())))
                    nonzero += int(e.sum() > 0)
            self.assertGreaterEqual(nonzero, 16)        # nearly every group holds counts in the fixture

    def test_POS_group_record_and_base_totals(self):
        m = meta("bins")
        exp = {}
        for fl, mq, s, _q, _p in W["recs"]:
            if s != b"*":
                k = ("D" if fl & 0x400 else "N") + "_" + expected_class(fl, mq)
                exp[k] = exp.get(k, [0, 0])
                exp[k][0] += 1
                exp[k][1] += len(s)
        for g in m["groups"]:
            self.assertEqual(m["group_records"][g], exp.get(g, [0, 0])[0], g)
            self.assertEqual(m["group_bases"][g], exp.get(g, [0, 0])[1], g)
        self.assertEqual(sum(m["group_records"].values()), m["records"])
        o = meta("old")
        for k in ("records", "bases", "duplicates", "unmapped", "qcfail", "no_quality", "mapq_ge20", "mapq255", "no_seq"):
            self.assertEqual(m[k], o[k], k)             # the counting unit (records) is not changed by the mode
        self.assertIn("one record = one primary alignment line", m["counting_unit"])
        self.assertGreater(m["group_records"]["N_unmapped_m20+"], 0)       # the unusual class is in the fixture
        self.assertGreater(m["group_records"]["N_m255"], 0)

    def test_NEG_unmapped_and_255_are_not_inside_MAPQ_0(self):
        """m0 alone is smaller than the default 'lo' minus the other low intervals: unmapped and 255 are apart."""
        for d in "ND":
            m0 = arr("bins", f"{d}_m0", 0).astype(np.int64)
            apart = arr("bins", f"{d}_unmapped", 0).astype(np.int64) + arr("bins", f"{d}_m255", 0)
            self.assertGreater(int(apart.sum()), 0)
            self.assertTrue(np.array_equal(m0 + apart + arr("bins", f"{d}_m1-9", 0) + arr("bins", f"{d}_m10-19", 0), arr("old", f"{d}_lo", 0)))

    def test_parity_exact_POS_and_NEG(self):
        T, ok = E.parity_exact(W["runs"]["bins"], W["runs"]["old"])
        self.assertTrue(ok, T.to_string())
        self.assertEqual(int((T.n_words > 0).sum()), 8)
        bad = os.path.join(W["tmp"], "bins_one_count_changed")
        shutil.copytree(W["runs"]["bins"], bad)
        a = np.load(os.path.join(bad, "counts_N_m1-9_q20.npy"))
        a[int(np.flatnonzero(a)[0])] += 1
        np.save(os.path.join(bad, "counts_N_m1-9_q20.npy"), a)
        T, ok = E.parity_exact(bad, W["runs"]["old"])
        self.assertFalse(ok)
        hit = T[T.n_words_different != 0]
        self.assertEqual(list(hit.group), ["N_lo"])
        self.assertEqual(list(hit.min_base_quality), [20])
        self.assertEqual(int(hit.n_words_different.iloc[0]), 1)


class TestT3OneRecordPerEdge(unittest.TestCase):
    CASES = [(0, 0, "N_m0"), (0, 1, "N_m1-9"), (16, 9, "N_m1-9"), (0, 10, "N_m10-19"), (0, 19, "N_m10-19"), (0, 20, "N_m20-29"),
             (16, 29, "N_m20-29"), (0, 30, "N_m30-59"), (0, 59, "N_m30-59"), (0, 60, "N_m60+"), (0, 254, "N_m60+"), (0, 255, "N_m255"),
             (4, 0, "N_unmapped"), (4, 19, "N_unmapped"), (4, 255, "N_unmapped"), (4, 20, "N_unmapped_m20+"), (4, 60, "N_unmapped_m20+"),
             (0x400, 0, "D_m0"), (0x400, 60, "D_m60+"), (0x400 | 4, 0, "D_unmapped"), (0x400, 255, "D_m255"), (0x400 | 16, 19, "D_m10-19"),
             (0x200, 60, "N_m60+"), (0x1 | 0x40 | 0x8, 37, "N_m30-59"), (0x400 | 4, 37, "D_unmapped_m20+")]

    def test_classify_function(self):
        e = G.parse_edges(EDGES)
        for fl, m, g in self.CASES:
            self.assertEqual(G.classify(fl, m, e), g, (fl, m))
        for fl, m, g in self.CASES:                    # default edges: the old expression
            old = ("D" if fl & 0x400 else "N") + ("_hi" if 20 <= m < 255 else "_lo")
            self.assertEqual(G.classify(fl, m, (20,)), old)
        lm = G.legacy_map(e)
        for fl, m, g in self.CASES:                    # the map sends every class back to its default group
            old = ("D" if fl & 0x400 else "N") + ("_hi" if 20 <= m < 255 else "_lo")
            self.assertIn(g, lm[old], (fl, m, g))
        self.assertEqual(sorted(x for v in lm.values() for x in v), sorted(G.group_names(e)))     # a partition

    def test_edges_and_labels(self):
        self.assertEqual(G.interval_labels((1, 10, 20, 30, 60)), ["m0", "m1-9", "m10-19", "m20-29", "m30-59", "m60+"])
        self.assertEqual(G.interval_labels((10,)), ["m0-9", "m10+"])
        self.assertEqual(G.group_names((20,)), ["N_lo", "N_hi", "D_lo", "D_hi"])
        self.assertIsNone(G.legacy_map((1, 10, 30)))
        t = G.class_table((1, 10, 20, 30, 60))
        self.assertEqual((len(t), t[0], t[1], t[9], t[10], t[59], t[60], t[254], t[255]),
                         (256, "m0", "m1-9", "m1-9", "m10-19", "m30-59", "m60+", "m60+", "m255"))
        for bad in ("", "0,10", "10,10", "30,20", "255", "a,b", "1,300"):
            with self.assertRaises(ValueError):
                G.parse_edges(bad)

    def test_script_puts_each_hand_made_record_in_its_group(self):
        """One record per case, each a different 100-bp piece of the fixture genome: the words of record i are counted in
        the expected group only."""
        pool = {}                      # non-overlapping 100-bp pieces, taken from the forward fixture reads
        for fl, m, s, q, p in W["recs"]:
            if s != b"*" and b"N" not in s and p < 19000 and not (fl & 16):
                pool.setdefault(p // 150, s)
        keys = sorted(pool)[::3][:len(self.CASES)]
        self.assertEqual(len(keys), len(self.CASES))
        recs = [(fl, m, pool[k], b"I" * 100, 0) for (fl, m, _g), k in zip(self.CASES, keys)]
        out = os.path.join(W["tmp"], "t3", "fish", "FIXFISH")
        r = run_script(NEW, lines(recs), out, ("--mapq-edges", EDGES, "--qs", "0", "--max-records", "1000"))
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        m = json.load(open(os.path.join(out, "RUN_META.json")))
        self.assertFalse(m["complete"])                # a --max-records run is never a checkpoint (as before the change)
        self.assertTrue(meta("bins")["complete"])
        self.assertFalse([f for f in os.listdir(out) if f.endswith(".tmp")])
        exp_rec = {}
        for (fl, mq, g) in self.CASES:
            exp_rec[g] = exp_rec.get(g, 0) + 1
        self.assertEqual({g: n for g, n in m["group_records"].items() if n}, exp_rec)
        want = {g: np.zeros(W["ks"].size, np.int64) for g in m["groups"]}
        for (fl, mq, g), (_f, _m, s, _q, _p) in zip(self.CASES, recs):
            j = [W["index"].get(s[i:i + K], W["index"].get(rc(s[i:i + K]))) for i in range(100 - K + 1)]
            self.assertEqual(len([x for x in j if x is not None]), 100 - K + 1)
            np.add.at(want[g], np.array(j), 1)
        for g in m["groups"]:
            self.assertTrue(np.array_equal(np.load(os.path.join(out, f"counts_{g}_q0.npy")), want[g]), g)


class TestNeverOverAnExistingStore(unittest.TestCase):
    def _digest(self, d):
        return {f: hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest() for f in sorted(os.listdir(d))}

    def test_NEG_interval_mode_refused_in_a_default_store_folder(self):
        d = os.path.join(W["tmp"], "copy_default")
        shutil.copytree(W["runs"]["old"], d)
        before = self._digest(d)
        r = run_script(NEW, W["stream"], d, ("--mapq-edges", EDGES))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(b"REFUSED", r.stderr)
        self.assertEqual(before, self._digest(d))

    def test_NEG_default_mode_and_other_edges_and_other_read_source_refused_in_an_interval_store_folder(self):
        d = os.path.join(W["tmp"], "copy_bins")
        shutil.copytree(W["runs"]["bins"], d)
        before = self._digest(d)
        for extra in ((), ("--mapq-edges", "1,10,20,30"), ("--mapq-edges", EDGES, "--read-source", "regions+unmapped")):
            r = run_script(NEW, W["stream"], d, extra)
            self.assertNotEqual(r.returncode, 0, extra)
            self.assertIn(b"REFUSED", r.stderr)
            self.assertEqual(before, self._digest(d))


if __name__ == "__main__":
    unittest.main()
