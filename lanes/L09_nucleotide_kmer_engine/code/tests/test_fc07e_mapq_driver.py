"""MAPQ intervals pass, driver side (change request of lane L34, 2026-12-01): pilot\\fc07c_cohort_gfc.py options and
pilot\\fc07e_mapq_bins.py (parity = test T4 as the execution step will run it, bins table, region list helper), on the
fixture of mapq_fixture.py. Fake streams only, base-quality threshold 0 only (one worker process per script run; the
threshold 20 is covered by test_fc07e_mapq_bins.py). TESTED, never VALIDATED. No CRAM, no WSL.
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

QS_TEST = (0,)


def setUpModule():
    FX.build([("old", OLD, ("--qs", "0")), ("bins", NEW, ("--mapq-edges", EDGES, "--qs", "0"))])
    W["QS_keep"] = E.QS
    E.QS = QS_TEST


def tearDownModule():
    E.QS = W.get("QS_keep", (0, 20))
    FX.destroy()


def load_driver():
    try:
        import fc07c_cohort_gfc as C
    except Exception as e:  # noqa: BLE001  (the driver imports lane L16's w25_formula from F:)
        raise unittest.SkipTest(f"driver not importable here: {e!r}")
    return C


class TestDriver(unittest.TestCase):
    def setUp(self):
        self.C = load_driver()
        self.keep = (self.C.FISHD, self.C.PANELS, self.C.COHORT_FISHD)

    def tearDown(self):
        self.C.FISHD, self.C.PANELS, self.C.COHORT_FISHD = self.keep

    def test_default_pipeline_text_is_the_text_of_the_cohort_run(self):
        C = self.C
        union, wout, src = r"D:\x\panels\UNION_words.npy", "/mnt/d/x/fish/F1", "cram|F1|fp|samtools view -F 0x900 (WSL)|records=primary|all records"
        for mr in (0, 300000):
            head = f" | head -n {mr}" if mr else ""
            old = (f"export REF_PATH=/nonexistent REF_CACHE=/nonexistent PYTHONDONTWRITEBYTECODE=1; set -o pipefail; "
                   f"samtools view -@6 -F 0x900 -T '{C.REF_WSL}' - 2> '{wout}/samtools_view.err'{head} | cut -f2,5,10,11 | "
                   f"python3 -B -W ignore '{C.GLUE}' --stdin --fish F1 --words '/mnt/d/{union[3:].replace(chr(92), '/')}' --out '{wout}' "
                   f"--qs {','.join(map(str, C.QS))} --source-id '{src}'" + (f" --max-records {mr}" if mr else ""))
            self.assertEqual(C.pipeline_text("F1", r"D:\c\F1.cram", union, wout, src, mr), old)

    def test_interval_and_region_pipeline_text(self):
        C = self.C
        bed = os.path.join(W["tmp"], "r.bed")
        open(bed, "w").write("chrS\t0\t1000\n")
        src = "cram|F1|fp|samtools view -F 0x900 (WSL)|records=primary|all records"
        t = C.pipeline_text("F1", r"D:\c\F1.cram", r"D:\x\UNION_words.npy", "/mnt/d/y/fish/F1", src, 0, EDGES)
        self.assertIn(" --mapq-edges 1,10,20,30,60", t)
        self.assertNotIn("--read-source", t)
        self.assertIn(" - 2> ", t)
        t = C.pipeline_text("F1", r"D:\c\F1.cram", r"D:\x\UNION_words.npy", "/mnt/d/y/fish/F1", src, 0, EDGES, "regions+unmapped", bed)
        self.assertIn("-M -L '" + C.wsl_d(bed) + "' '/mnt/d/c/F1.cram' && ", t)
        self.assertIn("'/mnt/d/c/F1.cram' '*'; }", t)
        self.assertIn("--read-source regions+unmapped", t)
        self.assertIn("|regions+unmapped|bed:r.bed:", t)
        self.assertNotIn("all records", t)

    def test_NEG_new_mode_refused_in_the_cohort_folder_before_anything_runs(self):
        C = self.C
        with self.assertRaises(SystemExit) as e:
            C.cmd_count("FIXFISH", go=True, mapq_edges=EDGES)
        self.assertIn("REFUSED", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            C.cmd_count("FIXFISH", go=True, read_source="regions+unmapped", bed=__file__)
        self.assertIn("REFUSED", str(e.exception))
        for root in (C.OUTD, C.OUTD + os.sep, C.OUTD.lower()):
            with self.assertRaises(SystemExit) as e:
                C.set_out_root(root)
            self.assertIn("REFUSED", str(e.exception))
        self.assertEqual(C.FISHD, self.keep[0])
        with self.assertRaises(SystemExit):          # without --go nothing starts in any mode
            C.cmd_count("FIXFISH", go=False, mapq_edges=EDGES)

    def test_load_counts_rebuilds_the_default_groups_from_an_interval_store(self):
        C = self.C
        C.FISHD = os.path.dirname(W["runs"]["bins"])
        for q in QS_TEST:
            for groups in (["N_lo"], ["N_hi", "D_hi"], ["N_lo", "N_hi", "D_lo", "D_hi"]):
                a = C.load_counts("FIXFISH", q, groups)
                b = sum(arr("old", g, q).astype(np.int64) for g in groups)
                self.assertTrue(np.array_equal(a, b), (q, groups))
        C.FISHD = os.path.dirname(W["runs"]["old"])           # a default store: the names themselves
        self.assertTrue(np.array_equal(C.load_counts("FIXFISH", 0, ["D_lo"]), arr("old", "D_lo", 0)))
        self.assertEqual([p[2] for p in C.policies()][:4], ["all", "ge20", "all", "ge20"])

    def test_fish_done_is_the_checkpoint_of_its_own_mode(self):
        C = self.C
        C.FISHD = os.path.dirname(W["runs"]["bins"])
        self.assertTrue(C.fish_done("FIXFISH", EDGES, "full"))
        self.assertFalse(C.fish_done("NOT_COUNTED", EDGES, "full"))
        with self.assertRaises(SystemExit):
            C.fish_done("FIXFISH", "1,10,20", "full")
        with self.assertRaises(SystemExit):
            C.fish_done("FIXFISH", EDGES, "regions+unmapped")
        part = os.path.join(W["tmp"], "partial", "fish", "FIXFISH")          # a stopped fish: arrays but no DRIVER_OK.json
        shutil.copytree(W["runs"]["bins"], part)
        os.remove(os.path.join(part, "DRIVER_OK.json"))
        C.FISHD = os.path.dirname(part)
        self.assertFalse(C.fish_done("FIXFISH", EDGES, "full"))
        m = meta("bins")
        m["complete"] = False                                                 # a --max-records store with a driver file
        with open(os.path.join(part, "RUN_META.json"), "w") as fh:
            json.dump(m, fh)
        with open(os.path.join(part, "DRIVER_OK.json"), "w") as fh:
            json.dump(dict(wsl_exit=0), fh)
        self.assertFalse(C.fish_done("FIXFISH", EDGES, "full"))

    def _panels(self):
        p = os.path.join(W["tmp"], "panels")
        os.makedirs(p, exist_ok=True)
        np.save(os.path.join(p, "UNION_words.npy"), W["ks"])
        W["roles"].to_pickle(os.path.join(p, "WORD_ROLES.pkl"))
        return p

    def test_cmd_parity_full_route_on_the_stored_two_way_arrays(self):
        C = self.C
        C.PANELS, C.COHORT_FISHD = self._panels(), os.path.dirname(W["runs"]["old"])
        root = os.path.dirname(os.path.dirname(W["runs"]["bins"]))
        out = E.cmd_parity("FIXFISH", root)
        self.assertEqual(out["status"], "PASS", out)
        self.assertTrue(os.path.exists(os.path.join(W["runs"]["bins"], "PARITY_FIXFISH.tsv")))
        C.COHORT_FISHD = os.path.join(W["tmp"], "nowhere")
        self.assertEqual(E.cmd_parity("FIXFISH", root)["status"], "NO_STORED_ARRAYS")

    def test_cmd_bins_writes_the_table_once_and_is_a_checkpoint(self):
        C = self.C
        C.PANELS = self._panels()
        root = os.path.dirname(os.path.dirname(W["runs"]["bins"]))
        p = E.cmd_bins("FIXFISH", root, all_policies=False, normalise=True, force=True)
        T = pd.read_csv(p, sep="\t")
        t0 = os.path.getmtime(p)
        self.assertEqual(E.cmd_bins("FIXFISH", root), p)
        self.assertEqual(os.path.getmtime(p), t0)
        fa = T[(T.word_class == "FA|Gar_words") & (T.min_base_quality == 0) & (T.duplicates == "included")]
        self.assertEqual(sorted(set(fa.mapq_class)), sorted(CLASSES + ["ALL"]))
        self.assertEqual(sorted(set(fa.control_set.dropna())), ["CTRL_BUSCO_subset", "CTRL_genome_unique"])
        for cs, g in fa.groupby("control_set"):
            allrow = g[g.mapq_class == "ALL"].iloc[0]
            self.assertEqual(allrow.status_control_all_classes, "ESTIMATED")
            self.assertAlmostEqual(allrow.abundance_control_same_class, allrow.abundance_control_all_classes, places=9)
            self.assertTrue(0.7 < allrow.abundance_control_all_classes < 1.3, allrow.abundance_control_all_classes)   # planted 1 copy
            part = g[g.mapq_class != "ALL"].abundance_control_all_classes.sum()
            self.assertAlmostEqual(part, allrow.abundance_control_all_classes, places=6)     # the classes add up
        other = T[(T.duplicates == "excluded") & (T.word_class == "FA|Gar_words")]
        self.assertEqual(len(other), len(CLASSES) + 1)
        self.assertTrue(other.abundance_control_all_classes.isna().all())      # default: original policy only


class TestBinsTableAndRegionParity(unittest.TestCase):
    def test_bins_table_sums(self):
        d = W["runs"]["bins"]
        T = E.bins_table(d, W["roles"], "FIXFISH", QS_TEST)
        self.assertEqual(len(T), 1 * 2 * (len(CLASSES) + 1) * W["roles"].word_class.nunique())
        for q in QS_TEST:
            for dup, ds in (("included", "ND"), ("excluded", "N")):
                for wc, g in W["roles"].groupby("word_class"):
                    idx = g.union_index.to_numpy()
                    sub = T[(T.min_base_quality == q) & (T.duplicates == dup) & (T.word_class == wc)].set_index("mapq_class")
                    tot = 0
                    for c in CLASSES:
                        e = sum(int(arr("bins", f"{x}_{c}", q)[idx].sum()) for x in ds)
                        self.assertEqual(int(sub.loc[c, "word_count_sum"]), e, (q, dup, wc, c))
                        tot += e
                    self.assertEqual(int(sub.loc["ALL", "word_count_sum"]), tot)
                    old = sum(int(arr("old", f"{x}_{s}", q)[idx].sum()) for x in ds for s in ("lo", "hi"))
                    self.assertEqual(tot, old)                      # = the stored two-way arrays
                    if tot:
                        self.assertAlmostEqual(float(sub.loc[CLASSES, "share_of_all_classes"].sum()), 1.0, places=12)
        neg = T[T.word_class == "NEG-absent_words"]
        self.assertEqual(int(neg.word_count_sum.sum()), 0)          # NEG- absent words: never seen
        m = meta("bins")
        r = T[(T.min_base_quality == 0) & (T.duplicates == "included") & (T.word_class == "FA|Gar_words")].set_index("mapq_class")
        self.assertEqual(int(r.loc["ALL", "records_in_class"]), m["records"])
        self.assertEqual(int(r.loc["m0", "records_in_class"]), m["group_records"]["N_m0"] + m["group_records"]["D_m0"])

    def test_region_parity_POS_family_kept_NEG_family_that_loses_low_MAPQ_reads(self):
        """Region stream = the full stream without half of the MAPQ < 20 records of family FB (its reads 'placed
        elsewhere') and without the reads outside the regions: FA passes, FB fails on recovery and on the share."""
        keep, n = [], 0
        for r in W["recs"]:
            fl, m, s, q, p = r
            if s == b"*":
                continue
            if 21900 <= p < 24000 and m < 20:
                n += 1
                if n % 2:
                    continue
            if 24000 <= p:            # outside the region list
                continue
            keep.append(r)
        d = os.path.join(W["tmp"], "regions", "fish", "FIXFISH")
        r = run_script(NEW, lines(keep), d, ("--mapq-edges", EDGES, "--read-source", "regions+unmapped", "--qs", "0"))
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertEqual(json.load(open(os.path.join(d, "RUN_META.json")))["read_source"], "regions+unmapped")
        T, failed = E.parity_region(d, W["runs"]["old"], W["roles"], qs=(0,))
        self.assertEqual(failed, ["FB"])
        fam = T[T.unit_type == "family"]
        self.assertEqual(len(fam), 2 * 1 * 2)
        self.assertTrue((fam[fam.unit == "FA"].verdict == "PASS_REGION_MODE").all())
        self.assertTrue((fam[fam.unit == "FA"].recovered >= 0.995).all())
        fb = fam[fam.unit == "FB"]
        self.assertTrue((fb.verdict == "FAIL_FULL_DECODE_FOR_THIS_FAMILY").all())
        self.assertTrue((fb.recovered < 0.995).all())
        self.assertTrue((fb.share_difference > 0.01).all())          # low-MAPQ share biased down = MAPQ >= 20 share up
        self.assertTrue((T.n_words_more_in_regions == 0).all())      # a region stream never holds more than the full decode
        ctl = T[T.unit_type == "control"]
        self.assertTrue((ctl.verdict.str.startswith("reported")).all())
        # NEG- cell of the exact check: a region store is not equal to the stored arrays
        _T2, ok = E.parity_exact(d, W["runs"]["old"], qs=(0,))
        self.assertFalse(ok)
        # POS- cell: a region store that lost nothing (the full store relabelled) passes for both families
        d2 = os.path.join(W["tmp"], "regions_all", "fish", "FIXFISH")
        shutil.copytree(W["runs"]["bins"], d2)
        m = meta("bins")
        m["read_source"] = "regions+unmapped"
        with open(os.path.join(d2, "RUN_META.json"), "w") as fh:
            json.dump(m, fh)
        T, failed = E.parity_region(d2, W["runs"]["old"], W["roles"], QS_TEST)
        self.assertEqual(failed, [])
        self.assertEqual(len(T[T.unit_type == "family"]), 2 * 1 * 2)

    def test_merge_points_equals_a_plain_merge(self):
        rng = np.random.default_rng(5)
        ci = rng.integers(0, 3, 4000)
        pos = np.where(rng.random(4000) < 0.5, rng.integers(0, 200000, 4000), rng.integers(900000, 905000, 4000))
        names = ["c0", "c1", "c2"]
        got = E.merge_points(ci, pos, names, 31, 1000)
        exp = []
        for c in range(3):
            iv = sorted((max(0, int(p) - 1000), int(p) + 31 + 1000) for p in pos[ci == c])
            cur = None
            for s, e in iv:
                if cur is not None and s <= cur[2]:
                    cur[2] = max(cur[2], e)
                else:
                    cur = [names[c], s, e]
                    exp.append(cur)
        self.assertEqual(got, [tuple(x) for x in exp])


if __name__ == "__main__":
    unittest.main()
