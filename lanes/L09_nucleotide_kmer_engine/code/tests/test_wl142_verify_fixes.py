"""WL142 verify round (18 Dec 2026): the planted inputs of the independent verifier, turned into tests (fixes 1-7)."""
import hashlib
import os
import random
import sys
import tempfile
import unittest

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import nkmer  # noqa: E402
from nkmer import gate_run as GR, followup_pass as FP, membership as MB, cramsource as CS  # noqa: E402

SHA = "a" * 64
BIND = dict(panel_reference_sha256=SHA, approved_reference_sha256=SHA, assembly_version="planted_v1")
COLS = ["control_id", "status", "where", "summary", "reason", "result", "n_cells", "cells", "target"]


def ledger(tmp, name, sample=True, sample_value="F1", cells="cell1: 0.99 PASS", result="PASS", extra=None, status="RUN"):
    rows = []
    for i in range(1, 11):
        r = dict(control_id=f"C{i:02d}", status=status, where=f"F:/evidence/run_C{i:02d}.tsv", summary="stored", reason="",
                 result=result, n_cells=1, cells=cells, target="T1")
        if sample:
            r["sample"] = sample_value
        r.update(extra or {})
        rows.append(r)
    p = os.path.join(tmp, name)
    pd.DataFrame(rows).to_csv(p, sep="\t", index=False)
    return p


def call(tmp, led, **kw):
    G, _ = GR.gate_from_stored("F1", os.path.join(tmp, "g"), targets=["T1"], reference_binding=BIND, log=None, ledger=led,
                               carry="C01-C10", **kw)
    return G


class TestGateLedger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_fix1_ledger_without_sample_column_refused(self):
        with self.assertRaises(GR.GateInputError):
            call(self.tmp, ledger(self.tmp, "a.tsv", sample=False))

    def test_fix1_ledger_with_empty_sample_refused(self):
        with self.assertRaises(GR.GateInputError):
            call(self.tmp, ledger(self.tmp, "b.tsv", sample_value=""))

    def test_fix1_ledger_of_another_fish_not_carried(self):
        G = call(self.tmp, ledger(self.tmp, "c.tsv", sample_value="F2"))
        self.assertTrue((G[G.control_id == "C01"].gate_state == "FAIL_MISSING").all())
        self.assertEqual(G.call_gate.iloc[0], "FAIL")

    def test_fix2_ledger_of_another_run_refused(self):
        led = ledger(self.tmp, "d.tsv", extra=dict(run_id="RUN_OTHER", panel_md5="0" * 32))
        with self.assertRaises(GR.GateInputError):
            call(self.tmp, led, bind_columns=dict(run_id="RUN_THIS", panel_md5="f" * 32))
        with self.assertRaises(GR.GateInputError):         # bound ledger, unbound call
            call(self.tmp, led)
        G = call(self.tmp, led, bind_columns=dict(run_id="RUN_THIS", panel_md5="f" * 32),
                 ledger_equivalence={"run_id": "same reads, rerun id (planted)", "panel_md5": "same words (planted)"})
        self.assertTrue((G[G.control_id == "C01"].status == "RUN").all())

    def test_fix2_same_run_accepted(self):
        led = ledger(self.tmp, "e.tsv", extra=dict(run_id="RUN_THIS"))
        G = call(self.tmp, led, bind_columns=dict(run_id="RUN_THIS"))
        self.assertTrue((G[G.control_id == "C03"].gate_state == "PASS").all())

    def test_fix3_carried_pass_with_failing_cells_is_fail(self):
        G = call(self.tmp, ledger(self.tmp, "f.tsv", cells="cell1: 0.01 FAIL"),
                 not_tested={"C11-C19": "not run (planted)"}, allow_not_tested={"C11-C19": "allow (planted)"})
        for c in ("C03", "C04", "C05"):
            r = G[G.control_id == c].iloc[0]
            self.assertEqual(r.gate_state, "FAIL_RULE", c)
            self.assertIn("disagrees", r.reason)
        self.assertEqual(G.call_gate.iloc[0], "FAIL")

    def test_fix3_rule_control_without_cell_verdicts_is_fail(self):
        G = call(self.tmp, ledger(self.tmp, "g.tsv", cells=""))
        self.assertEqual(G[G.control_id == "C03"].gate_state.iloc[0], "FAIL_RULE")

    def test_fix5_all_declared_and_allowed_is_not_pass(self):
        G, _ = GR.gate_from_stored("F1", os.path.join(self.tmp, "h"), targets=["T1"], reference_binding=BIND, log=None,
                                   not_tested={"C01-C19": "not run (planted)"}, allow_not_tested={"C01-C19": "allow (planted)"})
        self.assertEqual(G.call_gate.iloc[0], "FAIL")
        self.assertEqual(G.call_note.iloc[0], "NOT_ASSESSED (no control run)")

    def test_fix5_minimum_controls_must_run(self):
        led = ledger(self.tmp, "i.tsv")
        G = GR.gate_from_stored("F1", os.path.join(self.tmp, "i"), targets=["T1"], reference_binding=BIND, log=None, ledger=led,
                                carry="C01-C02,C06-C10", not_tested={"C03-C05,C11-C19": "not run (planted)"},
                                allow_not_tested={"C03-C05,C11-C19": "allow (planted)"})[0]
        self.assertEqual(G.call_gate.iloc[0], "FAIL")
        self.assertIn("MINIMUM_CONTROLS_NOT_RUN", G.call_note.iloc[0])

    def test_fix5_full_pass_still_possible(self):
        G = call(self.tmp, ledger(self.tmp, "j.tsv"), not_tested={"C11-C19": "not run (planted)"},
                 allow_not_tested={"C11-C19": "allow (planted)"})
        self.assertEqual(G.call_gate.iloc[0], "PASS")


class TestMembership(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = os.path.join(self.tmp, "membership.tsv")
        pd.DataFrame(dict(copy_id=["c1", "c2"], family_id=["F_A", "F_B"])).to_csv(self.mem, sep="\t", index=False)
        self.src = os.path.join(self.tmp, "orthology_run.tsv")
        open(self.src, "w").write("run\n")

    def md5(self, p):
        return hashlib.md5(open(p, "rb").read()).hexdigest()

    def registry(self, ref):
        p = os.path.join(self.tmp, "registry.tsv")
        pd.DataFrame([dict(path=self.mem, md5=self.md5(self.mem), copy_column="copy_id", family_column="family_id",
                           id_space="planted copy ids", membership_basis="gene tree / orthology (planted)",
                           method_reference=f"{ref} {self.md5(ref)}")]).to_csv(p, sep="\t", index=False)
        return p

    def test_fix6_circular_method_reference_refused(self):
        with self.assertRaises(ValueError):
            MB.load_family_membership(self.mem, registry=self.registry(self.mem))

    def test_fix6_registry_pinned(self):
        reg = self.registry(self.src)
        t = MB.load_family_membership(self.mem, registry=reg)
        self.assertEqual(t.attrs["registry_md5"], self.md5(reg))
        self.assertFalse(t.attrs["registry_pinned"])
        MB.load_family_membership(self.mem, registry=reg, registry_md5=self.md5(reg))
        with self.assertRaises(ValueError):
            MB.load_family_membership(self.mem, registry=reg, registry_md5="0" * 32)


class TestCramM5(unittest.TestCase):
    def test_fix7_same_names_lengths_other_m5_refused(self):
        tmp = tempfile.mkdtemp()
        ref = os.path.join(tmp, "ref.fa")
        seq = "ACGT" * 25
        open(ref, "w", newline="\n").write(">c1\n" + seq + "\n")
        open(ref + ".fai", "w", newline="\n").write("c1\t100\t4\t100\t101\n")
        good = hashlib.md5(seq.encode()).hexdigest()
        hdr = "@HD\tVN:1.6\n@SQ\tSN:c1\tLN:100\tM5:%s\n"
        self.assertEqual(CS.check_header_against_fai(hdr % good, ref)["n_M5_checked"], 1)
        with self.assertRaises(CS.ReferenceMismatchError):
            CS.check_header_against_fai(hdr % ("0" * 32), ref)


class TestFollowupEmptyReads(unittest.TestCase):
    def test_fix4_empty_read_file_is_not_followed(self):
        tmp = tempfile.mkdtemp()
        rnd = random.Random(7)
        seq = "".join(rnd.choice("ACGT") for _ in range(20_000))
        ref = os.path.join(tmp, "ref.fa")
        open(ref, "w", newline="\n").write(">c1\n" + "\n".join(seq[i:i + 60] for i in range(0, len(seq), 60)) + "\n")
        open(ref + ".fai", "w", newline="\n").write("c1\t%d\t4\t60\t61\n" % len(seq))
        T = pd.DataFrame([dict(target="T1", contig="c1", start0=9_000, end=11_000)])

        def reads(name, n):
            p = os.path.join(tmp, name + ".fa")
            with open(p, "w", newline="\n") as o:
                for i in range(n):
                    s = rnd.randrange(0, len(seq) - 150)
                    o.write(">r%d\n%s\n" % (i, seq[s:s + 150]))
            return p
        empty = os.path.join(tmp, "F3_empty.fq")
        open(empty, "w").close()
        fish = {f: reads(f, 1500) for f in ("F4", "F5", "F6")}
        S = pd.DataFrame([dict(sample=f, target="T1", result_state="NOT_FOUND" if f in ("F3", "F7") else "PRESENT",
                               dosage_estimate=0.0 if f in ("F3", "F7") else 1.0, control_depth=2.0 if f == "F7" else 10.0)
                          for f in ("F3", "F4", "F5", "F6", "F7")])
        pol = nkmer.ReadPolicy(0, nkmer.Settings().drop_flags, True, "both")
        src = {f: (lambda fs=[p], s_=f: iter(nkmer.FastxSource(fs, sample=s_, policy=pol))) for f, p in fish.items()}
        src["F3"] = (lambda fs=[empty], s_="F3": iter(nkmer.FastxSource(fs, sample=s_, policy=pol)))
        src["F7"] = (lambda fs=[fish["F4"]], s_="F7": iter(nkmer.FastxSource(fs, sample=s_, policy=pol)))
        out = FP.run_followup(S, T, ref, src, os.path.join(tmp, "fu"), pad=6_000, step=200, per_tile=3, threads=1,
                              max_flagged_share=None, log=None)
        nf = out["not_followed"]
        r3 = nf[nf["sample"] == "F3"]
        self.assertTrue(len(r3) and r3.reason.str.contains("no reads").all())
        r7 = nf[nf["sample"] == "F7"]
        self.assertTrue(len(r7) and r7.reason.str.contains("NOT_TESTABLE").all())
        iv = out["intervals"]
        if len(iv):
            self.assertFalse(iv["sample"].isin(["F3", "F7"]).any())


if __name__ == "__main__":
    unittest.main()
