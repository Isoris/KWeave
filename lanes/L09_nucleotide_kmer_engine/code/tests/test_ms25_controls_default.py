"""WL142 MS25: controls that run by default (planted POS / NEG cases).

POS-gcbias fish: GC-matched default recovers the GC-rich unit; --no-gc-match is written into every row and the plan.
NEG split off 1, NEG- absent words seen, an array target with off-locus words, a switch without a reason, a table
without single-copy controls, and the gate reading a control plan (NOT_RUN never passes, never allow-listed)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import nkmer_cli  # noqa: E402
from kweave_measure import controls as CT  # noqa: E402
from nkmer import gate_run as GR  # noqa: E402

SHA = "a" * 64
BIND = dict(panel_reference_sha256=SHA, approved_reference_sha256=SHA, assembly_version="planted_v1")


def _targets(rows):
    return pd.DataFrame(rows, columns=["target_id", "target_type", "target_class", "control_set"])


# ------------------------------------------------------------------------------------------------ plan
def test_POS_plan_two_control_sets_runs_C01_and_adds_neg_absent():
    t = _targets([("g1", "gene", "FAM", ""), ("c1", "control", "SINGLE_COPY", "S1"), ("c2", "control", "SINGLE_COPY", "S2")])
    plan, errors, actions = CT.plan_default_controls(t)
    st = dict(zip(plan.control_id, plan.state))
    assert not errors and st["C01"] == CT.RUN and st["C05"] == CT.RUN and actions == ["add_neg_absent"]
    assert st["C20"] == CT.NOT_APPLICABLE and st["C15"] == CT.NOT_APPLICABLE      # no array, one copy per class


def test_NEG_no_single_copy_controls_is_an_error_unless_switched_off_with_reason():
    t = _targets([("g1", "gene", "FAM", "")])
    _, errors, _ = CT.plan_default_controls(t)
    assert errors and "SINGLE_COPY" in errors[0]
    plan, errors, _ = CT.plan_default_controls(t, {"C01": "planted: no controls"})
    assert not errors and plan.set_index("control_id").loc["C01", "reason"].startswith("switched off by the user")
    with pytest.raises(ValueError, match="reason"):
        CT.parse_switches(["C01"])
    with pytest.raises(ValueError, match="reason"):
        CT.parse_switches(["C01= "])


def test_NEG_one_control_set_is_C01_NOT_RUN_and_header_says_experimental():
    t = _targets([("g1", "gene", "FAM", ""), ("c1", "control", "SINGLE_COPY", "S1")])
    plan, errors, _ = CT.plan_default_controls(t)
    assert not errors and plan.set_index("control_id").loc["C01", "state"] == CT.NOT_RUN
    h = CT.plan_header(plan)
    assert any("C01 NOT_RUN" in l for l in h) and any("[EXPERIMENTAL]" in l for l in h)
    assert "C01" in CT.not_tested_for_gate(plan)


def test_POS_array_target_without_multicopy_controls_C20_NOT_RUN_and_C21_C25_run():
    t = _targets([("u1", "repeat_unit", "5S", ""), ("u2", "repeat_unit", "5S", ""), ("c1", "control", "SINGLE_COPY", "S1"),
                  ("c2", "control", "SINGLE_COPY", "S2")])
    plan, _, _ = CT.plan_default_controls(t)
    st = dict(zip(plan.control_id, plan.state))
    assert st["C20"] == CT.NOT_RUN and all(st[c] == CT.RUN for c in ("C21", "C22", "C23", "C24", "C25"))
    assert st["C15"] == CT.RUN                                                    # two copies of one class
    t2 = pd.concat([t, _targets([("m1", "control", "MULTI_COPY_CONTROL", "")])])
    assert dict(zip(*CT.plan_default_controls(t2)[0][["control_id", "state"]].T.values))["C20"] == CT.RUN
    # a user-declared array class
    t3 = _targets([("x", "gene", "TANDEM_X", ""), ("c1", "control", "SINGLE_COPY", "S1"), ("c2", "control", "SINGLE_COPY", "S2")])
    st3 = dict(zip(*CT.plan_default_controls(t3, array_classes=("TANDEM_X",))[0][["control_id", "state"]].T.values))
    assert st3["C21"] == CT.RUN


def test_POS_off_locus_words_are_dropped_and_recorded():
    w = pd.DataFrame(dict(word=["w1", "w2", "w3", "w4"], target=["u", "u", "u", "u"], n_in_locus=[5, 5, 5, 5],
                          n_off_locus=[0, 2, 0, 1]))
    kept, dropped, summ = CT.off_locus_words(w)
    assert list(kept.word) == ["w1", "w3"] and set(dropped.word) == {"w2", "w4"}
    assert summ.n_dropped_off_locus.iloc[0] == 2 and summ.share_dropped.iloc[0] == 0.5


def test_NEG_split_off_1_is_flagged_and_a_clean_split_is_not():
    rng = np.random.default_rng(1)
    words = [f"w{i}" for i in range(400)]
    exp = np.full(400, 20.0)
    clean = pd.DataFrame(dict(word=words, count=rng.poisson(20, 400), expected=exp))
    r = CT.neg_split(clean)
    assert r.within_tolerance.all()
    bad = clean.copy()
    part = CT.neg_split(bad).part      # same keyed split: double the counts of part 1
    key = [int(__import__("hashlib").sha256(f"20261218|{x}".encode()).hexdigest()[:8], 16) % 2 for x in words]
    bad["count"] = np.where(np.array(key) == 0, bad["count"] * 2, bad["count"])
    rb = CT.neg_split(bad)
    assert not rb.within_tolerance.any() and abs(rb.ratio.iloc[0] - 2) < 0.2 and len(part) == 2


def test_NEG_absent_words_seen_fail_the_rule_and_unseen_pass():
    assert CT.neg_absent_share(np.zeros(100))["within_rule"] is True
    seen = np.r_[np.ones(20), np.zeros(80)]
    r = CT.neg_absent_share(seen)
    assert r["within_rule"] is False and abs(r["share_seen"] - 0.2) < 1e-9
    assert CT.neg_absent_share([])["state"] == CT.NOT_RUN


def test_POS_mask_check_and_context_separability():
    assert CT.mask_checks(10, 10, 0, 1000)["pos_all_masked"] and CT.mask_checks(9, 10, 50, 1000)["neg_within_rule"] is False
    c = CT.context_separability({"u": {"a", "b", "c", "d"}}, {"u": {"c", "d", "e"}})
    assert c.n_shared_with_context.iloc[0] == 2 and c.n_separable_words.iloc[0] == 2


def test_POS_add_neg_absent_writes_rows_and_fasta(tmp_path):
    t = tmp_path / "t.tsv"
    _targets([("g1", "gene", "FAM", "")]).to_csv(t, sep="\t", index=False)
    pt, pf, s = CT.add_neg_absent(str(t), None, str(tmp_path / "o"), n=5, length=60)
    T = pd.read_csv(pt, sep="\t", comment="#", dtype=str)
    assert (T.target_class == "NEGATIVE").sum() == 5 and open(pf).read().count(">") == 5 and "default_rng" in s
    # reproducible: the same seed gives the same sequences
    assert CT.neg_absent_sequences(3, 50) == CT.neg_absent_sequences(3, 50)


# ------------------------------------------------------------------------------------------------ dosage / gate wiring
@pytest.fixture(scope="module")
def gcfish(tmp_path_factory):
    from nkmer import fixture
    d = str(tmp_path_factory.mktemp("gc"))
    fx = fixture.build_fixture(os.path.join(d, "fixture"))
    fq = fixture.write_reads_fastq(fx, "POS-gcbias", os.path.join(d, "POS-gcbias.fastq.gz"))
    return d, fx, fq


def _base(d, fx, fq, out):
    return ["dosage", "--targets", fx.targets_tsv, "--targets-fasta", fx.targets_fasta, "--reference", fx.reference,
            "--exclude-fasta", fx.exclude_fasta, "--exclude-bed", fx.exclude_bed, "--cache-dir", os.path.join(d, "cache"),
            "--reads", f"POS-gcbias={fq}", "--assembly-version", "fixture", "--no-states", "--out", out]


def test_POS_gc_biased_fish_default_gc_match_and_no_gc_match_in_every_row(gcfish):
    d, fx, fq = gcfish
    a, b = os.path.join(d, "default"), os.path.join(d, "nogc")
    assert nkmer_cli.main(_base(d, fx, fq, a)) == 0
    assert nkmer_cli.main(_base(d, fx, fq, b) + ["--no-gc-match"]) == 0
    ea = pd.read_csv(os.path.join(a, "sample_copy_estimates.tsv"), sep="\t")
    eb = pd.read_csv(os.path.join(b, "sample_copy_estimates.tsv"), sep="\t")
    h = lambda e: float(e[(e.level == "family") & (e.group == "H")].estimate.iloc[0])
    assert abs(h(ea) - 3) / 3 <= 0.20 and abs(h(eb) - 3) / 3 > 0.5           # fixture truth: 3 H units
    assert ea.normalisation.str.startswith("GC-matched").all()
    assert eb.normalisation.str.contains("--no-gc-match").all() and eb.controls_maturity.str.contains("EXPERIMENTAL").all()
    pb = pd.read_csv(os.path.join(b, "CONTROL_PLAN.tsv"), sep="\t", comment="#")
    assert "no-gc-match" in pb.set_index("control_id").loc["C01", "reason"]
    assert "C01 NOT_RUN" in open(os.path.join(b, "CONTROL_PLAN.tsv")).read()
    assert "C01" in eb.default_controls_not_run.iloc[0]


def test_NEG_dosage_refuses_a_table_without_controls(gcfish, tmp_path):
    d, fx, fq = gcfish
    T = pd.read_csv(fx.targets_tsv, sep="\t", comment="#", dtype=str)
    p = tmp_path / "noctl.tsv"
    T[T.target_class != "SINGLE_COPY"].to_csv(p, sep="\t", index=False)
    args = _base(d, fx, fq, str(tmp_path / "o"))
    args[args.index("--targets") + 1] = str(p)
    with pytest.raises(SystemExit, match="SINGLE_COPY"):
        nkmer_cli.main(args)
    with pytest.raises(SystemExit, match="reason"):
        nkmer_cli.main(args + ["--no-control", "C01"])


def test_POS_gate_reads_the_plan_NOT_RUN_never_passes_nor_allow_listed(tmp_path, capsys):
    t = _targets([("g1", "gene", "FAM", ""), ("c1", "control", "SINGLE_COPY", "S1")])
    plan, _, _ = CT.plan_default_controls(t)
    pp = tmp_path / "CONTROL_PLAN.tsv"
    plan.to_csv(pp, sep="\t", index=False)
    nkmer_cli.main(["gate", "--sample", "F1", "--target", "T1", "--control-plan", str(pp), "--allow-not-tested",
                    "C01=planted allow", "--panel-reference-sha256", SHA, "--approved-reference-sha256", SHA,
                    "--assembly-version", "planted_v1", "--out", str(tmp_path / "g")])
    assert "allow-list ignored" in capsys.readouterr().out
    G = pd.read_csv(tmp_path / "g" / "gate_C01_C19.tsv", sep="\t", comment="#")
    r = G[G.control_id == "C01"].iloc[0]
    assert r.gate_state == "FAIL_NOT_TESTED" and "default control NOT_RUN" in str(r.reason)
    assert (G.call_gate == "FAIL").all()
