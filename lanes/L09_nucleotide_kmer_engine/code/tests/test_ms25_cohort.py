"""WL142 MS25, row WL38 (L31): cohort audit across settings and PAV with the false-absence calibration (planted)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from kweave_measure import cli as MC, cohortaudit as CA  # noqa: E402


def W(df, p):
    df.to_csv(p, sep="\t", index=False)
    return str(p)


def R(p):
    return pd.read_csv(p, sep="\t", comment="#")


def test_POS_icc_perfect_agreement_and_offset_setting():
    rng = np.random.default_rng(1)
    x = rng.normal(10, 2, 30)
    same = CA.icc(np.c_[x, x, x])
    assert abs(same["icc_A1"] - 1) < 1e-9 and abs(same["icc_C1"] - 1) < 1e-9
    off = CA.icc(np.c_[x, x + 3])                  # constant offset: consistency 1, absolute agreement lower
    assert abs(off["icc_C1"] - 1) < 1e-9 and off["icc_A1"] < 0.8
    ba = CA.bland_altman(x, x * 1.1)
    assert abs(ba["bias_pct"] - 10) < 1e-6 and ba["slope_diff_on_mean"] > 0


def test_POS_mixture_two_planted_modes_and_NEG_unimodal():
    rng = np.random.default_rng(2)
    two = np.r_[rng.normal(5, 0.3, 20), rng.normal(10, 0.3, 20)]
    bb = CA.bic_set(two)
    assert min(bb, key=bb.get) >= 2
    one = rng.normal(5, 1, 40)
    bb1 = CA.bic_set(one)
    assert min(bb1, key=bb1.get) == 1
    BT, memb, choice = CA.mixture(two, [f"s{i}" for i in range(40)], n_boot=20)
    assert (memb.p_upper_k2[:20] < 0.5).all() and (memb.p_upper_k2[20:] > 0.5).all()
    assert memb.boot_assignment_stability.min() >= 0.9


def test_POS_pav_state_rule_and_false_absence_calibration():
    rng = np.random.default_rng(3)
    assert CA.pav_state(1.0, 0.8, 1.2, np.ones(5), 5) == "supported presence"
    assert CA.pav_state(0.0, 0.0, 0.0, np.zeros(5), 5) == "supported absence"
    assert CA.pav_state(0.0, 0.0, 0.0, np.zeros(2), 2) == "insufficient markers"
    assert CA.pav_state(0.2, 0.1, 0.4, np.r_[0.1, 0.1, 0.4], 3) == "ambiguous"
    n_genes, wpg = 40, 15
    cnt = rng.poisson(30, n_genes * wpg)
    gene = np.repeat(np.arange(n_genes), wpg)
    cal = CA.false_absence(cnt, np.full(cnt.size, 30.0), gene, np.zeros(300), np.full(300, 30.0), rng, draws=30, nb=50)
    pos = cal[cal.cell.str.startswith("POS- single")]
    neg = cal[cal.cell.str.startswith("NEG-")]
    assert (pos.called_absence == 0).all() and (pos.called_presence == pos.tested).all()
    assert (neg[neg.n_regions >= 3].called_absence == neg[neg.n_regions >= 3].tested).all()
    # the kw01 rule (WL57 / L130): POS- dosage 1 reads presence, NEG- absent words read absent, half dosage never presence
    k = CA.false_absence(cnt, np.full(cnt.size, 30.0), gene, np.zeros(300), np.full(300, 30.0), rng, draws=30, nb=50,
                         state_rule="kw01")
    assert (k[k.cell.str.startswith("POS- single")].called_absence == 0).all()
    assert (k[k.cell.str.startswith("NEG-")].called_absence == k[k.cell.str.startswith("NEG-")].tested).all()
    assert (k[k.cell.str.startswith("POS- synthetic half")].called_presence == 0).all()


def _audit_table(tmp_path):
    rng = np.random.default_rng(4)
    rows = []
    x = np.r_[rng.normal(20, 1.5, 15), rng.normal(32, 1.5, 15)]
    for i, v in enumerate(x):
        for q, f in (("Q0", 1.0), ("Q20", 0.9), ("dedup", 0.97)):
            rows.append(dict(sample=f"s{i}", setting=q, estimate=v * f + rng.normal(0, 0.2), target="T", control_depth=15 + i % 7))
    rows.append(dict(sample="s_missing", setting="Q0", estimate=25.0, target="T", control_depth=12))
    return W(pd.DataFrame(rows), tmp_path / "e.tsv")


def test_POS_cohort_audit_command(tmp_path):
    p = _audit_table(tmp_path)
    assert MC.main(["cohort-audit", "--estimates", p, "--primary", "Q0", "--boot", "20", "--sims", "20", "--out", str(tmp_path / "o")]) == 0
    o = tmp_path / "o"
    I = R(o / "SETTING_AGREEMENT_ICC.tsv")
    assert I.icc_C1.iloc[0] > 0.95 and I.n_samples.iloc[0] == 30
    B = R(o / "BLAND_ALTMAN_vs_primary.tsv")
    assert abs(B.set_index("setting").loc["Q20", "bias_pct"] + 10) < 2
    assert R(o / "COHORT_AUDIT_not_assessed.tsv")["sample"].tolist() == ["s_missing"]
    M = R(o / "MIXTURE_BIC.tsv")
    full = M[M.variance_model == "unequal variances"].set_index("k")
    assert full.bic.idxmin() >= 2
    C = R(o / "MIXTURE_NEG_POS_calibration.tsv")
    assert len(C) == 4 and set(C.verdict) <= {"PASS", "FAIL"}
    P = R(o / "MIXTURE_persistence_over_settings.tsv")
    assert (P.n_changed_vs_primary == 0).all()
    assert (o / "LOCUS_TABLE.tsv").exists() and (o / "DEPTH_COMMENTS.tsv").exists()


def test_NEG_cohort_audit_refuses_unknown_primary_and_too_few_samples(tmp_path):
    p = _audit_table(tmp_path)
    with pytest.raises(SystemExit, match="primary"):
        MC.main(["cohort-audit", "--estimates", p, "--primary", "Q99", "--out", str(tmp_path / "o")])
    t = R(p)
    q = W(t[t["sample"].isin(["s0", "s1", "s2"])], tmp_path / "few.tsv")
    with pytest.raises(SystemExit, match=">= 5"):
        MC.main(["cohort-audit", "--estimates", q, "--primary", "Q0", "--out", str(tmp_path / "o2")])


def test_POS_pav_command_with_calibration(tmp_path):
    rng = np.random.default_rng(5)
    rows = []
    for s, dos in (("p1", 1.0), ("p2", 1.0), ("a1", 0.0)):
        for u in ("U1",):
            for r in range(6):
                rows.append(dict(unit=u, sample=s, region=f"r{r}", num=rng.poisson(dos * 400), den=400.0, control_depth=20))
    ctl, neg = [], []
    for s in ("p1", "p2", "a1"):
        for g in range(20):
            for w in range(12):
                ctl.append(dict(sample=s, word=f"g{g}_{w}", gene=f"g{g}", count=rng.poisson(20), expected=20.0))
        for w in range(200):
            neg.append(dict(sample=s, word=f"n{w}", count=0, expected=20.0))
    pr, pc, pn = W(pd.DataFrame(rows), tmp_path / "r.tsv"), W(pd.DataFrame(ctl), tmp_path / "c.tsv"), W(pd.DataFrame(neg), tmp_path / "n.tsv")
    assert MC.main(["pav", "--regions", pr, "--controls", pc, "--neg", pn, "--draws", "20", "--nb", "50", "--out", str(tmp_path / "o")]) == 0
    S = R(tmp_path / "o" / "PAV_STATES.tsv").set_index("sample")
    assert S.loc["p1", "pav_state"] == "supported presence" and S.loc["a1", "pav_state"] == "supported absence"
    C = R(tmp_path / "o" / "PAV_FALSE_ABSENCE_calibration.tsv")
    assert set(C["sample"]) == {"p1", "p2", "a1"}
    assert (C[C.cell.str.startswith("POS- single")].called_absence == 0).all()
    assert "never a deletion call" in open(tmp_path / "o" / "PAV_STATES.tsv").read()


# ------------------------------------------------------------------------------------------------ WL73 copy words
def test_POS_copy_words_specific_and_shared_apart_and_NOT_TESTABLE(tmp_path):
    inc = pd.DataFrame(dict(word=[f"a{i}" for i in range(20)] + [f"b{i}" for i in range(20)] + [f"s{i}" for i in range(10)] * 2,
                            copy=["cA"] * 20 + ["cB"] * 20 + ["cA"] * 10 + ["cB"] * 10))
    rows = []
    for s, depth, has_b in (("f1", 20, True), ("f2", 20, False), ("low", 1, True)):
        for w in inc.word.unique():
            c = 0 if (w.startswith("b") and not has_b) else depth
            rows.append(dict(sample=s, word=w, count=c, expected=float(depth) * (2 if w.startswith("s") else 1)))
    pi, pc = W(inc, tmp_path / "i.tsv"), W(pd.DataFrame(rows), tmp_path / "c.tsv")
    assert MC.main(["copy-words", "--incidence", pi, "--counts", pc, "--out", str(tmp_path / "o")]) == 0
    T = R(tmp_path / "o" / "COPY_WORDS_per_copy_x_individual.tsv").set_index(["copy", "sample", "word_class"])
    assert T.loc[("cB", "f2", "copy_specific"), "state"] == "NOT_FOUND" and T.loc[("cB", "f2", "copy_specific"), "share_found"] == 0
    assert T.loc[("cA", "f1", "copy_specific"), "state"] == "FOUND" and abs(T.loc[("cA", "f1", "copy_specific"), "dosage"] - 1) < 1e-9
    assert abs(T.loc[("cA", "f1", "shared"), "dosage"] - 0.5) < 1e-9                  # shared words reported apart
    assert T.loc[("cB", "low", "copy_specific"), "state"] == "NOT_TESTABLE"


# ------------------------------------------------------------------------------------------------ WL01 array controls
def test_POS_array_controls_and_NOT_RUN_without_inputs(tmp_path):
    occ = W(pd.DataFrame(dict(word=["w1", "w2", "w3"], target="5S", n_in_locus=[10, 10, 10], n_off_locus=[0, 3, 0])), tmp_path / "o.tsv")
    ctx = W(pd.DataFrame(dict(target="5S", word=["w1", "w2", "w3", "w3", "x9"], source=["target"] * 3 + ["context"] * 2)), tmp_path / "c.tsv")
    mk = W(pd.DataFrame(dict(set=["POS", "NEG"], n_masked=[50, 30], n_total=[50, 1000])), tmp_path / "m.tsv")
    assert MC.main(["array-controls", "--word-occurrences", occ, "--context-words", ctx, "--mask-counts", mk,
                    "--out", str(tmp_path / "a")]) == 0
    S = R(tmp_path / "a" / "ARRAY_CONTROLS_state.tsv").set_index("control_id")
    assert S.loc["C24", "state"] == "NOT_RUN" and S.loc["C22", "state"] == "RUN"
    assert R(tmp_path / "a" / "C22_words_dropped_off_locus.tsv").word.tolist() == ["w2"]
    assert R(tmp_path / "a" / "C21_context_separability.tsv").n_shared_with_context.iloc[0] == 1
    m = R(tmp_path / "a" / "C23_mask_check.tsv").iloc[0]
    assert bool(m.pos_all_masked) and not bool(m.neg_within_rule)                     # NEG- words masked 3 % > 1 %
