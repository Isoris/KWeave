"""WL142 MS25: planted POS / NEG tests of the `measure` commands (kweave_measure) and their reviewer-proof defaults.

Every input is planted here (no lane file is read). Depth rule (coordinator C): two individuals with the same true
dosage at 3x and 30x get the same normalised estimate with different stated precision; a low value at control depth
under the minimum reads NOT_TESTABLE, never 0."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from kweave_measure import cli as MC, defaults as DF  # noqa: E402


def W(df, p):
    df.to_csv(p, sep="\t", index=False)
    return str(p)


def R(p):
    return pd.read_csv(p, sep="\t", comment="#")


def run(*argv):
    assert MC.main([str(a) for a in argv]) == 0


# ------------------------------------------------------------------------------------------------ estimate + depth rule
def _regions(rng, samples, n_regions=8, words=40):
    """samples: {sample: (true dosage, control depth)}; den = expected count at dosage 1 (= depth x words)."""
    rows = []
    for s, (dos, depth) in samples.items():
        for u in ("U1", "U2"):
            for r in range(n_regions):
                den = depth * words
                rows.append(dict(locus="L", unit=u, sample=s, region=f"r{r}", num=rng.poisson(dos * den), den=den, control_depth=depth))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def est_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("est")
    rng = np.random.default_rng(7)
    samples = {"lo3x": (1.0, 3.0), "hi30x": (1.0, 30.0), "half30x": (0.5, 30.0), "zero_lowdepth": (0.0, 2.0),
               "a1": (1.0, 20.0), "a2": (1.0, 25.0)}
    reg = W(_regions(rng, samples), d / "regions.tsv")
    grp = W(pd.DataFrame(dict(sample=list(samples), family=["F1", "F1", "F2", "F3", "F2", "F3"])), d / "groups.tsv")
    ctl = W(pd.DataFrame(dict(sample=list(samples) * 2, control_kind="single_copy",
                              estimate=np.r_[rng.normal(1, 0.05, 6), rng.normal(1, 0.05, 6)])), d / "ctl.tsv")
    out = d / "o"
    run("estimate", "--regions", reg, "--groups", grp, "--control-estimates", ctl, "--nb", 200, "--out", out)
    return d, out


def test_POS_depth_rule_same_estimate_different_precision(est_run):
    _, out = est_run
    E = R(out / "UNIT_ESTIMATES.tsv")
    a = E[(E["sample"] == "lo3x") & (E.unit == "U1")].iloc[0]
    b = E[(E["sample"] == "hi30x") & (E.unit == "U1")].iloc[0]
    assert abs(a.dosage - 1) < 0.15 and abs(b.dosage - 1) < 0.05                  # same true dosage, same normalised scale
    assert (a.hi - a.lo) > 2 * (b.hi - b.lo)                                       # precision stated, wider at 3x
    D = R(out / "DEPTH_COMMENTS.tsv")
    da = D[(D["sample"] == "lo3x") & (D.target == "U1")].iloc[0]
    db = D[(D["sample"] == "hi30x") & (D.target == "U1")].iloc[0]
    assert da.expected_rel_se_at_this_depth > 2 * db.expected_rel_se_at_this_depth
    assert da.cohort_control_depth_min == 2.0 and "1 / sqrt(depth)" in da.min_depth_method
    assert "control depth range of the cohort" in open(out / "DEPTH_COMMENTS.tsv").read()


def test_NEG_low_value_at_low_control_depth_is_NOT_TESTABLE_never_0(est_run):
    _, out = est_run
    D = R(out / "DEPTH_COMMENTS.tsv")
    z = D[D["sample"] == "zero_lowdepth"]
    assert (z.testability == "NOT_TESTABLE").all() and z.depth_comment.str.contains("not testable").all()
    ok = D[D["sample"] == "hi30x"]
    assert (ok.testability == "TESTABLE").all()


def test_POS_keyed_seed_reproducible_and_independent_of_other_samples(est_run, tmp_path):
    d, out = est_run
    E1 = R(out / "UNIT_ESTIMATES.tsv")
    reg = R(d / "regions.tsv")
    p = W(reg[reg["sample"].isin(["hi30x", "a1"])], tmp_path / "r2.tsv")
    run("estimate", "--regions", p, "--nb", 200, "--out", tmp_path / "o2")
    E2 = R(tmp_path / "o2" / "UNIT_ESTIMATES.tsv")
    k = ["sample", "unit"]
    m = E1.merge(E2, on=k, suffixes=("", "_2"))
    assert len(m) == 4 and np.allclose(m.lo, m.lo_2) and np.allclose(m.hi, m.hi_2)


def test_POS_rule11_default_outputs_written(est_run):
    _, out = est_run
    for f in ("LOCUS_TABLE.tsv", "FAMILY_SUMMARY.tsv", "EVENTS_BY_FAMILY.tsv", "EVIDENCE_DEPENDENCY.tsv",
              "CONFOUNDERS_PER_INDIVIDUAL.tsv", "CONFOUNDER_ASSOCIATION.tsv", "ESTIMATES_RAW_AND_ADJUSTED.tsv",
              "DEPTH_COMMENTS.tsv", "RUN_RECORD_estimate.json"):
        assert (out / f).exists(), f
    head = open(out / "LOCUS_TABLE.tsv").read()
    assert "sampling not declared" in head and "confounders not declared" in head and "never copy numbers" in head
    L = R(out / "LOCUS_TABLE.tsv")
    assert set(L.n_families) == {3} and L.control_sd.notna().all() and (L.orthogonal_check == "not declared").all()
    assert (L.copy_number_status == "not established as copy number").all()
    A = R(out / "ESTIMATES_RAW_AND_ADJUSTED.tsv")
    assert {"estimate_raw", "estimate_adjusted", "stratum_median"} <= set(A.columns)
    rec = json.load(open(out / "RUN_RECORD_estimate.json"))
    assert "md5" in json.dumps(rec)


# ------------------------------------------------------------------------------------------------ defaults (units)
def test_POS_events_count_sibs_once_and_sampling_declared():
    e = pd.DataFrame(dict(sample=["s1", "s2", "s3", "s4"], target="T", state=["absent"] * 4, family=["F1", "F1", "F1", ""]))
    ev = DF.events(e)
    assert ev.n_individuals.iloc[0] == 4 and ev.n_events_families.iloc[0] == 2
    s, ok = DF.sampling_statement(pd.DataFrame(dict(key=["unit", "selection_rule", "seed"], value=["fish", "all fish with reads", "1"])),
                                  e["sample"], e.family)
    assert ok and "selection rule: all fish with reads" in s
    s2, ok2 = DF.sampling_statement(None, e["sample"], e.family)
    assert not ok2 and s2.startswith("sampling not declared")


def test_POS_confounder_association_detects_planted_depth_effect_and_adjusts():
    rng = np.random.default_rng(3)
    n = 40
    depth = rng.uniform(5, 40, n)
    est = pd.DataFrame(dict(sample=[f"s{i}" for i in range(n)], target="T", estimate=1 + 0.02 * (depth - depth.mean()) + rng.normal(0, .01, n),
                            control_depth=depth, family=[f"F{i % 5}" for i in range(n)]))
    conf = DF.confounder_table(est)
    a = DF.confounder_association(est, conf)
    assert a[a.confounder == "control_depth"].association.iloc[0] > 0.9 and "p" not in a.columns
    adj = DF.adjusted_estimates(est, conf, numeric=["control_depth"])
    assert adj.estimate_adjusted.std() < 0.2 * adj.estimate_raw.std()


def test_POS_saturation_flag_and_reference_bias_apart():
    w = pd.DataFrame(dict(sample="s", target="T", multiplicity=[1, 1, 1, 50, 50, 50], count=[10, 10, 10, 200, 200, 200], expected=10.0))
    s = DF.saturation_check(w)
    assert s.flag.iloc[0] == "SATURATION_OR_CEILING" and s.state.iloc[0] == "RUN"
    w2 = w.assign(count=[10, 10, 10, 500, 500, 500])
    assert DF.saturation_check(w2).flag.iloc[0] == ""
    e = pd.DataFrame(dict(sample="s", level=["copy", "copy", "cluster"], group=["c1", "c2", "K"], estimate=[1.2, 1.3, 2.0]))
    rb = DF.reference_bias_table(e, "copy", "cluster", member_map={"c1": "K", "c2": "K"})
    assert abs(rb.dosage_copy_specific_words_sum.iloc[0] - 2.5) < 1e-9 and abs(rb.shared_minus_specific.iloc[0] + 0.5) < 1e-9


def test_POS_dependency_and_scope():
    e = pd.DataFrame(dict(target=["T", "T", "U"], estimator=["kmer", "depth", "kmer"]))
    d = DF.dependency_classes(e)
    assert d.set_index("target").loc["T", "dependency_class"] == "shared reads (not independent)"
    d2 = DF.dependency_classes(e, declared=pd.DataFrame(dict(target=["T"], estimator=["depth"], independent_basis=["long reads"])))
    assert d2.set_index("target").loc["T", "dependency_class"] == "partly independent"
    assert DF.scope_label() == "two haplotypes of one individual"


# ------------------------------------------------------------------------------------------------ report command
def test_POS_report_on_an_nkmer_estimate_table(tmp_path):
    rng = np.random.default_rng(5)
    rows = []
    for i in range(12):
        for t, mu in (("A", 2.0), ("B", 1.0)):
            rows.append(dict(sample=f"f{i}", level="family", group=t, estimator="direct_q", estimate=rng.normal(mu, .1), status="ESTIMATED",
                             control_depth=10 + i))
        rows.append(dict(sample=f"f{i}", level="control", group="CONTROL_HOLDOUT", estimator="holdout", estimate=rng.normal(1, .03),
                         status="", control_depth=10 + i))
    p = W(pd.DataFrame(rows), tmp_path / "e.tsv")
    run("report", "--estimates", p, "--target-col", "group", "--array-targets", "A", "--out", tmp_path / "o")
    L = R(tmp_path / "o" / "LOCUS_TABLE.tsv")
    a = L.set_index("group" if "group" in L.columns else "target")
    assert a.loc["A", "control_kind"].startswith("multi_copy") and np.isnan(a.loc["A", "control_sd"])
    assert "C20 NOT_RUN" in a.loc["A", "control_sd_note"] and a.loc["B", "control_sd"] > 0


# ------------------------------------------------------------------------------------------------ controls command
def test_POS_controls_command_writes_inventory_and_plan(tmp_path):
    t = W(pd.DataFrame(dict(target_id=["u", "c"], target_type=["repeat_unit", "control"], target_class=["X", "SINGLE_COPY"],
                            control_set=["", "S1"])), tmp_path / "t.tsv")
    run("controls", "--targets", t, "--out", tmp_path / "o")
    inv = R(tmp_path / "o" / "CONTROLS_INVENTORY.tsv")
    assert len(inv) == 27 and set(inv.control_id) >= {"C01", "C19", "C27"}
    plan = R(tmp_path / "o" / "CONTROL_PLAN.tsv")
    assert set(plan.state) <= {"RUN", "NOT_RUN", "NOT_APPLICABLE"} and "C01 NOT_RUN" in open(tmp_path / "o" / "CONTROL_PLAN.tsv").read()


# ------------------------------------------------------------------------------------------------ sufficiency / precision
def _values(tmp_path, n_fam=8, per=4, seed=11):
    rng = np.random.default_rng(seed)
    rows, grp = [], []
    for f in range(n_fam):
        fe = rng.normal(0, 0.1)
        for j in range(per):
            s = f"F{f}_{j}"
            grp.append(dict(sample=s, family=f"F{f}", group="g1" if f % 2 else "g2"))
            for o, mu in (("o1", 1.0), ("o2", 0.5), ("o3", 2.0)):
                rows.append(dict(sample=s, object=o, value=mu + fe + rng.normal(0, 0.05)))
    return W(pd.DataFrame(rows), tmp_path / "v.tsv"), W(pd.DataFrame(grp), tmp_path / "g.tsv")


def test_POS_sufficiency_and_precision_with_families(tmp_path):
    v, g = _values(tmp_path)
    run("sufficiency", "--values", v, "--groups", g, "--draws", 30, "--out", tmp_path / "s")
    S = R(tmp_path / "s" / "SAMPLING_SUFFICIENCY_EMPIRICAL.tsv")
    assert set(S.design) == {"D1_random", "D2_family_balanced"} and (S.n_families == 8).all()
    assert "sampling not declared" in open(tmp_path / "s" / "SAMPLING_SUFFICIENCY_EMPIRICAL.tsv").read()
    run("precision", "--values", v, "--groups", g, "--partitions", 20, "--out", tmp_path / "p")
    P = R(tmp_path / "p" / "PER_UNIT_PRECISION.tsv")
    assert len(P) == 3 and (P.icc_family > 0.3).all() and (P.se_cluster_robust > 0).all()


def test_NEG_sufficiency_without_families_refused(tmp_path):
    v, _ = _values(tmp_path)
    with pytest.raises(SystemExit, match="family"):
        MC.main(["sufficiency", "--values", v, "--out", str(tmp_path / "s")])


# ------------------------------------------------------------------------------------------------ formula / cluster report
def test_POS_formula_and_cluster_report(tmp_path):
    rng = np.random.default_rng(2)
    units = W(pd.DataFrame(dict(unit=["c1", "c2", "c3"], OG=["OG1", "OG1", "OG2"])), tmp_path / "u.tsv")
    rows, grp = [], []
    for i in range(10):
        s = f"s{i}"
        grp.append(dict(sample=s, family=f"F{i // 2}", group="A" if i < 5 else "B"))
        for u, mu in (("c1", 1), ("c2", 1), ("c3", 0.5)):
            rows.append(dict(sample=s, unit=u, dosage=mu + rng.normal(0, .05)))
    dos = W(pd.DataFrame(rows), tmp_path / "d.tsv")
    g = W(pd.DataFrame(grp), tmp_path / "g.tsv")
    run("formula", "--units", units, "--dosage", dos, "--groups", g, "--cluster", "K", "--og-col", "OG",
        "--formula", "~ cluster / family / copy", "--out", tmp_path / "f")
    assert len(R(tmp_path / "f" / "FORMULA_RESULT.tsv")) > 0
    run("cluster-report", "--units", units, "--dosage", dos, "--groups", g, "--cluster", "K", "--og-col", "OG", "--out", tmp_path / "c")
    html = open(tmp_path / "c" / "CLUSTER_REPORT_K.html", encoding="utf-8").read()
    assert "sampling not declared" in html and "copy equivalents" in html
    assert (tmp_path / "c" / "LOCUS_TABLE.tsv").exists()


# ------------------------------------------------------------------------------------------------ evidence
def test_POS_evidence_blocks_are_one_piece_and_disagreement_named(tmp_path):
    rows = []
    for i in range(10):
        for ch, dos in (("w31", 1.0), ("w51", 1.02), ("depth", 0.1)):
            rows.append(dict(object_id="T", channel=ch, sample=f"s{i}", dosage=dos, lo=dos - .1, hi=dos + .1,
                             state="presence" if dos > .5 else "absent", n_regions=5, n_words=50))
    m = W(pd.DataFrame(rows), tmp_path / "m.tsv")
    ch = W(pd.DataFrame(dict(channel=["w31", "w51", "depth"], estimator_family=["kmer", "kmer", "depth"],
                             dependence_block=["B1", "B1", "B2"], block_label=["words", "words", "depth"],
                             block_primary=[1, 0, 1], has_state=[1, 1, 1])), tmp_path / "c.tsv")
    run("evidence", "--measurements", m, "--channels", ch, "--out", tmp_path / "o")
    C = R(tmp_path / "o" / "COMBINED_MEASUREMENT_STATUS.tsv")
    assert C.combined_status.astype(str).str.contains("DISAGREE").any()
    D = R(tmp_path / "o" / "EVIDENCE_DEPENDENCY.tsv")
    assert D.set_index("channel").loc["w31", "dependency_class"].startswith("same block")


# ------------------------------------------------------------------------------------------------ passport
def test_NEG_passport_without_calibration_is_not_for_release(tmp_path):
    gate = W(pd.DataFrame(dict(control_id=["C01", "C11"], gate_state=["PASS", "FAIL_NOT_TESTED"])), tmp_path / "g.tsv")
    run("passport", "--gate", gate, "--library", "L", "--out", tmp_path / "o")
    P = R(tmp_path / "o" / "LIBRARY_MEASUREMENT_PASSPORT.tsv")
    assert P.release_state.iloc[0].startswith("NOT FOR RELEASE") and "C11" in P.gates_failed.iloc[0]
    assert "default controls not run" in P.estimate_status.iloc[0]


# ------------------------------------------------------------------------------------------------ relationships (WL59)
def _rel(tmp_path, gate_rows=None):
    rng = np.random.default_rng(4)
    rows, grp = [], []
    units = [f"u{i}" for i in range(6)]
    for i in range(24):
        s = f"s{i}"
        g = "A" if i < 12 else "B"
        grp.append(dict(sample=s, family=f"F{i // 3}", cfg=g, train=int(i % 2 == 0), lv=float(i < 12)))
        for j, u in enumerate(units):
            base = 1.0 + (0.6 if (g == "A" and j < 2) else 0.0)
            dos = 0.0 if (g == "A" and u == "u5" and i % 3 == 0) else max(0.0, base + rng.normal(0, .08))
            rows.append(dict(sample=s, unit=u, dosage=dos, state="supported absence" if dos == 0 else "presence"))
    d = W(pd.DataFrame(rows), tmp_path / "d.tsv")
    g = W(pd.DataFrame(grp), tmp_path / "g.tsv")
    lay = W(pd.DataFrame(dict(unit=units, block=["b1", "b1", "b2", "b2", "b3", "b3"])), tmp_path / "l.tsv")
    args = ["relationships", "--dosage", d, "--groups", g, "--two-groups", "cfg", "--group-names", "A,B", "--train-col", "train",
            "--label-variable-col", "lv", "--layers", lay, "--permutations", 200]
    if gate_rows is not None:
        args += ["--gate", W(pd.DataFrame(gate_rows), tmp_path / "gate.tsv")]
    return args


def test_POS_relationships_classifier_separates_and_numbers_are_ESTIMATED_without_gate(tmp_path):
    run(*_rel(tmp_path), "--out", tmp_path / "o")
    C = R(tmp_path / "o" / "RELATIONSHIPS_classifier.tsv")
    assert (C.number_state == "ESTIMATED").all()
    prim = C[C.kind == "composition"].iloc[0]
    assert prim.held_out_auc > 0.9
    K = R(tmp_path / "o" / "RELATIONSHIPS_containment.tsv")
    assert K.individuals_B_with_absence.iloc[0] == 0 and bool(K.degenerate_no_absence_in_B.iloc[0])
    assert (tmp_path / "o" / "RELATIONSHIPS_leave_outs.tsv").exists() and (tmp_path / "o" / "LOCUS_TABLE.tsv").exists()


def test_POS_relationships_COMPUTED_only_when_C11_C19_pass(tmp_path):
    ok = [dict(control_id=f"C{i}", gate_state="PASS") for i in range(11, 20)]
    run(*_rel(tmp_path, ok), "--out", tmp_path / "o1")
    assert (R(tmp_path / "o1" / "RELATIONSHIPS_classifier.tsv").number_state == "COMPUTED").all()
    bad = ok[:-1] + [dict(control_id="C19", gate_state="FAIL_NOT_TESTED")]
    run(*_rel(tmp_path, bad), "--out", tmp_path / "o2")
    assert (R(tmp_path / "o2" / "RELATIONSHIPS_classifier.tsv").number_state == "ESTIMATED").all()


# ------------------------------------------------------------------------------------------------ depth dosage (WL04)
def test_POS_depth_dosage_recovers_planted_copies_and_flags_strict_loss(tmp_path):
    iv = pd.DataFrame(dict(interval_id=["bg1", "bg2", "bg3", "n1", "K", "k1", "k2", "k3"],
                           kind=["background"] * 3 + ["neg", "cluster", "copy", "copy", "copy"],
                           cluster=["", "", "", "", "K", "K", "K", "K"], n_assembled=[np.nan] * 4 + [3, np.nan, np.nan, np.nan],
                           contig=["c"] * 8, start0=[0, 100, 200, 300, 1000, 1000, 1100, 1200], end=[50, 150, 250, 350, 1300, 1100, 1200, 1300]))
    rows = []
    for i in range(6):
        D = 10 + 5 * i
        for q, f in (("q0", 1.0), ("q20", 0.3)):
            for b in ("bg1", "bg2", "bg3", "n1"):
                rows.append(dict(sample=f"s{i}", setting=q, interval_id=b, depth=D))
            rows.append(dict(sample=f"s{i}", setting=q, interval_id="K", depth=D * f))
            for k in ("k1", "k2", "k3"):
                rows.append(dict(sample=f"s{i}", setting=q, interval_id=k, depth=D * f))
    p_iv, p_d = W(iv, tmp_path / "iv.tsv"), W(pd.DataFrame(rows), tmp_path / "d.tsv")
    run("depth-dosage", "--depth", p_d, "--intervals", p_iv, "--permissive", "q0", "--strict", "q20", "--out", tmp_path / "o")
    T = R(tmp_path / "o" / "DEPTH_DOSAGE_per_individual.tsv")
    k0 = T[(T.cluster == "K") & (T.setting == "q0")]
    assert np.allclose(k0.dosage_gene_sum, 3) and np.allclose(k0.dosage_interval, 3)
    assert np.allclose(T[T.cluster == "NEG-"].dosage_gene_sum, 1)
    S = R(tmp_path / "o" / "DEPTH_DOSAGE_summary.tsv")
    assert S[S.cluster == "K"].setting_flag.astype(str).str.contains("near-identical").all()
    O = R(tmp_path / "o" / "ORTHOGONAL_SV_LOOKUP.tsv")
    assert (O.orthogonal_check == "not declared").all()
    assert (tmp_path / "o" / "LOCUS_TABLE_q0.tsv").exists() and (tmp_path / "o" / "DEPTH_COMMENTS_q20.tsv").exists()


# ------------------------------------------------------------------------------------------------ identifiability (KW01)
def test_POS_identifiability_direct_copies_and_a_group_only_pair(tmp_path):
    """c1 has own words in 4 regions (COPY_DIRECT); c2 and c3 share every word (GROUP_ONLY); planted."""
    words, inc = [], []
    for r in range(4):
        for j in range(5):
            words.append(dict(word=f"a{r}_{j}", region=f"R{r}"))
            inc.append(dict(word=f"a{r}_{j}", copy="c1", mult=1))
            words.append(dict(word=f"b{r}_{j}", region=f"R{r}"))
            inc += [dict(word=f"b{r}_{j}", copy="c2", mult=1), dict(word=f"b{r}_{j}", copy="c3", mult=1)]
    pw, pi = W(pd.DataFrame(words), tmp_path / "w.tsv"), W(pd.DataFrame(inc), tmp_path / "i.tsv")
    run("identifiability", "--words", pw, "--incidence", pi, "--locus", "L", "--k", 31, "--out", tmp_path / "o")
    S = R(tmp_path / "o" / "MARKER_RESOLUTION_SUMMARY.tsv")
    p = S[(S.scope == "all_locus_confined") & (S.min_regions == 3)].iloc[0]
    assert p.n_copies == 3 and p.n_copies_COPY_DIRECT == 1 and p["rank"] == 2
    C = R(tmp_path / "o" / "MARKER_EQUIVALENCE_CLASSES.tsv")
    assert len(C) > 0 and (tmp_path / "o" / "LEAVE_COPY_OUT_cross_detection.tsv").exists()


# ------------------------------------------------------------------------------------------------ calibrate (KW02)
def test_POS_calibrate_on_planted_control_counts_recovers_dosage_and_ships_no_numbers(tmp_path):
    rng = np.random.default_rng(9)
    rows, neg = [], []
    for i in range(6):
        depth = 15 + 3 * i
        for w in range(300):
            rows.append(dict(sample=f"s{i}", word=f"w{w}", count=rng.poisson(depth), expected=depth))
        for w in range(200):
            neg.append(dict(sample=f"s{i}", word=f"n{w}", count=0, expected=depth))
    arch = pd.DataFrame([dict(architecture="A4", region=f"r{r}", offset=o) for r in range(4) for o in range(0, 200, 5)])
    pc, pn, pa = W(pd.DataFrame(rows), tmp_path / "c.tsv"), W(pd.DataFrame(neg), tmp_path / "n.tsv"), W(arch, tmp_path / "a.tsv")
    # NEG: a pool too small for the architecture is a clear error, not a crash
    pn_small = W(pd.DataFrame(neg).query("word < 'n3'"), tmp_path / "n_small.tsv")
    with pytest.raises(SystemExit, match="more control"):
        MC.main(["calibrate", "--controls", pc, "--neg", pn_small, "--architectures", pa, "--dosages", "0", "--coverage", "1",
                 "--models", "INDEP_WORDS", "--draws", "2", "--nb", "10", "--out", str(tmp_path / "small")])
    run("calibrate", "--controls", pc, "--neg", pn, "--architectures", pa, "--dosages", "0,0.5,1", "--coverage", "1",
        "--models", "INDEP_WORDS", "--draws", 5, "--nb", 50, "--out", tmp_path / "o")
    C = R(tmp_path / "o" / "DOSAGE_CALIBRATION.tsv")
    assert abs(C.calibration_slope.iloc[0] - 1) < 0.15 and abs(C.calibration_intercept.iloc[0]) < 0.1
    G = R(tmp_path / "o" / "MARKER_SENSITIVITY_GRID.tsv")
    assert G[G.true_dosage == 0].false_detection.max() <= 0.2
    assert "not a shipped one" in open(tmp_path / "o" / "DOSAGE_CALIBRATION.tsv").read()
    rec = json.load(open(tmp_path / "o" / "CALIBRATION_RECORD.json"))
    assert rec["n_individuals"] == 6 and rec["n_control_words"] == 300
