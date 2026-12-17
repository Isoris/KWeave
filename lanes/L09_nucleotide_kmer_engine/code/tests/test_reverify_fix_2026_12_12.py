"""Regression tests of the re-verify of 12 Dec 2026 on nkmer 0.4.1 (57e47b6), points N1-N17 of
E:/_WL126_weave_toolkit_development_2026-12-12/verify/V_kweave_fix/reverify_kweave.py. Each test is the verifier's
reproduction (same rows); it failed (or passed wrongly) on 57e47b6. Synthetic fish only."""
import hashlib
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
from nkmer import export as EX, maturity as MT, report as RP, membership as MB  # noqa: E402

warnings.simplefilter("ignore", MT.MethodNotYetCorrectWarning)


def states(rows):
    base = dict(dosage_upper_bound_95=np.nan, control_depth=30.0, policy="MAPQ0_included", state_flags="")
    return pd.DataFrame([dict(base, **r) for r in rows])


def st(sample, target, v, state="DOSAGE_ESTIMATED", **kw):
    return dict(sample=sample, target=target, result_state=state, dosage_estimate=v, **kw)


def est(group, estimator, estimate, status, ncov=np.nan, nref=np.nan, sample="A", level="family"):
    return dict(sample=sample, level=level, group=group, estimator=estimator, estimate=estimate, status=status, qc_flags="",
                n_copies_covered=ncov, n_members_reference=nref, note="")


def rd(p):
    return pd.read_csv(p, sep="\t", comment="#", keep_default_na=False, na_values=["NA"])


def head(p):
    return [l.rstrip("\n") for l in open(p, encoding="utf-8") if l.startswith("#")]


ANN = pd.DataFrame([dict(feature_id="word_set:T1", contig="C_gar_LG01", start0=100, end=200, strand="+", haplotype="Gar", parent_feature_id="")])
R3 = [st("A", t, 2.0, policy="") for t in ("T1", "T2", "T3")]


# ---------------------------------------------------------------------------------------------- N1 (D4-7)
def test_N1_collision_across_state_and_estimate_rows_is_refused(tmp_path):
    S = states([st("A", "fam A", 1.0)])
    E = pd.DataFrame([est("fam_A", "direct_q", 5.0, "ESTIMATED", level="word_set")])
    with pytest.raises(ValueError, match="state and estimate rows together.*collide"):
        EX.export_all(str(tmp_path), states=S, estimates=E, version="x")


def test_N1_supersede_only_same_feature_and_native_id(tmp_path):
    S = states([st("A", "T1", 1.0)])
    E = pd.DataFrame([est("T1", "direct_q", 5.0, "ESTIMATED", level="word_set")])
    p = EX.export_all(str(tmp_path), states=S, estimates=E, version="x")
    L = rd(p["long"])
    assert L.value.tolist() == [1.0] and json.load(open(p["manifest"]))["n_estimate_rows_superseded_by_state_rows"] == 1


# ---------------------------------------------------------------------------------------------- N2 (D1-3, D1-5, D1-6, D1-7)
def test_N2_selection_gives_fish_without_the_combination_a_NOT_ASSESSED_row(tmp_path):
    S = states([st("A", "T1", 2.0, policy="MAPQ0_included"), st("A", "T1", 9.0, policy="MAPQ20_or_more"),
                st("B", "T1", 5.0, policy="MAPQ20_or_more"), st("C", "T1", 4.0, policy="MAPQ0_included")])
    p = EX.export_all(str(tmp_path), states=S, version="x", selection=dict(policy="MAPQ0_included"))
    L = rd(p["long"]).set_index("fish_id")
    assert sorted(L.index) == ["A", "B", "C"]
    assert L.state["B"] == "NOT_ASSESSED" and pd.isna(L.value["B"]) and "no row for the selected combination (policy=MAPQ0_included)" in L.missing_reason["B"]
    man = json.load(open(p["manifest"]))
    assert man["n_fish"] == 3 and man["n_cells_not_assessed_by_selection"] == 1
    assert any("cells without a row of the chosen combination (NOT_ASSESSED): 1" in h for h in head(p["long"]))
    m = rd(p["state_matrix"]).set_index("feature_id")
    assert m.loc["word_set:T1", "B"] == "NOT_ASSESSED"


def test_N2_export_default_cell_without_yes_is_NOT_ASSESSED_not_exported_or_refused(tmp_path):
    S = states([st("A", "T1", 2.0, policy="P1", export_default="yes"), st("A", "T1", 9.0, policy="P2", export_default="no"),
                st("B", "T1", 5.0, policy="P2", export_default="no")])
    L = rd(EX.export_all(str(tmp_path / "a"), states=S, version="x")["long"]).set_index("fish_id")
    assert L.value["A"] == 2.0 and L.state["B"] == "NOT_ASSESSED" and "export_default" in L.missing_reason["B"]
    S6 = states([st("A", "T1", 2.0, policy="P1", export_default="no"), st("B", "T1", 5.0, policy="P2", export_default="no")])
    L6 = rd(EX.export_all(str(tmp_path / "b"), states=S6, version="x")["long"])
    assert set(L6.state) == {"NOT_ASSESSED"} and L6.value.isna().all()


def test_N2_selection_key_absent_from_estimate_rows_is_not_applied_to_them(tmp_path):
    S = states([st("A", "T1", 2.0, policy="MAPQ0_included"), st("A", "T1", 9.0, policy="MAPQ20_or_more")])
    E = pd.DataFrame([est("famD", "copy_sum", 4.0, "ESTIMATED", 4, 4)])
    p = EX.export_all(str(tmp_path), states=S, estimates=E, version="x", selection=dict(policy="MAPQ0_included"))
    L = rd(p["long"]).set_index("feature_id")
    assert L.value["word_set:T1"] == 2.0 and L.value["family:famD"] == 4.0


# ---------------------------------------------------------------------------------------------- N3 (D3-2..D3-4)
def test_N3_covered_more_than_reference_is_refused():
    with pytest.raises(ValueError, match="cover more copies than the group has"):
        EX.long_from_estimates(pd.DataFrame([est("g", "copy_sum", 12.0, "ESTIMATED", 12, 10)]))


@pytest.mark.parametrize("estimator", ["copy_sum ", "direct_q"])
def test_N3_share_rule_for_any_estimator_with_both_columns(estimator):
    L = EX.long_from_estimates(pd.DataFrame([est("g", estimator, 1.0, "ESTIMATED", 1, 10)]))
    assert L.state[0] == "NOT_TESTABLE" and pd.isna(L.value[0]) and "1 of 10 copies covered" in L.missing_reason[0]
    assert L.estimate_before_state[0] == 1.0 and L.estimator[0] == estimator.strip()


def test_N3_full_coverage_keeps_the_value():
    L = EX.long_from_estimates(pd.DataFrame([est("g", "copy_sum", 4.0, "ESTIMATED", 4, 4)]))
    assert L.state[0] == "VALUE" and L.value[0] == 4.0


# ---------------------------------------------------------------------------------------------- N4 (D5-2, D5-3, D5-4)
@pytest.mark.parametrize("row,msg", [(dict(gate_state="FAIL_RULE", call_gate="PASS"), "disagree"),
                                     (dict(gate_state="SOMETHING_ELSE", call_gate="PASS"), "not in the gate.py vocabulary"),
                                     (dict(gate_state="PASS", call_gate="pass"), "not in")])
def test_N4_gate_words_are_checked(tmp_path, row, msg):
    g = pd.DataFrame([dict(sample="A", target="T1", control_id="C05", **row)])
    with pytest.raises(ValueError, match=msg):
        EX.export_all(str(tmp_path), states=states(R3), version="x", gate=g)


# ---------------------------------------------------------------------------------------------- N5 (D5-1, D5-5, D5-6)
def test_N5_gate_of_another_assembly_is_refused(tmp_path):
    g = pd.DataFrame([dict(sample="A", target="T1", control_id="C05", gate_state="PASS", call_gate="PASS", assembly_version="v1.0.1")])
    with pytest.raises(ValueError, match="bound to assembly_version.*v1.0.1"):
        EX.export_all(str(tmp_path), states=states(R3), version="x", assembly_version="v1.0.2", gate=g)
    with pytest.raises(ValueError, match="export has none"):
        EX.export_all(str(tmp_path / "b"), states=states(R3), version="x", gate=g)


def test_N5_gate_bound_run_id_compared(tmp_path):
    g = pd.DataFrame([dict(sample="A", target="T1", call_gate="PASS", run_id="run7")])
    with pytest.raises(ValueError, match="run_id"):
        EX.export_all(str(tmp_path), states=states(R3), version="x", gate=g, binding=dict(run_id="run8"))
    p = EX.export_all(str(tmp_path / "ok"), states=states(R3), version="x", gate=g, binding=dict(run_id="run7"))
    assert json.load(open(p["manifest"]))["call_gate"]["binding"]["run_id"] == "equal (run7)"


def test_N5_gate_of_other_fish_is_counted_and_listed(tmp_path):
    g = pd.DataFrame([dict(sample="OTHER", target="T1", control_id="C05", gate_state="FAIL_RULE", call_gate="FAIL")])
    p = EX.export_all(str(tmp_path), states=states(R3), version="x", gate=g)
    cg = json.load(open(p["manifest"]))["call_gate"]
    assert cg["gate_fish_not_in_export"] == ["OTHER"] and cg["export_fish_without_gate_row"] == ["A"] and cg["n_gate_rows_matching_no_feature"] == 1
    assert any("gate fish not in the export 1" in h for h in head(p["long"]))


def test_N5_all_fish_FAIL_is_not_overridden_by_a_fish_PASS_unless_declared(tmp_path):
    g = pd.DataFrame([dict(sample="", target="T1", control_id="C05", gate_state="FAIL_RULE", call_gate="FAIL"),
                      dict(sample="A", target="T1", control_id="C05", gate_state="PASS", call_gate="PASS")])
    L = rd(EX.export_all(str(tmp_path / "a"), states=states(R3), version="x", gate=g)["long"]).set_index("native_id")
    assert L.call_gate["T1"] == "FAIL" and L.state["T1"] == "NOT_TESTABLE" and "the lowest holds" in L.missing_reason["T1"]
    g2 = g.assign(precedence=["", EX.GATE_PRECEDENCE_FISH])
    L2 = rd(EX.export_all(str(tmp_path / "b"), states=states(R3), version="x", gate=g2)["long"]).set_index("native_id")
    assert L2.call_gate["T1"] == "PASS" and L2.value["T1"] == 2.0


# ---------------------------------------------------------------------------------------------- N6 (D5-7)
def _member_case():
    E = pd.DataFrame([est("fam|Gar|LOC1|C_gar_LG01:100", "copy_presence", 1.0, "DETECTED", level="copy"),
                      est("fam|Gar|LOC2|C_gar_LG01:900", "copy_presence", 1.0, "DETECTED", level="copy"),
                      est("fam", "direct_q", 3.0, "ESTIMATED", level="family")])
    g = pd.DataFrame([dict(sample="A", target="fam|Gar|LOC1|C_gar_LG01:100", control_id="C05", gate_state="FAIL_RULE", call_gate="FAIL")])
    return E, g


def test_N6_member_FAIL_withholds_the_parent(tmp_path):
    E, g = _member_case()
    L = rd(EX.export_all(str(tmp_path), estimates=E, version="x", gate=g)["long"]).set_index("feature_id")
    assert L.state["copy:Gar:LOC1"] == "NOT_TESTABLE" and L.state["copy:Gar:LOC2"] == "VALUE"
    assert L.call_gate["family:fam"] == "FAIL_MEMBER" and L.state["family:fam"] == "NOT_TESTABLE"
    assert "member gate FAIL: 1 of 2 members" in L.missing_reason["family:fam"]


def test_N6_member_FAIL_flagged_under_flag_and_parents_without_gated_members_are_NOT_RUN(tmp_path):
    E, g = _member_case()
    L = rd(EX.export_all(str(tmp_path / "f"), estimates=E, version="x", gate=g, gate_rule="flag")["long"]).set_index("feature_id")
    assert L.value["family:fam"] == 3.0 and "GATE_FAIL_MEMBER" in L.quality["family:fam"]
    L0 = rd(EX.export_all(str(tmp_path / "n"), estimates=E, version="x")["long"]).set_index("feature_id")
    assert L0.call_gate["family:fam"] == "NOT_RUN" and "GATE_NOT_RUN" in L0.quality["family:fam"]


# ---------------------------------------------------------------------------------------------- N7 (D5-8)
def test_N7_group_files_use_only_rows_that_pass_the_gate_rule(tmp_path):
    S = states([st("F%d" % i, "T1", 1.0 if i < 3 else 0.0, state="DOSAGE_ESTIMATED" if i < 3 else "NOT_FOUND", policy="") for i in range(6)])
    ped = pd.DataFrame(dict(fish_id=["F%d" % i for i in range(6)], family=["A"] * 3 + ["B"] * 3, cc="CC1", population="P"))
    g = pd.DataFrame([dict(sample="", target="T1", control_id="C05", gate_state="FAIL_RULE", call_gate="FAIL", assembly_version="v1")])  # bound (N22)
    p = EX.export_all(str(tmp_path / "flag"), states=S, pedigree=ped, version="x", gate=g, gate_rule="flag", assembly_version="v1")
    assert len(rd(p["fixed_differences"])) == 0
    gs = rd(p["group_summary"])
    r = gs[(gs.group_type == "family") & (gs.group == "A")].iloc[0]
    assert (r.n_fish, r.n_used, r.n_withheld_by_gate, r.n_with_value) == (3, 0, 3, 0)
    assert any(h.startswith("# gate: rule flag") for h in head(p["fixed_differences"]))
    p0 = EX.export_all(str(tmp_path / "nogate"), states=S, pedigree=ped, version="x")
    assert len(rd(p0["fixed_differences"])) == 1
    assert any("NO GATE WAS GIVEN" in h for h in head(p0["group_summary"]))
    man = json.load(open(p0["manifest"]))
    assert "step:group_files_without_gate" in man["maturity_reason"]["group_summary"]


# ---------------------------------------------------------------------------------------------- N8 (D6-2)
def test_N8_cli_other_reference_needs_the_assembly_version(tmp_path):
    import nkmer_cli
    dd = str(tmp_path)
    fa = os.path.join(dd, "fClaHyb_v1.0.1_GarMac_LG.fa")
    open(fa, "w").write(">C_gar_LG01\n" + "A" * 1000 + "\n")
    open(fa + ".fai", "w").write("C_gar_LG01\t1000\t12\t1000\t1001\n")
    sha = "ab" * 32
    open(os.path.join(dd, "SHA256SUMS.txt"), "w").write(f"{sha}  fClaHyb_v1.0.1_GarMac_LG.fa\n")
    stp, annp = os.path.join(dd, "st.tsv"), os.path.join(dd, "ann.tsv")
    states([st("A", "T1", 2.0)]).to_csv(stp, sep="\t", index=False)
    ANN.to_csv(annp, sep="\t", index=False)
    with pytest.raises(SystemExit, match="give --assembly-version"):
        nkmer_cli.main(["export", "--states", stp, "--annotation", annp, "--reference", fa, "--out", os.path.join(dd, "o")])
    assert nkmer_cli.main(["export", "--states", stp, "--annotation", annp, "--reference", fa, "--assembly-version", "v1.0.1",
                           "--out", os.path.join(dd, "o2")]) == 0
    prov = json.loads(open(os.path.join(dd, "o2", "dosage_long.tsv"), encoding="utf-8").readline()[len("#weave-provenance: "):])
    ref = [x for x in prov["inputs"] if x["role"] == "reference"][0]
    assert prov["assembly_version"] == "v1.0.1" and ref["sha256"] == sha and "not recomputed" in ref["sha256_source"]


# ---------------------------------------------------------------------------------------------- N9 / N10 / N11 (D7-1, D7-2, D7-4)
def test_N9_crosswalk_note_from_the_gene_id_columns_and_N11_panel_native(tmp_path):
    ann = pd.DataFrame([dict(feature_level="copy", native_id="c1", gene_id="LOC9", haplotype="Gar", contig="C_gar_LG01", start0=10, end=90)])
    E = pd.DataFrame([est("c1", "copy_presence", 1.0, "DETECTED", level="copy")])
    p = EX.export_all(str(tmp_path), estimates=E, annotation=ann, version="x")
    xw = rd(p["crosswalk"]).set_index("feature_id")
    assert "gene_id / haplotype columns" in xw.note["copy:Gar:LOC9"] and "not a key across genomes" in xw.note["copy:Gar:LOC9"]
    assert any("not a key across genomes" in h for h in head(p["annotation"]))


def test_N10_copy_key_column_is_the_way_out_for_two_copies_of_one_gene():
    T = pd.DataFrame([dict(target_id=f"fam|Gar|LOC1|C_gar_LG01:{q}", target_type="copy", target_class="fam", contig="C_gar_LG01", start0=q, end=q + 100,
                           strand="+", haplotype="Gar", family="fam", copy="") for q in (100, 5000)])
    with pytest.raises(ValueError, match="copy_key column"):
        EX.annotation_from_targets(T, levels=["family", "copy"])
    a = EX.annotation_from_targets(T.assign(copy_key=["Gar:LOC1", "Gar:LOC1:C_gar_LG01:5000"]), levels=["family", "copy"])
    ids = set(a.feature_id)
    assert {"copy:Gar:LOC1", "copy:Gar:LOC1:C_gar_LG01:5000"} <= ids
    import re
    for f in ids:
        if f.startswith("copy:"):
            assert re.match(r"^[A-Za-z0-9]+:.+$", f.split(":", 1)[1])               # contract COPY_BODY
    with pytest.raises(ValueError, match="disagrees"):
        EX.annotation_from_targets(T.assign(copy_key=["Mac:LOC1", "Gar:LOC1:C_gar_LG01:5000"]), levels=["family", "copy"])


def test_N10_copy_without_hap_and_gene_is_never_a_copy_id(tmp_path):
    p = EX.export_all(str(tmp_path), estimates=pd.DataFrame([est("c1", "copy_presence", 1.0, "DETECTED", level="copy")]), version="x")
    L = rd(p["long"])
    assert L.feature_id.tolist() == ["locus:c1"] and L.feature_level.tolist() == ["locus"]


# ---------------------------------------------------------------------------------------------- N12 (D8-2, D8-3)
def test_N12_unstated_policy_is_experimental():
    for p in ("", "nan", None):
        assert MT.policy_key(p) == "step:dosage_policy_not_stated" and MT.label("step:dosage_policy_not_stated") == MT.EXPERIMENTAL


def test_N12_gene_family_label_files_are_method_not_yet_correct(tmp_path):
    T = pd.DataFrame([dict(target_id="aerolysin_like|Gar|LOC1|C_gar_LG01:100", target_type="copy", target_class="aerolysin_like", contig="C_gar_LG01",
                           start0=100, end=300, strand="+", haplotype="Gar", family="aerolysin_like", copy="")])
    a = EX.annotation_from_targets(T, levels=["family", "copy"])
    E = pd.DataFrame([est("aerolysin_like|Gar|LOC1|C_gar_LG01:100", "copy_presence", 1.0, "DETECTED", level="copy")])
    p = EX.export_all(str(tmp_path), estimates=E, annotation=a, version="x")
    man = json.load(open(p["manifest"]))["maturity"]
    for k in ("annotation", "feature_sets", "plink_set", "vcf"):
        assert man[k] == MT.NOT_CORRECT, k
    assert any("membership_basis=panel label (not sequence-derived)" in h for h in head(p["feature_sets"]))
    vcf = open(p["vcf"], encoding="utf-8").read()
    assert "ID=GENE_FAMILY" in vcf and "membership_basis=panel label (not sequence-derived)" in vcf


# ---------------------------------------------------------------------------------------------- N13 (D9-1) + D2 VAL line
def test_N13_low_relative_to_cohort_is_a_flagged_value_with_a_declared_FT(tmp_path):
    S = states([st("A", "T1", 0.6, state="LOW_RELATIVE_TO_COHORT", policy="")])
    g = pd.DataFrame([dict(sample="A", target="T1", control_id="C05", gate_state="PASS", call_gate="PASS", assembly_version="v1")])   # bound (N22)
    p = EX.export_all(str(tmp_path), states=S, annotation=ANN, version="x", gate=g, assembly_version="v1")
    L = rd(p["long"])
    assert (L.state[0], L.value[0], L.quality[0]) == ("VALUE", 0.6, "FLAGGED")
    lines = open(p["vcf"], encoding="utf-8").read().splitlines()
    cell = [l for l in lines if not l.startswith("#")][0].split("\t")[9]
    assert cell.split(":")[-1] == "LOW_REL_COHORT"
    filters = {l.split("ID=")[1].split(",")[0] for l in lines if l.startswith("##FILTER")}
    assert set(EX.FT_WORDS) <= filters
    val = [l for l in lines if l.startswith("##FORMAT=<ID=VAL")][0]
    assert "not a copy number" in val


# ---------------------------------------------------------------------------------------------- N14 (D12-2, D12-3, D12-6)
def test_N14_two_names_of_one_attribute_that_differ_are_refused():
    with pytest.raises(ValueError, match="'family' and 'broodstock_family'"):
        RP.read_pedigree(pd.DataFrame(dict(fish_id=["A"], family=["F1"], broodstock_family=["F9"])))
    with pytest.raises(ValueError, match="'fish_id' and 'sample'.*declare the fish column"):
        RP.read_pedigree(pd.DataFrame(dict(sample=["SRR1"], fish_id=["CGA69"], family=["F1"])))
    d = RP.read_pedigree(pd.DataFrame(dict(sample=["SRR1"], fish_id=["CGA69"], family=["F1"])), fish_column="fish_id")
    assert d["sample"].tolist() == ["CGA69"]
    S11 = states([st("F%d" % i, "T1", 1.0) for i in range(6)])
    cov = pd.DataFrame(dict(fish_id=["F%d" % i for i in range(6)], family=["A"] * 3 + ["B"] * 3, broodstock_family=["X"] * 6, cc="CC1", population="P"))
    with pytest.raises(ValueError, match="different values"):
        EX.group_summary(EX.long_from_states(S11), cov)


# ---------------------------------------------------------------------------------------------- N15 (D1-8, D12-1, D12-4, D12-5)
def test_N15_fish_ids_with_white_space_are_refused():
    with pytest.raises(ValueError, match="white space"):
        EX.long_from_states(states([st("CGA69", "T1", 2.0), st("CGA69 ", "T1", 9.0)]))
    with pytest.raises(ValueError, match="white space"):
        RP.read_pedigree(pd.DataFrame(dict(fish_id=["CGA69 "], family=["F1"])))


def test_N15_fish_not_in_the_pedigree_get_a_contract_no_group_word(tmp_path):
    S = states([st("F%d" % i, "T1", 1.0 if i < 3 else 0.0, state="DOSAGE_ESTIMATED" if i < 3 else "NOT_FOUND", policy="") for i in range(9)])
    ped = pd.DataFrame(dict(fish_id=["F%d" % i for i in range(6)], family=["A"] * 3 + ["B"] * 3, cc="CC1", population="P"))
    p = EX.export_all(str(tmp_path), states=S, pedigree=ped, version="x")
    cov = rd(p["covariates"]).set_index("fish_id")
    assert cov.family["F7"] == "unassigned" and cov.family["F7"] in EX.NO_GROUP_WORDS and "not in pedigree table" in cov.group_reason["F7"]
    gs = rd(p["group_summary"])
    assert not (gs.group.astype(str).isin(["not in pedigree table", "unassigned"])).any()
    man = json.load(open(p["manifest"]))
    assert man["fish_not_in_pedigree"] == ["F6", "F7", "F8"] and man["n_fish_not_in_pedigree"] == 3


def test_N15_near_identical_fish_ids_warn_and_stay_two_fish(tmp_path):
    S = states([st("CGA69", "T1", 2.0), st("CGA069", "T1", 2.1)])
    with pytest.warns(UserWarning, match="CGA069 / CGA69"):
        p = EX.export_all(str(tmp_path), states=S, version="x")
    assert sorted(rd(p["long"]).fish_id) == ["CGA069", "CGA69"]
    assert json.load(open(p["manifest"]))["near_identical_fish_ids"] == [["CGA069", "CGA69"]]


# ---------------------------------------------------------------------------------------------- N16 (MRB-1, MRB-2, MRB-4)
def _registered(tmp_path, df, basis="sequence-derived (OrthoFinder HOG)", copy_column="copy_id", family_column="gene_family", md5=None):
    p = os.path.join(str(tmp_path), "members.tsv")
    df.to_csv(p, sep="\t", index=False)
    m = md5 or hashlib.md5(open(p, "rb").read()).hexdigest()
    reg = os.path.join(str(tmp_path), "MEMBERSHIP_REGISTRY.tsv")
    src = os.path.join(str(tmp_path), "N0.tsv")                       # K-N16: the method reference is a real file with its md5
    with open(src, "w") as fh:
        fh.write("HOG\tmembers\nN0.HOG1\tLOC1\n")
    pd.DataFrame([dict(path=p, md5=m, copy_column=copy_column, family_column=family_column, id_space="GFC", membership_basis=basis,
                       method_reference=src + " " + hashlib.md5(open(src, "rb").read()).hexdigest())]).to_csv(reg, sep="\t", index=False)
    return p, reg


@pytest.mark.parametrize("basis", ["LiftOn description label", "panel label", "not stated", ""])
def test_N16_label_based_membership_is_refused_whatever_the_values(tmp_path, basis):
    p, reg = _registered(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1", "Gar:LOC2"], gene_family=["aerolysin-like", "TRIM16-like"])), basis=basis)
    with pytest.raises(ValueError, match="membership_basis|id_space"):
        MB.load_family_membership(p, registry=reg)


def test_N16_md5_comes_from_the_registry_not_the_caller(tmp_path):
    p, reg = _registered(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1"], gene_family=["GFC1"])), md5="0" * 32)
    with pytest.raises(ValueError, match="not the registered md5"):
        MB.load_family_membership(p, registry=reg)
    with pytest.raises(ValueError, match="registry"):
        MB.load_family_membership(p, hashlib.md5(open(p, "rb").read()).hexdigest())        # the 0.4.1 call (path, md5) is refused


def test_N16_registered_membership_sets_gene_family_and_lifts_the_label(tmp_path):
    p, reg = _registered(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1"], gene_family=["GFC7"])))
    fm = MB.load_family_membership(p, registry=reg)
    T = pd.DataFrame([dict(target_id="aerolysin_like|Gar|LOC1|C_gar_LG01:100", target_type="copy", target_class="aerolysin_like", contig="C_gar_LG01",
                           start0=100, end=300, strand="+", haplotype="Gar", family="aerolysin_like", copy="")])
    a = EX.annotation_from_targets(T, levels=["family", "copy"])
    E = pd.DataFrame([est("aerolysin_like|Gar|LOC1|C_gar_LG01:100", "copy_presence", 1.0, "DETECTED", level="copy")])
    out = EX.export_all(str(tmp_path / "o"), estimates=E, annotation=a, version="x", family_membership=fm)
    ann = rd(out["annotation"]).set_index("feature_id")
    assert ann.gene_family["copy:Gar:LOC1"] == "GFC7"
    assert json.load(open(out["manifest"]))["maturity"]["feature_sets"] != MT.NOT_CORRECT
