"""Regression tests of the verify-defeat pass of 12 Dec 2026 on nkmer 0.4.0 (7ef3b67), cases K1-K11 of
E:/_WL126_weave_toolkit_development_2026-12-12/verify/B1_archweave_kweave/defeat_kweave.py. Each test is the verifier's
case; it failed on 7ef3b67 and passes on the fix branch. Synthetic fish only."""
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
from nkmer import export as EX, maturity as MT, report as RP  # noqa: E402


def states(rows):
    base = dict(dosage_upper_bound_95=np.nan, control_depth=30.0, policy="P1", state_flags="")
    return pd.DataFrame([dict(base, **r) for r in rows])


def read(p, **kw):
    return pd.read_csv(p, sep="\t", comment="#", **kw)


TWO_POLICIES = [dict(sample="CGA69", target="T1", result_state="DOSAGE_ESTIMATED", dosage_estimate=2.0, policy="MAPQ0_included"),
                dict(sample="CGA69", target="T1", result_state="DOSAGE_ESTIMATED", dosage_estimate=9.0, policy="MAPQ20_or_more")]


# ---------------------------------------------------------------------------------------------- D1 / CR-87-5 (K1)
def test_K1_two_policies_for_one_cell_are_refused_in_either_order(tmp_path):
    S = states(TWO_POLICIES)
    for i, s in enumerate((S, S.iloc[::-1].reset_index(drop=True))):
        with pytest.raises(ValueError, match="more than one row.*MAPQ0_included.*MAPQ20_or_more|more than one row.*MAPQ20_or_more.*MAPQ0_included"):
            EX.export_all(str(tmp_path / f"o{i}"), states=s, version="t")


def test_K1_named_selection_gives_the_same_row_in_either_order_and_names_it(tmp_path):
    S = states(TWO_POLICIES)
    vals = []
    for i, s in enumerate((S, S.iloc[::-1].reset_index(drop=True))):
        p = EX.export_all(str(tmp_path / f"o{i}"), states=s, version="t", selection=dict(policy="MAPQ0_included"))
        L = read(p["long"])
        assert len(L) == 1 and L.estimator[0] == "ratio_of_sums|policy=MAPQ0_included"
        vals.append(float(L.value[0]))
        prov = json.loads(open(p["long"], encoding="utf-8").readline()[len("#weave-provenance: "):])
        assert prov["selection"] == {"policy": "MAPQ0_included"}
    assert vals == [2.0, 2.0]


def test_K1_export_default_marks_one_combination_and_two_marks_are_refused(tmp_path):
    S = states(TWO_POLICIES).assign(export_default=["no", "yes"])
    L = read(EX.export_all(str(tmp_path / "a"), states=S, version="t")["long"])
    assert L.value.tolist() == [9.0] and L.policy.tolist() == ["MAPQ20_or_more"]
    with pytest.raises(ValueError, match="exactly one combination"):
        EX.export_all(str(tmp_path / "b"), states=S.assign(export_default=["yes", "yes"]), version="t")


# ---------------------------------------------------------------------------------------------- D2 / D11 (K2, K2b)
def test_K2_vcf_has_no_DS_the_dosage_is_in_VAL_and_GT_is_missing(tmp_path):
    S = states([dict(sample="CGA69", target="T1", result_state="DOSAGE_ESTIMATED", dosage_estimate=7.23),
                dict(sample="CGA315", target="T1", result_state="NOT_FOUND", dosage_estimate=0.0, dosage_upper_bound_95=0.2)])
    ann = pd.DataFrame([dict(feature_id="word_set:T1", contig="C_gar_LG01", start0=100, end=200, strand="+", haplotype="Gar", parent_feature_id="")])
    p = EX.export_all(str(tmp_path), states=S, annotation=ann, version="t")
    lines = open(p["vcf"], encoding="utf-8").read().splitlines()
    rec = [l.split("\t") for l in lines if not l.startswith("#")]
    assert rec[0][4] == "<KDOS>" and rec[0][8] == "GT:VAL:UB:ST:EST:FT"
    assert rec[0][9].split(":")[:2] == ["./.", "7.23"] and rec[0][10].split(":")[:3] == ["./.", ".", "0.2"]
    assert not any("ID=DS," in l for l in lines)


def test_K2b_no_vcf_with_zero_records_and_the_manifest_says_so(tmp_path):
    S = states([dict(sample="CGA69", target="T1", result_state="DOSAGE_ESTIMATED", dosage_estimate=7.23)])
    p = EX.export_all(str(tmp_path), states=S, version="t")
    assert "vcf" not in p and not os.path.exists(os.path.join(str(tmp_path), "dosage.vcf"))
    man = json.load(open(p["manifest"]))
    assert man["n_vcf_records"] == 0 and "no VCF with 0 records" in man["files_not_written"]["vcf"]


# ---------------------------------------------------------------------------------------------- D6 (K3)
def test_K3_every_tsv_starts_with_provenance_coordinates_and_maturity(tmp_path):
    ped = os.path.join(str(tmp_path), "ped.tsv")
    pd.DataFrame(dict(fish_id=["CGA69", "CGA315"], family=["F1", "F2"], cc=["CC1", "CC1"], population=["P", "P"])).to_csv(ped, sep="\t", index=False)
    S = states([dict(sample="CGA69", target="T1", result_state="DOSAGE_ESTIMATED", dosage_estimate=7.23),
                dict(sample="CGA315", target="T1", result_state="NOT_FOUND", dosage_estimate=0.0, dosage_upper_bound_95=0.2)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MT.MethodNotYetCorrectWarning)
        p = EX.export_all(str(tmp_path / "o"), states=S, pedigree=ped, version="t", assembly_version="v1.0.2",
                          frame="GCA_048129225.1|GCA_048129245.1", inputs=[("pedigree / fish covariates", ped)])
    for name in ("long", "annotation", "covariates", "matrix", "state_matrix", "group_summary", "fixed_differences", "feature_sets",
                 "vcf_not_exported", "crosswalk"):
        head = open(p[name], encoding="utf-8").readlines()[:3]
        assert head[0].startswith("#weave-provenance: ") and head[1] == "# coordinates: 0-based half-open\n" and head[2].startswith("# maturity: ["), name
        prov = json.loads(head[0][len("#weave-provenance: "):])
        assert prov["tool"] == "KWeave nkmer" and prov["tool_version"] == "t" and prov["assembly"] == "fClaHyb" and prov["assembly_version"] == "v1.0.2"
        assert prov["frame"].startswith("GCA_") and prov["coordinates"] == "0-based half-open"
        ped_in = [x for x in prov["inputs"] if x["role"] == "pedigree / fish covariates"][0]
        assert len(ped_in["md5"]) == 32 and ped_in["path"].endswith("ped.tsv")
        assert any(x["role"] == "state rows" and len(x["md5"]) == 32 for x in prov["inputs"])


def test_K3_cli_passes_the_assembly_version(tmp_path):
    import nkmer_cli
    st = os.path.join(str(tmp_path), "st.tsv")
    states([dict(sample="CGA69", target="T1", result_state="DOSAGE_ESTIMATED", dosage_estimate=2.0)]).to_csv(st, sep="\t", index=False)
    out = os.path.join(str(tmp_path), "o")
    assert nkmer_cli.main(["export", "--states", st, "--out", out]) == 0
    prov = json.loads(open(os.path.join(out, "dosage_long.tsv"), encoding="utf-8").readline()[len("#weave-provenance: "):])
    assert prov["assembly_version"] == "v1.0.2" and "nkmer_paths.json" in prov["assembly_version_source"]
    a = read(os.path.join(out, "feature_annotation.tsv"), keep_default_na=False)
    assert set(a.assembly_version) == {"v1.0.2"}


# ---------------------------------------------------------------------------------------------- D4 (K4)
def test_K4_two_native_ids_that_clean_to_one_feature_id_are_refused(tmp_path):
    S = states([dict(sample="CGA69", target="fam A", result_state="DOSAGE_ESTIMATED", dosage_estimate=1.0),
                dict(sample="CGA69", target="fam_A", result_state="DOSAGE_ESTIMATED", dosage_estimate=5.0)])
    with pytest.raises(ValueError, match="collide.*'fam A'.*'fam_A'|collide.*'fam_A'.*'fam A'"):
        EX.export_all(str(tmp_path), states=S, version="t")


# ---------------------------------------------------------------------------------------------- D3 (K5, K5b)
def test_K5_partial_copy_sum_and_subset_are_not_group_values():
    E = pd.DataFrame([dict(sample="CGA69", level="family", group="famA", estimator="copy_sum", estimate=1.0, status="ESTIMATED", qc_flags="",
                           note="sum of copy values over 1 of 10 copies with copy-specific markers (M130 fallback)"),
                      dict(sample="CGA69", level="family", group="famB", estimator="direct_q", estimate=3.0, status="ESTIMATED_SUBSET_OF_COPIES", qc_flags="",
                           note="dosage of those 2 copies, not of the whole group", n_copies_covered=2, n_members_reference=5),
                      dict(sample="CGA69", level="family", group="famC", estimator="copy_sum", estimate=1.0, status="ESTIMATED", qc_flags="",
                           note="sum over 1 of 10", n_copies_covered=1, n_members_reference=10),
                      dict(sample="CGA69", level="family", group="famD", estimator="copy_sum", estimate=4.0, status="ESTIMATED", qc_flags="",
                           note="sum over 4 of 4", n_copies_covered=4, n_members_reference=4)])
    L = EX.long_from_estimates(E).set_index("native_id")
    for g in ("famA", "famB", "famC"):
        r = L.loc[g]
        assert r.state == "NOT_TESTABLE" and pd.isna(r.value) and r.quality == "MISSING" and r.estimate_before_state > 0, g
    assert "unknown" in L.missing_reason["famA"]
    assert "2 of 5 copies covered (share 0.40)" in L.missing_reason["famB"] and "1 of 10 copies covered (share 0.10)" in L.missing_reason["famC"]
    assert L.note["famA"].startswith("sum of copy values over 1 of 10") and L.n_copies_covered["famC"] == 1 and L.n_copies_reference["famC"] == 10
    assert L.state["famD"] == "VALUE" and L.value["famD"] == 4.0                       # all copies covered: a group value


def test_K5_dosage_copy_sum_over_some_copies_is_labelled_a_subset():
    from nkmer import dosage
    ctx = dict(member_copy_values=[1.0, np.nan, 0.5], n_members=3)
    r = dosage.est_copy_sum(ctx)
    assert r["status"] == "ESTIMATED_SUBSET_OF_COPIES" and r["n_copies_covered"] == 2
    assert dosage.est_copy_sum(dict(member_copy_values=[1.0, 0.5], n_members=2))["status"] == "ESTIMATED"


# ---------------------------------------------------------------------------------------------- D9 (K6)
def test_K6_a_status_outside_the_state_map_stops_the_export():
    E = pd.DataFrame([dict(sample="CGA69", level="copy", group="c1", estimator="copy_presence", estimate=0.4, status="DETECTED_BELOW_CUT", qc_flags="")])
    with pytest.raises(ValueError, match="DETECTED_BELOW_CUT.*not in the state map"):
        EX.long_from_estimates(E)
    with pytest.raises(ValueError, match="not in the state map"):
        EX.long_from_states(states([dict(sample="X", target="T1", result_state="DOSAGE_ESTIMATED_MAYBE", dosage_estimate=1.0)]))


# ---------------------------------------------------------------------------------------------- CR-ALL-3 (K7)
def test_K7_contract_state_and_tool_state_side_by_side():
    L = EX.long_from_states(states([dict(sample="A", target="T1", result_state="LOW_RELATIVE_TO_COHORT", dosage_estimate=0.4),
                                    dict(sample="A", target="T2", result_state="NOT_FOUND_JUNCTION_SUPPORTED", dosage_estimate=0.0)])).set_index("native_id")
    assert {"state", "tool_state", "missing_reason"} <= set(EX.LONG_COLUMNS)
    assert (L.state["T1"], L.tool_state["T1"], L.missing_reason["T1"]) == ("VALUE", "LOW_RELATIVE_TO_COHORT", "")
    assert (L.state["T2"], L.tool_state["T2"]) == ("NOT_FOUND", "NOT_FOUND_JUNCTION_SUPPORTED") and pd.isna(L.value["T2"])
    assert set(L.state) <= set(EX.CONTRACT_STATES)


# ---------------------------------------------------------------------------------------------- D7 / CR-87-1 (K8)
def test_K8_copy_feature_id_is_the_suite_copy_key_with_the_panel_id_in_native_id(tmp_path):
    t = pd.DataFrame([dict(target_id="aerolysin_like|Gar|LOC128520195|C_gar_LG01:11672525", target_type="copy", target_class="aerolysin_like",
                           contig="C_gar_LG01", start0=11672524, end=11673000, strand="+", haplotype="Gar", family="aerolysin_like", copy="")])
    a = EX.annotation_from_targets(t, levels=["family", "copy"]).set_index("feature_id")
    assert "copy:Gar:LOC128520195" in a.index and a.native_id["copy:Gar:LOC128520195"] == t.target_id[0]
    assert a.gene_family["copy:Gar:LOC128520195"] == "aerolysin_like" and a.parent_feature_id["copy:Gar:LOC128520195"] == "family:aerolysin_like"
    E = pd.DataFrame([dict(sample="CGA69", level="copy", group=t.target_id[0], estimator="copy_presence", estimate=1.0, status="DETECTED", qc_flags="")])
    p = EX.export_all(str(tmp_path), estimates=E, annotation=a.reset_index(), version="t")
    L = read(p["long"])
    assert L.feature_id.tolist() == ["copy:Gar:LOC128520195"] and L.native_id.tolist() == [t.target_id[0]]
    xw = read(p["crosswalk"])
    r = xw[xw.feature_id == "copy:Gar:LOC128520195"].iloc[0]
    assert r.native_id == t.target_id[0] and "anchor is not read" in r.note
    assert not any(c in L.feature_id[0] for c in ("C_gar_LG01", "11672525"))      # no coordinate in the id


def test_K8_two_panel_copies_of_one_gene_on_one_haplotype_are_refused():
    t = pd.DataFrame([dict(target_id=f"fam|Gar|LOC1|C_gar_LG01:{p}", target_type="copy", target_class="fam", contig="C_gar_LG01", start0=p, end=p + 100,
                           strand="+", haplotype="Gar", family="fam", copy="") for p in (100, 5000)])
    with pytest.raises(ValueError, match="collide"):
        EX.annotation_from_targets(t, levels=["family", "copy"])


# ---------------------------------------------------------------------------------------------- CR-ALL-2 / CR-87-6 / D12 (K9)
def test_K9_fish_ids_unchanged_and_contract_fish_columns():
    L = EX.long_from_states(states([dict(sample="CGA69", target="T1", result_state="DOSAGE_ESTIMATED", dosage_estimate=2.0),
                                    dict(sample="CGA069", target="T1", result_state="DOSAGE_ESTIMATED", dosage_estimate=2.1)]))
    cov = EX.covariates(L)
    assert sorted(L.fish_id) == ["CGA069", "CGA69"]
    assert list(cov.columns)[:7] == ["fish_id", "family", "cc", "population", "group_reason", "broodstock_family", "network_component"]
    assert set(cov.family) == {"unassigned"} and set(cov.group_reason.str.split(";").str[0]) == {"family: no pedigree table given"}


def test_D12_a_fish_listed_twice_with_two_families_is_refused():
    ped = pd.DataFrame(dict(fish_id=["CGA69", "CGA69", "CGA70"], family=["F1", "F2", "F1"], cc=["CC1", "CC1", "CC1"]))
    with pytest.raises(ValueError, match="more than once.*CGA69"):
        RP.read_pedigree(ped)
    same = pd.DataFrame(dict(fish_id=["CGA69", "CGA69"], family=["F1", "F1"], cc=["CC1", "CC1"]))
    assert len(RP.read_pedigree(same)) == 1                                       # an exact repeat is one fish


def test_CR876_broodlink_covariates_read_by_name():
    ped = pd.DataFrame(dict(fish_id=["CGA69"], family=["F3"], cc=["CC2"], population=["P1"]))
    d = RP.read_pedigree(ped)
    assert (d["sample"][0], d["family"][0], d["cc"][0]) == ("CGA69", "F3", "CC2")
    # 0.4.1 ignored a disagreeing old-name column; since the re-verify (N14) two names of one attribute must agree
    with pytest.raises(ValueError, match="'cc' and 'network_component'"):
        RP.read_pedigree(ped.assign(network_component=["IGNORED"]))
    assert RP.read_pedigree(ped.assign(network_component=["CC2"]))["cc"][0] == "CC2"


# ---------------------------------------------------------------------------------------------- D5 (K10)
GATE = pd.DataFrame([dict(sample="", target="T1", control_id="C05", gate_state="FAIL_RULE", call_gate="FAIL", allowed_not_tested_reason=""),
                     dict(sample="", target="T2", control_id="C13", gate_state="ALLOWED_NOT_TESTED", call_gate="PASS",
                          allowed_not_tested_reason="region-versus-full parity not run (author allow-list)"),
                     dict(sample="", target="T2", control_id="C05", gate_state="PASS", call_gate="PASS", allowed_not_tested_reason="")]
                    ).assign(run_id="t")              # bound to the run (confirmation pass N22); the exports below give binding run_id t
ROWS3 = [dict(sample="A", target=t, result_state="DOSAGE_ESTIMATED", dosage_estimate=2.0, policy="") for t in ("T1", "T2", "T3")]


def test_K10_without_a_gate_a_value_is_not_PASS():
    L = EX.long_from_states(states([dict(sample="CGA69", target="T1", result_state="DOSAGE_ESTIMATED", dosage_estimate=2.0)]))
    assert "call_gate" in EX.LONG_COLUMNS and L.call_gate[0] == "NOT_RUN" and L.quality[0] == "GATE_NOT_RUN"


def test_K10_a_failed_gate_changes_the_export(tmp_path):
    S = states(ROWS3)
    no = read(EX.export_all(str(tmp_path / "no"), states=S, version="t")["long"]).set_index("native_id")
    p = EX.export_all(str(tmp_path / "g"), states=S, version="t", gate=GATE, binding=dict(run_id="t"))
    g = read(p["long"], keep_default_na=False, na_values=["NA"]).set_index("native_id")
    assert no.value["T1"] == 2.0 and no.call_gate["T1"] == "NOT_RUN"
    assert g.call_gate["T1"] == "FAIL" and pd.isna(g.value["T1"]) and g.state["T1"] == "NOT_TESTABLE" and "C05 FAIL_RULE" in g.missing_reason["T1"]
    assert g.estimate_before_state["T1"] == 2.0 and g.tool_state["T1"] == "DOSAGE_ESTIMATED"
    assert g.call_gate["T2"] == "PASS_ALLOWED_NOT_TESTED" and g.value["T2"] == 2.0 and g.quality["T2"] == "PASS"
    assert g.call_gate["T3"] == "NOT_RUN" and g.quality["T3"] == "GATE_NOT_RUN"
    head = open(p["long"], encoding="utf-8").read()
    assert "# call_gate: rule withhold_failed" in head and "C13 ALLOWED_NOT_TESTED" in head
    man = json.load(open(p["manifest"]))
    assert man["call_gate"]["values_withheld"] == 1 and any("C13 ALLOWED_NOT_TESTED" in k for k in man["call_gate"]["allowed_not_tested"])
    f = read(EX.export_all(str(tmp_path / "f"), states=S, version="t", gate=GATE, binding=dict(run_id="t"), gate_rule="flag")["long"]).set_index("native_id")
    assert f.value["T1"] == 2.0 and f.quality["T1"] == "GATE_FAIL"
    w = read(EX.export_all(str(tmp_path / "w"), states=S, version="t", gate=GATE, binding=dict(run_id="t"), gate_rule="withhold_not_pass")["long"]).set_index("native_id")
    assert pd.isna(w.value["T3"]) and w.state["T3"] == "NOT_TESTABLE" and w.value["T2"] == 2.0


# ---------------------------------------------------------------------------------------------- D8
def test_D8_files_take_the_lowest_label_of_what_they_hold(tmp_path):
    S = states([dict(sample="A", target="T1", result_state="DOSAGE_ESTIMATED", dosage_estimate=2.0, policy="MAPQ20_or_more"),
                dict(sample="B", target="T1", result_state="DOSAGE_ESTIMATED", dosage_estimate=2.0, policy="MAPQ20_or_more")])
    ped = pd.DataFrame(dict(fish_id=["A", "B"], family=["F1", "F2"], cc=["CC1", "CC1"]))
    with pytest.warns(MT.MethodNotYetCorrectWarning, match="pedigree_family_cc_broodlink"):
        p = EX.export_all(str(tmp_path), states=S, pedigree=ped, version="t")
    man = json.load(open(p["manifest"]))["maturity"]
    assert man["long"] == MT.EXPERIMENTAL and man["matrix"] == MT.EXPERIMENTAL
    for k in ("covariates", "fam", "group_summary", "fixed_differences"):
        assert man[k] == MT.NOT_CORRECT, k
    assert open(p["covariates"], encoding="utf-8").readlines()[2].startswith("# maturity: [METHOD NOT YET CORRECT]")
    assert open(p["long"], encoding="utf-8").readlines()[2].startswith("# maturity: [EXPERIMENTAL]")
    assert MT.policy_key("minQ=0|drop=0x900|dup=keep|pair=both") is None and MT.policy_key("P1") == "step:dosage_policy_not_in_maturity_map"


# ---------------------------------------------------------------------------------------------- D10
def test_D10_default_reference_is_v102_with_the_registered_hash():
    cfg = json.load(open(os.path.join(CODE, "nkmer_paths.json")))
    assert "v1.0.2" in cfg["reference"] and cfg["assembly_version"] == "v1.0.2"
    assert cfg["reference_sha256"] == "38af451986484af928a2e85324e20c4b593330fcb138d913f3023cea8c9d8dd4"
    sums = r"D:\fClaHyb_v1.0.2_2026-11-29\SHA256SUMS.txt"
    if os.path.isfile(sums):                                                        # the registered hash, never recomputed here
        line = [l.split() for l in open(sums) if l.strip().endswith(os.path.basename(cfg["reference"]))][0]
        assert line[0] == cfg["reference_sha256"]


# ---------------------------------------------------------------------------------------------- K11 (unchanged behaviour, new names)
def test_K11_fixed_differences_use_the_family_column():
    S = states([dict(sample="F%d" % i, target="T1", result_state="DOSAGE_ESTIMATED" if i < 3 else "NOT_FOUND", dosage_estimate=1.0 if i < 3 else 0.0)
                for i in range(6)])
    L = EX.long_from_states(S)
    cov = pd.DataFrame(dict(fish_id=["F%d" % i for i in range(6)], family=["A"] * 3 + ["B"] * 3, cc="CC1", population="P"))
    fx = EX.fixed_differences(EX.group_summary(L, cov))
    assert fx[["group_type", "group_a", "group_b", "difference"]].to_dict("records") == [
        dict(group_type="family", group_a="A", group_b="B", difference="found_in_a_not_found_in_b")]


def test_K11_a_covariate_table_with_the_0_4_0_names_still_groups():
    """the verifier's K11 input unchanged (broodstock_family / network_component): during the alias version it must give
    the same row as the new names, never 0 rows in silence"""
    S = states([dict(sample="F%d" % i, target="T1", result_state="DOSAGE_ESTIMATED" if i < 3 else "NOT_FOUND", dosage_estimate=1.0 if i < 3 else 0.0)
                for i in range(6)])
    L = EX.long_from_states(S)
    cov = pd.DataFrame(dict(fish_id=["F%d" % i for i in range(6)], broodstock_family=["A"] * 3 + ["B"] * 3, network_component="CC1", population="P"))
    fx = EX.fixed_differences(EX.group_summary(L, cov))
    assert fx[["group_type", "group_a", "group_b", "difference"]].to_dict("records") == [
        dict(group_type="family", group_a="A", group_b="B", difference="found_in_a_not_found_in_b")]
