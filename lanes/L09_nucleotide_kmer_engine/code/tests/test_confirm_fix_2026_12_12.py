"""Regression tests of the confirmation pass of 12 Dec 2026 on nkmer 0.4.2 (b3c6ab4), points N19-N24 and the N15 / N16
remainders of E:/_WL126_weave_toolkit_development_2026-12-12/verify/V_kweave_fix2/confirm_kweave.py. Each test is the
verifier's reproduction (same rows where possible); it passed wrongly on b3c6ab4. Synthetic fish only."""
import hashlib
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
from nkmer import export as EX, maturity as MT, membership as MB  # noqa: E402

warnings.simplefilter("ignore", MT.MethodNotYetCorrectWarning)

FISH = ["CGA101", "CGA102", "CGA103", "CGA104"]
ANN2 = pd.DataFrame([dict(feature_id="word_set:T1", contig="C_gar_LG01", start0=100, end=200, strand="+", haplotype="Gar", parent_feature_id="")])


def st(sample, target, v, state="DOSAGE_ESTIMATED", **kw):
    base = dict(dosage_upper_bound_95=np.nan, control_depth=30.0, policy="MAPQ0_included", state_flags="")
    return dict(base, sample=sample, target=target, result_state=state, dosage_estimate=v, **kw)


def est(rows):
    base = dict(estimator="direct_q", status="ESTIMATED", qc_flags="", note="")
    return pd.DataFrame([dict(base, **r) for r in rows])


def rd(p):
    return pd.read_csv(p, sep="\t", comment="#", keep_default_na=False, na_values=["NA"])


def head(p):
    return [l.rstrip("\n") for l in open(p, encoding="utf-8") if l.startswith("#")]


def man(p):
    return json.load(open(p["manifest"], encoding="utf-8"))


# ---------------------------------------------------------------------------------------------- N19 (N15b)
@pytest.mark.parametrize("bad,word", [("CGA 69", "white space"), ("CGA;69", "';'"), ("CGA,69", "','"), ("CGA=69", "'='"),
                                      ("CGA\u00e969", "non-ASCII"), ("CGA\t69", "white space")])
def test_N19_fish_ids_that_a_written_file_would_rewrite_are_refused(tmp_path, bad, word):
    S = pd.DataFrame([st(f, "T1", 2.0 + i) for i, f in enumerate([bad, "CGA_69", "CGA101"])])
    with pytest.raises(ValueError, match="fish id " + re.escape(repr(bad))) as e:
        EX.export_all(str(tmp_path), states=S, annotation=ANN2, version="x")
    assert word in str(e.value)


def test_N19_two_fish_ids_that_give_one_written_id_are_refused(tmp_path):
    with pytest.raises(ValueError, match="give one id"):
        EX.write_fam(pd.DataFrame(dict(fish_id=["CGA 69", "CGA_69"], family=["unassigned"] * 2)), str(tmp_path / "x.fam"))
    p = EX.export_all(str(tmp_path / "ok"), states=pd.DataFrame([st(f, "T1", 2.0) for f in ["CGA_69", "CGA69"]]), annotation=ANN2, version="x")
    vc = [l for l in open(p["vcf"]) if l.startswith("#CHROM")][0].rstrip("\n").split("\t")[9:]
    assert vc == ["CGA_69", "CGA69"]                                                    # ids never rewritten


# ---------------------------------------------------------------------------------------------- N15 remainder (N15a)
def test_N15_near_identical_ids_are_listed_in_the_header_as_well(tmp_path):
    S = pd.DataFrame([st(f, "T1", 2.0 + i) for i, f in enumerate(["CGA69", "CGA069", "cga101", "CGA101"])])
    with pytest.warns(UserWarning, match="near-identical"):
        p = EX.export_all(str(tmp_path), states=S, annotation=ANN2, version="x")
    assert sorted(rd(p["long"]).fish_id) == sorted(["CGA69", "CGA069", "cga101", "CGA101"])
    for f in ("long", "covariates", "group_summary"):
        assert any("near-identical fish ids" in h and "CGA069 / CGA69" in h and "CGA101 / cga101" in h for h in head(p[f])), f
    assert man(p)["near_identical_fish_ids"] == [["CGA069", "CGA69"], ["CGA101", "cga101"]]


# ---------------------------------------------------------------------------------------------- N16 remainder + N20 + N21
COPIES = ["fam|Gar|LOC1|C_gar_LG01:100", "fam|Gar|LOC2|C_gar_LG01:900"]
ANN6 = pd.DataFrame([dict(feature_level="copy", native_id=c, contig="C_gar_LG01", start0=100 + 800 * i, end=200 + 800 * i, haplotype="Gar")
                     for i, c in enumerate(COPIES)])
E6 = est([dict(sample=f, level="copy", group=c, estimator="copy_presence", estimate=1.0, status="DETECTED") for f in FISH for c in COPIES])


def _reg(tmp_path, df, basis="sequence clustering (MMseqs2)", id_space="HOGweave copy key", method_reference=None,
         family_column="family_id", name="members.tsv"):
    d = str(tmp_path)
    if method_reference is None:                                      # K-N16: a real file with its md5 (relative to the registry)
        with open(os.path.join(d, "clu.tsv"), "w") as fh:
            fh.write("cluster\tmember\nc1\tGar:LOC1\n")
        method_reference = "clu.tsv " + hashlib.md5(open(os.path.join(d, "clu.tsv"), "rb").read()).hexdigest()
    t = os.path.join(d, name)
    df.to_csv(t, sep="\t", index=False)
    reg = os.path.join(d, "reg_" + name)
    pd.DataFrame([dict(path=name, md5=hashlib.md5(open(t, "rb").read()).hexdigest(), copy_column="copy_id", family_column=family_column,
                       id_space=id_space, membership_basis=basis, method_reference=method_reference)]).to_csv(reg, sep="\t", index=False)
    return t, reg


@pytest.mark.parametrize("mref", ["", "F:/runs/mmseqs/clu.tsv", "a" * 32])
def test_N16_registry_basis_needs_a_method_reference_with_path_and_md5(tmp_path, mref):
    t, reg = _reg(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1"], family_id=["GFC1"])), method_reference=mref)
    with pytest.raises(ValueError, match="method_reference"):
        MB.load_family_membership(t, registry=reg)


def test_N16_label_form_values_are_counted_and_reported(tmp_path):
    t, reg = _reg(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1", "Gar:LOC2"], family_id=["aerolysin-like", "c-type_lectin_domain"])))
    fm = MB.load_family_membership(t, registry=reg)                                    # not refused by form alone
    assert fm.attrs["n_label_form_values"] == 2
    p = EX.export_all(str(tmp_path / "o"), estimates=E6, annotation=ANN6, family_membership=fm, version="x")
    assert any("label-form family values 2" in h for h in head(p["annotation"]))
    assert man(p)["family_membership"]["n_label_form_values"] == 2


def test_N20_membership_matching_no_copy_is_refused(tmp_path):
    t, reg = _reg(tmp_path, pd.DataFrame(dict(copy_id=COPIES, family_id="GFC0001")), id_space="panel copy id")
    fm = MB.load_family_membership(t, registry=reg)
    with pytest.raises(ValueError, match="0 of 2 copy features matched"):
        EX.export_all(str(tmp_path / "o"), estimates=E6, annotation=ANN6, family_membership=fm, version="x")


def test_N20_partial_membership_counts_and_keeps_the_label(tmp_path):
    t, reg = _reg(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1"], family_id=["GFC7"])))
    fm = MB.load_family_membership(t, registry=reg)
    p = EX.export_all(str(tmp_path / "o"), estimates=E6, annotation=ANN6, family_membership=fm, version="x")
    m = man(p)
    assert (m["family_membership"]["copies_matched"], m["family_membership"]["copies_not_matched"]) == (1, 1)
    assert m["maturity"]["feature_sets"] == MT.NOT_CORRECT and "step:gene_family_membership_partial" in m["maturity_reason"]["feature_sets"]
    assert m["membership_basis"] and "copies matched 1 of 2" in m["membership_basis"]
    assert any("1 of 2 copy features have no row" in h for h in head(p["annotation"]))
    p1 = EX.export_all(str(tmp_path / "half"), estimates=E6, annotation=ANN6, family_membership=fm, version="x", membership_min_share=0.5)
    assert man(p1)["maturity"]["feature_sets"] != MT.NOT_CORRECT
    p0 = EX.export_all(str(tmp_path / "none"), estimates=E6, annotation=ANN6, version="x")
    assert man(p0)["membership_basis"] == "no gene_family values"                      # never empty


def test_N21_hand_made_frame_with_registry_attrs_is_not_trusted(tmp_path):
    fake = pd.DataFrame(dict(copy_id=["Gar:LOC1"], gene_family=["aerolysin-like"]))
    fake.attrs["registry"] = "anything"
    with pytest.raises(ValueError, match="load_family_membership"):
        EX.export_all(str(tmp_path / "a"), estimates=E6, annotation=ANN6, family_membership=fake, version="x")
    t, reg = _reg(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1", "Gar:LOC2"], family_id=["GFC7", "GFC7"])))
    fm = MB.load_family_membership(t, registry=reg)
    edited = fm.copy()
    edited.attrs = dict(fm.attrs)
    edited.loc[0, "gene_family"] = "GFC9"                                              # same attrs, other rows
    with pytest.raises(ValueError, match="differs from the registered file"):
        EX.export_all(str(tmp_path / "b"), estimates=E6, annotation=ANN6, family_membership=edited, version="x")
    open(t, "a").write("Gar:LOC3\tGFC7\n")                                             # file changed after loading
    with pytest.raises(ValueError, match="not the registered md5"):
        EX.export_all(str(tmp_path / "c"), estimates=E6, annotation=ANN6, family_membership=fm, version="x")


# ---------------------------------------------------------------------------------------------- N22 (N5a)
def test_N22_gate_without_binding_columns_is_unbound(tmp_path):
    S = pd.DataFrame([st(f, "T1", 2.0) for f in FISH])
    g = pd.DataFrame(dict(sample="", target=["T1"], call_gate="PASS"))
    with pytest.raises(ValueError, match="UNBOUND"):
        EX.export_all(str(tmp_path / "r"), states=S, annotation=ANN2, gate=g, assembly_version="v1.0.2", version="x", require_bound_gate=True)
    p = EX.export_all(str(tmp_path / "u"), states=S, annotation=ANN2, gate=g, assembly_version="v1.0.2", version="x")
    L = rd(p["long"])
    assert set(L.quality) == {"PASS_UNBOUND"}
    m = man(p)
    assert m["gate_unbound"] is True
    for f in ("long", "matrix", "state_matrix", "vcf", "group_summary"):
        assert m["maturity"][f] != MT.TESTED and "step:gate_unbound" in m["maturity_reason"][f], f
    for f in ("long", "group_summary", "fixed_differences"):
        assert any(h.startswith("# gate: UNBOUND {no assembly_version / panel / run columns}") for h in head(p[f])), f
    vcf = open(p["vcf"], encoding="utf-8").read()
    assert "##FILTER=<ID=PASS_UNBOUND" in vcf and ":PASS_UNBOUND" in vcf
    pb = EX.export_all(str(tmp_path / "b"), states=S, annotation=ANN2, gate=g.assign(assembly_version="v1.0.2"), assembly_version="v1.0.2",
                       version="x", require_bound_gate=True)
    assert set(rd(pb["long"]).quality) == {"PASS"} and man(pb)["gate_unbound"] is False


def test_N22_cli_refuses_an_unbound_gate_by_default(tmp_path):
    import nkmer_cli
    d = str(tmp_path)
    stp, gp = os.path.join(d, "st.tsv"), os.path.join(d, "gate.tsv")
    pd.DataFrame([st(f, "T1", 2.0) for f in FISH]).to_csv(stp, sep="\t", index=False)
    pd.DataFrame(dict(sample="", target=["T1"], call_gate="PASS")).to_csv(gp, sep="\t", index=False)
    base = ["export", "--states", stp, "--gate", gp, "--assembly-version", "v1.0.2"]
    with pytest.raises(ValueError, match="UNBOUND"):
        nkmer_cli.main(base + ["--out", os.path.join(d, "o")])
    assert nkmer_cli.main(base + ["--no-require-bound-gate", "--out", os.path.join(d, "o2")]) == 0


# ---------------------------------------------------------------------------------------------- N23 (N3a-N3e)
def _n3(tmp_path, ncov, nref, estimator="direct_q"):
    E = est([dict(sample=f, level="family", group="famX", estimate=4.0, estimator=estimator, n_copies_covered=ncov, n_members_reference=nref) for f in FISH])
    return EX.export_all(str(tmp_path), estimates=E, version="x")


@pytest.mark.parametrize("estimator", ["direct_q", "copy_sum", "copy_presence"])
@pytest.mark.parametrize("ncov", [0, 3])
def test_N23_reference_count_zero_is_refused_for_every_estimator(tmp_path, estimator, ncov):
    with pytest.raises(ValueError, match="n_members_reference 0"):
        _n3(tmp_path, ncov, 0, estimator)


@pytest.mark.parametrize("ncov,nref,col,what", [("", "", "n_copies_covered", "an empty string"), ("abc", "10", "n_copies_covered", "'abc', not a number"),
                                                (3, "x", "n_members_reference", "'x', not a number")])
def test_N23_text_in_coverage_cells_is_refused_naming_column_and_row(tmp_path, ncov, nref, col, what):
    with pytest.raises(ValueError, match=f"column {col} row 0") as e:
        _n3(tmp_path, ncov, nref)
    assert what in str(e.value)


def test_N23_copy_sum_reason_names_what_is_missing_and_NA_stays_allowed(tmp_path):
    L = rd(_n3(tmp_path / "a", 3, np.nan, "copy_sum")["long"])
    assert set(L.state) == {"NOT_TESTABLE"} and "n_members_reference not given (NA)" in L.missing_reason[0] and "n_copies_covered" not in L.missing_reason[0].split(" not given")[0]
    L2 = rd(_n3(tmp_path / "b", np.nan, np.nan)["long"])                               # direct_q without coverage: the engine writes NA
    assert set(L2.state) == {"VALUE"} and (L2.value == 4.0).all()


# ---------------------------------------------------------------------------------------------- N24 (CK_2, CK_3)
def _ck(tmp_path, keys, contig_lengths=None):
    rows, ann = [], []
    for i, (nat, key) in enumerate(keys):
        for f in FISH:
            rows.append(dict(sample=f, level="copy", group=nat, estimator="copy_presence", estimate=1.0 + i, status="DETECTED", n_copies_covered=np.nan,
                             n_members_reference=np.nan))
        ann.append(dict(feature_level="copy", native_id=nat, copy_key=key, contig="C_gar_LG01", start0=100 + i * 1000, end=200 + i * 1000, strand="+",
                        haplotype="Gar", parent_feature_id=""))
    return EX.export_all(str(tmp_path), estimates=est(rows), annotation=pd.DataFrame(ann), contig_lengths=contig_lengths, version="x")


def test_N24_copy_key_suffix_must_be_the_copys_own_coordinates(tmp_path):
    with pytest.raises(ValueError, match="names C_mac_LG05:100 but the copy lies at C_gar_LG01:100"):
        _ck(tmp_path / "3", [("c1", "Gar:LOC7:C_mac_LG05:100"), ("c2", "Gar:LOC7")])
    with pytest.raises(ValueError, match="names C_gar_LG99:999999999"):
        _ck(tmp_path / "2", [("c1", "Gar:LOC7:C_gar_LG99:999999999"), ("c2", "Gar:LOC8")], contig_lengths={"C_gar_LG01": 5000})
    p = _ck(tmp_path / "ok", [("c1", "Gar:LOC7"), ("c2", "Gar:LOC7:C_gar_LG01:1100")], contig_lengths={"C_gar_LG01": 5000})
    assert sorted(set(rd(p["long"]).feature_id)) == ["copy:Gar:LOC7", "copy:Gar:LOC7:C_gar_LG01:1100"]
    with pytest.raises(ValueError, match="outside C_gar_LG01"):
        EX.check_copy_key_coordinates(pd.DataFrame([dict(feature_id="copy:Gar:LOC7:C_gar_LG01:1100", contig="C_gar_LG01", start0=1100)]),
                                      {"C_gar_LG01": 1000})
    with pytest.raises(ValueError, match="not in the contig lengths"):
        EX.check_copy_key_coordinates(pd.DataFrame([dict(feature_id="copy:Gar:LOC7:C_gar_LG01:1100", contig="C_gar_LG01", start0=1100)]),
                                      {"C_gar_LG02": 5000})


# ---------------------------------------------------------------------------------------------- doc: GENE_FAMILY INFO line
def test_doc_gene_family_info_line_only_when_a_feature_carries_one(tmp_path):
    p = EX.export_all(str(tmp_path / "no"), states=pd.DataFrame([st(f, "T1", 2.0) for f in FISH]), annotation=ANN2, version="x")
    assert "ID=GENE_FAMILY" not in open(p["vcf"], encoding="utf-8").read()
    p2 = EX.export_all(str(tmp_path / "yes"), states=pd.DataFrame([st(f, "T1", 2.0) for f in FISH]), annotation=ANN2.assign(gene_family="famT"), version="x")
    assert "ID=GENE_FAMILY" in open(p2["vcf"], encoding="utf-8").read()
