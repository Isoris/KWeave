"""Planted tests of the GWAS / QTL exports (nkmer.export) and of the CLI steps `states`, `export` and the default states
of `dosage`. Synthetic fish, fake pedigree: no read set of a fish is opened."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from nkmer import result_state as RS, report as RP, export as EX  # noqa: E402
import test_report_states as TR  # noqa: E402


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """12 fish, 7 word sets. Family FA (4 fish): T3 words not found in all four. FB (4) and FC (4): T3 found.
    One FB fish has T2 at 5 % (LOW_RELATIVE_TO_COHORT), one FC fish T4 at 1 % (LOW_SIGNAL), one FC fish under depth
    with T5 at 0 (NOT_TESTABLE)."""
    fish = []
    for i in range(4):
        fish.append(TR.fake_fish(f"A{i}", scale={"T3": 0.0}, seed=100 + i))
    fish.append(TR.fake_fish("B0", scale={"T2": 0.05}, seed=110))
    fish += [TR.fake_fish(f"B{i}", seed=110 + i) for i in range(1, 4)]
    fish.append(TR.fake_fish("C0", scale={"T4": 0.01}, seed=120))
    fish.append(TR.fake_fish("C1", depth=4.0, scale={"T5": 0.0}, seed=121))
    fish += [TR.fake_fish(f"C{i}", seed=120 + i) for i in range(2, 4)]
    M = pd.concat(fish, ignore_index=True)
    ped = pd.DataFrame(dict(fish_id=[f"{f}{i}" for f in "ABC" for i in range(4)], family=["FA"] * 4 + ["FB"] * 4 + ["FC"] * 4,
                            CC=["CC1"] * 8 + ["CC2"] * 4, population=["P1"] * 12))
    ann = pd.DataFrame([dict(feature_level="word_set", native_id=f"T{i}", contig="chr1" if i < 6 else "chr2", start0=1000 * i, end=1000 * i + 500,
                             cluster="clusterX" if i in (2, 3) else "", family="famT", gene=f"gene{i}") for i in range(1, 7)])  # T7: no coordinates
    out = RP.result_report(M, pedigree=ped, max_flagged_share=0.5)
    d = str(tmp_path_factory.mktemp("export"))
    gate = pd.DataFrame(dict(target=[f"T{i}" for i in range(1, 8)], call_gate="PASS",       # every target passed its gate (planted)
                             assembly_version="fixture"))                                    # bound to the run (confirmation pass N22)
    paths = EX.export_all(d, states=out["states"], annotation=ann, pedigree=ped, contig_lengths=dict(chr1=50000, chr2=40000), version="test",
                          gate=gate, assembly_version="fixture")
    return dict(out=out, paths=paths, ped=ped, dir=d, M=M, ann=ann)


def read(p, **kw):
    """Export TSVs start with #weave-provenance / # coordinates / # maturity lines."""
    return pd.read_csv(p, sep="\t", comment="#", **kw)


def test_missing_states_have_no_value_and_a_reason_never_zero(run):
    L = read(run["paths"]["long"], keep_default_na=False, na_values=["NA"])
    assert list(L.columns) == list(EX.LONG_COLUMNS) and len(L) == 12 * 7
    g = L.set_index(["fish_id", "native_id"])
    for key, st in ((("A0", "T3"), "NOT_FOUND"), (("C0", "T4"), "LOW_SIGNAL"), (("C1", "T5"), "NOT_TESTABLE")):
        r = g.loc[key]
        assert r.state == st and r.tool_state == st and pd.isna(r.value) and r.missing_reason == st and r.quality == "MISSING"
    assert g.loc[("A0", "T3")].upper_bound_95 > 0 and g.loc[("A0", "T3")].estimate_before_state == 0
    assert pd.isna(g.loc[("C0", "T4")].upper_bound_95) and g.loc[("C0", "T4")].estimate_before_state > 0
    r = g.loc[("B0", "T2")]
    # a measured value, flagged (re-verify N13; 0.4.1 wrote PASS)
    assert r.state == "VALUE" and r.tool_state == "LOW_RELATIVE_TO_COHORT" and 0.25 < r.value < 1 and r.quality == "FLAGGED" and r.call_gate == "PASS"
    miss = L[L.state != "VALUE"]
    assert len(miss) == 6 and miss.value.isna().all() and (miss.missing_reason != "").all() and set(miss.tool_state) <= set(EX.MISSING_STATES)
    assert not (L.value == 0).any()
    assert (L.estimator[L.value.notna()] != "").all() and set(L.value_type) == {"kmer_dosage_estimate"}


def test_must_fail_a_value_in_a_missing_state_is_refused(run):
    L = EX.long_from_states(run["out"]["states"])
    L.loc[L.state == "NOT_FOUND", "value"] = 0.0
    with pytest.raises(ValueError, match="missing state carry a value"):
        EX.check_long(L)


def test_vcf_records_coordinates_and_missing_fields(run):
    """CR-87-10 / CR-ALL-6: the dosage is in VAL, GT is ./., no DS (the 0.4.0 version of this test pinned DS = dosage)."""
    lines = open(run["paths"]["vcf"], encoding="utf-8").read().splitlines()
    head = [l for l in lines if l.startswith("##")]
    assert lines[0] == "##fileformat=VCFv4.3" and any("not a copy number" in l for l in head)
    assert sum(l.startswith("##FORMAT=<ID=") for l in head) == 6 and "##contig=<ID=chr1,length=50000>" in head
    assert not any(l.startswith("##FORMAT=<ID=DS,") for l in head)
    cols = [l for l in lines if l.startswith("#CHROM")][0].split("\t")
    assert cols[9:] == [f"{f}{i}" for f in "ABC" for i in range(4)]
    recs = [l.split("\t") for l in lines if not l.startswith("#")]
    assert [r[2] for r in recs] == [f"word_set:T{i}" for i in range(1, 7)]          # T7 has no coordinates
    assert [(r[0], r[1]) for r in recs][:2] == [("chr1", "1001"), ("chr1", "2001")] and recs[-1][0] == "chr2"
    t3 = recs[2]
    info = dict(x.split("=") for x in t3[7].split(";"))
    assert info["END"] == "3500" and info["LEVEL"] == "word_set" and info["NS"] == "8" and info["CLUSTER"] == "clusterX" and info["NUNITS"] == "10"
    assert t3[8] == "GT:VAL:UB:ST:EST:FT" and t3[4] == "<KDOS>"
    a0 = t3[9 + cols[9:].index("A0")].split(":")
    assert a0[0] == "./." and a0[1] == "." and float(a0[2]) > 0 and a0[3] == "NOT_FOUND" and a0[5] == "NOT_FOUND"
    b1 = t3[9 + cols[9:].index("B1")].split(":")
    assert b1[0] == "./." and abs(float(b1[1]) - 10) < 1 and b1[2] == "." and b1[3] == "DOSAGE_ESTIMATED" and b1[4] == "ratio_of_sums" and b1[5] == "PASS"
    for r in recs:
        assert len(r) == 9 + 12 and all(len(c.split(":")) == 6 and c.split(":")[0] == "./." and c.split(":")[1] != "0" for c in r[9:])
    sk = read(run["paths"]["vcf_not_exported"])
    assert sk.feature_id.tolist() == ["word_set:T7"] and "no coordinates" in sk.reason[0]


def test_matrix_annotation_covariates_fam(run):
    m = read(run["paths"]["matrix"], index_col=0, na_values=["NA"])
    assert m.shape == (7, 12) and pd.isna(m.loc["word_set:T3", "A0"]) and abs(m.loc["word_set:T3", "B1"] - 10) < 1
    sm = read(run["paths"]["state_matrix"], index_col=0)
    assert sm.loc["word_set:T3", "A0"] == "NOT_FOUND" and sm.loc["word_set:T5", "C1"] == "NOT_TESTABLE"
    a = read(run["paths"]["annotation"], keep_default_na=False, na_values=["NA"])
    assert list(a.columns)[:len(EX.ANNOTATION_COLUMNS)] == list(EX.ANNOTATION_COLUMNS) and len(a) == 7
    r = a.set_index("feature_id").loc["word_set:T2"]
    assert (r.contig, r.start0, r.end, r.cluster, r.gene_family, r.n_units_reference, r.n_words) == ("chr1", 2000, 2500, "clusterX", "famT", 10, 600)
    c = read(run["paths"]["covariates"]).set_index("fish_id")
    assert (c.family["A0"], c.cc["C0"], c.population["B2"]) == ("FA", "CC2", "P1")
    assert (c.broodstock_family["A0"], c.network_component["C0"]) == ("FA", "CC2")      # 0.4.0 names: alias copies for one version
    assert c.n_NOT_FOUND["A0"] == 1 and c.n_features_with_value["A0"] == 6 and c.control_depth["C1"] < 5 < c.control_depth["A0"]
    fam = [l.split() for l in open(run["paths"]["fam"]).read().splitlines()]
    assert len(fam) == 12 and fam[0] == ["FA", "A0", "0", "0", "0", "-9"]


def test_group_summary_and_fixed_differences(run):
    s = read(run["paths"]["group_summary"], na_values=["NA"])
    r = s[(s.feature_id == "word_set:T3") & (s.group_type == "family")].set_index("group")
    assert (r.n_fish["FA"], r.n_NOT_FOUND["FA"], r.share_not_found_class["FA"], r.n_with_value["FB"], r.share_found_class["FB"]) == (4, 4, 1.0, 4, 1.0)
    allf = s[(s.feature_id == "word_set:T3") & (s.group_type == "all")].iloc[0]
    assert allf.n_fish == 12 and allf.n_with_value == 8 and abs(allf.dosage_median - 10) < 0.5
    f = read(run["paths"]["fixed_differences"], na_values=["NA"])
    fx = f[f.difference == "found_in_a_not_found_in_b"]
    assert set(zip(fx.feature_id, fx.group_type, fx.group_a, fx.group_b)) == {("word_set:T3", "family", "FB", "FA"),
                                                                              ("word_set:T3", "family", "FC", "FA")}
    # NEG-: CC1 = FA + FB is mixed for T3, so no component-level fixed difference; the under-depth fish does not create one for T5
    assert not len(f[(f.group_type == "cc") & (f.difference == "found_in_a_not_found_in_b")])
    assert not len(fx[fx.feature_id == "word_set:T5"])
    assert set(f.difference) == {"found_in_a_not_found_in_b"}                      # dosage-range rows are off by default
    L = EX.long_from_states(run["out"]["states"])
    L.loc[(L.native_id == "T1") & L.fish_id.str.startswith("A"), "value"] *= 3      # planted: family FA at 3 x for T1
    f2 = EX.fixed_differences(EX.group_summary(L, EX.covariates(L, run["ped"])), dosage_ranges=True)
    d = f2[(f2.difference == "dosage_ranges_disjoint_a_above_b") & (f2.feature_id == "word_set:T1") & (f2.group_type == "family")]
    assert {("FA", "FB"), ("FA", "FC")} <= set(zip(d.group_a, d.group_b))


def test_set_files(run):
    fs = read(run["paths"]["feature_sets"])
    assert set(fs.feature_id[fs.set_name == "cluster:clusterX"]) == {"word_set:T2", "word_set:T3"}
    txt = open(run["paths"]["plink_set"]).read()
    assert "cluster:clusterX\nword_set:T2\nword_set:T3\nEND\n" in txt
    sl = [l.split("\t") for l in open(run["paths"]["regenie_setlist"]).read().splitlines()]
    row = [x for x in sl if x[0] == "cluster:clusterX"][0]
    assert row[1:] == ["chr1", "2001", "word_set:T2,word_set:T3"]
    fam = [x for x in sl if x[0] == "gene_family:famT"][0]
    assert fam[1] == "chr1" and "word_set:T6" not in fam[3]            # the chr2 member is not in a chr1 set line
    assert open(run["paths"]["regenie_masks"]).read().splitlines()[-1] == "all_levels\tword_set"
    man = json.load(open(run["paths"]["manifest"]))
    assert man["n_rows_missing_with_reason"] == 6 and man["n_vcf_records"] == 6 and man["n_features_not_in_vcf"] == 1


def test_estimates_rows_and_annotation_from_targets():
    e = pd.DataFrame([dict(sample="X", level="family", group="famA", estimator="assembly_ratio", estimate=3.1, status="ESTIMATED", qc_flags=""),
                      dict(sample="X", level="copy", group="A_c1", estimator="copy_presence", estimate=0.9, status="DETECTED", qc_flags="FEW_REGIONS"),
                      dict(sample="X", level="copy", group="A_c2", estimator="copy_presence", estimate=0.0, status="NOT_DETECTED", qc_flags=""),
                      dict(sample="X", level="copy", group="A_c3", estimator="copy_presence", estimate=np.nan, status="UNRESOLVED", qc_flags=""),
                      dict(sample="X", level="control", group="CONTROL_HOLDOUT", estimator="holdout_ratio", estimate=1.0, status="ESTIMATED", qc_flags="")])
    L = EX.check_long(EX.long_from_estimates(e)).set_index("feature_id")
    # copies without <Hap>:<gene id> are exported at level locus, never as a copy: id (re-verify N10; 0.4.1 wrote copy:A_c1)
    assert len(L) == 4 and L.value["family:famA"] == 3.1 and L.quality["locus:A_c1"] == "FLAGGED;GATE_NOT_RUN"
    assert pd.isna(L.value["locus:A_c2"]) and L.missing_reason["locus:A_c2"] == "NOT_DETECTED" and L.estimate_before_state["locus:A_c2"] == 0
    assert L.state["locus:A_c2"] == "NOT_FOUND" and L.tool_state["locus:A_c2"] == "NOT_DETECTED" and L.state["locus:A_c3"] == "NOT_TESTABLE"
    t = pd.DataFrame([dict(target_id=f"A_c{i}", target_type="gene", target_class="famA", contig="chr1" if i < 3 else "chr9", start0=100 * i,
                           end=100 * i + 50, strand="+", family="famA", locus="L1" if i < 3 else "L2", copy=f"A_c{i}", haplotype="Gar",
                           gene_id=f"LOC{i}") for i in (1, 2, 3)])
    a = EX.annotation_from_targets(t, levels=["family", "locus", "copy"]).set_index("feature_id")
    assert (a.contig["copy:Gar:LOC1"], a.start0["copy:Gar:LOC1"], a.end["copy:Gar:LOC1"], a.parent_feature_id["copy:Gar:LOC1"]) == ("chr1", 100, 150, "locus:L1")
    assert (a.start0["locus:L1"], a.end["locus:L1"], a.parent_feature_id["locus:L1"]) == (100, 250, "family:famA")
    assert a.contig["family:famA"] == "" and a.n_contigs["family:famA"] == 2 and a.gene_family["copy:Gar:LOC2"] == "famA"


def test_cli_states_and_export_from_tables(run, tmp_path):
    cli = os.path.join(os.path.dirname(HERE), "nkmer_cli.py")
    met, ped, ann = (os.path.join(str(tmp_path), n) for n in ("metrics.tsv", "ped.tsv", "ann.tsv"))
    run["M"].to_csv(met, sep="\t", index=False)
    run["ped"].to_csv(ped, sep="\t", index=False)
    run["ann"].to_csv(ann, sep="\t", index=False)
    out = os.path.join(str(tmp_path), "o")
    r = subprocess.run([sys.executable, "-B", cli, "states", "--metrics", met, "--pedigree", ped, "--annotation", ann, "--out", out],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    S = pd.read_csv(os.path.join(out, "RESULT_STATE_per_fish_x_target.tsv"), sep="\t")
    assert S.result_state.value_counts().to_dict() == run["out"]["states"].result_state.value_counts().to_dict()
    assert os.path.isfile(os.path.join(out, "CC_REPORT_flagged_fish_x_target.tsv")) and os.path.isfile(os.path.join(out, "export", "dosage.vcf"))
    out2 = os.path.join(str(tmp_path), "o2")
    r = subprocess.run([sys.executable, "-B", cli, "export", "--states", os.path.join(out, "RESULT_STATE_per_fish_x_target.tsv"),
                        "--pedigree", ped, "--annotation", ann, "--out", out2], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    # the tables are equal; the provenance lines differ (command, inputs, time) by design
    a, b = ([l for l in open(os.path.join(d, "export" if d == out else "", "dosage_long.tsv")) if not l.startswith("#")] for d in (out, out2))
    assert a == b and len(a) > 1


def test_cli_dosage_writes_states_and_exports_by_default_and_not_with_no_states(tmp_path):
    """The 0.3.0 tables are written as before; the default run adds the result states (one row per level x group), the
    CC-aware report, the follow-up bookkeeping and export/ (copies with coordinates are VCF records); --no-states adds none."""
    import nkmer_cli
    from nkmer import fixture
    d = str(tmp_path)
    fx = fixture.build_fixture(os.path.join(d, "fixture"))
    fq = fixture.write_reads_fastq(fx, "POS-spike", os.path.join(d, "POS-spike.fastq.gz"))
    base = ["dosage", "--targets", fx.targets_tsv, "--targets-fasta", fx.targets_fasta, "--reference", fx.reference,
            "--exclude-fasta", fx.exclude_fasta, "--exclude-bed", fx.exclude_bed, "--cache-dir", os.path.join(d, "cache"), "--reads", f"POS-spike={fq}",
            "--assembly-version", "fixture"]          # not the default reference: its version must be given (re-verify N8)
    o1, o2 = os.path.join(d, "o1"), os.path.join(d, "o2")
    assert nkmer_cli.main(base + ["--out", o1]) == 0
    assert nkmer_cli.main(base + ["--out", o2, "--no-states"]) == 0
    old = ("sample_copy_estimates.tsv", "marker_counts.tsv", "control_depth.tsv", "mixture_components.tsv")
    for f in old:
        assert open(os.path.join(o1, f)).read() == open(os.path.join(o2, f)).read(), f
    assert not os.path.exists(os.path.join(o2, "RESULT_STATE_per_fish_x_target.tsv")) and not os.path.exists(os.path.join(o2, "export"))
    S = pd.read_csv(os.path.join(o1, "RESULT_STATE_per_fish_x_target.tsv"), sep="\t")
    e = pd.read_csv(os.path.join(o1, "sample_copy_estimates.tsv"), sep="\t")
    e = e[~e.level.isin(["control", "shared"])]
    assert set(S.result_state) <= set(RS.STATES) and len(S) > 0
    assert set(zip(S.level, S.group)) <= set(zip(e.level, e.group))
    L = read(os.path.join(o1, "export", "dosage_long.tsv"), keep_default_na=False, na_values=["NA"])
    assert len(L) == len(S) and L.value[L.state != "VALUE"].isna().all()
    recs = [l for l in open(os.path.join(o1, "export", "dosage.vcf")).read().splitlines() if not l.startswith("#")]
    assert len(recs) > 0 and all(l.split("\t")[8] == "GT:VAL:UB:ST:EST:FT" for l in recs)
    a = read(os.path.join(o1, "export", "feature_annotation.tsv"), keep_default_na=False, na_values=["NA"])
    assert (a.parent_feature_id != "").any() and a.start0.notna().any()
