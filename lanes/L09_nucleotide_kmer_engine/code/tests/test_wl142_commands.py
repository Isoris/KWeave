"""Planted tests of the WL142 command-line routes (18 Dec 2026): CRAM counting (dosage --cram), the gate command, the
follow-up command and export --family-membership. Made-up data only; no read set of a fish is opened, no WSL.

CRAM: the native route is checked twice. (1) With a planted samtools stand-in (a Python script that serves a BAM as
SAM text through the same argv, flags and header check): the pipeline gives exactly the counts of the BAM reader.
(2) With a real samtools, the same small read set as BAM and as CRAM gives identical counts; this test is SKIPPED
when samtools is not on PATH {missing runtime dependency}."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import nkmer  # noqa: E402
import nkmer_cli  # noqa: E402
from nkmer import bamio, fixture, gate, gate_controls as GC, maturity as MT  # noqa: E402
from nkmer.cramsource import CramSource, SamtoolsNotFoundError, find_samtools  # noqa: E402

warnings.simplefilter("ignore", MT.MethodNotYetCorrectWarning)
SAMTOOLS = shutil.which("samtools")
NO_SAMTOOLS = "samtools is not on PATH on this machine {missing runtime dependency}: the real BAM-against-CRAM identity test cannot run"

STANDIN = r'''
import os, sys
sys.path.insert(0, %r)
from nkmer import bamio
a = sys.argv[1:]
assert a[0] == "view", a
ref = a[a.index("-T") + 1]
if not os.path.isfile(ref):
    sys.exit("stand-in: reference missing")
path = a[-1]
hdr, recs = bamio.read_bam_records(path)
out = sys.stdout.buffer
if "-H" in a:
    out.write(hdr["text"].encode()); sys.exit(0)
F = int(a[a.index("-F") + 1], 0) if "-F" in a else 0
f = int(a[a.index("-f") + 1], 0) if "-f" in a else 0
for r in recs:
    if r[0] & F or (f and (r[0] & f) != f):
        continue
    out.write(bamio.format_sam_line(r, layout=11))
''' % CODE


# ------------------------------------------------------------------------------------------------ CRAM
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = str(tmp_path_factory.mktemp("wl142"))
    fx = fixture.build_fixture(os.path.join(tmp, "fixture"))
    fai = nkmer.core.read_fai(fx.reference)
    refs = [(n, v[0]) for n, v in fai.items()]
    hdr = "@HD\tVN:1.6\tSO:unsorted\n" + "".join(f"@SQ\tSN:{n}\tLN:{l}\n" for n, l in refs) + "@RG\tID:a\tPL:ILLUMINA\n"
    sample = "POS-1x"
    recs = []
    for i, (seq, q) in enumerate(fixture.simulate_reads(fx, sample, depth=12, error_rate=0.004, with_quality=True)):
        flag = 4 | (0x400 if i % 17 == 0 else 0) | (0x100 if i % 29 == 0 else 0) | (0x80 if i % 2 else 0x40) | 1 | 8
        recs.append(dict(name=f"r{i}", flag=flag, seq=seq, qual=list(q)))
    bam = bamio.write_bam(os.path.join(tmp, "reads.bam"), recs, references=refs, header_text=hdr)
    standin = os.path.join(tmp, "samtools_standin.py")
    with open(standin, "w") as fh:
        fh.write(STANDIN)
    fake_cram = os.path.join(tmp, "reads_standin.cram")          # the stand-in serves this BAM as if it were a CRAM
    shutil.copyfile(bam, fake_cram)
    return dict(tmp=tmp, fx=fx, bam=bam, standin=standin, fake_cram=fake_cram, sample=sample, n=len(recs))


def _count(world, src, cache):
    if "cat" not in world:                                         # one catalogue for every count of the module
        world["cat"] = nkmer.discover(world["fx"].targets, reference=world["fx"].reference, cache_dir=os.path.join(world["tmp"], "cat_cache"),
                                      exclude_fasta=world["fx"].exclude_fasta, exclude_bed=world["fx"].exclude_bed, log=None)
    cat = world["cat"]
    counts, _ = nkmer.count_reads(cat.markers.kmer_int.to_numpy(), cat.k, src, cache_dir=cache, source_id=src.source_id, log=None)
    return np.asarray(counts)


@pytest.mark.parametrize("minq,dup", [(0, True), (20, False)])
def test_POS_cram_native_route_counts_equal_the_bam_reader_standin(world, minq, dup):
    pol = nkmer.ReadPolicy(minq, 0x900, dup, "both")
    a = _count(world, nkmer.BamSource(world["bam"], sample="S", policy=pol, read_source="full"), os.path.join(world["tmp"], f"c_bam{minq}"))
    src = CramSource(world["fake_cram"], reference=world["fx"].reference, sample="S", policy=pol, launcher="native", samtools=world["standin"])
    b = _count(world, src, os.path.join(world["tmp"], f"c_cram{minq}"))
    assert a.sum() > 0 and np.array_equal(a, b)
    assert src.header_check["n_sq"] == len(nkmer.core.read_fai(world["fx"].reference))
    assert src.n_records == sum(1 for i in range(world["n"]) if i % 29)        # secondary records (0x100) dropped by -F 0x900


@pytest.mark.skipif(SAMTOOLS is None, reason=NO_SAMTOOLS)
def test_POS_bam_and_cram_of_the_same_reads_give_identical_counts(world):
    cram = os.path.join(world["tmp"], "reads_real.cram")
    subprocess.run([SAMTOOLS, "view", "-C", "-T", world["fx"].reference, "-o", cram, world["bam"]], check=True)
    for minq, dup in ((0, True), (20, False)):
        pol = nkmer.ReadPolicy(minq, 0x900, dup, "both")
        a = _count(world, nkmer.BamSource(world["bam"], sample="S", policy=pol), os.path.join(world["tmp"], f"r_bam{minq}"))
        b = _count(world, CramSource(cram, reference=world["fx"].reference, sample="S", policy=pol, launcher="native"),
                   os.path.join(world["tmp"], f"r_cram{minq}"))
        assert a.sum() > 0 and np.array_equal(a, b)


def test_NEG_cram_route_refuses_without_samtools_reference_or_fai(world, tmp_path, monkeypatch):
    monkeypatch.delenv("NKMER_SAMTOOLS", raising=False)
    with pytest.raises(SamtoolsNotFoundError, match="missing runtime dependency"):
        find_samtools(str(tmp_path / "no_such_samtools_binary"))
    with pytest.raises(ValueError, match="cram-reference"):
        CramSource(world["fake_cram"], reference=None, launcher="native", samtools=world["standin"]).preflight()
    ref = tmp_path / "r.fa"
    ref.write_text(">x\nACGT\n")
    with pytest.raises(FileNotFoundError, match=r"\.fai"):
        CramSource(world["fake_cram"], reference=str(ref), launcher="native", samtools=world["standin"]).preflight()
    with pytest.raises(ValueError, match="full decodes only"):
        CramSource(world["fake_cram"], reference=world["fx"].reference, launcher="native", mode="regions", regions=[("c", 0, 10)])
    # another reference: the header @SQ do not match its .fai -> nothing is counted
    (tmp_path / "r.fa.fai").write_text("x\t4\t3\t4\t5\n")
    src = CramSource(world["fake_cram"], reference=str(ref), launcher="native", samtools=world["standin"])
    with pytest.raises(nkmer.ReferenceMismatchError):
        next(iter(src.records()))


def _dosage_args(world, out, extra):
    fx = world["fx"]
    return ["dosage", "--targets", fx.targets_tsv, "--targets-fasta", fx.targets_fasta, "--reference", fx.reference,
            "--exclude-fasta", fx.exclude_fasta, "--exclude-bed", fx.exclude_bed, "--cache-dir", os.path.join(out, "cache"),
            "--out", out, "--assembly-version", "fixture-v0", "--no-states", "--min-base-quality", "20"] + extra


def test_POS_cli_dosage_cram_equals_dosage_bam(world, capsys):
    a = os.path.join(world["tmp"], "cli_bam")
    b = os.path.join(world["tmp"], "cli_cram")
    assert nkmer_cli.main(_dosage_args(world, a, ["--bam", f"{world['sample']}={world['bam']}"])) == 0
    assert nkmer_cli.main(_dosage_args(world, b, ["--cram", f"{world['sample']}={world['fake_cram']}", "--cram-reference",
                                                  world["fx"].reference, "--samtools", world["standin"]])) == 0
    o = capsys.readouterr().out
    assert "step:count_cram_native: [EXPERIMENTAL]" in o and "[cram] POS-1x:" in o
    for f in ("marker_counts.tsv", "sample_copy_estimates.tsv"):
        x, y = pd.read_csv(os.path.join(a, f), sep="\t", comment="#"), pd.read_csv(os.path.join(b, f), sep="\t", comment="#")
        drop = [c for c in x.columns if "source" in c]
        pd.testing.assert_frame_equal(x.drop(columns=drop), y.drop(columns=drop))


def test_NEG_cli_dosage_cram_stops_before_counting_without_reference_or_samtools(world, tmp_path, monkeypatch):
    monkeypatch.delenv("NKMER_SAMTOOLS", raising=False)
    out = str(tmp_path / "o")
    with pytest.raises(SystemExit, match="cram-reference"):
        nkmer_cli.main(_dosage_args(world, out, ["--cram", f"S={world['fake_cram']}"]))
    with pytest.raises(SystemExit, match="samtools not found"):
        nkmer_cli.main(_dosage_args(world, out, ["--cram", f"S={world['fake_cram']}", "--cram-reference", world["fx"].reference,
                                                 "--samtools", str(tmp_path / "nope")]))
    assert not os.path.exists(os.path.join(out, "marker_counts.tsv"))


# ------------------------------------------------------------------------------------------------ gate
SHA = "b" * 64


def _gate_inputs(tmp):
    d = lambda n: os.path.join(tmp, n)  # noqa: E731
    led = pd.DataFrame([dict(sample="F1", target="", control_id=f"C{i:02d}", status="RUN", where="store/gate.tsv", summary="",
                             reason="", result="REPORTED", n_cells="0", cells="") for i in range(1, 11)])
    led.loc[led.control_id.isin(["C03", "C04", "C05"]), ["result", "n_cells", "cells"]] = ["PASS", "1", "a: 1.0 PASS"]   # controls with a pass rule
    led.to_csv(d("ledger.tsv"), sep="\t", index=False)
    mq = pd.DataFrame([dict(sample="F1", target=t, method="K2-type k-mer", estimator="ratio_of_sums", control_set="cs",
                            min_base_quality="0", duplicates="included", mapq_column=c, estimate=v)
                       for t in ("A", "B") for c, v in (("MAPQ0_included", 10.0), ("MAPQ20_or_more", 8.0))])
    mq.to_csv(d("mapq.tsv"), sep="\t", index=False)
    pd.DataFrame([dict(sample="F1", target=t, estimator="ratio_of_sums", estimate=12.0, estimand="k", unit="copy", n_units_reference=10.0,
                       control_set="cs") for t in ("A", "B")]).to_csv(d("kmer.tsv"), sep="\t", index=False)
    pd.DataFrame([dict(sample="F1", target=t, estimator="depth_x", mapq_policy="MAPQ0_included", estimate=8.0, estimand="d", unit="copy",
                       n_units_reference=10.0) for t in ("A", "B")]).to_csv(d("depth.tsv"), sep="\t", index=False)
    pd.DataFrame([dict(sample="F1", read_source="regions+unmapped", row_type="word_class", name="P", share_recovered=1.0,
                       n_words_with_gain=0, relative_change=0.0, full_decode=np.nan, region_mode=np.nan)]).to_csv(d("parity.tsv"), sep="\t", index=False)
    rng = np.random.default_rng(4)
    n = 4000
    pd.DataFrame(dict(control_set="genome_unique", gc_count=rng.integers(12, 16, n), count=rng.poisson(30, n))).to_csv(
        d("spike.tsv"), sep="\t", index=False)
    pdir = d("panel")
    os.makedirs(pdir, exist_ok=True)
    t, inc, words = [], [], ["W_ALL"]
    for i in range(1, 5):
        lin = "Gar" if i < 3 else "Mac"
        t.append({"target_id": f"F|{lin}|c{i}", "target_type": "gene", "target_class": "F", "level:family": "F", "level:lineage": lin,
                  "level:copy": f"F|{lin}|c{i}"})
        inc += [dict(kmer="W_ALL", target_id=t[-1]["target_id"], count=1), dict(kmer=f"W_{i}", target_id=t[-1]["target_id"], count=1)]
        words.append(f"W_{i}")
    pd.DataFrame(dict(kmer=words, status="ACCEPT")).to_csv(os.path.join(pdir, "marker_candidates.tsv"), sep="\t", index=False)
    pd.DataFrame(inc).to_csv(os.path.join(pdir, "marker_copy_incidence.tsv"), sep="\t", index=False)
    pd.DataFrame(t).to_csv(os.path.join(pdir, "targets.tsv"), sep="\t", index=False)
    roles = pd.DataFrame(dict(word_class=["A"] * 3 + ["B"] * 2, role="family_panel"))
    GC.filter_record(roles, {w: dict(role="family_panel", exclusion_mask="none applied", n_words_recorded=n_,
                                     filters=[dict(filter="status ACCEPT", source="manifest.json", n_in=9, n_kept=n_)])
                             for w, n_ in (("A", 3), ("B", 2))}).to_csv(d("filters.tsv"), sep="\t", index=False)
    return d


def _gate_cmd(d, out, extra=()):
    return ["gate", "--sample", "F1", "--ledger", d("ledger.tsv"), "--mapq-rows", d("mapq.tsv"), "--kmer-rows", d("kmer.tsv"),
            "--depth-rows", d("depth.tsv"), "--c12-pair", "ratio_of_sums:depth_x:MAPQ0_included", "--parity", d("parity.tsv"),
            "--spike-controls", d("spike.tsv"), "--panel-dir", d("panel"), "--level", "family", "--unit-level", "copy",
            "--holdout-fraction", "0.5", "--holdout-reps", "2", "--lineage-level", "lineage", "--filter-record", d("filters.tsv"),
            "--panel-reference-sha256", SHA, "--approved-reference-sha256", SHA, "--assembly-version", "asm v1",
            "--run-id", "run7", "--planted", "--out", out] + list(extra)


def test_POS_gate_command_computes_C11_C18_carries_C01_C10_and_C19_is_not_run(tmp_path):
    d = _gate_inputs(str(tmp_path))
    out = str(tmp_path / "g")
    assert nkmer_cli.main(_gate_cmd(d, out)) == 0
    G = pd.read_csv(os.path.join(out, "gate_C01_C19.tsv"), sep="\t", keep_default_na=False)
    assert sorted(G.target.unique()) == ["A", "B"] and len(G) == 38
    a = G[G.target == "A"].set_index("control_id")
    assert (a.loc[[f"C{i:02d}" for i in range(11, 19)], "control_source"] == "computed by the gate command").all()
    assert (a.loc[[f"C{i:02d}" for i in range(11, 19)], "run_state"] == "RUN").all()
    assert a.loc["C13", "gate_state"] == "PASS" and a.loc["C14", "gate_state"] == "PASS" and a.loc["C11", "gate_state"] == "PASS_REPORTED"
    assert a.loc["C01", "control_source"].startswith("carried from") and a.loc["C03", "gate_state"] == "PASS"
    # C19: no input -> NOT_RUN, FAIL_MISSING, never PASS; the call fails
    assert (a.loc["C19", "run_state"], a.loc["C19", "gate_state"], a.loc["C19", "call_gate"]) == ("NOT_RUN", "FAIL_MISSING", "FAIL")
    assert (G.run_id == "run7").all() and (G.assembly_version == "asm v1").all()
    for f in ("C11_MAPQ_side_by_side.tsv", "C12_kmer_vs_depth_pairs.tsv", "C14_POS_composite_spikes.tsv", "C15_leave_copy_out.tsv",
              "C16_leave_group_out.tsv", "C17_leave_lineage_out.tsv"):
        assert os.path.isfile(os.path.join(out, f)), f
    # declared NOT_TESTED + the author's allow-list: ALLOWED_NOT_TESTED, the call passes; the table is read by the export
    out2 = str(tmp_path / "g2")
    assert nkmer_cli.main(_gate_cmd(d, out2, ["--not-tested", "C19=no long reads for this fish", "--allow-not-tested",
                                              "C19=author: no long reads for cohort fish"])) == 0
    G2 = pd.read_csv(os.path.join(out2, "gate_C01_C19.tsv"), sep="\t", keep_default_na=False)
    c19 = G2[G2.control_id == "C19"]
    assert (c19.gate_state == "ALLOWED_NOT_TESTED").all() and (c19.run_state == "NOT_RUN").all() and (G2.call_gate == "PASS").all()
    from nkmer import export as EX
    gp, rep = EX.gate_per_target(os.path.join(out2, "gate_C01_C19.tsv"), dict(assembly_version="asm v1", run_id="run7", panel_reference_sha256=SHA))
    assert set(gp.call_gate) == {"PASS_ALLOWED_NOT_TESTED"} and rep["run_id"].startswith("equal")


def test_NEG_gate_command_not_run_controls_never_pass_and_rules_fail(tmp_path):
    d = _gate_inputs(str(tmp_path))
    # only the ledger: C11-C19 have no input -> NOT_RUN / FAIL_MISSING for all nine
    out = str(tmp_path / "only_ledger")
    nkmer_cli.main(["gate", "--sample", "F1", "--target", "A", "--ledger", d("ledger.tsv"), "--planted", "--out", out])
    G = pd.read_csv(os.path.join(out, "gate_C01_C19.tsv"), sep="\t", keep_default_na=False).set_index("control_id")
    late = [f"C{i:02d}" for i in range(11, 20)]
    assert (G.loc[late, "run_state"] == "NOT_RUN").all() and (G.loc[late, "gate_state"] == "FAIL_MISSING").all()
    assert (G.call_gate == "FAIL").all()
    # an allow-list does not forgive a control that nobody declared (MISSING stays FAIL_MISSING)
    out = str(tmp_path / "allow_only")
    nkmer_cli.main(["gate", "--sample", "F1", "--target", "A", "--ledger", d("ledger.tsv"), "--allow-not-tested", "C19=author", "--planted", "--out", out])
    G = pd.read_csv(os.path.join(out, "gate_C01_C19.tsv"), sep="\t", keep_default_na=False).set_index("control_id")
    assert G.loc["C19", "gate_state"] == "FAIL_MISSING"
    # a failing parity cell -> FAIL_RULE
    pd.DataFrame([dict(sample="F1", read_source="regions+unmapped", row_type="word_class", name="P", share_recovered=0.98,
                       n_words_with_gain=0, relative_change=-0.02, full_decode=np.nan, region_mode=np.nan)]).to_csv(d("parity.tsv"), sep="\t", index=False)
    out = str(tmp_path / "rule")
    nkmer_cli.main(_gate_cmd(d, out))
    G = pd.read_csv(os.path.join(out, "gate_C01_C19.tsv"), sep="\t", keep_default_na=False)
    assert set(G[G.control_id == "C13"].gate_state) == {"FAIL_RULE"}
    # no reference binding -> REFERENCE_NOT_BOUND, the call fails
    out = str(tmp_path / "unbound")
    nkmer_cli.main(["gate", "--sample", "F1", "--target", "A", "--ledger", d("ledger.tsv"), "--not-tested", "C11-C19=not run",
                    "--allow-not-tested", "C11-C19=planted", "--planted", "--out", out])
    G = pd.read_csv(os.path.join(out, "gate_C01_C19.tsv"), sep="\t", keep_default_na=False)
    assert (G.call_gate == "FAIL").all() and (G.assembly_version == "NOT_BOUND").all()
    # one source per control; fixture evidence is refused for a real fish
    with pytest.raises(SystemExit, match="given twice"):
        nkmer_cli.main(_gate_cmd(d, str(tmp_path / "x"), ["--not-tested", "C11=declared"]))
    led = pd.read_csv(d("ledger.tsv"), sep="\t", dtype=str, keep_default_na=False)
    led.loc[0, "where"] = "fixture/gate.tsv"
    led.to_csv(d("ledger_fx.tsv"), sep="\t", index=False)
    with pytest.raises(SystemExit, match="fixture evidence"):
        nkmer_cli.main(["gate", "--sample", "F1", "--target", "A", "--ledger", d("ledger_fx.tsv"), "--out", str(tmp_path / "y")])


# ------------------------------------------------------------------------------------------------ follow-up
def test_POS_followup_command_counts_tiling_words_keeps_records_and_finds_the_junction(tmp_path, capsys):
    import test_followup as TF
    tmp = str(tmp_path)
    fa, seq = TF.make_reference(tmp)
    recs = {"MISSING": TF.reads_of(seq, TF.DEL, True, seed=1), "NORMAL1": TF.reads_of(seq, None, seed=3),
            "NORMAL2": TF.reads_of(seq, None, seed=5)}
    args = []
    for s, rr in recs.items():
        b = os.path.join(tmp, f"{s}.bam")
        bamio.write_bam(b, [dict(name="r", flag=r[0], seq=r[5], ref_id=0, pos=r[2], mapq=r[3], cigar=r[4]) for r in rr],
                        references=[("chrT", len(seq))], header_text=f"@HD\tVN:1.6\n@SQ\tSN:chrT\tLN:{len(seq)}\n")
        args += ["--bam", f"{s}={b}"]
    cd = TF.DEPTH * (TF.READ - TF.K + 1) / TF.READ
    pd.DataFrame([dict(sample=s, target="famX|Gar_words", result_state=st, dosage_estimate=v, control_depth=cd)
                  for s, st, v in (("MISSING", "NOT_FOUND", 0.0), ("NORMAL1", "DOSAGE_ESTIMATED", 1.0), ("NORMAL2", "DOSAGE_ESTIMATED", 1.0))]
                 ).to_csv(os.path.join(tmp, "states.tsv"), sep="\t", index=False)
    pd.DataFrame([dict(target="famX|Gar_words", contig="chrT", start0=TF.TARGET[0], end=TF.TARGET[1])]).to_csv(
        os.path.join(tmp, "targets.tsv"), sep="\t", index=False)
    out = os.path.join(tmp, "fu")
    assert nkmer_cli.main(["followup", "--states", os.path.join(tmp, "states.tsv"), "--target-intervals", os.path.join(tmp, "targets.tsv"),
                           "--reference", fa, "--pad", "14000", "--threads", "1", "--out", out] + args) == 0
    S = pd.read_csv(os.path.join(out, "RESULT_STATE_per_fish_x_target.tsv"), sep="\t").set_index("sample")
    assert S.loc["MISSING", "result_state"] == "NOT_FOUND_JUNCTION_SUPPORTED"
    assert S.loc["NORMAL1", "result_state"] == "DOSAGE_ESTIMATED"
    r = pd.read_csv(os.path.join(out, "FOLLOWUP_not_covered_runs.tsv"), sep="\t")
    assert len(r) == 1 and r.left_breakpoint_min[0] <= TF.DEL[0] <= r.left_breakpoint_max[0] + TF.K
    ps = pd.read_csv(os.path.join(out, "FOLLOWUP_pass_summary.tsv"), sep="\t").set_index("sample")
    assert (ps.records_kept > 0).all() and (ps.records_read == pd.Series({s: len(v) for s, v in recs.items()})).all()
    for f in ("FOLLOWUP_plan_tiling_words.tsv", "FOLLOWUP_tile_profiles.tsv", "FOLLOWUP_junction_rows.tsv", "CC_REPORT_flagged_fish_x_target.tsv"):
        assert os.path.isfile(os.path.join(out, f)), f
    assert "step:followup_counting_pass: [EXPERIMENTAL]" in capsys.readouterr().out


def test_NEG_followup_without_reads_or_depth_is_named_not_guessed(tmp_path):
    import test_followup as TF
    tmp = str(tmp_path)
    fa, seq = TF.make_reference(tmp)
    pd.DataFrame([dict(sample="MISSING", target="famX|Gar_words", result_state="NOT_FOUND", dosage_estimate=0.0)]).to_csv(
        os.path.join(tmp, "states.tsv"), sep="\t", index=False)
    pd.DataFrame([dict(target="famX|Gar_words", contig="chrT", start0=TF.TARGET[0], end=TF.TARGET[1])]).to_csv(
        os.path.join(tmp, "targets.tsv"), sep="\t", index=False)
    base = ["followup", "--states", os.path.join(tmp, "states.tsv"), "--target-intervals", os.path.join(tmp, "targets.tsv"),
            "--reference", fa, "--pad", "2000", "--threads", "1", "--out", os.path.join(tmp, "o")]
    with pytest.raises(SystemExit, match="needs the reads"):
        nkmer_cli.main(base)
    b = os.path.join(tmp, "m.bam")
    bamio.write_bam(b, [dict(name="r", flag=0, seq=seq[100:250], ref_id=0, pos=100, mapq=60, cigar=[("M", 150)])],
                    references=[("chrT", len(seq))], header_text=f"@SQ\tSN:chrT\tLN:{len(seq)}\n")
    with pytest.raises(ValueError, match="no control depth"):
        nkmer_cli.main(base + ["--bam", f"MISSING={b}"])


# ------------------------------------------------------------------------------------------------ export --family-membership
def test_POS_NEG_export_family_membership_option(tmp_path, capsys):
    import test_confirm_fix_2026_12_12 as CF
    tmp = str(tmp_path)
    t, reg = CF._reg(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1", "Gar:LOC2"], family_id=["GFC1", "GFC1"])))
    est = os.path.join(tmp, "est.tsv")
    ann = os.path.join(tmp, "ann.tsv")
    CF.E6.to_csv(est, sep="\t", index=False)
    CF.ANN6.to_csv(ann, sep="\t", index=False)
    out = os.path.join(tmp, "ex")
    nkmer_cli.main(["export", "--estimates", est, "--annotation", ann, "--family-membership", t, "--membership-registry", reg, "--out", out])
    m = json.load(open(os.path.join(out, "EXPORT_MANIFEST.json"), encoding="utf-8"))
    assert m["family_membership"]["copies_matched"] == 2 and "[membership]" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="needs --membership-registry"):
        nkmer_cli.main(["export", "--estimates", est, "--annotation", ann, "--family-membership", t, "--out", os.path.join(tmp, "e2")])
    with open(t, "a") as fh:                                       # the table changed after registration: md5 differs
        fh.write("extra\tGFC9\n")
    with pytest.raises(SystemExit, match="refused"):
        nkmer_cli.main(["export", "--estimates", est, "--annotation", ann, "--family-membership", t, "--membership-registry", reg,
                        "--out", os.path.join(tmp, "e3")])
