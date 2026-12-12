"""Maturity labels (author rule of 8 Dec 2026): exactly one label per step, export, report table and CLI command;
machine-readable in the export manifest, the report parameters and docs/MATURITY.tsv; run-time warning for
[METHOD NOT YET CORRECT]."""
import json
import os
import re
import sys
import warnings

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(CODE)))
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
from nkmer import maturity as MT, report as RP, export as EX  # noqa: E402
import nkmer_cli  # noqa: E402
import test_report_states as TR  # noqa: E402


def test_every_key_has_exactly_one_of_the_three_labels():
    t = MT.table()
    assert set(t.maturity) <= set(MT.LABELS) and t.key.is_unique and (t.reason.str.len() > 5).all()
    assert set(t.kind) == {"step", "export", "report_table", "cli", "feature"}
    assert MT.label("step:followup_chance_check") == MT.EXPERIMENTAL and MT.label("step:followup_intervals") == MT.EXPERIMENTAL
    assert (t.maturity == MT.NOT_CORRECT).sum() >= 1


def test_every_cli_command_report_table_and_export_file_has_a_label():
    src = open(os.path.join(CODE, "nkmer_cli.py"), encoding="utf-8").read()
    cmds = set(re.findall(r'add_parser\("([a-z-]+)"', src)) | {"discover", "dosage"}
    assert cmds == set(MT.labels_of("cli")), cmds ^ set(MT.labels_of("cli"))
    assert set(RP.FILE_NAMES) == set(MT.labels_of("report_table"))


def test_export_manifest_report_parameters_and_vcf_carry_the_labels(tmp_path):
    M = TR.cohort({"Z": {"T3": 0.0}})
    out = RP.result_report(M)
    assert out["parameters"]["maturity"]["intervals"] == MT.EXPERIMENTAL and out["parameters"]["maturity"]["states"] == MT.TESTED
    assert out["parameters"]["maturity_steps"]["step:followup_chance_check"] == MT.EXPERIMENTAL
    tg = sorted(out["states"].target.unique())
    ann = pd.DataFrame(dict(feature_level="word_set", native_id=tg, contig="chr1", start0=[1000 * i for i in range(len(tg))],
                            end=[1000 * i + 500 for i in range(len(tg))]))          # coordinates: since 0.4.1 no VCF is written without them
    # policy stated (re-verify N12: rows without a policy are [EXPERIMENTAL] since 0.4.2)
    paths = EX.export_all(str(tmp_path), states=out["states"].assign(policy="MAPQ0_included"), annotation=ann)
    assert EX.export_all(str(tmp_path / "np"), states=out["states"].assign(policy=""), annotation=ann) and \
        json.load(open(os.path.join(str(tmp_path / "np"), "EXPORT_MANIFEST.json")))["maturity"]["long"] == MT.EXPERIMENTAL
    man = json.load(open(paths["manifest"]))
    assert set(man["maturity"]) == set(paths) and set(man["maturity"].values()) <= set(MT.LABELS)
    assert man["maturity"]["long"] == MT.TESTED and man["maturity"]["vcf"] == MT.EXPERIMENTAL
    assert set(man["maturity_reason"]) == {k for k, v in man["maturity"].items() if v != MT.TESTED}
    assert any(l.startswith("##kweave_maturity=[EXPERIMENTAL]") for l in open(paths["vcf"], encoding="utf-8"))
    assert open(paths["long"], encoding="utf-8").readlines()[2].startswith("# maturity: [TESTED]")


def test_method_not_yet_correct_raises_a_run_time_warning_and_tested_does_not(capsys):
    with pytest.warns(MT.MethodNotYetCorrectWarning, match="METHOD NOT YET CORRECT"):
        assert MT.announce("step:count_region_mode") == MT.NOT_CORRECT
    assert "WARNING [METHOD NOT YET CORRECT]" in capsys.readouterr().err
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert MT.announce("step:result_state") == MT.TESTED and not MT.warn("step:followup_chance_check")


def test_cli_prints_the_label_of_its_command_and_writes_the_table(tmp_path, capsys):
    p = os.path.join(str(tmp_path), "m.tsv")
    assert nkmer_cli.main(["maturity", "--out", p]) == 0
    assert "[maturity] cli:maturity: [TESTED]" in capsys.readouterr().out
    t = pd.read_csv(p, sep="\t")
    assert list(t.columns) == ["key", "kind", "name", "maturity", "reason"] and len(t) == len(MT.MATURITY)


def test_docs_table_is_the_registry():
    """docs/MATURITY.tsv is written by `nkmer_cli.py maturity --out`; it must equal the registry of the code."""
    p = os.path.join(REPO, "docs", "MATURITY.tsv")
    if not os.path.isfile(p):
        pytest.skip("docs/MATURITY.tsv not in this copy")
    t = pd.read_csv(p, sep="\t")
    assert t.to_dict("records") == MT.table().to_dict("records")
