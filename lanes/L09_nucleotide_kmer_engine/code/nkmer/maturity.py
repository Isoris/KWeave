"""Maturity labels of every step, export and CLI command (author rule of 8 Dec 2026). Exactly one label each:

  [TESTED]                  tests + a known-answer or POS- / NEG- control pass
  [EXPERIMENTAL]            runs, but is not validated against an independent answer (or rests on chosen constants)
  [METHOD NOT YET CORRECT]  a known or suspected wrong method: a run-time warning is raised when it is used

The table below is the one source: `nkmer_cli.py maturity` prints it, docs/MATURITY.tsv is written from it, the export
manifest and the report parameter file carry the labels of their files, and the CLI prints the label of each command.
A label says how far the METHOD is validated; it says nothing about the gate state of a production estimate.
"""
from __future__ import annotations

import sys
import warnings

TESTED, EXPERIMENTAL, NOT_CORRECT = "[TESTED]", "[EXPERIMENTAL]", "[METHOD NOT YET CORRECT]"
LABELS = (TESTED, EXPERIMENTAL, NOT_CORRECT)


class MethodNotYetCorrectWarning(UserWarning):
    pass


# key: (kind, label, reason). kind = step | export | report_table | cli | feature
MATURITY = {
    # ---- steps of nkmer
    "step:discover": ("step", TESTED, "marker catalogue and resolvability: planted fixture with known answers (tests/test_nkmer.py)"),
    "step:count_reads": ("step", TESTED, "exact counts against a naive counter; cache reuse (tests/test_nkmer.py, test_fc07b_stream.py)"),
    "step:count_region_mode": ("step", NOT_CORRECT, "region-first extraction as the read source of a DOSAGE: the region store failed the region-against-full "
                               "parity rule in one of three fish (recovered share 0.986-0.989 of the spacer words, rule 0.99); use full decode for dosage"),
    "step:dosage_estimators": ("step", TESTED, "direct_q / assembly_ratio / copy_presence / copy_sum: planted dosages within the fixture tolerances (self-test)"),
    "step:dosage_mapq20_policies": ("step", EXPERIMENTAL, "estimates under MAPQ >= 20 policies: no POS- spike can be built for them from single-copy words (open question WL70-Q8)"),
    "step:panel_dosage": ("step", TESTED, "frozen-panel ratio of sums under several control sets: planted tests (tests/test_fc07b_panel.py)"),
    "step:result_state": ("step", TESTED, "planted POS- and must-fail NEG- case per state; stored cohort table reproduced row by row"),
    "step:result_state_low_split_and_class_note": ("step", TESTED, "planted tests (tests/test_report_states.py, test_wl70_result_state.py)"),
    "step:result_state_generic_catalogue_path": ("step", EXPERIMENTAL, "metrics_from_catalogue: tested on the synthetic fixture only; its ratio of sums is not compared "
                                                 "with the tract-balanced estimators of estimate_dosage; thresholds were set for large panels"),
    "step:followup_trigger_rule": ("step", TESTED, "fewer-than-half rule: planted tests, with the must-fail side"),
    "step:followup_tile_profile_and_strict_runs": ("step", TESTED, "planted interval recovered within 400 bp; comparison-fish rule; planted tests"),
    "step:followup_intervals": ("step", EXPERIMENTAL, "covered-tile share 0.2, 3-tile cap and 10-kb no-decision limit were chosen after seeing the cohort data; "
                                "the rule does what it states (planted tests), the constants are not validated on independent data"),
    "step:followup_chance_check": ("step", EXPERIMENTAL, "independent-tile binomial redraw: without information at a flank not-covered share under about 0.10 "
                                   "(the cohort depth); a floor for sampling chance, not a model of multi-tile sequence differences"),
    "step:followup_depth_guard": ("step", EXPERIMENTAL, "flank word mean < 3 and interval < 10 kb: chosen thresholds, not calibrated"),
    "step:followup_junction_tier": ("step", TESTED, "planted joint with reads over it gives the supported tier, breakpoints exact; must-fail cases; no real-data case "
                                    "has met the tier yet, and one joint is one site (sampling at low depth)"),
    "step:cc_report": ("step", TESTED, "fake pedigree with known sharing counts; descriptive only"),
    "step:gate_controls_C11_C18": ("step", TESTED, "planted POS- and must-fail NEG- case per control (tests/test_wl70_c11_c19.py); C14 spike sensitivity stated in the row"),
    "step:gate_C15_C17_single_family": ("step", EXPERIMENTAL, "with a single-family catalogue these measure coverage only, not specificity; no pass rule (open question WL70-Q7)"),
    "step:gate_C19_long_read_pass": ("step", EXPERIMENTAL, "designed with a checkpointed counter and planted resume tests; the read pass itself has not been run"),
    # ---- exports
    "export:long": ("export", TESTED, "planted states: values, missing-with-reason, never 0 (tests/test_export.py)"),
    "export:matrix": ("export", TESTED, "pivot of the long table; planted test"),
    "export:state_matrix": ("export", TESTED, "pivot of the long table; planted test"),
    "export:annotation": ("export", TESTED, "coordinates, parents and links from a target table with known answers"),
    "export:covariates": ("export", TESTED, "fake pedigree with known answers"),
    "export:fam": ("export", TESTED, "known-answer lines; parents only when the pedigree table gives them"),
    "export:group_summary": ("export", TESTED, "planted families with known counts"),
    "export:fixed_differences": ("export", EXPERIMENTAL, "found / not-found rows pass planted POS- and NEG- cases, but the min_fish default (3) is a chosen value and the "
                                 "table is a sample-level description, not a population test; the optional dosage-range rows are met by sampling in small groups"),
    "export:vcf": ("export", EXPERIMENTAL, "content checked field by field in a planted test; the file has not been read by an independent parser (bcftools, PLINK) "
                   "and <KDOS> with an unbounded DS is not a standard record"),
    "export:vcf_not_exported": ("export", TESTED, "planted feature without coordinates is listed with the reason"),
    "export:feature_sets": ("export", TESTED, "long set table from the annotation links; planted test"),
    "export:plink_set": ("export", EXPERIMENTAL, "format written as documented; not yet read by PLINK / GCTA"),
    "export:regenie_setlist": ("export", EXPERIMENTAL, "format written as documented; not yet read by REGENIE / SAIGE-GENE"),
    "export:regenie_anno": ("export", EXPERIMENTAL, "format written as documented; not yet read by REGENIE / SAIGE-GENE"),
    "export:regenie_masks": ("export", EXPERIMENTAL, "format written as documented; not yet read by REGENIE / SAIGE-GENE"),
    "export:manifest": ("export", TESTED, "counts checked in a planted test"),
    # ---- report tables
    "report_table:states": ("report_table", TESTED, "see step:result_state"),
    "report_table:class_notes": ("report_table", TESTED, "see step:result_state_low_split_and_class_note"),
    "report_table:summary": ("report_table", TESTED, "counts of the state table"),
    "report_table:cc_report": ("report_table", TESTED, "see step:cc_report"),
    "report_table:triggers": ("report_table", TESTED, "see step:followup_trigger_rule"),
    "report_table:not_followed": ("report_table", TESTED, "every row in a trigger state that is not followed is listed with the reason; planted test"),
    "report_table:profiles": ("report_table", TESTED, "see step:followup_tile_profile_and_strict_runs"),
    "report_table:runs": ("report_table", TESTED, "see step:followup_tile_profile_and_strict_runs"),
    "report_table:intervals": ("report_table", EXPERIMENTAL, "see step:followup_intervals, step:followup_chance_check, step:followup_depth_guard"),
    "report_table:junction": ("report_table", TESTED, "see step:followup_junction_tier"),
    "report_table:junction_words": ("report_table", TESTED, "see step:followup_junction_tier"),
    "report_table:clip_clusters": ("report_table", TESTED, "see step:followup_junction_tier"),
    "report_table:per_copy": ("report_table", EXPERIMENTAL, "passes the caller's per-copy rows through; the per-copy word logic of the first cohort follow-up is not packaged"),
    # ---- CLI commands of nkmer_cli.py
    "cli:selftest": ("cli", TESTED, "synthetic fixture end to end"),
    "cli:discover": ("cli", TESTED, "see step:discover"),
    "cli:dosage": ("cli", TESTED, "0.3.0 tables: see step:dosage_estimators; the default result states of this command use the generic catalogue path, "
                   "which is [EXPERIMENTAL] (step:result_state_generic_catalogue_path)"),
    "cli:states": ("cli", TESTED, "see step:result_state; the follow-up tables it may write carry their own labels"),
    "cli:export": ("cli", TESTED, "see the export:* rows; the VCF and the set files are [EXPERIMENTAL]"),
    "cli:profile": ("cli", TESTED, "multi-k similarity profile: planted fixture (tests/test_nkmer.py)"),
    "cli:spectrum": ("cli", TESTED, "multiplicity spectrum: planted fixture"),
    "cli:throughput": ("cli", TESTED, "speed measurement on a synthetic sequence; thread count must not change the result (asserted)"),
    "cli:settings": ("cli", TESTED, "prints the settings block"),
    "cli:cram-plan": ("cli", TESTED, "prints the samtools command (dry mode); with --regions-bed it plans a region-mode source: see step:count_region_mode"),
    "cli:control-matrix": ("cli", TESTED, "prints the 19 controls"),
    "cli:rebuild": ("cli", TESTED, "panel rebuild on another assembly version and word-state comparison: planted tests (tests/test_fc07b_panel.py)"),
    "cli:maturity": ("cli", TESTED, "prints this table"),
    # ---- aamultik (L07)
    "feature:aamultik_profile": ("feature", TESTED, "multi-k pair profiles: synthetic fixture with planted lineages; legacy J4 mode regression-tested"),
    "feature:aamultik_calibrate_rank": ("feature", EXPERIMENTAL, "every threshold is a proposal (author decisions D1-D8 open); the real regression fixture is not in this repository"),
    "feature:aamultik_sixframe": ("feature", TESTED, "planted forward / reverse copies in DNA windows"),
    "feature:otosynteny": ("feature", EXPERIMENTAL, "planted fixture passes; thresholds are proposals chosen from the NEG- controls of the real pairs"),
}

for _k, (_kind, _label, _why) in MATURITY.items():
    assert _label in LABELS and _k.split(":", 1)[0] == _kind, _k


def label(key):
    """The maturity label of a key ('step:...', 'export:...', 'report_table:...', 'cli:...', 'feature:...')."""
    return MATURITY[key][1]


def reason(key):
    return MATURITY[key][2]


def table():
    """The registry as a DataFrame: key, kind, name, maturity, reason."""
    import pandas as pd
    return pd.DataFrame([dict(key=k, kind=v[0], name=k.split(":", 1)[1], maturity=v[1], reason=v[2]) for k, v in MATURITY.items()])


def labels_of(kind, names=None):
    """{name: label} of one kind (optionally only `names`)."""
    return {k.split(":", 1)[1]: v[1] for k, v in MATURITY.items() if v[0] == kind and (names is None or k.split(":", 1)[1] in names)}


def announce(key, stream=None):
    """Print '[maturity] <key>: <label> <reason>' and, for [METHOD NOT YET CORRECT], raise a MethodNotYetCorrectWarning
    (run-time warning, also printed to stderr). Returns the label."""
    lab = label(key)
    print(f"[maturity] {key}: {lab} {reason(key)}", file=stream or sys.stdout)
    if lab == NOT_CORRECT:
        warn(key)
    return lab


def warn(key):
    """Run-time warning for a step labelled [METHOD NOT YET CORRECT] (no-op for the other labels)."""
    if label(key) == NOT_CORRECT:
        msg = f"{NOT_CORRECT} {key}: {reason(key)}"
        warnings.warn(msg, MethodNotYetCorrectWarning, stacklevel=2)
        print("WARNING " + msg, file=sys.stderr)
        return True
    return False


def markdown_table(kinds=None):
    rows = ["| Item | Maturity | Basis |", "|---|---|---|"]
    for k, (kind, lab, why) in MATURITY.items():
        if kinds is None or kind in kinds:
            rows.append(f"| `{k}` | {lab} | {why} |")
    return "\n".join(rows)
