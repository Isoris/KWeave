"""Maturity labels of every step, export and CLI command (author rule of 8 Dec 2026). Exactly one label each:

  [TESTED]                  tests + a known-answer or POS- / NEG- control pass
  [EXPERIMENTAL]            runs, but is not validated against an independent answer (or rests on chosen constants)
  [METHOD NOT YET CORRECT]  a known or suspected wrong method: a run-time warning is raised when it is used

The table below is the one source: `nkmer_cli.py maturity` prints it, docs/MATURITY.tsv is written from it, the export
manifest and the report parameter file carry the labels of their files, and the CLI prints the label of each command.
A label says how far the METHOD is validated; it says nothing about the gate state of a production estimate.
"""
from __future__ import annotations

import re
import sys
import warnings

TESTED, EXPERIMENTAL, NOT_CORRECT = "[TESTED]", "[EXPERIMENTAL]", "[METHOD NOT YET CORRECT]"
LABELS = (TESTED, EXPERIMENTAL, NOT_CORRECT)
RANK = {NOT_CORRECT: 0, EXPERIMENTAL: 1, TESTED: 2}       # lower = less mature; a file takes the lowest label it holds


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
    "step:pedigree_family_cc_broodlink": ("step", NOT_CORRECT, "family / CC / parent columns come from BroodLink relatedness-based family inference, which the author "
                                          "labelled [METHOD NOT YET CORRECT] (8 Dec 2026); every file that carries or groups by them takes this label"),
    "step:dosage_policy_not_in_maturity_map": ("step", EXPERIMENTAL, "a policy name that is not in nkmer/maturity.py POLICY_MATURITY: how far it is validated is not stated"),
    "step:dosage_policy_not_stated": ("step", EXPERIMENTAL, "the rows give no policy (empty / nan): the read policy behind the values is not stated, so "
                                      "its validation cannot be read (re-verify N12, 12 Dec 2026)"),
    "step:gene_family_panel_label": ("step", NOT_CORRECT, "gene_family values are panel labels (LiftOn description text), not a sequence-derived "
                                     "membership (MRB063 / CR-87-2); every file that carries gene_family takes this label until an id-keyed "
                                     "membership table is registered and given through membership.load_family_membership"),
    "step:group_files_without_gate": ("step", EXPERIMENTAL, "no control gate table was given: group_summary / fixed_differences count values whose "
                                      "gate was not run (re-verify N7, 12 Dec 2026)"),
    "step:gate_unbound": ("step", EXPERIMENTAL, "the control gate table has no binding column (assembly_version / panel / run): it is not "
                                                "tied to this run, so its PASS is PASS_UNBOUND (confirmation pass N22, 12 Dec 2026)"),
    "step:gene_family_membership_partial": ("step", NOT_CORRECT, "the registered family membership covers fewer copy features than the "
                                                                 "stated minimum share: gene_family is missing for the other copies "
                                                                 "(counts in the header and the manifest; confirmation pass N20, 12 Dec 2026)"),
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
    "export:vcf": ("export", EXPERIMENTAL, "content checked field by field in a planted test; the file has not been read by an independent parser (bcftools, PLINK); "
                   "the dosage is in FORMAT VAL (GT ./.), not in DS, and <KDOS> is not a standard allele"),
    "export:crosswalk": ("export", TESTED, "feature id -> native id of every feature; collisions refused (planted tests, tests/test_export_fix_2026_12_12.py)"),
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
    "cli:dosage": ("cli", TESTED, "the command's own core (catalogue + counting + the 0.3.0 tables, step:dosage_estimators). Outputs that rest "
                   "on another step carry that step's key and label, and a file takes the lowest label it holds: the default result "
                   "states (step:result_state_generic_catalogue_path [EXPERIMENTAL]) and --cram (step:count_cram_native [EXPERIMENTAL])"),
    "cli:states": ("cli", TESTED, "see step:result_state; the follow-up tables it may write carry their own labels"),
    "cli:export": ("cli", TESTED, "the command's own core (long table, matrices, annotation, covariates: export:* [TESTED]); the VCF and the "
                   "set files carry their own key and label (export:vcf, export:plink_set, export:regenie_* [EXPERIMENTAL])"),
    "cli:profile": ("cli", TESTED, "multi-k similarity profile: planted fixture (tests/test_nkmer.py)"),
    "cli:spectrum": ("cli", TESTED, "multiplicity spectrum: planted fixture"),
    "cli:throughput": ("cli", TESTED, "speed measurement on a synthetic sequence; thread count must not change the result (asserted)"),
    "cli:settings": ("cli", TESTED, "prints the settings block"),
    "cli:cram-plan": ("cli", TESTED, "prints the samtools command (dry mode; tested: the command text). It runs nothing, so its label is that of "
                      "the printing; USING a region-mode plan as the read source of a dosage is step:count_region_mode "
                      "[METHOD NOT YET CORRECT] (announced when --regions-bed is given)"),
    "cli:control-matrix": ("cli", TESTED, "prints the 19 controls"),
    "cli:rebuild": ("cli", TESTED, "panel rebuild on another assembly version and word-state comparison: planted tests (tests/test_fc07b_panel.py)"),
    "cli:maturity": ("cli", TESTED, "prints this table"),
    "cli:gate": ("cli", TESTED, "gate table from stored tables through gate.ControlLedger / gate_table (computes C11-C18, carries C01-C10 / C19 "
                 "from a stored ledger): planted POS- and must-fail NEG- cases, a control without input reads NOT_RUN and fails "
                 "(tests/test_wl142_commands.py); the controls keep their own labels (step:gate_controls_C11_C18, step:gate_C15_C17_single_family)"),
    "cli:followup": ("cli", EXPERIMENTAL, "see step:followup_counting_pass; the follow-up tables carry their own labels (report_table:*)"),
    "step:followup_counting_pass": ("step", EXPERIMENTAL, "one pass per fish: tiling-word counts + records kept in the plan regions (WL142, "
                                    "18 Dec 2026); a planted deletion is recovered end to end from a BAM (tests/test_wl142_commands.py); "
                                    "not yet run on real reads"),
    "step:count_cram_native": ("step", EXPERIMENTAL, "dosage --cram: native samtools route (no WSL). The pipeline is checked with a planted "
                               "samtools stand-in (identical counts to the BAM reader); the BAM-against-CRAM identity test with a real "
                               "samtools is skipped where samtools is not installed (development machine, 18 Dec 2026) "
                               "{missing runtime dependency}"),
    "cli:crosshap": ("cli", EXPERIMENTAL, "cross-haplotype shared-word table (17 Dec 2026): see step:crosshap_copy_words, step:crosshap_array_words"),
    # ---- cross-haplotype shared words (KWeave stage 1b of the ObjectWeave r3 plan, 17 Dec 2026)
    "step:crosshap_copy_words": ("step", EXPERIMENTAL, "copy x copy shared words, Jaccard, containment, word classes against the genome, "
                                 "multiplicity, coverage: planted fixtures with hand-computed answers (tests/test_crosshap.py); not validated "
                                 "against an independent answer; k values and word classes are chosen settings"),
    "step:crosshap_array_words": ("step", EXPERIMENTAL, "array x array union of words (each copy once), counterpart shares, reciprocal best "
                                  "arrays: planted fixtures; the array tables also carry step:crosshap_label_seeded_membership"),
    "step:crosshap_label_seeded_membership": ("step", NOT_CORRECT, "the arrays are HOGweave catalogue clusters / family units whose "
                                              "membership is label-seeded (name hits UNION orthogroup genes); every array table takes this "
                                              "label until a sequence-derived membership is registered"),
    # ---- controls that run by default and the measurement line (kweave_measure, WL142 MS25, 18 Dec 2026)
    "step:default_controls": ("step", EXPERIMENTAL, "discover / dosage plan every control (RUN / NOT_RUN / NOT_APPLICABLE), add NEG- absent "
                              "words, refuse a table without single-copy controls; gate --control-plan enters NOT_RUN as NOT_TESTED: planted "
                              "POS- / NEG- cases incl. a GC-biased fish (tests/test_ms25_controls_default.py); C20-C27 are proposed ids"),
    "feature:measure_identifiability": ("feature", EXPERIMENTAL, "port of WL57 KW01 (lane tests + planted case; reference side only)"),
    "feature:measure_estimate": ("feature", EXPERIMENTAL, "port of WL57 KW01 estimate: state rule in parity with the lane's 4,470 stored "
                                 "cells (COMPUTED, WL142 MS25); dosage / intervals not recomputed {missing runtime dependency}; v0.2 "
                                 "release policy: NOT FOR RELEASE without a calibration of record"),
    "feature:measure_calibrate": ("feature", EXPERIMENTAL, "port of WL57 KW02 as a command on the user's own control counts; the lane has no "
                                  "calibration of record; KWeave ships none"),
    "feature:measure_low_call": ("feature", EXPERIMENTAL, "port of the WL174 low-call calibration steps marked MEASURED: planted tests and parity with the "
                                 "stored lane tables (tests/test_wl174_lowcall.py); the region-pattern null is too liberal on proportional reductions "
                                 "(lane NEG-: 13 % at P <= 0.05); no independent check of the port"),
    "feature:measure_variable_copies": ("feature", EXPERIMENTAL, "new method, not a port (28 Dec 2026): planted two-state, graded and noise copies "
                                        "(tests/test_variable_copies.py); single-copy controls run through the same signs and are reported beside them; "
                                        "independent check 28 Dec 2026: arithmetic confirmed; faults of the two-state and family rules corrected, one regression test each; the corrected version was not checked a second time"),
    "feature:measure_copy_matrix_page": ("feature", EXPERIMENTAL, "planted cells with known states and refusals (tests/test_copy_matrix.py); all 1,740 cells of the original figure equal in share, dosage, state and colour"),
    "feature:measure_word_catalogue": ("feature", EXPERIMENTAL, "port of the ED9 marker-word catalogue of MS2B (28 Dec 2026): every count and level of a planted genome pair "
                                       "compared with plain string code (tests/test_word_catalogue.py); compared with the stored tables of the lane; independent check 29 Dec 2026, faults corrected"),
    "feature:measure_passport": ("feature", EXPERIMENTAL, "port of WL57 KW03 / KW07 passport and gate status"),
    "feature:measure_evidence": ("feature", EXPERIMENTAL, "port of WL58 phase A evidence (lane tests pass)"),
    "feature:measure_sufficiency": ("feature", EXPERIMENTAL, "port of WL58 B3.3 empirical sufficiency (lane tests pass); parity not run"),
    "feature:measure_precision": ("feature", EXPERIMENTAL, "port of WL58 W1 / W1.1 (lane tests pass); parity not run"),
    "feature:measure_formula": ("feature", EXPERIMENTAL, "port of WL58 W3.1 formula interface and HTML cluster report (lane tests pass)"),
    "feature:measure_report": ("feature", EXPERIMENTAL, "reviewer-proof default report (rule 11): planted tests incl. same dosage at 3x and "
                               "30x and NOT_TESTABLE under the control-depth minimum (tests/test_ms25_measure.py)"),
    "feature:measure_relationships": ("feature", EXPERIMENTAL, "port of WL59 two-group relationships; numbers ESTIMATED unless C11-C19 "
                                      "passed; parity not run"),
    "feature:measure_depth_dosage": ("feature", EXPERIMENTAL, "port of WL04 K6 depth dosage; planted recovery; parity not run"),
    "feature:measure_cohort_audit": ("feature", EXPERIMENTAL, "port of WL38 / L31 agreement, Bland-Altman, mixture with BIC and its "
                                     "NEG- / POS- calibration: planted tests; parity not run"),
    "feature:measure_pav": ("feature", EXPERIMENTAL, "port of WL38 / L31 PAV states and the false-absence calibration (state rules pav "
                            "and kw01; the kw01 rule is in parity with L130's 8,850 stored cells, COMPUTED)"),
    "feature:measure_copy_words": ("feature", EXPERIMENTAL, "port of WL73 per-copy word table: planted tests; parity not run"),
    "feature:measure_array_controls": ("feature", EXPERIMENTAL, "WL01 k-mer side controls C21-C24 (proposed ids): planted tests; the "
                                       "5S detector and profiles stay with SatChain"),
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


def lowest(labels):
    """The lowest of maturity labels ([METHOD NOT YET CORRECT] < [EXPERIMENTAL] < [TESTED]); [TESTED] for none."""
    labels = [x for x in labels if x]
    return min(labels, key=RANK.__getitem__) if labels else TESTED


# Policies of a dosage row -> the step key whose label the row carries (None = no label below the export's own).
# A policy name that is not listed here and is not a read-policy key of readers.ReadPolicy.key() takes
# step:dosage_policy_not_in_maturity_map ([EXPERIMENTAL]): an unknown policy is never read as validated.
POLICY_MATURITY = {"MAPQ0_included": None, "MAPQ20_or_more": "step:dosage_mapq20_policies"}
_READ_POLICY_KEY = re.compile(r"^minQ=\d+\|drop=0x[0-9a-f]+\|dup=(keep|drop)\|pair=(both|first_only)(\|require=0x[0-9a-f]+)?$")


def policy_key(policy):
    """Maturity key of a policy name (None when the policy adds no lower label)."""
    p = "" if policy is None else str(policy)
    if p.strip() in ("", "nan", "NaN", "None"):
        return "step:dosage_policy_not_stated"          # N12: an unstated policy is never read as validated
    if p in POLICY_MATURITY:
        return POLICY_MATURITY[p]
    if _READ_POLICY_KEY.match(p):
        return None                 # read policy of the counting step (step:count_reads, C10 side by side)
    return "step:dosage_policy_not_in_maturity_map"


def file_label(base_key, content_keys=()):
    """(label, reason) of one file: the lowest of its own label (base_key) and the labels of what it holds
    (content_keys: step keys of the inputs, policies, pedigree). The reason names every key below [TESTED]."""
    keys = [base_key] + [k for k in dict.fromkeys(content_keys) if k]
    lab = lowest([label(k) for k in keys])
    why = "; ".join(f"{k} {label(k)}: {reason(k)}" for k in keys if label(k) != TESTED)
    return lab, why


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
