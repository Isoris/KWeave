"""The default result report of a dosage run (nkmer 0.4.0, branch review-2026-12-08).

One call after the dosage rows exist:

    out = result_report(metrics, depth=..., pedigree=..., followup=...)
    write_report(out, outdir)

  1. result states       result_state.assign_states: one state per fish x target (DOSAGE_ESTIMATED,
                         LOW_RELATIVE_TO_COHORT, LOW_SIGNAL, NOT_FOUND, NOT_FOUND_JUNCTION_SUPPORTED, NOT_TESTABLE)
  2. class-level notes   result_state.class_notes: targets low in the cohort as a word class
  3. default follow-up   followup.default_followup for the rows in a trigger state (flank tiling profile, not-covered runs
                         and intervals, junction words); needs the counts and kept records of a counting pass
                         (`followup` dict). Without them every triggered row is listed in not_followed with the reason
                         {missing runtime dependency}: the report never reads a CRAM / BAM by itself.
  4. CC-aware report     followup.cc_report: broodstock family and pedigree network component (CC) of every flagged row,
                         sharing counts and within-family dosage. Descriptive: no inheritance, no genotype is inferred.

The gate (gate.ControlLedger, controls C01-C19) is a separate question: a result state says what the words show in the
reads of a fish; the gate says whether a production estimate may be reported. This module does not read or change the gate.
Words: "found" / "not found"; a dosage estimate, not a copy number.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import followup as FU
from . import maturity as MT
from . import result_state as RS

REPORT_TABLES = ("states", "class_notes", "cc_report", "triggers", "not_followed", "profiles", "runs", "intervals", "junction",
                 "junction_words", "clip_clusters", "per_copy")
# Fish attributes are read BY NAME from the BroodLink covariates table (exports/covariates.tsv: fish_id, family, cc,
# population; CR-87-6). The first name of each tuple is the BroodLink / contract name; the others are accepted input
# aliases (0.4.0 names). After the read the table has the contract names (sample, family, cc, population) and, for one
# version, the 0.4.0 names broodstock_family / network_component as copies (documented aliases; CHANGES 0.4.1).
PEDIGREE_ALIASES = {"sample": ("fish_id", "sample", "fish ID", "fish", "sample_id"),
                    "family": ("family", "broodstock_family", "family_id"),
                    "cc": ("cc", "CC", "network_component", "component", "pedigree_component"),
                    "population": ("population", "broodstock_population", "pop")}
OLD_NAMES = {"family": "broodstock_family", "cc": "network_component"}


def _same(a, b):
    return (a.fillna("").astype(str) == b.fillna("").astype(str)).all()


def read_pedigree(path_or_frame, fish_column=None):
    """Pedigree / fish-attribute table -> columns sample, family, cc, population (+ the alias copies broodstock_family,
    network_component, + every other column unchanged). Column names: PEDIGREE_ALIASES. Values are looked up, never
    inferred; a column that is not in the table is filled with NaN. A fish listed twice with different attributes is
    refused (D12 of the verify pass of 12 Dec 2026); a row repeated exactly is kept once.
    Two accepted names of one attribute in one table (e.g. family and broodstock_family) must hold the same values, else
    the table is refused naming both columns (N14). For the fish column, fish_column names the one to use when two
    accepted names differ (e.g. fish_id over an SRR `sample` column); it is never chosen silently. Fish ids with leading /
    trailing white space are refused (N15)."""
    if path_or_frame is None:
        return None
    d = path_or_frame.copy() if isinstance(path_or_frame, pd.DataFrame) else pd.read_csv(path_or_frame, sep="\t", dtype=str, comment="#")
    for std, names in PEDIGREE_ALIASES.items():
        hit = [n for n in names if n in d.columns]
        if std == "sample" and fish_column:
            if fish_column not in d.columns:
                raise ValueError(f"pedigree table has no fish column {fish_column!r} (declared)")
            other = [n for n in hit if n != fish_column]
            d = d.drop(columns=other).rename(columns={fish_column: "sample"})
            continue
        if len(hit) > 1:
            first = hit[0]
            for n in hit[1:]:
                if not _same(d[first], d[n]):
                    i = int(np.argmax((d[first].fillna("").astype(str) != d[n].fillna("").astype(str)).to_numpy()))
                    extra = " (declare the fish column: fish_column= / --pedigree-fish-column)" if std == "sample" else ""
                    raise ValueError(f"pedigree table has two columns for {std}: {first!r} and {n!r} with different values (row {i}: "
                                     f"{d[first].iloc[i]!r} vs {d[n].iloc[i]!r}): refused, never one chosen silently{extra}")
            d = d.drop(columns=hit[1:])
        if hit:
            d = d.rename(columns={hit[0]: std})
        elif std == "sample":
            raise ValueError(f"pedigree table needs a fish column (one of {names})")
        else:
            d[std] = np.nan
    s = d["sample"].astype(str)
    bad = s[(s != s.str.strip()) | (s.str.strip() == "")]
    if len(bad):
        raise ValueError(f"pedigree table: {len(bad)} fish id(s) are empty or have leading / trailing white space (e.g. {bad.iloc[0]!r}): "
                         "ids are never stripped or merged")
    for std, old in OLD_NAMES.items():
        d[old] = d[std]
    d = d.drop_duplicates().reset_index(drop=True)
    dup = d[d.duplicated("sample", keep=False)]
    if len(dup):
        show = "; ".join(f"{s}: " + " / ".join(f"family={r.family} cc={r.cc} population={r.population}" for r in g.itertuples())
                         for s, g in list(dup.groupby("sample", sort=False))[:5])
        raise ValueError(f"pedigree table lists {dup['sample'].nunique()} fish more than once with different attributes ({show}): "
                         "one row per fish; the export never keeps the first row silently")
    return d


def result_report(metrics: pd.DataFrame, depth: pd.DataFrame = None, junction: pd.DataFrame = None, pedigree=None,
                  followup: dict = None, params: RS.Params = None, reference_targets=None, cohort_median: dict = None,
                  max_flagged_share=FU.MAX_FLAGGED_SHARE, run_followup=True):
    """metrics: rows of result_state.target_metrics / metrics_from_catalogue for every fish of the run (the cohort median
    and the 'other targets' check are taken over these fish unless cohort_median is given).
    depth / junction: optional tables of assign_states. pedigree: table or path (read_pedigree).
    followup: dict(plan=followup_plan(...), tile_counts={sample: counts}, records={sample: [records]},
              control_depth={sample: depth}, reference=fasta path, optional per_copy / target_intervals / in_reference).
    run_followup=False: states, class notes and CC report only.
    Returns dict of DataFrames (REPORT_TABLES) + 'summary' (target x state counts) + 'parameters' (dict)."""
    P = params or RS.Params()
    ped = read_pedigree(pedigree)
    states = RS.assign_states(metrics, P, reference_targets=reference_targets, depth=depth, junction=junction, cohort_median=cohort_median)
    out = {k: pd.DataFrame() for k in REPORT_TABLES}
    tt = FU.trigger_table(states, max_flagged_share=max_flagged_share)
    out["triggers"] = tt
    if run_followup and followup is not None:
        f = FU.default_followup(states, followup["plan"], followup["tile_counts"], followup.get("records", {}), followup["control_depth"],
                                followup["reference"], pedigree=ped, per_copy=followup.get("per_copy"), params=P,
                                in_reference=followup.get("in_reference"), target_intervals=followup.get("target_intervals"),
                                max_flagged_share=max_flagged_share)
        out.update({k: v for k, v in f.items() if k in REPORT_TABLES})
        states = f["states"]
    else:
        why = ("follow-up switched off by the caller" if not run_followup else
               "{missing runtime dependency}: no tiling word counts or kept records were given (the follow-up needs the counting pass)")
        nf = [dict(sample=x.sample, target=x.target, result_state=x.result_state, followed="not followed",
                   reason=why if x.trigger else f"{x.trigger_reason} ({x.target_n_in_trigger_state} of {x.target_n_fish} fish)")
              for x in tt.itertuples()]
        out["not_followed"] = pd.DataFrame(nf, columns=["sample", "target", "result_state", "followed", "reason"])
        out["cc_report"] = FU.cc_report(states, ped)
    out["states"] = states
    out["class_notes"] = RS.class_notes(states, P)
    out["summary"] = (states.groupby(["target", "result_state"]).size().unstack(fill_value=0)
                      .reindex(columns=[s for s in RS.STATES], fill_value=0).reset_index())
    out["parameters"] = dict(result_state=P.__dict__.copy(), max_flagged_share=max_flagged_share,
                             min_fish_for_share_rule=FU.MIN_FISH_FOR_SHARE_RULE, trigger_states=list(FU.TRIGGER_STATES),
                             flagged_states=list(FU.FLAGGED_STATES), interval_rule=dict(
                                 max_covered_run_tiles=FU.MAX_COVERED_RUN, max_no_decision_bp=FU.MAX_NO_DECISION_BP,
                                 min_flank_word_mean=FU.MIN_FLANK_WORD_MEAN, min_interval_bp_at_low_depth=FU.MIN_INTERVAL_BP_AT_LOW_DEPTH,
                                 low_tested_density=FU.LOW_TESTED_DENSITY),
                             pedigree_given=ped is not None, followup_given=followup is not None and run_followup,
                             maturity=MT.labels_of("report_table"),
                             maturity_steps={k: v[1] for k, v in MT.MATURITY.items() if k.startswith("step:result_state") or k.startswith("step:followup")
                                             or k == "step:cc_report"})
    return out


FILE_NAMES = dict(states="RESULT_STATE_per_fish_x_target.tsv", class_notes="RESULT_STATE_class_notes_per_target.tsv",
                  summary="RESULT_STATE_summary_target_x_state.tsv", cc_report="CC_REPORT_flagged_fish_x_target.tsv",
                  triggers="FOLLOWUP_trigger_table.tsv", not_followed="FOLLOWUP_not_followed.tsv",
                  profiles="FOLLOWUP_tile_profiles.tsv", runs="FOLLOWUP_not_covered_runs.tsv",
                  intervals="FOLLOWUP_not_covered_intervals.tsv", junction="FOLLOWUP_junction_rows.tsv",
                  junction_words="FOLLOWUP_junction_words.tsv", clip_clusters="FOLLOWUP_clip_clusters.tsv",
                  per_copy="FOLLOWUP_per_copy_words.tsv")


def write_report(out: dict, outdir, prefix=""):
    """Every table of result_report as TSV (an empty table is written with its header line when it has columns) and
    RESULT_REPORT_parameters.json. Returns {table: path}."""
    os.makedirs(outdir, exist_ok=True)
    paths = {}
    for key, name in FILE_NAMES.items():
        d = out.get(key)
        if d is None or (not len(d) and not len(d.columns)):
            continue
        p = os.path.join(outdir, prefix + name)
        d.to_csv(p, sep="\t", index=False, lineterminator="\n", na_rep="NA")
        paths[key] = p
    p = os.path.join(outdir, prefix + "RESULT_REPORT_parameters.json")
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out.get("parameters", {}), fh, indent=1, default=str)
    paths["parameters"] = p
    return paths
