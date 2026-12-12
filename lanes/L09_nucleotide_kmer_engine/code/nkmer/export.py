"""Exports for GWAS / QTL / breeding analyses (nkmer 0.4.1, branch fix/verify-2026-12-12; author requirement of 8 Dec 2026;
fix round of the verify pass of 12 Dec 2026, defects D1-D12).

Every dosage row of a run (fish x feature, at every level the run produced: word set, copy, locus, subfamily, family,
cluster ...) is written in forms that association and breeding tools read:

  <prefix>dosage_long.tsv            one row per fish x feature (the complete table; every other file is derived from it)
  <prefix>dosage_matrix.tsv          features x fish, value or NA
  <prefix>state_matrix.tsv           features x fish, the contract state
  <prefix>dosage.vcf                 one record per feature with coordinates; FORMAT GT:VAL:UB:ST:EST:FT (no DS: DS is for
                                     hard calls 0 / 1 / 2 only); not written when no feature has coordinates
  <prefix>vcf_not_exported.tsv       features without coordinates on one contig (they are in the long table)
  <prefix>feature_annotation.tsv     feature_id -> level, native id, coordinates (0-based, half-open), links up and down
  <prefix>feature_crosswalk.tsv      feature_id -> native id of KWeave (the panel copy id of a copy feature)
  <prefix>covariates.tsv             per fish: family, cc, population (BroodLink names), control depth, QC counts
  <prefix>samples.fam                PLINK .fam (family id, fish id, parents when the pedigree table has them)
  <prefix>group_summary.tsv          per feature x group (family / cc / population / all fish): n, states, dosage summary
  <prefix>fixed_differences.tsv      per feature x pair of groups: every tested fish of one group in the found class and
                                     every tested fish of the other in the not-found class
  <prefix>feature_sets.tsv (+ .set, regenie set-list / anno-file / mask-def)   feature -> gene, domain, cluster, HOG,
                                     gene family, inversion sets for aggregation tests

Every TSV starts with `#weave-provenance: {json}` (tool, version, assembly + version, frame, inputs with md5,
parameters, selection, gate rule), `# coordinates: 0-based half-open` and `# maturity: <label> <reason>`; the label is
the lowest of the file's own label and the labels of what it holds (policies, input steps, BroodLink family / CC).

Rules:
  - A value is a k-mer DOSAGE ESTIMATE in units of the feature (assembled-unit equivalents). It is not a copy number and
    not a diploid alternate-allele dosage (it is not bounded by 2).
  - `state` is the contract state (VALUE, NOT_FOUND, LOW_SIGNAL, NOT_TESTABLE, NOT_ASSESSED, NOT_CALLED); `tool_state`
    keeps the KWeave word. Only VALUE carries a value. A state word that is not in the state maps below stops the export.
    Missing rows have value NA / '.' with missing_reason; they are never written as 0. The number the engine computed
    stays in estimate_before_state.
  - One row per fish x feature. Two policies, estimators or control sets for one cell are refused unless the caller names
    the combination (selection) or the table marks exactly one combination per cell `export_default = yes`; the chosen
    combination is written in `estimator` and in the provenance.
  - A partial copy sum or a sequence subset is not the value of the whole group: NOT_TESTABLE with the covered share.
  - The control gate is read: `call_gate` per row (PASS, PASS_ALLOWED_NOT_TESTED, FAIL, NOT_RUN); a value of a failed gate
    is withheld (NOT_TESTABLE, default rule) or flagged; a value without a gate is flagged GATE_NOT_RUN.
  - Fish, family, cc and population labels are looked up in the pedigree table by name; nothing is inferred.
  - group_summary and fixed_differences are descriptive counts over the fish of the table. "Fixed difference" is used in
    the sample sense: no fish of the table contradicts it. With few fish per group it says little; n is in every row.
"""
from __future__ import annotations

import datetime
import hashlib
import io
import json
import os
import re

import numpy as np
import pandas as pd

from . import maturity as MT
from . import result_state as RS
from .report import read_pedigree

# ---- tool states -> contract states (explicit maps: a word that is not listed stops the export; D9)
VALUE = "VALUE"
CONTRACT_STATES = ("VALUE", "NOT_FOUND", "LOW_SIGNAL", "NOT_TESTABLE", "NOT_ASSESSED", "NOT_CALLED")
CONTRACT_MISSING_STATES = CONTRACT_STATES[1:]
STATE_MAP = {"DOSAGE_ESTIMATED": VALUE, "LOW_RELATIVE_TO_COHORT": VALUE, "NOT_FOUND": "NOT_FOUND",
             "NOT_FOUND_JUNCTION_SUPPORTED": "NOT_FOUND", "LOW_SIGNAL": "LOW_SIGNAL", "NOT_TESTABLE": "NOT_TESTABLE"}
ESTIMATE_STATUS_MAP = {"ESTIMATED": VALUE, "DETECTED": VALUE,
                       "ESTIMATED_SUBSET_OF_COPIES": "NOT_TESTABLE",        # dosage of some copies, not of the group (D3)
                       "NOT_DETECTED": "NOT_FOUND",
                       "UNRESOLVED": "NOT_TESTABLE", "NO_CORE_MARKER": "NOT_TESTABLE", "NO_MULTICOPY_MARKER": "NOT_TESTABLE",
                       "NO_ELIGIBLE_MARKER": "NOT_TESTABLE", "EXCLUDED_FROM_COPY_MATCHING": "NOT_TESTABLE",
                       "NOT_COUNTED": "NOT_ASSESSED"}
assert set(STATE_MAP) == set(RS.STATES)
VALUE_STATES = tuple(k for k, v in STATE_MAP.items() if v == VALUE)                 # tool words with a value (0.4.0 name)
NOT_FOUND_CLASS = ("NOT_FOUND", "NOT_FOUND_JUNCTION_SUPPORTED")
MISSING_STATES = tuple(k for k, v in STATE_MAP.items() if v != VALUE)               # tool words without a value (0.4.0 name)
DEFAULT_STATE_ESTIMATOR = "ratio_of_sums"                  # result_state.target_metrics: sum(count) x units / sum(multiplicity x control depth)
VALUE_TYPE = "kmer_dosage_estimate"
LINK_COLUMNS = ("gene", "domain", "cluster", "hog", "gene_family", "inversion", "satellite_array")
LEVEL_LINK = {"family": "gene_family"}                     # a target level whose group goes to a link column of another name
LINK_INPUT_ALIASES = {"family": "gene_family"}             # 0.4.0 annotation column `family` (= gene family) is read as gene_family
ANNOTATION_COLUMNS = ("feature_id", "feature_level", "native_id", "contig", "start0", "end", "strand", "haplotype", "n_contigs",
                      "parent_feature_id") + LINK_COLUMNS + ("unit", "n_units_reference", "n_words", "k", "estimator", "value_type",
                                                             "panel_version", "assembly_version", "source_tool")
LONG_COLUMNS = ("fish_id", "feature_id", "feature_level", "native_id", "value", "value_type", "unit", "estimator", "state", "missing_reason",
                "tool_state", "quality", "call_gate", "upper_bound_95", "estimate_before_state", "n_copies_covered", "n_copies_reference",
                "note", "flags", "control_depth", "policy", "control_set", "source_tool")
SELECTION_KEYS = ("policy", "estimator", "control_set")
SOURCE_TOOL = "KWeave nkmer"
COORDINATES = "0-based half-open"
FISH_COLUMNS = ("family", "cc", "population")
FISH_ALIASES = {"broodstock_family": "family", "network_component": "cc"}      # 0.4.0 column names kept for one version
NOT_IN_PEDIGREE = "not in pedigree table"


def clean_id(x):
    """Identifier safe for a VCF ID / INFO value and a PLINK id: whitespace, ';', ',', '=' -> '_'. Two different native ids
    that give one cleaned id are refused where ids are built (check_ids)."""
    return re.sub(r"[\s;,=]+", "_", str(x))


# ---- copy key (CR-87-1 / D7): copy:<Hap>:<gene id>, the HOGweave copy key; the panel copy id goes to native_id.
# The panel copy id is <family>|<Hap>|<gene id>|<anchor>; the anchor (contig:position) is never read.
PANEL_COPY_ID = re.compile(r"^(?P<family>[^|]+)\|(?P<hap>[A-Za-z0-9]+)\|(?P<gene>[^|]+)\|[^|]+$")


def copy_key(native, haplotype="", gene_id=""):
    """(key, note) of a copy feature. gene_id + haplotype columns win; else <Hap> and <gene id> of a panel copy id;
    else the native id is kept as the key (a copy that is not a panel copy, e.g. a fixture copy) and the note says so."""
    hap, gene = (str(haplotype or "").strip(), str(gene_id or "").strip())
    hap = "" if hap == "nan" else hap
    gene = "" if gene == "nan" else gene
    m = PANEL_COPY_ID.match(str(native))
    if hap and gene:
        if m and (m.group("hap"), m.group("gene")) != (hap, gene):
            raise ValueError(f"copy {native!r}: gene_id / haplotype columns ({hap}, {gene}) disagree with the panel copy id")
        return f"{hap}:{gene}", "copy key from the gene_id / haplotype columns"
    if m:
        if hap and hap != m.group("hap"):
            raise ValueError(f"copy {native!r}: haplotype column {hap} disagrees with the panel copy id ({m.group('hap')})")
        return f"{m.group('hap')}:{m.group('gene')}", "copy key <Hap>:<gene id> of the panel copy id; its anchor is not read"
    return str(native), "not a panel copy id and no gene_id / haplotype columns: the native id is the key"


def feature_id(level, native_id, haplotype="", gene_id=""):
    """The shared feature id '<feature_level>:<key>'. key = the native id (a target_id, a group of a level, a word class),
    except copies: '<Hap>:<gene id>' (copy_key)."""
    key = copy_key(native_id, haplotype, gene_id)[0] if str(level) == "copy" else native_id
    return f"{clean_id(level)}:{clean_id(key)}"


def check_ids(table, what="long table"):
    """Refuse two different (level, native id) that give one feature_id (after cleaning or copy keying; D4)."""
    t = table[["feature_id", "feature_level", "native_id"]].astype(str).drop_duplicates()
    bad = t[t.duplicated("feature_id", keep=False)]
    if len(bad):
        f = bad.feature_id.iloc[0]
        raise ValueError(f"{what}: {bad.feature_id.nunique()} feature id(s) collide; {f} is given by "
                         + " and ".join(repr(x) for x in bad[bad.feature_id == f].native_id) + ": rename one native id")
    return table


def _copy_map(annotation):
    """{native copy id: (haplotype, gene_id)} from an annotation / target table with gene_id + haplotype columns."""
    if annotation is None or not len(annotation) or "gene_id" not in annotation:
        return {}
    a = annotation
    lv = a["feature_level"] if "feature_level" in a else pd.Series("copy", index=a.index)
    nat = a["native_id"] if "native_id" in a else a.get("target_id")
    if nat is None:
        return {}
    return {n: (h, g) for n, l, h, g in zip(nat.astype(str), lv.astype(str), a.get("haplotype", pd.Series("", index=a.index)).fillna("").astype(str),
                                            a["gene_id"].fillna("").astype(str)) if l == "copy" and g}


def _fids(levels, natives, copy_map=None):
    cm = copy_map or {}
    return [feature_id(l, n, *cm.get(n, ("", ""))) if l == "copy" else feature_id(l, n) for l, n in zip(levels, natives)]


def _quality(long):
    """quality: MISSING for a missing row; else PASS, or the ';'-joined FLAGGED (QC flags) and GATE_FAIL / GATE_NOT_RUN."""
    q = []
    for st, fl, g in zip(long["state"], long["flags"].fillna("").astype(str), long["call_gate"]):
        if st != VALUE:
            q.append("MISSING")
            continue
        parts = (["FLAGGED"] if fl else []) + (["GATE_FAIL"] if g == "FAIL" else ["GATE_NOT_RUN"] if g == "NOT_RUN" else [])
        q.append(";".join(parts) or "PASS")
    long["quality"] = q
    return long


def _series(df, col, default):
    return df[col] if col in df else pd.Series(default, index=df.index)


# ------------------------------------------------------------------------------------------------ long table
def long_from_states(states: pd.DataFrame, level="word_set", estimator=None, state_col="result_state", copy_map=None):
    """Rows of result_state.assign_states / report.result_report -> the long table. A 'level' column (catalogue path)
    gives the feature level and 'group' the native id; else every target is a `level` feature (default word_set).
    The result state goes to tool_state; the contract state (STATE_MAP) to state. An unknown state word stops."""
    s = states.reset_index(drop=True)
    lv = s["level"].astype(str) if "level" in s else pd.Series(level, index=s.index)
    nat = s["group"].astype(str) if "group" in s and "level" in s else s["target"].astype(str)
    ts = s[state_col].astype(str)
    unknown = sorted(set(ts) - set(STATE_MAP))
    if unknown:
        raise ValueError(f"result state(s) {unknown} are not in the state map (nkmer/export.py STATE_MAP): the export stops")
    cs = ts.map(STATE_MAP)
    has = cs == VALUE
    est = s["estimator"].astype(str) if "estimator" in s else pd.Series(estimator or DEFAULT_STATE_ESTIMATOR, index=s.index)
    flags = s["state_flags"].fillna("").astype(str) if "state_flags" in s else pd.Series("", index=s.index)
    d = pd.DataFrame(dict(
        fish_id=s["sample"].astype(str), feature_id=_fids(lv, nat, copy_map), feature_level=lv, native_id=nat,
        value=np.where(has, s.dosage_estimate.astype(float), np.nan), value_type=VALUE_TYPE,
        unit=(s["unit"].astype(str) + " equivalents") if "unit" in s else "assembled unit equivalents", estimator=est, state=cs,
        missing_reason=np.where(has, "", ts), tool_state=ts, quality="", call_gate="NOT_RUN",
        upper_bound_95=np.where(ts.isin(NOT_FOUND_CLASS), _series(s, "dosage_upper_bound_95", np.nan).astype(float), np.nan),
        estimate_before_state=s.dosage_estimate.astype(float), n_copies_covered=np.nan, n_copies_reference=np.nan, note="", flags=flags,
        control_depth=_series(s, "control_depth", np.nan).astype(float),
        policy=_series(s, "policy", "").fillna("").astype(str), control_set=_series(s, "control_set", "").fillna("").astype(str),
        source_tool=SOURCE_TOOL))
    out = check_ids(_quality(d)[list(LONG_COLUMNS)], "state rows")
    if "export_default" in s:
        out["export_default"] = s["export_default"].fillna("").astype(str).str.strip().str.lower().to_numpy()
    return out


def long_from_estimates(estimates: pd.DataFrame, copy_map=None):
    """sample_copy_estimates rows of dosage.estimate_dosage (sample, level, group, estimator, estimate, status, qc_flags,
    n_copies_covered, n_members_reference, note) -> the long table. The status goes to tool_state and through
    ESTIMATE_STATUS_MAP to the contract state (an unknown status stops the export; D9). A group value that covers fewer
    copies than the group has (copy_sum over some copies, ESTIMATED_SUBSET_OF_COPIES), or a copy_sum row without the
    coverage columns, is NOT_TESTABLE with the covered share as the reason (D3). Rows of the control hold-out and of
    shared words (level 'control' / 'shared') are left out."""
    e = estimates[~estimates.level.isin(["control", "shared"])].reset_index(drop=True)
    ts = e.status.fillna("").astype(str)
    unknown = sorted(set(ts) - set(ESTIMATE_STATUS_MAP))
    if unknown:
        raise ValueError(f"estimate status(es) {unknown} are not in the state map (nkmer/export.py ESTIMATE_STATUS_MAP): the export stops")
    cs = ts.map(ESTIMATE_STATUS_MAP).copy()
    reason = ts.copy()
    estv = e.estimate.astype(float)
    ncov = _series(e, "n_copies_covered", np.nan).astype(float)
    nref = _series(e, "n_members_reference", np.nan).astype(float)
    estimator = e.estimator.astype(str)
    for i in range(len(e)):
        partial_kind = None
        if ts[i] == "ESTIMATED_SUBSET_OF_COPIES":
            partial_kind = "sequence subset"
        elif estimator[i] == "copy_sum" and cs[i] == VALUE:
            if not (np.isfinite(ncov[i]) and np.isfinite(nref[i]) and nref[i] > 0):
                cs[i], reason[i] = "NOT_TESTABLE", ("copy_sum row without n_copies_covered / n_members_reference: the share of the group "
                                                    f"it covers is unknown, so it is not the value of the group (tool status {ts[i]})")
                continue
            if ncov[i] < nref[i]:
                partial_kind = "partial copy sum"
        if partial_kind:
            cs[i] = "NOT_TESTABLE"
            share = (f"{int(ncov[i])} of {int(nref[i])} copies covered (share {ncov[i] / nref[i]:.2f})"
                     if np.isfinite(ncov[i]) and np.isfinite(nref[i]) and nref[i] > 0 else "share of copies covered not given")
            reason[i] = f"{partial_kind}: {share}; the number is the dosage of those copies, not of the group (tool status {ts[i]})"
    has = (cs == VALUE) & np.isfinite(estv)
    cs[(cs == VALUE) & ~np.isfinite(estv)] = "NOT_TESTABLE"
    reason[(cs == "NOT_TESTABLE") & (ts.map(ESTIMATE_STATUS_MAP) == VALUE) & ~np.isfinite(estv)] = "value status without a finite estimate"
    flags = e.qc_flags.fillna("").astype(str) if "qc_flags" in e else pd.Series("", index=e.index)
    d = pd.DataFrame(dict(
        fish_id=e["sample"].astype(str), feature_id=_fids(e.level.astype(str), e.group.astype(str), copy_map), feature_level=e.level.astype(str),
        native_id=e.group.astype(str), value=np.where(has, estv, np.nan), value_type=VALUE_TYPE,
        unit=_series(e, "scale", "assembled unit equivalents").astype(str), estimator=estimator,
        state=cs, missing_reason=np.where(has, "", reason), tool_state=ts, quality="", call_gate="NOT_RUN",
        upper_bound_95=np.nan, estimate_before_state=estv, n_copies_covered=ncov, n_copies_reference=nref,
        note=_series(e, "note", "").fillna("").astype(str), flags=flags,
        control_depth=_series(e, "control_depth_global", np.nan).astype(float),
        policy=_series(e, "policy", "").fillna("").astype(str), control_set=_series(e, "control_set", "").fillna("").astype(str),
        source_tool=SOURCE_TOOL))
    out = check_ids(_quality(d)[list(LONG_COLUMNS)], "estimate rows")
    if "export_default" in e:
        out["export_default"] = e["export_default"].fillna("").astype(str).str.strip().str.lower().to_numpy()
    return out


def check_long(long: pd.DataFrame):
    """Raises when a rule of the export is broken: an unknown contract state, a missing-state row with a value, a value
    row without a value, a duplicate fish x feature, a value row without an estimator, two native ids on one feature id."""
    bad = sorted(set(long.state) - set(CONTRACT_STATES))
    if bad:
        raise ValueError(f"state(s) {bad} are not contract states {CONTRACT_STATES}")
    bad = long[(long.state != VALUE) & long.value.notna()]
    if len(bad):
        raise ValueError(f"{len(bad)} rows in a missing state carry a value (first: {bad.iloc[0].to_dict()})")
    bad = long[(long.state == VALUE) & long.value.isna()]
    if len(bad):
        raise ValueError(f"{len(bad)} rows in state VALUE carry no value (first: {bad.iloc[0].to_dict()})")
    if long.duplicated(["fish_id", "feature_id"]).any():
        raise ValueError("duplicate fish_id x feature_id rows: give one policy / one control set per export")
    if (long.value.notna() & (long.estimator.fillna("") == "")).any():
        raise ValueError("a row with a value has no estimator")
    check_ids(long)
    return long


def select_rows(long: pd.DataFrame, selection: dict = None, what="table"):
    """One row per fish x feature BEFORE any de-duplication (D1 / CR-87-5). selection = {policy / estimator / control_set:
    value} keeps the named combination; else a column export_default marks the combination (exactly one 'yes' per
    cell); else two rows for one cell are refused with the combinations listed. Returns (rows, text of the rule used)."""
    L = long
    rule = "one row per fish x feature in the input"
    if selection:
        unknown = set(selection) - set(SELECTION_KEYS)
        if unknown:
            raise ValueError(f"selection keys {sorted(unknown)}: use {SELECTION_KEYS}")
        for k, v in selection.items():
            L = L[L[k].astype(str) == str(v)]
        if not len(L):
            raise ValueError(f"{what}: the selection {selection} matches no row")
        rule = "selection named by the caller: " + ", ".join(f"{k}={v}" for k, v in selection.items())
    elif "export_default" in L and L.duplicated(["fish_id", "feature_id"]).any():
        y = L.export_default == "yes"
        n_yes = y.groupby([L.fish_id, L.feature_id]).sum()
        wrong = n_yes[n_yes != 1]
        if len(wrong):
            (f, fid), n = next(iter(wrong.items()))
            raise ValueError(f"{what}: export_default = yes must mark exactly one combination per fish x feature; "
                             f"{len(wrong)} cell(s) do not (first: {f} x {fid} has {int(n)})")
        L = L[y]
        rule = "the combination marked export_default = yes in the input"
    dup = L[L.duplicated(["fish_id", "feature_id"], keep=False)]
    if len(dup):
        f, fid = dup.fish_id.iloc[0], dup.feature_id.iloc[0]
        combos = dup[(dup.fish_id == f) & (dup.feature_id == fid)]
        raise ValueError(f"{what}: {dup[['fish_id', 'feature_id']].drop_duplicates().shape[0]} fish x feature cell(s) have more than one row "
                         f"(first: {f} x {fid}: " + "; ".join(f"policy={r.policy!r} estimator={r.estimator!r} control_set={r.control_set!r}"
                                                             for r in combos.itertuples()) +
                         "). Name the combination (selection=dict(policy=..., estimator=..., control_set=...); CLI --policy / --estimator / "
                         "--control-set) or mark one combination per cell export_default = yes; input order never decides")
    return L.drop(columns=["export_default"], errors="ignore").reset_index(drop=True), rule


def _combination_in_estimator(long):
    """estimator = '<estimator>|policy=<p>|control_set=<c>' (the parts that are given): the chosen combination travels
    with every value."""
    long = long.copy()
    long["estimator"] = [e + (f"|policy={p}" if p else "") + (f"|control_set={c}" if c else "")
                         for e, p, c in zip(long.estimator.astype(str), long.policy.astype(str), long.control_set.astype(str))]
    return long


# ------------------------------------------------------------------------------------------------ control gate (D5)
GATE_VALUES = ("PASS", "PASS_ALLOWED_NOT_TESTED", "FAIL", "NOT_RUN")
GATE_RULES = {"withhold_failed": "a value of a target whose call gate FAILED is withheld (state NOT_TESTABLE, reason = the failed controls, "
                                 "number kept in estimate_before_state); a value without a gate run is kept with quality GATE_NOT_RUN",
              "flag": "every value is kept; quality GATE_FAIL / GATE_NOT_RUN marks a value whose gate failed or was not run",
              "withhold_not_pass": "only values of a PASS gate are kept; FAIL and NOT_RUN are withheld (state NOT_TESTABLE)"}
DEFAULT_GATE_RULE = "withhold_failed"
_GATE_STATE_FAIL = ("FAIL_MISSING", "FAIL_NOT_TESTED", "FAIL_RULE")


def gate_per_target(gate):
    """Gate rows (gate.gate_table output concatenated over calls: sample, target, control_id, gate_state, call_gate,
    allowed_not_tested_reason; or a short table sample, target, call_gate) -> one row per (sample, target): call_gate in
    GATE_VALUES and gate_note (failed controls, allow-listed NOT_TESTED controls). sample '' = every fish."""
    if gate is None:
        return None
    g = gate.copy() if isinstance(gate, pd.DataFrame) else pd.read_csv(gate, sep="\t", comment="#", dtype=str, keep_default_na=False)
    if "target" not in g or "call_gate" not in g:
        raise ValueError("gate table needs the columns target and call_gate (gate.gate_table output)")
    g["sample"] = g["sample"].fillna("").astype(str) if "sample" in g else ""
    bad = sorted(set(g.call_gate.astype(str)) - {"PASS", "FAIL"})
    if bad:
        raise ValueError(f"gate table: call_gate values {bad} are not PASS / FAIL")
    rows = []
    for (s, t), d in g.groupby(["sample", "target"], sort=False):
        fail = (d.call_gate == "FAIL").any()
        gs = d["gate_state"].astype(str) if "gate_state" in d else pd.Series("", index=d.index)
        cid = d["control_id"].astype(str) if "control_id" in d else pd.Series("", index=d.index)
        why = d["allowed_not_tested_reason"].astype(str) if "allowed_not_tested_reason" in d else pd.Series("", index=d.index)
        failed = [f"{c} {x}" for c, x in zip(cid, gs) if x in _GATE_STATE_FAIL]
        allowed = [f"{c} ALLOWED_NOT_TESTED ({w})" for c, x, w in zip(cid, gs, why) if x == "ALLOWED_NOT_TESTED"]
        state = "FAIL" if fail else ("PASS_ALLOWED_NOT_TESTED" if allowed else "PASS")
        note = "; ".join((["failed: " + ", ".join(failed)] if failed else (["failed: reference binding or another ledger failure"] if fail else []))
                         + (["allow-listed: " + "; ".join(allowed)] if allowed else []))
        rows.append(dict(sample=s, target=t, call_gate=state, gate_note=note, allowed="; ".join(allowed)))
    return pd.DataFrame(rows)


def apply_gate(long: pd.DataFrame, gate=None, rule=DEFAULT_GATE_RULE):
    """Set call_gate per row from the gate (matched on fish x native id or feature id; a gate row with sample '' holds for
    every fish) and apply the rule (GATE_RULES). Returns (long, summary dict)."""
    if rule not in GATE_RULES:
        raise ValueError(f"gate rule {rule!r}: one of {sorted(GATE_RULES)}")
    L = long.copy()
    gp = gate_per_target(gate)
    cg, note = ["NOT_RUN"] * len(L), [""] * len(L)
    allowed = {}
    if gp is not None:
        idx = {(r.sample, r.target): r for r in gp.itertuples()}
        for i, (f, n, fid) in enumerate(zip(L.fish_id, L.native_id, L.feature_id)):
            r = idx.get((f, n)) or idx.get((f, fid)) or idx.get(("", n)) or idx.get(("", fid))
            if r is not None:
                cg[i], note[i] = r.call_gate, r.gate_note
                if r.allowed:
                    allowed.setdefault(r.allowed, set()).add(n)
    L["call_gate"] = cg
    withhold = {"withhold_failed": ("FAIL",), "flag": (), "withhold_not_pass": ("FAIL", "NOT_RUN")}[rule]
    w = (L.state == VALUE) & L.call_gate.isin(withhold)
    L.loc[w, "value"] = np.nan
    L.loc[w, "state"] = "NOT_TESTABLE"
    L.loc[w, "missing_reason"] = [f"call gate {g}" + (f": {t}" if t else "") + f" (rule {rule}; tool state {s})"
                                  for g, t, s in zip(L.call_gate[w], np.asarray(note, dtype=object)[w.to_numpy()], L.tool_state[w])]
    L = _quality(L)
    summ = dict(rule=rule, rule_text=GATE_RULES[rule], gate_given=gp is not None,
                rows_per_call_gate={k: int(v) for k, v in L.call_gate.value_counts().items()}, values_withheld=int(w.sum()),
                allowed_not_tested={k: sorted(v) for k, v in allowed.items()})
    return L, summ


# ------------------------------------------------------------------------------------------------ annotation
def annotation_from_targets(targets, levels=None):
    """Feature annotation from a target table (TargetSet, or the targets.tsv DataFrame of a catalogue): one row per copy
    (finest level) with its interval, and one row per group of every coarser level with the span of its members when
    they lie on one contig (else no coordinates, n_contigs > 1). parent_feature_id = the group of the next coarser level.
    A copy feature is copy:<Hap>:<gene id> with the panel id in native_id (copy_key). The group of a 'family' level goes
    to the link column gene_family (the panel family label until the panel carries the catalogue family id, CR-87-2)."""
    if not isinstance(targets, pd.DataFrame):
        rows = []
        for t in targets:
            r = dict(target_id=t.target_id, target_type=t.target_type, target_class=t.target_class, contig=t.contig, start0=t.start0,
                     end=t.end, strand=t.strand, haplotype=t.haplotype)
            r.update(dict(t.levels))
            rows.append(r)
        levels = levels or getattr(targets, "level_order", None)
        targets = pd.DataFrame(rows)
    t = targets[~targets.target_type.isin(["control", "negative", "context"])].copy() if "target_type" in targets else targets.copy()
    fixed = {"target_id", "target_type", "target_class", "contig", "start0", "end", "strand", "seq_id", "hypothetical", "k_role", "estimator",
             "note", "haplotype", "context_of", "no_copy_matching", "gene_id"}
    levels = [l for l in (levels or [c for c in t.columns if c not in fixed])]
    finest = levels[-1] if levels else "copy"
    coarse = [l for l in levels if l != finest]
    link = lambda l: LEVEL_LINK.get(l, l)
    out = []
    for r in t.itertuples(index=False):
        d = r._asdict()
        has = bool(d.get("contig")) and pd.notna(d.get("start0")) and int(d.get("start0", -1)) >= 0
        par = next((feature_id(l, d[l]) for l in reversed(coarse) if d.get(l)), "")
        nat = d.get(finest) or d["target_id"]
        hap, gene = d.get("haplotype", "") or "", d.get("gene_id", "") or ""
        row = dict(feature_id=feature_id(finest, nat, hap, gene), feature_level=finest, native_id=nat,
                   contig=d["contig"] if has else "", start0=int(d["start0"]) if has else np.nan, end=int(d["end"]) if has else np.nan,
                   strand=d.get("strand", ""), haplotype=hap, n_contigs=1 if has else 0, parent_feature_id=par)
        if gene:
            row["gene_id"] = gene
        row.update({link(l): d[l] for l in coarse if link(l) in LINK_COLUMNS and d.get(l)})
        out.append(row)
    for i, l in enumerate(coarse):
        for g, m in t[t[l].fillna("").astype(str) != ""].groupby(l, sort=False):
            mm = m[(m.contig.fillna("") != "") & (m.start0.astype(float) >= 0)] if "contig" in m else m.iloc[0:0]
            one = mm.contig.nunique() == 1 and len(mm) == len(m)
            par = next((feature_id(p, m[p].iloc[0]) for p in reversed(coarse[:i]) if m[p].nunique() == 1 and m[p].iloc[0]), "")
            row = dict(feature_id=feature_id(l, g), feature_level=l, native_id=g, contig=mm.contig.iloc[0] if one else "",
                       start0=int(mm.start0.min()) if one else np.nan, end=int(mm.end.max()) if one else np.nan, strand="", haplotype="",
                       n_contigs=int(mm.contig.nunique()) if len(mm) else 0, parent_feature_id=par)
            row.update({link(p): m[p].iloc[0] for p in coarse[:i] if link(p) in LINK_COLUMNS and m[p].nunique() == 1})
            out.append(row)
    a = pd.DataFrame(out)
    check_ids(a, "feature annotation")
    return a.drop_duplicates("feature_id").reset_index(drop=True)


def annotation_table(long: pd.DataFrame, annotation: pd.DataFrame = None, k=31, panel_version="", assembly_version="", states: pd.DataFrame = None):
    """One row per feature of the long table. `annotation` (optional): feature_id (or feature_level + native_id) with
    contig, start0, end (0-based, half-open), strand, haplotype, parent_feature_id and any of the link columns
    (gene, domain, cluster, hog, gene_family, inversion, satellite_array; the 0.4.0 name `family` is read as gene_family).
    Features that are not in it are kept without coordinates. states (optional) adds n_units_reference and n_words."""
    f = long.groupby("feature_id", sort=False).agg(feature_level=("feature_level", "first"), native_id=("native_id", "first"),
                                                   unit=("unit", "first"), estimator=("estimator", "first"),
                                                   value_type=("value_type", "first")).reset_index()
    if annotation is not None and len(annotation):
        a = annotation.rename(columns={k_: v for k_, v in LINK_INPUT_ALIASES.items() if k_ in annotation and v not in annotation})
        if "feature_id" not in a:
            cm = _copy_map(a)
            a = a.assign(feature_id=_fids(a.feature_level.astype(str), a.native_id.astype(str), cm))
            check_ids(a, "feature annotation")
        a = a.drop(columns=[c for c in ("feature_level", "native_id", "unit", "estimator", "value_type") if c in a]).drop_duplicates("feature_id")
        f = f.merge(a, on="feature_id", how="left")
    if states is not None and "n_units_reference" in states:
        s = states.copy()
        lv = s["level"].astype(str) if "level" in s else pd.Series("word_set", index=s.index)
        nat = s["group"].astype(str) if "group" in s and "level" in s else s["target"].astype(str)
        s["feature_id"] = _fids(lv, nat, _copy_map(annotation))
        g = s.groupby("feature_id").agg(n_units_reference=("n_units_reference", "first"), n_words=("n_words_testable", "max")).reset_index()
        f = f.drop(columns=[c for c in ("n_units_reference", "n_words") if c in f]).merge(g, on="feature_id", how="left")
    f["k"], f["panel_version"], f["assembly_version"], f["source_tool"] = k, panel_version, assembly_version, SOURCE_TOOL
    for c in ANNOTATION_COLUMNS:
        if c not in f:
            f[c] = np.nan if c in ("start0", "end", "n_contigs", "n_units_reference", "n_words") else ""
    for c in ("contig", "strand", "haplotype", "parent_feature_id") + LINK_COLUMNS:
        f[c] = f[c].fillna("").astype(str)
    extra = [c for c in f.columns if c not in ANNOTATION_COLUMNS]
    return f[list(ANNOTATION_COLUMNS) + extra]


def crosswalk(long: pd.DataFrame, ann: pd.DataFrame = None):
    """feature_id -> KWeave native id (contract crosswalk columns: feature_id, tool, native_id, native_table, note)."""
    t = long[["feature_id", "feature_level", "native_id"]].drop_duplicates()
    if ann is not None and len(ann):
        t = pd.concat([t, ann[["feature_id", "feature_level", "native_id"]]], ignore_index=True).drop_duplicates()
    note = [copy_key(n)[1] if l == "copy" else "native id of the engine (target, group of a level, or word class)"
            for l, n in zip(t.feature_level, t.native_id)]
    return pd.DataFrame(dict(feature_id=t.feature_id, tool=SOURCE_TOOL, native_id=t.native_id, native_table="dosage_long.tsv / feature_annotation.tsv",
                             note=note)).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ fish side
def covariates(long: pd.DataFrame, pedigree=None, states: pd.DataFrame = None):
    """Per fish: family, cc, population (read by name from the BroodLink covariates / pedigree table; 'not in pedigree
    table' when the fish or the column is not there), the 0.4.0 alias columns broodstock_family / network_component
    (copies, kept for one version), control_depth, n_controls, sample checks of the caller, and the number of features
    per tool state / with a value. One row per fish of the long table."""
    ped = read_pedigree(pedigree)
    c = long.groupby("fish_id", sort=False).agg(n_features=("feature_id", "size"), n_features_with_value=("value", lambda x: int(x.notna().sum())),
                                                control_depth=("control_depth", "median")).reset_index()
    cnt = long.groupby(["fish_id", "tool_state"]).size().unstack(fill_value=0)
    cnt.columns = [f"n_{x}" for x in cnt.columns]
    c = c.merge(cnt.reset_index(), on="fish_id", how="left")
    if states is not None:
        keep = [x for x in ("n_controls", "sample_checks_caller", "sample_checks_caller_pass") if x in states]
        if keep:
            c = c.merge(states.groupby("sample")[keep].first().reset_index().rename(columns={"sample": "fish_id"}), on="fish_id", how="left")
    cols = list(FISH_COLUMNS)
    if ped is not None:
        extra = [x for x in ("father_id", "mother_id", "sex") if x in ped]
        c = c.merge(ped[["sample"] + cols + extra].rename(columns={"sample": "fish_id"}), on="fish_id", how="left")
    for x in cols:
        c[x] = (c[x] if x in c else pd.Series(np.nan, index=c.index)).fillna(NOT_IN_PEDIGREE).astype(str)
    for old, new in FISH_ALIASES.items():
        c[old] = c[new]
    front = ["fish_id"] + cols + list(FISH_ALIASES)
    return c[front + [x for x in c.columns if x not in front]]


def write_fam(cov: pd.DataFrame, path):
    """PLINK .fam: family id (sib family; the fish id when not in the pedigree table), fish id, father, mother
    (0 unless the pedigree table has father_id / mother_id), sex (0 unless given), phenotype -9."""
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in cov.itertuples():
            fam = r.family if r.family != NOT_IN_PEDIGREE else r.fish_id
            g = lambda n: (str(getattr(r, n)) if hasattr(r, n) and pd.notna(getattr(r, n)) and str(getattr(r, n)) else "0")
            fh.write(" ".join([clean_id(fam), clean_id(r.fish_id), g("father_id"), g("mother_id"), g("sex"), "-9"]) + "\n")
    return path


# ------------------------------------------------------------------------------------------------ groups
def group_summary(long: pd.DataFrame, cov: pd.DataFrame, by=FISH_COLUMNS):
    """Per feature x group, for every grouping of `by` and for all fish (group_type 'all'): n fish, n with a value, n per
    tool state, share in the found class (contract VALUE) and in the not-found class (contract NOT_FOUND) among the tested
    fish, dosage n / mean / median / min / max / sd over the fish with a value. Descriptive."""
    by = [FISH_ALIASES.get(b, b) for b in by]
    cov = cov.copy()
    for old, new in FISH_ALIASES.items():                    # a 0.4.0 covariate table (old names only) still groups, for one version
        if old in cov and new not in cov:
            cov[new] = cov[old]
    L = long.merge(cov[["fish_id"] + [b for b in by if b in cov]], on="fish_id", how="left")
    L["all"] = "all fish"
    rows = []
    for b in ["all"] + [x for x in by if x in L]:
        for (fid, g), d in L.groupby(["feature_id", b], sort=False):
            v = d.value.dropna().to_numpy(float)
            n_nf, n_val = int((d.state == "NOT_FOUND").sum()), int(d.value.notna().sum())
            tested = n_nf + n_val
            row = dict(feature_id=fid, feature_level=d.feature_level.iloc[0], group_type=b, group=g, n_fish=len(d), n_with_value=n_val,
                       n_not_found_class=n_nf, n_tested=tested,
                       share_found_class=n_val / tested if tested else np.nan, share_not_found_class=n_nf / tested if tested else np.nan,
                       dosage_mean=float(v.mean()) if v.size else np.nan, dosage_median=float(np.median(v)) if v.size else np.nan,
                       dosage_min=float(v.min()) if v.size else np.nan, dosage_max=float(v.max()) if v.size else np.nan,
                       dosage_sd=float(v.std(ddof=1)) if v.size > 1 else np.nan)
            for s, k_ in d.tool_state.value_counts().items():
                row[f"n_{s}"] = int(k_)
            rows.append(row)
    out = pd.DataFrame(rows)
    ncols = [c for c in out.columns if c.startswith("n_") and c not in ("n_fish", "n_with_value", "n_not_found_class", "n_tested")]
    out[ncols] = out[ncols].fillna(0).astype(int)
    return out


def fixed_differences(summary: pd.DataFrame, min_fish=3, dosage_ranges=False):
    """Pairs of groups of one grouping with a fixed difference of a feature in the sample: every tested fish of group A
    has a value (found class) and every tested fish of group B is in the not-found class, each group with >= min_fish
    tested fish. Fish in LOW_SIGNAL / NOT_TESTABLE / NOT_ASSESSED are untested: they do not contradict a difference and
    are counted in n_untested_a / n_untested_b. dosage_ranges=True adds the rows dosage_ranges_disjoint_a_above_b for
    pairs where both groups have values (min of one group > max of the other; descriptive, no test; with groups of 3-5
    fish many pairs meet it by sampling, so it is off by default). Returns one row per feature x ordered group pair."""
    rows = []
    S = summary[summary.group_type != "all"]
    for (fid, gt), d in S.groupby(["feature_id", "group_type"], sort=False):
        d = d[d.group != NOT_IN_PEDIGREE]
        recs = d.to_dict("records")
        for i, a in enumerate(recs):
            for b in recs[i + 1:]:
                for x, y in ((a, b), (b, a)):
                    fixed = (x["n_tested"] >= min_fish and y["n_tested"] >= min_fish and x["share_found_class"] == 1.0
                             and y["share_not_found_class"] == 1.0)
                    disjoint = dosage_ranges and (x["n_with_value"] >= min_fish and y["n_with_value"] >= min_fish and x["dosage_min"] > y["dosage_max"])
                    if fixed or disjoint:
                        rows.append(dict(feature_id=fid, feature_level=x["feature_level"], group_type=gt, group_a=x["group"], group_b=y["group"],
                                         difference="found_in_a_not_found_in_b" if fixed else "dosage_ranges_disjoint_a_above_b",
                                         n_tested_a=x["n_tested"], n_tested_b=y["n_tested"], n_untested_a=x["n_fish"] - x["n_tested"],
                                         n_untested_b=y["n_fish"] - y["n_tested"], dosage_min_a=x["dosage_min"], dosage_max_a=x["dosage_max"],
                                         dosage_min_b=y["dosage_min"], dosage_max_b=y["dosage_max"], min_fish=min_fish,
                                         note="sample-level: no tested fish of the table contradicts it; not a population statement"))
    return pd.DataFrame(rows, columns=["feature_id", "feature_level", "group_type", "group_a", "group_b", "difference", "n_tested_a", "n_tested_b",
                                       "n_untested_a", "n_untested_b", "dosage_min_a", "dosage_max_a", "dosage_min_b", "dosage_max_b", "min_fish", "note"])


# ------------------------------------------------------------------------------------------------ VCF
def _fmt(x, nd=4):
    return "." if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:.{nd}g}" if isinstance(x, float) else str(x))


def write_vcf(long: pd.DataFrame, ann: pd.DataFrame, path, fish=None, contig_lengths: dict = None, version="", header_lines=()):
    """VCF 4.3, one record per feature that has coordinates on one contig (POS = start0 + 1, INFO END = end; REF N,
    ALT <KDOS>). FORMAT GT:VAL:UB:ST:EST:FT (CR-ALL-6 / CR-87-10): GT = ./. (no genotype is invented from a dosage);
    VAL = dosage estimate ('.' in a missing state, never 0); UB = one-sided 95 % upper bound of not-found rows;
    ST = KWeave state; EST = estimator with the policy / control set; FT = PASS, the contract missing state, or the
    quality of a flagged value. DS is never written (it is for hard calls 0 / 1 / 2 only).
    No file is written when no feature has coordinates (D11). Returns (n records, table of the features not exported)."""
    fish = list(fish) if fish is not None else list(pd.unique(long.fish_id))
    a = ann.set_index("feature_id")
    ok = (a.contig.fillna("") != "") & a.start0.notna() & a.end.notna()
    skipped = pd.DataFrame(dict(feature_id=a.index[~ok], feature_level=a.feature_level[~ok].to_numpy(),
                                reason=np.where(a.n_contigs[~ok].fillna(0).astype(float) > 1, "members on more than one contig: no single interval",
                                                "no coordinates in the feature annotation")))
    a = a[ok]
    if not len(a):
        return 0, skipped
    order = {c: i for i, c in enumerate(contig_lengths)} if contig_lengths else {c: i for i, c in enumerate(pd.unique(a.contig))}
    a = a.assign(_o=a.contig.map(order).fillna(len(order))).sort_values(["_o", "contig", "start0", "end"])
    cell = {}
    for r in long.itertuples():
        ft = "PASS" if r.quality == "PASS" else (r.state if r.state != VALUE else r.quality)
        cell[(r.feature_id, r.fish_id)] = ":".join(["./.", _fmt(float(r.value)) if pd.notna(r.value) else ".",
                                                    _fmt(float(r.upper_bound_95)) if pd.notna(r.upper_bound_95) else ".",
                                                    clean_id(r.tool_state) or ".", re.sub(r"[^A-Za-z0-9_.+|=-]", "_", r.estimator) or ".",
                                                    re.sub(r"[\s:,=]+", "_", ft) or "."])
    link = [c for c in LINK_COLUMNS if c in a]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("##fileformat=VCFv4.3\n")
        fh.write(f"##source={SOURCE_TOOL} {version}\n".replace(" \n", "\n"))
        for h in header_lines:
            fh.write("##" + h.replace("\n", " ") + "\n")
        fh.write("##kweave_note=VAL is a k-mer dosage estimate in assembled-unit equivalents relative to single-copy control words. "
                 "It is not a copy number and not a diploid alternate-allele dosage; it is not written in DS. Missing states are '.', never 0.\n")
        fh.write(f"##kweave_maturity={MT.label('export:vcf')} {MT.reason('export:vcf')}" + chr(10))
        fh.write("##kweave_coordinates=POS = start0 + 1 (1-based); END = end of the 0-based half-open interval [start0, end) of the feature annotation\n")
        fh.write('##ALT=<ID=KDOS,Description="Feature measured by k-mer dosage (word set, copy, locus, cluster or family); not a called copy-number variant">\n')
        fh.write('##INFO=<ID=END,Number=1,Type=Integer,Description="End position of the feature (1-based inclusive = end of the 0-based half-open interval)">\n')
        fh.write('##INFO=<ID=LEVEL,Number=1,Type=String,Description="Feature level (word_set, copy, locus, subfamily, family, cluster ...)">\n')
        fh.write('##INFO=<ID=UNIT,Number=1,Type=String,Description="Unit of VAL">\n')
        fh.write('##INFO=<ID=NUNITS,Number=1,Type=Float,Description="Units of the feature in the reference assembly">\n')
        fh.write('##INFO=<ID=NS,Number=1,Type=Integer,Description="Fish with a value">\n')
        fh.write('##INFO=<ID=PARENT,Number=1,Type=String,Description="feature_id of the next coarser level">\n')
        for c in link:
            fh.write(f'##INFO=<ID={c.upper()},Number=1,Type=String,Description="{c} of the feature (feature annotation)">\n')
        fh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Always ./.: no genotype is called from a k-mer dosage">\n')
        fh.write('##FORMAT=<ID=VAL,Number=1,Type=Float,Description="k-mer dosage estimate (assembled-unit equivalents; not an allele dosage, not bounded by 2); '
                 'missing in every state other than VALUE">\n')
        fh.write('##FORMAT=<ID=UB,Number=1,Type=Float,Description="One-sided 95 % upper bound of the dosage for rows in a not-found state">\n')
        fh.write('##FORMAT=<ID=ST,Number=1,Type=String,Description="KWeave state of the row (tool_state of the long table)">\n')
        fh.write('##FORMAT=<ID=EST,Number=1,Type=String,Description="Estimator, with |policy= and |control_set= when given">\n')
        fh.write('##FORMAT=<ID=FT,Number=1,Type=String,Description="PASS; the contract missing state of a missing row; or the quality of a flagged value '
                 '(FLAGGED, GATE_FAIL, GATE_NOT_RUN)">\n')
        for c in (contig_lengths or {}):
            fh.write(f"##contig=<ID={c},length={int(contig_lengths[c])}>\n")
        if not contig_lengths:
            for c in pd.unique(a.contig):
                fh.write(f"##contig=<ID={c}>\n")
        fh.write("\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"] + [clean_id(f) for f in fish]) + "\n")
        ns = long[long.value.notna()].groupby("feature_id").size()
        for fid, r in a.iterrows():
            info = [f"END={int(r.end)}", f"LEVEL={clean_id(r.feature_level)}", f"UNIT={clean_id(r.unit)}"]
            if pd.notna(r.get("n_units_reference", np.nan)):
                info.append(f"NUNITS={_fmt(float(r.n_units_reference))}")
            info.append(f"NS={int(ns.get(fid, 0))}")
            if r.get("parent_feature_id", ""):
                info.append(f"PARENT={clean_id(r.parent_feature_id)}")
            info += [f"{c.upper()}={clean_id(r[c])}" for c in link if r[c]]
            fh.write("\t".join([str(r.contig), str(int(r.start0) + 1), fid, "N", "<KDOS>", ".", ".", ";".join(info), "GT:VAL:UB:ST:EST:FT"]
                               + [cell.get((fid, f), "./.:.:.:.:.:.") for f in fish]) + "\n")
    return len(a), skipped


# ------------------------------------------------------------------------------------------------ set files
def feature_sets(ann: pd.DataFrame):
    """feature -> set rows from the link columns of the annotation (gene, domain, cluster, hog, gene_family, inversion,
    satellite_array) and from parent_feature_id (set_type 'parent'): feature_id, set_type, set_id, set_name."""
    rows = []
    for r in ann.itertuples():
        for c in LINK_COLUMNS:
            v = getattr(r, c, "")
            if isinstance(v, str) and v:
                rows.append((r.feature_id, c, v, f"{c}:{clean_id(v)}"))
        if isinstance(r.parent_feature_id, str) and r.parent_feature_id:
            rows.append((r.feature_id, "parent", r.parent_feature_id, clean_id(r.parent_feature_id)))
    return pd.DataFrame(rows, columns=["feature_id", "set_type", "set_id", "set_name"])


def write_set_files(ann: pd.DataFrame, outdir, prefix="", header=None):
    """feature_sets.tsv (long, with the provenance header), sets_plink.set (PLINK / GCTA --set: name, member ids, END),
    and for REGENIE-style aggregation tests sets_regenie.setlist.tsv (set, contig, first position, comma-separated member
    ids; members with coordinates on that contig), sets_regenie.anno.tsv (feature id, set, annotation = feature level)
    and sets_regenie.masks.tsv (one mask per feature level + 'all_levels'). Ids are the VCF ids. The PLINK / REGENIE
    files have no comment lines (their formats have none): their maturity and provenance are in the manifest."""
    fs = feature_sets(ann)
    p = lambda n: os.path.join(outdir, prefix + n)
    paths = dict(feature_sets=p("feature_sets.tsv"), plink_set=p("sets_plink.set"), regenie_setlist=p("sets_regenie.setlist.tsv"),
                 regenie_anno=p("sets_regenie.anno.tsv"), regenie_masks=p("sets_regenie.masks.tsv"))
    if header is not None:
        header(fs, paths["feature_sets"], "feature_sets")
    else:
        fs.to_csv(paths["feature_sets"], sep="\t", index=False, lineterminator="\n")
    a = ann.set_index("feature_id")
    with open(paths["plink_set"], "w", encoding="utf-8", newline="\n") as fh:
        for name, g in fs.groupby("set_name", sort=True):
            fh.write(name + "\n" + "\n".join(g.feature_id) + "\nEND\n\n")
    with open(paths["regenie_setlist"], "w", encoding="utf-8", newline="\n") as f1, open(paths["regenie_anno"], "w", encoding="utf-8", newline="\n") as f2:
        for name, g in fs.groupby("set_name", sort=True):
            m = a.loc[g.feature_id]
            m = m[(m.contig != "") & m.start0.notna()]
            if not len(m):
                continue
            c = m.contig.value_counts().index[0]
            m = m[m.contig == c].sort_values("start0")
            f1.write(f"{name}\t{c}\t{int(m.start0.min()) + 1}\t{','.join(m.index)}\n")
            for fid, lv in zip(m.index, m.feature_level):
                f2.write(f"{fid}\t{name}\t{clean_id(lv)}\n")
    lv = sorted(set(clean_id(x) for x in ann.feature_level))
    with open(paths["regenie_masks"], "w", encoding="utf-8", newline="\n") as fh:
        for x in lv:
            fh.write(f"{x}\t{x}\n")
        fh.write("all_levels\t" + ",".join(lv) + "\n")
    return paths


# ------------------------------------------------------------------------------------------------ provenance (D6)
def _md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def input_record(role, src, md5_max_bytes=200 * 1024 * 1024):
    """{role, path, bytes, md5} of a file, or of an in-memory table (md5 of its TSV form)."""
    if isinstance(src, pd.DataFrame):
        b = src.to_csv(sep="\t", index=False, lineterminator="\n").encode("utf-8")
        return dict(role=role, path="(in-memory table)", rows=len(src), bytes=len(b), md5=_md5_bytes(b), md5_of="TSV form of the table")
    p = str(src)
    st = os.stat(p)
    if st.st_size > md5_max_bytes:
        md5 = f"not computed (file over {md5_max_bytes >> 20} MB)"
    else:
        h = hashlib.md5()
        with open(p, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        md5 = h.hexdigest()
    return dict(role=role, path=p.replace("\\", "/"), bytes=st.st_size, md5=md5)


def _write_tsv(df, path, prov, label, why, comments=(), index=False):
    """`#weave-provenance: {json}`, `# coordinates: ...`, `# maturity: ...`, comment lines, then the table."""
    pr = dict(prov, file=os.path.basename(path), maturity=label, maturity_reason=why)
    buf = io.StringIO()
    buf.write("#weave-provenance: " + json.dumps(pr, ensure_ascii=False, sort_keys=True, default=str) + "\n")
    buf.write(f"# coordinates: {COORDINATES}\n")
    buf.write(f"# maturity: {label} {why}".rstrip() + "\n")
    for c in comments:
        buf.write("# " + str(c).replace("\n", " ") + "\n")
    df.to_csv(buf, sep="\t", index=index, lineterminator="\n", na_rep="NA")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(buf.getvalue())
    return path


# ------------------------------------------------------------------------------------------------ one call
def export_all(outdir, states: pd.DataFrame = None, estimates: pd.DataFrame = None, annotation: pd.DataFrame = None, pedigree=None,
               prefix="", k=31, panel_version="", assembly_version="", contig_lengths: dict = None, min_fish=3, version="", dosage_ranges=False,
               selection: dict = None, gate=None, gate_rule=DEFAULT_GATE_RULE, assembly="fClaHyb", frame="", inputs=None, input_maturity=(),
               command="", assembly_version_source=""):
    """Every export file from the state rows (report.result_report()['states']) and / or the estimate rows of
    dosage.estimate_dosage. Returns {name: path} (no 'vcf' when no feature has coordinates).

    selection        {policy / estimator / control_set: value}: the combination to export when a cell has several rows
                     (else export_default = yes in the input, else two rows for one cell are refused; D1)
    gate             gate.gate_table rows (DataFrame or TSV path) of the production calls; gate_rule: GATE_RULES (D5)
    assembly, assembly_version, frame, inputs [(role, path or DataFrame)], command: provenance of every file (D6)
    input_maturity   maturity keys of the inputs (e.g. 'step:result_state_generic_catalogue_path'); with the policies of
                     the rows and the pedigree they set the label of each file (lowest label; D8)
    When a fish x feature is in both the state rows and the estimate rows, the state row is exported and the estimate row
    is counted in the manifest (n_estimate_rows_superseded_by_state_rows): a fixed rule, never input order."""
    cm = _copy_map(annotation)
    parts, rules = [], {}
    if states is not None and len(states):
        p, rules["states"] = select_rows(long_from_states(states, copy_map=cm), selection, "state rows")
        parts.append(p)
    if estimates is not None and len(estimates):
        p, rules["estimates"] = select_rows(long_from_estimates(estimates, copy_map=cm), selection, "estimate rows")
        parts.append(p)
    if not parts:
        raise ValueError("export_all needs states and / or estimates")
    n_superseded = 0
    if len(parts) == 2:
        key = set(zip(parts[0].fish_id, parts[0].feature_id))
        sup = np.array([(f, x) in key for f, x in zip(parts[1].fish_id, parts[1].feature_id)], bool)
        n_superseded = int(sup.sum())
        parts[1] = parts[1][~sup]
    long = pd.concat(parts, ignore_index=True)
    long, gate_summary = apply_gate(long, gate, gate_rule)
    long = check_long(_combination_in_estimator(long))
    ann = annotation_table(long, annotation, k, panel_version, assembly_version, states)
    xw = crosswalk(long, ann)
    cov = covariates(long, pedigree, states)
    ped = read_pedigree(pedigree)
    ped_family = ped is not None and (ped["family"].notna().any() or ped["cc"].notna().any())
    if ped_family:
        MT.warn("step:pedigree_family_cc_broodlink")
    summ = group_summary(long, cov)
    fx = fixed_differences(summ, min_fish, dosage_ranges)

    # ---- maturity per file: the lowest label of what it holds (D8)
    value_keys = list(input_maturity) + [MT.policy_key(p) for p in pd.unique(long.policy)]
    fam_keys = ["step:pedigree_family_cc_broodlink"] if ped_family else []
    holds = dict(long=value_keys, matrix=value_keys, state_matrix=value_keys, vcf=value_keys, covariates=value_keys + fam_keys,
                 fam=fam_keys, group_summary=value_keys + fam_keys, fixed_differences=value_keys + fam_keys)
    # ---- provenance (D6)
    recs = [input_record(r, s) for r, s in (inputs or [])]
    given = {x["role"] for x in recs}
    for role, src in (("state rows", states), ("estimate rows", estimates), ("annotation", annotation), ("pedigree / fish covariates", pedigree), ("control gate", gate)):
        if src is not None and role not in given and (isinstance(src, pd.DataFrame) or os.path.isfile(str(src))):
            recs.append(input_record(role, src))
    prov = dict(tool=SOURCE_TOOL, tool_version=version, step="export", assembly=assembly,
                assembly_version=assembly_version or "NOT GIVEN", assembly_version_source=assembly_version_source or ("argument" if assembly_version else "not given"),
                frame=frame, coordinates=COORDINATES, created=datetime.datetime.now().isoformat(timespec="seconds"), command=command,
                parameters=dict(k=k, panel_version=panel_version, min_fish=min_fish, dosage_ranges=dosage_ranges, prefix=prefix),
                selection=selection or {}, selection_rule=rules, gate_rule=gate_rule, inputs=recs)
    gate_line = (f"call_gate: rule {gate_rule} ({GATE_RULES[gate_rule]}); rows per call gate {gate_summary['rows_per_call_gate']}; "
                 f"values withheld {gate_summary['values_withheld']}"
                 + ("; allow-listed NOT_TESTED: " + " | ".join(f"{k_} (targets: {', '.join(v)})" for k_, v in gate_summary["allowed_not_tested"].items())
                    if gate_summary["allowed_not_tested"] else "")
                 + ("" if gate_summary["gate_given"] else "; NO GATE WAS GIVEN: every value is GATE_NOT_RUN"))
    fish_line = ("fish attributes family, cc, population read by name from the pedigree / BroodLink covariates table "
                 + (f"({next((r['path'] + ' md5 ' + r['md5'] for r in recs if r['role'] == 'pedigree / fish covariates'), '')})" if ped is not None else "(none given)")
                 + "; broodstock_family / network_component are alias copies of family / cc (0.4.0 names, kept for one version)")
    selection_line = "selection of one row per fish x feature: " + "; ".join(f"{k_}: {v}" for k_, v in rules.items())

    os.makedirs(outdir, exist_ok=True)
    p = lambda n: os.path.join(outdir, prefix + n)
    paths = dict(long=p("dosage_long.tsv"), matrix=p("dosage_matrix.tsv"), state_matrix=p("state_matrix.tsv"), vcf=p("dosage.vcf"),
                 vcf_not_exported=p("vcf_not_exported.tsv"), annotation=p("feature_annotation.tsv"), crosswalk=p("feature_crosswalk.tsv"),
                 covariates=p("covariates.tsv"), fam=p("samples.fam"), group_summary=p("group_summary.tsv"),
                 fixed_differences=p("fixed_differences.tsv"), manifest=p("EXPORT_MANIFEST.json"))
    labels = {}

    def lab(name):
        if name not in labels:
            labels[name] = MT.file_label("export:" + name, holds.get(name, ()))
        return labels[name]

    def wt(df, path, name, comments=(), index=False):
        return _write_tsv(df, path, prov, *lab(name), comments=comments, index=index)

    wt(long, paths["long"], "long", [gate_line, selection_line, "state = contract state; tool_state = KWeave word; value_type is a k-mer dosage "
                                                                "estimate, not a copy number; missing rows are NA, never 0"])
    fish = list(cov.fish_id)
    wt(long.pivot(index="feature_id", columns="fish_id", values="value").reindex(index=ann.feature_id, columns=fish), paths["matrix"], "matrix",
       [gate_line, "NA = no value (see state_matrix.tsv and the long table)"], index=True)
    wt(long.pivot(index="feature_id", columns="fish_id", values="state").reindex(index=ann.feature_id, columns=fish), paths["state_matrix"],
       "state_matrix", ["contract state per fish x feature"], index=True)
    wt(ann, paths["annotation"], "annotation")
    wt(xw, paths["crosswalk"], "crosswalk")
    wt(cov, paths["covariates"], "covariates", [fish_line])
    write_fam(cov, paths["fam"])
    wt(summ, paths["group_summary"], "group_summary", [fish_line, "group_type family / cc / population (0.4.0: broodstock_family / network_component)"])
    wt(fx, paths["fixed_differences"], "fixed_differences", [fish_line])
    vlab, vwhy = lab("vcf")
    n_vcf, skipped = write_vcf(long, ann, paths["vcf"], fish, contig_lengths, version,
                               header_lines=["kweave_provenance=" + json.dumps(dict(prov, file=os.path.basename(paths["vcf"]), maturity=vlab,
                                                                                    maturity_reason=vwhy), sort_keys=True, default=str),
                                             "kweave_" + gate_line.replace(": ", "=", 1)])
    not_written = {}
    if not n_vcf:
        paths.pop("vcf")
        if os.path.isfile(p("dosage.vcf")):
            os.remove(p("dosage.vcf"))          # a VCF of an earlier export into the same folder must not stay beside this one
        not_written["vcf"] = "no feature has coordinates on one contig: no VCF with 0 records is written (CR-ALL-6); every feature is in vcf_not_exported.tsv"
    wt(skipped, paths["vcf_not_exported"], "vcf_not_exported")
    paths.update(write_set_files(ann, outdir, prefix, header=lambda df, path, name: wt(df, path, name)))
    for name in paths:
        lab(name)
    with open(paths["manifest"], "w", encoding="utf-8", newline="\n") as fh:
        json.dump(dict(source_tool=SOURCE_TOOL, version=version, provenance=prov, n_fish=len(fish), n_features=len(ann), n_rows=len(long),
                       n_rows_with_value=int(long.value.notna().sum()), n_rows_missing_with_reason=int(long.value.isna().sum()),
                       n_estimate_rows_superseded_by_state_rows=n_superseded,
                       n_vcf_records=int(n_vcf), n_features_not_in_vcf=int(len(skipped)), files_not_written=not_written,
                       states=long.state.value_counts().to_dict(), tool_states=long.tool_state.value_counts().to_dict(),
                       call_gate=gate_summary, value_type=VALUE_TYPE, state_map=STATE_MAP, estimate_status_map=ESTIMATE_STATUS_MAP,
                       value_states=list(VALUE_STATES), missing_states=list(MISSING_STATES),
                       coordinates="feature annotation: 0-based, half-open [start0, end); VCF POS = start0 + 1, INFO END = end",
                       fish_id="fish ID = SRA sample name (the `sample` of the engine)", files={k_: os.path.basename(v) for k_, v in paths.items()},
                       maturity={k_: labels[k_][0] for k_ in paths},
                       maturity_reason={k_: labels[k_][1] for k_ in paths if labels[k_][0] != MT.TESTED},
                       column_aliases=dict(FISH_ALIASES, family_in_annotation="gene_family (0.4.0 annotation column `family` = gene family)")),
                  fh, indent=1, default=str)
    return paths
