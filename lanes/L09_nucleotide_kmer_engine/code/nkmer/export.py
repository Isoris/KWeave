"""Exports for GWAS / QTL / breeding analyses (nkmer 0.4.0, branch review-2026-12-08; author requirement of 8 Dec 2026).

Every dosage row of a run (fish x feature, at every level the run produced: word set, copy, locus, subfamily, family,
cluster ...) is written in forms that association and breeding tools read:

  <prefix>dosage_long.tsv            one row per fish x feature (the complete table; every other file is derived from it)
  <prefix>dosage_matrix.tsv          features x fish, value or NA
  <prefix>state_matrix.tsv           features x fish, the result state
  <prefix>dosage.vcf                 one record per feature with coordinates; FORMAT DS:UB:ST:EST:FT
  <prefix>vcf_not_exported.tsv       features without coordinates on one contig (they are in the long table)
  <prefix>feature_annotation.tsv     feature_id -> level, native id, coordinates (0-based, half-open), links up and down
  <prefix>covariates.tsv             per fish: family, pedigree component (CC), population, control depth, QC counts
  <prefix>samples.fam                PLINK .fam (family id, fish id, parents when the pedigree table has them)
  <prefix>group_summary.tsv          per feature x group (family / CC / population / all fish): n, states, dosage summary
  <prefix>fixed_differences.tsv      per feature x pair of groups: every tested fish of one group in the found class and
                                     every tested fish of the other in the not-found class
  <prefix>feature_sets.tsv (+ .set, regenie set-list / anno-file / mask-def)   feature -> gene, domain, cluster, HOG,
                                     family, inversion sets for aggregation tests

Rules:
  - A value is a k-mer DOSAGE ESTIMATE in units of the feature (assembled-unit equivalents). It is not a copy number and
    not a diploid alternate-allele dosage (it is not bounded by 2).
  - NOT_FOUND, NOT_FOUND_JUNCTION_SUPPORTED, LOW_SIGNAL and NOT_TESTABLE rows have NO value: value = NA / '.', with the
    state as missing_reason. They are never written as 0. NOT_FOUND rows carry the one-sided 95 % upper bound. The number
    the engine computed stays in the separate column estimate_before_state of the long table.
  - DOSAGE_ESTIMATED and LOW_RELATIVE_TO_COHORT rows have a value (LOW_RELATIVE_TO_COHORT is an estimate at or above the
    low cut; the label is kept in state and quality).
  - Fish, family, component and population labels are looked up in the pedigree table; nothing is inferred.
  - group_summary and fixed_differences are descriptive counts over the fish of the table. "Fixed difference" is used in
    the sample sense: no fish of the table contradicts it. With few fish per group it says little; n is in every row.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

from . import maturity as MT
from . import result_state as RS
from .report import read_pedigree

VALUE_STATES = ("DOSAGE_ESTIMATED", "LOW_RELATIVE_TO_COHORT")
NOT_FOUND_CLASS = ("NOT_FOUND", "NOT_FOUND_JUNCTION_SUPPORTED")
MISSING_STATES = ("NOT_FOUND", "NOT_FOUND_JUNCTION_SUPPORTED", "LOW_SIGNAL", "NOT_TESTABLE")
ESTIMATE_STATUS_WITH_VALUE = ("ESTIMATED", "DETECTED")     # prefixes of the status of dosage.estimate_dosage rows
DEFAULT_STATE_ESTIMATOR = "ratio_of_sums"                  # result_state.target_metrics: sum(count) x units / sum(multiplicity x control depth)
VALUE_TYPE = "kmer_dosage_estimate"
LINK_COLUMNS = ("gene", "domain", "cluster", "hog", "family", "inversion", "satellite_array")
ANNOTATION_COLUMNS = ("feature_id", "feature_level", "native_id", "contig", "start0", "end", "strand", "haplotype", "n_contigs",
                      "parent_feature_id") + LINK_COLUMNS + ("unit", "n_units_reference", "n_words", "k", "estimator", "value_type",
                                                             "panel_version", "assembly_version", "source_tool")
LONG_COLUMNS = ("fish_id", "feature_id", "feature_level", "native_id", "value", "value_type", "unit", "estimator", "state", "quality",
                "missing_reason", "upper_bound_95", "estimate_before_state", "flags", "control_depth", "policy", "source_tool")
SOURCE_TOOL = "KWeave nkmer"


def clean_id(x):
    """Identifier safe for a VCF ID / INFO value and a PLINK id: whitespace, ';', ',', '=' -> '_'."""
    return re.sub(r"[\s;,=]+", "_", str(x))


def feature_id(level, native_id):
    """The shared feature id: '<feature_level>:<native id>' (native id = the engine's own id, e.g. a target_id, a group of a
    level, or a word class 'family|word set')."""
    return f"{clean_id(level)}:{clean_id(native_id)}"


# ------------------------------------------------------------------------------------------------ long table
def long_from_states(states: pd.DataFrame, level="word_set", estimator=None, state_col="result_state"):
    """Rows of result_state.assign_states / report.result_report -> the long table. A 'level' column (catalogue path)
    gives the feature level and 'group' the native id; else every target is a `level` feature (default word_set)."""
    s = states.reset_index(drop=True)
    lv = s["level"].astype(str) if "level" in s else pd.Series(level, index=s.index)
    nat = s["group"].astype(str) if "group" in s and "level" in s else s["target"].astype(str)
    st = s[state_col].astype(str)
    has = st.isin(VALUE_STATES)
    est = s["estimator"].astype(str) if "estimator" in s else pd.Series(estimator or DEFAULT_STATE_ESTIMATOR, index=s.index)
    flags = s["state_flags"].fillna("").astype(str) if "state_flags" in s else pd.Series("", index=s.index)
    d = pd.DataFrame(dict(
        fish_id=s["sample"].astype(str), feature_id=[feature_id(a, b) for a, b in zip(lv, nat)], feature_level=lv, native_id=nat,
        value=np.where(has, s.dosage_estimate.astype(float), np.nan), value_type=VALUE_TYPE,
        unit=(s["unit"].astype(str) + " equivalents") if "unit" in s else "assembled unit equivalents", estimator=est, state=st,
        quality=np.where(has & (flags == ""), "PASS", np.where(has, "FLAGGED", "MISSING")),
        missing_reason=np.where(has, "", st),
        upper_bound_95=np.where(st.isin(NOT_FOUND_CLASS), s.get("dosage_upper_bound_95", pd.Series(np.nan, index=s.index)).astype(float), np.nan),
        estimate_before_state=s.dosage_estimate.astype(float), flags=flags,
        control_depth=s.get("control_depth", pd.Series(np.nan, index=s.index)).astype(float),
        policy=s.get("policy", pd.Series("", index=s.index)).fillna("").astype(str), source_tool=SOURCE_TOOL))
    return d[list(LONG_COLUMNS)]


def long_from_estimates(estimates: pd.DataFrame):
    """sample_copy_estimates rows of dosage.estimate_dosage (sample, level, group, estimator, estimate, status, qc_flags)
    -> the long table. A row has a value when its status starts with ESTIMATED or DETECTED; every other status
    (NOT_DETECTED, UNRESOLVED, NOT_COUNTED, NO_ELIGIBLE_MARKER ...) is missing with the status as reason, never 0.
    Rows of the control hold-out and of shared words (level 'control' / 'shared') are left out."""
    e = estimates[~estimates.level.isin(["control", "shared"])].reset_index(drop=True)
    st = e.status.fillna("").astype(str)
    has = st.str.startswith(ESTIMATE_STATUS_WITH_VALUE) & np.isfinite(e.estimate.astype(float))
    flags = e.qc_flags.fillna("").astype(str) if "qc_flags" in e else pd.Series("", index=e.index)
    d = pd.DataFrame(dict(
        fish_id=e["sample"].astype(str), feature_id=[feature_id(a, b) for a, b in zip(e.level, e.group)], feature_level=e.level.astype(str),
        native_id=e.group.astype(str), value=np.where(has, e.estimate.astype(float), np.nan), value_type=VALUE_TYPE,
        unit=e.get("scale", pd.Series("assembled unit equivalents", index=e.index)).astype(str), estimator=e.estimator.astype(str),
        state=st, quality=np.where(has & (flags == ""), "PASS", np.where(has, "FLAGGED", "MISSING")), missing_reason=np.where(has, "", st),
        upper_bound_95=np.nan, estimate_before_state=e.estimate.astype(float), flags=flags,
        control_depth=e.get("control_depth_global", pd.Series(np.nan, index=e.index)).astype(float), policy="", source_tool=SOURCE_TOOL))
    return d[list(LONG_COLUMNS)]


def check_long(long: pd.DataFrame):
    """Raises when a rule of the export is broken: a missing-state row with a value, a duplicate fish x feature, a value
    row without an estimator."""
    bad = long[long.state.isin(MISSING_STATES) & long.value.notna()]
    if len(bad):
        raise ValueError(f"{len(bad)} rows in a missing state carry a value (first: {bad.iloc[0].to_dict()})")
    if long.duplicated(["fish_id", "feature_id"]).any():
        raise ValueError("duplicate fish_id x feature_id rows: give one policy / one control set per export")
    if (long.value.notna() & (long.estimator.fillna("") == "")).any():
        raise ValueError("a row with a value has no estimator")
    return long


# ------------------------------------------------------------------------------------------------ annotation
def annotation_from_targets(targets, levels=None):
    """Feature annotation from a target table (TargetSet, or the targets.tsv DataFrame of a catalogue): one row per copy
    (finest level, feature_level 'copy') with its interval, and one row per group of every coarser level with the span of
    its members when they lie on one contig (else no coordinates, n_contigs > 1). parent_feature_id = the group of the
    next coarser level."""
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
             "note", "haplotype", "context_of", "no_copy_matching"}
    levels = [l for l in (levels or [c for c in t.columns if c not in fixed])]
    finest = levels[-1] if levels else "copy"
    coarse = [l for l in levels if l != finest]
    out = []
    for r in t.itertuples(index=False):
        d = r._asdict()
        has = bool(d.get("contig")) and pd.notna(d.get("start0")) and int(d.get("start0", -1)) >= 0
        par = next((feature_id(l, d[l]) for l in reversed(coarse) if d.get(l)), "")
        row = dict(feature_id=feature_id(finest, d.get(finest) or d["target_id"]), feature_level=finest, native_id=d.get(finest) or d["target_id"],
                   contig=d["contig"] if has else "", start0=int(d["start0"]) if has else np.nan, end=int(d["end"]) if has else np.nan,
                   strand=d.get("strand", ""), haplotype=d.get("haplotype", ""), n_contigs=1 if has else 0, parent_feature_id=par)
        row.update({l: d[l] for l in coarse if l in LINK_COLUMNS and d.get(l)})
        out.append(row)
    for i, l in enumerate(coarse):
        for g, m in t[t[l].fillna("").astype(str) != ""].groupby(l, sort=False):
            mm = m[(m.contig.fillna("") != "") & (m.start0.astype(float) >= 0)] if "contig" in m else m.iloc[0:0]
            one = mm.contig.nunique() == 1 and len(mm) == len(m)
            par = next((feature_id(p, m[p].iloc[0]) for p in reversed(coarse[:i]) if m[p].nunique() == 1 and m[p].iloc[0]), "")
            row = dict(feature_id=feature_id(l, g), feature_level=l, native_id=g, contig=mm.contig.iloc[0] if one else "",
                       start0=int(mm.start0.min()) if one else np.nan, end=int(mm.end.max()) if one else np.nan, strand="", haplotype="",
                       n_contigs=int(mm.contig.nunique()) if len(mm) else 0, parent_feature_id=par)
            row.update({p: m[p].iloc[0] for p in coarse[:i] if p in LINK_COLUMNS and m[p].nunique() == 1})
            out.append(row)
    return pd.DataFrame(out).drop_duplicates("feature_id").reset_index(drop=True)


def annotation_table(long: pd.DataFrame, annotation: pd.DataFrame = None, k=31, panel_version="", assembly_version="", states: pd.DataFrame = None):
    """One row per feature of the long table. `annotation` (optional): feature_id (or feature_level + native_id) with
    contig, start0, end (0-based, half-open), strand, haplotype, parent_feature_id and any of the link columns
    (gene, domain, cluster, hog, family, inversion, satellite_array). Features that are not in it are kept without
    coordinates. states (optional) adds n_units_reference and n_words of the word sets."""
    f = long.groupby("feature_id", sort=False).agg(feature_level=("feature_level", "first"), native_id=("native_id", "first"),
                                                   unit=("unit", "first"), estimator=("estimator", "first"),
                                                   value_type=("value_type", "first")).reset_index()
    if annotation is not None and len(annotation):
        a = annotation.copy()
        if "feature_id" not in a:
            a["feature_id"] = [feature_id(x, y) for x, y in zip(a.feature_level, a.native_id)]
        a = a.drop(columns=[c for c in ("feature_level", "native_id", "unit", "estimator", "value_type") if c in a]).drop_duplicates("feature_id")
        f = f.merge(a, on="feature_id", how="left")
    if states is not None and "n_units_reference" in states:
        s = states.copy()
        lv = s["level"].astype(str) if "level" in s else "word_set"
        nat = s["group"].astype(str) if "group" in s and "level" in s else s["target"].astype(str)
        s["feature_id"] = [feature_id(a_, b_) for a_, b_ in zip(lv if not isinstance(lv, str) else [lv] * len(s), nat)]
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


# ------------------------------------------------------------------------------------------------ fish side
def covariates(long: pd.DataFrame, pedigree=None, states: pd.DataFrame = None):
    """Per fish: broodstock_family, network_component (CC), population (looked up; 'not in pedigree table' when the fish
    or the column is not there), control_depth, n_controls, sample checks of the caller, and the number of features per
    state / with a value. One row per fish of the long table."""
    ped = read_pedigree(pedigree)
    c = long.groupby("fish_id", sort=False).agg(n_features=("feature_id", "size"), n_features_with_value=("value", lambda x: int(x.notna().sum())),
                                                control_depth=("control_depth", "median")).reset_index()
    cnt = long.groupby(["fish_id", "state"]).size().unstack(fill_value=0)
    cnt.columns = [f"n_{x}" for x in cnt.columns]
    c = c.merge(cnt.reset_index(), on="fish_id", how="left")
    if states is not None:
        keep = [x for x in ("n_controls", "sample_checks_caller", "sample_checks_caller_pass") if x in states]
        if keep:
            c = c.merge(states.groupby("sample")[keep].first().reset_index().rename(columns={"sample": "fish_id"}), on="fish_id", how="left")
    cols = ["broodstock_family", "network_component", "population"]
    if ped is not None:
        extra = [x for x in ("father_id", "mother_id", "sex") if x in ped]
        c = c.merge(ped[["sample"] + cols + extra].rename(columns={"sample": "fish_id"}), on="fish_id", how="left")
    for x in cols:
        c[x] = (c[x] if x in c else pd.Series(np.nan, index=c.index)).fillna("not in pedigree table").astype(str)
    front = ["fish_id"] + cols
    return c[front + [x for x in c.columns if x not in front]]


def write_fam(cov: pd.DataFrame, path):
    """PLINK .fam: family id (broodstock family; the fish id when not in the pedigree table), fish id, father, mother
    (0 unless the pedigree table has father_id / mother_id), sex (0 unless given), phenotype -9."""
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in cov.itertuples():
            fam = r.broodstock_family if r.broodstock_family != "not in pedigree table" else r.fish_id
            g = lambda n: (str(getattr(r, n)) if hasattr(r, n) and pd.notna(getattr(r, n)) and str(getattr(r, n)) else "0")
            fh.write(" ".join([clean_id(fam), clean_id(r.fish_id), g("father_id"), g("mother_id"), g("sex"), "-9"]) + "\n")
    return path


# ------------------------------------------------------------------------------------------------ groups
def group_summary(long: pd.DataFrame, cov: pd.DataFrame, by=("broodstock_family", "network_component", "population")):
    """Per feature x group, for every grouping of `by` and for all fish (group_type 'all'): n fish, n with a value, n per
    state, share in the found class and in the not-found class among the tested fish, dosage n / mean / median / min /
    max / sd over the fish with a value. Descriptive."""
    L = long.merge(cov[["fish_id"] + [b for b in by if b in cov]], on="fish_id", how="left")
    L["all"] = "all fish"
    rows = []
    for b in ["all"] + [x for x in by if x in L]:
        for (fid, g), d in L.groupby(["feature_id", b], sort=False):
            v = d.value.dropna().to_numpy(float)
            n_nf, n_val = int(d.state.isin(NOT_FOUND_CLASS).sum()), int(d.value.notna().sum())
            tested = n_nf + n_val
            row = dict(feature_id=fid, feature_level=d.feature_level.iloc[0], group_type=b, group=g, n_fish=len(d), n_with_value=n_val,
                       n_not_found_class=n_nf, n_tested=tested,
                       share_found_class=n_val / tested if tested else np.nan, share_not_found_class=n_nf / tested if tested else np.nan,
                       dosage_mean=float(v.mean()) if v.size else np.nan, dosage_median=float(np.median(v)) if v.size else np.nan,
                       dosage_min=float(v.min()) if v.size else np.nan, dosage_max=float(v.max()) if v.size else np.nan,
                       dosage_sd=float(v.std(ddof=1)) if v.size > 1 else np.nan)
            for s, k_ in d.state.value_counts().items():
                row[f"n_{s}"] = int(k_)
            rows.append(row)
    out = pd.DataFrame(rows)
    ncols = [c for c in out.columns if c.startswith("n_") and c not in ("n_fish", "n_with_value", "n_not_found_class", "n_tested")]
    out[ncols] = out[ncols].fillna(0).astype(int)
    return out


def fixed_differences(summary: pd.DataFrame, min_fish=3, dosage_ranges=False):
    """Pairs of groups of one grouping with a fixed difference of a feature in the sample: every tested fish of group A
    has a value (found class) and every tested fish of group B is in the not-found class, each group with >= min_fish
    tested fish. Fish in LOW_SIGNAL / NOT_TESTABLE are untested: they do not contradict a difference and are counted in
    n_untested_a / n_untested_b. dosage_ranges=True adds the rows dosage_ranges_disjoint_a_above_b for pairs where both
    groups have values (min of one group > max of the other; descriptive, no test; with groups of 3-5 fish many pairs
    meet it by sampling, so it is off by default). Returns one row per feature x ordered group pair."""
    rows = []
    S = summary[summary.group_type != "all"]
    for (fid, gt), d in S.groupby(["feature_id", "group_type"], sort=False):
        d = d[d.group != "not in pedigree table"]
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


def write_vcf(long: pd.DataFrame, ann: pd.DataFrame, path, fish=None, contig_lengths: dict = None, version=""):
    """VCF 4.3, one record per feature that has coordinates on one contig (POS = start0 + 1, INFO END = end; REF N,
    ALT <KDOS>). FORMAT DS:UB:ST:EST:FT. DS = dosage estimate ('.' in a missing state, never 0); UB = one-sided 95 %
    upper bound of NOT_FOUND rows; ST = state; EST = estimator; FT = PASS, or the flags, or the state of a missing row.
    Returns (n records written, table of the features not exported with the reason)."""
    fish = list(fish) if fish is not None else list(pd.unique(long.fish_id))
    a = ann.set_index("feature_id")
    ok = (a.contig.fillna("") != "") & a.start0.notna() & a.end.notna()
    skipped = pd.DataFrame(dict(feature_id=a.index[~ok], feature_level=a.feature_level[~ok].to_numpy(),
                                reason=np.where(a.n_contigs[~ok].fillna(0).astype(float) > 1, "members on more than one contig: no single interval",
                                                "no coordinates in the feature annotation")))
    a = a[ok]
    order = {c: i for i, c in enumerate(contig_lengths)} if contig_lengths else {c: i for i, c in enumerate(pd.unique(a.contig))}
    a = a.assign(_o=a.contig.map(order).fillna(len(order))).sort_values(["_o", "contig", "start0", "end"])
    cell = {}
    for r in long.itertuples():
        ft = "PASS" if (pd.notna(r.value) and not r.flags) else ";".join(x for x in ([r.state] if pd.isna(r.value) else []) + [r.flags] if x)
        cell[(r.feature_id, r.fish_id)] = ":".join([_fmt(float(r.value)) if pd.notna(r.value) else ".",
                                                    _fmt(float(r.upper_bound_95)) if pd.notna(r.upper_bound_95) else ".",
                                                    clean_id(r.state) or ".", re.sub(r"[^A-Za-z0-9_.+-]", "_", r.estimator) or ".",
                                                    re.sub(r"[\s:,=]+", "_", ft) or "."])
    link = [c for c in LINK_COLUMNS if c in a]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("##fileformat=VCFv4.3\n")
        fh.write(f"##source={SOURCE_TOOL} {version}\n".replace(" \n", "\n"))
        fh.write("##kweave_note=DS is a k-mer dosage estimate in assembled-unit equivalents relative to single-copy control words. "
                 "It is not a copy number and not a diploid alternate-allele dosage. Missing states are '.', never 0.\n")
        fh.write(f"##kweave_maturity={MT.label('export:vcf')} {MT.reason('export:vcf')}" + chr(10))
        fh.write("##kweave_coordinates=POS = start0 + 1 (1-based); END = end of the 0-based half-open interval [start0, end) of the feature annotation\n")
        fh.write('##ALT=<ID=KDOS,Description="Feature measured by k-mer dosage (word set, copy, locus, cluster or family); not a called copy-number variant">\n')
        fh.write('##INFO=<ID=END,Number=1,Type=Integer,Description="End position of the feature (1-based inclusive = end of the 0-based half-open interval)">\n')
        fh.write('##INFO=<ID=LEVEL,Number=1,Type=String,Description="Feature level (word_set, copy, locus, subfamily, family, cluster ...)">\n')
        fh.write('##INFO=<ID=UNIT,Number=1,Type=String,Description="Unit of DS">\n')
        fh.write('##INFO=<ID=NUNITS,Number=1,Type=Float,Description="Units of the feature in the reference assembly">\n')
        fh.write('##INFO=<ID=NS,Number=1,Type=Integer,Description="Fish with a value">\n')
        fh.write('##INFO=<ID=PARENT,Number=1,Type=String,Description="feature_id of the next coarser level">\n')
        for c in link:
            fh.write(f'##INFO=<ID={c.upper()},Number=1,Type=String,Description="{c} of the feature (feature annotation)">\n')
        fh.write('##FORMAT=<ID=DS,Number=1,Type=Float,Description="k-mer dosage estimate (assembled-unit equivalents); missing when the state is NOT_FOUND, NOT_FOUND_JUNCTION_SUPPORTED, LOW_SIGNAL or NOT_TESTABLE">\n')
        fh.write('##FORMAT=<ID=UB,Number=1,Type=Float,Description="One-sided 95 % upper bound of the dosage for rows in a not-found state">\n')
        fh.write('##FORMAT=<ID=ST,Number=1,Type=String,Description="Result state of the row">\n')
        fh.write('##FORMAT=<ID=EST,Number=1,Type=String,Description="Estimator">\n')
        fh.write('##FORMAT=<ID=FT,Number=1,Type=String,Description="PASS, or the flags of the row; for a missing row the state and its flags (the reason)">\n')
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
            fh.write("\t".join([str(r.contig), str(int(r.start0) + 1), fid, "N", "<KDOS>", ".", ".", ";".join(info), "DS:UB:ST:EST:FT"]
                               + [cell.get((fid, f), ".:.:.:.:.") for f in fish]) + "\n")
    return len(a), skipped


# ------------------------------------------------------------------------------------------------ set files
def feature_sets(ann: pd.DataFrame):
    """feature -> set rows from the link columns of the annotation (gene, domain, cluster, hog, family, inversion,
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


def write_set_files(ann: pd.DataFrame, outdir, prefix=""):
    """feature_sets.tsv (long), sets_plink.set (PLINK / GCTA --set: name, member ids, END), and for REGENIE-style
    aggregation tests sets_regenie.setlist.tsv (set, contig, first position, comma-separated member ids; members with
    coordinates on that contig), sets_regenie.anno.tsv (feature id, set, annotation = feature level) and
    sets_regenie.masks.tsv (one mask per feature level + 'all_levels'). Ids are the VCF ids."""
    fs = feature_sets(ann)
    p = lambda n: os.path.join(outdir, prefix + n)
    paths = dict(feature_sets=p("feature_sets.tsv"), plink_set=p("sets_plink.set"), regenie_setlist=p("sets_regenie.setlist.tsv"),
                 regenie_anno=p("sets_regenie.anno.tsv"), regenie_masks=p("sets_regenie.masks.tsv"))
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


# ------------------------------------------------------------------------------------------------ one call
def export_all(outdir, states: pd.DataFrame = None, estimates: pd.DataFrame = None, annotation: pd.DataFrame = None, pedigree=None,
               prefix="", k=31, panel_version="", assembly_version="", contig_lengths: dict = None, min_fish=3, version="", dosage_ranges=False):
    """Every export file from the state rows (report.result_report()['states']) and / or the estimate rows of
    dosage.estimate_dosage. When both hold a fish x feature, the state row is kept. Returns {name: path}."""
    parts = []
    if states is not None and len(states):
        parts.append(long_from_states(states))
    if estimates is not None and len(estimates):
        parts.append(long_from_estimates(estimates))
    if not parts:
        raise ValueError("export_all needs states and / or estimates")
    long = check_long(pd.concat(parts, ignore_index=True).drop_duplicates(["fish_id", "feature_id"], keep="first").reset_index(drop=True))
    ann = annotation_table(long, annotation, k, panel_version, assembly_version, states)
    cov = covariates(long, pedigree, states)
    summ = group_summary(long, cov)
    fx = fixed_differences(summ, min_fish, dosage_ranges)
    os.makedirs(outdir, exist_ok=True)
    p = lambda n: os.path.join(outdir, prefix + n)
    kw = dict(sep="\t", index=False, lineterminator="\n", na_rep="NA")
    paths = dict(long=p("dosage_long.tsv"), matrix=p("dosage_matrix.tsv"), state_matrix=p("state_matrix.tsv"), vcf=p("dosage.vcf"),
                 vcf_not_exported=p("vcf_not_exported.tsv"), annotation=p("feature_annotation.tsv"), covariates=p("covariates.tsv"),
                 fam=p("samples.fam"), group_summary=p("group_summary.tsv"), fixed_differences=p("fixed_differences.tsv"), manifest=p("EXPORT_MANIFEST.json"))
    long.to_csv(paths["long"], **kw)
    fish = list(cov.fish_id)
    long.pivot(index="feature_id", columns="fish_id", values="value").reindex(index=ann.feature_id, columns=fish).to_csv(paths["matrix"], sep="\t", lineterminator="\n", na_rep="NA")
    long.pivot(index="feature_id", columns="fish_id", values="state").reindex(index=ann.feature_id, columns=fish).to_csv(paths["state_matrix"], sep="\t", lineterminator="\n", na_rep="NA")
    ann.to_csv(paths["annotation"], **kw)
    cov.to_csv(paths["covariates"], **kw)
    write_fam(cov, paths["fam"])
    summ.to_csv(paths["group_summary"], **kw)
    fx.to_csv(paths["fixed_differences"], **kw)
    n_vcf, skipped = write_vcf(long, ann, paths["vcf"], fish, contig_lengths, version)
    skipped.to_csv(paths["vcf_not_exported"], **kw)
    paths.update(write_set_files(ann, outdir, prefix))
    with open(paths["manifest"], "w", encoding="utf-8", newline="\n") as fh:
        json.dump(dict(source_tool=SOURCE_TOOL, version=version, n_fish=len(fish), n_features=len(ann), n_rows=len(long),
                       n_rows_with_value=int(long.value.notna().sum()), n_rows_missing_with_reason=int(long.value.isna().sum()),
                       n_vcf_records=int(n_vcf), n_features_not_in_vcf=int(len(skipped)), states=long.state.value_counts().to_dict(),
                       value_type=VALUE_TYPE, value_states=list(VALUE_STATES), missing_states=list(MISSING_STATES),
                       coordinates="feature annotation: 0-based, half-open [start0, end); VCF POS = start0 + 1, INFO END = end",
                       fish_id="fish ID = SRA sample name (the `sample` of the engine)", files={k_: os.path.basename(v) for k_, v in paths.items()},
                       maturity={k_: MT.label("export:" + k_) for k_ in paths},
                       maturity_reason={k_: MT.reason("export:" + k_) for k_ in paths if MT.label("export:" + k_) != MT.TESTED}),
                  fh, indent=1)
    return paths
