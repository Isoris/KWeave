"""Exports for GWAS / QTL / breeding analyses (nkmer 0.4.3, branch fix/verify-2026-12-12; author requirement of 8 Dec 2026;
fix round of the verify pass of 12 Dec 2026, defects D1-D12, and fix round 2 after the re-verify, N1-N17).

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
# contract no-group words (WeaveSuite weavesuite/contract.py NO_GROUP_WORDS, copied: KWeave does not import WeaveSuite).
# A fish without a group gets NO_GROUP with the reason in group_reason; such fish are in no group row (N15).
NO_GROUP_WORDS = ("", "unassigned", "not in network", "none", "NA", "not assessed")
NO_GROUP = "unassigned"
NOT_IN_PEDIGREE = "not in pedigree table"          # 0.4.0 word: now a group_reason, never a group value
MEMBERSHIP_BASIS_LABEL = "panel label (not sequence-derived)"


def is_no_group(x):
    return x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() in NO_GROUP_WORDS or str(x) == NOT_IN_PEDIGREE


FISH_ID_BAD_CHARS = ";,="


def _bad_fish_char(x):
    """The first character of a fish id that is not allowed (white space anywhere, ';', ',', '=', non-printable or
    non-ASCII), or None (N19)."""
    for ch in x:
        if ch.isspace() or ch in FISH_ID_BAD_CHARS or not (33 <= ord(ch) <= 126):
            return ch
    return None


def check_fish_ids(ids, what="fish ids"):
    """Refuse empty fish ids and ids that are not printable ASCII without white space and without ';', ',', '=' (N15,
    N19): such an id would be rewritten in the VCF / .fam and could merge two fish. Ids are never rewritten."""
    s = pd.Series(list(ids), dtype=object).astype(str)
    if (s == "").any():
        raise ValueError(f"{what}: {(s == '').sum()} fish id(s) are empty; fix the input table")
    for x in pd.unique(s):
        ch = _bad_fish_char(x)
        if ch is not None:
            kind = ("white space" if ch.isspace() else f"the character {ch!r}" if ch in FISH_ID_BAD_CHARS
                    else f"the non-printable / non-ASCII character {ch!r} (U+{ord(ch):04X})")
            pos = "leading / trailing white space" if ch.isspace() and x != x.strip() else kind
            raise ValueError(f"{what}: fish id {x!r} has {pos}; fish ids must be printable ASCII without white space and without "
                             f"{' '.join(FISH_ID_BAD_CHARS)} (VCF / PLINK ids); fix the input table: ids are never stripped, rewritten or merged by the export")
    return ids


def check_written_fish_ids(ids, what):
    """Two fish ids that give one id in a written file (VCF sample column, .fam) are refused (N19)."""
    seen = {}
    for x in ids:
        c = clean_id(x)
        if c in seen and seen[c] != x:
            raise ValueError(f"{what}: fish ids {seen[c]!r} and {x!r} give one id {c!r}: refused (ids are never merged)")
        seen[c] = x
    return ids


def _fish_norm(x):
    """case-free id with zero padding of digit runs removed (CGA069 -> cga69): only to find near-identical ids."""
    return re.sub(r"\d+", lambda m: str(int(m.group())), str(x).lower())


def near_identical_fish(ids):
    """Groups of distinct fish ids that differ only by case or zero padding (CGA69 / CGA069 / cga69). Ids are unchanged."""
    u = pd.unique(pd.Series(list(ids), dtype=object).astype(str))
    g = {}
    for x in u:
        g.setdefault(_fish_norm(x), []).append(x)
    return [sorted(v) for v in g.values() if len(v) > 1]


def clean_id(x):
    """Identifier safe for a VCF ID / INFO value and a PLINK id: whitespace, ';', ',', '=' -> '_'. Two different native ids
    that give one cleaned id are refused where ids are built (check_ids)."""
    return re.sub(r"[\s;,=]+", "_", str(x))


# ---- copy key (CR-87-1 / D7): copy:<Hap>:<gene id>, the HOGweave copy key; the panel copy id goes to native_id.
# The panel copy id is <family>|<Hap>|<gene id>|<anchor>; the anchor (contig:position) is never read.
PANEL_COPY_ID = re.compile(r"^(?P<family>[^|]+)\|(?P<hap>[A-Za-z0-9]+)\|(?P<gene>[^|]+)\|[^|]+$")
# copy_key column (N10): '<Hap>:<gene id>' or, for an extra copy of one gene on one haplotype, '<Hap>:<gene id>:<contig>:<start0>'.
# Every copy: id parses under the contract (COPY_BODY '^[A-Za-z0-9]+:.+$').
COPY_KEY_RE = re.compile(r"^(?P<hap>[A-Za-z0-9]+):(?P<gene>[^:\s;,=|]+)(:(?P<contig>[^:\s;,=|]+):(?P<start0>\d+))?$")
UNKEYED_COPY_LEVEL = "locus"
COPY_KEY_NOTE = ("the <gene id> of a copy key is the panel's annotation id (LiftOn LOC id) on THIS assembly (assembly_version of the "
                 "provenance); it is not a key across genomes or annotations")


def _blank(x):
    x = "" if x is None else str(x).strip()
    return "" if x in ("nan", "NaN", "None") else x


def copy_key(native, haplotype="", gene_id="", key=""):
    """(key, note) of a copy feature, or (None, note) when no <Hap>:<gene id> can be given.
    A copy_key column wins (checked against the panel id / gene_id / haplotype); then gene_id + haplotype columns; then
    <Hap> and <gene id> of a panel copy id. A copy with none of these is not a contract copy: feature_id() exports it at
    level locus (never as a copy: id that does not parse)."""
    hap, gene, key = _blank(haplotype), _blank(gene_id), _blank(key)
    m = PANEL_COPY_ID.match(str(native))
    if key:
        k = COPY_KEY_RE.match(key)
        if not k:
            raise ValueError(f"copy {native!r}: copy_key {key!r} is not '<Hap>:<gene id>' or '<Hap>:<gene id>:<contig>:<start0>'")
        for src, h, g in (("panel copy id", m.group("hap") if m else "", m.group("gene") if m else ""), ("gene_id / haplotype columns", hap, gene)):
            if (h and h != k.group("hap")) or (g and g != k.group("gene")):
                raise ValueError(f"copy {native!r}: copy_key {key!r} disagrees with the {src} ({h}, {g})")
        return key, "copy key from the copy_key column" + ("; contig:start0 suffix for an extra copy of one gene on one haplotype" if k.group("contig") else "")
    if hap and gene:
        if m and (m.group("hap"), m.group("gene")) != (hap, gene):
            raise ValueError(f"copy {native!r}: gene_id / haplotype columns ({hap}, {gene}) disagree with the panel copy id")
        return f"{hap}:{gene}", "copy key from the gene_id / haplotype columns"
    if m:
        if hap and hap != m.group("hap"):
            raise ValueError(f"copy {native!r}: haplotype column {hap} disagrees with the panel copy id ({m.group('hap')})")
        return f"{m.group('hap')}:{m.group('gene')}", "copy key <Hap>:<gene id> of the panel copy id; its anchor is not read"
    return None, (f"copy of the engine without <Hap>:<gene id> (no panel copy id, no copy_key / gene_id + haplotype columns): exported at "
                  f"level {UNKEYED_COPY_LEVEL}, never as a copy: id")


def feature_id(level, native_id, haplotype="", gene_id="", key=""):
    """The shared feature id '<feature_level>:<key>'. key = the native id (a target_id, a group of a level, a word class),
    except copies: '<Hap>:<gene id>' (copy_key); a copy without one is 'locus:<native id>'."""
    if str(level) == "copy":
        k = copy_key(native_id, haplotype, gene_id, key)[0]
        return f"copy:{clean_id(k)}" if k else f"{UNKEYED_COPY_LEVEL}:{clean_id(native_id)}"
    return f"{clean_id(level)}:{clean_id(native_id)}"


def level_of(fid):
    return str(fid).split(":", 1)[0]


def check_copy_key_coordinates(ann: pd.DataFrame, contig_lengths: dict = None, what="feature annotation"):
    """N24: the ':<contig>:<start0>' suffix of a copy key must equal the contig and start0 of that copy in the annotation,
    and lie within contig_lengths when they are given. A suffix of a copy without coordinates cannot be checked and is
    refused too. Returns ann."""
    if ann is None or not len(ann) or "feature_id" not in ann:
        return ann
    for r in ann.itertuples(index=False):
        fid = str(r.feature_id)
        if not fid.startswith("copy:"):
            continue
        m = COPY_KEY_RE.match(fid[len("copy:"):])
        if not m or not m.group("contig"):
            continue
        k_contig, k_start = m.group("contig"), int(m.group("start0"))
        contig = _blank(getattr(r, "contig", ""))
        start0 = getattr(r, "start0", np.nan)
        if not contig or start0 is None or (isinstance(start0, float) and np.isnan(start0)):
            raise ValueError(f"{what}: copy key {fid} has the suffix {k_contig}:{k_start} but the copy has no contig / start0 in the "
                             "annotation to check it against; give the copy's coordinates or drop the suffix; the export stops")
        if (contig, int(start0)) != (k_contig, k_start):
            raise ValueError(f"{what}: copy key {fid} names {k_contig}:{k_start} but the copy lies at {contig}:{int(start0)} in the annotation; "
                             "the suffix must be the copy's own contig and start0; the export stops")
        if contig_lengths:
            if k_contig not in contig_lengths:
                raise ValueError(f"{what}: copy key {fid}: contig {k_contig} is not in the contig lengths of the reference; the export stops")
            if not 0 <= k_start < int(contig_lengths[k_contig]):
                raise ValueError(f"{what}: copy key {fid}: start0 {k_start} is outside {k_contig} (length {int(contig_lengths[k_contig])}); the export stops")
    return ann


def check_ids(table, what="long table"):
    """Refuse two different (level, native id) that give one feature_id (after cleaning or copy keying; D4)."""
    t = table[["feature_id", "native_id"]].astype(str).drop_duplicates()
    bad = t[t.duplicated("feature_id", keep=False)]
    if len(bad):
        f = bad.feature_id.iloc[0]
        extra = (" (two copies of one gene on one haplotype: give a copy_key column '<Hap>:<gene id>:<contig>:<start0>' for the extra copies; "
                 "renaming the panel id does not change the key)" if f.startswith("copy:") else "")
        raise ValueError(f"{what}: {bad.feature_id.nunique()} feature id(s) collide; {f} is given by "
                         + " and ".join(repr(x) for x in bad[bad.feature_id == f].native_id) + ": rename one native id" + extra)
    return table


def _copy_map(annotation):
    """{native copy id: (haplotype, gene_id, copy_key)} from an annotation / target table with gene_id + haplotype or
    copy_key columns."""
    if annotation is None or not len(annotation) or not ({"gene_id", "copy_key"} & set(annotation.columns)):
        return {}
    a = annotation
    lv = a["feature_level"] if "feature_level" in a else pd.Series("copy", index=a.index)
    nat = a["native_id"] if "native_id" in a else a.get("target_id")
    if nat is None:
        return {}
    col = lambda c: a[c].fillna("").astype(str) if c in a else pd.Series("", index=a.index)
    return {n: (h, g, k) for n, l, h, g, k in zip(nat.astype(str), lv.astype(str), col("haplotype"), col("gene_id"), col("copy_key"))
            if l == "copy" and (_blank(g) or _blank(k))}


def _fids(levels, natives, copy_map=None):
    cm = copy_map or {}
    return [feature_id(l, n, *cm.get(n, ("", "", ""))) if l == "copy" else feature_id(l, n) for l, n in zip(levels, natives)]


LOW_REL_TOOL_STATE = "LOW_RELATIVE_TO_COHORT"


PASS_UNBOUND = "PASS_UNBOUND"


def _quality(long, gate_unbound=False):
    """quality: MISSING for a missing row; else PASS, or the ';'-joined FLAGGED (QC flags, or tool state
    LOW_RELATIVE_TO_COHORT: a measured value, flagged; N13), GATE_FAIL, GATE_FAIL_MEMBER (a member of the feature failed
    its gate), GATE_NOT_RUN, and PASS_UNBOUND (a PASS of a gate table that is not bound to this run: no assembly_version /
    panel / run column; N22) in place of PASS."""
    q = []
    for st, ts, fl, g in zip(long["state"], long["tool_state"].astype(str), long["flags"].fillna("").astype(str), long["call_gate"]):
        if st != VALUE:
            q.append("MISSING")
            continue
        parts = ((["FLAGGED"] if fl or ts == LOW_REL_TOOL_STATE else [])
                 + (["GATE_FAIL"] if g == "FAIL" else ["GATE_FAIL_MEMBER"] if g == "FAIL_MEMBER" else ["GATE_NOT_RUN"] if g == "NOT_RUN" else [])
                 + ([PASS_UNBOUND] if gate_unbound and g in ("PASS", "PASS_ALLOWED_NOT_TESTED") else []))
        q.append(";".join(parts) or "PASS")
    long["quality"] = q
    return long


def ft_value(quality, tool_state, state, flags=""):
    """VCF FT of one cell: PASS; the contract missing state; or the ';'-joined filter words of a flagged value
    (LOW_REL_COHORT for a LOW_RELATIVE_TO_COHORT value). Every word is declared in a ##FILTER line (FT_WORDS)."""
    if state != VALUE:
        return state
    if quality == "PASS":
        return "PASS"
    words = [w for w in str(quality).split(";") if w]
    if tool_state == LOW_REL_TOOL_STATE:
        words = ["LOW_REL_COHORT"] + [w for w in words if not (w == "FLAGGED" and not _blank(flags))]
    return ";".join(dict.fromkeys(words))


FT_WORDS = {"PASS": "value without a flag and with a PASS gate",
            "FLAGGED": "value with QC flags of the engine (flags column of the long table)",
            "LOW_REL_COHORT": "measured value in tool state LOW_RELATIVE_TO_COHORT (low relative to the cohort median; a value, flagged)",
            "GATE_FAIL": "value whose control gate FAILED (kept under gate rule flag)",
            "GATE_FAIL_MEMBER": "value of a feature with a member whose control gate FAILED (kept under gate rule flag)",
            "GATE_NOT_RUN": "value without a control gate run",
            PASS_UNBOUND: "value whose control gate PASSED in a gate table not bound to this run (no assembly_version / panel / run column)",
            "NOT_FOUND": "contract state NOT_FOUND (no value)", "LOW_SIGNAL": "contract state LOW_SIGNAL (no value)",
            "NOT_TESTABLE": "contract state NOT_TESTABLE (no value)", "NOT_ASSESSED": "contract state NOT_ASSESSED (no value)",
            "NOT_CALLED": "contract state NOT_CALLED (no value)"}


def _series(df, col, default):
    return df[col] if col in df else pd.Series(default, index=df.index)


# ------------------------------------------------------------------------------------------------ long table
def long_from_states(states: pd.DataFrame, level="word_set", estimator=None, state_col="result_state", copy_map=None):
    """Rows of result_state.assign_states / report.result_report -> the long table. A 'level' column (catalogue path)
    gives the feature level and 'group' the native id; else every target is a `level` feature (default word_set).
    The result state goes to tool_state; the contract state (STATE_MAP) to state. An unknown state word stops."""
    s = states.reset_index(drop=True)
    check_fish_ids(s["sample"], "state rows")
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
    fids = _fids(lv, nat, copy_map)
    d = pd.DataFrame(dict(
        fish_id=s["sample"].astype(str), feature_id=fids, feature_level=[level_of(f) for f in fids], native_id=nat,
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


def _coverage_column(e, col):
    """A coverage column as floats (N23). A cell that is NA (a missing value: NaN / None, as the engine writes it) stays
    NA (= not given). A cell that holds text - an empty string, white space, or a non-number such as 'abc' - is refused,
    naming the column and the row: an empty string is not NA, and text is not a count."""
    if col not in e:
        return pd.Series(np.nan, index=e.index, dtype=float)
    out = []
    for i, v in enumerate(e[col]):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out.append(np.nan)
            continue
        if isinstance(v, str):
            s = v.strip()
            try:
                if not s:
                    raise ValueError
                out.append(float(s))
            except ValueError:
                raise ValueError(f"estimate rows: column {col} row {i} ({e['sample'].iloc[i]} x {e['level'].iloc[i]}:{e['group'].iloc[i]}) holds "
                                 + ("an empty string" if not s else f"{v!r}, not a number")
                                 + ": give the count, or NA when it is not known; the export stops") from None
            continue
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            raise ValueError(f"estimate rows: column {col} row {i} holds {v!r}, not a number; the export stops") from None
    return pd.Series(out, index=e.index, dtype=float)


def long_from_estimates(estimates: pd.DataFrame, copy_map=None):
    """sample_copy_estimates rows of dosage.estimate_dosage (sample, level, group, estimator, estimate, status, qc_flags,
    n_copies_covered, n_members_reference, note) -> the long table. The status goes to tool_state and through
    ESTIMATE_STATUS_MAP to the contract state (an unknown status stops the export; D9). A group value that covers fewer
    copies than the group has (copy_sum over some copies, ESTIMATED_SUBSET_OF_COPIES), or a copy_sum row without the
    coverage columns, is NOT_TESTABLE with the covered share as the reason (D3). Rows of the control hold-out and of
    shared words (level 'control' / 'shared') are left out."""
    e = estimates[~estimates.level.isin(["control", "shared"])].reset_index(drop=True)
    check_fish_ids(e["sample"], "estimate rows")
    ts = e.status.fillna("").astype(str)
    unknown = sorted(set(ts) - set(ESTIMATE_STATUS_MAP))
    if unknown:
        raise ValueError(f"estimate status(es) {unknown} are not in the state map (nkmer/export.py ESTIMATE_STATUS_MAP): the export stops")
    cs = ts.map(ESTIMATE_STATUS_MAP).copy()
    reason = ts.copy()
    estv = e.estimate.astype(float)
    ncov = _coverage_column(e, "n_copies_covered")
    nref = _coverage_column(e, "n_members_reference")
    estimator = e.estimator.astype(str).str.strip()                          # 'copy_sum ' is copy_sum (N3)
    where = lambda m: f"first: row {int(np.flatnonzero(m)[0])}, {e['sample'][m].iloc[0]} x {e['level'][m].iloc[0]}:{e['group'][m].iloc[0]}"
    neg = (np.isfinite(ncov) & (ncov < 0)) | (np.isfinite(nref) & (nref < 0))
    if neg.any():
        raise ValueError(f"estimate rows: {int(neg.sum())} row(s) have a negative n_copies_covered / n_members_reference ({where(neg)}): the export stops")
    zero = np.isfinite(nref) & (nref == 0)
    if zero.any():
        # N23: a group with 0 reference copies has no share to cover: the value of such a row means nothing, for every estimator
        raise ValueError(f"estimate rows: {int(zero.sum())} row(s) have n_members_reference 0 ({where(zero)}, estimator {estimator[zero].iloc[0]}): "
                         "a group without reference copies cannot carry a group value; the coverage columns are wrong; the export stops")
    over = np.isfinite(ncov) & np.isfinite(nref) & (ncov > nref)
    if over.any():
        r = e[over].iloc[0]
        raise ValueError(f"estimate rows: {int(over.sum())} row(s) cover more copies than the group has (first: {r['sample']} x {r['level']}:{r['group']}, "
                         f"{int(ncov[over].iloc[0])} of {int(nref[over].iloc[0])}): the coverage columns are wrong; the export stops")
    for i in range(len(e)):
        partial_kind = None
        both = np.isfinite(ncov[i]) and np.isfinite(nref[i]) and nref[i] > 0
        if ts[i] == "ESTIMATED_SUBSET_OF_COPIES":
            partial_kind = "sequence subset"
        elif both and ncov[i] < nref[i] and cs[i] in (VALUE, "NOT_FOUND"):
            # any estimator: a value or a not-found over some copies of the group is not the group's (N3)
            partial_kind = "partial copy sum" if estimator[i] == "copy_sum" else f"{estimator[i]} over some copies"
        elif estimator[i] == "copy_sum" and cs[i] == VALUE and not both:
            miss = [c for c, v in (("n_copies_covered", ncov[i]), ("n_members_reference", nref[i])) if not np.isfinite(v)]
            cs[i], reason[i] = "NOT_TESTABLE", (f"copy_sum row with {' and '.join(miss)} not given (NA): the share of the group "
                                                f"it covers is unknown, so it is not the value of the group (tool status {ts[i]})")
            continue
        if partial_kind:
            cs[i] = "NOT_TESTABLE"
            share = (f"{int(ncov[i])} of {int(nref[i])} copies covered (share {ncov[i] / nref[i]:.2f})"
                     if np.isfinite(ncov[i]) and np.isfinite(nref[i]) and nref[i] > 0 else "share of copies covered not given")
            reason[i] = f"{partial_kind}: {share}; the row is about those copies, not the whole group (tool status {ts[i]})"
    has = (cs == VALUE) & np.isfinite(estv)
    cs[(cs == VALUE) & ~np.isfinite(estv)] = "NOT_TESTABLE"
    reason[(cs == "NOT_TESTABLE") & (ts.map(ESTIMATE_STATUS_MAP) == VALUE) & ~np.isfinite(estv)] = "value status without a finite estimate"
    flags = e.qc_flags.fillna("").astype(str) if "qc_flags" in e else pd.Series("", index=e.index)
    fids = _fids(e.level.astype(str), e.group.astype(str), copy_map)
    d = pd.DataFrame(dict(
        fish_id=e["sample"].astype(str), feature_id=fids, feature_level=[level_of(f) for f in fids],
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
    cells = long[["fish_id", "feature_id", "feature_level", "native_id"]].drop_duplicates(["fish_id", "feature_id"])
    fill_reason = None
    if selection:
        unknown = set(selection) - set(SELECTION_KEYS)
        if unknown:
            raise ValueError(f"selection keys {sorted(unknown)}: use {SELECTION_KEYS}")
        used, not_used = {}, []
        for k, v in selection.items():
            col = L[k].fillna("").astype(str)
            if (col == "").all():                     # e.g. estimate rows without a policy column: the key does not apply to them
                not_used.append(k)
                continue
            L = L[col == str(v)]
            used[k] = v
        if not len(L):
            raise ValueError(f"{what}: the selection {selection} matches no row")
        rule = ("selection named by the caller: " + (", ".join(f"{k}={v}" for k, v in used.items()) or "none of its keys applies")
                + (f" (key(s) {not_used} not applied: the {what} have no value in that column)" if not_used else ""))
        fill_reason = "no row for the selected combination (" + ", ".join(f"{k}={v}" for k, v in used.items()) + ")"
    elif "export_default" in L and (L.export_default != "").any():
        y = L.export_default == "yes"
        n_yes = y.groupby([L.fish_id, L.feature_id]).sum()
        wrong = n_yes[n_yes > 1]
        if len(wrong):
            (f, fid), n = next(iter(wrong.items()))
            raise ValueError(f"{what}: export_default = yes must mark exactly one combination per fish x feature; "
                             f"{len(wrong)} cell(s) have more than one (first: {f} x {fid} has {int(n)})")
        L = L[y]
        rule = "the combination marked export_default = yes in the input; a cell without a 'yes' row is NOT_ASSESSED"
        fill_reason = "no row marked export_default = yes"
    n_filled = 0
    if fill_reason is not None:
        # N2: a selection never drops a cell silently: a fish x feature of the input without a row of the chosen
        # combination gets a NOT_ASSESSED row with the reason (counted in the manifest and the header)
        kept = set(zip(L.fish_id, L.feature_id))
        miss = cells[[(f, x) not in kept for f, x in zip(cells.fish_id, cells.feature_id)]]
        n_filled = len(miss)
        if n_filled:
            fill = pd.DataFrame({c: [np.nan] * n_filled if c in ("value", "upper_bound_95", "estimate_before_state", "n_copies_covered",
                                                                 "n_copies_reference", "control_depth") else [""] * n_filled for c in LONG_COLUMNS})
            for c in ("fish_id", "feature_id", "feature_level", "native_id"):
                fill[c] = miss[c].to_numpy()
            fill["value_type"], fill["unit"], fill["state"], fill["missing_reason"] = VALUE_TYPE, "", "NOT_ASSESSED", fill_reason
            fill["tool_state"], fill["quality"], fill["call_gate"], fill["source_tool"] = "NO_ROW_FOR_SELECTED_COMBINATION", "MISSING", "NOT_RUN", SOURCE_TOOL
            for k in SELECTION_KEYS:
                fill[k] = str((selection or {}).get(k, ""))
            fill["estimator"] = fill["estimator"].replace("", "none")
            L = pd.concat([L, fill], ignore_index=True)
    L.attrs["n_cells_not_assessed_by_selection"] = n_filled
    L.attrs["fill_reason"] = fill_reason or ""
    dup = L[L.duplicated(["fish_id", "feature_id"], keep=False)]
    if len(dup):
        f, fid = dup.fish_id.iloc[0], dup.feature_id.iloc[0]
        combos = dup[(dup.fish_id == f) & (dup.feature_id == fid)]
        raise ValueError(f"{what}: {dup[['fish_id', 'feature_id']].drop_duplicates().shape[0]} fish x feature cell(s) have more than one row "
                         f"(first: {f} x {fid}: " + "; ".join(f"policy={r.policy!r} estimator={r.estimator!r} control_set={r.control_set!r}"
                                                             for r in combos.itertuples()) +
                         "). Name the combination (selection=dict(policy=..., estimator=..., control_set=...); CLI --policy / --estimator / "
                         "--control-set) or mark one combination per cell export_default = yes; input order never decides")
    out = L.drop(columns=["export_default"], errors="ignore").reset_index(drop=True)
    out.attrs.update(n_cells_not_assessed_by_selection=n_filled, fill_reason=fill_reason or "")
    return out, rule


def _combination_in_estimator(long):
    """estimator = '<estimator>|policy=<p>|control_set=<c>' (the parts that are given): the chosen combination travels
    with every value."""
    long = long.copy()
    long["estimator"] = [e + (f"|policy={p}" if p else "") + (f"|control_set={c}" if c else "")
                         for e, p, c in zip(long.estimator.astype(str), long.policy.astype(str), long.control_set.astype(str))]
    return long


# ------------------------------------------------------------------------------------------------ control gate (D5)
GATE_VALUES = ("PASS", "PASS_ALLOWED_NOT_TESTED", "FAIL", "FAIL_MEMBER", "NOT_RUN")
GATE_RANK = {"FAIL": 0, "PASS_ALLOWED_NOT_TESTED": 1, "PASS": 2}           # lowest wins when two gate rows hold for one cell (N5)
GATE_RULES = {"withhold_failed": "a value whose call gate FAILED, or of a feature with a member whose gate FAILED (FAIL_MEMBER), is withheld "
                                 "(state NOT_TESTABLE, reason = the failed controls, number kept in estimate_before_state); a value without a "
                                 "gate run is kept with quality GATE_NOT_RUN",
              "flag": "every value is kept; quality GATE_FAIL / GATE_FAIL_MEMBER / GATE_NOT_RUN marks a value whose gate (or a member's gate) "
                      "failed or was not run; group_summary / fixed_differences use only values of a PASS gate or no gate run",
              "withhold_not_pass": "only values of a PASS gate are kept; FAIL, FAIL_MEMBER and NOT_RUN are withheld (state NOT_TESTABLE)"}
GATE_WITHHOLD = {"withhold_failed": ("FAIL", "FAIL_MEMBER"), "flag": (), "withhold_not_pass": ("FAIL", "FAIL_MEMBER", "NOT_RUN")}
DEFAULT_GATE_RULE = "withhold_failed"
# vocabularies of nkmer/gate.py gate_table (N4): an unknown word, or a row whose two columns disagree, stops the export
GATE_STATE_VOCAB = ("PASS", "PASS_REPORTED", "ALLOWED_NOT_TESTED", "FAIL_MISSING", "FAIL_NOT_TESTED", "FAIL_RULE")
CALL_GATE_VOCAB = ("PASS", "FAIL")
_GATE_STATE_FAIL = ("FAIL_MISSING", "FAIL_NOT_TESTED", "FAIL_RULE")
# columns that tie a gate table to a run (N5): compared with the export's own values when the gate table carries them
GATE_BIND_COLUMNS = ("assembly_version", "panel_reference_sha256", "panel_version", "panel_md5", "run_id", "count_store_md5")
GATE_NOT_BOUND = "NOT_BOUND"                       # gate.py: a ledger without a reference binding (its call_gate is FAIL)
GATE_PRECEDENCE_FISH = "fish_specific_over_all"    # declared in a `precedence` column of a fish-specific gate row


def read_gate(gate):
    if gate is None:
        return None
    return gate.copy() if isinstance(gate, pd.DataFrame) else pd.read_csv(gate, sep="\t", comment="#", dtype=str, keep_default_na=False)


def gate_per_target(gate, binding=None):
    """Gate rows (gate.gate_table output concatenated over calls: sample, target, control_id, gate_state, call_gate,
    allowed_not_tested_reason, assembly_version; or a short table sample, target, call_gate) -> one row per (sample,
    target): call_gate in PASS / PASS_ALLOWED_NOT_TESTED / FAIL and gate_note. sample '' = every fish.
    Checks (N4, N5): call_gate in CALL_GATE_VOCAB and gate_state in GATE_STATE_VOCAB; a row with a FAIL_* gate_state and
    call_gate PASS, or one (sample, target) with PASS and FAIL rows, is refused; every GATE_BIND_COLUMNS column the gate
    table carries is compared with binding[column] (the export's value): a different or missing value is refused
    (NOT_BOUND rows are FAIL rows of gate.py and are not compared). Returns (table, binding report)."""
    g = read_gate(gate)
    if g is None:
        return None, {}
    if "target" not in g or "call_gate" not in g:
        raise ValueError("gate table needs the columns target and call_gate (gate.gate_table output)")
    g["sample"] = g["sample"].fillna("").astype(str) if "sample" in g else ""
    g["call_gate"] = g["call_gate"].fillna("").astype(str)
    bad = sorted(set(g.call_gate) - set(CALL_GATE_VOCAB))
    if bad:
        raise ValueError(f"gate table: call_gate values {bad} are not in {CALL_GATE_VOCAB} (exact words): the export stops")
    if "gate_state" in g:
        g["gate_state"] = g["gate_state"].fillna("").astype(str)
        bad = sorted(set(g.gate_state) - set(GATE_STATE_VOCAB))
        if bad:
            raise ValueError(f"gate table: gate_state values {bad} are not in the gate.py vocabulary {GATE_STATE_VOCAB}: the export stops")
        dis = g[g.gate_state.isin(_GATE_STATE_FAIL) & (g.call_gate == "PASS")]
        if len(dis):
            r = dis.iloc[0]
            raise ValueError(f"gate table: {len(dis)} row(s) have a failed gate_state and call_gate PASS (first: sample {r['sample']!r} target "
                             f"{r['target']!r} {r.get('control_id', '')} {r['gate_state']}): the two columns disagree; the export stops")
    mixed = g.groupby(["sample", "target"]).call_gate.nunique()
    if (mixed > 1).any():
        s, t = mixed[mixed > 1].index[0]
        raise ValueError(f"gate table: sample {s!r} target {t!r} has PASS and FAIL call_gate rows (one call has one call_gate): the export stops")
    # ---- binding to the run (N5)
    binding = {k: _blank(v) for k, v in (binding or {}).items()}
    report = {}
    for c in GATE_BIND_COLUMNS:
        if c not in g:
            report[c] = "not in the gate table: not compared"
            continue
        vals = sorted(set(g[c].fillna("").astype(str)) - {GATE_NOT_BOUND})
        mine = binding.get(c, "")
        if vals and not mine:
            raise ValueError(f"gate table carries {c} {vals} but the export has none: give it (e.g. --assembly-version / the panel's values) "
                             "so the gate is compared with the run; the export stops")
        wrong = [v for v in vals if v != mine]
        if wrong:
            raise ValueError(f"gate table is bound to {c} {wrong}, the export to {mine!r}: the gate is of another run; the export stops")
        report[c] = f"equal ({mine})" if vals else "only NOT_BOUND rows (their call_gate is FAIL)"
    rows = []
    for (s, t), d in g.groupby(["sample", "target"], sort=False):
        fail = (d.call_gate == "FAIL").any()
        gs = d["gate_state"] if "gate_state" in d else pd.Series("", index=d.index)
        cid = d["control_id"].astype(str) if "control_id" in d else pd.Series("", index=d.index)
        why = d["allowed_not_tested_reason"].astype(str) if "allowed_not_tested_reason" in d else pd.Series("", index=d.index)
        failed = [f"{c} {x}" for c, x in zip(cid, gs) if x in _GATE_STATE_FAIL]
        allowed = [f"{c} ALLOWED_NOT_TESTED ({w})" for c, x, w in zip(cid, gs, why) if x == "ALLOWED_NOT_TESTED"]
        not_bound = "assembly_version" in d and (d["assembly_version"].astype(str) == GATE_NOT_BOUND).any()
        state = "FAIL" if fail else ("PASS_ALLOWED_NOT_TESTED" if allowed else "PASS")
        note = "; ".join((["failed: " + ", ".join(failed)] if failed else
                          (["failed: reference not bound (REFERENCE_NOT_BOUND)" if not_bound else "failed: reference binding or another ledger failure"]
                           if fail else []))
                         + (["allow-listed: " + "; ".join(allowed)] if allowed else []))
        prec = "; ".join(sorted(set(d["precedence"].fillna("").astype(str)) - {""})) if "precedence" in d else ""
        if prec and prec != GATE_PRECEDENCE_FISH:
            raise ValueError(f"gate table: precedence {prec!r} (sample {s!r}, target {t!r}): only {GATE_PRECEDENCE_FISH!r} is defined")
        if prec and not s:
            raise ValueError(f"gate table: precedence {prec!r} on an all-fish row (target {t!r}); it belongs on a fish-specific row")
        rows.append(dict(sample=s, target=t, call_gate=state, gate_note=note, allowed="; ".join(allowed), precedence=prec))
    return pd.DataFrame(rows), report


def ancestors(long: pd.DataFrame, annotation: pd.DataFrame = None):
    """{feature_id: [parent, grandparent, ...]} from parent_feature_id of the annotation and, for a panel copy id
    <family>|<Hap>|<gene>|<anchor> without an annotation parent, family:<family>. Used to carry a member's gate FAIL to
    the features whose value includes it (N6)."""
    par = {}
    if annotation is not None and len(annotation) and "parent_feature_id" in annotation:
        a = annotation
        if "feature_id" not in a:
            a = a.assign(feature_id=_fids(a.feature_level.astype(str), a.native_id.astype(str), _copy_map(a)))
        for f, p in zip(a.feature_id.astype(str), a.parent_feature_id.fillna("").astype(str)):
            if p and p != f:
                par.setdefault(f, p)
    for f, n in zip(long.feature_id, long.native_id):
        m = PANEL_COPY_ID.match(str(n))
        if f not in par and m and level_of(f) in ("copy", UNKEYED_COPY_LEVEL):
            par[f] = feature_id("family", m.group("family"))
    out = {}
    for f in pd.unique(long.feature_id):
        chain, x = [], f
        while x in par and par[x] not in chain and len(chain) < 50:
            x = par[x]
            chain.append(x)
        out[f] = chain
    return out


GATE_UNBOUND_WHY = "no assembly_version / panel / run columns"


def gate_is_bound(bind_report):
    """True when at least one binding column of the gate table was compared and equal to the run (N22)."""
    return any(str(v).startswith("equal") for v in (bind_report or {}).values())


def apply_gate(long: pd.DataFrame, gate=None, rule=DEFAULT_GATE_RULE, binding=None, annotation=None, require_bound=False):
    """Set call_gate per row from the gate (matched on fish x native id or feature id; a gate row with sample '' holds for
    every fish; when a fish row and an all-fish row hold for one cell the LOWEST wins unless the fish row declares
    precedence fish_specific_over_all), carry a member's FAIL to every parent feature of that fish (call_gate
    FAIL_MEMBER, N6) and apply the rule (GATE_RULES). Returns (long, summary dict)."""
    if rule not in GATE_RULES:
        raise ValueError(f"gate rule {rule!r}: one of {sorted(GATE_RULES)}")
    L = long.copy()
    gp, bind_report = gate_per_target(gate, binding)
    unbound = gp is not None and not gate_is_bound(bind_report)
    if unbound and require_bound:
        raise ValueError(f"gate table is UNBOUND {{{GATE_UNBOUND_WHY}}}: none of {GATE_BIND_COLUMNS} ties it to this run; "
                         "give a gate table with assembly_version (gate.gate_table writes it), or switch the check off "
                         "(--no-require-bound-gate / require_bound_gate=False: values then carry quality PASS_UNBOUND); the export stops")
    cg, note = ["NOT_RUN"] * len(L), [""] * len(L)
    allowed, lowest_used, matched_targets = {}, 0, set()
    if gp is not None:
        idx = {(r.sample, r.target): r for r in gp.itertuples()}
        for i, (f, n, fid) in enumerate(zip(L.fish_id, L.native_id, L.feature_id)):
            rf = idx.get((f, n)) or idx.get((f, fid))
            ra = idx.get(("", n)) or idx.get(("", fid))
            if rf is not None and ra is not None and rf.precedence != GATE_PRECEDENCE_FISH:
                r = rf if GATE_RANK[rf.call_gate] <= GATE_RANK[ra.call_gate] else ra
                if rf.call_gate != ra.call_gate:
                    lowest_used += 1
                nt = r.gate_note + f" (fish row {rf.call_gate}, all-fish row {ra.call_gate}: the lowest holds)"
            else:
                r = rf if rf is not None else ra
                nt = r.gate_note if r is not None else ""
            if r is not None:
                cg[i], note[i] = r.call_gate, nt
                matched_targets.add((r.sample, r.target))
                if r.allowed:
                    allowed.setdefault(r.allowed, set()).add(n)
    L["call_gate"] = cg
    # ---- a member FAIL reaches its parents (N6)
    anc = ancestors(L, annotation)
    n_member = 0
    if (L.call_gate == "FAIL").any():
        for f, d in L.groupby("fish_id", sort=False):
            members = {}
            for fid, g in zip(d.feature_id, d.call_gate):
                for p in anc.get(fid, []):
                    members.setdefault(p, []).append((fid, g))
            for i, fid, g in zip(d.index, d.feature_id, d.call_gate):
                mem = members.get(fid, [])
                failed = [m for m, x in mem if x == "FAIL"]
                if failed and g != "FAIL":
                    L.at[i, "call_gate"] = "FAIL_MEMBER"
                    note[L.index.get_loc(i)] = (f"member gate FAIL: {len(failed)} of {len(mem)} members ({', '.join(failed[:5])}"
                                                + (" ..." if len(failed) > 5 else "") + ")")
                    n_member += 1
    withhold = GATE_WITHHOLD[rule]
    w = (L.state == VALUE) & L.call_gate.isin(withhold)
    L.loc[w, "value"] = np.nan
    L.loc[w, "state"] = "NOT_TESTABLE"
    L.loc[w, "missing_reason"] = [(t if g == "FAIL_MEMBER" else f"call gate {g}" + (f": {t}" if t else "")) + f" (rule {rule}; tool state {s})"
                                  for g, t, s in zip(L.call_gate[w], np.asarray(note, dtype=object)[w.to_numpy()], L.tool_state[w])]
    L = _quality(L, gate_unbound=unbound)
    summ = dict(rule=rule, rule_text=GATE_RULES[rule], gate_given=gp is not None, gate_bound=(not unbound) if gp is not None else None,
                rows_per_call_gate={k: int(v) for k, v in L.call_gate.value_counts().items()}, values_withheld=int(w.sum()),
                rows_fail_member=n_member, cells_where_lowest_of_two_gate_rows_held=lowest_used,
                allowed_not_tested={k: sorted(v) for k, v in allowed.items()}, binding=bind_report)
    if gp is not None:
        fish = set(L.fish_id)
        gate_fish = sorted(set(gp["sample"]) - {""})
        summ["gate_fish_not_in_export"] = sorted(set(gate_fish) - fish)
        gated = set(L.fish_id[L.call_gate != "NOT_RUN"])
        summ["export_fish_without_gate_row"] = sorted(fish - gated)
        summ["gate_rows_matching_no_feature"] = sorted(f"{s or '(all fish)'} x {t}" for s, t in zip(gp["sample"], gp["target"])
                                                       if (s, t) not in matched_targets)
        for k in ("gate_fish_not_in_export", "export_fish_without_gate_row", "gate_rows_matching_no_feature"):
            summ["n_" + k] = len(summ[k])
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
             "note", "haplotype", "context_of", "no_copy_matching", "gene_id", "copy_key"}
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
        hap, gene, ck = d.get("haplotype", "") or "", d.get("gene_id", "") or "", d.get("copy_key", "") or ""
        fid = feature_id(finest, nat, hap, gene, ck)
        row = dict(feature_id=fid, feature_level=level_of(fid), native_id=nat,
                   contig=d["contig"] if has else "", start0=int(d["start0"]) if has else np.nan, end=int(d["end"]) if has else np.nan,
                   strand=d.get("strand", ""), haplotype=hap, n_contigs=1 if has else 0, parent_feature_id=par)
        if gene:
            row["gene_id"] = gene
        if ck:
            row["copy_key"] = ck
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
    check_copy_key_coordinates(a, what="feature annotation")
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


def crosswalk(long: pd.DataFrame, ann: pd.DataFrame = None, copy_map=None):
    """feature_id -> KWeave native id (contract crosswalk columns: feature_id, tool, native_id, native_table, note).
    The note of a copy says where its key came from (copy_map: the gene_id / haplotype / copy_key columns; N9) and that
    the gene id is the panel's annotation id of this assembly (N11)."""
    t = long[["feature_id", "feature_level", "native_id"]].drop_duplicates()
    if ann is not None and len(ann):
        t = pd.concat([t, ann[["feature_id", "feature_level", "native_id"]]], ignore_index=True).drop_duplicates()
    cm = copy_map or {}
    note = []
    for f, n in zip(t.feature_id, t.native_id):
        if level_of(f) == "copy":
            note.append(copy_key(n, *cm.get(str(n), ("", "", "")))[1] + "; " + COPY_KEY_NOTE)
        elif level_of(f) == UNKEYED_COPY_LEVEL:
            note.append("native id of the engine (a locus target, or a copy without <Hap>:<gene id>, which is exported at level locus)")
        else:
            note.append("native id of the engine (target, group of a level, or word class)")
    return pd.DataFrame(dict(feature_id=t.feature_id, tool=SOURCE_TOOL, native_id=t.native_id, native_table="dosage_long.tsv / feature_annotation.tsv",
                             note=note)).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ fish side
def covariates(long: pd.DataFrame, pedigree=None, states: pd.DataFrame = None):
    """Per fish: family, cc, population (read by name from the BroodLink covariates / pedigree table), group_reason, the
    0.4.0 alias columns broodstock_family / network_component (copies, kept for one version), control_depth, n_controls,
    sample checks of the caller, and the number of features per tool state / with a value. One row per fish of the long
    table. A fish or a column that is not in the pedigree table gets the contract no-group word 'unassigned' (N15) and
    the reason in group_reason (e.g. 'family: not in pedigree table'); such fish are in no group row."""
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
    in_ped = pd.Series(False, index=c.index)
    if ped is not None:
        extra = [x for x in ("father_id", "mother_id", "sex") if x in ped]
        c = c.merge(ped[["sample"] + cols + extra].rename(columns={"sample": "fish_id"}), on="fish_id", how="left")
        in_ped = c.fish_id.isin(set(ped["sample"]))
    why = [[] for _ in range(len(c))]
    for x in cols:
        v = c[x] if x in c else pd.Series(np.nan, index=c.index)
        out = []
        for i, (val, ip) in enumerate(zip(v, in_ped)):
            if not is_no_group(val):
                out.append(str(val))
                continue
            why[i].append(f"{x}: " + ("no pedigree table given" if ped is None else NOT_IN_PEDIGREE if not ip
                                      else "empty in the pedigree table" if is_no_group(val) and (pd.isna(val) or str(val).strip() == "")
                                      else f"no-group word {str(val)!r} in the pedigree table"))
            out.append(NO_GROUP)
        c[x] = out
    c["group_reason"] = ["; ".join(w) for w in why]
    for old, new in FISH_ALIASES.items():
        c[old] = c[new]
    front = ["fish_id"] + cols + ["group_reason"] + list(FISH_ALIASES)
    c = c[front + [x for x in c.columns if x not in front]]
    c.attrs["fish_not_in_pedigree"] = sorted(c.fish_id[~in_ped]) if ped is not None else []
    return c


def write_fam(cov: pd.DataFrame, path):
    """PLINK .fam: family id (sib family; the fish id when not in the pedigree table), fish id, father, mother
    (0 unless the pedigree table has father_id / mother_id), sex (0 unless given), phenotype -9."""
    check_written_fish_ids(cov.fish_id, "samples.fam")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in cov.itertuples():
            fam = r.fish_id if is_no_group(r.family) else r.family
            g = lambda n: (str(getattr(r, n)) if hasattr(r, n) and pd.notna(getattr(r, n)) and str(getattr(r, n)) else "0")
            fh.write(" ".join([clean_id(fam), clean_id(r.fish_id), g("father_id"), g("mother_id"), g("sex"), "-9"]) + "\n")
    return path


# ------------------------------------------------------------------------------------------------ groups
def gate_excluded(call_gate, rule=DEFAULT_GATE_RULE):
    """Rows the group files do not use under a gate rule (N7): a FAIL or FAIL_MEMBER gate under every rule, and NOT_RUN
    under withhold_not_pass."""
    return pd.Series(call_gate).isin(set(GATE_WITHHOLD[rule]) | {"FAIL", "FAIL_MEMBER"}).to_numpy()


def group_summary(long: pd.DataFrame, cov: pd.DataFrame, by=FISH_COLUMNS, gate_rule=DEFAULT_GATE_RULE):
    """Per feature x group, for every grouping of `by` and for all fish (group_type 'all'): n fish, n used / n withheld
    by the gate rule (N7: rows of a FAIL / FAIL_MEMBER gate, and NOT_RUN under withhold_not_pass, are not used), n with a
    value, n per tool state, share in the found class (contract VALUE) and in the not-found class (contract NOT_FOUND)
    among the tested fish, dosage n / mean / median / min / max / sd over the used fish with a value. Fish without a
    group (contract no-group words) are in group 'all fish' only. Descriptive."""
    by = [FISH_ALIASES.get(b, b) for b in by]
    cov = cov.copy()
    for old, new in FISH_ALIASES.items():                    # a 0.4.0 covariate table (old names only) still groups, for one version
        if old in cov and new not in cov:
            cov[new] = cov[old]
        elif old in cov and new in cov:
            a, b_ = cov[new].fillna("").astype(str), cov[old].fillna("").astype(str)
            if (a != b_).any():
                i = int(np.argmax((a != b_).to_numpy()))
                raise ValueError(f"covariate table has {new!r} and {old!r} with different values (first: fish {cov.fish_id.iloc[i]!r}: "
                                 f"{a.iloc[i]!r} vs {b_.iloc[i]!r}): two names for one attribute must agree (N14)")
    L = long.merge(cov[["fish_id"] + [b for b in by if b in cov]], on="fish_id", how="left")
    L["all"] = "all fish"
    L["_excl"] = gate_excluded(L.call_gate, gate_rule) if "call_gate" in L else False
    rows = []
    for b in ["all"] + [x for x in by if x in L]:
        for (fid, g), d0 in L.groupby(["feature_id", b], sort=False):
            if b != "all" and is_no_group(g):
                continue
            d = d0[~d0._excl]
            v = d.value.dropna().to_numpy(float)
            n_nf, n_val = int((d.state == "NOT_FOUND").sum()), int(d.value.notna().sum())
            tested = n_nf + n_val
            row = dict(feature_id=fid, feature_level=d0.feature_level.iloc[0], group_type=b, group=g, n_fish=len(d0), n_used=len(d),
                       n_withheld_by_gate=int(d0._excl.sum()), n_with_value=n_val, n_not_found_class=n_nf, n_tested=tested,
                       share_found_class=n_val / tested if tested else np.nan, share_not_found_class=n_nf / tested if tested else np.nan,
                       dosage_mean=float(v.mean()) if v.size else np.nan, dosage_median=float(np.median(v)) if v.size else np.nan,
                       dosage_min=float(v.min()) if v.size else np.nan, dosage_max=float(v.max()) if v.size else np.nan,
                       dosage_sd=float(v.std(ddof=1)) if v.size > 1 else np.nan)
            for s, k_ in d.tool_state.value_counts().items():
                row[f"n_{s}"] = int(k_)
            rows.append(row)
    out = pd.DataFrame(rows)
    ncols = [c for c in out.columns if c.startswith("n_") and c not in ("n_fish", "n_used", "n_withheld_by_gate", "n_with_value", "n_not_found_class", "n_tested")]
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
        d = d[[not is_no_group(x) for x in d.group]]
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


def write_vcf(long: pd.DataFrame, ann: pd.DataFrame, path, fish=None, contig_lengths: dict = None, version="", header_lines=(),
              membership_basis=MEMBERSHIP_BASIS_LABEL):
    """VCF 4.3, one record per feature that has coordinates on one contig (POS = start0 + 1, INFO END = end; REF N,
    ALT <KDOS>). FORMAT GT:VAL:UB:ST:EST:FT (CR-ALL-6 / CR-87-10): GT = ./. (no genotype is invented from a dosage);
    VAL = dosage estimate ('.' in a missing state, never 0); UB = one-sided 95 % upper bound of not-found rows;
    ST = KWeave state; EST = estimator with the policy / control set; FT = PASS, the contract missing state, or the
    quality of a flagged value. DS is never written (it is for hard calls 0 / 1 / 2 only).
    No file is written when no feature has coordinates (D11). Returns (n records, table of the features not exported)."""
    fish = list(fish) if fish is not None else list(pd.unique(long.fish_id))
    check_written_fish_ids(fish, "VCF sample columns")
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
        ft = ft_value(r.quality, r.tool_state, r.state, r.flags)
        cell[(r.feature_id, r.fish_id)] = ":".join(["./.", _fmt(float(r.value)) if pd.notna(r.value) else ".",
                                                    _fmt(float(r.upper_bound_95)) if pd.notna(r.upper_bound_95) else ".",
                                                    clean_id(r.tool_state) or ".", re.sub(r"[^A-Za-z0-9_.+|=-]", "_", r.estimator) or ".",
                                                    re.sub(r"[\s:,=]+", "_", ft) or "."])
    # an INFO line only for a link column that a written feature carries (a GENE_FAMILY line without a value misleads)
    link = [c for c in LINK_COLUMNS if c in a and (a[c].fillna("").astype(str) != "").any()]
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
            extra = f"; membership_basis={membership_basis}" if c == "gene_family" else ""
            fh.write(f'##INFO=<ID={c.upper()},Number=1,Type=String,Description="{c} of the feature (feature annotation){extra}">\n')
        for w, txt in FT_WORDS.items():
            fh.write(f'##FILTER=<ID={w},Description="FORMAT FT word: {txt}">\n')
        fh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Always ./.: no genotype is called from a k-mer dosage">\n')
        fh.write('##FORMAT=<ID=VAL,Number=1,Type=Float,Description="k-mer dosage estimate in assembled-unit equivalents; not a copy number, not an allele '
                 'dosage, not bounded by 2; missing in every state other than VALUE">\n')
        fh.write('##FORMAT=<ID=UB,Number=1,Type=Float,Description="One-sided 95 % upper bound of the dosage for rows in a not-found state">\n')
        fh.write('##FORMAT=<ID=ST,Number=1,Type=String,Description="KWeave state of the row (tool_state of the long table)">\n')
        fh.write('##FORMAT=<ID=EST,Number=1,Type=String,Description="Estimator, with |policy= and |control_set= when given">\n')
        fh.write('##FORMAT=<ID=FT,Number=1,Type=String,Description="PASS; the contract missing state of a missing row; or the ;-joined filter words of a '
                 'flagged value (FLAGGED, LOW_REL_COHORT, GATE_FAIL, GATE_FAIL_MEMBER, GATE_NOT_RUN, PASS_UNBOUND); every word has a FILTER line">\n')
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


def reference_record(path, sha256=""):
    """{role 'reference', path, sha256, sha256_source} of the reference FASTA used (N8). The sha256 is read from a
    SHA256SUMS.txt / SHA256SUMS / <file>.sha256 beside the file (read, not recomputed); a genome is never hashed here."""
    p = str(path)
    rec = dict(role="reference", path=p.replace("\\", "/"), sha256="", sha256_source="")
    if sha256:
        rec.update(sha256=str(sha256).lower(), sha256_source="given by the caller (not recomputed)")
        return rec
    d, b = os.path.dirname(os.path.abspath(p)), os.path.basename(p)
    for name in ("SHA256SUMS.txt", "SHA256SUMS", b + ".sha256"):
        f = os.path.join(d, name)
        if not os.path.isfile(f):
            continue
        for line in open(f, encoding="utf-8", errors="replace"):
            parts = line.strip().split()
            if len(parts) >= 2 and os.path.basename(parts[-1].lstrip("*")) == b and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
                rec.update(sha256=parts[0].lower(), sha256_source=f"read from {f.replace(chr(92), '/')} (not recomputed)")
                return rec
            if len(parts) == 1 and name.endswith(".sha256") and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
                rec.update(sha256=parts[0].lower(), sha256_source=f"read from {f.replace(chr(92), '/')} (not recomputed)")
                return rec
    rec["sha256_source"] = "no SHA256SUMS line for this file beside it: not given (a genome is not hashed by the export)"
    return rec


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
               command="", assembly_version_source="", reference=None, reference_sha256="", binding=None, family_membership=None,
               pedigree_fish_column=None, require_bound_gate=False, membership_min_share=1.0):
    """Every export file from the state rows (report.result_report()['states']) and / or the estimate rows of
    dosage.estimate_dosage. Returns {name: path} (no 'vcf' when no feature has coordinates).

    selection        {policy / estimator / control_set: value}: the combination to export when a cell has several rows
                     (else export_default = yes in the input, else two rows for one cell are refused; D1). A cell
                     without a row of the chosen combination is a NOT_ASSESSED row, counted (N2).
    gate             gate.gate_table rows (DataFrame or TSV path) of the production calls; gate_rule: GATE_RULES (D5).
                     The gate's binding columns are compared with assembly_version, reference_sha256 and binding
                     (dict: panel_version, panel_md5, run_id, count_store_md5); a mismatch is refused (N5).
    assembly, assembly_version, frame, inputs [(role, path or DataFrame)], command: provenance of every file (D6)
    reference        the reference FASTA used (recorded with the sha256 read from a SHA256SUMS file beside it, never
                     recomputed; N8); reference_sha256 overrides the read value
    input_maturity   maturity keys of the inputs (e.g. 'step:result_state_generic_catalogue_path'); with the policies of
                     the rows and the pedigree they set the label of each file (lowest label; D8)
    family_membership  table of membership.load_family_membership (registered, id-keyed): gene_family of copy features
                     is taken from it and the gene_family files are not lowered; without it gene_family is the panel
                     label and those files are [METHOD NOT YET CORRECT] (N12 / MRB063)
                     The table is re-checked here (registry row and file md5 read again; a frame is not trusted on its
                     attrs; N21). Copies matched / not matched go to the manifest and the header; 0 matched is refused;
                     a share matched below membership_min_share (default 1.0 = every copy) keeps the gene_family files
                     [METHOD NOT YET CORRECT] (step:gene_family_membership_partial) with the reason (N20)
    pedigree_fish_column  the fish column of the pedigree when it has more than one accepted name (N14)
    require_bound_gate  refuse a gate table without any binding column (N22; the CLI default is ON). When False such a
                     gate is applied as UNBOUND: header line, quality PASS_UNBOUND, maturity step:gate_unbound
    When a fish x feature is in both the state rows and the estimate rows (same feature id AND native id), the state row
    is exported and the estimate row is counted in the manifest (n_estimate_rows_superseded_by_state_rows): a fixed
    rule, never input order. Feature-id collisions are checked over both parts before (N1)."""
    cm = _copy_map(annotation)
    parts, rules, n_fill = [], {}, {}
    if states is not None and len(states):
        p, rules["states"] = select_rows(long_from_states(states, copy_map=cm), selection, "state rows")
        n_fill["states"] = p.attrs.get("n_cells_not_assessed_by_selection", 0)
        parts.append(p)
    if estimates is not None and len(estimates):
        p, rules["estimates"] = select_rows(long_from_estimates(estimates, copy_map=cm), selection, "estimate rows")
        n_fill["estimates"] = p.attrs.get("n_cells_not_assessed_by_selection", 0)
        parts.append(p)
    if not parts:
        raise ValueError("export_all needs states and / or estimates")
    n_superseded = 0
    if len(parts) == 2:
        check_ids(pd.concat(parts, ignore_index=True), "state and estimate rows together")        # N1: before any row is superseded
        key = set(zip(parts[0].fish_id, parts[0].feature_id, parts[0].native_id))
        sup = np.array([(f, x, n) in key for f, x, n in zip(parts[1].fish_id, parts[1].feature_id, parts[1].native_id)], bool)
        n_superseded = int(sup.sum())
        parts[1] = parts[1][~sup]
    long = pd.concat(parts, ignore_index=True)
    # ---- fish ids: near-identical ids are kept as they are and reported (N15)
    ped = read_pedigree(pedigree, fish_column=pedigree_fish_column)
    near = near_identical_fish(list(long.fish_id) + (list(ped["sample"]) if ped is not None else []))
    if near:
        import warnings
        warnings.warn("near-identical fish ids (case / zero padding; kept unchanged, check the input): "
                      + "; ".join(" / ".join(g) for g in near), UserWarning, stacklevel=2)
    # ---- reference (N8)
    ref_rec = reference_record(reference, reference_sha256) if reference else None
    bind = dict(binding or {})
    bind.setdefault("assembly_version", assembly_version)
    bind.setdefault("panel_version", panel_version)
    bind.setdefault("panel_reference_sha256", (ref_rec or {}).get("sha256", "") or reference_sha256)
    long, gate_summary = apply_gate(long, gate, gate_rule, binding=bind, annotation=annotation, require_bound=require_bound_gate)
    gate_unbound = gate_summary["gate_given"] and not gate_summary["gate_bound"]
    long = check_long(_combination_in_estimator(long))
    ann = annotation_table(long, annotation, k, panel_version, assembly_version, states)
    check_copy_key_coordinates(ann, contig_lengths)                                  # N24
    membership_basis = MEMBERSHIP_BASIS_LABEL
    membership_report = {}
    gf_keys = []
    if family_membership is not None:
        from . import membership as MB
        fm = MB.recheck(family_membership)            # N21: registry row and file md5 read again; the handed frame is not trusted
        basis = str(fm.attrs.get("membership_basis", "")).strip()
        mp = fm.groupby("copy_id").gene_family.apply(lambda x: ",".join(sorted(set(x))))
        is_copy = ann.feature_level == "copy"
        keys = [f.split(":", 1)[1] for f in ann.feature_id[is_copy]]
        matched = [k_ for k_ in keys if k_ in mp.index]
        n_copy, n_match = len(keys), len(matched)
        if n_copy and not n_match:
            raise ValueError(f"family_membership {fm.attrs.get('source_path')}: 0 of {n_copy} copy features matched (the table's copy ids are "
                             f"{fm.attrs.get('id_space')!r}, e.g. {fm.copy_id.iloc[0]!r}; the export's copy keys are <Hap>:<gene id>, e.g. "
                             f"{keys[0]!r}): refused, no gene_family would be set")
        ann.loc[is_copy, "gene_family"] = [mp.get(k_, "") for k_ in keys]
        if "gene_family" in ann:
            ann.loc[~is_copy, "gene_family"] = ""        # panel labels of other levels are not carried beside a registered membership
        share = n_match / n_copy if n_copy else float("nan")
        membership_report = dict(copies_matched=n_match, copies_not_matched=n_copy - n_match, share_matched=share,
                                 min_share=membership_min_share, not_matched=sorted(set(keys) - set(matched))[:50],
                                 n_label_form_values=fm.attrs.get("n_label_form_values", 0), label_form_values=fm.attrs.get("label_form_values", []),
                                 method_reference=fm.attrs.get("method_reference", ""), registry_md5=fm.attrs.get("registry_md5", ""),
                                 registry_pinned=bool(fm.attrs.get("registry_pinned", False)))
        membership_basis = (f"{basis or 'NOT STATED'} (registered table {fm.attrs.get('source_path')} md5 {fm.attrs.get('source_md5')}; "
                            f"method {fm.attrs.get('method_reference', '')}; registry md5 {fm.attrs.get('registry_md5', '')} "
                            f"({'pinned' if fm.attrs.get('registry_pinned') else 'not pinned by the caller'}); copies matched {n_match} of {n_copy}; "
                            f"label-form family values {fm.attrs.get('n_label_form_values', 0)})")
        if n_copy and share < membership_min_share:
            gf_keys = ["step:gene_family_membership_partial"]
            membership_report["reason"] = (f"{n_copy - n_match} of {n_copy} copy features have no row in the registered membership "
                                           f"(share matched {share:.2f} < stated minimum {membership_min_share:.2f})")
    has_gene_family = "gene_family" in ann and (ann.gene_family.fillna("").astype(str) != "").any()
    if has_gene_family and family_membership is None:
        gf_keys = ["step:gene_family_panel_label"]
    if not has_gene_family and family_membership is None:
        membership_basis = "no gene_family values"
    xw = crosswalk(long, ann, cm)
    cov = covariates(long, ped, states)
    ped_family = ped is not None and (ped["family"].notna().any() or ped["cc"].notna().any())
    if ped_family:
        MT.warn("step:pedigree_family_cc_broodlink")
    summ = group_summary(long, cov, gate_rule=gate_rule)
    fx = fixed_differences(summ, min_fish, dosage_ranges)

    # ---- maturity per file: the lowest label of what it holds (D8, N12)
    value_keys = list(input_maturity) + [MT.policy_key(p) for p in pd.unique(long.policy[long.tool_state != "NO_ROW_FOR_SELECTED_COMBINATION"])]
    fam_keys = ["step:pedigree_family_cc_broodlink"] if ped_family else []
    group_keys = [] if gate_summary["gate_given"] else ["step:group_files_without_gate"]
    if gate_unbound:
        value_keys = value_keys + ["step:gate_unbound"]          # N22: every gated file is lowered
    holds = dict(long=value_keys, matrix=value_keys, state_matrix=value_keys, vcf=value_keys + gf_keys, covariates=value_keys + fam_keys,
                 fam=fam_keys, group_summary=value_keys + fam_keys + group_keys, fixed_differences=value_keys + fam_keys + group_keys,
                 annotation=gf_keys, feature_sets=gf_keys, plink_set=gf_keys, regenie_setlist=gf_keys, regenie_anno=gf_keys)
    # ---- provenance (D6)
    recs = [input_record(r, s) for r, s in (inputs or [])]
    if ref_rec:
        recs = [r for r in recs if r["role"] != "reference"] + [ref_rec]
    given = {x["role"] for x in recs}
    for role, src in (("state rows", states), ("estimate rows", estimates), ("annotation", annotation), ("pedigree / fish covariates", pedigree), ("control gate", gate)):
        if src is not None and role not in given and (isinstance(src, pd.DataFrame) or os.path.isfile(str(src))):
            recs.append(input_record(role, src))
    prov = dict(tool=SOURCE_TOOL, tool_version=version, step="export", assembly=assembly,
                assembly_version=assembly_version or "NOT GIVEN", assembly_version_source=assembly_version_source or ("argument" if assembly_version else "not given"),
                frame=frame, coordinates=COORDINATES, created=datetime.datetime.now().isoformat(timespec="seconds"), command=command,
                parameters=dict(k=k, panel_version=panel_version, min_fish=min_fish, dosage_ranges=dosage_ranges, prefix=prefix),
                selection=selection or {}, selection_rule=rules, gate_rule=gate_rule, gate_binding=gate_summary.get("binding", {}),
                membership_basis=membership_basis, inputs=recs)
    gs = gate_summary
    gate_line = (f"call_gate: rule {gate_rule} ({GATE_RULES[gate_rule]}); rows per call gate {gs['rows_per_call_gate']}; "
                 f"values withheld {gs['values_withheld']}; rows FAIL_MEMBER {gs['rows_fail_member']}"
                 + ("; allow-listed NOT_TESTED: " + " | ".join(f"{k_} (targets: {', '.join(v)})" for k_, v in gs["allowed_not_tested"].items())
                    if gs["allowed_not_tested"] else "")
                 + (f"; gate fish not in the export {gs['n_gate_fish_not_in_export']}, export fish without a gate row "
                    f"{gs['n_export_fish_without_gate_row']}, gate rows matching no feature {gs['n_gate_rows_matching_no_feature']} (lists in the manifest)"
                    if gs["gate_given"] else "; NO GATE WAS GIVEN: every value is GATE_NOT_RUN"))
    unbound_line = f"gate: UNBOUND {{{GATE_UNBOUND_WHY}}}: the gate table is not tied to this run; PASS values carry quality {PASS_UNBOUND} (maturity lowered, step:gate_unbound)"
    group_gate_line = ("gate: " + (f"UNBOUND {{{GATE_UNBOUND_WHY}}}; " if gate_unbound else "") + (f"rule {gate_rule}; values of a FAIL / FAIL_MEMBER gate" + (" or without a gate run" if gate_rule == "withhold_not_pass" else "")
                                   + " are not used (n_withheld_by_gate); n_used = rows used" if gs["gate_given"]
                                   else "NO GATE WAS GIVEN: every value used here is GATE_NOT_RUN (maturity lowered, step:group_files_without_gate)"))
    fish_not_ped = cov.attrs.get("fish_not_in_pedigree", [])
    fish_line = ("fish attributes family, cc, population read by name from the pedigree / BroodLink covariates table "
                 + (f"({next((r['path'] + ' md5 ' + r['md5'] for r in recs if r['role'] == 'pedigree / fish covariates'), '')})" if ped is not None else "(none given)")
                 + f"; fish without a group: '{NO_GROUP}' (contract no-group word) with the reason in group_reason; fish not in the pedigree table: "
                 + f"{len(fish_not_ped)}" + "; broodstock_family / network_component are alias copies of family / cc (0.4.0 names, kept for one version)")
    near_line = ("near-identical fish ids (case / zero padding; kept unchanged, check the input): "
                 + ("; ".join(" / ".join(g) for g in near) if near else "none"))
    fish_line = fish_line + "; " + near_line
    n_fill_total = int(sum(n_fill.values()))
    selection_line = ("selection of one row per fish x feature: " + "; ".join(f"{k_}: {v}" for k_, v in rules.items())
                      + f"; cells without a row of the chosen combination (NOT_ASSESSED): {n_fill_total}")
    gf_line = f"gene_family membership_basis={membership_basis}" + (f"; {membership_report['reason']}" if membership_report.get("reason") else "")
    gate_lines = [unbound_line, gate_line] if gate_unbound else [gate_line]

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

    wt(long, paths["long"], "long", gate_lines + [selection_line, near_line, "state = contract state; tool_state = KWeave word; value_type is a k-mer dosage "
                                                                            "estimate, not a copy number; missing rows are NA, never 0"])
    fish = list(cov.fish_id)
    wt(long.pivot(index="feature_id", columns="fish_id", values="value").reindex(index=ann.feature_id, columns=fish), paths["matrix"], "matrix",
       gate_lines + [near_line, "NA = no value (see state_matrix.tsv and the long table)"], index=True)
    wt(long.pivot(index="feature_id", columns="fish_id", values="state").reindex(index=ann.feature_id, columns=fish), paths["state_matrix"],
       "state_matrix", gate_lines[:-1] + ["contract state per fish x feature"], index=True)
    wt(ann, paths["annotation"], "annotation", [gf_line, "copy features: " + COPY_KEY_NOTE])
    wt(xw, paths["crosswalk"], "crosswalk", ["copy features: " + COPY_KEY_NOTE])
    wt(cov, paths["covariates"], "covariates", [fish_line])
    write_fam(cov, paths["fam"])
    wt(summ, paths["group_summary"], "group_summary", [group_gate_line, fish_line,
                                                       "group_type family / cc / population (0.4.0: broodstock_family / network_component)"])
    wt(fx, paths["fixed_differences"], "fixed_differences", [group_gate_line, fish_line])
    vlab, vwhy = lab("vcf")
    n_vcf, skipped = write_vcf(long, ann, paths["vcf"], fish, contig_lengths, version,
                               header_lines=["kweave_provenance=" + json.dumps(dict(prov, file=os.path.basename(paths["vcf"]), maturity=vlab,
                                                                                    maturity_reason=vwhy), sort_keys=True, default=str),
                                             ] + ["kweave_" + x.replace(": ", "=", 1) for x in gate_lines], membership_basis=membership_basis)
    not_written = {}
    if not n_vcf:
        paths.pop("vcf")
        if os.path.isfile(p("dosage.vcf")):
            os.remove(p("dosage.vcf"))          # a VCF of an earlier export into the same folder must not stay beside this one
        not_written["vcf"] = "no feature has coordinates on one contig: no VCF with 0 records is written (CR-ALL-6); every feature is in vcf_not_exported.tsv"
    wt(skipped, paths["vcf_not_exported"], "vcf_not_exported")
    paths.update(write_set_files(ann, outdir, prefix, header=lambda df, path, name: wt(df, path, name, [gf_line])))
    for name in paths:
        lab(name)
    with open(paths["manifest"], "w", encoding="utf-8", newline="\n") as fh:
        json.dump(dict(source_tool=SOURCE_TOOL, version=version, provenance=prov, n_fish=len(fish), n_features=len(ann), n_rows=len(long),
                       n_rows_with_value=int(long.value.notna().sum()), n_rows_missing_with_reason=int(long.value.isna().sum()),
                       n_estimate_rows_superseded_by_state_rows=n_superseded,
                       n_cells_not_assessed_by_selection=n_fill_total, cells_not_assessed_by_selection_per_part=n_fill,
                       fish_not_in_pedigree=fish_not_ped, n_fish_not_in_pedigree=len(fish_not_ped),
                       near_identical_fish_ids=near, reference=ref_rec or "not given", membership_basis=membership_basis,
                       family_membership=membership_report or "not given", gate_unbound=bool(gate_unbound),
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
