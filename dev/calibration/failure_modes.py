"""Failure-mode census over the KWeave low calls (WL174 / FM, 22 Dec 2026). Maturity: PROTOTYPE [EXPERIMENTAL].

A FAILED CORRESPONDENCE in KWeave = a low call: a fish x reference-copy cell on a readable (COPY_RESOLVED) target whose
copy-specific words are found at share < 0.2 with relative dosage < 0.35. Unit = fish x target cell; unit_id = fish|target.
"Not detected" != absent != evolutionarily lost != correspondence unresolved: the census names the most likely primary
cause of the low representation of reference words, it never changes the low call.

The census is a VIEW over the D2 mechanism layer (states.py S01-S06, reasons.py R01-R13; imported, not copied) plus three
new evidence layers joined by coordinates or ids (never by gene name):
  FM01 annotation: target type (interval without a model / recovered model / pseudogene record) from TABLE_per_target, and
       the WL173 F1 member classes (A/E/P/S/X/O model-level, R1/R2 RNA joins) by catalogue copy id;
  FM04 assembly: fClaHyb Gar gaps (gaps.fromFASTA.bed), chromosome ends (chrom.sizes), near-identical long segmental
       duplications (BISER >= 98 % identity, >= 10 kb, per gene id) as collapse / duplicate candidates;
  FM05 structure: B3 concordant deletions (via S01), the P1 arrangement-linked copies with the fish's karyotype class
       (KARYOTYPE_VECTORS 0 = STD/STD, 1 = STD/INV, 2 = INV/INV), inversion boundaries (inversions41_named.bed).

Primary cause = first rule that fires in PRIMARY_RULES order. The order (kept, docstring corrected 22 Dec) is:
  1-4 supported (FM05_S01, FM05_ARR, FM04_GAP, FM02_S02); 5-6 D2 insufficient / technical states (FM06_S03, FM06_S04);
  7-10 candidate annotation / assembly rules (FM01_NOMODEL, FM01_MODEL, FM04_END, FM04_SD); 11 the uncalibrated D2 state
  PARALOGUE_AMBIGUOUS (FM03_S05); 12-13 candidate reason-only rules (FM02_R06R07, FM05_R05), which act only where no D2
  state and no annotation / assembly rule committed; 14 fallback FM06_NONE. The census therefore DEPENDS ON THE ORDER
  (FM01 vs FM03): run() writes the alternative orders (SENSITIVITY_ORDERS) and flags the dominant mode ORDER_DEPENDENT.
Low-call check: found <= 0.2 + 0.0005 and dosage <= 0.35 + 0.0005 (half the 0.001 rounding step of the B1 / D2 tables: 27 real
rows read found = 0.200 after rounding of raw values 0.1995-0.1999 {execution version}); NaN or empty ids are refused.
contributing causes = every rule that fires, CONTRIBUTING_ONLY rules included. FM06 always carries its reason list.
Null: every evidence column (the D2 columns and the new ones) permuted independently across cells, B >= 200,
seed 20261222; states, reasons and modes re-assigned. Wording guard of reasons.py applies to every exported string.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from calibration import reasons as R, states as S  # noqa: E402
else:
    from . import reasons as R, states as S

TOOL = "KWeave"
UNIT_TYPE = "fish_x_copy_low_call"
MATURITY = "PROTOTYPE [EXPERIMENTAL]"
SEED = 20261222
B_DEFAULT = 200
GAP_FLANK_BP = 10_000            # an assembly gap inside the target or within 10 kb of it
END_WINDOW_BP = 50_000           # target within 50 kb of a chromosome end
INV_BOUNDARY_BP = 50_000         # inversion boundary within 50 kb of the target (boundary resolution of the PCA windows)
SD_COLUMN = "biser_i98_l10k_all_span"   # BISER SD >= 98 % identity, >= 10 kb, overlapping the gene span
SD_ANY_COLUMN = "biser_i90_l1k_all_span"
NOTE = ("Primary-cause classification by stated rule precedence; actual failures may have multiple contributing causes "
        "(see contributing_modes). Unit = fish x copy low call; seed %d." % SEED)

MODES = {
    "FM01": ("annotation dependency", "the failure follows from the gene model / annotation set: no model, split or fused "
             "model, partial model, overlapping records, LiftOn vs BRAKER3 disagreement, transcript-only evidence"),
    "FM02": ("sequence divergence", "the copy is present but too diverged for the copy-specific words (E04)"),
    "FM03": ("paralogue ambiguity", "evidence shared between copies; competitor within the identity window (E05)"),
    "FM04": ("assembly incompleteness", "gap, contig / chromosome end, collapsed or duplicated assembly region, low "
             "mappability, missing haplotype"),
    "FM05": ("structural modification", "deletion, inversion, rearranged architecture, breakpoint inside the unit; "
             "supported by the paper A karyotype or the DEL catalogue"),
    "FM06": ("unresolved", "no FM01-FM05 rule fires, or the cell's evidence is technical / insufficient; reasons in braces"),
}

BENCHMARK = {
    "FM01": ("annotation-independent recovery benchmark: rerun the copy layer on model-free intervals (homology "
             "projections, BRAKER3-only and StringTie-only loci) and on F1-corrected models; low-call rate per target class", "C2"),
    "FM02": ("divergence-onset benchmark with hard negatives: planted diverged copies (0.5-10 % per-base, indel runs) and "
             "diverged-paralogue decoys; word-recovery curve per divergence", "C4"),
    "FM03": ("correspondence discrimination benchmark: simulated reads from known multicopy architectures with competitor "
             "copies inside the identity window (Tier C1 simulation); E05 rate per unique-word share", "C4"),
    "FM04": ("gap / contig-end / mappability control: artificial clusters from control regions next to gaps, chromosome "
             "ends and near-identical SDs; per-base mappability track", "C3"),
    "FM05": ("breakpoint / architecture control: matched clusters with independently supported dosage (B3 concordant "
             "deletions, karyotype-linked copies in both arrangements); breakpoint layer for clustered copies", "C1"),
    "FM06": ("more evidence layers: per-copy pooled inheritance (P1) in B2; long reads / per-fish haplotype assemblies; "
             "population variant-allele k-mers per copy; pairwise copy identity; per-base mappability; reference "
             "arrangement polarity per inversion; per-fish gain of sibling copies' words", "C5"),
}

# closed vocabularies of the new evidence columns (missing evidence = explicit token)
FM_VOCAB = {
    "annotation_class": ("model", "interval_no_model", "recovered_model", "pseudogene_record", "not_available"),
    "f1_model_flags": None,            # '|'-joined subset of F1_MODEL_CLASSES, or 'none' / 'not_available'
    "rna_join": ("yes", "no", "not_available"),
    "gap_class": ("gap_inside", "gap_flank_10kb", "none", "not_available"),
    "chrom_end_class": ("end_50kb", "none", "not_available"),
    "sd_class": ("sd98_10kb", "sd_other", "none", "not_available"),
    "arrangement_class": ("linked_low_class", "linked_other_class", "not_linked", "not_available"),
    "inv_boundary_class": ("boundary_50kb", "none", "not_available"),
}
F1_MODEL_CLASSES = {"A": "A_braker3_splits_model", "E": "E_fused_model_not_split", "P": "P_partial",
                    "S": "S_braker3_joins_two_members", "X": "X_domain_from_neighbour", "O": "overlaps_other_member"}
F1_RNA_CLASSES = ("R_rna_joins_same_cluster", "R_rna_joins_other_gene")
FM_EVIDENCE_COLUMNS = tuple(FM_VOCAB)
TOKEN_COLUMNS = ("inv_name", "karyotype_gt", "gap_distance_bp", "end_distance_bp")   # informational, not permuted


ROUND_TOL = 0.0005   # half of the 0.001 rounding step of found / dosage in the D2 table


def check_units(df):
    """Refuse NaN / empty ids and rows outside the low-call definition (found < 0.2, dosage < 0.35, tolerance ROUND_TOL)."""
    for c in ("fish_id", "target_id"):
        if c not in df.columns:
            raise ValueError("failure-mode table lacks column %s" % c)
        v = df[c]
        bad = v.isna() | v.astype(str).str.strip().isin(["", "nan", "NaN", "None"])
        if bad.any():
            raise ValueError("%d rows with NaN or empty %s (first row index %s)" % (int(bad.sum()), c, v.index[bad][0]))
    f, d = pd.to_numeric(df.found, errors="coerce"), pd.to_numeric(df.dosage, errors="coerce")
    out = f.isna() | d.isna() | (f > R.FOUND_CUT + ROUND_TOL) | (d > R.DOSAGE_CUT + ROUND_TOL)
    if out.any():
        raise ValueError("%d rows outside the low-call definition (found < %g, dosage < %g, tolerance %g {definition})"
                         % (int(out.sum()), R.FOUND_CUT, R.DOSAGE_CUT, ROUND_TOL))
    return df


def validate_fm(df):
    check_units(df)
    R.validate(df)
    miss = [c for c in FM_EVIDENCE_COLUMNS if c not in df.columns]
    if miss:
        raise ValueError("failure-mode table lacks columns: %s" % ", ".join(miss))
    for c, voc in FM_VOCAB.items():
        vals = set(df[c].astype(str))
        if voc is None:
            ok = {"none", "not_available"}
            bad = sorted(v for v in vals if v not in ok and not set(v.split("|")) <= set(F1_MODEL_CLASSES))
        else:
            bad = sorted(vals - set(voc))
        if bad:
            raise ValueError("column %s has values outside the vocabulary: %s" % (c, bad[:5]))
    return df


# ---------------------------------------------------------------- rules
def _mech(df):
    """D2 layer recomputed from the evidence columns (states + reason fire matrix); reused, not duplicated."""
    st = S.assign_states(df, with_reasons=False, with_text=False)
    F = R.fire_matrix(df)
    return st.state.values, F


def _true(df):
    return np.ones(len(df), bool)


PRIMARY_RULES = [
    dict(id="FM05_S01", mode="FM05", strength="supported", components="E08", mechanism="S01;R01",
         reads="deletion_support, pattern_class, depth_class (D2 S01)",
         condition="D2 state DELETION_SUPPORTED (B3 concordant DEL hom, or het with a compatible word pattern)",
         pred=lambda d, st, F: st == "DELETION_SUPPORTED"),
    dict(id="FM05_ARR", mode="FM05", strength="supported", components="E08", mechanism="NA",
         reads="arrangement_class",
         condition="copy is arrangement-linked (P1: low state permuted against karyotype within full-sib families, "
                   "q < 0.05) and the fish is in the karyotype class where the copy is low",
         pred=lambda d, st, F: d.arrangement_class.eq("linked_low_class").values),
    dict(id="FM04_GAP", mode="FM04", strength="supported", components="E08", mechanism="NA",
         reads="gap_class",
         condition="assembly gap (gaps.fromFASTA.bed) inside the target or within %d bp" % GAP_FLANK_BP,
         pred=lambda d, st, F: d.gap_class.isin(["gap_inside", "gap_flank_10kb"]).values),
    dict(id="FM02_S02", mode="FM02", strength="supported", components="E04", mechanism="S02;R02;R03",
         reads="pattern_class, depth_class, mac_recovery, inheritance (D2 S02)",
         condition="D2 state DIVERGED_INHERITED (subset pattern, Mac words not recovered, B2 inheritance yes)",
         pred=lambda d, st, F: st == "DIVERGED_INHERITED"),
    dict(id="FM06_S03", mode="FM06", strength="insufficient", components="E06", mechanism="S03",
         reads="a2_support, pattern_class (D2 S03)",
         condition="D2 state INSUFFICIENT_CALIBRATION_SUPPORT {technical baseline cannot be stated}",
         pred=lambda d, st, F: st == "INSUFFICIENT_CALIBRATION_SUPPORT"),
    dict(id="FM06_S04", mode="FM06", strength="technical", components="E01;E03", mechanism="S04;R08;R09",
         reads="fish_quality_flag, a3_p_low_ctrl, a3_p_low_sampling, inheritance, pattern_class (D2 S04)",
         condition="D2 state NOT_DETECTED_TECHNICAL {sequencing sampling / coverage: not a correspondence failure mode}",
         pred=lambda d, st, F: st == "NOT_DETECTED_TECHNICAL"),
    dict(id="FM01_NOMODEL", mode="FM01", strength="candidate", components="E08", mechanism="NA",
         reads="annotation_class",
         condition="target is an interval without a gene model, a toolkit-recovered model or a pseudogene record",
         pred=lambda d, st, F: d.annotation_class.isin(["interval_no_model", "recovered_model", "pseudogene_record"]).values),
    dict(id="FM01_MODEL", mode="FM01", strength="candidate", components="E04;E05;E08", mechanism="NA",
         reads="f1_model_flags",
         condition="F1 model-level class of the copy: A BRAKER3 splits the model, E fused / oversized, P partial, "
                   "S split (BRAKER3 joins two members), X neighbour domain, O overlapping member records",
         pred=lambda d, st, F: ~d.f1_model_flags.isin(["none", "not_available"]).values),
    dict(id="FM04_END", mode="FM04", strength="candidate", components="E01;E08", mechanism="NA",
         reads="chrom_end_class", condition="target within %d bp of a chromosome end" % END_WINDOW_BP,
         pred=lambda d, st, F: d.chrom_end_class.eq("end_50kb").values),
    dict(id="FM04_SD", mode="FM04", strength="candidate", components="E05;E06", mechanism="NA",
         reads="sd_class",
         condition="gene span in a BISER SD >= 98 %% identity, >= 10 kb (%s): collapsed / duplicated assembly candidate" % SD_COLUMN,
         pred=lambda d, st, F: d.sd_class.eq("sd98_10kb").values),
    dict(id="FM03_S05", mode="FM03", strength="uncalibrated", components="E05", mechanism="S05;R11",
         reads="unique_word_share, pattern_class, depth_class (D2 S05)",
         condition="D2 state PARALOGUE_AMBIGUOUS (unique-word share < 0.65, compatible pattern); E05 rate uncalibrated",
         pred=lambda d, st, F: st == "PARALOGUE_AMBIGUOUS"),
    dict(id="FM02_R06R07", mode="FM02", strength="candidate", components="E04", mechanism="R06;R07",
         reads="pattern_class, depth_class, mac_recovery",
         condition="R06 all markers near zero while unique reads map, or R07 Mac (alternative) words recovered",
         pred=lambda d, st, F: (F["R06"] | F["R07"]).values),
    dict(id="FM05_R05", mode="FM05", strength="candidate", components="E08", mechanism="R05",
         reads="pattern_class, depth_class, deletion_support",
         condition="R05 all markers near zero with reads missing, no concordant breakpoint (deletion candidate)",
         pred=lambda d, st, F: F["R05"].values),
]
CONTRIBUTING_ONLY = [
    dict(id="FM02_R03", mode="FM02", strength="candidate", components="E04", mechanism="R03",
         reads="pattern_class, mac_recovery", condition="R03 subset of marker regions at zero (divergence vs partial "
         "deletion not separated)", pred=lambda d, st, F: F["R03"].values),
    dict(id="FM03_R11", mode="FM03", strength="uncalibrated", components="E05", mechanism="R11",
         reads="unique_word_share, pattern_class, depth_class", condition="R11 paralogue competition candidate",
         pred=lambda d, st, F: F["R11"].values),
    dict(id="FM03_D1", mode="FM03", strength="uncalibrated", components="E05", mechanism="NA",
         reads="d1_correspondence_state", condition="CopyWeave (D1) correspondence state of the cluster pair is "
         "insufficient calibration support from paralogue similarity",
         pred=lambda d, st, F: d.d1_correspondence_state.astype(str).str.contains("paralogue similarity").values),
    dict(id="FM05_R04", mode="FM05", strength="candidate", components="E06", mechanism="R04",
         reads="pattern_class", condition="R04 proportional reduction of all markers (dosage reduction; structural "
         "or collapsed-copy origin not separated)", pred=lambda d, st, F: F["R04"].values),
    dict(id="FM05_BKP", mode="FM05", strength="candidate", components="E08", mechanism="R01",
         reads="deletion_support", condition="B3 breakpoint_only, or a het concordant DEL with a non-compatible pattern",
         pred=lambda d, st, F: (d.deletion_support.eq("breakpoint_only").values
                                | (d.deletion_support.eq("supported_het").values & (st != "DELETION_SUPPORTED")))),
    dict(id="FM05_BND", mode="FM05", strength="candidate", components="E08", mechanism="NA",
         reads="inv_boundary_class", condition="inversion boundary within %d bp of the target {reference arrangement "
         "polarity unknown}" % INV_BOUNDARY_BP, pred=lambda d, st, F: d.inv_boundary_class.eq("boundary_50kb").values),
    dict(id="FM05_ARRo", mode="FM05", strength="candidate", components="E08", mechanism="NA",
         reads="arrangement_class", condition="arrangement-linked copy, fish in the other karyotype class",
         pred=lambda d, st, F: d.arrangement_class.eq("linked_other_class").values),
    dict(id="FM01_RNA", mode="FM01", strength="candidate", components="E08", mechanism="NA",
         reads="rna_join", condition="F1 R1 / R2: a StringTie transcript joins the copy to another member or gene",
         pred=lambda d, st, F: d.rna_join.eq("yes").values),
    dict(id="FM04_SDo", mode="FM04", strength="candidate", components="E05", mechanism="NA",
         reads="sd_class", condition="gene span in a lower-identity SD (BISER >= 90 %, >= 1 kb)",
         pred=lambda d, st, F: d.sd_class.eq("sd_other").values),
]
FALLBACK = dict(id="FM06_NONE", mode="FM06", strength="fallback", components="E08", mechanism="S06;R99",
                reads="(all)", condition="none of the primary rules fires", pred=lambda d, st, F: _true(d))
ALL_RULES = PRIMARY_RULES + [FALLBACK] + CONTRIBUTING_ONLY


def fire(df, st=None, F=None):
    if st is None:
        st, F = _mech(df)
    return pd.DataFrame({r["id"]: np.asarray(r["pred"](df, st, F), bool) for r in ALL_RULES}, index=df.index), st


def primary(fired, order=None):
    """-> arrays (primary rule id, primary mode) with first match wins over `order` (default PRIMARY_RULES + FALLBACK)."""
    order = order or [r["id"] for r in PRIMARY_RULES] + [FALLBACK["id"]]
    by = {r["id"]: r for r in ALL_RULES}
    rid = np.full(len(fired), "", dtype=object)
    for k in order:
        v = fired[k].values & (rid == "")
        rid[v] = k
    mode = np.array([by[k]["mode"] for k in rid], dtype=object)
    return rid, mode


def classify(df, order=None):
    """Per-unit frame in the fixed FAILURE_MODES_PER_UNIT schema."""
    validate_fm(df)
    fired, st = fire(df)
    rid, mode = primary(fired, order)
    by = {r["id"]: r for r in ALL_RULES}
    contrib_ids = [r["id"] for r in PRIMARY_RULES + CONTRIBUTING_ONLY]
    contrib, comps = [], []
    Fv = fired[contrib_ids].values
    for i in range(len(df)):
        ids = [contrib_ids[j] for j in np.flatnonzero(Fv[i])]
        ms = []
        for k in [rid[i]] + ids:
            m = by[k]["mode"]
            if m not in ms:
                ms.append(m)
        contrib.append(";".join(ms))
        cs = []
        for k in [rid[i]] + ids:
            for c in by[k]["components"].split(";"):
                if c not in cs:
                    cs.append(c)
        comps.append(";".join(sorted(cs)))
    ev = _evidence_tokens(df, st, fired)
    miss = _missing_tokens(df, mode)
    out = pd.DataFrame(dict(tool=TOOL, unit_id=(df.fish_id + "|" + df.target_id).values, unit_type=UNIT_TYPE,
                            primary_mode=mode, contributing_modes=contrib, rule_id=rid, evidence=ev,
                            missing_evidence=miss, error_components=comps, mechanism_state=st), index=df.index)
    R.check_wording(out.evidence)
    R.check_wording(out.missing_evidence)
    return out, fired


def _evidence_tokens(df, st, fired):
    fr = fired[[r["id"] for r in PRIMARY_RULES + CONTRIBUTING_ONLY]]
    rules_fired = fr.apply(lambda r: ",".join(r.index[r.values]), axis=1).replace("", "none")
    s = ("mechanism_state=" + pd.Series(st, index=df.index) + ";rules_fired=" + rules_fired
         + ";B1_pattern=" + df.pattern_class + ";depth=" + df.depth_class + ";B2_inheritance=" + df.inheritance
         + ";B3_deletion=" + df.deletion_support + ";unique_word_share=" + df.unique_word_share.round(3).astype(str)
         + ";annotation=" + df.annotation_class + ";F1_model=" + df.f1_model_flags + ";F1_rna_join=" + df.rna_join
         + ";gap=" + df.gap_class + ";gap_distance_bp=" + df.gap_distance_bp.astype(str)
         + ";chrom_end=" + df.chrom_end_class + ";end_distance_bp=" + df.end_distance_bp.astype(str)
         + ";SD=" + df.sd_class + ";arrangement=" + df.arrangement_class + ";inv_boundary=" + df.inv_boundary_class
         + ";inversion=" + df.inv_name.astype(str) + ";karyotype_gt=" + df.karyotype_gt.astype(str))
    return s.values


def _missing_tokens(df, mode):
    parts = [
        np.where(df.inheritance.isin(["not_testable", "not_available"]), "B2_inheritance_not_testable", ""),
        np.where(df.deletion_support.isin(["no_call", "not_genotyped", "not_available"]), "B3_no_breakpoint_call", ""),
        np.where(df.mac_recovery.isin(["not_measurable", "not_available"]), "B1_mac_words_not_measurable", ""),
        np.where(df.depth_class.eq("not_available"), "depth_table_not_available", ""),
        np.where(df.a2_support.eq("not_available"), "A2_copy_baseline_not_available", ""),
        np.where(df.f1_model_flags.eq("not_available"), "F1_classes_not_computed{target outside the 876-cluster catalogue}", ""),
        np.where(df.sd_class.eq("not_available"), "SD_flags_not_available{no gene id}", ""),
        np.where(df.inv_boundary_class.eq("boundary_50kb"), "reference_arrangement_polarity_unknown", ""),
        np.where(df.arrangement_class.eq("not_available"), "karyotype_class_not_available", ""),
        np.where(pd.Series(mode).eq("FM06").values, "per_base_mappability_not_read;pairwise_copy_identity_not_available;"
                 "per_fish_assembly_or_long_reads_not_available;population_variant_allele_words_not_available", ""),
    ]
    out = []
    for i in range(len(df)):
        xs = [p[i] for p in parts if p[i]]
        out.append(";".join(xs) if xs else "none")
    return out


# ---------------------------------------------------------------- census, null, recommendation
def census(per_unit):
    n = len(per_unit)
    rows = []
    for m, (lab, _) in MODES.items():
        k = int((per_unit.primary_mode == m).sum())
        c = int(per_unit.contributing_modes.str.split(";").apply(lambda x: m in x).sum())
        rows.append(dict(tool=TOOL, mode=m, label=lab, n=k, share_pct=round(100 * k / n, 1) if n else np.nan,
                         note="primary; contributing in %d units (%.1f %%)" % (c, 100 * c / n if n else np.nan)))
    rows.append(dict(tool=TOOL, mode="TOTAL", label="failed correspondences (low calls)", n=n, share_pct=100.0, note=NOTE))
    return pd.DataFrame(rows)


def null(df, B=B_DEFAULT, seed=SEED):
    """Independent permutation of every evidence column across units; B replicates; mode counts by chance."""
    validate_fm(df)
    rng = np.random.default_rng(seed)
    cols = [c for c in R.EVIDENCE_COLUMNS if c in df.columns] + list(FM_EVIDENCE_COLUMNS) + ["d1_correspondence_state"]
    fired, _ = fire(df)
    _, mode = primary(fired)
    obs = {m: int((mode == m).sum()) for m in MODES}
    draws = np.zeros((B, len(MODES)))
    for b in range(B):
        sh = df.copy()
        for c in cols:
            sh[c] = df[c].values[rng.permutation(len(df))]
        f2, _ = fire(sh)
        _, m2 = primary(f2)
        draws[b] = [(m2 == m).sum() for m in MODES]
    rows = [dict(tool=TOOL, mode=m, observed_n=obs[m], null_mean=round(float(draws[:, j].mean()), 1),
                 null_p95=round(float(np.percentile(draws[:, j], 95)), 1), B=B, seed=seed) for j, m in enumerate(MODES)]
    extra = pd.DataFrame(dict(mode=list(MODES), null_p2_5=np.percentile(draws, 2.5, axis=0).round(1),
                              null_p97_5=np.percentile(draws, 97.5, axis=0).round(1),
                              share_null_ge_obs=[(draws[:, j] >= obs[m]).mean() for j, m in enumerate(MODES)],
                              share_null_le_obs=[(draws[:, j] <= obs[m]).mean() for j, m in enumerate(MODES)]))
    return pd.DataFrame(rows), extra


def recommendation(cen, nul=None, order_dependent=False):
    """Ranking 1: primary share (status 'ranking=share'); the dominant row is marked ORDER_DEPENDENT when the top mode
    changes under SENSITIVITY_ORDERS. Ranking 2 (when the null is given): observed / null mean, modes above chance first
    (status 'ranking=null_excess')."""
    c = cen[cen["mode"].isin(list(MODES))].sort_values("n", ascending=False).reset_index(drop=True)
    resolved = c[c["mode"] != "FM06"]
    top_res = resolved.iloc[0]["mode"] if len(resolved) and resolved.iloc[0]["n"] > 0 else None
    rows = []
    for i, r in c.iterrows():
        if i == 0:
            status = "dominant (all modes)"
        elif r["mode"] == top_res:
            status = "dominant among FM01-FM05"
        elif r["share_pct"] >= 10:
            status = "secondary (>= 10 %)"
        else:
            status = "minor (< 10 %)"
        if r["mode"] == top_res and i == 0:
            status = "dominant (all modes; FM01-FM05)"
        if status.startswith("dominant") and order_dependent:
            status += "; ORDER_DEPENDENT {definition: top mode changes with the rule order, see FAILURE_MODE_SUMMARY.md}"
        b, tier = BENCHMARK[r["mode"]]
        rows.append(dict(tool=TOOL, dominant_mode=r["mode"], share_pct=r["share_pct"], benchmark=b, control_tier=tier,
                         status="ranking=share; rank %d; %s; PROPOSED" % (i + 1, status)))
    if nul is not None:
        x = nul.set_index("mode")
        ex = pd.DataFrame(dict(mode=x.index, ratio=x.observed_n / x.null_mean.replace(0, np.nan),
                               above=x.observed_n > x.null_p95)).sort_values("ratio", ascending=False).reset_index(drop=True)
        share = cen.set_index("mode").share_pct
        for i, r in ex.iterrows():
            b, tier = BENCHMARK[r["mode"]]
            o = x.loc[r["mode"]]
            rows.append(dict(tool=TOOL, dominant_mode=r["mode"], share_pct=share[r["mode"]], benchmark=b, control_tier=tier,
                             status="ranking=null_excess; rank %d; observed %d / null mean %.1f = %.2f; %s; PROPOSED" % (
                                 i + 1, o.observed_n, o.null_mean, r["ratio"],
                                 "above chance (> null p95 %.1f)" % o.null_p95 if r["above"] else "not above chance")))
    return pd.DataFrame(rows)


def rules_table():
    rows = []
    for k, r in enumerate(PRIMARY_RULES + [FALLBACK], 1):
        rows.append(dict(precedence=k, rule_id=r["id"], role="primary", mode=r["mode"], strength=r["strength"],
                         reads=r["reads"], condition=r["condition"], error_components=r["components"],
                         mechanism_link=r["mechanism"], maturity=MATURITY))
    for r in CONTRIBUTING_ONLY:
        rows.append(dict(precedence="-", rule_id=r["id"], role="contributing_only", mode=r["mode"], strength=r["strength"],
                         reads=r["reads"], condition=r["condition"], error_components=r["components"],
                         mechanism_link=r["mechanism"], maturity=MATURITY))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- loader (project inputs; read-only)
# <MIRROR> = the local scratch-mirror root (env KWEAVE_MIRROR_ROOT, default: the user's home folder); it is resolved at run
# time and never written to an output (INPUTS_md5 keeps the placeholder form).
MIRROR_TOKEN = "<MIRROR>"
DEFAULT_PATHS = dict(
    lowcalls="F:/data/_WL174_copy_calibration_tiers_2026-12-22/D2/LOWCALL_REASONS.tsv",
    targets="<MIRROR>/_WL155_myoglobin_popdata_2026-12-20/all_families/final60/TABLE_per_target.tsv",
    f1_flags="<MIRROR>/_WL173_mirror/F1/F1_member_flags_full_r2.tsv",
    gaps="F:/data/fClaHyb_func_annotation_v1.0/fClaHyb_Gar/fClaHyb_Gar_genome/fClaHyb_Gar_LG.gaps.fromFASTA.bed",
    chrom_sizes="F:/data/fClaHyb_func_annotation_v1.0/fClaHyb_Gar/fClaHyb_Gar_genome/fClaHyb_Gar_LG.chrom.sizes",
    sd_flags="F:/data/Siluriformes_comparative_v1.0/_dosage_balance_SD_2026-10-30/work/sd_flags_Gar.tsv.gz",
    inv_bed="F:/data/Gariepinus_families_v1.0/_snp_indel_calling_galaxy_2026-10/regions/inversions41_named.bed",
    karyotype="F:/data/Gariepinus_families_v1.0/_inv_vectors_haplotypes/tables/KARYOTYPE_VECTORS.tsv",
    arrangement="F:/data/_WL173_ms2b_astra_review_2026-12-22/P1/INVERSION_LINKED_8_P1.tsv",
)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _interval_distance(starts, ends, bs, be):
    """distance (bp) from each [s, e) to the nearest [bs, be) on the same contig; 0 if overlapping."""
    out = np.full(len(starts), np.inf)
    if len(bs) == 0:
        return out
    o = np.argsort(bs)
    bs, be = np.asarray(bs)[o], np.asarray(be)[o]
    cummax_be = np.maximum.accumulate(be)
    for i, (s, e) in enumerate(zip(starts, ends)):
        j = np.searchsorted(bs, e)            # intervals starting before e: bs[:j]
        d = np.inf
        if j > 0:
            d = 0.0 if cummax_be[j - 1] > s else s - cummax_be[j - 1]
        if j < len(bs):
            d = min(d, bs[j] - e)
        out[i] = max(d, 0.0)
    return out


def target_evidence(T, P):
    """Target-level FM01 / FM04 / FM05-boundary evidence for every target of TABLE_per_target (coordinates 0-based, half-open)."""
    T = T.copy()
    s, e = pd.to_numeric(T.start0), pd.to_numeric(T.end)
    ac = np.where(T.target_class.eq("RECOVERED_MODEL"), "recovered_model",
                  np.where(T.target_class.eq("PSEUDOGENE_RECORD"), "pseudogene_record",
                           np.where(T.target_type.eq("interval_no_model"), "interval_no_model", "model")))
    T["annotation_class"] = ac
    F1 = pd.read_csv(P["f1_flags"], sep="\t", dtype=str, keep_default_na=False).set_index("copy_id")
    flags, rna = [], []
    for cid in T.catalogue_copy_id:
        if cid in F1.index:
            r = F1.loc[cid]
            fl = [k for k, c in F1_MODEL_CLASSES.items() if r[c] == "True"]
            flags.append("|".join(fl) if fl else "none")
            rna.append("yes" if any(r[c] == "True" for c in F1_RNA_CLASSES) else "no")
        else:
            flags.append("not_available")
            rna.append("not_available")
    T["f1_model_flags"], T["rna_join"] = flags, rna
    G = pd.read_csv(P["gaps"], sep="\t", header=None, usecols=[0, 1, 2], names=["c", "s", "e"])
    cs = pd.read_csv(P["chrom_sizes"], sep="\t", header=None, names=["c", "L"]).set_index("c").L
    gd = np.full(len(T), np.inf)
    for c, idx in T.groupby("contig").indices.items():
        g = G[G.c == c]
        gd[idx] = _interval_distance(s.values[idx], e.values[idx], g.s.values, g.e.values)
    T["gap_distance_bp"] = np.where(np.isfinite(gd), gd, -1).astype(int)
    T["gap_class"] = np.where(gd == 0, "gap_inside", np.where(gd <= GAP_FLANK_BP, "gap_flank_10kb", "none"))
    L = T.contig.map(cs)
    endd = np.minimum(s.values, L.values - e.values)
    T["end_distance_bp"] = endd.astype(int)
    T["chrom_end_class"] = np.where(L.isna(), "not_available", np.where(endd <= END_WINDOW_BP, "end_50kb", "none"))
    SD = pd.read_csv(P["sd_flags"], sep="\t", usecols=["gene_id", SD_COLUMN, SD_ANY_COLUMN]).set_index("gene_id")
    gid = "gene-" + T.catalogue_copy_id.str.replace("Gar:", "", regex=False)
    hi, anyv = gid.map(SD[SD_COLUMN]), gid.map(SD[SD_ANY_COLUMN])
    T["sd_class"] = np.where(hi.isna(), "not_available", np.where(hi > 0, "sd98_10kb", np.where(anyv > 0, "sd_other", "none")))
    I = pd.read_csv(P["inv_bed"], sep="\t", header=None, names=["c", "s", "e", "name"])
    I["key"] = I.c.str.replace("C_gar_", "", regex=False) + ":" + I.s.astype(str) + "-" + I.e.astype(str)
    bn, bk = np.full(len(T), "", dtype=object), np.full(len(T), "", dtype=object)
    for _, r in I.iterrows():
        m = T.contig.eq(r.c).values
        for b in (r.s, r.e):
            d = np.where(b < s.values, s.values - b, np.where(b > e.values, b - e.values, 0))
            v = m & (d <= INV_BOUNDARY_BP) & (bn == "")
            bn[v], bk[v] = r["name"], r.key
    T["inv_boundary_class"] = np.where(bn != "", "boundary_50kb", "none")
    T["inv_name"], T["inv_key"] = np.where(bn != "", bn, "NA"), bk
    return T


def resolve(p):
    root = os.environ.get("KWEAVE_MIRROR_ROOT", os.path.expanduser("~")).replace("\\", "/")
    return p.replace(MIRROR_TOKEN, root)


def redact(p):
    root = os.environ.get("KWEAVE_MIRROR_ROOT", os.path.expanduser("~")).replace("\\", "/")
    return p.replace("\\", "/").replace(root, MIRROR_TOKEN)


def build_observation(P=None):
    """D2 LOWCALL_REASONS (mechanism layer) + new FM evidence -> validated failure-mode table."""
    P = {k: resolve(v) for k, v in dict(DEFAULT_PATHS, **(P or {})).items()}
    D = pd.read_csv(P["lowcalls"], sep="\t", dtype=str, keep_default_na=False)
    for c in R.NUMERIC:
        D[c] = pd.to_numeric(D[c].replace("", np.nan), errors="coerce")
    T = pd.read_csv(P["targets"], sep="\t", dtype=str, keep_default_na=False)
    TE = target_evidence(T, P).set_index("target_id")
    keep = [c for c in FM_VOCAB if c != "arrangement_class"] + ["gap_distance_bp", "end_distance_bp", "inv_name", "inv_key"]
    D = D.join(TE[keep], on="target_id")
    if D[keep].isna().any().any():
        raise ValueError("low-call targets without a TABLE_per_target row")
    K = pd.read_csv(P["karyotype"], sep="\t", index_col=0)
    K.index = K.index.astype(str)
    A = pd.read_csv(P["arrangement"], sep="\t", dtype=str)
    low_gt = {r.locus_id: (r.interval, 2 if r.low_in.startswith("INV/INV") else 0) for r in A.itertuples()}
    arr, gts = [], []
    for f, t, key in zip(D.fish_id, D.target_id, D.inv_key):
        gt = "NA"
        if t in low_gt:
            iv, lg = low_gt[t]
            if f in K.index and iv in K.columns:
                g = int(K.at[f, iv]); gt = str(g)
                arr.append("linked_low_class" if g == lg else "linked_other_class")
            else:
                arr.append("not_available")
        else:
            arr.append("not_linked" if f in K.index else "not_available")
            if key and f in K.index and key in K.columns:
                gt = str(int(K.at[f, key]))
        gts.append(gt)
    D["arrangement_class"], D["karyotype_gt"] = arr, gts
    validate_fm(D)
    return D, T, TE, P


def baseline(TE, B=1000, seed=SEED, n_fish=60):
    """Low-call rate among readable (COPY_RESOLVED) target x fish cells, per target-level evidence value, against the rest;
    bootstrap over whole targets (B, seed) for the rate ratio. A control variable, not a null model."""
    X = TE[TE.readable.eq("COPY_RESOLVED")].copy()
    X["low"] = pd.to_numeric(X.fish_low).clip(lower=0)
    X["f1_any"] = np.where(X.f1_model_flags.eq("not_available"), "not_available",
                           np.where(X.f1_model_flags.eq("none"), "none", "flagged"))
    rng = np.random.default_rng(seed)
    rows = []
    for col in ["annotation_class", "f1_any", "rna_join", "gap_class", "chrom_end_class", "sd_class", "inv_boundary_class"]:
        for v in sorted(X[col].unique()):
            a, b = X[X[col] == v], X[X[col] != v]
            ra, rb = a.low.sum() / (len(a) * n_fish), b.low.sum() / (len(b) * n_fish)
            boots = np.array([], float)
            la, lb = a.low.values, b.low.values
            for _ in range(B):
                xa = la[rng.integers(0, len(la), len(la))].sum() / (len(la) * n_fish)
                xb = lb[rng.integers(0, len(lb), len(lb))].sum() / (len(lb) * n_fish)
                boots = np.append(boots, xa / xb if xb > 0 else np.nan)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lo, hi = (float(np.nanpercentile(boots, q)) if np.isfinite(boots).any() else np.nan for q in (2.5, 97.5))
            rows.append(dict(tool=TOOL, evidence=col, value=v, targets=len(a), cells=len(a) * n_fish, low_calls=int(a.low.sum()),
                             low_rate=round(ra, 4), rest_rate=round(rb, 4), rate_ratio=round(ra / rb, 2) if rb > 0 else np.nan,
                             rr_p2_5=round(lo, 2), rr_p97_5=round(hi, 2),
                             unit="readable target x fish cell (60 fish); bootstrap over targets", B=B, seed=seed))
    return pd.DataFrame(rows)


def census_caveats(cen, nul, sens, info):
    """Sentences printed beside the census (order dependence, null, FM04 rules that fired)."""
    sh = cen.set_index("mode")
    alt = sens.set_index("order").loc["paralogue before annotation"]
    nm = nul.set_index("mode")
    top = sh.loc[[m for m in MODES], "n"].astype(int).idxmax()
    return ("Caveat: %s %.1f %% depends on the rule order and on the share of targets without a model; with FM03 before FM01, "
            "%s is dominant (FM03 %s against FM01 %s); null FM01 mean %.1f (observed %d); %s FM01_NOMODEL units carry the D2 "
            "state PARALOGUE_AMBIGUOUS. FM04 %.1f %% comes from the gap rule only: FM04_GAP fired in %d units, FM04_END in %d "
            "and FM04_SD in %d." % (
                top, sh.loc[top, "share_pct"], "FM03" if alt.FM03 > alt.FM01 else "FM01",
                format(int(alt.FM03), ","), format(int(alt.FM01), ","), nm.loc["FM01", "null_mean"], nm.loc["FM01", "observed_n"],
                format(info["fm01_nomodel_paralogue_ambiguous"], ","), sh.loc["FM04", "share_pct"],
                info["fired_FM04_GAP"], info["fired_FM04_END"], info["fired_FM04_SD"]))


def render_summary(out_dir, cen, nul, nul_extra, rec, rules, base, sens, run_info):
    def tbl(df):
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in df.itertuples(index=False):
            lines.append("| " + " | ".join(str(x) for x in r) + " |")
        return "\n".join(lines)
    md = ["# KWeave failure-mode census (WL174 / FM) - %s" % MATURITY, "",
          "Rendered by `dev/calibration/failure_modes.py` from the TSVs in this folder. Numbers COMPUTED. " + NOTE, "",
          "Failed correspondence = low call (fish x readable copy, share found < 0.2 and relative dosage < 0.35); "
          "n = %d units in %d fish, %d targets." % (run_info["n_units"], run_info["n_fish"], run_info["n_targets"]), "",
          "## Census (FAILURE_MODE_CENSUS.tsv)", "", tbl(cen), "",
          census_caveats(cen, nul, sens, run_info), "",
          "## Rules (FAILURE_MODE_RULES.tsv; first match wins in precedence order)", "",
          tbl(rules[["precedence", "rule_id", "role", "mode", "strength", "reads", "error_components", "mechanism_link"]]), "",
          "## Null (FAILURE_MODE_NULL.tsv): evidence columns permuted independently, B = %d, seed %d" % (int(nul.B.iloc[0]), SEED), "",
          tbl(nul.merge(nul_extra, on="mode")), "",
          "## Sensitivity: alternative precedence orders (primary counts)", "", tbl(sens), "",
          "## Baseline: low-call rate per target-level evidence (FAILURE_MODE_BASELINE.tsv)", "",
          tbl(base[["evidence", "value", "targets", "low_calls", "low_rate", "rest_rate", "rate_ratio", "rr_p2_5", "rr_p97_5"]]), "",
          "## Benchmark recommendation (BENCHMARK_RECOMMENDATION.tsv)", "", tbl(rec), "",
          "Run: %s" % json.dumps(run_info)]
    txt = "\n".join(md) + "\n"
    R.check_wording(pd.Series([txt]))
    with open(os.path.join(out_dir, "FAILURE_MODE_SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)


SENSITIVITY_ORDERS = {
    "stated (default)": None,
    "paralogue before annotation": ["FM05_S01", "FM05_ARR", "FM04_GAP", "FM02_S02", "FM06_S03", "FM06_S04", "FM03_S05",
                                    "FM01_NOMODEL", "FM01_MODEL", "FM04_END", "FM04_SD", "FM02_R06R07", "FM05_R05", "FM06_NONE"],
    "supported evidence only": ["FM05_S01", "FM05_ARR", "FM04_GAP", "FM02_S02", "FM06_S03", "FM06_S04", "FM06_NONE"],
}


def run(out_dir, P=None, B=B_DEFAULT, seed=SEED):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    D, T, TE, P = build_observation(P)
    st_check, _ = _mech(D)
    n_state_diff = int((st_check != D.state.values).sum()) if "state" in D.columns else -1
    per, fired = classify(D)
    hdr = "# %s %s; tool %s; unit %s; seed %d\n" % (MATURITY, "failure-mode census", TOOL, UNIT_TYPE, seed)
    def w(df, name, header=True):
        p = os.path.join(out_dir, name)
        with open(p, "w", encoding="utf-8", newline="") as fh:
            if header:
                fh.write(hdr)
            df.to_csv(fh, sep="\t", index=False, lineterminator="\n")
        return p
    files = [w(per, "FAILURE_MODES_PER_UNIT.tsv")]
    cen = census(per); files.append(w(cen, "FAILURE_MODE_CENSUS.tsv"))
    nul, nul_extra = null(D, B=B, seed=seed); files.append(w(nul, "FAILURE_MODE_NULL.tsv"))
    srows = []
    for name, order in SENSITIVITY_ORDERS.items():
        _, m = primary(fired, order)
        srows.append(dict(order=name, **{k: int((m == k).sum()) for k in MODES}))
    sens = pd.DataFrame(srows)
    tops = {sens.set_index("order").loc[o, [m for m in MODES if m != "FM06"]].astype(int).idxmax() for o in sens.order}
    order_dep = len(tops) > 1
    rec = recommendation(cen, nul, order_dependent=order_dep); files.append(w(rec, "BENCHMARK_RECOMMENDATION.tsv"))
    rules = rules_table(); files.append(w(rules, "FAILURE_MODE_RULES.tsv"))
    base = baseline(TE, seed=seed); files.append(w(base, "FAILURE_MODE_BASELINE.tsv"))
    nomodel_para = int(((per.rule_id == "FM01_NOMODEL") & (per.mechanism_state == "PARALOGUE_AMBIGUOUS")).sum())
    subsets = dict(all=np.ones(len(D), bool), depth_table_10763=D.in_depth_table_10763.eq("True").values,
                   trim16like=D.trim16like_cell.eq("True").values, arrangement_linked=D.arrangement_linked_copy.eq("True").values)
    sub = pd.DataFrame([dict(subset=k, units=int(v.sum()), **{m: int((per.primary_mode.values[v] == m).sum()) for m in MODES})
                        for k, v in subsets.items()])
    files.append(w(sub, "FAILURE_MODE_SUBSETS.tsv"))
    fr = fired.sum().rename("units_fired").reset_index().rename(columns={"index": "rule_id"})
    files.append(w(fr, "FAILURE_MODE_RULE_FIRING.tsv"))
    info = dict(n_units=len(D), n_fish=int(D.fish_id.nunique()), n_targets=int(D.target_id.nunique()), B=B, seed=seed,
                d2_state_reproduced_diff=n_state_diff, order_dependent=order_dep, fm01_nomodel_paralogue_ambiguous=nomodel_para,
                fired_FM04_GAP=int(fired.FM04_GAP.sum()), fired_FM04_END=int(fired.FM04_END.sum()),
                fired_FM04_SD=int(fired.FM04_SD.sum()), seconds=round(time.time() - t0, 1))
    render_summary(out_dir, cen, nul, nul_extra, rec, rules, base, sens, info)
    files.append(os.path.join(out_dir, "FAILURE_MODE_SUMMARY.md"))
    inp = pd.DataFrame([dict(input=k, path=redact(v), md5=md5(v), bytes=os.path.getsize(v)) for k, v in P.items()])
    w(inp, "INPUTS_md5_FM_KWeave.tsv", header=False)
    outm = pd.DataFrame([dict(file=os.path.basename(f), md5=md5(f), bytes=os.path.getsize(f)) for f in files])
    w(outm, "OUTPUTS_md5_FM_KWeave.tsv", header=False)
    info["seconds"] = round(time.time() - t0, 1)
    return dict(per_unit=per, census=cen, null=nul, null_extra=nul_extra, recommendation=rec, rules=rules, baseline=base,
                sensitivity=sens, subsets=sub, info=info, outputs=outm)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", default=DEFAULT_PATHS["lowcalls"], help="D2 LOWCALL_REASONS.tsv (mechanism layer)")
    ap.add_argument("--paths", default=None, help="JSON file overriding DEFAULT_PATHS keys")
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    P = json.load(open(a.paths)) if a.paths else {}
    P["lowcalls"] = a.input
    res = run(a.out, P, B=a.B, seed=a.seed)
    print(res["census"].to_string(index=False))
    print(json.dumps(res["info"]))


if __name__ == "__main__":
    main()
