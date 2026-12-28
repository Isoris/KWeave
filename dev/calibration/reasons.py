"""Candidate reasons per low call (brief WL174, vocabulary fixed): observation table in, ordered reasons with evidence tags out.

A "low call" is a fish x copy cell with share found < 0.2 and relative dosage < 0.35 on a readable copy. The module
never writes "absent", "lost" or "missing copy": a low call is a statement about reference words in these reads.

The observation table has one row per cell. Every evidence column has a closed vocabulary (VOCAB); a value outside it
is refused (ValueError), so that an upstream change of wording cannot silently fall into a wrong branch. Missing
evidence is written as the explicit token of each column (`not_available`, `not_testable`, `no_call`...), never as NaN.

Candidate reasons come from the brief's table (section "Candidate reasons per low call"). Each reason rule names the
error component (E01-E08), the evidence columns it reads and the strength of the evidence it found:
  supported    - independent or tested evidence for this mechanism in this cell;
  candidate    - a pattern that fits the mechanism but is not separated from an alternative;
  uncalibrated - the mechanism fits, but no control has measured the rate (paralogue competition until Tier C1 reports);
  informational - a property of the call, not a mechanism (threshold edge).
The brief's reasons that cannot be evaluated with the inputs at hand are returned per cell in `not_testable_reasons`,
with the missing input named in braces. Nothing here changes the low call itself.
"""
import numpy as np
import pandas as pd

FOUND_CUT, DOSAGE_CUT, EDGE_MARGIN = 0.2, 0.35, 0.05     # the paper rule (fam1.py / p1_common.py) and the sweep step of A3
P_LOW_TECHNICAL_TAG = 0.001        # A3: flag LOW_COMPATIBLE_WITH_SAMPLING when P(low | stable) > 0.001
P_LOW_TECHNICAL_STATE = 0.01       # states.py: a technical state needs P(low | stable) > 0.01 or a fish coverage flag
HIGH_SIMILARITY_SHARE = 0.65       # C2: unique-word share < 0.65 = high paralogue similarity class (E05 not calibrated)
ONE_OFF_MAX_FISH = 2               # E07: a copy low in <= 2 fish is a one-off candidate for cluster aggregation
P_GE1_AGGREGATION = 0.5            # E07: cluster P(>= 1 technical low) from C2 at which aggregation is a candidate

# closed vocabularies of the evidence columns (upstream wordings are mapped once, in the lane loader, never here)
VOCAB = {
    "pattern_class": ("b_subset_regions", "a_uniform_near_zero", "a_proportional_reduced", "unresolved_heterogeneous",
                      "unresolved_few_reference_fish", "not_available"),
    "mac_recovery": ("recovered", "not_recovered", "not_measurable", "not_available"),
    "depth_class": ("intermediate", "reads_missing", "unique_reads_present", "not_available"),
    "inheritance": ("yes", "no", "not_testable", "not_available"),
    "fish_quality_flag": ("ok", "coverage_problem", "burden_outlier", "not_available"),
    "locus_vs_fish": ("locus_effect", "fish_effect", "shared_pattern", "not_testable", "not_available"),
    "deletion_support": ("supported_hom", "supported_het", "breakpoint_only", "reference_0_0", "not_genotyped", "no_call",
                         "not_available"),
    "a2_support": ("supported", "insufficient", "not_available"),
    "c2_support": ("supported", "insufficient", "not_assessed", "not_available"),
}
NUMERIC = ("found", "dosage", "copy_low_fish", "a3_p_low_ctrl", "a3_p_low_sampling", "a2_expected_low_upper95_per_cell",
           "unique_word_share", "c2_p_ge1_technical")
ID_COLUMNS = ("fish_id", "target_id", "copy_id", "cluster_id")
OPTIONAL_TEXT = ("d1_correspondence_state",)
EVIDENCE_COLUMNS = tuple(VOCAB) + NUMERIC[2:]          # the columns the null in states.py permutes (ids, found, dosage stay)

FORBIDDEN_WORDS = ("absent", " lost", "loss", "missing copy", "evolutionarily")   # never in a state or a reason string


def validate(df):
    """Refuse a table with a missing column or a value outside the vocabulary; returns the frame unchanged."""
    need = list(ID_COLUMNS) + list(VOCAB) + list(NUMERIC)
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError("observation table lacks columns: %s" % ", ".join(miss))
    for c, voc in VOCAB.items():
        bad = sorted(set(df[c].astype(str)) - set(voc))
        if bad:
            raise ValueError("column %s has values outside the vocabulary: %s" % (c, bad[:5]))
    for c in NUMERIC:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError("column %s must be numeric (NaN allowed for not available)" % c)
    if df.duplicated(list(ID_COLUMNS[:2])).any():
        raise ValueError("duplicated fish_id x target_id rows")
    return df


def _f(s):
    return pd.to_numeric(s, errors="coerce")


def _fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else ("%.*g" % (nd, x))


# --- reason rules -------------------------------------------------------------------------------------------------
# Each rule: id, brief wording (reason), component, reads, strength, predicate(df) -> bool Series, tag(row) -> str.
# The order of REASON_RULES is the output order within one strength; strengths are ordered supported > candidate >
# uncalibrated > informational.
STRENGTH_RANK = {"supported": 0, "candidate": 1, "uncalibrated": 2, "informational": 3}


def _tag_pattern(r):
    return "B1 %s" % r["pattern_class"]


REASON_RULES = [
    dict(id="R01", reason="independent deletion breakpoint evidence -> physical deletion", component="E08/B3",
         reads="deletion_support", strength="supported",
         pred=lambda d: d.deletion_support.isin(["supported_hom", "supported_het"]),
         tag=lambda r: "B3 concordant DEL %s (GT + FT PASS + DELLY depth); %s; depth %s%s" % (
             "hom" if r["deletion_support"] == "supported_hom" else "het",
             _tag_pattern(r), r["depth_class"],
             "; het explains dosage 0.5, not < 0.35 alone" if r["deletion_support"] == "supported_het" else "")),
    dict(id="R02", reason="consistent inheritance among relatives -> heritable variation", component="E08/B2",
         reads="inheritance", strength="supported",
         pred=lambda d: d.inheritance.eq("yes"),
         tag=lambda r: "B2 sibling excess P < 0.025 within the pedigree component, Mendelian plausible"),
    dict(id="R03", reason="only a subset of markers disappears -> local sequence divergence", component="E04/B1",
         reads="pattern_class, mac_recovery, inheritance", strength="candidate",
         pred=lambda d: d.pattern_class.eq("b_subset_regions") & ~d.mac_recovery.eq("recovered"),
         tag=lambda r: "B1 subset of marker regions at zero with normal regions (q_region < 0.05); Mac words %s; inheritance %s; "
                       "divergence vs partial deletion not separated by the word layer" % (r["mac_recovery"], r["inheritance"])),
    dict(id="R04", reason="all independent markers decrease proportionally -> dosage reduction", component="E06/B1",
         reads="pattern_class, depth_class", strength="candidate",
         pred=lambda d: d.pattern_class.eq("a_proportional_reduced"),
         tag=lambda r: "B1 proportional reduction (q_region and q_word >= 0.05); depth %s" % r["depth_class"]),
    dict(id="R05", reason="all markers near zero with reads missing -> physical deletion candidate without breakpoint evidence",
         component="E08/B1+depth", reads="pattern_class, depth_class, deletion_support", strength="candidate",
         pred=lambda d: d.pattern_class.eq("a_uniform_near_zero") & d.depth_class.eq("reads_missing")
                        & ~d.deletion_support.isin(["supported_hom", "supported_het"]),
         tag=lambda r: "B1 lambda < 0.05 and depth reads missing (same reads, not independent); B3 %s" % r["deletion_support"]),
    dict(id="R06", reason="all markers near zero although unique reads present -> whole-copy divergence candidate",
         component="E04/B1+depth", reads="pattern_class, depth_class", strength="candidate",
         pred=lambda d: d.pattern_class.eq("a_uniform_near_zero") & d.depth_class.eq("unique_reads_present"),
         tag=lambda r: "B1 lambda < 0.05 while unique reads map to the copy"),
    dict(id="R07", reason="alternative marker sequences recovered -> marker polymorphism", component="E04/B1",
         reads="mac_recovery", strength="candidate",
         pred=lambda d: d.mac_recovery.eq("recovered"),
         tag=lambda r: "B1 Mac words of the other haplotype recovered (raw P <= 0.05; no cell survives BH, min q 0.53)"),
    dict(id="R08", reason="low abundance across unrelated regions -> coverage / quality problem", component="E01/E03",
         reads="fish_quality_flag", strength="candidate",
         pred=lambda d: d.fish_quality_flag.eq("coverage_problem"),
         tag=lambda r: "A2 / B2 fish coverage flag (single-copy controls under dosage 0.5 above the cohort rule); A2: no excess of real low cells in these fish"),
    dict(id="R09", reason="low call compatible with sampling at stable dosage", component="E01",
         reads="a3_p_low_ctrl, a3_p_low_sampling", strength="candidate",
         pred=lambda d: (_f(d.a3_p_low_ctrl) > P_LOW_TECHNICAL_TAG) | (_f(d.a3_p_low_sampling) > P_LOW_TECHNICAL_TAG),
         tag=lambda r: "A3 P(low | stable) control regions %s, sampling bound %s (> %g)" % (
             _fmt(r["a3_p_low_ctrl"]), _fmt(r["a3_p_low_sampling"]), P_LOW_TECHNICAL_TAG)),
    dict(id="R10", reason="genome-wide low burden of the fish (cause not assigned)", component="E01/E03?",
         reads="fish_quality_flag, locus_vs_fish", strength="candidate",
         pred=lambda d: d.fish_quality_flag.eq("burden_outlier"),
         tag=lambda r: "B2 burden outlier with normal controls; locus_vs_fish %s" % r["locus_vs_fish"]),
    dict(id="R11", reason="paralogue competition (evidence assigned to the wrong copy)", component="E05",
         reads="unique_word_share, pattern_class, depth_class, d1_correspondence_state", strength="uncalibrated",
         pred=lambda d: (_f(d.unique_word_share) < HIGH_SIMILARITY_SHARE)
                        | (d.pattern_class.eq("a_uniform_near_zero") & d.depth_class.eq("intermediate")),
         tag=lambda r: "uncalibrated {Tier C1 simulation pending}; copy unique-word share %s%s%s" % (
             _fmt(r["unique_word_share"]),
             "; B1 all markers near zero with reads partly present" if (r["pattern_class"] == "a_uniform_near_zero"
                                                                        and r["depth_class"] == "intermediate") else "",
             ("; D1 " + str(r.get("d1_correspondence_state"))) if str(r.get("d1_correspondence_state", "")) not in ("", "nan", "not_available") else "")),
    dict(id="R12", reason="cluster aggregation artefact (>= 1 erroneous low call per cluster)", component="E07",
         reads="copy_low_fish, c2_p_ge1_technical, c2_support", strength="uncalibrated",
         pred=lambda d: (_f(d.copy_low_fish) <= ONE_OFF_MAX_FISH) & (_f(d.c2_p_ge1_technical) >= P_GE1_AGGREGATION),
         tag=lambda r: "C2 P(>= 1 technical low in the cluster, C1 copy model) %s; copy low in %s fish; cluster support %s" % (
             _fmt(r["c2_p_ge1_technical"]), _fmt(r["copy_low_fish"], 2), r["c2_support"])),
    dict(id="R13", reason="threshold edge", component="A3", reads="found, dosage", strength="informational",
         pred=lambda d: (_f(d.found) >= FOUND_CUT - EDGE_MARGIN) | (_f(d.dosage) >= DOSAGE_CUT - EDGE_MARGIN),
         tag=lambda r: "A3 sweep: found %s / dosage %s within %g of the cut; the call count scales with the found cut" % (
             _fmt(r["found"]), _fmt(r["dosage"]), EDGE_MARGIN)),
]
MECHANISM_RULE_IDS = ("R01", "R02", "R03", "R04", "R05", "R06", "R07", "R11")   # a cell with none of these -> unresolved mechanism
UNRESOLVED_TEXT = "unresolved mechanism"

# the brief's reasons that this prototype cannot evaluate, with the missing input named
NOT_TESTABLE_RULES = [
    ("one copy's markers not detected with gain of another copy's markers -> gene conversion or marker reassignment",
     "{missing input: per-fish gain of the sibling Gar copies' words; B1 tested Mac words only}"),
    ("copy recovered in a haplotype-resolved assembly -> present although its markers are not detected",
     "{missing input: no per-fish haplotype assembly; the F1 Gar / Mac haplotypes are not the low fish}"),
    ("alternative Gar alleles of the copy -> marker polymorphism",
     "{missing input: population variant-allele k-mers per copy; only reference words were counted}"),
]


def reason_table():
    """The reason rules as a frame (one row per rule), for the auditable TSV."""
    rows = [dict(rule_id=r["id"], kind="reason", output=r["reason"], component=r["component"], reads=r["reads"],
                 strength=r["strength"], condition=CONDITION_TEXT[r["id"]], maturity="[EXPERIMENTAL]") for r in REASON_RULES]
    for i, (txt, why) in enumerate(NOT_TESTABLE_RULES, 1):
        rows.append(dict(rule_id="N%02d" % i, kind="not_testable_reason", output=txt, component="E04/E08", reads="(none)",
                         strength="not_testable", condition=why, maturity="[EXPERIMENTAL]"))
    rows.append(dict(rule_id="R99", kind="reason", output=UNRESOLVED_TEXT, component="E08", reads=", ".join(MECHANISM_RULE_IDS),
                     strength="fallback", condition="none of the mechanism rules %s fires" % ", ".join(MECHANISM_RULE_IDS),
                     maturity="[EXPERIMENTAL]"))
    return pd.DataFrame(rows)


CONDITION_TEXT = {
    "R01": "deletion_support in {supported_hom, supported_het}",
    "R02": "inheritance == yes",
    "R03": "pattern_class == b_subset_regions and mac_recovery != recovered",
    "R04": "pattern_class == a_proportional_reduced",
    "R05": "pattern_class == a_uniform_near_zero and depth_class == reads_missing and deletion_support not in {supported_hom, supported_het}",
    "R06": "pattern_class == a_uniform_near_zero and depth_class == unique_reads_present",
    "R07": "mac_recovery == recovered",
    "R08": "fish_quality_flag == coverage_problem",
    "R09": "a3_p_low_ctrl > %g or a3_p_low_sampling > %g" % (P_LOW_TECHNICAL_TAG, P_LOW_TECHNICAL_TAG),
    "R10": "fish_quality_flag == burden_outlier",
    "R11": "unique_word_share < %g or (pattern_class == a_uniform_near_zero and depth_class == intermediate)" % HIGH_SIMILARITY_SHARE,
    "R12": "copy_low_fish <= %d and c2_p_ge1_technical >= %g" % (ONE_OFF_MAX_FISH, P_GE1_AGGREGATION),
    "R13": "found >= %g or dosage >= %g" % (FOUND_CUT - EDGE_MARGIN, DOSAGE_CUT - EDGE_MARGIN),
}


def fire_matrix(df):
    """Boolean frame cells x reason rules (which rule fires where)."""
    out = pd.DataFrame(index=df.index)
    for r in REASON_RULES:
        v = r["pred"](df)
        out[r["id"]] = np.asarray(v.fillna(False) if hasattr(v, "fillna") else v, bool)
    return out


def candidate_reasons(df):
    """-> frame with columns: candidate_reasons (ordered '; '-joined 'reason [rule: tag]'), n_candidate_reasons,
    reason_rules (ids), mechanism_found (bool), not_testable_reasons. Index = df.index."""
    validate(df)
    F = fire_matrix(df)
    order = sorted(REASON_RULES, key=lambda r: (STRENGTH_RANK[r["strength"]], r["id"]))
    recs = df.to_dict("records")
    texts, ids, nmech = [], [], []
    for i, row in enumerate(recs):
        parts, rid, mech = [], [], 0
        for r in order:
            if F.iat[i, F.columns.get_loc(r["id"])]:
                parts.append("%s [%s %s: %s]" % (r["reason"], r["id"], r["strength"], r["tag"](row)))
                rid.append(r["id"])
                mech += r["id"] in MECHANISM_RULE_IDS
        if mech == 0:
            parts.insert(0, "%s [R99 fallback: no mechanism rule fires]" % UNRESOLVED_TEXT)
            rid.insert(0, "R99")
        texts.append("; ".join(parts))
        ids.append(",".join(rid))
        nmech.append(mech)
    nt = " | ".join("%s %s" % (t, w) for t, w in NOT_TESTABLE_RULES)
    out = pd.DataFrame(dict(candidate_reasons=texts, n_candidate_reasons=[len(x.split(",")) for x in ids],
                            reason_rules=ids, mechanism_found=[n > 0 for n in nmech],
                            not_testable_reasons=[nt] * len(df)), index=df.index)
    check_wording(out.candidate_reasons)
    return out


def check_wording(series):
    """Raise if any output string uses a forbidden word (the states are never written as 'absent' or 'lost')."""
    low = series.astype(str).str.lower()
    for w in FORBIDDEN_WORDS:
        if low.str.contains(w, regex=False).any():
            raise ValueError("forbidden wording %r in an output string" % w)
