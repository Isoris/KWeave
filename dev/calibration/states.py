"""One mechanism state per low call, from the observation table and the candidate reasons; rule table; shuffled null.

States (closed set; the first rule that fires wins, in the order of STATE_RULES):
  DELETION_SUPPORTED                 independent breakpoint + depth evidence of a deletion that covers the copy (B3 concordant);
                                     a heterozygous call counts only when the word pattern is compatible with a (partial) deletion
  DIVERGED_INHERITED                 subset of marker regions not detected (or whole copy not detected while unique reads map),
                                     Mac words not recovered, and the state segregates among relatives (B2 yes)
  INSUFFICIENT_CALIBRATION_SUPPORT   the technical baseline of the cell cannot be stated (A2 copy outside the control range,
                                     or B1 could not test the pattern: < 6 reference fish)
  NOT_DETECTED_TECHNICAL             a technical cause is the only evidence: fish coverage flag or P(low | stable) > 0.01,
                                     no inheritance, and the pattern is not a subset pattern (sampling cannot make one)
  PARALOGUE_AMBIGUOUS                the copy is in the high-similarity class (unique-word share < 0.65) and the pattern is one
                                     that paralogue read competition can make; uncalibrated until Tier C1 reports
  UNRESOLVED_MECHANISM               evidence present, no rule separates the mechanisms

Wording rule (brief): "not detected" is never written as "absent" or "evolutionarily lost". A state describes what the
layers show for these reads; it does not change the low call, and it is not a statement about the fish's genome.
The null (`shuffle_null`) permutes every evidence column independently across cells with seed 20261222 and re-applies
the rules: it says how much of the state distribution comes from the joint pattern of the evidence in a cell rather
than from the marginal frequencies of the columns.
"""
import numpy as np
import pandas as pd

from . import reasons as R

STATES = ("DELETION_SUPPORTED", "DIVERGED_INHERITED", "INSUFFICIENT_CALIBRATION_SUPPORT", "NOT_DETECTED_TECHNICAL",
          "PARALOGUE_AMBIGUOUS", "UNRESOLVED_MECHANISM")
SEED = 20261222


def _f(s):
    return pd.to_numeric(s, errors="coerce")


def _del_supported(d):
    hom = d.deletion_support.eq("supported_hom")
    het = d.deletion_support.eq("supported_het") & (d.pattern_class.isin(["a_uniform_near_zero", "b_subset_regions"])
                                                     | d.depth_class.eq("reads_missing"))
    return hom | het


def _diverged(d):
    pat = d.pattern_class.eq("b_subset_regions") | (d.pattern_class.eq("a_uniform_near_zero") & d.depth_class.eq("unique_reads_present"))
    return pat & ~d.mac_recovery.eq("recovered") & d.inheritance.eq("yes")


def _insufficient(d):
    return d.a2_support.eq("insufficient") | d.pattern_class.eq("unresolved_few_reference_fish")


def _technical(d):
    tech = d.fish_quality_flag.eq("coverage_problem") | (_f(d.a3_p_low_ctrl) > R.P_LOW_TECHNICAL_STATE) | (_f(d.a3_p_low_sampling) > R.P_LOW_TECHNICAL_STATE)
    return tech.fillna(False) & ~d.inheritance.eq("yes") & ~d.pattern_class.eq("b_subset_regions")


def _paralogue(d):
    high = (_f(d.unique_word_share) < R.HIGH_SIMILARITY_SHARE).fillna(False)
    shape = ~d.pattern_class.eq("a_proportional_reduced") & ~(d.pattern_class.eq("a_uniform_near_zero") & d.depth_class.eq("reads_missing"))
    return high & shape


STATE_RULES = [
    dict(id="S01", state="DELETION_SUPPORTED", pred=_del_supported,
         condition="deletion_support == supported_hom, or deletion_support == supported_het and (pattern_class in {a_uniform_near_zero, b_subset_regions} or depth_class == reads_missing)",
         reads="deletion_support, pattern_class, depth_class", basis="B3 concordant classes (TPR 0.70 on hom cells; 4 cluster-member targets only)",
         reason=lambda r: "B3 concordant DEL %s; B1 %s; depth %s" % ("hom" if r["deletion_support"] == "supported_hom" else "het (partial explanation)", r["pattern_class"], r["depth_class"])),
    dict(id="S02", state="DIVERGED_INHERITED", pred=_diverged,
         condition="(pattern_class == b_subset_regions or (pattern_class == a_uniform_near_zero and depth_class == unique_reads_present)) and mac_recovery != recovered and inheritance == yes",
         reads="pattern_class, depth_class, mac_recovery, inheritance", basis="B1 class rule (NEG false subset 0.3 %); B2 yes (fake families 0.2-1.3 %)",
         reason=lambda r: "B1 %s; Mac words %s; B2 inheritance yes; divergence vs partial deletion not separated {B3 %s}" % (r["pattern_class"], r["mac_recovery"], r["deletion_support"])),
    dict(id="S03", state="INSUFFICIENT_CALIBRATION_SUPPORT", pred=_insufficient,
         condition="a2_support == insufficient or pattern_class == unresolved_few_reference_fish",
         reads="a2_support, pattern_class", basis="A2 control range (words 100-7,501, word GC 10.5-19.1); B1 needs >= 6 reference fish",
         reason=lambda r: "; ".join(x for x in ["A2 copy outside the control range" if r["a2_support"] == "insufficient" else "",
                                                 "B1 fewer than 6 reference fish" if r["pattern_class"] == "unresolved_few_reference_fish" else ""] if x)),
    dict(id="S04", state="NOT_DETECTED_TECHNICAL", pred=_technical,
         condition="(fish_quality_flag == coverage_problem or a3_p_low_ctrl > %g or a3_p_low_sampling > %g) and inheritance != yes and pattern_class != b_subset_regions" % (R.P_LOW_TECHNICAL_STATE, R.P_LOW_TECHNICAL_STATE),
         reads="fish_quality_flag, a3_p_low_ctrl, a3_p_low_sampling, inheritance, pattern_class", basis="A2 / B2 fish flag (same three fish, independent rules); A3 per-cell P(low | stable)",
         reason=lambda r: "; ".join(x for x in ["fish coverage flag (A2 / B2)" if r["fish_quality_flag"] == "coverage_problem" else "",
                                                 "A3 P(low | stable) %s / %s" % (R._fmt(r["a3_p_low_ctrl"]), R._fmt(r["a3_p_low_sampling"]))
                                                 if max(np.nan_to_num(r["a3_p_low_ctrl"]), np.nan_to_num(r["a3_p_low_sampling"])) > R.P_LOW_TECHNICAL_STATE else "",
                                                 "B1 %s" % r["pattern_class"]] if x) + "; upper-bound label: A2 finds no excess of real low cells in the flagged fish"),
    dict(id="S05", state="PARALOGUE_AMBIGUOUS", pred=_paralogue,
         condition="unique_word_share < %g and pattern_class != a_proportional_reduced and not (pattern_class == a_uniform_near_zero and depth_class == reads_missing)" % R.HIGH_SIMILARITY_SHARE,
         reads="unique_word_share, pattern_class, depth_class", basis="C2 high-similarity class; E05 rate not calibrated (Tier C1 pending)",
         reason=lambda r: "uncalibrated {Tier C1 simulation pending}; unique-word share %s; B1 %s; inheritance %s" % (R._fmt(r["unique_word_share"]), r["pattern_class"], r["inheritance"])),
    dict(id="S06", state="UNRESOLVED_MECHANISM", pred=lambda d: pd.Series(True, index=d.index),
         condition="none of S01-S05", reads="(all)", basis="fallback",
         reason=lambda r: "B1 %s; depth %s; inheritance %s; B3 %s; Mac %s" % (r["pattern_class"], r["depth_class"], r["inheritance"], r["deletion_support"], r["mac_recovery"])),
]
assert tuple(r["state"] for r in STATE_RULES) == STATES


def assign_states(df, with_reasons=True, with_text=True):
    """-> frame (index = df.index) with state, state_rule, state_reason and, with_reasons, the candidate-reason columns.
    with_text=False skips the per-row reason strings (the null needs the states only)."""
    R.validate(df)
    state = np.full(len(df), "", dtype=object)
    rule = np.full(len(df), "", dtype=object)
    for sr in STATE_RULES:
        v = np.asarray(sr["pred"](df).fillna(False), bool) & (state == "")
        state[v] = sr["state"]
        rule[v] = sr["id"]
    out = pd.DataFrame(dict(state=state, state_rule=rule), index=df.index)
    if with_text:
        by_id = {sr["id"]: sr for sr in STATE_RULES}
        recs = df.to_dict("records")
        out["state_reason"] = [by_id[rule[i]]["reason"](recs[i]) for i in range(len(df))]
        R.check_wording(out.state_reason)
    if with_reasons:
        out = pd.concat([out, R.candidate_reasons(df)], axis=1)
    return out


def rules_table():
    """State rules + reason rules as one auditable frame (RULES TSV)."""
    rows = [dict(rule_id=sr["id"], kind="state", output=sr["state"], component="E08", reads=sr["reads"], strength="first match wins, order S01..S06",
                 condition=sr["condition"], maturity="[EXPERIMENTAL]", basis=sr["basis"]) for sr in STATE_RULES]
    S = pd.DataFrame(rows)
    T = R.reason_table()
    T["basis"] = "brief WL174 candidate-reasons table"
    out = pd.concat([S, T], ignore_index=True)
    out.insert(0, "order", range(1, len(out) + 1))
    return out


def summarise(res, groups=None):
    """State counts and shares; groups = dict name -> boolean mask (index-aligned) for subsets; 'all' is always first."""
    groups = dict(all=pd.Series(True, index=res.index), **(groups or {}))
    rows = []
    for g, m in groups.items():
        sub = res[m.reindex(res.index).fillna(False).astype(bool)]
        n = len(sub)
        for s in STATES:
            k = int((sub.state == s).sum())
            rows.append(dict(subset=g, cells=n, state=s, count=k, share=(k / n if n else np.nan)))
    return pd.DataFrame(rows)


def shuffle_null(df, n_rep=100, seed=SEED, groups=None):
    """Permute every evidence column independently across cells (same seed stream), re-assign states, and return
    per subset x state: observed count, null mean, null 2.5 / 97.5 percentiles, and the share of replicates with a
    count >= / <= the observed one. ids, found and dosage are not permuted (the cell keeps its identity and its call)."""
    R.validate(df)
    rng = np.random.default_rng(seed)
    cols = [c for c in R.EVIDENCE_COLUMNS if c in df.columns]
    obs = summarise(assign_states(df, with_reasons=False, with_text=False), groups).set_index(["subset", "state"])["count"]
    draws = np.zeros((n_rep, len(obs)))
    for b in range(n_rep):
        sh = df.copy()
        for c in cols:
            sh[c] = df[c].values[rng.permutation(len(df))]
        draws[b] = summarise(assign_states(sh, with_reasons=False, with_text=False), groups).set_index(["subset", "state"])["count"].reindex(obs.index).values
    out = obs.reset_index()
    out["observed"] = out.pop("count")
    out["null_mean"] = draws.mean(0)
    out["null_p2.5"] = np.percentile(draws, 2.5, axis=0)
    out["null_p97.5"] = np.percentile(draws, 97.5, axis=0)
    out["share_null_ge_obs"] = (draws >= out.observed.values).mean(0)
    out["share_null_le_obs"] = (draws <= out.observed.values).mean(0)
    out["n_rep"], out["seed"], out["permuted_columns"] = n_rep, seed, ",".join(cols)
    return out
