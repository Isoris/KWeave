"""Repertoire Configuration Relationships (RCR): default KWeave x HOGweave module (author addition, 6 Dec 2026).

Runs per eligible locus, cluster, OG, HOG and gene family. Six parts:
    1 individual multi-marker profiles         (copy, OG, HOG, locus, junction)      <- MULTI_MARKER_EVIDENCE of phase A
    2 configuration discovery                  (clusters, continuous variation, intermediate states)
    3 quantitative relationships               (directional containment, Jaccard, Bray-Curtis, copy-wise ratios, block
                                                differences, composition after total-dosage normalisation)
    4 cross-information partitioning           (share explained by each copy, OG, block, marker class; leave-copy / block /
                                                OG / domain / family-out loss of predictive separation; held-out fish and
                                                families)
    5 pedigree and haplotype relationships     (kinship by pairing class, family segregation, candidate diploid models)
    6 sampling sufficiency                     (fish and families for stable configuration recovery) <- kweave03.sufficiency

PHASE A holds the schemas, the interfaces and the generic part-3 primitives (pure functions, tested on synthetic data). No
analysis of a real locus is run here: the TRIM16-like case is worked by lane WL59 on the 56-fish tables, and the schemas
below are the mapping target of its outputs (RCR_SCHEMAS[...]['wl59_mapping']).

Interpretation guard (author): the module NEVER infers ancestral direction, physical deletion, phased haplotypes or
Mendelian transmission. 'Containment' is directional overlap of reference-sequence representation, not ancestry; a
'diploid model' row is a candidate description of dosage states, not a genotype. check_wording() refuses the terms.
"""
from __future__ import annotations

import numpy as np

from .schemas import REGISTER

GUARD = ("no ancestral direction", "no physical deletion", "no phased haplotypes", "no Mendelian transmission")
FORBIDDEN_TERMS = ("ancestral", "derived state", "deletion", "deleted", "phased", "mendelian", "inherited from",
                   "heterozygous for", "homozygous for", "copy number of")
CANDIDATE_MODELS = ("two_state", "three_state_diploid", "several_haplotypes", "continuous", "mosaic")
ELIGIBLE_LEVELS = ("locus_cluster", "OG", "resolved_HOG", "residual_group", "OG_x_locus", "family")
_ID = ["benchmark", "object_id", "level", "cohort", "grouping_id"]

RCR_SCHEMAS = {
    "RCR_INDIVIDUAL_PROFILES.tsv": dict(part=1, phase="A (= MULTI_MARKER_EVIDENCE + COMBINED_MEASUREMENT_STATUS, wide per fish)", columns=[
        "benchmark", "object_id", "level", "fish_id", "unit_id", "unit_level", "channel", "dosage", "lo", "hi", "state",
        "dosage_share_of_fish_total", "eligible"],
        wl59_mapping="per-fish copy-level matrix (44 assessable copies x 56 fish), long format; unit_level = copy"),
    "RCR_CONFIGURATION_DISCOVERY.tsv": dict(part=2, phase="interface", columns=_ID + [
        "method", "n_fish", "n_units", "n_configurations", "configuration_id", "fish_ids", "n_fish_in_configuration",
        "separation_statistic", "separation_null_p", "continuous_alternative_statistic", "intermediate_fish_ids",
        "intermediate_rule", "normalised_by_total_dosage", "seed", "status"],
        wl59_mapping="group assignment, cluster vs continuum test, intermediate fish (listed, not forced)"),
    "RCR_GROUP_RELATIONSHIPS.tsv": dict(part=3, phase="A primitives; interface for runs", columns=_ID + [
        "group_a", "group_b", "n_fish_a", "n_fish_b", "n_units", "presence_cut", "containment_a_in_b", "containment_b_in_a",
        "jaccard", "bray_curtis", "bray_curtis_after_total_dosage_normalisation", "total_dosage_ratio_a_over_b",
        "copywise_ratio_median", "copywise_ratio_cv", "separation_after_normalisation_statistic", "interval_lo",
        "interval_hi", "resampling_unit", "relationship_reading", "guard"] + REGISTER,
        wl59_mapping="directional containment, Jaccard, Bray-Curtis, total vs composition (instructions 1 and 3)"),
    "RCR_DIFFERENCE_PROFILE.tsv": dict(part=3, phase="interface", columns=_ID + [
        "unit_id", "unit_level", "genomic_order", "block_id", "mean_a", "mean_b", "difference_a_minus_b", "ratio_a_over_b",
        "difference_after_total_dosage_normalisation", "share_of_total_difference", "interval_lo", "interval_hi"],
        wl59_mapping="upper-minus-lower copy-level profile in genomic order, per cohort (instruction 2); block rows for 41-43"),
    "RCR_INFORMATION_PARTITION.tsv": dict(part=4, phase="interface", columns=_ID + [
        "partition_kind", "category", "category_value", "n_units_in_category", "share_of_dosage_difference",
        "share_of_predictive_separation", "quantity_kind", "release_state"] + REGISTER,
        wl59_mapping="13.5 % / 15.3 % of the dosage difference from copies 41-43 = partition_kind block, quantity_kind "
                     "'contribution to the dosage difference' (not explained variance)"),
    "RCR_LEAVE_OUT_SEPARATION.tsv": dict(part=4, phase="interface", columns=_ID + [
        "left_out_kind", "left_out_value", "n_units_left", "classifier_definition", "training_set", "evaluation_set",
        "marker_subset", "separation_full", "separation_after_exclusion", "loss_of_separation", "held_out_accuracy",
        "n_fish_evaluated", "n_families_evaluated", "release_state"] + REGISTER,
        wl59_mapping="leave-copy / block / OG / domain / family-out; classifier trained on the 30 fish, evaluated on the 26"),
    "RCR_PEDIGREE_RELATIONSHIPS.tsv": dict(part=5, phase="interface", columns=_ID + [
        "pairing_class", "n_pairs", "kinship_mean", "kinship_sd", "kinship_source", "kinship_excluding",
        "repertoire_similarity_mean", "repertoire_similarity_metric", "n_families_with_both_groups", "family_segregation_note",
        "guard"],
        wl59_mapping="kinship by pairing class (lower x lower, upper x upper, lower x upper; within-family same / different "
                     "group), with and without the focal locus / chromosome (instruction 7)"),
    "RCR_DIPLOID_MODEL_COMPARISON.tsv": dict(part=5, phase="interface", columns=_ID + [
        "candidate_model", "n_parameters", "n_fish", "fit_statistic", "fit_statistic_kind", "delta_to_best",
        "null_calibrated", "halfway_test_fish_ids", "halfway_distance", "model_status", "guard"],
        wl59_mapping="two-state, three-state diploid, several haplotypes, continuous, mosaic (instruction 8); model_status "
                     "is 'candidate description', never a genotype"),
    "RCR_CONFIGURATION_SUFFICIENCY.tsv": dict(part=6, phase="A (kweave03.sufficiency; discovery object = configuration)", columns=[
        "benchmark", "object_id", "level", "objective", "design", "group_scope", "n_fish_observed", "n_families_observed",
        "minimum_fish", "minimum_families", "status", "minimum_units_text", "reason"],
        wl59_mapping="fish-by-family accumulation and stabilization of the two-group pattern (instruction 9)"),
}

INTERFACES = {
    "profiles": "profiles(measurements, graph, object_id) -> RCR_INDIVIDUAL_PROFILES",
    "discover": "discover(profile_matrix, methods=('two_group', 'continuum'), normalise=False, seed) -> RCR_CONFIGURATION_DISCOVERY",
    "relate": "relate(profile_matrix, groups, presence_cut, blocks) -> RCR_GROUP_RELATIONSHIPS, RCR_DIFFERENCE_PROFILE",
    "partition": "partition(profile_matrix, groups, categories, train, test, families) -> RCR_INFORMATION_PARTITION, RCR_LEAVE_OUT_SEPARATION",
    "pedigree": "pedigree(groups, kinship_pairs, families, profile_matrix, exclude) -> RCR_PEDIGREE_RELATIONSHIPS, RCR_DIPLOID_MODEL_COMPARISON",
    "sufficiency": "sufficiency(profile_matrix, groups, fish_table, config) -> RCR_CONFIGURATION_SUFFICIENCY (kweave03.sufficiency)",
}


def check_wording(text):
    """Raise when an output text uses an inference the module must not make."""
    low = str(text).lower()
    bad = [t for t in FORBIDDEN_TERMS if t in low]
    if bad:
        raise ValueError(f"wording not allowed in a Repertoire Configuration Relationships output: {bad}")
    return text


# ---------------------------------------------------------------------------------------------- part 3 primitives
def group_profile(X):
    """Mean dosage per unit over the fish of a group (X: fish x units, NaN allowed)."""
    return np.nanmean(np.asarray(X, float), axis=0)


def represented(profile, cut):
    return np.asarray(profile, float) >= cut


def directional_containment(a, b, cut):
    """Share of the units represented in a (>= cut) that are also represented in b. NOT symmetric and NOT ancestry."""
    ra, rb = represented(a, cut), represented(b, cut)
    return float((ra & rb).sum() / ra.sum()) if ra.sum() else float("nan")


def jaccard(a, b, cut):
    ra, rb = represented(a, cut), represented(b, cut)
    u = (ra | rb).sum()
    return float((ra & rb).sum() / u) if u else float("nan")


def bray_curtis(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    s = (a[ok] + b[ok]).sum()
    return float(np.abs(a[ok] - b[ok]).sum() / s) if s > 0 else float("nan")


def normalise_total(X):
    """Each fish's profile divided by its total assessable dosage: composition, independent of total dosage."""
    X = np.asarray(X, float)
    tot = np.nansum(X, axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot > 0, X / tot, np.nan)


def difference_profile(Xa, Xb):
    """Per unit: mean a, mean b, difference, ratio, share of the total difference, difference of the normalised profiles."""
    ma, mb = group_profile(Xa), group_profile(Xb)
    d = ma - mb
    tot = np.nansum(d)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(mb > 0, ma / mb, np.nan)
        share = d / tot if tot != 0 else np.full_like(d, np.nan)
    dn = group_profile(normalise_total(Xa)) - group_profile(normalise_total(Xb))
    return dict(mean_a=ma, mean_b=mb, difference=d, ratio=ratio, share_of_total_difference=share, difference_normalised=dn)


def relationship_summary(Xa, Xb, cut):
    """The part-3 numbers of one pair of groups. The reading is descriptive (subset-like / alternative / proportional);
    it is never a statement about which configuration came first."""
    ma, mb = group_profile(Xa), group_profile(Xb)
    cab, cba = directional_containment(ma, mb, cut), directional_containment(mb, ma, cut)
    dp = difference_profile(Xa, Xb)
    r = dp["ratio"][np.isfinite(dp["ratio"])]
    cv = float(r.std(ddof=1) / r.mean()) if len(r) > 2 and r.mean() else float("nan")
    out = dict(containment_a_in_b=cab, containment_b_in_a=cba, jaccard=jaccard(ma, mb, cut), bray_curtis=bray_curtis(ma, mb),
               bray_curtis_after_total_dosage_normalisation=bray_curtis(group_profile(normalise_total(Xa)), group_profile(normalise_total(Xb))),
               total_dosage_ratio_a_over_b=float(np.nansum(ma) / np.nansum(mb)) if np.nansum(mb) else float("nan"),
               copywise_ratio_median=float(np.median(r)) if len(r) else float("nan"), copywise_ratio_cv=cv,
               guard="; ".join(GUARD))
    if np.isfinite(cab) and np.isfinite(cba):
        if cab == 1.0 and cba < 1.0:
            out["relationship_reading"] = "units represented in a are a subset of those represented in b (representation only)"
        elif cba == 1.0 and cab < 1.0:
            out["relationship_reading"] = "units represented in b are a subset of those represented in a (representation only)"
        elif cab < 1.0 and cba < 1.0:
            out["relationship_reading"] = "each group has represented units that the other lacks"
        else:
            out["relationship_reading"] = "same represented units; any difference is quantitative"
    else:
        out["relationship_reading"] = "not assessable"
    check_wording(out["relationship_reading"])
    return out
