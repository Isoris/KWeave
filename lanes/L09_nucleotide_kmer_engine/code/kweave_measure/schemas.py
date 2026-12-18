"""Standard outputs of the integrated upgrade (author specification of 6 Dec 2026) and their columns.
phase: 'A' = written in phase A; 'interface' = columns fixed, no release value (release policy: counting, identifiability
and calibration are verified before any cross-information or power conclusion)."""
from __future__ import annotations

REGISTER = ["target_variable", "predictor", "denominator", "statistical_unit", "eligible_sample_set", "conditioning_variables"]
STATUS = ["status", "minimum_units_text", "reason"]

SCHEMAS = {
    "BIOLOGICAL_OBJECT_REGISTRY.tsv": dict(phase="A", module="hogweave_graph.objects", columns=[
        "object_id", "level", "benchmark", "label", "repertoire_source", "n_annotation_derived", "n_genome_recovered",
        "measured_per_fish", "source"]),
    "OBJECT_MEMBERSHIP_GRAPH.tsv": dict(phase="A", module="hogweave_graph.objects", columns=[
        "child_id", "child_level", "parent_id", "parent_level", "relation", "evidence_kind", "source", "note"]),
    "MULTI_MARKER_EVIDENCE.tsv": dict(phase="A", module="kweave03.evidence", columns=[
        "benchmark", "object_id", "level", "fish_id", "channel", "estimator_family", "dependence_block", "block_label",
        "block_primary", "dosage", "lo", "hi", "state", "n_regions", "n_words", "channel_class", "class_basis",
        "independent_confirmation", "shares_words_with", "shares_reads_with", "source"]),
    "COMBINED_MEASUREMENT_STATUS.tsv": dict(phase="A", module="kweave03.evidence", columns=[
        "benchmark", "object_id", "fish_id", "combined_status", "combined_state_name", "n_channels", "n_dependence_blocks",
        "n_blocks_decided", "n_independent_pieces_of_evidence", "values_by_block", "classes_by_block",
        "averaged_across_channels"]),
    "MEASUREMENT_RESOLUTION_PROFILE.tsv": dict(phase="A", module="kweave03.evidence", columns=[
        "benchmark", "object_id", "level", "channel", "n_words", "n_regions", "n_regions_bin", "eligible_min_regions_3",
        "eligible_min_regions_5", "eligible_min_regions_10", "estimate_level_kweave02", "n_fish", "estimate_status"]),
    "REPERTOIRE_ACCUMULATION_CURVES.tsv": dict(phase="A", module="kweave03.sufficiency.discovery", columns=[
        "benchmark", "discovery_object", "resolution", "state_definition", "scope", "design", "n_units", "unit",
        "expected_states_analytic", "states_mean", "new_states_at_this_increment_expected",
        "repeat_observations_of_known_states_mean", "share_of_common_cohort_states", "criteria_met_at_n", "seed_key"]),
    "SAMPLE_SIZE_STABILIZATION.tsv": dict(phase="A", module="kweave03.sufficiency.value_stabilization", columns=[
        "benchmark", "object_id", "level", "channel", "quantity", "scope", "n_units", "unit", "share_of_splits_A_B_within_tolerance",
        "share_of_splits_step_change_within_tolerance", "abs_difference_A_B_p95", "criteria_met_at_n", "seed_key"]),          # A.1: disjoint split-sample rows
    "REPERTOIRE_SPLIT_SAMPLE_DISCOVERY.tsv": dict(phase="A.1", module="kweave03.sufficiency2.discovery_split", columns=[
        "benchmark", "discovery_object", "resolution", "state_definition", "scope", "n_units", "unit", "split_cross_coverage_mean",
        "split_new_states_per_additional_unit_mean", "split_recovery_of_common_states_mean", "criteria_met_at_n", "seed_key"]),
    "CONTRAST_STABILITY.tsv": dict(phase="A", module="kweave03.sufficiency.contrast_stability", columns=[
        "benchmark", "object_id", "level", "channel", "contrast_id", "effect", "interval_lo", "interval_hi",
        "direction_consistency_bootstrap", "family_drop_sign_flip", "family_drop_max_abs_change", "n_informative_families",
        "n_informative_fish", "contrast_class", "within_family_sd", "largest_informative_half", "sufficient_n_range_text"] + STATUS + REGISTER),
    "FAMILY_SAMPLING_SURFACE.tsv": dict(phase="A", module="kweave03.sufficiency.design_cells", columns=[
        "benchmark", "object_id", "level", "channel", "design", "n_groups", "units_per_group", "n_units_total",
        "n_distinct_samples", "n_samples_drawn", "metric", "value_mean", "value_p2_5", "value_p97_5",
        "share_of_samples_meeting_criterion", "near_census", "includes_every_family", "reference_value_definition", "seed_key"]),
    "MINIMUM_FISH_PER_GROUP.tsv": dict(phase="A", module="kweave03.sufficiency", columns=[
        "benchmark", "object_id", "level", "channel", "objective", "group_scope", "n_fish_observed", "minimum_fish", "largest_informative_n",
        "sufficient_n_range_text", "no_variation_among_observed_units"] + STATUS),
    "MINIMUM_FAMILIES_PER_GROUP.tsv": dict(phase="A", module="kweave03.sufficiency", columns=[
        "benchmark", "object_id", "level", "channel", "objective", "group_scope", "n_families_observed", "minimum_families",
        "largest_informative_n", "sufficient_n_range_text", "no_variation_among_observed_units"] + STATUS),
    "FAMILY_GALLERY_MANIFEST.tsv": dict(phase="A", module="bench", columns=[
        "benchmark", "object_id", "level", "panel", "panel_title", "panel_state", "data_source", "existing_figure",
        "blocked_by"]),
    # ------------------------------------------------------------------ interfaces (no release value in phase A)
    "CROSS_INFORMATION_MATRIX.tsv": dict(phase="interface", module="kweave03.crossinfo", columns=[
        "scale", "row_object", "column_object", "direction", "statistic", "value", "lo", "hi", "held_out", "n_samples",
        "n_families", "release_state"] + REGISTER),
    "INCREMENTAL_RESOLUTION_INFORMATION.tsv": dict(phase="interface", module="kweave03.crossinfo", columns=[
        "benchmark", "target_object", "order_position", "predictor_block_added", "resolution_added",
        "held_out_explained_share_cumulative", "increment", "lo", "hi", "shapley_share_order_independent", "n_samples",
        "n_families", "release_state"] + REGISTER),
    "UNIQUE_SHARED_EXPLANATION.tsv": dict(phase="interface", module="kweave03.crossinfo", columns=[
        "benchmark", "target_object", "factor_set", "factor_kind", "unique_share", "shared_share", "unexplained_share",
        "separable", "resampling_unit", "n_samples", "n_families", "release_state"] + REGISTER),
}


def validate(df, name):
    """Raise ValueError when a schema column is missing; returns the extra columns."""
    cols = SCHEMAS[name]["columns"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    return [c for c in df.columns if c not in cols]
