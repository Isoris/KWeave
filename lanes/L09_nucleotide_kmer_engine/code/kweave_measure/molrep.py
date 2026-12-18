"""Molecular repertoire composition and cross-copy complementarity: default HOGweave x KWeave module (author addition 2,
6 Dec 2026). PHASE A = output schemas, interfaces, the nested residual partition arithmetic and, in the object graph, the
domain-instance layer (WL52 protein coordinates) with the copy x molecular-feature occupancy matrix. No analysis of a
locus is run here; the TRIM16-like benchmark is worked by lane WL59 and its outputs map onto these schemas.

Kept apart by design:
    * whole-protein relationships vs domain-level relationships (separate networks / trees, never merged);
    * whole-copy marker libraries vs domain-, motif- and variant-specific marker libraries (a domain representation
      INFERRED from whole-copy markers carries measurement_basis 'inferred from whole-copy markers'; only a library built
      on the domain sequence itself is 'directly measured');
    * statistical complementarity vs demonstrated functional compensation (the module reports the first only).
Interpretation guard: no protein interaction, epistasis, equivalent immune function or disease resistance is inferred
from genomic association.
"""
from __future__ import annotations

from .schemas import REGISTER

GUARD = ("statistical complementarity is not functional compensation", "no protein interaction", "no epistasis",
         "no equivalent immune function", "no disease resistance")
MEASUREMENT_BASIS = ("inferred from whole-copy markers", "directly measured (domain / motif / variant marker library)",
                     "reference annotation only (not measured in fish)")
_T = ["benchmark", "object_id", "level"]

MOLREP_SCHEMAS = {
    "DOMAIN_SEQUENCE_MEMBERSHIP.tsv": dict(side="HOGweave", phase="interface (instances + coordinates exist in the graph; sequences later)", columns=[
        "benchmark", "domain_instance_id", "copy_id", "domain_type", "protein", "protein_start", "protein_end", "sequence_md5",
        "identity_threshold", "coverage_threshold", "domain_cluster_id", "n_members", "representative_instance",
        "whole_protein_group", "agrees_with_whole_protein_group"]),
    "DOMAIN_SIMILARITY_NETWORK.tsv": dict(side="HOGweave", phase="interface", columns=[
        "benchmark", "domain_type", "instance_a", "instance_b", "multik_similarity", "alignment_identity", "alignment_coverage",
        "tree_distance", "whole_protein_similarity", "edge_kind", "tree_id", "eligible_for_tree"]),
    "COPY_MOLECULAR_FEATURE_MATRIX.tsv": dict(side="HOGweave", phase="A (reference occupancy from the object graph)", columns=[
        "benchmark", "copy_id", "feature_kind", "feature", "n_instances", "n_complete_length_based", "instance_ids",
        "repertoire_source", "measured_per_fish", "occupancy_basis"]),
    "FISH_DOMAIN_REPRESENTATION.tsv": dict(side="KWeave", phase="interface", columns=_T + [
        "fish_id", "feature_kind", "feature", "domain_cluster_id", "representation", "lo", "hi", "state", "measurement_basis",
        "marker_library", "n_words", "n_regions", "n_copies_contributing", "estimate_status"]),
    "DOMAIN_VARIANT_MATRIX.tsv": dict(side="KWeave", phase="interface", columns=_T + [
        "fish_id", "copy_id", "domain_instance_id", "variant_id", "protein_position", "reference_residue", "alternative_residue",
        "genotype_or_dosage", "callable", "phase_supported", "vesm_score", "vesm_verified", "source"]),
    "FUNCTIONAL_RESIDUE_VARIATION.tsv": dict(side="KWeave", phase="interface", columns=_T + [
        "copy_id", "domain_instance_id", "feature_category", "reference_accession", "reference_position", "copy_position",
        "residue_in_reference_copy", "conserved_in_reference_copy", "n_fish_callable", "n_fish_with_substitution",
        "annotation_source", "transfer_confidence"]),
    "MOLECULAR_COVERAGE_SENSITIVITY.tsv": dict(side="KWeave", phase="interface", columns=_T + [
        "configuration_or_group", "identity_threshold", "coverage_threshold", "n_domain_clusters_represented",
        "n_domain_clusters_total", "feature_coverage", "sample_coverage", "n_fish", "n_families", "status"]),
    "CROSS_COPY_MOLECULAR_ASSOCIATIONS.tsv": dict(side="cross-copy", phase="interface", columns=_T + [
        "unit_a", "unit_b", "feature_a", "feature_b", "relationship_kind", "statistic", "value", "lo", "hi",
        "conditioned_on", "physical_distance_bp", "paralogue_identity", "marker_overlap", "n_fish", "n_families", "guard",
        "release_state"] + REGISTER),
    "MOLECULAR_COMPLEMENTARITY_TESTS.tsv": dict(side="cross-copy", phase="interface", columns=_T + [
        "test_id", "hypothesis", "observed_feature_coverage", "null_model", "null_matched_on", "null_mean", "null_lo",
        "null_hi", "p_value", "n_null_draws", "seed", "reading", "guard", "release_state"] + REGISTER),
    "RESIDUAL_EXPLANATION_PARTITION.tsv": dict(side="cross-information", phase="A arithmetic; interface for runs", columns=_T + [
        "target_object", "target_independent_of_predictors", "step", "factor_added", "factor_kind",
        "explained_cumulative", "incremental_percentage_points", "share_of_previous_residual_explained", "residual_after",
        "unique_share", "shared_share", "held_out", "n_samples", "n_families", "release_state"] + REGISTER),
    "MOLECULAR_SAMPLING_SUFFICIENCY.tsv": dict(side="KWeave", phase="interface (kweave03.sufficiency; discovery object = domain cluster / feature)", columns=_T + [
        "objective", "identity_threshold", "design", "group_scope", "n_fish_observed", "n_families_observed", "minimum_fish",
        "minimum_families", "status", "minimum_units_text", "reason"]),
}

FACTOR_ORDER_DEFAULT = ("technical factors", "pedigree", "total dosage", "copy composition", "domain architecture",
                        "domain sequence diversity", "functional-site variation", "cross-copy associations")

INTERFACES = {
    "hogweave.domain_sequences": "domain_sequences(graph, protein_fasta) -> DOMAIN_SEQUENCE_MEMBERSHIP (sequence_md5 per instance)",
    "hogweave.domain_clusters": "domain_clusters(sequences, identity_thresholds, coverage_thresholds) -> DOMAIN_SEQUENCE_MEMBERSHIP rows per threshold",
    "hogweave.domain_networks": "domain_networks(sequences, k_values) -> DOMAIN_SIMILARITY_NETWORK (beside, never instead of, the whole-protein network)",
    "hogweave.occupancy": "occupancy(graph) -> COPY_MOLECULAR_FEATURE_MATRIX (written in phase A)",
    "kweave.feature_libraries": "feature_libraries(graph, reference) -> domain / motif / variant marker libraries with their own passport rows",
    "kweave.fish_representation": "fish_representation(libraries or copy dosages, occupancy) -> FISH_DOMAIN_REPRESENTATION with measurement_basis",
    "crossinfo.nested_residual_partition": "nested_residual_partition(cumulative explained shares in a fixed order) -> RESIDUAL_EXPLANATION_PARTITION",
    "crosscopy.complementarity": "complementarity(feature coverage, matched random copy subsets) -> MOLECULAR_COMPLEMENTARITY_TESTS",
}


def nested_residual_partition(steps):
    """steps: ordered list of (factor, cumulative explained share in [.., 1]). Returns per step: incremental percentage
    points, share of the previous residual explained, residual after. The first residual is 1. A negative increment
    (possible with held-out shares) is kept as it is; the share of the previous residual is then negative too."""
    out, prev = [], 0.0
    for i, (name, cum) in enumerate(steps, 1):
        res_prev = 1.0 - prev
        inc = cum - prev
        out.append(dict(step=i, factor_added=name, explained_cumulative=cum, incremental_percentage_points=100.0 * inc,
                        share_of_previous_residual_explained=(inc / res_prev) if res_prev > 0 else float("nan"),
                        residual_after=1.0 - cum))
        prev = cum
    return out
